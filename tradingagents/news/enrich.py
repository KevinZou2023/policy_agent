"""Enrich ``news_articles`` with priority / sentiment / relevance / summary tags.

Why: raw news content is too noisy for the LLM agent layer — 1000+ articles per
trade day would blow context out of the water, and the agent has no good way
to tell the 9-24 降准 splash from a 格力电器 mid-year earnings line. Adding
structured tags up-front mirrors what Alpha Vantage's NEWS_SENTIMENT API ships
out of the box on the US side: ``relevance_score`` + ``sentiment_label`` per
article. With those fields populated we can rank, filter, and feed only the
top-N to the agent.

This module is pure enrichment — it writes new fields onto existing docs in
``storage.docs('news_articles')``; it never re-pulls anything from Tushare.
Re-running is safe (idempotent upsert).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable, Iterable, Optional

import openai

from tradingagents import storage

logger = logging.getLogger(__name__)

COLLECTION = "news_articles"
DEFAULT_MODEL = "deepseek-chat"  # DeepSeek's v4-flash maps to deepseek-chat in OpenAI-compatible API
DEFAULT_BATCH = 20
DEFAULT_CONCURRENCY = 20

# Content shorter than this gets used as the summary verbatim — re-summarising
# a 60-char ticker alert through an LLM is mostly waste, and the original
# wire often already reads like a summary anyway.
SHORT_CONTENT_PASSTHROUGH = 100

# --- prompt --------------------------------------------------------------

SYSTEM_PROMPT = """你是一个 A 股财经新闻浓缩助手。
对每条新闻输出一个事实性 summary——浓缩掉冗余文字，但保留交易者关心的细节。
价值判断（利好/利空/优先级/权重）交给下游 agent，**你只做事实压缩**。

任务：用简洁中文写出"这条新闻的核心事实是什么"。

要求：
- **只陈述事实，不做价值判断**：不要说"利好"/"利空"/"看多"/"建议"/"有望"/"或将"
- **必须保留**：具体数字、百分比、政策细则、生效时点、关键人物、机构、公司名、金额
- 政策类：写清楚谁宣布、做了什么、力度多大、对象是谁、生效何时
- 公司类：写清楚公司名、关键财务数字、业务变化
- 市场动态：写清楚资金来源/标的/板块/规模
- **长度根据信息量自然伸缩，不要刻意压缩**：
  - 重大政策事件（如降准/降息/印花税/产业政策）：**200-400 字**，把所有数字和细则都保留
  - 行业级新闻、重要公司公告：**80-200 字**
  - 普通公司新闻：**30-100 字**
  - 短电报：**30-80 字**
  关键判断：如果细节丢了导致交易者需要再去看原文，那就是写短了
- **不要重复 title 原话**

输入：JSON 数组，每条含 id / datetime / src / title / content
输出：严格 JSON 数组，每条 {"id": "...", "summary": "..."}。
**只输出 JSON，不要任何前后注释、解释、或代码块标记**。

输入示例：
[{"id":"001","datetime":"2024-09-24 11:11:00","src":"新浪财经",
  "title":"降准、降息、下调存量房贷利率 重点抓好三个突出！潘功胜、李云泽、吴清最新发声",
  "content":"国务院新闻办公室今天（9月24日）举行新闻发布会，中国人民银行、金融监管总局、证监会主要负责人介绍了金融支持经济高质量发展有关情况。中国人民银行行长潘功胜介绍，近期将下调存款准备金率0.5个百分点，提供长期流动性约1万亿元；降低政策利率，7天期逆回购操作利率下调0.2个百分点；同时带动中期借贷便利利率、贷款市场报价利率、存款利率同步下行。引导商业银行将存量房贷利率降至新发放贷款利率附近，惠及5000万户1.5亿人口...将全国层面的首套房和二套房贷款最低首付比例统一至15%。首次创设两项新的货币政策工具支持股票市场稳定发展，分别为5000亿元证券、基金、保险公司互换便利和3000亿元股票回购、增持再贷款..."},
 {"id":"002","datetime":"2024-09-24 00:59:00","src":"新浪财经",
  "title":"格力电器上半年空调业务营收同比增长逾11%",
  "content":"格力电器披露2024年中报，空调业务营收同比增长11.2%。"},
 {"id":"003","datetime":"2024-09-24 09:25:00","src":"新浪财经",
  "title":"吴清：将发布促进并购重组的六条措施",
  "content":"证监会主席吴清今日表示将发布促进并购重组的六条措施..."}]

输出示例：
[{"id":"001","summary":"国新办9月24日发布会，央行/金管总局/证监会三家负责人潘功胜、李云泽、吴清共同发布：央行降准0.5pct释放约1万亿元长期流动性；7天逆回购利率下调0.2pct（1.7%→1.5%），带动MLF/LPR/存款利率同步下行；存量房贷利率下调至新贷款利率附近，覆盖5000万户1.5亿人口；首套/二套房贷首付统一15%；首次创设证券基金保险互换便利5000亿元和股票回购增持再贷款3000亿元两项工具"},
 {"id":"002","summary":"格力电器2024年中报：空调业务营收同比+11.2%"},
 {"id":"003","summary":"证监会主席吴清宣布将发布促进并购重组的六条措施"}]
"""


# --- LLM client ----------------------------------------------------------


_client = None
_client_lock = Lock()


def _get_client():
    """Lazy-init OpenAI client pointed at DeepSeek."""
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is not None:
            return _client
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not set in environment")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        _client = openai.OpenAI(api_key=api_key, base_url=base_url)
        return _client


# --- batch enrichment ----------------------------------------------------


def enrich_batch(docs_list: list[dict], model: str = DEFAULT_MODEL) -> list[dict]:
    """Send one batch to the LLM and parse out per-id enrichments.

    Each input doc must have an ``_id`` we round-trip as the ``id`` field.
    Returns a list of enrichments (same length as input on success, fewer on
    partial failure; missing ones get a None placeholder).
    """
    inputs = [
        {
            "id": d["_id"],
            "datetime": d.get("datetime", ""),
            "src": d.get("src", ""),
            "title": d.get("title", "") or "",
            # Content can be huge; truncate to a sensible window so the
            # prompt doesn't run over context budget.
            "content": (d.get("content") or "")[:1200],
        }
        for d in docs_list
    ]

    client = _get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    raw = resp.choices[0].message.content or ""
    return _parse_response(raw, expected_ids=[d["_id"] for d in docs_list])


def _parse_response(raw: str, expected_ids: list[str]) -> list[dict]:
    """Best-effort JSON parsing tolerant to LLM format drift."""
    # JSON mode usually returns either a bare array or an object wrapping it.
    cleaned = raw.strip()
    # Strip code-block fences if model ignored the instruction.
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("enrich: JSON parse failed: %s; raw=%r", exc, cleaned[:300])
        return []

    # Some models wrap arrays in {"results": [...]} or {"items": [...]}.
    items = obj
    if isinstance(obj, dict):
        for key in ("results", "items", "data", "enrichments", "output"):
            if key in obj and isinstance(obj[key], list):
                items = obj[key]
                break

    if not isinstance(items, list):
        logger.warning("enrich: unexpected response shape: %r", type(items))
        return []

    # Index by id so order mismatches don't break the per-doc upsert.
    out_by_id: dict[str, dict] = {}
    for it in items:
        if isinstance(it, dict) and "id" in it:
            out_by_id[str(it["id"])] = it

    return [out_by_id.get(eid) for eid in expected_ids]


# --- persistence ---------------------------------------------------------


def _apply_enrichment(doc_id: str, enrichment: Optional[dict]) -> bool:
    """Merge a summary onto the existing doc. Returns success.

    We only persist ``summary`` — the other tags (priority / sentiment /
    relevance) were deliberately dropped. Letting LLM both summarise *and*
    score the news creates a feedback loop where downstream agents inherit
    the enrichment model's biases. Cleaner separation: enrichment compresses
    facts, news_analyst makes the call.
    """
    docs = storage.docs()
    if enrichment is None or not _str(enrichment.get("summary")):
        docs.update(COLLECTION, doc_id, {
            "enrichment_failed": True,
            "enriched_at": _now_iso(),
        })
        return False

    docs.update(COLLECTION, doc_id, {
        "summary": _str(enrichment.get("summary")),
        "enriched_at": _now_iso(),
        "enrichment_failed": False,
    })
    return True


# --- bulk runner ---------------------------------------------------------


def enrich_window(
    *,
    start: str | None = None,
    end: str | None = None,
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH,
    concurrency: int = DEFAULT_CONCURRENCY,
    model: str = DEFAULT_MODEL,
    skip_already_enriched: bool = True,
    only_priority_at_least: str | None = None,  # placeholder for later filters
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """Enrich a window of ``news_articles``.

    ``start`` / ``end`` (YYYY-MM-DD) bound the slice by ``datetime``.
    ``limit`` caps total docs fetched (useful for sanity-check runs).
    """
    docs = storage.docs()

    # Build filter
    filter_: dict = {}
    if start:
        filter_.setdefault("datetime", {})["$gte"] = f"{start} 00:00:00"
    if end:
        filter_.setdefault("datetime", {})["$lte"] = f"{end} 23:59:59"

    # Pull candidates; sort oldest-first so progress feels monotonic.
    rows = docs.find(COLLECTION, filter_ or None, sort=[("datetime", 1)],
                     limit=limit or 1_000_000)

    if skip_already_enriched:
        rows = [r for r in rows if not r.get("enriched_at") or r.get("enrichment_failed")]

    if not rows:
        return {"total": 0, "enriched": 0, "failed": 0, "skipped": 0, "passthrough": 0}

    # Fast-path: very short content is already as compressed as it gets.
    # Skip the LLM, persist content as summary directly, save 10-15% of
    # calls without losing fidelity.
    passthrough = 0
    docs_layer = docs
    llm_rows = []
    for r in rows:
        content = (r.get("content") or "").strip()
        if len(content) <= SHORT_CONTENT_PASSTHROUGH and content:
            docs_layer.update(COLLECTION, r["_id"], {
                "summary": content,
                "enriched_at": _now_iso(),
                "enrichment_failed": False,
                "enrichment_passthrough": True,
            })
            passthrough += 1
        else:
            llm_rows.append(r)

    if not llm_rows:
        return {
            "total": len(rows),
            "enriched": 0,
            "failed": 0,
            "passthrough": passthrough,
            "batches": 0,
        }

    # Split into batches of N
    batches = [llm_rows[i:i + batch_size] for i in range(0, len(llm_rows), batch_size)]
    enriched = 0
    failed = 0
    lock = Lock()
    counter = {"done": 0}

    def _one_batch(batch: list[dict]) -> tuple[int, int]:
        try:
            results = enrich_batch(batch, model=model)
        except Exception as exc:  # noqa: BLE001
            logger.warning("enrich batch failed: %s", exc)
            results = [None] * len(batch)

        ok = 0
        bad = 0
        for d, e in zip(batch, results):
            if _apply_enrichment(d["_id"], e):
                ok += 1
            else:
                bad += 1
        with lock:
            counter["done"] += 1
            if progress_cb:
                progress_cb(counter["done"], len(batches), batch[0]["datetime"][:16])
        return ok, bad

    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="enrich") as ex:
        for ok, bad in ex.map(_one_batch, batches):
            enriched += ok
            failed += bad

    return {
        "total": len(rows),
        "batches": len(batches),
        "enriched": enriched,
        "failed": failed,
        "passthrough": passthrough,
    }


# --- helpers -------------------------------------------------------------


def _str(v, default: str = "") -> str:
    if v is None:
        return default
    return str(v).strip() or default


def _list(v, default: list) -> list:
    if isinstance(v, list):
        return [str(x) for x in v if x]
    return list(default)


def _float(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, f))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
