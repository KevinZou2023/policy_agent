"""Strict point-in-time external text/LLM baselines for PolicyGate.

This is a *migration* evaluator, not a claim to reproduce any source paper.
Every external method starts in CASH, emits only {buy, hold, sell}, maps that
to a long-only 0/1 target position, and is executed by the existing
``BacktestEngine`` with T+1 next-open ETF fills.  No external method reads a
PolicyGate verdict, gate, digestion state, already-priced flag, or price
confirmation feature.

The complete (and potentially expensive) run is intentionally explicit::

    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate policy-llm-311
    python codex_tmp/evaluate_external_method_baselines.py \\
      --methods all --allow-model-download --enable-llm

``--enable-llm`` is separate because Direct LLM, Policy-only FinMem, and
Policy-only FinAgent can
make thousands of paid API calls.  Without it, those two methods write their
required hold fallbacks and an ``llm_calls_disabled`` failure reason; such a
run is marked incomplete in ``run_metadata.json`` and must not be used in the
paper.  Likewise, a missing PLM raises by default rather than silently
substituting a lexical baseline.

Default source files contain policy *event* records.  The evaluator first
looks for original document text in ``--raw-docs`` JSONL files and otherwise
uses only the stored evidence snippets, tagged ``evidence_extract_fallback``
in every affected output.  This makes the present data limitation auditable
instead of mislabelling extracted snippets as raw policy text.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict, deque
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:  # Load local credentials without printing them; optional for smoke tests.
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except Exception:  # pragma: no cover - python-dotenv is optional
    pass

from tradingagents.backtest.data_feed import DataFeed
import tradingagents.backtest.engine as engine_module
import tradingagents.backtest.trade_calendar as calendar_module
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies.target_weight_series import TargetWeightSeries
from tradingagents import storage


TRAIN_START = "2023-01-01"
TRAIN_END = "2023-12-31"
TEST_START = "2025-01-01"
TEST_END = "2025-12-31"
FINAGENT_MEMORY_START = "2024-01-01"
FINAGENT_MEMORY_END = "2024-12-31"
BENCHMARK = "510300.SH"
TRADING_DAYS = 252
BOOTSTRAP_SEED = 20260712
BOOTSTRAP_BLOCK = 20
BOOTSTRAP_ITERATIONS = 5000
EPS = 1e-12

OUT_DIR = ROOT / "codex_tmp" / "aaai_external_baselines"
DEFAULT_EVENTS_2023_2024 = (
    ROOT
    / "codex_tmp"
    / "sensitive8_api_filter_2023_recrawl_v2_20260702"
    / "policy_events_2023_2025_sensitive8_api_filtered_all.jsonl"
)
DEFAULT_EVENTS_2025 = (
    ROOT
    / "codex_tmp"
    / "policy_2025_all_api_judge"
    / "policy_events_2025_all_api_judged_usable.jsonl"
)
DEFAULT_EXEC_WF_SELECTIONS = (
    ROOT
    / "codex_tmp"
    / "aaai_policy_gate_execution_wf_select"
    / "execution_wf_selected_params.csv"
)
LOCAL_MENGZI_FIN = Path(os.getenv("POLICY_EXTERNAL_PLM_DIR", "/mnt/d/models/mengzi-bert-base-fin"))
DEFAULT_PLM_MODEL = str(LOCAL_MENGZI_FIN) if LOCAL_MENGZI_FIN.exists() else "Langboat/mengzi-bert-base-fin"

# These are the five ETFs used by the strict PolicyGate PIT panel.
INDUSTRIES: dict[str, dict[str, str]] = {
    "auto": {"industry": "汽车", "ticker": "516110.SH", "etf_name": "汽车ETF"},
    "computer": {"industry": "计算机", "ticker": "512720.SH", "etf_name": "计算机ETF"},
    "medical": {"industry": "医药生物", "ticker": "512010.SH", "etf_name": "医疗ETF"},
    "securities": {"industry": "非银金融", "ticker": "512880.SH", "etf_name": "证券ETF"},
    "transport": {"industry": "交通运输", "ticker": "159666.SZ", "etf_name": "交通运输ETF"},
}
INDUSTRY_LOOKUP = {value["industry"]: key for key, value in INDUSTRIES.items()}

METHOD_ORDER = [
    "dictionary",
    "chinese_financial_plm",
    "direct_llm",
    "text_to_return",
    "policy_only_finmem",
    "policy_only_finagent",
]
METHOD_LABELS = {
    "dictionary": "Dictionary",
    "chinese_financial_plm": "Chinese Financial PLM",
    "direct_llm": "Direct LLM",
    "text_to_return": "Text-to-Return",
    "policy_only_finmem": "Policy-only FinMem",
    "policy_only_finagent": "Policy-only FinAgent",
    "policygate_fixed_from_cash": "PolicyGate Fixed from CASH",
    "policygate_exec_wf_from_cash": "PolicyGate Exec-WF from CASH",
}


@dataclasses.dataclass(frozen=True)
class PolicyDocument:
    """One policy-to-industry observation available in the PIT corpus."""

    document_id: str
    source_document_id: str
    event_id: str
    industry_key: str
    industry: str
    ticker: str
    etf_name: str
    published_at: str
    available_date: str
    decision_date: str
    text: str
    text_source: str
    direction_label: str | None
    source_file: str

    @property
    def cache_key(self) -> str:
        return f"{self.document_id}|{self.industry_key}"


@dataclasses.dataclass
class DocumentDecision:
    """Cached raw per-document decision before same-day aggregation."""

    document_id: str
    source_document_id: str
    industry_key: str
    industry: str
    ticker: str
    published_at: str
    available_date: str
    decision_date: str
    method: str
    raw_score: float
    raw_action: str
    final_action: str
    model_version: str
    failure_reason: str = ""
    raw_response: str = ""
    text_source: str = ""
    reflection: str = ""
    prompt_hash: str = ""

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class MethodRun:
    method: str
    document_decisions: list[DocumentDecision]
    daily_actions: list[dict[str, Any]]
    daily_returns: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    summary: dict[str, Any]
    industry_summary: list[dict[str, Any]]
    validation_rows: list[dict[str, Any]]
    complete_for_paper: bool


def sha1_text(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def normalise_action(value: str | None) -> str | None:
    if not value:
        return None
    candidate = str(value).strip().lower()
    aliases = {
        "buy": "buy", "long": "buy", "positive": "buy", "bullish": "buy", "买入": "buy", "看多": "buy",
        "hold": "hold", "neutral": "hold", "flat": "hold", "中性": "hold", "持有": "hold", "观望": "hold",
        "sell": "sell", "short": "sell", "negative": "sell", "bearish": "sell", "卖出": "sell", "看空": "sell",
    }
    return aliases.get(candidate)


def action_score(action: str) -> float:
    return {"buy": 1.0, "hold": 0.0, "sell": -1.0}[action]


def score_action(score: float) -> str:
    return "buy" if score > EPS else "sell" if score < -EPS else "hold"


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {
                key: json_cell(value) if isinstance(value, (list, dict, tuple)) else value
                for key, value in row.items()
            }
            writer.writerow(clean)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
    return out


def parse_timestamp(value: str) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            return datetime.combine(date.fromisoformat(text[:10]), time.min)
        except ValueError:
            return None


def iso_date(value: str) -> str:
    parsed = parse_timestamp(value)
    return parsed.date().isoformat() if parsed else str(value)[:10]


def text_from_row(row: dict[str, Any]) -> tuple[str, str]:
    """Extract document text while never consulting PolicyGate verdict fields."""

    for key in ("full_text", "raw_text", "document_text", "content_raw", "content", "body", "text"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), f"raw_document:{key}"
    title = row.get("title") or row.get("document_title") or ""
    evidence = row.get("evidence")
    if isinstance(evidence, list):
        evidence_text = "\n".join(str(item).strip() for item in evidence if str(item).strip())
    else:
        evidence_text = str(evidence or "").strip()
    joined = "\n".join(part for part in (str(title).strip(), evidence_text) if part)
    return joined, "evidence_extract_fallback" if joined else "missing_text"


def build_raw_text_index(paths: Sequence[Path]) -> dict[str, tuple[str, str]]:
    """Map source-document ids to original text from supplied JSONL documents."""

    result: dict[str, tuple[str, str]] = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"--raw-docs file does not exist: {path}")
        for row in read_jsonl(path):
            text, text_source = text_from_row(row)
            if not text or text_source == "evidence_extract_fallback":
                continue
            # The provided raw export uses ``policy_id``; it exactly matches
            # the PIT event corpus's ``source_doc_id``.
            for key in ("_id", "id", "doc_id", "document_id", "source_doc_id", "policy_id"):
                value = row.get(key)
                if value:
                    result[str(value)] = (text, f"raw_document:{path.name}")
    return result


def first_trading_day_on_or_after(days: Sequence[str], value: str, *, strict: bool = False) -> str | None:
    for day in days:
        if day > value if strict else day >= value:
            return day
    return None


def resolve_decision_date(published_at: str, calendar: Sequence[str]) -> tuple[str, str]:
    """Give a conservative close-time decision date from an observed timestamp.

    A timestamp on a trading day is usable only when it is no later than
    15:00 China time.  Missing intraday times and non-trading-day documents
    wait until the next trading-day close.  The engine then fills at the
    following available open, so no same-close execution is possible.
    """

    parsed = parse_timestamp(published_at)
    available = iso_date(published_at)
    if not parsed:
        decision = first_trading_day_on_or_after(calendar, available, strict=True)
        return available, decision or available
    if parsed.tzinfo is not None:
        try:
            from zoneinfo import ZoneInfo

            local = parsed.astimezone(ZoneInfo("Asia/Shanghai"))
        except Exception:  # pragma: no cover - stdlib zoneinfo normally exists
            local = parsed
    else:
        local = parsed
    local_day = local.date().isoformat()
    is_trading = local_day in set(calendar)
    on_time = is_trading and local.timetz().replace(tzinfo=None) <= time(15, 0)
    if on_time:
        return local_day, local_day
    decision = first_trading_day_on_or_after(calendar, local_day, strict=is_trading)
    return local_day, decision or local_day


def local_trading_days(start: str, end: str, exchange: str = "SSE") -> list[str]:
    """Use the frozen local calendar cache, avoiding live calendar refetches.

    This mirrors the execution-selected PolicyGate audit.  It is important for
    reproducibility: a backtest must not block on, or change with, a later
    vendor calendar response.
    """

    rows = storage.docs().find(
        calendar_module.COLLECTION,
        {
            "exchange": exchange,
            "cal_date": {"$gte": start.replace("-", ""), "$lte": end.replace("-", "")},
        },
        sort=[("cal_date", 1)],
    )
    days = [calendar_module._iso(str(row["cal_date"])) for row in rows if row.get("is_open") in (1, "1")]
    if days:
        return days
    # Last-resort deterministic fallback for installations without the cache.
    return calendar_module._weekday_range(start, end)


# BacktestEngine imported the original function at module import time; patching
# both bindings makes the strategy execution and pre-processing calendar match.
engine_module.trading_days = local_trading_days
calendar_module.trading_days = local_trading_days


def load_calendar(start: str = TRAIN_START, end: str = TEST_END) -> list[str]:
    days = local_trading_days(start, end, exchange="SSE")
    if not days:
        raise RuntimeError("No trading calendar available; BacktestEngine cannot be evaluated.")
    return sorted(str(day)[:10] for day in days)


def load_policy_documents(
    *,
    events_2023_2024: Path,
    events_2025: Path,
    raw_document_paths: Sequence[Path],
    calendar: Sequence[str],
) -> list[PolicyDocument]:
    """Read only text/date/industry identity from the existing PIT event corpus."""

    raw_text = build_raw_text_index(raw_document_paths)
    source_specs = ((events_2023_2024, {"2023", "2024"}), (events_2025, {"2025"}))
    docs: list[PolicyDocument] = []
    seen: set[tuple[str, str]] = set()
    for path, accepted_years in source_specs:
        if not path.exists():
            raise FileNotFoundError(f"PIT event file not found: {path}")
        for row in read_jsonl(path):
            published_at = str(row.get("pub_date") or row.get("publish_date") or row.get("date") or "")
            if iso_date(published_at)[:4] not in accepted_years:
                continue
            industry = str(row.get("industry") or "").strip()
            industry_key = INDUSTRY_LOOKUP.get(industry)
            if not industry_key:
                continue
            event_id = str(row.get("event_id") or row.get("id") or "")
            source_id = str(row.get("source_doc_id") or row.get("document_id") or event_id or "")
            # event_id is industry-specific in this corpus; keep the source id too.
            document_id = event_id or f"{source_id}|{industry_key}"
            dedupe_key = (document_id, industry_key)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            fallback_text, fallback_source = text_from_row(row)
            text, text_source = raw_text.get(source_id, (fallback_text, fallback_source))
            if not text:
                # Keep the document so its required hold fallback is auditable.
                text = ""
            available_date, decision_date = resolve_decision_date(published_at, calendar)
            meta = INDUSTRIES[industry_key]
            direction = normalise_action(row.get("direction"))
            direction_label = {"buy": "positive", "hold": "neutral", "sell": "negative"}.get(direction or "")
            docs.append(
                PolicyDocument(
                    document_id=document_id,
                    source_document_id=source_id,
                    event_id=event_id,
                    industry_key=industry_key,
                    industry=industry,
                    ticker=meta["ticker"],
                    etf_name=meta["etf_name"],
                    published_at=published_at,
                    available_date=available_date,
                    decision_date=decision_date,
                    text=text,
                    text_source=text_source,
                    direction_label=direction_label,
                    source_file=str(path),
                )
            )
    docs.sort(key=lambda doc: (doc.decision_date, doc.published_at, doc.industry_key, doc.document_id))
    if not docs:
        raise RuntimeError("No documents for the five declared industries were loaded.")
    return docs


def bundle_finagent_documents(documents: Sequence[PolicyDocument]) -> list[PolicyDocument]:
    """Combine all same-industry, same-decision-day policies for FinAgent.

    FinAgent's official unit of inference is one asset-day containing all
    intelligence available that day.  Bundling removes arbitrary within-day
    document order, cuts LLM calls, and still keeps industry memories fully
    isolated.  The bundle id hashes every constituent id/text so caches are
    invalidated whenever the underlying daily information changes.
    """

    grouped: dict[tuple[str, str], list[PolicyDocument]] = defaultdict(list)
    for doc in documents:
        grouped[(doc.industry_key, doc.decision_date)].append(doc)
    bundles: list[PolicyDocument] = []
    for (industry_key, decision_date), group in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        ordered = sorted(group, key=lambda item: (item.published_at, item.document_id))
        identity = "|".join(f"{item.document_id}:{sha1_text(item.text)}" for item in ordered)
        bundle_id = f"finagent_day_{industry_key}_{decision_date}_{sha1_text(identity)[:12]}"
        text = "\n\n".join(
            f"[当日政策{index}/{len(ordered)}；原文档ID={item.document_id}]\n{item.text}"
            for index, item in enumerate(ordered, 1)
        )
        source_ids = [item.source_document_id for item in ordered]
        text_sources = sorted({item.text_source for item in ordered})
        source_files = sorted({item.source_file for item in ordered})
        latest = max(ordered, key=lambda item: (item.published_at, item.document_id))
        meta = INDUSTRIES[industry_key]
        bundles.append(
            PolicyDocument(
                document_id=bundle_id,
                source_document_id=json_cell(source_ids),
                event_id=json_cell([item.event_id for item in ordered]),
                industry_key=industry_key,
                industry=meta["industry"],
                ticker=meta["ticker"],
                etf_name=meta["etf_name"],
                published_at=latest.published_at,
                available_date=max(item.available_date for item in ordered),
                decision_date=decision_date,
                text=text,
                text_source=f"daily_bundle:{'+'.join(text_sources)};documents={len(ordered)}",
                direction_label=None,
                source_file="|".join(source_files),
            )
        )
    return bundles


class DecisionCache:
    """Method-local cache preserving raw model output and failure reasons."""

    def __init__(self, output_dir: Path, method: str, *, shard: str = ""):
        suffix = f"_{shard}" if shard else ""
        self.path = output_dir / f"document_decisions_{method}{suffix}.jsonl"
        self.rows: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(self.path):
            key = str(row.get("cache_key") or "")
            if key:
                self.rows[key] = row

    def get(self, key: str, signature: str) -> DocumentDecision | None:
        row = self.rows.get(key)
        if not row or row.get("cache_signature") != signature:
            return None
        payload = {field.name: row.get(field.name, field.default) for field in dataclasses.fields(DocumentDecision)}
        try:
            return DocumentDecision(**payload)
        except TypeError:
            return None

    def put(self, key: str, signature: str, decision: DocumentDecision) -> None:
        self.rows[key] = {"cache_key": key, "cache_signature": signature, **decision.as_dict()}

    def flush(self) -> None:
        write_jsonl(self.path, [self.rows[key] for key in sorted(self.rows)])


class BaseMethod:
    name: str
    model_version: str

    def __init__(self, name: str, model_version: str, cache: DecisionCache):
        self.name = name
        self.model_version = model_version
        self.cache = cache

    @property
    def cache_signature(self) -> str:
        return sha1_text(f"{self.name}|{self.model_version}|v1")

    def score(self, doc: PolicyDocument) -> DocumentDecision:
        raise NotImplementedError

    def score_documents(self, documents: Sequence[PolicyDocument]) -> list[DocumentDecision]:
        decisions: list[DocumentDecision] = []
        for doc in documents:
            cached = self.cache.get(doc.cache_key, self.cache_signature)
            if cached is None:
                cached = self.score(doc)
                self.cache.put(doc.cache_key, self.cache_signature, cached)
            decisions.append(cached)
        self.cache.flush()
        return decisions

    def _decision(
        self,
        doc: PolicyDocument,
        *,
        raw_score: float,
        raw_action: str,
        final_action: str | None = None,
        failure_reason: str = "",
        raw_response: str = "",
        reflection: str = "",
        prompt_hash: str = "",
    ) -> DocumentDecision:
        final = final_action or raw_action
        return DocumentDecision(
            document_id=doc.document_id,
            source_document_id=doc.source_document_id,
            industry_key=doc.industry_key,
            industry=doc.industry,
            ticker=doc.ticker,
            published_at=doc.published_at,
            available_date=doc.available_date,
            decision_date=doc.decision_date,
            method=self.name,
            raw_score=float(raw_score),
            raw_action=raw_action,
            final_action=final,
            model_version=self.model_version,
            failure_reason=failure_reason,
            raw_response=raw_response,
            text_source=doc.text_source,
            reflection=reflection,
            prompt_hash=prompt_hash,
        )


class DictionaryPolicySentiment(BaseMethod):
    """Fixed Chinese financial support/restriction lexicon with local negation."""

    POSITIVE_TERMS = (
        "支持", "鼓励", "促进", "推动", "加快", "扩大", "提升", "补贴", "减税", "降费", "放宽", "优化",
        "发展", "建设", "培育", "投资", "融资", "增长", "改善", "利好", "扶持", "奖励", "专项资金",
        "试点", "规划", "落实", "扩大消费", "提振",
    )
    NEGATIVE_TERMS = (
        "限制", "整治", "处罚", "严查", "禁止", "叫停", "压减", "收紧", "下滑", "风险", "亏损", "下跌",
        "裁员", "关停", "退出", "不予", "不得", "暂停", "取消", "警示", "负面", "不利", "减产",
    )
    NEGATIONS = ("不", "未", "无", "非", "防止", "避免")

    def __init__(self, cache: DecisionCache):
        super().__init__("dictionary", "fixed_cn_financial_lexicon_v1", cache)

    @staticmethod
    def _count(text: str, term: str, direction: int) -> int:
        total = 0
        start = 0
        while True:
            index = text.find(term, start)
            if index < 0:
                break
            prefix = text[max(0, index - 3):index]
            total += -direction if any(neg in prefix for neg in DictionaryPolicySentiment.NEGATIONS) else direction
            start = index + len(term)
        return total

    def score(self, doc: PolicyDocument) -> DocumentDecision:
        if not doc.text:
            return self._decision(doc, raw_score=0.0, raw_action="hold", failure_reason="missing_text")
        score = sum(self._count(doc.text, term, 1) for term in self.POSITIVE_TERMS)
        score += sum(self._count(doc.text, term, -1) for term in self.NEGATIVE_TERMS)
        action = score_action(float(score))
        return self._decision(doc, raw_score=float(score), raw_action=action)


class EmbeddingProvider:
    """Frozen transformer encoder with a method-independent on-disk cache."""

    def __init__(
        self,
        *,
        output_dir: Path,
        model_name: str,
        allow_download: bool,
        batch_size: int,
        max_length: int,
    ):
        self.model_name = model_name
        self.allow_download = allow_download
        self.batch_size = batch_size
        self.max_length = max_length
        suffix = sha1_text(f"{model_name}|{max_length}")[:12]
        self.cache_path = output_dir / f"plm_embeddings_{suffix}.jsonl"
        self.cache: dict[str, list[float]] = {}
        self._dirty = False
        for row in read_jsonl(self.cache_path):
            if row.get("cache_key") and isinstance(row.get("embedding"), list):
                self.cache[str(row["cache_key"])] = [float(v) for v in row["embedding"]]
        self._tokenizer = None
        self._model = None
        self.version = model_name

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(
                "Chinese Financial PLM/Text-to-Return require torch and transformers. "
                "Activate policy-llm-311 or install the llm-admission extra."
            ) from exc
        kwargs = {"local_files_only": not self.allow_download}
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
            self._model = AutoModel.from_pretrained(self.model_name, **kwargs)
        except Exception as exc:  # noqa: BLE001
            policy = "allow downloads with --allow-model-download" if not self.allow_download else "check model access"
            raise RuntimeError(f"Could not load PLM {self.model_name}; {policy}.") from exc
        self._model.eval()
        if hasattr(self._model, "config"):
            commit = getattr(self._model.config, "_commit_hash", None)
            if commit:
                self.version = f"{self.model_name}@{commit}"
        self._torch = torch

    def embed(self, documents: Sequence[PolicyDocument]) -> dict[str, list[float]]:
        missing = [doc for doc in documents if doc.cache_key not in self.cache]
        if missing:
            self._load()
            assert self._tokenizer is not None and self._model is not None
            for offset in range(0, len(missing), self.batch_size):
                batch = missing[offset:offset + self.batch_size]
                texts = [doc.text or "[EMPTY POLICY TEXT]" for doc in batch]
                encoded = self._tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                with self._torch.no_grad():
                    output = self._model(**encoded)
                    vectors = output.last_hidden_state[:, 0, :].detach().cpu().float().numpy()
                for doc, vector in zip(batch, vectors):
                    norm = float((vector ** 2).sum() ** 0.5)
                    self.cache[doc.cache_key] = (vector / norm if norm > EPS else vector).tolist()
            # Inference calls may arrive one document at a time (the PLM
            # classifier and Ridge models need their own document cache).  Do
            # not rewrite a multi-megabyte embedding cache after every one;
            # callers flush once per method, atomically.
            self._dirty = True
        return {doc.cache_key: self.cache[doc.cache_key] for doc in documents}

    def flush(self) -> None:
        if not self._dirty:
            return
        target = self.cache_path
        temporary = target.with_name(target.name + ".tmp")
        write_jsonl(
            temporary,
            [
                {"cache_key": key, "model": self.version, "embedding": self.cache[key]}
                for key in sorted(self.cache)
            ],
        )
        temporary.replace(target)
        self._dirty = False


def _numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("This baseline needs numpy; activate the project environment.") from exc
    return np


def fit_softmax_linear(x: Any, y: Any, *, seed: int, epochs: int = 400, lr: float = 0.08, l2: float = 1e-3) -> tuple[Any, Any]:
    """Small deterministic 3-class linear head; the PLM encoder stays frozen."""

    np = _numpy()
    rng = np.random.default_rng(seed)
    n, features = x.shape
    weights = rng.normal(0.0, 0.01, size=(features, 3))
    bias = np.zeros(3, dtype=float)
    classes = np.eye(3)[y]
    for _ in range(epochs):
        logits = x @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        error = (probs - classes) / n
        weights -= lr * (x.T @ error + l2 * weights)
        bias -= lr * error.sum(axis=0)
    return weights, bias


class ChineseFinancialPLM(BaseMethod):
    """Mengzi-fin encoder + a 2023-only 3-way linear classification head."""

    CLASS_TO_INDEX = {"negative": 0, "neutral": 1, "positive": 2}
    INDEX_TO_ACTION = {0: "sell", 1: "hold", 2: "buy"}

    def __init__(
        self,
        *,
        cache: DecisionCache,
        output_dir: Path,
        embeddings: EmbeddingProvider,
        seed: int,
        retrain: bool,
    ):
        super().__init__("chinese_financial_plm", embeddings.model_name, cache)
        self.output_dir = output_dir
        self.embeddings = embeddings
        self.seed = seed
        self.retrain = retrain
        self.weights = None
        self.bias = None
        self.mean = None
        self.std = None

    @property
    def model_path(self) -> Path:
        return self.output_dir / "chinese_financial_plm_linear_head.npz"

    @property
    def metadata_path(self) -> Path:
        return self.output_dir / "chinese_financial_plm_training.json"

    @property
    def cache_signature(self) -> str:
        return sha1_text(f"{self.name}|{self.model_version}|linear_head_2023_v1")

    def prepare(self, training_docs: Sequence[PolicyDocument]) -> None:
        np = _numpy()
        usable = [doc for doc in training_docs if doc.direction_label in self.CLASS_TO_INDEX and doc.text]
        if not usable:
            raise RuntimeError("No 2023 positive/neutral/negative policy labels are available for the PLM head.")
        signature = sha1_text("|".join(f"{doc.cache_key}:{doc.direction_label}:{sha1_text(doc.text)}" for doc in usable))
        if self.model_path.exists() and self.metadata_path.exists() and not self.retrain:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if metadata.get("training_signature") == signature:
                loaded = np.load(self.model_path)
                self.weights, self.bias = loaded["weights"], loaded["bias"]
                self.mean, self.std = loaded["mean"], loaded["std"]
                self.model_version = str(metadata.get("model_version") or self.model_version)
                return
        vectors = self.embeddings.embed(usable)
        x = np.asarray([vectors[doc.cache_key] for doc in usable], dtype=float)
        y = np.asarray([self.CLASS_TO_INDEX[str(doc.direction_label)] for doc in usable], dtype=int)
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        standardized = (x - self.mean) / self.std
        self.weights, self.bias = fit_softmax_linear(standardized, y, seed=self.seed)
        self.model_version = f"{self.embeddings.version}+linear_head_2023"
        np.savez_compressed(self.model_path, weights=self.weights, bias=self.bias, mean=self.mean, std=self.std)
        write_json(
            self.metadata_path,
            {
                "method": METHOD_LABELS[self.name],
                "model_version": self.model_version,
                "encoder_frozen": True,
                "training_window": f"{TRAIN_START}..{TRAIN_END}",
                "label_source": "2023 PIT positive/neutral/negative direction labels only",
                "training_signature": signature,
                "training_examples": len(usable),
                "class_counts": dict(Counter(str(doc.direction_label) for doc in usable)),
                "seed": self.seed,
            },
        )

    def score(self, doc: PolicyDocument) -> DocumentDecision:
        if self.weights is None or self.bias is None or self.mean is None or self.std is None:
            raise RuntimeError("ChineseFinancialPLM.prepare must run before inference.")
        if not doc.text:
            return self._decision(doc, raw_score=0.0, raw_action="hold", failure_reason="missing_text")
        np = _numpy()
        vector = np.asarray(self.embeddings.embed([doc])[doc.cache_key], dtype=float)
        logits = ((vector - self.mean) / self.std) @ self.weights + self.bias
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        index = int(probs.argmax())
        action = self.INDEX_TO_ACTION[index]
        # Same-day aggregation receives the mandated categorical +/-1/0 score.
        return self._decision(doc, raw_score=action_score(action), raw_action=action, raw_response=json_cell({"probabilities": probs.tolist()}))

    def score_documents(self, documents: Sequence[PolicyDocument]) -> list[DocumentDecision]:
        # Batch all misses before the per-document classifier loop.  The
        # cached decisions below remain document-granular, while encoder
        # inference stays efficient on CPU-only hosts.
        self.embeddings.embed([doc for doc in documents if doc.text])
        try:
            return super().score_documents(documents)
        finally:
            self.embeddings.flush()


def fit_ridge(x: Any, y: Any, alpha: float) -> tuple[Any, Any, Any, Any]:
    np = _numpy()
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    z = (x - x_mean) / x_std
    matrix = z.T @ z + float(alpha) * np.eye(z.shape[1])
    coef = np.linalg.solve(matrix, z.T @ (y - y.mean()))
    # The fit is on standardized features, whose training mean is exactly zero.
    intercept = float(y.mean())
    return coef, np.asarray(intercept), x_mean, x_std


def ridge_predict(x: Any, coef: Any, intercept: Any, mean_: Any, std_: Any) -> Any:
    return ((x - mean_) / std_) @ coef + float(intercept)


def select_ridge_alpha(x: Any, y: Any, alphas: Sequence[float]) -> float:
    """Chronological 2023-only expanding-window selection by validation MSE."""

    np = _numpy()
    n = len(y)
    if n < 30:
        return float(alphas[0])
    split_points = sorted({max(10, n // 2), max(15, (2 * n) // 3)})
    scores: dict[float, list[float]] = {float(alpha): [] for alpha in alphas}
    for split in split_points:
        if split >= n - 2:
            continue
        validation_end = min(n, split + max(5, n // 6))
        for alpha in alphas:
            coef, intercept, mean_, std_ = fit_ridge(x[:split], y[:split], float(alpha))
            pred = ridge_predict(x[split:validation_end], coef, intercept, mean_, std_)
            scores[float(alpha)].append(float(np.mean((pred - y[split:validation_end]) ** 2)))
    return min(alphas, key=lambda alpha: (mean(scores[float(alpha)]) if scores[float(alpha)] else float("inf"), alpha))


class TextToReturn(BaseMethod):
    """Frozen PLM policy embeddings + a 2023-only Ridge forecast of 5d alpha."""

    def __init__(
        self,
        *,
        cache: DecisionCache,
        output_dir: Path,
        embeddings: EmbeddingProvider,
        seed: int,
        retrain: bool,
    ):
        super().__init__("text_to_return", embeddings.model_name, cache)
        self.output_dir = output_dir
        self.embeddings = embeddings
        self.seed = seed
        self.retrain = retrain
        self.coef = self.intercept = self.mean = self.std = None

    @property
    def model_path(self) -> Path:
        return self.output_dir / "text_to_return_ridge.npz"

    @property
    def metadata_path(self) -> Path:
        return self.output_dir / "text_to_return_training.json"

    @property
    def cache_signature(self) -> str:
        return sha1_text(f"{self.name}|{self.model_version}|ridge_5d_2023_v1")

    def prepare(self, training_docs: Sequence[PolicyDocument], closes: dict[str, dict[str, float]]) -> None:
        np = _numpy()
        benchmark = closes[BENCHMARK]
        dates_by_ticker = {ticker: sorted(values) for ticker, values in closes.items()}
        samples: list[tuple[PolicyDocument, float]] = []
        purge_cutoff: dict[str, str] = {}
        for ticker, dates in dates_by_ticker.items():
            if ticker == BENCHMARK or len(dates) < 6:
                continue
            train_dates = [day for day in dates if TRAIN_START <= day <= TRAIN_END]
            if len(train_dates) >= 5:
                purge_cutoff[ticker] = train_dates[-5]
        for doc in training_docs:
            if not doc.text or doc.ticker not in dates_by_ticker or doc.ticker not in purge_cutoff:
                continue
            if not (TRAIN_START <= doc.decision_date < purge_cutoff[doc.ticker]):
                continue
            dates = dates_by_ticker[doc.ticker]
            try:
                start_index = dates.index(doc.decision_date)
            except ValueError:
                continue
            future_index = start_index + 5
            if future_index >= len(dates):
                continue
            start_day, end_day = dates[start_index], dates[future_index]
            # The purge is a second boundary check: no label may cross into 2024.
            if end_day > TRAIN_END or start_day not in benchmark or end_day not in benchmark:
                continue
            sector_return = closes[doc.ticker][end_day] / closes[doc.ticker][start_day] - 1.0
            market_return = benchmark[end_day] / benchmark[start_day] - 1.0
            samples.append((doc, sector_return - market_return))
        if not samples:
            raise RuntimeError("Text-to-Return has no valid purged 2023 5-day return labels.")
        signature = sha1_text("|".join(f"{doc.cache_key}:{target:.12f}" for doc, target in samples))
        if self.model_path.exists() and self.metadata_path.exists() and not self.retrain:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if metadata.get("training_signature") == signature:
                loaded = np.load(self.model_path)
                self.coef, self.intercept = loaded["coef"], loaded["intercept"]
                self.mean, self.std = loaded["mean"], loaded["std"]
                self.model_version = str(metadata.get("model_version") or self.model_version)
                return
        docs = [doc for doc, _ in samples]
        vectors = self.embeddings.embed(docs)
        x = np.asarray([vectors[doc.cache_key] for doc in docs], dtype=float)
        y = np.asarray([target for _, target in samples], dtype=float)
        alpha = select_ridge_alpha(x, y, (0.01, 0.1, 1.0, 10.0, 100.0))
        self.coef, self.intercept, self.mean, self.std = fit_ridge(x, y, alpha)
        self.model_version = f"{self.embeddings.version}+ridge_h5_alpha{alpha:g}_2023"
        np.savez_compressed(
            self.model_path,
            coef=self.coef,
            intercept=self.intercept,
            mean=self.mean,
            std=self.std,
        )
        write_json(
            self.metadata_path,
            {
                "method": METHOD_LABELS[self.name],
                "model_version": self.model_version,
                "encoder_frozen": True,
                "features": "policy text embedding only",
                "target": "future 5-trading-day sector ETF return minus 510300.SH",
                "training_window": f"{TRAIN_START}..{TRAIN_END}",
                "purge": "last five 2023 trading days removed; no 2024/2025 return label used",
                "training_signature": signature,
                "training_examples": len(samples),
                "selected_alpha": alpha,
                "alpha_grid": [0.01, 0.1, 1.0, 10.0, 100.0],
                "selection": "chronological 2023-only expanding validation",
                "seed": self.seed,
            },
        )

    def score(self, doc: PolicyDocument) -> DocumentDecision:
        if any(value is None for value in (self.coef, self.intercept, self.mean, self.std)):
            raise RuntimeError("TextToReturn.prepare must run before inference.")
        if not doc.text:
            return self._decision(doc, raw_score=0.0, raw_action="hold", failure_reason="missing_text")
        np = _numpy()
        vector = np.asarray([self.embeddings.embed([doc])[doc.cache_key]], dtype=float)
        predicted = float(ridge_predict(vector, self.coef, self.intercept, self.mean, self.std)[0])
        action = score_action(predicted)
        return self._decision(doc, raw_score=predicted, raw_action=action)

    def score_documents(self, documents: Sequence[PolicyDocument]) -> list[DocumentDecision]:
        self.embeddings.embed([doc for doc in documents if doc.text])
        try:
            return super().score_documents(documents)
        finally:
            self.embeddings.flush()


class LLMCaller:
    """Small deterministic adapter for the project's configured LLM provider."""

    def __init__(
        self,
        *,
        enabled: bool,
        provider: str,
        model: str,
        base_url: str | None,
        timeout: int,
        max_output_tokens: int = 384,
    ):
        self.enabled = enabled
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_output_tokens = max(64, int(max_output_tokens))
        self._llm = None

    @property
    def version(self) -> str:
        return f"{self.provider}:{self.model};temperature=0;max_output_tokens={self.max_output_tokens}"

    def _load(self) -> None:
        if self._llm is not None:
            return
        from tradingagents.llm_clients.factory import create_llm_client

        llm = create_llm_client(
            self.provider,
            self.model,
            self.base_url,
            temperature=0,
            timeout=self.timeout,
            max_retries=2,
        ).get_llm()
        # Bound generation prevents a malformed local-model response from
        # monopolising a vLLM sequence and materially improves batch latency.
        self._llm = llm.bind(max_tokens=self.max_output_tokens)

    def invoke(self, prompt: str) -> tuple[str, str]:
        if not self.enabled:
            return "", "llm_calls_disabled"
        try:
            self._load()
            response = self._llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else response
            if isinstance(content, list):
                content = "".join(str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in content)
            return str(content), ""
        except Exception as exc:  # noqa: BLE001 - call failures must become hold
            return "", f"llm_call_failed:{type(exc).__name__}"


def parse_json_action(response: str) -> tuple[str | None, str]:
    """Accept exactly a JSON action object; return a useful failure audit code."""

    try:
        payload = json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", response, flags=re.S)
        if not match:
            return None, "invalid_json_response"
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None, "invalid_json_response"
    if not isinstance(payload, dict):
        return None, "invalid_json_shape"
    action = normalise_action(payload.get("action"))
    return action, "" if action else "invalid_action"


def parse_json_object(response: str) -> tuple[dict[str, Any] | None, str]:
    """Parse one JSON object while tolerating an enclosing Markdown fence."""

    text = str(response or "").strip()
    candidates = [text]
    first, last = text.find("{"), text.rfind("}")
    if first >= 0 and last > first:
        candidates.append(text[first:last + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload, ""
    return None, "invalid_json_response"


class DirectLLM(BaseMethod):
    def __init__(self, cache: DecisionCache, caller: LLMCaller):
        super().__init__("direct_llm", caller.version, cache)
        self.caller = caller

    @property
    def cache_signature(self) -> str:
        # Do not let a cost-safe disabled-LLM smoke cache suppress a later
        # paid full run with the identical model and prompt.
        return sha1_text(f"{self.name}|{self.model_version}|enabled={self.caller.enabled}|raw_policy_prompt_v1")

    @staticmethod
    def prompt(doc: PolicyDocument) -> str:
        return (
            "你是一个只读取当前原始政策文本的A股行业ETF交易决策器。\n"
            "不要使用任何未来价格、政策结构化标签、政策门控、已经定价判断或技术指标。\n"
            f"行业：{doc.industry}\nETF：{doc.etf_name}（{doc.ticker}）\n"
            "请只判断该文本对该行业ETF的方向，且仅返回严格JSON：\n"
            '{"action":"buy|hold|sell"}\n\n'
            f"政策原文：\n{doc.text}"
        )

    def score(self, doc: PolicyDocument) -> DocumentDecision:
        if not doc.text:
            return self._decision(doc, raw_score=0.0, raw_action="hold", failure_reason="missing_text")
        prompt = self.prompt(doc)
        response, failure = self.caller.invoke(prompt)
        if failure:
            return self._decision(doc, raw_score=0.0, raw_action="hold", failure_reason=failure, prompt_hash=sha1_text(prompt))
        action, parse_failure = parse_json_action(response)
        if action is None:
            return self._decision(
                doc, raw_score=0.0, raw_action="hold", failure_reason=parse_failure,
                raw_response=response, prompt_hash=sha1_text(prompt),
            )
        return self._decision(
            doc, raw_score=action_score(action), raw_action=action,
            raw_response=response, prompt_hash=sha1_text(prompt),
        )


def char_ngrams(value: str, n: int = 2) -> set[str]:
    compact = re.sub(r"\s+", "", value)
    return {compact[index:index + n] for index in range(max(0, len(compact) - n + 1))} or {compact}


def lexical_retrieve(query: str, memories: Sequence[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    q = char_ngrams(query)
    ranked: list[tuple[float, str, dict[str, Any]]] = []
    for memory in memories:
        terms = char_ngrams(str(memory.get("text") or memory.get("reflection") or ""))
        union = q | terms
        score = len(q & terms) / len(union) if union else 0.0
        ranked.append((score, str(memory.get("document_id") or ""), memory))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked[:limit]]


class PolicyOnlyFinMem(BaseMethod):
    """Policy/price-only migration of FinMem's layered memory workflow.

    It keeps short-term raw memories, medium-term reflections, long-term
    archived reflections, retrieval, a reflection call, and a separate LLM
    decision call.  The original repository's stock/news/fundamental feeds are
    deliberately not imported; this migration gets only policy text and
    historical closes up to the decision date.
    """

    def __init__(
        self,
        *,
        cache: DecisionCache,
        caller: LLMCaller,
        closes: dict[str, dict[str, float]],
        industry_workers: int = 1,
    ):
        super().__init__("policy_only_finmem", f"finmem_layered_policy_only|{caller.version}", cache)
        self.caller = caller
        self.closes = closes
        self.industry_workers = max(1, int(industry_workers))
        self.short: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=5))
        self.medium: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=20))
        self.long: dict[str, list[dict[str, Any]]] = defaultdict(list)

    @property
    def cache_signature(self) -> str:
        return sha1_text(f"{self.name}|{self.model_version}|enabled={self.caller.enabled}|layered_memory_policy_price_v1")

    def price_context(self, doc: PolicyDocument) -> str:
        series = self.closes.get(doc.ticker, {})
        dates = [day for day in sorted(series) if day <= doc.decision_date]
        if not dates:
            return "No historical ETF close is available before this decision date."
        window = dates[-6:]
        closes = [series[day] for day in window]
        r1 = closes[-1] / closes[-2] - 1.0 if len(closes) >= 2 and closes[-2] else 0.0
        r5 = closes[-1] / closes[0] - 1.0 if len(closes) >= 6 and closes[0] else 0.0
        return f"截至{window[-1]}的历史收盘价：{list(zip(window, [round(x, 4) for x in closes]))}；1日收益={r1:.4%}；5日收益={r5:.4%}。"

    def _memory_context(self, doc: PolicyDocument) -> str:
        short = list(self.short[doc.industry_key])
        historical = list(self.medium[doc.industry_key]) + self.long[doc.industry_key]
        retrieved = lexical_retrieve(doc.text, historical, limit=3)
        parts = []
        if short:
            parts.append("短期记忆：" + " | ".join(str(item.get("text", ""))[:240] for item in short))
        if retrieved:
            parts.append("检索到的中长期反思：" + " | ".join(str(item.get("reflection", ""))[:300] for item in retrieved))
        return "\n".join(parts) or "没有可检索的既往记忆。"

    def _append_memory(self, doc: PolicyDocument, reflection: str) -> None:
        raw = {"document_id": doc.document_id, "date": doc.decision_date, "text": doc.text[:1200]}
        medium = {"document_id": doc.document_id, "date": doc.decision_date, "text": doc.text[:300], "reflection": reflection[:800]}
        self.short[doc.industry_key].append(raw)
        self.medium[doc.industry_key].append(medium)
        # Promotion on a fixed cadence retains long memory without a policy gate.
        if len(self.medium[doc.industry_key]) == self.medium[doc.industry_key].maxlen:
            self.long[doc.industry_key].append(self.medium[doc.industry_key][0])

    def _reflection_prompt(self, doc: PolicyDocument, memory_context: str, price_context: str) -> str:
        return (
            "你是FinMem的反思模块。只能使用给出的政策文本、分层记忆和截至当日历史ETF价格。"
            "不要使用未来价格、新闻、基本面、政策门控、already-priced或价格确认规则。"
            "用不超过120字中文总结当前政策与记忆的可交易含义，不要给出buy/hold/sell。\n"
            f"行业：{doc.industry}；ETF：{doc.etf_name}\n当前政策：{doc.text}\n{memory_context}\n{price_context}"
        )

    def _decision_prompt(self, doc: PolicyDocument, memory_context: str, price_context: str, reflection: str) -> str:
        return (
            "你是FinMem的决策模块。基于当前政策、分层检索记忆、反思和截至当日历史ETF价格，"
            "为该行业ETF生成一个长仓交易动作。不要使用未来信息、PolicyGate字段或任何门控/消化/价格确认模块。"
            "仅返回严格JSON：{\"action\":\"buy|hold|sell\"}\n"
            f"行业：{doc.industry}\nETF：{doc.etf_name}（{doc.ticker}）\n"
            f"当前政策：{doc.text}\n{memory_context}\n反思：{reflection}\n{price_context}"
        )

    def score(self, doc: PolicyDocument) -> DocumentDecision:
        if not doc.text:
            self._append_memory(doc, "缺少政策文本，未形成反思。")
            return self._decision(doc, raw_score=0.0, raw_action="hold", failure_reason="missing_text")
        memory_context = self._memory_context(doc)
        price_context = self.price_context(doc)
        reflection_prompt = self._reflection_prompt(doc, memory_context, price_context)
        reflection, failure = self.caller.invoke(reflection_prompt)
        if failure:
            self._append_memory(doc, "反思调用失败。")
            return self._decision(
                doc, raw_score=0.0, raw_action="hold", failure_reason=failure,
                prompt_hash=sha1_text(reflection_prompt),
            )
        decision_prompt = self._decision_prompt(doc, memory_context, price_context, reflection)
        response, failure = self.caller.invoke(decision_prompt)
        self._append_memory(doc, reflection)
        if failure:
            return self._decision(
                doc, raw_score=0.0, raw_action="hold", failure_reason=failure,
                reflection=reflection, prompt_hash=sha1_text(decision_prompt),
            )
        action, parse_failure = parse_json_action(response)
        if action is None:
            return self._decision(
                doc, raw_score=0.0, raw_action="hold", failure_reason=parse_failure,
                raw_response=response, reflection=reflection, prompt_hash=sha1_text(decision_prompt),
            )
        return self._decision(
            doc, raw_score=action_score(action), raw_action=action,
            raw_response=response, reflection=reflection, prompt_hash=sha1_text(decision_prompt),
        )

    def _score_one_industry(self, documents: Sequence[PolicyDocument]) -> list[DocumentDecision]:
        """Replay a single industry's events in chronological order.

        FinMem memories are indexed by industry, so this is the only ordering
        constraint.  Separate industry chains can safely run concurrently:
        they have disjoint text memories, price series, and target ETFs.
        """
        decisions: list[DocumentDecision] = []
        for doc in documents:
            cached = self.cache.get(doc.cache_key, self.cache_signature)
            if cached is None:
                cached = self.score(doc)
                self.cache.put(doc.cache_key, self.cache_signature, cached)
            else:
                self._append_memory(doc, cached.reflection or "来自缓存的FinMem反思。")
            decisions.append(cached)
        return decisions

    def _worker(self) -> "PolicyOnlyFinMem":
        """Create an isolated per-industry memory/client chain for a thread."""

        worker_caller = LLMCaller(
            enabled=self.caller.enabled,
            provider=self.caller.provider,
            model=self.caller.model,
            base_url=self.caller.base_url,
            timeout=self.caller.timeout,
            max_output_tokens=self.caller.max_output_tokens,
        )
        # Each worker owns its in-memory cache while running.  The parent
        # merges them and performs the single atomic method cache write.
        worker_cache = DecisionCache(self.cache.path.parent, self.name)
        return PolicyOnlyFinMem(
            cache=worker_cache,
            caller=worker_caller,
            closes=self.closes,
            industry_workers=1,
        )

    def score_documents(self, documents: Sequence[PolicyDocument]) -> list[DocumentDecision]:
        """Replay 2023--2025, sequential per industry and optionally parallel across industries."""

        grouped: dict[str, list[PolicyDocument]] = defaultdict(list)
        for doc in documents:
            grouped[doc.industry_key].append(doc)
        groups = [grouped[key] for key in sorted(grouped)]
        if self.industry_workers == 1 or len(groups) <= 1:
            decisions = self._score_one_industry(documents)
        else:
            def run_group(group: Sequence[PolicyDocument]) -> tuple[list[DocumentDecision], dict[str, dict[str, Any]]]:
                worker = self._worker()
                return worker._score_one_industry(group), worker.cache.rows

            decisions = []
            with ThreadPoolExecutor(max_workers=min(self.industry_workers, len(groups))) as executor:
                for group_decisions, cache_rows in executor.map(run_group, groups):
                    decisions.extend(group_decisions)
                    self.cache.rows.update(cache_rows)
            # Callers do not rely on global chronology, but retaining it makes
            # the audit JSONL deterministic and easy to inspect.
            decisions.sort(key=lambda item: (item.decision_date, item.published_at, item.industry_key, item.document_id))
        self.cache.flush()
        return decisions


class PolicyOnlyFinAgent(BaseMethod):
    """Point-in-time, policy-only migration of FinAgent's decision workflow.

    The official FinAgent pipeline combines market-intelligence memory,
    retrieved low/high-level reflections, technical tools, and a final LLM
    decision.  This adapter keeps those stages but restricts the information
    set to policy text and historical ETF/benchmark closes.  It builds memory
    from 2024 and reports decisions only in 2025.

    This is online memory, not model fitting: prompts and rules are frozen.
    A past decision outcome enters high-level memory only after its complete
    20-trading-day outcome window has elapsed, which prevents label leakage.
    """

    MEMORY_START = FINAGENT_MEMORY_START
    REPORT_START = TEST_START
    OUTCOME_HORIZONS = (1, 5, 20)

    def __init__(
        self,
        *,
        cache: DecisionCache,
        caller: LLMCaller,
        closes: dict[str, dict[str, float]],
        industry_workers: int = 1,
    ):
        super().__init__("policy_only_finagent", f"finagent_policy_only_pit_2024_memory|{caller.version}", cache)
        self.caller = caller
        self.closes = closes
        self.industry_workers = max(1, int(industry_workers))
        self.market_memory: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.low_memory: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.high_memory: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.pending_outcomes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.price_dates = {ticker: sorted(series) for ticker, series in closes.items()}

    @property
    def cache_signature(self) -> str:
        return sha1_text(
            f"{self.name}|{self.model_version}|enabled={self.caller.enabled}|"
            "market_low_high_tool_decision_v2|daily_industry_bundle|memory=2024|report=2025|matured_h20"
        )

    @staticmethod
    def _ema(values: Sequence[float], span: int) -> float:
        if not values:
            return 0.0
        alpha = 2.0 / (span + 1.0)
        result = float(values[0])
        for value in values[1:]:
            result = alpha * float(value) + (1.0 - alpha) * result
        return result

    @staticmethod
    def _return(values: Sequence[float], horizon: int) -> float | None:
        if len(values) <= horizon or not values[-horizon - 1]:
            return None
        return float(values[-1]) / float(values[-horizon - 1]) - 1.0

    def technical_context(self, doc: PolicyDocument) -> str:
        """Serialize the official chart/tool role using only PIT close data."""

        series = self.closes.get(doc.ticker, {})
        dates = [day for day in self.price_dates.get(doc.ticker, []) if day <= doc.decision_date]
        if not dates:
            return "没有截至决策日可用的ETF历史收盘数据。"
        dates = dates[-120:]
        values = [series[day] for day in dates]
        returns = {h: self._return(values, h) for h in (1, 5, 20, 60)}
        ma5 = mean(values[-5:]) if len(values) >= 5 else mean(values)
        ma20 = mean(values[-20:]) if len(values) >= 20 else mean(values)
        ma60 = mean(values[-60:]) if len(values) >= 60 else mean(values)
        ema12, ema26 = self._ema(values, 12), self._ema(values, 26)
        macd = ema12 - ema26
        macd_history: list[float] = []
        for end in range(1, len(values) + 1):
            prefix = values[:end]
            macd_history.append(self._ema(prefix, 12) - self._ema(prefix, 26))
        signal = self._ema(macd_history, 9)
        changes = [values[index] / values[index - 1] - 1.0 for index in range(1, len(values)) if values[index - 1]]
        recent_changes = changes[-14:]
        gains = sum(max(value, 0.0) for value in recent_changes) / len(recent_changes) if recent_changes else 0.0
        losses = sum(max(-value, 0.0) for value in recent_changes) / len(recent_changes) if recent_changes else 0.0
        rsi = 100.0 if losses <= EPS and gains > EPS else 50.0 if losses <= EPS else 100.0 - 100.0 / (1.0 + gains / losses)
        window20 = values[-20:]
        sigma20 = stdev(window20) if len(window20) >= 2 else 0.0
        bollinger_z = (values[-1] - mean(window20)) / sigma20 if sigma20 > EPS else 0.0
        volatility20 = stdev(changes[-20:]) * math.sqrt(TRADING_DAYS) if len(changes[-20:]) >= 2 else 0.0

        def pct(value: float | None) -> str:
            return "NA" if value is None else f"{value:.2%}"

        return (
            f"数据截至{dates[-1]}，收盘={values[-1]:.4f}；"
            f"收益率(1/5/20/60日)={pct(returns[1])}/{pct(returns[5])}/{pct(returns[20])}/{pct(returns[60])}；"
            f"价格相对MA5/20/60={(values[-1] / ma5 - 1.0):.2%}/"
            f"{(values[-1] / ma20 - 1.0):.2%}/{(values[-1] / ma60 - 1.0):.2%}；"
            f"MACD差值={macd - signal:.5f}；RSI14={rsi:.1f}；Bollinger z={bollinger_z:.2f}；"
            f"20日年化波动={volatility20:.2%}。"
        )

    def _forward_return(self, ticker: str, start_date: str, horizon: int, as_of: str) -> float | None:
        dates = self.price_dates.get(ticker, [])
        eligible = [index for index, day in enumerate(dates) if day <= start_date]
        if not eligible:
            return None
        start_index = eligible[-1]
        end_index = start_index + horizon
        if end_index >= len(dates) or dates[end_index] > as_of:
            return None
        start_value = self.closes[ticker].get(dates[start_index])
        end_value = self.closes[ticker].get(dates[end_index])
        if not start_value or end_value is None:
            return None
        return end_value / start_value - 1.0

    def _mature_outcomes(self, industry_key: str, as_of: str) -> None:
        """Move only fully elapsed outcomes into high-level reflection memory."""

        remaining: list[dict[str, Any]] = []
        for item in self.pending_outcomes[industry_key]:
            sector20 = self._forward_return(item["ticker"], item["date"], 20, as_of)
            benchmark20 = self._forward_return(BENCHMARK, item["date"], 20, as_of)
            if sector20 is None or benchmark20 is None:
                remaining.append(item)
                continue
            outcome: dict[str, Any] = {}
            for horizon in self.OUTCOME_HORIZONS:
                sector = self._forward_return(item["ticker"], item["date"], horizon, as_of)
                benchmark = self._forward_return(BENCHMARK, item["date"], horizon, as_of)
                if sector is not None and benchmark is not None:
                    outcome[f"sector_return_{horizon}d"] = sector
                    outcome[f"excess_return_{horizon}d"] = sector - benchmark
            signed20 = float(outcome.get("excess_return_20d", 0.0)) * action_score(item["action"])
            outcome["decision_correct_20d"] = signed20 > 0.0 if item["action"] != "hold" else abs(float(outcome.get("excess_return_20d", 0.0))) < 0.01
            text = (
                f"历史政策：{item['text'][:500]}；当时动作={item['action']}；"
                + "；".join(
                    f"{key}={value:.2%}" if isinstance(value, float) else f"{key}={value}"
                    for key, value in outcome.items()
                )
            )
            self.high_memory[industry_key].append(
                {
                    "document_id": item["document_id"],
                    "date": item["date"],
                    "text": text,
                    "reflection": item.get("high_level_reflection", ""),
                    "outcome": outcome,
                }
            )
        self.pending_outcomes[industry_key] = remaining

    @staticmethod
    def _render_memories(title: str, memories: Sequence[dict[str, Any]], limit: int = 3) -> str:
        if not memories:
            return f"{title}：无。"
        rendered = []
        for memory in memories[:limit]:
            body = str(memory.get("reflection") or memory.get("text") or "")[:700]
            rendered.append(f"[{memory.get('date', '')}/{memory.get('document_id', '')}] {body}")
        return title + "：\n" + "\n".join(rendered)

    def _retrieval_context(self, doc: PolicyDocument) -> tuple[str, dict[str, list[str]]]:
        market = lexical_retrieve(doc.text, self.market_memory[doc.industry_key], limit=3)
        low = lexical_retrieve(doc.text, self.low_memory[doc.industry_key], limit=3)
        high = lexical_retrieve(doc.text, self.high_memory[doc.industry_key], limit=3)
        context = "\n".join(
            (
                self._render_memories("相似市场信息记忆", market),
                self._render_memories("相似低层反思", low),
                self._render_memories("已到期的历史决策与结果", high),
            )
        )
        ids = {
            "market": [str(item.get("document_id") or "") for item in market],
            "low": [str(item.get("document_id") or "") for item in low],
            "high": [str(item.get("document_id") or "") for item in high],
        }
        return context, ids

    def _analysis_prompt(self, doc: PolicyDocument, retrieval: str, technical: str) -> str:
        return (
            "你是FinAgent的市场信息与低层反思模块。只能使用当前政策、检索到的历史记忆，"
            "以及截至决策日已经发生的价格信息。严禁使用当前事件之后的收益、FinPolicy/Teacher输出、"
            "政策方向标签、门控、消化状态、already-priced或价格确认字段。\n"
            "请输出严格JSON，五个字段均为简短中文字符串：\n"
            '{"market_summary":"...","retrieval_query":"...","short_term":"...",'
            '"medium_term":"...","long_term":"..."}\n'
            f"行业：{doc.industry}；ETF：{doc.etf_name}（{doc.ticker}）\n"
            f"当前政策：\n{doc.text[:6000]}\n"
            f"截至当日的技术工具输出：{technical}\n{retrieval}"
        )

    def _decision_prompt(
        self,
        doc: PolicyDocument,
        analysis: dict[str, Any],
        retrieval: str,
        technical: str,
    ) -> str:
        return (
            "你是FinAgent的高层反思与最终交易模块。根据当前政策、低层多周期反思、技术工具输出，"
            "以及只有在完整观察窗结束后才进入记忆的历史决策结果，决定该行业ETF的动作。"
            "不要使用未来信息或任何FinPolicy/Teacher字段。\n"
            "请输出严格JSON："
            '{"high_level_reflection":"从过去成功/失败中得到的简短修正",'
            '"reasoning":"本次决策理由","action":"buy|hold|sell"}\n'
            f"行业：{doc.industry}；ETF：{doc.etf_name}（{doc.ticker}）\n"
            f"当前政策：{doc.text[:5000]}\n"
            f"市场信息摘要：{analysis.get('market_summary', '')}\n"
            f"短/中/长期反思：{analysis.get('short_term', '')} / "
            f"{analysis.get('medium_term', '')} / {analysis.get('long_term', '')}\n"
            f"技术工具：{technical}\n{retrieval}"
        )

    def _append_memory(self, doc: PolicyDocument, decision: DocumentDecision) -> None:
        try:
            artifact = json.loads(decision.reflection) if decision.reflection else {}
        except json.JSONDecodeError:
            artifact = {}
        analysis = artifact.get("analysis") if isinstance(artifact.get("analysis"), dict) else {}
        market_summary = str(analysis.get("market_summary") or doc.text[:800])
        low_reflection = " / ".join(
            str(analysis.get(key) or "") for key in ("short_term", "medium_term", "long_term")
        ).strip(" / ")
        high_reflection = str(artifact.get("high_level_reflection") or "")
        self.market_memory[doc.industry_key].append(
            {"document_id": doc.document_id, "date": doc.decision_date, "text": doc.text[:1200], "reflection": market_summary}
        )
        self.low_memory[doc.industry_key].append(
            {"document_id": doc.document_id, "date": doc.decision_date, "text": doc.text[:800], "reflection": low_reflection}
        )
        self.pending_outcomes[doc.industry_key].append(
            {
                "document_id": doc.document_id,
                "date": doc.decision_date,
                "ticker": doc.ticker,
                "text": doc.text[:1000],
                "action": decision.raw_action,
                "high_level_reflection": high_reflection,
            }
        )

    def score(self, doc: PolicyDocument) -> DocumentDecision:
        self._mature_outcomes(doc.industry_key, doc.decision_date)
        if not doc.text:
            decision = self._decision(doc, raw_score=0.0, raw_action="hold", failure_reason="missing_text")
            self._append_memory(doc, decision)
            return decision
        retrieval, retrieved_ids = self._retrieval_context(doc)
        technical = self.technical_context(doc)
        analysis_prompt = self._analysis_prompt(doc, retrieval, technical)
        analysis_response, failure = self.caller.invoke(analysis_prompt)
        if failure:
            artifact = json_cell({"phase": "warmup_2024" if doc.decision_date < self.REPORT_START else "oos_2025", "retrieved_ids": retrieved_ids})
            decision = self._decision(
                doc, raw_score=0.0, raw_action="hold", failure_reason=failure,
                reflection=artifact, prompt_hash=sha1_text(analysis_prompt),
            )
            self._append_memory(doc, decision)
            return decision
        analysis, parse_failure = parse_json_object(analysis_response)
        if analysis is None:
            artifact = json_cell({"phase": "warmup_2024" if doc.decision_date < self.REPORT_START else "oos_2025", "retrieved_ids": retrieved_ids})
            decision = self._decision(
                doc, raw_score=0.0, raw_action="hold", failure_reason=f"analysis_{parse_failure}",
                raw_response=analysis_response, reflection=artifact, prompt_hash=sha1_text(analysis_prompt),
            )
            self._append_memory(doc, decision)
            return decision
        decision_prompt = self._decision_prompt(doc, analysis, retrieval, technical)
        response, failure = self.caller.invoke(decision_prompt)
        response_payload, parse_failure = parse_json_object(response) if not failure else (None, "")
        action = normalise_action(response_payload.get("action")) if response_payload else None
        artifact = json_cell(
            {
                "phase": "warmup_2024" if doc.decision_date < self.REPORT_START else "oos_2025",
                "analysis": analysis,
                "high_level_reflection": str((response_payload or {}).get("high_level_reflection") or ""),
                "reasoning": str((response_payload or {}).get("reasoning") or ""),
                "retrieved_ids": retrieved_ids,
                "matured_high_memory_count": len(self.high_memory[doc.industry_key]),
            }
        )
        if failure or action is None:
            decision = self._decision(
                doc, raw_score=0.0, raw_action="hold", failure_reason=failure or parse_failure or "invalid_action",
                raw_response=response, reflection=artifact,
                prompt_hash=sha1_text(analysis_prompt + "\n" + decision_prompt),
            )
        else:
            decision = self._decision(
                doc, raw_score=action_score(action), raw_action=action, raw_response=response,
                reflection=artifact, prompt_hash=sha1_text(analysis_prompt + "\n" + decision_prompt),
            )
        self._append_memory(doc, decision)
        return decision

    def _score_one_industry(self, documents: Sequence[PolicyDocument]) -> list[DocumentDecision]:
        decisions: list[DocumentDecision] = []
        for doc in sorted(documents, key=lambda item: (item.decision_date, item.published_at, item.document_id)):
            self._mature_outcomes(doc.industry_key, doc.decision_date)
            cached = self.cache.get(doc.cache_key, self.cache_signature)
            if cached is None:
                cached = self.score(doc)
                self.cache.put(doc.cache_key, self.cache_signature, cached)
            else:
                self._append_memory(doc, cached)
            decisions.append(cached)
            if len(decisions) % 10 == 0:
                # A sector chain can run for hundreds of model calls.  Its
                # unique shard makes frequent crash-safe checkpoints safe
                # even while the other four sectors write concurrently.
                self.cache.flush()
        return decisions

    def _worker(self, industry_key: str) -> "PolicyOnlyFinAgent":
        worker_caller = LLMCaller(
            enabled=self.caller.enabled,
            provider=self.caller.provider,
            model=self.caller.model,
            base_url=self.caller.base_url,
            timeout=self.caller.timeout,
            max_output_tokens=self.caller.max_output_tokens,
        )
        worker_cache = DecisionCache(self.cache.path.parent, self.name, shard=industry_key)
        # Reuse a completed consolidated cache when present, while retaining
        # any newer rows from an interrupted per-industry shard.
        consolidated = dict(self.cache.rows)
        consolidated.update(worker_cache.rows)
        worker_cache.rows = consolidated
        return PolicyOnlyFinAgent(
            cache=worker_cache,
            caller=worker_caller,
            closes=self.closes,
            industry_workers=1,
        )

    def score_documents(self, documents: Sequence[PolicyDocument]) -> list[DocumentDecision]:
        replay = [doc for doc in documents if self.MEMORY_START <= doc.decision_date <= TEST_END]
        grouped: dict[str, list[PolicyDocument]] = defaultdict(list)
        for doc in replay:
            grouped[doc.industry_key].append(doc)
        groups = [grouped[key] for key in sorted(grouped)]
        if self.industry_workers == 1 or len(groups) <= 1:
            decisions = self._score_one_industry(replay)
        else:
            def run_group(group: Sequence[PolicyDocument]) -> tuple[list[DocumentDecision], dict[str, dict[str, Any]]]:
                worker = self._worker(group[0].industry_key)
                return worker._score_one_industry(group), worker.cache.rows

            decisions = []
            with ThreadPoolExecutor(max_workers=min(self.industry_workers, len(groups))) as executor:
                for group_decisions, cache_rows in executor.map(run_group, groups):
                    decisions.extend(group_decisions)
                    self.cache.rows.update(cache_rows)
            decisions.sort(key=lambda item: (item.decision_date, item.published_at, item.industry_key, item.document_id))
        self.cache.flush()
        return decisions


def load_closes(tickers: Sequence[str], *, start: str = TRAIN_START, end: str = "2026-01-15") -> dict[str, dict[str, float]]:
    feed = DataFeed(list(dict.fromkeys(tickers)), start, end)
    feed.preload()
    result: dict[str, dict[str, float]] = {}
    for ticker in tickers:
        values: dict[str, float] = {}
        for day, bar in feed._bars.get(ticker, {}).items():  # DataFeed has no public series iterator.
            close = bar.get("close")
            if close is not None:
                values[str(day)[:10]] = float(close)
        if not values:
            raise RuntimeError(f"No price data for {ticker}; cannot run a shared BacktestEngine experiment.")
        result[ticker] = values
    return result


def make_daily_actions(
    *,
    method: str,
    decisions: Sequence[DocumentDecision],
    calendar: Sequence[str],
) -> list[dict[str, Any]]:
    decisions_by_day: dict[tuple[str, str], list[DocumentDecision]] = defaultdict(list)
    for decision in decisions:
        if TEST_START <= decision.decision_date <= TEST_END:
            decisions_by_day[(decision.industry_key, decision.decision_date)].append(decision)
    test_days = [day for day in calendar if TEST_START <= day <= TEST_END]
    rows: list[dict[str, Any]] = []
    for industry_key, meta in INDUSTRIES.items():
        target = 0.0  # every method starts the strict OOS period in CASH
        for day in test_days:
            day_decisions = sorted(decisions_by_day.get((industry_key, day), []), key=lambda item: item.document_id)
            if day_decisions:
                mean_score = mean(decision.raw_score for decision in day_decisions)
                action = score_action(mean_score)
                if action == "buy":
                    target = 1.0
                elif action == "sell":
                    target = 0.0
                failure_reasons = sorted({reason for reason in (item.failure_reason for item in day_decisions) if reason})
                raw_actions = [item.raw_action for item in day_decisions]
                raw_scores = [item.raw_score for item in day_decisions]
                doc_ids = [item.document_id for item in day_decisions]
                source_doc_ids = [item.source_document_id for item in day_decisions]
                model_versions = sorted({item.model_version for item in day_decisions})
                text_sources = sorted({item.text_source for item in day_decisions})
            else:
                mean_score = 0.0
                action = "hold"
                failure_reasons, raw_actions, raw_scores, doc_ids, source_doc_ids, model_versions, text_sources = [], [], [], [], [], [], []
            rows.append(
                {
                    "date": day,
                    "decision_date": day,
                    "method": method,
                    "industry_key": industry_key,
                    "industry": meta["industry"],
                    "ticker": meta["ticker"],
                    "etf_name": meta["etf_name"],
                    "event_count": len(day_decisions),
                    "document_id": doc_ids[0] if len(doc_ids) == 1 else "",
                    "document_ids": doc_ids,
                    "source_document_ids": source_doc_ids,
                    "raw_scores": raw_scores,
                    "raw_actions": raw_actions,
                    "mean_raw_score": mean_score if day_decisions else "",
                    "final_action": action,
                    "target_weight": target,
                    "model_versions": model_versions,
                    "text_sources": text_sources,
                    "failure_reason": "|".join(failure_reasons),
                    "no_policy_day": not bool(day_decisions),
                }
            )
    return rows


def weights_from_actions(rows: Sequence[dict[str, Any]], industry_key: str) -> dict[str, float]:
    weights = {
        str(row["date"]): float(row["target_weight"])
        for row in rows
        if row["industry_key"] == industry_key
    }
    if any(weight < -EPS or weight > 1.0 + EPS for weight in weights.values()):
        raise AssertionError(f"{industry_key} has a target weight outside [0, 1].")
    return weights


def daily_equity_returns(equity_curve: Sequence[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    returns: dict[str, float] = {}
    exposure: dict[str, float] = {}
    previous: float | None = None
    for row in equity_curve:
        day = str(row["date"])[:10]
        equity = float(row["equity"])
        if previous is not None and previous > 0:
            returns[day] = equity / previous - 1.0
        previous = equity
        cash = float(row.get("cash") or 0.0)
        exposure[day] = max(0.0, min(1.0, 1.0 - cash / equity)) if equity > 0 else 0.0
    return returns, exposure


def equity_curves_from_returns(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Materialise every industry and basket equity curve from saved returns."""

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["scope"]), str(row["industry_key"]), str(row.get("period") or "2025"))].append(row)
    curves: list[dict[str, Any]] = []
    for (scope, industry_key, period), values in sorted(grouped.items()):
        equity = 1.0
        for row in sorted(values, key=lambda item: str(item["date"])):
            equity *= 1.0 + float(row["daily_return"])
            curves.append(
                {
                    "date": row["date"],
                    "method": row["method"],
                    "scope": scope,
                    "period": period,
                    "industry_key": industry_key,
                    "industry": row["industry"],
                    "ticker": row["ticker"],
                    "daily_return": row["daily_return"],
                    "equity_index": equity,
                    "actual_exposure": row.get("actual_exposure", 0.0),
                }
            )
    return curves


def annualised_volatility(returns: Sequence[float]) -> float:
    return stdev(returns) * math.sqrt(TRADING_DAYS) if len(returns) >= 2 else 0.0


def max_drawdown(returns: Sequence[float]) -> float:
    equity, peak, drawdown = 1.0, 1.0, 0.0
    for ret in returns:
        equity *= 1.0 + ret
        peak = max(peak, equity)
        drawdown = min(drawdown, equity / peak - 1.0)
    return drawdown


def metrics_from_returns(
    returns_by_day: dict[str, float],
    *,
    average_exposure: float,
    turnover: float,
    trade_count: int,
    transaction_cost: float,
    win_rate: float,
) -> dict[str, Any]:
    days = sorted(returns_by_day)
    values = [returns_by_day[day] for day in days]
    total = math.prod(1.0 + value for value in values) - 1.0 if values else 0.0
    annual = (1.0 + total) ** (TRADING_DAYS / len(values)) - 1.0 if values and total > -1.0 else -1.0
    volatility = annualised_volatility(values)
    sharpe = (mean(values) / stdev(values) * math.sqrt(TRADING_DAYS)) if len(values) >= 2 and stdev(values) > EPS else 0.0
    drawdown = max_drawdown(values)
    calmar = annual / abs(drawdown) if drawdown < -EPS else 0.0
    return {
        "Total Return": total * 100.0,
        "Annualized Return": annual * 100.0,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown * 100.0,
        "Annualized Volatility": volatility * 100.0,
        "Calmar Ratio": calmar,
        "Average Exposure": average_exposure,
        "Turnover": turnover,
        "Trade Count": trade_count,
        "Transaction Cost": transaction_cost,
        "Win Rate": win_rate * 100.0,
        "Trading Days": len(values),
    }


def run_method_backtests(
    *,
    method: str,
    daily_actions: Sequence[dict[str, Any]],
    slippage_bps: float,
    aggregation: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Execute each ETF independently through the shared BacktestEngine."""

    daily_return_rows: list[dict[str, Any]] = []
    all_trades: list[dict[str, Any]] = []
    industry_summary: list[dict[str, Any]] = []
    returns_by_industry: dict[str, dict[str, float]] = {}
    exposure_by_industry: dict[str, dict[str, float]] = {}
    engine_results: dict[str, Any] = {}
    periods = [("2025", TEST_START, TEST_END)]
    for industry_key, meta in INDUSTRIES.items():
        weights = weights_from_actions(daily_actions, industry_key)
        returns_by_industry[industry_key] = {}
        exposure_by_industry[industry_key] = {}
        for period_label, start_date, end_date in periods:
            # Passing only the current period preserves the declared CASH reset
            # at the start of every OOS year in the legacy table convention.
            period_weights = {day: value for day, value in weights.items() if start_date <= day <= end_date}
            result = BacktestEngine(
                strategy=TargetWeightSeries(ts_code=meta["ticker"], weights=period_weights),
                universe=[meta["ticker"]],
                start_date=start_date,
                end_date=end_date,
                starting_cash=1_000_000,
                costs=ETF_COSTS,
                slippage_bps=slippage_bps,
                fill_policy="next_open",
                liquidate_at_end=True,
                forbid_limit_up_down=True,
            ).run()
            if result.status != "completed":
                raise RuntimeError(f"BacktestEngine failed for {method}/{industry_key}/{period_label}: {result.error}")
            engine_results[f"{industry_key}_{period_label}"] = result
            returns, exposure = daily_equity_returns(result.equity_curve)
            returns_by_industry[industry_key].update(returns)
            exposure_by_industry[industry_key].update(exposure)
            for day, value in returns.items():
                daily_return_rows.append(
                    {
                        "date": day,
                        "method": method,
                        "scope": "industry",
                        "period": period_label,
                        "industry_key": industry_key,
                        "industry": meta["industry"],
                        "ticker": meta["ticker"],
                        "daily_return": value,
                        "actual_exposure": exposure.get(day, 0.0),
                    }
                )
            for trade in result.trades:
                all_trades.append({"method": method, "period": period_label, "industry_key": industry_key, "industry": meta["industry"], **trade})
            metrics = result.metrics
            industry_summary.append(
                {
                    "Method": METHOD_LABELS.get(method, method),
                    "method": method,
                    "Aggregation": aggregation,
                    "Period": period_label,
                    "Industry": meta["industry"],
                    "industry_key": industry_key,
                    "Ticker": meta["ticker"],
                    "Total Return": float(metrics.get("total_return") or 0.0) * 100.0,
                    "Annualized Return": float(metrics.get("cagr") or 0.0) * 100.0,
                    "Sharpe Ratio": float(metrics.get("sharpe") or 0.0),
                    "Maximum Drawdown": float(metrics.get("max_drawdown") or 0.0) * 100.0,
                    "Annualized Volatility": annualised_volatility(list(returns.values())) * 100.0,
                    "Calmar Ratio": float(metrics.get("calmar") or 0.0),
                    "Average Exposure": mean(exposure.values()) if exposure else 0.0,
                    "Turnover": float(metrics.get("turnover") or 0.0),
                    "Trade Count": int(metrics.get("trade_count") or 0),
                    "Transaction Cost": float(metrics.get("total_fees") or 0.0),
                    "Win Rate": float(metrics.get("win_rate") or 0.0) * 100.0,
                    "Trading Days": int(metrics.get("days") or 0) - 1,
                }
            )

    common_days = sorted(set.intersection(*(set(values) for values in returns_by_industry.values())))
    basket_returns = {
        day: mean(returns_by_industry[industry_key][day] for industry_key in INDUSTRIES)
        for day in common_days
    }
    basket_exposure = {
        day: mean(exposure_by_industry[industry_key].get(day, 0.0) for industry_key in INDUSTRIES)
        for day in common_days
    }
    for day, value in basket_returns.items():
        daily_return_rows.append(
            {
                "date": day,
                "method": method,
                "scope": "equal_weight_5_industry_basket",
                "industry_key": "basket",
                "industry": "Equal-weight five-industry basket",
                "ticker": "|".join(meta["ticker"] for meta in INDUSTRIES.values()),
                "daily_return": value,
                "actual_exposure": basket_exposure[day],
            }
        )
    trade_count = sum(int(row["Trade Count"]) for row in industry_summary)
    transaction_cost = sum(float(row["Transaction Cost"]) for row in industry_summary)
    turnover = sum(float(row["Turnover"]) for row in industry_summary) / len(INDUSTRIES)
    sells = [trade for trade in all_trades if str(trade.get("side")) == "sell"]
    win_rate = mean(float(trade.get("realized_pnl") or 0.0) > 0.0 for trade in sells) if sells else 0.0
    continuous_summary = {
        "Method": METHOD_LABELS.get(method, method),
        "method": method,
        "Aggregation": "continuous_equal_weight_basket",
        **metrics_from_returns(
            basket_returns,
            average_exposure=mean(basket_exposure.values()) if basket_exposure else 0.0,
            turnover=turnover,
            trade_count=trade_count,
            transaction_cost=transaction_cost,
            win_rate=win_rate,
        ),
    }
    if aggregation == "sector_year_mean":
        averaged_fields = (
            "Total Return", "Annualized Return", "Sharpe Ratio", "Maximum Drawdown", "Annualized Volatility",
            "Calmar Ratio", "Average Exposure", "Turnover", "Win Rate", "Trading Days",
        )
        summary = {
            "Method": METHOD_LABELS.get(method, method),
            "method": method,
            "Aggregation": f"mean_of_{len(industry_summary)}_industry_period_BacktestEngine_runs",
            **{field: mean(float(row[field]) for row in industry_summary) for field in averaged_fields},
            "Trade Count": sum(int(row["Trade Count"]) for row in industry_summary),
            "Transaction Cost": sum(float(row["Transaction Cost"]) for row in industry_summary),
        }
    else:
        summary = continuous_summary
    return daily_return_rows, all_trades, industry_summary, summary, [{"date": day, "return": ret} for day, ret in basket_returns.items()], engine_results


def validate_actions(daily_actions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for industry_key in INDUSTRIES:
        prior = 0.0
        selected = [row for row in daily_actions if row["industry_key"] == industry_key]
        for row in selected:
            weight = float(row["target_weight"])
            action = str(row["final_action"])
            checks = {
                "target_in_bounds": 0.0 <= weight <= 1.0,
                "buy_maps_to_one": action != "buy" or weight == 1.0,
                "sell_maps_to_zero": action != "sell" or weight == 0.0,
                "no_policy_holds_position": not bool(row["no_policy_day"]) or weight == prior,
                "hold_holds_position": action != "hold" or weight == prior,
            }
            rows.append({"method": row["method"], "industry_key": industry_key, "date": row["date"], **checks, "passed": all(checks.values())})
            prior = weight
    return rows


def event_post_returns(
    *,
    method: str,
    daily_actions: Sequence[dict[str, Any]],
    industry_returns: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    returns: dict[str, dict[str, float]] = defaultdict(dict)
    for row in industry_returns:
        if row["scope"] == "industry":
            returns[str(row["industry_key"])][str(row["date"])] = float(row["daily_return"])
    rows: list[dict[str, Any]] = []
    for action in daily_actions:
        if not action["event_count"]:
            continue
        series = returns[action["industry_key"]]
        forward_days = [day for day in sorted(series) if day > action["date"]]
        for horizon in (1, 5, 20):
            values = [series[day] for day in forward_days[:horizon]]
            if len(values) < horizon:
                continue
            cumulative = math.prod(1.0 + value for value in values) - 1.0
            rows.append(
                {
                    "method": method,
                    "industry_key": action["industry_key"],
                    "event_date": action["date"],
                    "horizon_trading_days": horizon,
                    "cumulative_return_vs_cash": cumulative,
                    "final_action": action["final_action"],
                    "document_ids": action["document_ids"],
                }
            )
    return rows


def quantile(values: Sequence[float], value: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * value
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def block_bootstrap_difference(
    values: Sequence[float],
    *,
    block_size: int = BOOTSTRAP_BLOCK,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if not values:
        return {"n_days": 0, "annualized_return_difference": None, "ci95_low": None, "ci95_high": None, "two_sided_p_value": None}
    rng = random.Random(seed)
    n = len(values)
    observed = mean(values)
    boot_means: list[float] = []
    null_means: list[float] = []
    centered = [value - observed for value in values]
    for _ in range(iterations):
        sample: list[float] = []
        null_sample: list[float] = []
        while len(sample) < n:
            start = rng.randrange(n)
            for offset in range(block_size):
                sample.append(values[(start + offset) % n])
                null_sample.append(centered[(start + offset) % n])
                if len(sample) >= n:
                    break
        boot_means.append(mean(sample))
        null_means.append(mean(null_sample))
    p_value = (sum(abs(value) >= abs(observed) for value in null_means) + 1) / (iterations + 1)
    return {
        "n_days": n,
        "block_size": block_size,
        "iterations": iterations,
        "seed": seed,
        "annualized_return_difference": observed * TRADING_DAYS * 100.0,
        "ci95_low": quantile(boot_means, 0.025) * TRADING_DAYS * 100.0,
        "ci95_high": quantile(boot_means, 0.975) * TRADING_DAYS * 100.0,
        "two_sided_p_value": p_value,
    }


def policygate_weights_from_cash(selection_path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Reconstruct existing Fixed and execution-WF CASH weights without reselecting.

    This function is confined to the comparison arms.  External baselines
    never import or consume the resulting PolicyGate weights or verdicts.
    """

    import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
    import codex_tmp.evaluate_policy_gate_walkforward_20260705 as wf
    from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL

    if not selection_path.exists():
        raise FileNotFoundError(f"PolicyGate execution-WF selections are missing: {selection_path}")
    ev.PANEL = PIT_PANEL
    wf.ev.PANEL = PIT_PANEL
    wf.PANEL_BY_TIMING["leak0"] = PIT_PANEL
    original = ev.load_panel_rows()
    panel = wf.build_base_panel(original, "CASH")
    fixed: dict[str, dict[str, float]] = {key: {} for key in INDUSTRIES}
    selected: dict[str, dict[str, float]] = {key: {} for key in INDUSTRIES}
    for item in panel:
        if int(item["year"]) not in {2024, 2025} or item["label"] not in INDUSTRIES:
            continue
        weights = wf.policy_gate_weights(item, wf.fixed_config())
        fixed[item["label"]].update({day: value for day, value in weights.items() if TEST_START <= day <= TEST_END})
    selection_rows = []
    with selection_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("base") == "CASH" and row.get("selection_method") == "execution_train":
                selection_rows.append(row)
    if not selection_rows:
        raise RuntimeError("No CASH execution-train PolicyGate walk-forward selections found.")
    for row in selection_rows:
        cfg = wf.GateConfig(
            h=int(row["h"]), lam=float(row["lambda"]), market_gate=str(row["market_gate"]),
            short_gate=str(row["short_gate"]), use_cold=str(row["use_cold"]).lower() == "true",
            use_cell=str(row["use_cell"]).lower() == "true", cap=float(row.get("cap") or 0.60),
        )
        start, end = str(row["test"]).split("..")
        for item in panel:
            if item["label"] not in INDUSTRIES:
                continue
            weights = wf.policy_gate_weights(item, cfg)
            selected[item["label"]].update({day: value for day, value in weights.items() if start <= day <= end})
    return {
        "policygate_fixed_from_cash": fixed,
        "policygate_exec_wf_from_cash": selected,
    }


def actions_from_weights(method: str, weights: dict[str, dict[str, float]], calendar: Sequence[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    test_days = [day for day in calendar if TEST_START <= day <= TEST_END]
    for key, meta in INDUSTRIES.items():
        prior = 0.0
        series = weights.get(key, {})
        for day in test_days:
            target = float(series.get(day, prior))
            action = "buy" if target > prior + EPS else "sell" if target < prior - EPS else "hold"
            rows.append(
                {
                    "date": day, "decision_date": day, "method": method, "industry_key": key,
                    "industry": meta["industry"], "ticker": meta["ticker"], "etf_name": meta["etf_name"],
                    "event_count": 0, "document_id": "", "document_ids": [], "source_document_ids": [],
                    "raw_scores": [], "raw_actions": [], "mean_raw_score": "", "final_action": action,
                    "target_weight": target, "model_versions": ["existing_policygate_comparison_arm"],
                    "text_sources": [], "failure_reason": "", "no_policy_day": False,
                }
            )
            prior = target
    return rows


def replay_consistency_check(
    method: str,
    actions: Sequence[dict[str, Any]],
    slippage_bps: float,
    aggregation: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Repeated action-file replay must produce byte-identical reported metrics."""

    _, _, _, rerun, _, _ = run_method_backtests(
        method=method, daily_actions=actions, slippage_bps=slippage_bps, aggregation=aggregation,
    )
    fields = ("Total Return", "Annualized Return", "Sharpe Ratio", "Maximum Drawdown", "Annualized Volatility", "Calmar Ratio", "Average Exposure", "Turnover", "Trade Count", "Transaction Cost", "Win Rate")
    matches = all(rerun.get(field) == summary.get(field) for field in fields)
    return {"method": method, "replay_identical": matches, "compared_fields": list(fields)}


def requested_methods(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(METHOD_ORDER)
    aliases = {
        "plm": "chinese_financial_plm",
        "finmem": "policy_only_finmem",
        "finagent": "policy_only_finagent",
        "t2r": "text_to_return",
    }
    methods = [aliases.get(value.strip().lower(), value.strip().lower()) for value in raw.split(",") if value.strip()]
    invalid = sorted(set(methods) - set(METHOD_ORDER))
    if invalid:
        raise ValueError(f"Unknown methods: {', '.join(invalid)}")
    return methods


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--methods", default="dictionary", help="Comma-separated methods or 'all'. Default: dictionary (cost-safe smoke run).")
    parser.add_argument("--events-2023-2024", default=str(DEFAULT_EVENTS_2023_2024))
    parser.add_argument("--events-2025", default=str(DEFAULT_EVENTS_2025))
    parser.add_argument("--raw-docs", action="append", default=[], help="JSONL of original policy documents; may be supplied more than once.")
    parser.add_argument(
        "--plm-model",
        default=DEFAULT_PLM_MODEL,
        help="Frozen PLM path or Hugging Face id. Defaults to the verified local Mengzi cache when available.",
    )
    parser.add_argument("--allow-model-download", action="store_true", help="Permit Transformers to download the public PLM if it is not cached.")
    parser.add_argument("--plm-batch-size", type=int, default=8)
    parser.add_argument("--plm-max-length", type=int, default=512)
    parser.add_argument("--retrain", action="store_true", help="Ignore cached 2023 PLM/Ridge fitted heads.")
    parser.add_argument(
        "--enable-llm",
        action="store_true",
        help="Allow paid Direct LLM / FinMem / FinAgent model calls. Required for paper-complete LLM outputs.",
    )
    parser.add_argument("--llm-provider", default=os.getenv("TRADINGAGENTS_LLM_PROVIDER", "deepseek"))
    parser.add_argument("--llm-model", default=os.getenv("TRADINGAGENTS_DEEP_THINK_LLM", "deepseek-chat"))
    parser.add_argument("--llm-base-url", default=os.getenv("TRADINGAGENTS_LLM_BACKEND_URL") or None)
    parser.add_argument("--llm-timeout", type=int, default=90)
    parser.add_argument(
        "--llm-max-output-tokens",
        type=int,
        default=384,
        help="Hard generation cap for every LLM stage; keeps local vLLM batches from being held by verbose outliers.",
    )
    parser.add_argument(
        "--finmem-industry-workers",
        type=int,
        default=1,
        help=(
            "Concurrent FinMem industry chains. Each industry remains strictly chronological; "
            "use 5 for the five independent sector memories."
        ),
    )
    parser.add_argument(
        "--finagent-industry-workers",
        type=int,
        default=1,
        help=(
            "Concurrent FinAgent industry chains. Each chain replays 2024 memory and 2025 inference "
            "strictly chronologically; use 5 for the five independent sectors."
        ),
    )
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument(
        "--aggregation",
        choices=("sector_year_mean", "continuous_basket"),
        default="sector_year_mean",
        help="Both choices use only 2025; sector_year_mean matches the paper's mean-across-sector convention.",
    )
    parser.add_argument("--skip-policygate", action="store_true", help="Do not reconstruct the two comparison arms or bootstrap tests.")
    parser.add_argument("--policygate-exec-wf-selections", default=str(DEFAULT_EXEC_WF_SELECTIONS))
    parser.add_argument("--bootstrap-iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--skip-replay-check", action="store_true")
    return parser


def run(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = requested_methods(args.methods)
    calendar = load_calendar()
    documents = load_policy_documents(
        events_2023_2024=Path(args.events_2023_2024),
        events_2025=Path(args.events_2025),
        raw_document_paths=[Path(path) for path in args.raw_docs],
        calendar=calendar,
    )
    train_docs = [doc for doc in documents if TRAIN_START <= doc.decision_date <= TRAIN_END]
    finagent_memory_docs = [
        doc for doc in documents if FINAGENT_MEMORY_START <= doc.decision_date <= FINAGENT_MEMORY_END
    ]
    test_docs = [doc for doc in documents if TEST_START <= doc.decision_date <= TEST_END]
    finagent_bundles = bundle_finagent_documents([*finagent_memory_docs, *test_docs])
    raw_text_complete = all(doc.text_source.startswith("raw_document:") for doc in test_docs)
    closes: dict[str, dict[str, float]] | None = None

    def require_closes() -> dict[str, dict[str, float]]:
        nonlocal closes
        if closes is None:
            closes = load_closes([*(meta["ticker"] for meta in INDUSTRIES.values()), BENCHMARK])
        return closes

    embeddings: EmbeddingProvider | None = None

    def require_embeddings() -> EmbeddingProvider:
        nonlocal embeddings
        if embeddings is None:
            embeddings = EmbeddingProvider(
                output_dir=output_dir,
                model_name=args.plm_model,
                allow_download=args.allow_model_download,
                batch_size=max(1, args.plm_batch_size),
                max_length=max(32, args.plm_max_length),
            )
        return embeddings

    caller = LLMCaller(
        enabled=bool(args.enable_llm), provider=args.llm_provider, model=args.llm_model,
        base_url=args.llm_base_url, timeout=args.llm_timeout,
        max_output_tokens=args.llm_max_output_tokens,
    )
    method_runs: dict[str, MethodRun] = {}
    basket_returns: dict[str, dict[str, float]] = {}
    all_industry_summary: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []

    for method in methods:
        cache = DecisionCache(output_dir, method)
        if method == "dictionary":
            implementation: BaseMethod = DictionaryPolicySentiment(cache)
            document_decisions = implementation.score_documents(test_docs)
            complete = raw_text_complete
        elif method == "chinese_financial_plm":
            implementation = ChineseFinancialPLM(
                cache=cache, output_dir=output_dir, embeddings=require_embeddings(), seed=args.seed, retrain=args.retrain,
            )
            implementation.prepare(train_docs)
            document_decisions = implementation.score_documents(test_docs)
            complete = raw_text_complete
        elif method == "text_to_return":
            implementation = TextToReturn(
                cache=cache, output_dir=output_dir, embeddings=require_embeddings(), seed=args.seed, retrain=args.retrain,
            )
            implementation.prepare(train_docs, require_closes())
            document_decisions = implementation.score_documents(test_docs)
            complete = raw_text_complete
        elif method == "direct_llm":
            implementation = DirectLLM(cache, caller)
            document_decisions = implementation.score_documents(test_docs)
            # Invalid/unavailable responses are explicitly audited and mapped
            # to hold by the preregistered protocol; they do not make an
            # otherwise full OOS curve unusable.  The exact counts are saved
            # in run_metadata.json for transparent paper reporting.
            complete = raw_text_complete and bool(args.enable_llm)
        elif method == "policy_only_finmem":
            implementation = PolicyOnlyFinMem(
                cache=cache,
                caller=caller,
                closes=require_closes(),
                industry_workers=args.finmem_industry_workers,
            )
            # 2023 documents form FinMem's original-style memory warm-up; only OOS rows are evaluated.
            all_decisions = implementation.score_documents(documents)
            document_decisions = [item for item in all_decisions if TEST_START <= item.decision_date <= TEST_END]
            complete = raw_text_complete and bool(args.enable_llm)
        elif method == "policy_only_finagent":
            implementation = PolicyOnlyFinAgent(
                cache=cache,
                caller=caller,
                closes=require_closes(),
                industry_workers=args.finagent_industry_workers,
            )
            # FinAgent starts empty on 2024-01-01.  The 2024 decisions build
            # its PIT memory; only 2025 decisions enter the reported curve.
            all_decisions = implementation.score_documents(finagent_bundles)
            document_decisions = [item for item in all_decisions if TEST_START <= item.decision_date <= TEST_END]
            complete = raw_text_complete and bool(args.enable_llm)
        else:  # pragma: no cover - parser rejects it
            raise AssertionError(method)

        daily_actions = make_daily_actions(method=method, decisions=document_decisions, calendar=calendar)
        checks = validate_actions(daily_actions)
        if not all(row["passed"] for row in checks):
            raise AssertionError(f"Action mapping validation failed for {method}.")
        daily_returns, trades, industry_summary, summary, basket_rows, _ = run_method_backtests(
            method=method, daily_actions=daily_actions, slippage_bps=args.slippage_bps, aggregation=args.aggregation,
        )
        write_csv(output_dir / f"daily_actions_{method}.csv", daily_actions)
        write_csv(output_dir / f"daily_returns_{method}.csv", daily_returns)
        write_csv(output_dir / f"equity_curve_{method}.csv", equity_curves_from_returns(daily_returns))
        write_csv(output_dir / f"trades_{method}.csv", trades)
        write_csv(output_dir / f"event_post_returns_{method}.csv", event_post_returns(method=method, daily_actions=daily_actions, industry_returns=daily_returns))
        if not args.skip_replay_check:
            replay_rows.append(replay_consistency_check(method, daily_actions, args.slippage_bps, args.aggregation, summary))
        method_runs[method] = MethodRun(
            method=method, document_decisions=document_decisions, daily_actions=daily_actions,
            daily_returns=daily_returns, trades=trades, summary=summary, industry_summary=industry_summary,
            validation_rows=checks, complete_for_paper=complete,
        )
        basket_returns[method] = {row["date"]: row["return"] for row in basket_rows}
        all_industry_summary.extend(industry_summary)
        validation_rows.extend(checks)

    # Build the two PolicyGate comparison arms using exactly the same engine and OOS window.
    if not args.skip_policygate:
        for method, weights in policygate_weights_from_cash(Path(args.policygate_exec_wf_selections)).items():
            actions = actions_from_weights(method, weights, calendar)
            daily_returns, trades, industry_summary, summary, basket_rows, _ = run_method_backtests(
                method=method, daily_actions=actions, slippage_bps=args.slippage_bps, aggregation=args.aggregation,
            )
            basket_returns[method] = {row["date"]: row["return"] for row in basket_rows}
            all_industry_summary.extend(industry_summary)
            # Their weight/action records are useful provenance, though not counted as external method output.
            write_csv(output_dir / f"daily_actions_{method}.csv", actions)
            write_csv(output_dir / f"daily_returns_{method}.csv", daily_returns)
            write_csv(output_dir / f"equity_curve_{method}.csv", equity_curves_from_returns(daily_returns))
            write_csv(output_dir / f"trades_{method}.csv", trades)
            method_runs[method] = MethodRun(method, [], actions, daily_returns, trades, summary, industry_summary, [], True)

    summary_rows = [method_runs[method].summary for method in methods]
    for arm in ("policygate_fixed_from_cash", "policygate_exec_wf_from_cash"):
        if arm in method_runs:
            summary_rows.append(method_runs[arm].summary)
    write_csv(output_dir / "external_baseline_summary.csv", summary_rows)
    write_json(output_dir / "external_baseline_summary.json", summary_rows)
    write_csv(output_dir / "external_baseline_by_industry.csv", all_industry_summary)
    write_csv(output_dir / "action_validation.csv", validation_rows)
    write_csv(output_dir / "replay_determinism.csv", replay_rows)

    alignment_rows: list[dict[str, Any]] = []
    expected_keys: set[tuple[str, str]] | None = None
    for method in methods:
        keys = {
            (str(row["date"]), str(row["industry_key"]))
            for row in method_runs[method].daily_returns
            if row["scope"] == "industry"
        }
        if expected_keys is None:
            expected_keys = keys
        alignment_rows.append(
            {
                "method": method,
                "industry_daily_return_rows": len(keys),
                "dates_and_industries_match_first_method": keys == expected_keys,
                "cost_policy": "ETF_COSTS",
                "slippage_bps": args.slippage_bps,
                "fill_policy": "next_open",
            }
        )
    write_csv(output_dir / "cross_method_alignment_validation.csv", alignment_rows)

    # Random PIT audit: the result explicitly distinguishes full documents and evidence fallbacks.
    rng = random.Random(args.seed)
    audit_docs = rng.sample(documents, min(20, len(documents)))
    write_csv(
        output_dir / "pit_audit_sample.csv",
        [
            {
                "document_id": doc.document_id,
                "source_document_id": doc.source_document_id,
                "industry": doc.industry,
                "published_at": doc.published_at,
                "available_date": doc.available_date,
                "decision_date": doc.decision_date,
                "text_source": doc.text_source,
                "text_available": bool(doc.text),
                "decision_not_before_available": doc.decision_date >= doc.available_date,
                "source_file": doc.source_file,
            }
            for doc in audit_docs
        ],
    )

    bootstrap_rows: list[dict[str, Any]] = []
    reference = basket_returns.get("policygate_exec_wf_from_cash")
    if reference:
        for method in methods:
            target = basket_returns[method]
            days = sorted(set(target) & set(reference))
            difference = [target[day] - reference[day] for day in days]
            bootstrap_rows.append(
                {
                    "Method": METHOD_LABELS[method],
                    "method": method,
                    "Comparator": METHOD_LABELS["policygate_exec_wf_from_cash"],
                    **block_bootstrap_difference(
                        difference, block_size=BOOTSTRAP_BLOCK, iterations=args.bootstrap_iterations, seed=args.seed,
                    ),
                }
            )
    write_csv(output_dir / "block_bootstrap_vs_policygate_execwf.csv", bootstrap_rows)

    event_summary_rows: list[dict[str, Any]] = []
    for method in methods:
        path = output_dir / f"event_post_returns_{method}.csv"
        rows = []
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        for horizon in (1, 5, 20):
            values = [float(row["cumulative_return_vs_cash"]) for row in rows if int(row["horizon_trading_days"]) == horizon]
            event_summary_rows.append(
                {
                    "Method": METHOD_LABELS[method], "method": method, "horizon_trading_days": horizon,
                    "mean_cumulative_return_vs_cash": mean(values) * 100.0 if values else None,
                    "event_count": len(values),
                }
            )
    write_csv(output_dir / "event_post_return_summary_vs_cash.csv", event_summary_rows)

    text_source_counts = Counter(doc.text_source for doc in documents)
    method_failure_counts = {
        method: dict(Counter(decision.failure_reason for decision in run.document_decisions if decision.failure_reason))
        for method, run in method_runs.items()
        if method in methods
    }
    metadata = {
        "protocol": {
            "train_window": f"{TRAIN_START}..{TRAIN_END}",
            "test_window": f"{TEST_START}..{TEST_END}",
            "universe": INDUSTRIES,
            "long_only_target_weights": [0, 1],
            "execution": "BacktestEngine; next_open; ETF_COSTS; A-share T+1; limit-up/down protection; terminal liquidation",
            "slippage_bps": args.slippage_bps,
            "same_day_aggregation": "mean document raw score; positive=buy, zero=hold, negative=sell",
            "no_policy_days": "carry prior target weight",
            "oos_initial_state": "CASH independently for every method and industry",
            "summary_aggregation": args.aggregation,
        },
        "methods_requested": methods,
        "method_complete_for_paper": {method: run.complete_for_paper for method, run in method_runs.items() if method in methods},
        "method_failure_counts": method_failure_counts,
        "documents": {
            "all": len(documents),
            "training_2023": len(train_docs),
            "finagent_memory_2024": len(finagent_memory_docs),
            "finagent_industry_day_bundles_2024_2025": len(finagent_bundles),
            "oos_2025": len(test_docs),
            "text_source_counts": dict(text_source_counts),
            "events_2023_2024": str(args.events_2023_2024), "events_2025": str(args.events_2025),
            "raw_document_files": [str(path) for path in args.raw_docs],
        },
        "llm": {
            "enabled": bool(args.enable_llm),
            "provider": args.llm_provider,
            "model": args.llm_model,
            "temperature": 0,
            "max_output_tokens": args.llm_max_output_tokens,
        },
        "statistics": {
            "comparison": "external basket daily return minus PolicyGate Exec-WF from CASH daily return",
            "block_bootstrap": BOOTSTRAP_BLOCK,
            "iterations": args.bootstrap_iterations,
            "seed": args.seed,
        },
        "policygate_comparison": {
            "source": "recomputed from current daily_decisions and stored execution-WF selections" if not args.skip_policygate else "skipped",
            "note": "The archived 8.13 fixed-arm figure may differ if current daily_decisions were changed after the archived execution audit; do not mix the two revisions in one table.",
        },
        "finmem_migration": {
            "implementation_based_on": "https://github.com/pipiku915/FinMem-LLM-StockTrading",
            "retained": ["short-term memory", "medium-term memory", "long-term memory", "retrieval", "reflection", "LLM decision"],
            "restricted_inputs": ["policy text", "historical industry ETF closes through the decision date"],
            "industry_workers": args.finmem_industry_workers,
            "parallelism": "sequential within each industry; independent industry memory chains may run concurrently",
        },
        "finagent_migration": {
            "implementation_based_on": "https://github.com/DVampire/FinAgent",
            "source_paper": "https://arxiv.org/abs/2402.18485",
            "status": "policy-only point-in-time architecture migration; not an exact multimodal reproduction",
            "memory_warmup": f"{FINAGENT_MEMORY_START}..{FINAGENT_MEMORY_END}",
            "reported_oos": f"{TEST_START}..{TEST_END}",
            "retained": [
                "market-intelligence memory",
                "similar-memory retrieval",
                "short/medium/long low-level reflection",
                "matured-outcome high-level reflection",
                "technical strategy context",
                "LLM buy/hold/sell decision",
            ],
            "restricted_inputs": [
                "policy text",
                "historical industry ETF closes through the decision date",
                "historical benchmark closes through the decision date",
            ],
            "training": "no LLM fine-tuning; 2024 is an online memory-construction period",
            "outcome_maturity": "a prior action outcome is retrievable only after its full 20-trading-day window elapsed",
            "2025_update_rule": "prompts and rules frozen; memory updates remain causal and online",
            "chart_adapter": "official visual K-line/tool inputs are serialized as close-derived PIT technical features",
            "industry_workers": args.finagent_industry_workers,
            "parallelism": "sequential within each industry; independent industry memory chains may run concurrently",
        },
        "paper_language": {
            "allowed": ["migrated baseline", "implementation based on", "policy-only implementation", "same-information-set comparison"],
            "forbidden_claim": "completely reproduced",
        },
        "notes": [
            "External methods never consume PolicyGate structured verdict/gate/digestion/already-priced/price-confirmation fields.",
            "LLM parse/call failures are retained in document-level caches and mapped to hold exactly as prescribed; method_failure_counts must accompany paper tables.",
            "Text-to-Return returns use a 5-trading-day purge at 2023 end; no 2024/2025 label is used for fitting or hyperparameter selection.",
            "All reported external-baseline and PolicyGate comparison metrics use 2025 only.",
            "FinAgent uses 2024 only to build memory; no 2024 FinAgent return is reported.",
            "A run containing evidence_extract_fallback cannot be described as a raw-full-text experiment until --raw-docs is supplied.",
        ],
    }
    write_json(output_dir / "run_metadata.json", metadata)
    print(f"wrote external baseline artifacts to {output_dir.resolve()}")
    print(f"methods: {', '.join(methods)}; oos documents: {len(test_docs)}; full-text documents: {sum(v for k, v in text_source_counts.items() if k.startswith('raw_document:'))}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(make_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
