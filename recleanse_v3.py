"""Standalone v3 re-extraction — re-clean the policy corpus with a small model.

Reads the policy *documents* export (full text in ``content_clean``), re-runs
extraction with the v3 prompt on a cheap model (DeepSeek-flash, already wired in
policy_agent), and emits events in the policy_gate ``PolicyEvent`` schema. No
Docker / mongo / trading_policy env needed.

Goal: raise the negative rate (v2 = 4.7%) and tighten industry attribution
(v2 = 2.75 industries/doc) by catching the restrictive content the v2 prompt
mislabeled as positive.

Usage:
    python recleanse_v3.py --limit 60         # sample: validate the prompt cheaply
    python recleanse_v3.py                     # full 1550 docs
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import yaml

import tradingagents  # noqa: F401 — load .env
from tradingagents.baseline.config import BaselineConfig
from tradingagents.llm_clients import create_llm_client

DOCS = r"E:\policy_gate\exports_full\policy_documents_v2.jsonl"
PROMPT = r"E:\trading_policy\config\extraction_prompt_v3.txt"
THEMES = r"E:\trading_policy\config\theme_whitelist.yaml"
ENUM = r"E:\trading_policy\config\field_enum.yaml"
DEFAULT_OUT = r"E:\policy_gate\exports_full\policy_events_v3.jsonl"

_HORIZON = {"short": "short", "medium": "mid", "long": "long", "unknown": "mid"}
_MAX_CHARS = 12000


def _load_docs(limit):
    docs = []
    with open(DOCS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs[:limit] if limit else docs


def _fill_prompt(tmpl, themes, tools, doc):
    return (tmpl
            .replace("{THEME_WHITELIST}", "、".join(themes))
            .replace("{POLICY_TOOL_ENUM}", "、".join(tools))
            .replace("{POLICY_ISSUER}", str(doc.get("source_org") or ""))
            .replace("{POLICY_TITLE}", str(doc.get("title") or ""))
            .replace("{CHUNK_TEXT}", str(doc.get("content_clean") or "")[:_MAX_CHARS]))


def _parse_json(text):
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text).rsplit("```", 1)[0]
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except Exception:
        return None


def _to_events(doc, j):
    pid = doc.get("policy_id")
    out = []
    horizon = _HORIZON.get(j.get("time_horizon", "medium"), "mid")
    theme = j.get("policy_theme", "") or ""
    tool = j.get("policy_tool", "") or "其他"
    conf = float(j.get("confidence", 0.5) or 0.5)
    ev = (j.get("evidence_sentence") or j.get("summary") or doc.get("title") or "·").strip() or "·"
    for i, imp in enumerate(j.get("industry_impacts", []) or []):
        ind = (imp.get("industry") or "").strip()
        s = imp.get("strength", 0)
        try:
            s = int(s)
        except Exception:
            s = 0
        if not ind or s <= 0:
            continue
        out.append({
            "event_id": f"{pid}_v3_{i}",
            "source_doc_id": pid,
            "source": str(doc.get("source_org") or ""),
            "pub_date": doc.get("publish_date"),
            "industry": ind,
            "direction": imp.get("direction", "neutral"),
            "period": horizon,
            "theme": theme,
            "tool_type": tool,
            "strength": min(1.0, max(0.0, s / 5.0)),
            "evidence": [ev],
            "extract_confidence": conf,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    themes = yaml.safe_load(open(THEMES, encoding="utf-8"))["themes"]
    tools = yaml.safe_load(open(ENUM, encoding="utf-8"))["policy_tool"]["values"]
    tmpl = open(PROMPT, encoding="utf-8").read()
    docs = _load_docs(args.limit)
    print(f"重抽 {len(docs)} 篇文档 (workers={args.workers}, 模型={BaselineConfig().analyst_model})")

    cfg = BaselineConfig()

    def _client():
        return create_llm_client(provider=cfg.llm_provider, model=cfg.analyst_model, base_url=cfg.backend_url).get_llm()

    fails = {"n": 0}

    def worker(chunk, client):
        evs = []
        for doc in chunk:
            try:
                msg = _fill_prompt(tmpl, themes, tools, doc)
                resp = client.invoke([{"role": "user", "content": msg}]).content
                j = _parse_json(resp)
                if j:
                    evs.extend(_to_events(doc, j))
                else:
                    fails["n"] += 1
            except Exception:
                fails["n"] += 1
        return evs

    W = min(args.workers, len(docs))
    chunks = [docs[i::W] for i in range(W)]
    clients = [_client() for _ in range(W)]
    all_events = []
    with ThreadPoolExecutor(max_workers=W) as ex:
        for r in ex.map(worker, chunks, clients):
            all_events.extend(r)

    with open(args.out, "w", encoding="utf-8") as f:
        for e in all_events:
            f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")

    # --- report ---
    n = len(all_events)
    dirs = Counter(e["direction"] for e in all_events)
    neg = dirs.get("negative", 0)
    spread = n / len({e["source_doc_id"] for e in all_events}) if all_events else 0
    print(f"\n=== v3 重抽结果 (写入 {args.out}) ===")
    print(f"事件 {n}  失败 {fails['n']} 篇  方向 {dict(dirs)}")
    print(f"负向率 = {neg / n * 100:.1f}%   (v2 = 4.7%)" if n else "无事件")
    print(f"平均每文档挂行业 = {spread:.2f}   (v2 = 2.75)")
    print("\n--- 负向事件样本 ---")
    for e in [x for x in all_events if x["direction"] == "negative"][:8]:
        print(f"  [{e['industry']}/强度{e['strength']:.1f}] {e['theme']}: {e['evidence'][0][:45]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
