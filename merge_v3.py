"""Merge the Haiku v3 re-extraction (ev_*.jsonl) into a policy_gate events file.

Each ev_*.jsonl line is a raw event {policy_id, industry, direction, strength(0-5),
period, theme, evidence}. We join with the documents file for pub_date/source,
normalize strength 0-5 -> 0-1, and emit the policy_gate ``PolicyEvent`` schema.
2023 has no documents in the v2 export, so we keep v2's 2023 events as fallback
so the 2024 backtest's early-year lookback isn't empty.

Run after the full re-extraction workflow finishes.
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter

REC = r"E:\policy_gate\_reclean_full"
DOCS = r"E:\policy_gate\exports_full\policy_documents_v2.jsonl"
V2 = r"E:\policy_gate\exports_full\policy_events_3y.jsonl"
OUT = r"E:\policy_gate\exports_full\policy_events_v3.jsonl"


def main() -> int:
    # doc_id -> (pub_date, source_org)
    meta = {}
    for line in open(DOCS, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            meta[d["policy_id"]] = (d.get("publish_date"), d.get("source_org") or "")

    out = []
    seen_doc = Counter()
    files = sorted(glob.glob(os.path.join(REC, "ev_*.jsonl")))
    bad = 0
    for fp in files:
        for line in open(fp, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except Exception:
                bad += 1
                continue
            pid = e.get("policy_id")
            ind = (e.get("industry") or "").strip()
            if not pid or pid not in meta or not ind:
                continue
            try:
                s = int(e.get("strength", 0))
            except Exception:
                s = 0
            if s <= 0:
                continue
            pub, org = meta[pid]
            i = seen_doc[pid]
            seen_doc[pid] += 1
            ev = (e.get("evidence") or "·").strip() or "·"
            out.append({
                "event_id": f"{pid}_v3_{i}",
                "source_doc_id": pid,
                "source": org,
                "pub_date": pub,
                "industry": ind,
                "direction": e.get("direction", "neutral"),
                "period": e.get("period", "mid"),
                "theme": e.get("theme", "") or "",
                "tool_type": e.get("tool_type", "其他") or "其他",
                "strength": min(1.0, max(0.0, s / 5.0)),
                "evidence": [ev],
                "extract_confidence": 0.7,
            })

    # keep v2's 2023 events as early-year fallback
    n_2023 = 0
    for line in open(V2, encoding="utf-8"):
        if not line.strip():
            continue
        e = json.loads(line)
        pd = str(e.get("pub_date") or "")
        if pd.startswith("2023"):
            out.append(e)
            n_2023 += 1

    with open(OUT, "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")

    n = len(out)
    v3 = [e for e in out if not str(e.get("pub_date") or "").startswith("2023")]
    dirs = Counter(e["direction"] for e in v3)
    nd = len({e["source_doc_id"] for e in v3})
    print(f"合并 {len(files)} 个 ev 文件，坏行 {bad}")
    print(f"v3 事件(2024-25) = {len(v3)}  + v2 的 2023 事件 {n_2023}  = 总 {n}")
    print(f"v3 方向: {dict(dirs)}")
    print(f"v3 负向率 = {dirs.get('negative', 0) / len(v3) * 100:.1f}%   (v2 = 4.7%)")
    print(f"v3 平均挂行业/文档 = {len(v3) / nd:.2f}   (v2 = 2.75)")
    print(f"\n写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
