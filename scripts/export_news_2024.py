"""Export 2024 news summaries from ``news_articles`` to JSONL.

Pulls every doc with ``datetime`` in 2024 that has a non-empty ``summary``
(i.e. enrichment landed and didn't fail), and writes one JSON object per
line to ``exports/news_summary_2024.jsonl``.

Only the fields useful for downstream LLM / search consumption are kept:
``_id, datetime, src, title, summary``. Run from repo root so the .env
DEEPSEEK / MONGODB config picked up by ``tradingagents`` resolves correctly.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# Allow running as ``python scripts/export_news_2024.py`` from repo root —
# sys.path[0] is the script's own dir, so the repo root needs to be added
# explicitly for ``from tradingagents ...`` to resolve.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tradingagents import storage

COLLECTION = "news_articles"
START = "2024-01-01 00:00:00"
END = "2024-12-31 23:59:59"
OUT_PATH = REPO_ROOT / "exports" / "news_summary_2024.jsonl"
FIELDS = ("_id", "datetime", "src", "title", "summary")


def main() -> int:
    docs = storage.docs()

    # Range filter on the string datetime is OK because the stored format
    # ("YYYY-MM-DD HH:MM:SS") sorts lexicographically the same as chronologically.
    flt = {"datetime": {"$gte": START, "$lte": END}}
    total_in_year = docs.count(COLLECTION, flt)
    print(f"news_articles in 2024: {total_in_year}")

    rows = docs.find(COLLECTION, flt, sort=[("datetime", 1)])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped_no_summary = 0
    by_src: Counter[str] = Counter()
    by_month: Counter[str] = Counter()

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            summary = (r.get("summary") or "").strip()
            if not summary:
                skipped_no_summary += 1
                continue
            out = {k: r.get(k) for k in FIELDS}
            out["summary"] = summary
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            written += 1
            by_src[str(r.get("src") or "(unknown)")] += 1
            dt = str(r.get("datetime") or "")
            if len(dt) >= 7:
                by_month[dt[:7]] += 1

    size_mb = OUT_PATH.stat().st_size / 1024 / 1024
    print()
    print(f"Wrote {written} rows -> {OUT_PATH}  ({size_mb:.1f} MB)")
    print(f"Skipped (no summary / not enriched): {skipped_no_summary}")
    print()
    print("By source:")
    for src, n in by_src.most_common():
        print(f"  {src:<20} {n}")
    print()
    print("By month:")
    for ym in sorted(by_month):
        print(f"  {ym}  {by_month[ym]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
