"""CLI for the news syncer.

Example:
    # Pull sina short news + sina major_news + cctv for September 2024,
    # plus a buffer week each side so look-back windows have material:
    python -m tradingagents.news sync \\
        --start 2024-08-26 --end 2024-10-15 \\
        --news sina,cls --major-news 新浪财经 --cctv

    # Single source dry-run (one day):
    python -m tradingagents.news sync \\
        --start 2024-09-24 --end 2024-09-24 \\
        --major-news 新浪财经
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from .sync import sync_window
from .enrich import enrich_window


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("python -m tradingagents.news")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sync", help="sync Tushare news into storage.docs")
    s.add_argument("--start", required=True, help="YYYY-MM-DD (inclusive)")
    s.add_argument("--end", required=True, help="YYYY-MM-DD (inclusive)")
    s.add_argument(
        "--news", default="",
        help="comma-separated short news sources (e.g. sina,cls,wallstreetcn,10jqka,eastmoney,yicai)",
    )
    s.add_argument(
        "--major-news", default="",
        help="comma-separated long news sources (e.g. '新浪财经,财新,中证,华尔街见闻')",
    )
    s.add_argument(
        "--cctv", action="store_true", help="include CCTV evening news transcripts",
    )

    e = sub.add_parser("enrich", help="add priority/sentiment/relevance tags via LLM")
    e.add_argument("--start", help="YYYY-MM-DD (inclusive)")
    e.add_argument("--end", help="YYYY-MM-DD (inclusive)")
    e.add_argument("--limit", type=int, default=None, help="cap on rows fetched (handy for sanity-check)")
    e.add_argument("--batch-size", type=int, default=20)
    e.add_argument("--concurrency", type=int, default=20)
    e.add_argument("--model", default="deepseek-chat")
    e.add_argument("--redo", action="store_true", help="re-enrich rows that already have tags")
    return p


def _progress(step: int, total: int, label: str) -> None:
    bar_len = 24
    pct = step / total if total else 1.0
    filled = int(bar_len * pct)
    bar = "█" * filled + "·" * (bar_len - filled)
    sys.stdout.write(f"\r  [{bar}] {step}/{total}  {label:<40}")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)

    if args.cmd == "enrich":
        return _run_enrich(args)
    if args.cmd != "sync":
        return 2

    news_sources = [s.strip() for s in args.news.split(",") if s.strip()]
    major = [s.strip() for s in args.major_news.split(",") if s.strip()]

    if not (news_sources or major or args.cctv):
        print("Nothing to do: pass --news, --major-news, or --cctv", file=sys.stderr)
        return 2

    t0 = time.time()
    print(f"Syncing news {args.start} -> {args.end}")
    if news_sources:
        print(f"  short news sources : {news_sources}")
    if major:
        print(f"  long news sources  : {major}")
    if args.cctv:
        print("  cctv               : yes")
    print()

    result = sync_window(
        args.start, args.end,
        news_sources=news_sources or None,
        major_news_sources=major or None,
        include_cctv=args.cctv,
        progress_cb=_progress,
    )

    elapsed = time.time() - t0
    print()
    print()
    print(f"Done in {elapsed:.0f}s")
    for endpoint, n in result["written"].items():
        print(f"  {endpoint:<12} {n} new rows")
    print(f"  total        {result['total_written']}")
    return 0


def _run_enrich(args) -> int:
    t0 = time.time()
    print(f"Enriching news_articles  start={args.start} end={args.end} limit={args.limit}")
    print(f"  model={args.model}  batch_size={args.batch_size}  concurrency={args.concurrency}")
    print()
    result = enrich_window(
        start=args.start, end=args.end, limit=args.limit,
        batch_size=args.batch_size, concurrency=args.concurrency,
        model=args.model, skip_already_enriched=not args.redo,
        progress_cb=_progress,
    )
    elapsed = time.time() - t0
    print()
    print()
    print(f"Done in {elapsed:.0f}s")
    for k, v in result.items():
        print(f"  {k:<10} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
