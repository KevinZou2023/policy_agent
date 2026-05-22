"""CLI entry-point for ETF sync.

Examples:
    # Sync 510300 basic/daily/nav for one window
    python -m tradingagents.etf sync 510300.SH \\
        --basic --daily --nav --start 2026-03-01 --end 2026-04-30

    # Pull index constituents (needs Tushare 2000+ 积分 or falls back to CSI scraper)
    python -m tradingagents.etf sync 000300.SH --constituents --trade-date 2026-04-30

    # Quarterly portfolio
    python -m tradingagents.etf sync 510300.SH --holdings --period 20250331
"""

from __future__ import annotations

import argparse
import logging
import sys

from . import sync as _sync


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("python -m tradingagents.etf")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sync", help="sync ETF data into storage.docs()")
    s.add_argument("ts_code", help="ETF or index code (e.g. 510300.SH, 000300.SH)")
    s.add_argument("--basic", action="store_true", help="sync etf_basic")
    s.add_argument("--daily", action="store_true", help="sync etf_daily (needs --start/--end)")
    s.add_argument("--nav", action="store_true", help="sync etf_nav (needs --start/--end)")
    s.add_argument(
        "--constituents",
        action="store_true",
        help="sync etf_constituents (treats ts_code as index_code; needs --trade-date)",
    )
    s.add_argument(
        "--holdings",
        action="store_true",
        help="sync etf_holdings (quarterly portfolio; --period optional)",
    )
    s.add_argument("--start", help="start date YYYY-MM-DD (for --daily / --nav)")
    s.add_argument("--end", help="end date YYYY-MM-DD (for --daily / --nav)")
    s.add_argument("--trade-date", dest="trade_date", help="YYYY-MM-DD (for --constituents)")
    s.add_argument("--period", help="YYYYMMDD quarter-end (for --holdings)")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)

    if args.cmd != "sync":
        return 2

    if not any([args.basic, args.daily, args.nav, args.constituents, args.holdings]):
        print("nothing to do: pass at least one of --basic/--daily/--nav/--constituents/--holdings", file=sys.stderr)
        return 2

    results = []

    if args.basic:
        results.append(_sync.sync_basic(ts_codes=[args.ts_code]))

    if args.daily:
        if not (args.start and args.end):
            print("--daily requires --start and --end", file=sys.stderr)
            return 2
        results.append(_sync.sync_daily(args.ts_code, args.start, args.end))

    if args.nav:
        if not (args.start and args.end):
            print("--nav requires --start and --end", file=sys.stderr)
            return 2
        results.append(_sync.sync_nav(args.ts_code, args.start, args.end))

    if args.constituents:
        if not args.trade_date:
            print("--constituents requires --trade-date", file=sys.stderr)
            return 2
        results.append(_sync.sync_constituents(args.ts_code, args.trade_date))

    if args.holdings:
        results.append(_sync.sync_holdings(args.ts_code, period=args.period))

    for r in results:
        print(f"  {r['collection']:<22} source={r['source'] or '<none>':<10} written={r['written']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
