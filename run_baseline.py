"""Run the baseline A-share agent.

A simple reference pipeline to benchmark against the full TradingAgents graph
and the Policy-Gate experiments. Importing ``tradingagents`` loads ``.env``
(provider keys, Tushare token), so run from the project root.

Usage:
    # one (ticker, date) — prints the three reports + the decision
    python run_baseline.py single 512010.SH 2024-06-03
    python run_baseline.py single 512010.SH 2024-06-03 --calibrated
    python run_baseline.py single 512010.SH 2024-06-03 --no-policy   # ablation

    # batch over a range — persists to daily_decisions(source=baseline_agent / baseline_calib)
    python run_baseline.py batch 512010.SH 2024-01-01 2024-12-31 --freq weekly
    python run_baseline.py batch 512010.SH 2024-01-01 2024-12-31 --freq weekly --calibrated --run-id med_calib
    python run_baseline.py batch 512010.SH 2024-01-01 2024-12-31 --freq weekly --no-policy --run-id med_nopolicy

The batch prints the decision_run_id at the end — feed it to your comparison
scripts, e.g.  python run_policygate_compare.py <run_id> 512010.SH
"""

from __future__ import annotations

import argparse
import logging
import sys

import tradingagents  # noqa: F401  — side effect: load .env, strip proxy

from tradingagents.baseline import BaselineAgent, BaselineConfig, CalibrationAgent
from tradingagents.baseline.base_signal import render_base_signal
from tradingagents.baseline.runner import BaselineBatchRunner, build_dates


def _make_config(args) -> BaselineConfig:
    cfg = BaselineConfig()
    if args.no_policy:
        cfg.use_policy = False
    if getattr(args, "events", None):
        cfg.policy_events_path = args.events
    return cfg


def cmd_single(args) -> int:
    cfg = _make_config(args)
    agent = CalibrationAgent(cfg) if args.calibrated else BaselineAgent(cfg)
    result = agent.run(args.ticker, args.date)

    print("\n" + "=" * 78)
    if args.calibrated:
        print(f"# 技术 base (MA Trend)\n{render_base_signal(result.base)}")
        print("\n" + "=" * 78)
        print("# 校准信号 (Calibration Agents)")
        for cal in [result.market_cal, result.news_cal, result.policy_cal]:
            state = "available" if cal.available else "off"
            print(
                f"- {cal.dimension:<6} {state:<9} signal={cal.signal:+.2f} "
                f"confidence={cal.confidence:.2f}  {cal.reasoning}"
            )
        print("\n" + "=" * 78)
        ps = result.policy_signal
        if ps.available:
            print(f"# 政策面原始门控 (Policy Gate) — 行业={ps.industry} 状态={ps.state} 倍率={ps.confidence_multiplier}")
            print(ps.brief_text)
        else:
            print("# 政策面原始门控 (Policy Gate) — 不可用（无行业映射或门控未配置）")
    else:
        print(f"# 市场面 (Market Analyst)\n{result.market_report}")
        print("\n" + "=" * 78)
        print(f"# 新闻面 (News Analyst)\n{result.news_report}")
        print("\n" + "=" * 78)
        ps = result.policy_signal
        if ps.available:
            print(f"# 政策面 (Policy Gate 前置) — 行业={ps.industry} 状态={ps.state} 倍率={ps.confidence_multiplier}")
            print(ps.brief_text)
        else:
            print("# 政策面 (Policy Gate 前置) — 不可用（无行业映射或门控未配置），本次仅用市场面+新闻面")
    print("\n" + "=" * 78)
    d = result.decision
    print(f"# 决策 (Trader)")
    print(f"  action          : {d.action.value}")
    print(f"  target_position : {d.target_position:.2f}")
    print(f"  confidence      : {d.confidence:.2f}")
    print(f"  rating(回测档位): {result.rating}")
    print(f"  reasoning       : {d.reasoning}")
    return 0


def cmd_batch(args) -> int:
    cfg = _make_config(args)
    dates = build_dates(args.start, args.end, frequency=args.freq)
    if not dates:
        print(f"no trading days in {args.start}..{args.end}", file=sys.stderr)
        return 1
    mode = "calibrated" if args.calibrated else "baseline"
    print(f"{mode} batch: {args.ticker}  {len(dates)} dates ({args.freq})  "
          f"use_policy={cfg.use_policy}  concurrency={args.concurrency}")

    def _progress(date, result, error):
        if error:
            print(f"  {date}  ERROR  {error}")
        else:
            d = result.decision
            if args.calibrated:
                tag = (
                    f"base={result.base.base_position:.2f} "
                    f"cal=({result.market_cal.signal:+.2f},"
                    f"{result.news_cal.signal:+.2f},"
                    f"{result.policy_cal.signal:+.2f})"
                )
            else:
                tag = f"policy={result.policy_signal.state}" if result.policy_signal.available else "policy=off"
            print(f"  {date}  {d.action.value:4} pos={d.target_position:.2f} conf={d.confidence:.2f}  {tag}")

    runner = BaselineBatchRunner(cfg, mode=mode)
    summary = runner.run(
        args.ticker, dates,
        decision_run_id=args.run_id,
        concurrency=args.concurrency,
        persist=not args.no_persist,
        progress=_progress,
    )

    print("\n" + "=" * 60)
    print(f"decision_run_id : {summary['decision_run_id']}")
    print(f"decisions       : {len(summary['ratings'])}  errors: {len(summary['errors'])}")
    print(f"demo_only       : {summary['demo_only']}")
    from collections import Counter
    dist = Counter(summary["ratings"].values())
    print(f"rating 分布      : {dict(dist)}")
    if not args.no_persist:
        print(f"\n→ 对比: python run_compare_runs.py {args.ticker} {args.start} {args.end} "
              f"\"{summary['decision_run_id']}:{mode}\"")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="A-share baseline agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("single", help="run one (ticker, date)")
    p_single.add_argument("ticker")
    p_single.add_argument("date", help="YYYY-MM-DD")
    p_single.add_argument("--calibrated", action="store_true", help="use MA base + market/news/policy calibration agents")
    p_single.add_argument("--no-policy", action="store_true", help="ablation: disable the policy gate")
    p_single.add_argument("--events", help="override policy events jsonl path")
    p_single.set_defaults(func=cmd_single)

    p_batch = sub.add_parser("batch", help="run a date range and persist decisions")
    p_batch.add_argument("ticker")
    p_batch.add_argument("start", help="YYYY-MM-DD")
    p_batch.add_argument("end", help="YYYY-MM-DD")
    p_batch.add_argument("--freq", choices=["daily", "weekly"], default="weekly")
    p_batch.add_argument("--concurrency", type=int, default=1)
    p_batch.add_argument("--run-id", help="decision_run_id (generated if omitted)")
    p_batch.add_argument("--calibrated", action="store_true", help="use MA base + market/news/policy calibration agents")
    p_batch.add_argument("--no-policy", action="store_true", help="ablation: disable the policy gate")
    p_batch.add_argument("--no-persist", action="store_true", help="don't write to daily_decisions")
    p_batch.add_argument("--events", help="override policy events jsonl path")
    p_batch.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
