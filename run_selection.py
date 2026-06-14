"""Run the policy-aware **strategy-selection** agent.

The selection architecture: deterministic regime features + Market/News/Policy
agents → a Selector picks ONE traditional strategy archetype → that archetype
emits the position. Agents classify the regime (esp. the A-share policy
environment); the traditional strategy executes stably.

Usage:
    # one (ticker, date) — prints regime features, candidate strategies, choice
    python run_selection.py single 512010.SH 2024-06-03
    python run_selection.py single 512010.SH 2024-06-03 --no-policy   # ablation

    # batch over a range — persists to daily_decisions(source=baseline_selector)
    python run_selection.py batch 512010.SH 2024-01-01 2024-12-31 --freq weekly
    python run_selection.py batch 512010.SH 2024-01-01 2024-12-31 --freq weekly --no-policy --run-id sel_med_nopolicy

The batch prints the decision_run_id — feed it to the comparison backtest, e.g.
    python run_compare_runs.py 512010.SH 2024-01-01 2024-12-31 "<run_id>:选择(政策)" "<nopolicy_id>:选择(无政策)"
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter

import tradingagents  # noqa: F401 — side effect: load .env, strip proxy

from tradingagents.baseline import BaselineConfig, SelectionAgent
from tradingagents.baseline.runner import BaselineBatchRunner, build_dates
from tradingagents.baseline.strategy_lib import render_candidates, render_features


def _make_config(args) -> BaselineConfig:
    cfg = BaselineConfig()
    if args.no_policy:
        cfg.use_policy = False
    if getattr(args, "events", None):
        cfg.policy_events_path = args.events
    return cfg


def cmd_single(args) -> int:
    cfg = _make_config(args)
    agent = SelectionAgent(cfg)
    result = agent.run(args.ticker, args.date)

    print("\n" + "=" * 78)
    print(f"# Regime 特征\n{render_features(result.features)}")
    print("\n# 候选策略（确定性仓位）")
    print(render_candidates(result.candidates))
    print("\n" + "=" * 78)
    print(f"# 市场面 (Market Analyst)\n{result.market_report}")
    print("\n" + "=" * 78)
    print(f"# 新闻面 (News Analyst)\n{result.news_report}")
    print("\n" + "=" * 78)
    ps = result.policy_signal
    if ps.available:
        print(f"# 政策面 (Policy Gate 前置) — 行业={ps.industry} 状态={ps.state}")
        print(ps.brief_text)
    else:
        print("# 政策面 — 不可用（无行业映射/宽基/消融臂）")
    print("\n" + "=" * 78)
    print("# 选择 (Strategy Selector)")
    print(f"  chosen strategy : {result.chosen.value}")
    print(f"  target_position : {result.decision.target_position:.2f}")
    print(f"  confidence      : {result.verdict.confidence:.2f}")
    print(f"  rating(回测档位): {result.rating}")
    print(f"  rationale       : {result.verdict.rationale}")
    return 0


def cmd_batch(args) -> int:
    cfg = _make_config(args)
    dates = build_dates(args.start, args.end, frequency=args.freq)
    if not dates:
        print(f"no trading days in {args.start}..{args.end}", file=sys.stderr)
        return 1
    print(f"selection batch: {args.ticker}  {len(dates)} dates ({args.freq})  "
          f"use_policy={cfg.use_policy}  concurrency={args.concurrency}")

    def _progress(date, result, error):
        if error:
            print(f"  {date}  ERROR  {error}")
        else:
            tag = f"policy={result.policy_signal.state}" if result.policy_signal.available else "policy=off"
            print(f"  {date}  {result.chosen.value:11} pos={result.decision.target_position:.2f} "
                  f"conf={result.verdict.confidence:.2f}  {tag}")

    runner = BaselineBatchRunner(cfg, mode="selection")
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
    dist = Counter(summary["ratings"].values())
    print(f"rating 分布      : {dict(dist)}")
    if not args.no_persist:
        print(f"\n→ 回测对比: python run_compare_runs.py {args.ticker} {args.start} {args.end} "
              f"\"{summary['decision_run_id']}:选择\"")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="A-share policy-aware strategy-selection agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("single", help="run one (ticker, date)")
    p_single.add_argument("ticker")
    p_single.add_argument("date", help="YYYY-MM-DD")
    p_single.add_argument("--no-policy", action="store_true", help="ablation: hide policy from the selector")
    p_single.add_argument("--events", help="override policy events jsonl path")
    p_single.set_defaults(func=cmd_single)

    p_batch = sub.add_parser("batch", help="run a date range and persist decisions")
    p_batch.add_argument("ticker")
    p_batch.add_argument("start", help="YYYY-MM-DD")
    p_batch.add_argument("end", help="YYYY-MM-DD")
    p_batch.add_argument("--freq", choices=["daily", "weekly"], default="weekly")
    p_batch.add_argument("--concurrency", type=int, default=1)
    p_batch.add_argument("--run-id", help="decision_run_id (generated if omitted)")
    p_batch.add_argument("--no-policy", action="store_true", help="ablation: hide policy from the selector")
    p_batch.add_argument("--no-persist", action="store_true", help="don't write to daily_decisions")
    p_batch.add_argument("--events", help="override policy events jsonl path")
    p_batch.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
