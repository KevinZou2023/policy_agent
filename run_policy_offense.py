"""Run the policy-only offense experiment.

Use this with shifted/leaked or oracle policy events to test whether policy can
carry long entries without MEAN_REVERT as the base.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter

import tradingagents  # noqa: F401

from tradingagents.baseline import BaselineConfig, PolicyOffenseAgent
from tradingagents.baseline.runner import BaselineBatchRunner, build_dates
from tradingagents.baseline.strategy_lib import render_features


def _make_config(args) -> BaselineConfig:
    cfg = BaselineConfig()
    if args.no_policy:
        cfg.use_policy = False
    if getattr(args, "events", None):
        cfg.policy_events_path = args.events
    cfg.policy_offense_threshold = args.offense_threshold
    cfg.policy_offense_max_position = args.max_position
    cfg.policy_offense_sizing = args.sizing
    return cfg


def cmd_single(args) -> int:
    cfg = _make_config(args)
    result = PolicyOffenseAgent(cfg).run(args.ticker, args.date)
    ps = result.policy_signal
    v = result.verdict

    print("\n" + "=" * 78)
    print(f"# Regime 特征\n{render_features(result.features)}")
    print("\n" + "=" * 78)
    if ps.available:
        print(f"# 政策简报 — 行业={ps.industry} 状态={ps.state}")
        print(ps.brief_text)
    else:
        print("# 政策简报 — 不可用/无政策臂")
    print("\n" + "=" * 78)
    print("# 政策进攻判定")
    print(f"  tradable        : {v.tradable:.2f}")
    print(f"  direction       : {v.direction}")
    print(f"  conviction      : {v.conviction:.2f}")
    print(f"  offense_score   : {result.offense_score:.2f}")
    print(f"  eligible        : {result.offense_eligible}")
    print(f"  threshold       : {result.offense_threshold:.2f}")
    print(f"  sizing          : {result.offense_sizing}")
    print(f"  final_position  : {result.final_position:.2f}")
    print(f"  rating(回测档位): {result.rating}")
    print(f"  rationale       : {v.rationale}")
    return 0


def cmd_batch(args) -> int:
    cfg = _make_config(args)
    dates = build_dates(args.start, args.end, frequency=args.freq)
    if not dates:
        print(f"no trading days in {args.start}..{args.end}", file=sys.stderr)
        return 1
    print(
        f"policy offense batch: {args.ticker}  {len(dates)} dates ({args.freq})  "
        f"use_policy={cfg.use_policy}  threshold={cfg.policy_offense_threshold:.2f}  "
        f"sizing={cfg.policy_offense_sizing}  max_position={cfg.policy_offense_max_position:.2f}  "
        f"concurrency={args.concurrency}"
    )

    def _progress(date, result, error):
        if error:
            print(f"  {date}  ERROR  {error}")
        else:
            tag = f"policy={result.policy_signal.state}" if result.policy_signal.available else "policy=off"
            print(
                f"  {date}  pos={result.final_position:.2f} eligible={result.offense_eligible} "
                f"score={result.offense_score:.2f} tradable={result.verdict.tradable:.2f} "
                f"dir={result.verdict.direction:7} {tag}"
            )

    runner = BaselineBatchRunner(cfg, mode="policy_offense")
    summary = runner.run(
        args.ticker,
        dates,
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
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Policy-only offense experiment")
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-policy", action="store_true", help="ablation: always cash")
    common.add_argument("--events", help="override policy events jsonl path")
    common.add_argument("--offense-threshold", type=float, default=0.6, help="minimum tradable for long entry")
    common.add_argument("--max-position", type=float, default=1.0, help="maximum target position")
    common.add_argument("--sizing", choices=["score", "binary"], default="score",
                        help="score uses tradable*conviction; binary uses max-position when eligible")

    p_single = sub.add_parser("single", parents=[common], help="run one (ticker, date)")
    p_single.add_argument("ticker")
    p_single.add_argument("date", help="YYYY-MM-DD")
    p_single.set_defaults(func=cmd_single)

    p_batch = sub.add_parser("batch", parents=[common], help="run a date range and persist decisions")
    p_batch.add_argument("ticker")
    p_batch.add_argument("start", help="YYYY-MM-DD")
    p_batch.add_argument("end", help="YYYY-MM-DD")
    p_batch.add_argument("--freq", choices=["daily", "weekly"], default="daily")
    p_batch.add_argument("--concurrency", type=int, default=1)
    p_batch.add_argument("--run-id", help="decision_run_id")
    p_batch.add_argument("--no-persist", action="store_true", help="don't write to daily_decisions")
    p_batch.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
