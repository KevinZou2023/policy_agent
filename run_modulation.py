"""Run the fixed-MEAN_REVERT policy-modulation agent.

Policy-on runs call evaluate_policy + PolicyTradeVerdict judge and persist
``source=policy_modulation``. The policy-off arm is just deterministic
MEAN_REVERT and does not need an LLM; ``run_modulation_basket.py`` computes it
locally for the clean same-base ablation.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter

import tradingagents  # noqa: F401

from tradingagents.baseline import BaselineConfig, ModulationAgent
from tradingagents.baseline.runner import BaselineBatchRunner, build_dates
from tradingagents.baseline.strategy_lib import render_candidates, render_features


def _make_config(args) -> BaselineConfig:
    cfg = BaselineConfig()
    if args.no_policy:
        cfg.use_policy = False
    if getattr(args, "events", None):
        cfg.policy_events_path = args.events
    if getattr(args, "max_tilt", None) is not None:
        cfg.policy_max_tilt = args.max_tilt
    if getattr(args, "tradable_threshold", None) is not None:
        cfg.policy_tradable_threshold = args.tradable_threshold
    return cfg


def cmd_single(args) -> int:
    cfg = _make_config(args)
    result = ModulationAgent(cfg).run(args.ticker, args.date)
    ps = result.policy_signal
    v = result.verdict

    print("\n" + "=" * 78)
    print(f"# Regime 特征\n{render_features(result.features)}")
    print("\n# 候选策略（本臂固定使用 MEAN_REVERT）")
    print(render_candidates(result.candidates))
    print("\n" + "=" * 78)
    if ps.available:
        print(f"# 政策简报 — 行业={ps.industry} 状态={ps.state}")
        print(ps.brief_text)
    else:
        print("# 政策简报 — 不可用/无政策臂")
    print("\n" + "=" * 78)
    print("# 政策可交易性判官")
    print(f"  tradable        : {v.tradable:.2f}")
    print(f"  direction       : {v.direction}")
    print(f"  conviction      : {v.conviction:.2f}")
    print(f"  expected_horizon: {v.expected_horizon}")
    print(f"  already_priced  : {v.already_priced}")
    print(f"  base_mr         : {result.base_mr:.2f}")
    print(f"  policy_adj      : {result.policy_adj:+.2f}")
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
    print(f"modulation batch: {args.ticker}  {len(dates)} dates ({args.freq})  "
          f"use_policy={cfg.use_policy}  max_tilt={cfg.policy_max_tilt:.2f}  "
          f"tradable_threshold={cfg.policy_tradable_threshold:.2f}  concurrency={args.concurrency}")

    def _progress(date, result, error):
        if error:
            print(f"  {date}  ERROR  {error}")
        else:
            tag = f"policy={result.policy_signal.state}" if result.policy_signal.available else "policy=off"
            print(f"  {date}  base={result.base_mr:.2f} adj={result.policy_adj:+.2f} "
                  f"pos={result.final_position:.2f} tradable={result.verdict.tradable:.2f} "
                  f"dir={result.verdict.direction:7} H={result.verdict.expected_horizon:5} "
                  f"priced={str(result.verdict.already_priced):5} {tag}")

    runner = BaselineBatchRunner(cfg, mode="modulation")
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
        print(f"\n→ 篮子评测: python run_modulation_basket.py <suffix>")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Fixed MEAN_REVERT plus policy-tradability modulation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("single", help="run one (ticker, date)")
    p_single.add_argument("ticker")
    p_single.add_argument("date", help="YYYY-MM-DD")
    p_single.add_argument("--no-policy", action="store_true", help="ablation: fixed MEAN_REVERT only")
    p_single.add_argument("--events", help="override policy events jsonl path")
    p_single.add_argument("--max-tilt", type=float, help="max absolute policy tilt, default config=0.5")
    p_single.add_argument("--tradable-threshold", type=float, help="mute policy if tradable is below this value")
    p_single.set_defaults(func=cmd_single)

    p_batch = sub.add_parser("batch", help="run a date range and persist policy-modulated decisions")
    p_batch.add_argument("ticker")
    p_batch.add_argument("start", help="YYYY-MM-DD")
    p_batch.add_argument("end", help="YYYY-MM-DD")
    p_batch.add_argument("--freq", choices=["daily", "weekly"], default="weekly")
    p_batch.add_argument("--concurrency", type=int, default=1)
    p_batch.add_argument("--run-id", help="decision_run_id, e.g. mod_medical_policy_v1")
    p_batch.add_argument("--no-policy", action="store_true", help="ablation: fixed MEAN_REVERT only")
    p_batch.add_argument("--no-persist", action="store_true", help="don't write to daily_decisions")
    p_batch.add_argument("--events", help="override policy events jsonl path")
    p_batch.add_argument("--max-tilt", type=float, help="max absolute policy tilt, default config=0.5")
    p_batch.add_argument("--tradable-threshold", type=float, help="mute policy if tradable is below this value")
    p_batch.set_defaults(func=cmd_batch)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
