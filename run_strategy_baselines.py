"""Backtest each deterministic strategy archetype on its own (no LLM).

This is the paper's "best fixed single strategy" baseline arm (C): it shows the
upper envelope the policy-aware selector is trying to beat, and isolates how much
(if any) the agent selection adds over just running a fixed rule.

Each archetype's PIT-safe target position is computed at every decision date
(same dates / frequency the agent arms use) and replayed through the same
backtest engine (TargetWeightSeries, ETF T+1 costs, 10bps slippage,
liquidate-at-end) as ``run_compare_runs.py`` — so it's apples-to-apples.

Usage:
    python run_strategy_baselines.py 512010.SH 2024-01-01 2024-12-31 [--freq weekly]
    # optionally fold in persisted agent runs for a single combined table:
    python run_strategy_baselines.py 512010.SH 2024-01-01 2024-12-31 \
        --runs "sel_policy:选择(政策)" "sel_nopolicy:选择(无政策)"
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import tradingagents  # noqa: F401 — load .env
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.runner import build_dates
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies


@dataclass
class TargetWeightSeries(Strategy):
    """Replay a {date -> target weight} series (same as run_compare_runs.py)."""

    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"
        self.state.setdefault("current_target", 0.0)

    def _eff(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, pf):
        if self.ts_code not in bars:
            return []
        t = self._eff(date)
        if t is None:
            return []
        eq = pf.equity()
        cur = pf.position(self.ts_code).market_value() / eq if eq > 0 else 0.0
        if abs(cur - t) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=t, reason=date)]


def _bt(ticker, start, end, weights):
    return BacktestEngine(
        strategy=TargetWeightSeries(ts_code=ticker, weights=weights),
        universe=[ticker], start_date=start, end_date=end,
        starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    ).run().metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Backtest deterministic strategy archetypes")
    ap.add_argument("ticker")
    ap.add_argument("start")
    ap.add_argument("end")
    ap.add_argument("--freq", choices=["daily", "weekly"], default="weekly")
    ap.add_argument("--runs", nargs="*", default=[], help="persisted run_id:label to fold in")
    args = ap.parse_args()

    dates = build_dates(args.start, args.end, frequency=args.freq)
    if not dates:
        print("no trading days in range")
        return 1

    # Fetch the close series ONCE (wide enough for MA60 before the first date),
    # then slice by decision date — deterministic + PIT-safe, no refetch per date.
    from datetime import datetime
    span_days = (datetime.strptime(args.end, "%Y-%m-%d") - datetime.strptime(args.start, "%Y-%m-%d")).days
    all_closes = load_closes(args.ticker, args.end, calendar_lookback_days=span_days + 260)

    # Per archetype, build its {date -> position} series across the decision dates.
    series: dict[StrategyChoice, dict] = {c: {} for c in StrategyChoice}
    for d in dates:
        sub = [(dt, c) for dt, c in all_closes if dt <= d]
        feat = compute_regime_features(sub)
        cand = run_all_strategies(sub, feat)
        for choice in StrategyChoice:
            out = cand.get(choice)
            series[choice][d] = out.target_position if out is not None else 0.0

    print(f"\n=== 固定策略基线回测 ({args.ticker} {args.start}~{args.end}, {args.freq}, ETF T+1) ===\n")
    rows = []

    for choice in StrategyChoice:
        w = series[choice]
        avg = sum(w.values()) / len(w) if w else 0.0
        m = _bt(args.ticker, args.start, args.end, w)
        rows.append((choice.value, m, avg))

    # Optional: fold in persisted agent runs from daily_decisions.
    docs = storage.docs()
    for spec in args.runs:
        rid, _, label = spec.partition(":")
        label = label or rid
        rdocs = list(docs.find("daily_decisions", {"decision_run_id": rid}))
        if not rdocs:
            print(f"[{label}] 无决策数据 (run_id={rid})")
            continue
        w = {x["trade_date"]: x.get("target_position", 0) for x in rdocs if x.get("target_position") is not None}
        avg = sum(w.values()) / len(w) if w else 0.0
        rows.append((label, _bt(args.ticker, args.start, args.end, w), avg))

    # B&H
    bnh = BacktestEngine(
        strategy=BuyAndHold(ts_code=args.ticker), universe=[args.ticker],
        start_date=args.start, end_date=args.end, starting_cash=1_000_000,
        costs=ETF_COSTS, slippage_bps=10, liquidate_at_end=True, forbid_limit_up_down=True,
    ).run().metrics
    rows.append(("B&H 基准", bnh, 1.0))

    print(f"{'策略':<22}{'收益':>10}{'Sharpe':>10}{'maxDD':>10}{'Calmar':>9}{'均仓':>7}{'trades':>8}")
    for label, m, avg in rows:
        print(f"{label:<22}{m['total_return']*100:>+9.2f}%{m['sharpe']:>10.3f}"
              f"{m['max_drawdown']*100:>+9.2f}%{m.get('calmar', 0):>9.3f}{avg:>7.2f}{m['trade_count']:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
