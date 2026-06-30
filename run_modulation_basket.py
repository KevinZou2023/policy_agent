"""Basket evaluation for fixed MEAN_REVERT plus policy modulation.

Compares the clean same-base ablation:

    pure MR / MR + policy modulation / buy-and-hold

The pure-MR arm is deterministic and computed locally; only the policy
modulation arm is read from persisted ``daily_decisions`` rows.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.runner import build_dates
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies

START, END = "2024-01-01", "2024-12-31"

# Run-id scheme: mod_<slug>_policy_<suffix>. Pass suffix as argv[1] (default v1).
SUFFIX = (sys.argv[1] if len(sys.argv) > 1 else "v1").lstrip("_")

# (label, ticker, group, slug)
SECTORS = [
    ("煤炭", "515220.SH", "A", "coal"),
    ("钢铁", "515210.SH", "A", "steel"),
    ("有色", "512400.SH", "A", "metal"),
    ("房地产", "512200.SH", "A", "realestate"),
    ("传媒", "512980.SH", "A", "media"),
    ("医药", "512010.SH", "B", "medical"),
    ("半导体", "512480.SH", "B", "semi"),
    ("白酒", "512690.SH", "B", "liquor"),
    ("计算机", "512720.SH", "B", "computer"),
    ("新能源车", "515030.SH", "B", "newenergy"),
]


@dataclass
class TW(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._s = sorted(self.weights)
        self.name = "tw"
        self.state.setdefault("current_target", 0.0)

    def _eff(self, d):
        for x in reversed(self._s):
            if x <= d:
                return self.weights[x]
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


def _bt(tk, strat):
    return BacktestEngine(
        strategy=strat, universe=[tk], start_date=START, end_date=END,
        starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    ).run().metrics


def _fixed_mr_series(tk):
    dates = build_dates(START, END, "weekly")
    span = (datetime.strptime(END, "%Y-%m-%d") - datetime.strptime(START, "%Y-%m-%d")).days
    allc = load_closes(tk, END, span + 260)
    out = {}
    for d in dates:
        sub = [(dt, c) for dt, c in allc if dt <= d]
        f = compute_regime_features(sub)
        cand = run_all_strategies(sub, f)
        out[d] = cand.get(StrategyChoice.MEAN_REVERT, cand[StrategyChoice.CASH]).target_position
    return out


def _series_from_run(rid):
    rows = list(storage.docs().find("daily_decisions", {"decision_run_id": rid}))
    return {r["trade_date"]: r.get("target_position", 0) for r in rows if r.get("target_position") is not None}


def _metrics_for_weights(tk, weights):
    if not weights:
        return None
    return _bt(tk, TW(ts_code=tk, weights=weights))


def _fmt_ret(m):
    return "%+7.2f%%" % (m["total_return"] * 100)


def _fmt_sharpe(m):
    return "%+6.2f" % m["sharpe"]


def _fmt_dd(m):
    return "%+7.2f%%" % (m["max_drawdown"] * 100)


def _avg(rows, key, arm, subset=None):
    rs = subset if subset is not None else rows
    vals = [r[arm][key] for r in rs if r.get(arm)]
    return sum(vals) / len(vals) if vals else 0.0


def main() -> int:
    rows = []
    print(f"\n=== MR 政策调制篮子评测 ({START}~{END}, weekly, ETF T+1, suffix={SUFFIX}) ===\n")
    print("%-7s %-3s %-18s %8s %7s %8s %7s %8s %7s" % (
        "板块", "组", "run_id", "MR收益", "MR夏普", "调制收益", "调制夏普", "B&H收益", "B&H夏普",
    ))
    for label, tk, grp, slug in SECTORS:
        rid = f"mod_{slug}_policy_{SUFFIX}"
        mr = _metrics_for_weights(tk, _fixed_mr_series(tk))
        mod = _metrics_for_weights(tk, _series_from_run(rid))
        bh = _bt(tk, BuyAndHold(ts_code=tk))
        if mod is None:
            print(f"{label:<7} {grp:<3} {rid:<18} 决策缺失")
            continue
        rows.append({"label": label, "grp": grp, "mr": mr, "mod": mod, "bh": bh})
        print("%-7s %-3s %-18s %8s %7s %8s %7s %8s %7s" % (
            label, grp, rid,
            _fmt_ret(mr), _fmt_sharpe(mr),
            _fmt_ret(mod), _fmt_sharpe(mod),
            _fmt_ret(bh), _fmt_sharpe(bh),
        ))
        print(" " * 31 + "DD: MR %s | 调制 %s | B&H %s | 政策Δ %+6.2fpp / Sharpe %+5.2f / DD %+5.2fpp" % (
            _fmt_dd(mr), _fmt_dd(mod), _fmt_dd(bh),
            (mod["total_return"] - mr["total_return"]) * 100,
            mod["sharpe"] - mr["sharpe"],
            (mod["max_drawdown"] - mr["max_drawdown"]) * 100,
        ))

    if not rows:
        print("\n无调制决策数据。先跑 run_modulation.py batch ... --run-id mod_<slug>_policy_<suffix>")
        return 1

    a = [r for r in rows if r["grp"] == "A"]
    b = [r for r in rows if r["grp"] == "B"]

    def _print_avg(title, subset=None):
        mr_ret = _avg(rows, "total_return", "mr", subset) * 100
        mod_ret = _avg(rows, "total_return", "mod", subset) * 100
        bh_ret = _avg(rows, "total_return", "bh", subset) * 100
        mr_sh = _avg(rows, "sharpe", "mr", subset)
        mod_sh = _avg(rows, "sharpe", "mod", subset)
        bh_sh = _avg(rows, "sharpe", "bh", subset)
        mr_dd = _avg(rows, "max_drawdown", "mr", subset) * 100
        mod_dd = _avg(rows, "max_drawdown", "mod", subset) * 100
        bh_dd = _avg(rows, "max_drawdown", "bh", subset) * 100
        print(title)
        print("  total_return: MR %+6.2f%% | 调制 %+6.2f%% | B&H %+6.2f%% | 政策Δ %+6.2fpp" %
              (mr_ret, mod_ret, bh_ret, mod_ret - mr_ret))
        print("  Sharpe      : MR %+6.2f  | 调制 %+6.2f  | B&H %+6.2f  | 政策Δ %+6.2f" %
              (mr_sh, mod_sh, bh_sh, mod_sh - mr_sh))
        print("  max_drawdown: MR %+6.2f%% | 调制 %+6.2f%% | B&H %+6.2f%% | 政策Δ %+6.2fpp" %
              (mr_dd, mod_dd, bh_dd, mod_dd - mr_dd))

    print("\n--- 篮子均值 (等权) ---")
    _print_avg("全篮子")
    print("\n--- 政策边际分组 (调制 - 纯MR) ---")
    _print_avg("A组(可转空)", a)
    _print_avg("B组(单边看多/常数喊话风险)", b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
