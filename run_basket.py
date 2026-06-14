"""Multi-sector basket evaluation — the cross-regime generalization test.

Per-sector, the selector only ~matches the best fixed strategy; the point of a
basket is that *no single fixed strategy wins every regime*, so an adaptive
selector can beat them all on the average. This script reports:

  1. per-sector: selector(policy) / selector(no-policy) / their policy marginal,
     vs the best fixed (MEAN_REVERT / TREND) and B&H;
  2. basket averages (equal-weight) for every strategy — the headline;
  3. policy marginal split by group: A = policy DB has real negatives (avoidance
     can show), B = policy DB is one-sided bullish (expect ~neutral).

Run after the selector batches are persisted (run-ids below). Deterministic +
backtest only — no LLM.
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

# Run-id scheme: sel_<slug>_<arm><SUFFIX>. Pass the suffix as argv[1] (default _p1).
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_p1"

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


def _fixed_series(tk):
    dates = build_dates(START, END, "weekly")
    span = (datetime.strptime(END, "%Y-%m-%d") - datetime.strptime(START, "%Y-%m-%d")).days
    allc = load_closes(tk, END, span + 260)
    out = {c: {} for c in StrategyChoice}
    for d in dates:
        sub = [(dt, c) for dt, c in allc if dt <= d]
        f = compute_regime_features(sub)
        cand = run_all_strategies(sub, f)
        for c in StrategyChoice:
            out[c][d] = cand[c].target_position if c in cand else 0.0
    return out


def _series_from_run(rid):
    rows = list(storage.docs().find("daily_decisions", {"decision_run_id": rid}))
    return {r["trade_date"]: r.get("target_position", 0) for r in rows if r.get("target_position") is not None}


def _ret(tk, weights):
    if not weights:
        return None
    return _bt(tk, TW(ts_code=tk, weights=weights))["total_return"] * 100


def main() -> int:
    rows = []
    print(f"\n=== 篮子评测 ({START}~{END}, weekly, ETF T+1) ===\n")
    print("%-7s %-3s %8s %8s %7s %9s %8s %8s" % ("板块", "组", "选择政策", "选择无政", "政策Δ", "MEAN_REV", "TREND", "B&H"))
    for label, tk, grp, slug in SECTORS:
        pol, nop = f"sel_{slug}_policy{SUFFIX}", f"sel_{slug}_nopolicy{SUFFIX}"
        fs = _fixed_series(tk)
        mr = _ret(tk, fs[StrategyChoice.MEAN_REVERT])
        tr = _ret(tk, fs[StrategyChoice.TREND])
        bh = _bt(tk, BuyAndHold(ts_code=tk))["total_return"] * 100
        p = _ret(tk, _series_from_run(pol))
        n = _ret(tk, _series_from_run(nop))
        if p is None or n is None:
            print(f"{label:<7} {grp:<3} 决策缺失 (pol={pol} 有={p is not None}, nop={nop} 有={n is not None})")
            continue
        delta = p - n
        rows.append({"label": label, "grp": grp, "pol": p, "nop": n, "delta": delta, "mr": mr, "tr": tr, "bh": bh})
        print("%-7s %-3s %+7.2f%% %+7.2f%% %+6.2f %+8.2f%% %+7.2f%% %+7.2f%%" % (label, grp, p, n, delta, mr, tr, bh))

    if not rows:
        print("\n无数据。")
        return 1

    def avg(key, subset=None):
        rs = subset if subset is not None else rows
        return sum(r[key] for r in rs) / len(rs) if rs else 0.0

    a = [r for r in rows if r["grp"] == "A"]
    b = [r for r in rows if r["grp"] == "B"]
    print("\n--- 篮子均值 (等权) ---")
    print("选择器(政策) = %+.2f%%    选择器(无政策) = %+.2f%%" % (avg("pol"), avg("nop")))
    print("MEAN_REVERT  = %+.2f%%    TREND         = %+.2f%%    B&H = %+.2f%%" % (avg("mr"), avg("tr"), avg("bh")))
    print("\n--- 政策边际 (政策 − 无政策) ---")
    print("全篮子 = %+.2fpp   |   A组(可转空) = %+.2fpp   |   B组(单边看多) = %+.2fpp" % (
        avg("delta"), avg("delta", a), avg("delta", b)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
