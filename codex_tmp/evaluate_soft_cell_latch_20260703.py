"""Combine latest-brief (the winner) with an LSTM-style SOFT position cell.

Insight: all prior LSTM-mimics changed the BRIEF (what the judge reads); latest
won there. But the real LSTM memory is the POSITION cell, and that layer is
still the crudest possible thing: a hard "hold exactly H bars then drop to 0"
counter. We never gave it the LSTM treatment. So keep the latest-brief judge
outputs untouched, and replace the hard latch with a soft leaky/accumulating
cell:

    cell_t = lambda * cell_{t-1} + input_t        (input=adj if fresh fire else 0)

- leaky   : on a fresh fire OVERWRITE cell=adj, else decay by lambda. Soft
            version of the hard latch (no cliff at H).
- accum   : decay then ADD adj on fresh fire, clipped. A blitz (cluster of
            fires) builds a BIGGER cell -> bigger position exactly on acute
            accelerating events, which is where all the timing alpha lives.

noPriced gate = input gate (rehash fires write nothing). RE excluded.
2023=recrawl, 2024/25=step2. Zero LLM, engine backtests (costs incl).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Signal, Strategy

PANEL = {
    2023: [
        "auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702",
    ],
    2024: [
        "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701",
        "mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
        "mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
        "mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
        "mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702",
    ],
    2025: [
        "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
    ],
}


@dataclass
class TWS(Strategy):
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


def clip01(x):
    return max(0.0, min(1.0, float(x)))


def clipc(x, cap):
    return max(-cap, min(cap, float(x)))


def ret_pct(tk, s, e, w):
    m = BacktestEngine(strategy=TWS(ts_code=tk, weights=w), universe=[tk], start_date=s,
                       end_date=e, starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
                       liquidate_at_end=True, forbid_limit_up_down=True).run().metrics
    return round(m["total_return"] * 100, 4)


def fresh_fire(r):
    return abs(float(r.get("policy_adj") or 0.0)) > 1e-9 and not bool(r.get("policy_already_priced"))


def hard_latch(rows, H=10):
    ov, rem, out = 0.0, 0, {}
    for r in rows:
        if fresh_fire(r):
            ov, rem = float(r.get("policy_adj") or 0.0), H
        elif rem > 0:
            rem -= 1
        else:
            ov = 0.0
        out[str(r["trade_date"])] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def leaky(rows, lam):
    ov, out = 0.0, {}
    for r in rows:
        if fresh_fire(r):
            ov = float(r.get("policy_adj") or 0.0)   # overwrite
        else:
            ov = lam * ov                            # soft decay, no cliff
        out[str(r["trade_date"])] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def accum(rows, lam, cap):
    ov, out = 0.0, {}
    for r in rows:
        ov = lam * ov                                # decay every bar
        if fresh_fire(r):
            ov = clipc(ov + float(r.get("policy_adj") or 0.0), cap)   # blitz builds up
        out[str(r["trade_date"])] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def main():
    variants = [
        ("硬latch H10(冠军)", lambda rows: hard_latch(rows, 10)),
        ("软衰减 λ0.85", lambda rows: leaky(rows, 0.85)),
        ("软衰减 λ0.90", lambda rows: leaky(rows, 0.90)),
        ("累积 λ0.85 cap0.5", lambda rows: accum(rows, 0.85, 0.5)),
        ("累积 λ0.90 cap0.6", lambda rows: accum(rows, 0.90, 0.6)),
    ]
    agg = {name: {y: [] for y in PANEL} for name, _ in variants}
    for year, rids in PANEL.items():
        for rid in rids:
            rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
            tk = str(rows[0]["ticker"])
            dates = [str(r["trade_date"]) for r in rows]
            s, e = dates[0], dates[-1]
            base = {str(r["trade_date"]): clip01(float(r.get("base_mr") or 0.0)) for r in rows}
            b = ret_pct(tk, s, e, base)
            for name, fn in variants:
                agg[name][year].append(ret_pct(tk, s, e, fn(rows)) - b)
        print(f"year {year} done", flush=True)

    print("\n=== latest + 软LSTM记忆单元 (去房地产, n=5/年, noPriced输入门, edge vs MR pp) ===")
    print(f"{'变体':<20} {'2023':>8} {'2024':>8} {'2025':>8} {'三年均':>8} {'三年皆正':>8}")
    for name, _ in variants:
        ys = [sum(agg[name][y]) / 5 for y in (2023, 2024, 2025)]
        allpos = "是" if all(v > 0 for v in ys) else ""
        print(f"{name:<20} {ys[0]:>+7.2f} {ys[1]:>+7.2f} {ys[2]:>+7.2f} {sum(ys)/3:>+7.2f} {allpos:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
