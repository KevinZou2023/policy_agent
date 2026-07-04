"""Is the accumulate cell SMARTER or just BIGGER (leverage)?

The accumulate cell reaches 0.6 exposure during blitzes vs the hard latch's
0.5 cap, so it naturally carries more average exposure -> more in up years,
more loss in the down year. That is the signature of leverage, not timing
skill. Decisive control: scale the HARD latch overlay by a gain g. If
hard-latch x g matches accumulate on returns AND matches/beats on Sharpe,
accumulate is just a leverage knob (trivially available to any arm) and is
not a mechanism contribution. If accumulate has clearly better Sharpe at
matched exposure, it is real.

Reports per-year basket: edge, Sharpe, turnover. RE excluded. Zero LLM.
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


def bt(tk, s, e, w):
    m = BacktestEngine(strategy=TWS(ts_code=tk, weights=w), universe=[tk], start_date=s,
                       end_date=e, starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
                       liquidate_at_end=True, forbid_limit_up_down=True).run().metrics
    return m["total_return"] * 100, m["sharpe"]


def turnover(dates, w):
    prev, t = 0.0, 0.0
    for d in dates:
        t += abs(w[d] - prev)
        prev = w[d]
    return t


def fresh(r):
    return abs(float(r.get("policy_adj") or 0.0)) > 1e-9 and not bool(r.get("policy_already_priced"))


def latch_gain(rows, g, H=10):
    ov, rem, out = 0.0, 0, {}
    for r in rows:
        if fresh(r):
            ov, rem = float(r.get("policy_adj") or 0.0) * g, H
        elif rem > 0:
            rem -= 1
        else:
            ov = 0.0
        out[str(r["trade_date"])] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def accum(rows, lam, cap):
    ov, out = 0.0, {}
    for r in rows:
        ov = lam * ov
        if fresh(r):
            ov = clipc(ov + float(r.get("policy_adj") or 0.0), cap)
        out[str(r["trade_date"])] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def main():
    variants = [
        ("硬latch g1.0(冠军)", lambda rows: latch_gain(rows, 1.0)),
        ("硬latch g1.5", lambda rows: latch_gain(rows, 1.5)),
        ("硬latch g2.0", lambda rows: latch_gain(rows, 2.0)),
        ("累积 λ0.90 cap0.6", lambda rows: accum(rows, 0.90, 0.6)),
    ]
    agg = {n: {y: {"edge": [], "sh": [], "to": []} for y in PANEL} for n, _ in variants}
    for year, rids in PANEL.items():
        for rid in rids:
            rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
            tk = str(rows[0]["ticker"])
            dates = [str(r["trade_date"]) for r in rows]
            s, e = dates[0], dates[-1]
            base = {str(r["trade_date"]): clip01(float(r.get("base_mr") or 0.0)) for r in rows}
            br, bsh = bt(tk, s, e, base)
            bto = turnover(dates, base)
            for n, fn in variants:
                w = fn(rows)
                r, sh = bt(tk, s, e, w)
                agg[n][year]["edge"].append(r - br)
                agg[n][year]["sh"].append(sh - bsh)
                agg[n][year]["to"].append(turnover(dates, w) - bto)
        print(f"year {year} done", flush=True)

    print("\n=== 累积是更聪明还是只是更大? (去房地产, n=5/年, vs MR) ===")
    print(f"{'变体':<20} {'年':>5} {'edge_pp':>8} {'ΔSharpe':>9} {'Δ换手':>7}")
    for n, _ in variants:
        for y in (2023, 2024, 2025):
            d = agg[n][y]
            print(f"{n:<20} {y:>5} {sum(d['edge'])/5:>+7.2f} {sum(d['sh'])/5:>+8.3f} {sum(d['to'])/5:>+6.1f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
