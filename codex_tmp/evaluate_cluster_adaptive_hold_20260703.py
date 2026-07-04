"""Is there fire-SEQUENCE alpha the current re-fire mechanism doesn't capture?

This is the linchpin diagnostic for "should we bother with an LSTM": the only
thing a recurrent net could learn beyond the hand-coded gates is to read the
fire *pattern* (blitz vs drizzle) and hold accordingly. The current latch
already extends holds during clusters (each fire resets the H counter). So we
test whether an EXPLICIT cluster-adaptive hold beats fixed H=10 under the
champion config (noPriced gate). If a one-line interpretable rule captures it,
an LSTM adds complexity without insight; if a big gap remains, sequence
structure is under-exploited and an LSTM has something to learn.

RE excluded (per the "drop real estate" direction). 2023=recrawl, 2024/25=step2.
Zero LLM, engine backtests (costs incl), MR base fixed via base_mr.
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


def ret_pct(tk, s, e, w):
    m = BacktestEngine(strategy=TWS(ts_code=tk, weights=w), universe=[tk], start_date=s,
                       end_date=e, starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
                       liquidate_at_end=True, forbid_limit_up_down=True).run().metrics
    return round(m["total_return"] * 100, 4)


def fires_mask(rows):
    """noPriced champion gate: fire counts only if adj!=0 and not already_priced."""
    return [abs(float(r.get("policy_adj") or 0.0)) > 1e-9 and not bool(r.get("policy_already_priced"))
            for r in rows]


def latch(rows, *, H_iso, H_clu, W, thresh):
    """Cluster-adaptive: on a fresh fire, look back W bars; if >=thresh fires there
    (a blitz), hold H_clu, else hold H_iso. H_iso==H_clu reproduces fixed H."""
    mask = fires_mask(rows)
    ov, rem = 0.0, 0
    out = {}
    for i, r in enumerate(rows):
        d = str(r["trade_date"])
        if mask[i]:
            recent = sum(mask[max(0, i - W): i + 1])
            H = H_clu if recent >= thresh else H_iso
            ov, rem = float(r.get("policy_adj") or 0.0), H
        elif rem > 0:
            rem -= 1
        else:
            ov = 0.0
        out[d] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def main():
    # champion = H_iso=H_clu=10 (fixed). candidates vary the cluster arm.
    variants = [
        ("固定H10(冠军)", dict(H_iso=10, H_clu=10, W=7, thresh=3)),
        ("连发拿更久 10/20", dict(H_iso=10, H_clu=20, W=7, thresh=3)),
        ("零星拿更短 5/15", dict(H_iso=5, H_clu=15, W=7, thresh=3)),
        ("零星砍到3 3/12", dict(H_iso=3, H_clu=12, W=7, thresh=3)),
        ("极端 3/25", dict(H_iso=3, H_clu=25, W=10, thresh=4)),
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
            for name, kw in variants:
                edge = ret_pct(tk, s, e, latch(rows, **kw)) - b
                agg[name][year].append(edge)
        print(f"year {year} done", flush=True)

    print("\n=== 连发感知的自适应持有 (去房地产, n=5/年, noPriced门, edge vs MR pp) ===")
    print(f"{'变体':<16} {'2023':>8} {'2024':>8} {'2025':>8} {'三年均':>8}")
    for name, _ in variants:
        y23 = sum(agg[name][2023]) / 5
        y24 = sum(agg[name][2024]) / 5
        y25 = sum(agg[name][2025]) / 5
        print(f"{name:<16} {y23:>+7.2f} {y24:>+7.2f} {y25:>+7.2f} {(y23+y24+y25)/3:>+7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
