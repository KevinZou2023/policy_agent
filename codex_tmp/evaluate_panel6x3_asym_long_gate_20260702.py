"""6x3 panel: asymmetric long-gate scan on the latch overlay (zero LLM).

Question: does making the BULLISH side stricter help, while bearish always passes?
    long fire  : needs policy_tradable >= tau to (re)latch; else ignored
    short fire : always passes (bearish is the informative side)
tau=0 reproduces the tau0 baseline; tau=9.9 mutes all longs (bear-only extreme).
MR base fixed via row base_mr. H in {5, 10}.
"""

from __future__ import annotations

import json
import os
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

OUT = ROOT / "codex_tmp" / "panel6x3_asym_long_gate_20260702.json"
TAUS = [0.0, 0.5, 0.6, 0.7, 9.9]
HS = [5, 10]

PANEL = [
    ("auto2023_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", 2023),
    ("mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", 2023),
    ("mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", 2023),
    ("mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", 2023),
    ("mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_mapfix_step2_20260701", 2023),
    ("mod2023_realestate_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", 2023),
    ("mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", 2024),
    ("mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", 2024),
    ("mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", 2024),
    ("mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", 2024),
    ("mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702", 2024),
    ("mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_realestate_mr_policy_alljudge_usable_leak5_daily_c20_step2_20260702", 2025),
]

PANEL_RECRAWL2023 = [
    ("auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702", 2023),
    ("mod2023_realestate_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
]


@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"
        self.state.setdefault("current_target", 0.0)

    def _effective_target(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, pf):
        if self.ts_code not in bars:
            return []
        target = self._effective_target(date)
        if target is None:
            return []
        equity = pf.equity()
        current = pf.position(self.ts_code).market_value() / equity if equity > 0 else 0.0
        if abs(current - target) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=target, reason=date)]


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ret_pct(ticker: str, start: str, end: str, weights: dict) -> float:
    m = BacktestEngine(
        strategy=TargetWeightSeries(ts_code=ticker, weights=weights),
        universe=[ticker],
        start_date=start,
        end_date=end,
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=10,
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run().metrics
    return round(m["total_return"] * 100, 4)


def asym_latch(rows: list[dict], horizon: int, tau_long: float) -> dict[str, float]:
    overlay, remaining = 0.0, 0
    weights = {}
    for row in rows:
        d = str(row["trade_date"])
        adj = float(row.get("policy_adj") or 0.0)
        tradable = float(row.get("policy_tradable") or 0.0)
        passes = (adj < 0) or (tradable >= tau_long)  # shorts always pass
        if abs(adj) > 1e-9 and passes:
            overlay, remaining = adj, horizon
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        weights[d] = clip01(float(row.get("base_mr") or 0.0) + overlay)
    return weights


def main() -> int:
    panel = PANEL_RECRAWL2023 if os.environ.get("PANEL_VARIANT") == "recrawl2023" else PANEL
    out = ROOT / "codex_tmp" / "panel6x3_asym_long_gate_recrawl2023_20260702.json" if os.environ.get("PANEL_VARIANT") == "recrawl2023" else OUT
    results = []
    for rid, year in panel:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        ticker = str(rows[0]["ticker"])
        dates = [str(r["trade_date"]) for r in rows]
        start, end = dates[0], dates[-1]
        base = {str(r["trade_date"]): clip01(float(r.get("base_mr") or 0.0)) for r in rows}
        base_ret = ret_pct(ticker, start, end, base)
        entry = {"run_id": rid, "year": year, "base_ret": base_ret, "arms": {}}
        for h in HS:
            for tau in TAUS:
                r = ret_pct(ticker, start, end, asym_latch(rows, h, tau))
                entry["arms"][f"H{h}_tau{tau}"] = {"ret": r, "edge_pp": round(r - base_ret, 4)}
        results.append(entry)
        print(f"done {rid[:58]}", flush=True)

    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== Asymmetric long-gate scan: basket mean latch edge vs MR (pp) ===")
    print("(long fires need tradable>=tau; short fires always pass; tau=9.9 = mute all longs)")
    header = f"{'year':>4} {'H':>3}" + "".join(f"  tau={t:<5}" for t in TAUS)
    print(header)
    for year in (2023, 2024, 2025):
        subset = [r for r in results if r["year"] == year]
        if not subset:
            continue
        for h in HS:
            line = f"{year:>4} {h:>3}"
            for tau in TAUS:
                edges = [r["arms"][f"H{h}_tau{tau}"]["edge_pp"] for r in subset]
                line += f"  {sum(edges)/len(edges):+7.2f} "
            print(line + f"  (n={len(subset)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
