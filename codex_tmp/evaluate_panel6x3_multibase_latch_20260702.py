"""6x3 panel: replay pulse + latch(H=5, tau0) on 5 deterministic bases.

Answers "is the policy edge base-robust?" — same persisted judge signal, the
only thing that changes per arm-pair is the deterministic base series. Zero LLM.

For each run x base:
    base   : fixed strategy positions (TargetWeightSeries backtest)
    pulse  : clip01(base + policy_adj)          (old same-day tilt)
    latch  : clip01(base + latched overlay H=5) (overlay held 5 bars)
Edges are latch-base and pulse-base; basket means per year x base.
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
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies

OUT = ROOT / "codex_tmp" / "panel6x3_multibase_latch_20260702.json"
H = 5

PANEL = [
    # (run_id, ticker, year, in_main_basket)
    ("auto2023_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", "516110.SH", 2023, True),
    ("mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", "512720.SH", 2023, True),
    ("mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", "512010.SH", 2023, True),
    ("mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", "512880.SH", 2023, True),
    ("mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_mapfix_step2_20260701", "159666.SZ", 2023, True),
    ("mod2023_realestate_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", "512200.SH", 2023, True),
    ("mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", "516110.SH", 2024, True),
    ("mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", "512720.SH", 2024, True),
    ("mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", "512010.SH", 2024, True),
    ("mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", "512880.SH", 2024, True),
    ("mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702", "159666.SZ", 2024, True),
    ("mod2024_realestate_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", "512200.SH", 2024, False),
    ("mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", "516110.SH", 2025, True),
    ("mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", "512720.SH", 2025, True),
    ("mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", "512010.SH", 2025, True),
    ("mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", "512880.SH", 2025, True),
    ("mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", "159666.SZ", 2025, True),
    ("mod2025_realestate_mr_policy_alljudge_usable_leak5_daily_c20_step2_20260702", "512200.SH", 2025, True),
]

PANEL_RECRAWL2023 = [
    ("auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", "516110.SH", 2023, True),
    ("mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", "512720.SH", 2023, True),
    ("mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", "512010.SH", 2023, True),
    ("mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", "512880.SH", 2023, True),
    ("mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702", "159666.SZ", 2023, True),
    ("mod2023_realestate_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", "512200.SH", 2023, True),
]

BASES = [
    StrategyChoice.TREND_FAST,
    StrategyChoice.TREND,
    StrategyChoice.DEFENSIVE,
    StrategyChoice.MEAN_REVERT,
    StrategyChoice.CASH,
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


def metrics(ticker: str, start: str, end: str, weights: dict | None = None, *, buy_hold: bool = False) -> dict:
    strategy = BuyAndHold(ts_code=ticker) if buy_hold else TargetWeightSeries(ts_code=ticker, weights=weights or {})
    m = BacktestEngine(
        strategy=strategy,
        universe=[ticker],
        start_date=start,
        end_date=end,
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=10,
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run().metrics
    return {"ret": round(m["total_return"] * 100, 4), "sharpe": round(m["sharpe"], 6), "dd": round(m["max_drawdown"] * 100, 4)}


def base_series(ticker: str, dates: list[str], end: str) -> dict[StrategyChoice, dict[str, float]]:
    all_closes = load_closes(ticker, end, calendar_lookback_days=420 + 260)
    out = {choice: {} for choice in BASES}
    for date in dates:
        sub = [(dt, close) for dt, close in all_closes if dt <= date]
        features = compute_regime_features(sub)
        candidates = run_all_strategies(sub, features)
        for choice in BASES:
            strat = candidates.get(choice)
            out[choice][date] = clip01(strat.target_position) if strat is not None else 0.0
    return out


def latch_weights(rows: list[dict], base: dict[str, float]) -> dict[str, float]:
    overlay, remaining = 0.0, 0
    weights = {}
    for row in rows:
        d = str(row["trade_date"])
        adj = float(row.get("policy_adj") or 0.0)
        if abs(adj) > 1e-9:
            overlay, remaining = adj, H
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        weights[d] = clip01(base.get(d, 0.0) + overlay)
    return weights


def pulse_weights(rows: list[dict], base: dict[str, float]) -> dict[str, float]:
    return {str(r["trade_date"]): clip01(base.get(str(r["trade_date"]), 0.0) + float(r.get("policy_adj") or 0.0)) for r in rows}


def main() -> int:
    panel = PANEL_RECRAWL2023 if os.environ.get("PANEL_VARIANT") == "recrawl2023" else PANEL
    out = ROOT / "codex_tmp" / "panel6x3_multibase_latch_recrawl2023_20260702.json" if os.environ.get("PANEL_VARIANT") == "recrawl2023" else OUT
    results = []
    for rid, ticker, year, in_main in panel:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        if not rows:
            print(f"SKIP no rows: {rid}", flush=True)
            continue
        dates = [str(r["trade_date"]) for r in rows]
        start, end = dates[0], dates[-1]
        bases = base_series(ticker, dates, end)

        # sanity: computed MR should track persisted base_mr
        mr = bases[StrategyChoice.MEAN_REVERT]
        diffs = [abs(mr[d] - clip01(float(r.get("base_mr") or 0.0))) for d, r in zip(dates, rows)]
        mr_drift = sum(diffs) / len(diffs)

        entry = {"run_id": rid, "ticker": ticker, "year": year, "in_main": in_main,
                 "mr_series_vs_row_base_mr_avg_absdiff": round(mr_drift, 4), "bases": {}}
        for choice in BASES:
            b = bases[choice]
            base_m = metrics(ticker, start, end, b)
            pulse_m = metrics(ticker, start, end, pulse_weights(rows, b))
            latch_m = metrics(ticker, start, end, latch_weights(rows, b))
            entry["bases"][choice.value] = {
                "base": base_m, "pulse": pulse_m, "latch": latch_m,
                "pulse_edge_pp": round(pulse_m["ret"] - base_m["ret"], 4),
                "latch_edge_pp": round(latch_m["ret"] - base_m["ret"], 4),
            }
        results.append(entry)
        print(f"done {rid[:60]} mr_drift={mr_drift:.4f}", flush=True)

    out.write_text(json.dumps({"h": H, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== Basket mean edges by year x base (main basket only; H=5, tau0) ===")
    print(f"{'year':>4} {'base':<12} {'n':>2} {'pulse_edge':>11} {'latch_edge':>11} {'latch>0':>8}")
    for year in (2023, 2024, 2025):
        subset = [r for r in results if r["year"] == year and r["in_main"]]
        if not subset:
            continue
        for choice in BASES:
            key = choice.value
            pe = [r["bases"][key]["pulse_edge_pp"] for r in subset]
            le = [r["bases"][key]["latch_edge_pp"] for r in subset]
            pos = sum(1 for v in le if v > 0)
            print(f"{year:>4} {key:<12} {len(subset):>2} {sum(pe)/len(pe):>+10.2f}p {sum(le)/len(le):>+10.2f}p {pos:>4}/{len(subset)}")

    ex = [r for r in results if not r["in_main"]]
    if ex:
        print("\n=== realestate 2024 (separate, extreme year) ===")
        for r in ex:
            for key, v in r["bases"].items():
                print(f"  {key:<12} base={v['base']['ret']:+8.2f}% pulse_edge={v['pulse_edge_pp']:+7.2f}pp latch_edge={v['latch_edge_pp']:+7.2f}pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
