"""Replay conditional booster on deterministic bases, excluding real estate.

Edges are always policy arm return minus the same deterministic base return.
The persisted latest5 judge signal is unchanged; only the base series is swapped
among TREND_FAST/TREND/DEFENSIVE/MEAN_REVERT/CASH.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies

from codex_tmp.evaluate_latest5_conditional_booster_20260704 import (
    clip01,
    evaluate,
    label,
    load_panel_rows,
    ret_pct,
    TargetWeightSeries,
)

BASES = [
    StrategyChoice.TREND_FAST,
    StrategyChoice.TREND,
    StrategyChoice.DEFENSIVE,
    StrategyChoice.MEAN_REVERT,
    StrategyChoice.CASH,
]

CONFIGS = [
    {"mode": "hard"},
    {
        "mode": "booster",
        "lam": 0.90,
        "cap": 0.60,
        "gate": "market",
        "window": 5,
        "min_prior": 1,
        "lookback": 20,
        "rel_min": 0.05,
        "long_scale": 1.0,
        "short_scale": 1.0,
    },
    {
        "mode": "booster",
        "lam": 0.85,
        "cap": 0.60,
        "gate": "chain_market",
        "window": 5,
        "min_prior": 2,
        "lookback": 20,
        "rel_min": 0.05,
        "long_scale": 1.0,
        "short_scale": 1.0,
    },
    {
        "mode": "booster",
        "lam": 0.90,
        "cap": 0.60,
        "gate": "bull_year",
        "window": 10,
        "min_prior": 1,
        "lookback": 20,
        "rel_min": 0.0,
        "long_scale": 1.0,
        "short_scale": 1.0,
    },
]


def base_series(ticker: str, dates: list[str], end: str) -> dict[StrategyChoice, dict[str, float]]:
    closes = load_closes(ticker, end, calendar_lookback_days=420 + 260)
    out = {choice: {} for choice in BASES}
    for date in dates:
        sub = [(dt, close) for dt, close in closes if dt <= date]
        features = compute_regime_features(sub)
        candidates = run_all_strategies(sub, features)
        for choice in BASES:
            strategy = candidates.get(choice)
            out[choice][date] = clip01(strategy.target_position) if strategy is not None else 0.0
    return out


def panels_for_bases(original_panel: list[dict]) -> dict[StrategyChoice, list[dict]]:
    out = {choice: [] for choice in BASES}
    for item in original_panel:
        dates = [str(r["trade_date"])[:10] for r in item["rows"]]
        all_bases = base_series(item["ticker"], dates, item["end"])
        print(f"  {item['year']} {item['label']} bases ready", flush=True)
        for choice in BASES:
            bases = all_bases[choice]
            rows = []
            for row in item["rows"]:
                copied = deepcopy(row)
                date = str(copied["trade_date"])[:10]
                copied["base_mr"] = bases[date]
                rows.append(copied)
            copied_item = {**item, "rows": rows, "base_ret": ret_pct(item["ticker"], item["start"], item["end"], bases)}
            out[choice].append(copied_item)
    return out


def print_table(all_results: dict[str, list[dict]]) -> None:
    for config_idx, config in enumerate(CONFIGS):
        print(f"\n=== {label(config)} | edge vs same base | ex-realestate ===")
        print(f"{'base':<12} {'2023':>8} {'2024':>8} {'2025':>8} {'avg':>8} {'d24_vs_hard':>12} {'d25_vs_hard':>12}")
        for base_name, results in all_results.items():
            current = results[config_idx]
            hard = results[0]
            m = current["means"]
            h = hard["means"]
            print(
                f"{base_name:<12} {m[2023]:+8.2f} {m[2024]:+8.2f} {m[2025]:+8.2f} {current['avg']:+8.2f} "
                f"{m[2024]-h[2024]:+12.2f} {m[2025]-h[2025]:+12.2f}"
            )


def main() -> int:
    original_panel = load_panel_rows()
    print("building deterministic base panels...", flush=True)
    panels = panels_for_bases(original_panel)
    all_results: dict[str, list[dict]] = {}
    for choice in BASES:
        print(f"evaluating base {choice.value}...", flush=True)
        panel = panels[choice]
        all_results[choice.value] = [evaluate(panel, config) for config in CONFIGS]
    print_table(all_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
