#!/usr/bin/env python
"""Paired moving-block inference for the frozen 2025 FinPolicy mechanism."""

from __future__ import annotations

import csv
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MONGODB_URL", "mongodb://127.0.0.1:27019/?directConnection=true")
os.environ.setdefault("MONGODB_DATABASE", "policy_agent")

from scripts.run_finpolicy_macro_bootstrap import (  # noqa: E402
    ci,
    daily_returns,
    metric_draws,
    moving_block_indices,
    observed_metrics,
)
from tmp.run_frozen_teacher_minimal_oos import PERIODS, prepare_panel  # noqa: E402
from tmp.run_teacher_quick_parameter_selection import (  # noqa: E402
    BASES,
    SECTORS,
    apply_risk_profile,
    config_for,
    positive_weights,
)

OUTPUT = ROOT / "tmp" / "benchmark_minimal_supplement"
SELECTED = ROOT / "tmp" / "teacher_quick_parameter_selection" / "selected_config.json"
BLOCK_LENGTHS = (5, 10, 20, 30)
ITERATIONS = 5000
SEED = 20260720


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))["selected"]
    panel = prepare_panel(
        PERIODS["2025_OOS"]["runs"], PERIODS["2025_OOS"]["events"]
    )
    config = config_for(selected["memory"], selected["strength"], selected["price"])

    finpolicy_daily: list[dict[str, float]] = []
    base_daily: list[dict[str, float]] = []
    for base in BASES:
        for sector in SECTORS:
            entry = panel[sector]
            base_weights = entry["bases"][base]
            records = deepcopy(entry["records"])
            for row in records:
                row["current_base_exposure"] = float(base_weights.get(row["date"], 0.0))
            positive = positive_weights(records, config)
            finpolicy_weights, _ = apply_risk_profile(
                positive, entry["risks"], selected["risk"]
            )
            finpolicy_daily.append(daily_returns(entry["item"], finpolicy_weights))
            base_daily.append(daily_returns(entry["item"], base_weights))

    # Use the same calendar blocks for all 20 paired lanes. A lane that was not
    # yet tradable contributes zero to both arms, preserving its cumulative edge.
    dates = sorted(
        set().union(
            *(set(left) | set(right) for left, right in zip(finpolicy_daily, base_daily))
        )
    )
    left = np.asarray([[row.get(day, 0.0) for day in dates] for row in finpolicy_daily])
    right = np.asarray([[row.get(day, 0.0) for day in dates] for row in base_daily])
    observed = tuple(
        left_metric - right_metric
        for left_metric, right_metric in zip(
            observed_metrics(left), observed_metrics(right)
        )
    )

    rows: list[dict[str, object]] = []
    for block_length in BLOCK_LENGTHS:
        indices = moving_block_indices(
            len(dates), block_length, ITERATIONS, np.random.default_rng(SEED)
        )
        left_draws = metric_draws(left, indices)
        right_draws = metric_draws(right, indices)
        differences = tuple(a - b for a, b in zip(left_draws, right_draws))
        total_interval = ci(differences[0])
        annual_interval = ci(differences[1])
        sharpe_interval = ci(differences[2])
        centered = differences[1] - differences[1].mean()
        p_value = (
            np.count_nonzero(np.abs(centered) >= abs(observed[1])) + 1.0
        ) / (len(centered) + 1.0)
        rows.append(
            {
                "comparison": "FinPolicy - matched Base",
                "start_date": dates[0],
                "end_date": dates[-1],
                "trading_days": len(dates),
                "observed_total_return_edge_pp": 100.0 * observed[0],
                "total_return_ci95_low_pp": 100.0 * total_interval[0],
                "total_return_ci95_high_pp": 100.0 * total_interval[1],
                "observed_annualized_mean_difference_pp": 100.0 * observed[1],
                "annualized_mean_ci95_low_pp": 100.0 * annual_interval[0],
                "annualized_mean_ci95_high_pp": 100.0 * annual_interval[1],
                "two_sided_p_value": float(p_value),
                "observed_sharpe_difference": observed[2],
                "sharpe_ci95_low": sharpe_interval[0],
                "sharpe_ci95_high": sharpe_interval[1],
                "block_length": block_length,
                "iterations": ITERATIONS,
                "seed": SEED,
                "aggregation": "five sectors within base, then four bases",
            }
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "frozen_teacher_macro_paired_moving_block_bootstrap.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
