#!/usr/bin/env python
"""Paired moving-block inference under the paper's four-base/five-ETF macro protocol."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Importing this module loads only the storage-routing fields from .env.
from scripts import run_policy_gate_oat_sensitivity as _storage_bootstrap  # noqa: E402,F401
from scripts.run_finpolicy_portfolio_statistics import external_weights  # noqa: E402
from scripts.run_llm_admission_walkforward import (  # noqa: E402
    load_backtest_panel,
    prediction_weight_fn,
)
from tradingagents.backtest.engine import BacktestEngine  # noqa: E402
from tradingagents.backtest.portfolio import ETF_COSTS  # noqa: E402
from tradingagents.backtest.strategies import TargetWeightSeries  # noqa: E402

BASES = ("B&H", "MR", "TREND", "DEFENSIVE")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def daily_returns(item: dict[str, Any], weights: dict[str, float]) -> dict[str, float]:
    result = BacktestEngine(
        strategy=TargetWeightSeries(ts_code=item["ticker"], weights=weights),
        universe=[item["ticker"]],
        start_date=item["start"],
        end_date=item["end"],
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=0.0,
        fill_policy="next_open",
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run()
    curve = {str(row["date"])[:10]: float(row["equity"]) for row in result.equity_curve}
    ordered = sorted(curve)
    return {
        day: curve[day] / curve[previous] - 1.0
        for previous, day in zip(ordered, ordered[1:])
        if curve[previous] > 0.0
    }


def moving_block_indices(n: int, block: int, iterations: int, rng: np.random.Generator) -> np.ndarray:
    count = math.ceil(n / block)
    starts = rng.integers(0, n, size=(iterations, count))
    offsets = np.arange(block)
    return ((starts[..., None] + offsets) % n).reshape(iterations, -1)[:, :n]


def macro(values: np.ndarray) -> np.ndarray:
    """Average five ETFs within each base, then average the four bases."""

    shaped = values.reshape((*values.shape[:-1], len(BASES), 5))
    return shaped.mean(axis=-1).mean(axis=-1)


def metric_draws(arrays: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # arrays: [20 lanes, dates]; sampled: [draws, 20 lanes, dates]
    sampled = arrays[:, indices].transpose(1, 0, 2)
    total = macro(np.prod(1.0 + sampled, axis=-1) - 1.0)
    annual = macro(sampled.mean(axis=-1) * 252.0)
    std = sampled.std(axis=-1, ddof=1)
    sharpe = macro(np.divide(sampled.mean(axis=-1), std, out=np.zeros_like(std), where=std > 0) * np.sqrt(252.0))
    return total, annual, sharpe


def observed_metrics(arrays: np.ndarray) -> tuple[float, float, float]:
    total = float(macro((np.prod(1.0 + arrays, axis=-1) - 1.0)[None, :])[0])
    annual = float(macro((arrays.mean(axis=-1) * 252.0)[None, :])[0])
    std = arrays.std(axis=-1, ddof=1)
    sharpe_lanes = np.divide(arrays.mean(axis=-1), std, out=np.zeros_like(std), where=std > 0) * np.sqrt(252.0)
    sharpe = float(macro(sharpe_lanes[None, :])[0])
    return total, annual, sharpe


def ci(values: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    out = ROOT / "outputs/llm_admission/finpolicy_review_revision"
    parser.add_argument("--output-dir", type=Path, default=out)
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--block-length", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument(
        "--external-weights",
        type=Path,
        default=ROOT / "codex_tmp/aaai_external_overlay_fixed_2025/simple_overlay_fixed_daily_weights.csv",
    )
    parser.add_argument(
        "--finpolicy-predictions",
        type=Path,
        default=ROOT / "outputs/llm_admission/robustness_economic/clean/robust_predictions_rollout.csv",
    )
    parser.add_argument(
        "--teacher-predictions",
        type=Path,
        default=ROOT / "outputs/llm_admission/robustness_economic/clean/fixed_predictions_rollout.csv",
    )
    parser.add_argument(
        "--compute-matched-predictions",
        type=Path,
        default=ROOT / "outputs/llm_admission/compute_matched_clean/predictions_clean_rollout.csv",
    )
    args = parser.parse_args()

    external = read_csv(args.external_weights)
    predictions = {
        "finpolicy": read_csv(args.finpolicy_predictions),
        "prior_teacher": read_csv(args.teacher_predictions),
        "compute_matched_clean": read_csv(args.compute_matched_predictions),
    }
    daily: dict[tuple[str, str, str], dict[str, float]] = {}
    methods = ("base_only", "prior_teacher", "compute_matched_clean", "chinese_financial_plm", "finpolicy")
    lane_order: list[tuple[str, str]] = []
    for base in BASES:
        panel = load_backtest_panel(base, args.start_date, args.end_date, args.benchmark)
        panel = [item for item in panel if item["year"] == 2025]
        if len(panel) != 5:
            raise RuntimeError(f"Expected five 2025 ETF lanes for {base}; got {len(panel)}")
        for item in panel:
            lane_order.append((base, item["ticker"]))
            for method in methods:
                if method == "base_only":
                    weights = item["base_weights"]
                elif method == "chinese_financial_plm":
                    weights = external_weights(external, item, base, method)
                else:
                    weights = prediction_weight_fn(predictions[method], item, item["base_weights"], base)
                daily[(base, item["ticker"], method)] = daily_returns(item, weights)

    comparisons = [
        ("base_only", "FinPolicy - matched Base"),
        ("prior_teacher", "FinPolicy - Prior Teacher"),
        ("compute_matched_clean", "FinPolicy - Compute-matched Clean SFT"),
        ("chinese_financial_plm", "FinPolicy - Chinese Financial PLM"),
    ]
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    for comparator, label in comparisons:
        common = sorted(
            set.intersection(
                *(set(daily[(base, ticker, "finpolicy")]) & set(daily[(base, ticker, comparator)]) for base, ticker in lane_order)
            )
        )
        left = np.asarray([[daily[(base, ticker, "finpolicy")][day] for day in common] for base, ticker in lane_order])
        right = np.asarray([[daily[(base, ticker, comparator)][day] for day in common] for base, ticker in lane_order])
        indices = moving_block_indices(len(common), args.block_length, args.iterations, rng)
        left_draws = metric_draws(left, indices)
        right_draws = metric_draws(right, indices)
        observed_left = observed_metrics(left)
        observed_right = observed_metrics(right)
        differences = tuple(a - b for a, b in zip(left_draws, right_draws))
        observed = tuple(a - b for a, b in zip(observed_left, observed_right))
        total_ci, annual_ci, sharpe_ci = (ci(values) for values in differences)
        centered = differences[1] - differences[1].mean()
        p_value = (np.count_nonzero(np.abs(centered) >= abs(observed[1])) + 1.0) / (len(centered) + 1.0)
        rows.append(
            {
                "comparison": label,
                "start_date": common[0],
                "end_date": common[-1],
                "trading_days": len(common),
                "observed_total_return_difference": observed[0],
                "total_return_ci95_low": total_ci[0],
                "total_return_ci95_high": total_ci[1],
                "observed_annualized_mean_return_difference": observed[1],
                "annualized_mean_return_ci95_low": annual_ci[0],
                "annualized_mean_return_ci95_high": annual_ci[1],
                "annualized_mean_return_two_sided_p": float(p_value),
                "observed_sharpe_difference": observed[2],
                "sharpe_difference_ci95_low": sharpe_ci[0],
                "sharpe_difference_ci95_high": sharpe_ci[1],
                "block_length": args.block_length,
                "iterations": args.iterations,
                "seed": args.seed,
                "aggregation": "five ETF lanes within Base, then four Bases",
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "macro_paired_moving_block_bootstrap.csv", rows)
    (args.output_dir / "macro_bootstrap_metadata.json").write_text(
        json.dumps({"arguments": vars(args), "lane_order": lane_order}, default=str, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
