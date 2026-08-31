#!/usr/bin/env python
"""Run strict-2025 shared-capital five-ETF portfolios and paired block tests."""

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

from scripts.run_llm_admission_walkforward import (  # noqa: E402
    load_backtest_panel,
    prediction_weight_fn,
)
from tradingagents.backtest.engine import BacktestEngine  # noqa: E402
from tradingagents.backtest.portfolio import ETF_COSTS  # noqa: E402
from tradingagents.backtest.strategies import MultiTargetWeightSeries  # noqa: E402


BASES = ("B&H", "MR", "TREND", "DEFENSIVE")
EXTERNAL_METHODS = (
    "dictionary",
    "chinese_financial_plm",
    "direct_llm",
    "text_to_return",
    "policy_only_finmem",
)
DISPLAY = {
    "base_only": "Base only",
    "dictionary": "Dictionary",
    "chinese_financial_plm": "Chinese Financial PLM",
    "direct_llm": "Direct LLM",
    "text_to_return": "Text-to-Return",
    "policy_only_finmem": "Policy-only FinMem",
    "prompt_only": "Prompt-only Qwen2.5-7B",
    "clean_sft": "Clean SFT",
    "prior_teacher": "Prior Teacher",
    "finpolicy": "FinPolicy (Robust SFT)",
    "compute_matched_clean": "Compute-matched Clean SFT",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def external_weights(
    rows: list[dict[str, str]], item: dict[str, Any], base: str, method: str
) -> dict[str, float]:
    selected: dict[str, float] = {}
    for row in rows:
        if row.get("base") != base or row.get("method") != method:
            continue
        if row.get("ticker") != item["ticker"]:
            continue
        day = str(row.get("date") or "")[:10]
        try:
            selected[day] = min(1.0, max(0.0, float(row["target_weight"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not selected:
        raise RuntimeError(f"No external weights for {base}/{method}/{item['ticker']}")
    return selected


def portfolio_targets(
    panel: list[dict[str, Any]],
    base: str,
    arm: str,
    *,
    external: list[dict[str, str]],
    predictions: dict[str, list[dict[str, str]]],
) -> dict[str, dict[str, float]]:
    allocation = 1.0 / len(panel)
    result: dict[str, dict[str, float]] = {}
    for item in panel:
        if arm == "base_only":
            sector_weights = item["base_weights"]
        elif arm in EXTERNAL_METHODS:
            sector_weights = external_weights(external, item, base, arm)
        else:
            sector_weights = prediction_weight_fn(
                predictions[arm], item, item["base_weights"], base
            )
        result[item["ticker"]] = {
            day: allocation * min(1.0, max(0.0, float(weight)))
            for day, weight in sector_weights.items()
        }
    return result


def curve_rows(result, base: str, arm: str) -> tuple[list[dict[str, Any]], dict[str, float]]:
    # Liquidation overwrites the last date; retaining the last observation is
    # still defensive against older BacktestEngine artifacts with duplicates.
    by_date = {str(row["date"])[:10]: row for row in result.equity_curve}
    ordered = [by_date[day] for day in sorted(by_date)]
    rows: list[dict[str, Any]] = []
    returns: dict[str, float] = {}
    for previous, current in zip(ordered, ordered[1:]):
        day = str(current["date"])[:10]
        prev_equity = float(previous["equity"])
        equity = float(current["equity"])
        daily_return = equity / prev_equity - 1.0 if prev_equity > 0 else 0.0
        exposure = 1.0 - float(current["cash"]) / equity if equity > 0 else 0.0
        exposure = min(1.0, max(0.0, exposure))
        returns[day] = daily_return
        rows.append(
            {
                "base": base,
                "arm": arm,
                "method": DISPLAY[arm],
                "date": day,
                "equity": equity,
                "cash": float(current["cash"]),
                "daily_return": daily_return,
                "actual_exposure": exposure,
            }
        )
    return rows, returns


def moving_block_indices(
    n: int, block_length: int, iterations: int, rng: np.random.Generator
) -> np.ndarray:
    blocks = math.ceil(n / block_length)
    starts = rng.integers(0, n, size=(iterations, blocks))
    offsets = np.arange(block_length)
    indices = (starts[..., None] + offsets) % n
    return indices.reshape(iterations, -1)[:, :n]


def paired_test(
    dates: list[str],
    strategy: np.ndarray,
    comparator: np.ndarray,
    indices: np.ndarray,
    *,
    comparison: str,
    base: str,
) -> dict[str, Any]:
    difference = strategy - comparator
    observed = float(difference.mean() * 252.0)
    boot = difference[indices].mean(axis=1) * 252.0
    centered = (difference - difference.mean())[indices].mean(axis=1) * 252.0
    p_value = (float(np.count_nonzero(np.abs(centered) >= abs(observed))) + 1.0) / (
        len(centered) + 1.0
    )
    strategy_cumulative = float(np.prod(1.0 + strategy) - 1.0)
    comparator_cumulative = float(np.prod(1.0 + comparator) - 1.0)
    return {
        "comparison": comparison,
        "base": base,
        "start_date": dates[0],
        "end_date": dates[-1],
        "trading_days": len(dates),
        "mean_annualized_return_difference": observed,
        "mean_annualized_return_difference_pp": 100.0 * observed,
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "ci95_low_pp": 100.0 * float(np.quantile(boot, 0.025)),
        "ci95_high_pp": 100.0 * float(np.quantile(boot, 0.975)),
        "two_sided_p_value": p_value,
        "strategy_cumulative_return": strategy_cumulative,
        "comparator_cumulative_return": comparator_cumulative,
        "cumulative_return_difference_pp": 100.0
        * (strategy_cumulative - comparator_cumulative),
    }


def aligned_arrays(
    daily: dict[tuple[str, str], dict[str, float]], base: str, left: str, right: str
) -> tuple[list[str], np.ndarray, np.ndarray]:
    dates = sorted(set(daily[(base, left)]) & set(daily[(base, right)]))
    return (
        dates,
        np.asarray([daily[(base, left)][day] for day in dates], dtype=float),
        np.asarray([daily[(base, right)][day] for day in dates], dtype=float),
    )


def bootstrap_statistics(
    daily: dict[tuple[str, str], dict[str, float]],
    *,
    strongest_external: str,
    block_length: int,
    iterations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    test_rows: list[dict[str, Any]] = []
    stability_arrays: dict[str, np.ndarray] = {}

    comparisons = [
        ("base_only", "FinPolicy minus matched Base"),
        (strongest_external, f"FinPolicy minus {DISPLAY[strongest_external]}"),
    ]
    if all((base, "compute_matched_clean") in daily for base in BASES):
        comparisons.append(
            ("compute_matched_clean", "FinPolicy minus Compute-matched Clean SFT")
        )
    for comparator, label in comparisons:
        common_dates = sorted(
            set.intersection(
                *(set(daily[(base, "finpolicy")]) & set(daily[(base, comparator)]) for base in BASES)
            )
        )
        common_indices = moving_block_indices(len(common_dates), block_length, iterations, rng)
        left_by_base: list[np.ndarray] = []
        right_by_base: list[np.ndarray] = []
        for base in BASES:
            left = np.asarray([daily[(base, "finpolicy")][day] for day in common_dates])
            right = np.asarray([daily[(base, comparator)][day] for day in common_dates])
            left_by_base.append(left)
            right_by_base.append(right)
            test_rows.append(
                paired_test(
                    common_dates,
                    left,
                    right,
                    common_indices,
                    comparison=label,
                    base=base,
                )
            )
            if comparator == "base_only":
                stability_arrays[base] = (left - right)[common_indices].mean(axis=1) * 252.0

        mean_left = np.mean(np.stack(left_by_base), axis=0)
        mean_right = np.mean(np.stack(right_by_base), axis=0)
        test_rows.append(
            paired_test(
                common_dates,
                mean_left,
                mean_right,
                common_indices,
                comparison=label,
                base="FOUR_BASE_DAILY_MEAN",
            )
        )

    positive = np.stack([stability_arrays[base] > 0.0 for base in BASES], axis=1)
    stability = [
        {
            "scope": base,
            "probability_positive_edge": float(np.mean(stability_arrays[base] > 0.0)),
        }
        for base in BASES
    ]
    stability.extend(
        [
            {
                "scope": "all_four_bases",
                "probability_positive_edge": float(np.mean(np.all(positive, axis=1))),
            },
            {
                "scope": "at_least_three_bases",
                "probability_positive_edge": float(np.mean(positive.sum(axis=1) >= 3)),
            },
            {
                "scope": "mean_positive_base_count",
                "probability_positive_edge": float(np.mean(positive.sum(axis=1))),
            },
        ]
    )
    return test_rows, stability


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    out = ROOT / "outputs" / "llm_admission" / "paper_additional_2025"
    parser.add_argument("--output-dir", type=Path, default=out)
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--starting-cash", type=float, default=1_000_000.0)
    parser.add_argument("--rebalance-threshold", type=float, default=0.006)
    parser.add_argument("--block-length", type=int, default=20)
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument(
        "--strongest-external",
        choices=EXTERNAL_METHODS,
        default="chinese_financial_plm",
        help="Pre-specified strongest external baseline from the main macro table.",
    )
    parser.add_argument(
        "--external-weights",
        type=Path,
        default=ROOT / "codex_tmp" / "aaai_external_overlay_fixed_2025" / "simple_overlay_fixed_daily_weights.csv",
    )
    parser.add_argument(
        "--prompt-predictions",
        type=Path,
        default=ROOT / "outputs" / "llm_admission" / "paper_main_2025" / "prompt_only_predictions_rollout.csv",
    )
    parser.add_argument(
        "--clean-predictions",
        type=Path,
        default=ROOT / "outputs" / "llm_admission" / "paper_main_2025" / "clean_sft_predictions_rollout.csv",
    )
    parser.add_argument(
        "--teacher-predictions",
        type=Path,
        default=ROOT / "outputs" / "llm_admission" / "robustness_economic" / "clean" / "fixed_predictions_rollout.csv",
    )
    parser.add_argument(
        "--finpolicy-predictions",
        type=Path,
        default=ROOT / "outputs" / "llm_admission" / "robustness_economic" / "clean" / "robust_predictions_rollout.csv",
    )
    parser.add_argument("--compute-matched-predictions", type=Path, default=None)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    external = read_csv(args.external_weights)
    predictions = {
        "prompt_only": read_csv(args.prompt_predictions),
        "clean_sft": read_csv(args.clean_predictions),
        "prior_teacher": read_csv(args.teacher_predictions),
        "finpolicy": read_csv(args.finpolicy_predictions),
    }
    if args.compute_matched_predictions and args.compute_matched_predictions.exists():
        predictions["compute_matched_clean"] = read_csv(args.compute_matched_predictions)
    arms = ["base_only", *EXTERNAL_METHODS, *predictions]

    summaries: list[dict[str, Any]] = []
    curve_output: list[dict[str, Any]] = []
    trade_output: list[dict[str, Any]] = []
    daily: dict[tuple[str, str], dict[str, float]] = {}
    for base in BASES:
        panel = load_backtest_panel(base, args.start_date, args.end_date, args.benchmark)
        if len(panel) != 5:
            raise RuntimeError(f"Expected five ETF panel rows for {base}; got {len(panel)}")
        universe = sorted(item["ticker"] for item in panel)
        start = max(item["start"] for item in panel)
        end = min(item["end"] for item in panel)
        for arm in arms:
            targets = portfolio_targets(
                panel,
                base,
                arm,
                external=external,
                predictions=predictions,
            )
            result = BacktestEngine(
                strategy=MultiTargetWeightSeries(
                    weights=targets,
                    rebalance_threshold=args.rebalance_threshold,
                ),
                universe=universe,
                start_date=start,
                end_date=end,
                starting_cash=args.starting_cash,
                costs=ETF_COSTS,
                slippage_bps=0.0,
                fill_policy="next_open",
                liquidate_at_end=True,
                forbid_limit_up_down=True,
            ).run()
            curve_rows_for_arm, daily[(base, arm)] = curve_rows(result, base, arm)
            curve_output.extend(curve_rows_for_arm)
            actual_exposure = float(np.mean([row["actual_exposure"] for row in curve_rows_for_arm]))
            daily_values = np.asarray([row["daily_return"] for row in curve_rows_for_arm])
            summaries.append(
                {
                    "base": base,
                    "arm": arm,
                    "method": DISPLAY[arm],
                    "portfolio_protocol": "shared_cash_equal_20pct_sleeves",
                    "total_return": result.metrics["total_return"],
                    "annual_return": result.metrics["cagr"],
                    "sharpe": result.metrics["sharpe"],
                    "max_drawdown": result.metrics["max_drawdown"],
                    "annualized_volatility": float(np.std(daily_values, ddof=1) * math.sqrt(252.0)),
                    "calmar": result.metrics["calmar"],
                    "avg_exposure": actual_exposure,
                    "turnover": result.metrics["turnover"],
                    "trade_count": result.metrics["trade_count"],
                    "transaction_cost": result.metrics["total_fees"],
                    "win_rate": result.metrics["win_rate"],
                    "status": result.status,
                }
            )
            trade_output.extend(
                {"base": base, "arm": arm, "method": DISPLAY[arm], **trade}
                for trade in result.trades
            )

    for row in summaries:
        matched = next(
            item for item in summaries if item["base"] == row["base"] and item["arm"] == "base_only"
        )
        row["edge_vs_matched_base"] = row["total_return"] - matched["total_return"]

    tests, stability = bootstrap_statistics(
        daily,
        strongest_external=args.strongest_external,
        block_length=args.block_length,
        iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    write_csv(args.output_dir / "shared_portfolio_summary.csv", summaries)
    numeric_summary_fields = (
        "total_return",
        "annual_return",
        "sharpe",
        "max_drawdown",
        "annualized_volatility",
        "calmar",
        "avg_exposure",
        "turnover",
        "trade_count",
        "transaction_cost",
        "win_rate",
        "edge_vs_matched_base",
    )
    mean_summary = []
    for arm in arms:
        selected = [row for row in summaries if row["arm"] == arm]
        mean_summary.append(
            {
                "arm": arm,
                "method": DISPLAY[arm],
                "base_count": len(selected),
                **{
                    field: float(np.mean([float(row[field]) for row in selected]))
                    for field in numeric_summary_fields
                },
            }
        )
    write_csv(args.output_dir / "shared_portfolio_four_base_mean.csv", mean_summary)
    write_csv(args.output_dir / "shared_portfolio_daily_returns.csv", curve_output)
    write_csv(args.output_dir / "shared_portfolio_trades.csv", trade_output)
    write_csv(args.output_dir / "paired_moving_block_bootstrap.csv", tests)
    write_csv(args.output_dir / "positive_edge_stability.csv", stability)
    metadata = {
        "protocol": {
            "capital": "one shared account per Base and method",
            "allocation": "five equal 20% ETF sleeves; sleeve target equals 0.2 times sector exposure",
            "execution": "BacktestEngine T+1 next-open",
            "costs": "ETF_COSTS",
            "limit_protection": True,
            "terminal_liquidation": True,
        },
        "bootstrap": {
            "paired": True,
            "moving_block": "circular",
            "block_length": args.block_length,
            "iterations": args.bootstrap_iterations,
            "seed": args.seed,
            "cross_base_resampling": "same date indices shared by all four bases",
            "strongest_external_pre_specified": args.strongest_external,
        },
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"summary_rows": len(summaries), "bootstrap_rows": len(tests)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
