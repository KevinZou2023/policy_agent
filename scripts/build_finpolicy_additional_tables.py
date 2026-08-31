#!/usr/bin/env python
"""Compile the added FinPolicy controls into paper-ready CSV and Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASES = ("B&H", "MR", "TREND", "DEFENSIVE")


def prediction_backtest_row(path: Path, arm: str, method: str) -> dict[str, object]:
    frame = pd.read_csv(path)
    frame = frame[(frame["arm"] == arm) & frame["base"].isin(BASES)]
    return {
        "Method": method,
        **{
            field: float(frame[field].mean())
            for field in (
                "total_return",
                "annual_return",
                "sharpe",
                "max_drawdown",
                "turnover",
                "avg_exposure",
            )
        },
    }


def autonomous_row(path: Path, model_key: str, method: str) -> dict[str, object]:
    metrics = json.loads(path.read_text(encoding="utf-8"))[model_key]
    corrupt = [value for scenario, value in metrics.items() if scenario != "clean"]
    clean = metrics["clean"]
    return {
        "Method": method,
        "clean_admission_accuracy": clean["admission_accuracy"],
        "clean_joint_1pp": clean["joint_decision_target_accuracy"],
        "clean_target_mae": clean["target_exposure_mae"],
        "corrupt_mean_parse_rate": sum(row["parse_rate"] for row in corrupt) / len(corrupt),
        "corrupt_mean_admission_accuracy": sum(row["admission_accuracy"] for row in corrupt) / len(corrupt),
        "corrupt_mean_joint_1pp": sum(row["joint_decision_target_accuracy"] for row in corrupt) / len(corrupt),
        "corrupt_mean_target_mae": sum(row["target_exposure_mae"] for row in corrupt) / len(corrupt),
        "combined_admission_accuracy": metrics["combined"]["admission_accuracy"],
        "combined_target_mae": metrics["combined"]["target_exposure_mae"],
        "direction_conflict_admission_accuracy": metrics["direction_conflict"]["admission_accuracy"],
        "direction_conflict_target_mae": metrics["direction_conflict"]["target_exposure_mae"],
    }


def exposure_matched(grid_path: Path, target_exposure: float) -> pd.DataFrame:
    if not grid_path.exists():
        return pd.DataFrame()
    grid = pd.read_csv(grid_path)
    selected = []
    for method, rows in grid.groupby("method", sort=False):
        rows = rows.copy()
        rows["exposure_gap"] = (rows["avg_exposure"] - target_exposure).abs()
        rows = rows.sort_values(
            ["exposure_gap", "turnover", "rho", "H"], ascending=[True, True, True, True]
        )
        row = rows.iloc[0].to_dict()
        row["finpolicy_target_exposure"] = target_exposure
        selected.append(row)
    return pd.DataFrame(selected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = ROOT / "outputs" / "llm_admission" / "paper_additional_2025"
    parser.add_argument("--output-dir", type=Path, default=default_out)
    parser.add_argument(
        "--overlay-grid",
        type=Path,
        default=ROOT / "codex_tmp" / "aaai_external_overlay_sensitivity_2025" / "overlay_grid_four_base_mean.csv",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    llm = ROOT / "outputs" / "llm_admission"
    economic = pd.DataFrame(
        [
            prediction_backtest_row(
                llm / "paper_main_2025/backtest_clean/2025/backtest_summary.csv",
                "clean_sft_rollout",
                "Clean SFT",
            ),
            prediction_backtest_row(
                llm / "compute_matched_clean/backtest_2025/backtest_summary.csv",
                "compute_matched_clean_rollout",
                "Compute-matched Clean SFT",
            ),
            prediction_backtest_row(
                llm / "robustness_economic/clean/backtest_robust/2025/backtest_summary.csv",
                "robust_clean_rollout",
                "FinPolicy (Robust SFT)",
            ),
            prediction_backtest_row(
                llm / "robustness_economic/clean/backtest_fixed/2025/backtest_summary.csv",
                "aggressive_fixed_clean_rollout",
                "Prior Teacher",
            ),
        ]
    )
    economic.to_csv(args.output_dir / "compute_matched_macro_control.csv", index=False, encoding="utf-8-sig")

    autonomous = pd.DataFrame(
        [
            autonomous_row(
                llm / "robustness_autonomous/compute_matched_clean_metrics.json",
                "compute_matched_clean_autonomous",
                "Compute-matched Clean SFT",
            ),
            autonomous_row(
                llm / "robustness_autonomous/robust_metrics.json",
                "finpolicy_robust_autonomous",
                "FinPolicy (Robust SFT)",
            ),
        ]
    )
    autonomous.to_csv(args.output_dir / "autonomous_robustness_summary.csv", index=False, encoding="utf-8-sig")

    ablation_path = (
        ROOT
        / "codex_tmp/aaai_policy_gate_execution_ablation_2025_fourbases/"
        "execution_ablation_summary_2024_2025.csv"
    )
    ablation = pd.read_csv(ablation_path)
    ablation_mean = (
        ablation.groupby("arm", sort=False)[
            ["total_return", "sharpe", "max_drawdown", "avg_exposure", "turnover"]
        ]
        .mean()
        .reset_index()
    )
    base_return = float(ablation_mean.loc[ablation_mean.arm == "base_only", "total_return"].iloc[0])
    full_return = float(ablation_mean.loc[ablation_mean.arm == "full_fixed_gate", "total_return"].iloc[0])
    ablation_mean["edge_vs_base"] = ablation_mean["total_return"] - base_return
    ablation_mean["delta_vs_full"] = ablation_mean["total_return"] - full_return
    ablation_mean.to_csv(args.output_dir / "strict_2025_prior_ablation.csv", index=False, encoding="utf-8-sig")

    matched = exposure_matched(args.overlay_grid, float(economic.loc[economic.Method.str.startswith("FinPolicy"), "avg_exposure"].iloc[0]))
    if not matched.empty:
        matched.to_csv(args.output_dir / "external_exposure_matched.csv", index=False, encoding="utf-8-sig")

    portfolio = pd.read_csv(args.output_dir / "shared_portfolio_four_base_mean.csv")
    bootstrap = pd.read_csv(args.output_dir / "paired_moving_block_bootstrap.csv")
    lines = [
        "# Additional strict-2025 experiments",
        "",
        "## Compute-matched clean-utility control (macro-average)",
        "",
        economic.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Shared-capital equal-sleeve portfolio",
        "",
        portfolio.sort_values("total_return", ascending=False).to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Autonomous state-rollout robustness",
        "",
        autonomous.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Paired circular moving-block bootstrap",
        "",
        bootstrap.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Strict-2025 prior ablation",
        "",
        ablation_mean.to_markdown(index=False, floatfmt=".4f"),
    ]
    if not matched.empty:
        lines.extend(
            [
                "",
                "## Exposure-matched external baselines",
                "",
                matched.to_markdown(index=False, floatfmt=".4f"),
            ]
        )
    (args.output_dir / "additional_experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote additional paper tables to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
