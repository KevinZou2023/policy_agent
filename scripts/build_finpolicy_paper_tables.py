#!/usr/bin/env python
"""Build the strict-2025 FinPolicy paper tables from frozen experiment artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASES = ("B&H", "MR", "TREND", "DEFENSIVE")
METRICS = (
    "total_return",
    "annual_return",
    "sharpe",
    "max_drawdown",
    "turnover",
    "avg_exposure",
)


def _read_summary(path: Path, arm: str, method: str, *, fractional_returns: bool) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[(frame["arm"] == arm) & (frame["base"].isin(BASES))].copy()
    if len(frame) != len(BASES):
        raise RuntimeError(f"Expected {len(BASES)} rows for {method}::{arm} in {path}; got {len(frame)}")
    frame["Method"] = method
    if fractional_returns:
        for field in ("total_return", "annual_return", "max_drawdown"):
            frame[field] = frame[field].astype(float) * 100.0
    return frame[["Method", "base", *METRICS]]


def build_economic_table(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    external = pd.read_csv(args.external_summary)
    external = external[external["base"].isin(BASES)].copy()
    external_names = {
        "base_only": "Base only",
        "dictionary": "Dictionary",
        "chinese_financial_plm": "Chinese Financial PLM",
        "direct_llm": "Direct LLM",
        "text_to_return": "Text-to-Return",
        "policy_only_finmem": "Policy-only FinMem",
        "policygate_fixed": "PolicyGate Fixed",
        "policygate_exec_wf": "PolicyGate Exec-WF",
    }
    external = external[external["arm"].isin(external_names)].copy()
    external["Method"] = external["arm"].map(external_names)
    frames = [external[["Method", "base", *METRICS]]]
    frames.extend(
        [
            _read_summary(args.prompt_summary, "prompt_only_rollout", "Prompt-only Qwen2.5-7B", fractional_returns=True),
            _read_summary(args.clean_summary, "clean_sft_rollout", "Clean SFT", fractional_returns=True),
            _read_summary(args.robust_summary, "robust_clean_rollout", "FinPolicy (Robust SFT)", fractional_returns=True),
            _read_summary(
                args.teacher_summary,
                "aggressive_fixed_clean_rollout",
                "Prior Teacher",
                fractional_returns=True,
            ),
        ]
    )
    per_base = pd.concat(frames, ignore_index=True)
    order = [
        "Base only",
        "Dictionary",
        "Chinese Financial PLM",
        "Direct LLM",
        "Text-to-Return",
        "Policy-only FinMem",
        "Prompt-only Qwen2.5-7B",
        "Clean SFT",
        "PolicyGate Fixed",
        "PolicyGate Exec-WF",
        "Prior Teacher",
        "FinPolicy (Robust SFT)",
    ]
    per_base["Method"] = pd.Categorical(per_base["Method"], order, ordered=True)
    per_base["base"] = pd.Categorical(per_base["base"], BASES, ordered=True)
    per_base = per_base.sort_values(["Method", "base"]).reset_index(drop=True)
    if per_base[["Method", "base"]].duplicated().any():
        raise RuntimeError("Duplicate method/base rows in compiled paper table")
    missing = [(method, base) for method in order for base in BASES if not ((per_base.Method == method) & (per_base.base == base)).any()]
    if missing:
        raise RuntimeError(f"Missing paper-table cells: {missing}")

    base_returns = per_base[per_base["Method"] == "Base only"].set_index("base")["total_return"]
    per_base["edge_vs_matched_base_pp"] = [
        float(row.total_return) - float(base_returns.loc[row.base]) for row in per_base.itertuples()
    ]
    mean_table = per_base.groupby("Method", observed=True, sort=False)[[*METRICS, "edge_vs_matched_base_pp"]].mean().reset_index()
    mean_table["Method"] = mean_table["Method"].astype(str)
    per_base["Method"] = per_base["Method"].astype(str)
    per_base["base"] = per_base["base"].astype(str)
    return per_base, mean_table


def _bool_series(series: pd.Series) -> pd.Series:
    return series.map(lambda value: str(value).strip().lower() in {"true", "1", "yes"})


def prediction_diagnostic(path: Path, method: str) -> dict[str, object]:
    frame = pd.read_csv(path)
    frame["date"] = frame["date"].astype(str).str[:10]
    frame = frame[(frame["date"] >= "2025-01-01") & (frame["date"] <= "2025-12-31")]
    parse_ok = _bool_series(frame["parse_ok"]) if "parse_ok" in frame else pd.Series(False, index=frame.index)
    state_ok = _bool_series(frame["state_parse_ok"]) if "state_parse_ok" in frame else pd.Series(False, index=frame.index)
    target_ok = pd.to_numeric(frame.get("model_target_exposure"), errors="coerce").notna()
    return {
        "Method": method,
        "rows_2025": len(frame),
        "json_parse_rate": float(parse_ok.mean()),
        "state_parse_rate": float(state_ok.mean()),
        "target_parse_rate": float(target_ok.mean()),
        "fallback_rows": int((~parse_ok).sum()),
    }


def build_robustness_table(clean_path: Path, robust_path: Path) -> pd.DataFrame:
    clean = json.loads(clean_path.read_text(encoding="utf-8"))
    robust = json.loads(robust_path.read_text(encoding="utf-8"))
    rows = []
    definitions = [
        ("Corrupted Prior Rule", clean["fixed_gate"]),
        ("Clean SFT", clean["old_qwen"]),
        ("FinPolicy (Robust SFT)", robust["robust_qwen"]),
    ]
    for method, metrics in definitions:
        corrupt = [value for key, value in metrics.items() if key != "clean"]
        rows.append(
            {
                "Method": method,
                "clean_admission_accuracy": metrics["clean"]["admission_accuracy"],
                "corrupt_mean_admission_accuracy": sum(x["admission_accuracy"] for x in corrupt) / len(corrupt),
                "corrupt_mean_target_mae": sum(x["target_exposure_mae"] for x in corrupt) / len(corrupt),
                "corrupt_mean_joint_1pp": sum(x["joint_decision_target_accuracy"] for x in corrupt) / len(corrupt),
                "combined_admission_accuracy": metrics["combined"]["admission_accuracy"],
                "combined_target_mae": metrics["combined"]["target_exposure_mae"],
                "direction_conflict_admission_accuracy": metrics["direction_conflict"]["admission_accuracy"],
                "direction_conflict_target_mae": metrics["direction_conflict"]["target_exposure_mae"],
            }
        )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, columns: list[tuple[str, str, str]]) -> str:
    header = "| " + " | ".join(label for _, label, _ in columns) + " |"
    rule = "|" + "|".join("---" if kind == "text" else "---:" for _, _, kind in columns) + "|"
    lines = [header, rule]
    for row in frame.itertuples(index=False):
        values = []
        data = row._asdict()
        for field, _, kind in columns:
            value = data[field]
            if kind == "text":
                values.append(str(value))
            elif kind == "pct":
                values.append(f"{100.0 * float(value):.2f}")
            else:
                values.append(f"{float(value):.2f}")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    out = ROOT / "outputs" / "llm_admission" / "paper_main_2025"
    parser.add_argument("--output-dir", type=Path, default=out)
    parser.add_argument(
        "--external-summary",
        type=Path,
        default=ROOT / "codex_tmp" / "aaai_external_overlay_fixed_2025" / "simple_overlay_fixed_summary.csv",
    )
    parser.add_argument("--prompt-summary", type=Path, default=out / "backtest_prompt" / "2025" / "backtest_summary.csv")
    parser.add_argument("--clean-summary", type=Path, default=out / "backtest_clean" / "2025" / "backtest_summary.csv")
    parser.add_argument(
        "--robust-summary",
        type=Path,
        default=ROOT / "outputs" / "llm_admission" / "robustness_economic" / "clean" / "backtest_robust" / "2025" / "backtest_summary.csv",
    )
    parser.add_argument(
        "--teacher-summary",
        type=Path,
        default=ROOT / "outputs" / "llm_admission" / "robustness_economic" / "clean" / "backtest_fixed" / "2025" / "backtest_summary.csv",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_base, mean_table = build_economic_table(args)
    per_base.to_csv(args.output_dir / "paper_main_2025_per_base.csv", index=False, encoding="utf-8-sig")
    mean_table.to_csv(args.output_dir / "paper_main_2025_mean.csv", index=False, encoding="utf-8-sig")

    prediction_root = ROOT / "outputs" / "llm_admission"
    diagnostics = pd.DataFrame(
        [
            prediction_diagnostic(args.output_dir / "prompt_only_predictions_rollout.csv", "Prompt-only Qwen2.5-7B"),
            prediction_diagnostic(args.output_dir / "clean_sft_predictions_rollout.csv", "Clean SFT"),
            prediction_diagnostic(
                prediction_root / "robustness_economic" / "clean" / "robust_predictions_rollout.csv",
                "FinPolicy (Robust SFT)",
            ),
            prediction_diagnostic(
                prediction_root / "robustness_economic" / "clean" / "fixed_predictions_rollout.csv",
                "Prior Teacher",
            ),
        ]
    )
    diagnostics.to_csv(args.output_dir / "paper_model_diagnostics_2025.csv", index=False, encoding="utf-8-sig")

    robustness = build_robustness_table(
        prediction_root / "robustness_economic" / "old_qwen_robustness" / "metrics_tol1pp.json",
        prediction_root / "robustness_mvp" / "full_qwen_robust_metrics_tol1pp.json",
    )
    robustness.to_csv(args.output_dir / "paper_robustness_table.csv", index=False, encoding="utf-8-sig")

    economic_md = markdown_table(
        mean_table,
        [
            ("Method", "Method", "text"),
            ("total_return", "Return", "num"),
            ("sharpe", "Sharpe", "num"),
            ("max_drawdown", "MaxDD", "num"),
            ("turnover", "Turnover", "num"),
            ("avg_exposure", "Avg. Exposure", "num"),
            ("edge_vs_matched_base_pp", "Edge vs Base", "num"),
        ],
    )
    robust_md = markdown_table(
        robustness,
        [
            ("Method", "Method", "text"),
            ("clean_admission_accuracy", "Clean Acc.", "pct"),
            ("corrupt_mean_admission_accuracy", "Corrupt Acc.", "pct"),
            ("corrupt_mean_target_mae", "Target MAE", "pct"),
            ("corrupt_mean_joint_1pp", "Joint@1pp", "pct"),
            ("direction_conflict_admission_accuracy", "Conflict Acc.", "pct"),
        ],
    )
    (args.output_dir / "paper_tables_2025.md").write_text(
        "# Strict-2025 Main Economic Table\n\n"
        "Four-base arithmetic mean; returns, drawdowns, and edges are percentage points.\n\n"
        + economic_md
        + "\n\n# Controlled Robustness Table\n\n"
        "Eight corrupted scenarios; accuracy and MAE entries are percentages.\n\n"
        + robust_md
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote paper tables to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
