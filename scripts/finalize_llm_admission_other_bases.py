#!/usr/bin/env python
"""Finalize multi-base LLM admission metrics and backtests from one prediction CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from eval_llm_admission_distill import evaluate, read_predictions, read_truth  # noqa: E402
from run_llm_admission_walkforward import evaluate_predictions  # noqa: E402


def parse_truth_specs(values: list[str]) -> dict[str, Path]:
    specs: dict[str, Path] = {}
    for value in values:
        base, path = value.split("=", 1)
        specs[base] = Path(path)
    return specs


def metric_digest(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "matched_rows": metrics.get("matched_rows"),
        "parse_ok": metrics.get("parse_ok"),
        "admission_accuracy": metrics.get("admission_accuracy"),
        "action_accuracy": metrics.get("action_accuracy"),
        "gate_trace_joint_accuracy": (metrics.get("gate_trace") or {}).get("joint_accuracy"),
        "target_exposure": metrics.get("target_exposure"),
        "state_transition": metrics.get("state_transition"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--truth", action="append", required=True, help="BASE=/path/to/truth.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    args = parser.parse_args(argv)

    prediction_path = Path(args.predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    truth_specs = parse_truth_specs(args.truth)
    predictions = read_predictions(prediction_path)

    metric_summaries = {}
    for base, truth_path in truth_specs.items():
        metrics = evaluate(read_truth(truth_path), predictions)
        safe_base = base.lower().replace("&", "n").replace("/", "_")
        (output_dir / f"metrics_{safe_base}.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        metric_summaries[base] = metric_digest(metrics)

    _, backtest_summary = evaluate_predictions(
        prediction_csv=prediction_path,
        output_dir=output_dir / "backtest",
        bases=list(truth_specs),
        start=args.start_date,
        end=args.end_date,
        benchmark=args.benchmark,
        slippage_bps=args.slippage_bps,
        arm_name="learned_full_state_rollout",
    )
    final_summary = {
        "status": "complete",
        "execution": "BacktestEngine_next_open_ETF_COSTS",
        "teacher_state_forcing": False,
        "train_window": ["2023-01-01", "2024-12-31"],
        "test_window": [args.start_date, args.end_date],
        "metrics_by_base": metric_summaries,
        "backtest_summary": backtest_summary,
    }
    (output_dir / "final_summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
