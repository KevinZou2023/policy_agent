#!/usr/bin/env python
"""Run one-at-a-time PolicyGate parameter and price-prior sensitivity experiments."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_storage_environment() -> None:
    """Load only storage routing from the project env without executing it as shell."""

    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    allowed = {"MONGODB_URL", "MONGODB_DATABASE", "POLICY_AGENT_STORAGE_DIR"}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in allowed and key not in os.environ:
            os.environ[key] = value.strip().strip("\"'")


_load_storage_environment()

from scripts.build_llm_admission_sft import above_ma, build_record  # noqa: E402
from scripts.run_llm_admission_walkforward import (  # noqa: E402
    load_backtest_panel,
    read_csv,
    run_engine,
    write_csv,
)
from tradingagents.baseline.llm_admission import clip01  # noqa: E402
from tradingagents.baseline.policy_gate_distillation import (  # noqa: E402
    EPS,
    DistillGateConfig,
    positive_price_gate_diagnostics,
    raw_policy_adjustment,
    trace_fixed_policy_gate,
)

LOG = logging.getLogger("run_policy_gate_oat_sensitivity")
BASES = ["B&H", "MR", "TREND", "DEFENSIVE", "CASH"]
DEFAULT_PREDICTIONS = (
    ROOT
    / "outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/"
    "predictions_with_2024h1_warmup.csv"
)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [_float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return mean(values) if values else None


def _json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value))
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def build_records(item: dict[str, Any], base: str) -> list[dict[str, Any]]:
    ticker_bars = {day: {"close": price} for day, price in item["px"].items()}
    bench_bars = {day: {"close": price} for day, price in item["bench_px"].items()}
    records: list[dict[str, Any]] = []
    for row in item["rows"]:
        day = str(row["trade_date"])[:10]
        record = build_record(
            row=row,
            sector=item["sector"],
            base=base,
            base_exposure=item["base_weights"].get(day, row.get("base_mr") or 0.0),
            ticker_bars=ticker_bars,
            ticker_dates=item["px_dates"],
            bench_bars=bench_bars,
            bench_dates=item["bench_dates"],
        )
        record["policy_adj"] = row.get("policy_adj")
        for window in (15, 20, 30):
            record[f"above_ma{window}"] = above_ma(ticker_bars, item["px_dates"], day, window)
        records.append(record)
    return records


def experiment_grid(baseline: DistillGateConfig) -> list[tuple[str, str, DistillGateConfig]]:
    axes: list[tuple[str, list[Any], str]] = [
        ("H", [5, 10, 15, 20], "h"),
        ("lambda", [0.85, 0.90, 0.92, 0.95, 0.97], "lam"),
        ("C", [0.6, 0.8, 1.0], "cap"),
        ("kappa", [0.50, 0.75, 1.00], "kappa"),
        ("sector_return_7d_min", [-0.01, 0.0, 0.01], "sector_return_7d_min"),
        ("relative_return_7d_min", [-0.03, -0.02, -0.01], "relative_return_7d_min"),
        ("relative_return_20d_min", [-0.01, 0.0, 0.01], "relative_return_20d_min"),
        ("ma_window", [15, 20, 30], "ma_window"),
    ]
    return [
        (axis, str(value), replace(baseline, **{field: value}))
        for axis, values, field in axes
        for value in values
    ]


def prediction_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {
        (str(row.get("date"))[:10], str(row.get("sector")), str(row.get("base"))): row
        for row in rows
    }


def compare_student(
    records: list[dict[str, Any]],
    steps: list[Any],
    predictions: dict[tuple[str, str, str], dict[str, Any]],
    sector: str,
    base: str,
) -> dict[str, Any]:
    active = [(record, step) for record, step in zip(records, steps) if step.active]
    if not active:
        return {key: None for key in (
            "student_coverage", "decision_agreement", "action_agreement", "position_mae",
            "state_mae", "hard_state_mae", "hard_remaining_mae", "cash_remaining_mae",
        )}
    covered = decision_ok = action_ok = 0
    position_errors: list[float] = []
    cell_errors: list[float] = []
    hard_errors: list[float] = []
    hard_remaining_errors: list[float] = []
    cash_remaining_errors: list[float] = []
    for record, step in active:
        pred = predictions.get((record["date"], sector, base))
        if pred is None:
            student_admission, student_action = "reject", "keep"
            student_target = step.base_exposure
            student_state: dict[str, Any] = {}
        else:
            covered += 1
            student_admission = str(pred.get("admission") or "reject")
            student_action = str(pred.get("model_action") or pred.get("action") or "keep")
            student_target = clip01(pred.get("target_exposure"))
            student_state = _json_dict(pred.get("rollout_state_after") or pred.get("model_state_transition"))
        decision_ok += int(student_admission == step.decision.admission)
        action_ok += int(student_action == step.decision.action)
        position_errors.append(abs(student_target - step.target_exposure))
        cell_errors.append(abs(_float(student_state.get("decaying_state_after")) - step.state_after.cell))
        hard_errors.append(abs(_float(student_state.get("hard_overlay_after")) - step.state_after.hard))
        hard_remaining_errors.append(
            abs(_float(student_state.get("hard_remaining_after")) - step.state_after.hard_remaining)
        )
        cash_remaining_errors.append(
            abs(_float(student_state.get("cash_remaining_after")) - step.state_after.cash_remaining)
        )
    count = len(active)
    return {
        "student_coverage": covered / count,
        "decision_agreement": decision_ok / count,
        "action_agreement": action_ok / count,
        "position_mae": mean(position_errors),
        "state_mae": mean(cell_errors),
        "hard_state_mae": mean(hard_errors),
        "hard_remaining_mae": mean(hard_remaining_errors),
        "cash_remaining_mae": mean(cash_remaining_errors),
    }


def teacher_counts(steps: list[Any]) -> Counter:
    return Counter(
        trigger_count=sum(abs(step.accepted_adjustment) > EPS for step in steps),
        positive_trigger_count=sum(step.accepted_adjustment > EPS for step in steps),
        negative_trigger_count=sum(step.accepted_adjustment < -EPS for step in steps),
        write_count=sum(step.state_write for step in steps),
        cash_trigger_count=sum(step.cash_triggered for step in steps),
    )


def price_block_counts(records: list[dict[str, Any]], config: DistillGateConfig) -> Counter:
    counts: Counter = Counter()
    condition_keys = [
        "sector_return_7d_ok",
        "relative_return_7d_ok",
        "above_ma_ok",
        "relative_return_20d_ok",
    ]
    for record in records:
        raw = raw_policy_adjustment(record)
        digested = bool(record.get("policy_already_priced", record.get("repeated_or_digested", False)))
        if raw <= EPS or (config.use_digestion and digested):
            continue
        diag = positive_price_gate_diagnostics(record, config)
        counts["eligible_positive_triggers"] += 1
        counts["overall_pass"] += int(diag["price_gate_pass"])
        counts["overall_blocked"] += int(not diag["price_gate_pass"])
        counts["momentum_branch_pass"] += int(diag["momentum_branch"])
        counts["trend_branch_pass"] += int(diag["trend_branch"])
        for key in condition_keys:
            counts[f"{key}_fail"] += int(not diag[key])
            if diag["price_gate_pass"] or diag[key]:
                continue
            counterfactual = dict(diag)
            counterfactual[key] = True
            momentum = counterfactual["sector_return_7d_ok"] and counterfactual["relative_return_7d_ok"]
            trend = counterfactual["above_ma_ok"] and counterfactual["relative_return_20d_ok"]
            counts[f"{key}_marginal_block"] += int(momentum or trend)
    return counts


def equivalence_check() -> dict[str, Any]:
    score = 0.32
    combos = [(0.5, 1.5), (0.75, 1.0), (1.0, 0.75)]
    outputs = []
    for alpha, gamma in combos:
        records = [
            {
                "date": "2023-01-03",
                "current_base_exposure": 0.2,
                "policy_adj": alpha * score,
                "policy_direction": "long",
                "policy_already_priced": False,
                "sector_return_7d": 0.01,
                "relative_return_7d": 0.0,
                "relative_return_20d": 0.01,
                "above_ma20": True,
            },
            {"date": "2023-01-04", "current_base_exposure": 0.2, "policy_adj": 0.0},
        ]
        steps = trace_fixed_policy_gate(records, config=DistillGateConfig(gain=gamma, cap=1.0))
        outputs.append(
            {
                "alpha": alpha,
                "gamma": gamma,
                "kappa": alpha * gamma,
                "accepted": [step.accepted_adjustment for step in steps],
                "state": [step.state_after.cell for step in steps],
                "target": [step.target_exposure for step in steps],
            }
        )
    reference = {key: outputs[0][key] for key in ("accepted", "state", "target")}
    passed = all({key: item[key] for key in reference} == reference for item in outputs)
    return {"passed": passed, "semantic_score": score, "combinations": outputs}


def write_report(path: Path, summary: list[dict[str, Any]], args: argparse.Namespace) -> None:
    lines = [
        "# PolicyGate OAT sensitivity",
        "",
        f"Period: {args.start_date} to {args.end_date}. Student metrics use the frozen prediction file ",
        f"`{args.student_predictions}` and do not retrain the student for each teacher variant.",
        "",
        "| Axis | Value | Mean return | Mean Sharpe | Mean MDD | Edge vs base | Avg exposure | Position MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {axis} | {value} | {ret:.2%} | {sharpe:.3f} | {mdd:.2%} | {edge:.2%} | {exp:.2%} | {mae:.2%} |".format(
                axis=row["axis"],
                value=row["value"],
                ret=_float(row.get("total_return")),
                sharpe=_float(row.get("sharpe")),
                mdd=_float(row.get("max_drawdown")),
                edge=_float(row.get("edge_vs_matched_base")),
                exp=_float(row.get("avg_exposure")),
                mae=_float(row.get("position_mae")),
            )
        )
    lines.extend(
        [
            "",
            "Teacher trigger/write counts are unique sector-day counts, not multiplied by the five base strategies.",
            "Price-condition failures overlap because the gate is `(sector7 AND relative7) OR (MA AND relative20)`; ",
            "the blocking audit therefore reports both raw failures and marginal counterfactual blockers.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument(
        "--warmup-start-date",
        default=None,
        help="Replay teacher state from this date, while scoring only from --start-date.",
    )
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--bases", default=",".join(BASES))
    parser.add_argument("--student-predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/llm_admission/policy_gate_oat_2025")
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(message)s")
    bases = [value.strip() for value in args.bases.split(",") if value.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline = DistillGateConfig(h=10, lam=0.92, kappa=0.75, cap=1.0)
    grid = experiment_grid(baseline)
    raw_predictions = read_csv(args.student_predictions) if args.student_predictions.exists() else []
    predictions = prediction_index(raw_predictions)
    if not raw_predictions:
        LOG.warning("Student prediction file is unavailable; student metrics will use reject/keep fallback.")

    detail: list[dict[str, Any]] = []
    load_start = args.warmup_start_date or args.start_date
    base_results: dict[tuple[str, str], dict[str, Any]] = {}
    records_by_base: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = {}
    for base in bases:
        LOG.info("Loading panel and matched base: %s", base)
        items = load_backtest_panel(base, load_start, args.end_date, args.benchmark)
        items = [item for item in items if item["end"] >= args.start_date and item["start"] <= args.end_date]
        records_by_base[base] = [(item, build_records(item, base)) for item in items]
        for item, _records in records_by_base[base]:
            eval_item = {**item, "start": max(item["start"], args.start_date)}
            base_results[(base, item["run_id"])] = run_engine(eval_item, item["base_weights"], args.slippage_bps)

    count_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    for index, (axis, value, config) in enumerate(grid, 1):
        LOG.info("[%d/%d] %s=%s", index, len(grid), axis, value)
        unique_counts: Counter = Counter()
        unique_blocks: Counter = Counter()
        for base in bases:
            for item, records in records_by_base[base]:
                steps = trace_fixed_policy_gate(records, config=config)
                weights = {record["date"]: step.target_exposure for record, step in zip(records, steps)}
                eval_item = {**item, "start": max(item["start"], args.start_date)}
                metrics = run_engine(eval_item, weights, args.slippage_bps)
                matched = base_results[(base, item["run_id"])]
                eval_pairs = [
                    (record, step)
                    for record, step in zip(records, steps)
                    if args.start_date <= record["date"] <= args.end_date
                ]
                eval_records = [pair[0] for pair in eval_pairs]
                eval_steps = [pair[1] for pair in eval_pairs]
                student = compare_student(eval_records, eval_steps, predictions, item["sector"], base)
                detail.append(
                    {
                        "axis": axis,
                        "value": value,
                        "base": base,
                        "sector": item["sector"],
                        "year": item["year"],
                        "decision_run_id": item["run_id"],
                        **asdict(config),
                        "effective_kappa": config.effective_kappa,
                        **metrics,
                        "matched_base_return": matched.get("total_return"),
                        "edge_vs_matched_base": _float(metrics.get("total_return")) - _float(matched.get("total_return")),
                        **student,
                    }
                )
                if base == bases[0]:
                    unique_counts.update(teacher_counts(eval_steps))
                    unique_blocks.update(price_block_counts(eval_records, config))
        count_rows.append({"axis": axis, "value": value, **unique_counts})
        block_rows.append({"axis": axis, "value": value, **unique_blocks})

    by_base: list[dict[str, Any]] = []
    overall: list[dict[str, Any]] = []
    for axis, value, _config in grid:
        axis_rows = [row for row in detail if row["axis"] == axis and row["value"] == value]
        counts = next(row for row in count_rows if row["axis"] == axis and row["value"] == value)
        for base in bases:
            rows = [row for row in axis_rows if row["base"] == base]
            by_base.append(
                {
                    "axis": axis,
                    "value": value,
                    "base": base,
                    "sector_count": len(rows),
                    **{key: _mean(rows, key) for key in (
                        "total_return", "sharpe", "max_drawdown", "edge_vs_matched_base", "turnover",
                        "avg_exposure", "student_coverage", "decision_agreement", "action_agreement",
                        "position_mae", "state_mae", "hard_state_mae", "hard_remaining_mae",
                        "cash_remaining_mae",
                    )},
                    **{key: value for key, value in counts.items() if key not in {"axis", "value"}},
                }
            )
        overall.append(
            {
                "axis": axis,
                "value": value,
                "base_count": len(bases),
                "sector_base_count": len(axis_rows),
                **{key: _mean(axis_rows, key) for key in (
                    "total_return", "sharpe", "max_drawdown", "edge_vs_matched_base", "turnover",
                    "avg_exposure", "student_coverage", "decision_agreement", "action_agreement",
                    "position_mae", "state_mae", "hard_state_mae", "hard_remaining_mae",
                    "cash_remaining_mae",
                )},
                **{key: value for key, value in counts.items() if key not in {"axis", "value"}},
            }
        )

    equivalence = equivalence_check()
    write_csv(args.output_dir / "oat_detail.csv", detail)
    write_csv(args.output_dir / "oat_by_base.csv", by_base)
    write_csv(args.output_dir / "oat_summary.csv", overall)
    write_csv(args.output_dir / "teacher_counts.csv", count_rows)
    write_csv(args.output_dir / "price_blocking_counts.csv", block_rows)
    (args.output_dir / "equivalence_check.json").write_text(
        json.dumps(equivalence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata = {
        "period": [args.start_date, args.end_date],
        "warmup_start_date": load_start,
        "bases": bases,
        "benchmark": args.benchmark,
        "baseline": asdict(baseline),
        "baseline_effective_kappa": baseline.effective_kappa,
        "student_predictions": str(args.student_predictions),
        "student_protocol": "frozen predictions; no per-variant retraining or reinference",
        "equivalence_passed": equivalence["passed"],
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(args.output_dir / "report.md", overall, args)
    LOG.info("Wrote sensitivity outputs to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
