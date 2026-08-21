#!/usr/bin/env python
"""Evaluate clean-target robustness of LLM and deterministic PolicyGate decisions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents.baseline.llm_admission import parse_json_object  # noqa: E402
from tradingagents.baseline.llm_admission_robustness import (  # noqa: E402
    fixed_gate_local_prediction,
)
from tradingagents.baseline.policy_gate_distillation import (  # noqa: E402
    teacher_completion,
)


LABELS = ("admit", "reject", "risk_off")
STATE_FIELDS = (
    "raw_adjustment",
    "accepted_adjustment",
    "selected_overlay",
    "decaying_state_after",
    "hard_overlay_after",
    "hard_remaining_after",
    "cash_remaining_after",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_id(row: dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    robust = row.get("robustness") or meta.get("robustness") or {}
    value = row.get("sample_id") or meta.get("sample_id") or robust.get("sample_id")
    if not value:
        raise ValueError("Robustness row/prediction is missing sample_id")
    return str(value)


def scenario(row: dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    robust = row.get("robustness") or meta.get("robustness") or {}
    return str(
        row.get("robustness_scenario")
        or meta.get("robustness_scenario")
        or robust.get("scenario")
        or "unknown"
    )


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def prediction_object(row: dict[str, Any]) -> dict[str, Any]:
    raw = str(row.get("raw_model_output") or "")
    if raw:
        try:
            return parse_json_object(raw)
        except Exception:  # noqa: BLE001
            pass
    state = row.get("state_transition")
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except json.JSONDecodeError:
            state = None
    return {
        "admission": row.get("admission"),
        "action": row.get("model_action") or row.get("action"),
        "target_exposure": row.get("model_target_exposure", row.get("target_exposure")),
        "state_transition": state or {},
    }


def fixed_predictions(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        step = fixed_gate_local_prediction(candidate)
        meta = candidate.get("meta") or {}
        raw = teacher_completion(step)
        rows.append(
            {
                "sample_id": sample_id(candidate),
                "robustness_scenario": scenario(candidate),
                "robustness_severity": meta.get("robustness_severity"),
                "date": step.date,
                "sector": meta.get("sector"),
                "ticker": meta.get("ticker"),
                "base": meta.get("base"),
                "admission": step.decision.admission,
                "action": step.decision.action,
                "model_action": step.decision.action,
                "confidence": step.decision.confidence,
                "reason": step.decision.reason,
                "model_target_exposure": step.target_exposure,
                "target_exposure": step.target_exposure,
                "target_exposure_delta": step.target_delta,
                "raw_model_output": raw,
                "parse_ok": True,
                "baseline": "runtime_fixed_gate_corrupted_input",
            }
        )
    return rows


def summarize(
    candidates: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    tolerance: float,
) -> dict[str, Any]:
    admission_correct = 0
    action_correct = 0
    exact = 0
    parse_ok = 0
    target_errors: list[float] = []
    state_errors: dict[str, list[float]] = defaultdict(list)
    confusion = {label: {pred: 0 for pred in LABELS} for label in LABELS}
    missing = Counter()

    for candidate in candidates:
        sid = sample_id(candidate)
        prediction = predictions.get(sid)
        if prediction is None:
            missing["prediction"] += 1
            continue
        expected = candidate["label"]
        predicted = prediction_object(prediction)
        expected_admission = str(expected.get("admission"))
        predicted_admission = str(predicted.get("admission"))
        expected_action = str(expected.get("action"))
        predicted_action = str(predicted.get("action"))
        admission_ok = expected_admission == predicted_admission
        action_ok = expected_action == predicted_action
        admission_correct += admission_ok
        action_correct += action_ok
        if expected_admission in confusion and predicted_admission in confusion[expected_admission]:
            confusion[expected_admission][predicted_admission] += 1

        y = number(expected.get("target_exposure"))
        yhat = number(predicted.get("target_exposure"))
        target_ok = False
        if y is None or yhat is None:
            missing["target_exposure"] += 1
        else:
            error = abs(y - yhat)
            target_errors.append(error)
            target_ok = error <= tolerance
        exact += admission_ok and action_ok and target_ok

        expected_state = expected.get("state_transition") or {}
        predicted_state = predicted.get("state_transition") or {}
        for field in STATE_FIELDS:
            y_state = number(expected_state.get(field))
            yhat_state = number(predicted_state.get(field))
            if y_state is None or yhat_state is None:
                missing[f"state:{field}"] += 1
            else:
                state_errors[field].append(abs(y_state - yhat_state))
        parse_ok += str(prediction.get("parse_ok", "")).lower() in {"true", "1"}

    matched = len(candidates) - missing["prediction"]
    sorted_errors = sorted(target_errors)
    p95 = (
        sorted_errors[min(len(sorted_errors) - 1, int(0.95 * (len(sorted_errors) - 1)))]
        if sorted_errors
        else None
    )
    return {
        "rows": len(candidates),
        "matched_rows": matched,
        "parse_rate": parse_ok / matched if matched else None,
        "admission_accuracy": admission_correct / matched if matched else None,
        "action_accuracy": action_correct / matched if matched else None,
        "joint_decision_target_accuracy": exact / matched if matched else None,
        "target_exposure_mae": (
            sum(target_errors) / len(target_errors) if target_errors else None
        ),
        "target_exposure_p95_absolute_error": p95,
        "state_transition_mae": {
            field: sum(errors) / len(errors)
            for field, errors in state_errors.items()
            if errors
        },
        "missing": dict(missing),
        "confusion_matrix": confusion,
    }


def by_scenario(
    candidates: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    tolerance: float,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        groups[scenario(row)].append(row)
    return {
        name: summarize(rows, predictions, tolerance=tolerance)
        for name, rows in sorted(groups.items())
    }


def recovery_metrics(
    candidates: list[dict[str, Any]],
    fixed: dict[str, dict[str, Any]],
    model: dict[str, dict[str, Any]],
    *,
    tolerance: float,
) -> dict[str, Any]:
    fixed_failures = 0
    recovered = 0
    model_failures_on_fixed_success = 0
    for row in candidates:
        sid = sample_id(row)
        if sid not in fixed or sid not in model:
            continue
        expected = row["label"]
        fixed_obj = prediction_object(fixed[sid])
        model_obj = prediction_object(model[sid])

        def correct(obj: dict[str, Any]) -> bool:
            y = number(expected.get("target_exposure"))
            yhat = number(obj.get("target_exposure"))
            return bool(
                obj.get("admission") == expected.get("admission")
                and obj.get("action") == expected.get("action")
                and y is not None
                and yhat is not None
                and abs(y - yhat) <= tolerance
            )

        fixed_ok = correct(fixed_obj)
        model_ok = correct(model_obj)
        if not fixed_ok:
            fixed_failures += 1
            recovered += model_ok
        elif not model_ok:
            model_failures_on_fixed_success += 1
    return {
        "fixed_gate_failure_rows": fixed_failures,
        "recovered_rows": recovered,
        "recovery_rate": recovered / fixed_failures if fixed_failures else None,
        "failures_when_fixed_gate_correct": model_failures_on_fixed_success,
    }


def add_degradation(metrics: dict[str, Any]) -> None:
    clean = metrics.get("clean")
    if not clean:
        return
    for name, values in metrics.items():
        if name == "clean":
            continue
        values["degradation_vs_clean"] = {
            "admission_accuracy": (
                values["admission_accuracy"] - clean["admission_accuracy"]
                if values["admission_accuracy"] is not None
                and clean["admission_accuracy"] is not None
                else None
            ),
            "joint_decision_target_accuracy": (
                values["joint_decision_target_accuracy"]
                - clean["joint_decision_target_accuracy"]
                if values["joint_decision_target_accuracy"] is not None
                and clean["joint_decision_target_accuracy"] is not None
                else None
            ),
            "target_exposure_mae": (
                values["target_exposure_mae"] - clean["target_exposure_mae"]
                if values["target_exposure_mae"] is not None
                and clean["target_exposure_mae"] is not None
                else None
            ),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--predictions", default=None, help="Optional LLM prediction CSV.")
    parser.add_argument("--prediction-name", default="llm")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixed-predictions-output", default=None)
    parser.add_argument("--target-tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--state-mode",
        choices=["clean_teacher_forced", "autonomous_rollout"],
        default="clean_teacher_forced",
        help="State protocol used to generate the supplied model predictions.",
    )
    args = parser.parse_args(argv)

    candidates = read_jsonl(Path(args.candidates))
    fixed_rows = fixed_predictions(candidates)
    fixed = {sample_id(row): row for row in fixed_rows}
    fixed_metrics = by_scenario(
        candidates,
        fixed,
        tolerance=args.target_tolerance,
    )
    add_degradation(fixed_metrics)
    result: dict[str, Any] = {
        "protocol": {
            "reference_target": "clean Fixed PolicyGate label",
            "corrupted_runtime_rule": "Fixed PolicyGate receives corrupted fields",
            "state_mode": args.state_mode,
            "target_tolerance": args.target_tolerance,
        },
        "fixed_gate": fixed_metrics,
    }

    if args.fixed_predictions_output:
        write_csv(Path(args.fixed_predictions_output), fixed_rows)
    if args.predictions:
        model_rows = read_csv(Path(args.predictions))
        model = {sample_id(row): row for row in model_rows}
        model_metrics = by_scenario(
            candidates,
            model,
            tolerance=args.target_tolerance,
        )
        add_degradation(model_metrics)
        result[args.prediction_name] = model_metrics
        result[f"{args.prediction_name}_vs_fixed_recovery"] = recovery_metrics(
            [row for row in candidates if scenario(row) != "clean"],
            fixed,
            model,
            tolerance=args.target_tolerance,
        )

    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
