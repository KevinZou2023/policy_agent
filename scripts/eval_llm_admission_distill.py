#!/usr/bin/env python
"""Evaluate a distilled admission adapter against fixed-gate teacher labels."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents.baseline.llm_admission import parse_json_object  # noqa: E402


LABELS = ("admit", "reject", "risk_off")
GATE_TRACE_FIELDS = (
    "digestion_gate",
    "price_confirmation",
    "immediate_overlay",
    "overlay_source",
    "persistent_state",
    "cash_h",
    "exposure_clip",
)
STATE_CONTINUOUS_FIELDS = (
    "raw_adjustment",
    "accepted_adjustment",
    "selected_overlay",
    "decaying_state_after",
    "hard_overlay_after",
)
STATE_INTEGER_FIELDS = ("hard_remaining_after", "cash_remaining_after")


def _key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    meta = row.get("meta") or {}
    return (
        str(row.get("date") or meta.get("date") or "")[:10],
        str(row.get("sector") or meta.get("sector") or ""),
        str(row.get("ticker") or meta.get("ticker") or ""),
        str(row.get("base") or meta.get("base") or ""),
    )


def read_truth(path: Path) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    out = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out[_key(row)] = row
    return out


def read_predictions(path: Path) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return {_key(row): row for row in csv.DictReader(fh)}


def evaluate(truth: dict, predictions: dict) -> dict[str, Any]:
    common = sorted(set(truth) & set(predictions))
    confusion = {label: {pred: 0 for pred in LABELS} for label in LABELS}
    parse_ok = Counter()
    action_correct = 0
    gate_correct = Counter()
    gate_support = Counter()
    gate_truth = {field: Counter() for field in GATE_TRACE_FIELDS}
    gate_predictions = {field: Counter() for field in GATE_TRACE_FIELDS}
    gate_joint_correct = 0
    gate_joint_support = 0
    state_errors = {field: [] for field in STATE_CONTINUOUS_FIELDS}
    state_missing = Counter()
    state_integer_correct = Counter()
    state_integer_support = Counter()
    target_errors: list[float] = []
    target_missing = 0
    target_support = 0
    for key in common:
        expected = truth[key]["label"]
        predicted = predictions[key]
        y = expected["admission"]
        yhat = predicted["admission"]
        if y in confusion and yhat in confusion[y]:
            confusion[y][yhat] += 1
        parse_ok[str(predicted.get("parse_ok"))] += 1
        action_correct += expected["action"] == predicted.get("model_action", predicted.get("action"))
        expected_trace = expected.get("gate_trace") or {}
        try:
            predicted_object = parse_json_object(str(predicted.get("raw_model_output") or ""))
        except Exception:  # noqa: BLE001
            predicted_object = {}
        if expected_trace:
            predicted_trace = predicted_object.get("gate_trace") or {}
            joint_ok = True
            joint_fields = 0
            for field in GATE_TRACE_FIELDS:
                if field not in expected_trace:
                    continue
                joint_fields += 1
                gate_support[field] += 1
                expected_value = str(expected_trace[field])
                predicted_value = str(predicted_trace.get(field, "<missing>"))
                gate_truth[field][expected_value] += 1
                gate_predictions[field][predicted_value] += 1
                if expected_value == predicted_value:
                    gate_correct[field] += 1
                else:
                    joint_ok = False
            if joint_fields:
                gate_joint_support += 1
                gate_joint_correct += int(joint_ok)
        expected_state = expected.get("state_transition") or {}
        predicted_state = predicted_object.get("state_transition") or {}
        for field in STATE_CONTINUOUS_FIELDS:
            if field not in expected_state:
                continue
            try:
                state_errors[field].append(abs(float(expected_state[field]) - float(predicted_state[field])))
            except (KeyError, TypeError, ValueError):
                state_missing[field] += 1
        for field in STATE_INTEGER_FIELDS:
            if field not in expected_state:
                continue
            state_integer_support[field] += 1
            try:
                state_integer_correct[field] += int(round(float(expected_state[field])) == round(float(predicted_state[field])))
            except (KeyError, TypeError, ValueError):
                pass
        if "target_exposure" in expected:
            target_support += 1
            try:
                target_errors.append(abs(float(expected["target_exposure"]) - float(predicted_object["target_exposure"])))
            except (KeyError, TypeError, ValueError):
                target_missing += 1

    correct = sum(confusion[label][label] for label in LABELS)
    support = Counter(row["label"]["admission"] for row in truth.values() if _key(row) in common)
    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        predicted_count = sum(confusion[actual][label] for actual in LABELS)
        per_class[label] = {
            "support": support[label],
            "precision": tp / predicted_count if predicted_count else 0.0,
            "recall": tp / support[label] if support[label] else 0.0,
        }
    gate_metrics = {
        field: {
            "accuracy": gate_correct[field] / gate_support[field] if gate_support[field] else None,
            "support": gate_support[field],
            "truth_distribution": dict(gate_truth[field]),
            "prediction_distribution": dict(gate_predictions[field]),
        }
        for field in GATE_TRACE_FIELDS
        if gate_support[field]
    }
    state_metrics = {
        field: {
            "mae": sum(values) / len(values) if values else None,
            "exact_1e-4": sum(value <= 1e-4 for value in values) / len(values) if values else None,
            "support": len(values),
            "missing": state_missing[field],
        }
        for field, values in state_errors.items()
        if values
    }
    state_metrics.update(
        {
            field: {
                "accuracy": state_integer_correct[field] / state_integer_support[field]
                if state_integer_support[field]
                else None,
                "support": state_integer_support[field],
            }
            for field in STATE_INTEGER_FIELDS
            if state_integer_support[field]
        }
    )
    sorted_target_errors = sorted(target_errors)
    target_p95 = (
        sorted_target_errors[min(len(sorted_target_errors) - 1, int(0.95 * (len(sorted_target_errors) - 1)))]
        if sorted_target_errors
        else None
    )
    return {
        "truth_rows": len(truth),
        "prediction_rows": len(predictions),
        "matched_rows": len(common),
        "parse_ok": dict(parse_ok),
        "admission_accuracy": correct / len(common) if common else 0.0,
        "action_accuracy": action_correct / len(common) if common else 0.0,
        "majority_baseline": max(support.values(), default=0) / len(common) if common else 0.0,
        "truth_distribution": dict(support),
        "prediction_distribution": dict(Counter(predictions[key]["admission"] for key in common)),
        "confusion_matrix": confusion,
        "per_class": per_class,
        "gate_trace": {
            "joint_accuracy": gate_joint_correct / gate_joint_support if gate_joint_support else None,
            "joint_support": gate_joint_support,
            "per_field": gate_metrics,
        },
        "state_transition": state_metrics,
        "target_exposure": {
            "mae": sum(target_errors) / len(target_errors) if target_errors else None,
            "p95_absolute_error": target_p95,
            "exact_1e-4": sum(value <= 1e-4 for value in target_errors) / len(target_errors) if target_errors else None,
            "valid_predictions": len(target_errors),
            "missing": target_missing,
            "support": target_support,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth-file", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    metrics = evaluate(read_truth(Path(args.truth_file)), read_predictions(Path(args.predictions)))
    rendered = json.dumps(metrics, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
