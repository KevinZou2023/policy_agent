#!/usr/bin/env python
"""Extract reproducible qualitative cases from frozen 2024H2 predictions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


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


def number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / "outputs/llm_admission"
    parser.add_argument("--dataset", type=Path, default=base / "robustness_mvp/oos_2024h2_all_scenarios.jsonl")
    parser.add_argument("--robust", type=Path, default=base / "robustness_autonomous/robust_predictions.csv")
    parser.add_argument("--clean-control", type=Path, default=base / "robustness_autonomous/compute_matched_clean_predictions.csv")
    parser.add_argument("--output", type=Path, default=base / "finpolicy_review_revision/failure_case_audit.csv")
    args = parser.parse_args()

    truth: dict[str, dict[str, Any]] = {}
    with args.dataset.open("r", encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            meta = item["meta"]
            truth[str(meta["sample_id"])] = {"meta": meta, "record": item["record"], "label": item["label"]}
    robust = {row["sample_id"]: row for row in read_csv(args.robust)}
    control = {row["sample_id"]: row for row in read_csv(args.clean_control)}

    def matches(row: dict[str, str], label: dict[str, Any], tolerance: float = 0.01) -> bool:
        return row.get("admission") == label.get("admission") and abs(number(row.get("model_target_exposure")) - number(label.get("target_exposure"))) <= tolerance

    cases: list[tuple[str, str]] = []
    for sample_id, item in truth.items():
        if item["meta"].get("robustness_scenario") != "direction_conflict" or item["meta"].get("base") != "MR":
            continue
        rr, cc = robust.get(sample_id), control.get(sample_id)
        if rr and cc and matches(rr, item["label"]) and not matches(cc, item["label"]):
            cases.append(("upstream_conflict_corrected", sample_id))
            break
    for sample_id, item in truth.items():
        if item["meta"].get("robustness_scenario") != "clean":
            continue
        rr = robust.get(sample_id)
        if rr and not matches(rr, item["label"]):
            cases.append(("clean_input_failure", sample_id))
            break
    negative_fallback: str | None = None
    for sample_id, item in truth.items():
        if item["meta"].get("robustness_scenario") != "clean" or item["label"].get("admission") != "risk_off":
            continue
        negative_fallback = negative_fallback or sample_id
        rr = robust.get(sample_id)
        if rr and matches(rr, item["label"]):
            cases.append(("severe_negative_deleveraging", sample_id))
            break
    else:
        if negative_fallback:
            cases.append(("severe_negative_deleveraging_missed_by_student", negative_fallback))
    volatile: list[tuple[float, str]] = []
    for sample_id, item in truth.items():
        if item["meta"].get("robustness_scenario") != "clean":
            continue
        rr = robust.get(sample_id)
        if rr:
            vol = number(item["record"].get("vol_regime"))
            error = abs(number(rr.get("model_target_exposure")) - number(item["label"].get("target_exposure")))
            volatile.append((vol + error, sample_id))
    if volatile:
        cases.append(("high_volatility_state_transition", max(volatile)[1]))

    output: list[dict[str, Any]] = []
    for case_type, sample_id in cases:
        item = truth[sample_id]
        rr = robust.get(sample_id, {})
        cc = control.get(sample_id, {})
        record, label, meta = item["record"], item["label"], item["meta"]
        output.append(
            {
                "case_type": case_type,
                "sample_id": sample_id,
                "date": meta.get("date"),
                "sector": meta.get("sector"),
                "ticker": meta.get("ticker"),
                "base": meta.get("base"),
                "scenario": meta.get("robustness_scenario"),
                "policy_direction": record.get("policy_direction"),
                "vol_regime": record.get("vol_regime"),
                "teacher_admission": label.get("admission"),
                "teacher_action": label.get("action"),
                "teacher_target": label.get("target_exposure"),
                "finpolicy_admission": rr.get("admission"),
                "finpolicy_action": rr.get("model_action"),
                "finpolicy_target": rr.get("model_target_exposure"),
                "clean_control_admission": cc.get("admission"),
                "clean_control_target": cc.get("model_target_exposure"),
                "parse_ok": rr.get("parse_ok"),
                "state_parse_ok": rr.get("state_parse_ok"),
                "teacher_reason": label.get("reason"),
                "finpolicy_reason": rr.get("reason"),
            }
        )
    write_csv(args.output, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
