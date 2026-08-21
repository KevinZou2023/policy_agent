#!/usr/bin/env python
"""Audit teacher, prediction, and backtest weights on the same daily keys."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from run_llm_admission_walkforward import (
    fixed_rule_weights,
    load_backtest_panel,
    prediction_weight_fn,
    read_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--feature-audit", action="store_true")
    args = parser.parse_args()

    predictions = read_csv(Path(args.predictions))
    truth = {}
    feature_counts = defaultdict(int)
    with Path(args.truth).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            row = json.loads(line)
            meta = row["meta"]
            record = row.get("record") or {}
            feature_counts["rows"] += 1
            feature_counts["relative_7_missing"] += int(record.get("relative_return_7d") is None)
            feature_counts["relative_20_missing"] += int(record.get("relative_return_20d") is None)
            truth[(meta["date"][:10], meta["sector"], meta["ticker"])] = float(
                row["label"]["target_exposure"]
            )

    rows = []
    counts = defaultdict(int)
    errors = defaultdict(list)
    for item in load_backtest_panel(args.base, args.start, args.end, "510300.SH"):
        learned = prediction_weight_fn(predictions, item, item["base_weights"], args.base)
        fixed = fixed_rule_weights(item) or {}
        for day, base_weight in item["base_weights"].items():
            key = (day, item["sector"], item["ticker"])
            teacher = truth.get(key)
            learned_weight = learned.get(day)
            fixed_weight = fixed.get(day)
            has_prediction = teacher is not None
            counts["days"] += 1
            counts["covered"] += int(has_prediction)
            if learned_weight is not None and fixed_weight is not None:
                errors["learned_vs_fixed"].append(abs(learned_weight - fixed_weight))
                errors["learned_vs_fixed_covered" if has_prediction else "learned_vs_fixed_missing"].append(
                    abs(learned_weight - fixed_weight)
                )
            if teacher is not None and fixed_weight is not None:
                errors["teacher_vs_fixed"].append(abs(teacher - fixed_weight))
            rows.append(
                {
                    "date": day,
                    "sector": item["sector"],
                    "ticker": item["ticker"],
                    "base_weight": base_weight,
                    "teacher_target": teacher,
                    "learned_backtest_weight": learned_weight,
                    "fixed_backtest_weight": fixed_weight,
                    "has_prediction": has_prediction,
                    "teacher_vs_fixed_abs": abs(teacher - fixed_weight)
                    if teacher is not None and fixed_weight is not None
                    else None,
                }
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "base": args.base,
        "days": counts["days"],
        "covered": counts["covered"],
        "coverage": counts["covered"] / counts["days"],
        "relative_7_missing_rate": feature_counts["relative_7_missing"] / feature_counts["rows"],
        "relative_20_missing_rate": feature_counts["relative_20_missing"] / feature_counts["rows"],
        **{f"{name}_mae": mean(values) if values else None for name, values in errors.items()},
        **{f"{name}_max": max(values) if values else None for name, values in errors.items()},
        "worst_teacher_vs_fixed": sorted(
            (row for row in rows if row["teacher_vs_fixed_abs"] is not None),
            key=lambda row: row["teacher_vs_fixed_abs"],
            reverse=True,
        )[:10],
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
