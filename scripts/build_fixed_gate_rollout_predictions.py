#!/usr/bin/env python
"""Replay the fixed PolicyGate with independent chronological state per strategy."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents.baseline.llm_admission_robustness import gate_config_from_row  # noqa: E402
from tradingagents.baseline.policy_gate_distillation import (  # noqa: E402
    teacher_completion,
    trace_fixed_policy_gate,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    candidates = read_jsonl(Path(args.input))
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        meta = row.get("meta") or {}
        record = row.get("record") or {}
        key = (
            str(record.get("sector") or meta.get("sector") or ""),
            str(record.get("ticker") or record.get("etf") or meta.get("ticker") or ""),
            str(record.get("base") or meta.get("base") or ""),
        )
        groups[key].append(row)

    output: list[dict[str, Any]] = []
    for rows in groups.values():
        rows.sort(key=lambda row: str((row.get("record") or {}).get("date") or (row.get("meta") or {}).get("date") or "")[:10])
        steps = trace_fixed_policy_gate(
            [(row.get("record") or {}) for row in rows],
            config=gate_config_from_row(rows[0]),
        )
        for row, step in zip(rows, steps):
            meta = row.get("meta") or {}
            record = row.get("record") or {}
            state = {
                "raw_adjustment": round(step.raw_adjustment, 8),
                "accepted_adjustment": round(step.accepted_adjustment, 8),
                "selected_overlay": round(step.selected_overlay, 8),
                "decaying_state_after": round(step.state_after.cell, 8),
                "hard_overlay_after": round(step.state_after.hard, 8),
                "hard_remaining_after": step.state_after.hard_remaining,
                "cash_remaining_after": step.state_after.cash_remaining,
            }
            output.append(
                {
                    "sample_id": meta.get("sample_id") or (row.get("robustness") or {}).get("sample_id"),
                    "robustness_scenario": meta.get("robustness_scenario") or "clean",
                    "date": step.date,
                    "sector": record.get("sector") or meta.get("sector"),
                    "ticker": record.get("ticker") or record.get("etf") or meta.get("ticker"),
                    "base": record.get("base") or meta.get("base"),
                    "admission": step.decision.admission,
                    "action": step.decision.action,
                    "model_action": step.decision.action,
                    "confidence": step.decision.confidence,
                    "reason": step.decision.reason,
                    "model_target_exposure": step.target_exposure,
                    "target_exposure": step.target_exposure,
                    "target_exposure_delta": step.target_delta,
                    "model_state_transition": json.dumps(state, ensure_ascii=False),
                    "rollout_state_after": json.dumps(state, ensure_ascii=False),
                    "state_parse_ok": True,
                    "parse_ok": True,
                    "raw_model_output": teacher_completion(step),
                    "baseline": "fixed_gate_independent_rollout",
                }
            )

    output.sort(key=lambda row: (str(row["date"]), str(row["base"]), str(row["sector"])))
    write_csv(Path(args.output), output)
    print(f"Wrote {len(output)} fixed-gate rollout predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
