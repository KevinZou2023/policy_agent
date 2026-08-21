#!/usr/bin/env python
"""Build clean-target SFT or evaluation rows under parser/market corruption."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents.baseline.llm_admission import (  # noqa: E402
    DISTILL_SYSTEM_PROMPT,
    build_messages,
    parse_json_object,
)
from tradingagents.baseline.llm_admission_robustness import (  # noqa: E402
    SCENARIOS,
    corruption_rng,
    corrupt_record,
    parse_scenarios,
    sample_identity,
)


LOG = logging.getLogger("build_llm_admission_robust_sft")


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def clean_label(row: dict[str, Any]) -> dict[str, Any]:
    label = row.get("label")
    if isinstance(label, dict):
        return label
    for message in reversed(row.get("messages") or []):
        if message.get("role") == "assistant":
            return parse_json_object(str(message.get("content") or ""))
    raise ValueError("Source row has neither label nor assistant completion")


def _output_row(
    source: dict[str, Any],
    *,
    record: dict[str, Any],
    label: dict[str, Any],
    sample_id: str,
    scenario: str,
    severity: str,
    copy_index: int,
    changed_fields: list[str],
    original_values: dict[str, Any],
    output_format: str,
) -> dict[str, Any]:
    meta = dict(source.get("meta") or {})
    robustness = {
        "sample_id": sample_id,
        "source_sample_id": sample_identity(source),
        "scenario": scenario,
        "severity": severity,
        "copy_index": copy_index,
        "changed_fields": changed_fields,
        "original_values": original_values,
        "target_source": "clean_fixed_policy_gate",
        "state_mode": "clean_teacher_forced",
    }
    meta.update(
        {
            "sample_id": sample_id,
            "robustness_scenario": scenario,
            "robustness_severity": severity,
            "robustness": robustness,
        }
    )
    assistant = (
        json.dumps(label, ensure_ascii=False, separators=(",", ":"))
        if output_format == "sft"
        else None
    )
    out = {
        "messages": build_messages(
            record,
            assistant,
            system_prompt=DISTILL_SYSTEM_PROMPT,
        ),
        "meta": meta,
        "record": record,
        # Candidates retain hidden reference targets for offline evaluation.
        # The inference script only sends messages/record to the model.
        "label": label,
        "robustness": robustness,
    }
    if source.get("exposure_mapping") is not None:
        out["exposure_mapping"] = source["exposure_mapping"]
    return out


def build_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    source_rows = read_jsonl(Path(args.input), args.limit)
    scenarios = parse_scenarios(args.scenarios)
    output: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for source in source_rows:
        label = clean_label(source)
        identity = sample_identity(source)
        if args.include_clean:
            sample_id = f"{identity}|clean|0"
            output.append(
                _output_row(
                    source,
                    record=dict(source.get("record") or {}),
                    label=label,
                    sample_id=sample_id,
                    scenario="clean",
                    severity="none",
                    copy_index=0,
                    changed_fields=[],
                    original_values={},
                    output_format=args.format,
                )
            )
            counts["clean"] += 1

        row_scenarios = scenarios
        if getattr(args, "scenario_sampling", "all") == "one":
            chooser = corruption_rng(
                seed=args.seed,
                identity=identity,
                scenario="scenario_choice",
                copy_index=0,
            )
            row_scenarios = [scenarios[chooser.randrange(len(scenarios))]]
        for scenario in row_scenarios:
            for copy_index in range(args.copies_per_row):
                corruption = corrupt_record(
                    source.get("record") or {},
                    scenario=scenario,
                    severity=args.severity,
                    seed=args.seed,
                    identity=identity,
                    copy_index=copy_index,
                )
                sample_id = f"{identity}|{scenario}|{args.severity}|{copy_index}"
                output.append(
                    _output_row(
                        source,
                        record=corruption.record,
                        label=label,
                        sample_id=sample_id,
                        scenario=scenario,
                        severity=args.severity,
                        copy_index=copy_index,
                        changed_fields=list(corruption.changed_fields),
                        original_values=corruption.original_values,
                        output_format=args.format,
                    )
                )
                counts[scenario] += 1

    if args.max_output_rows:
        output = output[: args.max_output_rows]
    LOG.info(
        "Built %d rows from %d clean rows; scenario counts before output cap: %s",
        len(output),
        len(source_rows),
        dict(counts),
    )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Clean fixed-gate distillation JSONL.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=["sft", "candidates"], default="sft")
    parser.add_argument(
        "--scenarios",
        default="direction_conflict,semantic_score_jitter,digestion_flip,"
        "horizon_alias,semantic_field_missing,rationale_dropout,market_jitter",
        help=f"Comma-separated scenarios or all. Available: {','.join(SCENARIOS)}",
    )
    parser.add_argument("--severity", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--copies-per-row", type=int, default=1)
    parser.add_argument(
        "--scenario-sampling",
        choices=["all", "one"],
        default="all",
        help="Apply every selected scenario or choose one deterministically per source row.",
    )
    parser.add_argument("--include-clean", action="store_true")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--limit", type=int, default=None, help="Maximum clean source rows.")
    parser.add_argument("--max-output-rows", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    if args.copies_per_row < 1:
        parser.error("--copies-per-row must be at least 1")
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )
    write_jsonl(Path(args.output), build_rows(args))
    LOG.info("Wrote robustness rows to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
