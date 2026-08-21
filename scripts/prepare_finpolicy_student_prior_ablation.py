#!/usr/bin/env python
"""Build schema- and identity-matched datasets for student-level teacher ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_llm_admission_distill_sft import build_examples  # noqa: E402
from build_llm_admission_robust_sft import build_rows as build_robust_rows  # noqa: E402
from build_llm_admission_robust_sft import write_jsonl  # noqa: E402
from tradingagents.baseline.llm_admission import (  # noqa: E402
    DISTILL_SYSTEM_PROMPT,
    build_messages,
)


LOG = logging.getLogger("prepare_finpolicy_student_prior_ablation")
REFERENCE_ROOT = ROOT / "outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1"
VARIANTS = {
    "no_decaying_state": {
        "no_state": True,
        "short_gate": "cash_H",
        "market_gate": "rev7",
        "no_digestion": False,
    },
    "no_cash_h": {
        "no_state": False,
        "short_gate": "off",
        "market_gate": "rev7",
        "no_digestion": False,
    },
    # Matches the paper teacher ablation exactly: the price-confirmation
    # mechanism is disabled while the PIT input schema stays controlled.
    "no_price_context": {
        "no_state": False,
        "short_gate": "cash_H",
        "market_gate": "off",
        "no_digestion": False,
    },
    "no_information_increment": {
        "no_state": False,
        "short_gate": "cash_H",
        "market_gate": "rev7",
        "no_digestion": True,
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sample_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    meta = row.get("meta") or {}
    record = row.get("record") or {}
    return (
        str(meta.get("date") or record.get("date") or "")[:10],
        str(meta.get("sector") or record.get("sector") or ""),
        str(meta.get("ticker") or record.get("ticker") or ""),
        str(meta.get("base") or record.get("base") or ""),
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_mapping(source: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in reference if key not in source]
    if missing:
        raise ValueError(f"generated row is missing reference-schema fields: {missing}")
    return {key: source[key] for key in reference}


def project_to_reference_schema(
    generated: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    """Remove later prompt fields so only the ablated mechanism differs from FinPolicy."""
    record = _project_mapping(generated["record"], reference["record"])
    meta = _project_mapping(generated["meta"], reference["meta"])
    # "all" is only an internal tracing device; exported rows retain the
    # original active-sample protocol metadata.
    meta["sample_mode"] = reference["meta"]["sample_mode"]
    meta["gate_config"] = _project_mapping(
        generated["meta"]["gate_config"], reference["meta"]["gate_config"]
    )
    label = generated.get("label")
    assistant = (
        json.dumps(label, ensure_ascii=False, separators=(",", ":"))
        if label is not None
        else None
    )
    values = {
        "messages": build_messages(record, assistant, system_prompt=DISTILL_SYSTEM_PROMPT),
        "meta": meta,
        "record": record,
        "label": label,
        "exposure_mapping": generated.get("exposure_mapping"),
    }
    return {key: values[key] for key in reference}


def lock_to_reference(
    generated: list[dict[str, Any]], reference: list[dict[str, Any]], name: str
) -> list[dict[str, Any]]:
    by_key = {}
    for row in generated:
        key = sample_key(row)
        if key in by_key:
            raise ValueError(f"duplicate generated identity in {name}: {key}")
        by_key[key] = row
    reference_keys = [sample_key(row) for row in reference]
    if len(reference_keys) != len(set(reference_keys)):
        raise ValueError(f"duplicate reference identity in {name}")
    missing = set(reference_keys) - set(by_key)
    extra = set(by_key) - set(reference_keys)
    if missing:
        raise ValueError(
            f"identity mismatch for {name}: missing={len(missing)} extra={len(extra)}"
        )
    return [
        project_to_reference_schema(by_key[key], reference_row)
        for key, reference_row in zip(reference_keys, reference)
    ]


def builder_args(
    *, variant: str, output_format: str, start_date: str, end_date: str
) -> SimpleNamespace:
    config = VARIANTS[variant]
    return SimpleNamespace(
        format=output_format,
        base="all",
        benchmark="510300.SH",
        start_date=start_date,
        end_date=end_date,
        decision_run_id=[],
        sector=None,
        year=None,
        # Trace the complete chronology, then select the exact active identities
        # used by the full teacher. An ablation can otherwise make a previously
        # state-only active row disappear before it can be matched.
        sample_mode="all",
        gate_h=10,
        gate_lambda=0.92,
        policy_gain=1.5,
        kappa=None,
        market_gate=config["market_gate"],
        short_gate=config["short_gate"],
        state_cap=1.0,
        sector_return_7d_min=0.0,
        relative_return_7d_min=-0.02,
        relative_return_20d_min=0.0,
        ma_window=20,
        no_digestion=config["no_digestion"],
        no_state=config["no_state"],
        limit=None,
    )


def robust_args(
    *, input_path: Path, output_format: str, evaluation: bool
) -> SimpleNamespace:
    return SimpleNamespace(
        input=str(input_path),
        output="",
        format=output_format,
        scenarios=(
            "all"
            if evaluation
            else "direction_conflict,semantic_score_jitter,digestion_flip,"
            "horizon_alias,semantic_field_missing"
        ),
        severity="medium",
        copies_per_row=1,
        scenario_sampling="all" if evaluation else "one",
        include_clean=True,
        seed=2027,
        limit=None,
        max_output_rows=None,
    )


def label_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str((row.get("label") or {}).get("admission")) for row in rows))


def label_differences(
    rows: list[dict[str, Any]], reference: list[dict[str, Any]]
) -> int:
    return sum(row.get("label") != ref.get("label") for row, ref in zip(rows, reference))


def prepare_variant(variant: str, output_root: Path) -> dict[str, Any]:
    variant_root = output_root / variant
    variant_root.mkdir(parents=True, exist_ok=True)

    reference_train = read_jsonl(REFERENCE_ROOT / "train.jsonl")
    reference_valid = read_jsonl(REFERENCE_ROOT / "valid.jsonl")
    reference_full = read_jsonl(REFERENCE_ROOT / "train_full.jsonl")
    reference_oos = read_jsonl(REFERENCE_ROOT / "oos_with_june_warmup.jsonl")
    reference_truth = read_jsonl(REFERENCE_ROOT / "truth_2024h2_all.jsonl")

    generated_full = build_examples(
        builder_args(
            variant=variant,
            output_format="sft",
            start_date="2023-01-01",
            end_date="2024-06-30",
        )
    )
    train_full = lock_to_reference(generated_full, reference_full, f"{variant}/train_full")
    full_by_key = {sample_key(row): row for row in train_full}
    train = [full_by_key[sample_key(row)] for row in reference_train]
    valid = [full_by_key[sample_key(row)] for row in reference_valid]

    generated_oos = build_examples(
        builder_args(
            variant=variant,
            output_format="candidates",
            start_date="2024-06-01",
            end_date="2025-12-31",
        )
    )
    oos = lock_to_reference(generated_oos, reference_oos, f"{variant}/oos")

    generated_truth = build_examples(
        builder_args(
            variant=variant,
            output_format="sft",
            start_date="2024-07-01",
            end_date="2024-12-31",
        )
    )
    truth = lock_to_reference(generated_truth, reference_truth, f"{variant}/truth_2024h2")

    paths = {
        "train": variant_root / "train.jsonl",
        "valid": variant_root / "valid.jsonl",
        "train_full": variant_root / "train_full.jsonl",
        "oos": variant_root / "oos_with_june_warmup.jsonl",
        "truth": variant_root / "truth_2024h2_all.jsonl",
        "robust_train": variant_root / "train_augmented.jsonl",
        "robust_eval": variant_root / "oos_2024h2_all_scenarios.jsonl",
    }
    for name, rows in (
        ("train", train),
        ("valid", valid),
        ("train_full", train_full),
        ("oos", oos),
        ("truth", truth),
    ):
        write_jsonl(paths[name], rows)

    robust_train = build_robust_rows(
        robust_args(input_path=paths["train"], output_format="sft", evaluation=False)
    )
    robust_eval = build_robust_rows(
        robust_args(input_path=paths["truth"], output_format="candidates", evaluation=True)
    )
    write_jsonl(paths["robust_train"], robust_train)
    write_jsonl(paths["robust_eval"], robust_eval)

    manifest = {
        "variant": variant,
        "teacher_config": VARIANTS[variant],
        "reference_root": str(REFERENCE_ROOT),
        "identity_matched": True,
        "prompt_schema_matched": True,
        "training_protocol": {
            "clean_raw_rows": len(train_full),
            "clean_sampling_reference": str(REFERENCE_ROOT / "train_full.jsonl"),
            "clean_expected_effective_rows_per_epoch": 11825,
            "clean_expected_steps": 2958,
            "robust_rows": len(robust_train),
            "robust_expected_steps": 1751,
        },
        "row_counts": {
            "train": len(train),
            "valid": len(valid),
            "train_full": len(train_full),
            "oos": len(oos),
            "truth_2024h2": len(truth),
            "robust_train": len(robust_train),
            "robust_eval": len(robust_eval),
        },
        "label_distribution": {
            "train_full": label_distribution(train_full),
            "truth_2024h2": label_distribution(truth),
        },
        "label_differences_from_full_teacher": {
            "train_full": label_differences(train_full, reference_full),
            "truth_2024h2": label_differences(truth, reference_truth),
        },
        "sha256": {name: sha256(path) for name, path in paths.items()},
    }
    manifest_path = variant_root / "data_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    LOG.info("Prepared %s datasets under %s", variant, variant_root)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help=f"Comma-separated subset of: {','.join(VARIANTS)}",
    )
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "outputs/llm_admission/student_prior_ablation"),
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        parser.error(f"unknown variants: {','.join(unknown)}")
    output_root = Path(args.output_root)
    manifests = [prepare_variant(variant, output_root) for variant in variants]
    (output_root / "data_manifest.json").write_text(
        json.dumps({"variants": manifests}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
