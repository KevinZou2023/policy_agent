#!/usr/bin/env python
"""Prepare matched 2023H2 candidates for the FinPolicy price-context audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULL = (
    ROOT
    / "outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/train_full.jsonl"
)
DEFAULT_NO_PRICE = (
    ROOT
    / "outputs/llm_admission/student_prior_ablation/no_price_context/train_full.jsonl"
)
DEFAULT_OUTPUT = (
    ROOT / "outputs/llm_admission/student_prior_ablation/price_context_2023h2"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def candidate_identity(row: dict[str, Any]) -> tuple[str, str, str, str]:
    meta = row.get("meta") or {}
    record = row.get("record") or {}
    return (
        str(meta.get("date") or record.get("date") or "")[:10],
        str(meta.get("sector") or record.get("sector") or ""),
        str(meta.get("ticker") or record.get("ticker") or ""),
        str(meta.get("base") or record.get("base") or ""),
    )


def to_candidates(
    rows: list[dict[str, Any]], start_date: str, end_date: str
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for source in rows:
        day = candidate_identity(source)[0]
        if not start_date <= day <= end_date:
            continue
        row = dict(source)
        row.pop("label", None)
        row.pop("exposure_mapping", None)
        row["messages"] = [
            dict(message)
            for message in source.get("messages", [])
            if message.get("role") in {"system", "user"}
        ]
        candidates.append(row)
    candidates.sort(key=candidate_identity)
    return candidates


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-source", type=Path, default=DEFAULT_FULL)
    parser.add_argument("--no-price-source", type=Path, default=DEFAULT_NO_PRICE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warmup-start", default="2023-06-01")
    parser.add_argument("--end-date", default="2023-12-31")
    args = parser.parse_args()

    variants = {
        "full": to_candidates(
            read_jsonl(args.full_source), args.warmup_start, args.end_date
        ),
        "no_price_context": to_candidates(
            read_jsonl(args.no_price_source), args.warmup_start, args.end_date
        ),
    }
    identities = {
        name: [candidate_identity(row) for row in rows]
        for name, rows in variants.items()
    }
    if identities["full"] != identities["no_price_context"]:
        raise ValueError("Full and no-price candidate identities are not matched")
    if len(identities["full"]) != len(set(identities["full"])):
        raise ValueError("Duplicate candidate identities detected")

    output_paths: dict[str, Path] = {}
    for name, rows in variants.items():
        path = args.output_dir / f"{name}_candidates_with_june_warmup.jsonl"
        write_jsonl(path, rows)
        output_paths[name] = path

    manifest = {
        "purpose": "Student-level price-context audit; 2023H2 is in-sample.",
        "warmup_start": args.warmup_start,
        "evaluation_start": "2023-07-01",
        "evaluation_end": args.end_date,
        "identity_matched": True,
        "row_count_per_variant": len(identities["full"]),
        "first_date": identities["full"][0][0],
        "last_date": identities["full"][-1][0],
        "sources": {
            "full": str(args.full_source),
            "no_price_context": str(args.no_price_source),
        },
        "sha256": {name: sha256(path) for name, path in output_paths.items()},
    }
    manifest_path = args.output_dir / "candidate_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
