#!/usr/bin/env python
"""Benchmark inference batch sizes with one model load and fixed prompts."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from types import SimpleNamespace

from infer_llm_admission import generate_batch, load_model, normalize_candidate, read_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-sizes", default="4,8,12,16,20")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()

    candidates = read_jsonl(Path(args.input), None)
    if len(candidates) < args.samples:
        raise ValueError(f"need at least {args.samples} candidates, got {len(candidates)}")
    stride = max(1, len(candidates) // args.samples)
    selected = candidates[::stride][: args.samples]

    model_args = SimpleNamespace(
        model_name_or_path=args.model_name_or_path,
        adapter_path=args.adapter_path,
        prompt_only=False,
        load_in_4bit=True,
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
    )
    tokenizer, model = load_model(model_args)
    messages = [normalize_candidate(row)[1] for row in selected]

    import torch

    generate_batch(tokenizer, model, messages[:1], model_args)
    rows = []
    for batch_size in [int(value) for value in args.batch_sizes.split(",")]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        outputs = []
        status = "ok"
        error = ""
        try:
            for offset in range(0, len(messages), batch_size):
                outputs.extend(generate_batch(tokenizer, model, messages[offset : offset + batch_size], model_args))
            torch.cuda.synchronize()
        except torch.OutOfMemoryError as exc:
            status = "oom"
            error = str(exc).splitlines()[0]
            torch.cuda.empty_cache()
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "batch_size": batch_size,
                "status": status,
                "samples": len(outputs),
                "elapsed_seconds": round(elapsed, 4),
                "samples_per_second": round(len(outputs) / elapsed, 6) if outputs else 0.0,
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
                "error": error,
            }
        )
        print(rows[-1], flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
