#!/usr/bin/env python
"""Run autonomous chronological inference with a trained learnable PolicyGate."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any


LOG = logging.getLogger("infer_learnable_policy_gate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--policy-events-file", default=None)
    parser.add_argument(
        "--warmup-file",
        action="append",
        default=[],
        help="Earlier rows used to warm autonomous state without emitting predictions.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def _state_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    from tradingagents.baseline.learnable_policy_gate_data import (
        row_base,
        row_sector,
        row_ticker,
    )

    meta = row.get("meta") or {}
    scenario = str(meta.get("robustness_scenario") or "clean")
    return row_sector(row), row_ticker(row), row_base(row), scenario


def _write_outputs(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".jsonl":
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    from tradingagents.baseline.learnable_policy_gate import (
        GateLossConfig,
        LearnableGateConfig,
        LearnablePolicyGateCell,
        QwenPolicyGateModel,
    )
    from tradingagents.baseline.learnable_policy_gate_data import (
        GateDataCollator,
        MarketFeatureStats,
        build_event_history_lookup,
        build_gate_example,
        build_recent_history_lookup,
        read_gate_jsonl,
        read_policy_event_jsonl,
        row_date,
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    metadata = json.loads(
        (checkpoint_dir / "learnable_gate_config.json").read_text(encoding="utf-8")
    )
    input_rows = read_gate_jsonl(args.input_file)
    if args.limit is not None:
        input_rows = input_rows[: args.limit]
    warmup_rows: list[dict[str, Any]] = []
    for path in args.warmup_file:
        warmup_rows.extend(read_gate_jsonl(path))
    all_rows = [*warmup_rows, *input_rows]
    history_size = int(metadata.get("history_size", 5))
    events_file = args.policy_events_file or metadata.get("policy_events_file")
    if events_file:
        history_lookup = build_event_history_lookup(
            all_rows,
            read_policy_event_jsonl(events_file),
            max_history=history_size,
        )
    else:
        history_lookup = build_recent_history_lookup(
            all_rows, max_history=history_size
        )
    market_stats = MarketFeatureStats.from_dict(metadata["market_feature_stats"])

    base_model = args.base_model or metadata["base_model"]
    adapter_dir = checkpoint_dir / "encoder_adapter"
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        )
    encoder = AutoModel.from_pretrained(
        base_model,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        quantization_config=quantization_config,
    )
    encoder = PeftModel.from_pretrained(encoder, adapter_dir, is_trainable=False)
    gate_config = LearnableGateConfig(**metadata["gate_config"])
    gate_cell = LearnablePolicyGateCell(gate_config)
    gate_cell.load_state_dict(
        torch.load(
            checkpoint_dir / "policy_gate_heads.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    device = next(encoder.parameters()).device
    gate_cell.to(device=device, dtype=torch.float32)
    model = QwenPolicyGateModel(
        encoder,
        gate_cell,
        loss_config=GateLossConfig(**metadata.get("loss_config", {})),
        teacher_forcing_ratio=0.0,
    )
    model.eval()
    collator = GateDataCollator(tokenizer, max_length=args.max_length)

    emit_ids = {id(row) for row in input_rows}
    rows_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        rows_by_date[row_date(row)].append(row)
    states: dict[tuple[str, str, str, str], list[float]] = {}
    previous_targets: dict[tuple[str, str, str, str], float] = {}
    predictions: list[dict[str, Any]] = []

    for day in sorted(rows_by_date):
        day_rows = rows_by_date[day]
        for start in range(0, len(day_rows), args.batch_size):
            batch_rows = day_rows[start : start + args.batch_size]
            examples = []
            for row in batch_rows:
                example = build_gate_example(
                    row,
                    history_lookup=history_lookup,
                    market_stats=market_stats,
                )
                key = _state_key(row)
                example["previous_state"] = states.get(key, [0.0, 0.0, 0.0])
                example["previous_target"] = previous_targets.get(
                    key, example["base_exposure"]
                )
                examples.append({"group": key, "steps": [example]})
            batch = collator(examples)
            model_inputs = {
                key: batch[key].to(device)
                for key in (
                    "input_ids",
                    "attention_mask",
                    "market_features",
                    "base_exposure",
                    "previous_state",
                )
            }
            with torch.inference_mode():
                output = model(**model_inputs)
            target = output["target_exposure"][:, 0].float().cpu().tolist()
            state_after = output["state_after"][:, 0].float().cpu().tolist()
            novelty = output["novelty_gate"][:, 0].float().cpu().tolist()
            price = output["price_gate"][:, 0].float().cpu().tolist()
            risk = output["risk_gate"][:, 0].float().cpu().tolist()
            for row, example, target_value, state_value, new_g, price_g, risk_g in zip(
                batch_rows,
                [item["steps"][0] for item in examples],
                target,
                state_after,
                novelty,
                price,
                risk,
            ):
                key = _state_key(row)
                states[key] = state_value
                previous_targets[key] = target_value
                if id(row) not in emit_ids:
                    continue
                base = float(example["base_exposure"])
                delta = target_value - base
                action = "increase" if delta > 1e-3 else "reduce" if delta < -1e-3 else "keep"
                predictions.append(
                    {
                        "date": day,
                        "sector": key[0],
                        "ticker": key[1],
                        "base": key[2],
                        "base_exposure": round(base, 8),
                        "target_exposure": round(target_value, 8),
                        "target_exposure_delta": round(delta, 8),
                        "action": action,
                        "novelty_gate": round(new_g, 8),
                        "price_gate": round(price_g, 8),
                        "risk_gate": round(risk_g, 8),
                        "fast_state_after": round(state_value[0], 8),
                        "slow_state_after": round(state_value[1], 8),
                        "risk_state_after": round(state_value[2], 8),
                    }
                )
        LOG.info("Processed %s (%d rows)", day, len(day_rows))

    _write_outputs(Path(args.output), predictions)
    LOG.info("Wrote %d predictions to %s", len(predictions), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
