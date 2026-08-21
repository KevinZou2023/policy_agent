#!/usr/bin/env python
"""Run prompt-only or LoRA-adapter admission inference over candidate JSONL."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents.baseline.llm_admission import (  # noqa: E402
    build_messages,
    clip01,
    decision_to_exposure,
    parse_admission_json,
)


LOG = logging.getLogger("infer_llm_admission")


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def normalize_candidate(
    row: dict[str, Any],
    record_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    record = record_override or row.get("record") or dict(row.get("meta") or {})
    messages = row.get("messages")
    if messages and record_override is None:
        messages = [m for m in messages if m.get("role") in {"system", "user"}]
    elif messages:
        system_prompt = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), None)
        messages = build_messages(record, system_prompt=system_prompt) if system_prompt else build_messages(record)
    else:
        messages = build_messages(record)
    return record, messages


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_model_state(parsed_object: dict[str, Any] | None) -> tuple[dict[str, float | int] | None, str | None]:
    transition = (parsed_object or {}).get("state_transition")
    if not isinstance(transition, dict):
        return None, "missing state_transition"
    continuous = {
        key: _finite_number(transition.get(key))
        for key in ("decaying_state_after", "hard_overlay_after")
    }
    integers = {
        key: _finite_number(transition.get(key))
        for key in ("hard_remaining_after", "cash_remaining_after")
    }
    missing = [key for key, value in {**continuous, **integers}.items() if value is None]
    if missing:
        return None, "invalid state fields: " + ", ".join(missing)
    return (
        {
            "decaying_state_after": float(continuous["decaying_state_after"]),
            "hard_overlay_after": float(continuous["hard_overlay_after"]),
            "hard_remaining_after": max(0, int(round(float(integers["hard_remaining_after"])))),
            "cash_remaining_after": max(0, int(round(float(integers["cash_remaining_after"])))),
        },
        None,
    )


def apply_rollout_state(record: dict[str, Any], state: dict[str, float | int]) -> dict[str, Any]:
    return {
        **record,
        "policy_state_before": state["decaying_state_after"],
        "policy_hard_overlay_before": state["hard_overlay_after"],
        "policy_hard_remaining_before": state["hard_remaining_after"],
        "policy_cash_remaining_before": state["cash_remaining_after"],
    }


def sanitize_model_state(record: dict[str, Any], state: dict[str, float | int]) -> dict[str, float | int]:
    cap = abs(_finite_number(record.get("gate_cap")) or 0.6)
    horizon = max(0, int(round(_finite_number(record.get("gate_h")) or 10)))
    return {
        "decaying_state_after": max(-cap, min(cap, float(state["decaying_state_after"]))),
        "hard_overlay_after": max(-1.0, min(1.0, float(state["hard_overlay_after"]))),
        "hard_remaining_after": min(horizon, max(0, int(state["hard_remaining_after"]))),
        "cash_remaining_after": min(horizon, max(0, int(state["cash_remaining_after"]))),
    }


def fallback_rollout_state(record: dict[str, Any], state: dict[str, float | int]) -> dict[str, float | int]:
    hard_remaining = max(0, int(state["hard_remaining_after"]) - 1)
    cash_remaining = max(0, int(state["cash_remaining_after"]) - 1)
    hard = float(state["hard_overlay_after"]) if int(state["hard_remaining_after"]) > 0 else 0.0
    lam = _finite_number(record.get("gate_lambda")) or 0.9
    cell = float(state["decaying_state_after"]) * lam
    return {
        "decaying_state_after": 0.0 if abs(cell) < 1e-5 else cell,
        "hard_overlay_after": hard,
        "hard_remaining_after": hard_remaining,
        "cash_remaining_after": cash_remaining,
    }


def state_key(row: dict[str, Any], record: dict[str, Any]) -> tuple[str, str, str, str]:
    meta = row.get("meta") or {}
    robust = row.get("robustness") or meta.get("robustness") or {}
    return (
        str(record.get("base") or meta.get("base") or row.get("base") or ""),
        str(record.get("sector") or meta.get("sector") or ""),
        str(record.get("ticker") or record.get("etf") or meta.get("ticker") or ""),
        str(
            row.get("robustness_scenario")
            or meta.get("robustness_scenario")
            or robust.get("scenario")
            or ""
        ),
    )


def prediction_state_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Rebuild the exact rollout key from a persisted prediction row."""

    return (
        str(row.get("base") or ""),
        str(row.get("sector") or ""),
        str(row.get("ticker") or ""),
        str(row.get("robustness_scenario") or ""),
    )


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if args.backend == "vllm":
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        model = LLM(
            model=args.model_name_or_path,
            dtype="bfloat16",
            enable_lora=bool(args.adapter_path and not args.prompt_only),
            max_lora_rank=args.max_lora_rank,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=args.enable_prefix_caching,
            enforce_eager=args.vllm_enforce_eager,
            trust_remote_code=True,
        )
        lora_request = (
            LoRARequest("policy-admission", 1, args.adapter_path)
            if args.adapter_path and not args.prompt_only
            else None
        )
        return tokenizer, (model, lora_request)

    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
    )
    if args.adapter_path and not args.prompt_only:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    return tokenizer, model


def generate_batch(tokenizer, model, message_batches: list[list[dict[str, str]]], args) -> list[str]:
    import torch

    prompts = [tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) for messages in message_batches]
    if args.backend == "vllm":
        from vllm import SamplingParams

        engine, lora_request = model
        outputs = engine.generate(
            prompts,
            SamplingParams(
                temperature=args.temperature,
                max_tokens=args.max_new_tokens,
            ),
            lora_request=lora_request,
            use_tqdm=False,
        )
        return [output.outputs[0].text.strip() for output in outputs]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    do_sample = args.temperature > 0
    generate_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = args.temperature
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generate_kwargs)
    prompt_width = inputs["input_ids"].shape[-1]
    return [
        tokenizer.decode(row[prompt_width:], skip_special_tokens=True).strip()
        for row in output_ids
    ]


def generate_one(tokenizer, model, messages: list[dict[str, str]], args) -> str:
    return generate_batch(tokenizer, model, [messages], args)[0]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def output_key(row: dict[str, Any]) -> tuple[str, ...]:
    meta = row.get("meta") or {}
    record = row.get("record") or {}
    sample_id = row.get("sample_id") or meta.get("sample_id")
    if sample_id:
        return ("sample_id", str(sample_id))
    return (
        str(row.get("date") or record.get("date") or meta.get("date") or "")[:10],
        str(row.get("sector") or record.get("sector") or meta.get("sector") or ""),
        str(row.get("ticker") or record.get("ticker") or record.get("etf") or meta.get("ticker") or ""),
        str(row.get("base") or record.get("base") or meta.get("base") or ""),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", default="/mnt/d/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--prompt-only", action="store_true")
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--additional-input",
        action="append",
        default=[],
        help="Additional candidate JSONL files to evaluate in the same model process.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--jsonl-output", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--risk-off-mode", choices=["cash", "reduce"], default="cash")
    parser.add_argument("--reduce-fraction", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=1536)
    parser.add_argument("--max-lora-rank", type=int, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--vllm-enforce-eager", action="store_true")
    parser.add_argument("--enable-prefix-caching", action="store_true", default=True)
    parser.add_argument("--no-prefix-caching", dest="enable_prefix_caching", action="store_false")
    parser.add_argument("--resume", action="store_true", help="Resume from predictions already stored in --output.")
    parser.add_argument(
        "--use-model-target-exposure",
        action="store_true",
        help="Use the model's numeric target_exposure after clipping to [0, 1].",
    )
    parser.add_argument(
        "--rollout-state",
        action="store_true",
        help="Replace teacher-forced gate pre-state with each sector's previous predicted state.",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(message)s")
    input_paths = [args.input, *args.additional_input]
    candidates = []
    for input_path in input_paths:
        candidates.extend(read_jsonl(Path(input_path), args.limit))
    if args.limit is not None:
        candidates = candidates[: args.limit]
    if args.rollout_state:
        candidates.sort(
            key=lambda row: (
                str((row.get("meta") or {}).get("date") or (row.get("record") or {}).get("date") or "")[:10],
                str((row.get("meta") or {}).get("base") or (row.get("record") or {}).get("base") or ""),
                str((row.get("meta") or {}).get("sector") or (row.get("record") or {}).get("sector") or ""),
            )
        )
    if args.batch_size < 1:
        raise ValueError("batch-size must be at least 1")
    output_path = Path(args.output)
    out_rows: list[dict[str, Any]] = read_csv(output_path) if args.resume and output_path.exists() else []
    rollout_states: dict[tuple[str, str, str, str], dict[str, float | int]] = {}
    completed_keys = {output_key(row) for row in out_rows}
    if completed_keys:
        for row in out_rows:
            try:
                state = json.loads(str(row.get("rollout_state_after") or ""))
            except json.JSONDecodeError:
                continue
            if isinstance(state, dict):
                rollout_states[prediction_state_key(row)] = state
        candidates = [row for row in candidates if output_key(row) not in completed_keys]
        LOG.info("Resuming with %d completed predictions; %d candidates remain", len(out_rows), len(candidates))
    if not candidates:
        LOG.info("No candidates remain; output is already complete")
        return 0
    tokenizer, model = load_model(args)
    if args.rollout_state:
        grouped_candidates = [
            list(group)
            for _, group in itertools.groupby(
                candidates,
                key=lambda row: str((row.get("meta") or {}).get("date") or (row.get("record") or {}).get("date") or "")[:10],
            )
        ]
    else:
        grouped_candidates = [candidates]

    completed = len(out_rows)
    total = completed + len(candidates)
    for day_rows in grouped_candidates:
        for offset in range(0, len(day_rows), args.batch_size):
            batch = day_rows[offset : offset + args.batch_size]
            normalized = []
            for row in batch:
                base_record, _ = normalize_candidate(row)
                key = state_key(row, base_record)
                if args.rollout_state:
                    state = rollout_states.setdefault(
                        key,
                        {
                            "decaying_state_after": 0.0,
                            "hard_overlay_after": 0.0,
                            "hard_remaining_after": 0,
                            "cash_remaining_after": 0,
                        },
                    )
                    normalized.append(normalize_candidate(row, apply_rollout_state(base_record, state)))
                else:
                    normalized.append((base_record, normalize_candidate(row)[1]))
            raw_outputs = generate_batch(tokenizer, model, [messages for _, messages in normalized], args)
            for row, (record, _), raw in zip(batch, normalized, raw_outputs):
                parsed = parse_admission_json(raw)
                model_target = _finite_number((parsed.parsed_object or {}).get("target_exposure"))
                if args.use_model_target_exposure and model_target is not None:
                    base = clip01(record.get("current_base_exposure", record.get("base_mr")))
                    target = clip01(model_target)
                    exposure = {
                        "target_exposure": round(target, 6),
                        "target_exposure_delta": round(target - base, 6),
                        "recommended_action": parsed.decision.action,
                    }
                else:
                    exposure = decision_to_exposure(
                        record,
                        parsed.decision,
                        alpha=args.alpha,
                        risk_off_mode=args.risk_off_mode,
                        reduce_fraction=args.reduce_fraction,
                    )
                predicted_state, state_error = parse_model_state(parsed.parsed_object)
                key = state_key(row, record)
                if args.rollout_state:
                    rollout_states[key] = (
                        sanitize_model_state(record, predicted_state)
                        if predicted_state
                        else fallback_rollout_state(record, rollout_states[key])
                    )
                meta = row.get("meta") or {}
                out_rows.append(
                    {
                        "sample_id": meta.get("sample_id") or (row.get("robustness") or {}).get("sample_id"),
                        "robustness_scenario": meta.get("robustness_scenario"),
                        "robustness_severity": meta.get("robustness_severity"),
                        "date": record.get("date") or meta.get("date"),
                        "sector": record.get("sector") or meta.get("sector"),
                        "ticker": record.get("ticker") or record.get("etf") or meta.get("ticker"),
                        "base": record.get("base") or meta.get("base"),
                        "admission": parsed.decision.admission,
                        "action": exposure["recommended_action"],
                        "model_action": parsed.decision.action,
                        "confidence": parsed.decision.confidence,
                        "reason": parsed.decision.reason,
                        "model_target_exposure": model_target,
                        "model_state_transition": json.dumps(predicted_state, ensure_ascii=False) if predicted_state else None,
                        "rollout_state_after": json.dumps(rollout_states.get(key), ensure_ascii=False)
                        if args.rollout_state
                        else None,
                        "state_parse_ok": predicted_state is not None,
                        "state_parse_error": state_error,
                        "rollout_state": args.rollout_state,
                        "raw_model_output": parsed.raw_model_output,
                        "parse_ok": parsed.parse_ok,
                        "parse_error": parsed.parse_error,
                        **exposure,
                    }
                )
            completed += len(batch)
            write_csv(output_path, out_rows)
            if args.jsonl_output:
                write_jsonl_rows(Path(args.jsonl_output), out_rows)
            if completed % 25 < len(batch) or completed == total:
                LOG.info("Generated %d/%d", completed, total)

    write_csv(output_path, out_rows)
    if args.jsonl_output:
        write_jsonl_rows(Path(args.jsonl_output), out_rows)
    LOG.info("Wrote %d predictions to %s", len(out_rows), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
