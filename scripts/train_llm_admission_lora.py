#!/usr/bin/env python
"""Fine-tune the local Qwen admission judge with LoRA/QLoRA."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import re
from collections import Counter
from pathlib import Path


LOG = logging.getLogger("train_llm_admission_lora")


def require_training_stack() -> None:
    missing = []
    for name in ("torch", "transformers", "datasets", "peft", "trl"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "Missing LLM training packages: "
            + ", ".join(missing)
            + ". Run scripts/setup_policy_llm_env.sh first."
        )


def load_json_dataset(path: str):
    from datasets import Dataset

    # The streaming JSON builder infers nested schemas per Arrow chunk. A field
    # that is null in the first chunk but numeric later then fails as
    # "Couldn't cast double to null". Infer once from the complete JSONL list.
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"No training rows found in {path}")
    return Dataset.from_list(rows)


def parse_label_multipliers(value: str | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in (value or "").split(","):
        if not item.strip():
            continue
        label, raw_multiplier = item.split("=", 1)
        multiplier = int(raw_multiplier)
        if multiplier < 1:
            raise ValueError("label multipliers must be positive integers")
        out[label.strip()] = multiplier
    return out


def oversample_admission_labels(dataset, multipliers: dict[str, int], *, seed: int = 42):
    if not multipliers:
        return dataset
    indices: list[int] = []
    counts = Counter()
    for idx, label_obj in enumerate(dataset["label"]):
        admission = str((label_obj or {}).get("admission") or "")
        multiplier = multipliers.get(admission, 1)
        indices.extend([idx] * multiplier)
        counts[admission] += multiplier
    LOG.info("Effective train-label counts after sampling: %s", dict(counts))
    return dataset.select(indices).shuffle(seed=seed)


def _sample_key(meta: dict | None) -> tuple[str, str, str, str]:
    meta = meta or {}
    return (
        str(meta.get("date") or "")[:10],
        str(meta.get("sector") or ""),
        str(meta.get("ticker") or ""),
        str(meta.get("base") or ""),
    )


def gate_state_reference_map(dataset) -> dict[tuple[str, str, str, str], dict]:
    """Index reference teacher traces by the stable PIT sample identity."""
    out = {}
    for meta in dataset["meta"]:
        key = _sample_key(meta)
        if key in out:
            raise ValueError(f"duplicate sampling-reference identity: {key}")
        out[key] = ((meta or {}).get("teacher_gate_trace") or {})
    return out


def oversample_gate_states(
    dataset,
    multipliers: dict[str, int],
    *,
    seed: int = 42,
    reference_traces: dict[tuple[str, str, str, str], dict] | None = None,
):
    """Increase rare teacher-state rows without changing validation prevalence."""
    if not multipliers:
        return dataset
    indices: list[int] = []
    counts = Counter()
    missing_reference = []
    for idx, meta in enumerate(dataset["meta"]):
        if reference_traces is None:
            trace = (meta or {}).get("teacher_gate_trace") or {}
        else:
            key = _sample_key(meta)
            trace = reference_traces.get(key)
            if trace is None:
                missing_reference.append(key)
                continue
        states = {
            str(trace.get("persistent_state") or ""),
            "price_pass" if trace.get("price_confirmation") == "pass" else "",
        }
        multiplier = max([multipliers.get(state, 1) for state in states] or [1])
        indices.extend([idx] * multiplier)
        for state in states - {""}:
            counts[state] += multiplier
    if missing_reference:
        preview = ", ".join(map(str, missing_reference[:3]))
        raise ValueError(
            f"sampling reference is missing {len(missing_reference)} train identities; first: {preview}"
        )
    LOG.info("Effective gate-state counts after sampling: %s", dict(counts))
    return dataset.select(indices).shuffle(seed=seed)


def validate_completion_lengths(dataset, tokenizer, max_length: int, *, name: str) -> None:
    prompt_too_long = 0
    full_too_long = 0
    max_prompt = 0
    max_full = 0
    for example in dataset:
        prompt = str(example["prompt"])
        completion = str(example["completion"])
        prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        full_len = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"])
        max_prompt = max(max_prompt, prompt_len)
        max_full = max(max_full, full_len)
        prompt_too_long += prompt_len >= max_length
        full_too_long += full_len > max_length
    LOG.info(
        "%s completion-length audit: rows=%d max_prompt=%d max_full=%d max_length=%d",
        name,
        len(dataset),
        max_prompt,
        max_full,
        max_length,
    )
    if prompt_too_long or full_too_long:
        raise ValueError(
            f"{name} completion-only rows exceed max_seq_length={max_length}: "
            f"prompt_truncates_completion={prompt_too_long}, full_sample_truncated={full_too_long}, "
            f"required_at_least={max_full}"
        )


def resolve_resume_checkpoint(value: str | None, output_dir: Path) -> str | None:
    if not value:
        return None
    if value != "auto":
        checkpoint = Path(value)
        if not checkpoint.is_dir():
            raise ValueError(f"resume checkpoint does not exist: {checkpoint}")
        return str(checkpoint)
    candidates = []
    for path in output_dir.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and path.is_dir():
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise ValueError(f"no checkpoint-* directories found under {output_dir}")
    return str(max(candidates)[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", default="/mnt/d/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--valid_file", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Evaluate every N optimizer steps; defaults to logging_steps when omitted.",
    )
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop after N optimizer steps; useful for benchmarks.")
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help='Checkpoint directory, or "auto" to use the latest checkpoint-* in output_dir.',
    )
    parser.add_argument(
        "--init-adapter",
        default=None,
        help="Initialize from an existing LoRA adapter before starting a new trainer run.",
    )
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--completion-only-loss",
        action="store_true",
        help="Mask the system/user prompt and train only on the assistant JSON completion.",
    )
    parser.add_argument(
        "--label-multipliers",
        default=None,
        help='Train-only row multipliers such as "risk_off=4,reject=2"; validation stays natural.',
    )
    parser.add_argument(
        "--state-multipliers",
        default=None,
        help='Train-only multipliers such as "written=4,active=2,price_pass=4".',
    )
    parser.add_argument(
        "--state-multiplier-reference-file",
        default=None,
        help=(
            "Optional JSONL whose teacher traces determine state-multiplier weights. "
            "This keeps the sampled identities fixed in teacher-mechanism ablations."
        ),
    )
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--validate-data-only", action="store_true")
    args = parser.parse_args(argv)

    if args.init_adapter and args.resume_from_checkpoint:
        parser.error("--init-adapter and --resume-from-checkpoint are mutually exclusive")
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(message)s")
    require_training_stack()

    import torch
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTTrainer

    train_ds = load_json_dataset(args.train_file)
    valid_ds = load_json_dataset(args.valid_file) if args.valid_file else None
    sampling_reference_ds = (
        load_json_dataset(args.state_multiplier_reference_file)
        if args.state_multiplier_reference_file
        else None
    )
    original_train_rows = len(train_ds)
    train_ds = oversample_admission_labels(train_ds, parse_label_multipliers(args.label_multipliers))
    train_ds = oversample_gate_states(
        train_ds,
        parse_label_multipliers(args.state_multipliers),
        reference_traces=(
            gate_state_reference_map(sampling_reference_ds)
            if sampling_reference_ds is not None
            else None
        ),
    )
    LOG.info(
        "Loaded train=%d (effective=%d) valid=%d rows",
        original_train_rows,
        len(train_ds),
        len(valid_ds) if valid_ds is not None else 0,
    )
    if args.validate_data_only:
        return 0

    try:
        from trl import SFTConfig
    except ImportError:
        SFTConfig = None
        from transformers import TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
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

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        quantization_config=quantization_config,
    )
    model.config.use_cache = False

    def to_text(example):
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    def to_prompt_completion(example):
        messages = list(example["messages"])
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError("completion-only loss requires an assistant message in every training row")
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        completion = str(messages[-1].get("content") or "") + tokenizer.eos_token + "\n"
        return {"prompt": prompt, "completion": completion}

    formatter = to_prompt_completion if args.completion_only_loss else to_text
    train_ds = train_ds.map(formatter, remove_columns=train_ds.column_names)
    if valid_ds is not None:
        valid_ds = valid_ds.map(formatter, remove_columns=valid_ds.column_names)
    if args.completion_only_loss:
        validate_completion_lengths(train_ds, tokenizer, args.max_seq_length, name="train")
        if valid_ds is not None:
            validate_completion_lengths(valid_ds, tokenizer, args.max_seq_length, name="valid")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[x.strip() for x in args.target_modules.split(",") if x.strip()],
    )
    output_dir = Path(args.output_dir)
    if args.init_adapter:
        adapter_path = Path(args.init_adapter)
        if not adapter_path.is_dir():
            raise ValueError(f"initial adapter does not exist: {adapter_path}")
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=False,
        )
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
        lora_config = None
    output_dir.mkdir(parents=True, exist_ok=True)

    common_kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        report_to=[],
        bf16=args.bf16,
        save_total_limit=args.save_total_limit,
    )
    if args.max_steps > 0:
        common_kwargs["max_steps"] = args.max_steps

    if SFTConfig is not None:
        sft_params = inspect.signature(SFTConfig.__init__).parameters
        length_arg = "max_length" if "max_length" in sft_params else "max_seq_length"
        sft_kwargs = {
            **common_kwargs,
            length_arg: args.max_seq_length,
            "packing": False,
            "eval_strategy": "steps" if valid_ds is not None else "no",
        }
        if valid_ds is not None and args.eval_steps is not None:
            sft_kwargs["eval_steps"] = args.eval_steps
        if args.completion_only_loss:
            if "completion_only_loss" not in sft_params:
                raise RuntimeError("Installed TRL does not support completion_only_loss")
            sft_kwargs["completion_only_loss"] = True
        else:
            sft_kwargs["dataset_text_field"] = "text"
        train_args = SFTConfig(**sft_kwargs)
    else:
        if args.completion_only_loss:
            raise RuntimeError("completion-only loss requires TRL SFTConfig")
        train_args = TrainingArguments(
            **common_kwargs,
            evaluation_strategy="steps" if valid_ds is not None else "no",
            eval_steps=args.eval_steps,
        )

    trainer_kwargs = dict(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
    )
    if lora_config is not None:
        trainer_kwargs["peft_config"] = lora_config
    try:
        trainer = SFTTrainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = SFTTrainer(**trainer_kwargs, tokenizer=tokenizer)

    if args.init_adapter:
        LOG.info("Initialized trainable LoRA weights from %s", args.init_adapter)
    LOG.info(
        "Starting LoRA SFT: source_train_rows=%d effective_train_rows=%d valid_rows=%s completion_only_loss=%s",
        original_train_rows,
        len(train_ds),
        len(valid_ds) if valid_ds is not None else 0,
        args.completion_only_loss,
    )
    resume_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)
    if resume_checkpoint:
        LOG.info("Resuming trainer state from %s", resume_checkpoint)
    result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    metrics = dict(result.metrics or {})
    if valid_ds is not None:
        metrics.update({f"eval_{k}": v for k, v in trainer.evaluate().items()})
    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Saved LoRA adapter and metrics to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
