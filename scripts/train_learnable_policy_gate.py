#!/usr/bin/env python
"""Train Qwen with a differentiable, recurrent PolicyGate inside the model."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
from pathlib import Path


LOG = logging.getLogger("train_learnable_policy_gate")


def require_stack() -> None:
    missing = []
    for name in ("torch", "transformers", "peft"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "Missing learnable-gate packages: "
            + ", ".join(missing)
            + ". Run scripts/setup_policy_llm_env.sh first."
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--valid-file", default=None)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sequence-length", type=int, default=10)
    parser.add_argument("--sequence-stride", type=int, default=None)
    parser.add_argument("--history-size", type=int, default=5)
    parser.add_argument(
        "--policy-events-file",
        default=None,
        help=(
            "Optional raw policy-event JSONL. When supplied, recent history uses "
            "true event identities; otherwise legacy daily-summary changes are used."
        ),
    )
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--gate-hidden-size", type=int, default=256)
    parser.add_argument("--gate-dropout", type=float, default=0.10)
    parser.add_argument("--state-cap", type=float, default=1.0)
    parser.add_argument("--teacher-forcing-ratio", type=float, default=1.0)
    parser.add_argument(
        "--teacher-forcing-end",
        type=float,
        default=0.0,
        help="Linearly anneal teacher-state use to this ratio by the final step.",
    )
    parser.add_argument("--return-loss-weight", type=float, default=0.0)
    parser.add_argument("--transaction-cost", type=float, default=0.0)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--validate-data-only", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    if args.sequence_length <= 0:
        parser.error("--sequence-length must be positive")
    if not 0.0 <= args.teacher_forcing_ratio <= 1.0:
        parser.error("--teacher-forcing-ratio must be in [0, 1]")
    if not 0.0 <= args.teacher_forcing_end <= 1.0:
        parser.error("--teacher-forcing-end must be in [0, 1]")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )
    require_stack()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModel,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    from tradingagents.baseline.learnable_policy_gate import (
        GateLossConfig,
        LearnableGateConfig,
        LearnablePolicyGateCell,
        QwenPolicyGateModel,
    )
    from tradingagents.baseline.learnable_policy_gate_data import (
        GateDataCollator,
        GateSequenceDataset,
        MARKET_FEATURE_SIZE,
        build_event_history_lookup,
        build_recent_history_lookup,
        fit_market_feature_stats,
        read_gate_jsonl,
        read_policy_event_jsonl,
    )

    train_rows = read_gate_jsonl(args.train_file)
    valid_rows = read_gate_jsonl(args.valid_file) if args.valid_file else []
    market_stats = fit_market_feature_stats(train_rows)
    if args.return_loss_weight > 0.0:
        return_rows = sum(
            any(
                (row.get("record") or {}).get(name) is not None
                for name in (
                    "next_open_return",
                    "forward_return_1d",
                    "execution_return_1d",
                )
            )
            for row in train_rows
        )
        if return_rows == 0:
            raise ValueError(
                "--return-loss-weight is positive, but the training rows contain no "
                "next-open/forward execution return labels"
            )
    all_rows = [*train_rows, *valid_rows]
    if args.policy_events_file:
        history_lookup = build_event_history_lookup(
            all_rows,
            read_policy_event_jsonl(args.policy_events_file),
            max_history=args.history_size,
        )
        history_source = "raw_policy_events"
    else:
        history_lookup = build_recent_history_lookup(
            all_rows, max_history=args.history_size
        )
        history_source = "legacy_daily_summary_change"
    dataset_kwargs = {
        "history_lookup": history_lookup,
        "market_stats": market_stats,
        "sequence_length": args.sequence_length,
        "stride": args.sequence_stride,
    }
    train_dataset = GateSequenceDataset(train_rows, **dataset_kwargs)
    valid_dataset = GateSequenceDataset(valid_rows, **dataset_kwargs) if valid_rows else None
    LOG.info(
        "Loaded rows train=%d valid=%d; windows train=%d valid=%d; sequence=%d history=%s",
        len(train_rows),
        len(valid_rows),
        len(train_dataset),
        len(valid_dataset) if valid_dataset is not None else 0,
        args.sequence_length,
        history_source,
    )
    if args.validate_data_only:
        LOG.info("Data validation succeeded; market_feature_size=%d", MARKET_FEATURE_SIZE)
        return 0

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    collator = GateDataCollator(tokenizer, max_length=args.max_length)

    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        )
    encoder = AutoModel.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        quantization_config=quantization_config,
    )
    if args.load_in_4bit:
        encoder = prepare_model_for_kbit_training(
            encoder,
            use_gradient_checkpointing=args.gradient_checkpointing,
        )
    elif args.gradient_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[
            item.strip() for item in args.target_modules.split(",") if item.strip()
        ],
    )
    encoder = get_peft_model(encoder, lora_config)
    policy_hidden_size = int(
        getattr(encoder.config, "hidden_size", 0)
        or getattr(encoder.config, "d_model", 0)
    )
    if policy_hidden_size <= 0:
        raise RuntimeError("Could not determine the Qwen encoder hidden size")

    gate_config = LearnableGateConfig(
        policy_hidden_size=policy_hidden_size,
        market_feature_size=MARKET_FEATURE_SIZE,
        gate_hidden_size=args.gate_hidden_size,
        dropout=args.gate_dropout,
        state_cap=args.state_cap,
    )
    loss_config = GateLossConfig(
        return_weight=args.return_loss_weight,
        transaction_cost=args.transaction_cost,
    )
    gate_cell = LearnablePolicyGateCell(gate_config)
    encoder_device = next(encoder.parameters()).device
    gate_cell.to(device=encoder_device, dtype=torch.float32)
    model = QwenPolicyGateModel(
        encoder,
        gate_cell,
        loss_config=loss_config,
        teacher_forcing_ratio=args.teacher_forcing_ratio,
    )

    common = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_grad_norm": 1.0,
        "logging_steps": args.logging_steps,
        "report_to": [],
        "bf16": args.bf16,
        "remove_unused_columns": False,
        "prediction_loss_only": True,
        "save_strategy": "no",
        "seed": args.seed,
    }
    training_parameters = inspect.signature(TrainingArguments.__init__).parameters
    eval_name = "eval_strategy" if "eval_strategy" in training_parameters else "evaluation_strategy"
    common[eval_name] = "steps" if valid_dataset is not None else "no"
    if valid_dataset is not None:
        common["eval_steps"] = args.eval_steps
    training_args = TrainingArguments(**common)

    class TeacherForcingAnnealCallback(TrainerCallback):
        def on_step_begin(self, training_args, state, control, model=None, **kwargs):
            if model is None:
                return control
            denominator = max(1, int(state.max_steps))
            progress = min(1.0, max(0.0, float(state.global_step) / denominator))
            model.teacher_forcing_ratio = (
                args.teacher_forcing_ratio
                + (args.teacher_forcing_end - args.teacher_forcing_ratio) * progress
            )
            return control

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[TeacherForcingAnnealCallback()],
    )
    result = trainer.train()
    metrics = dict(result.metrics or {})
    if valid_dataset is not None:
        metrics.update({f"eval_{key}": value for key, value in trainer.evaluate().items()})

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(str(output_dir / "encoder_adapter"))
    tokenizer.save_pretrained(str(output_dir / "encoder_adapter"))
    torch.save(gate_cell.state_dict(), output_dir / "policy_gate_heads.pt")
    metadata = {
        "architecture": "qwen_differentiable_policy_gate_v1",
        "base_model": args.model_name_or_path,
        "gate_config": gate_config.to_dict(),
        "loss_config": loss_config.to_dict(),
        "market_feature_stats": market_stats.to_dict(),
        "history_size": args.history_size,
        "history_source": history_source,
        "policy_events_file": args.policy_events_file,
        "sequence_length": args.sequence_length,
        "teacher_forcing_ratio": args.teacher_forcing_ratio,
        "teacher_forcing_end": args.teacher_forcing_end,
        "metrics": metrics,
    }
    (output_dir / "learnable_gate_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOG.info("Saved learnable PolicyGate to %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
