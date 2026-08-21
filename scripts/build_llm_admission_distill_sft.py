#!/usr/bin/env python
"""Build SFT rows that distill the stateful fixed PolicyGate teacher."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from build_llm_admission_sft import (  # noqa: E402
    BENCH_DEFAULT,
    above_ma,
    base_weights_for_rows,
    build_record,
    iter_panel_specs,
    load_bars,
    parse_date,
    write_jsonl,
)
from tradingagents import storage  # noqa: E402
from tradingagents.baseline.llm_admission import DISTILL_SYSTEM_PROMPT, build_messages  # noqa: E402
from tradingagents.baseline.strategy_lib import load_closes  # noqa: E402
from tradingagents.baseline.policy_gate_distillation import (  # noqa: E402
    EPS,
    DistillGateConfig,
    attach_teacher_state,
    teacher_completion,
    teacher_gate_trace,
    trace_fixed_policy_gate,
)


LOG = logging.getLogger("build_llm_admission_distill_sft")


def load_fixed_gate_bars(ts_code: str, end: str) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Use the exact close-history source/window used by the paper Fixed Gate."""
    pairs = load_closes(ts_code, end, calendar_lookback_days=760)
    bars = {day: {"close": float(close)} for day, close in pairs}
    return bars, sorted(bars)


def _step_meta(step) -> dict[str, Any]:
    return {
        "teacher_admission": step.decision.admission,
        "teacher_action": step.decision.action,
        "teacher_confidence": step.decision.confidence,
        "teacher_target_exposure": round(step.target_exposure, 8),
        "teacher_target_delta": round(step.target_delta, 8),
        "teacher_raw_adjustment": round(step.raw_adjustment, 8),
        "teacher_accepted_adjustment": round(step.accepted_adjustment, 8),
        "teacher_digested": step.digested,
        "teacher_price_confirmed": step.price_confirmed,
        "teacher_state_write": step.state_write,
        "teacher_cash_triggered": step.cash_triggered,
        "teacher_cash_active": step.cash_active,
        "teacher_state_after": round(step.state_after.cell, 8),
        "teacher_hard_after": round(step.state_after.hard, 8),
        "teacher_hard_remaining_after": step.state_after.hard_remaining,
        "teacher_cash_remaining_after": step.state_after.cash_remaining,
        "teacher_selected_overlay": round(step.selected_overlay, 8),
        "teacher_overlay_source": step.overlay_source,
        "teacher_unclipped_target": round(step.unclipped_target, 8),
        "teacher_gate_trace": teacher_gate_trace(step),
    }


def _keep_step(step, sample_mode: str) -> bool:
    if sample_mode == "all":
        return True
    if sample_mode == "signal":
        return abs(step.raw_adjustment) > EPS
    return step.active


def build_examples(args: argparse.Namespace) -> list[dict[str, Any]]:
    docs = storage.docs()
    start_filter = parse_date(args.start_date)
    end_filter = parse_date(args.end_date)
    config = DistillGateConfig(
        h=args.gate_h,
        lam=args.gate_lambda,
        gain=args.policy_gain,
        kappa=args.kappa,
        market_gate=args.market_gate,
        short_gate=args.short_gate,
        use_digestion=not args.no_digestion,
        use_state=not args.no_state,
        cap=args.state_cap,
        sector_return_7d_min=args.sector_return_7d_min,
        relative_return_7d_min=args.relative_return_7d_min,
        relative_return_20d_min=args.relative_return_20d_min,
        ma_window=args.ma_window,
    )
    examples: list[dict[str, Any]] = []

    bases = ["B&H", "MR", "TREND", "DEFENSIVE", "CASH"] if args.base.lower() == "all" else [args.base]
    for spec in iter_panel_specs(args):
        if start_filter and spec.year < start_filter.year:
            continue
        if end_filter and spec.year > end_filter.year:
            continue
        rows = docs.find("daily_decisions", {"decision_run_id": spec.run_id}, sort=[("trade_date", 1)])
        if not rows:
            LOG.warning("No daily_decisions rows for %s", spec.run_id)
            continue
        ticker = str(rows[0]["ticker"])
        first_day = str(rows[0]["trade_date"])[:10]
        last_day = str(rows[-1]["trade_date"])[:10]
        ticker_bars, ticker_dates = load_fixed_gate_bars(ticker, last_day)
        bench_bars, bench_dates = load_fixed_gate_bars(args.benchmark, last_day)
        for base in bases:
            base_weights = base_weights_for_rows(ticker, rows, base)
            records: list[dict[str, Any]] = []
            for row in rows:
                day = str(row["trade_date"])[:10]
                record = build_record(
                    row=row,
                    sector=spec.sector,
                    base=base,
                    base_exposure=base_weights.get(day, row.get("base_mr") or 0.0),
                    ticker_bars=ticker_bars,
                    ticker_dates=ticker_dates,
                    bench_bars=bench_bars,
                    bench_dates=bench_dates,
                )
                record["policy_adj"] = row.get("policy_adj")
                for window in {15, 20, 30, args.ma_window}:
                    record[f"above_ma{window}"] = above_ma(ticker_bars, ticker_dates, day, window)
                records.append(record)

            for row, record, step in zip(rows, records, trace_fixed_policy_gate(records, config=config)):
                day_obj = parse_date(step.date)
                if start_filter and day_obj < start_filter:
                    continue
                if end_filter and day_obj > end_filter:
                    continue
                if not _keep_step(step, args.sample_mode):
                    continue
                model_record = attach_teacher_state(record, step, config)
                assistant = teacher_completion(step) if args.format == "sft" else None
                row_obj: dict[str, Any] = {
                    "messages": build_messages(model_record, assistant, system_prompt=DISTILL_SYSTEM_PROMPT),
                    "meta": {
                        "date": step.date,
                        "sector": spec.sector,
                        "ticker": ticker,
                        "base": base,
                        "decision_run_id": spec.run_id,
                        "label_mode": "policy_gate_distill",
                        "sample_mode": args.sample_mode,
                        "gate_config": {
                            "h": config.h,
                            "lambda": config.lam,
                            "policy_gain": config.gain,
                            "kappa": config.effective_kappa,
                            "market_gate": config.market_gate,
                            "short_gate": config.short_gate,
                            "use_digestion": config.use_digestion,
                            "use_state": config.use_state,
                            "cap": config.cap,
                            "sector_return_7d_min": config.sector_return_7d_min,
                            "relative_return_7d_min": config.relative_return_7d_min,
                            "relative_return_20d_min": config.relative_return_20d_min,
                            "ma_window": config.ma_window,
                        },
                        **_step_meta(step),
                    },
                    "record": model_record,
                }
                if args.format == "sft":
                    row_obj["label"] = json.loads(assistant)
                    row_obj["exposure_mapping"] = {
                        "target_exposure": round(step.target_exposure, 8),
                        "target_exposure_delta": round(step.target_delta, 8),
                        "recommended_action": step.decision.action,
                    }
                examples.append(row_obj)

    examples.sort(key=lambda item: (item["meta"]["date"], item["meta"]["sector"], item["meta"]["base"]))
    return examples[: args.limit] if args.limit else examples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["sft", "candidates"], default="sft")
    parser.add_argument("--base", default="MR")
    parser.add_argument("--benchmark", default=BENCH_DEFAULT)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--decision-run-id", action="append", default=[])
    parser.add_argument("--sector", default=None)
    parser.add_argument("--year", default=None)
    parser.add_argument("--sample-mode", choices=["active", "signal", "all"], default="active")
    parser.add_argument("--gate-h", type=int, default=10)
    parser.add_argument("--gate-lambda", type=float, default=0.92)
    parser.add_argument("--policy-gain", type=float, default=1.0)
    parser.add_argument("--kappa", type=float, default=None)
    parser.add_argument("--market-gate", choices=["off", "rev7"], default="rev7")
    parser.add_argument("--short-gate", choices=["off", "cash_H"], default="cash_H")
    parser.add_argument("--state-cap", type=float, default=0.60)
    parser.add_argument("--sector-return-7d-min", type=float, default=0.0)
    parser.add_argument("--relative-return-7d-min", type=float, default=-0.02)
    parser.add_argument("--relative-return-20d-min", type=float, default=0.0)
    parser.add_argument("--ma-window", type=int, default=20)
    parser.add_argument("--no-digestion", action="store_true")
    parser.add_argument("--no-state", action="store_true")
    parser.add_argument("--limit", "--debug-limit", type=int, default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--valid-output", default=None)
    parser.add_argument("--valid-ratio", type=float, default=0.0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(message)s")
    examples = build_examples(args)
    if args.valid_output and 0.0 < args.valid_ratio < 1.0:
        split = max(1, int(len(examples) * (1.0 - args.valid_ratio)))
        train_rows, valid_rows = examples[:split], examples[split:]
        write_jsonl(Path(args.output), train_rows)
        write_jsonl(Path(args.valid_output), valid_rows)
        LOG.info(
            "Wrote %d distill train rows to %s and %d valid rows to %s",
            len(train_rows),
            args.output,
            len(valid_rows),
            args.valid_output,
        )
    else:
        write_jsonl(Path(args.output), examples)
        LOG.info("Wrote %d distillation rows to %s", len(examples), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
