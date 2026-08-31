#!/usr/bin/env python
"""Build SFT rows from execution-selected walk-forward PolicyGate teachers."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

from build_llm_admission_distill_sft import (  # noqa: E402
    _keep_step,
    _step_meta,
    load_fixed_gate_bars,
)
from build_llm_admission_sft import (  # noqa: E402
    BENCH_DEFAULT,
    above_ma,
    base_weights_for_rows,
    build_record,
    iter_panel_specs,
    parse_date,
    write_jsonl,
)
from tradingagents import storage  # noqa: E402
from tradingagents.baseline.llm_admission import DISTILL_SYSTEM_PROMPT, build_messages  # noqa: E402
from tradingagents.baseline.policy_gate_distillation import (  # noqa: E402
    DistillGateConfig,
    attach_teacher_state,
    teacher_completion,
    trace_fixed_policy_gate,
)


LOG = logging.getLogger("build_llm_admission_rolling_sft")


@dataclass(frozen=True)
class RollingSelection:
    base: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    score: float | None
    config_name: str
    config: DistillGateConfig

    def contains(self, day: str) -> bool:
        return self.test_start <= day <= self.test_end


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _window(value: str) -> tuple[str, str]:
    start, end = value.split("..", 1)
    return start, end


def load_selections(
    path: Path,
    method: str,
    *,
    policy_gain: float = 1.0,
    state_cap: float | None = None,
) -> dict[str, list[RollingSelection]]:
    by_base: dict[str, list[RollingSelection]] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("selection_method") != method:
                continue
            train_start, train_end = _window(str(row["train"]))
            test_start, test_end = _window(str(row["test"]))
            score_text = str(row.get("score") or "").strip()
            selection = RollingSelection(
                base=str(row["base"]),
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                score=float(score_text) if score_text else None,
                config_name=str(row["config"]),
                config=DistillGateConfig(
                    h=int(row["h"]),
                    lam=float(row["lambda"]),
                    gain=policy_gain,
                    market_gate=str(row["market_gate"]),
                    short_gate=str(row["short_gate"]),
                    use_digestion=_bool(row.get("use_cold")),
                    use_state=_bool(row.get("use_cell")),
                    cap=state_cap if state_cap is not None else float(row.get("cap") or 0.60),
                ),
            )
            by_base.setdefault(selection.base, []).append(selection)
    for base, values in by_base.items():
        values.sort(key=lambda item: item.test_start)
        for previous, current in zip(values, values[1:]):
            if current.test_start <= previous.test_end:
                raise ValueError(f"Overlapping rolling test windows for {base}")
    if not by_base:
        raise ValueError(f"No {method!r} selections found in {path}")
    return by_base


def selection_for_day(selections: list[RollingSelection], day: str) -> RollingSelection | None:
    return next((selection for selection in selections if selection.contains(day)), None)


def rolling_context(selection: RollingSelection) -> dict[str, Any]:
    return {
        "rolling_selection_method": "execution_train",
        "rolling_train_start": selection.train_start,
        "rolling_train_end": selection.train_end,
        "rolling_test_start": selection.test_start,
        "rolling_test_end": selection.test_end,
        "rolling_train_edge": selection.score,
        "rolling_selected_config": selection.config_name,
    }


def build_examples(args: argparse.Namespace) -> list[dict[str, Any]]:
    selected_by_base = load_selections(
        Path(args.selections),
        args.selection_method,
        policy_gain=args.policy_gain,
        state_cap=args.state_cap,
    )
    requested_bases = list(selected_by_base) if args.base.lower() == "all" else [args.base]
    missing = [base for base in requested_bases if base not in selected_by_base]
    if missing:
        raise ValueError(f"No rolling selections for bases: {', '.join(missing)}")

    docs = storage.docs()
    start_filter = parse_date(args.start_date)
    end_filter = parse_date(args.end_date)
    examples: list[dict[str, Any]] = []
    for spec in iter_panel_specs(args):
        if start_filter and spec.year < start_filter.year:
            continue
        if end_filter and spec.year > end_filter.year:
            continue
        rows = docs.find("daily_decisions", {"decision_run_id": spec.run_id}, sort=[("trade_date", 1)])
        if not rows:
            continue
        ticker = str(rows[0]["ticker"])
        last_day = str(rows[-1]["trade_date"])[:10]
        ticker_bars, ticker_dates = load_fixed_gate_bars(ticker, last_day)
        bench_bars, bench_dates = load_fixed_gate_bars(args.benchmark, last_day)

        for base in requested_bases:
            selections = selected_by_base[base]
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
                record["above_ma20"] = above_ma(ticker_bars, ticker_dates, day, 20)
                records.append(record)

            configs = {selection.config_name: selection.config for selection in selections}
            traces = {
                name: trace_fixed_policy_gate(records, config=config)
                for name, config in configs.items()
            }
            for row, record, index in zip(rows, records, range(len(records))):
                day = str(row["trade_date"])[:10]
                selection = selection_for_day(selections, day)
                if selection is None:
                    continue
                day_obj = parse_date(day)
                if start_filter and day_obj < start_filter:
                    continue
                if end_filter and day_obj > end_filter:
                    continue
                step = traces[selection.config_name][index]
                if not _keep_step(step, args.sample_mode):
                    continue
                model_record = {
                    **attach_teacher_state(record, step, selection.config),
                    **rolling_context(selection),
                }
                assistant = teacher_completion(step) if args.format == "sft" else None
                result: dict[str, Any] = {
                    "messages": build_messages(model_record, assistant, system_prompt=DISTILL_SYSTEM_PROMPT),
                    "meta": {
                        "date": day,
                        "sector": spec.sector,
                        "ticker": ticker,
                        "base": base,
                        "decision_run_id": spec.run_id,
                        "label_mode": "policy_gate_execution_walkforward_distill",
                        "sample_mode": args.sample_mode,
                        "rolling_selection": rolling_context(selection),
                        "gate_config": {
                            "h": selection.config.h,
                            "lambda": selection.config.lam,
                            "policy_gain": selection.config.gain,
                            "market_gate": selection.config.market_gate,
                            "short_gate": selection.config.short_gate,
                            "use_digestion": selection.config.use_digestion,
                            "use_state": selection.config.use_state,
                            "cap": selection.config.cap,
                        },
                        **_step_meta(step),
                    },
                    "record": model_record,
                }
                if args.format == "sft":
                    result["label"] = json.loads(assistant)
                    result["exposure_mapping"] = {
                        "target_exposure": round(step.target_exposure, 8),
                        "target_exposure_delta": round(step.target_delta, 8),
                        "recommended_action": step.decision.action,
                    }
                examples.append(result)

    examples.sort(key=lambda item: (item["meta"]["date"], item["meta"]["sector"], item["meta"]["base"]))
    return examples[: args.limit] if args.limit else examples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selections", required=True)
    parser.add_argument("--selection-method", default="execution_train")
    parser.add_argument("--format", choices=["sft", "candidates"], default="sft")
    parser.add_argument("--base", default="all")
    parser.add_argument("--benchmark", default=BENCH_DEFAULT)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--decision-run-id", action="append", default=[])
    parser.add_argument("--sector", default=None)
    parser.add_argument("--year", default=None)
    parser.add_argument("--sample-mode", choices=["active", "signal", "all"], default="active")
    parser.add_argument("--policy-gain", type=float, default=1.0)
    parser.add_argument("--state-cap", type=float, default=None)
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
        write_jsonl(Path(args.output), examples[:split])
        write_jsonl(Path(args.valid_output), examples[split:])
        LOG.info("Wrote %d train and %d valid rolling distillation rows", split, len(examples) - split)
    else:
        write_jsonl(Path(args.output), examples)
        LOG.info("Wrote %d rolling distillation rows to %s", len(examples), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
