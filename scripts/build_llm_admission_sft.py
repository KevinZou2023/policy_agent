#!/usr/bin/env python
"""Build SFT or inference-candidate JSONL for the LLM admission judge."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents import storage  # noqa: E402
from tradingagents.backtest.data_feed import DataFeed  # noqa: E402
from tradingagents.baseline.llm_admission import (  # noqa: E402
    AdmissionDecision,
    build_messages,
    clip01,
    decision_to_exposure,
    is_admission_candidate,
    normalize_direction,
    template_label_decision,
)
from tradingagents.baseline.schemas import StrategyChoice  # noqa: E402
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies  # noqa: E402


LOG = logging.getLogger("build_llm_admission_sft")
BENCH_DEFAULT = "510300.SH"
BASE_CHOICES = {
    "B&H": "B&H",
    "BUY_AND_HOLD": "B&H",
    "MR": StrategyChoice.MEAN_REVERT,
    "MEAN_REVERT": StrategyChoice.MEAN_REVERT,
    "TREND": StrategyChoice.TREND,
    "DEFENSIVE": StrategyChoice.DEFENSIVE,
    "CASH": StrategyChoice.CASH,
}


@dataclass(frozen=True)
class PanelSpec:
    year: int
    sector: str
    run_id: str


def parse_date(value: str | None) -> date | None:
    return date.fromisoformat(value[:10]) if value else None


def fmt_date(value: date) -> str:
    return value.isoformat()


def iter_panel_specs(args: argparse.Namespace) -> list[PanelSpec]:
    if args.decision_run_id:
        return [
            PanelSpec(
                year=int(args.year or str(parse_date(args.start_date).year if args.start_date else 0)),
                sector=args.sector or rid,
                run_id=rid,
            )
            for rid in args.decision_run_id
        ]
    try:
        from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("No --decision-run-id supplied and strict PIT panel could not be imported") from exc
    return [PanelSpec(int(year), str(label), str(run_id)) for year, label, run_id in PIT_PANEL]


def pct_return(bars: dict[str, dict], dates: list[str], day: str, lookback: int) -> float | None:
    idx = bisect_right(dates, day) - 1
    if idx < lookback:
        return None
    a = bars.get(dates[idx - lookback], {}).get("close")
    b = bars.get(dates[idx], {}).get("close")
    if not a or not b:
        return None
    return round(float(b) / float(a) - 1.0, 8)


def above_ma(bars: dict[str, dict], dates: list[str], day: str, window: int) -> bool:
    idx = bisect_right(dates, day) - 1
    if idx < window - 1:
        return False
    vals = [bars[d].get("close") for d in dates[idx - window + 1 : idx + 1] if bars.get(d, {}).get("close")]
    return bool(len(vals) >= window and vals[-1] >= sum(vals) / len(vals))


def execution_return(
    bars: dict[str, dict],
    dates: list[str],
    day: str,
    horizon: int,
) -> tuple[float | None, str | None, str | None]:
    entry_idx = bisect_right(dates, day)
    exit_idx = entry_idx + max(1, horizon) - 1
    if entry_idx >= len(dates) or exit_idx >= len(dates):
        return None, None, None
    entry_day = dates[entry_idx]
    exit_day = dates[exit_idx]
    entry = bars[entry_day].get("open") or bars[entry_day].get("close")
    exit_px = bars[exit_day].get("close")
    if not entry or not exit_px:
        return None, entry_day, exit_day
    return round(float(exit_px) / float(entry) - 1.0, 8), entry_day, exit_day


def load_bars(ts_code: str, start: str, end: str, extra_days: int = 80) -> tuple[dict[str, dict], list[str]]:
    end_extra = fmt_date(parse_date(end) + timedelta(days=extra_days))
    feed = DataFeed([ts_code], start, end_extra)
    feed.preload()
    bars = feed._bars.get(ts_code, {})
    return bars, sorted(bars)


def base_weights_for_rows(ticker: str, rows: list[dict[str, Any]], base_name: str) -> dict[str, float]:
    base_key = base_name.upper()
    dates = [str(row["trade_date"])[:10] for row in rows]
    choice = BASE_CHOICES.get(base_key)
    if choice is None:
        raise ValueError(f"unknown base={base_name!r}; expected one of {sorted(BASE_CHOICES)}")
    if choice == "B&H":
        return {d: 1.0 for d in dates}
    if choice == StrategyChoice.CASH:
        return {d: 0.0 for d in dates}
    if choice == StrategyChoice.MEAN_REVERT:
        return {d: clip01(row.get("base_mr")) for d, row in zip(dates, rows)}

    closes = load_closes(ticker, dates[-1], calendar_lookback_days=760)
    out: dict[str, float] = {}
    for d in dates:
        sub = [(dt, close) for dt, close in closes if dt <= d]
        features = compute_regime_features(sub)
        candidate = run_all_strategies(sub, features).get(choice)
        out[d] = clip01(candidate.target_position) if candidate is not None else 0.0
    return out


def build_record(
    *,
    row: dict[str, Any],
    sector: str,
    base: str,
    base_exposure: float,
    ticker_bars: dict[str, dict],
    ticker_dates: list[str],
    bench_bars: dict[str, dict],
    bench_dates: list[str],
) -> dict[str, Any]:
    day = str(row["trade_date"])[:10]
    r7 = pct_return(ticker_bars, ticker_dates, day, 7)
    r20 = pct_return(ticker_bars, ticker_dates, day, 20)
    b7 = pct_return(bench_bars, bench_dates, day, 7)
    b20 = pct_return(bench_bars, bench_dates, day, 20)
    return {
        "date": day,
        "sector": sector,
        "etf": row.get("ticker"),
        "ticker": row.get("ticker"),
        "base": base,
        "current_base_exposure": round(float(base_exposure), 6),
        "current_position_state": row.get("chosen_strategy") or base,
        "policy_summary": row.get("policy_rationale") or "",
        "policy_tradable": row.get("policy_tradable"),
        "policy_direction": row.get("policy_direction"),
        "policy_conviction": row.get("policy_conviction"),
        "policy_expected_horizon": row.get("policy_expected_horizon"),
        "policy_already_priced": bool(row.get("policy_already_priced", False)),
        "policy_material_update": row.get("policy_material_update"),
        "policy_update_type": row.get("policy_update_type"),
        "policy_materiality_score": row.get("policy_materiality_score"),
        "policy_model_materiality_score": row.get("policy_model_materiality_score"),
        "policy_raw_adj": row.get("policy_raw_adj"),
        "policy_consumption_gate_enabled": bool(
            row.get("policy_consumption_gate_enabled", False)
        ),
        "policy_consumption_gate_passed": bool(
            row.get("policy_consumption_gate_passed", False)
        ),
        "policy_previous_decision_date": row.get("policy_previous_decision_date"),
        "policy_new_event_ids": list(row.get("policy_new_event_ids") or []),
        "policy_new_source_doc_ids": list(
            row.get("policy_new_source_doc_ids") or []
        ),
        "policy_rationale": row.get("policy_rationale") or "",
        "policy_industry": row.get("policy_industry"),
        "policy_state": row.get("policy_state"),
        "sector_return_7d": r7,
        "sector_return_20d": r20,
        "relative_return_7d": None if r7 is None or b7 is None else round(r7 - b7, 8),
        "relative_return_20d": None if r20 is None or b20 is None else round(r20 - b20, 8),
        "above_ma20": bool(row.get("regime_above_ma20", above_ma(ticker_bars, ticker_dates, day, 20))),
        "volatility_20d": row.get("regime_vol_20") or row.get("volatility_20d"),
        "vol_regime": row.get("regime_vol_regime"),
        "drawdown": row.get("regime_drawdown"),
    }


def candidate_target(record: dict[str, Any], *, alpha: float) -> float:
    direction = normalize_direction(record.get("policy_direction"))
    base = clip01(record.get("current_base_exposure"))
    tradable = clip01(record.get("policy_tradable"))
    conviction = clip01(record.get("policy_conviction"))
    if direction == "long":
        return clip01(base + alpha * tradable * conviction)
    if direction == "short":
        return 0.0
    return base


def build_examples(args: argparse.Namespace) -> list[dict[str, Any]]:
    docs = storage.docs()
    panel_specs = iter_panel_specs(args)
    start_filter = parse_date(args.start_date)
    end_filter = parse_date(args.end_date)
    label_cutoff = parse_date(args.label_cutoff_date)
    examples: list[dict[str, Any]] = []
    bases = ["B&H", "MR", "TREND", "DEFENSIVE", "CASH"] if args.base.lower() == "all" else [args.base]

    for spec in panel_specs:
        rows = docs.find("daily_decisions", {"decision_run_id": spec.run_id}, sort=[("trade_date", 1)])
        if not rows:
            LOG.warning("No daily_decisions rows for %s", spec.run_id)
            continue
        ticker = str(rows[0]["ticker"])
        first_day = str(rows[0]["trade_date"])[:10]
        last_day = str(rows[-1]["trade_date"])[:10]
        ticker_bars, ticker_dates = load_bars(ticker, first_day, last_day)
        bench_bars, bench_dates = load_bars(args.benchmark, first_day, last_day)
        for base in bases:
            base_weights = base_weights_for_rows(ticker, rows, base)
            for row in rows:
                day = str(row["trade_date"])[:10]
                day_obj = parse_date(day)
                if start_filter and day_obj < start_filter:
                    continue
                if end_filter and day_obj > end_filter:
                    continue
                direction = normalize_direction(row.get("policy_direction"))
                tradable = clip01(row.get("policy_tradable"))
                if not is_admission_candidate(
                    direction,
                    tradable,
                    include_neutral_days=args.include_neutral_days,
                    min_tradability=args.min_tradability,
                ):
                    continue
                record = build_record(
                    row=row,
                    sector=spec.sector,
                    base=base,
                    base_exposure=base_weights.get(day, clip01(row.get("base_mr"))),
                    ticker_bars=ticker_bars,
                    ticker_dates=ticker_dates,
                    bench_bars=bench_bars,
                    bench_dates=bench_dates,
                )
                assistant: AdmissionDecision | None = None
                label_meta: dict[str, Any] = {}
                if args.format == "sft":
                    future_ret, entry_day, exit_day = execution_return(ticker_bars, ticker_dates, day, args.horizon)
                    label_available = future_ret is not None
                    if label_cutoff and exit_day and parse_date(exit_day) >= label_cutoff:
                        label_available = False
                    base_exp = clip01(record.get("current_base_exposure"))
                    cand_exp = candidate_target(record, alpha=args.alpha)
                    future_edge = None if future_ret is None else round((cand_exp - base_exp) * future_ret, 8)
                    risk_off_edge = None if future_ret is None else round((0.0 - base_exp) * future_ret, 8)
                    if not label_available:
                        continue
                    assistant = template_label_decision(
                        record,
                        future_edge=float(future_edge or 0.0),
                        risk_off_edge=risk_off_edge,
                        edge_threshold=args.edge_threshold,
                    )
                    label_meta = {
                        "horizon": args.horizon,
                        "entry_day": entry_day,
                        "exit_day": exit_day,
                        "future_return": future_ret,
                        "future_edge": future_edge,
                        "risk_off_edge": risk_off_edge,
                        "label_available": label_available,
                    }
                row_obj = {
                    "messages": build_messages(record, assistant.to_json() if assistant else None),
                    "meta": {
                        "date": day,
                        "sector": spec.sector,
                        "ticker": ticker,
                        "base": base,
                        "decision_run_id": spec.run_id,
                        **label_meta,
                    },
                    "record": record,
                }
                if assistant is not None:
                    row_obj["label"] = json.loads(assistant.to_json())
                    row_obj["exposure_mapping"] = decision_to_exposure(record, assistant, alpha=args.alpha)
                examples.append(row_obj)
                if args.limit and len(examples) >= args.limit:
                    return examples
    return examples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def balance_training_rejects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Downsample reject labels evenly in time while preserving admit/risk-off rows."""
    admits = [row for row in rows if row.get("label", {}).get("admission") == "admit"]
    rejects = [row for row in rows if row.get("label", {}).get("admission") == "reject"]
    if not admits or len(rejects) <= len(admits):
        return rows
    if len(admits) == 1:
        selected = {id(rejects[len(rejects) // 2])}
    else:
        step = (len(rejects) - 1) / (len(admits) - 1)
        selected = {id(rejects[round(idx * step)]) for idx in range(len(admits))}
    return [
        row
        for row in rows
        if row.get("label", {}).get("admission") != "reject" or id(row) in selected
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["sft", "candidates"], default="sft")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--edge-threshold", type=float, default=0.0)
    parser.add_argument("--base", default="MR")
    parser.add_argument("--benchmark", default=BENCH_DEFAULT)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--label-cutoff-date", default=None)
    parser.add_argument("--decision-run-id", action="append", default=[])
    parser.add_argument("--sector", default=None)
    parser.add_argument("--year", default=None)
    parser.add_argument("--include-neutral-days", action="store_true")
    parser.add_argument("--min-tradability", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--limit", "--debug-limit", type=int, default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--valid-output", default=None)
    parser.add_argument("--valid-ratio", type=float, default=0.0)
    parser.add_argument(
        "--balance-train-rejects",
        action="store_true",
        help="For SFT only, downsample reject labels to the admit count after the temporal validation split.",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(message)s")
    examples = build_examples(args)
    examples.sort(key=lambda r: (r["meta"]["date"], r["meta"]["sector"], r["meta"]["base"]))
    if args.valid_output and 0.0 < args.valid_ratio < 1.0:
        split = max(1, int(len(examples) * (1.0 - args.valid_ratio)))
        train_rows, valid_rows = examples[:split], examples[split:]
        if args.balance_train_rejects:
            train_rows = balance_training_rejects(train_rows)
        write_jsonl(Path(args.output), train_rows)
        write_jsonl(Path(args.valid_output), valid_rows)
        LOG.info("Wrote %d train rows to %s and %d valid rows to %s", len(train_rows), args.output, len(valid_rows), args.valid_output)
    else:
        if args.balance_train_rejects:
            examples = balance_training_rejects(examples)
        write_jsonl(Path(args.output), examples)
        LOG.info("Wrote %d rows to %s", len(examples), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
