#!/usr/bin/env python
"""Evaluate the latest aggressive FinPolicy teacher and its ablations on five bases.

The script replays every teacher variant chronologically from the same June-2024
warm-up records used by the final Robust-SFT experiment, but scores only 2025.
All economic metrics use the paper's BacktestEngine path: next-open execution,
ETF costs, tradability checks, 100-share lots, and terminal liquidation.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_llm_admission_walkforward import (  # noqa: E402
    load_backtest_panel,
    run_engine,
    summarize,
    write_csv,
)
from tradingagents.baseline.llm_admission import clip01  # noqa: E402
from tradingagents.baseline.policy_gate_distillation import (  # noqa: E402
    DistillGateConfig,
    positive_price_gate_diagnostics,
    raw_policy_adjustment,
    trace_fixed_policy_gate,
)


BASES = ("B&H", "MR", "TREND", "DEFENSIVE", "CASH")
ARMS = (
    "matched_base",
    "llm_policy_only",
    "full_latest_teacher",
    "no_decaying_state",
    "no_price_context",
    "no_cash_h_risk_off",
    "no_information_increment",
    "random_policy_date_placebo",
    "direction_shuffle_placebo",
    "price_only_placebo",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stable_seed(seed: int, *parts: str) -> int:
    value = seed
    for part in parts:
        for char in part:
            value = (value * 131 + ord(char)) % (2**32)
    return value


def record_key(row: dict[str, Any]) -> tuple[str, str, str]:
    record = row.get("record") or {}
    meta = row.get("meta") or {}
    return (
        str(record.get("sector") or meta.get("sector") or ""),
        str(record.get("ticker") or record.get("etf") or meta.get("ticker") or ""),
        str(record.get("base") or meta.get("base") or ""),
    )


def record_date(record: dict[str, Any]) -> str:
    return str(record.get("date") or record.get("trade_date") or "")[:10]


def grouped_records(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[record_key(row)].append(deepcopy(row.get("record") or {}))
    for records in groups.values():
        records.sort(key=record_date)
    return groups


def randomized_records(
    records: list[dict[str, Any]],
    *,
    mode: str,
    seed: int,
    key: tuple[str, str, str],
) -> list[dict[str, Any]]:
    out = deepcopy(records)
    rng = random.Random(stable_seed(seed, mode, *key))
    if mode == "random_policy_date":
        events: list[dict[str, Any]] = []
        for record in out:
            raw = raw_policy_adjustment(record)
            if abs(raw) > 1e-9:
                events.append(
                    {
                        "policy_adj": raw,
                        "policy_direction": record.get("policy_direction"),
                        "policy_already_priced": record.get("policy_already_priced", False),
                    }
                )
            record["policy_adj"] = 0.0
            record["policy_direction"] = "neutral"
            record["policy_already_priced"] = False
        targets = rng.sample(range(len(out)), min(len(events), len(out))) if events else []
        rng.shuffle(events)
        for index, event in zip(targets, events):
            out[index].update(event)
        return out
    if mode == "direction_shuffle":
        signs = [
            1.0 if raw_policy_adjustment(record) > 0.0 else -1.0
            for record in out
            if abs(raw_policy_adjustment(record)) > 1e-9
        ]
        rng.shuffle(signs)
        position = 0
        for record in out:
            raw = raw_policy_adjustment(record)
            if abs(raw) <= 1e-9:
                continue
            sign = signs[position]
            position += 1
            record["policy_adj"] = sign * abs(raw)
            record["policy_direction"] = "long" if sign > 0.0 else "short"
        return out
    raise ValueError(f"Unknown placebo mode: {mode}")


def price_only_weights(
    records: list[dict[str, Any]],
    *,
    config: DistillGateConfig,
    overlay_size: float,
) -> dict[str, float]:
    overlay = 0.0
    remaining = 0
    weights: dict[str, float] = {}
    for record in records:
        if positive_price_gate_diagnostics(record, config)["price_gate_pass"]:
            overlay = overlay_size
            remaining = config.h
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        weights[record_date(record)] = clip01(
            float(record.get("current_base_exposure", record.get("base_mr", 0.0))) + overlay
        )
    return weights


def build_arm_weights(
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    *,
    seed: int,
    price_overlay: float,
) -> tuple[
    dict[tuple[str, str, str, str], dict[str, float]],
    dict[str, DistillGateConfig],
]:
    full = DistillGateConfig(h=10, lam=0.92, kappa=0.75, cap=1.0)
    configs = {
        "llm_policy_only": replace(
            full,
            h=0,
            market_gate="off",
            short_gate="off",
            use_digestion=False,
            use_state=False,
        ),
        "full_latest_teacher": full,
        "no_decaying_state": replace(full, use_state=False),
        "no_price_context": replace(full, market_gate="off"),
        "no_cash_h_risk_off": replace(full, short_gate="off"),
        "no_information_increment": replace(full, use_digestion=False),
        "random_policy_date_placebo": full,
        "direction_shuffle_placebo": full,
        "price_only_placebo": full,
    }
    weights: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for key, records in groups.items():
        sector, ticker, base = key
        for arm, config in configs.items():
            if arm == "price_only_placebo":
                by_date = price_only_weights(records, config=config, overlay_size=price_overlay)
            else:
                arm_records = records
                if arm == "random_policy_date_placebo":
                    arm_records = randomized_records(
                        records, mode="random_policy_date", seed=seed, key=key
                    )
                elif arm == "direction_shuffle_placebo":
                    arm_records = randomized_records(
                        records, mode="direction_shuffle", seed=seed, key=key
                    )
                steps = trace_fixed_policy_gate(arm_records, config=config)
                by_date = {
                    record_date(record): step.target_exposure
                    for record, step in zip(arm_records, steps)
                }
            weights[(arm, sector, ticker, base)] = by_date
    return weights, configs


def panel_arm_weights(
    item: dict[str, Any],
    *,
    base: str,
    arm: str,
    arm_weights: dict[tuple[str, str, str, str], dict[str, float]],
) -> dict[str, float]:
    if arm == "matched_base":
        return dict(item["base_weights"])
    key = (arm, str(item["sector"]), str(item["ticker"]), base)
    learned = arm_weights.get(key)
    if learned is None:
        raise KeyError(f"Missing chronological teacher group: {key}")
    weights = dict(item["base_weights"])
    for day in weights:
        if day in learned:
            weights[day] = learned[day]
    return weights


def current_teacher_reference(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    rows = __import__("csv").DictReader(path.open("r", encoding="utf-8-sig", newline=""))
    return {
        str(row["base"]): float(row["total_return"])
        for row in rows
        if row.get("arm") == "aggressive_fixed_clean_rollout" and row.get("base") in BASES
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    llm_root = ROOT / "outputs" / "llm_admission"
    parser.add_argument(
        "--input",
        type=Path,
        default=llm_root / "fixed_gain150_cap100_train2023_2024h1/oos_with_june_warmup.jsonl",
    )
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--bases", default=",".join(BASES))
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--price-overlay", type=float, default=0.20)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=llm_root / "paper_additional_2025/latest_teacher_ablation_five_bases",
    )
    parser.add_argument(
        "--reference-summary",
        type=Path,
        default=llm_root / "robustness_economic/clean/backtest_fixed/2025/backtest_summary.csv",
    )
    args = parser.parse_args(argv)
    bases = [base.strip() for base in args.bases.split(",") if base.strip()]
    invalid = set(bases) - set(BASES)
    if invalid:
        raise ValueError(f"Unsupported bases: {sorted(invalid)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = read_jsonl(args.input)
    groups = grouped_records(source_rows)
    arm_weights, configs = build_arm_weights(
        groups, seed=args.seed, price_overlay=args.price_overlay
    )

    detail: list[dict[str, Any]] = []
    by_base: list[dict[str, Any]] = []
    for base in bases:
        rows_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
        for item in load_backtest_panel(base, args.start_date, args.end_date, args.benchmark):
            for arm in ARMS:
                weights = panel_arm_weights(
                    item, base=base, arm=arm, arm_weights=arm_weights
                )
                metrics = run_engine(item, weights, args.slippage_bps)
                row = {
                    "base": base,
                    "arm": arm,
                    "year": item["year"],
                    "sector": item["sector"],
                    "ticker": item["ticker"],
                    "run_id": item["run_id"],
                    **metrics,
                }
                detail.append(row)
                rows_by_arm[arm].append(row)
        base_return = mean(
            float(row["total_return"]) for row in rows_by_arm["matched_base"]
        )
        for arm in ARMS:
            row = summarize(rows_by_arm[arm], base, arm)
            row["edge_vs_matched_base"] = float(row["total_return"]) - base_return
            by_base.append(row)

    macro: list[dict[str, Any]] = []
    for arm in ARMS:
        rows = [row for row in by_base if row["arm"] == arm]
        macro.append(
            {
                "arm": arm,
                "base_count": len(rows),
                **{
                    key: mean(float(row[key]) for row in rows)
                    for key in (
                        "total_return",
                        "sharpe",
                        "max_drawdown",
                        "turnover",
                        "avg_exposure",
                        "edge_vs_matched_base",
                    )
                },
            }
        )

    table_rows: list[dict[str, Any]] = []
    for arm in ARMS:
        rows = {row["base"]: row for row in by_base if row["arm"] == arm}
        table_rows.append(
            {
                "arm": arm,
                **{base: rows[base]["total_return"] for base in bases},
                "five_base_mean": mean(float(rows[base]["total_return"]) for base in bases),
            }
        )

    reference = current_teacher_reference(args.reference_summary)
    reproduced = {
        row["base"]: row["total_return"]
        for row in by_base
        if row["arm"] == "full_latest_teacher"
    }
    max_reference_gap = max(
        (abs(float(reproduced[base]) - reference[base]) for base in reference if base in reproduced),
        default=0.0,
    )
    if reference and max_reference_gap > 1e-8:
        raise RuntimeError(
            f"Latest-teacher replay does not match frozen reference; max return gap={max_reference_gap}"
        )

    write_csv(args.output_dir / "ablation_detail.csv", detail)
    write_csv(args.output_dir / "ablation_by_base.csv", by_base)
    write_csv(args.output_dir / "ablation_five_base_mean.csv", macro)
    write_csv(args.output_dir / "paper_return_table.csv", table_rows)
    metadata = {
        "input": str(args.input),
        "evaluation_period": [args.start_date, args.end_date],
        "source_warmup_period": [
            min(record_date(record) for records in groups.values() for record in records),
            "2024-06-28",
        ],
        "bases": bases,
        "teacher": asdict(configs["full_latest_teacher"]),
        "arm_configs": {name: asdict(config) for name, config in configs.items()},
        "execution": "BacktestEngine next-open + ETF_COSTS + tradability checks + terminal liquidation",
        "seed": args.seed,
        "price_only_overlay": args.price_overlay,
        "reference_summary": str(args.reference_summary),
        "max_full_teacher_reference_return_gap": max_reference_gap,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote {len(detail)} backtests to {args.output_dir}")
    print(f"Latest-teacher reference max return gap: {max_reference_gap:.12g}")
    for row in table_rows:
        values = " ".join(f"{base}={float(row[base]):.2f}" for base in bases)
        print(f"{row['arm']:<31} {values} mean={float(row['five_base_mean']):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
