#!/usr/bin/env python
"""Run the matched FinPolicy price-context student audit on 2023H2.

This audit intentionally rebuilds the backtest panel from the frozen SFT
candidate snapshots.  It therefore remains reproducible when the original
``daily_decisions`` Mongo collection is unavailable.  Price execution still
uses the project's BacktestEngine, ETF_COSTS, next-open fills, limit protection,
and terminal liquidation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_llm_admission_walkforward import run_engine, summarize, write_csv  # noqa: E402
from tradingagents.baseline.llm_admission import clip01  # noqa: E402


DEFAULT_ROOT = ROOT / "outputs/llm_admission/student_prior_ablation/price_context_2023h2"
BASES = ("B&H", "MR", "TREND", "DEFENSIVE")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def identity(row: dict[str, Any]) -> tuple[str, str, str, str]:
    meta = row.get("meta") or {}
    record = row.get("record") or {}
    return (
        str(row.get("date") or meta.get("date") or record.get("date") or "")[:10],
        str(row.get("sector") or meta.get("sector") or record.get("sector") or ""),
        str(row.get("ticker") or meta.get("ticker") or record.get("ticker") or ""),
        str(row.get("base") or meta.get("base") or record.get("base") or ""),
    )


def candidate_base_weight(row: dict[str, Any]) -> float:
    record = row.get("record") or {}
    return clip01(record.get("current_base_exposure"))


def candidate_teacher_weight(row: dict[str, Any]) -> float:
    meta = row.get("meta") or {}
    return clip01(meta.get("teacher_target_exposure"))


def prediction_weights(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str], float]:
    out: dict[tuple[str, str, str, str], float] = {}
    for row in rows:
        key = identity(row)
        if key in out:
            raise ValueError(f"duplicate prediction identity: {key}")
        value = clip01(row.get("target_exposure"))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"out-of-range target exposure for {key}: {value}")
        out[key] = value
    return out


def macro_average(summary: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    selected = [row for row in summary if row["arm"] == arm and row["base"] in BASES]
    if len(selected) != len(BASES):
        raise ValueError(f"expected {len(BASES)} base rows for {arm}, got {len(selected)}")

    def avg(field: str) -> float:
        return mean(float(row[field]) for row in selected)

    return {
        "arm": arm,
        "base_count": len(selected),
        "sector_count_per_base": 5,
        "total_return": avg("total_return"),
        "annual_return": avg("annual_return"),
        "sharpe": avg("sharpe"),
        "max_drawdown": avg("max_drawdown"),
        "calmar": avg("calmar"),
        "trades": avg("trades"),
        "win_rate": avg("win_rate"),
        "avg_exposure": avg("avg_exposure"),
        "total_fees": avg("total_fees"),
        "turnover": avg("turnover"),
        "edge_vs_base": avg("edge_vs_base"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "backtest_comparison")
    parser.add_argument("--start-date", default="2023-07-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    args = parser.parse_args()

    full_candidates = read_jsonl(args.input_dir / "full_candidates_with_june_warmup.jsonl")
    no_price_candidates = read_jsonl(
        args.input_dir / "no_price_context_candidates_with_june_warmup.jsonl"
    )
    full_predictions = read_csv(args.input_dir / "full_predictions_rollout.csv")
    no_price_predictions = read_csv(
        args.input_dir / "no_price_context_predictions_rollout.csv"
    )

    full_candidate_map = {identity(row): row for row in full_candidates}
    no_price_candidate_map = {identity(row): row for row in no_price_candidates}
    if list(full_candidate_map) != list(no_price_candidate_map):
        raise ValueError("candidate identities are not matched")
    for key in full_candidate_map:
        if candidate_base_weight(full_candidate_map[key]) != candidate_base_weight(
            no_price_candidate_map[key]
        ):
            raise ValueError(f"base-weight mismatch for {key}")

    predicted = {
        "finpolicy_full_robust_rollout": prediction_weights(full_predictions),
        "finpolicy_no_price_context_robust_rollout": prediction_weights(
            no_price_predictions
        ),
    }
    for name, weights in predicted.items():
        missing = set(full_candidate_map) - set(weights)
        extra = set(weights) - set(full_candidate_map)
        if missing or extra:
            raise ValueError(
                f"prediction identity mismatch for {name}: missing={len(missing)} extra={len(extra)}"
            )

    teacher_weights = {
        "teacher_full": {
            key: candidate_teacher_weight(row) for key, row in full_candidate_map.items()
        },
        "teacher_no_price_context": {
            key: candidate_teacher_weight(row)
            for key, row in no_price_candidate_map.items()
        },
    }

    grouped_keys: dict[tuple[str, str, str], list[tuple[str, str, str, str]]] = defaultdict(list)
    for key in full_candidate_map:
        day, sector, ticker, base = key
        if base in BASES and args.start_date <= day <= args.end_date:
            grouped_keys[(base, sector, ticker)].append(key)

    detail: list[dict[str, Any]] = []
    by_base_arm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (base, sector, ticker), keys in sorted(grouped_keys.items()):
        keys.sort()
        base_weights = {
            key[0]: candidate_base_weight(full_candidate_map[key]) for key in keys
        }
        arm_weights = {
            "base_only": base_weights,
            **{
                arm: {key[0]: weights[key] for key in keys}
                for arm, weights in predicted.items()
            },
            **{
                arm: {key[0]: weights[key] for key in keys}
                for arm, weights in teacher_weights.items()
            },
        }
        item = {
            "ticker": ticker,
            "sector": sector,
            "start": args.start_date,
            "end": args.end_date,
        }
        for arm, weights in arm_weights.items():
            metrics = run_engine(item, weights, args.slippage_bps)
            row = {
                "execution": "BacktestEngine_next_open_ETF_COSTS",
                "window": f"{args.start_date}..{args.end_date}",
                "in_sample": True,
                "base": base,
                "arm": arm,
                "sector": sector,
                "ticker": ticker,
                **metrics,
            }
            detail.append(row)
            by_base_arm[(base, arm)].append(row)

    summary = [
        summarize(rows, base, arm)
        for (base, arm), rows in sorted(by_base_arm.items())
    ]
    summary_lookup = {(row["base"], row["arm"]): row for row in summary}
    for row in summary:
        base_row = summary_lookup[(row["base"], "base_only")]
        row["edge_vs_base"] = float(row["total_return"]) - float(
            base_row["total_return"]
        )

    macro = [
        macro_average(summary, arm)
        for arm in (
            "base_only",
            "teacher_full",
            "teacher_no_price_context",
            "finpolicy_full_robust_rollout",
            "finpolicy_no_price_context_robust_rollout",
        )
    ]
    macro_by_arm = {row["arm"]: row for row in macro}

    def comparison(name: str, full_arm: str, no_price_arm: str) -> dict[str, Any]:
        full = macro_by_arm[full_arm]
        no_price = macro_by_arm[no_price_arm]
        return {
            "contrast": name,
            **{
                f"delta_{field}": float(no_price[field]) - float(full[field])
                for field in (
                    "total_return",
                    "annual_return",
                    "sharpe",
                    "max_drawdown",
                    "calmar",
                    "trades",
                    "win_rate",
                    "avg_exposure",
                    "total_fees",
                    "turnover",
                    "edge_vs_base",
                )
            },
        }

    comparisons = [
        comparison(
            "student_no_price_context_minus_full",
            "finpolicy_full_robust_rollout",
            "finpolicy_no_price_context_robust_rollout",
        ),
        comparison(
            "teacher_no_price_context_minus_full",
            "teacher_full",
            "teacher_no_price_context",
        ),
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "backtest_detail.csv", detail)
    write_csv(args.output_dir / "backtest_summary_by_base.csv", summary)
    write_csv(args.output_dir / "backtest_macro_average.csv", macro)
    write_csv(args.output_dir / "price_context_difference.csv", comparisons)
    metadata = {
        "window": f"{args.start_date}..{args.end_date}",
        "designation": "in-sample regime/mechanism audit",
        "bases": list(BASES),
        "sectors": sorted({row["sector"] for row in detail}),
        "execution": "BacktestEngine next-open; ETF_COSTS; limit protection; terminal liquidation",
        "warmup": "2023-06-01..2023-06-30 autonomous rollout only",
        "full_prediction_rows": len(full_predictions),
        "no_price_prediction_rows": len(no_price_predictions),
        "full_parse_failures": sum(
            str(row.get("parse_ok", "")).lower() not in {"true", "1"}
            for row in full_predictions
        ),
        "no_price_parse_failures": sum(
            str(row.get("parse_ok", "")).lower() not in {"true", "1"}
            for row in no_price_predictions
        ),
        "comparisons": comparisons,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"macro": macro, "comparisons": comparisons}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
