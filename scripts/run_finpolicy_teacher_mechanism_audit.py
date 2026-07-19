#!/usr/bin/env python
"""Audit frozen FinPolicy teacher price-gate forms and four-prior interactions."""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_policy_gate_oat_sensitivity import (  # noqa: E402
    BASES,
    DistillGateConfig,
    load_backtest_panel,
    run_engine,
    trace_fixed_policy_gate,
    write_csv,
)
from scripts.run_finpolicy_latest_teacher_ablation import (  # noqa: E402
    grouped_records,
    read_jsonl,
    record_date,
)

LOG = logging.getLogger("run_finpolicy_teacher_mechanism_audit")


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return mean(values) if values else None


def _price_view(records: list[dict[str, Any]], variant: str, config: DistillGateConfig) -> list[dict[str, Any]]:
    """Create a non-mutating counterfactual view for a positive-price gate form."""

    if variant in {"current_or", "none"}:
        return [dict(record) for record in records]
    viewed: list[dict[str, Any]] = []
    for record in records:
        row = dict(record)
        if variant == "sector7_only":
            row["relative_return_7d"] = float("inf")
            row[f"above_ma{config.ma_window}"] = False
            row["above_ma"] = False
            row["above_ma20"] = False
        elif variant == "sector7_relative7":
            row[f"above_ma{config.ma_window}"] = False
            row["above_ma"] = False
            row["above_ma20"] = False
        elif variant == "ma_relative20":
            row["sector_return_7d"] = float("-inf")
        else:
            raise ValueError(f"Unknown price-gate variant: {variant}")
        viewed.append(row)
    return viewed


def _evaluate(
    *,
    period: str,
    start: str,
    end: str,
    warmup: str,
    bases: list[str],
    benchmark: str,
    slippage_bps: float,
    arms: list[tuple[str, str, DistillGateConfig]],
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    detail: list[dict[str, Any]] = []
    for base in bases:
        items = load_backtest_panel(base, start, end, benchmark)
        for item in items:
            records = groups[(str(item["sector"]), str(item["ticker"]), base)]
            eval_item = {**item, "start": max(item["start"], start), "end": min(item["end"], end)}
            matched = run_engine(eval_item, item["base_weights"], slippage_bps)
            for family, arm, config in arms:
                viewed = _price_view(records, arm, config) if family == "price_form" else records
                steps = trace_fixed_policy_gate(viewed, config=config)
                weights = dict(item["base_weights"])
                learned = {record_date(record): step.target_exposure for record, step in zip(records, steps)}
                for day in weights:
                    if day in learned:
                        weights[day] = learned[day]
                metrics = run_engine(eval_item, weights, slippage_bps)
                detail.append(
                    {
                        "period": period,
                        "family": family,
                        "arm": arm,
                        "base": base,
                        "sector": item["sector"],
                        "ticker": item["ticker"],
                        "run_id": item["run_id"],
                        **asdict(config),
                        **metrics,
                        "matched_base_return": matched.get("total_return"),
                        "edge_vs_matched_base": float(metrics["total_return"]) - float(matched["total_return"]),
                    }
                )
    return detail


def _summarize(detail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    keys = ["total_return", "sharpe", "max_drawdown", "edge_vs_matched_base", "turnover", "avg_exposure"]
    groups = sorted({(row["period"], row["family"], row["arm"]) for row in detail})
    for period, family, arm in groups:
        selected = [row for row in detail if (row["period"], row["family"], row["arm"]) == (period, family, arm)]
        rows.append(
            {
                "period": period,
                "family": family,
                "arm": arm,
                "base_count": len({row["base"] for row in selected}),
                "sector_base_count": len(selected),
                **{key: _mean(selected, key) for key in keys},
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/llm_admission/finpolicy_review_revision")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/oos_with_june_warmup.jsonl",
    )
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--bases", default=",".join(BASES))
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(message)s")
    bases = [value.strip() for value in args.bases.split(",") if value.strip()]
    default = DistillGateConfig(h=10, lam=0.92, kappa=0.75, cap=1.0)
    groups = grouped_records(read_jsonl(args.input))

    price_arms = [
        ("price_form", "none", replace(default, market_gate="off")),
        ("price_form", "sector7_only", default),
        ("price_form", "sector7_relative7", default),
        ("price_form", "ma_relative20", default),
        ("price_form", "current_or", default),
    ]
    interaction_arms: list[tuple[str, str, DistillGateConfig]] = []
    for digestion, state, price, severe in itertools.product((0, 1), repeat=4):
        arm = f"D{digestion}_S{state}_P{price}_R{severe}"
        interaction_arms.append(
            (
                "prior_2x2x2x2",
                arm,
                replace(
                    default,
                    use_digestion=bool(digestion),
                    use_state=bool(state),
                    market_gate="rev7" if price else "off",
                    short_gate="cash_H" if severe else "off",
                ),
            )
        )

    periods = [
        ("2024H2", "2024-07-01", "2024-12-31", "2024-01-01"),
        ("2025", "2025-01-01", "2025-12-31", "2025-01-01"),
    ]
    detail: list[dict[str, Any]] = []
    for period, start, end, warmup in periods:
        LOG.info("Auditing %s", period)
        detail.extend(
            _evaluate(
                period=period,
                start=start,
                end=end,
                warmup=warmup,
                bases=bases,
                benchmark=args.benchmark,
                slippage_bps=args.slippage_bps,
                arms=price_arms + interaction_arms,
                groups=groups,
            )
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "teacher_mechanism_detail.csv", detail)
    write_csv(args.output_dir / "teacher_mechanism_summary.csv", _summarize(detail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
