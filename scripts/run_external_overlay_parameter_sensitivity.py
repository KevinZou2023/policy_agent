#!/usr/bin/env python
"""Evaluate all external discrete-action baselines over a common H/rho grid."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codex_tmp.evaluate_external_simple_overlay_fixed import (  # noqa: E402
    EXTERNAL_METHODS,
    run,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "codex_tmp" / "aaai_external_overlay_sensitivity_2025",
    )
    parser.add_argument("--bases", default="B&H,MR,TREND,DEFENSIVE")
    parser.add_argument("--methods", default=",".join(EXTERNAL_METHODS))
    parser.add_argument("--horizons", default="1,5,10,20")
    parser.add_argument("--rhos", default="0.25,0.5,0.6,0.75,1.0")
    args = parser.parse_args(argv)
    bases = tuple(value.strip() for value in args.bases.split(",") if value.strip())
    methods = tuple(value.strip() for value in args.methods.split(",") if value.strip())
    horizons = [int(value.strip()) for value in args.horizons.split(",") if value.strip()]
    rhos = [float(value.strip()) for value in args.rhos.split(",") if value.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_base: list[dict[str, Any]] = []
    for horizon in horizons:
        for rho in rhos:
            cell = args.output_dir / f"H{horizon}_rho{rho:g}"
            summary_path = cell / "simple_overlay_fixed_summary.csv"
            if not summary_path.exists():
                run(
                    bases=bases,
                    methods=methods,
                    years={2025},
                    horizon=horizon,
                    rho=rho,
                    output_dir=cell,
                )
            for row in read_csv(summary_path):
                if row.get("arm") not in methods or row.get("base") not in bases:
                    continue
                by_base.append({"H": horizon, "rho": rho, **row})

    numeric = (
        "total_return",
        "annual_return",
        "sharpe",
        "max_drawdown",
        "calmar",
        "win_rate",
        "avg_exposure",
        "total_fees",
        "turnover",
        "edge_vs_base_pp",
    )
    means: list[dict[str, Any]] = []
    for horizon in horizons:
        for rho in rhos:
            cell_rows = []
            for method in methods:
                selected = [
                    row
                    for row in by_base
                    if row["H"] == horizon and row["rho"] == rho and row["arm"] == method
                ]
                summary = {
                    "H": horizon,
                    "rho": rho,
                    "method": method,
                    "base_count": len(selected),
                    **{
                        key: (
                            mean(values)
                            if (
                                values := [
                                    float(row[key])
                                    for row in selected
                                    if row.get(key) not in (None, "")
                                ]
                            )
                            else None
                        )
                        for key in numeric
                    },
                }
                cell_rows.append(summary)
            cell_rows.sort(key=lambda row: row["total_return"], reverse=True)
            for rank, row in enumerate(cell_rows, 1):
                row["return_rank"] = rank
                means.append(row)

    stability: list[dict[str, Any]] = []
    for method in methods:
        selected = [row for row in means if row["method"] == method]
        stability.append(
            {
                "method": method,
                "grid_cells": len(selected),
                "mean_return": mean(row["total_return"] for row in selected),
                "min_return": min(row["total_return"] for row in selected),
                "max_return": max(row["total_return"] for row in selected),
                "mean_rank": mean(row["return_rank"] for row in selected),
                "rank_1_count": sum(row["return_rank"] == 1 for row in selected),
                "top_2_count": sum(row["return_rank"] <= 2 for row in selected),
            }
        )
    stability.sort(key=lambda row: (row["mean_rank"], -row["mean_return"]))
    write_csv(args.output_dir / "overlay_grid_by_base.csv", by_base)
    write_csv(args.output_dir / "overlay_grid_four_base_mean.csv", means)
    write_csv(args.output_dir / "overlay_rank_stability.csv", stability)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "period": "strict 2025",
                "bases": bases,
                "methods": methods,
                "H": horizons,
                "rho": rhos,
                "selection": "none; complete common grid reported",
                "execution": "BacktestEngine next-open, ETF_COSTS, A-share safeguards",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(means)} method-grid summaries to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
