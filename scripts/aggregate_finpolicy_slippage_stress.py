#!/usr/bin/env python
"""Aggregate the frozen FinPolicy 2025 slippage backtests for the appendix."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def mean(rows: list[dict[str, str]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    output = Path(args.output)
    directory_by_bps = {
        0: root / "robust_0bps_mongo",
        2: root / "robust_2bps",
        5: root / "robust_5bps",
        10: root / "robust_10bps",
    }
    result: list[dict[str, float | int]] = []
    for bps, directory in directory_by_bps.items():
        rows = read_rows(directory / "backtest_summary.csv")
        student = [row for row in rows if row["arm"] == "robust_clean_rollout"]
        base = [row for row in rows if row["arm"] == "base_only"]
        if len(student) != 4 or len(base) != 4:
            raise ValueError(f"Expected four bases in {directory}, got {len(student)} / {len(base)}")
        result.append(
            {
                "slippage_bps_per_side": bps,
                "finpolicy_return_pct": 100 * mean(student, "total_return"),
                "matched_base_return_pct": 100 * mean(base, "total_return"),
                "edge_pct_points": 100 * (mean(student, "total_return") - mean(base, "total_return")),
                "finpolicy_sharpe": mean(student, "sharpe"),
                "finpolicy_max_drawdown_pct": 100 * mean(student, "max_drawdown"),
                "finpolicy_turnover_x": mean(student, "turnover"),
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for row in result:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
