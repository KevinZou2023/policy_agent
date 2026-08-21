"""Summarize clean autonomous FinPolicy state drift against the fixed Teacher."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


STATE_FIELDS = (
    "decaying_state_after",
    "hard_overlay_after",
    "hard_remaining_after",
    "cash_remaining_after",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _json_dict(value: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(str(value or "{}"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        str(row.get("date", ""))[:10],
        str(row.get("sector", "")),
        str(row.get("ticker", "")),
        str(row.get("base", "")),
    )


def _period(date: str) -> str:
    if date < "2025-01-01":
        return "2024H2"
    if date < "2025-07-01":
        return "2025H1"
    return "2025H2"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(label: str, rows: list[dict[str, Any]], label_name: str) -> dict[str, Any]:
    return {
        label_name: label,
        "rows": len(rows),
        "target_mae_pp": 100.0 * mean(row["target_error"] for row in rows),
        "decaying_state_mae_pp": 100.0 * mean(row["decaying_state_error"] for row in rows),
        "hard_overlay_mae_pp": 100.0 * mean(row["hard_overlay_error"] for row in rows),
        "hard_remaining_mae_days": mean(row["hard_remaining_error"] for row in rows),
        "cash_remaining_mae_days": mean(row["cash_remaining_error"] for row in rows),
        "student_state_cap_rate_pct": 100.0 * mean(row["student_state_at_cap"] for row in rows),
        "teacher_state_cap_rate_pct": 100.0 * mean(row["teacher_state_at_cap"] for row in rows),
        "valid_output_rate_pct": 100.0 * mean(row["valid_output"] for row in rows),
        "state_sanitization_rate_pct": 100.0 * mean(row["state_sanitized"] for row in rows),
        "target_error_gt_5pp_rate_pct": 100.0 * mean(row["target_error_gt_5pp"] for row in rows),
    }


def _longest_error_streak(rows: list[dict[str, Any]]) -> tuple[int, str]:
    lanes: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        lanes[(row["sector"], row["ticker"], row["base"])].append(row)
    best = 0
    best_lane = ""
    for lane, lane_rows in lanes.items():
        current = 0
        for row in sorted(lane_rows, key=lambda item: item["date"]):
            if row["target_error_gt_5pp"]:
                current += 1
                if current > best:
                    best = current
                    best_lane = "|".join(lane)
            else:
                current = 0
    return best, best_lane


def _plot(monthly: list[dict[str, Any]], output_pdf: Path, output_png: Path) -> None:
    import matplotlib.pyplot as plt

    # Embed TrueType outlines in PDF output. Matplotlib's legacy default is
    # Type 3, which is unsuitable for publication PDFs.
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    months = [row["month"] for row in monthly]
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.plot(months, [row["target_mae_pp"] for row in monthly], marker="o", label="Exposure MAE")
    ax.plot(
        months,
        [row["decaying_state_mae_pp"] for row in monthly],
        marker="s",
        label="Persistent-state MAE",
    )
    ax.set_ylabel("MAE (percentage points)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--start-date", default="2024-07-01")
    parser.add_argument("--end-date", default="2025-12-31")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    teachers = {_key(row): row for row in _read_csv(args.teacher)}
    joined: list[dict[str, Any]] = []
    for student in _read_csv(args.student):
        key = _key(student)
        date, sector, ticker, base = key
        if not (args.start_date <= date <= args.end_date) or key not in teachers:
            continue
        teacher = teachers[key]
        student_state = _json_dict(student.get("rollout_state_after") or student.get("model_state_transition"))
        teacher_state = _json_dict(teacher.get("rollout_state_after") or teacher.get("model_state_transition"))
        raw_state = _json_dict(student.get("model_state_transition"))
        state_sanitized = any(
            abs(_float(raw_state.get(field)) - _float(student_state.get(field))) > 1e-9
            for field in STATE_FIELDS
        )
        target_error = abs(_float(student.get("target_exposure")) - _float(teacher.get("target_exposure")))
        joined.append(
            {
                "date": date,
                "month": date[:7],
                "period": _period(date),
                "sector": sector,
                "ticker": ticker,
                "base": base,
                "target_error": target_error,
                "decaying_state_error": abs(
                    _float(student_state.get("decaying_state_after"))
                    - _float(teacher_state.get("decaying_state_after"))
                ),
                "hard_overlay_error": abs(
                    _float(student_state.get("hard_overlay_after"))
                    - _float(teacher_state.get("hard_overlay_after"))
                ),
                "hard_remaining_error": abs(
                    _float(student_state.get("hard_remaining_after"))
                    - _float(teacher_state.get("hard_remaining_after"))
                ),
                "cash_remaining_error": abs(
                    _float(student_state.get("cash_remaining_after"))
                    - _float(teacher_state.get("cash_remaining_after"))
                ),
                "student_state_at_cap": abs(_float(student_state.get("decaying_state_after"))) >= 0.999,
                "teacher_state_at_cap": abs(_float(teacher_state.get("decaying_state_after"))) >= 0.999,
                "valid_output": _truthy(student.get("parse_ok")) and _truthy(student.get("state_parse_ok")),
                "state_sanitized": state_sanitized,
                "target_error_gt_5pp": target_error > 0.05,
            }
        )

    if not joined:
        raise RuntimeError("No overlapping Student and Teacher rows in the requested window")

    monthly_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    period_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in joined:
        monthly_groups[row["month"]].append(row)
        period_groups[row["period"]].append(row)
    monthly = [_aggregate(month, monthly_groups[month], "month") for month in sorted(monthly_groups)]
    periods = [_aggregate(period, period_groups[period], "period") for period in ("2024H2", "2025H1", "2025H2")]
    overall = _aggregate("2024H2-2025", joined, "period")
    streak, lane = _longest_error_streak(joined)
    summary = {
        "window": [args.start_date, args.end_date],
        "joined_rows": len(joined),
        "overall": overall,
        "longest_consecutive_evaluated_target_error_gt_5pp": streak,
        "longest_streak_lane": lane,
    }
    _write_csv(args.output_dir / "state_drift_monthly.csv", monthly)
    _write_csv(args.output_dir / "state_drift_period_summary.csv", periods)
    (args.output_dir / "state_drift_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _plot(
        monthly,
        args.figure_dir / "state_drift_monthly.pdf",
        args.figure_dir / "state_drift_monthly.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
