"""PIT-shift replay for latest5 conditional booster, excluding real estate.

The canonical rows were judged on leak5 event files.  This zero-LLM diagnostic
removes the artificial five-calendar-day lead by shifting nonzero policy judge
outputs to the next trading day on or after ``trade_date + 5d``.

It is not a replacement for a full leak0 judge rerun, but it answers the
"撤销先手重放" question: how much of the edge came from seeing events early?
"""

from __future__ import annotations

from bisect import bisect_left
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401

from codex_tmp.evaluate_latest5_conditional_booster_20260704 import evaluate, label, load_panel_rows

CONFIGS = [
    {"mode": "hard"},
    {
        "mode": "booster",
        "lam": 0.90,
        "cap": 0.60,
        "gate": "market",
        "window": 5,
        "min_prior": 1,
        "lookback": 20,
        "rel_min": 0.05,
        "long_scale": 1.0,
        "short_scale": 1.0,
    },
    {
        "mode": "booster",
        "lam": 0.85,
        "cap": 0.60,
        "gate": "chain_market",
        "window": 5,
        "min_prior": 2,
        "lookback": 20,
        "rel_min": 0.05,
        "long_scale": 1.0,
        "short_scale": 1.0,
    },
]

POLICY_FIELDS = [
    "policy_adj",
    "policy_already_priced",
    "policy_conviction",
    "policy_direction",
    "policy_expected_horizon",
    "policy_industry",
    "policy_multiplier",
    "policy_rationale",
    "policy_state",
    "policy_tradable",
]


def add_days(date: str, days: int) -> str:
    return (datetime.strptime(date, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")


def blank_policy(row: dict) -> None:
    for field in POLICY_FIELDS:
        if field == "policy_adj":
            row[field] = 0.0
        elif field == "policy_already_priced":
            row[field] = False
        elif field in {"policy_conviction", "policy_multiplier", "policy_tradable"}:
            row[field] = 0.0
        else:
            row[field] = ""


def shifted_panel(panel: list[dict], days: int = 5) -> list[dict]:
    out = []
    for item in panel:
        rows = [deepcopy(r) for r in item["rows"]]
        dates = [str(r["trade_date"])[:10] for r in rows]
        shifted_signals: dict[int, dict] = {}
        collisions = 0
        shifted = 0
        dropped = 0
        for row in item["rows"]:
            date = str(row["trade_date"])[:10]
            adj = float(row.get("policy_adj") or 0.0)
            if abs(adj) <= 1e-9:
                continue
            target = add_days(date, days)
            idx = bisect_left(dates, target)
            if idx >= len(dates):
                dropped += 1
                continue
            copied = {field: deepcopy(row.get(field)) for field in POLICY_FIELDS}
            if idx in shifted_signals:
                collisions += 1
            shifted_signals[idx] = copied
            shifted += 1
        for row in rows:
            blank_policy(row)
        for idx, signal in shifted_signals.items():
            for field, value in signal.items():
                rows[idx][field] = value
        copied_item = {**item, "rows": rows, "pit_shift_stats": {"shifted": shifted, "dropped": dropped, "collisions": collisions}}
        out.append(copied_item)
    return out


def print_table(leak_results: list[dict], pit_results: list[dict]) -> None:
    print("\n=== leak5 vs PIT-shift(+5 calendar days) | MR base | ex-realestate ===")
    print(
        f"{'config':<58} {'mode':<7} {'2023':>8} {'2024':>8} {'2025':>8} "
        f"{'avg':>8} {'pit-leak23':>11} {'pit-leak24':>11} {'pit-leak25':>11}"
    )
    for leak, pit in zip(leak_results, pit_results):
        for name, result in (("leak5", leak), ("pit", pit)):
            m = result["means"]
            delta = {year: pit["means"][year] - leak["means"][year] for year in m}
            print(
                f"{label(result['config']):<58} {name:<7} "
                f"{m[2023]:+8.2f} {m[2024]:+8.2f} {m[2025]:+8.2f} {result['avg']:+8.2f} "
                f"{delta[2023]:+11.2f} {delta[2024]:+11.2f} {delta[2025]:+11.2f}"
            )


def print_detail(pit_panel: list[dict], pit_results: list[dict]) -> None:
    print("\n=== PIT-shift detail for best canonical configs ===")
    for result in pit_results:
        print(f"\n{label(result['config'])}")
        print(f"{'year':<5} {'ind':<11} {'edge':>8} {'fires':>5} {'acc':>5} {'boost':>5} {'long':>5} {'short':>5}")
        for d in result["details"]:
            print(
                f"{d['year']:<5} {d['label']:<11} {d['edge']:+7.2f}p "
                f"{int(d['fires']):5d} {int(d['accepted']):5d} {int(d['boosted']):5d} "
                f"{int(d['long_boost']):5d} {int(d['short_boost']):5d}"
            )
    print("\nshift stats:")
    for item in pit_panel:
        s = item["pit_shift_stats"]
        print(f"{item['year']} {item['label']:<11} shifted={s['shifted']} dropped={s['dropped']} collisions={s['collisions']}")


def main() -> int:
    panel = load_panel_rows()
    pit_panel = shifted_panel(panel, days=5)
    leak_results = [evaluate(panel, config) for config in CONFIGS]
    pit_results = [evaluate(pit_panel, config) for config in CONFIGS]
    print_table(leak_results, pit_results)
    print_detail(pit_panel, pit_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
