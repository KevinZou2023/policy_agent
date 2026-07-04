"""Strict PIT replay for latest5 conditional booster, excluding real estate.

This uses freshly judged non-leak event files.  Unlike the PIT-shift diagnostic,
these rows are not shifted from leak5 outputs; the judge only sees events whose
dates are available at the trade date.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev


PIT_PANEL = [
    (2023, "auto", "auto2023_mr_policy_sensitive8_api_only_pit_daily_c50_recrawl2023_20260704"),
    (2023, "computer", "mod2023_computer_mr_policy_sensitive8_api_only_pit_daily_c50_recrawl2023_20260704"),
    (2023, "medical", "mod2023_medical_mr_policy_sensitive8_api_only_pit_daily_c50_recrawl2023_20260704"),
    (2023, "securities", "mod2023_securities_mr_policy_sensitive8_api_only_pit_daily_c50_recrawl2023_20260704"),
    (2023, "transport", "mod2023_transport_mr_policy_highpolicy_filtered_all_pit_daily_c50_mapfix_recrawl2023_20260704"),
    (2024, "auto", "mod2024_auto_mr_policy_sensitive8_api_only_pit_daily_c50_20260704"),
    (2024, "computer", "mod2024_computer_mr_policy_sensitive8_api_only_pit_daily_c50_20260704"),
    (2024, "medical", "mod2024_medical_mr_policy_sensitive8_api_only_pit_daily_c50_20260704"),
    (2024, "securities", "mod2024_securities_mr_policy_sensitive8_api_only_pit_daily_c50_20260704"),
    (2024, "transport", "mod2024_transport_mr_policy_highpolicy_filtered_all_pit_daily_c50_20260704"),
    (2025, "auto", "mod2025_auto_mr_policy_top8_alljudge_usable_pit_daily_c50_20260704"),
    (2025, "computer", "mod2025_computer_mr_policy_top8_alljudge_usable_pit_daily_c50_20260704"),
    (2025, "medical", "mod2025_medical_mr_policy_top8_alljudge_usable_pit_daily_c50_20260704"),
    (2025, "securities", "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_pit_daily_c50_20260704"),
    (2025, "transport", "mod2025_transport_mr_policy_top8_alljudge_usable_pit_daily_c50_20260704"),
]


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


def print_detail(results: list[dict]) -> None:
    for result in results:
        print(f"\n{ev.label(result['config'])}")
        print(f"{'year':<5} {'ind':<11} {'edge':>8} {'fires':>5} {'acc':>5} {'boost':>5} {'long':>5} {'short':>5}")
        for d in result["details"]:
            print(
                f"{d['year']:<5} {d['label']:<11} {d['edge']:+8.2f} "
                f"{d['fires']:>5} {d['accepted']:>5} {d['boosted']:>5} {d['long_boost']:>5} {d['short_boost']:>5}"
            )


def main() -> int:
    ev.PANEL = PIT_PANEL
    panel = ev.load_panel_rows()
    results = [ev.evaluate(panel, config) for config in CONFIGS]
    ev.print_rows(results, results[0], title="strict PIT latest5 | MR base | ex-realestate")
    print_detail(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
