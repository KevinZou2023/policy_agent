"""Strict PIT replay for latest5 conditional booster with DeepSeek pro."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import CONFIGS, print_detail


PIT_PRO_PANEL = [
    (2023, "auto", "auto2023_mr_policy_sensitive8_api_only_pit_daily_c50_pro_recrawl2023_20260704"),
    (2023, "computer", "mod2023_computer_mr_policy_sensitive8_api_only_pit_daily_c50_pro_recrawl2023_20260704"),
    (2023, "medical", "mod2023_medical_mr_policy_sensitive8_api_only_pit_daily_c50_pro_recrawl2023_20260704"),
    (2023, "securities", "mod2023_securities_mr_policy_sensitive8_api_only_pit_daily_c50_pro_recrawl2023_20260704"),
    (2023, "transport", "mod2023_transport_mr_policy_highpolicy_filtered_all_pit_daily_c50_pro_mapfix_recrawl2023_20260704"),
    (2024, "auto", "mod2024_auto_mr_policy_sensitive8_api_only_pit_daily_c50_pro_20260704"),
    (2024, "computer", "mod2024_computer_mr_policy_sensitive8_api_only_pit_daily_c50_pro_20260704"),
    (2024, "medical", "mod2024_medical_mr_policy_sensitive8_api_only_pit_daily_c50_pro_20260704"),
    (2024, "securities", "mod2024_securities_mr_policy_sensitive8_api_only_pit_daily_c50_pro_20260704"),
    (2024, "transport", "mod2024_transport_mr_policy_highpolicy_filtered_all_pit_daily_c50_pro_20260704"),
    (2025, "auto", "mod2025_auto_mr_policy_top8_alljudge_usable_pit_daily_c50_pro_20260704"),
    (2025, "computer", "mod2025_computer_mr_policy_top8_alljudge_usable_pit_daily_c50_pro_20260704"),
    (2025, "medical", "mod2025_medical_mr_policy_top8_alljudge_usable_pit_daily_c50_pro_20260704"),
    (2025, "securities", "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_pit_daily_c50_pro_20260704"),
    (2025, "transport", "mod2025_transport_mr_policy_top8_alljudge_usable_pit_daily_c50_pro_20260704"),
]


def main() -> int:
    ev.PANEL = PIT_PRO_PANEL
    panel = ev.load_panel_rows()
    results = [ev.evaluate(panel, config) for config in CONFIGS]
    ev.print_rows(results, results[0], title="strict PIT latest5 pro | MR base | ex-realestate")
    print_detail(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
