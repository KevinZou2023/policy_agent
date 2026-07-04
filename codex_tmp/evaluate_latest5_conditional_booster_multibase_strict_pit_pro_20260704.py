"""Strict PIT/pro multibase replay for latest5 conditional booster, ex-realestate."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_pro_20260704 import PIT_PRO_PANEL
import codex_tmp.evaluate_latest5_conditional_booster_multibase_20260704 as mb


def main() -> int:
    ev.PANEL = PIT_PRO_PANEL
    return mb.main()


if __name__ == "__main__":
    raise SystemExit(main())
