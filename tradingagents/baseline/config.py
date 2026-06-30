"""Configuration for the baseline pipeline.

Defaults are read from the framework's ``DEFAULT_CONFIG`` (which has already
applied the ``TRADINGAGENTS_*`` env overlay by the time this imports), so the
baseline picks up the same provider / model / language the rest of the project
uses without separate wiring. Everything is overridable per-instance.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from tradingagents.default_config import DEFAULT_CONFIG

# A compact, complementary indicator set (mirrors the upstream market-analyst
# menu) — trend (SMA/EMA), momentum (MACD/RSI), volatility (Boll/ATR), volume
# (VWMA). Fetched in one ``get_indicators`` call (it accepts a comma list).
DEFAULT_INDICATORS: List[str] = [
    "close_50_sma",
    "close_200_sma",
    "close_10_ema",
    "macd",
    "rsi",
    "boll",
    "atr",
    "vwma",
]


def _default_events_path() -> Optional[str]:
    """Locate the policy events jsonl: env first, then the known 3-year export,
    then the v2 export. Returns None if none exist (gate degrades to off)."""
    env = os.getenv("POLICY_GATE_EVENTS_PATH")
    if env and Path(env).exists():
        return env
    for candidate in (
        r"E:\policy_gate\exports_full\policy_events_3y.jsonl",
        r"E:\policy_gate\exports\policy_events_v2.jsonl",
    ):
        if Path(candidate).exists():
            return candidate
    return env  # may be None / nonexistent — policy_node handles gracefully


@dataclass
class BaselineConfig:
    """Knobs for one :class:`~tradingagents.baseline.pipeline.BaselineAgent`."""

    # --- LLM (defaults from DEFAULT_CONFIG / .env) -----------------------
    llm_provider: str = field(default_factory=lambda: DEFAULT_CONFIG["llm_provider"])
    # Analysts (market/news) run on the cheaper quick-think model; the trader's
    # synthesis runs on the deep-think model. Mirrors the project's flash/pro
    # cost-quality split. Set both to the same model to disable the split.
    analyst_model: str = field(default_factory=lambda: DEFAULT_CONFIG["quick_think_llm"])
    trader_model: str = field(default_factory=lambda: DEFAULT_CONFIG["deep_think_llm"])
    backend_url: Optional[str] = field(default_factory=lambda: DEFAULT_CONFIG.get("backend_url"))
    output_language: str = field(default_factory=lambda: DEFAULT_CONFIG.get("output_language", "Simplified Chinese"))

    # --- Policy gate (前置) ----------------------------------------------
    use_policy: bool = True
    policy_events_path: Optional[str] = field(default_factory=_default_events_path)

    # --- Technical base (calibration architecture) -----------------------
    # The MA-trend rule that produces base_position; the calibration agents
    # nudge it. signal_scale = the price-vs-MA gap (fraction) that saturates the
    # trend strength to ±1 (5% above the MA ≈ full base_position 1.0).
    base_ma_window: int = 20
    base_signal_scale: float = 0.05

    # --- Strategy-selection architecture ---------------------------------
    # The agent picks one of these archetypes' MAs each period; the chosen
    # strategy then emits the position deterministically. strat_lookback_days
    # must comfortably contain ma_long + the slope window across A-share holidays.
    strat_ma_fast: int = 10
    strat_ma_std: int = 20
    strat_ma_long: int = 60
    strat_lookback_days: int = 200           # calendar days fetched for regime features

    # Drop DEFENSIVE from the *selector's* menu (it stays a fixed-strategy
    # baseline). DEFENSIVE's 0.5 half-position is the "hedge" the LLM hides in
    # instead of committing to its own regime read; removing it forces commit
    # (TREND/MEAN_REVERT) or exit (CASH). This does NOT override the regime call.
    selector_drop_defensive: bool = True

    # --- Policy modulation architecture ---------------------------------
    # Fixed MEAN_REVERT base plus policy-only tilts. ``policy_max_tilt`` caps
    # how much the policy judge can add/subtract from the deterministic MR
    # position. ``policy_tradable_threshold`` can mute weak/constant policy
    # briefs before sizing; keep it low until walk-forward evidence says
    # otherwise.
    policy_max_tilt: float = 0.5
    policy_tradable_threshold: float = 0.0

    # --- Policy offense architecture ------------------------------------
    # Policy-only attack arm for leak/oracle diagnostics. Unlike modulation,
    # this arm does not use MEAN_REVERT as the base; long tradable policy can
    # directly create exposure, while neutral/short policy maps to cash in this
    # long-only ETF setup.
    policy_offense_threshold: float = 0.6
    policy_offense_max_position: float = 1.0
    policy_offense_sizing: str = "score"  # "score" => tradable*conviction, "binary" => max_position

    # Cache analyst (market/news) reports by (kind, ticker, date, model) in
    # storage. They don't depend on the selector / policy switch, so iterating on
    # the selector reuses them (≈3x faster) and the no-policy ablation reuses the
    # policy arm's identical reports. Set False to always regenerate.
    cache_reports: bool = True

    # --- Data windows ----------------------------------------------------
    market_lookback_days: int = 120          # calendar days of OHLCV context
    indicator_lookback_days: int = 30        # window of each indicator series shown
    news_lookback_days: int = 7
    news_global_limit: int = 60              # max macro headlines spliced in
    indicators: List[str] = field(default_factory=lambda: list(DEFAULT_INDICATORS))

    def language_instruction(self) -> str:
        """Prompt suffix forcing the configured output language (empty for English)."""
        lang = (self.output_language or "English").strip()
        if lang.lower() == "english":
            return ""
        return f" 请用{lang}撰写你的全部输出。"
