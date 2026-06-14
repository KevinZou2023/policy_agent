"""CalibrationAgent — the calibration-architecture orchestrator.

    Technical MA-trend base  →  base_position
            │
            ├── News  Agent  ─┐
            ├── Market Agent  ─┤  each → CalibrationSignal (relative to base)
            └── Policy Agent  ─┘
            │
          Trader  → final BaselineDecision (action / target_position / conf / reasoning)

Motivation (see PROJECT_EVOLUTION / baseline memory): agents don't beat a simple
price strategy at *generating* signal, but they're good at *calibrating* it
(price-confirmation gate, crash-avoidance via policy). So a plain MA rule sets
the base position and the three agents nudge it; the trader does the synthesis.

This is **additive**: the original linear ``BaselineAgent`` (Market+News+Policy →
Trader, agents generating an absolute call) is untouched and remains the
comparison arm. ``CalibrationResult`` exposes the same ``rating`` / ``confidence``
/ ``to_decision_doc`` surface as ``BaselineResult`` so it drops straight into the
``daily_decisions`` collection and ``run_compare_runs.py``.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client

from .base_signal import compute_base_signal, render_base_signal
from .calibrators import calibrate_market, calibrate_news, calibrate_policy
from .config import BaselineConfig
from .policy_node import evaluate_policy
from .schemas import BaselineDecision, BaseSignal, CalibrationSignal, PolicySignal
from .schemas import render_baseline_decision
from .trader import decide_calibrated

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    """Everything one calibration ``run`` produced."""

    ticker: str
    trade_date: str
    base: BaseSignal
    market_cal: CalibrationSignal
    news_cal: CalibrationSignal
    policy_raw_cal: CalibrationSignal
    policy_cal: CalibrationSignal
    policy_gate_multiplier: float
    policy_gate_reason: str
    policy_signal: PolicySignal
    decision: BaselineDecision

    @property
    def rating(self) -> str:
        return self.decision.rating

    def rendered(self) -> str:
        return render_baseline_decision(self.decision)

    def to_decision_doc(self, *, decision_run_id: str, demo_only: bool, source: str = "baseline_calib") -> dict:
        """Row shape for ``daily_decisions``.

        ``rating`` + ``confidence`` + ``target_position`` are the backtest-critical
        fields (``run_compare_runs.py`` replays ``target_position``). The base + per
        -dimension calibration signals ride along for attribution.
        """
        ps = self.policy_signal
        return {
            "_id": f"{decision_run_id}|{self.ticker}|{self.trade_date}",
            "ticker": self.ticker,
            "trade_date": self.trade_date,
            "rating": self.rating,
            "source": source,
            "decision_run_id": decision_run_id,
            "task_id": decision_run_id,
            "demo_only": demo_only,
            "extraction_failed": False,
            # --- final decision ---
            "action": self.decision.action.value,
            "target_position": self.decision.target_position,
            "confidence": self.decision.confidence,
            # --- technical base (attribution) ---
            "base_available": self.base.available,
            "base_position": self.base.base_position,
            "base_signal": self.base.base_signal,
            "base_ma": self.base.ma,
            "base_gap_pct": self.base.gap_pct,
            "base_ma_window": self.base.ma_window,
            # --- calibration signals (attribution) ---
            "cal_market_signal": self.market_cal.signal,
            "cal_market_confidence": self.market_cal.confidence,
            "cal_news_signal": self.news_cal.signal,
            "cal_news_confidence": self.news_cal.confidence,
            "cal_policy_raw_signal": self.policy_raw_cal.signal,
            "cal_policy_raw_confidence": self.policy_raw_cal.confidence,
            "cal_policy_signal": self.policy_cal.signal,
            "cal_policy_confidence": self.policy_cal.confidence,
            "cal_policy_available": self.policy_cal.available,
            "cal_policy_gate_multiplier": self.policy_gate_multiplier,
            "cal_policy_gate_reason": self.policy_gate_reason,
            # --- policy gate (attribution) ---
            "use_policy": bool(ps and ps.available),
            "policy_industry": ps.industry if ps else None,
            "policy_state": ps.state if ps else None,
            "policy_multiplier": ps.confidence_multiplier if ps else None,
            "raw_decision": self.rendered(),
        }


class CalibrationAgent:
    """Reusable calibration pipeline for one config (build once, run many dates)."""

    def __init__(self, config: Optional[BaselineConfig] = None):
        self.config = config or BaselineConfig()
        set_config(DEFAULT_CONFIG)

        # Keep separate analyst clients so the three calibrators can run in
        # parallel without sharing one underlying HTTP/client object.
        self.market_llm = self._new_analyst_llm()
        self.news_llm = self._new_analyst_llm()
        self.policy_llm = self._new_analyst_llm()
        self.trader_llm = create_llm_client(
            provider=self.config.llm_provider,
            model=self.config.trader_model,
            base_url=self.config.backend_url,
        ).get_llm()

    def _new_analyst_llm(self):
        return create_llm_client(
            provider=self.config.llm_provider,
            model=self.config.analyst_model,
            base_url=self.config.backend_url,
        ).get_llm()

    def run(self, ticker: str, trade_date: str) -> CalibrationResult:
        """Run base → 3 calibrators → trader for one (ticker, trade_date).

        The three calibrators are independent once the base and policy brief are
        available, so they run concurrently. The trader still runs after all
        calibration signals are ready.
        """
        logger.info("calib: %s @ %s — MA base", ticker, trade_date)
        base = compute_base_signal(
            ticker, trade_date,
            ma_window=self.config.base_ma_window,
            signal_scale=self.config.base_signal_scale,
        )
        logger.info("calib: %s @ %s — %s", ticker, trade_date, render_base_signal(base))

        logger.info("calib: %s @ %s — policy gate (前置)", ticker, trade_date)
        policy_signal = evaluate_policy(ticker, trade_date, self.config)

        logger.info("calib: %s @ %s — calibrators (parallel)", ticker, trade_date)
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix=f"calib-{ticker}-{trade_date}") as ex:
            market_f = ex.submit(calibrate_market, self.market_llm, ticker, trade_date, base, self.config)
            news_f = ex.submit(calibrate_news, self.news_llm, ticker, trade_date, base, self.config)
            policy_f = ex.submit(
                calibrate_policy, self.policy_llm, ticker, trade_date, base, policy_signal, self.config
            )
            market_cal = market_f.result()
            news_cal = news_f.result()
            policy_raw_cal = policy_f.result()

        policy_cal, policy_gate_multiplier, policy_gate_reason = apply_policy_price_confirmation_gate(
            policy_raw_cal, base
        )

        logger.info("calib: %s @ %s — trader", ticker, trade_date)
        decision = decide_calibrated(
            self.trader_llm, ticker, trade_date, base,
            [market_cal, news_cal, policy_cal], self.config,
        )

        logger.info(
            "calib: %s @ %s → %s (pos=%.2f base=%.2f conf=%.2f | mkt=%+.2f news=%+.2f pol=%+.2f→%+.2f%s)",
            ticker, trade_date, decision.action.value, decision.target_position,
            base.base_position, decision.confidence,
            market_cal.signal, news_cal.signal, policy_raw_cal.signal, policy_cal.signal,
            "" if policy_cal.available else "(off)",
        )
        return CalibrationResult(
            ticker=ticker,
            trade_date=trade_date,
            base=base,
            market_cal=market_cal,
            news_cal=news_cal,
            policy_raw_cal=policy_raw_cal,
            policy_cal=policy_cal,
            policy_gate_multiplier=policy_gate_multiplier,
            policy_gate_reason=policy_gate_reason,
            policy_signal=policy_signal,
            decision=decision,
        )


def apply_policy_price_confirmation_gate(
    raw_policy: CalibrationSignal,
    base: BaseSignal,
) -> tuple[CalibrationSignal, float, str]:
    """Asymmetric deterministic gate for policy calibration.

    Positive policy signals are allowed to add exposure only after the technical
    base confirms price strength. Negative policy signals pass through
    unchanged because risk-off policy is meant to reduce exposure early.
    """
    if raw_policy is None:
        return CalibrationSignal.unavailable("policy", "政策校准为空"), 1.0, "policy_empty"
    if not raw_policy.available:
        return raw_policy, 1.0, "policy_unavailable"
    if raw_policy.signal <= 0:
        return raw_policy, 1.0, "policy_non_positive_passthrough"

    base_signal = base.base_signal if base and base.available else 0.0
    if base_signal > 0:
        return raw_policy, 1.0, "price_confirmed"

    multiplier = 0.0
    band = "long_policy_blocked_until_price_confirmation"

    gated_signal = raw_policy.signal * multiplier
    gated_confidence = raw_policy.confidence * multiplier
    reason = (
        f"{raw_policy.reasoning} 价格确认门：政策为正但 base_signal={base_signal:+.2f}，"
        "价格未确认，政策看多信号归零等待价格确认；政策看空信号不受此门限制。"
    )
    gated_policy = raw_policy.model_copy(
        update={
            "signal": gated_signal,
            "confidence": gated_confidence,
            "reasoning": reason,
        }
    )
    return gated_policy, multiplier, band
