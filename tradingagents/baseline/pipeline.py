"""BaselineAgent — the linear orchestrator.

    Market Analyst → News Analyst → Policy Gate (前置) → Trader

No LangGraph, no debate: just four steps in Python. One instance builds two LLM
clients (analysts on the quick model, trader on the deep model) and reuses them
across dates. ``run(ticker, trade_date)`` returns a :class:`BaselineResult`
holding the three reports, the policy signal, and the typed decision.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client

from .config import BaselineConfig
from .market_analyst import analyze_market
from .news_analyst import analyze_news
from .policy_node import evaluate_policy
from .schemas import BaselineDecision, PolicySignal
from .schemas import render_baseline_decision
from .trader import decide

logger = logging.getLogger(__name__)


@dataclass
class BaselineResult:
    """Everything one ``run`` produced — reports for inspection, decision for trading."""

    ticker: str
    trade_date: str
    market_report: str
    news_report: str
    policy_signal: PolicySignal
    decision: BaselineDecision

    @property
    def rating(self) -> str:
        """5-tier-compatible rating spelling (Buy/Hold/Sell) for the backtest."""
        return self.decision.rating

    def rendered(self) -> str:
        """The decision as markdown (greppable FINAL TRANSACTION PROPOSAL line)."""
        return render_baseline_decision(self.decision)

    def to_decision_doc(self, *, decision_run_id: str, demo_only: bool, source: str = "baseline_agent") -> dict:
        """Row shape for the ``daily_decisions`` collection.

        ``rating`` + ``confidence`` plug straight into ``RollingDecision``
        (it natively consumes a confidences map); the baseline-specific fields
        (action / target_position / policy_*) ride along for attribution.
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
            # --- baseline-specific ---
            "action": self.decision.action.value,
            "target_position": self.decision.target_position,
            "confidence": self.decision.confidence,
            "use_policy": bool(ps and ps.available),
            "policy_industry": ps.industry if ps else None,
            "policy_state": ps.state if ps else None,
            "policy_multiplier": ps.confidence_multiplier if ps else None,
            "raw_decision": self.rendered(),
        }


class BaselineAgent:
    """Reusable baseline pipeline for one config (build once, run many dates)."""

    def __init__(self, config: Optional[BaselineConfig] = None):
        self.config = config or BaselineConfig()
        # The data-flow router (interface.route_to_vendor) reads a process-global
        # config; align it with DEFAULT_CONFIG so vendor selection / caching work
        # exactly as they do for the main graph.
        set_config(DEFAULT_CONFIG)

        self.analyst_llm = create_llm_client(
            provider=self.config.llm_provider,
            model=self.config.analyst_model,
            base_url=self.config.backend_url,
        ).get_llm()
        # Reuse one client when analyst and trader models match (common when the
        # caller collapses the flash/pro split).
        if self.config.trader_model == self.config.analyst_model:
            self.trader_llm = self.analyst_llm
        else:
            self.trader_llm = create_llm_client(
                provider=self.config.llm_provider,
                model=self.config.trader_model,
                base_url=self.config.backend_url,
            ).get_llm()

    def run(self, ticker: str, trade_date: str) -> BaselineResult:
        """Run the four-step pipeline for one (ticker, trade_date)."""
        logger.info("baseline: %s @ %s — market analyst", ticker, trade_date)
        market_report = analyze_market(self.analyst_llm, ticker, trade_date, self.config)

        logger.info("baseline: %s @ %s — news analyst", ticker, trade_date)
        news_report = analyze_news(self.analyst_llm, ticker, trade_date, self.config)

        logger.info("baseline: %s @ %s — policy gate (前置)", ticker, trade_date)
        policy_signal = evaluate_policy(ticker, trade_date, self.config)

        logger.info("baseline: %s @ %s — trader", ticker, trade_date)
        decision = decide(
            self.trader_llm, ticker, trade_date, market_report, news_report, policy_signal, self.config
        )

        logger.info(
            "baseline: %s @ %s → %s (pos=%.2f conf=%.2f policy=%s)",
            ticker, trade_date, decision.action.value, decision.target_position,
            decision.confidence, policy_signal.available,
        )
        return BaselineResult(
            ticker=ticker,
            trade_date=trade_date,
            market_report=market_report,
            news_report=news_report,
            policy_signal=policy_signal,
            decision=decision,
        )
