"""SelectionAgent — the policy-aware strategy-selection orchestrator.

    deterministic regime features  ┐
    Market Agent  (技术面报告)      ┤
    News   Agent  (新闻面报告)      ┼─→  Strategy Selector  → picks ONE archetype
    Policy Gate   (政策面简报)      ┘                              │
                                                                   ▼
                              chosen archetype emits target_position (deterministic)

Thesis (for the paper): agents don't trade or size directly (unstable on
A-shares); they do the *contextual* job they're good at — reading the regime
(esp. the A-share-specific policy environment) and selecting which traditional
strategy skeleton to deploy. The skeleton executes stably. Policy is the
load-bearing input; ``use_policy=False`` is the ablation arm that isolates it.

Reuses the original baseline analysts (``analyze_market`` / ``analyze_news``) as
the Market / News agents and the front-positioned policy gate — fully additive,
nothing in the calibration / linear arms changes. ``SelectionResult`` exposes the
same ``rating`` / ``decision.confidence`` / ``to_decision_doc`` surface as the
other arms, so it drops straight into ``daily_decisions`` and the backtest.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client

from .config import BaselineConfig
from .market_analyst import analyze_market
from .news_analyst import analyze_news
from .policy_node import evaluate_policy
from .schemas import (
    BaselineAction,
    BaselineDecision,
    PolicySignal,
    RegimeFeatures,
    SelectorVerdict,
    StrategyChoice,
    StrategyOutput,
    render_baseline_decision,
)
from .selector import select_strategy
from .strategy_lib import compute_regime_features, load_closes, render_features, run_all_strategies

logger = logging.getLogger(__name__)


def _action_from_position(pos: float) -> BaselineAction:
    """Map a target position onto the 3-tier action (for rating compatibility)."""
    if pos >= 0.55:
        return BaselineAction.BUY
    if pos <= 0.2:
        return BaselineAction.SELL
    return BaselineAction.HOLD


@dataclass
class SelectionResult:
    """Everything one selection ``run`` produced."""

    ticker: str
    trade_date: str
    features: RegimeFeatures
    candidates: dict
    chosen: StrategyChoice
    verdict: SelectorVerdict
    market_report: str
    news_report: str
    policy_signal: PolicySignal
    decision: BaselineDecision

    @property
    def rating(self) -> str:
        return self.decision.rating

    def rendered(self) -> str:
        return render_baseline_decision(self.decision)

    def to_decision_doc(self, *, decision_run_id: str, demo_only: bool, source: str = "baseline_selector") -> dict:
        """Row shape for ``daily_decisions`` (target_position is what the backtest replays)."""
        ps = self.policy_signal
        f = self.features
        cand = {k.value: v.target_position for k, v in self.candidates.items()}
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
            # --- selection (attribution) ---
            "chosen_strategy": self.chosen.value,
            "selector_confidence": self.verdict.confidence,
            "candidate_positions": cand,
            # --- regime features (attribution) ---
            "regime_available": f.available,
            "regime_above_ma20": f.above_ma20,
            "regime_above_ma60": f.above_ma60,
            "regime_gap_ma20": f.gap_ma20,
            "regime_ma20_slope": f.ma20_slope,
            "regime_vol_regime": f.vol_regime,
            "regime_drawdown": f.drawdown,
            "regime_ma20_crossings": f.ma20_crossings,
            # --- policy gate (attribution) ---
            "use_policy": bool(ps and ps.available),
            "policy_industry": ps.industry if ps else None,
            "policy_state": ps.state if ps else None,
            "policy_multiplier": ps.confidence_multiplier if ps else None,
            "raw_decision": self.rendered(),
        }


class SelectionAgent:
    """Reusable selection pipeline for one config (build once, run many dates)."""

    def __init__(self, config: Optional[BaselineConfig] = None):
        self.config = config or BaselineConfig()
        set_config(DEFAULT_CONFIG)

        # Separate analyst clients so Market / News reports can run in parallel.
        self.market_llm = self._new_analyst_llm()
        self.news_llm = self._new_analyst_llm()
        self.selector_llm = create_llm_client(
            provider=self.config.llm_provider,
            model=self.config.trader_model,  # the selection is the "decision" — deep model
            base_url=self.config.backend_url,
        ).get_llm()

    def _new_analyst_llm(self):
        return create_llm_client(
            provider=self.config.llm_provider,
            model=self.config.analyst_model,
            base_url=self.config.backend_url,
        ).get_llm()

    def run(self, ticker: str, trade_date: str) -> SelectionResult:
        """Run features + 3 agents → selector → chosen strategy for one (ticker, date)."""
        logger.info("select: %s @ %s — regime features", ticker, trade_date)
        closes = load_closes(ticker, trade_date, self.config.strat_lookback_days)
        features = compute_regime_features(
            closes,
            ma_fast=self.config.strat_ma_fast,
            ma_std=self.config.strat_ma_std,
            ma_long=self.config.strat_ma_long,
        )
        candidates = run_all_strategies(closes, features)
        # The selector's menu drops DEFENSIVE (the 0.5 "hedge" the LLM hides in)
        # so it must commit to its regime read; DEFENSIVE stays in `candidates`
        # for attribution + as a fallback target.
        if self.config.selector_drop_defensive:
            menu = {c: o for c, o in candidates.items() if c is not StrategyChoice.DEFENSIVE}
        else:
            menu = candidates
        logger.info("select: %s @ %s — %s", ticker, trade_date, render_features(features))

        # Market, news, and the policy gate are mutually independent → run all
        # three concurrently; the selector waits for all of them.
        logger.info("select: %s @ %s — market + news + policy (parallel)", ticker, trade_date)
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix=f"select-{ticker}-{trade_date}") as ex:
            market_f = ex.submit(analyze_market, self.market_llm, ticker, trade_date, self.config)
            news_f = ex.submit(analyze_news, self.news_llm, ticker, trade_date, self.config)
            policy_f = ex.submit(evaluate_policy, ticker, trade_date, self.config)
            market_report = market_f.result()
            news_report = news_f.result()
            policy_signal = policy_f.result()

        logger.info("select: %s @ %s — strategy selector", ticker, trade_date)
        verdict = select_strategy(
            self.selector_llm, ticker, trade_date, features, menu,
            market_report, news_report, policy_signal, self.config,
        )

        chosen = verdict.strategy
        chosen_out: StrategyOutput = candidates.get(chosen) or candidates[StrategyChoice.CASH]
        target_position = chosen_out.target_position
        decision = BaselineDecision(
            action=_action_from_position(target_position),
            target_position=target_position,
            confidence=verdict.confidence,
            reasoning=f"[选中 {chosen.value}] {verdict.rationale}",
        )

        logger.info(
            "select: %s @ %s → %s pos=%.2f conf=%.2f (policy=%s)",
            ticker, trade_date, chosen.value, target_position, verdict.confidence,
            policy_signal.state if policy_signal.available else "off",
        )
        return SelectionResult(
            ticker=ticker,
            trade_date=trade_date,
            features=features,
            candidates=candidates,
            chosen=chosen,
            verdict=verdict,
            market_report=market_report,
            news_report=news_report,
            policy_signal=policy_signal,
            decision=decision,
        )
