"""MEAN_REVERT base plus policy-tradability modulation.

This arm keeps strategy choice fixed: MEAN_REVERT is always the base. The LLM
only judges whether the policy brief is tradeable enough to nudge that base up
or down. Therefore policy-on vs policy-off is a clean same-base ablation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client

from .config import BaselineConfig
from .policy_judge import calibrated_materiality_score, judge_policy_tradability
from .policy_node import evaluate_policy
from .schemas import (
    BaselineAction,
    BaselineDecision,
    PolicySignal,
    PolicyTradeVerdict,
    RegimeFeatures,
    StrategyChoice,
    StrategyOutput,
    render_baseline_decision,
)
from .strategy_lib import compute_regime_features, load_closes, run_all_strategies

logger = logging.getLogger(__name__)


def _action_from_position(pos: float) -> BaselineAction:
    if pos >= 0.55:
        return BaselineAction.BUY
    if pos <= 0.2:
        return BaselineAction.SELL
    return BaselineAction.HOLD


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass
class ModulationResult:
    """Everything one modulation ``run`` produced."""

    ticker: str
    trade_date: str
    features: RegimeFeatures
    candidates: dict
    base_output: StrategyOutput
    policy_signal: PolicySignal
    verdict: PolicyTradeVerdict
    base_mr: float
    policy_raw_adj: float
    policy_adj: float
    final_position: float
    decision: BaselineDecision

    @property
    def rating(self) -> str:
        return self.decision.rating

    def rendered(self) -> str:
        return render_baseline_decision(self.decision)

    def to_decision_doc(self, *, decision_run_id: str, demo_only: bool, source: str = "policy_modulation") -> dict:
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
            # --- fixed base + modulation attribution ---
            "chosen_strategy": StrategyChoice.MEAN_REVERT.value,
            "base_mr": self.base_mr,
            "policy_raw_adj": self.policy_raw_adj,
            "policy_adj": self.policy_adj,
            "policy_tradable": self.verdict.tradable,
            "policy_direction": self.verdict.direction,
            "policy_conviction": self.verdict.conviction,
            "policy_expected_horizon": self.verdict.expected_horizon,
            "policy_already_priced": self.verdict.already_priced,
            "policy_material_update": self.verdict.material_update,
            "policy_update_type": self.verdict.update_type,
            "policy_model_materiality_score": self.verdict.materiality_score,
            "policy_materiality_score": calibrated_materiality_score(self.verdict),
            "policy_rationale": self.verdict.rationale,
            "policy_consumption_gate_enabled": ps.consumption_gate_enabled,
            "policy_consumption_gate_passed": ps.has_new_events,
            "policy_previous_decision_date": ps.previous_decision_date,
            "policy_new_event_ids": list(ps.new_event_ids),
            "policy_new_source_doc_ids": list(ps.new_source_doc_ids),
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


class ModulationAgent:
    """Reusable modulation pipeline for one config."""

    def __init__(self, config: Optional[BaselineConfig] = None):
        self.config = config or BaselineConfig()
        set_config(DEFAULT_CONFIG)
        self.judge_llm = None
        if self.config.use_policy:
            self.judge_llm = create_llm_client(
                provider=self.config.llm_provider,
                model=self.config.trader_model,
                base_url=self.config.backend_url,
            ).get_llm()

    def run(self, ticker: str, trade_date: str) -> ModulationResult:
        logger.info("modulate: %s @ %s — MEAN_REVERT base", ticker, trade_date)
        closes = load_closes(ticker, trade_date, self.config.strat_lookback_days)
        features = compute_regime_features(
            closes,
            ma_fast=self.config.strat_ma_fast,
            ma_std=self.config.strat_ma_std,
            ma_long=self.config.strat_ma_long,
        )
        candidates = run_all_strategies(closes, features)
        base_output = candidates.get(StrategyChoice.MEAN_REVERT) or candidates[StrategyChoice.CASH]
        base_mr = _clip01(base_output.target_position)

        policy_signal = evaluate_policy(ticker, trade_date, self.config)
        verdict = judge_policy_tradability(
            self.judge_llm, ticker, trade_date, features, policy_signal, self.config,
        ) if self.config.use_policy and self.judge_llm is not None else PolicyTradeVerdict(
            tradable=0.0,
            direction="neutral",
            conviction=0.0,
            expected_horizon="mid",
            already_priced=False,
            rationale="无政策臂；固定 MEAN_REVERT，不进行政策调制。",
        )

        tradable = verdict.tradable
        if tradable < max(0.0, self.config.policy_tradable_threshold):
            tradable = 0.0
        sign = {"long": 1.0, "short": -1.0, "neutral": 0.0}.get(verdict.direction, 0.0)
        policy_raw_adj = sign * tradable * verdict.conviction * self.config.policy_max_tilt
        policy_adj = policy_raw_adj * calibrated_materiality_score(verdict)
        final_position = _clip01(base_mr + policy_adj)
        decision = BaselineDecision(
            action=_action_from_position(final_position),
            target_position=final_position,
            confidence=max(0.0, min(1.0, verdict.tradable * verdict.conviction)),
            reasoning=(
                f"[固定 MEAN_REVERT + 政策调制] base_mr={base_mr:.2f}, "
                f"policy_adj={policy_adj:+.2f}, tradable={verdict.tradable:.2f}, "
                f"direction={verdict.direction}, conviction={verdict.conviction:.2f}. "
                f"{verdict.rationale}"
            ),
        )

        logger.info(
            "modulate: %s @ %s → base=%.2f adj=%+.2f final=%.2f tradable=%.2f dir=%s",
            ticker, trade_date, base_mr, policy_adj, final_position, verdict.tradable, verdict.direction,
        )
        return ModulationResult(
            ticker=ticker,
            trade_date=trade_date,
            features=features,
            candidates=candidates,
            base_output=base_output,
            policy_signal=policy_signal,
            verdict=verdict,
            base_mr=base_mr,
            policy_raw_adj=policy_raw_adj,
            policy_adj=policy_adj,
            final_position=final_position,
            decision=decision,
        )
