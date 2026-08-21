"""Policy-only offense arm for leak/oracle diagnostics.

This arm intentionally removes the MEAN_REVERT base from the final position.
It answers one narrow question: if policy information is available early, can
the policy signal itself carry the long entry?
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client

from .config import BaselineConfig
from .modulation_pipeline import _action_from_position, _clip01
from .policy_judge import calibrated_materiality_score, judge_policy_tradability
from .policy_node import evaluate_policy
from .schemas import (
    BaselineDecision,
    PolicySignal,
    PolicyTradeVerdict,
    RegimeFeatures,
    StrategyChoice,
    render_baseline_decision,
)
from .strategy_lib import compute_regime_features, load_closes, run_all_strategies

logger = logging.getLogger(__name__)


@dataclass
class PolicyOffenseResult:
    """Everything one policy-offense ``run`` produced."""

    ticker: str
    trade_date: str
    features: RegimeFeatures
    candidates: dict
    policy_signal: PolicySignal
    verdict: PolicyTradeVerdict
    offense_score: float
    offense_eligible: bool
    offense_threshold: float
    offense_sizing: str
    final_position: float
    decision: BaselineDecision

    @property
    def rating(self) -> str:
        return self.decision.rating

    def rendered(self) -> str:
        return render_baseline_decision(self.decision)

    def to_decision_doc(self, *, decision_run_id: str, demo_only: bool, source: str = "policy_offense") -> dict:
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
            "action": self.decision.action.value,
            "target_position": self.decision.target_position,
            "confidence": self.decision.confidence,
            "chosen_strategy": "POLICY_OFFENSE",
            "policy_offense_score": self.offense_score,
            "policy_offense_eligible": self.offense_eligible,
            "policy_offense_threshold": self.offense_threshold,
            "policy_offense_sizing": self.offense_sizing,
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
            "regime_available": f.available,
            "regime_above_ma20": f.above_ma20,
            "regime_above_ma60": f.above_ma60,
            "regime_gap_ma20": f.gap_ma20,
            "regime_ma20_slope": f.ma20_slope,
            "regime_vol_regime": f.vol_regime,
            "regime_drawdown": f.drawdown,
            "regime_ma20_crossings": f.ma20_crossings,
            "use_policy": bool(ps and ps.available),
            "policy_industry": ps.industry if ps else None,
            "policy_state": ps.state if ps else None,
            "policy_multiplier": ps.confidence_multiplier if ps else None,
            "raw_decision": self.rendered(),
        }


class PolicyOffenseAgent:
    """Policy-only long-entry experiment."""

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

    def run(self, ticker: str, trade_date: str) -> PolicyOffenseResult:
        logger.info("policy_offense: %s @ %s", ticker, trade_date)
        closes = load_closes(ticker, trade_date, self.config.strat_lookback_days)
        features = compute_regime_features(
            closes,
            ma_fast=self.config.strat_ma_fast,
            ma_std=self.config.strat_ma_std,
            ma_long=self.config.strat_ma_long,
        )
        candidates = run_all_strategies(closes, features)

        policy_signal = evaluate_policy(ticker, trade_date, self.config)
        verdict = judge_policy_tradability(
            self.judge_llm, ticker, trade_date, features, policy_signal, self.config,
        ) if self.config.use_policy and self.judge_llm is not None else PolicyTradeVerdict(
            tradable=0.0,
            direction="neutral",
            conviction=0.0,
            expected_horizon="mid",
            already_priced=False,
            rationale="无政策臂；policy offense 空仓。",
        )

        threshold = max(0.0, min(1.0, self.config.policy_offense_threshold))
        max_position = _clip01(self.config.policy_offense_max_position)
        offense_score = (
            _clip01(
                verdict.tradable
                * verdict.conviction
                * calibrated_materiality_score(verdict)
            )
        )
        eligible = (
            calibrated_materiality_score(verdict) > 0.0
            and verdict.direction == "long"
            and verdict.tradable >= threshold
        )
        if eligible and self.config.policy_offense_sizing == "binary":
            final_position = max_position
        elif eligible:
            final_position = _clip01(max_position * offense_score)
        else:
            final_position = 0.0

        decision = BaselineDecision(
            action=_action_from_position(final_position),
            target_position=final_position,
            confidence=offense_score if eligible else 0.0,
            reasoning=(
                f"[政策进攻实验] direction={verdict.direction}, tradable={verdict.tradable:.2f}, "
                f"conviction={verdict.conviction:.2f}, score={offense_score:.2f}, "
                f"threshold={threshold:.2f}, sizing={self.config.policy_offense_sizing}, "
                f"final_position={final_position:.2f}. {verdict.rationale}"
            ),
        )

        logger.info(
            "policy_offense: %s @ %s -> pos=%.2f eligible=%s score=%.2f tradable=%.2f dir=%s",
            ticker, trade_date, final_position, eligible, offense_score, verdict.tradable, verdict.direction,
        )
        return PolicyOffenseResult(
            ticker=ticker,
            trade_date=trade_date,
            features=features,
            candidates=candidates,
            policy_signal=policy_signal,
            verdict=verdict,
            offense_score=offense_score,
            offense_eligible=eligible,
            offense_threshold=threshold,
            offense_sizing=self.config.policy_offense_sizing,
            final_position=final_position,
            decision=decision,
        )
