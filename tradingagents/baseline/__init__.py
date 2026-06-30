"""A simple A-share **baseline** trading agent — deliberately *not* the full
multi-agent TradingAgents graph.

Purpose
-------
A clean, linear reference pipeline to benchmark against the richer
``TradingAgentsGraph`` (bull/bear + risk debate + portfolio manager) and the
standalone Policy-Gate experiments. Four components, no agent debate:

    Market Analyst  → 技术面 report   (prefetch OHLCV + indicators, single LLM call)
    News Analyst    → 新闻面 report   (prefetch macro + ticker news, single LLM call)
    Policy Gate     → 政策面 signal   (门控前置: PIT-safe industry policy brief)
    Trader          → 综合三者 → BUY/HOLD/SELL + 目标仓位 + 置信度 + 理由

The policy gate is *front-positioned* (前置): it runs **before** the trader and
its brief is fed in as the third input, so the trader weighs market + news +
policy together. This mirrors the Plan-B brief-injection that validated on the
512010 medical ETF (+4.4pp), as opposed to the post-filter hard gate that hurt
on single-name 万科. See ``policy_node`` for the rationale.

Everything is additive: this package does not modify the existing
``tradingagents.agents`` / ``graph`` code paths. It reuses the shared data-flow
helpers, the LLM client factory, the ``policy_gate`` advisor, ``storage`` and
the backtest engine, so its output drops straight into the existing
``daily_decisions`` collection and the ``run_*.py`` comparison scripts.
"""

from __future__ import annotations

from .config import BaselineConfig
from .calibration_pipeline import CalibrationAgent, CalibrationResult
from .modulation_pipeline import ModulationAgent, ModulationResult
from .policy_offense_pipeline import PolicyOffenseAgent, PolicyOffenseResult
from .pipeline import BaselineAgent, BaselineResult
from .selection_pipeline import SelectionAgent, SelectionResult
from .schemas import (
    BaselineAction,
    BaselineDecision,
    BaseSignal,
    CalibrationSignal,
    PolicySignal,
    PolicyTradeVerdict,
    RegimeFeatures,
    SelectorVerdict,
    StrategyChoice,
)

__all__ = [
    "BaselineAgent",
    "BaselineResult",
    "CalibrationAgent",
    "CalibrationResult",
    "ModulationAgent",
    "ModulationResult",
    "PolicyOffenseAgent",
    "PolicyOffenseResult",
    "SelectionAgent",
    "SelectionResult",
    "BaselineConfig",
    "BaselineDecision",
    "BaselineAction",
    "BaseSignal",
    "CalibrationSignal",
    "PolicySignal",
    "PolicyTradeVerdict",
    "RegimeFeatures",
    "SelectorVerdict",
    "StrategyChoice",
]
