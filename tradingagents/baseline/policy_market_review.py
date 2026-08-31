"""LLM-assisted market confirmation for Policy Gate v2.

This module is intentionally independent from the current policy-gate replay
logic.  It defines structured LLM review tasks and deterministic fusion helpers,
but it does not call an LLM unless the caller explicitly invokes the judge
functions.

The core boundary is strict: the LLM does not predict future prices and does not
emit buy/sell/position decisions.  It only judges semantic consistency and
policy contribution attribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from tradingagents.agents.utils.structured import bind_structured


Direction = Literal["long", "short", "neutral"]
FusionMode = Literal["rule_first", "parallel", "soft_constraint", "attribution_scaled"]


class MarketConsistencyVerdict(BaseModel):
    """LLM review of whether the observed market state fits policy semantics."""

    consistency: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "当前市场表现与该政策语义是否一致，0=明显不一致，1=高度一致。"
            "这不是涨跌预测，只评价已观察到的市场状态。"
        ),
    )
    updated_confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="结合政策语义和已观察市场状态后的政策信号置信度，不代表买卖建议。",
    )
    should_enter_memory: bool = Field(
        description=(
            "该政策信号是否仍值得写入 Policy Memory。True 只表示语义和市场状态足以保留信号，"
            "不表示买入或卖出。"
        ),
    )
    reason: str = Field(
        description="1到3句中文，解释市场状态为何与政策语义一致或不一致；不得预测未来价格。",
    )


class PolicyContributionVerdict(BaseModel):
    """LLM attribution of observed market movement to a policy channel."""

    contribution: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "当前行业/ETF市场变化中可归因于该政策的比例判断。"
            "0=基本不是政策驱动，1=高度可能由政策驱动。"
        ),
    )
    alternative_driver: Literal["broad_market", "overseas", "sector_rotation", "earnings", "liquidity", "unknown"] = Field(
        description="若政策贡献不高，最可能的替代驱动来源。",
    )
    should_enter_memory: bool = Field(
        description="该政策是否仍值得写入 Policy Memory；不得输出交易动作。",
    )
    reason: str = Field(
        description="1到3句中文，说明归因理由；必须区分政策驱动和替代驱动。",
    )


@dataclass(frozen=True)
class PolicyReviewInput:
    """Compact input object for LLM market review prompts."""

    ticker: str
    trade_date: str
    industry: str
    policy_summary: str
    policy_reason: str
    policy_direction: Direction
    policy_adj: float
    policy_confidence: float
    expected_horizon: str
    sector_ret_7d: float | None
    rel_ret_7d: float | None
    above_ma20: bool | None
    volume_change_7d: float | None = None
    turnover_change_7d: float | None = None
    volatility_20d: float | None = None
    fund_flow_7d: float | None = None
    macro_context: str | None = None


@dataclass(frozen=True)
class RuleAssessment:
    """Deterministic market-rule score with gray-zone diagnostics."""

    score: float
    pass_rule: bool
    confidence: float
    gray_zone: bool
    reason: str


@dataclass(frozen=True)
class FusionDecision:
    """Final non-trading memory decision produced by a fusion strategy."""

    score: float
    should_enter_memory: bool
    effective_confidence: float
    effective_adj_scale: float
    mode: FusionMode
    reason: str


def assess_rev7_rule(inp: PolicyReviewInput) -> RuleAssessment:
    """Score the current rev7-style rule without producing a trade decision."""

    if inp.policy_direction == "neutral" or abs(inp.policy_adj) <= 1e-9:
        return RuleAssessment(0.0, False, 1.0, False, "neutral policy signal")

    sector = inp.sector_ret_7d
    rel = inp.rel_ret_7d
    above = bool(inp.above_ma20)
    missing = sector is None or rel is None
    if missing:
        return RuleAssessment(0.5, False, 0.0, True, "missing rev7 market features")

    if inp.policy_direction == "long":
        # Normalize the existing rule into a soft score.  rel=-2% and sector=0
        # are the current boundary points, so values near them are gray.
        sector_margin = sector
        rel_margin = rel + 0.02
        score = 0.5
        score += max(-0.25, min(0.25, sector_margin / 0.08))
        score += max(-0.25, min(0.25, rel_margin / 0.08))
        if above:
            score += 0.10
        score = _clip01(score)
        pass_rule = bool((sector >= 0.0 and rel >= -0.02) or (above and rel >= 0.0))
        gray = abs(sector_margin) <= 0.01 or abs(rel_margin) <= 0.01
    else:
        sector_margin = -sector
        rel_margin = -0.02 - rel
        score = 0.5
        score += max(-0.25, min(0.25, sector_margin / 0.08))
        score += max(-0.25, min(0.25, rel_margin / 0.08))
        if not above:
            score += 0.10
        score = _clip01(score)
        pass_rule = bool(sector <= 0.0 or rel <= -0.02 or not above)
        gray = abs(sector) <= 0.01 or abs(rel + 0.02) <= 0.01

    confidence = abs(score - 0.5) * 2.0
    reason = (
        f"rev7 score={score:.2f}, sector7={sector:+.2%}, "
        f"rel7={rel:+.2%}, above_ma20={above}"
    )
    return RuleAssessment(score, pass_rule, confidence, gray, reason)


def fuse_rule_first(
    rule: RuleAssessment,
    llm: MarketConsistencyVerdict | PolicyContributionVerdict | None,
    *,
    low: float = 0.35,
    high: float = 0.65,
) -> FusionDecision:
    """Use rules outside gray zones and LLM only for ambiguous cases."""

    if not rule.gray_zone and rule.score >= high:
        return FusionDecision(rule.score, True, rule.confidence, 1.0, "rule_first", f"rule pass: {rule.reason}")
    if not rule.gray_zone and rule.score <= low:
        return FusionDecision(rule.score, False, rule.confidence, 0.0, "rule_first", f"rule block: {rule.reason}")
    if llm is None:
        return FusionDecision(rule.score, rule.pass_rule, rule.confidence, rule.score, "rule_first", f"gray rule without LLM: {rule.reason}")

    llm_score = _llm_score(llm)
    should = bool(llm.should_enter_memory and llm_score >= 0.5)
    return FusionDecision(
        llm_score,
        should,
        llm_score,
        llm_score if should else 0.0,
        "rule_first",
        f"gray rule reviewed by LLM: rule={rule.score:.2f}, llm={llm_score:.2f}; {llm.reason}",
    )


def fuse_parallel(
    rule: RuleAssessment,
    llm: MarketConsistencyVerdict | PolicyContributionVerdict,
    *,
    rule_weight: float = 0.6,
) -> FusionDecision:
    """Combine rule and LLM scores for every reviewed sample."""

    rw = max(0.0, min(1.0, rule_weight))
    lw = 1.0 - rw
    llm_score = _llm_score(llm)
    final = _clip01(rw * rule.score + lw * llm_score)
    should = bool(llm.should_enter_memory and final >= 0.5)
    return FusionDecision(
        final,
        should,
        final,
        final if should else 0.0,
        "parallel",
        f"parallel fusion: rule={rule.score:.2f}, llm={llm_score:.2f}, weight={rw:.2f}",
    )


def fuse_soft_constraint(
    rule: RuleAssessment,
    llm: MarketConsistencyVerdict | PolicyContributionVerdict,
    *,
    min_scale: float = 0.25,
) -> FusionDecision:
    """Keep rule as a hard prior and let LLM adjust memory-write strength."""

    llm_score = _llm_score(llm)
    if rule.pass_rule:
        scale = _clip01(0.5 * rule.score + 0.5 * llm_score)
        should = bool(llm.should_enter_memory and scale >= 0.35)
    else:
        scale = max(min_scale, llm_score * 0.5) if llm.should_enter_memory else 0.0
        should = bool(scale >= min_scale and llm_score >= 0.6)
    return FusionDecision(
        scale,
        should,
        scale,
        scale if should else 0.0,
        "soft_constraint",
        f"soft constraint: rule_pass={rule.pass_rule}, rule={rule.score:.2f}, llm={llm_score:.2f}",
    )


def fuse_attribution_scaled(
    rule: RuleAssessment,
    consistency: MarketConsistencyVerdict,
    contribution: PolicyContributionVerdict,
) -> FusionDecision:
    """Scale memory writes by semantic consistency and policy attribution."""

    score = _clip01(0.4 * rule.score + 0.3 * consistency.consistency + 0.3 * contribution.contribution)
    scale = min(consistency.consistency, contribution.contribution)
    should = bool(consistency.should_enter_memory and contribution.should_enter_memory and score >= 0.5)
    return FusionDecision(
        score,
        should,
        score,
        scale if should else 0.0,
        "attribution_scaled",
        (
            f"attribution scaled: rule={rule.score:.2f}, consistency={consistency.consistency:.2f}, "
            f"contribution={contribution.contribution:.2f}"
        ),
    )


def judge_market_consistency(llm, inp: PolicyReviewInput) -> MarketConsistencyVerdict | None:
    """Ask the LLM for semantic market consistency, not price prediction."""

    structured = bind_structured(llm, MarketConsistencyVerdict, "PolicyMarketConsistencyJudge")
    if structured is None:
        return None
    messages = [
        {"role": "system", "content": _CONSISTENCY_SYSTEM},
        {"role": "user", "content": _render_input(inp)},
    ]
    result = structured.invoke(messages)
    if isinstance(result, MarketConsistencyVerdict):
        return result
    return MarketConsistencyVerdict.model_validate(result) if result is not None else None


def judge_policy_contribution(llm, inp: PolicyReviewInput) -> PolicyContributionVerdict | None:
    """Ask the LLM to attribute observed market movement to the policy channel."""

    structured = bind_structured(llm, PolicyContributionVerdict, "PolicyContributionAttributionJudge")
    if structured is None:
        return None
    messages = [
        {"role": "system", "content": _ATTRIBUTION_SYSTEM},
        {"role": "user", "content": _render_input(inp)},
    ]
    result = structured.invoke(messages)
    if isinstance(result, PolicyContributionVerdict):
        return result
    return PolicyContributionVerdict.model_validate(result) if result is not None else None


def _llm_score(verdict: MarketConsistencyVerdict | PolicyContributionVerdict) -> float:
    if isinstance(verdict, MarketConsistencyVerdict):
        return _clip01(0.5 * verdict.consistency + 0.5 * verdict.updated_confidence)
    return _clip01(verdict.contribution)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _pct(value: float | None) -> str:
    return "NA" if value is None else f"{value:+.2%}"


def _render_input(inp: PolicyReviewInput) -> str:
    return (
        f"标的: {inp.ticker}\n"
        f"日期: {inp.trade_date}\n"
        f"行业: {inp.industry}\n\n"
        "## 政策信号\n"
        f"摘要: {inp.policy_summary}\n"
        f"Policy Reasoner 理由: {inp.policy_reason}\n"
        f"方向: {inp.policy_direction}\n"
        f"policy_adj: {inp.policy_adj:+.3f}\n"
        f"policy_confidence: {inp.policy_confidence:.3f}\n"
        f"expected_horizon: {inp.expected_horizon}\n\n"
        "## 已观察市场状态（不是未来价格）\n"
        f"过去7日行业收益: {_pct(inp.sector_ret_7d)}\n"
        f"过去7日相对沪深300收益: {_pct(inp.rel_ret_7d)}\n"
        f"是否在MA20上方: {inp.above_ma20}\n"
        f"7日成交量变化: {_pct(inp.volume_change_7d)}\n"
        f"7日换手变化: {_pct(inp.turnover_change_7d)}\n"
        f"20日波动率: {_pct(inp.volatility_20d)}\n"
        f"7日资金流: {inp.fund_flow_7d if inp.fund_flow_7d is not None else 'NA'}\n"
        f"宏观/替代解释: {inp.macro_context or 'NA'}\n"
    )


_CONSISTENCY_SYSTEM = (
    "你是 Policy Gate v2 的市场一致性复核器。你不能预测未来价格，不能输出 Buy/Sell，"
    "不能给仓位。你只能基于已经观察到的市场状态，判断市场表现是否符合政策语义。"
    "请区分：价格预测 与 语义一致性判断。输出 consistency、updated_confidence、"
    "should_enter_memory 和简短原因。"
)


_ATTRIBUTION_SYSTEM = (
    "你是 Policy Gate v2 的政策归因复核器。你不能预测未来价格，不能输出 Buy/Sell，"
    "不能给仓位。你的任务是判断当前行业/ETF市场变化中，有多少可能来自给定政策，"
    "而不是大盘、海外映射、风格轮动、业绩或流动性。输出 contribution、alternative_driver、"
    "should_enter_memory 和简短原因。"
)

