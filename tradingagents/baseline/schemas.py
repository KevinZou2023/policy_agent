"""Structured outputs for the baseline pipeline.

``BaselineDecision`` is the trader's typed output — the four things the user
asked for: action / target position / confidence / reasoning. We keep our own
3-tier action enum (BUY/HOLD/SELL) rather than reusing the framework's 5-tier
``PortfolioRating`` because the baseline trader's job is a simple directional
call, and the explicit ``target_position`` already carries the sizing nuance
that Overweight/Underweight encode in the full pipeline.

``PolicySignal`` is the front-positioned policy gate's result, passed to the
trader as its third input. It carries both the human-readable ``brief_text``
(what the LLM reads) and the structured state/multiplier (what we persist for
attribution in the comparison runs).
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class BaselineAction(str, Enum):
    """3-tier transaction direction produced by the baseline trader."""

    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"


# Map the baseline's 3-tier action onto the framework's 5-tier rating spelling
# so the persisted ``rating`` field plugs straight into ``RollingDecision``'s
# weight_map and the existing comparison scripts (which read ``rating``).
ACTION_TO_RATING: dict[str, str] = {
    "BUY": "Buy",
    "HOLD": "Hold",
    "SELL": "Sell",
}


class BaselineDecision(BaseModel):
    """The baseline trader's structured decision.

    Field descriptions double as the model's output instructions (the
    provider's structured-output mode surfaces them), so the prompt body can
    focus on context rather than format.
    """

    action: BaselineAction = Field(
        description="交易方向，严格三选一：BUY / HOLD / SELL。",
    )
    target_position: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "目标仓位，0.0~1.0 的小数（0=空仓，1=满仓）。必须与 action 自洽："
            "SELL 应接近 0，HOLD 维持中性偏低，BUY 取较高仓位。置信度越低，仓位越靠近中性。"
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "对本次决策的置信度，0.0~1.0。市场面/新闻面/政策面三者越一致、信号越强，置信度越高；"
            "互相矛盾或证据薄弱时应调低。"
        ),
    )
    reasoning: str = Field(
        description=(
            "决策理由，2~4 句中文。必须分别点到【市场面】【新闻面】【政策面】三块各自如何影响结论；"
            "若三者有冲突，说明你如何取舍。"
        ),
    )

    @property
    def rating(self) -> str:
        """5-tier-compatible rating spelling for backtest / persistence."""
        return ACTION_TO_RATING[self.action.value]


def render_baseline_decision(decision: BaselineDecision) -> str:
    """Render a decision to markdown.

    The trailing ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`` line keeps
    the baseline's raw output greppable by the same ``rating_extractor`` the
    rest of the system uses, even though the runner persists ``rating``
    directly from :pyattr:`BaselineDecision.rating`.
    """
    return "\n".join(
        [
            f"**Action**: {decision.action.value}",
            "",
            f"**Target Position**: {decision.target_position:.2f}",
            "",
            f"**Confidence**: {decision.confidence:.2f}",
            "",
            f"**Reasoning**: {decision.reasoning}",
            "",
            f"FINAL TRANSACTION PROPOSAL: **{decision.action.value}**",
        ]
    )


class BaseSignal(BaseModel):
    """Deterministic MA-trend base — the "传统策略" the agents calibrate around.

    Computed **without an LLM** from the close series up to (and including)
    ``trade_date`` (PIT-safe). ``base_position`` is the position a plain MA-trend
    rule would take; the three calibration agents then nudge it up or down and
    the trader produces the final size.

    ``base_signal`` ∈ [-1, +1] is a smooth trend strength: ``+1`` ≈ price a full
    ``signal_scale`` (default 5%) above the MA, ``-1`` ≈ a full scale below, ``0``
    sitting exactly on it. ``base_position`` = ``0.5 * (base_signal + 1)`` maps
    that onto [0, 1] — neutral 0.5 at the line, leaning long above, light below.
    When the window is too short / data is missing, ``available=False`` and the
    base degrades to neutral 0.5 (the trader is told the base is unavailable).
    """

    available: bool = False
    close: Optional[float] = None
    ma: Optional[float] = None
    ma_window: int = 20
    gap_pct: Optional[float] = None     # (close - ma) / ma
    base_signal: float = 0.0            # [-1, +1] trend strength
    base_position: float = 0.5          # [0, 1] position a pure MA-trend rule takes
    n_bars: int = 0                     # close bars actually used
    note: Optional[str] = None          # why unavailable, when it is


class CalibrationVerdict(BaseModel):
    """One calibration agent's structured output (the LLM-bound schema).

    Field descriptions double as the model's output instructions, same pattern
    as :class:`BaselineDecision`.
    """

    signal: float = Field(
        ge=-1.0,
        le=1.0,
        description=(
            "相对【技术 base 仓位】的校准方向与强度，-1~+1。"
            "+1 = 本维度强烈支持比 base 更激进做多（加仓）；"
            "-1 = 强烈支持比 base 更防守（减仓/规避）；0 = 中性、不改变 base。"
            "注意：这是对趋势 base 的『修正量』，不是独立的买卖方向判断。"
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "本维度判断的置信度，0~1。证据明确且强→高；信息模糊、缺数据或为宽基/无相关事件→低。"
        ),
    )
    reasoning: str = Field(
        description="2~3 句中文，给出本维度支持加仓 / 减仓 / 中性的具体依据（引数字或事件）。",
    )


class CalibrationSignal(BaseModel):
    """A :class:`CalibrationVerdict` tagged with its dimension + availability.

    ``available=False`` (signal 0 / confidence 0) means the dimension had nothing
    to say — e.g. the policy gate has no industry mapping for a broad-index ETF.
    The trader treats it as a no-op rather than a neutral vote.
    """

    dimension: str = ""                 # "market" / "news" / "policy"
    available: bool = True
    signal: float = 0.0
    confidence: float = 0.0
    reasoning: str = ""

    @classmethod
    def from_verdict(cls, dimension: str, verdict: "CalibrationVerdict") -> "CalibrationSignal":
        return cls(
            dimension=dimension,
            available=True,
            signal=verdict.signal,
            confidence=verdict.confidence,
            reasoning=verdict.reasoning,
        )

    @classmethod
    def unavailable(cls, dimension: str, reason: str = "") -> "CalibrationSignal":
        return cls(dimension=dimension, available=False, signal=0.0, confidence=0.0, reasoning=reason)


class StrategyChoice(str, Enum):
    """The fixed, a-priori strategy menu the selector picks from (hard select).

    Deliberately small + discrete so the agent's job is a *contextual
    classification* (which regime are we in → which archetype fits), not freeform
    signal generation. Each maps to a deterministic, PIT-safe rule in
    ``strategy_lib`` that emits a target position on its own.
    """

    TREND_FAST = "TREND_FAST"      # MA10 binary 0/1 — aggressive trend, early but whippy
    TREND = "TREND"                # MA20 binary 0/1 — standard trend
    DEFENSIVE = "DEFENSIVE"        # MA60, half size — slow, conservative, fewer whipsaws
    MEAN_REVERT = "MEAN_REVERT"    # fade extremes — wins in range-bound chop
    CASH = "CASH"                  # flat / risk-off — capital preservation


# One-line descriptions surfaced to the selector so the menu is self-documenting.
STRATEGY_MENU: dict[str, str] = {
    "TREND_FAST": "激进趋势：价格站上 MA10 满仓、跌破空仓。反应快、能早进早出，但震荡市易被反复打脸。适合强趋势/突破启动。",
    "TREND": "标准趋势：价格站上 MA20 满仓、跌破空仓。趋势市的稳健默认档。",
    "DEFENSIVE": "防御：价格站上 MA60 才半仓、否则空仓。滞后但稳，回撤小。适合不确定/政策观察期。",
    "MEAN_REVERT": "均值回归：价格远低于均线时加仓抄、远高于时减仓。适合无趋势的箱体震荡，与趋势策略相反。",
    "CASH": "空仓：完全规避。适合崩盘、强政策转空、或多重风险共振时的资本保全。",
}


class StrategyOutput(BaseModel):
    """What one deterministic strategy archetype proposes for this date."""

    name: str
    target_position: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class RegimeFeatures(BaseModel):
    """Deterministic, PIT-safe market-regime features (no LLM).

    Fed to the selector as structured context so its choice is grounded in
    numbers (classification), and logged for attribution.
    """

    available: bool = False
    close: Optional[float] = None
    ma10: Optional[float] = None
    ma20: Optional[float] = None
    ma60: Optional[float] = None
    gap_ma20: Optional[float] = None       # (close - ma20) / ma20
    ma20_slope: Optional[float] = None     # 20-bar slope of MA20, fractional
    above_ma20: Optional[bool] = None
    above_ma60: Optional[bool] = None
    ret_20: Optional[float] = None         # 20-bar momentum
    vol_20: Optional[float] = None         # stdev of daily returns, 20 bars
    vol_regime: Optional[float] = None     # vol_20 / median rolling vol (>1 = high vol)
    drawdown: Optional[float] = None       # from rolling peak-to-date
    rsi_14: Optional[float] = None
    ma20_crossings: Optional[int] = None   # # of MA20 sign-flips in last 40 bars (chop/whipsaw)
    range_ratio: Optional[float] = None    # (max-min)/mean over 20 bars
    n_bars: int = 0
    note: Optional[str] = None


class SelectorVerdict(BaseModel):
    """The strategy selector's structured choice (the LLM-bound schema)."""

    strategy: StrategyChoice = Field(
        description=(
            "从策略菜单中**严格选择一个**最适配当前 regime 的策略代号："
            "TREND_FAST / TREND / DEFENSIVE / MEAN_REVERT / CASH。"
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="对本次选择的置信度，0~1。regime 特征、市场/新闻/政策三方越一致，置信度越高；信号矛盾时调低。",
    )
    rationale: str = Field(
        description=(
            "2~4 句中文，说明为何选这个策略：必须点到 regime 特征（趋势/波动/震荡度）"
            "以及市场面/新闻面/政策面各自如何影响判断，尤其政策环境如何左右 regime。"
        ),
    )


class PolicyTradeVerdict(BaseModel):
    """Policy-only verdict for whether a policy brief deserves a trade tilt.

    This is intentionally narrower than the strategy selector: the LLM does not
    pick a strategy or a position. It only judges whether the policy brief is
    acute, concrete and tradeable enough to modulate a fixed MEAN_REVERT base.
    Field descriptions double as structured-output instructions.
    """

    tradable: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "这条政策信号是否值得交易，0~1。高分=具体、急性、有明确受益/受损行业、有量级或时间窗口；"
            "低分=空泛表态、例行风控、慢性支持、常数喊话或与本标的交易节奏无关。"
        ),
    )
    direction: Literal["long", "short", "neutral"] = Field(
        description=(
            "只判断政策对本标的的可交易方向：long=政策可交易地利多；short=政策可交易地利空；"
            "neutral=不可交易、方向不清或只是慢性背景。"
        ),
    )
    conviction: float = Field(
        ge=0.0,
        le=1.0,
        description="对 direction 与 tradable 判断的置信度，0~1。证据越具体、越贴近当前日期和行业，置信度越高。",
    )
    expected_horizon: Literal["short", "mid", "long"] = Field(
        default="mid",
        description=(
            "只凭政策文本判断这类可交易影响通常持续多久的档位，不要编具体天数："
            "short=单日/数日急性脉冲或短窗口执行；mid=有明确措施但兑现窗口约一周；"
            "long=有生效日期、执行细则、约束力强、全国/行业覆盖或多月政策周期延续。"
        ),
    )
    already_priced: bool = Field(
        default=False,
        description=(
            "兼容旧数据的冗余标记，必须等于 not material_update。"
            "这不是价格判断，不能因为行情可能已涨而设 True。"
        ),
    )
    material_update: bool = Field(
        default=True,
        description=(
            "今日新事件相对历史政策是否包含可验证的实质增量。只有新增金额/量级、生效日期、"
            "覆盖范围、执行细则、强制约束、项目订单，或草案转正式实施时为 True；"
            "换机构重发、重复表态、例行跟进、仅改写措辞时为 False。"
        ),
    )
    update_type: Literal[
        "new_policy",
        "material_update",
        "implementation_followup",
        "reaffirmation",
        "duplicate",
    ] = Field(
        default="new_policy",
        description=(
            "今日新事件相对历史背景的增量类型：全新政策、实质更新、执行跟进、"
            "官方重申或纯重复。"
        ),
    )
    materiality_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "信息增量权重，0~1。new_policy/material_update 通常 0.75~1；"
            "implementation_followup 通常 0.4~0.75；reaffirmation 通常 0.1~0.4；"
            "duplicate 为 0。该分数控制写入强度，不是价格预测。"
        ),
    )
    rationale: str = Field(
        description="2~4 句中文，说明为什么这条政策可交易/不可交易，并点明急性事件、慢性支持或例行噪声的区分。",
    )


class PolicySignal(BaseModel):
    """Front-positioned policy gate result handed to the trader.

    ``available`` is False (and the rest None) whenever the gate can't speak to
    this instrument — package missing, events file missing, or no A-share
    industry mapping. In that case the trader runs on market + news only, and
    the baseline degrades to a pure Market+News agent (which is exactly the
    ``use_policy=False`` ablation arm).
    """

    available: bool = False
    industry: Optional[str] = None
    state: Optional[str] = None
    long_bias: Optional[float] = None
    mid_bias: Optional[float] = None
    short_bias: Optional[float] = None
    state_confidence: Optional[float] = None
    # From a neutral judge() probe — logged for attribution, NOT injected into
    # the trader prompt (the prompt gets the objective brief_text only, to
    # match the validated Plan-B injection).
    confidence_multiplier: Optional[float] = None
    gate_reason: Optional[str] = None
    # Deterministic event-consumption gate. Historical events can remain in the
    # brief as context, but only IDs first visible since the previous trading
    # decision may justify a new adjustment.
    consumption_gate_enabled: bool = True
    previous_decision_date: Optional[str] = None
    new_event_ids: list[str] = Field(default_factory=list)
    new_source_doc_ids: list[str] = Field(default_factory=list)
    # Human-readable brief that actually goes into the trader's prompt.
    brief_text: Optional[str] = None

    @property
    def has_new_events(self) -> bool:
        return bool(self.new_event_ids)
