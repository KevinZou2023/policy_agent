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
from typing import Optional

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
    # Human-readable brief that actually goes into the trader's prompt.
    brief_text: Optional[str] = None
