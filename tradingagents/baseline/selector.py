"""StrategySelector — the agent that picks one strategy archetype per period.

This is the only LLM in the position-sizing path of the selection architecture.
It does **not** generate a signal or a size; it performs a *contextual
classification*: given the deterministic regime features + the Market / News /
Policy agents' reads, which of the fixed strategy archetypes fits the regime
we're entering? The chosen archetype then emits the position deterministically.

Policy is the load-bearing, A-share-specific input: the policy environment maps
to a *regime* (strong fresh tailwind → trend; reversal/conflict → defensive;
turn-negative → cash), so policy drives the selection even though its *direction*
is almost always bullish — the value is in state/timing, not buy/sell.

The ``use_policy=False`` path omits the policy block entirely — that's the
ablation arm that isolates the policy gate's contribution.

Robustness mirrors the calibrators: structured output can intermittently return
None on a thinking model, so we retry, then fall back to the standard ``TREND``
archetype with low confidence (a safe, neutral default).
"""

from __future__ import annotations

import logging

from tradingagents.agents.utils.structured import bind_structured

from .schemas import RegimeFeatures, SelectorVerdict, StrategyChoice, StrategyOutput
from .strategy_lib import render_candidates, render_features

logger = logging.getLogger(__name__)

_STRUCTURED_ATTEMPTS = 3


def select_strategy(
    llm,
    ticker: str,
    trade_date: str,
    features: RegimeFeatures,
    candidates: dict[StrategyChoice, StrategyOutput],
    market_report: str,
    news_report: str,
    policy_signal,
    config,
) -> SelectorVerdict:
    """Pick one strategy archetype for ``ticker`` on ``trade_date``."""
    use_policy = bool(policy_signal is not None and policy_signal.available and policy_signal.brief_text)
    if use_policy:
        policy_block = (
            "## 政策面（门控前置，point-in-time）\n"
            f"行业={policy_signal.industry} 状态={policy_signal.state}\n"
            f"{policy_signal.brief_text}\n"
        )
        policy_clause = (
            "- **政策环境是 regime 的核心驱动**：强而新的政策顺风 + 价格确认 → 趋势档（TREND_FAST/TREND）；"
            "政策刚转空 / 强力利空 + 价格直线阴跌 → CASH；政策反转观察但价格未确认 → 维持 MEAN_REVERT 观望、不要追趋势。"
            "注意政策方向常年偏多，**别只看方向，要看状态、强度与时效**。\n"
        )
    else:
        policy_block = "## 政策面\n（本臂为消融实验：不提供政策信息。）\n"
        policy_clause = ""

    system_message = (
        f"你是一名 A 股策略选择 agent。你的职责**不是**自己判断买卖或仓位，而是从下面固定的策略菜单中"
        f"**选出最适配当前市场 regime 的一个策略**。被选中的策略会按其确定性规则自动给出仓位。\n\n"
        "## 策略菜单（每个都有当前仓位读数）\n"
        f"{render_candidates(candidates)}\n\n"
        "## 选择原则（菜单只有 4 个，没有『折中半仓』选项——判断出 regime 就果断承诺，不要骑墙）\n"
        "- **震荡市是默认**：无趋势、MA20 反复穿越、动量近零 → MEAN_REVERT。识别出震荡就承诺它，别因为『不确定』而犹豫。\n"
        "- **确认的干净趋势**（价格站上 MA60、穿越少、MA20 斜率强、动量持续同向）→ TREND_FAST / TREND。\n"
        "- **低穿越的直线下跌**（价格跌破 MA60、穿越少、稳定阴跌、没有像样反弹）→ CASH 空仓。\n"
        "- ⚠️ **高穿越的『震荡式下跌』仍用 MEAN_REVERT 抄反弹**——频繁穿越=有反弹可吃，不要一看到深度回撤就 CASH 踏空反弹。CASH 只留给真正的直线阴跌。\n"
        f"{policy_clause}"
        "- 市场面/新闻面提供语境佐证，但最终只输出**一个**策略代号、置信度与理由。\n"
        + config.language_instruction()
    )

    user_message = (
        f"标的：{ticker}    决策日：{trade_date}\n\n"
        f"## Regime 特征（确定性，已计算）\n{render_features(features)}\n\n"
        f"## 市场面（技术分析报告）\n{market_report}\n\n"
        f"## 新闻面（新闻分析报告）\n{news_report}\n\n"
        f"{policy_block}\n"
        "请基于以上，从菜单中选出最适配当前 regime 的单个策略。"
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    verdict = _invoke_structured(llm, messages)
    if verdict is not None:
        return verdict

    logger.warning("StrategySelector: structured output unavailable after %d attempts; defaulting to TREND",
                   _STRUCTURED_ATTEMPTS)
    return SelectorVerdict(
        strategy=StrategyChoice.TREND,
        confidence=0.2,
        rationale="（选择器结构化输出失败，回退到标准趋势档 TREND 作为安全默认。）",
    )


def _invoke_structured(llm, messages):
    structured_llm = bind_structured(llm, SelectorVerdict, "StrategySelector")
    if structured_llm is None:
        return None
    for attempt in range(1, _STRUCTURED_ATTEMPTS + 1):
        try:
            result = structured_llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("StrategySelector: structured attempt %d/%d errored: %s", attempt, _STRUCTURED_ATTEMPTS, exc)
            continue
        if isinstance(result, SelectorVerdict):
            return result
        if result is not None:
            try:
                return SelectorVerdict.model_validate(result)
            except Exception:  # noqa: BLE001 — malformed, retry
                pass
    return None
