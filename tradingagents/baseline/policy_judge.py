"""Policy tradability judge for the MEAN_REVERT modulation arm.

The judge sees only the policy gate's PIT-safe ``brief_text`` plus deterministic
regime features. It must not see market/news analyst prose, and it never emits a
position. Its sole job is to decide whether the policy brief is tradeable enough
to add or subtract a bounded tilt from the fixed MEAN_REVERT base.
"""

from __future__ import annotations

import logging

from tradingagents.agents.utils.structured import bind_structured

from .schemas import PolicySignal, PolicyTradeVerdict, RegimeFeatures
from .strategy_lib import render_features

logger = logging.getLogger(__name__)

_STRUCTURED_ATTEMPTS = 3


def judge_policy_tradability(
    llm,
    ticker: str,
    trade_date: str,
    features: RegimeFeatures,
    policy_signal: PolicySignal,
    config,
) -> PolicyTradeVerdict:
    """Judge whether the policy brief deserves a bounded trade tilt."""
    if not policy_signal or not policy_signal.available or not policy_signal.brief_text:
        return _neutral("政策信号不可用；不调制 MEAN_REVERT 底仓。")
    if policy_signal.consumption_gate_enabled and not policy_signal.has_new_events:
        return _neutral("消费门：今日没有首次可见的新行业事件；历史政策仅作背景，不刷新交易调整。")

    system_message = (
        "你是一名 A 股政策可交易性判官。你的职责不是选策略、不是给仓位、也不是复述政策方向；"
        "你的唯一任务是判断下面这段 PIT-safe 政策简报对当前标的是否值得交易，并给出方向。\n\n"
        "核心判别：\n"
        "- 只有简报中“今日未消费的新行业事件”可以触发本次交易；历史政策背景不得单独触发。\n"
        "- 高 tradable：政策具体、急性、可落到本行业/标的，有明确时间窗口、资金/订单/监管量级或突发冲击。\n"
        "- 低 tradable：空泛支持、常规会议表态、例行风控规则、长期慢性产业支持、或每期都类似的常数喊话。\n"
        "- 显式纠错：刺激窗口里的例行风控/规范规则不是主信号，不能因为同处政策窗口就判成强利多/利空。\n"
        "- 区分急性事件与慢性支持：慢性支持可以解释背景，但除非出现新量级/新时点/新约束，否则 tradable 应低。\n"
        "- 如果政策方向不清、行业映射太泛、或只是背景噪声，direction 必须是 neutral，tradable 和 conviction 都应低。\n"
        "- expected_horizon 只能凭文本线索给 short/mid/long 档位，不要编具体天数：有生效日期、执行细则、"
        "强约束、全国/行业覆盖、多月政策周期延续的影响更偏 long；突发但短窗口的单条消息更偏 short。\n"
        "- material_update 判断今日新事件相对历史背景是否有实质增量。新增金额/量级、生效日期、"
        "覆盖范围、执行细则、强制约束、项目订单，或草案转正式实施时才为 True；"
        "重复表态、换机构重发、例行跟进或仅改写措辞必须为 False。\n"
        "- already_priced 是兼容旧数据的反向字段，必须等于 not material_update。\n"
        "- already_priced 不是价格判断；你看不到行情和新闻，不能因为猜测市场可能已消化而设 True。\n"
        "- 你只能使用给定的政策简报和 regime 数字；不要引入新闻、行情叙事或外部常识。\n"
        + config.language_instruction()
    )
    user_message = (
        f"标的：{ticker}    决策日：{trade_date}\n\n"
        f"## Regime 特征（PIT-safe，仅用于识别当前交易环境，不提供新闻）\n{render_features(features)}\n\n"
        f"## 政策简报（evaluate_policy.brief_text，PIT-safe）\n{policy_signal.brief_text}\n\n"
        "请仅综合今日新事件，输出是否值得交易、方向、置信度、expected_horizon、"
        "material_update、already_priced 和简短理由。"
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    verdict = _invoke_structured(llm, messages)
    if verdict is not None:
        return verdict.model_copy(
            update={"already_priced": not verdict.material_update}
        )

    logger.warning("PolicyTradabilityJudge: structured output unavailable after %d attempts; neutral fallback",
                   _STRUCTURED_ATTEMPTS)
    return _neutral("政策可交易性判官结构化输出失败；回退为不调制。")


def _invoke_structured(llm, messages):
    structured_llm = bind_structured(llm, PolicyTradeVerdict, "PolicyTradabilityJudge")
    if structured_llm is None:
        return None
    for attempt in range(1, _STRUCTURED_ATTEMPTS + 1):
        try:
            result = structured_llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PolicyTradabilityJudge: structured attempt %d/%d errored: %s",
                           attempt, _STRUCTURED_ATTEMPTS, exc)
            continue
        if isinstance(result, PolicyTradeVerdict):
            return result
        if result is not None:
            try:
                return PolicyTradeVerdict.model_validate(result)
            except Exception:  # noqa: BLE001
                pass
    return None


def _neutral(reason: str) -> PolicyTradeVerdict:
    return PolicyTradeVerdict(
        tradable=0.0,
        direction="neutral",
        conviction=0.0,
        expected_horizon="mid",
        already_priced=True,
        material_update=False,
        rationale=reason,
    )
