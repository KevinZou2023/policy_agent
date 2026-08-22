"""Policy tradability judge for the MEAN_REVERT modulation arm.

The judge sees only the policy gate's PIT-safe ``brief_text`` plus deterministic
regime features. It must not see market/news analyst prose, and it never emits a
position. Its sole job is to decide whether the policy brief is tradeable enough
to add or subtract a bounded tilt from the fixed MEAN_REVERT base.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone

from tradingagents import storage
from tradingagents.agents.utils.structured import bind_structured

from .schemas import PolicySignal, PolicyTradeVerdict, RegimeFeatures
from .strategy_lib import render_features

logger = logging.getLogger(__name__)

_STRUCTURED_ATTEMPTS = 3
_CACHE_COLLECTION = "policy_judge_cache"
_CACHE_SCHEMA_VERSION = "policy-materiality-v3"
MATERIALITY_TYPE_WEIGHTS = {
    "new_policy": 1.0,
    "material_update": 1.0,
    "implementation_followup": 0.75,
    "reaffirmation": 0.50,
    "duplicate": 0.0,
}


def calibrated_materiality_score(verdict: PolicyTradeVerdict) -> float:
    """Map the LLM's update type to an auditable soft execution weight."""

    return MATERIALITY_TYPE_WEIGHTS.get(verdict.update_type, 0.0)


def _cache_enabled(config) -> bool:
    configured = getattr(config, "policy_judge_cache_enabled", None)
    if configured is not None:
        return bool(configured)
    return os.getenv("POLICY_JUDGE_CACHE_ENABLED", "1") != "0"


def _cache_key(messages, config) -> str:
    payload = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "provider": getattr(config, "llm_provider", ""),
        "model": getattr(config, "trader_model", ""),
        "messages": messages,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_cached_verdict(cache_key: str) -> PolicyTradeVerdict | None:
    try:
        row = storage.docs().get(_CACHE_COLLECTION, cache_key)
        if row and row.get("schema_version") == _CACHE_SCHEMA_VERSION:
            return PolicyTradeVerdict.model_validate(row.get("verdict") or {})
    except Exception as exc:  # noqa: BLE001
        logger.debug("PolicyTradabilityJudge cache read failed: %s", exc)
    return None


def _store_cached_verdict(cache_key: str, verdict: PolicyTradeVerdict, config) -> None:
    try:
        docs = storage.docs()
        row = {
            "_id": cache_key,
            "schema_version": _CACHE_SCHEMA_VERSION,
            "provider": getattr(config, "llm_provider", ""),
            "model": getattr(config, "trader_model", ""),
            "verdict": verdict.model_dump(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if docs.get(_CACHE_COLLECTION, cache_key) is None:
            docs.insert(_CACHE_COLLECTION, row)
        else:
            docs.update(_CACHE_COLLECTION, cache_key, row)
    except Exception as exc:  # noqa: BLE001
        logger.debug("PolicyTradabilityJudge cache write failed: %s", exc)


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
        "- update_type 五选一：new_policy / material_update / implementation_followup / reaffirmation / duplicate。\n"
        "- materiality_score 是连续增量权重：全新/实质更新通常0.75~1，执行跟进0.4~0.75，"
        "官方重申0.1~0.4，纯重复为0。不要因为行情强弱改变该分数。\n"
        "- already_priced 是兼容旧数据字段，仅 duplicate=True；material_update 仅当"
        " update_type 属于 new_policy/material_update 时为 True。\n"
        "- already_priced 不是价格判断；你看不到行情和新闻，不能因为猜测市场可能已消化而设 True。\n"
        "- 你只能使用给定的政策简报和 regime 数字；不要引入新闻、行情叙事或外部常识。\n"
        + config.language_instruction()
    )
    user_message = (
        f"标的：{ticker}    决策日：{trade_date}\n\n"
        f"## Regime 特征（PIT-safe，仅用于识别当前交易环境，不提供新闻）\n{render_features(features)}\n\n"
        f"## 政策简报（evaluate_policy.brief_text，PIT-safe）\n{policy_signal.brief_text}\n\n"
        "请仅综合今日新事件，输出是否值得交易、方向、置信度、expected_horizon、"
        "update_type、materiality_score、material_update、already_priced 和简短理由。"
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    cache_key = _cache_key(messages, config)
    if _cache_enabled(config):
        cached = _load_cached_verdict(cache_key)
        if cached is not None:
            return cached

    verdict = _invoke_structured(llm, messages)
    if verdict is not None:
        score = max(0.0, min(1.0, float(verdict.materiality_score)))
        if verdict.update_type == "duplicate":
            score = 0.0
        normalized = verdict.model_copy(
            update={
                "materiality_score": score,
                "material_update": verdict.update_type
                in {"new_policy", "material_update"},
                "already_priced": verdict.update_type == "duplicate",
            }
        )
        if _cache_enabled(config):
            _store_cached_verdict(cache_key, normalized, config)
        return normalized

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
        update_type="duplicate",
        materiality_score=0.0,
        rationale=reason,
    )
