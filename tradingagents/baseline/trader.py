"""Baseline Trader — synthesize market + news + policy into one decision.

The trader reads the three reports and emits a typed :class:`BaselineDecision`
(action / target_position / confidence / reasoning). Unlike the framework's
trader (which renders to markdown via ``invoke_structured_or_freetext``), we
need the *typed object* back so the runner can persist target_position and
confidence as first-class fields, so we invoke the structured LLM directly.

Robustness note: the trader model is typically a DeepSeek thinking model with
``supports_tool_choice=False`` (see ``llm_clients.capabilities``). Structured
output binds the schema as a tool but can't force the call, so a reasoning model
occasionally answers in prose and langchain returns ``None`` (~1 in 6-10 calls
observed). We keep ``function_calling`` (it ships the field *descriptions* as
the tool schema — those descriptions are our output instructions) and absorb the
intermittent ``None`` with a few retries; three consecutive misses are rare
(<1%). Only then do we drop to a free-text fallback (JSON-in-prose extraction,
then a last-ditch keyword grep flagged by a low confidence).
"""

from __future__ import annotations

import json
import logging
import re

from tradingagents.agents.utils.structured import bind_structured

from .base_signal import render_base_signal
from .schemas import BaselineAction, BaselineDecision, BaseSignal, CalibrationSignal

logger = logging.getLogger(__name__)

_STRUCTURED_ATTEMPTS = 3


def decide(llm, ticker, trade_date, market_report, news_report, policy_signal, config) -> BaselineDecision:
    """Return the baseline trader's :class:`BaselineDecision`."""
    if policy_signal is not None and policy_signal.available and policy_signal.brief_text:
        policy_block = (
            "## 政策面（门控前置，point-in-time，客观信息供你权衡）\n"
            f"{policy_signal.brief_text}\n"
        )
    else:
        policy_block = "## 政策面\n（本标的无可用行业政策记忆，本次仅依据市场面与新闻面决策。）\n"

    system_message = (
        "你是一名 A 股交易决策 agent。下面给你三份输入：【市场面】技术分析、【新闻面】新闻分析、"
        "【政策面】行业政策门控简报。请综合三者做出交易决策，不要只看价格。\n"
        "原则：政策方向往往领先于价格，是判断中长期仓位的重要信号；但仍需结合价格趋势确认时点。"
        "三块若相互矛盾，在理由中说明你如何取舍。\n"
        "输出字段：action（BUY/HOLD/SELL）、target_position（0~1 目标仓位）、"
        "confidence（0~1 置信度）、reasoning（理由，须分别点到市场面/新闻面/政策面）。"
        + config.language_instruction()
    )
    user_message = (
        f"标的：{ticker}    决策日：{trade_date}\n\n"
        f"## 市场面（技术分析）\n{market_report}\n\n"
        f"## 新闻面（新闻分析）\n{news_report}\n\n"
        f"{policy_block}\n"
        "请基于以上三份输入，给出本次交易决策。"
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    decision = _invoke_structured(llm, messages)
    if decision is not None:
        return decision

    logger.warning("BaselineTrader: structured output unavailable after %d attempts; using free-text fallback", _STRUCTURED_ATTEMPTS)
    free_text = llm.invoke(messages).content
    return _parse_fallback(free_text)


def _fmt_calibration(cal: CalibrationSignal) -> str:
    """One bullet describing a dimension's calibration for the trader prompt."""
    label = {"market": "市场面", "news": "新闻面", "policy": "政策面"}.get(cal.dimension, cal.dimension)
    if not cal.available:
        return f"- 【{label}】不可用（{cal.reasoning or '无相关信息'}）——不参与本次校准。"
    lean = "支持加仓" if cal.signal > 0.05 else ("支持减仓/防守" if cal.signal < -0.05 else "中性")
    return (
        f"- 【{label}】signal={cal.signal:+.2f}（{lean}），confidence={cal.confidence:.2f}\n"
        f"    理由：{cal.reasoning}"
    )


def decide_calibrated(
    llm,
    ticker: str,
    trade_date: str,
    base: BaseSignal,
    calibrations: list[CalibrationSignal],
    config,
) -> BaselineDecision:
    """Calibration-architecture trader.

    The technical MA-trend rule gives a ``base_position``; the News / Market /
    Policy agents each return a calibration *relative to that base* (``signal`` ∈
    [-1, +1], confidence). The trader weighs the base against the three
    calibrations **itself** — no hard-coded weights — and emits the final size.
    """
    base_block = render_base_signal(base)
    calib_block = "\n".join(_fmt_calibration(c) for c in calibrations) or "（无校准意见）"

    system_message = (
        "你是一名 A 股交易决策 agent，采用『传统策略给基准仓位 + 多 agent 校准』的框架。\n"
        "【技术 base】是一条 MA 趋势规则给出的基准仓位（base_position，0~1），它是你的**锚点**。\n"
        "【校准意见】是市场面/新闻面/政策面三个 agent 各自给出的、**相对 base 的修正**：signal>0 主张比 base "
        "更激进做多、signal<0 主张更防守减仓、≈0 中性；每条带 confidence。\n\n"
        "你的任务：在 base_position 的基础上，综合三份校准，**自行权衡**得出最终目标仓位——\n"
        "- 不要机械地把三个 signal 等权相加；按情境判断哪一维更可信、更该听（例如政策强烈转空且新闻印证时，"
        "即便价格趋势 base 偏多也应明显下调仓位；多份高 confidence 校准一致时修正幅度应更大）。\n"
        "- 校准整体偏中性 / 低 confidence 时，最终仓位应贴近 base_position。\n"
        "- 三者矛盾时，在理由中说明你如何取舍，并相应降低 confidence。\n"
        "- final target_position 仍须与 action 自洽：明显低于 base→SELL，明显高于 base→BUY，基本维持 base→HOLD。\n"
        "输出字段：action（BUY/HOLD/SELL）、target_position（0~1 最终目标仓位）、confidence（0~1）、"
        "reasoning（理由，须说明你如何从 base 出发、采纳/否决了哪些校准）。"
        + config.language_instruction()
    )
    user_message = (
        f"标的：{ticker}    决策日：{trade_date}\n\n"
        f"## 技术 base（趋势锚点）\n{base_block}\n\n"
        f"## 三份校准意见（相对 base 的修正）\n{calib_block}\n\n"
        "请从 base_position 出发，综合校准，给出最终交易决策。"
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    decision = _invoke_structured(llm, messages)
    if decision is not None:
        return decision

    logger.warning("CalibratedTrader: structured output unavailable after %d attempts; free-text fallback",
                   _STRUCTURED_ATTEMPTS)
    free_text = llm.invoke(messages).content
    return _parse_fallback(free_text)


def _invoke_structured(llm, messages):
    """Invoke the schema-bound LLM, retrying past intermittent ``None``.

    Returns a validated :class:`BaselineDecision` or ``None`` if every attempt
    failed (the model never called the bound tool / returned malformed output).
    """
    structured_llm = bind_structured(llm, BaselineDecision, "BaselineTrader")
    if structured_llm is None:  # provider has no structured-output support at all
        return None
    for attempt in range(1, _STRUCTURED_ATTEMPTS + 1):
        try:
            result = structured_llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("BaselineTrader: structured attempt %d/%d errored: %s", attempt, _STRUCTURED_ATTEMPTS, exc)
            continue
        if isinstance(result, BaselineDecision):
            return result
        if result is not None:
            try:
                return BaselineDecision.model_validate(result)
            except Exception:  # noqa: BLE001 — malformed dict, retry
                pass
        logger.info("BaselineTrader: structured attempt %d/%d returned no decision; retrying", attempt, _STRUCTURED_ATTEMPTS)
    return None


_ACTION_RE = re.compile(r"\b(BUY|SELL|HOLD)\b", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\"action\"[^{}]*\}", re.DOTALL)


def _parse_fallback(text: str) -> BaselineDecision:
    """Best-effort recovery when structured output is unavailable.

    First tries to pull a JSON object out of the prose (reasoning models often
    emit one anyway) so all four fields survive; only if that fails does it grep
    the first BUY/SELL/HOLD token and synthesize a cautious, low-confidence
    decision — keeping the raw text as the reasoning so nothing is lost.
    """
    text = text or ""

    json_match = _JSON_OBJ_RE.search(text)
    if json_match:
        try:
            return BaselineDecision.model_validate(json.loads(json_match.group(0)))
        except Exception:  # noqa: BLE001 — malformed; fall through to grep
            pass

    match = _ACTION_RE.search(text)
    action = BaselineAction(match.group(1).upper()) if match else BaselineAction.HOLD
    target = {BaselineAction.BUY: 0.6, BaselineAction.HOLD: 0.3, BaselineAction.SELL: 0.0}[action]
    return BaselineDecision(
        action=action,
        target_position=target,
        confidence=0.3,  # low — this is a degraded path
        reasoning=(text or "（结构化输出失败，未取得理由）")[:600],
    )
