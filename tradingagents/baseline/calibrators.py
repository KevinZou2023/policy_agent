"""Calibration agents — News / Market / Policy nudge the MA-trend base.

Each agent answers one question: *does my dimension support being more, less, or
equally exposed than the technical base position?* It returns a
:class:`CalibrationSignal` (``signal`` ∈ [-1, +1] relative to base, confidence,
reasoning) — **not** an independent BUY/SELL call. The trader then weighs the
base against the three calibrations.

Data prefetch mirrors the linear baseline's analysts (single deterministic,
PIT-safe fetch → one LLM call), reusing the exact same dataflow helpers. We keep
``analyze_market`` / ``analyze_news`` untouched (they're the comparison arm) and
re-fetch here so this calibration path is fully additive.

Robustness: same structured-output story as the trader (DeepSeek thinking models
can't be *forced* to call the bound tool, so ~1 in 6-10 calls returns None). We
retry a few times and, only on total failure, fall back to a neutral
``signal=0`` calibration flagged with low confidence — a calibrator that can't
speak must not move the base.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from tradingagents.agents.utils.agent_utils import get_global_news, get_news
from tradingagents.agents.utils.core_stock_tools import get_stock_data
from tradingagents.agents.utils.structured import bind_structured
from tradingagents.agents.utils.technical_indicators_tools import get_indicators

from .base_signal import render_base_signal
from .schemas import BaseSignal, CalibrationSignal, CalibrationVerdict, PolicySignal

logger = logging.getLogger(__name__)

_STRUCTURED_ATTEMPTS = 3


def _lookback(trade_date: str, days: int) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=days)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Shared calibration call
# ---------------------------------------------------------------------------


def _calibrate(llm, dimension: str, system_message: str, user_message: str) -> CalibrationSignal:
    """Run one structured calibration call; degrade to a neutral signal on failure."""
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    verdict = _invoke_structured(llm, messages)
    if verdict is not None:
        return CalibrationSignal.from_verdict(dimension, verdict)

    logger.warning("calibrator[%s]: structured output unavailable after %d attempts; neutral fallback",
                   dimension, _STRUCTURED_ATTEMPTS)
    return CalibrationSignal(
        dimension=dimension,
        available=True,
        signal=0.0,
        confidence=0.1,  # low — degraded path, must not move the base
        reasoning="（结构化输出失败，本维度按中性处理，不改变 base 仓位。）",
    )


def _invoke_structured(llm, messages):
    """Invoke the schema-bound LLM, retrying past intermittent ``None``."""
    structured_llm = bind_structured(llm, CalibrationVerdict, "Calibration")
    if structured_llm is None:
        return None
    for attempt in range(1, _STRUCTURED_ATTEMPTS + 1):
        try:
            result = structured_llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("calibrator: structured attempt %d/%d errored: %s", attempt, _STRUCTURED_ATTEMPTS, exc)
            continue
        if isinstance(result, CalibrationVerdict):
            return result
        if result is not None:
            try:
                return CalibrationVerdict.model_validate(result)
            except Exception:  # noqa: BLE001 — malformed, retry
                pass
    return None


def _base_line(base: BaseSignal) -> str:
    return render_base_signal(base)


_CALIBRATION_TASK = (
    "你的任务不是独立判断买卖方向，而是判断：**就你这一维度而言，当前环境是支持比上述技术 base 仓位"
    "更激进做多（signal 取正）、更防守减仓（signal 取负）、还是中性（signal≈0）。**\n"
    "- signal 是对趋势 base 的『修正量』，幅度 0~1 表示修正强度；不要复述价格趋势本身（那是 base 的事）。\n"
    "- 证据强而明确给高 confidence；信息模糊 / 缺数据 / 与本标的相关性低给低 confidence。\n"
)


# ---------------------------------------------------------------------------
# Market calibrator
# ---------------------------------------------------------------------------


def calibrate_market(llm, ticker: str, trade_date: str, base: BaseSignal, config) -> CalibrationSignal:
    """Market-state calibration: do volume / momentum / volatility back the trend?"""
    start_date = _lookback(trade_date, config.market_lookback_days)
    try:
        ohlcv_block = get_stock_data.func(ticker, start_date, trade_date)
    except Exception as exc:  # noqa: BLE001
        logger.warning("calibrate_market: OHLCV fetch failed %s @ %s: %s", ticker, trade_date, exc)
        ohlcv_block = f"<行情获取失败: {exc}>"
    try:
        indicator_block = get_indicators.func(
            ticker, ",".join(config.indicators), trade_date, config.indicator_lookback_days
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("calibrate_market: indicator fetch failed %s @ %s: %s", ticker, trade_date, exc)
        indicator_block = f"<指标获取失败: {exc}>"

    system_message = (
        f"你是一名 A 股市场状态校准 agent，负责评估 {ticker} 在 {trade_date} 的**市场状态是否支持当前趋势仓位**。\n\n"
        f"【技术 base】{_base_line(base)}\n\n"
        f"{_CALIBRATION_TASK}\n"
        "判断依据（围绕 base 之外的增量信息）：动量是否健康（MACD/RSI 背离？超买超卖？）、"
        "波动与风险（布林带宽、ATR 升降对仓位的含义）、量价配合（VWMA、放量/缩量）、是否有趋势衰竭信号。\n\n"
        f"## 数据（已预取，截至 {trade_date}）\n"
        f"### A. 量价 OHLCV（{start_date}~{trade_date}）\n{ohlcv_block}\n\n"
        f"### B. 技术指标\n{indicator_block}\n"
        + config.language_instruction()
    )
    user_message = "请给出市场状态对趋势 base 的校准（signal / confidence / reasoning）。"
    return _calibrate(llm, "market", system_message, user_message)


# ---------------------------------------------------------------------------
# News calibrator
# ---------------------------------------------------------------------------


def calibrate_news(llm, ticker: str, trade_date: str, base: BaseSignal, config) -> CalibrationSignal:
    """Short-term news calibration: does the news flow support the trend?"""
    lookback_days = config.news_lookback_days
    start_date = _lookback(trade_date, lookback_days)
    try:
        macro_block = get_global_news.func(trade_date, lookback_days, config.news_global_limit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("calibrate_news: macro fetch failed @ %s: %s", trade_date, exc)
        macro_block = f"<宏观新闻获取失败: {exc}>"
    try:
        ticker_block = get_news.func(ticker, start_date, trade_date)
    except Exception as exc:  # noqa: BLE001
        logger.warning("calibrate_news: ticker fetch failed %s @ %s: %s", ticker, trade_date, exc)
        ticker_block = f"<个股新闻获取失败: {exc}>"

    system_message = (
        f"你是一名财经新闻校准 agent，负责评估 {ticker} 在 {trade_date} 的**短期新闻是否支持当前趋势仓位**。\n\n"
        f"【技术 base】{_base_line(base)}\n\n"
        f"{_CALIBRATION_TASK}\n"
        "判断依据：本周最具影响的 1~3 件事（政策利率/货币财政工具/监管/公司公告，引数字与主体），"
        "新闻流整体对该标的偏多还是偏空，以及是否有与价格趋势相悖的拐点信号。剔除高曝光低相关的噪音。\n\n"
        f"## 新闻（已预取，截至 {trade_date}，回看 {lookback_days} 天）\n"
        f"### A. 宏观新闻\n{macro_block}\n\n"
        f"### B. 个股新闻（{ticker}，宽基/ETF 可能为空）\n{ticker_block}\n"
        + config.language_instruction()
    )
    user_message = "请给出短期新闻对趋势 base 的校准（signal / confidence / reasoning）。"
    return _calibrate(llm, "news", system_message, user_message)


# ---------------------------------------------------------------------------
# Policy calibrator
# ---------------------------------------------------------------------------


def calibrate_policy(llm, ticker: str, trade_date: str, base: BaseSignal,
                     policy_signal: PolicySignal, config) -> CalibrationSignal:
    """Policy-environment calibration, reading the front-positioned gate brief.

    When the gate has nothing for this instrument (broad-index ETF, no mapping,
    package missing) the dimension is *unavailable* — a no-op, not a neutral vote.
    """
    if policy_signal is None or not policy_signal.available or not policy_signal.brief_text:
        return CalibrationSignal.unavailable("policy", "无可用行业政策记忆（宽基/无映射/门控未配置）")

    system_message = (
        f"你是一名政策环境校准 agent，负责评估 {ticker}（行业：{policy_signal.industry}）在 {trade_date} 的"
        "**政策环境是否支持当前趋势仓位**。\n\n"
        f"【技术 base】{_base_line(base)}\n\n"
        f"{_CALIBRATION_TASK}\n"
        "判断依据：下面的 point-in-time 政策门控简报（行业政策状态 / 长中短期 bias / 近期政策事件）。"
        "原则：你只评估政策环境本身对 base 的原始修正，不要替代价格确认或预测入场时点；"
        "政策利好给正 signal，政策转空给负 signal，政策与价格背离时降低 confidence 并在 reasoning 说明传导风险。"
        "价格确认由后置确定性规则处理，不由你抢跑。\n\n"
        f"## 政策面（门控前置，PIT-safe）\n{policy_signal.brief_text}\n"
        + config.language_instruction()
    )
    user_message = "请给出政策环境对趋势 base 的校准（signal / confidence / reasoning）。"
    return _calibrate(llm, "policy", system_message, user_message)
