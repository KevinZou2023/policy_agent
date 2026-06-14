"""Baseline Market Analyst — prefetch + single LLM call.

Unlike the upstream market analyst (which lets the LLM drive multi-turn
``bind_tools`` calls to ``get_stock_data`` / ``get_indicators``), we prefetch
the OHLCV window and a fixed indicator set, splice them into the prompt, and
make a single LLM call. Same rationale the news analyst already documents:

* **Deterministic, PIT-safe data window** — every ``trade_date`` sees exactly
  ``[trade_date - lookback, trade_date]``; the LLM can't accidentally widen the
  window or forget to call a tool and leak the future.
* **No tool-call protocol risk** — one message in, one report out.
* Cheaper / faster, and good enough for a *baseline*.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from tradingagents.agents.utils.core_stock_tools import get_stock_data
from tradingagents.agents.utils.technical_indicators_tools import get_indicators

logger = logging.getLogger(__name__)


def _lookback(trade_date: str, days: int) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=days)).strftime("%Y-%m-%d")


def analyze_market(llm, ticker, trade_date, config) -> str:
    """Return a technical-analysis report (markdown), cached by (ticker, date, model)."""
    from .report_cache import get_or_compute, report_key

    key = report_key("market", ticker, trade_date, config.analyst_model, config.market_lookback_days)
    return get_or_compute(
        key,
        lambda: _analyze_market_fresh(llm, ticker, trade_date, config),
        enabled=getattr(config, "cache_reports", True),
    )


def _analyze_market_fresh(llm, ticker, trade_date, config) -> str:
    start_date = _lookback(trade_date, config.market_lookback_days)

    # ``.func`` unwraps the LangChain @tool to call the plain function directly.
    try:
        ohlcv_block = get_stock_data.func(ticker, start_date, trade_date)
    except Exception as exc:  # noqa: BLE001
        logger.warning("baseline market: OHLCV fetch failed for %s @ %s: %s", ticker, trade_date, exc)
        ohlcv_block = f"<行情获取失败: {exc}>"

    try:
        # get_indicators accepts a comma-separated list and computes each.
        indicator_block = get_indicators.func(
            ticker, ",".join(config.indicators), trade_date, config.indicator_lookback_days
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("baseline market: indicator fetch failed for %s @ %s: %s", ticker, trade_date, exc)
        indicator_block = f"<指标获取失败: {exc}>"

    system_message = _build_system_message(
        ticker=ticker,
        start_date=start_date,
        end_date=trade_date,
        ohlcv_block=ohlcv_block,
        indicator_block=indicator_block,
        language_instruction=config.language_instruction(),
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"请基于以上预取的 {ticker} 行情与技术指标，撰写技术面分析报告。"},
    ]
    return llm.invoke(messages).content


def _build_system_message(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    ohlcv_block: str,
    indicator_block: str,
    language_instruction: str,
) -> str:
    return f"""你是一名 A 股市场技术分析师，为 {ticker} 撰写一份覆盖 {start_date} → {end_date}
的技术面研究报告。下面两段数据已为你预取（point-in-time，只含截至 {end_date} 的信息）。

## 数据（已预取，在本提示中）

### A. 量价数据 OHLCV（{start_date} ~ {end_date}）
<start_of_ohlcv>
{ohlcv_block}
<end_of_ohlcv>

### B. 技术指标（截至 {end_date}，含均线/MACD/RSI/布林/ATR/VWMA 等）
<start_of_indicators>
{indicator_block}
<end_of_indicators>

## 你的任务
1. **趋势与位置**：当前处于多头/空头/震荡？价格相对 50/200 日均线的位置，是否金叉/死叉。
2. **动量与超买超卖**：MACD、RSI 给出的动量方向与背离信号。
3. **波动与风险**：布林带宽度、ATR 体现的波动水平，对仓位/止损的含义。
4. **关键价位**：近期支撑/压力、可能的进出场参考位。
5. 明确给出**未来一周**的技术面倾向（偏多/中性/偏空）并陈述依据，不要臆测无数据支撑的结论。

务必具体、引用数字。结尾附一个 Markdown 表格汇总关键信号：``| 维度 | 读数 | 信号 |``。
{language_instruction}"""
