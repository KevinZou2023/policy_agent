"""Baseline News Analyst — prefetch + single LLM call.

Reuses the existing news pipeline's data helpers (``get_global_news`` for the
macro stream from the PIT storage layer, ``get_news`` for ticker-specific
stories) and follows the same prefill pattern the framework's news analyst
already uses: fetch determinately for ``[trade_date - lookback, trade_date]``,
splice into the prompt, one LLM call. No ``bind_tools``, no tool-protocol risk.

PIT caveat: ticker / macro news sourcing is one of the framework's "leaky"
analysts (Tushare can pull "latest N" rather than strictly point-in-time), so a
batch that includes news is flagged ``demo_only`` by the runner — same
convention as the full pipeline. Market data alone is PIT-safe.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from tradingagents.agents.utils.agent_utils import get_global_news, get_news

logger = logging.getLogger(__name__)


def _lookback(trade_date: str, days: int) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=days)).strftime("%Y-%m-%d")


def analyze_news(llm, ticker, trade_date, config) -> str:
    """Return a news report (markdown), cached by (ticker, date, model)."""
    from .report_cache import get_or_compute, report_key

    key = report_key("news", ticker, trade_date, config.analyst_model, config.news_lookback_days)
    return get_or_compute(
        key,
        lambda: _analyze_news_fresh(llm, ticker, trade_date, config),
        enabled=getattr(config, "cache_reports", True),
    )


def _analyze_news_fresh(llm, ticker, trade_date, config) -> str:
    lookback_days = config.news_lookback_days
    start_date = _lookback(trade_date, lookback_days)

    try:
        macro_block = get_global_news.func(trade_date, lookback_days, config.news_global_limit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("baseline news: macro fetch failed @ %s: %s", trade_date, exc)
        macro_block = f"<宏观新闻获取失败: {exc}>"

    try:
        ticker_block = get_news.func(ticker, start_date, trade_date)
    except Exception as exc:  # noqa: BLE001
        logger.warning("baseline news: ticker fetch failed for %s @ %s: %s", ticker, trade_date, exc)
        ticker_block = f"<个股新闻获取失败: {exc}>"

    system_message = _build_system_message(
        ticker=ticker,
        start_date=start_date,
        end_date=trade_date,
        lookback_days=lookback_days,
        macro_block=macro_block,
        ticker_block=ticker_block,
        language_instruction=config.language_instruction(),
    )
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"请基于以上预取的新闻，撰写 {ticker} 的新闻面分析报告。"},
    ]
    return llm.invoke(messages).content


def _build_system_message(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    lookback_days: int,
    macro_block: str,
    ticker_block: str,
    language_instruction: str,
) -> str:
    return f"""你是一名财经新闻分析师，为 {ticker} 撰写覆盖 {start_date} → {end_date} 的新闻面研究报告，
依据下面两路已预取的新闻流。两路新闻均未经预先打分，判断由你来做。

### A. 宏观新闻（截至 {end_date}，回看 {lookback_days} 天）
来自 point-in-time 存储层（财联社快讯、财经长文、新闻联播转写）。
<start_of_macro_news>
{macro_block}
<end_of_macro_news>

### B. 个股新闻（{ticker}）
同窗口的个股层面新闻/公告。ETF 与宽基标的可能为空。
<start_of_ticker_news>
{ticker_block}
<end_of_ticker_news>

## 你的任务
1. **最具市场影响的 1~3 件事**：引用具体数字（政策利率、货币/财政工具规模）、主体（部委、监管、公司）与时点，并说明对 {ticker} 或大盘为何重要。
2. **方向信号**：本周新闻流整体偏多/中性/偏空？给出证据，不要臆测。
3. **风险与矛盾点**：指出与主流叙事相悖的新闻（如刺激与监管收紧并存）——这些是拐点信号。
4. **可忽略的噪音**：点名高曝光但低相关的内容，避免下游过度加权。

务必具体、能引则引数字。结尾附 Markdown 表格汇总 top 3~5 事件：``| 时间 | 事件 | 对 {ticker} 影响 |``。
{language_instruction}"""
