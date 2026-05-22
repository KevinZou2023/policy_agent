"""News analyst — pre-fetch + prefill prompt, single LLM call.

Mirrors the data-flow shape upstream's ``sentiment_analyst`` uses: rather
than letting the LLM decide *when* and *with what arguments* to call
news tools (the ``bind_tools`` pattern), we pre-fetch the macro + ticker
news directly inside this node and splice them into the system prompt.

Why this matters for the historical batch:
    * Deterministic data window — every trade_date sees lookback=7 of
      pre-synced storage news; no chance the LLM forgets to call a tool.
    * Zero ``tool_calls`` protocol risk (the dropped BadRequestErrors we
      saw on 9-23 in the M+F+N concurrency-20 run).
    * Single LLM call → cheaper, faster, and the extraction layer sees
      a stable single-message output instead of multi-turn tool replies.

The upstream US-stock path was tool-using because yfinance / alpha_vantage
have no point-in-time historical news to fetch determinately. We have
``storage.docs('news_articles')`` populated by ``tradingagents.news.sync``
and enriched by ``tradingagents.news.enrich``, so deterministic prefill is
both possible and preferable.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_global_news,
    get_language_instruction,
    get_news,
)


def _seven_days_back(trade_date: str) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")


def create_news_analyst(llm):
    def news_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]
        instrument_context = build_instrument_context(ticker)
        start_date = _seven_days_back(current_date)

        # --- Pre-fetch ---------------------------------------------------
        # Each fetcher degrades gracefully and returns a string, so the LLM
        # always sees something (even if it's "<no data>"). The macro block
        # is pulled from storage.docs("news_articles") when the news sync
        # has been run; otherwise falls back to live AKShare CCTV.
        try:
            macro_block = get_global_news.func(current_date, 7, 60)
        except Exception as exc:  # noqa: BLE001
            macro_block = f"<global news fetch failed: {exc}>"

        try:
            ticker_block = get_news.func(ticker, start_date, current_date)
        except Exception as exc:  # noqa: BLE001
            ticker_block = f"<ticker news fetch failed: {exc}>"

        system_message = _build_system_message(
            ticker=ticker,
            start_date=start_date,
            end_date=current_date,
            macro_block=macro_block,
            ticker_block=ticker_block,
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " If you or any other assistant has the FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** or deliverable,"
                    " prefix your response with FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL** so the team knows to stop."
                    "\n{system_message}\n"
                    "For your reference, the current date is {current_date}. {instrument_context}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)

        # Single LLM call — no bind_tools. Data is already in the prompt.
        chain = prompt | llm
        result = chain.invoke(state["messages"])

        return {
            "messages": [result],
            "news_report": result.content,
        }

    return news_analyst_node


def _build_system_message(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    macro_block: str,
    ticker_block: str,
) -> str:
    """Assemble the news-analyst system message with structured data blocks."""
    return f"""You are a financial-market news analyst writing a research note
for {ticker} covering {start_date} → {end_date}, drawing on two pre-fetched
news streams.

## Data sources (pre-fetched, in this prompt)

### A. Macro news ({end_date} look-back 7 days)
Pulled from a point-in-time storage layer containing
financial wires (Sina Cailianshe, major-news long-form pieces, CCTV evening
news transcripts). Each entry uses an LLM-generated factual summary or, for
short wire alerts, the raw content. **No source has been pre-graded for
sentiment or relevance** — that judgement is yours.

<start_of_macro_news>
{macro_block}
<end_of_macro_news>

### B. Ticker-specific news ({ticker})
Stock-level news / announcements over the same window. May be empty for
ETFs and broad-index instruments that rarely have ticker-specific stories.

<start_of_ticker_news>
{ticker_block}
<end_of_ticker_news>

## Your task

Write a comprehensive news report for traders covering:

1. **The 1-3 most market-moving events in the window** — quote specific
   numbers (policy rates, monetary tools, fiscal stimulus sizes), names
   (officials, regulators, companies), and timing. For each event explain
   why it matters for {ticker} or for the broader A-share market.
2. **Trend / direction signals** — is the news flow consistent with a
   bullish, neutral, or bearish stance for the upcoming week? Cite the
   evidence; don't speculate.
3. **Risks and contradictions** — flag any news that contradicts the
   dominant narrative (e.g. policy stimulus + simultaneous regulator
   tightening). These are inflection-point indicators.
4. **What to ignore** — call out the high-volume but low-relevance noise
   (corporate gossip, foreign celebrity finance, etc.) so the next agent
   doesn't over-weight them.

Be specific. Quote numbers when you have them. End with a Markdown table
summarising the top 3-5 events: ``| 时间 | 事件 | 对 {ticker} 影响 |``.
{get_language_instruction()}
"""
