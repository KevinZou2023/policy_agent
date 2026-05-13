"""News providers for A-share via AKShare.

Two endpoints we expose:
    * ``get_news(ticker, curr_date)`` — stock-specific 个股新闻 / 公告
    * ``get_global_news()``           — 财经要闻 / 宏观新闻 (CCTV / 财联社)

Both return text formatted for direct inclusion in an LLM prompt — the
upstream framework consumes news as plain strings, not structured records.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated

import pandas as pd

from tradingagents.dataflows.config import get_config

from ._akshare_common import (
    ak_retry,
    empty_response,
    get_akshare,
)
from .ticker_utils import (
    Market,
    detect_market,
    normalize_for_akshare,
)


def _format_articles(df: pd.DataFrame, *, title: str, body_col: str, date_col: str = None,
                     url_col: str = None, max_chars_per_article: int = 800) -> str:
    """Render a DataFrame of articles into a markdown digest the LLM can read."""
    lines = [f"# {title}", f"# Total: {len(df)}", ""]
    for _, row in df.iterrows():
        article_lines = []
        if date_col and date_col in row:
            article_lines.append(f"**Date**: {row[date_col]}")
        if "title" in row.index:
            article_lines.append(f"**Title**: {row['title']}")
        elif "新闻标题" in row.index:
            article_lines.append(f"**Title**: {row['新闻标题']}")
        body = str(row.get(body_col, ""))[:max_chars_per_article]
        if body:
            article_lines.append(body)
        if url_col and url_col in row and row[url_col]:
            article_lines.append(f"_Source_: {row[url_col]}")
        lines.append("\n".join(article_lines))
        lines.append("---")
    return "\n".join(lines)


def get_news(
    ticker: Annotated[str, "ticker symbol"],
    curr_date: Annotated[str, "current date YYYY-mm-dd"] = None,
) -> str:
    """Stock-specific news and exchange announcements for an A-share ticker."""
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"AKShare news only supports A-share; got {ticker!r}.")

    code = normalize_for_akshare(ticker)
    config = get_config()
    limit = int(config.get("news_article_limit", 20))

    ak = get_akshare()
    try:
        df = ak_retry(lambda: ak.stock_news_em(symbol=code))
    except Exception as exc:  # noqa: BLE001
        return empty_response(f"AKShare news fetch failed for {ticker}: {exc}")

    if df is None or df.empty:
        return empty_response(f"No news returned by AKShare for {ticker}.")

    # Endpoint columns observed: 关键词, 新闻标题, 新闻内容, 发布时间, 文章来源, 新闻链接
    rename = {
        "新闻标题": "title",
        "新闻内容": "content",
        "发布时间": "date",
        "文章来源": "source",
        "新闻链接": "url",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    if curr_date and "date" in df.columns:
        try:
            cutoff = datetime.strptime(curr_date, "%Y-%m-%d")
            df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
            df = df[df["date_dt"] <= cutoff].drop(columns=["date_dt"])
        except ValueError:
            pass

    df = df.head(limit)
    if df.empty:
        return empty_response(f"No news for {ticker} on or before {curr_date}.")

    return _format_articles(
        df,
        title=f"A-share news for {code} (as of {curr_date or 'latest'})",
        body_col="content",
        date_col="date",
        url_col="url",
    )


def get_global_news(
    curr_date: Annotated[str, "current date YYYY-mm-dd"] = None,
) -> str:
    """Macro / market-wide news for the A-share market.

    Sources, in order of preference:
      1. ``stock_zh_a_alerts_cls`` — 财联社电报 (real-time wire)
      2. ``news_cctv``             — 新闻联播财经板块 (daily macro recap)
    """
    config = get_config()
    limit = int(config.get("global_news_article_limit", 10))
    lookback = int(config.get("global_news_lookback_days", 7))

    ak = get_akshare()

    # Try Cailianshe wire first.
    try:
        df = ak_retry(lambda: ak.stock_zh_a_alerts_cls())
    except Exception:
        df = None

    if df is not None and not df.empty:
        df = df.rename(columns={
            "标题": "title",
            "内容": "content",
            "发布时间": "date",
        })
        if "date" in df.columns:
            df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
            if curr_date:
                try:
                    cutoff = datetime.strptime(curr_date, "%Y-%m-%d")
                    df = df[df["date_dt"] <= cutoff]
                except ValueError:
                    pass
            df = df.sort_values("date_dt", ascending=False).drop(columns=["date_dt"])
        df = df.head(limit)
        if not df.empty:
            return _format_articles(
                df, title="财联社电报 (China A-share macro wire)", body_col="content", date_col="date"
            )

    # Fall back to CCTV macro recap.
    if curr_date:
        try:
            end = datetime.strptime(curr_date, "%Y-%m-%d")
        except ValueError:
            end = datetime.now()
    else:
        end = datetime.now()
    start = end - timedelta(days=lookback)

    try:
        cctv = ak_retry(lambda: ak.news_cctv(date=end.strftime("%Y%m%d")))
    except Exception as exc:  # noqa: BLE001
        return empty_response(f"AKShare global news fetch failed: {exc}")

    if cctv is None or cctv.empty:
        return empty_response("No macro news returned by AKShare.")

    return _format_articles(
        cctv.head(limit),
        title=f"新闻联播财经摘要 ({start.date()} → {end.date()})",
        body_col="content" if "content" in cctv.columns else "title",
        date_col="date" if "date" in cctv.columns else None,
    )
