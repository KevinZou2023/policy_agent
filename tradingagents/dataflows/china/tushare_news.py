"""News providers via Tushare Pro.

Endpoints used:
    pro.anns       — 个股公告 (per-ticker exchange announcements; free tier)
    pro.news       — 主流财经新闻 (sina/wallstreetcn/etc.; 2000+ 积分)
    pro.cctv_news  — 新闻联播财经摘要 (2000+ 积分)

The framework consumes news as plain markdown strings.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated

import pandas as pd

from tradingagents.dataflows.config import get_config

from ._akshare_common import empty_response
from ._tushare_common import get_tushare_pro, ts_call, to_tushare_date
from .ticker_utils import Market, detect_market, normalize_for_tushare


def _format_announcements(df: pd.DataFrame, *, title: str, max_chars: int = 600) -> str:
    lines = [f"# {title}", f"# Total: {len(df)}", ""]
    for _, row in df.iterrows():
        article: list[str] = []
        date = row.get("ann_date") or row.get("trade_date") or row.get("datetime")
        if date is not None:
            article.append(f"**Date**: {date}")
        title_value = row.get("title") or row.get("name")
        if title_value is not None:
            article.append(f"**Title**: {title_value}")
        content = row.get("content") or row.get("summary") or ""
        if content:
            article.append(str(content)[:max_chars])
        url = row.get("url")
        if url:
            article.append(f"_Source_: {url}")
        lines.append("\n".join(article))
        lines.append("---")
    return "\n".join(lines)


def get_news(
    ticker: Annotated[str, "ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd"],
    end_date: Annotated[str, "End date in yyyy-mm-dd"],
) -> str:
    """Per-ticker exchange announcements (``pro.anns``).

    Free-tier-friendly: announcements are usually in the base quota.
    Signature mirrors upstream ``yfinance``/``alpha_vantage`` so the
    router can call any vendor with the same args.
    """
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"Tushare news only supports A-share; got {ticker!r}.")

    pro = get_tushare_pro()
    ts_code = normalize_for_tushare(ticker)
    config = get_config()
    limit = int(config.get("news_article_limit", 20))

    df = ts_call(
        lambda: pro.anns(
            ts_code=ts_code,
            start_date=to_tushare_date(start_date),
            end_date=to_tushare_date(end_date),
        )
    )
    if df is None or df.empty:
        return empty_response(
            f"Tushare returned no announcements for {ticker} between {start_date} and {end_date}."
        )

    df = df.sort_values("ann_date", ascending=False).head(limit)
    return _format_announcements(
        df,
        title=f"A-share announcements for {ts_code} (Tushare, {start_date} → {end_date})",
    )


def get_global_news(
    curr_date: Annotated[str, "current date YYYY-mm-dd"],
    look_back_days: Annotated[int, "lookback window in days"] = 7,
    limit: Annotated[int, "max articles"] = 50,
) -> str:
    """Macro / market-wide news.

    Tries ``pro.news(src='sina', ...)`` first, falls back to
    ``pro.cctv_news`` if the user's tier doesn't include the news endpoint.
    Both require 2000+ 积分 — the router will fall through to AKShare's
    free 财联社 endpoint when this fails.
    """
    pro = get_tushare_pro()
    config = get_config()
    # Caller args win over config defaults so the upstream tool's per-call
    # hints take effect.
    limit = int(limit if limit else config.get("global_news_article_limit", 10))
    lookback = int(look_back_days if look_back_days else config.get("global_news_lookback_days", 7))

    if curr_date:
        end_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    else:
        end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=lookback)

    # ``pro.news`` requires datetime ranges with hour precision.
    start_str = start_dt.strftime("%Y-%m-%d 00:00:00")
    end_str = end_dt.strftime("%Y-%m-%d 23:59:59")

    try:
        df = ts_call(lambda: pro.news(src="sina", start_date=start_str, end_date=end_str))
    except Exception:
        df = None

    if df is not None and not df.empty:
        df = df.sort_values("datetime", ascending=False).head(limit)
        return _format_announcements(
            df,
            title=f"Sina macro news via Tushare ({start_dt.date()} → {end_dt.date()})",
        )

    # Fallback to CCTV macro recap.
    cctv = ts_call(lambda: pro.cctv_news(date=to_tushare_date(end_dt.strftime("%Y-%m-%d"))))
    if cctv is None or cctv.empty:
        return empty_response("Tushare returned no macro news.")
    return _format_announcements(
        cctv.head(limit),
        title=f"新闻联播 via Tushare ({end_dt.date()})",
    )
