"""News providers for A-share via AKShare.

Two endpoints we expose:
    * ``get_news(ticker, curr_date)`` — stock-specific 个股新闻 / 公告
    * ``get_global_news()``           — 财经要闻 / 宏观新闻 (CCTV / 财联社)

Both return text formatted for direct inclusion in an LLM prompt — the
upstream framework consumes news as plain strings, not structured records.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated, Optional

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


def _get_global_news_from_storage(
    curr_date: str, look_back_days: int, limit: int,
) -> Optional[str]:
    """Look in ``storage.docs('news_articles')`` for pre-synced articles.

    Returns a formatted block when storage has any rows in the window
    (PIT-safe — we filter ``datetime <= curr_date 23:59:59``). Returns
    ``None`` when storage is empty so the caller falls through to live.
    """
    try:
        from tradingagents import storage
    except ImportError:
        return None

    try:
        end_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    except ValueError:
        return None
    start_dt = end_dt - timedelta(days=look_back_days)
    end_inclusive = f"{curr_date} 23:59:59"
    start_inclusive = f"{start_dt.strftime('%Y-%m-%d')} 00:00:00"

    try:
        docs = storage.docs()
        from tradingagents.dataflows.config import get_config
        endpoints = get_config().get("global_news_endpoints") or ["major_news", "cctv_news"]
        rows = docs.find(
            "news_articles",
            {
                "endpoint": {"$in": endpoints},
                "datetime": {"$gte": start_inclusive, "$lte": end_inclusive},
            },
            sort=[("datetime", -1)],
            limit=int(limit) * 2,
        )
    except Exception:  # noqa: BLE001
        return None

    if not rows:
        return None

    # Dedup by title — wires republish the same headline across outlets.
    seen: set[str] = set()
    deduped = []
    for r in sorted(rows, key=lambda x: x.get("datetime", "")):
        title = (r.get("title") or r.get("content", "")[:80]).strip()
        key = title[:100]
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    deduped = deduped[-int(limit):]

    lines = [
        f"# Global macro news from storage ({len(deduped)} items, {start_dt.strftime('%Y-%m-%d')} → {curr_date})",
        f"# Source: storage.docs('news_articles') — PIT-safe, datetime ≤ {curr_date}",
        "# Each entry uses the LLM-generated summary (or raw content for short wire alerts)",
        "",
    ]
    for r in deduped:
        dt = r.get("datetime", "")
        src = r.get("src", "?")
        title = r.get("title") or ""
        # Prefer enriched summary; fall back to content snippet if not enriched yet.
        body = r.get("summary") or (r.get("content") or "")[:300]
        lines.append(f"## [{dt}] {src}")
        if title and title not in body:
            lines.append(f"**{title}**")
        if body:
            lines.append(body)
        lines.append("")
    return "\n".join(lines)


def get_news(
    ticker: Annotated[str, "ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd"],
    end_date: Annotated[str, "End date in yyyy-mm-dd"],
) -> str:
    """Stock-specific news and exchange announcements for an A-share ticker.

    Signature mirrors the upstream ``yfinance``/``alpha_vantage`` providers
    so the router can call any vendor with the same args. AKShare's
    ``stock_news_em`` returns a flat news feed without a date-range filter,
    so we apply the ``[start_date, end_date]`` window in pandas after fetch.
    """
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

    if "date" in df.columns:
        try:
            start = datetime.strptime(start_date, "%Y-%m-%d")
            end = datetime.strptime(end_date, "%Y-%m-%d")
            df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
            df = df[(df["date_dt"] >= start) & (df["date_dt"] <= end)].drop(columns=["date_dt"])
        except ValueError:
            pass

    df = df.head(limit)
    if df.empty:
        return empty_response(f"No news for {ticker} between {start_date} and {end_date}.")

    return _format_articles(
        df,
        title=f"A-share news for {code} ({start_date} → {end_date})",
        body_col="content",
        date_col="date",
        url_col="url",
    )


def get_global_news(
    curr_date: Annotated[str, "current date YYYY-mm-dd"],
    look_back_days: Annotated[int, "lookback window in days"] = 7,
    limit: Annotated[int, "max articles"] = 50,
) -> str:
    """Macro / market-wide news for the A-share market.

    Sources, in order of preference:
      1. ``storage.docs("news_articles")`` — pre-synced via
         ``python -m tradingagents.news sync ...`` (PIT-safe; preferred).
      2. ``stock_zh_a_alerts_cls`` — 财联社电报 (real-time wire, falls
         back when not pre-synced).
      3. ``news_cctv``             — 新闻联播财经板块 (daily macro recap).
    """
    # --- Strategy 1: storage-first (PIT-safe) ---------------------------
    stored = _get_global_news_from_storage(curr_date, look_back_days, limit)
    if stored is not None:
        return stored
    config = get_config()
    # Caller-supplied args win over config defaults so the upstream
    # ``get_global_news`` tool's per-call hints take effect.
    limit = int(limit if limit else config.get("global_news_article_limit", 10))
    lookback = int(look_back_days if look_back_days else config.get("global_news_lookback_days", 7))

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
