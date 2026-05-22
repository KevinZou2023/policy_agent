"""Tushare client initialised with the news-specific token.

Kept separate from ``tradingagents.dataflows.china._tushare_common`` so
that the main credit-system token (used for daily / fundamentals) and
the news-tier token can coexist. Token resolution order:

    1. ``TUSHARE_NEWS_TOKEN`` env var — preferred
    2. ``TUSHARE_TOKEN`` env var — fallback when the user has only one
       token that already has news permission

Lazy initialisation: nothing happens until a caller actually needs a
news client, so importing this module is free.
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

_pro = None
_lock = threading.Lock()


class NewsTokenMissingError(RuntimeError):
    """Neither TUSHARE_NEWS_TOKEN nor TUSHARE_TOKEN is set."""


def get_news_pro():
    """Return a singleton ``tushare.pro_api`` instance for news endpoints."""
    global _pro
    if _pro is not None:
        return _pro

    with _lock:
        if _pro is not None:
            return _pro

        token = os.getenv("TUSHARE_NEWS_TOKEN") or os.getenv("TUSHARE_TOKEN")
        if not token:
            raise NewsTokenMissingError(
                "Neither TUSHARE_NEWS_TOKEN nor TUSHARE_TOKEN is set. "
                "Get a news-enabled token from https://tushare.pro and "
                "add it to your .env: TUSHARE_NEWS_TOKEN=<your-token>"
            )

        try:
            import tushare as ts
        except ImportError as exc:
            raise RuntimeError(
                "tushare is not installed; pip install tushare>=1.4"
            ) from exc

        _pro = ts.pro_api(token)
        source = "TUSHARE_NEWS_TOKEN" if os.getenv("TUSHARE_NEWS_TOKEN") else "TUSHARE_TOKEN"
        logger.info("News Tushare client initialised (token source: %s)", source)
        return _pro
