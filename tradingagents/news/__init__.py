"""News sync into ``storage.docs("news_articles")``.

Tushare gates the news endpoints (``news`` / ``major_news`` / ``cctv_news``)
behind a separate token from the main account, and rate-limits them to
1-2 calls per minute. That's fine for a one-off backfill, but useless
during a batched historical replay where 20 concurrent workers all want
news at once.

Solution: pull the window once into storage (this module), then the
analysts read from storage at zero latency / zero rate-limit risk.

Token resolution: ``TUSHARE_NEWS_TOKEN`` env var if set, otherwise falls
back to ``TUSHARE_TOKEN``. News-specific token must be passed by the
user — we never log or persist it.
"""

from .sync import sync_window
from .client import get_news_pro

__all__ = ["sync_window", "get_news_pro"]
