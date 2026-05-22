"""ETF data sync into ``storage.docs()``.

Two layers:
    * Per-vendor data access lives in
      :mod:`tradingagents.dataflows.china.tushare_etf` and
      :mod:`tradingagents.dataflows.china.akshare_etf`.
    * This module orchestrates sync with Tushare first, falling back to
      AKShare on ``TushareQuotaError``. Use :mod:`sync` programmatically or
      ``python -m tradingagents.etf`` from the command line.
"""

from .sync import (
    sync_basic,
    sync_constituents,
    sync_daily,
    sync_holdings,
    sync_nav,
)

__all__ = [
    "sync_basic",
    "sync_constituents",
    "sync_daily",
    "sync_holdings",
    "sync_nav",
]
