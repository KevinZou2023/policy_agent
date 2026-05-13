"""A-share / Hong Kong data providers for the TradingAgents framework.

The submodules here plug into the upstream vendor router
(:mod:`tradingagents.dataflows.interface`) under the ``akshare`` vendor key,
following the same call signatures as ``yfinance`` and ``alpha_vantage`` so
the agent layer stays vendor-agnostic.
"""

from .ticker_utils import (
    Market,
    detect_market,
    normalize_for_akshare,
    normalize_for_tushare,
    is_a_share,
    is_hong_kong,
    benchmark_for_market,
)

__all__ = [
    "Market",
    "detect_market",
    "normalize_for_akshare",
    "normalize_for_tushare",
    "is_a_share",
    "is_hong_kong",
    "benchmark_for_market",
]
