"""Ticker normalization and market detection for Chinese / HK / US instruments.

The upstream framework treats tickers as opaque strings and lets each vendor
parse them. AKShare in particular needs the 6-digit bare code without
exchange suffix, while yfinance wants ``.SS`` / ``.SZ`` / ``.HK`` suffixes.
This module is the single place that knows how to translate between forms
and decide which market a ticker belongs to.
"""

from __future__ import annotations

import re
from enum import Enum


class Market(str, Enum):
    """Markets the framework knows how to route data requests for."""

    A_SHARE = "a_share"        # 沪深 A 股
    HONG_KONG = "hong_kong"    # 港股
    US = "us"                  # 美股
    OTHER = "other"


# Bare 6-digit code, optionally followed by an exchange suffix.
_A_SHARE_RE = re.compile(r"^(?P<code>\d{6})(?:\.(?P<suffix>SS|SH|SZ|BJ))?$", re.IGNORECASE)
# Hong Kong codes are 4-5 digits with .HK suffix (e.g. 0700.HK, 00700.HK, 09988.HK).
_HK_RE = re.compile(r"^(?P<code>\d{4,5})\.HK$", re.IGNORECASE)


def _classify_six_digit(code: str) -> Market:
    """Classify a bare 6-digit Chinese code by its leading digits.

    Stocks:
      - 60xxxx, 68xxxx, 688xxx, 900xxx → Shanghai
      - 00xxxx, 30xxxx, 200xxx → Shenzhen
      - 4xxxxx, 8xxxxx → Beijing (NEEQ / BSE)
    ETFs / funds / convertibles (treated as A-share routing):
      - 5xxxxx → SSE ETF / LOF / REITs (e.g. 510300 沪深300ETF, 588xxx 科创50)
      - 15xxxx / 16xxxx → SZSE ETF / LOF (e.g. 159919 沪深300ETF)
      - 12xxxx → convertible bonds (Shenzhen)
    """
    if len(code) != 6 or not code.isdigit():
        return Market.OTHER
    head = code[0]
    if head in ("0", "1", "2", "3", "4", "5", "6", "8", "9"):
        return Market.A_SHARE
    return Market.OTHER


def detect_market(ticker: str) -> Market:
    """Return the :class:`Market` a ticker belongs to.

    Examples:
        >>> detect_market("000001")
        <Market.A_SHARE: 'a_share'>
        >>> detect_market("600519.SS")
        <Market.A_SHARE: 'a_share'>
        >>> detect_market("0700.HK")
        <Market.HONG_KONG: 'hong_kong'>
        >>> detect_market("AAPL")
        <Market.US: 'us'>
    """
    if not isinstance(ticker, str) or not ticker:
        return Market.OTHER
    t = ticker.strip()

    if _HK_RE.fullmatch(t):
        return Market.HONG_KONG

    a_match = _A_SHARE_RE.fullmatch(t)
    if a_match:
        return _classify_six_digit(a_match.group("code"))

    # Anything else (AAPL, BRK.B, TSM, etc.) we treat as US-listed for
    # routing purposes; yfinance handles those plus .L / .TO / .AX etc.
    return Market.US


def is_a_share(ticker: str) -> bool:
    return detect_market(ticker) == Market.A_SHARE


def is_hong_kong(ticker: str) -> bool:
    return detect_market(ticker) == Market.HONG_KONG


def normalize_for_akshare(ticker: str) -> str:
    """Strip exchange suffix and return the bare 6-digit code AKShare expects.

    AKShare's stock APIs (``stock_zh_a_hist``, ``stock_individual_info_em``,
    etc.) take the bare 6-digit symbol without prefix or suffix.
    """
    t = ticker.strip().upper()
    a_match = _A_SHARE_RE.fullmatch(t)
    if a_match:
        return a_match.group("code")
    raise ValueError(f"Not an A-share ticker: {ticker!r}")


def normalize_for_yfinance(ticker: str) -> str:
    """Add ``.SS`` / ``.SZ`` suffix when feeding an A-share ticker to yfinance.

    Used as a fallback when AKShare is unavailable. Returns the original
    ticker unchanged when it isn't an A-share code.
    """
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return ticker
    code = normalize_for_akshare(ticker)
    head = code[0]
    if head in ("6", "9"):  # Shanghai main + B-share
        return f"{code}.SS"
    if head in ("0", "2", "3"):  # Shenzhen main + ChiNext + B-share
        return f"{code}.SZ"
    if head in ("4", "8"):  # Beijing
        return f"{code}.BJ"
    return ticker


def normalize_for_hk(ticker: str) -> str:
    """Pad HK tickers to 5 digits as AKShare's ``stock_hk_*`` endpoints expect."""
    t = ticker.strip().upper()
    m = _HK_RE.fullmatch(t)
    if not m:
        raise ValueError(f"Not a Hong Kong ticker: {ticker!r}")
    return m.group("code").zfill(5)


def normalize_for_tushare(ticker: str) -> str:
    """Convert an A-share ticker to Tushare's ``<code>.SH|.SZ|.BJ`` format.

    Tushare differs from yfinance: Shanghai uses ``.SH`` (not ``.SS``).
    Includes ETF / fund prefixes (5xx → SH, 1xx → SZ).
    """
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        raise ValueError(f"Not an A-share ticker: {ticker!r}")
    code = normalize_for_akshare(ticker)
    head = code[0]
    if head in ("5", "6", "9"):
        return f"{code}.SH"
    if head in ("0", "1", "2", "3"):
        return f"{code}.SZ"
    if head in ("4", "8"):
        return f"{code}.BJ"
    raise ValueError(f"Cannot map A-share code {code!r} to Tushare suffix")


def benchmark_for_market(market: Market) -> str:
    """Return the index ticker used as the alpha benchmark for ``market``.

    Used by the reflection layer (see ``benchmark_map`` in default_config).
    """
    if market == Market.A_SHARE:
        return "000300"  # 沪深300 (CSI 300) — handled by AKShare
    if market == Market.HONG_KONG:
        return "^HSI"
    return "SPY"


__all__ = [
    "Market",
    "detect_market",
    "is_a_share",
    "is_hong_kong",
    "normalize_for_akshare",
    "normalize_for_yfinance",
    "normalize_for_hk",
    "normalize_for_tushare",
    "benchmark_for_market",
]
