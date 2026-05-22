"""Collection names + ``_id`` builders for ETF docs.

Every doc gets a deterministic ``_id`` composed of its natural key — this
gives us application-level uniqueness without a unique Mongo index, and
re-running sync simply upserts instead of inserting duplicates.
"""

from __future__ import annotations

ETF_BASIC = "etf_basic"
ETF_CONSTITUENTS = "etf_constituents"
ETF_HOLDINGS = "etf_holdings"
ETF_DAILY = "etf_daily"
ETF_NAV = "etf_nav"


def basic_id(ts_code: str) -> str:
    return ts_code


def constituent_id(index_code: str, trade_date: str, con_code: str) -> str:
    return f"{index_code}|{trade_date}|{con_code}"


def holding_id(ts_code: str, end_date: str, symbol: str) -> str:
    return f"{ts_code}|{end_date}|{symbol}"


def daily_id(ts_code: str, trade_date: str) -> str:
    return f"{ts_code}|{trade_date}"


def nav_id(ts_code: str, nav_date: str) -> str:
    return f"{ts_code}|{nav_date}"
