"""ETF + index data via Tushare Pro.

Endpoints used here:
    fund_basic        — ETF master list (open to ~120 积分)
    fund_daily        — ETF daily OHLCV
    fund_nav          — Fund NAV (unit + accumulated)
    index_weight      — Index constituents + weights (needs 2000+ 积分)
    fund_portfolio    — Quarterly fund holdings (needs 2000+ 积分)

The two "needs 2000+" endpoints raise :class:`TushareQuotaError` when the
account doesn't have enough credits; ``tradingagents.etf.sync`` catches that
and falls through to AKShare.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ._tushare_common import (
    TushareConfigError,
    TushareQuotaError,
    get_tushare_pro,
    to_tushare_date,
    ts_call,
)

__all__ = [
    "TushareConfigError",
    "TushareQuotaError",
    "list_etf_basic",
    "get_index_weight",
    "get_fund_portfolio",
    "get_fund_daily",
    "get_fund_nav",
]


def list_etf_basic(market: str = "E", status: str = "L") -> pd.DataFrame:
    """ETF master list.

    Args:
        market: ``E`` = ETF (default). ``O`` = open-end, ``L`` = LOF.
        status: ``L`` listed, ``D`` delisted, ``P`` pending.
    """
    pro = get_tushare_pro()
    df = ts_call(lambda: pro.fund_basic(market=market, status=status))
    if df is None:
        return pd.DataFrame()
    return df


def get_index_weight(index_code: str, trade_date: str) -> pd.DataFrame:
    """Index constituent weights on a given trade date.

    Args:
        index_code: e.g. ``000300.SH`` for CSI 300.
        trade_date: ``YYYY-MM-DD`` or ``YYYYMMDD``.

    Returns columns: ``index_code, con_code, trade_date, weight``.
    Raises :class:`TushareQuotaError` when the account lacks the 2000-积分 tier.
    """
    pro = get_tushare_pro()
    td = to_tushare_date(trade_date) if "-" in trade_date else trade_date
    df = ts_call(lambda: pro.index_weight(index_code=index_code, trade_date=td))
    if df is None:
        return pd.DataFrame()
    return df


def get_fund_portfolio(ts_code: str, period: Optional[str] = None) -> pd.DataFrame:
    """Quarterly portfolio (top-10 stock holdings) for a fund.

    Args:
        ts_code: e.g. ``510300.SH``.
        period: ``YYYYMMDD`` quarter-end (e.g. ``20240331``). ``None`` returns
            all available periods.

    Raises :class:`TushareQuotaError` when the account lacks the 2000-积分 tier.
    """
    pro = get_tushare_pro()
    kwargs = {"ts_code": ts_code}
    if period:
        kwargs["period"] = to_tushare_date(period) if "-" in period else period
    df = ts_call(lambda: pro.fund_portfolio(**kwargs))
    if df is None:
        return pd.DataFrame()
    return df


def get_fund_daily(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """ETF daily OHLCV.

    Columns: ``ts_code, trade_date, pre_close, open, high, low, close, change,
    pct_chg, vol, amount``.
    """
    pro = get_tushare_pro()
    df = ts_call(
        lambda: pro.fund_daily(
            ts_code=ts_code,
            start_date=to_tushare_date(start_date),
            end_date=to_tushare_date(end_date),
        )
    )
    if df is None:
        return pd.DataFrame()
    # Tushare returns newest-first; flip to chronological so callers can use as-is.
    return df.sort_values("trade_date").reset_index(drop=True)


def get_fund_nav(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fund unit & accumulated NAV.

    Columns of interest: ``ts_code, nav_date, unit_nav, accum_nav, accum_div``.
    Tushare's fund_nav uses ``nav_date`` (not ``trade_date``).
    """
    pro = get_tushare_pro()
    df = ts_call(
        lambda: pro.fund_nav(
            ts_code=ts_code,
            start_date=to_tushare_date(start_date),
            end_date=to_tushare_date(end_date),
        )
    )
    if df is None:
        return pd.DataFrame()
    return df.sort_values("nav_date").reset_index(drop=True)
