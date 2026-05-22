"""Fundamentals via Tushare Pro.

Endpoints used:
    pro.stock_basic    — listing info (free tier)
    pro.daily_basic    — PE/PB/PS/turnover (free tier)
    pro.balancesheet   — quarterly balance sheet (2000+ 积分)
    pro.cashflow       — quarterly cashflow (2000+ 积分)
    pro.income         — quarterly income statement (2000+ 积分)
    pro.top_list       — 龙虎榜 daily (2000+ 积分)
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

import pandas as pd

from ._akshare_common import empty_response, format_csv_with_header
from ._tushare_common import get_tushare_pro, ts_call, to_tushare_date
from .ticker_utils import Market, detect_market, normalize_for_tushare


def _fetch_stock_basic(ts_code: str) -> dict:
    pro = get_tushare_pro()
    df = ts_call(lambda: pro.stock_basic(ts_code=ts_code))
    if df is None or df.empty:
        return {}
    return df.iloc[0].to_dict()


def _fetch_daily_basic(ts_code: str, trade_date: str | None = None) -> dict:
    """Pull the most recent ``daily_basic`` snapshot at or before ``trade_date``."""
    pro = get_tushare_pro()
    if trade_date:
        target = to_tushare_date(trade_date)
        # daily_basic for an exact date may be missing on weekends/holidays;
        # widen to a 10-day window and take the latest.
        end_dt = datetime.strptime(trade_date, "%Y-%m-%d")
        start = (end_dt.toordinal() - 10)
        start_str = datetime.fromordinal(start).strftime("%Y%m%d")
        df = ts_call(
            lambda: pro.daily_basic(ts_code=ts_code, start_date=start_str, end_date=target)
        )
    else:
        df = ts_call(lambda: pro.daily_basic(ts_code=ts_code))

    if df is None or df.empty:
        return {}
    df = df.sort_values("trade_date", ascending=False)
    return df.iloc[0].to_dict()


def get_fundamentals(
    ticker: Annotated[str, "ticker symbol"],
    curr_date: Annotated[str, "current date YYYY-mm-dd"] = None,
) -> str:
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"Tushare fundamentals only support A-share; got {ticker!r}.")

    ts_code = normalize_for_tushare(ticker)
    basic = _fetch_stock_basic(ts_code)
    daily = _fetch_daily_basic(ts_code, curr_date)

    if not basic and not daily:
        return empty_response(f"Tushare returned no fundamentals for {ticker}.")

    lines = [
        f"# Company Fundamentals for {ts_code} (A-share, Tushare)",
    ]
    if curr_date:
        lines.append(f"# Reference date: {curr_date}")
    lines.append(f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    if basic:
        lines.append("## Listing & Profile")
        for key in ("name", "fullname", "industry", "area", "market", "list_date", "exchange"):
            if key in basic and basic[key]:
                lines.append(f"{key}: {basic[key]}")
        lines.append("")

    if daily:
        lines.append("## Valuation Snapshot")
        ratio_keys = [
            ("pe", "PE"),
            ("pe_ttm", "PE (TTM)"),
            ("pb", "PB"),
            ("ps", "PS"),
            ("ps_ttm", "PS (TTM)"),
            ("dv_ratio", "Dividend Yield (%)"),
            ("dv_ttm", "Dividend Yield TTM (%)"),
            ("turnover_rate", "Turnover Rate (%)"),
            ("volume_ratio", "Volume Ratio"),
            ("total_mv", "Total Market Cap (10k CNY)"),
            ("circ_mv", "Circulating Market Cap (10k CNY)"),
            ("trade_date", "Snapshot Date"),
        ]
        for key, label in ratio_keys:
            value = daily.get(key)
            if value not in (None, "", float("nan")) and not (isinstance(value, float) and pd.isna(value)):
                lines.append(f"{label}: {value}")
        lines.append("")

    return "\n".join(lines)


def _fetch_statement(
    endpoint_name: str,
    ts_code: str,
    freq: str,
    curr_date: str | None = None,
) -> pd.DataFrame:
    """Common helper for balancesheet / cashflow / income endpoints.

    Point-in-time semantics:
        If ``curr_date`` is set, drop rows where ``ann_date > curr_date``
        — the announcement hadn't happened yet on the simulated trading
        day, so the model couldn't have known the figures. Without this
        filter, historical batches receive future-leaked financials.

    Also handles ``end_date`` corrections: Tushare may return multiple
    rows for the same ``end_date`` if a company filed an amendment. We
    keep the one with the latest ``ann_date <= curr_date``.
    """
    pro = get_tushare_pro()
    fn = getattr(pro, endpoint_name)
    df = ts_call(lambda: fn(ts_code=ts_code))
    if df is None or df.empty:
        return pd.DataFrame()

    if curr_date and "ann_date" in df.columns:
        cutoff = curr_date.replace("-", "")
        df = df[df["ann_date"].astype(str) <= cutoff]
        # Same-end_date amendments: keep latest ann_date.
        if "end_date" in df.columns and not df.empty:
            df = (
                df.sort_values(["end_date", "ann_date"], ascending=[True, True])
                .groupby("end_date", as_index=False)
                .tail(1)
                .sort_values("end_date", ascending=False)
            )

    if freq.lower() == "annual" and "end_date" in df.columns:
        df = df[df["end_date"].astype(str).str.endswith("1231")]
    return df.head(8)


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "YYYY-MM-DD"] = None,
) -> str:
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"Tushare balance sheet only supports A-share; got {ticker!r}.")
    ts_code = normalize_for_tushare(ticker)
    df = _fetch_statement("balancesheet", ts_code, freq, curr_date=curr_date)
    if df.empty:
        return empty_response(f"No balance sheet for {ticker} via Tushare.")
    return format_csv_with_header(df, title=f"A-share Balance Sheet for {ts_code} ({freq}, Tushare)")


def get_cashflow(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "YYYY-MM-DD"] = None,
) -> str:
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"Tushare cashflow only supports A-share; got {ticker!r}.")
    ts_code = normalize_for_tushare(ticker)
    df = _fetch_statement("cashflow", ts_code, freq, curr_date=curr_date)
    if df.empty:
        return empty_response(f"No cashflow for {ticker} via Tushare.")
    return format_csv_with_header(df, title=f"A-share Cash Flow Statement for {ts_code} ({freq}, Tushare)")


def get_income_statement(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "YYYY-MM-DD"] = None,
) -> str:
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"Tushare income statement only supports A-share; got {ticker!r}.")
    ts_code = normalize_for_tushare(ticker)
    df = _fetch_statement("income", ts_code, freq, curr_date=curr_date)
    if df.empty:
        return empty_response(f"No income statement for {ticker} via Tushare.")
    return format_csv_with_header(df, title=f"A-share Income Statement for {ts_code} ({freq}, Tushare)")


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol"],
) -> str:
    """A-share insider proxy: 龙虎榜 (top_list) entries for the ticker.

    Free tier returns nothing; 2000+ 积分 returns top buying / selling
    brokerage seats per abnormal-trading day.
    """
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"Tushare 龙虎榜 only supports A-share; got {ticker!r}.")

    pro = get_tushare_pro()
    ts_code = normalize_for_tushare(ticker)
    # top_list requires either a trade_date or a ts_code window. We use
    # the last 90 days as the window.
    today = datetime.now().strftime("%Y%m%d")
    df = ts_call(lambda: pro.top_list(ts_code=ts_code, end_date=today))
    if df is None or df.empty:
        return empty_response(
            f"No 龙虎榜 records for {ticker} via Tushare (free tier returns nothing here)."
        )
    return format_csv_with_header(
        df.head(20), title=f"A-share 龙虎榜 for {ts_code} (Tushare)"
    )
