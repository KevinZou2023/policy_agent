"""Fundamentals (overview, balance sheet, cashflow, income statement) via AKShare.

Returns the same string-with-CSV format the upstream yfinance provider uses,
so the analyst prompts don't have to branch on vendor.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Optional

import pandas as pd

from ._akshare_common import (
    ak_retry,
    empty_response,
    format_csv_with_header,
    get_akshare,
)
from .ticker_utils import (
    Market,
    detect_market,
    normalize_for_akshare,
)


def _safe_get(d: dict, key: str, default=None):
    """``d.get(key, default)`` that also coerces ``''`` and ``'-'`` to default."""
    v = d.get(key, default)
    if v in ("", "-", None):
        return default
    return v


def _fetch_individual_info(code: str) -> dict:
    """Pull basic listing info + key ratios via stock_individual_info_em.

    Returns a dict keyed by 项目 (item name) → 值 (value).
    """
    ak = get_akshare()
    df = ak_retry(lambda: ak.stock_individual_info_em(symbol=code))
    if df is None or df.empty:
        return {}
    return {row["item"]: row["value"] for _, row in df.iterrows() if "item" in row and "value" in row}


def _fetch_pe_pb_indicators(code: str) -> dict:
    """Pull PE/PB/PS/股息率 from stock_a_lg_indicator (lixinger free endpoint)."""
    ak = get_akshare()
    try:
        df = ak_retry(lambda: ak.stock_a_indicator_lg(symbol=code))
    except Exception:
        return {}
    if df is None or df.empty:
        return {}
    latest = df.sort_values("trade_date").iloc[-1].to_dict()
    return {
        "PE (TTM)": latest.get("pe_ttm"),
        "PE": latest.get("pe"),
        "PB": latest.get("pb"),
        "PS (TTM)": latest.get("ps_ttm"),
        "PS": latest.get("ps"),
        "Dividend Yield": latest.get("dv_ratio"),
        "Total Market Cap": latest.get("total_mv"),
        "Trade Date": str(latest.get("trade_date")),
    }


def get_fundamentals(
    ticker: Annotated[str, "ticker symbol"],
    curr_date: Annotated[str, "current date YYYY-mm-dd"] = None,
) -> str:
    """Return a one-pager of basic listing info + valuation ratios."""
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(
            f"AKShare fundamentals only support A-share tickers; got {ticker!r}."
        )

    code = normalize_for_akshare(ticker)

    try:
        info = _fetch_individual_info(code)
    except Exception as exc:  # noqa: BLE001
        info = {}
        info_error = str(exc)
    else:
        info_error = None

    try:
        ratios = _fetch_pe_pb_indicators(code)
    except Exception as exc:  # noqa: BLE001
        ratios = {}
        ratios_error = str(exc)
    else:
        ratios_error = None

    if not info and not ratios:
        return empty_response(
            f"AKShare returned no fundamentals for {ticker} "
            f"(info_error={info_error}, ratios_error={ratios_error})."
        )

    lines: list[str] = [f"# Company Fundamentals for {code} (A-share)"]
    if curr_date:
        lines.append(f"# Reference date: {curr_date}")
    lines.append(f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    if info:
        lines.append("## Listing & Profile")
        for key in (
            "股票简称", "总股本", "流通股", "总市值", "流通市值",
            "行业", "上市时间", "所处行业",
        ):
            if key in info:
                lines.append(f"{key}: {info[key]}")
        lines.append("")

    if ratios:
        lines.append("## Valuation Ratios")
        for k, v in ratios.items():
            if v is not None:
                lines.append(f"{k}: {v}")
        lines.append("")

    return "\n".join(lines)


def _fetch_financial_statement(
    code: str, statement: str, freq: str
) -> pd.DataFrame:
    """Fetch one of balance sheet / cashflow / income statement via AKShare.

    AKShare's three endpoints share a common shape: rows are line items,
    columns are reporting periods. We return them as-is so the LLM can read
    period-over-period changes naturally.
    """
    ak = get_akshare()
    fn_name = {
        "balance": "stock_balance_sheet_by_report_em",
        "cashflow": "stock_cash_flow_sheet_by_report_em",
        "income": "stock_profit_sheet_by_report_em",
    }[statement]
    fetcher = getattr(ak, fn_name)
    # AKShare's by_report_em endpoints want the symbol prefixed with SH/SZ.
    head = code[0]
    if head in ("6", "9"):
        prefixed = f"SH{code}"
    elif head in ("0", "2", "3"):
        prefixed = f"SZ{code}"
    elif head in ("4", "8"):
        prefixed = f"BJ{code}"
    else:
        prefixed = code
    df = ak_retry(lambda: fetcher(symbol=prefixed))
    if df is None or df.empty:
        return pd.DataFrame()

    # ``REPORT_DATE`` is the period end. Filter quarterly vs annual.
    if "REPORT_DATE" in df.columns:
        df["REPORT_DATE"] = pd.to_datetime(df["REPORT_DATE"], errors="coerce")
        if freq.lower() == "annual":
            df = df[df["REPORT_DATE"].dt.month == 12]
        df = df.sort_values("REPORT_DATE", ascending=False).head(8)

    return df


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "YYYY-MM-DD"] = None,
) -> str:
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"AKShare balance sheet only supports A-share; got {ticker!r}.")

    code = normalize_for_akshare(ticker)
    df = _fetch_financial_statement(code, "balance", freq)
    if df.empty:
        return empty_response(f"No balance sheet data for {ticker}.")
    return format_csv_with_header(
        df, title=f"A-share Balance Sheet for {code} ({freq})"
    )


def get_cashflow(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "YYYY-MM-DD"] = None,
) -> str:
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"AKShare cashflow only supports A-share; got {ticker!r}.")

    code = normalize_for_akshare(ticker)
    df = _fetch_financial_statement(code, "cashflow", freq)
    if df.empty:
        return empty_response(f"No cashflow data for {ticker}.")
    return format_csv_with_header(
        df, title=f"A-share Cash Flow Statement for {code} ({freq})"
    )


def get_income_statement(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
    curr_date: Annotated[str, "YYYY-MM-DD"] = None,
) -> str:
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"AKShare income statement only supports A-share; got {ticker!r}.")

    code = normalize_for_akshare(ticker)
    df = _fetch_financial_statement(code, "income", freq)
    if df.empty:
        return empty_response(f"No income statement data for {ticker}.")
    return format_csv_with_header(
        df, title=f"A-share Income Statement for {code} ({freq})"
    )


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol"],
) -> str:
    """A-share equivalent of insider transactions: 龙虎榜 (Dragon-Tiger list).

    The Dragon-Tiger list captures the top buying/selling brokerage seats
    for any stock that triggered the daily abnormal-trading thresholds.
    It is the closest public analogue to insider activity for A-share.
    """
    market = detect_market(ticker)
    if market != Market.A_SHARE:
        return empty_response(f"AKShare insider data only supports A-share; got {ticker!r}.")

    ak = get_akshare()
    code = normalize_for_akshare(ticker)
    try:
        df = ak_retry(lambda: ak.stock_lhb_stock_detail_em(symbol=code))
    except Exception as exc:  # noqa: BLE001
        return empty_response(f"AKShare 龙虎榜 fetch failed for {ticker}: {exc}")

    if df is None or df.empty:
        return empty_response(
            f"No 龙虎榜 (Dragon-Tiger) records for {ticker} — typically means the "
            f"stock has not triggered abnormal-trading thresholds recently."
        )

    df = df.head(20)  # last 20 records is plenty for the LLM
    return format_csv_with_header(
        df, title=f"A-share 龙虎榜 (Dragon-Tiger top-seat activity) for {code}"
    )
