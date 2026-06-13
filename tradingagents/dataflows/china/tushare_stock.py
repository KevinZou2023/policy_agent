"""Stock OHLCV + technical indicators via Tushare Pro.

Same signatures as the upstream / AKShare providers so it slots into
``VENDOR_METHODS`` transparently. When Tushare is unconfigured or its
quota is exhausted, the vendor router falls through to AKShare.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

import pandas as pd
from dateutil.relativedelta import relativedelta

from ._akshare_common import format_csv_with_header, empty_response
from ._tushare_common import get_tushare_pro, ts_call, to_tushare_date
from .ticker_utils import (
    Market,
    detect_market,
    normalize_for_tushare,
)


# Tushare daily columns: ts_code, trade_date, open, high, low, close,
# pre_close, change, pct_chg, vol, amount.
_DAILY_COLUMN_RENAME = {
    "trade_date": "Date",
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "vol": "Volume",
    "amount": "Amount",
    "pct_chg": "PctChange",
    "change": "Change",
    "pre_close": "PreClose",
}


import re as _re

# 5xx (SSE) / 15x,16x (SZSE) funds are ETFs — their OHLCV lives behind
# Tushare's pro.fund_daily, NOT pro.daily (which only knows equities and
# returns empty for fund codes). Same column schema, so the rename/sort
# below works for both once we pick the right endpoint.
_ETF_CODE_RE = _re.compile(r"^(5\d{5}|1[56]\d{4})$")


def _is_etf_code(ts_code: str) -> bool:
    return bool(_ETF_CODE_RE.match(ts_code.split(".")[0]))


def _fetch_daily(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    start = to_tushare_date(start_date)
    end = to_tushare_date(end_date)
    if _is_etf_code(ts_code):
        # ETF: pro.fund_daily (returns the same columns as pro.daily).
        from .tushare_etf import get_fund_daily
        df = get_fund_daily(ts_code, start_date, end_date)
    else:
        pro = get_tushare_pro()
        df = ts_call(
            lambda: pro.daily(ts_code=ts_code, start_date=start, end_date=end)
        )
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=_DAILY_COLUMN_RENAME)
    # Tushare returns rows newest-first; reverse to chronological for stockstats.
    df = df.sort_values("Date").reset_index(drop=True)
    # Convert YYYYMMDD strings to ISO dates.
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    return df


def get_stock_data(
    symbol: Annotated[str, "ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd"],
    end_date: Annotated[str, "End date in yyyy-mm-dd"],
) -> str:
    """A-share OHLCV via Tushare. Returns CSV with markdown header."""
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    market = detect_market(symbol)
    if market != Market.A_SHARE:
        return empty_response(
            f"Tushare A-share endpoint only supports A-share tickers; got {symbol!r}."
        )

    ts_code = normalize_for_tushare(symbol)
    df = _fetch_daily(ts_code, start_date, end_date)

    if df.empty:
        return empty_response(
            f"Tushare returned no data for {symbol} between {start_date} and {end_date}."
        )

    for col in ("Open", "High", "Low", "Close", "PctChange", "Change", "PreClose"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

    return format_csv_with_header(
        df, title=f"A-Share stock data for {symbol} (Tushare {ts_code}) from {start_date} to {end_date}"
    )


# --- technical indicators -------------------------------------------------

# Same indicator metadata as the AKShare provider, kept in sync by hand
# (we deliberately don't import from akshare_stock to avoid coupling
# vendors). When upstream renames an indicator, update both.
_INDICATOR_DESCRIPTIONS = {
    "close_50_sma": "50 SMA: medium-term trend; combine with faster signals.",
    "close_200_sma": "200 SMA: long-term trend benchmark; slow but reliable.",
    "close_10_ema": "10 EMA: short-term momentum; noisy alone.",
    "macd": "MACD: trend-momentum via EMA differences; watch crossovers/divergence.",
    "macds": "MACD Signal: smoothed MACD; crossover with MACD line triggers signals.",
    "macdh": "MACD Histogram: gap between MACD and signal; divergence early warning.",
    "rsi": "RSI: 70/30 overbought-oversold; cross-check with trend.",
    "boll": "Bollinger Middle (20 SMA): dynamic benchmark for the bands.",
    "boll_ub": "Bollinger Upper (+2σ): potential overbought / breakout.",
    "boll_lb": "Bollinger Lower (-2σ): potential oversold.",
    "atr": "ATR: realised volatility; used to size stops.",
    "vwma": "VWMA: volume-weighted moving average; confirms trend with volume.",
    "mfi": "MFI: 80/20 momentum + volume oscillator; divergence is the key signal.",
}


def get_indicators(
    symbol: Annotated[str, "ticker symbol"],
    indicator: Annotated[str, "stockstats indicator name"],
    curr_date: Annotated[str, "current date YYYY-mm-dd"],
    look_back_days: Annotated[int, "lookback window in days"],
) -> str:
    if indicator not in _INDICATOR_DESCRIPTIONS:
        raise ValueError(
            f"Indicator {indicator!r} is not supported. "
            f"Choose one of: {sorted(_INDICATOR_DESCRIPTIONS)}"
        )

    end_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    fetch_start = (end_date_dt - relativedelta(days=look_back_days + 250)).strftime("%Y-%m-%d")
    fetch_end = end_date_dt.strftime("%Y-%m-%d")

    market = detect_market(symbol)
    if market != Market.A_SHARE:
        return empty_response(
            f"Tushare indicators only support A-share tickers; got {symbol!r}."
        )

    ts_code = normalize_for_tushare(symbol)
    df = _fetch_daily(ts_code, fetch_start, fetch_end)

    if df.empty:
        return empty_response(f"No price data for {symbol}; cannot compute {indicator}.")

    from stockstats import wrap

    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume",
    })
    sdf = wrap(df)
    sdf[indicator]  # trigger; mutates sdf in place

    # Iterate via iterrows() rather than ``sdf[["Date", indicator]]`` —
    # stockstats overrides ``__getitem__`` to parse column names as
    # indicator specs, so a multi-column subscript with "date" raises
    # "Invalid number of return arguments after parsing column name: 'date'".
    window_start = (end_date_dt - relativedelta(days=look_back_days)).strftime("%Y-%m-%d")
    samples: list[tuple[str, float]] = []
    for _, row in sdf.iterrows():
        date_str = row["Date"]
        value = row[indicator]
        if pd.isna(value):
            continue
        if window_start <= date_str <= fetch_end:
            samples.append((date_str, float(value)))

    if not samples:
        return empty_response(
            f"No valid {indicator} samples between {window_start} and {fetch_end}."
        )

    body = "\n".join(f"{d}: {v:.4f}" for d, v in samples)
    return (
        f"## {indicator} values for {symbol} from {window_start} to {fetch_end} (Tushare):\n\n"
        f"{body}\n\n"
        f"{_INDICATOR_DESCRIPTIONS[indicator]}"
    )
