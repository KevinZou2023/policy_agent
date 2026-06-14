"""ETF OHLCV + technical indicators for the agent tool layer.

The backtest ``DataFeed`` already supports ETF bars through the ETF pipeline
(``etf_daily`` storage, Tushare ``fund_daily`` live fallback, AKShare fallback).
This module exposes the same data through the ``get_stock_data`` /
``get_indicators`` signatures used by analyst prompts.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated

import pandas as pd
from dateutil.relativedelta import relativedelta

from tradingagents.backtest.data_feed import DataFeed

from ._akshare_common import empty_response, format_csv_with_header
from .ticker_utils import Market, detect_market, normalize_for_tushare

_ETF_CODE_RE = re.compile(r"^(5\d{5}|1[56]\d{4})$")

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


def is_etf_symbol(symbol: str) -> bool:
    if detect_market(symbol) != Market.A_SHARE:
        return False
    try:
        code = normalize_for_tushare(symbol).split(".")[0]
    except ValueError:
        return False
    return bool(_ETF_CODE_RE.match(code))


def _fetch_etf_frame(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    ts_code = normalize_for_tushare(symbol)
    feed = DataFeed([ts_code], start_date, end_date)
    feed.preload()
    series = feed._bars.get(ts_code, {})
    if not series:
        return pd.DataFrame()

    rows = []
    for date in sorted(series):
        bar = series[date]
        rows.append(
            {
                "Date": date,
                "Open": bar.get("open"),
                "High": bar.get("high"),
                "Low": bar.get("low"),
                "Close": bar.get("close"),
                "PreClose": bar.get("pre_close"),
                "Volume": bar.get("vol"),
                "Amount": bar.get("amount"),
            }
        )
    return pd.DataFrame(rows)


def get_stock_data(
    symbol: Annotated[str, "ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd"],
    end_date: Annotated[str, "End date in yyyy-mm-dd"],
) -> str:
    """ETF OHLCV. Returns CSV with markdown header."""
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    if not is_etf_symbol(symbol):
        return empty_response(f"ETF market endpoint only supports ETF tickers; got {symbol!r}.")

    df = _fetch_etf_frame(symbol, start_date, end_date)
    if df.empty:
        return empty_response(f"No ETF data for {symbol} between {start_date} and {end_date}.")

    for col in ("Open", "High", "Low", "Close", "PreClose"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    return format_csv_with_header(
        df, title=f"A-share ETF data for {symbol} from {start_date} to {end_date}"
    )


def get_indicators(
    symbol: Annotated[str, "ticker symbol"],
    indicator: Annotated[str, "stockstats indicator name"],
    curr_date: Annotated[str, "current date YYYY-mm-dd"],
    look_back_days: Annotated[int, "lookback window in days"],
) -> str:
    """Compute a stockstats indicator series for an A-share ETF."""
    if indicator not in _INDICATOR_DESCRIPTIONS:
        raise ValueError(
            f"Indicator {indicator!r} is not supported. "
            f"Choose one of: {sorted(_INDICATOR_DESCRIPTIONS)}"
        )
    if not is_etf_symbol(symbol):
        return empty_response(f"ETF indicators only support ETF tickers; got {symbol!r}.")

    end_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    fetch_start = (end_date_dt - relativedelta(days=look_back_days + 250)).strftime("%Y-%m-%d")
    fetch_end = end_date_dt.strftime("%Y-%m-%d")
    df = _fetch_etf_frame(symbol, fetch_start, fetch_end)
    if df.empty:
        return empty_response(f"No ETF price data for {symbol}; cannot compute {indicator}.")

    from stockstats import wrap

    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    sdf = wrap(df)
    sdf[indicator]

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
        return empty_response(f"No valid {indicator} samples between {window_start} and {fetch_end}.")

    body = "\n".join(f"{d}: {v:.4f}" for d, v in samples)
    return (
        f"## {indicator} values for ETF {symbol} from {window_start} to {fetch_end}:\n\n"
        f"{body}\n\n"
        f"{_INDICATOR_DESCRIPTIONS[indicator]}"
    )
