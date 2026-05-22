"""Stock OHLCV + technical indicators via AKShare.

The two functions exported here match the upstream signatures used in
:mod:`tradingagents.dataflows.interface` so they can be plugged into
``VENDOR_METHODS`` without any agent-side changes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

import pandas as pd
from dateutil.relativedelta import relativedelta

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
    normalize_for_hk,
)

# Map AKShare's Chinese column names to the English names downstream
# (stockstats, the analyst prompts, the report renderer) expect.
_OHLCV_COLUMN_MAP = {
    "日期": "Date",
    "开盘": "Open",
    "最高": "High",
    "最低": "Low",
    "收盘": "Close",
    "成交量": "Volume",
    "成交额": "Amount",
    "振幅": "Amplitude",
    "涨跌幅": "PctChange",
    "涨跌额": "Change",
    "换手率": "Turnover",
}


def _fetch_a_share_history(
    code: str,
    start_date: str,
    end_date: str,
    adjust: str = "qfq",
) -> pd.DataFrame:
    """Fetch daily OHLCV for an A-share ticker. ``adjust`` is forward-adjustment by default."""
    ak = get_akshare()
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")
    df = ak_retry(
        lambda: ak.stock_zh_a_hist(
            symbol=code, period="daily", start_date=start, end_date=end, adjust=adjust
        )
    )
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=_OHLCV_COLUMN_MAP)
    return df


def _fetch_hk_history(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    ak = get_akshare()
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")
    df = ak_retry(
        lambda: ak.stock_hk_hist(
            symbol=code, period="daily", start_date=start, end_date=end, adjust="qfq"
        )
    )
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=_OHLCV_COLUMN_MAP)
    return df


def get_stock_data(
    symbol: Annotated[str, "ticker symbol"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd"],
    end_date: Annotated[str, "End date in yyyy-mm-dd"],
) -> str:
    """OHLCV data for an A-share or HK ticker. Returns CSV with markdown header."""
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    market = detect_market(symbol)
    if market == Market.A_SHARE:
        code = normalize_for_akshare(symbol)
        df = _fetch_a_share_history(code, start_date, end_date)
        market_label = "A-Share"
    elif market == Market.HONG_KONG:
        code = normalize_for_hk(symbol)
        df = _fetch_hk_history(code, start_date, end_date)
        market_label = "Hong Kong"
    else:
        return empty_response(
            f"Symbol {symbol!r} is not an A-share or Hong Kong instrument; "
            "use the yfinance / alpha_vantage vendor instead."
        )

    if df.empty:
        return empty_response(
            f"No data returned by AKShare for {symbol} between {start_date} and {end_date}."
        )

    # Round numerics for compactness in the LLM context.
    for col in ("Open", "High", "Low", "Close", "Amplitude", "PctChange", "Change", "Turnover"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

    return format_csv_with_header(
        df, title=f"{market_label} stock data for {symbol} from {start_date} to {end_date}"
    )


# --- technical indicators -------------------------------------------------

# Match the upstream best_ind_params keys + descriptions so the LLM gets the
# exact same prompt regardless of vendor. The dict is duplicated rather than
# imported because upstream's copy lives next to yfinance's bulk-fetcher and
# carrying the import would create a vendor → vendor coupling.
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
    """Compute a stockstats indicator series for an A-share / HK ticker."""
    if indicator not in _INDICATOR_DESCRIPTIONS:
        raise ValueError(
            f"Indicator {indicator!r} is not supported. "
            f"Choose one of: {sorted(_INDICATOR_DESCRIPTIONS)}"
        )

    end_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    # Pull a longer window so SMA(200) etc. have warm-up data.
    fetch_start = (end_date_dt - relativedelta(days=look_back_days + 250)).strftime("%Y-%m-%d")
    fetch_end = end_date_dt.strftime("%Y-%m-%d")

    market = detect_market(symbol)
    if market == Market.A_SHARE:
        df = _fetch_a_share_history(normalize_for_akshare(symbol), fetch_start, fetch_end)
    elif market == Market.HONG_KONG:
        df = _fetch_hk_history(normalize_for_hk(symbol), fetch_start, fetch_end)
    else:
        return empty_response(
            f"Symbol {symbol!r} is not an A-share or HK instrument."
        )

    if df.empty:
        return empty_response(f"No price data for {symbol}; cannot compute {indicator}.")

    from stockstats import wrap

    # stockstats expects lowercase column names.
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    sdf = wrap(df)
    sdf[indicator]  # trigger computation; mutates sdf in place

    # Iterate via iterrows() rather than ``sdf[["Date", indicator]]`` —
    # stockstats overrides ``__getitem__`` to parse column names as
    # indicator specs, so a multi-column subscript with "date" raises
    # "Invalid number of return arguments after parsing column name: 'date'".
    # ``iterrows()`` returns plain Series and bypasses that override.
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
        f"## {indicator} values for {symbol} from {window_start} to {fetch_end}:\n\n"
        f"{body}\n\n"
        f"{_INDICATOR_DESCRIPTIONS[indicator]}"
    )
