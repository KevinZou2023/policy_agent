"""DataFeed — daily bars indexed by date.

Resolution order (per instrument):
    1. ``storage.docs("etf_daily")`` — when synced via the ETF pipeline.
    2. Live fetch — ETF tickers (5xx / 15x / 16x prefix) go through
       ``tushare_etf`` → ``akshare_etf``; plain-stock tickers go through
       ``tushare.daily`` directly (lowercase column names so we can share
       the same bar dict shape).

Bars are returned as plain dicts with keys ``open / high / low / close /
pre_close / vol / amount`` so strategies don't bind to a pandas type.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import pandas as pd

from tradingagents import storage
from tradingagents.dataflows.china import akshare_etf, tushare_etf
from tradingagents.dataflows.china._tushare_common import (
    TushareConfigError,
    TushareQuotaError,
    get_tushare_pro,
    to_tushare_date,
    ts_call,
)

logger = logging.getLogger(__name__)


# 5xx (SSE ETF), 15x/16x (SZSE ETF) — anything else 6-digit is treated as a stock.
_ETF_PREFIX_RE = re.compile(r"^(5\d{5}|1[56]\d{4})$")


def _is_etf_code(ts_code: str) -> bool:
    bare = ts_code.split(".")[0]
    return bool(_ETF_PREFIX_RE.match(bare))


class DataFeed:
    """Loads daily bars for one or more instruments over a date window."""

    def __init__(self, ts_codes: list[str], start_date: str, end_date: str):
        self.ts_codes = list(ts_codes)
        self.start_date = start_date
        self.end_date = end_date
        # ts_code -> date(YYYY-MM-DD) -> bar dict
        self._bars: dict[str, dict[str, dict]] = {}

    def preload(self) -> None:
        for code in self.ts_codes:
            self._bars[code] = self._load_one(code)

    def bars_on(self, date: str) -> dict[str, dict]:
        out = {}
        for code, series in self._bars.items():
            bar = series.get(date)
            if bar is not None:
                out[code] = bar
        return out

    def has_data(self, date: str) -> bool:
        return any(date in series for series in self._bars.values())

    # --- loaders --------------------------------------------------------

    def _load_one(self, ts_code: str) -> dict[str, dict]:
        """Try storage first, fall back to live fetch."""
        cached = self._from_storage(ts_code)
        if cached:
            return cached
        return self._from_live(ts_code)

    def _from_storage(self, ts_code: str) -> dict[str, dict]:
        docs = storage.docs()
        start = self.start_date.replace("-", "")
        end = self.end_date.replace("-", "")
        rows = docs.find(
            "etf_daily",
            {
                "ts_code": ts_code,
                "trade_date": {"$gte": start, "$lte": end},
            },
            sort=[("trade_date", 1)],
        )
        if not rows:
            return {}
        out: dict[str, dict] = {}
        for r in rows:
            iso = _iso(str(r["trade_date"]))
            out[iso] = _coerce(r)
        return out

    def _from_live(self, ts_code: str) -> dict[str, dict]:
        if _is_etf_code(ts_code):
            df = self._fetch_etf_live(ts_code)
        else:
            df = self._fetch_stock_live(ts_code)

        if df is None or df.empty:
            logger.warning("DataFeed: no bars for %s in [%s, %s]", ts_code, self.start_date, self.end_date)
            return {}

        out: dict[str, dict] = {}
        for _, row in df.iterrows():
            iso = _iso(str(row["trade_date"]))
            out[iso] = _coerce(row.to_dict())
        return out

    def _fetch_etf_live(self, ts_code: str):
        df = None
        try:
            df = tushare_etf.get_fund_daily(ts_code, self.start_date, self.end_date)
        except (TushareConfigError, TushareQuotaError) as exc:
            logger.info("Tushare ETF daily unavailable for %s (%s); trying AKShare", ts_code, exc)
        if df is None or df.empty:
            df = akshare_etf.get_fund_daily(ts_code, self.start_date, self.end_date)
        return df

    def _fetch_stock_live(self, ts_code: str):
        """Plain A-share stock daily via Tushare's ``pro.daily``.

        We hit the API directly here (rather than reusing
        ``tushare_stock.get_stock_data``) because that wrapper returns a
        CSV-with-header string for the LLM tool layer; we need a raw
        DataFrame with lowercase column names matching the ETF feed.
        """
        try:
            pro = get_tushare_pro()
        except TushareConfigError as exc:
            logger.warning("Tushare unavailable for stock daily %s (%s)", ts_code, exc)
            return pd.DataFrame()

        df = ts_call(
            lambda: pro.daily(
                ts_code=ts_code,
                start_date=to_tushare_date(self.start_date),
                end_date=to_tushare_date(self.end_date),
            )
        )
        if df is None or df.empty:
            return pd.DataFrame()
        return df.sort_values("trade_date").reset_index(drop=True)


def _iso(yyyymmdd: str) -> str:
    s = re.sub(r"[^0-9]", "", yyyymmdd)
    if len(s) != 8:
        return yyyymmdd
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def _coerce(row: dict) -> dict:
    """Pull out the OHLCV fields we standardise on."""
    def _f(key: str) -> Optional[float]:
        v = row.get(key)
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        # pandas / Mongo can round-trip NaN as float("nan"); coerce to None.
        if f != f:  # NaN check
            return None
        return f

    return {
        "open": _f("open"),
        "high": _f("high"),
        "low": _f("low"),
        "close": _f("close"),
        "pre_close": _f("pre_close"),
        "vol": _f("vol"),
        "amount": _f("amount"),
    }
