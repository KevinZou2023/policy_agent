"""Sync ETF data into ``storage.docs()`` collections.

Each ``sync_*`` function does the same dance:
    1. Try Tushare. If the account has the credit tier, this is the
       authoritative source.
    2. On :class:`TushareQuotaError` (account too low for the endpoint)
       fall through to AKShare. Other Tushare errors propagate.
    3. Normalise the resulting DataFrame to the doc shape declared in
       :mod:`tradingagents.etf.schema` and upsert one doc per natural key.

Functions return a small dict so the CLI can print a one-line summary.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from tradingagents import storage
from tradingagents.dataflows.china import akshare_etf, tushare_etf
from tradingagents.dataflows.china._tushare_common import (
    TushareConfigError,
    TushareQuotaError,
)

from . import schema

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _upsert(collection: str, doc_id: str, body: dict) -> None:
    """Upsert by ``_id`` — works for both Mongo and the file backend."""
    body = {**body, "_id": doc_id, "synced_at": _now_iso()}
    docs = storage.docs()
    if docs.get(collection, doc_id) is None:
        docs.insert(collection, body)
    else:
        docs.update(collection, doc_id, body)


def _try_tushare(fn, *, fallback_msg: str):
    """Run a Tushare call and return ``(df, source)``.

    ``source`` is ``"tushare"`` on success and ``None`` when we should fall
    through to AKShare. ``TushareConfigError`` (no token / not installed) is
    also treated as a soft fall-through so the sync still works on machines
    that only have AKShare available.
    """
    try:
        df = fn()
        return df, "tushare"
    except TushareQuotaError as exc:
        logger.warning("Tushare quota: %s — %s", exc, fallback_msg)
        return None, None
    except TushareConfigError as exc:
        logger.warning("Tushare unavailable (%s); %s", exc, fallback_msg)
        return None, None


def _rows(df: pd.DataFrame):
    """Iterate DataFrame rows as plain dicts (handles NaN → None)."""
    for _, row in df.iterrows():
        yield {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}


# ---------------------------------------------------------------------------
# sync functions
# ---------------------------------------------------------------------------


def sync_basic(ts_codes: Optional[list[str]] = None) -> dict:
    """Sync ETF master list. ``ts_codes`` filters to specific funds."""
    df, source = _try_tushare(
        tushare_etf.list_etf_basic, fallback_msg="trying AKShare for ETF list"
    )
    if df is None or df.empty:
        df = akshare_etf.list_etf_basic()
        source = "akshare"

    if df is None or df.empty:
        return {"collection": schema.ETF_BASIC, "source": source, "written": 0}

    if ts_codes:
        df = df[df["ts_code"].isin(ts_codes)]

    written = 0
    for row in _rows(df):
        ts_code = row.get("ts_code")
        if not ts_code:
            continue
        _upsert(
            schema.ETF_BASIC,
            schema.basic_id(ts_code),
            {**row, "source": source},
        )
        written += 1

    return {"collection": schema.ETF_BASIC, "source": source, "written": written}


def sync_constituents(index_code: str, trade_date: str) -> dict:
    """Sync index constituents for one trade date."""
    df, source = _try_tushare(
        lambda: tushare_etf.get_index_weight(index_code, trade_date),
        fallback_msg=f"trying AKShare for {index_code} constituents",
    )
    if df is None or df.empty:
        df = akshare_etf.get_index_weight(index_code, trade_date)
        source = "akshare"

    if df is None or df.empty:
        return {"collection": schema.ETF_CONSTITUENTS, "source": source, "written": 0}

    written = 0
    for row in _rows(df):
        td = str(row.get("trade_date") or trade_date.replace("-", ""))
        con = row.get("con_code")
        idx = row.get("index_code") or index_code
        if not con:
            continue
        _upsert(
            schema.ETF_CONSTITUENTS,
            schema.constituent_id(idx, td, con),
            {**row, "index_code": idx, "trade_date": td, "source": source},
        )
        written += 1
    return {"collection": schema.ETF_CONSTITUENTS, "source": source, "written": written}


def sync_holdings(ts_code: str, period: Optional[str] = None) -> dict:
    """Sync ETF quarterly portfolio. ``period`` filters to a specific quarter."""
    df, source = _try_tushare(
        lambda: tushare_etf.get_fund_portfolio(ts_code, period=period),
        fallback_msg=f"trying AKShare for {ts_code} holdings",
    )
    if df is None or df.empty:
        year = period[:4] if period else None
        df = akshare_etf.get_fund_portfolio(ts_code, year=year)
        source = "akshare"

    if df is None or df.empty:
        return {"collection": schema.ETF_HOLDINGS, "source": source, "written": 0}

    written = 0
    for row in _rows(df):
        end_date = row.get("end_date")
        symbol = row.get("symbol")
        if not end_date or not symbol:
            continue
        _upsert(
            schema.ETF_HOLDINGS,
            schema.holding_id(ts_code, str(end_date), str(symbol)),
            {**row, "ts_code": ts_code, "source": source},
        )
        written += 1
    return {"collection": schema.ETF_HOLDINGS, "source": source, "written": written}


def sync_daily(ts_code: str, start_date: str, end_date: str) -> dict:
    """Sync ETF daily OHLCV between ``start_date`` and ``end_date`` (YYYY-MM-DD)."""
    df, source = _try_tushare(
        lambda: tushare_etf.get_fund_daily(ts_code, start_date, end_date),
        fallback_msg=f"trying AKShare for {ts_code} daily",
    )
    if df is None or df.empty:
        df = akshare_etf.get_fund_daily(ts_code, start_date, end_date)
        source = "akshare"

    if df is None or df.empty:
        return {"collection": schema.ETF_DAILY, "source": source, "written": 0}

    written = 0
    for row in _rows(df):
        td = str(row.get("trade_date"))
        if not td or td == "None":
            continue
        _upsert(
            schema.ETF_DAILY,
            schema.daily_id(ts_code, td),
            {**row, "ts_code": ts_code, "source": source},
        )
        written += 1
    return {"collection": schema.ETF_DAILY, "source": source, "written": written}


def sync_nav(ts_code: str, start_date: str, end_date: str) -> dict:
    """Sync fund NAV history between ``start_date`` and ``end_date`` (YYYY-MM-DD)."""
    df, source = _try_tushare(
        lambda: tushare_etf.get_fund_nav(ts_code, start_date, end_date),
        fallback_msg=f"trying AKShare for {ts_code} NAV",
    )
    if df is None or df.empty:
        df = akshare_etf.get_fund_nav(ts_code, start_date, end_date)
        source = "akshare"

    if df is None or df.empty:
        return {"collection": schema.ETF_NAV, "source": source, "written": 0}

    written = 0
    for row in _rows(df):
        nav_date = str(row.get("nav_date"))
        if not nav_date or nav_date == "None":
            continue
        _upsert(
            schema.ETF_NAV,
            schema.nav_id(ts_code, nav_date),
            {**row, "ts_code": ts_code, "source": source},
        )
        written += 1
    return {"collection": schema.ETF_NAV, "source": source, "written": written}
