"""Trading calendar — Tushare-backed, cached in ``storage.docs("trade_calendar")``.

Used by the backtest engine to step from one trading day to the next
without hard-coding holidays. Falls back to weekday-based filtering when
Tushare isn't configured, which is good enough for the smoke tests.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from tradingagents import storage
from tradingagents.dataflows.china._tushare_common import (
    TushareConfigError,
    get_tushare_pro,
    to_tushare_date,
    ts_call,
)

logger = logging.getLogger(__name__)

COLLECTION = "trade_calendar"


def trading_days(start_date: str, end_date: str, exchange: str = "SSE") -> list[str]:
    """List of trading days in ``YYYY-MM-DD`` between (inclusive) dates.

    Order: ascending. Tries Tushare first (caching results to storage by
    ``(exchange, cal_date)``), falls back to weekday-only filtering when
    Tushare is unavailable.
    """
    cached = _read_cached(start_date, end_date, exchange)
    if cached:
        return cached

    try:
        pro = get_tushare_pro()
    except TushareConfigError as exc:
        logger.warning("Tushare unavailable for calendar (%s); using weekday fallback", exc)
        return _weekday_range(start_date, end_date)

    df = ts_call(
        lambda: pro.trade_cal(
            exchange=exchange,
            start_date=to_tushare_date(start_date),
            end_date=to_tushare_date(end_date),
            is_open="1",
        )
    )
    if df is None or df.empty:
        return _weekday_range(start_date, end_date)

    days = sorted({_iso(d) for d in df["cal_date"].astype(str).tolist()})
    _write_cache(days, exchange)
    return days


# ---------------------------------------------------------------------------
# storage cache
# ---------------------------------------------------------------------------


def _read_cached(start_date: str, end_date: str, exchange: str) -> list[str] | None:
    """Return cached trading days if the requested window is fully covered."""
    docs = storage.docs()
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")
    rows = docs.find(
        COLLECTION,
        {
            "exchange": exchange,
            "cal_date": {"$gte": start, "$lte": end},
        },
        sort=[("cal_date", 1)],
    )
    if not rows:
        return None

    days = [_iso(r["cal_date"]) for r in rows if r.get("is_open") in (1, "1")]
    # Cache hit only when both ends are present — otherwise we'd silently
    # miss new dates beyond what we've fetched before.
    if not days:
        return None
    if days[0] > start_date or days[-1] < _last_weekday_on_or_before(end_date):
        return None
    return days


def _write_cache(days: list[str], exchange: str) -> None:
    docs = storage.docs()
    for d in days:
        cal_date = d.replace("-", "")
        _id = f"{exchange}|{cal_date}"
        if docs.get(COLLECTION, _id) is None:
            docs.insert(COLLECTION, {"_id": _id, "exchange": exchange, "cal_date": cal_date, "is_open": 1})


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _iso(yyyymmdd: str) -> str:
    s = str(yyyymmdd)
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def _weekday_range(start_date: str, end_date: str) -> list[str]:
    out = []
    a = datetime.strptime(start_date, "%Y-%m-%d")
    b = datetime.strptime(end_date, "%Y-%m-%d")
    while a <= b:
        if a.weekday() < 5:
            out.append(a.strftime("%Y-%m-%d"))
        a += timedelta(days=1)
    return out


def _last_weekday_on_or_before(date_str: str) -> str:
    d = datetime.strptime(date_str, "%Y-%m-%d")
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")
