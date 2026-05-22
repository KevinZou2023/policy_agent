"""HTTP routes for ETF sync + queries.

Sync calls are dispatched to a worker thread because Tushare / AKShare are
synchronous network clients and we don't want them blocking the FastAPI
event loop. Query endpoints read straight from ``storage.docs()``, which
is already a cheap lookup.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query

from backend.models.schemas import (
    EtfBasic,
    EtfDailyBar,
    EtfNavPoint,
    EtfSyncRequest,
    EtfSyncResponse,
    EtfSyncResult,
)
from tradingagents import storage
from tradingagents.etf import sync as etf_sync

logger = logging.getLogger("policy_agent.backend.etf")

router = APIRouter(prefix="/api/etf", tags=["etf"])


# ---------------------------------------------------------------------------
# sync
# ---------------------------------------------------------------------------


@router.post("/sync", response_model=EtfSyncResponse)
async def trigger_sync(req: EtfSyncRequest) -> EtfSyncResponse:
    """Run one or more ``sync_*`` calls in a worker thread.

    Returns one :class:`EtfSyncResult` per requested operation so the UI can
    show what was written and which provider served the data.
    """
    if not any([req.basic, req.daily, req.nav, req.constituents, req.holdings]):
        raise HTTPException(400, "Pick at least one of basic/daily/nav/constituents/holdings")

    if (req.daily or req.nav) and not (req.start_date and req.end_date):
        raise HTTPException(400, "daily/nav require start_date + end_date")
    if req.constituents and not req.trade_date:
        raise HTTPException(400, "constituents requires trade_date")

    def _run() -> List[EtfSyncResult]:
        out: List[EtfSyncResult] = []
        if req.basic:
            out.append(EtfSyncResult(**etf_sync.sync_basic(ts_codes=[req.ts_code])))
        if req.daily:
            out.append(EtfSyncResult(**etf_sync.sync_daily(req.ts_code, req.start_date, req.end_date)))
        if req.nav:
            out.append(EtfSyncResult(**etf_sync.sync_nav(req.ts_code, req.start_date, req.end_date)))
        if req.constituents:
            out.append(EtfSyncResult(**etf_sync.sync_constituents(req.ts_code, req.trade_date)))
        if req.holdings:
            out.append(EtfSyncResult(**etf_sync.sync_holdings(req.ts_code, period=req.period)))
        return out

    try:
        results = await asyncio.to_thread(_run)
    except Exception as exc:  # noqa: BLE001
        logger.exception("ETF sync failed: %s", exc)
        raise HTTPException(500, f"sync failed: {exc}") from exc

    return EtfSyncResponse(ts_code=req.ts_code, results=results)


# ---------------------------------------------------------------------------
# queries
# ---------------------------------------------------------------------------


@router.get("/basic", response_model=List[EtfBasic])
async def list_basic(limit: int = Query(default=200, ge=1, le=2000)) -> List[EtfBasic]:
    """List all ETF master records currently in storage."""
    rows = storage.docs().find("etf_basic", None, sort=[("ts_code", 1)], limit=limit)
    return [_to_basic(r) for r in rows]


@router.get("/{ts_code}/daily", response_model=List[EtfDailyBar])
async def get_daily(
    ts_code: str,
    start: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    end: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    limit: int = Query(default=500, ge=1, le=5000),
) -> List[EtfDailyBar]:
    filter_: dict = {"ts_code": ts_code}
    rng = _date_range(start, end)
    if rng:
        filter_["trade_date"] = rng
    rows = storage.docs().find(
        "etf_daily", filter_, sort=[("trade_date", 1)], limit=limit,
    )
    return [_to_daily(r) for r in rows]


@router.get("/{ts_code}/nav", response_model=List[EtfNavPoint])
async def get_nav(
    ts_code: str,
    start: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    end: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    limit: int = Query(default=500, ge=1, le=5000),
) -> List[EtfNavPoint]:
    filter_: dict = {"ts_code": ts_code}
    rng = _date_range(start, end, field="nav_date")
    if rng:
        filter_["nav_date"] = rng
    rows = storage.docs().find(
        "etf_nav", filter_, sort=[("nav_date", 1)], limit=limit,
    )
    return [_to_nav(r) for r in rows]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _date_range(start: Optional[str], end: Optional[str], field: str = "trade_date") -> Optional[dict]:
    """Build a ``{"$gte": ..., "$lte": ...}`` clause from optional ISO dates."""
    clause: dict = {}
    if start:
        clause["$gte"] = start.replace("-", "")
    if end:
        clause["$lte"] = end.replace("-", "")
    return clause or None


def _to_basic(row: dict) -> EtfBasic:
    return EtfBasic(
        ts_code=row.get("ts_code", ""),
        name=row.get("name"),
        list_date=row.get("list_date"),
        fund_type=row.get("fund_type"),
        benchmark=row.get("benchmark"),
        source=row.get("source"),
    )


def _to_daily(row: dict) -> EtfDailyBar:
    return EtfDailyBar(
        trade_date=str(row.get("trade_date") or ""),
        open=_fnum(row.get("open")),
        high=_fnum(row.get("high")),
        low=_fnum(row.get("low")),
        close=_fnum(row.get("close")),
        pre_close=_fnum(row.get("pre_close")),
        vol=_fnum(row.get("vol")),
        amount=_fnum(row.get("amount")),
        pct_chg=_fnum(row.get("pct_chg")),
    )


def _to_nav(row: dict) -> EtfNavPoint:
    return EtfNavPoint(
        nav_date=str(row.get("nav_date") or ""),
        unit_nav=_fnum(row.get("unit_nav")),
        accum_nav=_fnum(row.get("accum_nav")),
    )


def _fnum(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f
