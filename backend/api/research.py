"""HTTP routes for the research-decision timeline.

Decisions feed the rolling backtest. Three workflows produce them:

    * Manual entry — the UI dumps a list of ``(date, rating)`` pairs
      via ``POST /api/research/decisions``.
    * Conversion from a finished analysis — ``POST /api/research/decisions/from-analyses``
      pulls ``decision.rating`` out of selected ``analysis_reports`` and
      writes one row per analysis.
    * (Future) Scheduled LLM batch — a background runner kicks off an
      analysis per trading day and persists the rating here.

Reading the timeline (``GET ...``) is the same code path regardless of how
it got populated, so the rolling backtest doesn't care about provenance.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from backend.models.schemas import (
    BatchRunRequest,
    BatchRunStatus,
    DailyDecision,
    DecisionRun,
    DecisionsIngestRequest,
    DecisionsIngestResponse,
)
from tradingagents import storage

logger = logging.getLogger("policy_agent.backend.research")

router = APIRouter(prefix="/api/research", tags=["research"])

COLLECTION = "daily_decisions"


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


@router.post("/decisions", response_model=DecisionsIngestResponse)
async def ingest_decisions(req: DecisionsIngestRequest) -> DecisionsIngestResponse:
    """Bulk-upsert ``(ticker, trade_date)`` rows into ``daily_decisions``."""
    if not req.decisions:
        raise HTTPException(400, "decisions list is empty")

    docs = storage.docs()
    tickers: set[str] = set()
    dates: list[str] = []

    if req.replace:
        # Delete any existing rows that we're about to overwrite. Cheaper
        # than building a $or filter because the keys are deterministic.
        for d in req.decisions:
            existing = docs.get(COLLECTION, _make_id(d.ticker, d.trade_date))
            if existing:
                docs.delete(COLLECTION, _make_id(d.ticker, d.trade_date))

    written = 0
    for d in req.decisions:
        _id = _make_id(d.ticker, d.trade_date)
        body = d.model_dump()
        body["_id"] = _id
        if docs.get(COLLECTION, _id) is None:
            docs.insert(COLLECTION, body)
        else:
            docs.update(COLLECTION, _id, body)
        written += 1
        tickers.add(d.ticker)
        dates.append(d.trade_date)

    date_range = (
        {"start": min(dates), "end": max(dates)} if dates else None
    )
    return DecisionsIngestResponse(
        written=written,
        tickers=sorted(tickers),
        date_range=date_range,
    )


@router.post("/decisions/from-analyses", response_model=DecisionsIngestResponse)
async def ingest_from_analyses(task_ids: List[str]) -> DecisionsIngestResponse:
    """Convert ``analysis_reports[task_id].decision`` into ``daily_decisions`` rows.

    Skips analyses that don't have a rating yet (still running, or the
    structured-output extraction missed it).
    """
    if not task_ids:
        raise HTTPException(400, "task_ids list is empty")

    docs = storage.docs()
    items: List[DailyDecision] = []
    for tid in task_ids:
        report = docs.get("analysis_reports", tid)
        if not report:
            logger.warning("from-analyses: task %s not found", tid)
            continue
        decision = report.get("decision") or {}
        rating = decision.get("rating") if isinstance(decision, dict) else None
        if not rating:
            logger.warning("from-analyses: task %s has no rating", tid)
            continue
        items.append(
            DailyDecision(
                ticker=report["ticker"],
                trade_date=report["trade_date"],
                rating=rating,
                source="analysis",
                task_id=tid,
            )
        )

    if not items:
        return DecisionsIngestResponse(written=0, tickers=[], date_range=None)

    return await ingest_decisions(
        DecisionsIngestRequest(decisions=items, replace=False),
    )


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------


@router.get("/decisions/{ticker}", response_model=List[DailyDecision])
async def list_decisions(
    ticker: str,
    start: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    end: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    limit: int = Query(default=500, ge=1, le=5000),
) -> List[DailyDecision]:
    """Decision timeline for ``ticker``, ascending by date."""
    filter_: dict = {"ticker": ticker}
    range_clause: dict = {}
    if start:
        range_clause["$gte"] = start
    if end:
        range_clause["$lte"] = end
    if range_clause:
        filter_["trade_date"] = range_clause

    rows = storage.docs().find(
        COLLECTION, filter_, sort=[("trade_date", 1)], limit=limit,
    )
    return [_to_decision(r) for r in rows]


@router.delete("/decisions/{ticker}/{trade_date}")
async def delete_decision(ticker: str, trade_date: str) -> dict:
    deleted = storage.docs().delete(COLLECTION, _make_id(ticker, trade_date))
    if not deleted:
        raise HTTPException(404, f"no decision for {ticker} on {trade_date}")
    return {"deleted": True}


# ---------------------------------------------------------------------------
# Batch run: drive TradingAgentsGraph over a historical window
# ---------------------------------------------------------------------------


_STRICT_ALLOWED_ANALYSTS = {"market"}


@router.post("/batch-run", response_model=BatchRunStatus)
async def start_batch_run(req: BatchRunRequest, request: Request) -> BatchRunStatus:
    """Kick off a background batch that walks ``[start_date, end_date]`` at
    the requested frequency and writes one ``daily_decisions`` row per
    successful pass.

    Validation:
        * ``strict=True`` (default) rejects any analyst beyond ``market``.
        * ``strict=False`` allows the rest but marks the run ``demo_only``
          so downstream backtests inherit the warning.
    """
    if req.start_date > req.end_date:
        raise HTTPException(400, "start_date must be ≤ end_date")

    if req.strict:
        forbidden = [a for a in req.analysts if a not in _STRICT_ALLOWED_ANALYSTS]
        if forbidden:
            raise HTTPException(
                400,
                f"strict=true forbids analysts {forbidden}: "
                f"their data sources (fundamentals / news / social) have no "
                f"point-in-time cutoff, so historical replay would leak future data. "
                f"Pass strict=false to override (results will be marked demo_only).",
            )

    dates = _sample_trade_dates(req.start_date, req.end_date, req.frequency)
    if not dates:
        raise HTTPException(400, "no trading days in the requested window")

    overrides = {
        "llm_provider": req.llm_provider,
        "deep_think_llm": req.deep_think_llm,
        "quick_think_llm": req.quick_think_llm,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}

    runner = request.app.state.batch_runner
    job_id = runner.submit(
        ticker=req.ticker,
        dates=dates,
        frequency=req.frequency,
        analysts=req.analysts,
        strict=req.strict,
        concurrency=req.concurrency,
        llm_overrides=overrides,
    )
    job = request.app.state.batch_store.get(job_id)
    return _job_to_status(job)


@router.get("/batch-run/{job_id}", response_model=BatchRunStatus)
async def get_batch_status(job_id: str, request: Request) -> BatchRunStatus:
    job = request.app.state.batch_store.get(job_id)
    if job is None:
        raise HTTPException(404, f"batch job {job_id} not found")
    return _job_to_status(job)


@router.post("/batch-run/{job_id}/cancel", response_model=BatchRunStatus)
async def cancel_batch(job_id: str, request: Request) -> BatchRunStatus:
    if not request.app.state.batch_store.cancel(job_id):
        raise HTTPException(409, f"job {job_id} is not cancellable in its current state")
    return _job_to_status(request.app.state.batch_store.get(job_id))


@router.get("/batch-run", response_model=List[BatchRunStatus])
async def list_batch_runs(request: Request, limit: int = 20) -> List[BatchRunStatus]:
    return [_job_to_status(j) for j in request.app.state.batch_store.list_recent(limit=limit)]


# ---------------------------------------------------------------------------
# Decision runs — persistent frozen sets (survives process restart)
# ---------------------------------------------------------------------------


@router.get("/runs", response_model=List[DecisionRun])
async def list_decision_runs(
    ticker: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> List[DecisionRun]:
    """List frozen decision runs from storage (newest first)."""
    filter_ = {"ticker": ticker} if ticker else None
    rows = storage.docs().find(
        "decision_runs", filter_, sort=[("created_at", -1)], limit=limit,
    )
    return [_row_to_decision_run(r) for r in rows]


@router.get("/runs/{run_id}", response_model=DecisionRun)
async def get_decision_run(run_id: str) -> DecisionRun:
    row = storage.docs().get("decision_runs", run_id)
    if row is None:
        raise HTTPException(404, f"decision_run {run_id} not found")
    return _row_to_decision_run(row)


@router.get("/runs/{run_id}/decisions", response_model=List[DailyDecision])
async def get_decision_run_decisions(run_id: str) -> List[DailyDecision]:
    """Decisions belonging to one frozen run, ascending by trade_date."""
    rows = storage.docs().find(
        "daily_decisions", {"decision_run_id": run_id},
        sort=[("trade_date", 1)],
    )
    return [_to_decision(r) for r in rows]


def _row_to_decision_run(row: dict) -> DecisionRun:
    return DecisionRun(
        run_id=row.get("run_id") or row.get("_id", ""),
        ticker=row.get("ticker", ""),
        start_date=row.get("start_date", ""),
        end_date=row.get("end_date", ""),
        frequency=row.get("frequency", ""),
        analysts=row.get("analysts") or [],
        strict=bool(row.get("strict", True)),
        demo_only=bool(row.get("demo_only", False)),
        status=row.get("status", ""),
        created_at=row.get("created_at"),
        finished_at=row.get("finished_at"),
        llm_provider=row.get("llm_provider"),
        deep_think_llm=row.get("deep_think_llm"),
        quick_think_llm=row.get("quick_think_llm"),
        decision_count=int(row.get("decision_count") or 0),
        error_count=int(row.get("error_count") or 0),
        warnings=row.get("warnings") or [],
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _sample_trade_dates(start_date: str, end_date: str, frequency: str) -> List[str]:
    """Pick trading days between ``[start, end]`` at the requested cadence.

    ``daily``  → every weekday (the calendar module already excludes holidays
                  via Tushare ``trade_cal`` when configured).
    ``weekly`` → first weekday of each ISO week (typically Monday).

    Falls back to a weekday calendar when Tushare isn't reachable; good
    enough for batch sampling — the engine will skip days with no bar data.
    """
    from tradingagents.backtest.trade_calendar import trading_days

    try:
        all_days = trading_days(start_date, end_date)
    except Exception as exc:  # noqa: BLE001
        logger.warning("trade_calendar unavailable (%s); using weekday range", exc)
        all_days = _weekday_range(start_date, end_date)

    if not all_days:
        return []

    if frequency == "daily":
        return all_days

    # weekly: keep one trading day per ISO week, the earliest in the week.
    seen_weeks: set[tuple[int, int]] = set()
    weekly: List[str] = []
    for d in all_days:
        dt = datetime.strptime(d, "%Y-%m-%d")
        key = (dt.isocalendar().year, dt.isocalendar().week)
        if key in seen_weeks:
            continue
        seen_weeks.add(key)
        weekly.append(d)
    return weekly


def _weekday_range(start_date: str, end_date: str) -> List[str]:
    out = []
    a = datetime.strptime(start_date, "%Y-%m-%d")
    b = datetime.strptime(end_date, "%Y-%m-%d")
    while a <= b:
        if a.weekday() < 5:
            out.append(a.strftime("%Y-%m-%d"))
        a += timedelta(days=1)
    return out


def _job_to_status(job) -> BatchRunStatus:
    return BatchRunStatus(
        job_id=job.job_id,
        ticker=job.ticker,
        start_date=job.start_date,
        end_date=job.end_date,
        frequency=job.frequency,
        analysts=job.analysts,
        status=job.status,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        current_date=job.current_date,
        completed=job.completed,
        total=job.total,
        ratings=job.ratings,
        errors=job.errors,
        warnings=getattr(job, "warnings", []),
        strict=getattr(job, "strict", True),
        demo_only=getattr(job, "demo_only", False),
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_id(ticker: str, trade_date: str) -> str:
    return f"{ticker}|{trade_date}"


def _to_decision(row: dict) -> DailyDecision:
    return DailyDecision(
        ticker=row.get("ticker", ""),
        trade_date=row.get("trade_date", ""),
        rating=row.get("rating", "Hold"),
        source=row.get("source", "manual"),
        task_id=row.get("task_id"),
        note=row.get("note"),
    )
