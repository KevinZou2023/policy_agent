"""HTTP routes for the policy_agent backend."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.models.schemas import (
    AnalysisReport,
    AnalysisRequest,
    AnalysisTask,
    ConfigPayload,
    Market,
)

router = APIRouter(prefix="/api")


def _detect_market(ticker: str) -> Market:
    from tradingagents.dataflows.china.ticker_utils import (
        Market as CoreMarket,
        detect_market,
    )
    mapping = {
        CoreMarket.A_SHARE: Market.A_SHARE,
        CoreMarket.HONG_KONG: Market.HONG_KONG,
        CoreMarket.US: Market.US,
        CoreMarket.OTHER: Market.OTHER,
    }
    return mapping[detect_market(ticker)]


# ---- analysis ---------------------------------------------------------


@router.post("/analysis/run", response_model=AnalysisTask)
async def run_analysis(payload: AnalysisRequest, request: Request) -> AnalysisTask:
    """Kick off an analysis run and return the task handle."""
    store = request.app.state.task_store
    runner = request.app.state.runner

    task = store.create(
        ticker=payload.ticker,
        trade_date=payload.trade_date,
        market=_detect_market(payload.ticker),
    )
    runner.submit(
        task_id=task.task_id,
        request=payload.model_dump(exclude_none=True),
    )
    return task


@router.get("/analysis/{task_id}", response_model=AnalysisTask)
async def get_task(task_id: str, request: Request) -> AnalysisTask:
    task = request.app.state.task_store.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"task {task_id} not found")
    return task


@router.get("/analysis/{task_id}/report", response_model=AnalysisReport)
async def get_report(task_id: str, request: Request) -> AnalysisReport:
    report = request.app.state.task_store.get_report(task_id)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail=f"report not yet available for task {task_id}",
        )
    return report


@router.get("/analysis/{task_id}/stream")
async def stream_progress(task_id: str, request: Request) -> StreamingResponse:
    """Server-Sent Events stream of progress + completion events.

    Each line follows the SSE convention: ``data: <json>\\n\\n``. The client
    should listen for ``done`` events to know when to fetch the report.
    """
    store = request.app.state.task_store

    async def event_source():
        try:
            async for event in store.subscribe(task_id):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event.get("type") in ("done", "error"):
                    break
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable nginx buffering when fronted
        },
    )


@router.get("/analysis", response_model=List[AnalysisTask])
async def list_analyses(request: Request, limit: int = 50) -> List[AnalysisTask]:
    return request.app.state.task_store.list_recent(limit=limit)


# ---- config -----------------------------------------------------------


@router.get("/config", response_model=ConfigPayload)
async def get_config_endpoint() -> ConfigPayload:
    from tradingagents.dataflows.config import get_config

    cfg = get_config()
    return ConfigPayload(
        llm_provider=cfg.get("llm_provider", "openai"),
        deep_think_llm=cfg.get("deep_think_llm", ""),
        quick_think_llm=cfg.get("quick_think_llm", ""),
        backend_url=cfg.get("backend_url"),
        output_language=cfg.get("output_language", "Simplified Chinese"),
        max_debate_rounds=int(cfg.get("max_debate_rounds", 1)),
        max_risk_discuss_rounds=int(cfg.get("max_risk_discuss_rounds", 1)),
        google_thinking_level=cfg.get("google_thinking_level"),
        openai_reasoning_effort=cfg.get("openai_reasoning_effort"),
        anthropic_effort=cfg.get("anthropic_effort"),
    )


@router.post("/config", response_model=ConfigPayload)
async def update_config(payload: ConfigPayload) -> ConfigPayload:
    """Patch the global config in place. Affects only future analyses."""
    from tradingagents.dataflows.config import set_config

    set_config(payload.model_dump(exclude_none=True))
    return await get_config_endpoint()


# ---- meta -------------------------------------------------------------


@router.get("/meta/providers")
async def list_providers() -> Dict[str, Any]:
    """Surface upstream's model catalog to the frontend dropdowns."""
    from tradingagents.llm_clients.model_catalog import MODEL_OPTIONS

    return {
        "providers": list(MODEL_OPTIONS.keys()),
        "models": {
            provider: {
                mode: [{"label": label, "value": value} for label, value in options]
                for mode, options in modes.items()
            }
            for provider, modes in MODEL_OPTIONS.items()
        },
    }


@router.get("/meta/market")
async def detect_market_endpoint(ticker: str) -> Dict[str, str]:
    return {"ticker": ticker, "market": _detect_market(ticker).value}
