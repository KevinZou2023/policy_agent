"""FastAPI application entrypoint for the policy_agent backend."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from tradingagents import storage

from backend.api.backtest import router as backtest_router
from backend.api.etf import router as etf_router
from backend.api.research import router as research_router
from backend.api.routes import router
from backend.services.analysis_runner import AnalysisRunner
from backend.services.decision_batch_runner import BatchJobStore, DecisionBatchRunner
from backend.services.task_store import TaskStore

logger = logging.getLogger("policy_agent.backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio
    backends = storage.describe()
    logger.info("Storage backends: kv=%s, docs=%s", backends["kv"], backends["docs"])
    store = TaskStore()
    # Bind the FastAPI loop so worker threads can call_soon_threadsafe()
    # into the SSE event queue (asyncio.get_event_loop() fails in non-main
    # threads on 3.12+).
    store.attach_event_loop(asyncio.get_running_loop())
    app.state.task_store = store
    app.state.runner = AnalysisRunner(store)
    # Batch runner — long-running historical replays writing into daily_decisions.
    app.state.batch_store = BatchJobStore()
    app.state.batch_runner = DecisionBatchRunner(app.state.batch_store)
    # Mark previously-completed tasks as having a (sealed) runtime so
    # subscribers reconnecting after a restart still get a clean done event.
    for existing in store.list_recent(limit=200):
        store.attach_runtime_for_recovered_task(existing.task_id)
    try:
        yield
    finally:
        # Nothing to clean up — worker threads are daemons, file IO is sync.
        pass


def create_app() -> FastAPI:
    app = FastAPI(
        title="policy_agent",
        description="Multi-agent A-share trading analysis (TradingAgents v0.2.5 + AKShare)",
        version="0.1.0",
        lifespan=lifespan,
    )

    cors_origins = os.getenv(
        "POLICY_AGENT_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in cors_origins if o.strip()],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    app.include_router(etf_router)
    app.include_router(research_router)
    app.include_router(backtest_router)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "backend.main:app",
        host=os.getenv("POLICY_AGENT_HOST", "127.0.0.1"),
        port=int(os.getenv("POLICY_AGENT_PORT", "8000")),
        reload=os.getenv("POLICY_AGENT_RELOAD", "false").lower() == "true",
    )
