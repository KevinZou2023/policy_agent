"""FastAPI application entrypoint for the policy_agent backend."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.services.analysis_runner import AnalysisRunner
from backend.services.task_store import TaskStore

logger = logging.getLogger("policy_agent.backend")


def _resolve_results_dir() -> Path:
    explicit = os.getenv("POLICY_AGENT_RESULTS_DIR")
    if explicit:
        return Path(explicit)
    home = Path(os.path.expanduser("~")) / ".policy_agent"
    return home / "results"


@asynccontextmanager
async def lifespan(app: FastAPI):
    results_dir = _resolve_results_dir()
    logger.info("Loading task store from %s", results_dir)
    store = TaskStore(results_dir=results_dir)
    store.load_existing_reports()
    app.state.task_store = store
    app.state.runner = AnalysisRunner(store)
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
