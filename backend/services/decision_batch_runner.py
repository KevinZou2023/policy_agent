"""Batch-run the TradingAgents graph over a series of historical trade dates.

Each ``(ticker, trade_date)`` pair drives one full graph pass — the same
multi-agent flow that ``AnalysisRunner`` already exercises for a single
analysis. The rating extracted from the Portfolio Manager's final
decision is persisted to ``daily_decisions`` right after each pass, so
even a crashed batch leaves usable partial data behind.

Why this lives next to ``AnalysisRunner`` instead of inside it:
    * Single-analysis runs feed the UI's SSE timeline; batch runs feed a
      coarser ``job_id`` progress object. The two consumers shouldn't
      share state.
    * A batch job can take 30 minutes; the existing per-task in-memory
      runtime in TaskStore is sized for short-lived async streams.

Progress lives in :class:`BatchJobStore` (in-memory). If the process
restarts mid-batch you lose the progress object but the already-written
decisions are safe in storage.
"""

from __future__ import annotations

import logging
import queue
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from tradingagents import storage

from .rating_extractor import VALID_RATINGS, extract_rating

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


# Analysts whose underlying data sources don't honour a point-in-time cutoff
# (Tushare fundamentals/news pull "latest N periods"; AKShare valuation grabs
# the current snapshot). Including them in a historical batch will leak future
# information into the model. The batch start endpoint tags the job with a
# warning so the UI can show this prominently.
_LEAKY_ANALYSTS = {"fundamentals", "news", "social"}


@dataclass
class BatchJob:
    """In-memory progress of one batch run.

    Lives alongside a persistent ``decision_runs`` row that mirrors most of
    these fields. The in-memory copy is the source of truth for the live
    progress object (current_date, ratings dict); the persisted row is the
    source of truth for cross-restart reproducibility — ``run_id`` ties them.
    """

    job_id: str
    ticker: str
    start_date: str
    end_date: str
    dates: List[str]
    frequency: str           # "daily" / "weekly"
    analysts: List[str]
    strict: bool = True
    demo_only: bool = False
    llm_overrides: Dict[str, Any] = field(default_factory=dict)
    concurrency: int = 1
    status: str = "pending"  # pending → running → completed | failed | cancelled
    created_at: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    current_date: Optional[str] = None
    completed: int = 0
    total: int = 0
    ratings: Dict[str, str] = field(default_factory=dict)
    errors: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    cancel_flag: threading.Event = field(default_factory=threading.Event, repr=False)
    state_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class BatchJobStore:
    """Process-wide registry. Owned by FastAPI ``app.state``."""

    def __init__(self):
        self._jobs: Dict[str, BatchJob] = {}
        self._lock = threading.Lock()

    def create(self, job: BatchJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Optional[BatchJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 20) -> List[BatchJob]:
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: j.created_at or "", reverse=True)
        return jobs[:limit]

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status not in ("pending", "running"):
            return False
        job.cancel_flag.set()
        return True


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


# Rating extraction is the shared helper that also powers AnalysisRunner —
# see ``backend.services.rating_extractor`` for the multi-strategy logic.
_extract_rating = extract_rating


class DecisionBatchRunner:
    """Spawn a worker thread that walks a list of trade dates."""

    def __init__(self, store: BatchJobStore):
        self.store = store

    # graph_factory is injected so tests can swap in a mock that doesn't
    # actually call any LLMs.
    def submit(
        self,
        *,
        ticker: str,
        dates: List[str],
        frequency: str,
        analysts: List[str],
        strict: bool = True,
        concurrency: int = 1,
        llm_overrides: Optional[Dict[str, Any]] = None,
        graph_factory: Optional[Callable[..., Any]] = None,
    ) -> str:
        leaky = [a for a in analysts if a in _LEAKY_ANALYSTS]
        warnings: List[str] = []
        demo_only = False
        if leaky:
            warnings.append(
                "Non-strict mode: analysts "
                + ", ".join(sorted(leaky))
                + " pull data without a point-in-time cutoff. Each historical "
                + "trade_date will see today's fundamentals / news, not what "
                + "was actually available then. Results are marked demo_only "
                + "and downstream backtests will inherit that flag."
            )
            demo_only = True

        job = BatchJob(
            job_id=uuid.uuid4().hex[:12],
            ticker=ticker,
            start_date=dates[0] if dates else "",
            end_date=dates[-1] if dates else "",
            dates=list(dates),
            frequency=frequency,
            analysts=list(analysts),
            strict=strict,
            demo_only=demo_only,
            llm_overrides=dict(llm_overrides or {}),
            concurrency=max(1, int(concurrency)),
            status="pending",
            created_at=_now_iso(),
            total=len(dates),
            warnings=warnings,
        )
        self.store.create(job)
        _upsert_decision_run(job)

        t = threading.Thread(
            target=self._run,
            kwargs={
                "job": job,
                "llm_overrides": llm_overrides or {},
                "graph_factory": graph_factory or self._default_graph_factory,
            },
            name=f"batch-{job.job_id}",
            daemon=True,
        )
        t.start()
        return job.job_id

    def _default_graph_factory(self, *, analysts: List[str], llm_overrides: Dict[str, Any]):
        """Build a real TradingAgentsGraph; mirrors AnalysisRunner._build_graph."""
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        config = dict(DEFAULT_CONFIG)
        for key in (
            "llm_provider", "deep_think_llm", "quick_think_llm",
            "backend_url", "output_language",
            "max_debate_rounds", "max_risk_discuss_rounds",
        ):
            value = llm_overrides.get(key)
            if value is not None:
                config[key] = value
        return TradingAgentsGraph(
            selected_analysts=analysts or ["market", "fundamentals"],
            debug=False,
            config=config,
        )

    def _run(
        self,
        *,
        job: BatchJob,
        llm_overrides: Dict[str, Any],
        graph_factory: Callable[..., Any],
    ) -> None:
        """Walk job.dates serially or concurrently and persist each rating.

        Because the batch runner already neuters cross-date memory (see
        ``_disarm_forward_looking_reflection``), the dates are mutually
        independent — perfect for parallelism. We build N graph instances
        upfront so workers don't share LangGraph state, then pull dates
        off a queue. State (completed / ratings / errors) is protected by
        ``job.state_lock``.
        """
        job.status = "running"
        job.started_at = _now_iso()
        n_workers = min(max(1, job.concurrency), max(1, len(job.dates)))
        logger.info(
            "BatchJob %s starting: %s × %d dates (freq=%s, concurrency=%d)",
            job.job_id, job.ticker, job.total, job.frequency, n_workers,
        )

        # Build N graphs upfront. If even the first build fails, the whole
        # batch is dead (config error / missing API key); short-circuit.
        graphs: list[Any] = []
        for i in range(n_workers):
            try:
                g = graph_factory(analysts=job.analysts, llm_overrides=llm_overrides)
                _disarm_forward_looking_reflection(g, job.job_id)
                graphs.append(g)
            except Exception as exc:  # noqa: BLE001
                if i == 0:
                    job.status = "failed"
                    job.finished_at = _now_iso()
                    job.errors.append({"date": "<init>", "error": f"{type(exc).__name__}: {exc}"})
                    logger.exception("BatchJob %s init failed on graph[0]", job.job_id)
                    _upsert_decision_run(job)
                    return
                # First graph built fine; later ones failing means we got
                # rate-limited or ran out of memory. Drop concurrency to
                # whatever we managed to build rather than failing the run.
                logger.warning(
                    "BatchJob %s: could only build %d/%d graphs (%s); reducing concurrency",
                    job.job_id, len(graphs), n_workers, exc,
                )
                break

        n_workers = len(graphs)

        date_queue: "queue.Queue[str]" = queue.Queue()
        for d in job.dates:
            date_queue.put(d)

        def _worker(graph) -> None:
            while True:
                if job.cancel_flag.is_set():
                    return
                try:
                    date = date_queue.get_nowait()
                except queue.Empty:
                    return

                try:
                    rating, raw_text = self._run_one(graph, job.ticker, date)
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
                    logger.warning("BatchJob %s %s failed: %s", job.job_id, date, err)
                    logger.debug("traceback:\n%s", traceback.format_exc())
                    with job.state_lock:
                        job.errors.append({"date": date, "error": err})
                        job.completed += 1
                    continue

                with job.state_lock:
                    if rating:
                        _persist_decision(
                            job.ticker, date, rating, job.job_id,
                            demo_only=job.demo_only,
                            decision_run_id=job.job_id,
                            raw_decision=raw_text,
                        )
                        job.ratings[date] = rating
                    else:
                        # Persist the raw text under a "no_rating" sentinel so we
                        # can re-extract later without re-spending LLM calls.
                        _persist_decision(
                            job.ticker, date, rating="<no_rating>", job_id=job.job_id,
                            demo_only=job.demo_only,
                            decision_run_id=job.job_id,
                            raw_decision=raw_text,
                            extraction_failed=True,
                        )
                        job.errors.append({
                            "date": date,
                            "error": f"no rating extracted (raw text len={len(raw_text)})",
                        })
                    job.completed += 1

        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix=f"batch-{job.job_id}") as ex:
            futures = [ex.submit(_worker, g) for g in graphs]
            for f in futures:
                f.result()  # propagate worker exceptions to the parent thread

        job.status = "completed" if not job.cancel_flag.is_set() else "cancelled"
        job.finished_at = _now_iso()
        job.current_date = None
        _upsert_decision_run(job)
        logger.info(
            "BatchJob %s done: %d/%d ok, %d errors",
            job.job_id, len(job.ratings), job.total, len(job.errors),
        )

    def _run_one(self, graph, ticker: str, trade_date: str) -> tuple[Optional[str], str]:
        """Single-date graph pass.

        Returns ``(rating, decision_text)`` so the caller can persist the
        raw output regardless of whether extraction succeeded. Raw text
        is invaluable when ``rating is None`` — lets us diagnose whether
        the LLM refused, formatted differently, or just produced garbage.

        Note: ``_resolve_pending_entries`` / ``memory_log.*`` are no-ops in
        batch mode (see ``_disarm_forward_looking_reflection``).
        """
        graph._resolve_pending_entries(ticker)  # no-op in batch mode
        past_context = graph.memory_log.get_past_context(ticker)  # always None in batch mode
        init_state = graph.propagator.create_initial_state(
            ticker, trade_date, past_context=past_context,
        )
        args = graph.propagator.get_graph_args()
        args["stream_mode"] = "values"

        final_state: Dict[str, Any] = dict(init_state)
        for chunk in graph.graph.stream(init_state, **args):
            if isinstance(chunk, dict):
                final_state.update(chunk)

        decision_text = final_state.get("final_trade_decision", "") or ""
        graph.memory_log.store_decision(  # no-op in batch mode
            ticker=ticker,
            trade_date=trade_date,
            final_trade_decision=decision_text,
        )

        rating = _extract_rating(decision_text)

        # Hard policy gate on the final rating (PIT-safe per trade_date).
        # Passes through unchanged when POLICY_GATE_ENABLED=0, the policy_gate
        # package isn't installed, the events file is missing, or the ticker has
        # no A-share industry mapping — so existing behaviour is preserved.
        if rating:
            from tradingagents.integrations.policy_gate_advisor import apply_to_final_signal

            gated, adj = apply_to_final_signal(rating, ticker, trade_date)
            if adj is not None and gated != rating:
                logger.info(
                    "policy_gate: %s %s rating %s -> %s (x%.2f, %s)",
                    ticker, trade_date, rating, gated,
                    adj.get("confidence_multiplier", 1.0), adj.get("reason", ""),
                )
            rating = gated

        return rating, decision_text


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _disarm_forward_looking_reflection(graph, job_id: str) -> None:
    """Neuter the graph's reflection loop for historical batch runs.

    ``TradingAgentsGraph._resolve_pending_entries`` walks pending log entries
    and fetches ``trade_date + holding_days`` returns via yfinance (see
    ``_fetch_returns``). At runtime that's a great post-hoc learning signal,
    but during a historical replay the "future" prices are already in
    storage — feeding them back as memory means later dates see results
    they couldn't possibly have known. That's a textbook look-ahead.

    We patch four touch-points on the graph instance (not the class) so this
    only affects the current batch:

    * ``_resolve_pending_entries`` — drop the entire reflection step.
    * ``memory_log.get_past_context`` — return None so prior decisions in
      this batch don't leak into context either (cross-date contamination).
    * ``memory_log.store_decision`` — no-op; nothing should be persisted
      because resolution is gone anyway.
    * ``_fetch_returns`` — belt-and-braces in case some other code path
      reaches for it.
    """
    def _noop(*args, **kwargs):
        return None
    def _noop_returns(*args, **kwargs):
        return (None, None, None)

    graph._resolve_pending_entries = _noop
    graph._fetch_returns = _noop_returns
    if hasattr(graph, "memory_log"):
        graph.memory_log.get_past_context = _noop
        graph.memory_log.store_decision = _noop
    logger.info("BatchJob %s: disarmed memory_log + _resolve_pending_entries (no future leak)", job_id)


def _persist_decision(
    ticker: str,
    trade_date: str,
    rating: str,
    job_id: str,
    *,
    demo_only: bool = False,
    decision_run_id: Optional[str] = None,
    raw_decision: Optional[str] = None,
    extraction_failed: bool = False,
) -> None:
    """Upsert one row into ``daily_decisions``.

    Batch-produced rows get a composite ``_id`` keyed on the run so that
    re-running the same window with a different prompt / analyst set
    produces a *new* set of rows rather than clobbering the old one.

    Storing ``raw_decision`` lets a future bug-fix re-extract the rating
    without spending another LLM call — pure-text re-extraction is free
    and deterministic. ``extraction_failed`` lets queries (e.g. the
    rolling backtest) filter these placeholder rows out.
    """
    docs = storage.docs()
    if decision_run_id:
        _id = f"{decision_run_id}|{ticker}|{trade_date}"
    else:
        _id = f"{ticker}|{trade_date}"
    body = {
        "_id": _id,
        "ticker": ticker,
        "trade_date": trade_date,
        "rating": rating,
        "source": "llm_batch",
        "task_id": job_id,
        "decision_run_id": decision_run_id,
        "demo_only": demo_only,
        "extraction_failed": extraction_failed,
    }
    if raw_decision is not None:
        body["raw_decision"] = raw_decision
    if docs.get("daily_decisions", _id) is None:
        docs.insert("daily_decisions", body)
    else:
        docs.update("daily_decisions", _id, body)


def _upsert_decision_run(job: "BatchJob") -> None:
    """Mirror the in-memory BatchJob into the ``decision_runs`` collection.

    Called twice per run: once at submit (status=pending), once at the
    end (status=completed/failed/cancelled). Idempotent.
    """
    docs = storage.docs()
    body = {
        "_id": job.job_id,
        "run_id": job.job_id,
        "ticker": job.ticker,
        "start_date": job.start_date,
        "end_date": job.end_date,
        "frequency": job.frequency,
        "analysts": job.analysts,
        "strict": job.strict,
        "demo_only": job.demo_only,
        "status": job.status,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "llm_provider": job.llm_overrides.get("llm_provider"),
        "deep_think_llm": job.llm_overrides.get("deep_think_llm"),
        "quick_think_llm": job.llm_overrides.get("quick_think_llm"),
        "decision_count": len(job.ratings),
        "error_count": len(job.errors),
        "warnings": list(job.warnings),
    }
    if docs.get("decision_runs", job.job_id) is None:
        docs.insert("decision_runs", body)
    else:
        docs.update("decision_runs", job.job_id, body)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
