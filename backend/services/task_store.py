"""Task store for analysis runs.

Backed by :mod:`tradingagents.storage` so it transparently uses MongoDB
when configured (and the file backend otherwise). Two collections:

    * ``analysis_tasks``   — task lifecycle (pending → running → done)
    * ``analysis_reports`` — final reports keyed by ``task_id``

Both use Pydantic models from :mod:`backend.models.schemas` for the
on-the-wire shape; the storage layer treats them as opaque dicts.

The live SSE stream is **not** persisted — it lives in process-local
``asyncio.Queue`` per task. When the user reconnects, we replay the
accumulated ``progress_messages`` from the task doc and stream new
events from there.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import AsyncIterator, Dict, List, Optional
from uuid import uuid4

from tradingagents import storage

from backend.models.schemas import (
    AnalysisReport,
    AnalysisStatus,
    AnalysisTask,
    Market,
)

logger = logging.getLogger(__name__)

TASKS_COLLECTION = "analysis_tasks"
REPORTS_COLLECTION = "analysis_reports"


class _TaskRuntime:
    """Per-task in-process state for the SSE bridge.

    Holds the live event queue and the done flag — neither is persisted
    because both die with the worker thread, and reconnecting clients
    replay from the task's ``progress_messages``.
    """

    def __init__(self):
        self.queue: asyncio.Queue[dict] = asyncio.Queue()
        self.done = asyncio.Event()


class TaskStore:
    """Façade combining persistent docs (storage layer) with live SSE state."""

    def __init__(self):
        self._docs = storage.docs()
        self._runtime: Dict[str, _TaskRuntime] = {}
        self._lock = threading.Lock()
        # The FastAPI event loop, captured at startup. Worker threads use
        # this to schedule queue pushes thread-safely; ``asyncio.get_event_loop()``
        # would fail because non-main threads have no running loop in 3.12+.
        self._loop: asyncio.AbstractEventLoop | None = None

    def attach_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the FastAPI loop. Called once from the lifespan startup."""
        self._loop = loop

    # ---- creation ------------------------------------------------------

    def create(self, *, ticker: str, trade_date: str, market: Market) -> AnalysisTask:
        task = AnalysisTask(
            task_id=uuid4().hex[:12],
            ticker=ticker,
            trade_date=trade_date,
            market=market,
            status=AnalysisStatus.PENDING,
            created_at=datetime.utcnow(),
        )
        doc = task.model_dump(mode="json")
        doc["_id"] = task.task_id
        self._docs.insert(TASKS_COLLECTION, doc)
        with self._lock:
            self._runtime[task.task_id] = _TaskRuntime()
        return task

    # ---- mutation (called from worker thread) -------------------------

    def mark_started(self, task_id: str) -> None:
        self._docs.update(
            TASKS_COLLECTION, task_id,
            {"status": AnalysisStatus.RUNNING.value, "started_at": _now_iso()},
        )

    def mark_finished(
        self, task_id: str, *, report: AnalysisReport, error: Optional[str] = None
    ) -> None:
        status = AnalysisStatus.FAILED if error else AnalysisStatus.SUCCEEDED
        self._docs.update(
            TASKS_COLLECTION, task_id,
            {
                "status": status.value,
                "error": error,
                "finished_at": _now_iso(),
            },
        )
        report_doc = report.model_dump(mode="json")
        report_doc["_id"] = task_id
        report_doc["task_id"] = task_id
        existing = self._docs.get(REPORTS_COLLECTION, task_id)
        if existing:
            self._docs.update(REPORTS_COLLECTION, task_id, report_doc, upsert=True)
        else:
            self._docs.insert(REPORTS_COLLECTION, report_doc)
        runtime = self._get_runtime(task_id)
        if runtime is not None:
            runtime.done.set()

    def push_progress(self, task_id: str, *, node: Optional[str], message: str) -> None:
        """Append a progress event and broadcast it to live subscribers."""
        event = {
            "type": "progress",
            "node": node,
            "message": message,
            "ts": _now_iso(),
        }

        # Persist to the task doc so reconnecting clients can replay.
        # We fetch + re-write rather than $push because the file backend
        # doesn't (yet) implement array operators.
        existing = self._docs.get(TASKS_COLLECTION, task_id)
        if existing is None:
            return
        progress_messages = list(existing.get("progress_messages") or [])
        progress_messages.append(message)
        patch = {
            "progress_messages": progress_messages,
            "current_node": node or existing.get("current_node"),
        }
        self._docs.update(TASKS_COLLECTION, task_id, patch)

        # Push to the live SSE queue if a subscriber is waiting.
        runtime = self._get_runtime(task_id)
        if runtime is None or self._loop is None:
            return
        try:
            self._loop.call_soon_threadsafe(runtime.queue.put_nowait, event)
        except RuntimeError:
            # Loop is closed (e.g. shutdown mid-analysis); drop the event.
            pass

    # ---- read ----------------------------------------------------------

    def get_task(self, task_id: str) -> Optional[AnalysisTask]:
        doc = self._docs.get(TASKS_COLLECTION, task_id)
        if doc is None:
            return None
        return AnalysisTask.model_validate(_strip_id(doc))

    def get_report(self, task_id: str) -> Optional[AnalysisReport]:
        doc = self._docs.get(REPORTS_COLLECTION, task_id)
        if doc is None:
            return None
        return AnalysisReport.model_validate(_strip_id(doc))

    def list_recent(self, limit: int = 50) -> List[AnalysisTask]:
        docs = self._docs.find(
            TASKS_COLLECTION,
            sort=[("created_at", -1)],
            limit=limit,
        )
        return [AnalysisTask.model_validate(_strip_id(d)) for d in docs]

    # ---- streaming -----------------------------------------------------

    async def subscribe(self, task_id: str) -> AsyncIterator[dict]:
        """Yield SSE-ready event dicts as the task progresses.

        Replays accumulated ``progress_messages`` from the task doc, then
        streams live events. Disconnects gracefully when the task ID is
        unknown or the run has already completed.
        """
        task = self.get_task(task_id)
        if task is None:
            yield {"type": "error", "message": f"Unknown task_id: {task_id}"}
            return

        # Replay accumulated history first.
        for msg in task.progress_messages:
            yield {"type": "progress", "node": None, "message": msg}

        runtime = self._get_runtime(task_id)
        if runtime is None or runtime.done.is_set() or task.status in (
            AnalysisStatus.SUCCEEDED, AnalysisStatus.FAILED,
        ):
            yield {"type": "done", "status": task.status.value}
            return

        try:
            while True:
                done_task = asyncio.create_task(runtime.done.wait())
                queue_task = asyncio.create_task(runtime.queue.get())
                done, pending = await asyncio.wait(
                    {done_task, queue_task}, return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if queue_task in done:
                    yield queue_task.result()
                if done_task in done and runtime.queue.empty():
                    refreshed = self.get_task(task_id)
                    yield {"type": "done", "status": refreshed.status.value if refreshed else "unknown"}
                    return
        except asyncio.CancelledError:
            return

    # ---- internals -----------------------------------------------------

    def _get_runtime(self, task_id: str) -> Optional[_TaskRuntime]:
        with self._lock:
            return self._runtime.get(task_id)

    def attach_runtime_for_recovered_task(self, task_id: str) -> None:
        """Create a runtime entry for a task loaded from disk on startup.

        The task can be resubscribed-to but won't receive new events
        unless it's also re-submitted to the runner — the runtime exists
        purely so the subscribe path can yield a clean ``done`` event.
        """
        with self._lock:
            if task_id not in self._runtime:
                self._runtime[task_id] = _TaskRuntime()
                # Mark done so subscribers don't wait forever for events
                # that will never come.
                self._runtime[task_id].done.set()


def _now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def _strip_id(doc: dict) -> dict:
    """Remove storage-layer ``_id`` so Pydantic validation doesn't choke."""
    out = {k: v for k, v in doc.items() if k != "_id"}
    return out


@contextmanager
def task_store_singleton():
    """Context manager so tests can swap the singleton."""
    store = TaskStore()
    yield store
