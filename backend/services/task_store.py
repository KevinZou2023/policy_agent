"""In-memory + filesystem task store for analysis runs.

The choice to keep tasks in process memory (with a JSON sidecar per task on
disk) is deliberate: this is a single-tenant local research tool, not a
multi-instance SaaS, so an in-memory dict + atomic file writes are simpler
than wiring in Redis or a database. Add a real backend later if the project
ever needs to scale beyond one process.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional
from uuid import uuid4

from backend.models.schemas import (
    AnalysisReport,
    AnalysisStatus,
    AnalysisTask,
    Market,
)


class _TaskState:
    """Internal mutable state for a single task. Never returned directly."""

    def __init__(self, task: AnalysisTask):
        self.task = task
        self.report: Optional[AnalysisReport] = None
        self.queue: asyncio.Queue[dict] = asyncio.Queue()
        self.done = asyncio.Event()


class TaskStore:
    def __init__(self, *, results_dir: str | os.PathLike):
        self._results_dir = Path(results_dir)
        self._results_dir.mkdir(parents=True, exist_ok=True)
        self._tasks: Dict[str, _TaskState] = {}
        self._lock = threading.Lock()

    # ---- creation ------------------------------------------------------

    def create(self, *, ticker: str, trade_date: str, market: Market) -> AnalysisTask:
        task_id = uuid4().hex[:12]
        task = AnalysisTask(
            task_id=task_id,
            ticker=ticker,
            trade_date=trade_date,
            market=market,
            status=AnalysisStatus.PENDING,
            created_at=datetime.utcnow(),
        )
        with self._lock:
            self._tasks[task_id] = _TaskState(task)
        self._persist(task_id)
        return task

    # ---- mutation (called from worker thread) -------------------------

    def mark_started(self, task_id: str) -> None:
        with self._lock:
            state = self._tasks[task_id]
            state.task.status = AnalysisStatus.RUNNING
            state.task.started_at = datetime.utcnow()
        self._persist(task_id)

    def mark_finished(
        self, task_id: str, *, report: AnalysisReport, error: Optional[str] = None
    ) -> None:
        with self._lock:
            state = self._tasks[task_id]
            state.report = report
            state.task.status = AnalysisStatus.FAILED if error else AnalysisStatus.SUCCEEDED
            state.task.error = error
            state.task.finished_at = datetime.utcnow()
            state.done.set()
        self._persist(task_id)

    def push_progress(self, task_id: str, *, node: Optional[str], message: str) -> None:
        """Append a progress event and broadcast it to live subscribers."""
        event = {
            "type": "progress",
            "node": node,
            "message": message,
            "ts": datetime.utcnow().isoformat() + "Z",
        }
        with self._lock:
            state = self._tasks.get(task_id)
            if state is None:
                return
            if node:
                state.task.current_node = node
            state.task.progress_messages.append(message)
            # Snapshot queue refs we need to push to outside the lock.
            queue = state.queue
        # ``put_nowait`` requires the queue's loop to be running; since we
        # may be called from a worker thread we schedule it on the loop the
        # queue was bound to.
        loop = getattr(queue, "_loop", None) or asyncio.get_event_loop_policy().get_event_loop()
        try:
            loop.call_soon_threadsafe(queue.put_nowait, event)
        except RuntimeError:
            # Loop is closed (e.g. during shutdown) — drop the event.
            pass

    # ---- read ----------------------------------------------------------

    def get_task(self, task_id: str) -> Optional[AnalysisTask]:
        state = self._tasks.get(task_id)
        return state.task.model_copy() if state else None

    def get_report(self, task_id: str) -> Optional[AnalysisReport]:
        state = self._tasks.get(task_id)
        return state.report.model_copy() if state and state.report else None

    def list_recent(self, limit: int = 50) -> List[AnalysisTask]:
        with self._lock:
            tasks = sorted(
                (s.task for s in self._tasks.values()),
                key=lambda t: t.created_at,
                reverse=True,
            )
        return [t.model_copy() for t in tasks[:limit]]

    # ---- streaming -----------------------------------------------------

    async def subscribe(self, task_id: str) -> AsyncIterator[dict]:
        """Yield SSE-ready event dicts as the task progresses.

        Replays the messages already accumulated, then streams new ones until
        the run finishes (success or failure). Disconnects gracefully if the
        task ID isn't found.
        """
        state = self._tasks.get(task_id)
        if state is None:
            yield {"type": "error", "message": f"Unknown task_id: {task_id}"}
            return

        # Replay accumulated history first so a late-joining client sees
        # the full timeline.
        for msg in list(state.task.progress_messages):
            yield {"type": "progress", "node": None, "message": msg}

        if state.done.is_set():
            yield {"type": "done", "status": state.task.status.value}
            return

        try:
            while True:
                # Race the queue against the done event so we exit promptly
                # when the task completes.
                done_task = asyncio.create_task(state.done.wait())
                queue_task = asyncio.create_task(state.queue.get())
                done, pending = await asyncio.wait(
                    {done_task, queue_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if queue_task in done:
                    yield queue_task.result()
                if done_task in done and state.queue.empty():
                    yield {"type": "done", "status": state.task.status.value}
                    return
        except asyncio.CancelledError:
            return

    # ---- persistence ---------------------------------------------------

    def _persist(self, task_id: str) -> None:
        state = self._tasks.get(task_id)
        if state is None:
            return
        path = self._results_dir / f"{task_id}.json"
        payload = {
            "task": state.task.model_dump(mode="json"),
            "report": state.report.model_dump(mode="json") if state.report else None,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def load_existing_reports(self) -> None:
        """Hydrate the in-memory store from JSON sidecars on startup.

        Tasks recovered this way are read-only history — there is no live
        queue or done-event for them, so subscribers will only see the
        replayed progress messages plus a synthetic ``done`` event.
        """
        for path in sorted(self._results_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            task = AnalysisTask.model_validate(payload["task"])
            report = AnalysisReport.model_validate(payload["report"]) if payload.get("report") else None
            with self._lock:
                if task.task_id in self._tasks:
                    continue
                state = _TaskState(task)
                state.report = report
                if task.status in (AnalysisStatus.SUCCEEDED, AnalysisStatus.FAILED):
                    state.done.set()
                self._tasks[task.task_id] = state


@contextmanager
def task_store_singleton(*, results_dir: str | os.PathLike):
    """Context manager so tests can swap the singleton."""
    store = TaskStore(results_dir=results_dir)
    store.load_existing_reports()
    yield store
