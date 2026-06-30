"""Batch-run the baseline pipeline over a date range and persist decisions.

Mirrors what ``DecisionBatchRunner`` does for the full graph, but for the
linear baseline and without the in-memory job/SSE machinery — a batch is just:
walk trading days, run the pipeline, upsert each decision into
``daily_decisions`` with ``source="baseline_agent"`` and a distinct
``decision_run_id``. That makes the output a drop-in for the existing
comparison scripts (``run_policygate_compare.py`` et al.) and the
``RollingDecision`` backtest.

The baseline has no reflection / memory loop, so there's no forward-looking
leak to disarm (cf. ``_disarm_forward_looking_reflection``). Data windows are
bounded at ``trade_date`` by each analyst, so the only residual PIT caveat is
the "leaky" news source — hence ``demo_only`` defaults to True whenever news is
part of the pipeline (it always is here), same convention as the full runner.
"""

from __future__ import annotations

import logging
import queue
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from tradingagents import storage
from tradingagents.backtest.trade_calendar import trading_days

from .calibration_pipeline import CalibrationAgent, CalibrationResult
from .config import BaselineConfig
from .modulation_pipeline import ModulationAgent, ModulationResult
from .pipeline import BaselineAgent, BaselineResult
from .policy_offense_pipeline import PolicyOffenseAgent, PolicyOffenseResult
from .selection_pipeline import SelectionAgent, SelectionResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Date selection
# ---------------------------------------------------------------------------


def build_dates(start_date: str, end_date: str, frequency: str = "weekly", exchange: str = "SSE") -> List[str]:
    """Trading days in range, optionally thinned to one per ISO week."""
    days = trading_days(start_date, end_date, exchange=exchange)
    if frequency == "daily":
        return days
    if frequency == "weekly":
        seen: set[tuple[int, int]] = set()
        weekly: List[str] = []
        for d in days:
            iso = datetime.strptime(d, "%Y-%m-%d").isocalendar()
            key = (iso[0], iso[1])
            if key not in seen:
                seen.add(key)
                weekly.append(d)  # first trading day of each ISO week
        return weekly
    raise ValueError(f"unknown frequency {frequency!r} (expected 'daily' or 'weekly')")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class BaselineBatchRunner:
    """Run the baseline over many (ticker, date) pairs and persist the results."""

    _SOURCES = {
        "baseline": "baseline_agent",
        "calibrated": "baseline_calib",
        "selection": "baseline_selector",
        "modulation": "policy_modulation",
        "policy_offense": "policy_offense",
    }

    def __init__(self, config: Optional[BaselineConfig] = None, *, mode: str = "baseline"):
        self.config = config or BaselineConfig()
        if mode not in self._SOURCES:
            raise ValueError(f"unknown baseline mode {mode!r} (expected one of {list(self._SOURCES)})")
        self.mode = mode
        self.source = self._SOURCES[mode]

    def run(
        self,
        ticker: str,
        dates: List[str],
        *,
        decision_run_id: Optional[str] = None,
        concurrency: int = 1,
        persist: bool = True,
        demo_only: bool = True,
        progress: Optional[Callable[[str, "BaselineResult | CalibrationResult | ModulationResult | PolicyOffenseResult | None", Optional[str]], None]] = None,
    ) -> Dict:
        """Execute the baseline for each date; return a summary dict.

        ``progress(date, result_or_None, error_or_None)`` is called after each
        date so a CLI can print live. ``decision_run_id`` ties the persisted
        rows together (generated if not supplied).
        """
        run_id = decision_run_id or uuid.uuid4().hex[:12]
        n_workers = min(max(1, concurrency), max(1, len(dates)))
        logger.info(
            "BaselineBatch %s: %s × %d dates (workers=%d, use_policy=%s)",
            run_id, ticker, len(dates), n_workers, self.config.use_policy,
        )

        if persist:
            self._upsert_run(run_id, ticker, dates, status="running", demo_only=demo_only)

        # One agent per worker so LLM clients aren't shared across threads.
        agent_cls = {
            "calibrated": CalibrationAgent,
            "selection": SelectionAgent,
            "modulation": ModulationAgent,
            "policy_offense": PolicyOffenseAgent,
        }.get(self.mode, BaselineAgent)
        agents = [agent_cls(self.config) for _ in range(n_workers)]

        date_queue: "queue.Queue[str]" = queue.Queue()
        for d in dates:
            date_queue.put(d)

        ratings: Dict[str, str] = {}
        confidences: Dict[str, float] = {}
        errors: List[Dict[str, str]] = []
        lock = threading.Lock()

        def _worker(agent: BaselineAgent) -> None:
            while True:
                try:
                    date = date_queue.get_nowait()
                except queue.Empty:
                    return
                try:
                    result = agent.run(ticker, date)
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
                    logger.warning("BaselineBatch %s %s failed: %s", run_id, date, err)
                    logger.debug("traceback:\n%s", traceback.format_exc())
                    with lock:
                        errors.append({"date": date, "error": err})
                    if progress:
                        progress(date, None, err)
                    continue

                if persist:
                    _persist_decision(result, decision_run_id=run_id, demo_only=demo_only, source=self.source)
                with lock:
                    ratings[date] = result.rating
                    confidences[date] = result.decision.confidence
                if progress:
                    progress(date, result, None)

        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix=f"baseline-{run_id}") as ex:
            futures = [ex.submit(_worker, a) for a in agents]
            for f in futures:
                f.result()

        if persist:
            self._upsert_run(
                run_id, ticker, dates, status="completed", demo_only=demo_only,
                decision_count=len(ratings), error_count=len(errors),
            )

        logger.info("BaselineBatch %s done: %d ok, %d errors", run_id, len(ratings), len(errors))
        return {
            "decision_run_id": run_id,
            "ticker": ticker,
            "ratings": ratings,
            "confidences": confidences,
            "errors": errors,
            "demo_only": demo_only,
        }

    def _analysts(self) -> List[str]:
        """Components recorded on the run doc (mode-aware, for attribution)."""
        base = ["market", "news"]
        if self.config.use_policy:
            base = base + ["policy"]
        if self.mode == "selection":
            base = base + ["selector"]
        if self.mode == "modulation":
            base = base + ["policy_tradability_judge", "mean_revert_base"]
        if self.mode == "policy_offense":
            base = base + ["policy_tradability_judge", "policy_only_offense"]
        return base

    def _upsert_run(self, run_id, ticker, dates, *, status, demo_only, decision_count=0, error_count=0) -> None:
        docs = storage.docs()
        body = {
            "_id": run_id,
            "run_id": run_id,
            "ticker": ticker,
            "start_date": dates[0] if dates else "",
            "end_date": dates[-1] if dates else "",
            "frequency": "custom",
            "analysts": self._analysts(),
            "strict": not demo_only,
            "demo_only": demo_only,
            "status": status,
            "source": self.source,
            "mode": self.mode,
            "created_at": _now_iso(),
            "finished_at": _now_iso() if status == "completed" else None,
            "llm_provider": self.config.llm_provider,
            "deep_think_llm": self.config.trader_model,
            "quick_think_llm": self.config.analyst_model,
            "use_policy": self.config.use_policy,
            "decision_count": decision_count,
            "error_count": error_count,
        }
        if docs.get("decision_runs", run_id) is None:
            docs.insert("decision_runs", body)
        else:
            docs.update("decision_runs", run_id, body)


def _persist_decision(
    result: BaselineResult | CalibrationResult | ModulationResult | PolicyOffenseResult,
    *,
    decision_run_id: str,
    demo_only: bool,
    source: str,
) -> None:
    docs = storage.docs()
    body = result.to_decision_doc(decision_run_id=decision_run_id, demo_only=demo_only, source=source)
    _id = body["_id"]
    if docs.get("daily_decisions", _id) is None:
        docs.insert("daily_decisions", body)
    else:
        docs.update("daily_decisions", _id, body)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
