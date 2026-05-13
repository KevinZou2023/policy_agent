"""Integration smoke: vendor cache + task store on top of the storage layer."""

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["POLICY_AGENT_STORAGE_DIR"] = tempfile.mkdtemp(prefix="integ_test_")
print(f"storage root: {os.environ['POLICY_AGENT_STORAGE_DIR']}")

# --- vendor cache (proves dataflows/cache.py wires through to storage.kv) ---
from tradingagents import storage  # noqa: E402
storage.reset()

from tradingagents.dataflows import cache  # noqa: E402

cache.store("get_stock_data", ("600519", "2026-04-01", "2026-04-30"), {}, "# OHLCV mock\n")
got = cache.load("get_stock_data", ("600519", "2026-04-01", "2026-04-30"), {})
assert got == "# OHLCV mock\n"
print("PASS: cache.store/load through storage.kv")
print(f"  vendor_cache stats: {cache.stats()}")

# --- task store (proves analysis_runner can persist tasks to storage.docs) ---
from backend.models.schemas import (  # noqa: E402
    AnalysisReport,
    AnalysisStatus,
    FinalDecision,
    Market,
)
from backend.services.task_store import TaskStore  # noqa: E402

ts = TaskStore()
task = ts.create(ticker="600519", trade_date="2026-05-13", market=Market.A_SHARE)
print(f"created task: {task.task_id} status={task.status.value}")

ts.mark_started(task.task_id)
ts.push_progress(task.task_id, node="Market Analyst", message="📊 市场分析师")
ts.push_progress(task.task_id, node="Trader", message="💵 交易员")

refreshed = ts.get_task(task.task_id)
assert refreshed.status == AnalysisStatus.RUNNING
assert refreshed.current_node == "Trader"
assert refreshed.progress_messages == ["📊 市场分析师", "💵 交易员"]
print("PASS: progress messages persisted + replayable")

report = AnalysisReport(
    task_id=task.task_id,
    ticker="600519",
    trade_date="2026-05-13",
    market=Market.A_SHARE,
    status=AnalysisStatus.SUCCEEDED,
    market_report="## 技术分析\n趋势向上",
    decision=FinalDecision(rating="Buy", raw_text="**Rating**: Buy", price_target=1820.0, time_horizon="3-6 months"),
)
ts.mark_finished(task.task_id, report=report)

stored_report = ts.get_report(task.task_id)
assert stored_report is not None
assert stored_report.decision.rating == "Buy"
assert stored_report.decision.price_target == 1820.0
print("PASS: report persisted with structured decision")

recent = ts.list_recent(limit=5)
assert any(t.task_id == task.task_id for t in recent)
print(f"PASS: list_recent returns {len(recent)} task(s) including ours")

print()
print("ALL INTEGRATION CHECKS PASS")
