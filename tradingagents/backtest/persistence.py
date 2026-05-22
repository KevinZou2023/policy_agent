"""Persist :class:`BacktestResult` into ``storage.docs()``.

Three collections, written under a single ``run_id``:

* ``backtest_runs``  — one summary doc (params + metrics + status)
* ``backtest_trades`` — one doc per fill, ``_id = "{run_id}|{seq}"``
* ``backtest_equity`` — one doc per trading day, ``_id = "{run_id}|{date}"``

Splitting the trade log and equity curve out of the summary doc keeps the
summary cheap to fetch (history list view) and avoids the 16 MB Mongo
document limit on long runs.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

from tradingagents import storage

from .engine import BacktestResult

RUNS = "backtest_runs"
TRADES = "backtest_trades"
EQUITY = "backtest_equity"


def save_run(result: BacktestResult) -> str:
    """Write ``result`` to the three collections. Returns ``run_id``."""
    docs = storage.docs()
    summary = _summary_doc(result)
    docs.insert(RUNS, summary)

    for trade in result.trades:
        _id = f"{result.run_id}|{trade['seq']}"
        docs.insert(TRADES, {**trade, "_id": _id})

    for point in result.equity_curve:
        _id = f"{result.run_id}|{point['date']}"
        docs.insert(EQUITY, {**point, "run_id": result.run_id, "_id": _id})

    return result.run_id


def load_run(run_id: str) -> dict | None:
    """Return ``{summary, trades, equity_curve}`` or ``None`` if not found."""
    docs = storage.docs()
    summary = docs.get(RUNS, run_id)
    if summary is None:
        return None
    trades = docs.find(TRADES, {"run_id": run_id}, sort=[("seq", 1)])
    equity = docs.find(EQUITY, {"run_id": run_id}, sort=[("date", 1)])
    return {"summary": summary, "trades": trades, "equity_curve": equity}


def list_runs(ticker: str | None = None, limit: int = 50) -> list[dict]:
    """List recent backtest run summaries, newest first."""
    docs = storage.docs()
    filter_ = {"ticker": ticker} if ticker else None
    return docs.find(RUNS, filter_, sort=[("created_at", -1)], limit=limit)


def _summary_doc(result: BacktestResult) -> dict:
    """Build the summary doc — everything except the heavy lists."""
    body = asdict(result)
    body.pop("trades", None)
    body.pop("equity_curve", None)
    body["_id"] = result.run_id
    body["trades_count"] = len(result.trades)
    body["equity_points"] = len(result.equity_curve)
    return body


__all__ = ["save_run", "load_run", "list_runs", "RUNS", "TRADES", "EQUITY"]
