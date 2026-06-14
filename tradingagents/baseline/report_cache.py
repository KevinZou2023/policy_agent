"""Storage-backed cache for analyst (market/news) reports.

The market and news reports depend only on ``(kind, ticker, trade_date, model,
lookback)`` — NOT on the selector logic or the policy switch. So caching them
lets selector iteration reuse them (≈3x fewer LLM calls per re-run) and lets the
``--no-policy`` ablation reuse the policy arm's *identical* reports (cleaner
isolation + nearly free). Cached reports are PIT-safe: the key pins the date, so
a reused report covers exactly the same point-in-time window.

Failures (no storage, etc.) degrade to a fresh compute — the cache never breaks
a run, it only speeds it up.
"""

from __future__ import annotations

import logging
from typing import Callable

from tradingagents import storage

logger = logging.getLogger(__name__)

_COLLECTION = "agent_reports"


def report_key(kind: str, ticker: str, trade_date: str, model: str, lookback: int) -> str:
    return f"{kind}|{ticker}|{trade_date}|{model}|{lookback}"


def get_or_compute(key: str, compute: Callable[[], str], *, enabled: bool = True) -> str:
    """Return the cached report for ``key``, or compute + store it."""
    if not enabled:
        return compute()

    try:
        hit = storage.docs().get(_COLLECTION, key)
        if hit and hit.get("report"):
            logger.debug("report_cache hit: %s", key)
            return hit["report"]
    except Exception as exc:  # noqa: BLE001 — cache must never break a run
        logger.debug("report_cache get failed (%s); computing fresh", exc)
        return compute()

    report = compute()
    try:
        docs = storage.docs()
        body = {"_id": key, "report": report}
        if docs.get(_COLLECTION, key) is None:
            docs.insert(_COLLECTION, body)
        else:
            docs.update(_COLLECTION, key, body)
    except Exception as exc:  # noqa: BLE001
        logger.debug("report_cache store failed (%s); continuing", exc)
    return report
