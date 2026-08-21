"""Front-positioned policy gate (门控前置).

The gate runs **before** the trader and produces a :class:`PolicySignal` that
becomes the trader's third input — *not* a post-filter that overwrites the
trader's rating afterwards. Why front-positioned:

* The post-filter hard gate (Plan A, applied in ``decision_batch_runner``
  after ``extract_rating``) overrides the rating from the policy *direction*
  alone. On single names it can fight a correct call — it vetoed valid Sells on
  万科 2024 and lost 3.6pp ("政策底 ≠ 市场底").
* Injecting the objective policy *brief* and letting the trader weigh it
  (Plan B) validated on the 512010 medical ETF (+4.4pp): the LLM keeps the
  price/news context and treats policy as one input among three.

So here we hand the trader ``brief_text`` (state + long/mid/short bias + recent
events, all PIT-safe) and keep the gate's verdict (``confidence_multiplier``
from a neutral Buy probe) only for *logging / attribution* in the comparison
runs — it is not injected into the prompt.

The advisor is constructed directly with an explicit events path rather than
through ``get_advisor()`` so the baseline gate is active by default, decoupled
from the ``POLICY_GATE_*`` env flags that drive the main backtest's Plan A/B.
When ``policy_gate`` isn't installed, the events file is missing, or the ticker
has no A-share industry mapping, the signal comes back ``available=False`` and
the trader simply runs on market + news (== the ``use_policy=False`` arm).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Optional

from .schemas import PolicySignal

logger = logging.getLogger(__name__)

# Cache one advisor per events-path. The advisor itself caches the parsed event
# set and a per-decision-date InMemoryStore, so a batch over many dates parses
# the jsonl once. Thread-safe (the advisor guards its stores with a lock).
_advisor_cache: dict[str, object] = {}
_advisor_lock = Lock()
_warned_unavailable = False


@lru_cache(maxsize=4096)
def _previous_trading_day(trade_date: str) -> str | None:
    """Return the prior SSE trading day without relying on batch call order."""

    from tradingagents.backtest.trade_calendar import trading_days

    current = datetime.strptime(trade_date, "%Y-%m-%d")
    start = (current - timedelta(days=45)).strftime("%Y-%m-%d")
    days = trading_days(start, trade_date, exchange="SSE")
    previous = [day for day in days if day < trade_date]
    return previous[-1] if previous else None


def _get_advisor(events_path: Optional[str]):
    """Build/return a ``PolicyGateAdvisor`` for ``events_path``, or None."""
    global _warned_unavailable
    if not events_path:
        return None

    from tradingagents.integrations.policy_gate_advisor import (
        PolicyGateAdvisor,
        _policy_gate_available,
    )

    if not _policy_gate_available():
        if not _warned_unavailable:
            logger.warning("baseline policy: `policy_gate` not installed — gate disabled (pip install -e E:/policy_gate)")
            _warned_unavailable = True
        return None

    path = Path(events_path)
    if not path.exists():
        if not _warned_unavailable:
            logger.warning("baseline policy: events file %s not found — gate disabled", path)
            _warned_unavailable = True
        return None

    with _advisor_lock:
        advisor = _advisor_cache.get(events_path)
        if advisor is None:
            advisor = PolicyGateAdvisor(path)
            _advisor_cache[events_path] = advisor
        return advisor


def evaluate_policy(ticker: str, trade_date: str, config) -> PolicySignal:
    """Compute the front-positioned :class:`PolicySignal` for ``ticker``/``trade_date``."""
    if not config.use_policy:
        return PolicySignal(available=False)

    advisor = _get_advisor(config.policy_events_path)
    if advisor is None:
        return PolicySignal(available=False)

    try:
        decision_dt = datetime.strptime(trade_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        logger.warning("baseline policy: bad trade_date %r", trade_date)
        return PolicySignal(available=False)

    # Industry mapping gates everything — no mapping (e.g. broad-index ETF) →
    # no policy memory → run on market + news only.
    from tradingagents.integrations.policy_gate_advisor import _lookup_industry

    try:
        industry = _lookup_industry(ticker)
    except Exception as exc:  # noqa: BLE001
        logger.warning("baseline policy: industry lookup failed for %s: %s", ticker, exc)
        industry = None
    if not industry:
        return PolicySignal(available=False)

    previous_day = _previous_trading_day(trade_date)
    previous_dt = (
        datetime.strptime(previous_day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if previous_day
        else None
    )

    # The brief keeps historical context, while the deterministic trigger view
    # exposes only events first visible since the previous trading decision.
    try:
        brief_view = advisor.brief_with_triggers(ticker, decision_dt, previous_dt)
    except Exception as exc:  # noqa: BLE001
        logger.warning("baseline policy: brief failed for %s @ %s: %s", ticker, trade_date, exc)
        brief_view = None
    if brief_view is None or not brief_view.text:
        return PolicySignal(available=False, industry=industry)

    signal = PolicySignal(
        available=True,
        industry=industry,
        previous_decision_date=previous_day,
        new_event_ids=list(brief_view.new_event_ids),
        new_source_doc_ids=list(brief_view.new_source_doc_ids),
        brief_text=brief_view.text,
    )

    # Best-effort structured fields for attribution (NOT injected into prompt).
    _attach_state(signal, advisor, industry, decision_dt)
    _attach_verdict(signal, advisor, ticker, decision_dt)
    return signal


def _attach_state(signal: PolicySignal, advisor, industry: str, decision_dt: datetime) -> None:
    """Pull the structured policy state (bias/confidence) for logging."""
    try:
        from policy_gate import conflict, state_machine
        from policy_gate.pipeline import tick_industry

        store = advisor._store_for(decision_dt)
        tick_industry(industry, decision_dt, store)
        report = conflict.detect(industry, store)
        state = state_machine.compute_state(industry, store, report, decision_dt)
        signal.state = getattr(state, "state", None)
        signal.long_bias = getattr(state, "long_bias", None)
        signal.mid_bias = getattr(state, "mid_bias", None)
        signal.short_bias = getattr(state, "short_bias", None)
        signal.state_confidence = getattr(state, "confidence", None)
    except Exception as exc:  # noqa: BLE001
        logger.debug("baseline policy: state introspection failed: %s", exc)


def _attach_verdict(signal: PolicySignal, advisor, ticker: str, decision_dt: datetime) -> None:
    """Probe the gate with a neutral Buy to record its conviction multiplier."""
    try:
        adj = advisor.judge(ticker, decision_dt, "Buy")
        if adj is not None:
            signal.confidence_multiplier = getattr(adj, "confidence_multiplier", None)
            signal.gate_reason = getattr(adj, "reason", None)
    except Exception as exc:  # noqa: BLE001
        logger.debug("baseline policy: judge probe failed: %s", exc)
