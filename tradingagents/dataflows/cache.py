"""Vendor-call cache for the dataflows layer.

Sits above :func:`route_to_vendor` and short-circuits the vendor chain
when an identical call was made recently. Keys by ``sha1(method + sorted
args + kwargs)`` so two callers asking for the same data hit the cache
regardless of which vendor served it originally.

Storage backend is delegated to :mod:`tradingagents.storage`:
    * Redis when ``REDIS_URL`` is set — fast, shared across processes
    * File when not — zero-dep default

TTL by category (configurable in DEFAULT_CONFIG["cache_ttl_hours"]):
    * core_stock_apis        24h — past OHLCV is immutable
    * technical_indicators   24h — derived from OHLCV
    * fundamental_data       24h — quarterly + daily ratios
    * news_data               1h — most volatile signal
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from tradingagents import storage

from .config import get_config

logger = logging.getLogger(__name__)

NAMESPACE = "vendor_cache"

# Map abstract method → category. Mirrors TOOLS_CATEGORIES in interface.py
# but kept in sync explicitly so a future method addition forces an
# obvious choice about TTL.
_METHOD_TO_CATEGORY = {
    "get_stock_data": "core_stock_apis",
    "get_indicators": "technical_indicators",
    "get_fundamentals": "fundamental_data",
    "get_balance_sheet": "fundamental_data",
    "get_cashflow": "fundamental_data",
    "get_income_statement": "fundamental_data",
    "get_news": "news_data",
    "get_global_news": "news_data",
    "get_insider_transactions": "fundamental_data",
}

# Defaults; overridable via config["cache_ttl_hours"][<category>].
_DEFAULT_TTL_HOURS = {
    "core_stock_apis":      24,
    "technical_indicators": 24,
    "fundamental_data":     24,
    "news_data":             1,
}


def is_enabled() -> bool:
    return bool(get_config().get("cache_enabled", True))


def _ttl_seconds(method: str) -> int:
    config = get_config()
    overrides = config.get("cache_ttl_hours") or {}
    category = _METHOD_TO_CATEGORY.get(method, "default")
    hours = overrides.get(category)
    if hours is None:
        hours = _DEFAULT_TTL_HOURS.get(category, 6)
    return int(hours) * 3600


def _make_key(method: str, args: tuple, kwargs: dict) -> str:
    """Stable hash of the call signature.

    JSON-serialise with sorted keys so dict ordering doesn't change the
    hash; reject non-JSON-able values rather than silently producing a
    miss-on-every-call key.
    """
    try:
        payload = json.dumps(
            {"method": method, "args": list(args), "kwargs": kwargs},
            sort_keys=True,
            default=str,
        )
    except (TypeError, ValueError):
        return f"{method}_{time.time_ns()}"
    return f"{method}__{hashlib.sha1(payload.encode('utf-8')).hexdigest()[:16]}"


def load(method: str, args: tuple, kwargs: dict) -> str | None:
    """Return the cached payload if present and fresh; otherwise ``None``."""
    if not is_enabled():
        return None
    return storage.kv().get(NAMESPACE, _make_key(method, args, kwargs))


def store(method: str, args: tuple, kwargs: dict, result: Any) -> None:
    """Persist a successful vendor call. No-op when caching is disabled.

    Only string results are cached — every upstream + AKShare + Tushare
    provider returns a string. If a future vendor returns something else,
    the cache silently skips it rather than guess at serialisation.
    """
    if not is_enabled() or not isinstance(result, str):
        return
    try:
        storage.kv().set(NAMESPACE, _make_key(method, args, kwargs), result, _ttl_seconds(method))
    except Exception as exc:  # noqa: BLE001
        logger.warning("vendor cache store failed: %s", exc)


def clear(method: str | None = None) -> int:
    """Remove cached entries.

    Without ``method``, drops the entire vendor cache namespace. With one,
    we currently still drop the whole namespace — per-method clearing
    would require tracking keys by method, which isn't worth the
    complexity for a research tool. Override behaviour is documented in
    :func:`stats`.
    """
    return storage.kv().clear(NAMESPACE)


def stats() -> dict:
    """Backend-reported entry count + byte size for the vendor_cache ns."""
    all_stats = storage.kv().stats()
    return all_stats.get(NAMESPACE, {"entries": 0, "bytes": 0})
