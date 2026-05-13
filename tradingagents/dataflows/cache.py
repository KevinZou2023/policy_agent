"""File-based caching for the vendor-routed data layer.

Why file-based and not MongoDB/Redis?
    This is a single-user research tool. The original TradingAgents-CN
    fork shipped a 3-tier (MongoDB → Redis → file) cache that solved
    problems we don't have (multi-tenant, horizontal scale, shared
    cache across processes). One layer of well-organised JSON files in
    ``~/.policy_agent/cache/`` is enough and keeps the install footprint
    to zero extra services.

Caching strategy:
    The wrapper sits *above* :func:`route_to_vendor` and keys by
    ``(method, args, kwargs)``. That means whichever vendor served a
    given call (Tushare succeeded, or it fell through to AKShare), the
    next identical call hits the cache regardless of which vendor would
    serve it now. This is the right trade-off for research workflows
    where the same ticker/date is re-analyzed many times.

TTL by category:
    Different data has different freshness requirements. OHLCV / financials
    for past dates never change; today's intraday changes constantly. We
    pick conservative defaults that prefer freshness over hit rate, and
    expose them via ``cache_ttl_hours`` in DEFAULT_CONFIG so users can
    bump them up to save more API calls.

Cache invalidation:
    No proactive invalidation. Stale entries are detected at read time
    (mtime + TTL) and silently ignored. Users can ``rm -rf`` the cache
    dir at any time without breaking anything; it'll just rebuild.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from .config import get_config

logger = logging.getLogger(__name__)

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
# News is short because LLM agents care about the latest headlines;
# financials are long because they only update quarterly.
_DEFAULT_TTL_HOURS = {
    "core_stock_apis":      24,    # OHLCV — past-date data never changes
    "technical_indicators": 24,    # derived from OHLCV
    "fundamental_data":     24,    # quarterly updates
    "news_data":             1,    # freshest signal
}

_lock = threading.Lock()


def _resolve_cache_root() -> Path:
    """Honor explicit config first, then env var, then ``~/.policy_agent/cache``."""
    config = get_config()
    explicit = config.get("vendor_cache_dir")
    if explicit:
        return Path(explicit)
    env_dir = os.getenv("POLICY_AGENT_VENDOR_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".policy_agent" / "cache"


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
            default=str,  # tolerate dates / enums; just use repr
        )
    except (TypeError, ValueError):
        # Pathological case — return a unique key so we don't poison the cache.
        return f"{method}_{time.time_ns()}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"{method}__{digest}"


def _entry_path(key: str) -> Path:
    method = key.split("__", 1)[0]
    category = _METHOD_TO_CATEGORY.get(method, "default")
    return _resolve_cache_root() / category / f"{key}.json"


def is_enabled() -> bool:
    config = get_config()
    return bool(config.get("cache_enabled", True))


def load(method: str, args: tuple, kwargs: dict) -> str | None:
    """Return the cached payload if present and fresh; otherwise ``None``."""
    if not is_enabled():
        return None
    path = _entry_path(_make_key(method, args, kwargs))
    if not path.exists():
        return None
    try:
        age = time.time() - path.stat().st_mtime
        if age > _ttl_seconds(method):
            return None
        body = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.debug("cache load failed for %s: %s", path, exc)
        return None
    return body.get("result")


def store(method: str, args: tuple, kwargs: dict, result: Any) -> None:
    """Persist a successful vendor call. No-op when caching is disabled."""
    if not is_enabled():
        return
    # Only cache string responses — every upstream + AKShare + Tushare
    # provider returns a string. If a future vendor returns something
    # else, the cache silently skips it rather than guess at serialisation.
    if not isinstance(result, str):
        return
    key = _make_key(method, args, kwargs)
    path = _entry_path(key)
    payload = {
        "method": method,
        "args": list(args),
        "kwargs": kwargs,
        "stored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "result": result,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with _lock:
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("cache store failed for %s: %s", path, exc)


def clear(method: str | None = None) -> int:
    """Remove cached entries. Returns the number of files deleted.

    With ``method=None`` clears the entire cache. Useful for tests and for
    a future ``policy-agent cache clear`` CLI verb.
    """
    root = _resolve_cache_root()
    if not root.exists():
        return 0
    deleted = 0
    if method is None:
        for path in root.rglob("*.json"):
            path.unlink(missing_ok=True)
            deleted += 1
        return deleted
    category = _METHOD_TO_CATEGORY.get(method, "default")
    for path in (root / category).glob(f"{method}__*.json"):
        path.unlink(missing_ok=True)
        deleted += 1
    return deleted


def stats() -> dict:
    """Return per-category cache stats: file count + total bytes."""
    root = _resolve_cache_root()
    out: dict[str, dict[str, int]] = {}
    if not root.exists():
        return out
    for cat_dir in root.iterdir():
        if not cat_dir.is_dir():
            continue
        files = list(cat_dir.glob("*.json"))
        out[cat_dir.name] = {
            "entries": len(files),
            "bytes": sum(f.stat().st_size for f in files),
        }
    return out
