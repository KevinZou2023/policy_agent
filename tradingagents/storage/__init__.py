"""Storage abstraction for vendor cache, analysis tasks, backtest runs, ETF data.

Two interfaces:
    * :class:`KVStore` — TTL-aware key/value, used for vendor-call cache
      (short-lived, hash-keyed lookups). Backed by Redis when available,
      otherwise file-based.
    * :class:`DocStore` — queryable JSON documents, used for analysis
      tasks today and for backtest runs / ETF holdings going forward.
      Backed by MongoDB when available, otherwise file-based.

Selection is automatic and lazy:
    * ``MONGODB_URL`` env var present → try MongoDB; fall back to file on
      connection failure with a one-line warning.
    * ``REDIS_URL`` env var present → try Redis; fall back to file on
      connection failure.
    * Neither set → pure file mode. Zero extra services required.

Override programmatically with :func:`configure` (mostly for tests).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

from .base import DocStore, KVStore
from .file_backend import FileDocStore, FileKVStore

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_kv: Optional[KVStore] = None
_docs: Optional[DocStore] = None


def _build_kv() -> KVStore:
    """Try Redis first (if ``REDIS_URL`` is set), fall back to file."""
    redis_url = os.getenv("REDIS_URL")
    if redis_url:
        try:
            from .redis_backend import RedisKVStore
            store = RedisKVStore(redis_url)
            store.ping()
            logger.info("Storage: KVStore → Redis at %s", _safe_url(redis_url))
            return store
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis unavailable (%s); falling back to file KV", exc)
    file_dir = os.getenv("POLICY_AGENT_VENDOR_CACHE_DIR") or _default_file_dir() / "kv"
    return FileKVStore(file_dir)


def _build_docs() -> DocStore:
    """Try MongoDB first (if ``MONGODB_URL`` is set), fall back to file."""
    mongo_url = os.getenv("MONGODB_URL")
    if mongo_url:
        try:
            from .mongo_backend import MongoDocStore
            db_name = os.getenv("MONGODB_DATABASE", "policy_agent")
            store = MongoDocStore(mongo_url, db_name)
            store.ping()
            logger.info("Storage: DocStore → MongoDB %s/%s", _safe_url(mongo_url), db_name)
            return store
        except Exception as exc:  # noqa: BLE001
            logger.warning("MongoDB unavailable (%s); falling back to file docs", exc)
    file_dir = _default_file_dir() / "docs"
    return FileDocStore(file_dir)


def _default_file_dir():
    from pathlib import Path
    custom = os.getenv("POLICY_AGENT_STORAGE_DIR")
    if custom:
        return Path(custom)
    return Path.home() / ".policy_agent"


def _safe_url(url: str) -> str:
    """Mask username/password in a URL when logging."""
    import re
    return re.sub(r"://[^@]+@", "://***:***@", url)


def kv() -> KVStore:
    """Return the process-wide KV store, building it on first use."""
    global _kv
    if _kv is None:
        with _lock:
            if _kv is None:
                _kv = _build_kv()
    return _kv


def docs() -> DocStore:
    """Return the process-wide Doc store, building it on first use."""
    global _docs
    if _docs is None:
        with _lock:
            if _docs is None:
                _docs = _build_docs()
    return _docs


def configure(*, kv_store: KVStore | None = None, doc_store: DocStore | None = None) -> None:
    """Swap the singletons (tests + advanced callers)."""
    global _kv, _docs
    with _lock:
        if kv_store is not None:
            _kv = kv_store
        if doc_store is not None:
            _docs = doc_store


def reset() -> None:
    """Drop the singletons so the next call re-detects backends."""
    global _kv, _docs
    with _lock:
        _kv = None
        _docs = None


def describe() -> dict:
    """Inspect which backend is currently active. Useful for /healthz."""
    return {
        "kv": type(kv()).__name__,
        "docs": type(docs()).__name__,
    }


__all__ = ["KVStore", "DocStore", "kv", "docs", "configure", "reset", "describe"]
