"""Redis-backed KV store.

Used as the hot cache for :func:`route_to_vendor` calls when ``REDIS_URL``
is configured. Falls back to file when Redis is unreachable.

Design notes:
    * Values are JSON-encoded so the cache is human-inspectable
      (``redis-cli GET key | jq``).
    * Keys are namespaced as ``<namespace>:<sha1(key)>`` so the same Redis
      instance can host multiple distinct caches.
    * TTL is set natively via ``setex``; no application-side expiry checks.
    * ``clear(namespace)`` uses ``SCAN`` + ``DELETE`` (not ``KEYS``) so it
      stays safe on production-sized databases.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional

from .base import KVStore

logger = logging.getLogger(__name__)


class RedisKVStore(KVStore):
    def __init__(self, url: str):
        try:
            import redis  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("redis-py is not installed; pip install redis") from exc
        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._url = url

    def ping(self) -> None:
        """Raise if the Redis server isn't reachable."""
        self._client.ping()

    # --- internal -------------------------------------------------------

    @staticmethod
    def _make_key(namespace: str, key: str) -> str:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        return f"{namespace}:{digest}"

    # --- KVStore --------------------------------------------------------

    def get(self, namespace: str, key: str) -> Optional[Any]:
        raw = self._client.get(self._make_key(namespace, key))
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Redis: corrupt JSON for %s/%s: %s", namespace, key, exc)
            return None

    def set(self, namespace: str, key: str, value: Any, ttl_seconds: int) -> None:
        body = json.dumps(value, ensure_ascii=False, default=str)
        rkey = self._make_key(namespace, key)
        if ttl_seconds > 0:
            self._client.setex(rkey, ttl_seconds, body)
        else:
            self._client.set(rkey, body)

    def delete(self, namespace: str, key: str) -> bool:
        return bool(self._client.delete(self._make_key(namespace, key)))

    def clear(self, namespace: Optional[str] = None) -> int:
        pattern = f"{namespace}:*" if namespace else "*"
        deleted = 0
        # SCAN is iterator-friendly and won't block the server like KEYS would.
        for k in self._client.scan_iter(match=pattern, count=500):
            self._client.delete(k)
            deleted += 1
        return deleted

    def stats(self) -> dict[str, dict]:
        # Build a per-namespace tally by scanning. Cheap until the cache is
        # huge; if that happens we'll switch to per-namespace counters.
        from collections import defaultdict
        counts: dict[str, int] = defaultdict(int)
        bytes_: dict[str, int] = defaultdict(int)
        for k in self._client.scan_iter(match="*", count=500):
            ns = k.split(":", 1)[0] if ":" in k else "_root"
            counts[ns] += 1
            try:
                size = self._client.memory_usage(k) or 0
            except Exception:
                size = 0
            bytes_[ns] += size
        return {ns: {"entries": counts[ns], "bytes": bytes_[ns]} for ns in counts}
