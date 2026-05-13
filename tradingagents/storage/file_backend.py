"""File-based KV + Doc backends.

Layout:
    <root>/
    ├── kv/
    │   └── <namespace>/<sha1-of-key>.json    # value + expiry metadata
    └── docs/
        └── <collection>/<doc_id>.json         # one file per record

Both backends use atomic writes (tmp file + ``os.replace``) to survive
crashes mid-write. The Doc store keeps an in-memory index per collection
so ``find`` doesn't re-read every file on every query.

Use cases:
    * Pure-file mode (no MongoDB / no Redis) — default install
    * Fallback when Mongo/Redis are configured but unreachable
    * Tests (override the root via ctor)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .base import DocStore, KVStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# KV
# ---------------------------------------------------------------------------


class FileKVStore(KVStore):
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Reentrant: insert/_write/_index call each other while holding the lock.
        self._lock = threading.RLock()

    # --- internal helpers -----------------------------------------------

    def _ns_dir(self, namespace: str) -> Path:
        d = self.root / namespace
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _path(self, namespace: str, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        return self._ns_dir(namespace) / f"{digest}.json"

    # --- KVStore --------------------------------------------------------

    def get(self, namespace: str, key: str) -> Optional[Any]:
        path = self._path(namespace, key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.debug("FileKV: corrupt entry %s: %s", path, exc)
            return None
        expires = payload.get("expires_at")
        if expires is not None and time.time() > expires:
            return None
        return payload.get("value")

    def set(self, namespace: str, key: str, value: Any, ttl_seconds: int) -> None:
        path = self._path(namespace, key)
        payload = {
            "key": key,
            "value": value,
            "stored_at": time.time(),
            "expires_at": (time.time() + ttl_seconds) if ttl_seconds > 0 else None,
        }
        tmp = path.with_suffix(".json.tmp")
        with self._lock:
            try:
                tmp.write_text(
                    json.dumps(payload, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
                os.replace(tmp, path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("FileKV: store failed for %s: %s", path, exc)

    def delete(self, namespace: str, key: str) -> bool:
        path = self._path(namespace, key)
        if not path.exists():
            return False
        try:
            path.unlink()
            return True
        except Exception:  # noqa: BLE001
            return False

    def clear(self, namespace: Optional[str] = None) -> int:
        deleted = 0
        if namespace is None:
            targets = list(self.root.rglob("*.json"))
        else:
            targets = list(self._ns_dir(namespace).glob("*.json"))
        for path in targets:
            try:
                path.unlink()
                deleted += 1
            except Exception:
                continue
        return deleted

    def stats(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if not self.root.exists():
            return out
        for ns_dir in self.root.iterdir():
            if not ns_dir.is_dir():
                continue
            files = list(ns_dir.glob("*.json"))
            out[ns_dir.name] = {
                "entries": len(files),
                "bytes": sum(f.stat().st_size for f in files),
            }
        return out


# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------


def _matches(doc: dict, filter: dict) -> bool:
    """Evaluate a MongoDB-subset filter against a doc."""
    for field, expected in (filter or {}).items():
        actual = doc.get(field)
        if isinstance(expected, dict):
            for op, operand in expected.items():
                if op == "$eq" and actual != operand:
                    return False
                elif op == "$ne" and actual == operand:
                    return False
                elif op == "$in" and actual not in operand:
                    return False
                elif op == "$nin" and actual in operand:
                    return False
                elif op == "$gte" and not (actual is not None and actual >= operand):
                    return False
                elif op == "$lte" and not (actual is not None and actual <= operand):
                    return False
                elif op == "$gt" and not (actual is not None and actual > operand):
                    return False
                elif op == "$lt" and not (actual is not None and actual < operand):
                    return False
                elif op == "$exists":
                    if operand and field not in doc:
                        return False
                    if not operand and field in doc:
                        return False
                elif op not in {"$eq", "$ne", "$in", "$nin", "$gte", "$lte", "$gt", "$lt", "$exists"}:
                    raise ValueError(f"Unsupported filter operator: {op}")
        else:
            if actual != expected:
                return False
    return True


def _sort_key(doc: dict, fields: list[tuple[str, int]]):
    """Compose a sort key tuple, mapping ``-1`` → reversed via negation."""
    out = []
    for field, direction in fields:
        v = doc.get(field)
        if v is None:
            # Push None to the end regardless of direction, like Mongo.
            out.append((1 if direction > 0 else -1, 0))
        else:
            out.append((0, v))
    return out


class FileDocStore(DocStore):
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Reentrant: insert/_write/_index call each other while holding the lock.
        self._lock = threading.RLock()
        # Per-collection in-memory index: id → path. Lazy-built on first
        # access so startup stays cheap when collections are large.
        self._indexes: dict[str, dict[str, Path]] = {}

    # --- internal helpers -----------------------------------------------

    def _coll_dir(self, collection: str) -> Path:
        d = self.root / collection
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _path(self, collection: str, doc_id: str) -> Path:
        # doc_id is opaque but we want filesystem-safe; sha1 it for the path.
        safe = hashlib.sha1(doc_id.encode("utf-8")).hexdigest()
        return self._coll_dir(collection) / f"{safe}.json"

    def _index(self, collection: str) -> dict[str, Path]:
        if collection in self._indexes:
            return self._indexes[collection]
        with self._lock:
            if collection in self._indexes:
                return self._indexes[collection]
            idx: dict[str, Path] = {}
            for path in self._coll_dir(collection).glob("*.json"):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    doc_id = payload.get("_id")
                    if doc_id:
                        idx[doc_id] = path
                except Exception:
                    continue
            self._indexes[collection] = idx
            return idx

    def _write(self, collection: str, doc: dict) -> Path:
        doc_id = doc["_id"]
        path = self._path(collection, doc_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, path)
        self._index(collection)[doc_id] = path
        return path

    def _read(self, path: Path) -> Optional[dict]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    # --- DocStore -------------------------------------------------------

    def insert(self, collection: str, doc: dict) -> str:
        with self._lock:
            doc = dict(doc)
            if "_id" not in doc:
                doc["_id"] = uuid.uuid4().hex
            self._write(collection, doc)
            return doc["_id"]

    def get(self, collection: str, doc_id: str) -> Optional[dict]:
        path = self._index(collection).get(doc_id)
        if path is None or not path.exists():
            return None
        return self._read(path)

    def update(self, collection: str, doc_id: str, patch: dict, *, upsert: bool = False) -> bool:
        with self._lock:
            existing = self.get(collection, doc_id)
            if existing is None:
                if not upsert:
                    return False
                existing = {"_id": doc_id}
            existing.update(patch)
            existing["_id"] = doc_id
            self._write(collection, existing)
            return True

    def find(
        self,
        collection: str,
        filter: dict | None = None,
        *,
        sort: list[tuple[str, int]] | None = None,
        limit: int | None = None,
        skip: int = 0,
    ) -> list[dict]:
        results = []
        for path in self._index(collection).values():
            doc = self._read(path)
            if doc is None:
                continue
            if filter and not _matches(doc, filter):
                continue
            results.append(doc)

        if sort:
            # Apply each sort field in reverse (Python sorts are stable)
            for field, direction in reversed(sort):
                results.sort(
                    key=lambda d, f=field: (d.get(f) is None, d.get(f)),
                    reverse=(direction < 0),
                )

        if skip:
            results = results[skip:]
        if limit is not None:
            results = results[:limit]
        return results

    def find_one(self, collection: str, filter: dict) -> Optional[dict]:
        results = self.find(collection, filter, limit=1)
        return results[0] if results else None

    def delete(self, collection: str, doc_id: str) -> bool:
        with self._lock:
            idx = self._index(collection)
            path = idx.pop(doc_id, None)
            if path is None or not path.exists():
                return False
            try:
                path.unlink()
                return True
            except Exception:
                return False

    def count(self, collection: str, filter: dict | None = None) -> int:
        if filter is None:
            return len(self._index(collection))
        return sum(
            1 for path in self._index(collection).values()
            if (doc := self._read(path)) is not None and _matches(doc, filter)
        )
