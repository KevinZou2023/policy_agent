"""MongoDB-backed Doc store.

Selected by setting ``MONGODB_URL`` in the environment. Each ``collection``
in the API maps to a Mongo collection of the same name within the
configured database (default ``policy_agent``).

Design notes:
    * Documents store ``_id`` as a string; MongoDB's native ``ObjectId``
      adds nothing for us and complicates JSON round-tripping.
    * Filter operators in :func:`base.DocStore` map 1:1 to Mongo operators
      so we can pass them through unchanged.
    * Sort tuples ``[(field, 1|-1)]`` are also Mongo-native.
    * Indexes are created lazily on first insert into a known
      "well-known" collection (``analysis_tasks``, ``backtest_runs``,
      ``etf_holdings``) — see :func:`_ensure_indexes`.
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from .base import DocStore

logger = logging.getLogger(__name__)


# Indexes created on first write to these collections. Add entries here as
# new collections appear; an unknown collection still works, it just won't
# get an index. None of these are unique — uniqueness is enforced at the
# application layer by building deterministic ``_id`` strings (see
# ``tradingagents.etf.schema`` and ``tradingagents.backtest.persistence``).
_INDEXES_BY_COLLECTION = {
    "analysis_tasks": [
        [("ticker", 1), ("created_at", -1)],
        [("status", 1)],
    ],
    "analysis_reports": [
        [("task_id", 1)],
    ],
    "daily_decisions": [
        # Time-indexed decisions feeding the rolling backtest.
        # _id = "{decision_run_id}|{ticker}|{trade_date}" for batch-produced
        # rows; legacy "{ticker}|{trade_date}" for manual / analysis-derived.
        [("ticker", 1), ("trade_date", 1)],
        [("decision_run_id", 1), ("trade_date", 1)],
    ],
    "decision_runs": [
        # Frozen sets of decisions (one decision_run = one AI batch invocation).
        # The rolling backtest consumes by decision_run_id for reproducibility.
        [("ticker", 1), ("created_at", -1)],
        [("status", 1)],
    ],
    "backtest_runs": [
        [("ticker", 1), ("strategy", 1)],
        [("created_at", -1)],
    ],
    "backtest_trades": [
        [("run_id", 1), ("seq", 1)],
    ],
    "backtest_equity": [
        [("run_id", 1), ("date", 1)],
    ],
    "etf_basic": [
        [("ts_code", 1)],
    ],
    "etf_constituents": [
        [("index_code", 1), ("trade_date", -1), ("con_code", 1)],
    ],
    "etf_holdings": [
        # ts_code matches Tushare's naming so we don't translate at the boundary.
        [("ts_code", 1), ("end_date", -1)],
    ],
    "etf_daily": [
        [("ts_code", 1), ("trade_date", -1)],
    ],
    "etf_nav": [
        [("ts_code", 1), ("nav_date", -1)],
    ],
    "trade_calendar": [
        [("exchange", 1), ("cal_date", -1)],
    ],
    "news_articles": [
        # PIT lookup: "give me everything published <= curr_date" requires
        # an index on datetime. (src, datetime) lets us slice by source
        # quickly when an analyst only wants e.g. 财联社 wire.
        [("datetime", -1)],
        [("src", 1), ("datetime", -1)],
    ],
}


class MongoDocStore(DocStore):
    def __init__(self, url: str, db_name: str = "policy_agent"):
        try:
            from pymongo import MongoClient  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("pymongo is not installed; pip install pymongo") from exc

        self._client = MongoClient(
            url,
            serverSelectionTimeoutMS=int_env("MONGO_SERVER_SELECTION_TIMEOUT_MS", 5000),
            connectTimeoutMS=int_env("MONGO_CONNECT_TIMEOUT_MS", 30000),
            socketTimeoutMS=int_env("MONGO_SOCKET_TIMEOUT_MS", 60000),
        )
        self._db = self._client[db_name]
        self._url = url
        self._db_name = db_name
        self._indexed: set[str] = set()

    def ping(self) -> None:
        self._client.admin.command("ping")

    # --- internal -------------------------------------------------------

    def _coll(self, collection: str):
        c = self._db[collection]
        if collection not in self._indexed:
            self._ensure_indexes(collection, c)
            self._indexed.add(collection)
        return c

    def _ensure_indexes(self, collection: str, mongo_coll) -> None:
        spec = _INDEXES_BY_COLLECTION.get(collection)
        if not spec:
            return
        for keys in spec:
            try:
                mongo_coll.create_index(keys)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "MongoDB: failed to create index %s on %s: %s", keys, collection, exc,
                )

    # --- DocStore -------------------------------------------------------

    def insert(self, collection: str, doc: dict) -> str:
        doc = dict(doc)
        if "_id" not in doc:
            doc["_id"] = uuid.uuid4().hex
        self._coll(collection).insert_one(doc)
        return doc["_id"]

    def get(self, collection: str, doc_id: str) -> Optional[dict]:
        return self._coll(collection).find_one({"_id": doc_id})

    def update(self, collection: str, doc_id: str, patch: dict, *, upsert: bool = False) -> bool:
        result = self._coll(collection).update_one(
            {"_id": doc_id}, {"$set": patch}, upsert=upsert
        )
        return result.modified_count > 0 or (upsert and result.upserted_id is not None)

    def find(
        self,
        collection: str,
        filter: dict | None = None,
        *,
        sort: list[tuple[str, int]] | None = None,
        limit: int | None = None,
        skip: int = 0,
    ) -> list[dict]:
        cursor = self._coll(collection).find(filter or {})
        if sort:
            cursor = cursor.sort(sort)
        if skip:
            cursor = cursor.skip(skip)
        if limit is not None:
            cursor = cursor.limit(limit)
        return list(cursor)

    def find_one(self, collection: str, filter: dict) -> Optional[dict]:
        return self._coll(collection).find_one(filter)

    def delete(self, collection: str, doc_id: str) -> bool:
        result = self._coll(collection).delete_one({"_id": doc_id})
        return result.deleted_count > 0

    def count(self, collection: str, filter: dict | None = None) -> int:
        return self._coll(collection).count_documents(filter or {})


def int_env(name: str, default: int) -> int:
    """Read an int from env with fallback. Local helper to keep import surface tight."""
    import os
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default
