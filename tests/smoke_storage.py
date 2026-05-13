"""Smoke test for the storage abstraction."""

import os
import sys
import tempfile
from pathlib import Path

# Allow `python tests/smoke_storage.py` from the repo root by prepending
# the project root to sys.path. Without this, Python only adds tests/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["POLICY_AGENT_STORAGE_DIR"] = tempfile.mkdtemp(prefix="storage_test_")
print(f"storage root: {os.environ['POLICY_AGENT_STORAGE_DIR']}")

from tradingagents import storage  # noqa: E402

storage.reset()

# --- KV ---
kv = storage.kv()
print(f"KV backend: {type(kv).__name__}")
kv.set("vendor_cache", "k1", "hello", 60)
assert kv.get("vendor_cache", "k1") == "hello"
assert kv.get("vendor_cache", "k_missing") is None
kv.set("rate_limit", "foo", 5, 60)
assert kv.get("rate_limit", "foo") == 5
print("  PASS get/set/miss")
print(f"  stats: {kv.stats()}")
deleted = kv.clear("vendor_cache")
assert kv.get("vendor_cache", "k1") is None
assert kv.get("rate_limit", "foo") == 5
print(f"  PASS namespace clear (deleted {deleted})")

# --- Docs ---
docs = storage.docs()
print(f"Doc backend: {type(docs).__name__}")
id1 = docs.insert("analysis_tasks", {"task_id": "abc", "ticker": "600519", "status": "pending", "created_at": "2026-05-12T10:00:00Z"})
id2 = docs.insert("analysis_tasks", {"task_id": "def", "ticker": "000001", "status": "succeeded", "created_at": "2026-05-12T11:00:00Z"})
id3 = docs.insert("analysis_tasks", {"task_id": "ghi", "ticker": "600519", "status": "succeeded", "created_at": "2026-05-12T12:00:00Z"})
print(f"  inserted ids: {id1[:6]}, {id2[:6]}, {id3[:6]}")

recent = docs.find("analysis_tasks", {"ticker": "600519"}, sort=[("created_at", -1)], limit=10)
assert len(recent) == 2 and recent[0]["task_id"] == "ghi", f"got {recent}"
print(f"  PASS find by ticker + sort newest first")

succeeded = docs.find("analysis_tasks", {"status": {"$in": ["succeeded"]}})
assert len(succeeded) == 2
print(f"  PASS $in operator ({len(succeeded)} matches)")

ok = docs.update("analysis_tasks", id1, {"status": "running"})
assert ok and docs.get("analysis_tasks", id1)["status"] == "running"
print(f"  PASS update")

assert docs.count("analysis_tasks") == 3
assert docs.count("analysis_tasks", {"ticker": "600519"}) == 2
print(f"  PASS count")

docs.delete("analysis_tasks", id2)
assert docs.count("analysis_tasks") == 2
print(f"  PASS delete")

print(f"describe: {storage.describe()}")
print()
print("ALL PASS")
