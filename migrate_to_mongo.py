"""One-shot migration: file backend docs → MongoDB.

Reads <root>/docs/<collection>/*.json directly (bypassing FileDocStore's
slow index build) and bulk-inserts into the mongo `policy_agent` db.
Idempotent per collection: drops the target collection first, then inserts.
"""
import json
import os
import sys
import time
from pathlib import Path

from pymongo import MongoClient

DOCS_ROOT = Path.home() / ".policy_agent" / "docs"
MONGO_URL = "mongodb://admin:tradingagents123@localhost:27017/?authSource=admin"
DB_NAME = "policy_agent"

client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]

collections = sorted([d.name for d in DOCS_ROOT.iterdir() if d.is_dir()])
print(f"collections to migrate: {collections}")

grand_total = 0
for coll in collections:
    cdir = DOCS_ROOT / coll
    files = list(cdir.glob("*.json"))
    t = time.time()
    db[coll].drop()  # idempotent: clean slate

    batch = []
    inserted = 0
    bad = 0
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            bad += 1
            continue
        if "_id" not in doc:
            doc["_id"] = fp.stem
        batch.append(doc)
        if len(batch) >= 2000:
            db[coll].insert_many(batch, ordered=False)
            inserted += len(batch)
            batch = []
    if batch:
        db[coll].insert_many(batch, ordered=False)
        inserted += len(batch)

    grand_total += inserted
    print(f"  {coll:<20} {inserted:>6} docs  ({time.time()-t:.1f}s)" + (f"  [{bad} bad]" if bad else ""))

print(f"\nTOTAL migrated: {grand_total} docs into mongo '{DB_NAME}'")
# verify news_articles count + a PIT query speed
t = time.time()
n = db["news_articles"].count_documents({})
print(f"news_articles count: {n} ({(time.time()-t)*1000:.0f}ms)")
t = time.time()
q = db["news_articles"].count_documents({
    "endpoint": {"$in": ["major_news", "cctv_news"]},
    "datetime": {"$gte": "2024-09-13 00:00:00", "$lte": "2024-09-20 23:59:59"},
})
print(f"PIT-style query (major+cctv, 1 week): {q} docs ({(time.time()-t)*1000:.0f}ms)")
