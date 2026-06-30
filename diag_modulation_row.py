"""Peek one mod_realestate_policy_v1 row to learn the persisted field names."""
import tradingagents  # noqa: F401
from tradingagents import storage

rows = storage.docs().find("daily_decisions", {"decision_run_id": "mod_realestate_policy_v1"},
                           sort=[("trade_date", 1)], limit=3)
for r in rows:
    print("---", r.get("trade_date"))
    for k in sorted(r):
        print(f"  {k} = {r[k]!r}")
    print()
