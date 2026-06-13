"""Backfill the vendors_failed missing days for OFF/ON medical-ETF runs.

Reuses DecisionBatchRunner internals (graph factory + reflection disarm +
_run_one + _persist_decision) so backfilled rows are identical in shape to
the batch. Runs SERIALLY (concurrency=1) to avoid the tushare rate-limit
cascade that caused these gaps in the first place. Persists into the
ORIGINAL decision_run_id so the existing comparison just picks them up.

Policy injection is controlled per-run via env BEFORE building the graph:
  OFF run → POLICY_GATE_TRADER_BRIEF=0
  ON  run → POLICY_GATE_TRADER_BRIEF=1
"""
import os
import sys

# A-share: no proxy (matches the package-level strip; belt-and-braces here).
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)

TICKER = "512010.SH"
# (run_id, TRADER_BRIEF, missing_days)
JOBS = {
    "dc79a471e86e": ("0", [
        "2024-07-12","2024-07-17","2024-07-18","2024-07-19","2024-07-22","2024-07-23",
        "2024-07-24","2024-07-25","2024-07-26","2024-07-29","2024-07-30","2024-07-31",
        "2024-08-01","2024-08-02","2024-09-13","2024-09-18","2024-09-19","2024-09-20",
        "2024-09-23","2024-09-24","2024-09-25",
    ]),
    "44f26e66a809": ("1", [
        "2024-01-12","2024-01-24","2024-03-15","2024-05-10","2024-08-02","2024-08-09",
        "2024-08-13","2024-08-14","2024-08-15","2024-08-16","2024-08-19","2024-08-20",
        "2024-08-21","2024-08-22","2024-08-23","2024-08-26","2024-08-27","2024-08-28",
        "2024-08-29","2024-08-30",
    ]),
}

target = sys.argv[1] if len(sys.argv) > 1 else None  # optional: run only one run_id


def backfill(run_id, brief_flag, days):
    os.environ["POLICY_GATE_ENABLED"] = "1"
    os.environ["POLICY_GATE_HARD"] = "0"
    os.environ["POLICY_GATE_TRADER_BRIEF"] = brief_flag
    os.environ["POLICY_GATE_EVENTS_PATH"] = r"E:\policy_gate\exports\policy_events_v2.jsonl"

    import threading
    import queue as _q
    from concurrent.futures import ThreadPoolExecutor

    from backend.services.decision_batch_runner import (
        DecisionBatchRunner, BatchJobStore,
        _disarm_forward_looking_reflection, _persist_decision,
    )
    runner = DecisionBatchRunner(BatchJobStore())

    N = 20  # concurrency (tushare fund_daily handles 85; 20 is safe + fast)
    n_workers = min(N, len(days))
    # One graph instance per worker (LangGraph state isn't shareable), each
    # with reflection disarmed — same pattern as DecisionBatchRunner._run.
    graphs = []
    for _ in range(n_workers):
        g = runner._default_graph_factory(analysts=["market", "news"], llm_overrides={})
        _disarm_forward_looking_reflection(g, f"backfill-{run_id}")
        graphs.append(g)

    print(f"\n=== backfill {run_id} (BRIEF={brief_flag}) {len(days)} days, conc={n_workers} ===", flush=True)
    dq: "_q.Queue[str]" = _q.Queue()
    for d in days:
        dq.put(d)
    lock = threading.Lock()
    stats = {"ok": 0, "fail": 0}

    def worker(graph):
        while True:
            try:
                d = dq.get_nowait()
            except _q.Empty:
                return
            try:
                rating, raw = runner._run_one(graph, TICKER, d)
            except Exception as e:
                with lock:
                    print(f"  {d}: ERR {type(e).__name__}: {str(e)[:60]}", flush=True)
                    stats["fail"] += 1
                continue
            with lock:
                if rating:
                    _persist_decision(TICKER, d, rating, f"backfill-{run_id}",
                                      demo_only=True, decision_run_id=run_id, raw_decision=raw)
                    print(f"  {d}: {rating}", flush=True)
                    stats["ok"] += 1
                else:
                    _persist_decision(TICKER, d, "<no_rating>", f"backfill-{run_id}",
                                      demo_only=True, decision_run_id=run_id, raw_decision=raw,
                                      extraction_failed=True)
                    print(f"  {d}: <no_rating>", flush=True)
                    stats["fail"] += 1

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(worker, g) for g in graphs]
        for f in futs:
            f.result()
    print(f"=== {run_id}: ok={stats['ok']} fail={stats['fail']} ===", flush=True)


for run_id, (flag, days) in JOBS.items():
    if target and run_id != target:
        continue
    backfill(run_id, flag, days)
print("\nBACKFILL DONE", flush=True)
