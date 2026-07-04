"""Enrich existing policy_modulation runs with Step-2 verdict fields.

The script reruns the policy judge only on old trigger dates
(``abs(policy_adj) > 0``), then writes a full new decision_run_id:

* non-trigger rows are copied from the old run;
* trigger rows keep the old core sizing fields by default
  (tradable/direction/conviction/policy_adj/target_position), and only receive
  the new ``policy_expected_horizon`` / ``policy_already_priced`` fields plus a
  fresh rationale. This isolates the Step-2 mechanism from prompt drift in the
  old graded sizing.

It does not switch bases and does not call market/news agents.
"""

from __future__ import annotations

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.baseline import BaselineConfig, ModulationAgent


_thread_local = threading.local()


def load_old_rows(run_id: str) -> list[dict]:
    rows = storage.docs().find(
        "daily_decisions",
        {"decision_run_id": run_id},
        sort=[("trade_date", 1)],
    )
    if not rows:
        raise ValueError(f"no rows found for {run_id}")
    tickers = {row.get("ticker") for row in rows}
    if len(tickers) != 1:
        raise ValueError(f"run {run_id} has multiple tickers: {sorted(tickers)}")
    return rows


def is_trigger(row: dict) -> bool:
    return abs(float(row.get("policy_adj") or 0.0)) > 1e-9


def make_config(args) -> BaselineConfig:
    cfg = BaselineConfig()
    if args.events:
        cfg.policy_events_path = args.events
    return cfg


def rerun_one(cfg: BaselineConfig, ticker: str, date: str):
    agent = getattr(_thread_local, "agent", None)
    if agent is None:
        agent = ModulationAgent(cfg)
        _thread_local.agent = agent
    return agent.run(ticker, date)


def copy_row(old: dict, *, new_run_id: str, source_run_id: str) -> dict:
    row = dict(old)
    row["_id"] = f"{new_run_id}|{old['ticker']}|{old['trade_date']}"
    row["decision_run_id"] = new_run_id
    row["task_id"] = new_run_id
    row["source"] = "policy_modulation"
    row["source_decision_run_id"] = source_run_id
    return row


def upsert(row: dict) -> None:
    docs = storage.docs()
    if docs.get("daily_decisions", row["_id"]) is None:
        docs.insert("daily_decisions", row)
    else:
        docs.update("daily_decisions", row["_id"], row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_run_id")
    parser.add_argument("new_run_id")
    parser.add_argument("--events", help="override policy events jsonl path")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-core-drift",
        action="store_true",
        help="use the full rerun row on trigger dates instead of preserving old sizing fields",
    )
    args = parser.parse_args()

    old_rows = load_old_rows(args.old_run_id)
    ticker = str(old_rows[0]["ticker"])
    triggers = [row for row in old_rows if is_trigger(row)]
    print(f"old_run={args.old_run_id} rows={len(old_rows)} trigger_rows={len(triggers)} ticker={ticker}")
    print(f"new_run={args.new_run_id} events={args.events or '(config default)'} dry_run={args.dry_run}")
    if args.dry_run:
        for row in triggers[:20]:
            print(f"trigger {row['trade_date']} adj={float(row.get('policy_adj') or 0):+.4f}")
        if len(triggers) > 20:
            print(f"... {len(triggers) - 20} more")
        return 0

    cfg = make_config(args)
    by_date = {}
    workers = max(1, int(args.concurrency))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(rerun_one, cfg, ticker, str(row["trade_date"])): row
            for row in triggers
        }
        for fut in as_completed(futures):
            old = futures[fut]
            date = str(old["trade_date"])
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {date} rerun failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            by_date[date] = result
            v = result.verdict
            print(f"{date} H={v.expected_horizon} priced={v.already_priced} dir={v.direction} tradable={v.tradable:.2f}")

    for old in old_rows:
        date = str(old["trade_date"])
        row = copy_row(old, new_run_id=args.new_run_id, source_run_id=args.old_run_id)
        result = by_date.get(date)
        if result is not None:
            if args.allow_core_drift:
                row = result.to_decision_doc(
                    decision_run_id=args.new_run_id,
                    demo_only=bool(old.get("demo_only", True)),
                    source="policy_modulation",
                )
                row["source_decision_run_id"] = args.old_run_id
            else:
                row["policy_expected_horizon"] = result.verdict.expected_horizon
                row["policy_already_priced"] = result.verdict.already_priced
                row["policy_rationale"] = result.verdict.rationale
        elif is_trigger(old):
            row.setdefault("policy_expected_horizon", "mid")
            row.setdefault("policy_already_priced", False)
            row["policy_step2_fallback"] = True
        upsert(row)

    written = storage.docs().count("daily_decisions", {"decision_run_id": args.new_run_id})
    print(f"wrote rows={written} enriched_trigger_rows={len(by_date)} fallback_trigger_rows={len(triggers) - len(by_date)}")
    return 0 if written == len(old_rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
