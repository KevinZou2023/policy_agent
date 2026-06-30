"""Run 2023 daily MR+policy-leak5 batches for high-policy-density sectors."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.baseline.runner import build_dates


EVENTS = ROOT / "codex_tmp" / "sensitive8_api_filter" / "policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"
START = "2023-01-01"
END = "2023-12-31"
FREQ = "daily"
CONCURRENCY = "20"
RUN_TAG = "highpolicy_filtered_all_leak5_daily_c20_20260627"

SECTORS = [
    ("农林牧渔", "516810.SH", "agri"),
    ("环保", "512580.SH", "environment"),
    ("机械设备", "159886.SZ", "machinery"),
]


def run_id(slug: str) -> str:
    return f"mod2023_{slug}_mr_policy_{RUN_TAG}"


def completed_count(rid: str) -> int:
    return len(list(storage.docs().find("daily_decisions", {"decision_run_id": rid})))


def main() -> int:
    expected = len(build_dates(START, END, frequency=FREQ))
    if not EVENTS.exists():
        print(f"missing events file: {EVENTS}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env[key] = ""
    env["NO_PROXY"] = "*"
    env["PYTHONIOENCODING"] = "utf-8"

    print(f"events: {EVENTS}")
    print(f"expected daily decisions per sector: {expected}")
    for label, ticker, slug in SECTORS:
        rid = run_id(slug)
        n = completed_count(rid)
        if n >= expected:
            print(f"[skip] {label} {ticker} {rid}: {n}/{expected}")
            continue
        print(f"[run]  {label} {ticker} {rid}: existing {n}/{expected}")
        cmd = [
            sys.executable,
            str(ROOT / "run_modulation.py"),
            "batch",
            ticker,
            START,
            END,
            "--freq",
            FREQ,
            "--concurrency",
            CONCURRENCY,
            "--events",
            str(EVENTS),
            "--run-id",
            rid,
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if proc.returncode != 0:
            print(f"[error] {label} failed with exit={proc.returncode}", file=sys.stderr)
            return proc.returncode
        n2 = completed_count(rid)
        print(f"[done] {label} {ticker} {rid}: {n2}/{expected}")
        if n2 < expected:
            print(f"[error] incomplete run for {label}: {n2}/{expected}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
