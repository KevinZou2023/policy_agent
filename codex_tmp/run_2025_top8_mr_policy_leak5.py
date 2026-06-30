"""Run 2025 daily MR+policy-leak5 batches for top usable-policy industries."""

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


EVENTS = ROOT / "codex_tmp" / "policy_2025_all_api_judge" / "policy_events_2025_all_api_judged_usable_leak5.jsonl"
START = "2025-01-01"
END = "2025-12-31"
FREQ = "daily"
CONCURRENCY = "20"
RUN_TAG = "top8_alljudge_usable_leak5_daily_c20_20260629"

SECTORS = [
    ("电力设备", "515030.SH", "power_equipment"),
    ("医药生物", "512010.SH", "medical"),
    ("社会服务", "159766.SZ", "social_service"),
    ("计算机", "512720.SH", "computer"),
    ("汽车", "516110.SH", "auto"),
    ("交通运输", "159666.SZ", "transport"),
    ("非银金融", "512880.SH", "nonbank_finance"),
    ("电子", "512480.SH", "electronics"),
]


def run_id(slug: str) -> str:
    return f"mod2025_{slug}_mr_policy_{RUN_TAG}"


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
