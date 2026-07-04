"""Run leak2 latest5 policy-modulation panel with DeepSeek flash.

Leak2 means each policy event's pub_date is shifted two calendar days earlier.
The run_ids are additive and do not overwrite strict PIT/leak0 or leak5 runs.
"""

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

CONCURRENCY = "50"
FREQ = "daily"

EV_ONLY_2023 = ROOT / "codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_only_leak2_20260704.jsonl"
EV_ALL_2023 = ROOT / "codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_all_leak2_20260704.jsonl"
EV_ONLY_MAIN = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_only_leak2_20260704.jsonl"
EV_ALL_MAIN = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_all_leak2_20260704.jsonl"
EV_TOP8 = ROOT / "codex_tmp/policy_2025_all_api_judge/policy_events_2025_all_api_judged_usable_leak2_20260704.jsonl"

PANEL = [
    ("2023 auto", "516110.SH", "2023-01-03", "2023-12-29", EV_ONLY_2023, "auto2023_mr_policy_sensitive8_api_only_leak2_daily_c50_recrawl2023_20260704"),
    ("2023 computer", "512720.SH", "2023-01-03", "2023-12-29", EV_ONLY_2023, "mod2023_computer_mr_policy_sensitive8_api_only_leak2_daily_c50_recrawl2023_20260704"),
    ("2023 medical", "512010.SH", "2023-01-03", "2023-12-29", EV_ONLY_2023, "mod2023_medical_mr_policy_sensitive8_api_only_leak2_daily_c50_recrawl2023_20260704"),
    ("2023 securities", "512880.SH", "2023-01-03", "2023-12-29", EV_ONLY_2023, "mod2023_securities_mr_policy_sensitive8_api_only_leak2_daily_c50_recrawl2023_20260704"),
    ("2023 transport", "159666.SZ", "2023-02-13", "2023-12-29", EV_ALL_2023, "mod2023_transport_mr_policy_highpolicy_filtered_all_leak2_daily_c50_mapfix_recrawl2023_20260704"),
    ("2024 auto", "516110.SH", "2024-01-02", "2024-12-31", EV_ONLY_MAIN, "mod2024_auto_mr_policy_sensitive8_api_only_leak2_daily_c50_20260704"),
    ("2024 computer", "512720.SH", "2024-01-02", "2024-12-31", EV_ONLY_MAIN, "mod2024_computer_mr_policy_sensitive8_api_only_leak2_daily_c50_20260704"),
    ("2024 medical", "512010.SH", "2024-01-02", "2024-12-31", EV_ONLY_MAIN, "mod2024_medical_mr_policy_sensitive8_api_only_leak2_daily_c50_20260704"),
    ("2024 securities", "512880.SH", "2024-01-02", "2024-12-31", EV_ONLY_MAIN, "mod2024_securities_mr_policy_sensitive8_api_only_leak2_daily_c50_20260704"),
    ("2024 transport", "159666.SZ", "2024-01-02", "2024-12-31", EV_ALL_MAIN, "mod2024_transport_mr_policy_highpolicy_filtered_all_leak2_daily_c50_20260704"),
    ("2025 auto", "516110.SH", "2025-01-02", "2025-12-31", EV_TOP8, "mod2025_auto_mr_policy_top8_alljudge_usable_leak2_daily_c50_20260704"),
    ("2025 computer", "512720.SH", "2025-01-02", "2025-12-31", EV_TOP8, "mod2025_computer_mr_policy_top8_alljudge_usable_leak2_daily_c50_20260704"),
    ("2025 medical", "512010.SH", "2025-01-02", "2025-12-31", EV_TOP8, "mod2025_medical_mr_policy_top8_alljudge_usable_leak2_daily_c50_20260704"),
    ("2025 securities", "512880.SH", "2025-01-02", "2025-12-31", EV_TOP8, "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak2_daily_c50_20260704"),
    ("2025 transport", "159666.SZ", "2025-01-02", "2025-12-31", EV_TOP8, "mod2025_transport_mr_policy_top8_alljudge_usable_leak2_daily_c50_20260704"),
]


def completed_count(run_id: str) -> int:
    return len(storage.docs().find("daily_decisions", {"decision_run_id": run_id}))


def main() -> int:
    for _, _, _, _, events, _ in PANEL:
        if not events.exists():
            print(f"missing events file: {events}", file=sys.stderr)
            return 1

    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env[key] = ""
    env["NO_PROXY"] = "*"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TRADINGAGENTS_LLM_PROVIDER"] = "deepseek"
    env["TRADINGAGENTS_QUICK_THINK_LLM"] = "deepseek-v4-flash"
    env["TRADINGAGENTS_DEEP_THINK_LLM"] = "deepseek-v4-flash"
    env["TRADINGAGENTS_LLM_BACKEND_URL"] = "https://api.deepseek.com"
    env["POLICY_BRIEF_RANK"] = "recency"

    print("leak2 latest5 panel")
    print(f"concurrency={CONCURRENCY} model=deepseek-v4-flash brief_rank=recency")
    for label, ticker, start, end, events, run_id in PANEL:
        expected = len(build_dates(start, end, frequency=FREQ))
        existing = completed_count(run_id)
        if existing >= expected:
            print(f"[skip] {label:<15} {run_id}: {existing}/{expected}", flush=True)
            continue
        print(f"[run]  {label:<15} {ticker} {start}..{end} existing={existing}/{expected}", flush=True)
        print(f"       events={events}", flush=True)
        print(f"       run_id={run_id}", flush=True)
        cmd = [
            sys.executable,
            str(ROOT / "run_modulation.py"),
            "batch",
            ticker,
            start,
            end,
            "--freq",
            FREQ,
            "--concurrency",
            CONCURRENCY,
            "--events",
            str(events),
            "--run-id",
            run_id,
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if proc.returncode != 0:
            print(f"[error] {label} failed with exit={proc.returncode}", file=sys.stderr)
            return proc.returncode
        done = completed_count(run_id)
        print(f"[done] {label:<15} {run_id}: {done}/{expected}", flush=True)
        if done < expected:
            print(f"[error] incomplete run for {label}: {done}/{expected}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
