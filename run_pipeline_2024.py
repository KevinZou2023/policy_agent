"""End-to-end pipeline orchestrator for 2024 full-year news+market run.

Stages:
  B. Dec 2023 batch run M+N (strict=false)
  C. Dec 2023 with-benchmarks (4-way) → log AI vs B&H vs Random
  D. 2024-01-01..2024-12-31 ETF sync (510300.SH)
  E. 2024 news sync — major_news (新浪财经) + cctv only (NO sina)
  F. 2024 news enrich (deepseek-flash)
  G. 2024 batch run M+N (strict=false, conc=60)
  H. 2024 with-benchmarks → log final result

Progress / results are logged to ./pipeline_2024_log.txt.
Idempotency: every stage uses storage-keyed _id, re-running picks up where left off.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

LOG = "E:/policy_agent/pipeline_2024_log.txt"
BASE = "http://127.0.0.1:8000"
TICKER = "510300.SH"


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def post(endpoint: str, body: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        f"{BASE}{endpoint}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def get(endpoint: str, timeout: int = 30) -> dict:
    return json.loads(urllib.request.urlopen(f"{BASE}{endpoint}", timeout=timeout).read())


def wait_batch(job_id: str, label: str) -> dict:
    """Poll batch-run status until terminal."""
    prev = -1
    while True:
        try:
            r = get(f"/api/research/batch-run/{job_id}")
        except Exception as e:
            log(f"  {label} poll-fail: {e}")
            time.sleep(10)
            continue
        if r["completed"] != prev:
            log(f"  {label} [{r['status']}] {r['completed']}/{r['total']} ratings={len(r['ratings'])} errs={len(r['errors'])}")
            prev = r["completed"]
        if r["status"] in ("completed", "failed", "cancelled"):
            return r
        time.sleep(15)


def run_shell(cmd: str, label: str) -> None:
    log(f"  $ {cmd}")
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd="E:/policy_agent")
    tail_out = (proc.stdout or "")[-1500:]
    tail_err = (proc.stderr or "")[-1500:]
    if tail_out:
        log(f"  {label} stdout tail:\n{tail_out}")
    if proc.returncode != 0:
        log(f"  {label} STDERR:\n{tail_err}")
        raise SystemExit(f"{label} failed (exit {proc.returncode})")


def fmt_stats(detail: dict, label: str) -> str:
    s = detail["summary"]
    m = s["metrics"]
    return (
        f"  {label:<8} run_id={s['run_id'][:8]} "
        f"ret={m['total_return']*100:+.2f}% "
        f"sharpe={m['sharpe']:+.3f} "
        f"maxDD={m['max_drawdown']*100:.2f}% "
        f"trades={m['trade_count']} "
        f"turnov={m['turnover']:.2f} "
        f"fees={m['total_fees']:.0f}"
    )


def report_benchmarks(data: dict, header: str) -> None:
    log(header)
    log(fmt_stats(data["ai"], "AI"))
    log(fmt_stats(data["buy_and_hold"], "B&H"))
    log(fmt_stats(data["cash"], "Cash"))
    log(fmt_stats(data["random_same_turnover"], "Random"))
    ai_r = data["ai"]["summary"]["metrics"]["total_return"]
    bah_r = data["buy_and_hold"]["summary"]["metrics"]["total_return"]
    rnd_r = data["random_same_turnover"]["summary"]["metrics"]["total_return"]
    log(f"  AI vs B&H     : {(ai_r - bah_r)*100:+.2f}pp")
    log(f"  AI vs Random  : {(ai_r - rnd_r)*100:+.2f}pp")


def main() -> int:
    log("=" * 70)
    log("PIPELINE 2024 START")
    log("=" * 70)

    # =========================================================
    # STAGE B: Dec 2023 batch run M+N (uses already-enriched news)
    # =========================================================
    log("STAGE B: Dec 2023 batch run M+N (strict=false, conc=60)")
    r = post("/api/research/batch-run", {
        "ticker": TICKER,
        "start_date": "2023-12-01",
        "end_date": "2023-12-30",
        "frequency": "daily",
        "analysts": ["market", "news"],
        "strict": False,
        "concurrency": 60,
    })
    dec_job = r["job_id"]
    log(f"  submitted job_id={dec_job}")
    final = wait_batch(dec_job, "Stage B")
    log(f"  Stage B done: {len(final['ratings'])} ratings, {len(final['errors'])} errors")

    # =========================================================
    # STAGE C: Dec 2023 with-benchmarks
    # =========================================================
    log("STAGE C: Dec 2023 with-benchmarks")
    bench = post("/api/backtest/with-benchmarks", {
        "decision_run_id": dec_job,
        "starting_cash": 1_000_000,
        "costs": "etf",
        "slippage_bps": 10,
        "liquidate_at_end": True,
        "forbid_limit_up_down": True,
    }, timeout=180)
    report_benchmarks(bench, "=== Dec 2023 M+N (sina+major+cctv enriched) ===")

    # =========================================================
    # STAGE D: 2024 ETF sync
    # =========================================================
    log("STAGE D: 2024 ETF sync 510300.SH")
    run_shell(
        f"python -m tradingagents.etf sync {TICKER} --basic --daily --nav --start 2024-01-01 --end 2024-12-31",
        "Stage D",
    )

    # =========================================================
    # STAGE E: 2024 news sync (major+cctv ONLY, no sina)
    # =========================================================
    log("STAGE E: 2024 news sync — major_news (新浪财经) + cctv only")
    run_shell(
        "python -m tradingagents.news sync --start 2024-01-01 --end 2024-12-31 --major-news 新浪财经 --cctv",
        "Stage E",
    )

    # =========================================================
    # STAGE F: 2024 enrich
    # =========================================================
    log("STAGE F: 2024 news enrich")
    run_shell(
        "python -m tradingagents.news enrich --start 2024-01-01 --end 2024-12-31 --batch-size 20 --concurrency 20 --model deepseek-chat",
        "Stage F",
    )

    # =========================================================
    # STAGE G: 2024 batch run M+N
    # =========================================================
    log("STAGE G: 2024 full-year batch run M+N (strict=false, conc=60)")
    r = post("/api/research/batch-run", {
        "ticker": TICKER,
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "frequency": "daily",
        "analysts": ["market", "news"],
        "strict": False,
        "concurrency": 60,
    })
    yr_job = r["job_id"]
    log(f"  submitted job_id={yr_job}")
    final = wait_batch(yr_job, "Stage G")
    log(f"  Stage G done: {len(final['ratings'])} ratings, {len(final['errors'])} errors")

    # =========================================================
    # STAGE H: 2024 with-benchmarks
    # =========================================================
    log("STAGE H: 2024 with-benchmarks")
    bench = post("/api/backtest/with-benchmarks", {
        "decision_run_id": yr_job,
        "starting_cash": 1_000_000,
        "costs": "etf",
        "slippage_bps": 10,
        "liquidate_at_end": True,
        "forbid_limit_up_down": True,
    }, timeout=300)
    report_benchmarks(bench, "=== 2024 full year M+N (major+cctv enriched, NO sina) ===")

    log("=" * 70)
    log("PIPELINE 2024 COMPLETE")
    log("=" * 70)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"FATAL: {type(exc).__name__}: {exc}")
        import traceback
        log(traceback.format_exc())
        sys.exit(1)
