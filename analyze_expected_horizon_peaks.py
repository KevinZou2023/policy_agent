"""Estimate holding days for policy expected_horizon buckets from DB runs.

This is the optional "scheme 2" diagnostic: use existing enriched
daily_decisions rows, group policy episodes by policy_expected_horizon, and
measure signed forward returns from T+1..T+10. If a bucket has too few episodes,
do not calibrate it.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.baseline.strategy_lib import load_closes


DEFAULT_RUNS = [
    "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
    "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
    "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
    "mod2024_realestate_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701",
    "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701",
]


def is_fire(row: dict) -> bool:
    return abs(float(row.get("policy_adj") or 0.0)) > 1e-9


def episode_rows(rows: list[dict]) -> list[dict]:
    """First row in each consecutive same-direction nonzero policy streak."""
    out = []
    prev_fire = False
    prev_direction = "neutral"
    for row in rows:
        fire = is_fire(row)
        direction = str(row.get("policy_direction") or "neutral").lower()
        if fire and (not prev_fire or direction != prev_direction):
            out.append(row)
        prev_fire = fire
        prev_direction = direction if fire else "neutral"
    return out


def signed_forward_curve(ticker: str, rows: list[dict], max_h: int) -> list[dict]:
    dates = [str(row["trade_date"]) for row in rows]
    start, end = min(dates), max(dates)
    closes = load_closes(ticker, end, 540 if start[:4] == end[:4] else 900)
    price_dates = [d for d, _ in closes if start <= d <= end]
    px = {d: float(c) for d, c in closes}
    idx = {d: i for i, d in enumerate(price_dates)}
    out = []
    for row in episode_rows(rows):
        date = str(row["trade_date"])
        if date not in idx or not px.get(date):
            continue
        direction = str(row.get("policy_direction") or "neutral").lower()
        sign = {"long": 1.0, "short": -1.0}.get(direction, 0.0)
        if sign == 0.0:
            continue
        i = idx[date]
        curve = {}
        for h in range(1, max_h + 1):
            if i + h >= len(price_dates):
                continue
            d1 = price_dates[i + h]
            curve[h] = sign * (px[d1] / px[date] - 1.0)
        if curve:
            out.append({
                "run_id": row.get("decision_run_id"),
                "ticker": ticker,
                "date": date,
                "direction": direction,
                "expected_horizon": str(row.get("policy_expected_horizon") or "NA"),
                "curve": curve,
            })
    return out


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value * 100:+.2f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--max-h", type=int, default=10)
    parser.add_argument("--min-n", type=int, default=20)
    args = parser.parse_args()

    episodes = []
    for run_id in args.run_ids or DEFAULT_RUNS:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": run_id}, sort=[("trade_date", 1)])
        if not rows:
            print(f"[skip] no rows: {run_id}")
            continue
        ticker = str(rows[0].get("ticker"))
        episodes.extend(signed_forward_curve(ticker, rows, args.max_h))

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        by_bucket[ep["expected_horizon"]].append(ep)

    print(f"episodes={len(episodes)} buckets={dict(Counter(ep['expected_horizon'] for ep in episodes))}")
    print(f"{'bucket':<8} {'n':>4} {'status':<10} " + " ".join(f"T+{h:02d}" for h in range(1, args.max_h + 1)) + "  peak")
    derived = {}
    for bucket in ("short", "mid", "long", "NA"):
        rows = by_bucket.get(bucket, [])
        avgs = []
        for h in range(1, args.max_h + 1):
            avgs.append(mean([ep["curve"][h] for ep in rows if h in ep["curve"]]))
        valid = len(rows) >= args.min_n
        peak_h = None
        if valid:
            candidates = [(h, avgs[h - 1]) for h in range(1, args.max_h + 1) if avgs[h - 1] is not None]
            if candidates:
                peak_h, _ = max(candidates, key=lambda item: item[1])
                derived[bucket] = peak_h
        status = "calibrate" if valid else "too_few"
        print(
            f"{bucket:<8} {len(rows):>4} {status:<10} "
            + " ".join(f"{fmt(v):>7}" for v in avgs)
            + f"  {peak_h if peak_h is not None else 'NA'}"
        )

    print("\nDerived map (only buckets with enough episodes):")
    if derived:
        print(",".join(f"{k}={v}" for k, v in derived.items() if k in {"short", "mid", "long"}))
    else:
        print("none")
    missing = [k for k in ("short", "mid", "long") if k not in derived]
    if missing:
        print(f"Fallback needed for: {','.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
