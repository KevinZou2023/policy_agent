"""Event-study placebo test with random same-sector trading-day anchors.

The existing event-study scripts measure abnormal CAR around policy dates:

    CAR = sector ETF cumulative return - 510300.SH cumulative return

This script adds a placebo distribution: for each real event bucket, sample the
same number of non-event trading days from the same sector, repeat many times,
and compare the real signed CAR against that random-anchor distribution.

For positive policy events, signed CAR = CAR. For negative events, signed
CAR = -CAR, so a larger value always means "policy moved in the expected
direction."
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import tradingagents  # noqa: F401
from tradingagents.baseline.strategy_lib import load_closes
from tradingagents.integrations.policy_gate_advisor import _lookup_industry


DEFAULT_EVENTS = Path(r"E:\policy_gate\exports_full\policy_events_v3.jsonl")
BENCH = "510300.SH"
PRE = 5
POST = 10
SEED = 20260701
N_ITER = 1000
KEY_H = 10

SECTORS = [
    ("煤炭", "515220.SH"),
    ("钢铁", "515210.SH"),
    ("有色", "512400.SH"),
    ("房地产", "512200.SH"),
    ("传媒", "512980.SH"),
    ("医药", "512010.SH"),
    ("半导体", "512480.SH"),
    ("白酒", "512690.SH"),
    ("计算机", "512720.SH"),
    ("新能源车", "515030.SH"),
    ("汽车", "516110.SH"),
    ("证券", "512880.SH"),
    ("农业", "516810.SH"),
    ("环保", "512580.SH"),
    ("机械", "159886.SZ"),
    ("交通运输", "159666.SZ"),
    ("社会服务", "159766.SZ"),
]

BUCKETS = [
    ("strong>=0.8", 0.8, 1.01),
    ("mid0.6-0.8", 0.6, 0.8),
]


@dataclass(frozen=True)
class EventAnchor:
    label: str
    ticker: str
    industry: str
    direction: str
    bucket: str
    event_date: str
    anchor_date: str
    anchor_idx: int
    signed_car: float
    raw_car: float


def load_events(
    path: Path,
    *,
    year: int | None,
    direction_filter: str,
    tradability_types: set[str] | None,
) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            date = str(event.get("pub_date") or "")[:10]
            if not date:
                continue
            if year is not None and not date.startswith(str(year)):
                continue
            industry = str(event.get("industry") or "")
            direction = str(event.get("direction") or "")
            strength = float(event.get("strength") or 0.0)
            tradability_type = str(event.get("tradability_type") or "")
            if direction_filter != "all" and direction != direction_filter:
                continue
            if tradability_types is not None and tradability_type not in tradability_types:
                continue
            if industry and direction in {"positive", "negative"}:
                out[industry].append({
                    "date": date,
                    "direction": direction,
                    "strength": strength,
                    "tradability_type": tradability_type,
                })
    return out


def bucket_for(strength: float, *, merge_buckets: bool) -> str | None:
    if merge_buckets:
        return "all_strength"
    return next((name for name, lo, hi in BUCKETS if lo <= strength < hi), None)


def car_at(dates: list[str], px: dict[str, float], bpx: dict[str, float], anchor_idx: int, h: int) -> float | None:
    if anchor_idx - PRE < 0 or anchor_idx + POST >= len(dates):
        return None
    d0 = dates[anchor_idx]
    d1 = dates[anchor_idx + h]
    if d0 not in bpx or d1 not in bpx or not px.get(d0) or not px.get(d1) or not bpx.get(d0) or not bpx.get(d1):
        return None
    etf_r = px[d1] / px[d0] - 1.0
    bench_r = bpx[d1] / bpx[d0] - 1.0
    return etf_r - bench_r


def build_anchors(events_by_industry: dict[str, list[dict]], *, year: int | None, key_h: int, merge_buckets: bool):
    end = f"{year}-12-31" if year else "2025-12-31"
    lookback = 460 if year else 1200
    bench = load_closes(BENCH, end, lookback)
    bpx = {d: c for d, c in bench}
    anchors: list[EventAnchor] = []
    price_data = {}
    excluded_by_ticker: dict[str, set[int]] = defaultdict(set)

    for label, ticker in SECTORS:
        industry = _lookup_industry(ticker)
        if not industry or industry not in events_by_industry:
            continue
        closes = load_closes(ticker, end, lookback)
        dates = [d for d, _ in closes]
        px = {d: c for d, c in closes}
        price_data[ticker] = (dates, px)
        for event in events_by_industry[industry]:
            bucket = bucket_for(float(event["strength"]), merge_buckets=merge_buckets)
            if bucket is None:
                continue
            anchor_idx = next((i for i, date in enumerate(dates) if date >= event["date"]), None)
            if anchor_idx is None:
                continue
            raw = car_at(dates, px, bpx, anchor_idx, key_h)
            if raw is None:
                continue
            excluded_by_ticker[ticker].add(anchor_idx)
            sign = 1.0 if event["direction"] == "positive" else -1.0
            anchors.append(EventAnchor(
                label=label,
                ticker=ticker,
                industry=industry,
                direction=event["direction"],
                bucket=bucket,
                event_date=event["date"],
                anchor_date=dates[anchor_idx],
                anchor_idx=anchor_idx,
                signed_car=sign * raw,
                raw_car=raw,
            ))
    return anchors, price_data, bpx, excluded_by_ticker


def percentile_rank(value: float, distribution: list[float]) -> float:
    if not distribution:
        return 0.0
    return sum(1 for x in distribution if x <= value) / len(distribution)


def summarize(values: list[float]) -> dict:
    vals = sorted(values)
    n = len(vals)
    if not vals:
        return {"mean": None, "std": None, "p05": None, "p50": None, "p95": None}
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n

    def q(p: float) -> float:
        idx = min(n - 1, max(0, round((n - 1) * p)))
        return vals[idx]

    return {"mean": mean, "std": var ** 0.5, "p05": q(0.05), "p50": q(0.5), "p95": q(0.95)}


def random_distribution(
    anchors: list[EventAnchor],
    price_data,
    bpx,
    excluded_by_ticker: dict[str, set[int]],
    *,
    n_iter: int,
    key_h: int,
    seed: int,
) -> list[float]:
    rng = random.Random(seed)
    counts = defaultdict(int)
    for anchor in anchors:
        counts[(anchor.ticker, anchor.direction)] += 1
    dist = []
    for _ in range(n_iter):
        signed = []
        for (ticker, direction), n in counts.items():
            dates, px = price_data[ticker]
            candidates = [
                i for i in range(PRE, len(dates) - POST)
                if i not in excluded_by_ticker[ticker]
            ]
            if not candidates:
                continue
            if n <= len(candidates):
                sample = rng.sample(candidates, n)
            else:
                sample = [rng.choice(candidates) for _ in range(n)]
            sign = 1.0 if direction == "positive" else -1.0
            for idx in sample:
                raw = car_at(dates, px, bpx, idx, key_h)
                if raw is not None:
                    signed.append(sign * raw)
        if signed:
            dist.append(sum(signed) / len(signed))
    return dist


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value * 100:+.2f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", default=str(DEFAULT_EVENTS))
    parser.add_argument("--year", default="2024", help="calendar year, or 'all' to merge all years")
    parser.add_argument("--iterations", type=int, default=N_ITER)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--key-h", type=int, default=KEY_H)
    parser.add_argument("--direction", choices=["all", "positive", "negative"], default="all")
    parser.add_argument("--merge-buckets", action="store_true")
    parser.add_argument(
        "--tradability-types",
        default="",
        help="comma-separated tradability_type whitelist, e.g. regulation_tightening,procurement_tightening",
    )
    args = parser.parse_args()
    year = None if str(args.year).lower() == "all" else int(args.year)
    tradability_types = None
    if args.tradability_types.strip():
        tradability_types = {part.strip() for part in args.tradability_types.split(",") if part.strip()}

    events_path = Path(args.events)
    events_by_industry = load_events(
        events_path,
        year=year,
        direction_filter=args.direction,
        tradability_types=tradability_types,
    )
    anchors, price_data, bpx, excluded = build_anchors(
        events_by_industry,
        year=year,
        key_h=args.key_h,
        merge_buckets=args.merge_buckets,
    )
    grouped: dict[tuple[str, str], list[EventAnchor]] = defaultdict(list)
    for anchor in anchors:
        grouped[(anchor.bucket, anchor.direction)].append(anchor)

    print(f"\n=== Placebo event study ({events_path}, year={args.year}, key=t+{args.key_h}, seed={args.seed}) ===")
    print(f"direction={args.direction}, merge_buckets={args.merge_buckets}")
    print(f"tradability_types={sorted(tradability_types) if tradability_types else 'all'}")
    print("signed CAR = CAR for positive, -CAR for negative; larger is better for policy-direction effect.")
    print(f"{'bucket':<14} {'direction':<9} {'n':>4} {'real':>9} {'plac_mean':>10} {'plac_std':>9} {'p05':>9} {'p50':>9} {'p95':>9} {'pct_rank':>9} {'emp_p':>8}")
    for key in sorted(grouped):
        bucket, direction = key
        rows = grouped[key]
        real = sum(row.signed_car for row in rows) / len(rows)
        dist = random_distribution(rows, price_data, bpx, excluded, n_iter=args.iterations, key_h=args.key_h, seed=args.seed)
        stats = summarize(dist)
        pct = percentile_rank(real, dist)
        emp_p = 1.0 - pct
        print(
            f"{bucket:<14} {direction:<9} {len(rows):>4} {fmt(real):>9} "
            f"{fmt(stats['mean']):>10} {fmt(stats['std']):>9} {fmt(stats['p05']):>9} "
            f"{fmt(stats['p50']):>9} {fmt(stats['p95']):>9} {pct:>9.3f} {emp_p:>8.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
