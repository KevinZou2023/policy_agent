"""Daily event study with ABNORMAL returns (CAR vs 沪深300) — the rigorous test
for 'can daily frequency catch the first wave of a policy catalyst?'

Fixes two biases in the raw version:
  1. removes market beta: CAR = ETF cum-return - 510300.SH cum-return over the
     same dates (2024 H2 rallied; raw returns hid relative under/over-perf).
  2. splits by strength bucket so the few big catalysts aren't drowned by the
     many routine notices.

t=0 = first ETF trading day on/after the event pub_date. CAR path t-5..t+10, %.
Pass --events explicitly to choose the event file. Zero LLM.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import tradingagents  # noqa: F401
from tradingagents.baseline.strategy_lib import load_closes
from tradingagents.integrations.policy_gate_advisor import _lookup_industry

DEFAULT_EVENTS = r"E:\policy_gate\exports_full\policy_events_v3.jsonl"
BENCH = "510300.SH"
PRE, POST = 5, 10
BUCKETS = [("strong(≥0.8)", 0.8, 1.01), ("mid(0.6-0.8)", 0.6, 0.8)]

SECTORS = [
    ("煤炭", "515220.SH"), ("钢铁", "515210.SH"), ("有色", "512400.SH"),
    ("房地产", "512200.SH"), ("传媒", "512980.SH"), ("医药", "512010.SH"),
    ("半导体", "512480.SH"), ("白酒", "512690.SH"), ("计算机", "512720.SH"),
    ("新能源车", "515030.SH"), ("汽车", "516110.SH"), ("证券", "512880.SH"),
    ("农业", "516810.SH"), ("环保", "512580.SH"), ("机械", "159886.SZ"),
    ("交通运输", "159666.SZ"), ("社会服务", "159766.SZ"),
]


def load_events(path: Path, year: int | None):
    by_ind = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            d = (e.get("pub_date") or "")[:10]
            if year is not None and not d.startswith(str(year)):
                continue
            ind = e.get("industry")
            dirn = e.get("direction")
            s = e.get("strength", 0) or 0
            if d and ind and dirn in ("positive", "negative"):
                by_ind[ind].append((d, dirn, s))
    return by_ind


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", default=DEFAULT_EVENTS)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--lookback", type=int, default=460)
    args = parser.parse_args()

    events_path = Path(args.events)
    by_ind = load_events(events_path, args.year)
    end = f"{args.year}-12-31"
    bench = load_closes(BENCH, end, args.lookback)
    bpx = {d: c for d, c in bench}

    # paths[bucket_name][direction] = list of CAR paths
    paths = {b[0]: {"positive": [], "negative": []} for b in BUCKETS}

    for label, tk in SECTORS:
        try:
            ind = _lookup_industry(tk)
        except Exception:
            ind = None
        if not ind or ind not in by_ind:
            continue
        closes = load_closes(tk, end, args.lookback)
        dates = [d for d, _ in closes]
        epx = {d: c for d, c in closes}

        for d, dirn, s in by_ind[ind]:
            bucket = next((b[0] for b in BUCKETS if b[1] <= s < b[2]), None)
            if bucket is None:
                continue
            t0 = next((i for i, dt in enumerate(dates) if dt >= d), None)
            if t0 is None or t0 - PRE < 0 or t0 + POST >= len(dates):
                continue
            d0 = dates[t0]
            if d0 not in bpx or not epx[d0] or not bpx[d0]:
                continue
            car = []
            ok = True
            for k in range(-PRE, POST + 1):
                dk = dates[t0 + k]
                if dk not in bpx or not bpx[dk]:
                    ok = False
                    break
                etf_r = epx[dk] / epx[d0] - 1
                bench_r = bpx[dk] / bpx[d0] - 1
                car.append((etf_r - bench_r) * 100)
            if ok:
                paths[bucket][dirn].append(car)

    ks = list(range(-PRE, POST + 1))
    print(f"\n=== Daily event study CAR (vs {BENCH}, events={events_path}, year={args.year}) ===")
    print("CAR = sector ETF cumulative return - HS300 ETF cumulative return, aligned at announcement t=0\n")
    print("t".ljust(16) + "".join(f"{k:+5d}" for k in ks))
    for bname, _, _ in BUCKETS:
        for dirn in ("positive", "negative"):
            ps = paths[bname][dirn]
            tag = f"{bname} {dirn[:3]} n={len(ps)}"
            if not ps:
                print(f"{tag:<16}(无)")
                continue
            avg = [sum(p[i] for p in ps) / len(ps) for i in range(len(ks))]
            print(f"{tag:<16}" + "".join(f"{v:+5.1f}" for v in avg))
        print()

    print("Read strong buckets first. Positive rows should rise after t=0; negative rows should fall after t=0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
