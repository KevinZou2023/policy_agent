"""Daily event study with ABNORMAL returns (CAR vs 沪深300) — the rigorous test
for 'can daily frequency catch the first wave of a policy catalyst?'

Fixes two biases in the raw version:
  1. removes market beta: CAR = ETF cum-return - 510300.SH cum-return over the
     same dates (2024 H2 rallied; raw returns hid relative under/over-perf).
  2. splits by strength bucket so the few big catalysts aren't drowned by the
     many routine notices.

t=0 = first ETF trading day on/after the event pub_date. CAR path t-5..t+10, %.
Uses policy_events_v3.jsonl (clean SW names). Zero LLM.
"""

from __future__ import annotations

import json
from collections import defaultdict

import tradingagents  # noqa: F401
from tradingagents.baseline.strategy_lib import load_closes
from tradingagents.integrations.policy_gate_advisor import _lookup_industry

EVENTS = r"E:\policy_gate\exports_full\policy_events_v3.jsonl"
BENCH = "510300.SH"
PRE, POST = 5, 10
BUCKETS = [("strong(≥0.8)", 0.8, 1.01), ("mid(0.6-0.8)", 0.6, 0.8)]

SECTORS = [
    ("煤炭", "515220.SH"), ("钢铁", "515210.SH"), ("有色", "512400.SH"),
    ("房地产", "512200.SH"), ("传媒", "512980.SH"), ("医药", "512010.SH"),
    ("半导体", "512480.SH"), ("白酒", "512690.SH"), ("计算机", "512720.SH"),
    ("新能源车", "515030.SH"),
]


def load_events():
    by_ind = defaultdict(list)
    with open(EVENTS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            d = (e.get("pub_date") or "")[:10]
            ind = e.get("industry")
            dirn = e.get("direction")
            s = e.get("strength", 0) or 0
            if d and ind and dirn in ("positive", "negative"):
                by_ind[ind].append((d, dirn, s))
    return by_ind


def main() -> int:
    by_ind = load_events()
    bench = load_closes(BENCH, "2024-12-31", 420)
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
        closes = load_closes(tk, "2024-12-31", 420)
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
    print(f"\n=== 日频事件研究 · 超额收益CAR (vs {BENCH}, v3.jsonl) ===")
    print("CAR = 板块ETF累计收益 − 沪深300累计收益, 对齐公告日 t=0\n")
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

    print("解读: 看 strong 档。")
    print("  利好: t0→t+5 超额为正且明显 → 日频能吃大利好第一波(你的核心赌注成立)。")
    print("        若 t0 前就涨完/t0 后不涨 → 只能埋伏或吃不到。")
    print("  利空: t0→t+10 超额为负 → 避险/减仓有独立价值(扣掉大盘后仍跑输)。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
