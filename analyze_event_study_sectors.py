"""Per-sector daily event study (abnormal CAR vs 沪深300) for the two sectors we
already understand: medical (集采 negatives) and realestate (517新政/刺激 positives).

Answers the user's two questions:
  - is the pooled pre-event run-up GLOBAL or driven by specific sectors/episodes?
  - does it look like leakage (clustered pre-drift) or a per-sector pattern?

Also lists the strong(>=0.8) event dates so we can see if they cluster around
known episodes (realestate: May 517新政, Sept 9/24 stimulus).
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
TARGETS = [("医药", "512010.SH"), ("房地产", "512200.SH")]


def load_events_for(ind):
    out = []
    with open(EVENTS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get("industry") != ind:
                continue
            d = (e.get("pub_date") or "")[:10]
            dirn = e.get("direction")
            s = e.get("strength", 0) or 0
            if d and dirn in ("positive", "negative"):
                out.append((d, dirn, s))
    return out


def car_for(events, dates, epx, bpx, dirn, smin, smax):
    paths, hit = [], []
    for d, dr, s in events:
        if dr != dirn or not (smin <= s < smax):
            continue
        t0 = next((i for i, dt in enumerate(dates) if dt >= d), None)
        if t0 is None or t0 - PRE < 0 or t0 + POST >= len(dates):
            continue
        d0 = dates[t0]
        if d0 not in bpx or not epx[d0] or not bpx[d0]:
            continue
        car, ok = [], True
        for k in range(-PRE, POST + 1):
            dk = dates[t0 + k]
            if dk not in bpx or not bpx[dk]:
                ok = False; break
            car.append(((epx[dk] / epx[d0] - 1) - (bpx[dk] / bpx[d0] - 1)) * 100)
        if ok:
            paths.append(car); hit.append((d0, round(s, 2)))
    return paths, hit


def main() -> int:
    bench = load_closes(BENCH, "2024-12-31", 420)
    bpx = {d: c for d, c in bench}
    ks = list(range(-PRE, POST + 1))
    print(f"\n=== 单板块事件研究 · 超额CAR (vs {BENCH}) ===")
    print("t".ljust(22) + "".join(f"{k:+5d}" for k in ks))

    for label, tk in TARGETS:
        ind = _lookup_industry(tk)
        ev = load_events_for(ind)
        closes = load_closes(tk, "2024-12-31", 420)
        dates = [d for d, _ in closes]
        epx = {d: c for d, c in closes}
        print(f"\n--- {label} ({ind}) 事件总数={len(ev)} ---")
        for dirn in ("positive", "negative"):
            for tag, lo, hi in (("强≥0.8", 0.8, 1.01), ("中0.6-0.8", 0.6, 0.8)):
                ps, hit = car_for(ev, dates, epx, bpx, dirn, lo, hi)
                name = f"{dirn[:3]} {tag} n={len(ps)}"
                if not ps:
                    print(f"{name:<22}(无)"); continue
                avg = [sum(p[i] for p in ps) / len(ps) for i in range(len(ks))]
                print(f"{name:<22}" + "".join(f"{v:+5.1f}" for v in avg))
        # list strong positive + strong negative dates to check clustering
        _, hp = car_for(ev, dates, epx, bpx, "positive", 0.8, 1.01)
        _, hn = car_for(ev, dates, epx, bpx, "negative", 0.8, 1.01)
        print(f"  强利好事件日: {[d for d, _ in hp]}")
        print(f"  强利空事件日: {[d for d, _ in hn]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
