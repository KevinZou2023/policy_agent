"""Build-up predictability test — the final check on the 'anticipation' bet.

Question: at a decision date (PIT, using only events already published), does a
RISING trailing policy-positive intensity PREDICT forward outperformance? If yes,
you can position BEFORE the formal big event (517新政 / 9·24) and capture the
pre-announcement run-up the event study showed. If the intensity only spikes
at/after the event, anticipation is impossible and the upside must be conceded.

For realestate (房地产):
  Part A — timeline of events around the two known episodes (Apr-Jun, Aug-Oct):
           do positives appear BEFORE the big date, or only on/after it?
  Part B — weekly PIT signal: trailing-21d positive-strength minus negative, vs
           forward-10-trading-day ABNORMAL return (ETF - 沪深300). Correlation +
           the series around the run-ups.

Zero LLM. Uses policy_events_v3.jsonl + persisted weekly decision dates.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.baseline.strategy_lib import load_closes
from tradingagents.integrations.policy_gate_advisor import _lookup_industry

EVENTS = r"E:\policy_gate\exports_full\policy_events_v3.jsonl"
BENCH = "510300.SH"
TK = "512200.SH"
TRAIL_DAYS = 21
FWD = 10


def load_events(ind):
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
            if d and e.get("direction") in ("positive", "negative"):
                out.append((d, e["direction"], e.get("strength", 0) or 0, e.get("tool_type", "")))
    return sorted(out)


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def dstr(s):
    return datetime.strptime(s, "%Y-%m-%d")


def main() -> int:
    ind = _lookup_industry(TK)
    ev = load_events(ind)

    # --- Part A: timeline around 517新政 and 9·24 ---
    print(f"=== A. 房地产({ind}) 事件时间线 (看大事件前有没有 build-up) ===")
    for lo, hi, tag in (("2024-04-15", "2024-06-05", "517新政窗"), ("2024-08-20", "2024-10-15", "9·24窗")):
        print(f"\n--- {tag} ({lo}~{hi}) ---")
        for d, dirn, s, tool in ev:
            if lo <= d <= hi:
                mark = "↑" if dirn == "positive" else "↓"
                print(f"  {d}  {mark}{dirn[:3]} str={s:.1f}  {tool}")

    # --- Part B: PIT trailing-intensity vs forward abnormal return ---
    closes = load_closes(TK, "2024-12-31", 420)
    dates = [d for d, _ in closes]
    epx = {d: c for d, c in closes}
    bench = load_closes(BENCH, "2024-12-31", 420)
    bpx = {d: c for d, c in bench}

    rows = storage.docs().find("daily_decisions", {"decision_run_id": "mod_realestate_policy_v1"})
    wk = sorted(r["trade_date"] for r in rows)

    series = []
    for d in wk:
        lo = (dstr(d) - timedelta(days=TRAIL_DAYS)).strftime("%Y-%m-%d")
        pos = sum(s for ed, dr, s, _ in ev if lo < ed <= d and dr == "positive")
        neg = sum(s for ed, dr, s, _ in ev if lo < ed <= d and dr == "negative")
        net = pos - neg
        t0 = next((i for i, dt in enumerate(dates) if dt >= d), None)
        if t0 is None or t0 + FWD >= len(dates):
            continue
        d0, dF = dates[t0], dates[t0 + FWD]
        if d0 not in bpx or dF not in bpx or not epx[d0] or not bpx[d0]:
            continue
        fwd_abn = ((epx[dF] / epx[d0] - 1) - (bpx[dF] / bpx[d0] - 1)) * 100
        series.append((d, pos, neg, net, fwd_abn))

    print(f"\n=== B. PIT 信号 vs 前瞻收益 (trailing {TRAIL_DAYS}d 政策强度 → 后 {FWD} 交易日超额) ===")
    print("%-12s %6s %6s %7s %10s" % ("week", "正强", "负强", "净", "后10d超额%"))
    for d, pos, neg, net, fwd in series:
        flag = "  <<<" if net > 0.5 else ""
        print("%-12s %6.1f %6.1f %+7.1f %+9.1f%s" % (d, pos, neg, net, fwd, flag))

    nets = [r[3] for r in series]
    fwds = [r[4] for r in series]
    print(f"\ncorr(净正向强度, 后{FWD}日超额) = {pearson(nets, fwds):+.3f}   (n={len(series)})")
    print("判读: 正且明显 → 政策升温能预测前瞻收益 → 埋伏可行; ≈0/负 → 埋伏抓不到,放弃上行。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
