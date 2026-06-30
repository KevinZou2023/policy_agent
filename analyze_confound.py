"""Decisive confound test: is bear_frac (how often policy is bearish) just a
proxy for "this sector fell in 2024"? If bearish-policy sectors are exactly the
ones that dropped, then "policy brake helps" == "de-risking fallers helps" =
pure regime, and 2024-only data cannot separate them (-> need multi-year).

Per sector: B&H total return, bear_frac, policy marginal. Then:
  corr(bear_frac, marginal)  — the apparent 'policy as brake' effect
  corr(B&H, marginal)        — does policy just help where the sector fell?
  corr(bear_frac, B&H)       — collinearity: are bearish-policy sectors the fallers?
Look for off-diagonal cases (bearish policy on a riser, or bullish policy on a
faller) — those are where policy could carry independent value.
"""

from __future__ import annotations

import sys

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.strategies import BuyAndHold
from run_basket import SECTORS, _ret, _bt

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_v3"


def rows_for(rid):
    return {r["trade_date"]: r for r in storage.docs().find("daily_decisions", {"decision_run_id": rid})}


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def main() -> int:
    print(f"\n=== 混淆检验: 政策看空 vs 板块涨跌 ({SUFFIX}) ===\n")
    print("%-8s %-3s %9s %9s %10s %s" % ("板块", "组", "B&H", "边际pp", "bear_frac", "象限"))
    recs = []
    for label, tk, grp, slug in SECTORS:
        pol = rows_for(f"sel_{slug}_policy{SUFFIX}")
        nop = rows_for(f"sel_{slug}_nopolicy{SUFFIX}")
        if not pol or not nop:
            print(f"{label:<8} {grp:<3} 缺数据")
            continue
        dates = sorted(set(pol) & set(nop))
        P = {d: pol[d].get("target_position", 0.0) for d in dates}
        N = {d: nop[d].get("target_position", 0.0) for d in dates}
        marginal = _ret(tk, P) - _ret(tk, N)
        bh = _bt(tk, BuyAndHold(ts_code=tk))["total_return"] * 100
        mults = [pol[d].get("policy_multiplier") for d in dates if pol[d].get("policy_multiplier") is not None]
        bear_frac = sum(1 for m in mults if m < 1.0) / len(mults) if mults else 0.0

        bear = bear_frac >= 0.5
        rose = bh >= 0
        quad = {(True, False): "看空+跌(刹车对路)", (True, True): "看空+涨(刹车逆势)",
                (False, True): "看多+涨(顺势)", (False, False): "看多+跌(油门撞墙)"}[(bear, rose)]
        recs.append(dict(label=label, grp=grp, bh=bh, marg=marginal, bear=bear_frac, quad=quad))
        print("%-8s %-3s %+8.2f %+8.2f %9.2f  %s" % (label, grp, bh, marginal, bear_frac, quad))

    bear = [r["bear"] for r in recs]
    marg = [r["marg"] for r in recs]
    bh = [r["bh"] for r in recs]
    print("\n--- Pearson 相关 (n=%d) ---" % len(recs))
    print("  corr(bear_frac, 边际)   = %+.3f   (表观: 政策当刹车有用)" % pearson(bear, marg))
    print("  corr(B&H,       边际)   = %+.3f   (政策只在跌的板块有用?)" % pearson(bh, marg))
    print("  corr(bear_frac, B&H)    = %+.3f   (共线: 看空的板块就是跌的那些?)" % pearson(bear, bh))
    print("\n关键看『象限』里的反例:")
    print("  - 看空+涨 板块若边际仍为正 → 政策有独立价值(不只是避跌)")
    print("  - 看多+跌 板块若边际为负   → 看多政策是有害信号(独立于板块方向)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
