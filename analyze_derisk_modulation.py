"""Diagnose the Phase-1 modulation loss WITHOUT re-running the LLM.

Everything is recomputed from the persisted mod_<slug>_policy_v1 rows, which log
base_mr, policy_adj, direction, tradable. Two questions:

  1. WHERE did realestate get hurt? Dump every date with a non-zero policy_adj
     plus price context (gap_ma20 / drawdown / slope) — is the long-add landing
     on overbought spikes the MR base wanted to fade?

  2. Is the loss STRUCTURAL (long-on-MR is self-defeating)? Build a de-risk-only
     counterfactual that keeps short adjustments but clamps long adds to zero:
        DERISK = clip(base_mr + min(policy_adj, 0), 0, 1)
     Backtest MR (base_mr) / POL (target_position) / DERISK per sector + basket
     on total_return / sharpe / max_drawdown. If DERISK ~ recovers MR (or beats
     POL), the fix is to forbid long-modulation on an MR base, not to tune knobs.
"""

from __future__ import annotations

import sys

import tradingagents  # noqa: F401
from tradingagents import storage
from run_basket import SECTORS, _bt, TW

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "v1"


def rows_for(slug):
    rid = f"mod_{slug}_policy_{SUFFIX}"
    return {r["trade_date"]: r for r in storage.docs().find("daily_decisions", {"decision_run_id": rid})}


def clip01(x):
    return max(0.0, min(1.0, x))


def series(rows):
    mr, pol, der = {}, {}, {}
    for d, r in rows.items():
        b = r.get("base_mr", r.get("target_position", 0.0))
        adj = r.get("policy_adj", 0.0) or 0.0
        mr[d] = b
        pol[d] = r.get("target_position", b)
        der[d] = clip01(b + min(adj, 0.0))
    return mr, pol, der


def bt(tk, w):
    if not w:
        return None
    return _bt(tk, TW(ts_code=tk, weights=w))


def main() -> int:
    # --- Check 1: realestate modulation timeline ---
    re = rows_for("realestate")
    print("=== 地产: 所有实际调制(adj≠0)的日期 ===")
    print("%-12s %6s %7s %7s %-7s %6s %8s %8s %8s" %
          ("date", "base", "adj", "final", "dir", "trad", "gapMA20", "drawdn", "slope"))
    for d in sorted(re):
        r = re[d]
        adj = r.get("policy_adj", 0.0) or 0.0
        if abs(adj) > 1e-9:
            print("%-12s %6.2f %+7.2f %7.2f %-7s %6.2f %+8.3f %+8.3f %+8.3f" % (
                d, r.get("base_mr", 0), adj, r.get("target_position", 0),
                r.get("policy_direction", "?"), r.get("policy_tradable", 0),
                r.get("regime_gap_ma20", 0) or 0, r.get("regime_drawdown", 0) or 0,
                r.get("regime_ma20_slope", 0) or 0))

    # --- Check 2: MR / POL / DERISK backtests ---
    print("\n=== MR(纯) / POL(政策调制) / DERISK(只许减仓) 三臂 ===")
    print("%-8s %-3s | %7s %7s %7s | %5s %5s %5s | %7s %7s %7s" %
          ("板块", "组", "MR%", "POL%", "DER%", "shMR", "shPOL", "shDER", "ddMR", "ddPOL", "ddDER"))
    out = []
    for label, tk, grp, slug in SECTORS:
        rows = rows_for(slug)
        if not rows:
            print(f"{label:<8} {grp:<3} 缺数据"); continue
        mr, pol, der = series(rows)
        mMR, mPOL, mDER = bt(tk, mr), bt(tk, pol), bt(tk, der)
        if None in (mMR, mPOL, mDER):
            print(f"{label:<8} {grp:<3} 回测失败"); continue
        rec = dict(label=label, grp=grp,
                   rMR=mMR["total_return"]*100, rPOL=mPOL["total_return"]*100, rDER=mDER["total_return"]*100,
                   sMR=mMR["sharpe"], sPOL=mPOL["sharpe"], sDER=mDER["sharpe"],
                   dMR=mMR["max_drawdown"]*100, dPOL=mPOL["max_drawdown"]*100, dDER=mDER["max_drawdown"]*100)
        out.append(rec)
        print("%-8s %-3s | %+6.2f %+6.2f %+6.2f | %+4.2f %+4.2f %+4.2f | %+6.2f %+6.2f %+6.2f" % (
            label, grp, rec["rMR"], rec["rPOL"], rec["rDER"],
            rec["sMR"], rec["sPOL"], rec["sDER"], rec["dMR"], rec["dPOL"], rec["dDER"]))

    def avg(k, sub):
        return sum(r[k] for r in sub) / len(sub) if sub else 0.0
    A = [r for r in out if r["grp"] == "A"]; B = [r for r in out if r["grp"] == "B"]
    print("\n--- 篮子均值 ---")
    print("%-10s %8s %8s %8s" % ("", "收益%", "Sharpe", "回撤%"))
    for nm, sub in (("MR(纯)", out), ("POL(政策)", out), ("DERISK", out)):
        pass
    print("%-10s %+7.2f %+7.2f %+7.2f" % ("MR(纯)", avg("rMR", out), avg("sMR", out), avg("dMR", out)))
    print("%-10s %+7.2f %+7.2f %+7.2f" % ("POL(政策)", avg("rPOL", out), avg("sPOL", out), avg("dPOL", out)))
    print("%-10s %+7.2f %+7.2f %+7.2f" % ("DERISK", avg("rDER", out), avg("sDER", out), avg("dDER", out)))
    print("\n--- 边际 vs 纯MR (收益pp / Sharpe) ---")
    print("%-14s %10s %10s" % ("", "POL−MR", "DERISK−MR"))
    for nm, sub in (("全篮子", out), ("A组", A), ("B组", B)):
        print("%-14s  %+5.2f/%+.2f  %+5.2f/%+.2f" % (
            nm, avg("rPOL", sub)-avg("rMR", sub), avg("sPOL", sub)-avg("sMR", sub),
            avg("rDER", sub)-avg("rMR", sub), avg("sDER", sub)-avg("sMR", sub)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
