"""Payoff test: operationalize the reframe as a ONE-SIDED (bear-only) gate.

Finding so far: policy value is governed by signal DIRECTION, not sector return
(corr(bear_frac, marginal)=+0.76, corr(B&H, marginal)=+0.01). Bullish policy
reads destroy value even in sectors that rose (semi +28% B&H -> -16.7pp). So:
let the policy arm act ONLY when its read is bearish; on bullish reads, fall
back to the no-policy choice.

  H_bear[d] = P_pol[d] if multiplier<1 (bearish)  else P_nop[d]
  marginal_full     = ret(P_pol)  - ret(P_nop)        (current two-sided gate)
  marginal_bearonly = ret(H_bear) - ret(P_nop)        (proposed one-sided gate)

Prediction: A group keeps its ~+10pp; B group's ~-13pp collapses toward 0 (its
losses came from acting on bullish reads). If so, the basket turns positive and
the reframe becomes a concrete, defensible architecture. Zero LLM.
"""

from __future__ import annotations

import sys

import tradingagents  # noqa: F401
from tradingagents import storage
from run_basket import SECTORS, _ret

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_v3"
BEAR_THRESH = 1.0  # multiplier < 1.0 => bearish read


def rows_for(rid):
    return {r["trade_date"]: r for r in storage.docs().find("daily_decisions", {"decision_run_id": rid})}


def main() -> int:
    print(f"\n=== 单边(只看空)门控反事实 ({SUFFIX}, ETF T+1, 同一引擎) ===\n")
    print("%-8s %-3s %8s %8s %10s %6s %6s" %
          ("板块", "组", "总边际", "单边边际", "差(救回)", "#空介入", "#多忽略"))
    out = []
    for label, tk, grp, slug in SECTORS:
        pol = rows_for(f"sel_{slug}_policy{SUFFIX}")
        nop = rows_for(f"sel_{slug}_nopolicy{SUFFIX}")
        if not pol or not nop:
            print(f"{label:<8} {grp:<3} 缺数据")
            continue
        dates = sorted(set(pol) & set(nop))
        P = {d: pol[d].get("target_position", 0.0) for d in dates}
        N = {d: nop[d].get("target_position", 0.0) for d in dates}
        mult = {d: pol[d].get("policy_multiplier") for d in dates}
        bearish = {d: (mult[d] is not None and mult[d] < BEAR_THRESH) for d in dates}
        H = {d: (P[d] if bearish[d] else N[d]) for d in dates}

        diff = [d for d in dates if abs(P[d] - N[d]) > 1e-9]
        n_bear_act = sum(1 for d in diff if bearish[d])
        n_bull_ign = sum(1 for d in diff if not bearish[d])

        m_full = _ret(tk, P) - _ret(tk, N)
        m_bear = _ret(tk, H) - _ret(tk, N)
        out.append(dict(label=label, grp=grp, full=m_full, bear=m_bear,
                        n_ba=n_bear_act, n_bi=n_bull_ign))
        print("%-8s %-3s %+7.2f %+8.2f %+9.2f %6d %6d" %
              (label, grp, m_full, m_bear, m_bear - m_full, n_bear_act, n_bull_ign))

    def avg(key, sub):
        return sum(r[key] for r in sub) / len(sub) if sub else 0.0

    A = [r for r in out if r["grp"] == "A"]
    B = [r for r in out if r["grp"] == "B"]
    print("\n--- 政策边际: 双边 vs 单边(只看空) ---")
    print("%-12s %10s %12s" % ("", "双边(现状)", "单边(只看空)"))
    for name, sub in (("全篮子", out), ("A组", A), ("B组", B)):
        print("%-12s %+9.2f %+11.2f" % (name, avg("full", sub), avg("bear", sub)))
    print("\n判读: B组单边边际若从负拉回 ~0/正,且 A 组基本保住 → 单边门控成立,")
    print("      '只交易看空政策'就是对你 reframe 的可落地、可发表的回答。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
