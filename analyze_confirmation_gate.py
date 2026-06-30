"""Confirmation-gate re-segmentation — the zero-LLM killer test.

Hypothesis (the reframe): a policy is "worth trading" not by its intrinsic
materiality but by whether *price action confirms its direction*. Policy-bearish
⊕ price-falling = real de-risking; policy-bearish ⊕ price-rising = fighting the
tape (the semi/computer trap). If so, restricting the policy arm to act ONLY on
confirmed dates should turn the policy marginal positive in BOTH groups; if the
gain is still A-only, it's regime/sector, not policy selection.

Method (exact, reuses the basket backtest — costs + T+1, no approximation):
  For each sector and each weekly rebalance date d, the persisted rows give
    P_pol[d]  = position the policy arm chose
    P_nop[d]  = position the no-policy arm chose   (policy ablated)
  Classify d from the policy-arm row:
    policy dir  = bear (multiplier<1) / bull (>1)            [policy_multiplier]
    price  dir  = down (ma20_slope<0) / up (>0)              [regime_ma20_slope]
    confirmed   = (bear & down) or (bull & up); else disconfirmed
  Counterfactual position series:
    H_conf[d] = P_pol[d] if confirmed    else P_nop[d]   (selective: trade only confirmed policy)
    H_disc[d] = P_pol[d] if disconfirmed else P_nop[d]   (anti-selective: only the bad ones)
  Backtest P_pol, P_nop, H_conf, H_disc identically. Then
    total marginal       = ret(P_pol)  - ret(P_nop)
    confirmed contrib    = ret(H_conf) - ret(P_nop)   <- value of policy restricted to confirmed
    disconfirmed contrib = ret(H_disc) - ret(P_nop)   <- damage from the disconfirmed ones
  Aggregate by group A/B. That comparison answers the question.
"""

from __future__ import annotations

import sys

import tradingagents  # noqa: F401  (loads .env, configures storage)
from tradingagents import storage
from run_basket import SECTORS, _ret  # reuse the exact TW + engine + cost model

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_v3"
# Near-neutral policy multipliers are treated as "no directional bet" -> neutral.
NEUTRAL_BAND = 0.05  # |mult - 1| <= band  => neutral


def rows_for(rid):
    return {r["trade_date"]: r for r in storage.docs().find("daily_decisions", {"decision_run_id": rid})}


def classify(row) -> str:
    m = row.get("policy_multiplier")
    s = row.get("regime_ma20_slope")
    if m is None or s is None:
        return "unknown"
    if abs(m - 1.0) <= NEUTRAL_BAND or s == 0:
        return "neutral"
    pol_bear = m < 1.0
    px_down = s < 0
    confirmed = (pol_bear and px_down) or ((not pol_bear) and (not px_down))
    return "confirmed" if confirmed else "disconfirmed"


def main() -> int:
    print(f"\n=== 确认门再切分 ({SUFFIX}, weekly, ETF T+1, 同一回测引擎) ===")
    print("confirmed = 政策方向(multiplier vs 1)与价格方向(ma20_slope vs 0)同向; 只在 confirmed 日采纳政策臂\n")
    hdr = ("%-8s %-3s %7s %7s %8s %8s %8s %5s %5s" %
           ("板块", "组", "政策", "无政", "总Δ", "确认Δ", "证伪Δ", "#确", "#伪"))
    print(hdr)
    out = []
    for label, tk, grp, slug in SECTORS:
        pol = rows_for(f"sel_{slug}_policy{SUFFIX}")
        nop = rows_for(f"sel_{slug}_nopolicy{SUFFIX}")
        if not pol or not nop:
            print(f"{label:<8} {grp:<3} 缺数据 (pol={len(pol)} nop={len(nop)})")
            continue
        dates = sorted(set(pol) & set(nop))
        P = {d: pol[d].get("target_position", 0.0) for d in dates}
        N = {d: nop[d].get("target_position", 0.0) for d in dates}
        cls = {d: classify(pol[d]) for d in dates}

        # only dates where the arms actually differ matter for the split
        diff_dates = [d for d in dates if abs(P[d] - N[d]) > 1e-9]
        n_conf = sum(1 for d in diff_dates if cls[d] == "confirmed")
        n_disc = sum(1 for d in diff_dates if cls[d] == "disconfirmed")
        n_neut = sum(1 for d in diff_dates if cls[d] in ("neutral", "unknown"))

        H_conf = {d: (P[d] if cls[d] == "confirmed" else N[d]) for d in dates}
        H_disc = {d: (P[d] if cls[d] == "disconfirmed" else N[d]) for d in dates}

        r_pol = _ret(tk, P)
        r_nop = _ret(tk, N)
        r_conf = _ret(tk, H_conf)
        r_disc = _ret(tk, H_disc)
        if None in (r_pol, r_nop, r_conf, r_disc):
            print(f"{label:<8} {grp:<3} 回测失败")
            continue
        total = r_pol - r_nop
        conf_d = r_conf - r_nop
        disc_d = r_disc - r_nop
        out.append(dict(label=label, grp=grp, total=total, conf=conf_d, disc=disc_d,
                        n_conf=n_conf, n_disc=n_disc, n_neut=n_neut))
        print("%-8s %-3s %+6.2f%% %+6.2f%% %+7.2f %+7.2f %+7.2f %5d %5d" %
              (label, grp, r_pol, r_nop, total, conf_d, disc_d, n_conf, n_disc))

    if not out:
        print("\n无数据。")
        return 1

    def avg(key, sub):
        return sum(r[key] for r in sub) / len(sub) if sub else 0.0

    A = [r for r in out if r["grp"] == "A"]
    B = [r for r in out if r["grp"] == "B"]
    print("\n--- 政策边际分解 (pp, 政策 - 无政策) ---")
    print("%-10s %9s %9s %9s" % ("", "总Δ", "确认Δ", "证伪Δ"))
    for name, sub in (("全篮子", out), ("A组(真负向)", A), ("B组(单边看多)", B)):
        print("%-10s %+8.2f %+8.2f %+8.2f" % (name, avg("total", sub), avg("conf", sub), avg("disc", sub)))
    print("\n切换计数: 确认 %d / 证伪 %d / 中性 %d (全篮子, 仅两臂仓位不同的日期)" %
          (sum(r["n_conf"] for r in out), sum(r["n_disc"] for r in out), sum(r["n_neut"] for r in out)))
    print("\n判读: 若 B组『确认Δ』转正且远高于『证伪Δ』 → reframe 成立(选择性政策处处有用)。")
    print("      若 B组『确认Δ』仍为负 → 仍是 regime/板块效应,政策选择没解锁价值。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
