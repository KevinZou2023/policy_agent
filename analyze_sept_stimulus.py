"""User's challenge: bullish policy can't be uniformly 'harmful' — the Sep 2024
stimulus (9/24-26: rate/RRR cuts, Politburo, market-support tools) drove a huge
policy-led rally in brokers + real estate. So is the gate's bullish-policy loss
really from CONSTANT cheerleading (semi 1.2x52) rather than from missing the
ACUTE Sep shock?

Two zero-LLM checks on persisted v3 rows:
  1. Did the DB 'light up' at the stimulus? Dump realestate's weekly
     multiplier/state Aug-Nov and watch 9/24.
  2. Split each sector's policy marginal into pre-9/24 vs post-9/24 (Q4 stimulus
     window) using the real backtest engine over each window. If policy value
     concentrates post-9/24, the tradable signal is the acute event, not the
     constant tilt.
"""

from __future__ import annotations

import sys

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from run_basket import SECTORS, TW

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_v3"
CUT = "2024-09-24"


def rows_for(rid):
    return {r["trade_date"]: r for r in storage.docs().find("daily_decisions", {"decision_run_id": rid})}


def ret_window(tk, weights, start, end):
    if not weights:
        return None
    m = BacktestEngine(
        strategy=TW(ts_code=tk, weights=weights), universe=[tk], start_date=start, end_date=end,
        starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    ).run().metrics
    return m["total_return"] * 100


def marg(tk, P, N, start, end):
    rp, rn = ret_window(tk, P, start, end), ret_window(tk, N, start, end)
    if rp is None or rn is None:
        return None
    return rp - rn


def main() -> int:
    # --- Check 1: did the DB light up at 9/24 for realestate? ---
    re_pol = rows_for(f"sel_realestate_policy{SUFFIX}")
    re_nop = rows_for(f"sel_realestate_nopolicy{SUFFIX}")
    print(f"\n=== 检查1: 地产 政策读数时间序列 (8/15~11/15, 看 9/24 有没有点亮) ===")
    print("%-12s %9s %-20s %6s %6s %s" % ("date", "mult", "state", "P_pos", "N_pos", "选中(政策)"))
    for d in sorted(re_pol):
        if "2024-08-15" <= d <= "2024-11-15":
            r = re_pol[d]
            n = re_nop.get(d, {})
            print("%-12s %9s %-20s %6.2f %6.2f %s" % (
                d, r.get("policy_multiplier"), str(r.get("policy_state")),
                r.get("target_position", 0.0), n.get("target_position", 0.0),
                r.get("chosen_strategy")))

    # --- Check 2: policy marginal pre vs post 9/24, per sector + group ---
    print(f"\n=== 检查2: 政策边际 按 9/24 切前/后 ({SUFFIX}) ===\n")
    print("%-8s %-3s %9s %10s %11s" % ("板块", "组", "全年Δ", "前(1~9/23)", "后(9/24~)"))
    out = []
    for label, tk, grp, slug in SECTORS:
        pol = rows_for(f"sel_{slug}_policy{SUFFIX}")
        nop = rows_for(f"sel_{slug}_nopolicy{SUFFIX}")
        if not pol or not nop:
            print(f"{label:<8} {grp:<3} 缺数据"); continue
        dates = sorted(set(pol) & set(nop))
        P = {d: pol[d].get("target_position", 0.0) for d in dates}
        N = {d: nop[d].get("target_position", 0.0) for d in dates}
        m_all = marg(tk, P, N, "2024-01-01", "2024-12-31")
        m_pre = marg(tk, P, N, "2024-01-01", "2024-09-23")
        m_post = marg(tk, P, N, CUT, "2024-12-31")
        out.append(dict(label=label, grp=grp, all=m_all, pre=m_pre, post=m_post))
        print("%-8s %-3s %+8.2f %+9.2f %+10.2f" % (label, grp, m_all, m_pre, m_post))

    def avg(key, sub):
        return sum(r[key] for r in sub) / len(sub) if sub else 0.0
    A = [r for r in out if r["grp"] == "A"]
    B = [r for r in out if r["grp"] == "B"]
    print("\n--- 政策边际: 前段 vs 后段(9/24刺激窗) ---")
    print("%-12s %9s %11s" % ("", "前段", "后段"))
    for name, sub in (("全篮子", out), ("A组", A), ("B组", B)):
        print("%-12s %+8.2f %+10.2f" % (name, avg("pre", sub), avg("post", sub)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
