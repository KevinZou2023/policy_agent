"""Alternative discriminator test: is a policy "worth trading" determined by the
DB signal's INFORMATIVENESS (does its read vary / discriminate) rather than by
price-confirmation? The confirmation gate was refuted; this checks the variable
the data hints at — e.g. semi's multiplier is a constant 1.2 (zero info).

Per sector: policy marginal (ret(policy) - ret(nopolicy)) vs signal stats:
  mult_std       — std of policy_multiplier over the year (0 = constant = no info)
  nonmodal_frac  — frac of weeks NOT in the most-common policy_state (signal churn)
  bear_frac      — frac of weeks with multiplier < 1 (how often it warns)
Then Pearson corr of each stat with the marginal across the 10 sectors.
Zero LLM, read-only.
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter

import tradingagents  # noqa: F401
from tradingagents import storage
from run_basket import SECTORS, _ret

SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_v3"


def rows_for(rid):
    return {r["trade_date"]: r for r in storage.docs().find("daily_decisions", {"decision_run_id": rid})}


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sxy / (sxx * syy) ** 0.5


def main() -> int:
    print(f"\n=== 信号信息量 vs 政策边际 ({SUFFIX}) ===\n")
    print("%-8s %-3s %8s %9s %10s %9s" %
          ("板块", "组", "边际pp", "mult_std", "nonmodal", "bear_frac"))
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

        mults = [pol[d].get("policy_multiplier") for d in dates if pol[d].get("policy_multiplier") is not None]
        states = [str(pol[d].get("policy_state")) for d in dates]
        mult_std = statistics.pstdev(mults) if len(mults) > 1 else 0.0
        modal = Counter(states).most_common(1)[0][1]
        nonmodal = 1 - modal / len(states)
        bear_frac = sum(1 for m in mults if m < 1.0) / len(mults) if mults else 0.0

        recs.append(dict(label=label, grp=grp, marg=marginal, std=mult_std,
                         nonmodal=nonmodal, bear=bear_frac))
        print("%-8s %-3s %+7.2f %9.3f %10.2f %9.2f" %
              (label, grp, marginal, mult_std, nonmodal, bear_frac))

    print("\n--- 与政策边际的 Pearson 相关 (n=%d 板块) ---" % len(recs))
    marg = [r["marg"] for r in recs]
    for key, name in (("std", "mult_std (信号方差)"), ("nonmodal", "nonmodal (状态变动率)"), ("bear", "bear_frac (看空频率)")):
        r = pearson([rec[key] for rec in recs], marg)
        print("  corr(%-22s, 边际) = %+.3f" % (name, r))
    print("\n判读: 若 mult_std / nonmodal 与边际正相关 → '信号有信息量'才是判别量,")
    print("      半导体那种零方差常数信号(全程1.2)是注入噪声的根源 → 接上'加源/DB覆盖'议程。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
