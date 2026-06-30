"""Profile the v3 selector decision rows before building the confirmation-gate
re-segmentation. Zero LLM, read-only on mongo. Answers:

  1. Do the sel_<slug>_{policy,nopolicy}_v3 run-ids exist and how many rows each?
  2. Is `policy_multiplier` populated (our policy-direction signal)? distribution?
  3. What `policy_state` values appear?
  4. Are regime price-direction fields (ma20_slope / gap_ma20 / above_ma20) present?
  5. On how many dates does the policy arm actually differ from the no-policy arm?
     (If they never differ, there's no policy effect to attribute.)
"""

from __future__ import annotations

import statistics
from collections import Counter

import tradingagents  # noqa: F401  (loads .env, configures storage)
from tradingagents import storage

SUFFIX = "_v3"
SECTORS = [
    ("煤炭", "A", "coal"), ("钢铁", "A", "steel"), ("有色", "A", "metal"),
    ("房地产", "A", "realestate"), ("传媒", "A", "media"),
    ("医药", "B", "medical"), ("半导体", "B", "semi"), ("白酒", "B", "liquor"),
    ("计算机", "B", "computer"), ("新能源车", "B", "newenergy"),
]


def rows_for(rid):
    return list(storage.docs().find("daily_decisions", {"decision_run_id": rid}))


def fmt_num(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "(none)"
    return f"n={len(xs)} min={min(xs):+.3f} med={statistics.median(xs):+.3f} max={max(xs):+.3f}"


def main():
    print(f"backend: {storage.describe()}\n")
    for label, grp, slug in SECTORS:
        pol = f"sel_{slug}_policy{SUFFIX}"
        nop = f"sel_{slug}_nopolicy{SUFFIX}"
        pr = {r["trade_date"]: r for r in rows_for(pol)}
        nr = {r["trade_date"]: r for r in rows_for(nop)}
        print(f"=== {label} ({grp}) {slug} ===  policy rows={len(pr)}  nopolicy rows={len(nr)}")
        if not pr:
            print("  (no policy rows — run-id missing)\n")
            continue

        mults = [r.get("policy_multiplier") for r in pr.values()]
        states = Counter(str(r.get("policy_state")) for r in pr.values())
        use_pol = Counter(bool(r.get("use_policy")) for r in pr.values())
        slopes = [r.get("regime_ma20_slope") for r in pr.values()]
        gaps = [r.get("regime_gap_ma20") for r in pr.values()]
        above = Counter(r.get("regime_above_ma20") for r in pr.values())

        n_mult = sum(1 for m in mults if m is not None)
        print(f"  policy_multiplier filled: {n_mult}/{len(pr)}   {fmt_num(mults)}")
        print(f"  policy_state: {dict(states)}")
        print(f"  use_policy: {dict(use_pol)}")
        print(f"  regime_ma20_slope: {fmt_num(slopes)}")
        print(f"  regime_gap_ma20:   {fmt_num(gaps)}")
        print(f"  regime_above_ma20: {dict(above)}")

        # How often do the two arms differ in target_position?
        common = sorted(set(pr) & set(nr))
        diffs = [abs(pr[d].get("target_position", 0) - nr[d].get("target_position", 0)) for d in common]
        n_diff = sum(1 for d in diffs if d > 1e-9)
        print(f"  shared dates={len(common)}  arms differ on {n_diff}  "
              f"(mean |Δpos|={statistics.mean(diffs):.3f} if any)" if diffs else "  no shared dates")
        # chosen-strategy split where they differ
        if n_diff:
            flips = Counter(
                (pr[d].get("chosen_strategy"), nr[d].get("chosen_strategy"))
                for d in common
                if abs(pr[d].get("target_position", 0) - nr[d].get("target_position", 0)) > 1e-9
            )
            print(f"  flips (policy→nopolicy chosen): {dict(flips)}")
        print()


if __name__ == "__main__":
    main()
