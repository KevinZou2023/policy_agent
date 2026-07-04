"""Fire-date shuffle test: is the latch edge timing skill or random placement?

Null hypothesis: a judge that fires the SAME number of times with the SAME
adj magnitudes, but on random dates, earns the same edge. For each run we
permute fire dates uniformly over the run's trading days (adj multiset kept,
count kept), replay latch H=5, and build the null distribution of the
year-basket mean edge. Frictionless close-to-close compounding for both real
and null arms (costs affect both alike; we test timing, not costs).

percentile = share of null draws with basket edge < real edge.
For 2024/2025 (positive claim) the interesting tail is the right one;
for 2023 the left one. Zero LLM, fully offline (etf_daily backfilled).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.baseline.strategy_lib import load_closes

SEED = 20260702
N_DRAWS = 500
H = 5

PANEL = [
    ("auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702", 2023),
    ("mod2023_realestate_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702", 2023),
    ("mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701", 2024),
    ("mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", 2024),
    ("mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", 2024),
    ("mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702", 2024),
    ("mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702", 2024),
    ("mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701", 2025),
    ("mod2025_realestate_mr_policy_alljudge_usable_leak5_daily_c20_step2_20260702", 2025),
]


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def latch_weights(dates: list[str], base: dict[str, float], adj_by_date: dict[str, float]) -> dict[str, float]:
    overlay, remaining = 0.0, 0
    out = {}
    for d in dates:
        adj = adj_by_date.get(d, 0.0)
        if abs(adj) > 1e-9:
            overlay, remaining = adj, H
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        out[d] = clip01(base[d] + overlay)
    return out


def compound(dates: list[str], weights: dict[str, float], px: dict[str, float]) -> float:
    port = 1.0
    for a, b in zip(dates, dates[1:]):
        ca, cb = px.get(a), px.get(b)
        if not ca or not cb:
            continue
        port *= 1.0 + weights[a] * (cb / ca - 1.0)
    return (port - 1.0) * 100.0


def main() -> int:
    rng = random.Random(SEED)
    per_run = []
    for rid, year in PANEL:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        ticker = str(rows[0]["ticker"])
        dates = [str(r["trade_date"]) for r in rows]
        base = {str(r["trade_date"]): clip01(float(r.get("base_mr") or 0.0)) for r in rows}
        fires = [(str(r["trade_date"]), float(r.get("policy_adj") or 0.0)) for r in rows
                 if abs(float(r.get("policy_adj") or 0.0)) > 1e-9]
        closes = dict(load_closes(ticker, dates[-1], 520))
        base_ret = compound(dates, base, closes)
        real_ret = compound(dates, latch_weights(dates, base, dict(fires)), closes)
        real_edge = real_ret - base_ret

        adjs = [a for _, a in fires]
        nulls = []
        for _ in range(N_DRAWS):
            picked = rng.sample(dates, len(adjs))
            null_map = dict(zip(picked, adjs))
            nulls.append(compound(dates, latch_weights(dates, base, null_map), closes) - base_ret)
        per_run.append({"run_id": rid, "year": year, "real_edge": real_edge, "nulls": nulls,
                        "n_fires": len(adjs)})
        pct = sum(1 for v in nulls if v < real_edge) / len(nulls)
        print(f"{rid[:52]:<54} fires={len(adjs):>3} real={real_edge:+6.2f}pp pct={pct:.3f}", flush=True)

    print("\n=== 年篮子层: 真实边际 vs 打乱分布 (N=%d, seed=%d, H=%d, 无摩擦口径) ===" % (N_DRAWS, SEED, H))
    print(f"{'year':>5} {'real_edge':>10} {'null_mean':>10} {'null_p5':>8} {'null_p95':>9} {'percentile':>11}")
    summary = {}
    for year in (2023, 2024, 2025):
        rs = [r for r in per_run if r["year"] == year]
        real = sum(r["real_edge"] for r in rs) / len(rs)
        basket_nulls = [sum(r["nulls"][i] for r in rs) / len(rs) for i in range(N_DRAWS)]
        basket_nulls.sort()
        pct = sum(1 for v in basket_nulls if v < real) / N_DRAWS
        mean = sum(basket_nulls) / N_DRAWS
        p5 = basket_nulls[int(0.05 * N_DRAWS)]
        p95 = basket_nulls[int(0.95 * N_DRAWS)]
        print(f"{year:>5} {real:+9.2f}p {mean:+9.2f}p {p5:+7.2f}p {p95:+8.2f}p {pct:>10.3f}")
        summary[year] = {"real": round(real, 3), "null_mean": round(mean, 3),
                         "p5": round(p5, 3), "p95": round(p95, 3), "percentile": pct}

    out = ROOT / "codex_tmp" / "panel_fire_shuffle_test_20260702.json"
    out.write_text(json.dumps({"seed": SEED, "n_draws": N_DRAWS, "h": H, "summary": summary,
                               "per_run": [{k: v for k, v in r.items() if k != "nulls"} |
                                           {"percentile": sum(1 for v in r["nulls"] if v < r["real_edge"]) / N_DRAWS}
                                           for r in per_run]},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
