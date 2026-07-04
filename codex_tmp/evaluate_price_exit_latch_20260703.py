"""Text-for-entry, PRICE-for-exit: the honest way to add price.

The judge stays text-only (paper's text-value ablation stays clean). Price
enters ONLY as an exit gate on the policy overlay: a policy fire sets the tilt
(text: entry + direction), and the tilt is held only while price CONFIRMS —
a trailing stop from the post-fire extreme. Price fades -> exit early (kills
the 2023 exhaustion loss); price keeps ripping -> stay in (keeps the 2024
follow-through gain). This is the "brake" the direction-valve couldn't give,
because the real distinction (follow-through vs exhaustion) is a PRICE fact.

Distinct from the falsified stage-3 price gate: that was an ENTRY gate (buy
only above MA) on the weekly selection arch; this is an EXIT gate on the daily
latch overlay.

Champion (fixed H=10) vs price-trailing exit (k in {3,5,8}%, H_max=20 cap).
RE excluded. noPriced input gate kept. Zero LLM (etf_daily backfilled).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.strategy_lib import load_closes

PANEL = {
    2023: [
        "auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702",
        "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702",
    ],
    2024: [
        "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701",
        "mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
        "mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
        "mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
        "mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702",
    ],
    2025: [
        "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
        "mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701",
    ],
}


@dataclass
class TWS(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"
        self.state.setdefault("current_target", 0.0)

    def _eff(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, pf):
        if self.ts_code not in bars:
            return []
        t = self._eff(date)
        if t is None:
            return []
        eq = pf.equity()
        cur = pf.position(self.ts_code).market_value() / eq if eq > 0 else 0.0
        if abs(cur - t) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=t, reason=date)]


def clip01(x):
    return max(0.0, min(1.0, float(x)))


def bt(tk, s, e, w):
    m = BacktestEngine(strategy=TWS(ts_code=tk, weights=w), universe=[tk], start_date=s,
                       end_date=e, starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
                       liquidate_at_end=True, forbid_limit_up_down=True).run().metrics
    return m["total_return"] * 100, m["sharpe"]


def fresh(r):
    return abs(float(r.get("policy_adj") or 0.0)) > 1e-9 and not bool(r.get("policy_already_priced"))


def hard_latch(rows, H=10):
    ov, rem, out = 0.0, 0, {}
    for r in rows:
        if fresh(r):
            ov, rem = float(r.get("policy_adj") or 0.0), H
        elif rem > 0:
            rem -= 1
        else:
            ov = 0.0
        out[str(r["trade_date"])] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def price_exit_latch(rows, px, k, H_max=20):
    """Entry from text; exit when price retraces k from post-fire extreme, or H_max cap."""
    ov, active, held, sign, ext = 0.0, False, 0, 0.0, None
    out = {}
    for r in rows:
        d = str(r["trade_date"])
        p = px.get(d)
        if fresh(r):
            adj = float(r.get("policy_adj") or 0.0)
            ov, active, held, sign = adj, True, 0, (1.0 if adj > 0 else -1.0)
            ext = p
        elif active and p is not None and ext is not None:
            held += 1
            if sign > 0:
                ext = max(ext, p)
                adverse = (ext - p) / ext if ext else 0.0
            else:
                ext = min(ext, p)
                adverse = (p - ext) / ext if ext else 0.0
            if adverse > k or held >= H_max:
                ov, active = 0.0, False
        out[d] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def main():
    variants = [
        ("硬latch H10(冠军)", lambda rows, px: hard_latch(rows, 10)),
        ("价格出场 k3%", lambda rows, px: price_exit_latch(rows, px, 0.03)),
        ("价格出场 k5%", lambda rows, px: price_exit_latch(rows, px, 0.05)),
        ("价格出场 k8%", lambda rows, px: price_exit_latch(rows, px, 0.08)),
    ]
    agg = {n: {y: {"e": [], "sh": []} for y in PANEL} for n, _ in variants}
    for year, rids in PANEL.items():
        for rid in rids:
            rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
            tk = str(rows[0]["ticker"])
            dates = [str(r["trade_date"]) for r in rows]
            s, e = dates[0], dates[-1]
            px = dict(load_closes(tk, e, 520))
            base = {str(r["trade_date"]): clip01(float(r.get("base_mr") or 0.0)) for r in rows}
            br, bsh = bt(tk, s, e, base)
            for n, fn in variants:
                r, sh = bt(tk, s, e, fn(rows, px))
                agg[n][year]["e"].append(r - br)
                agg[n][year]["sh"].append(sh - bsh)
        print(f"year {year} done", flush=True)

    print("\n=== 文字进场 + 价格出场 (去房地产, n=5/年, vs MR) ===")
    print(f"{'变体':<18} {'2023':>7} {'2024':>7} {'2025':>7} {'三年均':>7} {'皆正':>5}")
    for n, _ in variants:
        ys = [sum(agg[n][y]["e"]) / 5 for y in (2023, 2024, 2025)]
        ap = "是" if all(v > 0 for v in ys) else ""
        print(f"{n:<18} {ys[0]:>+6.2f} {ys[1]:>+6.2f} {ys[2]:>+6.2f} {sum(ys)/3:>+6.2f} {ap:>5}")
    print()
    print("ΔSharpe:")
    for n, _ in variants:
        ss = [sum(agg[n][y]["sh"]) / 5 for y in (2023, 2024, 2025)]
        print(f"{n:<18} {ss[0]:>+6.3f} {ss[1]:>+6.3f} {ss[2]:>+6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
