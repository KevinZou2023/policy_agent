"""Failure audit for canonical latest5 + H10 + noPricedRefresh.

Read-only diagnostic for 2023/2025 weak years.  It decomposes the current
canonical arm by industry:

* MR base return, latch return, edge.
* Passed fire counts, direction mix, clipping/no-room rate.
* Forward T+5/T+10 returns after passed fires.
* Daily overlay contribution proxy by month and worst dates.

The script deliberately uses persisted MR base rows from the canonical latest5
runs; it does not call the LLM and does not write MongoDB.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.strategy_lib import load_closes

H = 10
BENCH = "510300.SH"

RUNS = [
    (2023, "auto", "516110.SH", "auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "computer", "512720.SH", "mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "medical", "512010.SH", "mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "securities", "512880.SH", "mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "transport", "159666.SZ", "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702"),
    (2023, "realestate", "512200.SH", "mod2023_realestate_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2025, "auto", "516110.SH", "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "computer", "512720.SH", "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "medical", "512010.SH", "mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "securities", "512880.SH", "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "transport", "159666.SZ", "mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "realestate", "512200.SH", "mod2025_realestate_mr_policy_alljudge_usable_leak5_daily_c20_step2_20260702"),
]


@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"
        self.state.setdefault("current_target", 0.0)

    def _effective_target(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, pf):
        if self.ts_code not in bars:
            return []
        target = self._effective_target(date)
        if target is None:
            return []
        equity = pf.equity()
        current = pf.position(self.ts_code).market_value() / equity if equity > 0 else 0.0
        if abs(current - target) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=target, reason=date)]


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def ret_pct(ticker: str, start: str, end: str, weights: dict[str, float] | None = None, *, bh: bool = False) -> float:
    strategy = BuyAndHold(ts_code=ticker) if bh else TargetWeightSeries(ts_code=ticker, weights=weights or {})
    metrics = BacktestEngine(
        strategy=strategy,
        universe=[ticker],
        start_date=start,
        end_date=end,
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=10,
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run().metrics
    return metrics["total_return"] * 100.0


def latch(rows: list[dict]) -> tuple[dict[str, float], dict[str, float], list[dict]]:
    overlay = 0.0
    remaining = 0
    base = {}
    weights = {}
    fires = []
    for row in rows:
        date = str(row["trade_date"])[:10]
        b = clip01(float(row.get("base_mr") or 0.0))
        adj = float(row.get("policy_adj") or 0.0)
        already_priced = bool(row.get("policy_already_priced"))
        passed = abs(adj) > 1e-9 and not already_priced
        if passed:
            overlay = adj
            remaining = H
            effective = clip01(b + adj) - b
            fires.append({
                "date": date,
                "adj": adj,
                "effective": effective,
                "base": b,
                "direction": str(row.get("policy_direction") or ""),
                "tradable": float(row.get("policy_tradable") or 0.0),
                "conviction": float(row.get("policy_conviction") or 0.0),
                "rationale": str(row.get("policy_rationale") or ""),
            })
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        base[date] = b
        weights[date] = clip01(b + overlay)
    return base, weights, fires


def forward_return(dates: list[str], px: dict[str, float], date: str, horizon: int) -> float | None:
    if date not in dates:
        return None
    i = dates.index(date)
    j = min(i + horizon, len(dates) - 1)
    a, b = px.get(dates[i]), px.get(dates[j])
    if not a or not b:
        return None
    return (b / a - 1.0) * 100.0


def safe_avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    bench_cache = {}
    summaries = []
    all_worst = []
    print("=== canonical latest5 H10 noPricedRefresh by industry ===")
    print(
        f"{'year':<5} {'ind':<11} {'MR':>8} {'latch':>8} {'edge':>8} {'BH':>8} "
        f"{'fires':>5} {'long':>5} {'short':>5} {'no_room':>7} {'avg_base':>8} {'avg_eff':>8} "
        f"{'T5_ex':>8} {'T10_ex':>8}"
    )
    for year, label, ticker, rid in RUNS:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        dates = [str(r["trade_date"])[:10] for r in rows]
        start, end = dates[0], dates[-1]
        base, weights, fires = latch(rows)
        mr = ret_pct(ticker, start, end, base)
        lr = ret_pct(ticker, start, end, weights)
        bh = ret_pct(ticker, start, end, bh=True)

        px = dict(load_closes(ticker, end, 560))
        if year not in bench_cache:
            bench_cache[year] = dict(load_closes(BENCH, f"{year}-12-31", 560))
        bpx = bench_cache[year]
        dirs = Counter(f["direction"] for f in fires)
        no_room = sum(1 for f in fires if abs(f["effective"]) < 0.02)
        t5_raw, t10_raw, t5_ex, t10_ex = [], [], [], []
        for f in fires:
            r5 = forward_return(dates, px, f["date"], 5)
            b5 = forward_return(dates, bpx, f["date"], 5)
            r10 = forward_return(dates, px, f["date"], 10)
            b10 = forward_return(dates, bpx, f["date"], 10)
            if r5 is not None:
                t5_raw.append(r5)
            if r10 is not None:
                t10_raw.append(r10)
            if r5 is not None and b5 is not None:
                t5_ex.append(r5 - b5)
            if r10 is not None and b10 is not None:
                t10_ex.append(r10 - b10)

        summaries.append((year, label, lr - mr, mr, lr, bh, fires))
        print(
            f"{year:<5} {label:<11} {mr:+7.2f}% {lr:+7.2f}% {lr - mr:+7.2f}p {bh:+7.2f}% "
            f"{len(fires):5d} {dirs['long']:5d} {dirs['short']:5d} {no_room:7d} "
            f"{safe_avg([f['base'] for f in fires]):8.2f} {safe_avg([f['effective'] for f in fires]):+8.3f} "
            f"{safe_avg(t5_ex):+8.2f} {safe_avg(t10_ex):+8.2f}"
        )
        print(
            f"  forward_raw: T5={safe_avg(t5_raw):+.2f}% n={len(t5_raw)} "
            f"T10={safe_avg(t10_raw):+.2f}% n={len(t10_raw)} "
            f"excess_n={len(t5_ex)}/{len(t10_ex)}"
        )

        month = defaultdict(float)
        contribs = []
        for a, b in zip(dates, dates[1:]):
            if a not in px or b not in px:
                continue
            delta_w = weights[a] - base[a]
            next_ret = px[b] / px[a] - 1.0
            contribution = delta_w * next_ret * 100.0
            month[a[:7]] += contribution
            if abs(delta_w) > 1e-9:
                contribs.append((contribution, year, label, a, b, delta_w, next_ret * 100.0, base[a], weights[a]))
        for row in sorted(contribs, key=lambda x: x[0])[:6]:
            all_worst.append(row)
        worst_months = sorted(month.items(), key=lambda kv: kv[1])[:3]
        print("  worst_months:", " ".join(f"{m}:{v:+.2f}p" for m, v in worst_months))

    print("\n=== basket summary ===")
    for year in (2023, 2025):
        subset = [s for s in summaries if s[0] == year]
        print(
            f"{year}: edge={safe_avg([s[2] for s in subset]):+.2f}p "
            f"MR={safe_avg([s[3] for s in subset]):+.2f}% latch={safe_avg([s[4] for s in subset]):+.2f}% "
            f"BH={safe_avg([s[5] for s in subset]):+.2f}%"
        )

    print("\n=== worst overlay contribution days (proxy) ===")
    print(f"{'year':<5} {'ind':<11} {'date':<10} {'to':<10} {'contrib':>9} {'dw':>7} {'ret':>8} {'base':>6} {'w':>6}")
    for contribution, year, label, a, b, delta_w, next_ret, base_w, policy_w in sorted(all_worst, key=lambda x: x[0])[:24]:
        print(
            f"{year:<5} {label:<11} {a:<10} {b:<10} {contribution:+8.2f}p "
            f"{delta_w:+7.2f} {next_ret:+7.2f}% {base_w:6.2f} {policy_w:6.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
