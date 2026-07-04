"""Latest5 + price-state refresh gate, excluding real estate.

Zero-LLM replay.  The judge signal is the persisted latest5 ``policy_adj``.
The experiment changes only latch refresh eligibility:

baseline
    H10 + noPricedRefresh.

price_state
    For a new event/date or direction change, refresh as usual.  For repeated
    same-event same-direction triggers, refresh unless price says the old signal
    is already resolved:

    * long repeat is blocked if sector excess return since the last accepted
      refresh is >= realized_pp or <= -reversal_pp;
    * short repeat is blocked symmetrically.

This tests the proposed hybrid: latest5 remains the input bottleneck; state
tracks repetition; price state decides whether repetition has already been
priced or invalidated.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.strategy_lib import load_closes

H = 10
BENCH = "510300.SH"

EV_ONLY_2023 = ROOT / "codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"
EV_ALL_2023 = ROOT / "codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"
EV_ONLY_MAIN = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"
EV_ALL_MAIN = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"
EV_TOP8 = ROOT / "codex_tmp/policy_2025_all_api_judge/policy_events_2025_all_api_judged_usable_leak5.jsonl"

PANEL = [
    (2023, "auto", "汽车", EV_ONLY_2023, "auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "computer", "计算机", EV_ONLY_2023, "mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "medical", "医药生物", EV_ONLY_2023, "mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "securities", "非银金融", EV_ONLY_2023, "mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "transport", "交通运输", EV_ALL_2023, "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702"),
    (2024, "auto", "汽车", EV_ONLY_MAIN, "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701"),
    (2024, "computer", "计算机", EV_ONLY_MAIN, "mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    (2024, "medical", "医药生物", EV_ONLY_MAIN, "mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    (2024, "securities", "非银金融", EV_ONLY_MAIN, "mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    (2024, "transport", "交通运输", EV_ALL_MAIN, "mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702"),
    (2025, "auto", "汽车", EV_TOP8, "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "computer", "计算机", EV_TOP8, "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "medical", "医药生物", EV_TOP8, "mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "securities", "非银金融", EV_TOP8, "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "transport", "交通运输", EV_TOP8, "mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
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


def ret_pct(ticker: str, start: str, end: str, weights: dict[str, float]) -> float:
    metrics = BacktestEngine(
        strategy=TargetWeightSeries(ts_code=ticker, weights=weights),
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


def event_dates(path: Path, industry: str) -> list[str]:
    out = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("industry") == industry:
                out.add(str(event.get("pub_date"))[:10])
    return sorted(out)


def latest_event_on_or_before(events: list[str], date: str) -> str | None:
    idx = bisect_right(events, date) - 1
    return events[idx] if idx >= 0 else None


def price_at_or_before(px: dict[str, float], sorted_dates: list[str], date: str) -> float | None:
    idx = bisect_right(sorted_dates, date) - 1
    if idx < 0:
        return None
    return px.get(sorted_dates[idx])


def excess_since(
    sector_px: dict[str, float],
    sector_dates: list[str],
    bench_px: dict[str, float],
    bench_dates: list[str],
    start: str,
    end: str,
) -> float | None:
    sa = price_at_or_before(sector_px, sector_dates, start)
    sb = price_at_or_before(sector_px, sector_dates, end)
    ba = price_at_or_before(bench_px, bench_dates, start)
    bb = price_at_or_before(bench_px, bench_dates, end)
    if not sa or not sb:
        return None
    raw = sb / sa - 1.0
    if not ba or not bb:
        return raw * 100.0
    return (raw - (bb / ba - 1.0)) * 100.0


def base_weights(rows: list[dict]) -> dict[str, float]:
    return {str(r["trade_date"])[:10]: clip01(float(r.get("base_mr") or 0.0)) for r in rows}


def latch_weights(
    rows: list[dict],
    events: list[str],
    sector_px: dict[str, float],
    sector_dates: list[str],
    bench_px: dict[str, float],
    bench_dates: list[str],
    *,
    realized_pp: float,
    reversal_pp: float,
    mode: str,
) -> tuple[dict[str, float], dict[str, int]]:
    overlay = 0.0
    remaining = 0
    last_dir: str | None = None
    last_event: str | None = None
    last_refresh_date: str | None = None
    weights = {}
    stats = {"fires": 0, "passed": 0, "blocked_priced": 0, "blocked_price": 0, "repeat": 0}
    for row in rows:
        date = str(row["trade_date"])[:10]
        base = clip01(float(row.get("base_mr") or 0.0))
        adj = float(row.get("policy_adj") or 0.0)
        direction = str(row.get("policy_direction") or "")
        already_priced = bool(row.get("policy_already_priced"))
        event = latest_event_on_or_before(events, date)
        passes = False
        if abs(adj) > 1e-9:
            stats["fires"] += 1
            if already_priced:
                stats["blocked_priced"] += 1
            elif mode == "baseline":
                passes = True
            else:
                repeated = bool(last_refresh_date and last_dir == direction and last_event == event)
                if repeated:
                    stats["repeat"] += 1
                    ex = excess_since(sector_px, sector_dates, bench_px, bench_dates, last_refresh_date, date)
                    resolved = False
                    if ex is not None:
                        if direction == "short":
                            resolved = ex <= -realized_pp or ex >= reversal_pp
                        else:
                            resolved = ex >= realized_pp or ex <= -reversal_pp
                    if resolved:
                        stats["blocked_price"] += 1
                    else:
                        passes = True
                else:
                    passes = True
        if abs(adj) > 1e-9 and passes:
            stats["passed"] += 1
            overlay = adj
            remaining = H
            last_dir = direction
            last_event = event
            last_refresh_date = date
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        weights[date] = clip01(base + overlay)
    return weights, stats


def evaluate(realized_pp: float, reversal_pp: float, mode: str) -> tuple[dict[int, list[float]], list[dict]]:
    by_year: dict[int, list[float]] = defaultdict(list)
    details = []
    bench_cache = {}
    events_cache = {}
    for year, label, industry, evfile, rid in PANEL:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        ticker = str(rows[0]["ticker"])
        dates = [str(r["trade_date"])[:10] for r in rows]
        start, end = dates[0], dates[-1]
        base = base_weights(rows)
        base_ret = ret_pct(ticker, start, end, base)
        sector_pairs = load_closes(ticker, end, 560)
        sector_px = dict(sector_pairs)
        sector_dates = sorted(sector_px)
        if year not in bench_cache:
            bpairs = load_closes(BENCH, f"{year}-12-31", 560)
            bench_cache[year] = (dict(bpairs), sorted(d for d, _ in bpairs))
        bench_px, bench_dates = bench_cache[year]
        evkey = (str(evfile), industry)
        if evkey not in events_cache:
            events_cache[evkey] = event_dates(evfile, industry)
        weights, stats = latch_weights(
            rows,
            events_cache[evkey],
            sector_px,
            sector_dates,
            bench_px,
            bench_dates,
            realized_pp=realized_pp,
            reversal_pp=reversal_pp,
            mode=mode,
        )
        edge = ret_pct(ticker, start, end, weights) - base_ret
        by_year[year].append(edge)
        details.append({"year": year, "label": label, "edge": edge, **stats})
    return by_year, details


def print_result(realized_pp: float, reversal_pp: float, mode: str, verbose: bool = True) -> dict[int, float]:
    by_year, details = evaluate(realized_pp, reversal_pp, mode)
    means = {year: sum(vals) / len(vals) for year, vals in sorted(by_year.items())}
    if verbose:
        print(f"\nmode={mode} realized={realized_pp:g}pp reversal={reversal_pp:g}pp H={H} ex-realestate")
        print(f"{'year':<5} {'ind':<11} {'edge':>8} {'fires':>5} {'pass':>5} {'priced':>6} {'repeat':>6} {'pxblk':>6}")
        for d in details:
            print(
                f"{d['year']:<5} {d['label']:<11} {d['edge']:+7.2f}p "
                f"{d['fires']:5d} {d['passed']:5d} {d['blocked_priced']:6d} {d['repeat']:6d} {d['blocked_price']:6d}"
            )
        print("basket:", " ".join(f"{year}={means[year]:+.2f}pp" for year in sorted(means)))
    return means


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--realized", type=float, default=3.0)
    parser.add_argument("--reversal", type=float, default=2.0)
    parser.add_argument("--scan", action="store_true")
    args = parser.parse_args()

    baseline = print_result(args.realized, args.reversal, "baseline", verbose=True)
    candidate = print_result(args.realized, args.reversal, "price_state", verbose=True)
    print(
        "delta:",
        " ".join(f"{year}={candidate[year] - baseline[year]:+.2f}pp" for year in sorted(candidate)),
    )
    if args.scan:
        rows = []
        for realized in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
            for reversal in (1.0, 1.5, 2.0, 3.0, 4.0):
                means = print_result(realized, reversal, "price_state", verbose=False)
                delta = {year: means[year] - baseline[year] for year in means}
                rows.append((sum(delta.values()) / len(delta), min(delta.values()), realized, reversal, means, delta))
        print("\n=== scan top by average delta ===")
        print(f"{'realized':>8} {'reversal':>8} {'y2023':>8} {'y2024':>8} {'y2025':>8} {'avg_d':>8} {'min_d':>8}")
        for avg_delta, min_delta, realized, reversal, means, delta in sorted(rows, reverse=True)[:20]:
            print(
                f"{realized:8.1f} {reversal:8.1f} "
                f"{means[2023]:+8.2f} {means[2024]:+8.2f} {means[2025]:+8.2f} "
                f"{avg_delta:+8.2f} {min_delta:+8.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
