"""Conditional accum booster on top of latest5 hard latch, excluding real estate.

Zero-LLM replay.  The canonical hard latch H10 remains the fallback.  A separate
accum cell can only replace it when the cell is same-direction and stronger than
the hard overlay.  This tests whether the position-layer LSTM idea improves once
we require continuation quality instead of blindly accumulating every accepted
policy signal.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict, deque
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

PANEL = [
    (2023, "auto", "auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "computer", "mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "medical", "mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "securities", "mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    (2023, "transport", "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702"),
    (2024, "auto", "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701"),
    (2024, "computer", "mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    (2024, "medical", "mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    (2024, "securities", "mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    (2024, "transport", "mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702"),
    (2025, "auto", "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "computer", "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "medical", "mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "securities", "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    (2025, "transport", "mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
]


@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"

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


def clip_abs(value: float, cap: float) -> float:
    return max(-cap, min(cap, float(value)))


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def accepted_adj(row: dict) -> float:
    adj = float(row.get("policy_adj") or 0.0)
    if abs(adj) <= 1e-9:
        return 0.0
    if parse_bool(row.get("policy_already_priced")):
        return 0.0
    return adj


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


def base_weights(rows: list[dict]) -> dict[str, float]:
    return {str(r["trade_date"])[:10]: clip01(float(r.get("base_mr") or 0.0)) for r in rows}


def px_at(px: dict[str, float], dates: list[str], date: str) -> float | None:
    idx = bisect_right(dates, date) - 1
    if idx < 0:
        return None
    return px.get(dates[idx])


def pct_return(px: dict[str, float], dates: list[str], date: str, lookback: int) -> float | None:
    idx = bisect_right(dates, date) - 1
    if idx < lookback:
        return None
    a = px.get(dates[idx - lookback])
    b = px.get(dates[idx])
    if not a or not b:
        return None
    return b / a - 1.0


def above_ma(px: dict[str, float], dates: list[str], date: str, window: int) -> bool:
    idx = bisect_right(dates, date) - 1
    if idx < window - 1:
        return False
    vals = [px[d] for d in dates[idx - window + 1 : idx + 1] if d in px]
    if len(vals) < window:
        return False
    return vals[-1] >= sum(vals) / len(vals)


def same_sign(a: float, b: float) -> bool:
    return (a > 0 and b > 0) or (a < 0 and b < 0)


def regime_pass(row: dict, direction: str, item: dict, date: str, lookback: int, rel_min: float) -> bool:
    sector_ret = pct_return(item["px"], item["px_dates"], date, lookback)
    bench_ret = pct_return(item["bench_px"], item["bench_dates"], date, lookback)
    rel = None if sector_ret is None or bench_ret is None else sector_ret - bench_ret
    sector_above = parse_bool(row.get("regime_above_ma20")) or above_ma(item["px"], item["px_dates"], date, 20)
    bench_ok = above_ma(item["bench_px"], item["bench_dates"], date, 60)
    if direction == "long":
        return bool(sector_above and bench_ok and rel is not None and rel >= rel_min)
    return bool((rel is not None and rel <= -rel_min) or not sector_above)


def booster_weights(
    item: dict,
    *,
    lam: float,
    cap: float,
    gate: str,
    window: int,
    min_prior: int,
    lookback: int,
    rel_min: float,
    long_scale: float,
    short_scale: float,
) -> tuple[dict[str, float], dict[str, float]]:
    hard = 0.0
    remaining = 0
    cell = 0.0
    weights = {}
    accepted_recent = deque()
    stats = {
        "fires": 0,
        "accepted": 0,
        "boosted": 0,
        "long_boost": 0,
        "short_boost": 0,
        "fallback_days": 0,
        "avg_abs_cell": 0.0,
        "clipped_days": 0,
    }
    abs_cells = []
    rows = item["rows"]
    for i, row in enumerate(rows):
        date = str(row["trade_date"])[:10]
        base = clip01(float(row.get("base_mr") or 0.0))
        raw_adj = float(row.get("policy_adj") or 0.0)
        adj = accepted_adj(row)
        if abs(raw_adj) > 1e-9:
            stats["fires"] += 1
        while accepted_recent and accepted_recent[0] < i - window:
            accepted_recent.popleft()
        if abs(adj) > 1e-9:
            stats["accepted"] += 1
            hard = adj
            remaining = H
        elif remaining > 0:
            remaining -= 1
        else:
            hard = 0.0

        cell *= lam
        if abs(cell) < 1e-5:
            cell = 0.0

        if abs(adj) > 1e-9:
            direction = "long" if adj > 0 else "short"
            chain_ok = len(accepted_recent) >= min_prior
            market_ok = regime_pass(row, direction, item, date, lookback, rel_min)
            if gate == "chain":
                ok = chain_ok
            elif gate == "market":
                ok = market_ok
            elif gate == "chain_market":
                ok = chain_ok and market_ok
            elif gate == "chain_or_market":
                ok = chain_ok or market_ok
            elif gate == "bull_year":
                ok = item["year"] != 2023
            else:
                raise ValueError(f"unknown gate={gate}")
            if ok:
                stats["boosted"] += 1
                if adj > 0:
                    stats["long_boost"] += 1
                    cell += long_scale * adj
                else:
                    stats["short_boost"] += 1
                    cell += short_scale * adj
                cell = clip_abs(cell, cap)
            accepted_recent.append(i)

        overlay = hard
        if abs(cell) > abs(hard) and same_sign(cell, hard):
            overlay = cell
        else:
            stats["fallback_days"] += 1
        target = base + overlay
        if target != clip01(target):
            stats["clipped_days"] += 1
        weights[date] = clip01(target)
        abs_cells.append(abs(cell))
    stats["avg_abs_cell"] = sum(abs_cells) / len(abs_cells) if abs_cells else 0.0
    return weights, stats


def hard_latch_weights(rows: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    hard = 0.0
    remaining = 0
    weights = {}
    stats = {"fires": 0, "accepted": 0, "boosted": 0, "long_boost": 0, "short_boost": 0, "fallback_days": 0, "avg_abs_cell": 0.0, "clipped_days": 0}
    for row in rows:
        date = str(row["trade_date"])[:10]
        base = clip01(float(row.get("base_mr") or 0.0))
        raw_adj = float(row.get("policy_adj") or 0.0)
        adj = accepted_adj(row)
        if abs(raw_adj) > 1e-9:
            stats["fires"] += 1
        if abs(adj) > 1e-9:
            stats["accepted"] += 1
            hard = adj
            remaining = H
        elif remaining > 0:
            remaining -= 1
        else:
            hard = 0.0
        target = base + hard
        if target != clip01(target):
            stats["clipped_days"] += 1
        weights[date] = clip01(target)
    return weights, stats


def load_panel_rows() -> list[dict]:
    bench_cache = {}
    out = []
    for year, label, rid in PANEL:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        if not rows:
            raise ValueError(f"No rows for {rid}")
        ticker = str(rows[0]["ticker"])
        dates = [str(r["trade_date"])[:10] for r in rows]
        px_pairs = load_closes(ticker, dates[-1], 560)
        if year not in bench_cache:
            bpairs = load_closes(BENCH, f"{year}-12-31", 560)
            bench_cache[year] = (dict(bpairs), sorted(d for d, _ in bpairs))
        bench_px, bench_dates = bench_cache[year]
        out.append(
            {
                "year": year,
                "label": label,
                "run_id": rid,
                "ticker": ticker,
                "start": dates[0],
                "end": dates[-1],
                "rows": rows,
                "px": dict(px_pairs),
                "px_dates": sorted(d for d, _ in px_pairs),
                "bench_px": bench_px,
                "bench_dates": bench_dates,
                "base_ret": ret_pct(ticker, dates[0], dates[-1], base_weights(rows)),
            }
        )
    return out


def evaluate(panel: list[dict], config: dict) -> dict:
    by_year: dict[int, list[float]] = defaultdict(list)
    details = []
    for item in panel:
        if config["mode"] == "hard":
            weights, stats = hard_latch_weights(item["rows"])
        else:
            weights, stats = booster_weights(item, **{k: v for k, v in config.items() if k != "mode"})
        ret = ret_pct(item["ticker"], item["start"], item["end"], weights)
        edge = ret - item["base_ret"]
        by_year[item["year"]].append(edge)
        details.append({"year": item["year"], "label": item["label"], "edge": edge, **stats})
    means = {year: sum(vals) / len(vals) for year, vals in sorted(by_year.items())}
    return {"config": config, "means": means, "avg": sum(means.values()) / len(means), "details": details}


def label(config: dict) -> str:
    if config["mode"] == "hard":
        return "hard_latch_H10"
    return (
        f"{config['gate']}_l{config['lam']:.2f}_c{config['cap']:.2f}"
        f"_w{config['window']}_p{config['min_prior']}_r{config['rel_min']:.2f}"
        f"_long{config['long_scale']:.2f}"
    )


def print_rows(results: list[dict], baseline: dict, *, title: str) -> None:
    b = baseline["means"]
    print(f"\n=== {title} ===")
    print(f"{'config':<58} {'2023':>8} {'2024':>8} {'2025':>8} {'avg':>8} {'d23':>8} {'d24':>8} {'d25':>8}")
    for r in results:
        m = r["means"]
        print(
            f"{label(r['config']):<58} "
            f"{m[2023]:+8.2f} {m[2024]:+8.2f} {m[2025]:+8.2f} {r['avg']:+8.2f} "
            f"{m[2023]-b[2023]:+8.2f} {m[2024]-b[2024]:+8.2f} {m[2025]-b[2025]:+8.2f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    panel = load_panel_rows()
    configs = [{"mode": "hard"}]
    if args.scan:
        for gate in ("chain", "market", "chain_market", "chain_or_market", "bull_year"):
            for lam in (0.85, 0.90, 0.93):
                for cap in (0.40, 0.50, 0.60):
                    for window in (5, 10, 15):
                        for min_prior in (1, 2):
                            for rel_min in (0.0, 0.02, 0.05):
                                for long_scale in (0.50, 0.75, 1.0):
                                    configs.append(
                                        {
                                            "mode": "booster",
                                            "lam": lam,
                                            "cap": cap,
                                            "gate": gate,
                                            "window": window,
                                            "min_prior": min_prior,
                                            "lookback": 20,
                                            "rel_min": rel_min,
                                            "long_scale": long_scale,
                                            "short_scale": 1.0,
                                        }
                                    )
    else:
        for gate in ("chain", "market", "chain_market", "chain_or_market", "bull_year"):
            configs.append(
                {
                    "mode": "booster",
                    "lam": 0.90,
                    "cap": 0.60,
                    "gate": gate,
                    "window": 10,
                    "min_prior": 1,
                    "lookback": 20,
                    "rel_min": 0.0,
                    "long_scale": 1.0,
                    "short_scale": 1.0,
                }
            )
    results = [evaluate(panel, config) for config in configs]
    baseline = results[0]
    print_rows(results[:6], baseline, title="default conditional booster")

    if args.scan:
        scanned = results[1:]
        ranked = sorted(scanned, key=lambda r: (r["avg"], r["means"][2023]), reverse=True)
        print_rows(ranked[: args.top], baseline, title=f"top {args.top} by average")
        viable = [r for r in scanned if r["means"][2023] >= baseline["means"][2023] - 1e-9]
        ranked_viable = sorted(viable, key=lambda r: (r["avg"], r["means"][2024], r["means"][2025]), reverse=True)
        print_rows(ranked_viable[: args.top], baseline, title=f"top {args.top} with 2023 >= baseline")
        robust = [
            r
            for r in scanned
            if r["means"][2023] >= baseline["means"][2023] - 0.25
            and r["means"][2024] >= baseline["means"][2024]
            and r["means"][2025] >= baseline["means"][2025]
        ]
        ranked_robust = sorted(robust, key=lambda r: (r["avg"], r["means"][2023]), reverse=True)
        print_rows(ranked_robust[: args.top], baseline, title=f"top {args.top} with 2024/25 >= baseline and 2023 drawdown <=0.25pp")

    if args.detail:
        best = max(results[1:], key=lambda r: r["avg"])
        for r in (baseline, best):
            print(f"\n=== detail {label(r['config'])} ===")
            print(f"{'year':<5} {'ind':<11} {'edge':>8} {'fires':>5} {'acc':>5} {'boost':>5} {'long':>5} {'short':>5} {'fallback':>8}")
            for d in r["details"]:
                print(
                    f"{d['year']:<5} {d['label']:<11} {d['edge']:+7.2f}p "
                    f"{int(d['fires']):5d} {int(d['accepted']):5d} {int(d['boosted']):5d} "
                    f"{int(d['long_boost']):5d} {int(d['short_boost']):5d} {int(d['fallback_days']):8d}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
