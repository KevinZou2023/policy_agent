"""Walk-forward replay for the parameterized policy gate.

This is a zero-LLM evaluator.  It reuses persisted ``daily_decisions`` rows and
tests whether a small, pre-declared policy-gate grid can be selected using only
past data.  The goal is not to find a new best in-sample rule, but to produce a
paper-friendly out-of-sample robustness table:

* fixed rule gate
* walk-forward selected gate
* policy/date/direction placebos
* core ablations
* regime breakdown

The replay is intentionally close-to-close for speed.  It is suitable for grid
selection and robustness screening; exact BacktestEngine confirmation can be
run only on the final selected arms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from bisect import bisect_right
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
from codex_tmp.evaluate_latest5_conditional_booster_leak2_20260704 import LEAK2_PANEL
from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL


BENCH = ev.BENCH
CAP = 0.60
POS_TILT = 0.20
TRADING_DAYS = 252
YEARS = (2023, 2024, 2025)

PANEL_BY_TIMING = {
    "leak0": PIT_PANEL,
    "leak2": LEAK2_PANEL,
    "leak5": ev.PANEL,
}

BASE_CHOICES = {
    "B&H": "B&H",
    "TREND": StrategyChoice.TREND,
    "TREND/MA": StrategyChoice.TREND,
    "MR": StrategyChoice.MEAN_REVERT,
    "DEFENSIVE": StrategyChoice.DEFENSIVE,
    "CASH": StrategyChoice.CASH,
}


@dataclass(frozen=True)
class GateConfig:
    h: int
    lam: float
    market_gate: str
    short_gate: str
    use_cold: bool = True
    use_cell: bool = True
    cap: float = CAP

    @property
    def name(self) -> str:
        cold = "cold" if self.use_cold else "nocold"
        cell = "cell" if self.use_cell else "nocell"
        return f"H{self.h}_l{self.lam:.2f}_{self.market_gate}_{self.short_gate}_{cold}_{cell}"


@dataclass(frozen=True)
class Window:
    train_start: str
    train_end: str
    test_start: str
    test_end: str

    @property
    def label(self) -> str:
        return f"{self.train_start}..{self.train_end} -> {self.test_start}..{self.test_end}"


@dataclass
class Metrics:
    total_return: float | None = None
    annual_return: float | None = None
    maxdd: float | None = None
    vol: float | None = None
    sharpe: float | None = None
    calmar: float | None = None
    avg_weight: float | None = None
    trades: float | None = None
    win_rate: float | None = None
    n_days: int = 0


def parse_date(value: str) -> date:
    return date.fromisoformat(value[:10])


def fmt_date(value: date) -> str:
    return value.isoformat()


def add_months(value: date, months: int) -> date:
    month = value.month - 1 + months
    year = value.year + month // 12
    month = month % 12 + 1
    days = [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28, 31, 30, 31, 30,
            31, 31, 30, 31, 30, 31]
    return date(year, month, min(value.day, days[month - 1]))


def stable_seed(*parts: object) -> int:
    text = "|".join(str(p) for p in parts)
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:12], 16)


def parse_config_name(name: str) -> dict[str, object]:
    parts = name.split("_")
    out: dict[str, object] = {"config": name}
    if len(parts) >= 6:
        out["h"] = int(parts[0][1:])
        out["lambda"] = float(parts[1][1:])
        out["market_gate"] = parts[2]
        out["short_gate"] = parts[3]
        out["use_cold"] = parts[4] == "cold"
        out["use_cell"] = parts[5] == "cell"
    return out


def config_to_dict(config: GateConfig) -> dict[str, object]:
    return {
        "config": config.name,
        "h": config.h,
        "lambda": config.lam,
        "market_gate": config.market_gate,
        "short_gate": config.short_gate,
        "use_cold": config.use_cold,
        "use_cell": config.use_cell,
        "cap": config.cap,
    }


def in_windows(day: str, windows: list[tuple[str, str]] | None) -> bool:
    if windows is None:
        return True
    return any(start <= day <= end for start, end in windows)


def intersect_year_windows(windows: list[tuple[str, str]], year: int) -> list[tuple[str, str]]:
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    out = []
    for a, b in windows:
        lo = max(a, start)
        hi = min(b, end)
        if lo <= hi:
            out.append((lo, hi))
    return out


def pct_return(px: dict[str, float], dates: list[str], day: str, lookback: int) -> float | None:
    return ev.pct_return(px, dates, day, lookback)


def rev7_pass(row: dict, direction: str, item: dict, day: str) -> bool:
    sector_ret = pct_return(item["px"], item["px_dates"], day, 7)
    bench_ret = pct_return(item["bench_px"], item["bench_dates"], day, 7)
    rel = None if sector_ret is None or bench_ret is None else sector_ret - bench_ret
    sector20 = pct_return(item["px"], item["px_dates"], day, 20)
    bench20 = pct_return(item["bench_px"], item["bench_dates"], day, 20)
    rel20 = None if sector20 is None or bench20 is None else sector20 - bench20
    sector_above = ev.above_ma(item["px"], item["px_dates"], day, 20)
    if direction == "long":
        return bool(
            (sector_ret is not None and rel is not None and sector_ret >= 0.0 and rel >= -0.02)
            or (sector_above and rel20 is not None and rel20 >= 0.0)
        )
    return bool(
        (sector_ret is not None and rel is not None and (sector_ret <= 0.0 or rel <= -0.02))
        or (not sector_above)
    )


def regime_label(item: dict, day: str) -> str:
    sector_ret = pct_return(item["px"], item["px_dates"], day, 60)
    bench_ret = pct_return(item["bench_px"], item["bench_dates"], day, 60)
    sector_bull = ev.above_ma(item["px"], item["px_dates"], day, 60) and sector_ret is not None and sector_ret > 0
    bench_bull = ev.above_ma(item["bench_px"], item["bench_dates"], day, 60) and bench_ret is not None and bench_ret > 0
    sector_bear = (not ev.above_ma(item["px"], item["px_dates"], day, 60)) and sector_ret is not None and sector_ret < 0
    bench_bear = (not ev.above_ma(item["bench_px"], item["bench_dates"], day, 60)) and bench_ret is not None and bench_ret < 0
    if sector_bull or bench_bull:
        return "bull"
    if sector_bear or bench_bear:
        return "bear"
    return "sideways"


def accepted_adj(row: dict, *, use_cold: bool) -> float:
    adj = float(row.get("policy_adj") or 0.0)
    if abs(adj) <= 1e-9:
        return 0.0
    if use_cold and ev.parse_bool(row.get("policy_already_priced")):
        return 0.0
    return adj


def same_sign(a: float, b: float) -> bool:
    return (a > 0.0 and b > 0.0) or (a < 0.0 and b < 0.0)


def policy_gate_weights(item: dict, config: GateConfig) -> dict[str, float]:
    hard = 0.0
    hard_remaining = 0
    cash_remaining = 0
    cell = 0.0
    out: dict[str, float] = {}

    for row in item["rows"]:
        day = str(row["trade_date"])[:10]
        base = ev.clip01(float(row.get("base_mr") or 0.0))
        adj = accepted_adj(row, use_cold=config.use_cold)

        if abs(adj) > 1e-9:
            hard = adj
            hard_remaining = config.h
        elif hard_remaining > 0:
            hard_remaining -= 1
        else:
            hard = 0.0

        cell *= config.lam
        if abs(cell) < 1e-5:
            cell = 0.0

        if config.use_cell and abs(adj) > 1e-9:
            direction = "long" if adj > 0 else "short"
            market_ok = config.market_gate == "off" or rev7_pass(row, direction, item, day)
            # A-share tradable main arm treats negative policy as risk-off.  If
            # short_gate is off, keep the historical negative overlay ablation.
            allow_cell_write = adj > 0 or config.short_gate == "off"
            if market_ok and allow_cell_write:
                cell = ev.clip_abs(cell + adj, config.cap)

        overlay = hard
        if config.use_cell and abs(cell) > abs(hard) and same_sign(cell, hard):
            overlay = cell

        target = ev.clip01(base + overlay)

        if adj < -1e-9 and config.short_gate == "cash_H":
            cash_remaining = config.h
        if cash_remaining > 0:
            target = 0.0
            cash_remaining -= 1

        out[day] = target
    return out


def market_only_weights(item: dict, h: int = 10) -> dict[str, float]:
    overlay = 0.0
    remaining = 0
    out: dict[str, float] = {}
    for row in item["rows"]:
        day = str(row["trade_date"])[:10]
        base = ev.clip01(float(row.get("base_mr") or 0.0))
        if rev7_pass(row, "long", item, day):
            overlay = POS_TILT
            remaining = h
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        out[day] = ev.clip01(base + overlay)
    return out


def base_weights(item: dict) -> dict[str, float]:
    return {str(row["trade_date"])[:10]: ev.clip01(float(row.get("base_mr") or 0.0)) for row in item["rows"]}


def effective_weight(sorted_days: list[str], weights: dict[str, float], day: str) -> float:
    idx = bisect_right(sorted_days, day) - 1
    if idx < 0:
        return 0.0
    return float(weights[sorted_days[idx]])


def metrics_from_weights(
    item: dict,
    weights: dict[str, float],
    *,
    windows: list[tuple[str, str]] | None = None,
    regime: str | None = None,
) -> Metrics:
    dates = [d for d in item["px_dates"] if item["start"] <= d <= item["end"] and d in item["px"]]
    if len(dates) < 2:
        return Metrics()
    sorted_weight_days = sorted(weights)
    equity = 1.0
    peak = 1.0
    maxdd = 0.0
    daily_returns: list[float] = []
    exposures: list[float] = []
    trades = 0
    prev_w: float | None = None

    for d0, d1 in zip(dates, dates[1:]):
        if not in_windows(d0, windows):
            continue
        if regime is not None and regime_label(item, d0) != regime:
            continue
        w = effective_weight(sorted_weight_days, weights, d0)
        px0 = item["px"].get(d0)
        px1 = item["px"].get(d1)
        if not px0 or not px1:
            continue
        r = w * (px1 / px0 - 1.0)
        if prev_w is not None and abs(w - prev_w) > 0.03:
            trades += 1
        prev_w = w
        equity *= 1.0 + r
        peak = max(peak, equity)
        maxdd = min(maxdd, equity / peak - 1.0)
        daily_returns.append(r)
        exposures.append(abs(w))

    if not daily_returns:
        return Metrics()

    total = equity - 1.0
    daily_mean = mean(daily_returns)
    daily_vol = pstdev(daily_returns) if len(daily_returns) > 1 else 0.0
    vol = daily_vol * math.sqrt(TRADING_DAYS)
    sharpe = daily_mean / daily_vol * math.sqrt(TRADING_DAYS) if daily_vol > 1e-12 else 0.0
    ann = (1.0 + total) ** (TRADING_DAYS / len(daily_returns)) - 1.0 if total > -1 else -1.0
    calmar = ann / abs(maxdd) if maxdd < -1e-9 else (ann if ann != 0 else 0.0)
    return Metrics(
        total_return=total * 100.0,
        annual_return=ann * 100.0,
        maxdd=maxdd * 100.0,
        vol=vol * 100.0,
        sharpe=sharpe,
        calmar=calmar,
        avg_weight=mean(exposures),
        trades=float(trades),
        win_rate=sum(1 for r in daily_returns if r > 0.0) / len(daily_returns) * 100.0,
        n_days=len(daily_returns),
    )


def average_metrics(metrics: Iterable[Metrics]) -> Metrics:
    ms = [m for m in metrics if m.total_return is not None and m.n_days > 0]
    if not ms:
        return Metrics()

    def avg(attr: str) -> float | None:
        vals = [getattr(m, attr) for m in ms if getattr(m, attr) is not None]
        return mean(vals) if vals else None

    return Metrics(
        total_return=avg("total_return"),
        annual_return=avg("annual_return"),
        maxdd=avg("maxdd"),
        vol=avg("vol"),
        sharpe=avg("sharpe"),
        calmar=avg("calmar"),
        avg_weight=avg("avg_weight"),
        trades=sum(m.trades or 0.0 for m in ms),
        win_rate=avg("win_rate"),
        n_days=sum(m.n_days for m in ms),
    )


def aggregate_panel(
    panel: list[dict],
    weight_fn: Callable[[dict], dict[str, float]],
    *,
    windows: list[tuple[str, str]] | None = None,
    regime: str | None = None,
) -> Metrics:
    return average_metrics(metrics_from_weights(item, weight_fn(item), windows=windows, regime=regime) for item in panel)


def aggregate_by_year(
    panel: list[dict],
    weight_fn: Callable[[dict], dict[str, float]],
    *,
    windows: list[tuple[str, str]] | None = None,
) -> dict[int, Metrics]:
    out: dict[int, Metrics] = {}
    for year in YEARS:
        year_windows = [(f"{year}-01-01", f"{year}-12-31")] if windows is None else intersect_year_windows(windows, year)
        out[year] = aggregate_panel(panel, weight_fn, windows=year_windows)
    return out


def aggregate_regime(
    panel: list[dict],
    weight_fn: Callable[[dict], dict[str, float]],
    *,
    windows: list[tuple[str, str]] | None = None,
) -> dict[str, Metrics]:
    return {r: aggregate_panel(panel, weight_fn, windows=windows, regime=r) for r in ("bull", "bear", "sideways")}


def build_grid(args: argparse.Namespace) -> list[GateConfig]:
    if args.grid_small:
        hs = [10]
        lams = [0.90]
        markets = ["rev7"]
        shorts = ["cash_H"]
    else:
        hs = args.h_values
        lams = args.lambda_values
        markets = args.market_gates
        shorts = args.short_gates
    return [
        GateConfig(h=h, lam=lam, market_gate=market, short_gate=short)
        for h in hs
        for lam in lams
        for market in markets
        for short in shorts
    ]


def fixed_config() -> GateConfig:
    return GateConfig(h=10, lam=0.92, market_gate="rev7", short_gate="cash_H")


def precompute_config_weights(panel: list[dict], grid: list[GateConfig]) -> dict[str, dict[str, dict[str, float]]]:
    cache: dict[str, dict[str, dict[str, float]]] = {}
    for config in grid:
        cache[config.name] = {item["run_id"]: policy_gate_weights(item, config) for item in panel}
    return cache


def score_config(
    panel: list[dict],
    config: GateConfig,
    train_window: tuple[str, str],
    objective: str,
    weight_cache: dict[str, dict[str, dict[str, float]]],
) -> float:
    candidate = aggregate_panel(
        panel,
        lambda item, cfg=config: weight_cache[cfg.name][item["run_id"]],
        windows=[train_window],
    )
    if candidate.total_return is None:
        return float("-inf")
    if objective == "calmar":
        return candidate.calmar if candidate.calmar is not None else float("-inf")
    base = aggregate_panel(panel, base_weights, windows=[train_window])
    if base.total_return is None:
        return float("-inf")
    return candidate.total_return - base.total_return


def generate_windows(panel: list[dict], train_months: int, test_months: int, max_windows: int | None) -> list[Window]:
    all_days = [str(row["trade_date"])[:10] for item in panel for row in item["rows"]]
    first = min(parse_date(d) for d in all_days)
    last = max(parse_date(d) for d in all_days)
    start = add_months(date(first.year, first.month, 1), train_months)
    windows: list[Window] = []
    while start <= last:
        test_end = min(add_months(start, test_months) - timedelta(days=1), last)
        train_start = add_months(start, -train_months)
        train_end = start - timedelta(days=1)
        windows.append(Window(fmt_date(train_start), fmt_date(train_end), fmt_date(start), fmt_date(test_end)))
        if max_windows is not None and len(windows) >= max_windows:
            break
        start = add_months(start, test_months)
    return windows


def walk_forward_weights(
    panel: list[dict],
    grid: list[GateConfig],
    windows: list[Window],
    objective: str,
    weight_cache: dict[str, dict[str, dict[str, float]]],
    *,
    train_panel: list[dict] | None = None,
) -> tuple[dict[str, dict[str, float]], list[dict]]:
    stitched: dict[str, dict[str, float]] = {item["run_id"]: {} for item in panel}
    selections = []
    selector_panel = train_panel if train_panel is not None else panel
    for window in windows:
        train_window = (window.train_start, window.train_end)
        scored = [(score_config(selector_panel, cfg, train_window, objective, weight_cache), cfg) for cfg in grid]
        scored.sort(key=lambda item: (item[0], item[1].name), reverse=True)
        best_score, best_cfg = scored[0]
        test_window = (window.test_start, window.test_end)
        for item in panel:
            weights = weight_cache[best_cfg.name][item["run_id"]]
            for row in item["rows"]:
                day = str(row["trade_date"])[:10]
                if test_window[0] <= day <= test_window[1]:
                    stitched[item["run_id"]][day] = weights[day]
        selections.append({
            "train": f"{window.train_start}..{window.train_end}",
            "test": f"{window.test_start}..{window.test_end}",
            "score": best_score,
            "config": best_cfg.name,
            **config_to_dict(best_cfg),
        })
    return stitched, selections


def placebo_panel(panel: list[dict], mode: str, seed: int) -> list[dict]:
    out = []
    for item in panel:
        rng = random.Random(stable_seed(seed, mode, item["run_id"]))
        rows = [deepcopy(row) for row in item["rows"]]
        if mode == "random_fire":
            events = []
            for row in rows:
                raw = float(row.get("policy_adj") or 0.0)
                if abs(raw) > 1e-9:
                    events.append({
                        "policy_adj": raw,
                        "policy_direction": row.get("policy_direction"),
                        "policy_already_priced": row.get("policy_already_priced"),
                        "policy_expected_horizon": row.get("policy_expected_horizon"),
                    })
                row["policy_adj"] = 0.0
                row["policy_direction"] = "neutral"
                row["policy_already_priced"] = False
            if events:
                targets = rng.sample(range(len(rows)), min(len(events), len(rows)))
                rng.shuffle(events)
                for idx, event in zip(targets, events):
                    rows[idx].update(event)
        elif mode == "direction_shuffle":
            signs = []
            for row in rows:
                raw = float(row.get("policy_adj") or 0.0)
                if abs(raw) > 1e-9:
                    signs.append(1.0 if raw > 0 else -1.0)
            rng.shuffle(signs)
            pos = 0
            for row in rows:
                raw = float(row.get("policy_adj") or 0.0)
                if abs(raw) > 1e-9:
                    sign = signs[pos]
                    pos += 1
                    row["policy_adj"] = sign * abs(raw)
                    row["policy_direction"] = "long" if sign > 0 else "short"
        else:
            raise ValueError(f"unknown placebo mode={mode}")
        out.append({**item, "rows": rows})
    return out


def build_base_panel(original_panel: list[dict], base_name: str) -> list[dict]:
    choice = BASE_CHOICES[base_name]
    out = []
    for item in original_panel:
        dates = [str(row["trade_date"])[:10] for row in item["rows"]]
        if choice == "B&H":
            weights = {d: 1.0 for d in dates}
        elif choice == StrategyChoice.CASH:
            weights = {d: 0.0 for d in dates}
        elif choice == StrategyChoice.MEAN_REVERT:
            weights = {d: ev.clip01(float(row.get("base_mr") or 0.0)) for d, row in zip(dates, item["rows"])}
        else:
            closes = load_closes(item["ticker"], item["end"], calendar_lookback_days=680)
            weights = {}
            for d in dates:
                sub = [(dt, close) for dt, close in closes if dt <= d]
                features = compute_regime_features(sub)
                candidate = run_all_strategies(sub, features).get(choice)
                weights[d] = ev.clip01(candidate.target_position) if candidate is not None else 0.0
        rows = []
        for row in item["rows"]:
            copied = deepcopy(row)
            day = str(copied["trade_date"])[:10]
            copied["base_mr"] = weights[day]
            rows.append(copied)
        out.append({**item, "rows": rows, "base_name": base_name})
    return out


def fmt_num(value: float | None, width: int = 8, digits: int = 2) -> str:
    if value is None:
        return "NA".rjust(width)
    return f"{value:+{width}.{digits}f}"


def fmt_metric(metric: Metrics, attr: str, width: int = 8) -> str:
    return fmt_num(getattr(metric, attr), width=width)


def year_avg(metrics: dict[int, Metrics]) -> float | None:
    vals = [m.total_return for m in metrics.values() if m.total_return is not None]
    return mean(vals) if vals else None


def metric_to_row(prefix: dict[str, object], metric: Metrics) -> dict[str, object]:
    return {
        **prefix,
        "total_return": metric.total_return,
        "annual_return": metric.annual_return,
        "sharpe": metric.sharpe,
        "maxdd": metric.maxdd,
        "vol": metric.vol,
        "calmar": metric.calmar,
        "trades": metric.trades,
        "win_rate": metric.win_rate,
        "avg_weight": metric.avg_weight,
        "n_days": metric.n_days,
    }


def build_metric_rows(
    *,
    timing: str,
    base_name: str,
    experiment: str,
    panel: list[dict],
    arm: str,
    weight_fn: Callable[[dict], dict[str, float]],
    windows: list[tuple[str, str]] | None = None,
    regime: str | None = None,
    extra: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    extra = extra or {}
    for year in YEARS:
        year_windows = [(f"{year}-01-01", f"{year}-12-31")] if windows is None else intersect_year_windows(windows, year)
        metric = aggregate_panel(panel, weight_fn, windows=year_windows, regime=regime)
        rows.append(metric_to_row({
            "timing": timing,
            "base": base_name,
            "experiment": experiment,
            "arm": arm,
            "period": str(year),
            "regime": regime or "all",
            **extra,
        }, metric))
    metric = aggregate_panel(panel, weight_fn, windows=windows, regime=regime)
    rows.append(metric_to_row({
        "timing": timing,
        "base": base_name,
        "experiment": experiment,
        "arm": arm,
        "period": "overall",
        "regime": regime or "all",
        **extra,
    }, metric))
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_arm_table(base_name: str, panel: list[dict], arms: dict[str, Callable[[dict], dict[str, float]]], *,
                    arm_windows: dict[str, list[tuple[str, str]] | None]) -> None:
    print(f"\n=== base={base_name} | total return and risk metrics ===")
    print(
        f"{'arm':<26} {'2023':>8} {'2024':>8} {'2025':>8} {'avg':>8} "
        f"{'exAvg':>8} {'ann':>8} {'sharpe':>8} {'maxDD':>8} {'calmar':>8} {'trades':>7} {'win%':>7} {'avgW':>7}"
    )
    base_by_window: dict[str, dict[int, Metrics]] = {}
    for arm, fn in arms.items():
        windows = arm_windows.get(arm)
        if windows is not None:
            key = "|".join(f"{a}:{b}" for a, b in windows)
        else:
            key = "full"
        if key not in base_by_window:
            base_by_window[key] = aggregate_by_year(panel, base_weights, windows=windows)
        by_year = aggregate_by_year(panel, fn, windows=windows)
        overall = aggregate_panel(panel, fn, windows=windows)
        base_year = base_by_window[key]
        edges = [
            by_year[y].total_return - base_year[y].total_return
            for y in YEARS
            if by_year[y].total_return is not None and base_year[y].total_return is not None
        ]
        edge_avg = mean(edges) if edges else None
        print(
            f"{arm:<26} "
            f"{fmt_metric(by_year[2023], 'total_return')} "
            f"{fmt_metric(by_year[2024], 'total_return')} "
            f"{fmt_metric(by_year[2025], 'total_return')} "
            f"{fmt_num(year_avg(by_year))} "
            f"{fmt_num(edge_avg)} "
            f"{fmt_metric(overall, 'annual_return')} "
            f"{fmt_metric(overall, 'sharpe')} "
            f"{fmt_metric(overall, 'maxdd')} "
            f"{fmt_metric(overall, 'calmar')} "
            f"{fmt_num(overall.trades, width=7, digits=0)} "
            f"{fmt_num(overall.win_rate, width=7)} "
            f"{fmt_num(overall.avg_weight, width=7)}"
        )


def print_regime_table(base_name: str, panel: list[dict], arms: dict[str, Callable[[dict], dict[str, float]]],
                       *, arm_windows: dict[str, list[tuple[str, str]] | None]) -> None:
    keep = [arm for arm in ("base_only", "fixed_policy_gate", "walk_forward_gate") if arm in arms]
    print(f"\n=== base={base_name} | regime total return ===")
    print(f"{'arm':<18} {'bull':>8} {'bear':>8} {'sideways':>9} {'windows':>8}")
    for arm in keep:
        windows = arm_windows.get(arm)
        by_regime = aggregate_regime(panel, arms[arm], windows=windows)
        tag = "OOS" if windows is not None else "full"
        print(
            f"{arm:<18} "
            f"{fmt_metric(by_regime['bull'], 'total_return')} "
            f"{fmt_metric(by_regime['bear'], 'total_return')} "
            f"{fmt_metric(by_regime['sideways'], 'total_return', width=9)} "
            f"{tag:>8}"
        )


def print_selections(base_name: str, selections: list[dict]) -> None:
    print(f"\n=== base={base_name} | walk-forward selected configs ===")
    print(f"{'test':<23} {'train':<23} {'score':>8} config")
    for row in selections:
        print(f"{row['test']:<23} {row['train']:<23} {row['score']:+8.2f} {row['config']}")


def make_arms(fixed: GateConfig, wf_fn: Callable[[dict], dict[str, float]]) -> dict[str, Callable[[dict], dict[str, float]]]:
    return {
        "base_only": base_weights,
        "fixed_policy_gate": lambda item, cfg=fixed: policy_gate_weights(item, cfg),
        "walk_forward_gate": wf_fn,
        "llm_policy_only": lambda item: policy_gate_weights(item, GateConfig(0, 0.90, "off", "off", use_cell=False)),
        "abl_no_temporal_memory": lambda item: policy_gate_weights(item, GateConfig(0, 0.90, "rev7", "cash_H", use_cell=False)),
        "abl_no_market_gate": lambda item: policy_gate_weights(item, GateConfig(10, 0.90, "off", "cash_H")),
        "abl_no_short_cash": lambda item: policy_gate_weights(item, GateConfig(10, 0.90, "rev7", "off")),
        "abl_no_cold_rice": lambda item: policy_gate_weights(item, GateConfig(10, 0.90, "rev7", "cash_H", use_cold=False)),
        "abl_no_cell_accum": lambda item: policy_gate_weights(item, GateConfig(10, 0.90, "rev7", "cash_H", use_cell=False)),
    }


def add_arm_rows(
    rows: list[dict[str, object]],
    *,
    timing: str,
    base: str,
    experiment: str,
    panel: list[dict],
    arms: dict[str, Callable[[dict], dict[str, float]]],
    arm_windows: dict[str, list[tuple[str, str]] | None],
    arm_panel_override: dict[str, list[dict]] | None = None,
    regimes: bool = False,
    extra: dict[str, object] | None = None,
) -> None:
    arm_panel_override = arm_panel_override or {}
    for arm, fn in arms.items():
        run_panel = arm_panel_override.get(arm, panel)
        windows = arm_windows.get(arm)
        rows.extend(build_metric_rows(
            timing=timing,
            base_name=base,
            experiment=experiment,
            panel=run_panel,
            arm=arm,
            weight_fn=fn,
            windows=windows,
            extra=extra,
        ))
        if regimes:
            for regime in ("bull", "bear", "sideways"):
                rows.extend(build_metric_rows(
                    timing=timing,
                    base_name=base,
                    experiment=f"{experiment}_regime",
                    panel=run_panel,
                    arm=arm,
                    weight_fn=fn,
                    windows=windows,
                    regime=regime,
                    extra=extra,
                ))


def summarize_event_returns(event_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, object, object, object, object], list[dict[str, object]]] = defaultdict(list)
    for row in event_rows:
        grouped[(row.get("timing"), row.get("base"), row["group"], row["horizon"], row["return_type"])].append(row)
    out = []
    for (timing, base, group, horizon, return_type), rows in sorted(
        grouped.items(),
        key=lambda x: (str(x[0][1]), str(x[0][2]), int(x[0][3]), str(x[0][4])),
    ):
        vals = [float(r["return_pct"]) for r in rows if r.get("return_pct") is not None]
        if not vals:
            continue
        out.append({
            "timing": timing,
            "base": base,
            "group": group,
            "horizon": horizon,
            "return_type": return_type,
            "mean_return_pct": mean(vals),
            "win_rate": sum(1 for v in vals if v > 0.0) / len(vals) * 100.0,
            "n_events": len(vals),
        })
    return out


def event_study_rows(panel: list[dict], *, timing: str, base_name: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    horizons = [1, 3, 5, 10, 20]
    rows: list[dict[str, object]] = []
    for item in panel:
        px_dates = item["px_dates"]
        bench_dates = item["bench_dates"]
        for row in item["rows"]:
            day = str(row["trade_date"])[:10]
            adj = accepted_adj(row, use_cold=True)
            if abs(adj) <= 1e-9:
                continue
            groups = []
            if adj < 0:
                groups.append("negative_policy")
            elif adj > 0:
                confirmed = rev7_pass(row, "long", item, day)
                groups.append("positive_policy")
                groups.append("positive_confirmed" if confirmed else "positive_unconfirmed")
            if not groups:
                continue
            start_idx = bisect_right(px_dates, day) - 1
            bench_start_idx = bisect_right(bench_dates, day) - 1
            if start_idx < 0 or bench_start_idx < 0:
                continue
            for horizon in horizons:
                end_idx = start_idx + horizon
                bench_end_idx = bench_start_idx + horizon
                if end_idx >= len(px_dates) or bench_end_idx >= len(bench_dates):
                    continue
                d0, d1 = px_dates[start_idx], px_dates[end_idx]
                b0, b1 = bench_dates[bench_start_idx], bench_dates[bench_end_idx]
                if d0 not in item["px"] or d1 not in item["px"] or b0 not in item["bench_px"] or b1 not in item["bench_px"]:
                    continue
                raw_ret = item["px"][d1] / item["px"][d0] - 1.0
                bench_ret = item["bench_px"][b1] / item["bench_px"][b0] - 1.0
                for group in groups:
                    base_payload = {
                        "timing": timing,
                        "base": base_name,
                        "label": item["label"],
                        "ticker": item["ticker"],
                        "run_id": item["run_id"],
                        "event_day": day,
                        "horizon": horizon,
                        "group": group,
                    }
                    rows.append({**base_payload, "return_type": "raw", "return_pct": raw_ret * 100.0})
                    rows.append({**base_payload, "return_type": "excess", "return_pct": (raw_ret - bench_ret) * 100.0})
    return rows, summarize_event_returns(rows)


def try_make_plots(out_dir: Path, selection_rows: list[dict[str, object]], metric_rows: list[dict[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting dependency
        print(f"plot skipped: matplotlib unavailable ({exc})")
        return

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    by_base: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in selection_rows:
        if row.get("fold") not in (None, "all"):
            continue
        by_base[str(row["base"])].append(row)

    for base, rows in by_base.items():
        rows = sorted(rows, key=lambda r: str(r["test"]))
        if not rows:
            continue
        labels = [str(r["test"]).split("..")[0] for r in rows]
        market_map = {"off": 0, "rev7": 1}
        short_map = {"off": 0, "cash_H": 1}
        fig, axes = plt.subplots(4, 1, figsize=(max(8, len(labels) * 1.1), 8), sharex=True)
        axes[0].plot(labels, [float(r["h"]) for r in rows], marker="o")
        axes[0].set_ylabel("H")
        axes[1].plot(labels, [float(r["lambda"]) for r in rows], marker="o")
        axes[1].set_ylabel("lambda")
        axes[2].step(labels, [market_map.get(str(r["market_gate"]), -1) for r in rows], where="mid")
        axes[2].set_ylabel("market")
        axes[2].set_yticks([0, 1], ["off", "rev7"])
        axes[3].step(labels, [short_map.get(str(r["short_gate"]), -1) for r in rows], where="mid")
        axes[3].set_ylabel("short")
        axes[3].set_yticks([0, 1], ["off", "cash_H"])
        axes[3].tick_params(axis="x", rotation=45)
        fig.suptitle(f"Walk-forward selected parameters | {base}")
        fig.tight_layout()
        fig.savefig(plot_dir / f"parameter_trajectory_{base.replace('/', '_').replace('&', 'and')}.png", dpi=160)
        plt.close(fig)

    regime_rows = [
        row for row in metric_rows
        if row.get("experiment") == "main_regime" and row.get("period") == "overall"
        and row.get("arm") in ("base_only", "fixed_policy_gate", "walk_forward_gate")
    ]
    by_base_regime: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in regime_rows:
        by_base_regime[str(row["base"])].append(row)
    for base, rows in by_base_regime.items():
        regimes = ["bull", "bear", "sideways"]
        arms = ["base_only", "fixed_policy_gate", "walk_forward_gate"]
        x = range(len(regimes))
        width = 0.24
        fig, ax = plt.subplots(figsize=(8, 4))
        for idx, arm in enumerate(arms):
            vals = []
            for regime in regimes:
                match = next((r for r in rows if r["arm"] == arm and r["regime"] == regime), None)
                vals.append(float(match["total_return"]) if match and match.get("total_return") not in (None, "") else 0.0)
            ax.bar([v + (idx - 1) * width for v in x], vals, width=width, label=arm)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(list(x), regimes)
        ax.set_ylabel("Total return (%)")
        ax.set_title(f"Regime analysis | {base}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / f"regime_{base.replace('/', '_').replace('&', 'and')}.png", dpi=160)
        plt.close(fig)

    window_rows = [
        row for row in metric_rows
        if row.get("experiment") == "window_sensitivity" and row.get("period") == "overall"
        and row.get("arm") == "walk_forward_gate"
    ]
    if window_rows:
        by_base_window: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in window_rows:
            by_base_window[str(row["base"])].append(row)
        for base, rows in by_base_window.items():
            rows = sorted(rows, key=lambda r: str(r.get("window_spec")))
            labels = [str(r.get("window_spec")) for r in rows]
            vals = [float(r["total_return"]) if r.get("total_return") not in (None, "") else 0.0 for r in rows]
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.bar(labels, vals)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_ylabel("Total return (%)")
            ax.set_title(f"Walk-forward window sensitivity | {base}")
            ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            fig.savefig(plot_dir / f"window_sensitivity_{base.replace('/', '_').replace('&', 'and')}.png", dpi=160)
            plt.close(fig)


def parse_csv(raw: str, cast: Callable[[str], object] = str) -> list:
    return [cast(part.strip()) for part in raw.split(",") if part.strip()]


def parse_window_specs(raw: str) -> list[tuple[int, int]]:
    specs = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        train, test = part.split(":", 1)
        specs.append((int(train), int(test)))
    return specs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", choices=sorted(PANEL_BY_TIMING), default="leak0")
    parser.add_argument("--bases", default="B&H,MR,TREND,DEFENSIVE,CASH")
    parser.add_argument("--train-months", type=int, default=12)
    parser.add_argument("--test-months", type=int, default=3)
    parser.add_argument("--objective", choices=("edge", "calmar"), default="edge")
    parser.add_argument("--h-values", default="5,10,15,20")
    parser.add_argument("--lambda-values", default="0.85,0.90,0.93")
    parser.add_argument("--market-gates", default="off,rev7")
    parser.add_argument("--short-gates", default="off,cash_H")
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--grid-small", action="store_true", help="smoke mode: only H10/lambda0.90/rev7/cash_H")
    parser.add_argument("--no-regime", action="store_true")
    parser.add_argument("--no-selections", action="store_true")
    parser.add_argument("--output-dir", default="codex_tmp/aaai_policy_gate_outputs")
    parser.add_argument("--no-output", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--window-sensitivity", action="store_true")
    parser.add_argument("--window-specs", default="6:3,12:3,18:3,12:1")
    parser.add_argument("--industry-loo", action="store_true")
    parser.add_argument("--event-studies", action="store_true")
    parser.add_argument("--all-experiments", action="store_true", help="run window sensitivity, industry LOO, and event studies")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.h_values = parse_csv(args.h_values, int)
    args.lambda_values = parse_csv(args.lambda_values, float)
    args.market_gates = parse_csv(args.market_gates)
    args.short_gates = parse_csv(args.short_gates)
    args.window_specs = parse_window_specs(args.window_specs)
    if args.all_experiments:
        args.window_sensitivity = True
        args.industry_loo = True
        args.event_studies = True
    bases = parse_csv(args.bases)
    unknown = sorted(set(bases) - set(BASE_CHOICES))
    if unknown:
        raise SystemExit(f"unknown bases: {unknown}; choices={sorted(BASE_CHOICES)}")

    ev.PANEL = PANEL_BY_TIMING[args.timing]
    original_panel = ev.load_panel_rows()
    grid = build_grid(args)
    fixed = fixed_config()
    out_dir = Path(args.output_dir)
    metric_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    event_rows_all: list[dict[str, object]] = []
    event_summary_all: list[dict[str, object]] = []

    print("=== Parameterized Policy Gate walk-forward replay ===")
    print(f"timing={args.timing} bases={bases} grid={len(grid)} objective={args.objective}")
    print(f"train={args.train_months}m test={args.test_months}m zero_llm=True panel=ex-realestate strict_PIT_if_leak0")
    print("note: with the default 12m train window, 2023 is a warm-up/bear stress year; walk_forward OOS starts in 2024.")

    for base in bases:
        print(f"\nbuilding base {base}...", flush=True)
        panel = build_base_panel(original_panel, base)
        windows = generate_windows(panel, args.train_months, args.test_months, args.max_windows)
        oos_windows = [(w.test_start, w.test_end) for w in windows]
        weight_cache = precompute_config_weights(panel, grid)
        stitched, selections = walk_forward_weights(panel, grid, windows, args.objective, weight_cache)

        def wf_fn(item: dict) -> dict[str, float]:
            return stitched[item["run_id"]]

        random_panel = placebo_panel(panel, "random_fire", args.seed)
        direction_panel = placebo_panel(panel, "direction_shuffle", args.seed)

        arms = make_arms(fixed, wf_fn)
        arms.update({
            "random_fire_placebo": lambda item, cfg=fixed: policy_gate_weights(item, cfg),
            "direction_shuffle_placebo": lambda item, cfg=fixed: policy_gate_weights(item, cfg),
            "market_only_placebo": lambda item: market_only_weights(item, h=fixed.h),
        })

        # Placebo arms intentionally use their own panels while preserving the
        # table interface.
        arm_panel_override = {
            "random_fire_placebo": random_panel,
            "direction_shuffle_placebo": direction_panel,
        }
        arm_windows = {arm: None for arm in arms}
        arm_windows["walk_forward_gate"] = oos_windows

        # Print non-placebo and placebo rows in one compact table.
        print(f"\n=== base={base} | total return and risk metrics ===")
        print(
            f"{'arm':<26} {'2023':>8} {'2024':>8} {'2025':>8} {'avg':>8} "
            f"{'exAvg':>8} {'ann':>8} {'sharpe':>8} {'maxDD':>8} {'calmar':>8} {'trades':>7} {'win%':>7} {'avgW':>7}"
        )
        for arm, fn in arms.items():
            run_panel = arm_panel_override.get(arm, panel)
            windows_for_arm = arm_windows.get(arm)
            by_year = aggregate_by_year(run_panel, fn, windows=windows_for_arm)
            overall = aggregate_panel(run_panel, fn, windows=windows_for_arm)
            base_same = aggregate_by_year(run_panel, base_weights, windows=windows_for_arm)
            edges = [
                by_year[y].total_return - base_same[y].total_return
                for y in YEARS
                if by_year[y].total_return is not None and base_same[y].total_return is not None
            ]
            edge_avg = mean(edges) if edges else None
            print(
                f"{arm:<26} "
                f"{fmt_metric(by_year[2023], 'total_return')} "
                f"{fmt_metric(by_year[2024], 'total_return')} "
                f"{fmt_metric(by_year[2025], 'total_return')} "
                f"{fmt_num(year_avg(by_year))} "
                f"{fmt_num(edge_avg)} "
                f"{fmt_metric(overall, 'annual_return')} "
                f"{fmt_metric(overall, 'sharpe')} "
                f"{fmt_metric(overall, 'maxdd')} "
                f"{fmt_metric(overall, 'calmar')} "
                f"{fmt_num(overall.trades, width=7, digits=0)} "
                f"{fmt_num(overall.win_rate, width=7)} "
                f"{fmt_num(overall.avg_weight, width=7)}"
            )

        main_arms = {arm: arms[arm] for arm in ("base_only", "fixed_policy_gate", "walk_forward_gate")}
        placebo_arms = {arm: arms[arm] for arm in ("random_fire_placebo", "direction_shuffle_placebo", "market_only_placebo")}
        ablation_arms = {
            arm: arms[arm] for arm in (
                "base_only",
                "fixed_policy_gate",
                "llm_policy_only",
                "abl_no_temporal_memory",
                "abl_no_market_gate",
                "abl_no_short_cash",
                "abl_no_cold_rice",
                "abl_no_cell_accum",
            )
        }
        add_arm_rows(metric_rows, timing=args.timing, base=base, experiment="main", panel=panel,
                     arms=main_arms, arm_windows=arm_windows, regimes=not args.no_regime)
        add_arm_rows(metric_rows, timing=args.timing, base=base, experiment="placebo", panel=panel,
                     arms=placebo_arms, arm_windows=arm_windows, arm_panel_override=arm_panel_override)
        add_arm_rows(metric_rows, timing=args.timing, base=base, experiment="ablation", panel=panel,
                     arms=ablation_arms, arm_windows=arm_windows)

        for row in selections:
            selection_rows.append({
                "timing": args.timing,
                "base": base,
                "fold": "all",
                "window_spec": f"{args.train_months}:{args.test_months}",
                "objective": args.objective,
                **row,
            })

        if not args.no_selections:
            print_selections(base, selections)
        if not args.no_regime:
            key_arms = {"base_only": base_weights, "fixed_policy_gate": arms["fixed_policy_gate"], "walk_forward_gate": wf_fn}
            key_windows = {"base_only": None, "fixed_policy_gate": None, "walk_forward_gate": oos_windows}
            print_regime_table(base, panel, key_arms, arm_windows=key_windows)

        if args.window_sensitivity:
            print(f"\nwindow sensitivity for {base}...", flush=True)
            for train_months, test_months in args.window_specs:
                sens_windows = generate_windows(panel, train_months, test_months, args.max_windows)
                sens_oos = [(w.test_start, w.test_end) for w in sens_windows]
                sens_stitched, sens_selections = walk_forward_weights(panel, grid, sens_windows, args.objective, weight_cache)

                def sens_wf_fn(item: dict, stitched_weights=sens_stitched) -> dict[str, float]:
                    return stitched_weights[item["run_id"]]

                sens_arms = {
                    "base_only": base_weights,
                    "fixed_policy_gate": arms["fixed_policy_gate"],
                    "walk_forward_gate": sens_wf_fn,
                }
                sens_windows_by_arm = {"base_only": sens_oos, "fixed_policy_gate": sens_oos, "walk_forward_gate": sens_oos}
                add_arm_rows(
                    metric_rows,
                    timing=args.timing,
                    base=base,
                    experiment="window_sensitivity",
                    panel=panel,
                    arms=sens_arms,
                    arm_windows=sens_windows_by_arm,
                    extra={"window_spec": f"{train_months}:{test_months}"},
                )
                for row in sens_selections:
                    selection_rows.append({
                        "timing": args.timing,
                        "base": base,
                        "fold": "window_sensitivity",
                        "window_spec": f"{train_months}:{test_months}",
                        "objective": args.objective,
                        **row,
                    })

        if args.industry_loo:
            print(f"\nindustry leave-one-out for {base}...", flush=True)
            labels = sorted({str(item["label"]) for item in panel})
            for label in labels:
                train_panel = [item for item in panel if str(item["label"]) != label]
                test_panel = [item for item in panel if str(item["label"]) == label]
                loo_stitched, loo_selections = walk_forward_weights(
                    test_panel,
                    grid,
                    windows,
                    args.objective,
                    weight_cache,
                    train_panel=train_panel,
                )

                def loo_wf_fn(item: dict, stitched_weights=loo_stitched) -> dict[str, float]:
                    return stitched_weights[item["run_id"]]

                loo_arms = {
                    "base_only": base_weights,
                    "fixed_policy_gate": arms["fixed_policy_gate"],
                    "walk_forward_gate": loo_wf_fn,
                }
                loo_windows_by_arm = {"base_only": oos_windows, "fixed_policy_gate": oos_windows, "walk_forward_gate": oos_windows}
                add_arm_rows(
                    metric_rows,
                    timing=args.timing,
                    base=base,
                    experiment="industry_loo",
                    panel=test_panel,
                    arms=loo_arms,
                    arm_windows=loo_windows_by_arm,
                    extra={"left_out_industry": label},
                )
                for row in loo_selections:
                    selection_rows.append({
                        "timing": args.timing,
                        "base": base,
                        "fold": "industry_loo",
                        "left_out_industry": label,
                        "window_spec": f"{args.train_months}:{args.test_months}",
                        "objective": args.objective,
                        **row,
                    })

        if args.event_studies:
            details, summary = event_study_rows(panel, timing=args.timing, base_name=base)
            event_rows_all.extend(details)
            event_summary_all.extend(summary)

    if not args.no_output:
        write_csv(out_dir / "metric_results.csv", metric_rows)
        write_csv(out_dir / "parameter_selections.csv", selection_rows)
        if event_rows_all:
            write_csv(out_dir / "event_study_details.csv", event_rows_all)
            write_csv(out_dir / "event_study_summary.csv", event_summary_all)
        write_json(out_dir / "run_metadata.json", {
            "timing": args.timing,
            "bases": bases,
            "objective": args.objective,
            "train_months": args.train_months,
            "test_months": args.test_months,
            "grid": [config_to_dict(cfg) for cfg in grid],
            "fixed_config": config_to_dict(fixed),
            "window_specs": [f"{a}:{b}" for a, b in args.window_specs],
            "strict_pit_if_leak0": args.timing == "leak0",
            "zero_llm": True,
            "panel": "ex-realestate",
            "notes": [
                "Walk-forward test windows only use prior train windows for parameter selection.",
                "Default 12m/3m OOS starts in 2024; 2023 is warm-up/bear stress.",
                "Fast close-to-close replay is for screening and paper robustness tables.",
            ],
        })
        if not args.no_plots:
            try_make_plots(out_dir, selection_rows, metric_rows)
        print(f"\noutputs written to {out_dir.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
