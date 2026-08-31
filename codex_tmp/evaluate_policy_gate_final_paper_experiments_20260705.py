"""Final paper experiments for the parameterized policy gate.

This script is intentionally zero-LLM.  It imports the current walk-forward
replay utilities, reuses persisted ``daily_decisions`` rows, and writes the
last set of paper diagnostics:

* 2024-2025 OOS block-bootstrap tests on daily basket returns
* 2024-train -> 2025-test annual OOS calibration
* 2023H2 MR failure-case gate variants
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codex_tmp.evaluate_policy_gate_walkforward_20260705 as wf
import codex_tmp.evaluate_policy_gate_execution_audit_20260705 as audit
import codex_tmp.evaluate_policy_gate_execution_walkforward_select_20260706 as exec_wf


BASES = ["B&H", "MR", "TREND", "DEFENSIVE", "CASH"]
STRICT_OOS_WINDOWS = [("2024-01-01", "2025-12-31")]
YEAR_2025_WINDOW = [("2025-01-01", "2025-12-31")]
H2_2023_WINDOW = [("2023-07-01", "2023-12-31")]
EXEC_WF_SELECT_DIR = ROOT / "codex_tmp" / "aaai_policy_gate_execution_wf_select"


def full_grid() -> list[wf.GateConfig]:
    return [
        wf.GateConfig(h=h, lam=lam, market_gate=market, short_gate=short)
        for h in [5, 10, 15, 20]
        for lam in [0.85, 0.90, 0.93]
        for market in ["off", "rev7"]
        for short in ["off", "cash_H"]
    ]


def clean_float(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def metric_row(prefix: dict[str, object], metric: wf.Metrics) -> dict[str, object]:
    return {
        **prefix,
        "total_return": clean_float(metric.total_return),
        "annual_return": clean_float(metric.annual_return),
        "sharpe": clean_float(metric.sharpe),
        "maxdd": clean_float(metric.maxdd),
        "vol": clean_float(metric.vol),
        "calmar": clean_float(metric.calmar),
        "trades": clean_float(metric.trades),
        "win_rate": clean_float(metric.win_rate),
        "avg_weight": clean_float(metric.avg_weight),
        "n_days": metric.n_days,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    wf.write_csv(path, rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    wf.write_json(path, payload)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def in_windows(day: str, windows: list[tuple[str, str]]) -> bool:
    return any(a <= day <= b for a, b in windows)


def daily_returns_for_item(item: dict, weights: dict[str, float], windows: list[tuple[str, str]]) -> dict[str, float]:
    dates = [d for d in item["px_dates"] if item["start"] <= d <= item["end"] and d in item["px"]]
    weight_days = sorted(weights)
    out: dict[str, float] = {}
    for d0, d1 in zip(dates, dates[1:]):
        if not in_windows(d0, windows):
            continue
        idx = bisect_right(weight_days, d0) - 1
        if idx < 0:
            continue
        px0 = item["px"].get(d0)
        px1 = item["px"].get(d1)
        if not px0 or not px1:
            continue
        w = float(weights[weight_days[idx]])
        out[d0] = w * (px1 / px0 - 1.0)
    return out


def panel_daily_returns(
    panel: list[dict],
    weight_fn: Callable[[dict], dict[str, float]],
    windows: list[tuple[str, str]],
) -> list[tuple[str, float]]:
    by_day: dict[str, list[float]] = defaultdict(list)
    for item in panel:
        weights = weight_fn(item)
        for day, ret in daily_returns_for_item(item, weights, windows).items():
            by_day[day].append(ret)
    return [(day, mean(vals)) for day, vals in sorted(by_day.items()) if vals]


def strategy_horizon_return(item: dict, weights: dict[str, float], event_day: str, horizon: int) -> float | None:
    px_dates = [d for d in item["px_dates"] if item["start"] <= d <= item["end"] and d in item["px"]]
    start_idx = bisect_right(px_dates, event_day) - 1
    if start_idx < 0 or start_idx + horizon >= len(px_dates):
        return None
    weight_days = sorted(weights)
    equity = 1.0
    for idx in range(start_idx, start_idx + horizon):
        d0 = px_dates[idx]
        d1 = px_dates[idx + 1]
        widx = bisect_right(weight_days, d0) - 1
        if widx < 0:
            return None
        px0 = item["px"].get(d0)
        px1 = item["px"].get(d1)
        if not px0 or not px1:
            return None
        equity *= 1.0 + float(weights[weight_days[widx]]) * (px1 / px0 - 1.0)
    return equity - 1.0


def selected_policy_trigger_days(
    item: dict,
    left_weights: dict[str, float],
    base_weights_map: dict[str, float],
    windows: list[tuple[str, str]],
) -> list[str]:
    left_days = sorted(left_weights)
    base_days = sorted(base_weights_map)
    out: list[str] = []
    for row in item["rows"]:
        day = str(row["trade_date"])[:10]
        if not in_windows(day, windows):
            continue
        adj = wf.accepted_adj(row, use_cold=True)
        if abs(adj) <= 1e-9:
            continue
        lidx = bisect_right(left_days, day) - 1
        bidx = bisect_right(base_days, day) - 1
        if lidx < 0 or bidx < 0:
            continue
        if abs(float(left_weights[left_days[lidx]]) - float(base_weights_map[base_days[bidx]])) > 0.03:
            out.append(day)
    return out


def compound_return(series: list[tuple[str, float]]) -> float:
    equity = 1.0
    for _, ret in series:
        equity *= 1.0 + ret
    return (equity - 1.0) * 100.0


def block_bootstrap_mean(
    values: list[float],
    *,
    block_size: int,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    n = len(values)
    if n == 0:
        return {
            "mean_diff_daily_bps": None,
            "mean_diff_ann_pct": None,
            "ci_low_ann_pct": None,
            "ci_high_ann_pct": None,
            "p_value": None,
            "significant": False,
            "n_days": 0,
        }

    rng = random.Random(seed)
    starts = list(range(max(1, n - block_size + 1)))
    boot_stats: list[float] = []
    for _ in range(iterations):
        sample: list[float] = []
        while len(sample) < n:
            start = rng.choice(starts)
            sample.extend(values[start:start + block_size])
        sample = sample[:n]
        boot_stats.append(mean(sample) * wf.TRADING_DAYS * 100.0)

    boot_stats.sort()
    observed = mean(values) * wf.TRADING_DAYS * 100.0
    low_idx = int(0.025 * iterations)
    high_idx = min(iterations - 1, int(0.975 * iterations))
    le_zero = sum(1 for v in boot_stats if v <= 0.0) / iterations
    ge_zero = sum(1 for v in boot_stats if v >= 0.0) / iterations
    p_value = min(1.0, 2.0 * min(le_zero, ge_zero))
    ci_low = boot_stats[low_idx]
    ci_high = boot_stats[high_idx]
    return {
        "mean_diff_daily_bps": mean(values) * 10000.0,
        "mean_diff_ann_pct": observed,
        "ci_low_ann_pct": ci_low,
        "ci_high_ann_pct": ci_high,
        "p_value": p_value,
        "significant": ci_low > 0.0 or ci_high < 0.0,
        "n_days": n,
    }


def iid_bootstrap_mean(
    values: list[float],
    *,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    n = len(values)
    if n == 0:
        return {
            "mean_event_diff_pp": None,
            "ci_low_pp": None,
            "ci_high_pp": None,
            "p_value": None,
            "significant": False,
            "n_events": 0,
        }
    rng = random.Random(seed)
    boot_stats: list[float] = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        boot_stats.append(mean(sample))
    boot_stats.sort()
    low_idx = int(0.025 * iterations)
    high_idx = min(iterations - 1, int(0.975 * iterations))
    le_zero = sum(1 for v in boot_stats if v <= 0.0) / iterations
    ge_zero = sum(1 for v in boot_stats if v >= 0.0) / iterations
    p_value = min(1.0, 2.0 * min(le_zero, ge_zero))
    ci_low = boot_stats[low_idx]
    ci_high = boot_stats[high_idx]
    return {
        "mean_event_diff_pp": mean(values),
        "ci_low_pp": ci_low,
        "ci_high_pp": ci_high,
        "p_value": p_value,
        "significant": ci_low > 0.0 or ci_high < 0.0,
        "n_events": n,
    }


def build_default_walk_forward(
    panel: list[dict],
    grid: list[wf.GateConfig],
    cache: dict[str, dict[str, dict[str, float]]],
) -> tuple[dict[str, dict[str, float]], list[dict]]:
    windows = wf.generate_windows(panel, 12, 3, None)
    return wf.walk_forward_weights(panel, grid, windows, "edge", cache)


def config_from_selection_row(row: dict[str, str]) -> wf.GateConfig:
    return wf.GateConfig(
        h=int(row["h"]),
        lam=float(row["lambda"]),
        market_gate=str(row["market_gate"]),
        short_gate=str(row["short_gate"]),
        use_cold=parse_bool(row.get("use_cold", True)),
        use_cell=parse_bool(row.get("use_cell", True)),
        cap=float(row.get("cap") or 0.6),
    )


def execution_selected_weights_from_csv(
    panel: list[dict],
    base: str,
    selection_csv: Path,
) -> dict[str, dict[str, float]]:
    rows = [
        row for row in read_csv(selection_csv)
        if row.get("base") == base and row.get("selection_method") == "execution_train"
    ]
    if not rows:
        raise ValueError(f"no execution-selected rows for base={base} in {selection_csv}")

    config_weights: dict[str, dict[str, dict[str, float]]] = {}
    stitched: dict[str, dict[str, float]] = {item["run_id"]: {} for item in panel}
    for row in rows:
        config = config_from_selection_row(row)
        if config.name not in config_weights:
            config_weights[config.name] = {item["run_id"]: wf.policy_gate_weights(item, config) for item in panel}
        test_start, test_end = str(row["test"]).split("..", 1)
        for item in panel:
            weights = config_weights[config.name][item["run_id"]]
            for decision_row in item["rows"]:
                day = str(decision_row["trade_date"])[:10]
                if test_start <= day <= test_end:
                    stitched[item["run_id"]][day] = weights[day]
    return stitched


def select_config_for_window(
    panel: list[dict],
    grid: list[wf.GateConfig],
    cache: dict[str, dict[str, dict[str, float]]],
    train_window: tuple[str, str],
) -> tuple[wf.GateConfig, float]:
    scored = [(wf.score_config(panel, cfg, train_window, "edge", cache), cfg) for cfg in grid]
    scored.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    score, config = scored[0]
    return config, score


def make_panel_context(original_panel: list[dict], base: str, grid: list[wf.GateConfig]) -> dict[str, object]:
    panel = wf.build_base_panel(original_panel, base)
    cache = wf.precompute_config_weights(panel, grid)
    stitched, selections = build_default_walk_forward(panel, grid, cache)
    fixed = wf.fixed_config()
    return {
        "base": base,
        "panel": panel,
        "cache": cache,
        "stitched": stitched,
        "selections": selections,
        "fixed": fixed,
    }


def bootstrap_experiment(contexts: list[dict[str, object]], *, iterations: int, seed: int) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, object]] = []
    daily_rows: list[dict[str, object]] = []
    comparisons = [
        ("walk_forward_gate", "base_only"),
        ("fixed_policy_gate", "base_only"),
        ("walk_forward_gate", "fixed_policy_gate"),
    ]

    for ctx in contexts:
        base = str(ctx["base"])
        panel = ctx["panel"]
        stitched = ctx["stitched"]
        fixed = ctx["fixed"]
        arms = {
            "base_only": wf.base_weights,
            "fixed_policy_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
            "walk_forward_gate": lambda item, st=stitched: st[item["run_id"]],
        }
        series_by_arm = {
            arm: panel_daily_returns(panel, fn, STRICT_OOS_WINDOWS)
            for arm, fn in arms.items()
        }
        for arm, series in series_by_arm.items():
            for day, ret in series:
                daily_rows.append({"base": base, "arm": arm, "date": day, "daily_return": ret})

        dict_by_arm = {arm: dict(series) for arm, series in series_by_arm.items()}
        totals = {arm: compound_return(series) for arm, series in series_by_arm.items()}
        for left, right in comparisons:
            common_days = sorted(set(dict_by_arm[left]) & set(dict_by_arm[right]))
            diffs = [dict_by_arm[left][day] - dict_by_arm[right][day] for day in common_days]
            for block in [5, 10]:
                stats = block_bootstrap_mean(
                    diffs,
                    block_size=block,
                    iterations=iterations,
                    seed=wf.stable_seed(seed, "bootstrap", base, left, right, block),
                )
                rows.append({
                    "base": base,
                    "comparison": f"{left}-{right}",
                    "left": left,
                    "right": right,
                    "block_size": block,
                    "iterations": iterations,
                    "total_return_left": totals[left],
                    "total_return_right": totals[right],
                    "total_return_diff_pp": totals[left] - totals[right],
                    **stats,
                })
    return rows, daily_rows


def event_level_bootstrap_experiment(
    contexts: list[dict[str, object]],
    *,
    iterations: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    comparisons = [
        ("walk_forward_gate", "base_only"),
        ("fixed_policy_gate", "base_only"),
        ("walk_forward_gate", "fixed_policy_gate"),
    ]
    horizons = [5, 10, 20]

    for ctx in contexts:
        base = str(ctx["base"])
        panel = ctx["panel"]
        stitched = ctx["stitched"]
        fixed = ctx["fixed"]
        arms = {
            "base_only": wf.base_weights,
            "fixed_policy_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
            "walk_forward_gate": lambda item, st=stitched: st[item["run_id"]],
        }

        weights_by_arm = {
            arm: {item["run_id"]: fn(item) for item in panel}
            for arm, fn in arms.items()
        }

        for left, right in comparisons:
            event_edges_by_horizon: dict[int, list[float]] = {h: [] for h in horizons}
            event_return_left: dict[int, list[float]] = {h: [] for h in horizons}
            event_return_right: dict[int, list[float]] = {h: [] for h in horizons}
            n_selected_events = 0
            for item in panel:
                left_w = weights_by_arm[left][item["run_id"]]
                right_w = weights_by_arm[right][item["run_id"]]
                base_w = weights_by_arm["base_only"][item["run_id"]]
                trigger_days = selected_policy_trigger_days(item, left_w, base_w, STRICT_OOS_WINDOWS)
                n_selected_events += len(trigger_days)
                for day in trigger_days:
                    for horizon in horizons:
                        left_ret = strategy_horizon_return(item, left_w, day, horizon)
                        right_ret = strategy_horizon_return(item, right_w, day, horizon)
                        if left_ret is None or right_ret is None:
                            continue
                        edge_pp = (left_ret - right_ret) * 100.0
                        event_edges_by_horizon[horizon].append(edge_pp)
                        event_return_left[horizon].append(left_ret * 100.0)
                        event_return_right[horizon].append(right_ret * 100.0)
                        detail_rows.append({
                            "base": base,
                            "comparison": f"{left}-{right}",
                            "left": left,
                            "right": right,
                            "run_id": item["run_id"],
                            "label": item["label"],
                            "ticker": item["ticker"],
                            "event_day": day,
                            "horizon": horizon,
                            "left_return_pct": left_ret * 100.0,
                            "right_return_pct": right_ret * 100.0,
                            "event_edge_pp": edge_pp,
                        })

            for horizon in horizons:
                values = event_edges_by_horizon[horizon]
                stats = iid_bootstrap_mean(
                    values,
                    iterations=iterations,
                    seed=wf.stable_seed(seed, "event_bootstrap", base, left, right, horizon),
                )
                rows.append({
                    "base": base,
                    "comparison": f"{left}-{right}",
                    "left": left,
                    "right": right,
                    "horizon": horizon,
                    "iterations": iterations,
                    "selector": "left_arm_policy_trigger_with_abs_delta_weight_gt_0.03",
                    "selected_trigger_events_raw": n_selected_events,
                    "mean_left_event_return_pct": mean(event_return_left[horizon]) if event_return_left[horizon] else None,
                    "mean_right_event_return_pct": mean(event_return_right[horizon]) if event_return_right[horizon] else None,
                    **stats,
                })
    return rows, detail_rows


def top_day_removal_experiment(contexts: list[dict[str, object]]) -> tuple[list[dict], list[dict]]:
    summary_rows: list[dict[str, object]] = []
    removed_rows: list[dict[str, object]] = []
    comparisons = [
        ("walk_forward_gate", "base_only"),
        ("fixed_policy_gate", "base_only"),
        ("walk_forward_gate", "fixed_policy_gate"),
    ]
    remove_ns = [0, 1, 3, 5, 10]

    for ctx in contexts:
        base = str(ctx["base"])
        panel = ctx["panel"]
        stitched = ctx["stitched"]
        fixed = ctx["fixed"]
        arms = {
            "base_only": wf.base_weights,
            "fixed_policy_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
            "walk_forward_gate": lambda item, st=stitched: st[item["run_id"]],
        }
        series_by_arm = {
            arm: dict(panel_daily_returns(panel, fn, STRICT_OOS_WINDOWS))
            for arm, fn in arms.items()
        }
        for left, right in comparisons:
            common_days = sorted(set(series_by_arm[left]) & set(series_by_arm[right]))
            day_edges = [
                {
                    "date": day,
                    "left_daily_return": series_by_arm[left][day],
                    "right_daily_return": series_by_arm[right][day],
                    "edge_daily_return": series_by_arm[left][day] - series_by_arm[right][day],
                }
                for day in common_days
            ]
            ranked = sorted(day_edges, key=lambda r: r["edge_daily_return"], reverse=True)
            original_left_total = compound_return([(r["date"], r["left_daily_return"]) for r in day_edges])
            original_right_total = compound_return([(r["date"], r["right_daily_return"]) for r in day_edges])
            original_diff = original_left_total - original_right_total
            for remove_n in remove_ns:
                removed = ranked[:remove_n]
                removed_dates = {r["date"] for r in removed}
                kept = [r for r in day_edges if r["date"] not in removed_dates]
                left_total = compound_return([(r["date"], r["left_daily_return"]) for r in kept])
                right_total = compound_return([(r["date"], r["right_daily_return"]) for r in kept])
                summary_rows.append({
                    "base": base,
                    "comparison": f"{left}-{right}",
                    "left": left,
                    "right": right,
                    "removed_top_n_days": remove_n,
                    "n_days_kept": len(kept),
                    "left_total_return_pct": left_total,
                    "right_total_return_pct": right_total,
                    "total_return_diff_pp": left_total - right_total,
                    "original_total_return_diff_pp": original_diff,
                    "edge_retained_pct": ((left_total - right_total) / original_diff * 100.0) if abs(original_diff) > 1e-12 else None,
                    "removed_edge_sum_pp": sum(r["edge_daily_return"] for r in removed) * 100.0,
                })
                for rank, row in enumerate(removed, start=1):
                    removed_rows.append({
                        "base": base,
                        "comparison": f"{left}-{right}",
                        "removed_top_n_days": remove_n,
                        "rank": rank,
                        "date": row["date"],
                        "left_daily_return_pct": row["left_daily_return"] * 100.0,
                        "right_daily_return_pct": row["right_daily_return"] * 100.0,
                        "edge_daily_return_pp": row["edge_daily_return"] * 100.0,
                    })
    return summary_rows, removed_rows


def backtestengine_daily_returns(item: dict, weights: dict[str, float], *, slippage_bps: float) -> dict[str, float]:
    result = audit.run_engine_result(item, weights, slippage_bps=slippage_bps)
    if result.status != "completed":
        return {}
    out: dict[str, float] = {}
    points = result.equity_curve
    for prev, cur in zip(points, points[1:]):
        prev_equity = float(prev.get("equity") or 0.0)
        cur_equity = float(cur.get("equity") or 0.0)
        day = str(cur.get("date") or "")
        if prev_equity <= 0 or not in_windows(day, STRICT_OOS_WINDOWS):
            continue
        out[day] = cur_equity / prev_equity - 1.0
    return out


def panel_backtestengine_daily_returns(
    panel: list[dict],
    weight_fn: Callable[[dict], dict[str, float]],
    *,
    slippage_bps: float,
) -> list[tuple[str, float]]:
    by_day: dict[str, list[float]] = defaultdict(list)
    oos_panel = [item for item in panel if int(item["year"]) in {2024, 2025}]
    for item in oos_panel:
        weights = weight_fn(item)
        for day, ret in backtestengine_daily_returns(item, weights, slippage_bps=slippage_bps).items():
            by_day[day].append(ret)
    return [(day, mean(vals)) for day, vals in sorted(by_day.items()) if vals]


def top_day_removal_backtestengine_experiment(
    original_panel: list[dict],
    bases: list[str],
    *,
    selection_csv: Path,
    slippage_bps: float,
) -> tuple[list[dict], list[dict]]:
    summary_rows: list[dict[str, object]] = []
    removed_rows: list[dict[str, object]] = []
    comparisons = [
        ("walk_forward_gate_execution_selected", "base_only"),
        ("fixed_policy_gate", "base_only"),
        ("walk_forward_gate_execution_selected", "fixed_policy_gate"),
    ]
    remove_ns = [0, 1, 3, 5, 10]

    for base in bases:
        print(f"  BacktestEngine top-day removal | base={base}", flush=True)
        panel = wf.build_base_panel(original_panel, base)
        exec_stitched = execution_selected_weights_from_csv(panel, base, selection_csv)
        fixed = wf.fixed_config()
        arms = {
            "base_only": wf.base_weights,
            "fixed_policy_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
            "walk_forward_gate_execution_selected": lambda item, st=exec_stitched: st[item["run_id"]],
        }
        oos_panel = [item for item in panel if int(item["year"]) in {2024, 2025}]
        item_returns_by_arm: dict[str, dict[str, dict[str, float]]] = {}
        series_by_arm: dict[str, dict[str, float]] = {}
        for arm, fn in arms.items():
            by_day: dict[str, list[float]] = defaultdict(list)
            item_returns_by_arm[arm] = {}
            for item in oos_panel:
                daily = backtestengine_daily_returns(item, fn(item), slippage_bps=slippage_bps)
                item_returns_by_arm[arm][item["run_id"]] = daily
                for day, ret in daily.items():
                    by_day[day].append(ret)
            series_by_arm[arm] = {day: mean(vals) for day, vals in by_day.items() if vals}

        def avg_sector_year_total(arm: str, run_ids: list[str], removed_dates: set[str]) -> float | None:
            totals: list[float] = []
            for run_id in run_ids:
                daily = item_returns_by_arm[arm].get(run_id, {})
                kept = sorted((day, ret) for day, ret in daily.items() if day not in removed_dates)
                if kept:
                    totals.append(compound_return(kept))
            return mean(totals) if totals else None

        for left, right in comparisons:
            common_days = sorted(set(series_by_arm[left]) & set(series_by_arm[right]))
            common_run_ids = sorted(set(item_returns_by_arm[left]) & set(item_returns_by_arm[right]))
            day_edges = [
                {
                    "date": day,
                    "left_daily_return": series_by_arm[left][day],
                    "right_daily_return": series_by_arm[right][day],
                    "edge_daily_return": series_by_arm[left][day] - series_by_arm[right][day],
                }
                for day in common_days
            ]
            ranked = sorted(day_edges, key=lambda r: r["edge_daily_return"], reverse=True)
            original_left_total = avg_sector_year_total(left, common_run_ids, set())
            original_right_total = avg_sector_year_total(right, common_run_ids, set())
            if original_left_total is None or original_right_total is None:
                continue
            original_diff = original_left_total - original_right_total
            for remove_n in remove_ns:
                removed = ranked[:remove_n]
                removed_dates = {r["date"] for r in removed}
                left_total = avg_sector_year_total(left, common_run_ids, removed_dates)
                right_total = avg_sector_year_total(right, common_run_ids, removed_dates)
                if left_total is None or right_total is None:
                    continue
                summary_rows.append({
                    "base": base,
                    "comparison": f"{left}-{right}",
                    "left": left,
                    "right": right,
                    "execution": "BacktestEngine_next_open_ETF_COSTS",
                    "selection_method": "execution_train",
                    "aggregation": "avg_sector_year_total_return_after_calendar_day_removal",
                    "ranking_basis": "mean_calendar_day_edge_across_sector_year_equity_curves",
                    "slippage_bps": slippage_bps,
                    "removed_top_n_days": remove_n,
                    "n_days_kept": len([day for day in common_days if day not in removed_dates]),
                    "sector_year_count": len(common_run_ids),
                    "left_total_return_pct": left_total,
                    "right_total_return_pct": right_total,
                    "total_return_diff_pp": left_total - right_total,
                    "original_total_return_diff_pp": original_diff,
                    "edge_retained_pct": ((left_total - right_total) / original_diff * 100.0) if abs(original_diff) > 1e-12 else None,
                    "removed_edge_sum_pp": sum(r["edge_daily_return"] for r in removed) * 100.0,
                })
                for rank, row in enumerate(removed, start=1):
                    removed_rows.append({
                        "base": base,
                        "comparison": f"{left}-{right}",
                        "left": left,
                        "right": right,
                        "execution": "BacktestEngine_next_open_ETF_COSTS",
                        "selection_method": "execution_train",
                        "slippage_bps": slippage_bps,
                        "removed_top_n_days": remove_n,
                        "rank": rank,
                        "date": row["date"],
                        "left_daily_return_pct": row["left_daily_return"] * 100.0,
                        "right_daily_return_pct": row["right_daily_return"] * 100.0,
                        "edge_daily_return_pp": row["edge_daily_return"] * 100.0,
                    })
    return summary_rows, removed_rows


def compound_return_values(values: list[float]) -> float:
    equity = 1.0
    for ret in values:
        equity *= 1.0 + ret
    return (equity - 1.0) * 100.0


def aligned_oos_daily_returns(
    left_daily: dict[str, float],
    right_daily: dict[str, float],
) -> tuple[list[str], list[float], list[float]]:
    days = sorted(
        day for day in set(left_daily).intersection(right_daily)
        if in_windows(day, STRICT_OOS_WINDOWS)
    )
    return days, [left_daily[day] for day in days], [right_daily[day] for day in days]


def event_response_backtestengine_experiment(
    original_panel: list[dict],
    bases: list[str],
    *,
    selection_csv: Path,
    slippage_bps: float,
    max_horizon: int,
    iterations: int,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    cumulative_rows: list[dict[str, object]] = []
    marginal_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []

    for base in bases:
        print(f"  BacktestEngine event response | base={base}", flush=True)
        panel = wf.build_base_panel(original_panel, base)
        exec_stitched = execution_selected_weights_from_csv(panel, base, selection_csv)
        left_name = "walk_forward_gate_execution_selected"
        right_name = "base_only"

        cumulative_edges: dict[int, list[float]] = {h: [] for h in range(1, max_horizon + 1)}
        marginal_edges: dict[int, list[float]] = {h: [] for h in range(1, max_horizon + 1)}
        selected_events = 0

        oos_panel = [item for item in panel if int(item["year"]) in {2024, 2025}]
        for item in oos_panel:
            left_w = exec_stitched[item["run_id"]]
            right_w = wf.base_weights(item)
            left_daily = backtestengine_daily_returns(item, left_w, slippage_bps=slippage_bps)
            right_daily = backtestengine_daily_returns(item, right_w, slippage_bps=slippage_bps)
            days, left_values, right_values = aligned_oos_daily_returns(left_daily, right_daily)
            trigger_days = selected_policy_trigger_days(item, left_w, right_w, STRICT_OOS_WINDOWS)
            selected_events += len(trigger_days)

            for event_day in trigger_days:
                start_idx = bisect_right(days, event_day)
                available_horizon = min(max_horizon, len(days) - start_idx)
                for horizon in range(1, available_horizon + 1):
                    end_idx = start_idx + horizon
                    return_day = days[end_idx - 1]
                    left_cum = compound_return_values(left_values[start_idx:end_idx])
                    right_cum = compound_return_values(right_values[start_idx:end_idx])
                    cum_edge = left_cum - right_cum
                    left_marginal = left_values[end_idx - 1]
                    right_marginal = right_values[end_idx - 1]
                    marginal_edge = (left_marginal - right_marginal) * 100.0
                    cumulative_edges[horizon].append(cum_edge)
                    marginal_edges[horizon].append(marginal_edge)
                    detail_rows.append({
                        "base": base,
                        "comparison": f"{left_name}-{right_name}",
                        "execution": "BacktestEngine_next_open_ETF_COSTS",
                        "selection_method": "execution_train",
                        "run_id": item["run_id"],
                        "label": item["label"],
                        "ticker": item["ticker"],
                        "event_day": event_day,
                        "horizon": horizon,
                        "return_day": return_day,
                        "left_cumulative_return_pct": left_cum,
                        "right_cumulative_return_pct": right_cum,
                        "cumulative_edge_pp": cum_edge,
                        "left_marginal_return_pct": left_marginal * 100.0,
                        "right_marginal_return_pct": right_marginal * 100.0,
                        "marginal_edge_pp": marginal_edge,
                    })

        for horizon in range(1, max_horizon + 1):
            cumulative_stats = iid_bootstrap_mean(
                cumulative_edges[horizon],
                iterations=iterations,
                seed=wf.stable_seed(seed, "bt_event_response_cum", base, horizon),
            )
            marginal_stats = iid_bootstrap_mean(
                marginal_edges[horizon],
                iterations=iterations,
                seed=wf.stable_seed(seed, "bt_event_response_marginal", base, horizon),
            )
            common = {
                "base": base,
                "comparison": f"{left_name}-{right_name}",
                "execution": "BacktestEngine_next_open_ETF_COSTS",
                "selection_method": "execution_train",
                "slippage_bps": slippage_bps,
                "selector": "left_arm_policy_trigger_with_abs_delta_weight_gt_0.03",
                "selected_trigger_events_raw": selected_events,
                "horizon": horizon,
                "return_timing": "daily equity returns strictly after trigger day",
                "iterations": iterations,
            }
            cumulative_rows.append({
                **common,
                "measure": "cumulative_edge",
                **cumulative_stats,
            })
            marginal_rows.append({
                **common,
                "measure": "marginal_day_edge",
                "mean_event_diff_pp": marginal_stats["mean_event_diff_pp"],
                "ci_low_pp": marginal_stats["ci_low_pp"],
                "ci_high_pp": marginal_stats["ci_high_pp"],
                "p_value": marginal_stats["p_value"],
                "significant": marginal_stats["significant"],
                "n_events": marginal_stats["n_events"],
            })
    return cumulative_rows, marginal_rows, detail_rows


def yearly_oos_experiment(contexts: list[dict[str, object]], grid: list[wf.GateConfig]) -> tuple[list[dict], list[dict]]:
    metric_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    train_window = ("2024-01-01", "2024-12-31")

    for ctx in contexts:
        base = str(ctx["base"])
        panel = ctx["panel"]
        cache = ctx["cache"]
        fixed = ctx["fixed"]
        stitched = ctx["stitched"]
        wf_selections = ctx["selections"]
        selected, score = select_config_for_window(panel, grid, cache, train_window)

        arms = {
            "base_only": wf.base_weights,
            "fixed_policy_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
            "2024_trained_gate": lambda item, cfg=selected, weight_cache=cache: weight_cache[cfg.name][item["run_id"]],
            "walk_forward_gate": lambda item, st=stitched: st[item["run_id"]],
        }
        for arm, fn in arms.items():
            metric = wf.aggregate_panel(panel, fn, windows=YEAR_2025_WINDOW)
            metric_rows.append(metric_row({
                "base": base,
                "arm": arm,
                "train_window": "2024-01-01..2024-12-31" if arm == "2024_trained_gate" else "",
                "test_window": "2025-01-01..2025-12-31",
            }, metric))

        selection_rows.append({
            "base": base,
            "arm": "2024_trained_gate",
            "train": "2024-01-01..2024-12-31",
            "test": "2025-01-01..2025-12-31",
            "score": score,
            **wf.config_to_dict(selected),
        })
        for row in wf_selections:
            if str(row["test"]).startswith("2025-"):
                selection_rows.append({
                    "base": base,
                    "arm": "walk_forward_gate",
                    **row,
                })
    return metric_rows, selection_rows


def ma20_price_pass(row: dict, direction: str, item: dict, day: str) -> bool:
    sector_ret20 = wf.pct_return(item["px"], item["px_dates"], day, 20)
    above = wf.ev.above_ma(item["px"], item["px_dates"], day, 20)
    if direction == "long":
        return bool(above and sector_ret20 is not None and sector_ret20 >= 0.0)
    return bool((not above) or (sector_ret20 is not None and sector_ret20 <= 0.0))


def policy_gate_weights_custom_market(
    item: dict,
    config: wf.GateConfig,
    market_fn: Callable[[dict, str, dict, str], bool],
) -> dict[str, float]:
    hard = 0.0
    hard_remaining = 0
    cash_remaining = 0
    cell = 0.0
    out: dict[str, float] = {}

    for row in item["rows"]:
        day = str(row["trade_date"])[:10]
        base = wf.ev.clip01(float(row.get("base_mr") or 0.0))
        adj = wf.accepted_adj(row, use_cold=config.use_cold)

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
            market_ok = market_fn(row, direction, item, day)
            allow_cell_write = adj > 0 or config.short_gate == "off"
            if market_ok and allow_cell_write:
                cell = wf.ev.clip_abs(cell + adj, config.cap)

        overlay = hard
        if config.use_cell and abs(cell) > abs(hard) and wf.same_sign(cell, hard):
            overlay = cell

        target = wf.ev.clip01(base + overlay)
        if adj < -1e-9 and config.short_gate == "cash_H":
            cash_remaining = config.h
        if cash_remaining > 0:
            target = 0.0
            cash_remaining -= 1
        out[day] = target
    return out


def short_cash_only_weights(item: dict, h: int = 10) -> dict[str, float]:
    cash_remaining = 0
    out: dict[str, float] = {}
    for row in item["rows"]:
        day = str(row["trade_date"])[:10]
        base = wf.ev.clip01(float(row.get("base_mr") or 0.0))
        adj = wf.accepted_adj(row, use_cold=True)
        if adj < -1e-9:
            cash_remaining = h
        target = base
        if cash_remaining > 0:
            target = 0.0
            cash_remaining -= 1
        out[day] = target
    return out


def exposure_diagnostics(
    panel: list[dict],
    arm_fn: Callable[[dict], dict[str, float]],
    *,
    windows: list[tuple[str, str]],
) -> dict[str, object]:
    pos_days = 0
    riskoff_days = 0
    n = 0
    pos_contrib = 0.0
    riskoff_contrib = 0.0
    total_delta_contrib = 0.0
    deltas: list[float] = []

    for item in panel:
        base_w = wf.base_weights(item)
        arm_w = arm_fn(item)
        base_days = sorted(base_w)
        arm_days = sorted(arm_w)
        dates = [d for d in item["px_dates"] if item["start"] <= d <= item["end"] and d in item["px"]]
        for d0, d1 in zip(dates, dates[1:]):
            if not in_windows(d0, windows):
                continue
            bidx = bisect_right(base_days, d0) - 1
            aidx = bisect_right(arm_days, d0) - 1
            if bidx < 0 or aidx < 0:
                continue
            px0 = item["px"].get(d0)
            px1 = item["px"].get(d1)
            if not px0 or not px1:
                continue
            delta = float(arm_w[arm_days[aidx]]) - float(base_w[base_days[bidx]])
            asset_ret = px1 / px0 - 1.0
            contrib = delta * asset_ret
            total_delta_contrib += contrib
            deltas.append(delta)
            n += 1
            if delta > 0.03:
                pos_days += 1
                pos_contrib += contrib
            elif delta < -0.03:
                riskoff_days += 1
                riskoff_contrib += contrib

    return {
        "item_days": n,
        "positive_boost_days": pos_days,
        "riskoff_days": riskoff_days,
        "avg_delta_weight": mean(deltas) if deltas else None,
        "positive_boost_contrib_pct": pos_contrib * 100.0,
        "riskoff_contrib_pct": riskoff_contrib * 100.0,
        "total_delta_contrib_pct": total_delta_contrib * 100.0,
    }


def mr_2023h2_failure_experiment(original_panel: list[dict]) -> tuple[list[dict], list[dict]]:
    panel = wf.build_base_panel(original_panel, "MR")
    selected = wf.GateConfig(10, 0.93, "off", "cash_H")
    selected_rev7 = wf.GateConfig(10, 0.93, "rev7", "cash_H")
    selected_ma20 = wf.GateConfig(10, 0.93, "ma20", "cash_H")
    fixed = wf.fixed_config()

    arms: dict[str, Callable[[dict], dict[str, float]]] = {
        "base_only": wf.base_weights,
        "fixed_policy_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
        "selected_wf_off_cash_H": lambda item, cfg=selected: wf.policy_gate_weights(item, cfg),
        "same_config_rev7": lambda item, cfg=selected_rev7: wf.policy_gate_weights(item, cfg),
        "same_config_ma20_price": lambda item, cfg=selected_ma20: policy_gate_weights_custom_market(item, cfg, ma20_price_pass),
        "short_cash_only_no_positive_boost": lambda item: short_cash_only_weights(item, h=10),
    }

    metric_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    for arm, fn in arms.items():
        metric = wf.aggregate_panel(panel, fn, windows=H2_2023_WINDOW)
        metric_rows.append(metric_row({
            "base": "MR",
            "arm": arm,
            "train_window": "2023-01-01..2023-06-30" if arm == "selected_wf_off_cash_H" else "",
            "test_window": "2023-07-01..2023-12-31",
        }, metric))
        diagnostic_rows.append({
            "base": "MR",
            "arm": arm,
            "test_window": "2023-07-01..2023-12-31",
            **exposure_diagnostics(panel, fn, windows=H2_2023_WINDOW),
        })
    return metric_rows, diagnostic_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="codex_tmp/aaai_policy_gate_final_experiments")
    parser.add_argument("--bootstrap-iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260705)
    parser.add_argument("--bases", default=",".join(BASES))
    parser.add_argument("--execution-wf-select-dir", default=str(EXEC_WF_SELECT_DIR))
    parser.add_argument("--execution-slippage-bps", type=float, default=0.0)
    parser.add_argument("--event-response-max-horizon", type=int, default=20)
    parser.add_argument(
        "--only-event-response",
        action="store_true",
        help="Only run the BacktestEngine policy-trigger event-response experiment.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bases = [part.strip() for part in args.bases.split(",") if part.strip()]
    unknown = sorted(set(bases) - set(wf.BASE_CHOICES))
    if unknown:
        raise SystemExit(f"unknown bases: {unknown}; choices={sorted(wf.BASE_CHOICES)}")

    wf.ev.PANEL = wf.PANEL_BY_TIMING["leak0"]
    original_panel = wf.ev.load_panel_rows()
    grid = full_grid()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== final paper experiments | strict PIT/leak0 | zero LLM ===")
    print(f"bases={bases} grid={len(grid)} bootstrap_iterations={args.bootstrap_iterations}")

    selection_csv = Path(args.execution_wf_select_dir) / "execution_wf_selected_params.csv"
    if args.only_event_response:
        if not selection_csv.exists():
            raise FileNotFoundError(
                f"execution-selected params not found: {selection_csv}; "
                "run evaluate_policy_gate_execution_walkforward_select_20260706.py first"
            )
        print("running BacktestEngine event-response checks only...", flush=True)
        response_cum_rows, response_marginal_rows, response_detail_rows = event_response_backtestengine_experiment(
            original_panel,
            bases,
            selection_csv=selection_csv,
            slippage_bps=args.execution_slippage_bps,
            max_horizon=args.event_response_max_horizon,
            iterations=args.bootstrap_iterations,
            seed=args.seed,
        )
        write_csv(out_dir / "event_response_backtestengine_cumulative_2024_2025.csv", response_cum_rows)
        write_csv(out_dir / "event_response_backtestengine_marginal_2024_2025.csv", response_marginal_rows)
        write_csv(out_dir / "event_response_backtestengine_details_2024_2025.csv", response_detail_rows)
        write_json(out_dir / "event_response_run_metadata.json", {
            "timing": "leak0",
            "strict_pit": True,
            "zero_llm": True,
            "bases": bases,
            "bootstrap_iterations": args.bootstrap_iterations,
            "event_response_backtestengine": {
                "window": "2024-01-01..2025-12-31",
                "max_horizon": args.event_response_max_horizon,
                "event_selector": "accepted policy_adj trigger where selected execution arm differs from base by abs(delta weight)>0.03 on trigger day",
                "return_timing": "daily equity returns strictly after trigger day",
                "execution": "BacktestEngine_next_open_ETF_COSTS",
                "aggregation": "event-level bootstrap over policy trigger response edges",
                "iterations": args.bootstrap_iterations,
            },
        })
        print(f"wrote event-response outputs to {out_dir}", flush=True)
        return 0

    contexts = []
    for base in bases:
        print(f"building context for {base}...", flush=True)
        contexts.append(make_panel_context(original_panel, base, grid))

    print("running block bootstrap significance tests...", flush=True)
    bootstrap_rows, daily_rows = bootstrap_experiment(contexts, iterations=args.bootstrap_iterations, seed=args.seed)
    write_csv(out_dir / "bootstrap_significance_2024_2025.csv", bootstrap_rows)
    write_csv(out_dir / "bootstrap_daily_returns_2024_2025.csv", daily_rows)

    print("running event-level bootstrap on policy trigger events...", flush=True)
    event_bootstrap_rows, event_bootstrap_details = event_level_bootstrap_experiment(
        contexts,
        iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    write_csv(out_dir / "event_level_bootstrap_policy_triggers_2024_2025.csv", event_bootstrap_rows)
    write_csv(out_dir / "event_level_bootstrap_policy_trigger_details_2024_2025.csv", event_bootstrap_details)

    print("running top contributing day removal checks...", flush=True)
    removal_rows, removed_day_rows = top_day_removal_experiment(contexts)
    write_csv(out_dir / "top_day_removal_2024_2025.csv", removal_rows)
    write_csv(out_dir / "top_day_removal_removed_days_2024_2025.csv", removed_day_rows)

    print("running BacktestEngine top contributing day removal checks...", flush=True)
    if not selection_csv.exists():
        raise FileNotFoundError(
            f"execution-selected params not found: {selection_csv}; "
            "run evaluate_policy_gate_execution_walkforward_select_20260706.py first"
        )
    engine_removal_rows, engine_removed_day_rows = top_day_removal_backtestengine_experiment(
        original_panel,
        bases,
        selection_csv=selection_csv,
        slippage_bps=args.execution_slippage_bps,
    )
    write_csv(out_dir / "top_day_removal_backtestengine_2024_2025.csv", engine_removal_rows)
    write_csv(out_dir / "top_day_removal_backtestengine_removed_days_2024_2025.csv", engine_removed_day_rows)

    print("running BacktestEngine event-response checks...", flush=True)
    response_cum_rows, response_marginal_rows, response_detail_rows = event_response_backtestengine_experiment(
        original_panel,
        bases,
        selection_csv=selection_csv,
        slippage_bps=args.execution_slippage_bps,
        max_horizon=args.event_response_max_horizon,
        iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    write_csv(out_dir / "event_response_backtestengine_cumulative_2024_2025.csv", response_cum_rows)
    write_csv(out_dir / "event_response_backtestengine_marginal_2024_2025.csv", response_marginal_rows)
    write_csv(out_dir / "event_response_backtestengine_details_2024_2025.csv", response_detail_rows)

    print("running 2024-train -> 2025-test annual OOS...", flush=True)
    yearly_metrics, yearly_selections = yearly_oos_experiment(contexts, grid)
    write_csv(out_dir / "yearly_oos_2024_train_2025_test_metrics.csv", yearly_metrics)
    write_csv(out_dir / "yearly_oos_2024_train_2025_test_selected_params.csv", yearly_selections)

    print("running 2023H2 MR failure diagnostics...", flush=True)
    failure_metrics, failure_diag = mr_2023h2_failure_experiment(original_panel)
    write_csv(out_dir / "mr_2023h2_failure_metrics.csv", failure_metrics)
    write_csv(out_dir / "mr_2023h2_failure_exposure_diagnostics.csv", failure_diag)

    write_json(out_dir / "run_metadata.json", {
        "timing": "leak0",
        "strict_pit": True,
        "zero_llm": True,
        "bases": bases,
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_block_sizes": [5, 10],
        "bootstrap_window": "2024-01-01..2025-12-31",
        "event_level_bootstrap": {
            "window": "2024-01-01..2025-12-31",
            "horizons": [5, 10, 20],
            "event_selector": "accepted policy_adj trigger where left arm differs from base by abs(delta weight)>0.03 on trigger day",
            "iterations": args.bootstrap_iterations,
        },
        "top_day_removal": {
            "window": "2024-01-01..2025-12-31",
            "removed_top_n_days": [0, 1, 3, 5, 10],
            "ranking": "close-to-close panel daily edge return of left arm minus right arm",
        },
        "top_day_removal_backtestengine": {
            "window": "2024-01-01..2025-12-31",
            "removed_top_n_days": [0, 1, 3, 5, 10],
            "ranking": "BacktestEngine equity-curve daily edge return of left arm minus right arm",
            "execution": "BacktestEngine next_open + ETF_COSTS",
            "selection": "execution-selected walk-forward parameters from execution_wf_selected_params.csv",
            "slippage_bps": args.execution_slippage_bps,
        },
        "event_response_backtestengine": {
            "window": "2024-01-01..2025-12-31",
            "max_horizon": args.event_response_max_horizon,
            "event_selector": "accepted policy_adj trigger where left arm differs from base by abs(delta weight)>0.03 on trigger day",
            "return_timing": "daily equity returns strictly after trigger day",
            "execution": "BacktestEngine next_open + ETF_COSTS",
            "selection": "execution-selected walk-forward parameters from execution_wf_selected_params.csv",
            "iterations": args.bootstrap_iterations,
            "slippage_bps": args.execution_slippage_bps,
        },
        "yearly_oos": {
            "train": "2024-01-01..2024-12-31",
            "test": "2025-01-01..2025-12-31",
        },
        "mr_failure_case": {
            "train": "2023-01-01..2023-06-30",
            "test": "2023-07-01..2023-12-31",
            "selected_config": "H10_l0.93_off_cash_H_cold_cell",
        },
    })

    print(f"outputs written to {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
