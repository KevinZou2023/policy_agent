"""Execution-based walk-forward selection for the AAAI Policy Gate.

The earlier main table selected walk-forward parameters with the fast
close-to-close replay, then audited the selected arms with BacktestEngine
T+1 next-open fills and ETF costs.  This addendum closes that remaining gap:
each train window scores the policy-gate grid through BacktestEngine itself,
then the selected config is stitched into a continuous 2024--2025 OOS weight
series and audited with the same execution path.

No LLM calls are made and ``daily_decisions`` is not mutated.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
import codex_tmp.evaluate_policy_gate_execution_audit_20260705 as audit
import codex_tmp.evaluate_policy_gate_walkforward_20260705 as wf
import tradingagents.backtest.engine as engine_mod
import tradingagents.backtest.trade_calendar as cal_mod
from tradingagents import storage
from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL


OUT_DIR = ROOT / "codex_tmp" / "aaai_policy_gate_execution_wf_select"
DEFAULT_BASES = ["B&H", "MR", "TREND", "DEFENSIVE", "CASH"]
STRICT_OOS_YEARS = {2024, 2025}
_CALENDAR_CACHE: dict[tuple[str, str, str], list[str]] = {}


def local_trading_days(start_date: str, end_date: str, exchange: str = "SSE") -> list[str]:
    """Read the local trade-calendar cache without calling Tushare.

    ``trade_calendar.trading_days`` is conservative and calls Tushare when the
    requested start date is a weekend/holiday even if all open days are cached.
    The execution-selection grid calls the engine thousands of times, so this
    script uses local cached open days directly and falls back to weekdays only
    if the cache is absent.
    """

    key = (start_date, end_date, exchange)
    if key in _CALENDAR_CACHE:
        return _CALENDAR_CACHE[key]
    docs = storage.docs()
    start = start_date.replace("-", "")
    end = end_date.replace("-", "")
    rows = docs.find(
        cal_mod.COLLECTION,
        {"exchange": exchange, "cal_date": {"$gte": start, "$lte": end}},
        sort=[("cal_date", 1)],
    )
    days = [cal_mod._iso(r["cal_date"]) for r in rows if r.get("is_open") in (1, "1")]
    if not days:
        days = cal_mod._weekday_range(start_date, end_date)
    _CALENDAR_CACHE[key] = days
    return days


engine_mod.trading_days = local_trading_days
cal_mod.trading_days = local_trading_days


def avg(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def intersects(item: dict[str, Any], start: str, end: str) -> bool:
    return item["start"] <= end and item["end"] >= start


def clip_item(item: dict[str, Any], start: str, end: str) -> dict[str, Any] | None:
    """Return a shallow item copy restricted to the date window."""

    lo = max(item["start"], start)
    hi = min(item["end"], end)
    if lo > hi:
        return None
    copied = dict(item)
    copied["start"] = lo
    copied["end"] = hi
    return copied


def window_weights(weights: dict[str, float], start: str, end: str) -> dict[str, float]:
    return {d: w for d, w in weights.items() if start <= d <= end}


def summarize(rows: list[dict[str, Any]], *, base: str, arm: str, slippage_bps: float) -> dict[str, Any]:
    return {
        "timing": "leak0",
        "execution": "BacktestEngine_next_open_ETF_COSTS",
        "selection_metric": "BacktestEngine train-window total-return edge",
        "slippage_bps": slippage_bps,
        "base": base,
        "arm": arm,
        "years": "2024-2025",
        "sector_year_count": len(rows),
        "total_return": avg([r["total_return"] for r in rows]),
        "annual_return": avg([r["annual_return"] for r in rows]),
        "sharpe": avg([r["sharpe"] for r in rows]),
        "max_drawdown": avg([r["max_drawdown"] for r in rows]),
        "calmar": avg([r["calmar"] for r in rows]),
        "trades": sum(float(r["trades"] or 0.0) for r in rows),
        "win_rate": avg([r["win_rate"] for r in rows]),
        "avg_exposure": avg([r["avg_exposure"] for r in rows]),
        "total_fees": sum(float(r["total_fees"] or 0.0) for r in rows),
        "turnover": avg([r["turnover"] for r in rows]),
        "days": sum(int(r["days"] or 0) for r in rows),
    }


def run_engine_window(
    item: dict[str, Any],
    weights: dict[str, float],
    *,
    start: str,
    end: str,
    slippage_bps: float,
) -> dict[str, Any] | None:
    clipped = clip_item(item, start, end)
    if clipped is None:
        return None
    # TargetWeightSeries carries forward the most recent target not later than
    # the bar date.  Supplying the full series preserves the intended state at
    # the start of a train window without adding future signals.
    return audit.run_engine(clipped, weights, slippage_bps=slippage_bps)


def panel_return(
    panel: list[dict[str, Any]],
    weight_fn: Callable[[dict[str, Any]], dict[str, float]],
    *,
    start: str,
    end: str,
    slippage_bps: float,
) -> tuple[float | None, int, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for item in panel:
        if not intersects(item, start, end):
            continue
        metrics = run_engine_window(item, weight_fn(item), start=start, end=end, slippage_bps=slippage_bps)
        if metrics is None or metrics.get("status") != "completed":
            continue
        rows.append({
            "year": item["year"],
            "sector": item["label"],
            "ticker": item["ticker"],
            "run_id": item["run_id"],
            **metrics,
        })
    return avg([r["total_return"] for r in rows]), len(rows), rows


def build_grid() -> list[wf.GateConfig]:
    args = argparse.Namespace(
        grid_small=False,
        h_values=[5, 10, 15, 20],
        lambda_values=[0.85, 0.90, 0.93],
        market_gates=["off", "rev7"],
        short_gates=["off", "cash_H"],
    )
    return wf.build_grid(args)


def precompute_weights(
    panel: list[dict[str, Any]], grid: list[wf.GateConfig]
) -> dict[str, dict[str, dict[str, float]]]:
    weights = wf.precompute_config_weights(panel, grid)
    weights["__base__"] = {item["run_id"]: wf.base_weights(item) for item in panel}
    weights["__fixed__"] = {
        item["run_id"]: wf.policy_gate_weights(item, wf.fixed_config()) for item in panel
    }
    return weights


def select_execution_walk_forward(
    panel: list[dict[str, Any]],
    *,
    grid: list[wf.GateConfig],
    windows: list[wf.Window],
    weight_cache: dict[str, dict[str, dict[str, float]]],
    slippage_bps: float,
    max_train_windows: int | None,
    workers: int,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]], list[dict[str, Any]]]:
    stitched: dict[str, dict[str, float]] = {item["run_id"]: {} for item in panel}
    selection_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    base_score_cache: dict[tuple[str, str], tuple[float | None, int]] = {}

    for window_idx, window in enumerate(windows, 1):
        if max_train_windows is not None and window_idx > max_train_windows:
            break
        train_key = (window.train_start, window.train_end)
        if train_key not in base_score_cache:
            base_ret, base_n, _ = panel_return(
                panel,
                lambda item: weight_cache["__base__"][item["run_id"]],
                start=window.train_start,
                end=window.train_end,
                slippage_bps=slippage_bps,
            )
            base_score_cache[train_key] = (base_ret, base_n)
        base_ret, base_n = base_score_cache[train_key]

        def score_one(config: wf.GateConfig) -> tuple[float, wf.GateConfig, float | None, int]:
            candidate_ret, candidate_n, _ = panel_return(
                panel,
                lambda item, cfg=config: weight_cache[cfg.name][item["run_id"]],
                start=window.train_start,
                end=window.train_end,
                slippage_bps=slippage_bps,
            )
            score = float("-inf")
            if candidate_ret is not None and base_ret is not None:
                score = candidate_ret - base_ret
            return score, config, candidate_ret, candidate_n

        scored: list[tuple[float, wf.GateConfig, float | None, int]] = []
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(score_one, config) for config in grid]
                for future in as_completed(futures):
                    scored.append(future.result())
        else:
            scored = [score_one(config) for config in grid]

        for score, config, candidate_ret, candidate_n in scored:
            score_rows.append({
                "window_index": window_idx,
                "train": f"{window.train_start}..{window.train_end}",
                "test": f"{window.test_start}..{window.test_end}",
                "config": config.name,
                **wf.config_to_dict(config),
                "train_base_return": base_ret,
                "train_candidate_return": candidate_ret,
                "train_edge": score if score != float("-inf") else None,
                "train_sector_year_count": candidate_n,
                "base_train_sector_year_count": base_n,
            })

        scored.sort(key=lambda item: (item[0], item[1].name), reverse=True)
        best_score, best_cfg, best_candidate_ret, best_n = scored[0]
        for item in panel:
            cfg_weights = weight_cache[best_cfg.name][item["run_id"]]
            for row in item["rows"]:
                day = str(row["trade_date"])[:10]
                if window.test_start <= day <= window.test_end:
                    stitched[item["run_id"]][day] = cfg_weights[day]
        selection_rows.append({
            "window_index": window_idx,
            "train": f"{window.train_start}..{window.train_end}",
            "test": f"{window.test_start}..{window.test_end}",
            "score": best_score if best_score != float("-inf") else None,
            "train_base_return": base_ret,
            "train_candidate_return": best_candidate_ret,
            "train_sector_year_count": best_n,
            "base_train_sector_year_count": base_n,
            **wf.config_to_dict(best_cfg),
        })
        print(
            f"  window {window_idx:02d} {window.test_start}..{window.test_end}: "
            f"{best_cfg.name} edge={best_score:.2f}",
            flush=True,
        )
    return stitched, selection_rows, score_rows


def build_replay_selected_weights(
    panel: list[dict[str, Any]],
    grid: list[wf.GateConfig],
    windows: list[wf.Window],
    weight_cache: dict[str, dict[str, dict[str, float]]],
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    return wf.walk_forward_weights(panel, grid, windows, "edge", weight_cache)


def evaluate_arms(
    panel: list[dict[str, Any]],
    arms: dict[str, Callable[[dict[str, Any]], dict[str, float]]],
    *,
    base: str,
    slippage_bps: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    oos_panel = [item for item in panel if int(item["year"]) in STRICT_OOS_YEARS]
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for arm, weight_fn in arms.items():
        arm_rows: list[dict[str, Any]] = []
        for item in oos_panel:
            metrics = audit.run_engine(item, weight_fn(item), slippage_bps=slippage_bps)
            row = {
                "timing": "leak0",
                "execution": "BacktestEngine_next_open_ETF_COSTS",
                "slippage_bps": slippage_bps,
                "base": base,
                "arm": arm,
                "year": item["year"],
                "sector": item["label"],
                "ticker": item["ticker"],
                "run_id": item["run_id"],
                **metrics,
            }
            detail_rows.append(row)
            arm_rows.append(row)
        summary_rows.append(summarize(arm_rows, base=base, arm=arm, slippage_bps=slippage_bps))
    return detail_rows, summary_rows


def add_edges(summary_rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, float], dict[str, dict[str, Any]]] = {}
    for row in summary_rows:
        grouped.setdefault((row["base"], float(row["slippage_bps"])), {})[row["arm"]] = row
    for (_, _), arms in grouped.items():
        base_row = arms.get("base_only")
        fixed_row = arms.get("fixed_policy_gate")
        for row in arms.values():
            base_ret = base_row.get("total_return") if base_row else None
            fixed_ret = fixed_row.get("total_return") if fixed_row else None
            row["edge_vs_base"] = (
                row["total_return"] - base_ret
                if row.get("total_return") is not None and base_ret is not None
                else None
            )
            row["edge_vs_fixed"] = (
                row["total_return"] - fixed_ret
                if row.get("total_return") is not None and fixed_ret is not None
                else None
            )


def run(
    *,
    bases: list[str],
    slippage_bps: float,
    train_months: int,
    test_months: int,
    max_windows: int | None,
    max_train_windows: int | None,
    workers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    ev.PANEL = PIT_PANEL
    wf.ev.PANEL = PIT_PANEL
    wf.PANEL_BY_TIMING["leak0"] = PIT_PANEL
    original_panel = ev.load_panel_rows()
    grid = build_grid()

    all_detail: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []
    all_selections: list[dict[str, Any]] = []
    all_scores: list[dict[str, Any]] = []

    for base in bases:
        print(f"\n=== execution-selected walk-forward | base={base} ===", flush=True)
        base_panel = wf.build_base_panel(original_panel, base)
        windows = wf.generate_windows(base_panel, train_months, test_months, max_windows)
        weight_cache = precompute_weights(base_panel, grid)

        exec_stitched, exec_selections, score_rows = select_execution_walk_forward(
            base_panel,
            grid=grid,
            windows=windows,
            weight_cache=weight_cache,
            slippage_bps=slippage_bps,
            max_train_windows=max_train_windows,
            workers=workers,
        )
        replay_stitched, replay_selections = build_replay_selected_weights(
            base_panel, grid, windows, weight_cache
        )

        for row in exec_selections:
            all_selections.append({"base": base, "selection_method": "execution_train", **row})
        for row in replay_selections:
            all_selections.append({"base": base, "selection_method": "fast_replay_train", **row})
        for row in score_rows:
            all_scores.append({"base": base, "selection_method": "execution_train", **row})

        arms = {
            "base_only": lambda item: weight_cache["__base__"][item["run_id"]],
            "fixed_policy_gate": lambda item: weight_cache["__fixed__"][item["run_id"]],
            "walk_forward_gate_replay_selected": lambda item, st=replay_stitched: st[item["run_id"]],
            "walk_forward_gate_execution_selected": lambda item, st=exec_stitched: st[item["run_id"]],
        }
        detail, summary = evaluate_arms(base_panel, arms, base=base, slippage_bps=slippage_bps)
        all_detail.extend(detail)
        all_summary.extend(summary)
    add_edges(all_summary)
    return all_detail, all_summary, all_selections, all_scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--bases", default=",".join(DEFAULT_BASES))
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--train-months", type=int, default=12)
    parser.add_argument("--test-months", type=int, default=3)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-train-windows", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    bases = [x.strip() for x in args.bases.split(",") if x.strip()]
    out_dir = Path(args.output_dir)
    detail, summary, selections, scores = run(
        bases=bases,
        slippage_bps=args.slippage_bps,
        train_months=args.train_months,
        test_months=args.test_months,
        max_windows=args.max_windows,
        max_train_windows=args.max_train_windows,
        workers=max(1, args.workers),
    )
    write_csv(out_dir / "execution_wf_select_detail_2024_2025.csv", detail)
    write_csv(out_dir / "execution_wf_select_summary_2024_2025.csv", summary)
    write_csv(out_dir / "execution_wf_selected_params.csv", selections)
    write_csv(out_dir / "execution_wf_train_grid_scores.csv", scores)
    write_json(out_dir / "run_metadata.json", {
        "timing": "strict PIT / leak0",
        "zero_llm": True,
        "execution": "BacktestEngine next_open + ETF_COSTS",
        "selection": "train-window BacktestEngine total-return edge vs matched base",
        "train_months": args.train_months,
        "test_months": args.test_months,
        "slippage_bps": args.slippage_bps,
        "workers": max(1, args.workers),
        "bases": bases,
        "parameter_grid": {
            "H": [5, 10, 15, 20],
            "lambda": [0.85, 0.90, 0.93],
            "market_gate": ["off", "rev7"],
            "short_gate": ["off", "cash_H"],
        },
        "outputs": {
            "detail_rows": len(detail),
            "summary_rows": len(summary),
            "selection_rows": len(selections),
            "train_score_rows": len(scores),
        },
    })

    print(f"\nwrote outputs to {out_dir.resolve()}", flush=True)
    print(f"{'base':<10} {'arm':<38} {'ret%':>8} {'edge':>8} {'sharpe':>7} {'maxDD':>8} {'avgExp':>7}", flush=True)
    for row in summary:
        print(
            f"{row['base']:<10} {row['arm']:<38} "
            f"{row['total_return']:>8.2f} {row['edge_vs_base']:>8.2f} "
            f"{row['sharpe']:>7.2f} {row['max_drawdown']:>8.2f} {row['avg_exposure']:>7.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
