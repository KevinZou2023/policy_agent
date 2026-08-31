"""Execution-audit addendum for the AAAI Policy Gate experiments.

This script is deliberately narrow:

1. Confirm the final fast-replay arms under the real ``BacktestEngine`` path:
   next-trading-day open fills, ETF costs, A-share T+1 settlement, and no
   shorting through target weights clipped to [0, 1].
2. Produce an ex-ante 2023-only policy-density table for the sector panel.
3. Produce a dataset manifest for the JSONL artifacts used by the strict
   PIT/leak0 runs.

It does not call an LLM and does not mutate ``daily_decisions``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
import codex_tmp.evaluate_policy_gate_walkforward_20260705 as wf
from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL


OUT_DIR = ROOT / "codex_tmp" / "aaai_policy_gate_execution_audit"
DEFAULT_BASES = ["B&H", "MR", "TREND", "DEFENSIVE", "CASH"]
STRICT_OOS_YEARS = {2024, 2025}

INDUSTRY_TO_PANEL_LABEL = {
    "汽车": "auto",
    "计算机": "computer",
    "医药生物": "medical",
    "非银金融": "securities",
    "交通运输": "transport",
    "房地产": "realestate",
    "电子": "semiconductor",
    "电力设备": "power_equipment",
    "国防军工": "military",
}

PANEL_LABEL_TO_TICKER = {
    "auto": "516110.SH",
    "computer": "512720.SH",
    "medical": "512010.SH",
    "securities": "512880.SH",
    "transport": "159666.SZ",
    "realestate": "512200.SH",
}

DATASET_FILES = [
    ROOT / "codex_tmp" / "sensitive8_api_filter_2023_recrawl_v2_20260702" / "policy_events_2023_2025_sensitive8_api_filtered_only.jsonl",
    ROOT / "codex_tmp" / "sensitive8_api_filter_2023_recrawl_v2_20260702" / "policy_events_2023_2025_sensitive8_api_filtered_all.jsonl",
    ROOT / "codex_tmp" / "sensitive8_api_filter" / "policy_events_2023_2025_sensitive8_api_filtered_only.jsonl",
    ROOT / "codex_tmp" / "sensitive8_api_filter" / "policy_events_2023_2025_sensitive8_api_filtered_all.jsonl",
    ROOT / "codex_tmp" / "policy_2025_all_api_judge" / "policy_events_2025_all_api_judged_usable.jsonl",
    Path(r"E:\policy_gate\exports_recrawl_2023_20260702\policy_documents_v2.jsonl"),
    Path(r"E:\policy_gate\exports_augmented_2024\policy_documents_v2.jsonl"),
    Path(r"E:\policy_gate\exports_recrawl_2025_20260627\policy_documents_v2.jsonl"),
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def pct(value: float | None) -> float | None:
    return None if value is None else value * 100.0


def avg(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


def infer_year(path: Path, row: dict[str, Any]) -> str:
    raw = str(row.get("pub_date") or row.get("publish_date") or row.get("date") or row.get("trade_date") or "")
    if len(raw) >= 4 and raw[:4].isdigit():
        return raw[:4]
    text = str(path)
    for year in ("2023", "2024", "2025"):
        if year in text:
            return year
    return ""


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            yield line_no, json.loads(line)


def load_event_file(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for _, row in iter_jsonl(path):
        rows.append(row)
    return rows


def build_grid() -> list[wf.GateConfig]:
    args = argparse.Namespace(
        grid_small=False,
        h_values=[5, 10, 15, 20],
        lambda_values=[0.85, 0.90, 0.93],
        market_gates=["off", "rev7"],
        short_gates=["off", "cash_H"],
    )
    return wf.build_grid(args)


def build_arm_weights(panel: list[dict[str, Any]], base: str) -> tuple[dict[str, Callable[[dict[str, Any]], dict[str, float]]], list[dict[str, Any]]]:
    base_panel = wf.build_base_panel(panel, base)
    grid = build_grid()
    fixed = wf.fixed_config()
    windows = wf.generate_windows(base_panel, 12, 3, None)
    weight_cache = wf.precompute_config_weights(base_panel, grid)
    stitched, selections = wf.walk_forward_weights(base_panel, grid, windows, "edge", weight_cache)
    arms = {
        "base_only": wf.base_weights,
        "fixed_policy_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
        "walk_forward_gate": lambda item, st=stitched: st[item["run_id"]],
    }
    return arms, selections


def run_engine_result(item: dict[str, Any], weights: dict[str, float], *, slippage_bps: float):
    """Run the shared BacktestEngine path and return the full result object."""

    return BacktestEngine(
        strategy=ev.TargetWeightSeries(ts_code=item["ticker"], weights=weights),
        universe=[item["ticker"]],
        start_date=item["start"],
        end_date=item["end"],
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=slippage_bps,
        fill_policy="next_open",
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run()


def run_engine(item: dict[str, Any], weights: dict[str, float], *, slippage_bps: float) -> dict[str, Any]:
    result = run_engine_result(item, weights, slippage_bps=slippage_bps)
    exposures = [abs(float(w)) for d, w in weights.items() if item["start"] <= d <= item["end"]]
    return {
        "total_return": pct(result.metrics.get("total_return")),
        "annual_return": pct(result.metrics.get("cagr")),
        "sharpe": result.metrics.get("sharpe"),
        "max_drawdown": pct(result.metrics.get("max_drawdown")),
        "calmar": result.metrics.get("calmar"),
        "trades": result.metrics.get("trade_count"),
        "win_rate": pct(result.metrics.get("win_rate")),
        "avg_exposure": avg(exposures),
        "total_fees": result.metrics.get("total_fees"),
        "turnover": result.metrics.get("turnover"),
        "days": result.metrics.get("days"),
        "status": result.status,
    }


def execution_confirmation(bases: list[str], slippage_values: list[float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    ev.PANEL = PIT_PANEL
    wf.ev.PANEL = PIT_PANEL
    wf.PANEL_BY_TIMING["leak0"] = PIT_PANEL
    original_panel = ev.load_panel_rows()
    oos_panel = [item for item in original_panel if int(item["year"]) in STRICT_OOS_YEARS]
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []

    for base in bases:
        base_panel = wf.build_base_panel(original_panel, base)
        oos_ids = {item["run_id"] for item in oos_panel}
        base_oos_panel = [item for item in base_panel if item["run_id"] in oos_ids]
        arms, selections = build_arm_weights(original_panel, base)
        for sel in selections:
            selection_rows.append({"base": base, **sel})

        for slippage in slippage_values:
            for arm, weight_fn in arms.items():
                arm_metrics = []
                for item in base_oos_panel:
                    weights = weight_fn(item)
                    metrics = run_engine(item, weights, slippage_bps=slippage)
                    row = {
                        "timing": "leak0",
                        "execution": "BacktestEngine_next_open_ETF_COSTS",
                        "slippage_bps": slippage,
                        "base": base,
                        "arm": arm,
                        "year": item["year"],
                        "sector": item["label"],
                        "ticker": item["ticker"],
                        "run_id": item["run_id"],
                        **metrics,
                    }
                    detail_rows.append(row)
                    arm_metrics.append(row)
                summary_rows.append({
                    "timing": "leak0",
                    "execution": "BacktestEngine_next_open_ETF_COSTS",
                    "slippage_bps": slippage,
                    "base": base,
                    "arm": arm,
                    "years": "2024-2025",
                    "sector_count": len(arm_metrics),
                    "total_return": avg([r["total_return"] for r in arm_metrics]),
                    "annual_return": avg([r["annual_return"] for r in arm_metrics]),
                    "sharpe": avg([r["sharpe"] for r in arm_metrics]),
                    "max_drawdown": avg([r["max_drawdown"] for r in arm_metrics]),
                    "calmar": avg([r["calmar"] for r in arm_metrics]),
                    "trades": sum(float(r["trades"] or 0.0) for r in arm_metrics),
                    "win_rate": avg([r["win_rate"] for r in arm_metrics]),
                    "avg_exposure": avg([r["avg_exposure"] for r in arm_metrics]),
                    "total_fees": sum(float(r["total_fees"] or 0.0) for r in arm_metrics),
                    "turnover": avg([r["turnover"] for r in arm_metrics]),
                    "days": sum(int(r["days"] or 0) for r in arm_metrics),
                })
    return detail_rows, summary_rows, selection_rows


def sector_density_rows() -> list[dict[str, Any]]:
    rows = []
    source_specs = [
        {
            "path": ROOT / "codex_tmp" / "sensitive8_api_filter_2023_recrawl_v2_20260702" / "policy_events_2023_2025_sensitive8_api_filtered_only.jsonl",
            "count_source_role": "high_precision_event_corpus",
            "paper_table_role": "dataset_manifest_support",
        },
        {
            "path": ROOT / "codex_tmp" / "sensitive8_api_filter_2023_recrawl_v2_20260702" / "policy_events_2023_2025_sensitive8_api_filtered_all.jsonl",
            "count_source_role": "broad_coverage_event_audit",
            "paper_table_role": "dataset_manifest_support",
        },
        {
            "path": Path(r"E:\policy_gate\exports_recrawl_2023_20260702\policy_events_v2_sw_strict.jsonl"),
            "count_source_role": "strict_raw_2023_panel_selection",
            "paper_table_role": "sector_panel_table_support",
        },
    ]
    for spec in source_specs:
        path = spec["path"]
        counter: Counter[str] = Counter()
        usable_counter: Counter[str] = Counter()
        direction_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for event in load_event_file(path):
            if infer_year(path, event) != "2023":
                continue
            industry = str(event.get("industry") or "UNKNOWN")
            counter[industry] += 1
            if not bool(event.get("is_routine")) and not bool(event.get("is_repeat_policy")):
                usable_counter[industry] += 1
            direction_counts[industry][str(event.get("direction") or "unknown")] += 1
        for industry, total in counter.most_common():
            label = INDUSTRY_TO_PANEL_LABEL.get(industry, "")
            rows.append({
                "source_file": str(path),
                "count_source_role": spec["count_source_role"],
                "paper_table_role": spec["paper_table_role"],
                "selection_window": "2023-only",
                "count_scope": "single_source_2023_events_by_industry",
                "industry": industry,
                "panel_label": label,
                "ticker": PANEL_LABEL_TO_TICKER.get(label, ""),
                "in_main_ex_realestate_panel": label in {"auto", "computer", "medical", "securities", "transport"},
                "excluded_if_realestate": label == "realestate",
                "raw_events": total,
                "non_routine_non_repeat_events": usable_counter[industry],
                "positive": direction_counts[industry].get("positive", 0),
                "negative": direction_counts[industry].get("negative", 0),
                "neutral": direction_counts[industry].get("neutral", 0),
            })
    return rows


def manifest_rows() -> list[dict[str, Any]]:
    rows = []
    for path in DATASET_FILES:
        row_count = 0
        fields: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        years: Counter[str] = Counter()
        min_date = ""
        max_date = ""
        first_row: dict[str, Any] | None = None
        exists = path.exists()
        if exists:
            for _, row in iter_jsonl(path):
                row_count += 1
                if first_row is None:
                    first_row = row
                fields.update(row.keys())
                source = str(row.get("source") or row.get("source_org") or "")
                if source:
                    sources[source] += 1
                raw_date = str(row.get("pub_date") or row.get("publish_date") or row.get("date") or "")
                if raw_date:
                    d = raw_date[:10]
                    min_date = d if not min_date else min(min_date, d)
                    max_date = d if not max_date else max(max_date, d)
                    if len(d) >= 4 and d[:4].isdigit():
                        years[d[:4]] += 1
        rows.append({
            "file": str(path),
            "exists": exists,
            "rows": row_count,
            "min_date": min_date,
            "max_date": max_date,
            "fields": "|".join(sorted(fields)),
            "top_sources": json.dumps(sources.most_common(12), ensure_ascii=False),
            "year_counts": json.dumps(dict(sorted(years.items())), ensure_ascii=False),
            "license_note": "raw/full text public release unresolved; safer public artifact is metadata + extracted policy signals",
            "open_source_recommendation": "metadata_and_signals" if "policy_events" in path.name else "metadata_only_or_source_url_required",
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--bases", default=",".join(DEFAULT_BASES))
    parser.add_argument("--slippage-bps", default="0,10")
    parser.add_argument("--skip-engine", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    bases = [x.strip() for x in args.bases.split(",") if x.strip()]
    slippage_values = [float(x.strip()) for x in args.slippage_bps.split(",") if x.strip()]

    if not args.skip_engine:
        detail_rows, summary_rows, selection_rows = execution_confirmation(bases, slippage_values)
        write_csv(out_dir / "backtestengine_t1_costs_detail_2024_2025.csv", detail_rows)
        write_csv(out_dir / "backtestengine_t1_costs_summary_2024_2025.csv", summary_rows)
        write_csv(out_dir / "backtestengine_t1_costs_wf_selected_params.csv", selection_rows)
    else:
        detail_rows, summary_rows, selection_rows = [], [], []

    density = sector_density_rows()
    manifest = manifest_rows()
    write_csv(out_dir / "sector_selection_2023_policy_density.csv", density)
    write_csv(
        out_dir / "sector_panel_selection_2023_strict_raw.csv",
        [row for row in density if row.get("count_source_role") == "strict_raw_2023_panel_selection"],
    )
    write_csv(out_dir / "dataset_manifest.csv", manifest)
    write_json(out_dir / "run_metadata.json", {
        "timing": "strict PIT / leak0",
        "zero_llm": True,
        "engine_confirmation": not args.skip_engine,
        "execution": {
            "engine": "tradingagents.backtest.engine.BacktestEngine",
            "fill_policy": "next_open",
            "costs": "tradingagents.backtest.portfolio.ETF_COSTS",
            "slippage_bps": slippage_values,
            "liquidate_at_end": True,
            "forbid_limit_up_down": True,
            "target_weight_bounds": "[0, 1]",
        },
        "fast_replay_note": "codex_tmp/evaluate_policy_gate_walkforward_20260705.py is close-to-close and cost-free; this addendum is the execution-cost confirmation.",
        "outputs": {
            "engine_detail_rows": len(detail_rows),
            "engine_summary_rows": len(summary_rows),
            "sector_density_rows": len(density),
            "manifest_rows": len(manifest),
        },
    })

    print(f"outputs written to {out_dir.resolve()}")
    if summary_rows:
        print("\nBacktestEngine summary, slippage=0:")
        print(f"{'base':<10} {'arm':<22} {'ret%':>8} {'sharpe':>8} {'maxDD%':>8} {'fees':>10}")
        for row in summary_rows:
            if float(row["slippage_bps"]) != 0.0:
                continue
            print(
                f"{row['base']:<10} {row['arm']:<22} "
                f"{row['total_return']:>8.2f} {row['sharpe']:>8.2f} {row['max_drawdown']:>8.2f} {row['total_fees']:>10.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
