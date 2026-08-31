"""Execution-cost ablation for the AAAI Policy Gate draft.

This addendum reruns representative ablations under the same execution path
used by the main OOS table: strict PIT/leak0, BacktestEngine T+1 next-open
fills, ETF costs, and long-only target weights. It deliberately focuses on MR
and CASH, the two arms used in the paper's mechanism table.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
import codex_tmp.evaluate_policy_gate_execution_audit_20260705 as audit
import codex_tmp.evaluate_policy_gate_walkforward_20260705 as wf
from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL


OUT_DIR = ROOT / "codex_tmp" / "aaai_policy_gate_execution_ablation"
BASES = ["MR", "CASH"]
YEARS = {2024, 2025}


def avg(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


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


def summarize(
    rows: list[dict[str, Any]],
    *,
    base: str,
    arm: str,
    slippage_bps: float,
    years: set[int],
) -> dict[str, Any]:
    return {
        "timing": "leak0",
        "execution": "BacktestEngine_next_open_ETF_COSTS",
        "slippage_bps": slippage_bps,
        "base": base,
        "arm": arm,
        "years": ",".join(str(year) for year in sorted(years)),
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


def ablation_arms(base_panel: list[dict[str, Any]]) -> tuple[
    dict[str, Callable[[dict[str, Any]], dict[str, float]]],
    dict[str, list[dict[str, Any]]],
]:
    fixed = wf.fixed_config()
    random_panel = wf.placebo_panel(base_panel, "random_fire", seed=20260705)
    direction_panel = wf.placebo_panel(base_panel, "direction_shuffle", seed=20260705)
    arms: dict[str, Callable[[dict[str, Any]], dict[str, float]]] = {
        "base_only": wf.base_weights,
        "llm_policy_only": lambda item: wf.policy_gate_weights(
            item, wf.GateConfig(0, 0.90, "off", "off", use_cell=False)
        ),
        "full_fixed_gate": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
        "no_cell_accumulation": lambda item: wf.policy_gate_weights(
            item, wf.GateConfig(10, 0.90, "rev7", "cash_H", use_cell=False)
        ),
        "no_market_confirmation": lambda item: wf.policy_gate_weights(
            item, wf.GateConfig(10, 0.90, "off", "cash_H")
        ),
        "no_short_cash_gate": lambda item: wf.policy_gate_weights(
            item, wf.GateConfig(10, 0.90, "rev7", "off")
        ),
        "no_novelty_filter": lambda item: wf.policy_gate_weights(
            item, wf.GateConfig(10, 0.90, "rev7", "cash_H", use_cold=False)
        ),
        "random_fire_placebo": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
        "direction_shuffle_placebo": lambda item, cfg=fixed: wf.policy_gate_weights(item, cfg),
        "market_only_placebo": lambda item, h=fixed.h: wf.market_only_weights(item, h=h),
    }
    overrides = {
        "random_fire_placebo": random_panel,
        "direction_shuffle_placebo": direction_panel,
    }
    return arms, overrides


def run(
    slippage_values: list[float], bases: list[str], years: set[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ev.PANEL = PIT_PANEL
    wf.ev.PANEL = PIT_PANEL
    wf.PANEL_BY_TIMING["leak0"] = PIT_PANEL
    original_panel = ev.load_panel_rows()
    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for base in bases:
        base_panel = wf.build_base_panel(original_panel, base)
        base_oos = [item for item in base_panel if int(item["year"]) in years]
        arms, overrides = ablation_arms(base_panel)
        for slippage in slippage_values:
            for arm, weight_fn in arms.items():
                panel_for_arm = overrides.get(arm, base_panel)
                panel_by_run = {item["run_id"]: item for item in panel_for_arm}
                arm_rows: list[dict[str, Any]] = []
                for item in base_oos:
                    eval_item = panel_by_run[item["run_id"]]
                    weights = weight_fn(eval_item)
                    metrics = audit.run_engine(item, weights, slippage_bps=slippage)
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
                    arm_rows.append(row)
                summary_rows.append(
                    summarize(
                        arm_rows,
                        base=base,
                        arm=arm,
                        slippage_bps=slippage,
                        years=years,
                    )
                )
    return detail_rows, summary_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--bases", default=",".join(BASES))
    parser.add_argument("--slippage-bps", default="0")
    parser.add_argument("--years", default="2024,2025")
    args = parser.parse_args(argv)

    bases = [x.strip() for x in args.bases.split(",") if x.strip()]
    slippage_values = [float(x.strip()) for x in args.slippage_bps.split(",") if x.strip()]
    years = {int(x.strip()) for x in args.years.split(",") if x.strip()}
    if not years or not years <= YEARS:
        raise ValueError(f"Only strict-OOS years {sorted(YEARS)} are supported; got {sorted(years)}")
    detail, summary = run(slippage_values, bases, years)
    out_dir = Path(args.output_dir)
    write_csv(out_dir / "execution_ablation_detail_2024_2025.csv", detail)
    write_csv(out_dir / "execution_ablation_summary_2024_2025.csv", summary)
    (out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "timing": "strict PIT / leak0",
                "zero_llm": True,
                "execution": "BacktestEngine next_open + ETF_COSTS",
                "target_weight_bounds": "[0,1]",
                "bases": bases,
                "years": sorted(years),
                "slippage_bps": slippage_values,
                "note": "Representative execution-cost ablation for MR and CASH; no retraining or LLM calls.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {len(summary)} summary rows to {out_dir}")
    for row in summary:
        print(
            f"{row['base']:<5} {row['arm']:<26} ret={row['total_return']:>6.2f} "
            f"sh={row['sharpe']:>5.2f} dd={row['max_drawdown']:>7.2f} exp={row['avg_exposure']:>5.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
