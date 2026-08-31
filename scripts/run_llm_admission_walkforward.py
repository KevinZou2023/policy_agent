#!/usr/bin/env python
"""Run local-Qwen LLM admission walk-forward experiments and BacktestEngine checks."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents import storage  # noqa: E402
from tradingagents.backtest.engine import BacktestEngine  # noqa: E402
from tradingagents.backtest.portfolio import ETF_COSTS  # noqa: E402
from tradingagents.backtest.strategies import TargetWeightSeries  # noqa: E402
from tradingagents.baseline.llm_admission import clip01  # noqa: E402
from tradingagents.baseline.strategy_lib import load_closes  # noqa: E402

from scripts.build_llm_admission_sft import base_weights_for_rows  # noqa: E402


LOG = logging.getLogger("run_llm_admission_walkforward")


@dataclass(frozen=True)
class Window:
    train_start: str
    train_end: str
    test_start: str
    test_end: str

    @property
    def label(self) -> str:
        return f"{self.train_start}..{self.train_end}_to_{self.test_start}..{self.test_end}"


def parse_date(value: str) -> date:
    return date.fromisoformat(value[:10])


def fmt_date(value: date) -> str:
    return value.isoformat()


def quarter_end(value: date) -> date:
    month = ((value.month - 1) // 3 + 1) * 3
    first_next = date(value.year + (month == 12), 1 if month == 12 else month + 1, 1)
    return first_next - timedelta(days=1)


def next_quarter_start(value: date) -> date:
    end = quarter_end(value)
    return end + timedelta(days=1)


def build_quarter_windows(oos_start: str, oos_end: str, train_start: str) -> list[Window]:
    windows = []
    cur = parse_date(oos_start)
    end = parse_date(oos_end)
    while cur <= end:
        q_end = min(quarter_end(cur), end)
        train_end = cur - timedelta(days=1)
        windows.append(Window(train_start, fmt_date(train_end), fmt_date(cur), fmt_date(q_end)))
        cur = next_quarter_start(cur)
    return windows


def run_cmd(cmd: list[str], *, dry_run: bool) -> None:
    LOG.info("$ %s", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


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


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def default_panel_specs() -> list[tuple[int, str, str]]:
    from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL

    return [(int(year), str(label), str(run_id)) for year, label, run_id in PIT_PANEL]


def load_backtest_panel(base: str, start: str, end: str, benchmark: str) -> list[dict[str, Any]]:
    docs = storage.docs()
    out: list[dict[str, Any]] = []
    bench_cache: dict[int, tuple[dict[str, float], list[str]]] = {}
    for year, sector, run_id in default_panel_specs():
        rows = docs.find("daily_decisions", {"decision_run_id": run_id}, sort=[("trade_date", 1)])
        rows = [r for r in rows if start <= str(r["trade_date"])[:10] <= end]
        if not rows:
            continue
        ticker = str(rows[0]["ticker"])
        dates = [str(r["trade_date"])[:10] for r in rows]
        weights = base_weights_for_rows(ticker, rows, base)
        for row in rows:
            day = str(row["trade_date"])[:10]
            row["base_mr"] = weights.get(day, clip01(row.get("base_mr")))
        px_pairs = load_closes(ticker, dates[-1], 760)
        if year not in bench_cache:
            bpairs = load_closes(benchmark, f"{year}-12-31", 760)
            bench_cache[year] = (dict(bpairs), sorted(d for d, _ in bpairs))
        bench_px, bench_dates = bench_cache[year]
        out.append(
            {
                "year": year,
                "sector": sector,
                "label": sector,
                "run_id": run_id,
                "ticker": ticker,
                "start": dates[0],
                "end": dates[-1],
                "rows": rows,
                "base_weights": weights,
                "px": dict(px_pairs),
                "px_dates": sorted(d for d, _ in px_pairs),
                "bench_px": bench_px,
                "bench_dates": bench_dates,
            }
        )
    return out


def prediction_weight_fn(
    predictions: list[dict[str, Any]],
    item: dict[str, Any],
    base_weights: dict[str, float],
    base: str | None = None,
) -> dict[str, float]:
    by_date: dict[str, float] = {}
    sector = item["sector"]
    ticker = item["ticker"]
    for row in predictions:
        if base is not None and row.get("base") != base:
            continue
        if row.get("sector") not in {sector, item.get("label")}:
            continue
        if row.get("ticker") and row.get("ticker") != ticker:
            continue
        try:
            by_date[str(row["date"])[:10]] = clip01(row.get("target_exposure"))
        except Exception:  # noqa: BLE001
            continue
    out = dict(base_weights)
    for day in list(out):
        if day in by_date:
            out[day] = by_date[day]
    return out


def fixed_rule_weights(item: dict[str, Any]) -> dict[str, float] | None:
    try:
        import codex_tmp.evaluate_policy_gate_walkforward_20260705 as wf

        return wf.policy_gate_weights(item, wf.fixed_config())
    except Exception as exc:  # noqa: BLE001
        LOG.warning("fixed rule gate unavailable for %s: %s", item["run_id"], exc)
        return None


def run_engine(item: dict[str, Any], weights: dict[str, float], slippage_bps: float) -> dict[str, Any]:
    result = BacktestEngine(
        strategy=TargetWeightSeries(ts_code=item["ticker"], weights=weights),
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
    exposures = [abs(float(w)) for day, w in weights.items() if item["start"] <= day <= item["end"]]
    return {
        "total_return": result.metrics.get("total_return"),
        "annual_return": result.metrics.get("cagr"),
        "sharpe": result.metrics.get("sharpe"),
        "max_drawdown": result.metrics.get("max_drawdown"),
        "calmar": result.metrics.get("calmar"),
        "trades": result.metrics.get("trade_count"),
        "win_rate": result.metrics.get("win_rate"),
        "avg_exposure": mean(exposures) if exposures else None,
        "total_fees": result.metrics.get("total_fees"),
        "turnover": result.metrics.get("turnover"),
        "days": result.metrics.get("days"),
        "status": result.status,
    }


def summarize(rows: list[dict[str, Any]], base: str, arm: str) -> dict[str, Any]:
    def avg(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return mean(vals) if vals else None

    return {
        "base": base,
        "arm": arm,
        "sector_year_count": len(rows),
        "total_return": avg("total_return"),
        "annual_return": avg("annual_return"),
        "sharpe": avg("sharpe"),
        "max_drawdown": avg("max_drawdown"),
        "calmar": avg("calmar"),
        "trades": sum(float(r.get("trades") or 0.0) for r in rows),
        "win_rate": avg("win_rate"),
        "avg_exposure": avg("avg_exposure"),
        "total_fees": sum(float(r.get("total_fees") or 0.0) for r in rows),
        "turnover": avg("turnover"),
        "days": sum(int(float(r.get("days") or 0)) for r in rows),
    }


def evaluate_predictions(
    *,
    prediction_csv: Path,
    output_dir: Path,
    bases: list[str],
    start: str,
    end: str,
    benchmark: str,
    slippage_bps: float,
    arm_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions = read_csv(prediction_csv)
    detail: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for base in bases:
        panel = load_backtest_panel(base, start, end, benchmark)
        arm_rows: dict[str, list[dict[str, Any]]] = {"base_only": [], arm_name: [], "fixed_policy_gate": []}
        for item in panel:
            weights_by_arm = {
                "base_only": item["base_weights"],
                arm_name: prediction_weight_fn(predictions, item, item["base_weights"], base),
            }
            rule = fixed_rule_weights(item)
            if rule is not None:
                weights_by_arm["fixed_policy_gate"] = rule
            for arm, weights in weights_by_arm.items():
                metrics = run_engine(item, weights, slippage_bps)
                row = {
                    "execution": "BacktestEngine_next_open_ETF_COSTS",
                    "base": base,
                    "arm": arm,
                    "year": item["year"],
                    "sector": item["sector"],
                    "ticker": item["ticker"],
                    "run_id": item["run_id"],
                    **metrics,
                }
                detail.append(row)
                arm_rows.setdefault(arm, []).append(row)
        for arm, rows in arm_rows.items():
            if rows:
                summary.append(summarize(rows, base, arm))

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in summary:
        grouped.setdefault(str(row["base"]), {})[str(row["arm"])] = row
    for arms in grouped.values():
        base_row = arms.get("base_only")
        fixed_row = arms.get("fixed_policy_gate")
        for row in arms.values():
            row["edge_vs_base"] = (
                row["total_return"] - base_row["total_return"]
                if base_row and row.get("total_return") is not None and base_row.get("total_return") is not None
                else None
            )
            row["edge_vs_fixed"] = (
                row["total_return"] - fixed_row["total_return"]
                if fixed_row and row.get("total_return") is not None and fixed_row.get("total_return") is not None
                else None
            )
    write_csv(output_dir / "backtest_detail.csv", detail)
    write_csv(output_dir / "backtest_summary.csv", summary)
    return detail, summary


def build_sft_cmd(args: argparse.Namespace, *, start: str, end: str, cutoff: str, output: Path, valid_output: Path | None, fmt: str) -> list[str]:
    cmd = [
        args.python,
        "scripts/build_llm_admission_sft.py",
        "--format",
        fmt,
        "--horizon",
        str(args.horizon),
        "--edge-threshold",
        str(args.edge_threshold),
        "--base",
        args.bases,
        "--benchmark",
        args.benchmark,
        "--start-date",
        start,
        "--end-date",
        end,
        "--output",
        str(output),
    ]
    if fmt == "sft":
        cmd += ["--label-cutoff-date", cutoff]
        if args.balance_train_rejects:
            cmd.append("--balance-train-rejects")
    if args.debug_limit:
        cmd += ["--limit", str(args.debug_limit)]
    if valid_output is not None:
        cmd += ["--valid-output", str(valid_output), "--valid-ratio", str(args.valid_ratio)]
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["frozen_train_2023", "full_walkforward"], default="frozen_train_2023")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model_name_or_path", default="/mnt/d/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", default="outputs/llm_admission/walkforward")
    parser.add_argument("--run-name", default="qwen25_7b_h5")
    parser.add_argument("--bases", default="MR")
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--edge-threshold", type=float, default=0.0)
    parser.add_argument("--train-start", default="2023-01-01")
    parser.add_argument("--oos-start", default="2024-01-01")
    parser.add_argument("--oos-end", default="2025-12-31")
    parser.add_argument("--prompt-only", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--balance-train-rejects", action="store_true")
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--debug-limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(message)s")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    base_list = [x.strip() for x in args.bases.split(",") if x.strip()]

    if args.mode == "frozen_train_2023":
        train_dir = out_root / "frozen_train_2023"
        train_file = train_dir / "train.jsonl"
        valid_file = train_dir / "valid.jsonl"
        adapter = Path(args.adapter_path) if args.adapter_path else Path("runs/llm_admission_lora") / args.run_name
        run_cmd(
            build_sft_cmd(args, start=args.train_start, end="2023-12-31", cutoff=args.oos_start, output=train_file, valid_output=valid_file, fmt="sft"),
            dry_run=args.dry_run,
        )
        if not args.prompt_only and not args.skip_train:
            run_cmd(
                [
                    args.python,
                    "scripts/train_llm_admission_lora.py",
                    "--model_name_or_path",
                    args.model_name_or_path,
                    "--train_file",
                    str(train_file),
                    "--valid_file",
                    str(valid_file),
                    "--output_dir",
                    str(adapter),
                    "--num_train_epochs",
                    "3",
                ],
                dry_run=args.dry_run,
            )
        cand_file = train_dir / "oos_candidates.jsonl"
        pred_csv = train_dir / ("prompt_only_predictions.csv" if args.prompt_only else "learned_predictions.csv")
        run_cmd(
            build_sft_cmd(args, start=args.oos_start, end=args.oos_end, cutoff=args.oos_start, output=cand_file, valid_output=None, fmt="candidates"),
            dry_run=args.dry_run,
        )
        infer_cmd = [
            args.python,
            "scripts/infer_llm_admission.py",
            "--model_name_or_path",
            args.model_name_or_path,
            "--input",
            str(cand_file),
            "--output",
            str(pred_csv),
        ]
        if args.prompt_only:
            infer_cmd.append("--prompt-only")
        else:
            infer_cmd += ["--adapter_path", str(adapter)]
        run_cmd(infer_cmd, dry_run=args.dry_run)
        if not args.dry_run:
            evaluate_predictions(
                prediction_csv=pred_csv,
                output_dir=train_dir,
                bases=base_list,
                start=args.oos_start,
                end=args.oos_end,
                benchmark=args.benchmark,
                slippage_bps=args.slippage_bps,
                arm_name="prompt_only_llm_admission" if args.prompt_only else "learned_llm_admission",
            )
        write_json(train_dir / "run_metadata.json", vars(args))
        return 0

    windows = build_quarter_windows(args.oos_start, args.oos_end, args.train_start)
    all_predictions: list[dict[str, Any]] = []
    for window in windows:
        win_dir = out_root / "full_walkforward" / window.label.replace(":", "")
        adapter = Path(args.adapter_path) if args.adapter_path else Path("runs/llm_admission_lora") / f"{args.run_name}_{window.test_start}"
        train_file = win_dir / "train.jsonl"
        valid_file = win_dir / "valid.jsonl"
        cand_file = win_dir / "candidates.jsonl"
        pred_csv = win_dir / "predictions.csv"
        run_cmd(
            build_sft_cmd(args, start=window.train_start, end=window.train_end, cutoff=window.test_start, output=train_file, valid_output=valid_file, fmt="sft"),
            dry_run=args.dry_run,
        )
        if not args.prompt_only and not args.skip_train:
            run_cmd(
                [
                    args.python,
                    "scripts/train_llm_admission_lora.py",
                    "--model_name_or_path",
                    args.model_name_or_path,
                    "--train_file",
                    str(train_file),
                    "--valid_file",
                    str(valid_file),
                    "--output_dir",
                    str(adapter),
                ],
                dry_run=args.dry_run,
            )
        run_cmd(
            build_sft_cmd(args, start=window.test_start, end=window.test_end, cutoff=window.test_start, output=cand_file, valid_output=None, fmt="candidates"),
            dry_run=args.dry_run,
        )
        infer_cmd = [
            args.python,
            "scripts/infer_llm_admission.py",
            "--model_name_or_path",
            args.model_name_or_path,
            "--input",
            str(cand_file),
            "--output",
            str(pred_csv),
        ]
        if args.prompt_only:
            infer_cmd.append("--prompt-only")
        else:
            infer_cmd += ["--adapter_path", str(adapter)]
        run_cmd(infer_cmd, dry_run=args.dry_run)
        if not args.dry_run and pred_csv.exists():
            all_predictions.extend(read_csv(pred_csv))

    combined = out_root / "full_walkforward" / "combined_predictions.csv"
    if not args.dry_run:
        write_csv(combined, all_predictions)
        evaluate_predictions(
            prediction_csv=combined,
            output_dir=out_root / "full_walkforward",
            bases=base_list,
            start=args.oos_start,
            end=args.oos_end,
            benchmark=args.benchmark,
            slippage_bps=args.slippage_bps,
            arm_name="prompt_only_llm_admission" if args.prompt_only else "learned_llm_admission",
        )
    write_json(out_root / "full_walkforward" / "run_metadata.json", vars(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
