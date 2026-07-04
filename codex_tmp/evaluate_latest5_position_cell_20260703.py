"""Latest5 + position-layer LSTM-like memory cell, excluding real estate.

Zero-LLM replay.  It keeps the persisted latest5 judge signal and the persisted
MR ``base_mr`` fixed, then changes only how the policy overlay is remembered:

* hard_latch: canonical H10 + noPricedRefresh.
* soft_decay: overwrite with the latest accepted adj, then decay the overlay.
* accum_cell: decay the old cell and add accepted adj, with an absolute cap.
* valve_accum: same as accum_cell, but long inputs are discounted while short
  inputs enter at full size.

This tests the hypothesis that the LSTM-like memory belongs at the position
cell layer rather than in the prompt brief.
"""

from __future__ import annotations

import argparse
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

H = 10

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


def accepted_adj(row: dict, *, use_already_priced: bool = True) -> float:
    adj = float(row.get("policy_adj") or 0.0)
    if abs(adj) <= 1e-9:
        return 0.0
    if use_already_priced and parse_bool(row.get("policy_already_priced")):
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


def hard_latch_weights(rows: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    overlay = 0.0
    remaining = 0
    weights = {}
    stats = {"fires": 0, "accepted": 0, "avg_abs_cell": 0.0, "clipped_days": 0}
    abs_cells = []
    for row in rows:
        date = str(row["trade_date"])[:10]
        base = clip01(float(row.get("base_mr") or 0.0))
        raw_adj = float(row.get("policy_adj") or 0.0)
        adj = accepted_adj(row)
        if abs(raw_adj) > 1e-9:
            stats["fires"] += 1
        if abs(adj) > 1e-9:
            stats["accepted"] += 1
            overlay = adj
            remaining = H
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        target = base + overlay
        if target != clip01(target):
            stats["clipped_days"] += 1
        weights[date] = clip01(target)
        abs_cells.append(abs(overlay))
    stats["avg_abs_cell"] = sum(abs_cells) / len(abs_cells) if abs_cells else 0.0
    return weights, stats


def soft_decay_weights(rows: list[dict], lam: float) -> tuple[dict[str, float], dict[str, float]]:
    cell = 0.0
    weights = {}
    stats = {"fires": 0, "accepted": 0, "avg_abs_cell": 0.0, "clipped_days": 0}
    abs_cells = []
    for row in rows:
        date = str(row["trade_date"])[:10]
        base = clip01(float(row.get("base_mr") or 0.0))
        raw_adj = float(row.get("policy_adj") or 0.0)
        adj = accepted_adj(row)
        if abs(raw_adj) > 1e-9:
            stats["fires"] += 1
        if abs(adj) > 1e-9:
            stats["accepted"] += 1
            cell = adj
        else:
            cell *= lam
            if abs(cell) < 1e-5:
                cell = 0.0
        target = base + cell
        if target != clip01(target):
            stats["clipped_days"] += 1
        weights[date] = clip01(target)
        abs_cells.append(abs(cell))
    stats["avg_abs_cell"] = sum(abs_cells) / len(abs_cells) if abs_cells else 0.0
    return weights, stats


def accum_cell_weights(
    rows: list[dict],
    *,
    lam: float,
    cap: float,
    long_scale: float,
    short_scale: float = 1.0,
) -> tuple[dict[str, float], dict[str, float]]:
    cell = 0.0
    weights = {}
    stats = {
        "fires": 0,
        "accepted": 0,
        "long_in": 0,
        "short_in": 0,
        "avg_abs_cell": 0.0,
        "clipped_days": 0,
    }
    abs_cells = []
    for row in rows:
        date = str(row["trade_date"])[:10]
        base = clip01(float(row.get("base_mr") or 0.0))
        raw_adj = float(row.get("policy_adj") or 0.0)
        adj = accepted_adj(row)
        if abs(raw_adj) > 1e-9:
            stats["fires"] += 1
        cell *= lam
        if abs(adj) > 1e-9:
            stats["accepted"] += 1
            if adj > 0:
                stats["long_in"] += 1
                cell += long_scale * adj
            else:
                stats["short_in"] += 1
                cell += short_scale * adj
            cell = clip_abs(cell, cap)
        if abs(cell) < 1e-5:
            cell = 0.0
        target = base + cell
        if target != clip01(target):
            stats["clipped_days"] += 1
        weights[date] = clip01(target)
        abs_cells.append(abs(cell))
    stats["avg_abs_cell"] = sum(abs_cells) / len(abs_cells) if abs_cells else 0.0
    return weights, stats


def load_panel_rows() -> list[dict]:
    out = []
    for year, label, rid in PANEL:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        if not rows:
            raise ValueError(f"No rows for {rid}")
        ticker = str(rows[0]["ticker"])
        dates = [str(r["trade_date"])[:10] for r in rows]
        out.append(
            {
                "year": year,
                "label": label,
                "run_id": rid,
                "ticker": ticker,
                "start": dates[0],
                "end": dates[-1],
                "rows": rows,
                "base_ret": ret_pct(ticker, dates[0], dates[-1], base_weights(rows)),
            }
        )
    return out


def evaluate_config(panel_rows: list[dict], config: dict, *, verbose: bool = False) -> dict:
    by_year: dict[int, list[float]] = defaultdict(list)
    details = []
    for item in panel_rows:
        mode = config["mode"]
        if mode == "hard_latch":
            weights, stats = hard_latch_weights(item["rows"])
        elif mode == "soft_decay":
            weights, stats = soft_decay_weights(item["rows"], config["lambda"])
        elif mode == "accum_cell":
            weights, stats = accum_cell_weights(
                item["rows"],
                lam=config["lambda"],
                cap=config["cap"],
                long_scale=config.get("long_scale", 1.0),
                short_scale=config.get("short_scale", 1.0),
            )
        else:
            raise ValueError(f"unknown mode={mode}")
        ret = ret_pct(item["ticker"], item["start"], item["end"], weights)
        edge = ret - item["base_ret"]
        by_year[item["year"]].append(edge)
        details.append(
            {
                "year": item["year"],
                "label": item["label"],
                "edge": edge,
                "ret": ret,
                **stats,
            }
        )
    means = {year: sum(vals) / len(vals) for year, vals in sorted(by_year.items())}
    result = {
        "config": config,
        "means": means,
        "avg": sum(means.values()) / len(means),
        "min_year": min(means.values()),
        "details": details,
    }
    if verbose:
        print_detail(result)
    return result


def config_label(config: dict) -> str:
    mode = config["mode"]
    if mode == "hard_latch":
        return "hard_latch_H10"
    if mode == "soft_decay":
        return f"soft_decay_lam{config['lambda']:.2f}"
    return (
        f"accum_lam{config['lambda']:.2f}_cap{config['cap']:.2f}"
        f"_long{config.get('long_scale', 1.0):.2f}_short{config.get('short_scale', 1.0):.2f}"
    )


def print_detail(result: dict) -> None:
    label = config_label(result["config"])
    print(f"\n=== {label} | ex-realestate | noPricedRefresh ===")
    print(
        f"{'year':<5} {'ind':<11} {'edge':>8} {'fires':>5} {'acc':>5} "
        f"{'long':>5} {'short':>5} {'abs_cell':>9} {'clip':>5}"
    )
    for d in result["details"]:
        print(
            f"{d['year']:<5} {d['label']:<11} {d['edge']:+7.2f}p "
            f"{int(d.get('fires', 0)):5d} {int(d.get('accepted', 0)):5d} "
            f"{int(d.get('long_in', 0)):5d} {int(d.get('short_in', 0)):5d} "
            f"{float(d.get('avg_abs_cell', 0.0)):9.3f} {int(d.get('clipped_days', 0)):5d}"
        )
    means = result["means"]
    print("basket:", " ".join(f"{year}={means[year]:+.2f}pp" for year in sorted(means)))


def print_summary(results: list[dict], baseline: dict) -> None:
    print("\n=== Summary vs hard_latch_H10 ===")
    print(
        f"{'config':<46} {'2023':>8} {'2024':>8} {'2025':>8} "
        f"{'avg':>8} {'d2023':>8} {'d2024':>8} {'d2025':>8}"
    )
    b = baseline["means"]
    for r in results:
        m = r["means"]
        print(
            f"{config_label(r['config']):<46} "
            f"{m[2023]:+8.2f} {m[2024]:+8.2f} {m[2025]:+8.2f} {r['avg']:+8.2f} "
            f"{m[2023]-b[2023]:+8.2f} {m[2024]-b[2024]:+8.2f} {m[2025]-b[2025]:+8.2f}"
        )


def candidate_configs(args: argparse.Namespace) -> list[dict]:
    configs = [
        {"mode": "hard_latch"},
        {"mode": "soft_decay", "lambda": 0.85},
        {"mode": "soft_decay", "lambda": 0.90},
        {"mode": "accum_cell", "lambda": 0.85, "cap": 0.50, "long_scale": 1.0, "short_scale": 1.0},
        {"mode": "accum_cell", "lambda": 0.90, "cap": 0.60, "long_scale": 1.0, "short_scale": 1.0},
    ]
    if not args.scan:
        for scale in (0.25, 0.50, 0.75):
            configs.append(
                {
                    "mode": "accum_cell",
                    "lambda": 0.90,
                    "cap": 0.60,
                    "long_scale": scale,
                    "short_scale": 1.0,
                }
            )
        return configs
    for lam in (0.80, 0.85, 0.90, 0.93):
        for cap in (0.40, 0.50, 0.60, 0.70):
            for long_scale in (0.0, 0.25, 0.50, 0.75, 1.0):
                configs.append(
                    {
                        "mode": "accum_cell",
                        "lambda": lam,
                        "cap": cap,
                        "long_scale": long_scale,
                        "short_scale": 1.0,
                    }
                )
    return configs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", action="store_true", help="scan lambda/cap/long-scale grid")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--detail", action="store_true", help="print per-industry details for all listed configs")
    args = parser.parse_args()

    panel_rows = load_panel_rows()
    results = []
    for config in candidate_configs(args):
        results.append(evaluate_config(panel_rows, config, verbose=args.detail))

    baseline = next(r for r in results if r["config"]["mode"] == "hard_latch")
    canonical = [
        r
        for r in results
        if r["config"]["mode"] != "accum_cell"
        or (
            r["config"].get("lambda") in {0.85, 0.90}
            and r["config"].get("cap") in {0.50, 0.60}
            and r["config"].get("long_scale") in {0.25, 0.50, 0.75, 1.0}
        )
    ]
    print_summary(canonical, baseline)

    if args.scan:
        scanned = [r for r in results if r["config"]["mode"] == "accum_cell"]
        b = baseline["means"]
        print(f"\n=== Top {args.top} by 3-year average edge ===")
        print(f"{'config':<46} {'2023':>8} {'2024':>8} {'2025':>8} {'avg':>8} {'min_d':>8}")
        for r in sorted(scanned, key=lambda x: (x["avg"], x["min_year"]), reverse=True)[: args.top]:
            m = r["means"]
            min_delta = min(m[y] - b[y] for y in m)
            print(
                f"{config_label(r['config']):<46} "
                f"{m[2023]:+8.2f} {m[2024]:+8.2f} {m[2025]:+8.2f} {r['avg']:+8.2f} {min_delta:+8.2f}"
            )
        print(f"\n=== Top {args.top} among configs with 2023 >= baseline 2023 ===")
        viable = [r for r in scanned if r["means"][2023] >= b[2023] - 1e-9]
        if not viable:
            print("(none)")
        for r in sorted(viable, key=lambda x: (x["avg"], x["means"][2024], x["means"][2025]), reverse=True)[: args.top]:
            m = r["means"]
            print(
                f"{config_label(r['config']):<46} "
                f"{m[2023]:+8.2f} {m[2024]:+8.2f} {m[2025]:+8.2f} {r['avg']:+8.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
