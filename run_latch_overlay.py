"""Replay persisted policy modulation rows with a latched policy overlay.

This script does not call an LLM and does not materialize new database rows.
It reads ``daily_decisions`` rows from existing ``source=policy_modulation``
runs, keeps the MEAN_REVERT base fixed via each row's ``base_mr``, and compares:

    MR base / old pulse / latched overlay / long-only policy sleeve / B&H

Pass decision_run_id values explicitly so the experimental cohort is visible at
the command line instead of baked into the script.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from typing import Iterable

import tradingagents  # noqa: F401
import run_modulation_basket as basket
from tradingagents import storage


ARM_ORDER = ("mr", "pulse", "latch", "sleeve", "bh")
ARM_LABELS = {
    "mr": "MR(base)",
    "pulse": "old pulse",
    "latch": "latch overlay",
    "sleeve": "policy sleeve",
    "bh": "B&H",
}

SLUG_LABELS = {
    "auto": "auto",
    "computer": "computer",
    "nonbank_finance": "nonbank_finance",
    "realestate": "realestate",
    "medical": "medical",
    "power_equipment": "power_equipment",
    "social_service": "social_service",
    "transport": "transport",
    "electronics": "electronics",
}


@dataclass(frozen=True)
class RunMeta:
    run_id: str
    ticker: str
    slug: str
    label: str
    year: int
    start: str
    end: str
    row_count: int


@dataclass(frozen=True)
class GateConfig:
    tradable_threshold: float = 0.0
    exclude_states: tuple[str, ...] = ()
    adaptive_horizon: bool = False
    use_already_priced: bool = False
    horizon_map: dict[str, int] | None = None
    label: str = "tau0"


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def parse_horizons(raw: str) -> list[int]:
    horizons = []
    for piece in raw.split(","):
        piece = piece.strip()
        if not piece:
            continue
        value = int(piece)
        if value <= 0:
            raise ValueError("Horizons must be positive integers.")
        horizons.append(value)
    if not horizons:
        raise ValueError("At least one horizon is required.")
    return horizons


def parse_floats(raw: str) -> list[float]:
    values = []
    for piece in raw.split(","):
        piece = piece.strip()
        if not piece:
            continue
        values.append(float(piece))
    if not values:
        raise ValueError("At least one threshold is required.")
    return values


def parse_states(raw: str) -> tuple[str, ...]:
    return tuple(piece.strip() for piece in raw.split(",") if piece.strip())


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def parse_horizon_map(raw: str) -> dict[str, int]:
    out = {"short": 3, "mid": 5, "long": 10}
    if not raw:
        return out
    for piece in raw.split(","):
        piece = piece.strip()
        if not piece:
            continue
        key, value = piece.split("=", 1)
        key = key.strip()
        if key not in {"short", "mid", "long"}:
            raise ValueError(f"Unknown horizon key {key!r}; expected short/mid/long.")
        parsed = int(value)
        if parsed <= 0:
            raise ValueError("Horizon map values must be positive integers.")
        out[key] = parsed
    return out


def gate_label(
    *,
    tau: float,
    exclude_states: tuple[str, ...],
    adaptive_horizon: bool,
    use_already_priced: bool,
) -> str:
    parts = [f"tau{tau:g}"]
    if exclude_states:
        parts.append(f"nostate:{'+'.join(exclude_states)}")
    if adaptive_horizon:
        parts.append("adaptiveH")
    if use_already_priced:
        parts.append("noPricedRefresh")
    return "_".join(parts)


def parse_slug_year(run_id: str, fallback_date: str) -> tuple[str, int]:
    match = re.search(r"mod(?P<year>20\d{2})(?:h\d+)?_(?P<slug>.+?)_mr_policy_", run_id)
    if match:
        return match.group("slug"), int(match.group("year"))
    match = re.search(r"(?P<slug>[a-z0-9_]+?)(?:\d{6})?_mr_policy_", run_id)
    if match:
        return match.group("slug"), int(str(fallback_date)[:4])
    return run_id, int(str(fallback_date)[:4])


def list_policy_modulation_runs() -> list[RunMeta]:
    rows = storage.docs().find(
        "daily_decisions",
        {"source": "policy_modulation"},
        sort=[("decision_run_id", 1), ("trade_date", 1)],
    )
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        rid = str(row.get("decision_run_id") or "")
        if rid:
            grouped.setdefault(rid, []).append(row)
    return [run_meta(rid, run_rows) for rid, run_rows in sorted(grouped.items())]


def load_run_rows(run_id: str) -> list[dict]:
    rows = storage.docs().find(
        "daily_decisions",
        {"decision_run_id": run_id},
        sort=[("trade_date", 1)],
    )
    if not rows:
        raise ValueError(f"No daily_decisions rows for run_id={run_id}")
    sources = {str(row.get("source") or "") for row in rows}
    if "policy_modulation" not in sources:
        raise ValueError(f"run_id={run_id} is not a policy_modulation run: sources={sorted(sources)}")
    validate_rows(run_id, rows)
    return rows


def validate_rows(run_id: str, rows: list[dict]) -> None:
    required = ("ticker", "trade_date", "base_mr", "target_position", "policy_adj")
    missing: dict[str, list[str]] = {}
    for row in rows:
        date = str(row.get("trade_date") or "?")
        absent = [field for field in required if field not in row]
        if absent:
            missing[date] = absent
    if missing:
        sample = "; ".join(f"{date}:{fields}" for date, fields in list(missing.items())[:5])
        raise ValueError(f"run_id={run_id} missing required fields: {sample}")
    tickers = {str(row.get("ticker")) for row in rows}
    if len(tickers) != 1:
        raise ValueError(f"run_id={run_id} has multiple tickers: {sorted(tickers)}")


def run_meta(run_id: str, rows: list[dict]) -> RunMeta:
    ticker = str(rows[0].get("ticker"))
    dates = [str(row["trade_date"]) for row in rows if row.get("trade_date")]
    start, end = min(dates), max(dates)
    slug, year = parse_slug_year(run_id, start)
    return RunMeta(
        run_id=run_id,
        ticker=ticker,
        slug=slug,
        label=SLUG_LABELS.get(slug, slug),
        year=year,
        start=start,
        end=end,
        row_count=len(rows),
    )


def base_mr_weights(rows: Iterable[dict]) -> dict[str, float]:
    return {str(row["trade_date"]): clip01(float(row.get("base_mr") or 0.0)) for row in rows}


def pulse_weights(rows: Iterable[dict]) -> dict[str, float]:
    return {str(row["trade_date"]): clip01(float(row.get("target_position") or 0.0)) for row in rows}


def latch_overlay_weights(
    rows: Iterable[dict],
    horizon: int,
    *,
    gate: GateConfig | None = None,
    force_zero_policy: bool = False,
) -> dict[str, float]:
    gate = gate or GateConfig()
    overlay = 0.0
    remaining = 0
    weights: dict[str, float] = {}
    for row in rows:
        date = str(row["trade_date"])
        adj = 0.0 if force_zero_policy else float(row.get("policy_adj") or 0.0)
        tradable = float(row.get("policy_tradable") or 0.0)
        state = str(row.get("policy_state") or "")
        already_priced = parse_bool(row.get("policy_already_priced"))
        passes_gate = (
            tradable >= gate.tradable_threshold
            and state not in set(gate.exclude_states)
            and not (gate.use_already_priced and already_priced)
        )
        if abs(adj) > 1e-9 and passes_gate:
            overlay = adj
            if gate.adaptive_horizon:
                expected = str(row.get("policy_expected_horizon") or "").lower()
                remaining = (gate.horizon_map or {}).get(expected, horizon)
            else:
                remaining = horizon
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        weights[date] = clip01(float(row.get("base_mr") or 0.0) + overlay)
    return weights


def policy_sleeve_weights(rows: Iterable[dict], horizon: int, *, gate: GateConfig | None = None) -> dict[str, float]:
    gate = gate or GateConfig()
    sleeve = 0.0
    remaining = 0
    weights: dict[str, float] = {}
    for row in rows:
        date = str(row["trade_date"])
        adj = float(row.get("policy_adj") or 0.0)
        tradable = float(row.get("policy_tradable") or 0.0)
        state = str(row.get("policy_state") or "")
        already_priced = parse_bool(row.get("policy_already_priced"))
        passes_gate = (
            tradable >= gate.tradable_threshold
            and state not in set(gate.exclude_states)
            and not (gate.use_already_priced and already_priced)
        )
        if abs(adj) > 1e-9 and passes_gate:
            sleeve = max(0.0, adj)
            if gate.adaptive_horizon:
                expected = str(row.get("policy_expected_horizon") or "").lower()
                remaining = (gate.horizon_map or {}).get(expected, horizon)
            else:
                remaining = horizon
        elif remaining > 0:
            remaining -= 1
        else:
            sleeve = 0.0
        weights[date] = min(1.0, sleeve)
    return weights


def target_turnover(weights: dict[str, float]) -> float:
    prev = 0.0
    total = 0.0
    for date in sorted(weights):
        current = float(weights[date])
        total += abs(current - prev)
        prev = current
    return total


def assert_policy_off_equals_mr(rows: list[dict], horizon: int) -> None:
    mr = base_mr_weights(rows)
    off = latch_overlay_weights(rows, horizon, force_zero_policy=True)
    bad = [date for date in sorted(mr) if abs(mr[date] - off.get(date, -999.0)) > 1e-12]
    if bad:
        first = bad[0]
        raise AssertionError(
            f"policy-off latch self-check failed at {first}: mr={mr[first]} latch_off={off.get(first)}"
        )


def run_backtest(ticker: str, start: str, end: str, weights: dict[str, float] | None = None, *, buy_hold: bool = False) -> dict:
    old_start, old_end = basket.START, basket.END
    try:
        basket.START, basket.END = start, end
        strategy = basket.BuyAndHold(ts_code=ticker) if buy_hold else basket.TW(ts_code=ticker, weights=weights or {})
        return basket._bt(ticker, strategy)
    finally:
        basket.START, basket.END = old_start, old_end


def evaluate_run(rows: list[dict], meta: RunMeta, horizon: int, gate: GateConfig | None = None) -> dict:
    gate = gate or GateConfig()
    assert_policy_off_equals_mr(rows, horizon)
    weights = {
        "mr": base_mr_weights(rows),
        "pulse": pulse_weights(rows),
        "latch": latch_overlay_weights(rows, horizon, gate=gate),
        "sleeve": policy_sleeve_weights(rows, horizon, gate=gate),
    }
    arms: dict[str, dict] = {}
    for key, series in weights.items():
        arms[key] = {
            "metrics": run_backtest(meta.ticker, meta.start, meta.end, series),
            "turnover": target_turnover(series),
        }
    arms["bh"] = {
        "metrics": run_backtest(meta.ticker, meta.start, meta.end, buy_hold=True),
        "turnover": 1.0,
    }
    return {
        "meta": meta,
        "horizon": horizon,
        "gate": gate,
        "arms": arms,
        "nonzero_adj": sum(1 for row in rows if abs(float(row.get("policy_adj") or 0.0)) > 1e-9),
        "eligible_adj": sum(
            1 for row in rows
            if abs(float(row.get("policy_adj") or 0.0)) > 1e-9
            and float(row.get("policy_tradable") or 0.0) >= gate.tradable_threshold
            and str(row.get("policy_state") or "") not in set(gate.exclude_states)
            and not (gate.use_already_priced and parse_bool(row.get("policy_already_priced")))
        ),
    }


def metric_value(result: dict, arm: str, key: str) -> float:
    return float(result["arms"][arm]["metrics"][key])


def arm_turnover(result: dict, arm: str) -> float:
    return float(result["arms"][arm]["turnover"])


def fmt_pct(value: float) -> str:
    return f"{value * 100:+.2f}%"


def fmt_pp(value: float) -> str:
    return f"{value * 100:+.2f}pp"


def print_run_table(result: dict) -> None:
    meta: RunMeta = result["meta"]
    horizon = result["horizon"]
    gate: GateConfig = result["gate"]
    mr_ret = metric_value(result, "mr", "total_return")
    pulse_ret = metric_value(result, "pulse", "total_return")
    print(
        f"\n=== {meta.year} {meta.label} {meta.ticker} | H={horizon} | gate={gate.label} | "
        f"{meta.start}..{meta.end} | rows={meta.row_count} | fires={result['nonzero_adj']} "
        f"| eligible={result['eligible_adj']} ==="
    )
    print(meta.run_id)
    print(
        f"{'arm':<16} {'total_ret':>10} {'sharpe':>9} {'maxDD':>10} "
        f"{'turnover':>10} {'edge_vs_MR':>12} {'vs_pulse':>10}"
    )
    for arm in ARM_ORDER:
        metrics = result["arms"][arm]["metrics"]
        ret = float(metrics["total_return"])
        edge_vs_mr = ret - mr_ret
        vs_pulse = ret - pulse_ret
        print(
            f"{ARM_LABELS[arm]:<16} {fmt_pct(ret):>10} {float(metrics['sharpe']):>9.3f} "
            f"{fmt_pct(float(metrics['max_drawdown'])):>10} {arm_turnover(result, arm):>10.4f} "
            f"{fmt_pp(edge_vs_mr):>12} {fmt_pp(vs_pulse):>10}"
        )


def print_sensitivity(results: list[dict]) -> None:
    if not results:
        return
    meta: RunMeta = results[0]["meta"]
    gate: GateConfig = results[0]["gate"]
    print(f"\n--- H sensitivity: {meta.year} {meta.label} {meta.ticker} gate={gate.label} ---")
    print(f"{'H':>3} {'pulse_edge':>12} {'latch_edge':>12} {'latch-pulse':>13} {'sleeve_ret':>11} {'latch_turn':>11}")
    for result in results:
        mr_ret = metric_value(result, "mr", "total_return")
        pulse_ret = metric_value(result, "pulse", "total_return")
        latch_ret = metric_value(result, "latch", "total_return")
        sleeve_ret = metric_value(result, "sleeve", "total_return")
        print(
            f"{result['horizon']:>3} {fmt_pp(pulse_ret - mr_ret):>12} "
            f"{fmt_pp(latch_ret - mr_ret):>12} {fmt_pp(latch_ret - pulse_ret):>13} "
            f"{fmt_pct(sleeve_ret):>11} {arm_turnover(result, 'latch'):>11.4f}"
        )


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def print_basket_summary(all_results: list[dict]) -> None:
    print("\n=== Equal-weight basket means by year, H, and gate ===")
    years = sorted({result["meta"].year for result in all_results})
    horizons = sorted({result["horizon"] for result in all_results})
    gates = sorted({result["gate"].label for result in all_results})
    for year in years:
        for gate_label in gates:
            for horizon in horizons:
                subset = [
                    r for r in all_results
                    if r["meta"].year == year and r["horizon"] == horizon and r["gate"].label == gate_label
                ]
                if not subset:
                    continue
                mr_avg = average([metric_value(r, "mr", "total_return") for r in subset])
                pulse_avg = average([metric_value(r, "pulse", "total_return") for r in subset])
                print(f"\n--- year={year} H={horizon} gate={gate_label} n={len(subset)} ---")
                print(
                    f"{'arm':<16} {'ret_avg':>10} {'sharpe_avg':>11} {'maxDD_avg':>11} "
                    f"{'turn_avg':>10} {'edge_vs_MR':>12} {'vs_pulse':>10}"
                )
                for arm in ARM_ORDER:
                    ret_avg = average([metric_value(r, arm, "total_return") for r in subset])
                    sharpe_avg = average([metric_value(r, arm, "sharpe") for r in subset])
                    dd_avg = average([metric_value(r, arm, "max_drawdown") for r in subset])
                    turn_avg = average([arm_turnover(r, arm) for r in subset])
                    print(
                        f"{ARM_LABELS[arm]:<16} {fmt_pct(ret_avg):>10} {sharpe_avg:>11.3f} "
                        f"{fmt_pct(dd_avg):>11} {turn_avg:>10.4f} "
                        f"{fmt_pp(ret_avg - mr_avg):>12} {fmt_pp(ret_avg - pulse_avg):>10}"
                    )


def print_gate_scan(all_results: list[dict]) -> None:
    print("\n=== Gate scan: latch overlay edge ===")
    years = sorted({result["meta"].year for result in all_results})
    horizons = sorted({result["horizon"] for result in all_results})
    gates = sorted({result["gate"].label for result in all_results})
    print(f"{'year':>4} {'H':>3} {'gate':<18} {'n':>2} {'latch_ret':>10} {'edge_vs_MR':>12} {'vs_pulse':>10} {'pos_vs_pulse':>12}")
    for year in years:
        for horizon in horizons:
            for gate_label in gates:
                subset = [
                    r for r in all_results
                    if r["meta"].year == year and r["horizon"] == horizon and r["gate"].label == gate_label
                ]
                if not subset:
                    continue
                mr_avg = average([metric_value(r, "mr", "total_return") for r in subset])
                pulse_avg = average([metric_value(r, "pulse", "total_return") for r in subset])
                latch_avg = average([metric_value(r, "latch", "total_return") for r in subset])
                pos_vs_pulse = sum(
                    1 for r in subset
                    if metric_value(r, "latch", "total_return") > metric_value(r, "pulse", "total_return")
                )
                print(
                    f"{year:>4} {horizon:>3} {gate_label:<18} {len(subset):>2} "
                    f"{fmt_pct(latch_avg):>10} {fmt_pp(latch_avg - mr_avg):>12} "
                    f"{fmt_pp(latch_avg - pulse_avg):>10} {pos_vs_pulse:>5}/{len(subset):<6}"
                )


def print_run_list() -> None:
    print("decision_run_id\trows\tticker\tstart\tend")
    for meta in list_policy_modulation_runs():
        print(f"{meta.run_id}\t{meta.row_count}\t{meta.ticker}\t{meta.start}\t{meta.end}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="*", help="decision_run_id values to replay")
    parser.add_argument("--run-id", action="append", default=[], help="decision_run_id; may be repeated")
    parser.add_argument("--horizons", default="3,5,10", help="comma-separated holding horizons, default: 3,5,10")
    parser.add_argument("--tradable-threshold", type=float, default=0.0, help="minimum policy_tradable required to refresh latch/sleeve")
    parser.add_argument("--scan-tradable-thresholds", default=None, help="comma-separated thresholds to scan, e.g. 0,0.3,0.5,0.7")
    parser.add_argument("--exclude-states", default="", help="comma-separated policy_state values that cannot refresh latch/sleeve")
    parser.add_argument("--adaptive-horizon", action="store_true", help="use row.policy_expected_horizon to choose H from --horizon-map")
    parser.add_argument("--use-already-priced", action="store_true", help="policy_already_priced=True rows do not refresh latch/sleeve")
    parser.add_argument("--horizon-map", default="short=3,mid=5,long=10", help="mapping for --adaptive-horizon, default short=3,mid=5,long=10")
    parser.add_argument("--scan-step2-variants", action="store_true", help="scan current, adaptiveH only, already_priced only, and both")
    parser.add_argument("--no-detail", action="store_true", help="skip per-run 5-arm tables and print summaries only")
    parser.add_argument("--list-runs", action="store_true", help="list source=policy_modulation runs and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_runs:
        print_run_list()
        return 0

    run_ids = [*args.run_id, *args.run_ids]
    if not run_ids:
        print("Pass one or more decision_run_id values, or use --list-runs.", file=sys.stderr)
        return 2

    horizons = parse_horizons(args.horizons)
    exclude_states = parse_states(args.exclude_states)
    horizon_map = parse_horizon_map(args.horizon_map)
    if args.scan_tradable_thresholds:
        taus = parse_floats(args.scan_tradable_thresholds)
    else:
        taus = [args.tradable_threshold]
    gates = []
    for tau in taus:
        if args.scan_step2_variants:
            variants = (
                (False, False),
                (True, False),
                (False, True),
                (True, True),
            )
        else:
            variants = ((args.adaptive_horizon, args.use_already_priced),)
        for adaptive_horizon, use_already_priced in variants:
            gates.append(GateConfig(
                tradable_threshold=tau,
                exclude_states=exclude_states,
                adaptive_horizon=adaptive_horizon,
                use_already_priced=use_already_priced,
                horizon_map=horizon_map,
                label=gate_label(
                    tau=tau,
                    exclude_states=exclude_states,
                    adaptive_horizon=adaptive_horizon,
                    use_already_priced=use_already_priced,
                ),
            ))
    all_results: list[dict] = []
    for gate in gates:
        for run_id in run_ids:
            rows = load_run_rows(run_id)
            meta = run_meta(run_id, rows)
            per_run_results = []
            for horizon in horizons:
                result = evaluate_run(rows, meta, horizon, gate)
                if not args.no_detail:
                    print_run_table(result)
                per_run_results.append(result)
                all_results.append(result)
            if not args.no_detail:
                print_sensitivity(per_run_results)

    print_basket_summary(all_results)
    print_gate_scan(all_results)
    print("\nNote: policy sleeve is long-only. Short policy signals become zero weight there; derisking value is read from latch overlay versus MR.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
