"""Fixed-parameter SimpleOverlay comparison on common base strategies.

This is the policy-overlay counterpart to ``evaluate_external_method_baselines``.
It does not let a sparse external ``buy`` replace a base strategy forever.
Instead, every external method drives the same small state machine:

* explicit buy/sell/hold -> +1/-1/0 and overwrites the old state;
* no-policy days preserve the current non-neutral state;
* a non-neutral state lasts at most H trading days;
* buy: base + rho * (1 - base), sell: (1 - rho) * base, neutral: base.

The fixed run intentionally has no parameter selection.  Its settings are
``H=10`` and ``rho=0.60``: the Fixed Gate horizon and its documented 0.60
risk budget.  The later walk-forward study may select only from the declared
H/rho grid using prior twelve-month BacktestEngine marginal returns.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import codex_tmp.evaluate_latest5_conditional_booster_20260704 as ev
import codex_tmp.evaluate_policy_gate_execution_audit_20260705 as audit
import codex_tmp.evaluate_policy_gate_execution_walkforward_select_20260706 as execution_wf
import codex_tmp.evaluate_policy_gate_walkforward_20260705 as wf
from codex_tmp.evaluate_latest5_conditional_booster_strict_pit_20260704 import PIT_PANEL


OUT_DIR = ROOT / "codex_tmp" / "aaai_external_overlay_fixed"
ACTION_DIR = ROOT / "codex_tmp" / "aaai_external_baselines"
POLICY_GATE_DETAIL = (
    ROOT / "codex_tmp" / "aaai_policy_gate_execution_wf_select" / "execution_wf_select_detail_2024_2025.csv"
)
BASES = ("B&H", "MR", "TREND", "DEFENSIVE")
EXTERNAL_METHODS = (
    "dictionary",
    "chinese_financial_plm",
    "direct_llm",
    "text_to_return",
    "policy_only_finmem",
    "policy_only_finagent",
)
METHOD_LABELS = {
    "base_only": "Base only",
    "dictionary": "Base + Dictionary",
    "chinese_financial_plm": "Base + Chinese Financial PLM",
    "direct_llm": "Base + Direct LLM",
    "text_to_return": "Base + Text-to-Return",
    "policy_only_finmem": "Base + Policy-only FinMem",
    "policy_only_finagent": "Base + Policy-only FinAgent",
    "policygate_fixed": "Base + PolicyGate Fixed",
    "policygate_exec_wf": "Base + PolicyGate Exec-WF",
}
METRICS = (
    "total_return", "annual_return", "sharpe", "max_drawdown", "calmar",
    "trades", "win_rate", "avg_exposure", "total_fees", "turnover", "days",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in materialized:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_explicit_actions(action_dir: Path, methods: Iterable[str]) -> dict[str, dict[tuple[str, str], str]]:
    """Load only explicit policy-day actions; no-policy day holds are ignored."""

    result: dict[str, dict[tuple[str, str], str]] = {}
    for method in methods:
        path = action_dir / f"daily_actions_{method}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing cached action file: {path}")
        actions: dict[tuple[str, str], str] = {}
        for row in read_csv(path):
            if int(float(row.get("event_count") or 0)) <= 0:
                continue
            action = str(row.get("final_action") or "hold").strip().lower()
            if action not in {"buy", "hold", "sell"}:
                raise ValueError(f"Unexpected action {action!r} in {path}")
            actions[(str(row["industry_key"]), str(row["date"])[:10])] = action
        result[method] = actions
    return result


def simple_overlay_weights(
    item: dict[str, Any],
    *,
    method: str,
    explicit_actions: dict[tuple[str, str], str],
    horizon: int,
    rho: float,
    base_name: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Apply the preregistered SimpleOverlay state machine to one sector-year."""

    state = 0
    expiry_index = -1
    weights: dict[str, float] = {}
    audit_rows: list[dict[str, Any]] = []
    industry = str(item["label"])

    for index, row in enumerate(item["rows"]):
        day = str(row["trade_date"])[:10]
        base_weight = clip01(float(row.get("base_mr") or 0.0))
        explicit = explicit_actions.get((industry, day))
        if explicit == "buy":
            state, expiry_index = 1, index + horizon - 1
        elif explicit == "sell":
            state, expiry_index = -1, index + horizon - 1
        elif explicit == "hold":
            # An explicit neutral response cancels the prior overlay now.
            state, expiry_index = 0, -1
        elif state and index > expiry_index:
            state, expiry_index = 0, -1

        if state > 0:
            final_weight = base_weight + rho * (1.0 - base_weight)
        elif state < 0:
            final_weight = (1.0 - rho) * base_weight
        else:
            final_weight = base_weight
        final_weight = clip01(final_weight)
        weights[day] = final_weight
        audit_rows.append(
            {
                "base": base_name,
                "method": method,
                "year": item["year"],
                "industry_key": industry,
                "ticker": item["ticker"],
                "date": day,
                "base_weight": base_weight,
                "explicit_action": explicit or "",
                "policy_state": state,
                "state_expiry_index": expiry_index if state else "",
                "target_weight": final_weight,
                "horizon_h": horizon,
                "rho": rho,
            }
        )
    return weights, audit_rows


def metric_row(*, base: str, arm: str, source: str, item: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "base": base,
        "arm": arm,
        "Method": METHOD_LABELS[arm],
        "source": source,
        "year": item["year"],
        "industry_key": item["label"],
        "ticker": item["ticker"],
        "run_id": item["run_id"],
        "execution": "BacktestEngine_next_open_ETF_COSTS",
        "slippage_bps": 0.0,
        **metrics,
    }


def summarize(rows: list[dict[str, Any]], *, base: str, arm: str, source: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "base": base,
        "arm": arm,
        "Method": METHOD_LABELS[arm],
        "source": source,
        "Aggregation": f"mean_of_{len(rows)}_industry_year_BacktestEngine_runs",
        "sector_year_count": len(rows),
    }
    for field in METRICS:
        values = [number(row.get(field)) for row in rows]
        present = [value for value in values if value is not None]
        if field in {"trades", "total_fees", "days"}:
            out[field] = sum(present)
        else:
            out[field] = mean(present) if present else None
    return out


def add_edges(summary_rows: list[dict[str, Any]]) -> None:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows:
        grouped[str(row["base"])][str(row["arm"])] = row
    for arms in grouped.values():
        base_value = number(arms.get("base_only", {}).get("total_return"))
        fixed_value = number(arms.get("policygate_fixed", {}).get("total_return"))
        for row in arms.values():
            value = number(row.get("total_return"))
            row["edge_vs_base_pp"] = value - base_value if value is not None and base_value is not None else None
            row["edge_vs_fixed_pp"] = value - fixed_value if value is not None and fixed_value is not None else None


def load_policygate_reference(
    path: Path,
    bases: set[str],
    years: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Use the archived execution-selected Fixed/Exec-WF BacktestEngine arms verbatim."""

    if not path.exists():
        raise FileNotFoundError(f"Missing archived PolicyGate execution detail: {path}")
    arm_map = {
        "fixed_policy_gate": "policygate_fixed",
        "walk_forward_gate_execution_selected": "policygate_exec_wf",
    }
    details: list[dict[str, Any]] = []
    for raw in read_csv(path):
        base = str(raw.get("base") or "")
        mapped_arm = arm_map.get(str(raw.get("arm") or ""))
        if (
            base not in bases
            or mapped_arm is None
            or int(raw["year"]) not in years
            or str(raw.get("slippage_bps")) != "0.0"
        ):
            continue
        metrics = {field: number(raw.get(field)) for field in METRICS}
        details.append(
            {
                "base": base,
                "arm": mapped_arm,
                "Method": METHOD_LABELS[mapped_arm],
                "source": "archived_policygate_execution_selected",
                "year": int(raw["year"]),
                "industry_key": raw["sector"],
                "ticker": raw["ticker"],
                "run_id": raw["run_id"],
                "execution": raw["execution"],
                "slippage_bps": number(raw.get("slippage_bps")),
                **metrics,
            }
        )
    expected = len(bases) * 2 * 5 * len(years)
    if len(details) != expected:
        raise RuntimeError(f"Expected {expected} archived PolicyGate detail rows; got {len(details)}.")
    summaries = []
    for base in sorted(bases):
        for arm in ("policygate_fixed", "policygate_exec_wf"):
            arm_rows = [row for row in details if row["base"] == base and row["arm"] == arm]
            summaries.append(summarize(arm_rows, base=base, arm=arm, source="archived_policygate_execution_selected"))
    return details, summaries


def validate_base_replay(generated: list[dict[str, Any]], reference_path: Path) -> list[dict[str, Any]]:
    """Confirm the newly generated base path matches the archived execution audit exactly."""

    reference = {}
    for raw in read_csv(reference_path):
        if str(raw.get("arm")) != "base_only" or str(raw.get("slippage_bps")) != "0.0":
            continue
        reference[(raw["base"], int(raw["year"]), raw["sector"])] = raw
    rows = []
    for item in generated:
        if item["arm"] != "base_only":
            continue
        key = (item["base"], int(item["year"]), item["industry_key"])
        expected = reference.get(key)
        delta = None if expected is None else number(item["total_return"]) - number(expected.get("total_return"))
        rows.append({
            "base": item["base"], "year": item["year"], "industry_key": item["industry_key"],
            "generated_total_return": item["total_return"],
            "archived_total_return": number(expected.get("total_return")) if expected else None,
            "difference_pp": delta,
            "matches_archived": expected is not None and abs(delta or 0.0) < 1e-8,
        })
    return rows


def run(
    *,
    bases: tuple[str, ...],
    methods: tuple[str, ...],
    years: set[int],
    horizon: int,
    rho: float,
    output_dir: Path,
    action_dir: Path = ACTION_DIR,
) -> None:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")

    # Use the exact strict-PIT panels and frozen cached A-share calendar used
    # by the archived execution-selected PolicyGate experiments.
    ev.PANEL = PIT_PANEL
    wf.ev.PANEL = PIT_PANEL
    wf.PANEL_BY_TIMING["leak0"] = PIT_PANEL
    _ = execution_wf.local_trading_days  # module import installs the local calendar hooks.

    explicit_by_method = load_explicit_actions(action_dir, methods)
    original_panel = ev.load_panel_rows()
    generated_detail: list[dict[str, Any]] = []
    overlay_audit: list[dict[str, Any]] = []

    for base in bases:
        print(f"running SimpleOverlay fixed | base={base}", flush=True)
        base_panel = wf.build_base_panel(original_panel, base)
        for item in base_panel:
            if int(item["year"]) not in years:
                continue
            base_weight = wf.base_weights(item)
            base_metrics = audit.run_engine(item, base_weight, slippage_bps=0.0)
            generated_detail.append(metric_row(base=base, arm="base_only", source="recomputed_common_engine", item=item, metrics=base_metrics))
            for method in methods:
                weights, audit_rows = simple_overlay_weights(
                    item,
                    method=method,
                    explicit_actions=explicit_by_method[method],
                    horizon=horizon,
                    rho=rho,
                    base_name=base,
                )
                metrics = audit.run_engine(item, weights, slippage_bps=0.0)
                generated_detail.append(metric_row(base=base, arm=method, source="simple_overlay_fixed", item=item, metrics=metrics))
                overlay_audit.extend(audit_rows)

    reference_detail, reference_summary = load_policygate_reference(POLICY_GATE_DETAIL, set(bases), years)
    generated_summary = []
    for base in bases:
        for arm in ("base_only", *methods):
            rows = [row for row in generated_detail if row["base"] == base and row["arm"] == arm]
            generated_summary.append(summarize(rows, base=base, arm=arm, source=rows[0]["source"]))
    summary = generated_summary + reference_summary
    add_edges(summary)

    weight_validation = []
    for row in overlay_audit:
        weight_validation.append({
            **row,
            "target_in_bounds": 0.0 <= float(row["target_weight"]) <= 1.0,
            "explicit_hold_resets_neutral": row["explicit_action"] != "hold" or row["policy_state"] == 0,
            "passed": 0.0 <= float(row["target_weight"]) <= 1.0 and (row["explicit_action"] != "hold" or row["policy_state"] == 0),
        })
    base_validation = validate_base_replay(generated_detail, POLICY_GATE_DETAIL)
    action_counts = []
    for base in bases:
        for method in methods:
            rows = [row for row in overlay_audit if row["base"] == base and row["method"] == method]
            counts = Counter(row["explicit_action"] or "no_policy" for row in rows)
            state_counts = Counter(str(row["policy_state"]) for row in rows)
            action_counts.append({
                "base": base, "method": method, "horizon_h": horizon, "rho": rho,
                **{f"action_{key}": counts[key] for key in ("buy", "hold", "sell", "no_policy")},
                **{f"state_{key}": state_counts[key] for key in ("-1", "0", "1")},
            })

    write_csv(output_dir / "simple_overlay_fixed_summary.csv", summary)
    write_csv(output_dir / "simple_overlay_fixed_detail.csv", generated_detail + reference_detail)
    write_csv(output_dir / "simple_overlay_fixed_daily_weights.csv", overlay_audit)
    write_csv(output_dir / "simple_overlay_fixed_weight_validation.csv", weight_validation)
    write_csv(output_dir / "simple_overlay_fixed_base_replay_validation.csv", base_validation)
    write_csv(output_dir / "simple_overlay_fixed_action_counts.csv", action_counts)
    write_json(
        output_dir / "simple_overlay_fixed_metadata.json",
        {
            "experiment": "unified_base_strategy_simple_overlay_fixed",
            "bases": list(bases),
            "external_methods": list(methods),
            "oos_years": sorted(years),
            "fixed_parameters": {"H": horizon, "rho": rho},
            "future_walk_forward_grid": {"H": [1, 5, 10, 20], "rho": [0.25, 0.5, 0.75, 1.0]},
            "state_machine": {
                "explicit_buy": "+1 and overwrites previous state",
                "explicit_hold": "0 and immediately resets state",
                "explicit_sell": "-1 and overwrites previous state",
                "no_policy_day": "state unchanged until expiry",
                "expiry": "state active for exactly H trading days including its explicit action day",
                "weights": {
                    "buy": "base + rho * (1 - base)",
                    "sell": "(1 - rho) * base",
                    "neutral": "base",
                },
            },
            "execution": "BacktestEngine; next_open; ETF_COSTS; A-share T+1; limit-up/down protection; terminal liquidation; long-only [0,1]",
            "slippage_bps": 0.0,
            "policygate_reference": str(POLICY_GATE_DETAIL),
            "external_action_source": str(action_dir),
            "reference_policygate_arms": "archived fixed_policy_gate and walk_forward_gate_execution_selected",
        },
    )
    print(f"wrote SimpleOverlay fixed artifacts to {output_dir.resolve()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--action-dir", default=str(ACTION_DIR))
    parser.add_argument("--bases", default=",".join(BASES))
    parser.add_argument("--methods", default=",".join(EXTERNAL_METHODS))
    parser.add_argument("--years", default="2025", help="Comma-separated OOS calendar years. Paper comparison defaults to 2025 only.")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--rho", type=float, default=0.60)
    args = parser.parse_args()
    bases = tuple(value.strip() for value in args.bases.split(",") if value.strip())
    methods = tuple(value.strip() for value in args.methods.split(",") if value.strip())
    years = {int(value.strip()) for value in args.years.split(",") if value.strip()}
    unknown_bases = sorted(set(bases) - set(BASES))
    unknown_methods = sorted(set(methods) - set(EXTERNAL_METHODS))
    if unknown_bases or unknown_methods:
        raise ValueError(f"unknown bases={unknown_bases}; unknown methods={unknown_methods}")
    if not years or not years <= {2024, 2025}:
        raise ValueError(f"Only strict-OOS years 2024 and 2025 are supported; got {sorted(years)}")
    run(
        bases=bases,
        methods=methods,
        years=years,
        horizon=args.horizon,
        rho=args.rho,
        output_dir=Path(args.output_dir),
        action_dir=Path(args.action_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
