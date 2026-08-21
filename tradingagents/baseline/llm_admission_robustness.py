"""Deterministic parser-corruption utilities for PolicyGate-L experiments.

Corruptions change observed parser output while preserving the clean teacher
target. This models upstream extraction noise without modifying raw policies.
"""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import dataclass
from typing import Any, Iterable

from tradingagents.baseline.llm_admission import clip01, normalize_direction
from tradingagents.baseline.policy_gate_distillation import (
    DistillGateConfig,
    DistillGateState,
    DistillTeacherStep,
    trace_fixed_policy_gate,
)


SCENARIOS = (
    "direction_conflict",
    "semantic_score_jitter",
    "digestion_flip",
    "horizon_alias",
    "semantic_field_missing",
    "rationale_dropout",
    "market_jitter",
    "combined",
)
SEVERITY_SCALE = {"low": 0.10, "medium": 0.25, "high": 0.45}
HORIZON_ALIASES = {
    "short": ("near_term", "short_term", "days"),
    "medium": ("mid_term", "weeks", "medium_term"),
    "long": ("long_term", "structural", "months"),
}


@dataclass(frozen=True)
class CorruptionResult:
    record: dict[str, Any]
    scenario: str
    severity: str
    changed_fields: tuple[str, ...]
    original_values: dict[str, Any]


def sample_identity(row: dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    record = row.get("record") or {}
    return "|".join(
        (
            str(meta.get("date") or record.get("date") or "")[:10],
            str(meta.get("sector") or record.get("sector") or ""),
            str(meta.get("ticker") or record.get("ticker") or record.get("etf") or ""),
            str(meta.get("base") or record.get("base") or ""),
        )
    )


def corruption_rng(*, seed: int, identity: str, scenario: str, copy_index: int) -> random.Random:
    payload = f"{seed}|{identity}|{scenario}|{copy_index}".encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return random.Random(derived)


def _set(
    record: dict[str, Any],
    field: str,
    value: Any,
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    if field not in originals:
        originals[field] = record.get(field)
    record[field] = value
    if field not in changed:
        changed.append(field)


def _jitter_numeric(
    record: dict[str, Any],
    field: str,
    amount: float,
    rng: random.Random,
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    try:
        value = float(record.get(field))
    except (TypeError, ValueError):
        value = rng.random()
    sign = -1.0 if rng.random() < 0.5 else 1.0
    _set(record, field, clip01(value + sign * amount), originals, changed)


def _direction_conflict(
    record: dict[str, Any],
    rng: random.Random,
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    direction = normalize_direction(record.get("policy_direction"))
    if direction == "long":
        replacement = "short"
    elif direction == "short":
        replacement = "long"
    else:
        replacement = rng.choice(("long", "short"))
    _set(record, "policy_direction", replacement, originals, changed)


def _semantic_score_jitter(
    record: dict[str, Any],
    scale: float,
    rng: random.Random,
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    for field in ("policy_tradable", "policy_conviction"):
        _jitter_numeric(record, field, scale, rng, originals, changed)


def _digestion_flip(record: dict[str, Any], originals: dict[str, Any], changed: list[str]) -> None:
    _set(
        record,
        "policy_already_priced",
        not bool(record.get("policy_already_priced")),
        originals,
        changed,
    )


def _horizon_alias(
    record: dict[str, Any],
    rng: random.Random,
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    raw = str(record.get("policy_expected_horizon") or "").strip().lower()
    canonical = next((name for name in HORIZON_ALIASES if name in raw), "medium")
    _set(
        record,
        "policy_expected_horizon",
        rng.choice(HORIZON_ALIASES[canonical]),
        originals,
        changed,
    )


def _semantic_field_missing(
    record: dict[str, Any],
    severity: str,
    rng: random.Random,
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    candidates = [
        "policy_tradable",
        "policy_conviction",
        "policy_expected_horizon",
        "policy_already_priced",
    ]
    count = {"low": 1, "medium": 2, "high": 3}[severity]
    for field in rng.sample(candidates, count):
        value: Any = False if field == "policy_already_priced" else None
        _set(record, field, value, originals, changed)


def _rationale_dropout(
    record: dict[str, Any],
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    for field in ("policy_summary", "policy_rationale"):
        _set(record, field, "", originals, changed)


def _market_jitter(
    record: dict[str, Any],
    scale: float,
    severity: str,
    rng: random.Random,
    originals: dict[str, Any],
    changed: list[str],
) -> None:
    return_scale = scale * 0.12
    for field in (
        "sector_return_7d",
        "sector_return_20d",
        "relative_return_7d",
        "relative_return_20d",
    ):
        try:
            value = float(record.get(field))
        except (TypeError, ValueError):
            value = 0.0
        _set(
            record,
            field,
            round(value + rng.uniform(-return_scale, return_scale), 8),
            originals,
            changed,
        )
    if severity != "low":
        _set(record, "above_ma20", not bool(record.get("above_ma20")), originals, changed)


def corrupt_record(
    record: dict[str, Any],
    *,
    scenario: str,
    severity: str = "medium",
    seed: int = 2027,
    identity: str = "",
    copy_index: int = 0,
) -> CorruptionResult:
    """Return a reproducibly corrupted copy of one point-in-time record."""

    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}")
    if severity not in SEVERITY_SCALE:
        raise ValueError(
            f"Unknown severity {severity!r}; choose from {tuple(SEVERITY_SCALE)}"
        )
    out = copy.deepcopy(record)
    # policy_adj is a teacher shortcut not shown in the prompt. Runtime rules
    # must recompute it from the corrupted structured semantic fields.
    out.pop("policy_adj", None)
    rng = corruption_rng(
        seed=seed,
        identity=identity,
        scenario=scenario,
        copy_index=copy_index,
    )
    originals: dict[str, Any] = {}
    changed: list[str] = []
    scale = SEVERITY_SCALE[severity]

    if scenario == "direction_conflict":
        _direction_conflict(out, rng, originals, changed)
    elif scenario == "semantic_score_jitter":
        _semantic_score_jitter(out, scale, rng, originals, changed)
    elif scenario == "digestion_flip":
        _digestion_flip(out, originals, changed)
    elif scenario == "horizon_alias":
        _horizon_alias(out, rng, originals, changed)
    elif scenario == "semantic_field_missing":
        _semantic_field_missing(out, severity, rng, originals, changed)
    elif scenario == "rationale_dropout":
        _rationale_dropout(out, originals, changed)
    elif scenario == "market_jitter":
        _market_jitter(out, scale, severity, rng, originals, changed)
    else:
        _direction_conflict(out, rng, originals, changed)
        _semantic_score_jitter(out, scale, rng, originals, changed)
        _digestion_flip(out, originals, changed)
        _market_jitter(out, scale, severity, rng, originals, changed)

    return CorruptionResult(
        record=out,
        scenario=scenario,
        severity=severity,
        changed_fields=tuple(changed),
        original_values=originals,
    )


def gate_config_from_row(row: dict[str, Any]) -> DistillGateConfig:
    meta_config = (row.get("meta") or {}).get("gate_config") or {}
    record = row.get("record") or {}
    return DistillGateConfig(
        h=int(meta_config.get("h", record.get("gate_h", 10))),
        lam=float(meta_config.get("lambda", record.get("gate_lambda", 0.92))),
        gain=float(meta_config.get("policy_gain", record.get("gate_policy_gain", 1.0))),
        market_gate=str(
            meta_config.get("market_gate", record.get("gate_market_mode", "rev7"))
        ),
        short_gate=str(
            meta_config.get("short_gate", record.get("gate_risk_off_mode", "cash_H"))
        ),
        use_digestion=bool(meta_config.get("use_digestion", True)),
        use_state=bool(meta_config.get("use_state", True)),
        cap=float(meta_config.get("cap", record.get("gate_cap", 0.6))),
    )


def state_before_from_record(record: dict[str, Any]) -> DistillGateState:
    return DistillGateState(
        hard=float(record.get("policy_hard_overlay_before") or 0.0),
        hard_remaining=int(record.get("policy_hard_remaining_before") or 0),
        cell=float(record.get("policy_state_before") or 0.0),
        cash_remaining=int(record.get("policy_cash_remaining_before") or 0),
    )


def fixed_gate_local_prediction(row: dict[str, Any]) -> DistillTeacherStep:
    """Run the deterministic gate on a corrupted record with clean PIT state."""

    record = row.get("record") or {}
    return trace_fixed_policy_gate(
        [record],
        config=gate_config_from_row(row),
        initial_state=state_before_from_record(record),
    )[0]


def parse_scenarios(value: str | Iterable[str]) -> list[str]:
    values = value.split(",") if isinstance(value, str) else list(value)
    scenarios = [item.strip() for item in values if item.strip()]
    if scenarios == ["all"]:
        return list(SCENARIOS)
    unknown = sorted(set(scenarios) - set(SCENARIOS))
    if unknown:
        raise ValueError(f"Unknown corruption scenarios: {', '.join(unknown)}")
    return scenarios
