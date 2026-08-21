"""Point-in-time teacher traces for distilling the fixed PolicyGate behavior."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable

from tradingagents.baseline.llm_admission import (
    AdmissionDecision,
    clip01,
    normalize_direction,
)


EPS = 1e-9
REFERENCE_POLICY_ALPHA = 0.5


@dataclass(frozen=True)
class DistillGateConfig:
    h: int = 10
    lam: float = 0.92
    gain: float = 1.0
    kappa: float | None = None
    market_gate: str = "rev7"
    short_gate: str = "cash_H"
    use_digestion: bool = True
    use_state: bool = True
    cap: float = 0.60
    sector_return_7d_min: float = 0.0
    relative_return_7d_min: float = -0.02
    relative_return_20d_min: float = 0.0
    ma_window: int = 20

    @property
    def effective_kappa(self) -> float:
        return self.kappa if self.kappa is not None else REFERENCE_POLICY_ALPHA * self.gain


@dataclass(frozen=True)
class DistillGateState:
    hard: float = 0.0
    hard_remaining: int = 0
    cell: float = 0.0
    cash_remaining: int = 0


@dataclass(frozen=True)
class DistillTeacherStep:
    date: str
    base_exposure: float
    raw_adjustment: float
    accepted_adjustment: float
    digested: bool
    price_confirmed: bool | None
    state_write: bool
    cash_triggered: bool
    cash_active: bool
    state_before: DistillGateState
    state_after: DistillGateState
    selected_overlay: float
    overlay_source: str
    unclipped_target: float
    target_exposure: float
    decision: AdmissionDecision

    @property
    def target_delta(self) -> float:
        return self.target_exposure - self.base_exposure

    @property
    def active(self) -> bool:
        before = self.state_before
        after = self.state_after
        return bool(
            abs(self.raw_adjustment) > EPS
            or abs(self.target_delta) > EPS
            or abs(before.hard) > EPS
            or abs(before.cell) > EPS
            or before.cash_remaining > 0
            or abs(after.hard) > EPS
            or abs(after.cell) > EPS
            or after.cash_remaining > 0
        )


@dataclass(frozen=True)
class EventDecayConfig:
    """Event-level dual-decay teacher kept parallel to the legacy gate.

    Each material event is injected once. A fast component captures the
    announcement response, while a horizon-dependent slow component carries
    persistent effects. Price confirmation scales only the slow component.
    """

    kappa: float = 1.0
    cap: float = 0.60
    saturation_scale: float = 0.50
    fast_weight: float = 0.35
    fast_half_life: float = 2.0
    short_slow_half_life: float = 0.0
    mid_slow_half_life: float = 5.0
    long_slow_half_life: float = 20.0
    price_fail_multiplier: float = 0.50
    cash_h: int = 5
    min_quality: float = 0.0
    sector_return_7d_min: float = 0.0
    relative_return_7d_min: float = -0.02
    relative_return_20d_min: float = 0.0
    ma_window: int = 20
    prune_below: float = 1e-5

    def price_gate_config(self) -> DistillGateConfig:
        return DistillGateConfig(
            kappa=self.kappa,
            cap=self.cap,
            sector_return_7d_min=self.sector_return_7d_min,
            relative_return_7d_min=self.relative_return_7d_min,
            relative_return_20d_min=self.relative_return_20d_min,
            ma_window=self.ma_window,
        )


@dataclass(frozen=True)
class EventMemoryAtom:
    event_key: str
    fast_value: float
    slow_value: float
    slow_half_life: float

    @property
    def value(self) -> float:
        return self.fast_value + self.slow_value


@dataclass(frozen=True)
class EventDecayState:
    atoms: tuple[EventMemoryAtom, ...] = ()
    cash_remaining: int = 0

    @property
    def evidence(self) -> float:
        return sum(atom.value for atom in self.atoms)


@dataclass(frozen=True)
class EventDecayStep:
    date: str
    base_exposure: float
    raw_adjustment: float
    accepted_adjustment: float
    material_update: bool
    price_confirmed: bool | None
    state_before: EventDecayState
    state_after: EventDecayState
    evidence: float
    selected_overlay: float
    target_exposure: float
    cash_triggered: bool
    cash_active: bool


def is_material_update(record: dict[str, Any]) -> bool:
    """Prefer the explicit material-update label, with legacy compatibility."""

    score = record.get("policy_materiality_score", record.get("materiality_score"))
    if score is not None:
        try:
            return float(score) > 0.0
        except (TypeError, ValueError):
            return False
    explicit = record.get("policy_material_update", record.get("material_update"))
    if explicit is not None:
        return bool(explicit)
    return not bool(
        record.get("policy_already_priced", record.get("repeated_or_digested", False))
    )


def materiality_weight(record: dict[str, Any]) -> float:
    """Continuous information-increment weight with legacy fallback."""

    score = record.get("policy_materiality_score", record.get("materiality_score"))
    if score is not None:
        return clip01(score)
    return 1.0 if is_material_update(record) else 0.0


def _decay_factor(half_life: float) -> float:
    if half_life <= 0.0:
        return 0.0
    return 0.5 ** (1.0 / half_life)


def _decay_atom(atom: EventMemoryAtom, config: EventDecayConfig) -> EventMemoryAtom | None:
    fast = atom.fast_value * _decay_factor(config.fast_half_life)
    slow = atom.slow_value * _decay_factor(atom.slow_half_life)
    if abs(fast) + abs(slow) < config.prune_below:
        return None
    return EventMemoryAtom(
        event_key=atom.event_key,
        fast_value=fast,
        slow_value=slow,
        slow_half_life=atom.slow_half_life,
    )


def _slow_half_life(record: dict[str, Any], config: EventDecayConfig) -> float:
    horizon = str(
        record.get("policy_expected_horizon", record.get("expected_horizon", "mid"))
        or "mid"
    ).strip().lower()
    if horizon in {"short", "near_term", "short_term", "days"}:
        return config.short_slow_half_life
    if horizon in {"long", "long_term", "structural", "months"}:
        return config.long_slow_half_life
    return config.mid_slow_half_life


def _event_key(record: dict[str, Any], index: int) -> str:
    ids = record.get("policy_new_event_ids") or []
    if ids:
        return "+".join(str(value) for value in ids)
    return f"{record.get('date') or record.get('trade_date') or index}|{index}"


def trace_event_decay_policy_gate(
    records: Iterable[dict[str, Any]],
    *,
    config: EventDecayConfig | None = None,
    initial_state: EventDecayState | None = None,
) -> list[EventDecayStep]:
    """Replay the experimental event-level fast/slow decay teacher."""

    config = config or EventDecayConfig()
    state = initial_state or EventDecayState()
    out: list[EventDecayStep] = []
    price_config = config.price_gate_config()
    for index, record in enumerate(records):
        before = state
        atoms = tuple(
            decayed
            for atom in state.atoms
            if (decayed := _decay_atom(atom, config)) is not None
        )
        raw_adj = raw_policy_adjustment(record)
        material = is_material_update(record)
        accepted = (
            accepted_policy_adjustment(raw_adj, price_config)
            if material
            else 0.0
        )
        quality = clip01(record.get("policy_tradable", record.get("tradability"))) * clip01(
            record.get("policy_conviction", record.get("conviction"))
        )
        if accepted > EPS and quality < config.min_quality:
            accepted = 0.0

        price_confirmed: bool | None = None
        if accepted > EPS:
            price_confirmed = rev7_pass(record, "long", price_config)
            slow_half_life = _slow_half_life(record, config)
            slow_multiplier = 1.0 if price_confirmed else config.price_fail_multiplier
            atom = EventMemoryAtom(
                event_key=_event_key(record, index),
                fast_value=accepted * config.fast_weight,
                slow_value=(
                    accepted * (1.0 - config.fast_weight) * slow_multiplier
                    if slow_half_life > 0.0
                    else 0.0
                ),
                slow_half_life=slow_half_life,
            )
            atoms = (*atoms, atom)

        cash_triggered = accepted < -EPS
        cash_remaining = config.cash_h if cash_triggered else state.cash_remaining
        cash_active = cash_remaining > 0
        evidence = sum(atom.value for atom in atoms)
        scale = max(abs(config.saturation_scale), 1e-6)
        overlay = config.cap * math.tanh(evidence / scale)
        base = clip01(record.get("current_base_exposure", record.get("base_mr")))
        target = clip01(base + overlay)
        if cash_active:
            target = 0.0
            cash_remaining -= 1

        after = EventDecayState(atoms=atoms, cash_remaining=cash_remaining)
        out.append(
            EventDecayStep(
                date=str(record.get("date") or record.get("trade_date"))[:10],
                base_exposure=base,
                raw_adjustment=raw_adj,
                accepted_adjustment=accepted,
                material_update=material,
                price_confirmed=price_confirmed,
                state_before=before,
                state_after=after,
                evidence=evidence,
                selected_overlay=overlay,
                target_exposure=target,
                cash_triggered=cash_triggered,
                cash_active=cash_active,
            )
        )
        state = after
    return out


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clip_abs(value: float, cap: float) -> float:
    return max(-abs(cap), min(abs(cap), value))


def _same_sign(a: float, b: float) -> bool:
    return (a > 0.0 and b > 0.0) or (a < 0.0 and b < 0.0)


def raw_policy_adjustment(record: dict[str, Any]) -> float:
    if record.get("policy_consumption_gate_enabled") is True and not record.get(
        "policy_new_event_ids"
    ):
        return 0.0
    stored = _number(record.get("policy_adj"))
    if stored is not None:
        return stored
    direction = normalize_direction(record.get("policy_direction") or record.get("direction"))
    sign = 1.0 if direction == "long" else -1.0 if direction == "short" else 0.0
    tradability = clip01(record.get("policy_tradable", record.get("tradability")))
    conviction = clip01(record.get("policy_conviction", record.get("conviction")))
    return 0.5 * sign * tradability * conviction * materiality_weight(record)


def accepted_policy_adjustment(raw_adjustment: float, config: DistillGateConfig) -> float:
    """Scale the legacy alpha=0.5 adjustment by the effective alpha*gamma strength."""

    if config.kappa is None:
        return raw_adjustment * config.gain
    return raw_adjustment * config.kappa / REFERENCE_POLICY_ALPHA


def positive_price_gate_diagnostics(
    record: dict[str, Any],
    config: DistillGateConfig | None = None,
) -> dict[str, bool]:
    """Return each long-side price prior and the two OR-branch outcomes."""

    config = config or DistillGateConfig()
    sector7 = _number(record.get("sector_return_7d"))
    relative7 = _number(record.get("relative_return_7d"))
    relative20 = _number(record.get("relative_return_20d"))
    above_ma = bool(
        record.get(
            f"above_ma{config.ma_window}",
            record.get("above_ma", record.get("above_ma20")),
        )
    )
    sector7_ok = sector7 is not None and sector7 >= config.sector_return_7d_min
    relative7_ok = relative7 is not None and relative7 >= config.relative_return_7d_min
    relative20_ok = relative20 is not None and relative20 >= config.relative_return_20d_min
    momentum_branch = sector7_ok and relative7_ok
    trend_branch = above_ma and relative20_ok
    return {
        "sector_return_7d_ok": sector7_ok,
        "relative_return_7d_ok": relative7_ok,
        "above_ma_ok": above_ma,
        "relative_return_20d_ok": relative20_ok,
        "momentum_branch": momentum_branch,
        "trend_branch": trend_branch,
        "price_gate_pass": momentum_branch or trend_branch,
    }


def rev7_pass(
    record: dict[str, Any],
    direction: str,
    config: DistillGateConfig | None = None,
) -> bool:
    config = config or DistillGateConfig()
    if direction == "long":
        return positive_price_gate_diagnostics(record, config)["price_gate_pass"]
    sector7 = _number(record.get("sector_return_7d"))
    relative7 = _number(record.get("relative_return_7d"))
    above_ma = bool(
        record.get(
            f"above_ma{config.ma_window}",
            record.get("above_ma", record.get("above_ma20")),
        )
    )
    return bool(
        (sector7 is not None and relative7 is not None and (sector7 <= 0.0 or relative7 <= -0.02))
        or not above_ma
    )


def _confidence(target_delta: float, cap: float, *, reject: bool = False) -> float:
    if reject:
        return 0.75
    scale = min(1.0, abs(target_delta) / max(abs(cap), 1e-6))
    return round(0.55 + 0.40 * scale, 4)


def _teacher_decision(
    *,
    base: float,
    target: float,
    raw_adjustment: float,
    digested: bool,
    price_confirmed: bool | None,
    state_write: bool,
    cash_triggered: bool,
    cash_active: bool,
    state_after: DistillGateState,
    config: DistillGateConfig,
) -> AdmissionDecision:
    delta = target - base
    if cash_active:
        reason = (
            f"Fixed PolicyGate triggered cash_{config.h} for a fresh negative policy signal."
            if cash_triggered
            else f"Fixed PolicyGate kept the existing cash_{config.h} risk-off state active."
        )
        return AdmissionDecision("risk_off", "cash", _confidence(delta, config.cap), reason)
    if delta > EPS:
        if state_write:
            reason = (
                "Fresh positive policy passed the fixed price-confirmation gate and wrote into "
                f"the lambda={config.lam:.2f} decaying policy state."
            )
        elif raw_adjustment > EPS:
            reason = (
                "Fixed PolicyGate admitted the immediate positive overlay, while price confirmation "
                "did not add it to the persistent policy state."
            )
        else:
            reason = (
                f"The previously admitted positive policy state remained active after lambda={config.lam:.2f} decay."
            )
        return AdmissionDecision("admit", "increase", _confidence(delta, config.cap), reason)
    if delta < -EPS:
        return AdmissionDecision(
            "risk_off",
            "reduce",
            _confidence(delta, config.cap),
            "Fixed PolicyGate reduced exposure under the active negative policy overlay.",
        )
    if digested and abs(raw_adjustment) > EPS:
        reason = "The fixed digestion gate rejected a repeated or already-priced policy signal."
    elif raw_adjustment > EPS and price_confirmed is False:
        reason = "Positive policy did not pass fixed price confirmation and produced no marginal target change."
    elif abs(state_after.cell) > EPS:
        reason = "The policy state was present but clipping or the matched base left no marginal exposure change."
    else:
        reason = "Fixed PolicyGate left the matched base exposure unchanged."
    return AdmissionDecision("reject", "keep", _confidence(0.0, config.cap, reject=True), reason)


def teacher_gate_trace(step: DistillTeacherStep) -> dict[str, str]:
    if abs(step.raw_adjustment) <= EPS:
        digestion_gate = "not_evaluated"
    else:
        digestion_gate = "blocked" if step.digested else "passed"
    price_confirmation = (
        "not_evaluated"
        if step.price_confirmed is None
        else "pass"
        if step.price_confirmed
        else "fail"
    )
    immediate_overlay = (
        "positive"
        if step.state_after.hard > EPS
        else "negative"
        if step.state_after.hard < -EPS
        else "inactive"
    )
    persistent_state = (
        "written"
        if step.state_write
        else "active"
        if abs(step.state_after.cell) > EPS
        else "inactive"
    )
    cash_h = "triggered" if step.cash_triggered else "active" if step.cash_active else "inactive"
    exposure_clip = (
        "upper" if step.unclipped_target > 1.0 + EPS else "lower" if step.unclipped_target < -EPS else "none"
    )
    return {
        "digestion_gate": digestion_gate,
        "price_confirmation": price_confirmation,
        "immediate_overlay": immediate_overlay,
        "overlay_source": step.overlay_source,
        "persistent_state": persistent_state,
        "cash_h": cash_h,
        "exposure_clip": exposure_clip,
    }


def teacher_completion(step: DistillTeacherStep) -> str:
    return json.dumps(
        {
            "gate_trace": teacher_gate_trace(step),
            "state_transition": {
                "raw_adjustment": round(step.raw_adjustment, 8),
                "accepted_adjustment": round(step.accepted_adjustment, 8),
                "selected_overlay": round(step.selected_overlay, 8),
                "decaying_state_after": round(step.state_after.cell, 8),
                "hard_overlay_after": round(step.state_after.hard, 8),
                "hard_remaining_after": step.state_after.hard_remaining,
                "cash_remaining_after": step.state_after.cash_remaining,
            },
            "target_exposure": round(step.target_exposure, 8),
            "admission": step.decision.admission,
            "action": step.decision.action,
            "confidence": round(float(step.decision.confidence), 4),
            "reason": step.decision.reason,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def trace_fixed_policy_gate(
    records: Iterable[dict[str, Any]],
    *,
    config: DistillGateConfig | None = None,
    initial_state: DistillGateState | None = None,
) -> list[DistillTeacherStep]:
    """Replay the fixed gate and expose its PIT state before every daily decision."""

    config = config or DistillGateConfig()
    state = initial_state or DistillGateState()
    out: list[DistillTeacherStep] = []
    for record in records:
        before = state
        base = clip01(record.get("current_base_exposure", record.get("base_mr")))
        raw_adj = raw_policy_adjustment(record)
        digested = not is_material_update(record)
        accepted_adj = 0.0 if config.use_digestion and digested else accepted_policy_adjustment(raw_adj, config)

        hard = state.hard
        hard_remaining = state.hard_remaining
        if abs(accepted_adj) > EPS:
            hard = accepted_adj
            hard_remaining = config.h
        elif hard_remaining > 0:
            hard_remaining -= 1
        else:
            hard = 0.0

        cell = state.cell * config.lam
        if abs(cell) < 1e-5:
            cell = 0.0
        price_confirmed: bool | None = None
        state_write = False
        if config.use_state and abs(accepted_adj) > EPS:
            direction = "long" if accepted_adj > 0.0 else "short"
            price_confirmed = config.market_gate == "off" or rev7_pass(record, direction, config)
            allow_state_write = accepted_adj > 0.0 or config.short_gate == "off"
            state_write = bool(price_confirmed and allow_state_write)
            if state_write:
                cell = _clip_abs(cell + accepted_adj, config.cap)

        overlay = hard
        overlay_source = "hard" if abs(hard) > EPS else "none"
        if config.use_state and abs(cell) > abs(hard) and _same_sign(cell, hard):
            overlay = cell
            overlay_source = "decaying_state"
        unclipped_target = base + overlay
        target = clip01(unclipped_target)

        cash_remaining = state.cash_remaining
        cash_triggered = bool(accepted_adj < -EPS and config.short_gate == "cash_H")
        if cash_triggered:
            cash_remaining = config.h
        cash_active = cash_remaining > 0
        if cash_active:
            target = 0.0
            cash_remaining -= 1

        after = DistillGateState(
            hard=hard,
            hard_remaining=hard_remaining,
            cell=cell,
            cash_remaining=cash_remaining,
        )
        decision = _teacher_decision(
            base=base,
            target=target,
            raw_adjustment=raw_adj,
            digested=digested,
            price_confirmed=price_confirmed,
            state_write=state_write,
            cash_triggered=cash_triggered,
            cash_active=cash_active,
            state_after=after,
            config=config,
        )
        out.append(
            DistillTeacherStep(
                date=str(record.get("date") or record.get("trade_date"))[:10],
                base_exposure=base,
                raw_adjustment=raw_adj,
                accepted_adjustment=accepted_adj,
                digested=digested,
                price_confirmed=price_confirmed,
                state_write=state_write,
                cash_triggered=cash_triggered,
                cash_active=cash_active,
                state_before=before,
                state_after=after,
                selected_overlay=overlay,
                overlay_source=overlay_source,
                unclipped_target=unclipped_target,
                target_exposure=target,
                decision=decision,
            )
        )
        state = after
    return out


def attach_teacher_state(
    record: dict[str, Any],
    step: DistillTeacherStep,
    config: DistillGateConfig,
) -> dict[str, Any]:
    """Attach only point-in-time pre-decision state to the model input record."""

    return {
        **record,
        "policy_state_before": round(step.state_before.cell, 8),
        "policy_hard_overlay_before": round(step.state_before.hard, 8),
        "policy_hard_remaining_before": step.state_before.hard_remaining,
        "policy_cash_remaining_before": step.state_before.cash_remaining,
        "gate_h": config.h,
        "gate_lambda": config.lam,
        "gate_policy_gain": config.gain,
        "gate_kappa": config.effective_kappa,
        "gate_cap": config.cap,
        "gate_sector_return_7d_min": config.sector_return_7d_min,
        "gate_relative_return_7d_min": config.relative_return_7d_min,
        "gate_relative_return_20d_min": config.relative_return_20d_min,
        "gate_ma_window": config.ma_window,
        "gate_market_mode": config.market_gate,
        "gate_risk_off_mode": config.short_gate,
    }
