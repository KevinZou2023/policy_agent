"""Shared utilities for the learned LLM policy admission judge.

This module is intentionally independent from any local model runtime. It owns
the prompt, JSON parsing, synthetic SFT labels, and long-only exposure mapping so
the data builder, inference script, and backtest runner cannot drift apart.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


SYSTEM_PROMPT = (
    "You are an A-share sector ETF policy-signal admission judge. "
    "Decide whether an LLM-interpreted policy signal should enter a long-only "
    "sector ETF trading system. Do not predict raw price direction. Use the "
    "policy semantics, market context, and base-strategy state to decide whether "
    "the policy signal has marginal tradable value. Output valid JSON only with "
    'keys: "admission", "action", "confidence", "reason".'
)

DISTILL_SYSTEM_PROMPT = (
    "You are distilling the fixed PolicyGate for an A-share long-only sector ETF system. "
    "Apply its modules in order: digestion, immediate hard overlay, rev7 price confirmation, "
    "persistent decaying state, cash_H risk-off, and exposure clipping. Output valid JSON only. "
    'First output "gate_trace" with keys "digestion_gate", "price_confirmation", '
    '"immediate_overlay", "overlay_source", "persistent_state", "cash_h", and '
    '"exposure_clip". Then output "state_transition" with numeric keys "raw_adjustment", '
    '"accepted_adjustment", "selected_overlay", "decaying_state_after", '
    '"hard_overlay_after", "hard_remaining_after", and "cash_remaining_after". '
    'Then output numeric "target_exposure" and final keys "admission", "action", '
    '"confidence", and "reason".'
)

VALID_ADMISSIONS = {"admit", "reject", "risk_off"}
VALID_ACTIONS = {"increase", "keep", "reduce", "cash"}


@dataclass(frozen=True)
class AdmissionDecision:
    admission: str
    action: str
    confidence: float
    reason: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "admission": self.admission,
                "action": self.action,
                "confidence": round(float(self.confidence), 4),
                "reason": self.reason,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class AdmissionParseResult:
    decision: AdmissionDecision
    parse_ok: bool
    raw_model_output: str
    parse_error: str | None = None
    parsed_object: dict[str, Any] | None = None


def clip01(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = default
    return max(0.0, min(1.0, x))


def normalize_direction(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"long", "positive", "bull", "bullish", "buy", "利好", "看多"}:
        return "long"
    if text in {"short", "negative", "bear", "bearish", "sell", "risk_off", "利空", "看空"}:
        return "short"
    return "neutral"


def is_admission_candidate(
    direction: str,
    tradability: float,
    *,
    include_neutral_days: bool,
    min_tradability: float,
) -> bool:
    """Return whether a row should be presented to the admission judge."""
    if direction == "neutral" and not include_neutral_days:
        return False
    return tradability > min_tradability


def normalize_admission(value: Any) -> str | None:
    if isinstance(value, bool):
        return "admit" if value else "reject"
    text = str(value or "").strip().lower().replace("-", "_")
    mapping = {
        "true": "admit",
        "yes": "admit",
        "admitted": "admit",
        "accept": "admit",
        "accepted": "admit",
        "false": "reject",
        "no": "reject",
        "deny": "reject",
        "denied": "reject",
        "rejected": "reject",
        "riskoff": "risk_off",
        "risk off": "risk_off",
        "cash": "risk_off",
    }
    text = mapping.get(text, text)
    return text if text in VALID_ADMISSIONS else None


def normalize_action(value: Any, admission: str, direction: str) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    mapping = {
        "long": "increase",
        "buy": "increase",
        "add": "increase",
        "overweight": "increase",
        "increase_exposure": "increase",
        "hold": "keep",
        "wait": "keep",
        "none": "keep",
        "decrease": "reduce",
        "trim": "reduce",
        "sell": "reduce",
        "underweight": "reduce",
        "riskoff": "cash",
        "risk_off": "cash",
        "exit": "cash",
        "zero": "cash",
    }
    text = mapping.get(text, text)
    if text in VALID_ACTIONS:
        return text
    if admission == "risk_off":
        return "cash"
    if admission == "admit" and direction == "long":
        return "increase"
    if admission == "admit" and direction == "short":
        return "reduce"
    return "keep"


def build_user_prompt(record: dict[str, Any]) -> str:
    """Render one candidate record as the user message for SFT/inference."""

    direction = normalize_direction(record.get("policy_direction") or record.get("direction"))
    payload = {
        "date": record.get("date") or record.get("trade_date"),
        "sector": record.get("sector") or record.get("policy_industry") or record.get("label"),
        "etf": record.get("etf") or record.get("ticker"),
        "policy": {
            "summary": record.get("policy_summary") or record.get("policy_brief") or "",
            "tradability": clip01(record.get("tradability", record.get("policy_tradable"))),
            "direction": direction,
            "conviction": clip01(record.get("conviction", record.get("policy_conviction"))),
            "expected_horizon": record.get("expected_horizon") or record.get("policy_expected_horizon"),
            "repeated_or_digested": bool(record.get("repeated_or_digested", record.get("policy_already_priced", False))),
            "material_update": record.get("policy_material_update"),
            "update_type": record.get("policy_update_type"),
            "materiality_score": record.get("policy_materiality_score"),
            "has_new_industry_event": bool(record.get("policy_new_event_ids")),
            "new_industry_event_count": len(record.get("policy_new_event_ids") or []),
            "rationale": record.get("rationale") or record.get("policy_rationale") or "",
        },
        "market_context": {
            "sector_return_7d": record.get("sector_return_7d"),
            "sector_return_20d": record.get("sector_return_20d"),
            "relative_return_7d": record.get("relative_return_7d"),
            "relative_return_20d": record.get("relative_return_20d"),
            "above_ma20": record.get("above_ma20", record.get("regime_above_ma20")),
            "volatility_20d": record.get("volatility_20d"),
            "vol_regime": record.get("vol_regime", record.get("regime_vol_regime")),
            "drawdown": record.get("drawdown", record.get("regime_drawdown")),
        },
        "base_strategy": {
            "base": record.get("base") or record.get("base_name") or "MR",
            "current_base_exposure": clip01(record.get("current_base_exposure", record.get("base_mr"))),
            "current_position_state": record.get("current_position_state") or record.get("chosen_strategy"),
        },
        "constraints": {
            "market": "A-share sector ETF",
            "long_only": True,
            "no_short_selling": True,
            "negative_policy_allowed_actions": ["reduce", "cash", "keep"],
            "execution": "T+1 next-open with ETF costs",
        },
    }
    gate_state = {
        "decaying_positive_state_before": record.get("policy_state_before"),
        "hard_overlay_before": record.get("policy_hard_overlay_before"),
        "hard_remaining_before": record.get("policy_hard_remaining_before"),
        "cash_remaining_before": record.get("policy_cash_remaining_before"),
        "admission_horizon": record.get("gate_h"),
        "decay_lambda": record.get("gate_lambda"),
        "state_cap": record.get("gate_cap"),
        "price_gate_mode": record.get("gate_market_mode"),
        "risk_off_mode": record.get("gate_risk_off_mode"),
    }
    if any(value is not None for value in gate_state.values()):
        payload["policy_gate_state"] = gate_state
    return (
        "Judge whether this policy signal has marginal tradable value for the "
        "base strategy. Output JSON only.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    )


def build_messages(
    record: dict[str, Any],
    assistant_content: str | None = None,
    *,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_prompt(record)},
    ]
    if assistant_content is not None:
        messages.append({"role": "assistant", "content": assistant_content})
    return messages


def parse_admission_json(text: str, *, fallback_reason: str = "JSON parsing failed.") -> AdmissionParseResult:
    raw = text or ""
    try:
        obj = parse_json_object(raw)
        direction = normalize_direction(obj.get("direction"))
        admission = normalize_admission(obj.get("admission"))
        if admission is None:
            raise ValueError(f"invalid admission={obj.get('admission')!r}")
        action = normalize_action(obj.get("action"), admission, direction)
        confidence = clip01(obj.get("confidence"), default=0.1)
        reason = str(obj.get("reason") or "").strip() or "No reason provided."
        decision = AdmissionDecision(admission=admission, action=action, confidence=confidence, reason=reason[:1000])
        return AdmissionParseResult(decision=decision, parse_ok=True, raw_model_output=raw, parsed_object=obj)
    except Exception as exc:  # noqa: BLE001
        decision = AdmissionDecision(
            admission="reject",
            action="keep",
            confidence=0.05,
            reason=f"{fallback_reason} Fallback to reject/keep.",
        )
        return AdmissionParseResult(decision=decision, parse_ok=False, raw_model_output=raw, parse_error=str(exc))


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""

    stripped = _strip_code_fence(text.strip())
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    candidate = _first_balanced_json_object(stripped)
    if candidate is None:
        raise ValueError("no JSON object found")
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("JSON value is not an object")
    return obj


def _strip_code_fence(text: str) -> str:
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _first_balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def template_label_decision(
    record: dict[str, Any],
    *,
    future_edge: float,
    edge_threshold: float,
    risk_off_edge: float | None = None,
) -> AdmissionDecision:
    """Convert a numeric historical edge label into an assistant JSON target."""

    direction = normalize_direction(record.get("policy_direction") or record.get("direction"))
    conviction = clip01(record.get("policy_conviction", record.get("conviction")))
    tradable = clip01(record.get("policy_tradable", record.get("tradability")))
    repeated = bool(record.get("policy_already_priced", record.get("repeated_or_digested", False)))
    score = max(conviction * tradable, 0.05)

    if direction == "short":
        edge = future_edge if risk_off_edge is None else risk_off_edge
        if edge > edge_threshold:
            return AdmissionDecision(
                admission="risk_off",
                action="cash",
                confidence=min(0.95, max(0.55, score)),
                reason=(
                    "Negative policy semantics and the historical execution window "
                    "favored reducing ETF exposure versus staying with the base strategy."
                ),
            )
        return AdmissionDecision(
            admission="reject",
            action="keep",
            confidence=min(0.9, max(0.35, 1.0 - score / 2.0)),
            reason=(
                "Negative policy semantics did not produce enough marginal execution "
                "edge after A-share long-only constraints."
            ),
        )

    if direction == "long" and not repeated and future_edge > edge_threshold:
        return AdmissionDecision(
            admission="admit",
            action="increase",
            confidence=min(0.95, max(0.55, score)),
            reason=(
                "Positive policy semantics aligned with a positive post-event "
                "execution-level edge over the matched base state."
            ),
        )

    return AdmissionDecision(
        admission="reject",
        action="keep",
        confidence=min(0.9, max(0.35, 1.0 - score / 2.0)),
        reason=(
            "The policy signal lacked sufficient marginal execution edge after "
            "conditioning on market context and the base strategy state."
        ),
    )


def decision_to_exposure(
    record: dict[str, Any],
    decision: AdmissionDecision,
    *,
    alpha: float = 0.5,
    risk_off_mode: str = "cash",
    reduce_fraction: float = 0.5,
) -> dict[str, float | str]:
    """Map an admission JSON decision to a long-only target exposure."""

    base = clip01(record.get("current_base_exposure", record.get("base_mr")))
    conviction = clip01(record.get("policy_conviction", record.get("conviction")))
    direction = normalize_direction(record.get("policy_direction") or record.get("direction"))
    confidence = clip01(decision.confidence)

    target = base
    recommended = decision.action
    if decision.admission == "risk_off":
        if risk_off_mode == "reduce":
            target = clip01(base * (1.0 - reduce_fraction * confidence))
            recommended = "reduce"
        else:
            target = 0.0
            recommended = "cash"
    elif decision.admission == "admit":
        if direction == "long":
            target = clip01(base + float(alpha) * confidence * conviction)
            recommended = "increase"
        elif direction == "short":
            target = clip01(base * (1.0 - reduce_fraction * confidence))
            recommended = "reduce"
        else:
            recommended = "keep"
    else:
        # A reject leaves the matched base strategy untouched, irrespective of
        # an inconsistent free-form action emitted by the model.
        recommended = "keep"

    return {
        "target_exposure": round(target, 6),
        "target_exposure_delta": round(target - base, 6),
        "recommended_action": recommended,
    }
