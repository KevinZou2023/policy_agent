from tradingagents.baseline.calibration_pipeline import apply_policy_price_confirmation_gate
from tradingagents.baseline.schemas import BaseSignal, CalibrationSignal


def _policy(signal: float, confidence: float = 0.8) -> CalibrationSignal:
    return CalibrationSignal(
        dimension="policy",
        available=True,
        signal=signal,
        confidence=confidence,
        reasoning="raw policy",
    )


def _base(base_signal: float) -> BaseSignal:
    return BaseSignal(available=True, base_signal=base_signal, base_position=(base_signal + 1.0) / 2.0)


def test_positive_policy_is_blocked_without_price_confirmation():
    gated, multiplier, reason = apply_policy_price_confirmation_gate(_policy(0.6, 0.8), _base(-0.2))

    assert multiplier == 0.0
    assert reason == "long_policy_blocked_until_price_confirmation"
    assert gated.signal == 0.0
    assert gated.confidence == 0.0
    assert "价格确认门" in gated.reasoning


def test_positive_policy_passes_when_price_is_confirmed():
    raw = _policy(0.6, 0.8)
    gated, multiplier, reason = apply_policy_price_confirmation_gate(raw, _base(0.2))

    assert multiplier == 1.0
    assert reason == "price_confirmed"
    assert gated is raw
    assert gated.signal == 0.6
    assert gated.confidence == 0.8


def test_negative_policy_always_passes_for_risk_off():
    raw = _policy(-0.6, 0.8)
    gated, multiplier, reason = apply_policy_price_confirmation_gate(raw, _base(-0.2))

    assert multiplier == 1.0
    assert reason == "policy_non_positive_passthrough"
    assert gated is raw
    assert gated.signal == -0.6
    assert gated.confidence == 0.8
