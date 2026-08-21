from argparse import Namespace
import json

from scripts.build_llm_admission_robust_sft import build_rows
from scripts.infer_llm_admission import output_key
from tradingagents.baseline.llm_admission_robustness import (
    corrupt_record,
    fixed_gate_local_prediction,
)
from tradingagents.baseline.policy_gate_distillation import (
    DistillGateConfig,
    DistillGateState,
    trace_fixed_policy_gate,
)


def _record():
    return {
        "date": "2024-07-01",
        "sector": "auto",
        "ticker": "516110.SH",
        "base": "MR",
        "current_base_exposure": 0.4,
        "policy_direction": "long",
        "policy_tradable": 0.8,
        "policy_conviction": 0.8,
        "policy_expected_horizon": "medium",
        "policy_already_priced": False,
        "policy_summary": "A fresh supportive policy.",
        "policy_rationale": "Support is positive but should be checked against price.",
        "sector_return_7d": 0.01,
        "sector_return_20d": 0.02,
        "relative_return_7d": 0.0,
        "relative_return_20d": 0.01,
        "above_ma20": True,
        "policy_state_before": 0.2,
        "policy_hard_overlay_before": 0.1,
        "policy_hard_remaining_before": 4,
        "policy_cash_remaining_before": 0,
        "gate_h": 10,
        "gate_lambda": 0.92,
        "gate_policy_gain": 1.5,
        "gate_cap": 1.0,
        "gate_market_mode": "rev7",
        "gate_risk_off_mode": "cash_H",
    }


def _source_row():
    record = _record()
    step = trace_fixed_policy_gate(
        [record],
        config=DistillGateConfig(lam=0.92, gain=1.5, cap=1.0),
        initial_state=DistillGateState(hard=0.1, hard_remaining=4, cell=0.2),
    )[0]
    label = json.loads(
        __import__(
            "tradingagents.baseline.policy_gate_distillation",
            fromlist=["teacher_completion"],
        ).teacher_completion(step)
    )
    return {
        "messages": [],
        "meta": {
            "date": record["date"],
            "sector": record["sector"],
            "ticker": record["ticker"],
            "base": record["base"],
            "gate_config": {
                "h": 10,
                "lambda": 0.92,
                "policy_gain": 1.5,
                "market_gate": "rev7",
                "short_gate": "cash_H",
                "use_digestion": True,
                "use_state": True,
                "cap": 1.0,
            },
        },
        "record": record,
        "label": label,
    }


def test_corruption_is_reproducible_and_removes_teacher_shortcut():
    first = corrupt_record(
        _record(),
        scenario="semantic_score_jitter",
        severity="medium",
        seed=7,
        identity="sample",
    )
    second = corrupt_record(
        _record(),
        scenario="semantic_score_jitter",
        severity="medium",
        seed=7,
        identity="sample",
    )
    assert first.record == second.record
    assert "policy_adj" not in first.record
    assert set(first.changed_fields) == {"policy_tradable", "policy_conviction"}


def test_direction_conflict_preserves_text_but_flips_structured_direction():
    result = corrupt_record(
        _record(),
        scenario="direction_conflict",
        seed=7,
        identity="sample",
    )
    assert result.record["policy_direction"] == "short"
    assert result.record["policy_rationale"] == _record()["policy_rationale"]


def test_fixed_gate_corruption_uses_clean_teacher_forced_pre_state():
    row = _source_row()
    corruption = corrupt_record(
        row["record"],
        scenario="horizon_alias",
        seed=7,
        identity="sample",
    )
    row["record"] = corruption.record
    predicted = fixed_gate_local_prediction(row)
    assert predicted.state_before.cell == 0.2
    assert predicted.state_before.hard_remaining == 4


def test_builder_preserves_clean_target_under_corruption(tmp_path):
    source = _source_row()
    path = tmp_path / "source.jsonl"
    path.write_text(json.dumps(source) + "\n", encoding="utf-8")
    args = Namespace(
        input=str(path),
        output=str(tmp_path / "out.jsonl"),
        format="sft",
        scenarios="direction_conflict,rationale_dropout",
        severity="medium",
        copies_per_row=1,
        include_clean=True,
        seed=2027,
        limit=None,
        max_output_rows=None,
    )
    rows = build_rows(args)
    assert len(rows) == 3
    assert all(row["label"] == source["label"] for row in rows)
    assert rows[1]["record"]["policy_direction"] == "short"
    assert rows[1]["messages"][-1]["role"] == "assistant"


def test_inference_output_key_prefers_robust_sample_id():
    row = {
        "meta": {
            "sample_id": "same-day|direction_conflict|0",
            "date": "2024-07-01",
            "sector": "auto",
            "base": "MR",
        }
    }
    assert output_key(row) == ("sample_id", "same-day|direction_conflict|0")
