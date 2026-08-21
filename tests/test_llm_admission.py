from tradingagents.baseline.llm_admission import (
    AdmissionDecision,
    build_user_prompt,
    decision_to_exposure,
    is_admission_candidate,
    parse_admission_json,
    template_label_decision,
)
from tradingagents.baseline.policy_gate_distillation import (
    DistillGateConfig,
    attach_teacher_state,
    positive_price_gate_diagnostics,
    teacher_completion,
    teacher_gate_trace,
    trace_fixed_policy_gate,
)


def test_rolling_selection_loader_preserves_pit_windows(tmp_path):
    from scripts.build_llm_admission_rolling_sft import load_selections, selection_for_day

    path = tmp_path / "selected.csv"
    path.write_text(
        "base,selection_method,train,test,score,config,h,lambda,market_gate,short_gate,use_cold,use_cell,cap\n"
        "MR,execution_train,2023-01-01..2023-12-31,2024-01-01..2024-03-31,1.2,"
        "H20_l0.93_rev7_cash_H_cold_cell,20,0.93,rev7,cash_H,True,True,0.6\n",
        encoding="utf-8",
    )

    selected = load_selections(path, "execution_train")["MR"]

    assert selected[0].train_end < selected[0].test_start
    assert selected[0].config.h == 20
    assert selected[0].config.lam == 0.93
    assert selection_for_day(selected, "2024-02-01") == selected[0]
    assert selection_for_day(selected, "2024-04-01") is None


def test_parse_valid_json_with_extra_text():
    raw = 'Some text\n{"admission":"admit","action":"increase","confidence":0.72,"reason":"ok"}\n'
    result = parse_admission_json(raw)
    assert result.parse_ok
    assert result.decision.admission == "admit"
    assert result.decision.action == "increase"
    assert result.decision.confidence == 0.72


def test_parse_distill_json_ignores_auxiliary_gate_trace():
    raw = (
        '{"gate_trace":{"price_confirmation":"fail"},"admission":"admit",'
        '"action":"increase","confidence":0.7,"reason":"hard overlay"}'
    )
    result = parse_admission_json(raw)
    assert result.parse_ok
    assert result.decision.admission == "admit"
    assert result.decision.action == "increase"
    assert result.parsed_object["gate_trace"]["price_confirmation"] == "fail"


def test_parse_bad_json_falls_back_to_reject_keep():
    result = parse_admission_json("not json")
    assert not result.parse_ok
    assert result.decision.admission == "reject"
    assert result.decision.action == "keep"
    assert result.decision.confidence == 0.05


def test_parse_boolean_admission_as_prompt_only_tolerance():
    result = parse_admission_json('{"admission": true, "action": "reduce", "confidence": 0.9, "reason": "x"}')
    assert result.parse_ok
    assert result.decision.admission == "admit"
    assert result.decision.action == "reduce"


def test_parse_long_action_as_increase_tolerance():
    result = parse_admission_json('{"admission": true, "action": "long", "confidence": 0.9, "reason": "x"}')
    assert result.parse_ok
    assert result.decision.admission == "admit"
    assert result.decision.action == "increase"


def test_autonomous_rollout_state_key_isolates_robustness_scenarios():
    from scripts.infer_llm_admission import prediction_state_key, state_key

    record = {"base": "MR", "sector": "auto", "ticker": "516110.SH"}
    clean = {"meta": {"robustness_scenario": "clean"}}
    conflict = {"meta": {"robustness_scenario": "direction_conflict"}}

    assert state_key(clean, record) != state_key(conflict, record)
    assert state_key(clean, record) == ("MR", "auto", "516110.SH", "clean")
    assert prediction_state_key(
        {
            "base": "MR",
            "sector": "auto",
            "ticker": "516110.SH",
            "robustness_scenario": "clean",
        }
    ) == state_key(clean, record)


def test_positive_admit_exposure_is_long_only_and_clipped():
    record = {
        "current_base_exposure": 0.9,
        "policy_direction": "long",
        "policy_conviction": 0.8,
    }
    decision = AdmissionDecision("admit", "increase", 0.8, "edge")
    mapped = decision_to_exposure(record, decision, alpha=0.5)
    assert mapped["target_exposure"] == 1.0
    assert mapped["recommended_action"] == "increase"


def test_positive_admit_forces_increase_when_model_action_is_inconsistent():
    record = {
        "current_base_exposure": 0.5,
        "policy_direction": "long",
        "policy_conviction": 0.8,
    }
    mapped = decision_to_exposure(record, AdmissionDecision("admit", "reduce", 0.7, "edge"), alpha=0.5)
    assert mapped["target_exposure"] > 0.5
    assert mapped["recommended_action"] == "increase"


def test_reject_keeps_matched_base_despite_inconsistent_action():
    record = {
        "current_base_exposure": 0.6,
        "policy_direction": "long",
        "policy_conviction": 0.8,
    }
    mapped = decision_to_exposure(record, AdmissionDecision("reject", "reduce", 0.9, "edge"))
    assert mapped["target_exposure"] == 0.6
    assert mapped["recommended_action"] == "keep"


def test_risk_off_maps_to_cash_by_default():
    record = {
        "current_base_exposure": 0.7,
        "policy_direction": "short",
        "policy_conviction": 0.8,
    }
    decision = AdmissionDecision("risk_off", "cash", 0.8, "risk")
    mapped = decision_to_exposure(record, decision)
    assert mapped["target_exposure"] == 0.0
    assert mapped["target_exposure_delta"] == -0.7


def test_template_label_rejects_repeated_positive_even_with_edge():
    record = {
        "policy_direction": "long",
        "policy_conviction": 0.8,
        "policy_tradable": 0.9,
        "policy_already_priced": True,
    }
    decision = template_label_decision(record, future_edge=0.05, edge_threshold=0.0)
    assert decision.admission == "reject"
    assert decision.action == "keep"


def test_admission_dataset_excludes_neutral_days_by_default():
    assert not is_admission_candidate("neutral", 0.9, include_neutral_days=False, min_tradability=0.0)
    assert is_admission_candidate("long", 0.9, include_neutral_days=False, min_tradability=0.0)
    assert not is_admission_candidate("long", 0.0, include_neutral_days=False, min_tradability=0.0)
    assert is_admission_candidate("neutral", 0.9, include_neutral_days=True, min_tradability=0.0)


def _distill_record(
    date: str,
    adjustment: float,
    *,
    base: float = 0.4,
    already_priced: bool = False,
    price_pass: bool = True,
):
    return {
        "date": date,
        "sector": "auto",
        "ticker": "516110.SH",
        "base": "MR",
        "current_base_exposure": base,
        "policy_adj": adjustment,
        "policy_direction": "long" if adjustment > 0 else "short" if adjustment < 0 else "neutral",
        "policy_tradable": 0.8 if adjustment else 0.0,
        "policy_conviction": 0.8 if adjustment else 0.0,
        "policy_already_priced": already_priced,
        "sector_return_7d": 0.01 if price_pass else -0.03,
        "relative_return_7d": 0.0 if price_pass else -0.04,
        "relative_return_20d": 0.01 if price_pass else -0.03,
        "above_ma20": price_pass,
    }


def test_distill_teacher_applies_digestion_and_price_state_write():
    config = DistillGateConfig(h=10, lam=0.9)
    fresh, digested = trace_fixed_policy_gate(
        [
            _distill_record("2023-01-03", 0.1),
            _distill_record("2023-01-04", 0.1, already_priced=True),
        ],
        config=config,
    )
    assert fresh.state_write
    assert fresh.decision.admission == "admit"
    assert digested.accepted_adjustment == 0.0
    assert not digested.state_write


def test_distill_teacher_preserves_exact_hard_overlay_when_rev7_fails():
    step = trace_fixed_policy_gate(
        [_distill_record("2023-01-03", 0.1, price_pass=False)],
        config=DistillGateConfig(),
    )[0]
    assert step.price_confirmed is False
    assert not step.state_write
    assert step.target_exposure == 0.5
    assert step.decision.admission == "admit"
    assert teacher_gate_trace(step) == {
        "digestion_gate": "passed",
        "price_confirmation": "fail",
        "immediate_overlay": "positive",
        "overlay_source": "hard",
        "persistent_state": "inactive",
        "cash_h": "inactive",
        "exposure_clip": "none",
    }
    assert '"gate_trace"' in teacher_completion(step)
    completion = __import__("json").loads(teacher_completion(step))
    assert completion["state_transition"]["selected_overlay"] == 0.1
    assert completion["state_transition"]["hard_remaining_after"] == 10
    assert completion["target_exposure"] == 0.5


def test_distill_teacher_replays_decay_and_cash_h_state():
    positive = trace_fixed_policy_gate(
        [
            _distill_record("2023-01-03", 0.1),
            _distill_record("2023-01-04", 0.0),
        ],
        config=DistillGateConfig(h=2, lam=0.9),
    )
    assert positive[0].state_after.cell == 0.1
    assert positive[1].state_before.cell == 0.1
    assert round(positive[1].state_after.cell, 8) == 0.09

    negative = trace_fixed_policy_gate(
        [
            _distill_record("2023-01-03", -0.1),
            _distill_record("2023-01-04", 0.0),
            _distill_record("2023-01-05", 0.0),
        ],
        config=DistillGateConfig(h=2, lam=0.9),
    )
    assert [step.cash_active for step in negative] == [True, True, False]
    assert [step.decision.action for step in negative[:2]] == ["cash", "cash"]


def test_distill_prompt_contains_only_predecision_gate_state():
    config = DistillGateConfig()
    record = _distill_record("2023-01-03", 0.1)
    step = trace_fixed_policy_gate([record], config=config)[0]
    prompt = build_user_prompt(attach_teacher_state(record, step, config))
    assert '"policy_gate_state"' in prompt
    assert '"cash_remaining_before": 0' in prompt
    assert "teacher_target_exposure" not in prompt


def test_distill_kappa_matches_legacy_gain_and_alpha_gamma_equivalence():
    records = [
        _distill_record("2023-01-03", 0.16),
        _distill_record("2023-01-04", 0.0),
    ]
    legacy = trace_fixed_policy_gate(records, config=DistillGateConfig(gain=1.5, cap=1.0))
    reparameterized = trace_fixed_policy_gate(records, config=DistillGateConfig(kappa=0.75, cap=1.0))
    assert [step.accepted_adjustment for step in legacy] == [step.accepted_adjustment for step in reparameterized]
    assert [step.target_exposure for step in legacy] == [step.target_exposure for step in reparameterized]

    semantic_score = 0.32
    alpha_gamma_targets = []
    for alpha, gamma in [(0.5, 1.5), (0.75, 1.0), (1.0, 0.75)]:
        combo_records = [
            _distill_record("2023-01-03", alpha * semantic_score),
            _distill_record("2023-01-04", 0.0),
        ]
        steps = trace_fixed_policy_gate(combo_records, config=DistillGateConfig(gain=gamma, cap=1.0))
        alpha_gamma_targets.append(
            [(step.accepted_adjustment, step.state_after.cell, step.target_exposure) for step in steps]
        )
    assert alpha_gamma_targets[0] == alpha_gamma_targets[1] == alpha_gamma_targets[2]


def test_distill_price_prior_thresholds_and_ma_window_are_configurable():
    record = _distill_record("2023-01-03", 0.1)
    record.update(
        {
            "sector_return_7d": 0.005,
            "relative_return_7d": -0.015,
            "relative_return_20d": 0.005,
            "above_ma15": False,
            "above_ma20": True,
            "above_ma30": False,
        }
    )
    default_diag = positive_price_gate_diagnostics(record, DistillGateConfig())
    assert default_diag["momentum_branch"]
    assert default_diag["trend_branch"]
    assert default_diag["price_gate_pass"]

    strict = DistillGateConfig(
        sector_return_7d_min=0.01,
        relative_return_7d_min=-0.01,
        relative_return_20d_min=0.01,
        ma_window=30,
    )
    strict_diag = positive_price_gate_diagnostics(record, strict)
    assert not strict_diag["momentum_branch"]
    assert not strict_diag["trend_branch"]
    assert not strict_diag["price_gate_pass"]
