from datetime import datetime, timezone
from types import SimpleNamespace

from tradingagents.baseline import policy_judge, policy_node
from tradingagents.baseline.policy_judge import calibrated_materiality_score
from tradingagents.baseline.policy_gate_distillation import raw_policy_adjustment
from tradingagents.baseline.policy_gate_distillation import (
    EventDecayConfig,
    trace_event_decay_policy_gate,
)
from tradingagents.baseline.schemas import (
    PolicySignal,
    PolicyTradeVerdict,
    RegimeFeatures,
)
from tradingagents.integrations import policy_gate_advisor
from tradingagents.integrations.policy_gate_advisor import (
    PolicyBriefView,
    _events_first_visible_between,
    _format_brief,
)


UTC = timezone.utc


def _event(event_id: str, published: str, *, source_doc_id: str = "doc-1", industry: str = "汽车"):
    return SimpleNamespace(
        event_id=event_id,
        source_doc_id=source_doc_id,
        pub_date=datetime.fromisoformat(published).replace(tzinfo=UTC),
        industry=industry,
        period="mid",
        direction="positive",
        strength=0.8,
        theme="消费刺激",
        evidence=["新增补贴金额和明确实施日期"],
        ticker_relevance="high",
        tradability_type="purchase_subsidy",
        urgency="short",
        is_routine=False,
        is_repeat_policy=False,
    )


def test_consumption_window_is_strict_stable_and_order_independent():
    previous = datetime(2025, 5, 9, tzinfo=UTC)
    current = datetime(2025, 5, 12, tzinfo=UTC)
    events = [
        _event("future", "2025-05-12T01:00:00"),
        _event("new-b", "2025-05-11T10:00:00"),
        _event("old", "2025-05-09T00:00:00"),
        _event("new-a", "2025-05-10T10:00:00"),
    ]

    selected = _events_first_visible_between(events, previous, current)

    assert [event.event_id for event in selected] == ["new-a", "new-b"]


def test_brief_separates_new_triggers_from_historical_context():
    state = SimpleNamespace(
        state="stable_positive",
        confidence=0.8,
        long_bias=0.6,
        mid_bias=0.4,
        short_bias=0.1,
    )
    new = _event("new", "2025-05-11T10:00:00")
    old = _event("old", "2025-04-20T10:00:00")

    brief = _format_brief("汽车", state, [old], trigger_events=[new])

    assert "今日未消费的新行业事件" in brief
    assert "历史政策背景" in brief
    assert brief.index("新增补贴金额") < brief.index("历史政策背景")


def test_judge_short_circuits_when_only_historical_context_exists(monkeypatch):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("LLM must not run without a new event")

    monkeypatch.setattr(policy_judge, "_invoke_structured", fail_if_called)
    signal = PolicySignal(
        available=True,
        industry="汽车",
        brief_text="历史政策背景",
        new_event_ids=[],
    )
    config = SimpleNamespace(
        language_instruction=lambda: "",
        policy_judge_cache_enabled=False,
    )

    verdict = policy_judge.judge_policy_tradability(
        object(), "516110.SH", "2025-05-12", RegimeFeatures(), signal, config
    )

    assert verdict.direction == "neutral"
    assert verdict.tradable == 0.0
    assert "消费门" in verdict.rationale


def test_judge_runs_once_for_aggregated_new_events(monkeypatch):
    expected = PolicyTradeVerdict(
        tradable=0.8,
        direction="long",
        conviction=0.7,
        expected_horizon="mid",
        already_priced=False,
        rationale="存在新增量。",
    )
    calls = []

    def fake_invoke(_llm, messages):
        calls.append(messages)
        return expected

    monkeypatch.setattr(policy_judge, "_invoke_structured", fake_invoke)
    signal = PolicySignal(
        available=True,
        industry="汽车",
        brief_text="两条今日新事件",
        new_event_ids=["event-a", "event-b"],
    )
    config = SimpleNamespace(
        language_instruction=lambda: "",
        policy_judge_cache_enabled=False,
    )

    verdict = policy_judge.judge_policy_tradability(
        object(), "516110.SH", "2025-05-12", RegimeFeatures(), signal, config
    )

    assert verdict == expected
    assert len(calls) == 1


def test_judge_normalizes_legacy_redundancy_flag_from_material_update(monkeypatch):
    expected = PolicyTradeVerdict(
        tradable=0.6,
        direction="long",
        conviction=0.6,
        expected_horizon="mid",
        already_priced=False,
        material_update=False,
        update_type="reaffirmation",
        materiality_score=0.3,
        rationale="只是重复表态。",
    )
    monkeypatch.setattr(
        policy_judge,
        "_invoke_structured",
        lambda _llm, _messages: expected,
    )
    signal = PolicySignal(
        available=True,
        industry="汽车",
        brief_text="一条重复的新文件",
        new_event_ids=["event-a"],
    )
    config = SimpleNamespace(
        language_instruction=lambda: "",
        policy_judge_cache_enabled=False,
    )

    verdict = policy_judge.judge_policy_tradability(
        object(), "516110.SH", "2025-05-12", RegimeFeatures(), signal, config
    )

    assert not verdict.material_update
    assert not verdict.already_priced
    assert verdict.materiality_score == 0.3


def test_materiality_type_calibration_is_soft_and_auditable():
    def verdict(update_type):
        return PolicyTradeVerdict(
            tradable=0.5,
            direction="long",
            conviction=0.5,
            expected_horizon="mid",
            update_type=update_type,
            materiality_score=0.37,
            rationale="test",
        )

    assert calibrated_materiality_score(verdict("new_policy")) == 1.0
    assert calibrated_materiality_score(verdict("implementation_followup")) == 0.75
    assert calibrated_materiality_score(verdict("reaffirmation")) == 0.5
    assert calibrated_materiality_score(verdict("duplicate")) == 0.0


def test_policy_judge_reuses_content_addressed_cache(monkeypatch):
    cached = PolicyTradeVerdict(
        tradable=0.7,
        direction="long",
        conviction=0.8,
        expected_horizon="long",
        update_type="new_policy",
        materiality_score=1.0,
        rationale="cached",
    )
    monkeypatch.setattr(policy_judge, "_load_cached_verdict", lambda _key: cached)
    monkeypatch.setattr(
        policy_judge,
        "_invoke_structured",
        lambda *_args: (_ for _ in ()).throw(AssertionError("LLM should not run")),
    )
    signal = PolicySignal(
        available=True,
        industry="汽车",
        brief_text="新政策",
        new_event_ids=["event-a"],
    )
    config = SimpleNamespace(
        language_instruction=lambda: "",
        policy_judge_cache_enabled=True,
        llm_provider="deepseek",
        trader_model="deepseek-v4-flash",
    )

    verdict = policy_judge.judge_policy_tradability(
        object(), "516110.SH", "2025-05-12", RegimeFeatures(), signal, config
    )

    assert verdict == cached


def test_policy_judge_cache_key_changes_with_model():
    messages = [{"role": "user", "content": "same prompt"}]
    flash = SimpleNamespace(llm_provider="deepseek", trader_model="flash")
    pro = SimpleNamespace(llm_provider="deepseek", trader_model="pro")

    assert policy_judge._cache_key(messages, flash) != policy_judge._cache_key(messages, pro)


def test_evaluate_policy_attaches_deterministic_trigger_ids(monkeypatch):
    class FakeAdvisor:
        def brief_with_triggers(self, _ticker, decision_dt, previous_dt):
            assert decision_dt == datetime(2025, 5, 12, tzinfo=UTC)
            assert previous_dt == datetime(2025, 5, 9, tzinfo=UTC)
            return PolicyBriefView(
                text="trigger plus context",
                industry="汽车",
                new_event_ids=("event-a",),
                new_source_doc_ids=("doc-a",),
            )

    monkeypatch.setattr(policy_node, "_get_advisor", lambda _path: FakeAdvisor())
    monkeypatch.setattr(policy_node, "_previous_trading_day", lambda _day: "2025-05-09")
    monkeypatch.setattr(policy_gate_advisor, "_lookup_industry", lambda _ticker: "汽车")
    monkeypatch.setattr(policy_node, "_attach_state", lambda *_args: None)
    monkeypatch.setattr(policy_node, "_attach_verdict", lambda *_args: None)
    config = SimpleNamespace(use_policy=True, policy_events_path="events.jsonl")

    signal = policy_node.evaluate_policy("516110.SH", "2025-05-12", config)

    assert signal.has_new_events
    assert signal.new_event_ids == ["event-a"]
    assert signal.new_source_doc_ids == ["doc-a"]
    assert signal.previous_decision_date == "2025-05-09"


def test_teacher_cannot_reuse_stored_adjustment_without_new_event():
    consumed = {
        "policy_consumption_gate_enabled": True,
        "policy_new_event_ids": [],
        "policy_adj": 0.25,
    }
    fresh = {
        "policy_consumption_gate_enabled": True,
        "policy_new_event_ids": ["event-a"],
        "policy_adj": 0.25,
    }

    assert raw_policy_adjustment(consumed) == 0.0
    assert raw_policy_adjustment(fresh) == 0.25


def _decay_record(date: str, *, material=True, price_pass=True, horizon="long"):
    return {
        "date": date,
        "current_base_exposure": 0.2,
        "policy_consumption_gate_enabled": True,
        "policy_new_event_ids": [f"event-{date}"],
        "policy_adj": 0.2,
        "policy_direction": "long",
        "policy_tradable": 0.8,
        "policy_conviction": 0.8,
        "policy_expected_horizon": horizon,
        "policy_material_update": material,
        "sector_return_7d": 0.01 if price_pass else -0.05,
        "relative_return_7d": 0.0 if price_pass else -0.05,
        "relative_return_20d": 0.01 if price_pass else -0.05,
        "above_ma20": price_pass,
    }


def test_event_decay_memory_fades_without_reinjecting_old_event():
    first = _decay_record("2025-05-12")
    second = {
        **_decay_record("2025-05-13"),
        "policy_new_event_ids": [],
        "policy_adj": 0.2,
    }
    steps = trace_event_decay_policy_gate(
        [first, second],
        config=EventDecayConfig(
            fast_half_life=1.0,
            long_slow_half_life=2.0,
            saturation_scale=1.0,
        ),
    )

    assert steps[0].accepted_adjustment > 0.0
    assert steps[1].raw_adjustment == 0.0
    assert 0.0 < steps[1].evidence < steps[0].evidence
    assert 0.0 < steps[1].selected_overlay < steps[0].selected_overlay


def test_material_update_false_blocks_event_memory_write():
    step = trace_event_decay_policy_gate(
        [_decay_record("2025-05-12", material=False)]
    )[0]

    assert step.raw_adjustment > 0.0
    assert step.accepted_adjustment == 0.0
    assert step.state_after.atoms == ()
    assert step.target_exposure == step.base_exposure


def test_reaffirmation_gets_soft_weight_instead_of_binary_rejection():
    reaffirmation = _decay_record("2025-05-12", material=False)
    reaffirmation.pop("policy_adj")
    reaffirmation["policy_materiality_score"] = 0.3
    full = {**reaffirmation, "policy_materiality_score": 1.0}

    soft_step = trace_event_decay_policy_gate([reaffirmation])[0]
    full_step = trace_event_decay_policy_gate([full])[0]

    assert 0.0 < soft_step.accepted_adjustment < full_step.accepted_adjustment
    assert soft_step.selected_overlay < full_step.selected_overlay


def test_price_failure_softens_only_slow_memory():
    record = _decay_record("2025-05-12", price_pass=False)
    blocked = trace_event_decay_policy_gate(
        [record], config=EventDecayConfig(price_fail_multiplier=0.0)
    )[0]
    softened = trace_event_decay_policy_gate(
        [record], config=EventDecayConfig(price_fail_multiplier=0.5)
    )[0]

    assert blocked.state_after.atoms[0].fast_value == softened.state_after.atoms[0].fast_value
    assert blocked.state_after.atoms[0].slow_value == 0.0
    assert softened.state_after.atoms[0].slow_value > 0.0


def test_event_evidence_is_saturated_below_overlay_cap():
    records = [
        _decay_record(f"2025-05-{day:02d}")
        for day in range(12, 18)
    ]
    config = EventDecayConfig(cap=0.6, saturation_scale=0.1)
    final = trace_event_decay_policy_gate(records, config=config)[-1]

    assert final.evidence > 1.0
    assert 0.0 < final.selected_overlay <= config.cap
