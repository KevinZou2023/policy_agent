import json

from tradingagents.baseline.learnable_policy_gate_data import (
    GateSequenceDataset,
    MARKET_FEATURE_SIZE,
    build_event_history_lookup,
    build_gate_example,
    build_recent_history_lookup,
    fit_market_feature_stats,
)


def _row(day, summary, event_id, *, base="MR", sector="auto", ticker="516110.SH"):
    record = {
        "date": day,
        "sector": sector,
        "ticker": ticker,
        "base": base,
        "policy_summary": summary,
        "policy_direction": "long",
        "policy_tradable": 0.8,
        "policy_conviction": 0.7,
        "policy_expected_horizon": "mid",
        "policy_rationale": "test rationale",
        "policy_new_event_ids": [event_id] if event_id else [],
        "policy_material_update": True,
        "policy_update_type": "material_update",
        "policy_already_priced": False,
        "policy_adj": 0.1,
        "sector_return_7d": 0.01,
        "sector_return_20d": 0.02,
        "relative_return_7d": 0.0,
        "relative_return_20d": 0.01,
        "volatility_20d": 0.02,
        "drawdown": -0.03,
        "above_ma20": True,
        "current_base_exposure": 0.4,
        "policy_hard_overlay_before": 0.0,
        "policy_state_before": 0.0,
        "policy_cash_remaining_before": 0,
        "gate_h": 10,
    }
    return {
        "record": record,
        "meta": {
            "date": day,
            "sector": sector,
            "ticker": ticker,
            "base": base,
        },
        "label": {
            "gate_trace": {
                "digestion_gate": "passed",
                "price_confirmation": "pass",
                "cash_h": "inactive",
            },
            "state_transition": {
                "raw_adjustment": 0.1,
                "accepted_adjustment": 0.1,
                "hard_overlay_after": 0.1,
                "decaying_state_after": 0.1,
                "cash_remaining_after": 0,
            },
            "target_exposure": 0.5,
        },
    }


def test_recent_history_is_prior_date_same_etf_and_deduplicated_across_bases():
    first = _row("2023-01-03", "first policy", "e1")
    duplicate_base = _row("2023-01-03", "first policy", "e1", base="TREND")
    second = _row("2023-01-04", "second policy", "e2")
    other_sector = _row(
        "2023-01-03",
        "medical policy",
        "m1",
        sector="medical",
        ticker="512010.SH",
    )
    lookup = build_recent_history_lookup(
        [first, duplicate_base, second, other_sector], max_history=5
    )

    history = lookup[("auto", "516110.SH", "2023-01-04")]
    assert [item["summary"] for item in history] == ["first policy"]
    assert all(item["date"] < "2023-01-04" for item in history)
    assert "medical policy" not in {item["summary"] for item in history}


def test_gate_prompt_excludes_teacher_and_precomputed_gate_answers():
    rows = [
        _row("2023-01-03", "first policy", "e1"),
        _row("2023-01-04", "second policy", "e2"),
    ]
    history = build_recent_history_lookup(rows, max_history=5)
    stats = fit_market_feature_stats(rows)
    example = build_gate_example(rows[1], history_lookup=history, market_stats=stats)
    rendered = json.dumps(example["messages"], ensure_ascii=False)

    assert "first policy" in rendered
    assert "second policy" in rendered
    assert "material_update" not in rendered
    assert "already_priced" not in rendered
    assert "digestion_gate" not in rendered
    assert "target_exposure" not in rendered
    assert len(example["market_features"]) == MARKET_FEATURE_SIZE


def test_raw_event_history_uses_real_events_and_strict_prior_dates():
    rows = [
        _row("2023-01-04", "daily verdict", ""),
        _row("2023-01-05", "another daily verdict", ""),
    ]
    events = [
        {
            "event_id": "old",
            "pub_date": "2023-01-03T08:00:00+00:00",
            "industry": "汽车",
            "direction": "positive",
            "period": "mid",
            "evidence": ["older real event"],
        },
        {
            "event_id": "same-day",
            "pub_date": "2023-01-05T08:00:00+00:00",
            "industry": "汽车",
            "direction": "positive",
            "period": "short",
            "evidence": ["current event"],
        },
    ]
    lookup = build_event_history_lookup(rows, events, max_history=5)

    assert [item["event_id"] for item in lookup[("auto", "516110.SH", "2023-01-05")]] == [
        "old"
    ]
    assert "same-day" not in {
        item["event_id"] for item in lookup[("auto", "516110.SH", "2023-01-05")]
    }


def test_sequence_dataset_groups_each_base_chronologically():
    rows = [
        _row("2023-01-04", "second", "e2"),
        _row("2023-01-03", "first", "e1"),
        _row("2023-01-03", "first", "e1", base="TREND"),
    ]
    history = build_recent_history_lookup(rows)
    dataset = GateSequenceDataset(
        rows,
        history_lookup=history,
        market_stats=fit_market_feature_stats(rows),
        sequence_length=2,
    )

    assert len(dataset) == 2
    mr = next(item for item in dataset.windows if item["group"][-1] == "MR")
    assert [step["meta"]["date"] for step in mr["steps"]] == [
        "2023-01-03",
        "2023-01-04",
    ]
