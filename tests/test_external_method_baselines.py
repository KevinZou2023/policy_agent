"""Fast protocol tests for the external-baseline evaluator."""

from __future__ import annotations

import json
from datetime import date, timedelta

from codex_tmp.evaluate_external_method_baselines import (
    BOOTSTRAP_SEED,
    DecisionCache,
    INDUSTRIES,
    DocumentDecision,
    LLMCaller,
    PolicyDocument,
    PolicyOnlyFinMem,
    PolicyOnlyFinAgent,
    block_bootstrap_difference,
    bundle_finagent_documents,
    make_daily_actions,
    resolve_decision_date,
    validate_actions,
)


def _doc(*, document_id: str, score: float, date: str = "2025-01-03") -> tuple[PolicyDocument, DocumentDecision]:
    meta = INDUSTRIES["auto"]
    document = PolicyDocument(
        document_id=document_id,
        source_document_id=document_id,
        event_id=document_id,
        industry_key="auto",
        industry=meta["industry"],
        ticker=meta["ticker"],
        etf_name=meta["etf_name"],
        published_at=f"{date}T02:00:00+00:00",
        available_date=date,
        decision_date=date,
        text="政策文本",
        text_source="raw_document:test",
        direction_label=None,
        source_file="test",
    )
    action = "buy" if score > 0 else "sell" if score < 0 else "hold"
    decision = DocumentDecision(
        document_id=document_id,
        source_document_id=document_id,
        industry_key="auto",
        industry=meta["industry"],
        ticker=meta["ticker"],
        published_at=document.published_at,
        available_date=date,
        decision_date=date,
        method="dictionary",
        raw_score=score,
        raw_action=action,
        final_action=action,
        model_version="test",
        text_source="raw_document:test",
    )
    return document, decision


def test_same_day_scores_are_averaged_and_hold_keeps_position():
    _, positive = _doc(document_id="positive", score=1.0)
    _, negative = _doc(document_id="negative", score=-1.0)
    rows = make_daily_actions(
        method="dictionary",
        decisions=[positive, negative],
        calendar=["2025-01-02", "2025-01-03", "2025-01-06"],
    )
    auto_rows = [row for row in rows if row["industry_key"] == "auto"]
    assert auto_rows[1]["event_count"] == 2
    assert auto_rows[1]["final_action"] == "hold"
    assert auto_rows[1]["target_weight"] == 0.0
    assert all(row["passed"] for row in validate_actions(rows))


def test_after_close_document_waits_to_next_trade_day_close():
    available, decision = resolve_decision_date(
        "2024-01-03T11:00:00+00:00",  # 19:00 China time, after market close
        ["2024-01-03", "2024-01-04", "2024-01-05"],
    )
    assert available == "2024-01-03"
    assert decision == "2024-01-04"


def test_block_bootstrap_is_seeded_and_reports_annualised_difference():
    values = [0.001, -0.0005, 0.002, 0.0] * 16
    first = block_bootstrap_difference(values, iterations=100, seed=BOOTSTRAP_SEED)
    second = block_bootstrap_difference(values, iterations=100, seed=BOOTSTRAP_SEED)
    assert first == second
    assert first["block_size"] == 20
    assert first["annualized_return_difference"] is not None


def test_finmem_industry_parallelism_preserves_each_industry_chain(tmp_path):
    """Independent sector chains can run concurrently without mixing memories."""

    documents = []
    closes = {}
    for industry_key in ("auto", "computer"):
        meta = INDUSTRIES[industry_key]
        closes[meta["ticker"]] = {"2023-01-02": 1.0, "2023-01-03": 1.01}
        for index, decision_date in enumerate(("2023-01-02", "2023-01-03"), start=1):
            document_id = f"{industry_key}-{index}"
            documents.append(
                PolicyDocument(
                    document_id=document_id,
                    source_document_id=document_id,
                    event_id=document_id,
                    industry_key=industry_key,
                    industry=meta["industry"],
                    ticker=meta["ticker"],
                    etf_name=meta["etf_name"],
                    published_at=f"{decision_date}T08:00:00+08:00",
                    available_date=decision_date,
                    decision_date=decision_date,
                    text=f"{industry_key} 政策 {index}",
                    text_source="raw_document:test",
                    direction_label=None,
                    source_file="test",
                )
            )

    def evaluate(output_name: str, workers: int):
        output_dir = tmp_path / output_name
        method = PolicyOnlyFinMem(
            cache=DecisionCache(output_dir, "policy_only_finmem"),
            caller=LLMCaller(enabled=False, provider="deepseek", model="test", base_url=None, timeout=1),
            closes=closes,
            industry_workers=workers,
        )
        return sorted(method.score_documents(documents), key=lambda item: item.document_id)

    serial = evaluate("serial", 1)
    parallel = evaluate("parallel", 2)
    assert [(item.document_id, item.raw_action, item.failure_reason, item.reflection) for item in parallel] == [
        (item.document_id, item.raw_action, item.failure_reason, item.reflection) for item in serial
    ]


def test_finagent_starts_memory_in_2024_and_only_retrieves_matured_outcomes(tmp_path):
    class StubCaller:
        enabled = True
        provider = "stub"
        model = "stub"
        base_url = None
        timeout = 1
        version = "stub:deterministic;temperature=0"

        def invoke(self, prompt: str):
            if "市场信息与低层反思模块" in prompt:
                return json.dumps(
                    {
                        "market_summary": "行业支持政策",
                        "retrieval_query": "行业支持",
                        "short_term": "短期关注落地",
                        "medium_term": "中期关注需求",
                        "long_term": "长期关注产业升级",
                    },
                    ensure_ascii=False,
                ), ""
            return json.dumps(
                {"high_level_reflection": "只参考已到期结果", "reasoning": "政策偏正面", "action": "buy"},
                ensure_ascii=False,
            ), ""

    trading_days = []
    current = date(2024, 1, 2)
    while len(trading_days) < 30:
        if current.weekday() < 5:
            trading_days.append(current.isoformat())
        current += timedelta(days=1)
    meta = INDUSTRIES["auto"]
    closes = {
        meta["ticker"]: {day: 1.0 + index * 0.01 for index, day in enumerate(trading_days)},
        "510300.SH": {day: 1.0 + index * 0.002 for index, day in enumerate(trading_days)},
    }

    def policy(document_id: str, decision_date: str) -> PolicyDocument:
        return PolicyDocument(
            document_id=document_id,
            source_document_id=document_id,
            event_id=document_id,
            industry_key="auto",
            industry=meta["industry"],
            ticker=meta["ticker"],
            etf_name=meta["etf_name"],
            published_at=f"{decision_date}T08:00:00+08:00",
            available_date=decision_date,
            decision_date=decision_date,
            text=f"{document_id} 行业支持政策",
            text_source="raw_document:test",
            direction_label=None,
            source_file="test",
        )

    method = PolicyOnlyFinAgent(
        cache=DecisionCache(tmp_path, "policy_only_finagent"),
        caller=StubCaller(),
        closes=closes,
    )
    decisions = method.score_documents(
        [
            policy("ignored-2023", "2023-12-29"),
            policy("warmup-first", trading_days[0]),
            policy("warmup-after-20d", trading_days[22]),
        ]
    )
    assert [item.document_id for item in decisions] == ["warmup-first", "warmup-after-20d"]
    first_artifact = json.loads(decisions[0].reflection)
    second_artifact = json.loads(decisions[1].reflection)
    assert first_artifact["matured_high_memory_count"] == 0
    assert second_artifact["matured_high_memory_count"] == 1
    assert second_artifact["retrieved_ids"]["high"] == ["warmup-first"]


def test_finagent_bundles_same_industry_day_without_cross_industry_mixing():
    auto_doc, _ = _doc(document_id="auto-one", score=1.0)
    auto_doc_two = PolicyDocument(**{**auto_doc.__dict__, "document_id": "auto-two", "source_document_id": "auto-two", "event_id": "auto-two", "text": "第二条汽车政策"})
    computer = INDUSTRIES["computer"]
    computer_doc = PolicyDocument(
        document_id="computer-one",
        source_document_id="computer-one",
        event_id="computer-one",
        industry_key="computer",
        industry=computer["industry"],
        ticker=computer["ticker"],
        etf_name=computer["etf_name"],
        published_at=auto_doc.published_at,
        available_date=auto_doc.available_date,
        decision_date=auto_doc.decision_date,
        text="计算机政策",
        text_source="raw_document:test",
        direction_label=None,
        source_file="test",
    )
    bundles = bundle_finagent_documents([auto_doc, auto_doc_two, computer_doc])
    assert len(bundles) == 2
    auto_bundle = next(item for item in bundles if item.industry_key == "auto")
    assert "auto-one" in auto_bundle.text and "auto-two" in auto_bundle.text
    assert "computer-one" not in auto_bundle.text
    assert auto_bundle.text_source.endswith("documents=2")
