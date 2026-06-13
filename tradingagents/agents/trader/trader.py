"""Trader: turns the Research Manager's investment plan into a concrete transaction proposal."""

from __future__ import annotations

import functools

from langchain_core.messages import AIMessage

from tradingagents.agents.schemas import TraderProposal, render_trader_proposal
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_language_instruction,
)
from tradingagents.agents.utils.structured import (
    bind_structured,
    invoke_structured_or_freetext,
)


def create_trader(llm):
    structured_llm = bind_structured(llm, TraderProposal, "Trader")

    def trader_node(state, name):
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        investment_plan = state["investment_plan"]

        # Plan B: inject a PIT-safe policy brief so the trader weighs policy
        # itself (soft), rather than the Plan-A hard gate forcing the rating
        # afterwards. Gated by POLICY_GATE_TRADER_BRIEF inside the helper;
        # returns None (→ no-op) when disabled / unavailable.
        policy_block = ""
        trade_date = state.get("trade_date")
        if trade_date:
            try:
                from tradingagents.integrations.policy_gate_advisor import (
                    policy_brief_for_prompt,
                )
                brief = policy_brief_for_prompt(company_name, trade_date)
                if brief:
                    policy_block = (
                        "\n\n该标的所属行业的政策面参考 (point-in-time，客观信息供你权衡):\n"
                        f"{brief}\n"
                    )
            except Exception:
                pass

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a trading agent analyzing market data to make investment decisions. "
                    "Based on your analysis, provide a specific recommendation to buy, sell, or hold. "
                    "Synthesize the technical/market signals, the news flow, AND the policy backdrop "
                    "(when a policy brief is provided) — weigh all three; do not anchor on price action alone. "
                    "Anchor your reasoning in the analysts' reports, the research plan, and any policy brief provided."
                    + get_language_instruction()
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Based on a comprehensive analysis by a team of analysts, here is an investment "
                    f"plan tailored for {company_name}. {instrument_context} This plan incorporates "
                    f"insights from current technical market trends, macroeconomic indicators, and "
                    f"social media sentiment. Use this plan as a foundation for evaluating your next "
                    f"trading decision.\n\nProposed Investment Plan: {investment_plan}\n"
                    f"{policy_block}\n"
                    f"Leverage these insights to make an informed and strategic decision."
                ),
            },
        ]

        trader_plan = invoke_structured_or_freetext(
            structured_llm,
            llm,
            messages,
            render_trader_proposal,
            "Trader",
        )

        return {
            "messages": [AIMessage(content=trader_plan)],
            "trader_investment_plan": trader_plan,
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
