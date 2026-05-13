"""Pydantic models for the HTTP API.

Kept separate from ``tradingagents.agents.schemas`` (which is the LLM
structured-output layer) so the wire format can evolve independently of the
agent contracts.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Market(str, Enum):
    A_SHARE = "a_share"
    HONG_KONG = "hong_kong"
    US = "us"
    OTHER = "other"


class AnalysisRequest(BaseModel):
    ticker: str = Field(description="Ticker to analyze, e.g. '000001', '600519.SS', 'AAPL'")
    trade_date: str = Field(description="Reference date in YYYY-MM-DD")
    selected_analysts: List[Literal["market", "social", "news", "fundamentals"]] = Field(
        default_factory=lambda: ["market", "news", "fundamentals"],
    )
    llm_provider: Optional[str] = Field(default=None, description="Override the configured provider")
    deep_think_llm: Optional[str] = None
    quick_think_llm: Optional[str] = None
    max_debate_rounds: Optional[int] = Field(default=None, ge=1, le=5)
    max_risk_discuss_rounds: Optional[int] = Field(default=None, ge=1, le=5)
    output_language: Optional[str] = None


class AnalysisStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class AnalysisTask(BaseModel):
    task_id: str
    ticker: str
    trade_date: str
    market: Market
    status: AnalysisStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    error: Optional[str] = None
    current_node: Optional[str] = None
    progress_messages: List[str] = Field(default_factory=list)


class FinalDecision(BaseModel):
    rating: Optional[str] = None  # one of Buy/Overweight/Hold/Underweight/Sell
    raw_text: str
    price_target: Optional[float] = None
    time_horizon: Optional[str] = None


class AnalysisReport(BaseModel):
    task_id: str
    ticker: str
    trade_date: str
    market: Market
    status: AnalysisStatus
    market_report: Optional[str] = None
    sentiment_report: Optional[str] = None
    news_report: Optional[str] = None
    fundamentals_report: Optional[str] = None
    investment_plan: Optional[str] = None
    trader_investment_plan: Optional[str] = None
    final_trade_decision: Optional[str] = None
    decision: Optional[FinalDecision] = None
    error: Optional[str] = None


class ConfigPayload(BaseModel):
    """Subset of the runtime config exposed to the UI for editing."""

    llm_provider: str
    deep_think_llm: str
    quick_think_llm: str
    backend_url: Optional[str] = None
    output_language: str
    max_debate_rounds: int
    max_risk_discuss_rounds: int
    google_thinking_level: Optional[str] = None
    openai_reasoning_effort: Optional[str] = None
    anthropic_effort: Optional[str] = None
