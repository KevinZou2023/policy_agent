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


# ---------------------------------------------------------------------------
# ETF
# ---------------------------------------------------------------------------


class EtfSyncRequest(BaseModel):
    """Trigger a sync into ``storage.docs()``.

    ``ts_code`` doubles as ``index_code`` when ``constituents=True``.
    Date fields are required for daily/nav, optional otherwise.
    """

    ts_code: str = Field(description="ETF code (e.g. 510300.SH) or index code (e.g. 000300.SH)")
    basic: bool = False
    daily: bool = False
    nav: bool = False
    constituents: bool = False
    holdings: bool = False
    start_date: Optional[str] = Field(default=None, description="YYYY-MM-DD for daily / nav")
    end_date: Optional[str] = Field(default=None, description="YYYY-MM-DD for daily / nav")
    trade_date: Optional[str] = Field(default=None, description="YYYY-MM-DD for constituents")
    period: Optional[str] = Field(default=None, description="YYYYMMDD quarter-end for holdings")


class EtfSyncResult(BaseModel):
    collection: str
    source: Optional[str] = None
    written: int


class EtfSyncResponse(BaseModel):
    ts_code: str
    results: List[EtfSyncResult]


class EtfBasic(BaseModel):
    ts_code: str
    name: Optional[str] = None
    list_date: Optional[str] = None
    fund_type: Optional[str] = None
    benchmark: Optional[str] = None
    source: Optional[str] = None


class EtfDailyBar(BaseModel):
    trade_date: str  # YYYYMMDD
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    pre_close: Optional[float] = None
    vol: Optional[float] = None
    amount: Optional[float] = None
    pct_chg: Optional[float] = None


class EtfNavPoint(BaseModel):
    nav_date: str  # YYYYMMDD
    unit_nav: Optional[float] = None
    accum_nav: Optional[float] = None


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


class BacktestRunRequest(BaseModel):
    strategy: Literal["buy_and_hold"] = "buy_and_hold"
    ticker: str = Field(description="Primary instrument, e.g. 510300.SH")
    start_date: str = Field(description="YYYY-MM-DD")
    end_date: str = Field(description="YYYY-MM-DD")
    starting_cash: float = 1_000_000.0
    costs: Literal["etf", "etf_t0", "stock"] = "etf"
    slippage_bps: float = Field(default=0.0, ge=0.0, le=500.0)
    liquidate_at_end: bool = False
    forbid_limit_up_down: bool = True


class BacktestMetrics(BaseModel):
    total_return: float = 0.0
    cagr: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    trade_count: int = 0
    days: int = 0
    # Extended metrics (zeros when not computable):
    total_fees: float = 0.0
    turnover: float = 0.0
    average_exposure: float = 0.0
    max_exposure: float = 0.0
    calmar: float = 0.0
    drawdown_days: int = 0
    alpha: float = 0.0
    benchmark_return: float = 0.0
    info_ratio: float = 0.0
    beta: float = 0.0


class BacktestTrade(BaseModel):
    seq: int
    date: str
    ts_code: str
    side: str
    shares: int
    price: float
    commission: float
    stamp_duty: float
    realized_pnl: float = 0.0
    reason: str = ""


class BacktestEquityPoint(BaseModel):
    date: str
    equity: float
    cash: float


class BacktestRunSummary(BaseModel):
    run_id: str
    ticker: str
    strategy: str
    start_date: str
    end_date: str
    starting_cash: float
    status: str
    created_at: Optional[str] = None
    metrics: BacktestMetrics
    trades_count: int
    equity_points: int
    error: Optional[str] = None
    params: dict = Field(default_factory=dict)
    demo_only: bool = Field(
        default=False,
        description="True when consuming decisions from a non-strict batch run.",
    )


class BacktestRunDetail(BaseModel):
    summary: BacktestRunSummary
    trades: List[BacktestTrade]
    equity_curve: List[BacktestEquityPoint]


class BacktestWithBenchmarksResponse(BaseModel):
    """Bundle of strategy + comparison benchmarks over the same window.

    All four runs share start/end/cash so the equity curves overlay
    cleanly. The frontend uses ``ai.summary.metrics.total_return -
    bah.summary.metrics.total_return`` for the headline alpha.
    """

    ai: BacktestRunDetail
    buy_and_hold: BacktestRunDetail
    cash: BacktestRunDetail
    random_same_turnover: BacktestRunDetail


class BacktestFromAnalysisRequest(BaseModel):
    """Run a backtest using the rating from a finished analysis.

    Pulls ``ticker``, ``trade_date`` and ``decision.rating`` from the
    ``analysis_reports`` doc keyed by ``task_id``. ``hold_days`` is the
    number of calendar days *after* ``trade_date`` to keep the position
    open before the engine measures equity.
    """

    task_id: str
    hold_days: int = Field(default=30, ge=1, le=365)
    starting_cash: float = 1_000_000.0
    costs: Literal["etf", "etf_t0", "stock"] = "etf"


# ---------------------------------------------------------------------------
# Rolling decisions / research
# ---------------------------------------------------------------------------


_RATINGS = Literal["Buy", "Overweight", "Hold", "Underweight", "Sell"]


class DailyDecision(BaseModel):
    """One analyst rating at one point in time."""

    ticker: str
    trade_date: str = Field(description="YYYY-MM-DD")
    rating: _RATINGS
    source: str = Field(default="manual", description="manual / analysis / llm_batch / ...")
    task_id: Optional[str] = Field(default=None, description="originating analysis task, if any")
    decision_run_id: Optional[str] = Field(
        default=None,
        description="frozen decision_run this row belongs to (None for manual / analysis-derived)",
    )
    confidence: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="LLM confidence in [0,1]; used by smoothing strategies",
    )
    horizon_days: Optional[int] = Field(default=None, ge=1)
    raw_decision: Optional[str] = Field(default=None, description="Portfolio Manager's full text")
    note: Optional[str] = None
    demo_only: bool = False


class DecisionsIngestRequest(BaseModel):
    """Bulk-upsert decisions into the ``daily_decisions`` collection."""

    decisions: List[DailyDecision]
    replace: bool = Field(
        default=False,
        description="When true, wipe existing decisions for the affected (ticker, trade_date) keys before inserting.",
    )


class DecisionsIngestResponse(BaseModel):
    written: int
    tickers: List[str]
    date_range: Optional[dict] = None  # {"start": ..., "end": ...}


class BatchRunRequest(BaseModel):
    """Drive ``TradingAgentsGraph`` over a series of historical dates.

    Two modes:
        * ``strict=True`` (default) — only ``market`` analyst is allowed,
          because that's the only data source the dataflows layer
          honours a point-in-time cutoff for. Selecting any other
          analyst raises HTTP 400.
        * ``strict=False`` — allow ``fundamentals / news / social`` but
          tag the resulting ``decision_run`` and every downstream
          ``backtest_run`` as ``demo_only``. UI dims those runs and
          their alpha numbers are not investment-grade.
    """

    ticker: str
    start_date: str = Field(description="YYYY-MM-DD")
    end_date: str = Field(description="YYYY-MM-DD")
    frequency: Literal["daily", "weekly"] = "weekly"
    analysts: List[Literal["market", "social", "news", "fundamentals"]] = Field(
        default_factory=lambda: ["market"],
    )
    strict: bool = True
    concurrency: int = Field(
        default=1, ge=1, le=128,
        description="Number of dates to evaluate in parallel. Each worker uses its own graph instance.",
    )
    llm_provider: Optional[str] = None
    deep_think_llm: Optional[str] = None
    quick_think_llm: Optional[str] = None


class BatchRunStatus(BaseModel):
    job_id: str
    ticker: str
    start_date: str
    end_date: str
    frequency: str
    analysts: List[str]
    status: str
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    current_date: Optional[str] = None
    completed: int
    total: int
    ratings: dict
    errors: List[dict]
    warnings: List[str] = Field(
        default_factory=list,
        description="Setup-time warnings (e.g. look-ahead-prone analysts selected).",
    )
    strict: bool = True
    demo_only: bool = False


class BacktestRollingRequest(BaseModel):
    """Run a rolling backtest fed by ``daily_decisions``.

    Two consumption modes, in priority order:
        1. ``decision_run_id`` → consume exactly the rows from that frozen run
           (reproducible; preferred). ``ticker`` is derived from the run.
        2. ``ticker`` + ``start_date`` (+ optional ``end_date``) → legacy
           "by window" mode; reads every row in the window regardless of run.
           Use this for hand-rolled timelines or merging across runs.
    """

    decision_run_id: Optional[str] = Field(
        default=None,
        description="Preferred: frozen decision_run to consume.",
    )
    ticker: Optional[str] = None
    start_date: Optional[str] = Field(default=None, description="YYYY-MM-DD (required for legacy mode)")
    end_date: Optional[str] = Field(default=None, description="YYYY-MM-DD; defaults to latest decision")
    starting_cash: float = 1_000_000.0
    costs: Literal["etf", "etf_t0", "stock"] = "etf"
    rebalance_threshold: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="Skip a rebalance if current weight is within this much of the target.",
    )
    slippage_bps: float = Field(default=0.0, ge=0.0, le=500.0)
    liquidate_at_end: bool = False
    forbid_limit_up_down: bool = True
    confidence_smoothing: bool = Field(
        default=False,
        description="When true, blend the rating's nominal weight with smoothing_neutral by confidence.",
    )
    smoothing_neutral: float = Field(default=0.5, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Decision runs (frozen set produced by one AI batch)
# ---------------------------------------------------------------------------


class DecisionRun(BaseModel):
    """One AI batch invocation, frozen for reproducible replay."""

    run_id: str
    ticker: str
    start_date: str
    end_date: str
    frequency: str
    analysts: List[str]
    strict: bool = True
    demo_only: bool = False
    status: str  # pending / running / completed / failed / cancelled
    created_at: Optional[str] = None
    finished_at: Optional[str] = None
    llm_provider: Optional[str] = None
    deep_think_llm: Optional[str] = None
    quick_think_llm: Optional[str] = None
    decision_count: int = 0
    error_count: int = 0
    warnings: List[str] = Field(default_factory=list)
