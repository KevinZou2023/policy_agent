"""HTTP routes for the backtest engine.

A run is fast (< 1 s for a 6-month single-instrument buy-and-hold) so we
dispatch synchronously to a worker thread and return the full result in
one shot. If long-running multi-instrument strategies show up later we
can swap this for the same task-handle pattern used by ``analysis``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query

from backend.models.schemas import (
    BacktestEquityPoint,
    BacktestFromAnalysisRequest,
    BacktestMetrics,
    BacktestRollingRequest,
    BacktestRunDetail,
    BacktestRunRequest,
    BacktestRunSummary,
    BacktestTrade,
    BacktestWithBenchmarksResponse,
)
from tradingagents import storage
from tradingagents.backtest import (
    CROSS_BORDER_ETF_COSTS,
    ETF_COSTS,
    STOCK_COSTS,
    BacktestEngine,
)
from tradingagents.backtest.persistence import list_runs, load_run, save_run
from tradingagents.backtest.strategies import (
    BuyAndHold,
    Cash,
    DecisionFollowing,
    RandomSameTurnover,
    RollingDecision,
)

logger = logging.getLogger("policy_agent.backend.backtest")

router = APIRouter(prefix="/api/backtest", tags=["backtest"])


_STRATEGIES = {
    "buy_and_hold": BuyAndHold,
}

_COST_PRESETS = {
    "etf": ETF_COSTS,
    "etf_t0": CROSS_BORDER_ETF_COSTS,
    "stock": STOCK_COSTS,
}


@router.post("/run", response_model=BacktestRunDetail)
async def run_backtest(req: BacktestRunRequest) -> BacktestRunDetail:
    """Execute a backtest synchronously and return its full detail."""
    if req.strategy not in _STRATEGIES:
        raise HTTPException(400, f"unknown strategy: {req.strategy}")
    if req.costs not in _COST_PRESETS:
        raise HTTPException(400, f"unknown costs preset: {req.costs}")

    def _run() -> BacktestRunDetail:
        strategy = _STRATEGIES[req.strategy](ts_code=req.ticker)
        engine = BacktestEngine(
            strategy=strategy,
            universe=[req.ticker],
            start_date=req.start_date,
            end_date=req.end_date,
            starting_cash=req.starting_cash,
            costs=_COST_PRESETS[req.costs],
            slippage_bps=req.slippage_bps,
            liquidate_at_end=req.liquidate_at_end,
            forbid_limit_up_down=req.forbid_limit_up_down,
            params={
                "ticker": req.ticker,
                "cost_preset": req.costs,
                "slippage_bps": req.slippage_bps,
                "liquidate_at_end": req.liquidate_at_end,
                "forbid_limit_up_down": req.forbid_limit_up_down,
            },
        )
        result = engine.run()
        save_run(result)
        return _result_to_detail(result)

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Backtest run failed: %s", exc)
        raise HTTPException(500, f"backtest failed: {exc}") from exc


@router.post("/from-analysis", response_model=BacktestRunDetail)
async def run_from_analysis(req: BacktestFromAnalysisRequest) -> BacktestRunDetail:
    """Backtest the rating from a finished analysis report.

    Reads the report by ``task_id``, normalises the ticker into Tushare's
    ``<code>.SH|.SZ`` form (the storage / data feed need this shape),
    derives ``end_date = trade_date + hold_days`` and dispatches a
    one-shot :class:`DecisionFollowing` strategy.
    """
    report = storage.docs().get("analysis_reports", req.task_id)
    if report is None:
        raise HTTPException(404, f"analysis report {req.task_id} not found")

    decision = report.get("decision") or {}
    rating = decision.get("rating") if isinstance(decision, dict) else None
    if not rating:
        raise HTTPException(
            400,
            f"analysis {req.task_id} has no rating yet (status={report.get('status')})",
        )

    ticker_raw = report.get("ticker")
    trade_date = report.get("trade_date")
    if not ticker_raw or not trade_date:
        raise HTTPException(400, "analysis report missing ticker / trade_date")

    ts_code = _coerce_a_share_ticker(ticker_raw)
    if ts_code is None:
        raise HTTPException(
            400,
            f"ticker {ticker_raw!r} isn't an A-share code; only A-share backtest is wired up",
        )

    end_date = _add_calendar_days(trade_date, req.hold_days)

    def _run() -> BacktestRunDetail:
        strategy = DecisionFollowing(ts_code=ts_code, rating=rating)
        engine = BacktestEngine(
            strategy=strategy,
            universe=[ts_code],
            start_date=trade_date,
            end_date=end_date,
            starting_cash=req.starting_cash,
            costs=_COST_PRESETS[req.costs],
            params={
                "from_analysis_task_id": req.task_id,
                "ticker": ts_code,
                "rating": rating,
                "hold_days": req.hold_days,
                "cost_preset": req.costs,
            },
        )
        result = engine.run()
        save_run(result)
        return _result_to_detail(result)

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:  # noqa: BLE001
        logger.exception("from-analysis backtest failed: %s", exc)
        raise HTTPException(500, f"backtest failed: {exc}") from exc


def _coerce_a_share_ticker(raw: str) -> Optional[str]:
    """Accept '600519', '600519.SS', '600519.SH' and emit '600519.SH'.

    The agent layer accepts a few exchange-suffix variants; the data feed
    only knows Tushare's ``.SH/.SZ/.BJ`` form, so we normalise here.
    """
    from tradingagents.dataflows.china.ticker_utils import (
        detect_market,
        Market,
        normalize_for_tushare,
    )
    if detect_market(raw) != Market.A_SHARE:
        return None
    try:
        return normalize_for_tushare(raw)
    except ValueError:
        return None


def _add_calendar_days(start_date: str, days: int) -> str:
    """``2026-03-01 + 30`` → ``2026-03-31``. Engine handles trading vs calendar split."""
    dt = datetime.strptime(start_date, "%Y-%m-%d") + timedelta(days=days)
    return dt.strftime("%Y-%m-%d")


@router.post("/rolling", response_model=BacktestRunDetail)
async def run_rolling(req: BacktestRollingRequest) -> BacktestRunDetail:
    """Rolling backtest fed by ``daily_decisions``.

    Two consumption modes:
        1. ``decision_run_id`` (preferred): pull exactly the rows from one
           frozen AI batch. Reproducible — running this end-to-end with
           the same decision_run_id is guaranteed to produce identical
           trades, modulo backtest-side knobs (cash, costs, fill_policy).
        2. Legacy ``ticker + start_date`` window: pull every row in the
           window. Used for hand-rolled timelines or merging across runs.
    """
    if req.decision_run_id:
        # Frozen-set consumption — the canonical path for AI-driven backtests.
        run_row = storage.docs().get("decision_runs", req.decision_run_id)
        if run_row is None:
            raise HTTPException(404, f"decision_run {req.decision_run_id} not found")
        ticker = run_row["ticker"]
        start_date = run_row["start_date"]
        rows = storage.docs().find(
            "daily_decisions",
            {"decision_run_id": req.decision_run_id},
            sort=[("trade_date", 1)],
        )
    else:
        if not (req.ticker and req.start_date):
            raise HTTPException(400, "either decision_run_id, or ticker+start_date, is required")
        ticker = req.ticker
        start_date = req.start_date
        filter_: dict = {"ticker": ticker, "trade_date": {"$gte": start_date}}
        if req.end_date:
            filter_["trade_date"]["$lte"] = req.end_date
        rows = storage.docs().find(
            "daily_decisions", filter_, sort=[("trade_date", 1)],
        )

    ts_code = _coerce_a_share_ticker(ticker)
    if ts_code is None:
        raise HTTPException(
            400,
            f"ticker {ticker!r} isn't an A-share code; rolling backtest only supports A-share / ETF",
        )

    if not rows:
        raise HTTPException(
            404,
            f"no decisions for {ticker} in [{start_date}, {req.end_date or 'latest'}]; "
            "ingest some via POST /api/research/decisions or run a batch first",
        )

    # Skip placeholder rows where extraction failed — those have rating="<no_rating>"
    # and an ``extraction_failed=True`` flag; they're kept so we can re-extract
    # offline from raw_decision without re-spending LLM calls.
    valid_rows = [r for r in rows if r.get("rating") and not r.get("extraction_failed")]
    decisions = {r["trade_date"]: r["rating"] for r in valid_rows}
    confidences = {
        r["trade_date"]: float(r["confidence"])
        for r in valid_rows
        if r.get("confidence") is not None
    }
    end_date = req.end_date or max(decisions.keys())
    # demo_only spreads from any consumed decision row → the resulting backtest.
    # That way a UI run filter "hide demo_only" reliably excludes
    # contaminated alpha numbers.
    demo_only = any(r.get("demo_only") for r in rows)

    def _run() -> BacktestRunDetail:
        strategy = RollingDecision(
            ts_code=ts_code,
            decisions=decisions,
            confidences=confidences,
            confidence_smoothing=req.confidence_smoothing,
            smoothing_neutral=req.smoothing_neutral,
            rebalance_threshold=req.rebalance_threshold,
        )
        engine = BacktestEngine(
            strategy=strategy,
            universe=[ts_code],
            start_date=start_date,
            end_date=end_date,
            starting_cash=req.starting_cash,
            costs=_COST_PRESETS[req.costs],
            slippage_bps=req.slippage_bps,
            liquidate_at_end=req.liquidate_at_end,
            forbid_limit_up_down=req.forbid_limit_up_down,
            params={
                "ticker": ts_code,
                "decision_count": len(decisions),
                "cost_preset": req.costs,
                "rebalance_threshold": req.rebalance_threshold,
                "demo_only": demo_only,
                "decision_run_id": req.decision_run_id,
                "slippage_bps": req.slippage_bps,
                "liquidate_at_end": req.liquidate_at_end,
                "forbid_limit_up_down": req.forbid_limit_up_down,
            },
        )
        result = engine.run()
        save_run(result)
        detail = _result_to_detail(result)
        detail.summary.demo_only = demo_only
        return detail

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:  # noqa: BLE001
        logger.exception("rolling backtest failed: %s", exc)
        raise HTTPException(500, f"backtest failed: {exc}") from exc


@router.post("/with-benchmarks", response_model=BacktestWithBenchmarksResponse)
async def run_with_benchmarks(req: BacktestRollingRequest) -> BacktestWithBenchmarksResponse:
    """Run the rolling AI strategy alongside three baselines.

    The 4 runs share start/end/cash/costs/fill_policy so the equity curves
    overlay cleanly. Returned all at once because the typical use is "show
    me the comparison view", not "explore each in isolation".

    Inputs mirror ``POST /rolling`` (decision_run_id preferred).
    """
    # Reuse the rolling endpoint to produce the AI run; this guarantees the
    # consumption logic (frozen run vs window) and demo_only propagation stay
    # in one place.
    ai = await run_rolling(req)

    # Find the actual window the AI used (rolling may auto-derive end_date).
    ai_summary = ai.summary
    start = ai_summary.start_date
    end = ai_summary.end_date
    ticker = ai_summary.ticker

    cost_preset = ai_summary.params.get("cost_preset", "etf")
    slippage = float(ai_summary.params.get("slippage_bps") or 0.0)
    liquidate = bool(ai_summary.params.get("liquidate_at_end", False))
    forbid_lud = bool(ai_summary.params.get("forbid_limit_up_down", True))

    def _build_benchmarks() -> tuple[BacktestRunDetail, BacktestRunDetail, BacktestRunDetail]:
        # 1. buy_and_hold
        bah_engine = BacktestEngine(
            strategy=BuyAndHold(ts_code=ticker),
            universe=[ticker], start_date=start, end_date=end,
            starting_cash=req.starting_cash,
            costs=_COST_PRESETS[cost_preset],
            slippage_bps=slippage, liquidate_at_end=liquidate,
            forbid_limit_up_down=forbid_lud,
            params={"ticker": ticker, "strategy_kind": "benchmark", "label": "buy_and_hold"},
        )
        bah = bah_engine.run()
        save_run(bah)

        # 2. cash — flat line
        cash_engine = BacktestEngine(
            strategy=Cash(),
            universe=[ticker], start_date=start, end_date=end,
            starting_cash=req.starting_cash,
            costs=_COST_PRESETS[cost_preset],
            slippage_bps=slippage, liquidate_at_end=False,
            forbid_limit_up_down=False,
            params={"ticker": ticker, "strategy_kind": "benchmark", "label": "cash"},
        )
        cash_r = cash_engine.run()
        save_run(cash_r)

        # 3. random_same_turnover — pick same number of trades on random dates
        rnd_engine = BacktestEngine(
            strategy=RandomSameTurnover(
                ts_code=ticker,
                n_trades=max(1, ai_summary.trades_count or 1),
                seed=42,
            ),
            universe=[ticker], start_date=start, end_date=end,
            starting_cash=req.starting_cash,
            costs=_COST_PRESETS[cost_preset],
            slippage_bps=slippage, liquidate_at_end=liquidate,
            forbid_limit_up_down=forbid_lud,
            params={"ticker": ticker, "strategy_kind": "benchmark", "label": "random_same_turnover"},
        )
        rnd = rnd_engine.run()
        save_run(rnd)
        return _result_to_detail(bah), _result_to_detail(cash_r), _result_to_detail(rnd)

    try:
        bah, cash_r, rnd = await asyncio.to_thread(_build_benchmarks)
    except Exception as exc:  # noqa: BLE001
        logger.exception("benchmarks failed: %s", exc)
        raise HTTPException(500, f"benchmarks failed: {exc}") from exc

    return BacktestWithBenchmarksResponse(
        ai=ai, buy_and_hold=bah, cash=cash_r, random_same_turnover=rnd,
    )


@router.get("/runs", response_model=List[BacktestRunSummary])
async def list_backtest_runs(
    ticker: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> List[BacktestRunSummary]:
    rows = list_runs(ticker=ticker, limit=limit)
    return [_row_to_summary(r) for r in rows]


@router.get("/runs/{run_id}", response_model=BacktestRunDetail)
async def get_backtest_run(run_id: str) -> BacktestRunDetail:
    loaded = load_run(run_id)
    if loaded is None:
        raise HTTPException(404, f"run {run_id} not found")
    return _loaded_to_detail(loaded)


# ---------------------------------------------------------------------------
# converters
# ---------------------------------------------------------------------------


def _result_to_detail(result) -> BacktestRunDetail:
    summary = BacktestRunSummary(
        run_id=result.run_id,
        ticker=result.ticker,
        strategy=result.strategy,
        start_date=result.start_date,
        end_date=result.end_date,
        starting_cash=result.starting_cash,
        status=result.status,
        created_at=result.created_at,
        metrics=BacktestMetrics(**result.metrics),
        trades_count=len(result.trades),
        equity_points=len(result.equity_curve),
        error=result.error,
        params=result.params,
        demo_only=bool(result.params.get("demo_only", False)),
    )
    trades = [BacktestTrade(**t) for t in result.trades]
    equity = [BacktestEquityPoint(**e) for e in result.equity_curve]
    return BacktestRunDetail(summary=summary, trades=trades, equity_curve=equity)


def _row_to_summary(row: dict) -> BacktestRunSummary:
    metrics = row.get("metrics") or {}
    params = row.get("params", {}) or {}
    return BacktestRunSummary(
        run_id=row.get("run_id") or row.get("_id", ""),
        ticker=row.get("ticker", ""),
        strategy=row.get("strategy", ""),
        start_date=row.get("start_date", ""),
        end_date=row.get("end_date", ""),
        starting_cash=float(row.get("starting_cash") or 0.0),
        status=row.get("status", ""),
        created_at=row.get("created_at"),
        metrics=BacktestMetrics(**{k: metrics.get(k, 0) for k in BacktestMetrics.model_fields}),
        trades_count=int(row.get("trades_count") or 0),
        equity_points=int(row.get("equity_points") or 0),
        error=row.get("error"),
        params=params,
        demo_only=bool(params.get("demo_only", False)),
    )


def _loaded_to_detail(loaded: dict) -> BacktestRunDetail:
    summary = _row_to_summary(loaded["summary"])
    trades = [BacktestTrade(**_pick_trade_fields(t)) for t in loaded.get("trades", [])]
    equity = [
        BacktestEquityPoint(
            date=e.get("date", ""),
            equity=float(e.get("equity") or 0.0),
            cash=float(e.get("cash") or 0.0),
        )
        for e in loaded.get("equity_curve", [])
    ]
    return BacktestRunDetail(summary=summary, trades=trades, equity_curve=equity)


def _pick_trade_fields(t: dict) -> dict:
    """Pull just the fields BacktestTrade declares, in case extra junk is stored."""
    return {k: t.get(k) for k in BacktestTrade.model_fields}
