"""Run a TradingAgents analysis in a worker thread and stream progress.

The runner owns the thread lifecycle and the bridge between LangGraph's
synchronous ``stream`` API and the async SSE subscribers held by
``TaskStore``. Each analysis runs in its own thread so the FastAPI event
loop stays responsive.
"""

from __future__ import annotations

import logging
import re
import threading
import traceback
from typing import Any, Dict

from backend.models.schemas import (
    AnalysisReport,
    AnalysisStatus,
    FinalDecision,
    Market,
)
from backend.services.task_store import TaskStore

logger = logging.getLogger(__name__)


# LangGraph emits node names like "Market Analyst", "Bull Researcher",
# "Trader", "Portfolio Manager". Map them to short Chinese labels for the UI.
_NODE_LABELS = {
    "Market Analyst": "📊 市场分析师",
    "Sentiment Analyst": "💬 情绪分析师",
    "Social Analyst": "💬 情绪分析师",  # legacy alias
    "News Analyst": "📰 新闻分析师",
    "Fundamentals Analyst": "💼 基本面分析师",
    "Bull Researcher": "🐂 看涨研究员",
    "Bear Researcher": "🐻 看跌研究员",
    "Research Manager": "👔 研究经理",
    "Trader": "💵 交易员",
    "Aggressive Analyst": "🔥 激进风险评估",
    "Conservative Analyst": "🛡️ 保守风险评估",
    "Neutral Analyst": "⚖️ 中性风险评估",
    "Portfolio Manager": "🎯 组合经理（最终决策）",
}


def _detect_market(ticker: str) -> Market:
    from tradingagents.dataflows.china.ticker_utils import (
        Market as CoreMarket,
        detect_market,
    )
    mapping = {
        CoreMarket.A_SHARE: Market.A_SHARE,
        CoreMarket.HONG_KONG: Market.HONG_KONG,
        CoreMarket.US: Market.US,
        CoreMarket.OTHER: Market.OTHER,
    }
    return mapping[detect_market(ticker)]


def _extract_rating(text: str) -> str | None:
    """Pull the rating out of a Portfolio Manager decision, robust to
    format drift (bold/no-bold/Chinese/Recommendation:).
    See ``rating_extractor.extract_rating`` for the full strategy chain.
    """
    from .rating_extractor import extract_rating
    return extract_rating(text)


def _extract_price_target(text: str) -> float | None:
    if not text:
        return None
    match = re.search(r"\*\*Price Target\*\*\s*:\s*([\d.]+)", text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _extract_time_horizon(text: str) -> str | None:
    if not text:
        return None
    match = re.search(r"\*\*Time Horizon\*\*\s*:\s*([^\n]+)", text)
    return match.group(1).strip() if match else None


class AnalysisRunner:
    def __init__(self, store: TaskStore):
        self.store = store

    def submit(self, *, task_id: str, request: Dict[str, Any]) -> None:
        """Spawn a worker thread that drives the LangGraph stream."""
        thread = threading.Thread(
            target=self._run,
            kwargs={"task_id": task_id, "request": request},
            name=f"analysis-{task_id}",
            daemon=True,
        )
        thread.start()

    def _build_graph(self, request: Dict[str, Any]):
        """Construct a TradingAgentsGraph with the request's overrides applied."""
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        config = dict(DEFAULT_CONFIG)
        for key in (
            "llm_provider", "deep_think_llm", "quick_think_llm",
            "backend_url", "output_language",
            "max_debate_rounds", "max_risk_discuss_rounds",
        ):
            value = request.get(key)
            if value is not None:
                config[key] = value

        analysts = request.get("selected_analysts") or ["market", "news", "fundamentals"]
        return TradingAgentsGraph(
            selected_analysts=analysts,
            debug=False,
            config=config,
        )

    def _run(self, *, task_id: str, request: Dict[str, Any]) -> None:
        self.store.mark_started(task_id)
        self.store.push_progress(task_id, node=None, message="🚀 启动分析流程")

        try:
            graph = self._build_graph(request)
            self.store.push_progress(task_id, node=None, message="🧠 LLM 客户端就绪")

            ticker = request["ticker"]
            trade_date = request["trade_date"]

            # Build the initial state ourselves so we can stream progress
            # while the graph runs, rather than relying on graph.propagate
            # (which only returns the final state).
            graph._resolve_pending_entries(ticker)  # safe no-op if log empty

            past_context = graph.memory_log.get_past_context(ticker)
            init_state = graph.propagator.create_initial_state(
                ticker, trade_date, past_context=past_context
            )
            # Override the default ``values`` stream mode so we get one
            # ``{node_name: state_delta}`` chunk per node transition — that's
            # what we need to surface live progress to the UI.
            args = graph.propagator.get_graph_args()
            args["stream_mode"] = "updates"

            final_state: Dict[str, Any] = dict(init_state)
            for chunk in graph.graph.stream(init_state, **args):
                for node_name, delta in chunk.items():
                    if node_name.startswith("__"):
                        continue
                    label = _NODE_LABELS.get(node_name, f"🔄 {node_name}")
                    self.store.push_progress(task_id, node=node_name, message=label)
                    if isinstance(delta, dict):
                        final_state.update(delta)

            decision_text = final_state.get("final_trade_decision", "")
            decision = FinalDecision(
                raw_text=decision_text,
                rating=_extract_rating(decision_text),
                price_target=_extract_price_target(decision_text),
                time_horizon=_extract_time_horizon(decision_text),
            )

            # Persist for the deferred-reflection loop on next run.
            try:
                graph.memory_log.store_decision(
                    ticker=ticker,
                    trade_date=trade_date,
                    final_trade_decision=decision_text,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("memory_log.store_decision failed: %s", exc)

            report = AnalysisReport(
                task_id=task_id,
                ticker=ticker,
                trade_date=trade_date,
                market=_detect_market(ticker),
                status=AnalysisStatus.SUCCEEDED,
                market_report=final_state.get("market_report"),
                sentiment_report=final_state.get("sentiment_report"),
                news_report=final_state.get("news_report"),
                fundamentals_report=final_state.get("fundamentals_report"),
                investment_plan=final_state.get("investment_plan"),
                trader_investment_plan=final_state.get("trader_investment_plan"),
                final_trade_decision=decision_text,
                decision=decision,
            )
            self.store.push_progress(task_id, node=None, message="✅ 分析完成")
            self.store.mark_finished(task_id, report=report)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            logger.exception("Analysis %s failed", task_id)
            traceback_str = traceback.format_exc()
            report = AnalysisReport(
                task_id=task_id,
                ticker=request.get("ticker", ""),
                trade_date=request.get("trade_date", ""),
                market=_detect_market(request.get("ticker", "")),
                status=AnalysisStatus.FAILED,
                error=traceback_str,
            )
            self.store.push_progress(task_id, node=None, message=f"❌ 失败: {err}")
            self.store.mark_finished(task_id, report=report, error=err)
