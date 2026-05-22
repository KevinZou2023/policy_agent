"""Minimal A-share backtest engine.

The skeleton is intentionally small:

    1. :class:`~strategy_base.Strategy` callbacks (``on_bar``, ``on_start``,
       ``on_end``) emit :class:`~strategy_base.Order` requests.
    2. :class:`~portfolio.Portfolio` executes orders against the current bar
       under a configurable :class:`~portfolio.TradingCosts` policy.
    3. :class:`~engine.BacktestEngine` walks a trading calendar, asks
       :class:`~data_feed.DataFeed` for bars, drives the strategy, and
       records trades + daily equity.
    4. :func:`~persistence.save_run` writes the run summary, individual
       trades, and the equity curve to three ``storage.docs()`` collections.

See ``tests/smoke_backtest.py`` for a runnable example.
"""

from .engine import BacktestEngine, BacktestResult
from .portfolio import (
    CROSS_BORDER_ETF_COSTS,
    ETF_COSTS,
    STOCK_COSTS,
    Portfolio,
    TradingCosts,
)
from .strategy_base import Order, OrderSide, Signal, Strategy

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "CROSS_BORDER_ETF_COSTS",
    "ETF_COSTS",
    "STOCK_COSTS",
    "Order",
    "OrderSide",
    "Portfolio",
    "Signal",
    "Strategy",
    "TradingCosts",
]
