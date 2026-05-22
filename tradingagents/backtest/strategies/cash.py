"""Cash — sit in cash for the entire window.

Used as the zero-risk benchmark. With no risk-free rate model the curve
is a flat line at ``starting_cash``; we keep this strategy explicit (not
just "don't run a strategy") so it shows up in the comparison view as a
proper :class:`BacktestRunDetail` with the same shape as the AI run.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..strategy_base import Strategy


@dataclass
class Cash(Strategy):
    def __post_init__(self):
        self.name = "cash"

    def on_bar(self, date, bars, portfolio):
        return []
