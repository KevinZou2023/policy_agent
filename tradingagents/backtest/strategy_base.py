"""Strategy callback protocol + order/signal data classes.

Strategies subclass :class:`Strategy` and override at least :meth:`on_bar`.
Order semantics are intentionally narrow: market orders that fill at the
current bar's close (or whatever the engine's matching policy decides) and
sized in shares (positive int). Anything fancier — limit prices, percent
sizing, multi-leg — can be added when a strategy actually needs it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .portfolio import Portfolio


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Signal:
    """Output of a strategy at a single bar. Multiple signals per bar OK."""

    ts_code: str
    side: OrderSide
    # ``shares`` and ``target_weight`` are mutually exclusive ways to size
    # the trade. The engine resolves ``target_weight`` against the
    # portfolio's current equity.
    shares: int | None = None
    target_weight: float | None = None
    reason: str = ""

    def __post_init__(self):
        if self.shares is None and self.target_weight is None:
            raise ValueError("Signal needs one of shares / target_weight")
        if self.shares is not None and self.target_weight is not None:
            raise ValueError("Signal: pass shares OR target_weight, not both")


@dataclass
class Order:
    """A signal resolved into a concrete share count + planned fill price."""

    ts_code: str
    side: OrderSide
    shares: int
    planned_price: float
    reason: str = ""


@dataclass
class Strategy:
    """Base strategy. Override ``on_bar``; ``on_start`` / ``on_end`` optional.

    The engine constructs the strategy once and then calls ``on_bar`` for
    each tradable date in chronological order. ``state`` is a free-form
    dict where the strategy can stash whatever per-run scratch it needs
    (rolling means, position trackers, etc.).
    """

    name: str = "base"
    state: dict = field(default_factory=dict)

    def on_start(self, portfolio: "Portfolio") -> None:
        pass

    def on_bar(
        self,
        date: str,
        bars: dict[str, dict],
        portfolio: "Portfolio",
    ) -> list[Signal]:
        """Return zero or more signals to act on at ``date``.

        Args:
            date: Trading day in ``YYYY-MM-DD``.
            bars: ``ts_code → bar dict`` for every instrument the engine
                has data for on ``date``. Keys at minimum: ``open``,
                ``high``, ``low``, ``close``, ``pre_close``.
            portfolio: Live portfolio so strategies can size against equity
                or query current positions.
        """
        return []

    def on_end(self, portfolio: "Portfolio") -> None:
        pass
