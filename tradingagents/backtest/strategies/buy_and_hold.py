"""Trivial buy-and-hold reference strategy.

On the first bar it sees, it spends 100% of cash on the configured ticker
and never trades again. Useful for sanity-checking the engine: the equity
curve should track the underlying.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..strategy_base import Signal, Strategy


@dataclass
class BuyAndHold(Strategy):
    ts_code: str = ""
    target_weight: float = 1.0

    def __post_init__(self):
        if not self.ts_code:
            raise ValueError("BuyAndHold requires ts_code")
        self.name = f"buy_and_hold[{self.ts_code}]"

    def on_bar(self, date, bars, portfolio):
        if self.state.get("bought"):
            return []
        if self.ts_code not in bars:
            return []
        self.state["bought"] = True
        return [
            Signal(
                ts_code=self.ts_code,
                side="buy",       # ignored when target_weight is set
                target_weight=self.target_weight,
                reason="initial allocation",
            )
        ]
