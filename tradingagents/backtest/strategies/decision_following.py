"""DecisionFollowing — execute the rating from one analysis report.

This is the bridge between :mod:`tradingagents.agents` (which produces a
``Buy / Overweight / Hold / Underweight / Sell`` rating per analysis) and
the backtest engine. The strategy fires once, on the first bar it sees,
sizing the position from the rating-to-weight table:

    Buy         → 100% target weight
    Overweight  →  60%
    Hold        → no change (skip the trade)
    Underweight →  30%
    Sell        →   0%  (fully exit)

That makes "did the analysis actually call the move right?" a one-click
question: feed the analyst's date as ``start_date``, hold ``N`` calendar
days, and the engine's metrics show what would have happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..strategy_base import Signal, Strategy


DEFAULT_WEIGHT_MAP: dict[str, float | None] = {
    "Buy": 1.0,
    "Overweight": 0.6,
    "Hold": None,         # explicit "do nothing"
    "Underweight": 0.3,
    "Sell": 0.0,
}


@dataclass
class DecisionFollowing(Strategy):
    ts_code: str = ""
    rating: str = "Hold"
    weight_map: dict[str, float | None] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHT_MAP),
    )

    def __post_init__(self):
        if not self.ts_code:
            raise ValueError("DecisionFollowing requires ts_code")
        if self.rating not in self.weight_map:
            raise ValueError(
                f"unknown rating {self.rating!r}; expected one of {list(self.weight_map)}"
            )
        self.name = f"decision_following[{self.ts_code},{self.rating}]"

    def on_bar(self, date, bars, portfolio):
        if self.state.get("acted"):
            return []
        if self.ts_code not in bars:
            return []
        target = self.weight_map[self.rating]
        self.state["acted"] = True
        if target is None:
            return []  # Hold: no trade
        return [
            Signal(
                ts_code=self.ts_code,
                side="buy",  # ignored when target_weight is set
                target_weight=target,
                reason=f"rating={self.rating}",
            )
        ]
