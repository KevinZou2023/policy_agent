"""RollingDecision — execute a time series of analyst ratings.

The strategy receives a ``{trade_date → rating}`` map and, on each bar,
rebalances the position to the weight implied by the most recent rating
that's been "published" by then. Weekends, holidays, and gap days simply
inherit the prior rating, so the underlying decision frequency can be
daily, weekly, or whatever the upstream analyst process produces.

This is the bridge from "AI made a decision every day for two months" to
"what would the equity curve look like if we'd actually traded on those
decisions?". It's the long-form equivalent of ``DecisionFollowing``,
which only acts on a single point-in-time call.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..strategy_base import Signal, Strategy

# Same defaults as DecisionFollowing — kept duplicated rather than imported
# to avoid coupling: tuning the rolling map shouldn't accidentally change
# the single-shot strategy.
DEFAULT_WEIGHT_MAP: dict[str, float | None] = {
    "Buy": 1.0,
    "Overweight": 0.6,
    "Hold": None,         # "no change" — keep whatever weight we currently target
    "Underweight": 0.3,
    "Sell": 0.0,
}


@dataclass
class RollingDecision(Strategy):
    ts_code: str = ""
    # Map of ``YYYY-MM-DD → rating``. The engine looks up the rating in
    # effect on each bar via ``_effective_rating``.
    decisions: dict[str, str] = field(default_factory=dict)
    # Optional per-date confidence in [0, 1]. When ``confidence_smoothing``
    # is enabled, target_weight is interpolated between the rating's
    # nominal weight and the neutral ``smoothing_neutral`` based on this:
    #     final = rating_weight * confidence + neutral * (1 - confidence)
    # Idea: an "Overweight 0.4 confident" position should hold less than a
    # "Buy 0.9 confident" one, even though the rating ladder is the same.
    confidences: dict[str, float] = field(default_factory=dict)
    confidence_smoothing: bool = False
    smoothing_neutral: float = 0.5  # 50% cash is the no-info baseline
    weight_map: dict[str, float | None] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHT_MAP),
    )
    # Rebalance tolerance: skip the trade if the current weight is already
    # within ``rebalance_threshold`` of the target.
    rebalance_threshold: float = 0.02

    def __post_init__(self):
        if not self.ts_code:
            raise ValueError("RollingDecision requires ts_code")
        if not self.decisions:
            raise ValueError("RollingDecision requires at least one decision")
        self._sorted_dates = sorted(self.decisions.keys())
        for date, rating in self.decisions.items():
            if rating not in self.weight_map:
                raise ValueError(
                    f"unknown rating {rating!r} on {date}; "
                    f"expected one of {list(self.weight_map)}"
                )
        smoothing_tag = "+smooth" if self.confidence_smoothing else ""
        self.name = f"rolling_decision[{self.ts_code},{len(self.decisions)} decisions{smoothing_tag}]"
        self.state.setdefault("current_target", None)

    def _effective_rating_and_confidence(self, date: str) -> tuple[str | None, float | None]:
        """Latest rating + its confidence on or before ``date``."""
        for d in reversed(self._sorted_dates):
            if d <= date:
                return self.decisions[d], self.confidences.get(d)
        return None, None

    def on_bar(self, date, bars, portfolio):
        if self.ts_code not in bars:
            return []
        rating, confidence = self._effective_rating_and_confidence(date)
        if rating is None:
            return []

        target = self.weight_map[rating]
        if target is None:
            # Hold = preserve whatever the last non-Hold target was.
            target = self.state.get("current_target")
            if target is None:
                return []

        # Confidence-smoothed target: pull toward neutral when uncertain.
        if self.confidence_smoothing and confidence is not None:
            target = target * confidence + self.smoothing_neutral * (1.0 - confidence)

        self.state["current_target"] = target

        # Skip when we're already within tolerance of the target.
        current_value = portfolio.position(self.ts_code).market_value()
        equity = portfolio.equity()
        current_weight = (current_value / equity) if equity > 0 else 0.0
        if abs(current_weight - target) < self.rebalance_threshold:
            return []

        return [
            Signal(
                ts_code=self.ts_code,
                side="buy",  # ignored when target_weight set
                target_weight=target,
                reason=f"{date} rating={rating}",
            )
        ]
