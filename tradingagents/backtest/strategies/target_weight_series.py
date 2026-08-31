"""Backtest strategy that follows a date-indexed target-weight series."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..strategy_base import Signal, Strategy


@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict[str, float] = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        if not self.ts_code:
            raise ValueError("TargetWeightSeries requires ts_code")
        self._sorted_dates = sorted(str(k)[:10] for k in self.weights)
        self.name = f"target_weight_series[{self.ts_code},{len(self._sorted_dates)} weights]"

    def _effective_target(self, date: str) -> float | None:
        for day in reversed(self._sorted_dates):
            if day <= date:
                return float(self.weights[day])
        return None

    def on_bar(self, date, bars, portfolio):
        if self.ts_code not in bars:
            return []
        target = self._effective_target(str(date)[:10])
        if target is None:
            return []
        target = max(0.0, min(1.0, target))
        equity = portfolio.equity()
        current = portfolio.position(self.ts_code).market_value() / equity if equity > 0 else 0.0
        if abs(current - target) < self.rebalance_threshold:
            return []
        return [
            Signal(
                ts_code=self.ts_code,
                side="buy",
                target_weight=target,
                reason=f"{date} target_weight={target:.4f}",
            )
        ]


@dataclass
class MultiTargetWeightSeries(Strategy):
    """Follow portfolio-level target weights for several instruments.

    ``weights`` is keyed by ticker and then decision date.  Every target is a
    fraction of the one shared portfolio, not a per-instrument sub-account.
    Reductions are emitted before increases so next-open rebalances can reuse
    cash released by sells on the same fill date.
    """

    weights: dict[str, dict[str, float]] = field(default_factory=dict)
    rebalance_threshold: float = 0.006

    def __post_init__(self):
        if not self.weights:
            raise ValueError("MultiTargetWeightSeries requires at least one ticker")
        self._sorted_dates = {
            ticker: sorted(str(day)[:10] for day in series)
            for ticker, series in self.weights.items()
        }
        self.name = f"multi_target_weight_series[{len(self.weights)} tickers]"

    def _effective_target(self, ticker: str, date: str) -> float | None:
        for day in reversed(self._sorted_dates.get(ticker, [])):
            if day <= date:
                return float(self.weights[ticker][day])
        return None

    def on_bar(self, date, bars, portfolio):
        equity = portfolio.equity()
        if equity <= 0:
            return []
        changes: list[tuple[float, str, float]] = []
        day = str(date)[:10]
        for ticker in sorted(self.weights):
            if ticker not in bars:
                continue
            target = self._effective_target(ticker, day)
            if target is None:
                continue
            target = max(0.0, min(1.0, target))
            current = portfolio.position(ticker).market_value() / equity
            delta = target - current
            if abs(delta) >= self.rebalance_threshold:
                changes.append((delta, ticker, target))

        # Negative deltas first; stable ticker ordering makes reruns identical.
        changes.sort(key=lambda item: (item[0] >= 0.0, item[1]))
        return [
            Signal(
                ts_code=ticker,
                side="buy",
                target_weight=target,
                reason=f"{date} portfolio_target_weight={target:.6f}",
            )
            for _, ticker, target in changes
        ]
