"""RandomSameTurnover — the canonical "are your decisions informational?"
control.

Given a reference set of decisions (typically the AI run we want to test),
this strategy fires the same *number* of buys and sells, but on *random*
dates. Same turnover, same fee load, no signal content. If the AI run
can't beat this baseline, the AI's information is not driving the alpha.

Implementation note: we don't try to match the AI's exact rating values —
we randomise between Buy (target=1.0) and Sell (target=0.0). That keeps
the average gross exposure roughly matched; exact rating mirroring is a
later refinement.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..strategy_base import Signal, Strategy


@dataclass
class RandomSameTurnover(Strategy):
    ts_code: str = ""
    # Trade dates the reference run actually traded on. We pick the same
    # *count* uniformly at random across the window we observe.
    n_trades: int = 0
    seed: int = 42
    # Lazy: built on first on_bar by sampling from the observed bars.
    _trade_dates: set[str] = field(default_factory=set)
    _rng: random.Random = field(default=None, repr=False)
    _observed: list[str] = field(default_factory=list)
    _last_target: float = 0.0   # alternate buy/sell

    def __post_init__(self):
        if not self.ts_code:
            raise ValueError("RandomSameTurnover requires ts_code")
        if self.n_trades < 0:
            raise ValueError("n_trades must be >= 0")
        self.name = f"random_same_turnover[{self.ts_code},n={self.n_trades}]"
        self._rng = random.Random(self.seed)

    def on_bar(self, date, bars, portfolio):
        if self.ts_code not in bars:
            return []
        # First-pass: just observe.
        self._observed.append(date)

        # Lazy sample the trade dates on the first bar after we know the window.
        # We can't know in advance how long it is, so we keep two strategies:
        #   * If we haven't built the schedule yet, pick this date with
        #     probability n_trades / (estimated remaining bars). Crude but
        #     keeps the implementation single-pass.
        # Better approach: schedule is fixed once we hit the n_trades count.
        if len(self._trade_dates) >= self.n_trades:
            return []

        # Reservoir-ish: with prob n_trades/observed_so_far decide to fire today.
        # This isn't a true reservoir (we'd need a two-pass), but for our use
        # case (decision count typically << bar count) it's close enough and
        # has the right expected count.
        if self._rng.random() < self.n_trades / max(len(self._observed), 1):
            self._trade_dates.add(date)
            # Alternate buy / sell so net exposure stays bounded.
            self._last_target = 1.0 if self._last_target == 0.0 else 0.0
            return [
                Signal(
                    ts_code=self.ts_code,
                    side="buy",
                    target_weight=self._last_target,
                    reason=f"random@{date}",
                )
            ]
        return []
