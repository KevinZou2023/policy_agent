"""Portfolio + trading-cost policy.

Three preset cost policies cover the common A-share cases:

* :data:`STOCK_COSTS` — common stocks: T+1, 0.05% stamp duty on sell,
  万0.5 commission with no minimum, matching the project-wide research default.
* :data:`ETF_COSTS` — equity ETFs (沪深300, 中证500, 行业 ETF, etc.):
  T+1 since the 2023 SSE/SZSE rule change, no stamp duty, low commission
  (default 万0.5). This is the right default for the vast majority of
  A-share ETFs.
* :data:`CROSS_BORDER_ETF_COSTS` — cross-border / commodity / money-market
  / bond ETFs: T+0 (kept for the categories that still settle same-day),
  same fee schedule as ``ETF_COSTS``.

Pass an instrument's actual policy as the ``costs=`` argument when its
behavior differs from the default — none of these are baked into routing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from .strategy_base import Order, OrderSide


@dataclass(frozen=True)
class TradingCosts:
    """Cost + settlement policy for one matching session.

    Rates are decimal (``0.0003`` = 万三 = 3 bp). ``slippage_bps`` is in
    basis points (1 bp = 0.0001) — buys pay slippage above the planned
    price, sells receive slippage below. Most A-share retail brokers
    run 5-10 bps of effective slippage on liquid names.

    ``lock_days`` is the business-day delay before a freshly bought lot
    can be sold: A-share equities and equity ETFs are T+1 (``=1``),
    cross-border / commodity / money / bond ETFs are T+0 (``=0``).
    """

    commission_rate: float = 0.00005  # 万0.5
    min_commission: float = 0.0       # 研究回测默认不设最低佣金
    stamp_duty_rate: float = 0.0005   # 万五, 卖出(2023-08-28 起)
    slippage_bps: float = 0.0         # 1 bp = 0.01%
    lock_days: int = 1                # T+1 by default
    lot_size: int = 100               # A 股一手 100 股

    @property
    def slippage_rate(self) -> float:
        """Backward-compat alias: decimal slippage as a fraction."""
        return self.slippage_bps * 0.0001


# Stocks: default A-share equity behavior. Commission is aligned with ETF_COSTS
# for research comparisons; stamp duty remains stock-only.
STOCK_COSTS = TradingCosts()

# Equity ETFs (沪深300, 行业 ETF, etc.) — T+1 since the 2023 SSE/SZSE
# unification. No stamp duty, low commission, no broker minimum at most
# discount brokers.
ETF_COSTS = TradingCosts(
    commission_rate=0.00005,   # 万0.5
    min_commission=0.0,
    stamp_duty_rate=0.0,
    slippage_bps=0.0,
    lock_days=1,
    lot_size=100,
)

# Cross-border / commodity / money-market / bond ETFs — still T+0.
# Common examples: 513100 (NASDAQ), 159920 (HSI), 518880 (gold),
# 511880 (银华日利, money market), 511220 (城投债).
CROSS_BORDER_ETF_COSTS = TradingCosts(
    commission_rate=0.00005,
    min_commission=0.0,
    stamp_duty_rate=0.0,
    slippage_bps=0.0,
    lock_days=0,
    lot_size=100,
)


def with_slippage(base: TradingCosts, slippage_bps: float) -> TradingCosts:
    """Return a copy of ``base`` with a different slippage."""
    return TradingCosts(
        commission_rate=base.commission_rate,
        min_commission=base.min_commission,
        stamp_duty_rate=base.stamp_duty_rate,
        slippage_bps=float(slippage_bps),
        lock_days=base.lock_days,
        lot_size=base.lot_size,
    )


@dataclass
class Position:
    """Per-instrument holding, with a free-vs-locked split for T+1."""

    ts_code: str
    shares: int = 0
    # ``locked``: {date_bought → shares} — only sellable on/after
    # ``date_bought + lock_days`` business days. For T+0 (ETF) we put
    # everything straight into ``shares`` and leave this empty.
    locked: dict[str, int] = field(default_factory=dict)
    cost_basis: float = 0.0   # average cost per share, for PnL reporting
    last_price: float = 0.0   # most recently observed price (mark-to-market)

    def market_value(self) -> float:
        return self.shares * self.last_price


@dataclass
class FillRecord:
    """Single executed trade, returned to the engine for journaling."""

    date: str
    ts_code: str
    side: OrderSide
    shares: int
    price: float
    commission: float
    stamp_duty: float
    realized_pnl: float = 0.0
    reason: str = ""

    @property
    def gross(self) -> float:
        return self.shares * self.price

    @property
    def total_cost(self) -> float:
        return self.commission + self.stamp_duty


class Portfolio:
    """Holds cash + positions, executes orders, journals fills.

    Not thread-safe — owned by the :class:`BacktestEngine` and stepped
    forward sequentially.
    """

    def __init__(self, starting_cash: float = 1_000_000.0, costs: TradingCosts = STOCK_COSTS):
        self.starting_cash = float(starting_cash)
        self.cash = float(starting_cash)
        self.costs = costs
        self.positions: dict[str, Position] = {}
        self.fills: list[FillRecord] = []

    # --- view helpers ---------------------------------------------------

    def equity(self) -> float:
        return self.cash + sum(p.market_value() for p in self.positions.values())

    def position(self, ts_code: str) -> Position:
        return self.positions.setdefault(ts_code, Position(ts_code=ts_code))

    def mark_to_market(self, bars: dict[str, dict]) -> None:
        """Update each open position's last_price from the day's bars."""
        for ts_code, pos in self.positions.items():
            bar = bars.get(ts_code)
            if bar and bar.get("close") is not None:
                pos.last_price = float(bar["close"])

    # --- T+1 settlement -------------------------------------------------

    def unlock_settled(self, today: str) -> None:
        """Move shares whose lock period has elapsed from ``locked`` to free."""
        if self.costs.lock_days <= 0:
            return
        for pos in self.positions.values():
            if not pos.locked:
                continue
            released = []
            for bought_date, qty in pos.locked.items():
                if _business_days_between(bought_date, today) >= self.costs.lock_days:
                    released.append(bought_date)
            for d in released:
                pos.locked.pop(d)

    def free_shares(self, ts_code: str) -> int:
        """Sellable shares = total − still-locked."""
        pos = self.positions.get(ts_code)
        if not pos:
            return 0
        return max(0, pos.shares - sum(pos.locked.values()))

    # --- execution ------------------------------------------------------

    def execute(self, order: Order, date: str) -> FillRecord | None:
        """Fill an order at ``order.planned_price`` (plus slippage).

        Returns the :class:`FillRecord` on success, ``None`` if the order
        couldn't be filled (insufficient cash / shares). The engine appends
        the fill to its trade log via the returned record.
        """
        price = self._apply_slippage(order.planned_price, order.side)
        if order.shares <= 0:
            return None
        if order.side is OrderSide.BUY:
            return self._buy(order, date, price)
        return self._sell(order, date, price)

    def _buy(self, order: Order, date: str, price: float) -> FillRecord | None:
        gross = order.shares * price
        commission = max(gross * self.costs.commission_rate, self.costs.min_commission)
        # ETF/Stock: no stamp duty on buy.
        total = gross + commission
        if total > self.cash + 1e-6:
            return None  # not enough cash; engine logs and moves on
        self.cash -= total

        pos = self.position(order.ts_code)
        new_total_shares = pos.shares + order.shares
        # Update average cost basis (simple weighted avg, ignoring fees in basis).
        if new_total_shares > 0:
            pos.cost_basis = (pos.cost_basis * pos.shares + price * order.shares) / new_total_shares
        pos.shares = new_total_shares
        pos.last_price = price
        if self.costs.lock_days > 0:
            pos.locked[date] = pos.locked.get(date, 0) + order.shares

        fill = FillRecord(
            date=date,
            ts_code=order.ts_code,
            side=order.side,
            shares=order.shares,
            price=price,
            commission=commission,
            stamp_duty=0.0,
            realized_pnl=0.0,
            reason=order.reason,
        )
        self.fills.append(fill)
        return fill

    def _sell(self, order: Order, date: str, price: float) -> FillRecord | None:
        pos = self.position(order.ts_code)
        available = self.free_shares(order.ts_code)
        sell_qty = min(order.shares, available)
        if sell_qty <= 0:
            return None

        gross = sell_qty * price
        commission = max(gross * self.costs.commission_rate, self.costs.min_commission)
        stamp_duty = gross * self.costs.stamp_duty_rate
        net = gross - commission - stamp_duty
        self.cash += net

        realized = (price - pos.cost_basis) * sell_qty - commission - stamp_duty
        pos.shares -= sell_qty
        pos.last_price = price
        if pos.shares == 0:
            pos.cost_basis = 0.0

        fill = FillRecord(
            date=date,
            ts_code=order.ts_code,
            side=order.side,
            shares=sell_qty,
            price=price,
            commission=commission,
            stamp_duty=stamp_duty,
            realized_pnl=realized,
            reason=order.reason,
        )
        self.fills.append(fill)
        return fill

    def _apply_slippage(self, price: float, side: OrderSide) -> float:
        rate = self.costs.slippage_rate  # bps → decimal
        if rate == 0.0:
            return price
        adj = price * rate
        # Buys pay slightly more, sells receive slightly less.
        return price + adj if side is OrderSide.BUY else price - adj

    # --- sizing helper --------------------------------------------------

    def resolve_target_weight(
        self,
        ts_code: str,
        target_weight: float,
        planned_price: float,
    ) -> tuple[OrderSide, int]:
        """Translate a target portfolio weight into (side, shares).

        Buy side leaves room for commission + slippage so a 100% target
        doesn't get rejected for being one cent short of available cash.
        Buys are rounded down to a whole ``lot_size``. Sells are not lot-rounded:
        A-share accounts can sell existing odd-lot shares, so a target exit must
        be able to liquidate holdings created by corporate actions or imports.
        """
        if planned_price <= 0:
            return OrderSide.BUY, 0
        target_value = target_weight * self.equity()
        pos = self.position(ts_code)
        current_value = pos.market_value()
        delta_value = target_value - current_value
        side = OrderSide.BUY if delta_value > 0 else OrderSide.SELL

        budget = abs(delta_value)
        if side is OrderSide.BUY:
            # Leave headroom for fees; otherwise a 100% target rejects on the
            # commission. 1.5x is empirical: commission_rate + slippage_rate
            # plus a few bp safety. min_commission also covers tiny orders.
            fee_buffer = (self.costs.commission_rate + self.costs.slippage_rate) * 1.5
            budget = max(0.0, budget * (1.0 - fee_buffer) - self.costs.min_commission)

        raw_shares = budget / planned_price
        if side is OrderSide.SELL:
            available = self.free_shares(ts_code)
            if target_weight <= 0:
                return side, available
            shares = min(available, int(math.floor(raw_shares)))
            return side, shares

        shares = int(math.floor(raw_shares / self.costs.lot_size) * self.costs.lot_size)
        return side, shares


def _business_days_between(start_date: str, end_date: str) -> int:
    """Rough business-day diff used only for T+1 unlock checks.

    This is calendar-day-based with weekend skipping; it doesn't know about
    holidays. For T+1 that's fine — the engine drives ``today`` from the
    actual trading calendar, so a missed holiday only delays unlock by one
    bar in the worst case.
    """
    a = datetime.strptime(start_date, "%Y-%m-%d")
    b = datetime.strptime(end_date, "%Y-%m-%d")
    if b <= a:
        return 0
    days = 0
    cursor = a
    while cursor < b:
        cursor = cursor.fromordinal(cursor.toordinal() + 1)
        if cursor.weekday() < 5:
            days += 1
    return days
