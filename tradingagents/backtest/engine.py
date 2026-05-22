"""BacktestEngine — drive a strategy through a date range.

Matching policy
---------------
The default ``fill_policy='next_open'`` is the right choice for any
realistic backtest:

    Bar T close → strategy.on_bar(T) generates signals
                → signals queued, no fill yet
    Bar T+1 open → queued signals fill at T+1's open price
                 → mark-to-market for the rest of T+1

This avoids the classic look-ahead where a strategy "sees" the close and
then trades at that same close (impossible in real life — you have the
close *after* the market shuts). ``same_close`` is kept for sanity-check
runs against simple strategies whose signals don't actually depend on
the close (e.g. buy-and-hold's first bar).

Equity / cash bookkeeping
-------------------------
We snapshot ``portfolio.cash`` *and* total equity on every bar so the UI
can plot a real cash curve. The very first equity point is the starting
cash itself (recorded *before* the first fill), so total-return metrics
account for first-day costs.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from .data_feed import DataFeed
from .metrics import compute as compute_metrics
from .portfolio import ETF_COSTS, Portfolio, with_slippage
from .strategy_base import Order, OrderSide, Signal, Strategy
from .trade_calendar import trading_days

logger = logging.getLogger(__name__)

FillPolicy = Literal["next_open", "same_close"]

# A-share limit-up / limit-down threshold. Main-board is ±10%, ChiNext / STAR
# is ±20%, ETFs are looser. We use 9.9% / 19.9% as guard rails so a bar that
# closed right at the limit triggers the block — small slack avoids false
# negatives from floating-point rounding.
_MAIN_BOARD_LIMIT_PCT = 9.9
_CHINEXT_STAR_LIMIT_PCT = 19.9


@dataclass
class BacktestResult:
    """All the artefacts of one backtest run, ready for persistence."""

    run_id: str
    ticker: str
    strategy: str
    params: dict
    universe: list[str]
    start_date: str
    end_date: str
    starting_cash: float
    metrics: dict
    trades: list[dict] = field(default_factory=list)
    equity_curve: list[dict] = field(default_factory=list)
    created_at: str = ""
    status: str = "completed"
    error: str | None = None


class BacktestEngine:
    """Walk a trading calendar, drive the strategy, record everything."""

    def __init__(
        self,
        strategy: Strategy,
        universe: list[str],
        start_date: str,
        end_date: str,
        starting_cash: float = 1_000_000.0,
        costs=ETF_COSTS,
        exchange: str = "SSE",
        params: dict | None = None,
        fill_policy: FillPolicy = "next_open",
        slippage_bps: float | None = None,
        liquidate_at_end: bool = False,
        forbid_limit_up_down: bool = True,
    ):
        self.strategy = strategy
        self.universe = list(universe)
        self.start_date = start_date
        self.end_date = end_date
        self.params = dict(params or {})
        self.exchange = exchange
        self.fill_policy = fill_policy
        self.liquidate_at_end = liquidate_at_end
        self.forbid_limit_up_down = forbid_limit_up_down

        # Slippage override flows in as a separate knob so callers don't
        # have to clone the cost preset just to bump bps.
        if slippage_bps is not None and slippage_bps != costs.slippage_bps:
            costs = with_slippage(costs, slippage_bps)

        self.portfolio = Portfolio(starting_cash=starting_cash, costs=costs)
        self.feed = DataFeed(self.universe, start_date, end_date)
        # Signals generated at bar T waiting to fill at T+1 open.
        self._pending_signals: list = []
        # Record skipped fills so they show up in logs / future analytics.
        self._skipped_fills: list[dict] = []

    def run(self) -> BacktestResult:
        run_id = uuid.uuid4().hex
        logger.info(
            "Backtest %s starting: %s %s..%s universe=%s cash=%.0f fill=%s",
            run_id, self.strategy.name, self.start_date, self.end_date,
            self.universe, self.portfolio.starting_cash, self.fill_policy,
        )

        self.feed.preload()
        days = trading_days(self.start_date, self.end_date, exchange=self.exchange)
        if not days:
            return BacktestResult(
                run_id=run_id,
                ticker=self.universe[0] if self.universe else "",
                strategy=self.strategy.name,
                params={**self.params, "fill_policy": self.fill_policy},
                universe=self.universe,
                start_date=self.start_date,
                end_date=self.end_date,
                starting_cash=self.portfolio.starting_cash,
                metrics=compute_metrics(
                    [], [], starting_equity=self.portfolio.starting_cash,
                ),
                status="failed",
                error="No trading days in range",
                created_at=_now_iso(),
            )

        self.strategy.on_start(self.portfolio)

        # Equity curve starts with the pre-trade starting cash so total return
        # accounts for first-day costs (otherwise the baseline is the post-buy
        # equity, which already excludes commission).
        equity_dicts: list[dict] = [{
            "date": _prev_business_day(days[0]),
            "equity": self.portfolio.starting_cash,
            "cash": self.portfolio.starting_cash,
        }]

        for date in days:
            bars = self.feed.bars_on(date)
            if not bars:
                continue

            # --- 1) Settle any pending signals from yesterday at today's open ---
            if self.fill_policy == "next_open" and self._pending_signals:
                self._drain_pending(date, bars)

            # --- 2) Mark-to-market with close ---
            self.portfolio.unlock_settled(date)
            self.portfolio.mark_to_market(bars)

            # --- 3) Strategy sees the close, emits new signals ---
            signals = self.strategy.on_bar(date, bars, self.portfolio) or []

            if self.fill_policy == "same_close":
                # Legacy mode: fill immediately at close (look-ahead — debug only).
                for sig in signals:
                    self._fill_signal_at_close(sig, date, bars)
                self.portfolio.mark_to_market(bars)
            else:
                # Queue for tomorrow's open; nothing else to do today.
                self._pending_signals.extend(signals)

            # --- 4) Snapshot equity + cash ---
            equity_dicts.append({
                "date": date,
                "equity": round(self.portfolio.equity(), 4),
                "cash": round(self.portfolio.cash, 4),
            })

        # If anything is still pending at the end, log it (no future bar to fill on).
        if self._pending_signals:
            logger.info(
                "%d pending signals at end-of-window left unfilled (no next bar)",
                len(self._pending_signals),
            )
            self._pending_signals = []

        # Forced liquidation at end-of-window: synthesise a Sell signal for every
        # open position and fill it at the final bar's close (best available exit
        # price; the strategy doesn't get a chance to react).
        if self.liquidate_at_end:
            self._liquidate_all(days, equity_dicts)

        self.strategy.on_end(self.portfolio)

        trades = [_fill_to_dict(f, run_id, i) for i, f in enumerate(self.portfolio.fills)]
        metrics = compute_metrics(
            [(e["date"], e["equity"]) for e in equity_dicts],
            trades,
            starting_equity=self.portfolio.starting_cash,
            starting_cash=self.portfolio.starting_cash,
        )

        return BacktestResult(
            run_id=run_id,
            ticker=self.universe[0] if self.universe else "",
            strategy=self.strategy.name,
            params={**self.params, "fill_policy": self.fill_policy},
            universe=self.universe,
            start_date=self.start_date,
            end_date=self.end_date,
            starting_cash=self.portfolio.starting_cash,
            metrics=metrics,
            trades=trades,
            equity_curve=equity_dicts,
            status="completed",
            created_at=_now_iso(),
        )

    # ---- internals -----------------------------------------------------

    def _drain_pending(self, date: str, bars: dict[str, dict]) -> None:
        """Fill yesterday's pending signals at today's open."""
        for sig in self._pending_signals:
            bar = bars.get(sig.ts_code)
            if bar is None or bar.get("open") is None:
                logger.debug("pending signal for %s skipped on %s: no open price", sig.ts_code, date)
                continue
            self._fill_signal_at_price(sig, date, bars, planned_price=float(bar["open"]))
        self._pending_signals = []

    def _fill_signal_at_close(self, signal, date: str, bars: dict[str, dict]) -> None:
        bar = bars.get(signal.ts_code)
        if bar is None or bar.get("close") is None:
            return
        self._fill_signal_at_price(signal, date, bars, planned_price=float(bar["close"]))

    def _fill_signal_at_price(
        self, signal, date: str, bars: dict[str, dict], planned_price: float,
    ) -> None:
        """Resolve sizing + execute. Reused by both fill paths."""
        if signal.target_weight is not None:
            side, shares = self.portfolio.resolve_target_weight(
                signal.ts_code, signal.target_weight, planned_price,
            )
        else:
            side = OrderSide(signal.side)
            shares = int(signal.shares or 0)

        if shares <= 0:
            return

        # Limit-up / limit-down block: in A-share, hitting daily limit
        # makes the side you want to trade essentially impossible.
        if self.forbid_limit_up_down and _hits_limit(
            bars.get(signal.ts_code), side, signal.ts_code,
        ):
            self._skipped_fills.append({
                "date": date, "ts_code": signal.ts_code,
                "side": side.value, "shares": shares,
                "reason": "limit_up_down_block",
            })
            logger.info(
                "skip %s %s %s @ %.4f on %s: limit-up/down",
                date, side.value, signal.ts_code, planned_price, signal.reason,
            )
            return

        order = Order(
            ts_code=signal.ts_code,
            side=side,
            shares=shares,
            planned_price=planned_price,
            reason=signal.reason,
        )
        fill = self.portfolio.execute(order, date)
        if fill is None:
            logger.info(
                "order rejected: %s %s %s shares @ %.4f (cash=%.2f, free=%d)",
                date, order.side.value, order.shares, planned_price,
                self.portfolio.cash, self.portfolio.free_shares(order.ts_code),
            )

    def _liquidate_all(self, days: list[str], equity_dicts: list[dict]) -> None:
        """Force-sell every open position at the last bar's close.

        Used when ``liquidate_at_end=True`` so the equity number actually
        represents cash, not paper holdings. Side-effects: appends fills
        to the portfolio, and pushes a fresh equity point for the close
        date so the final mark reflects the realised cash.
        """
        if not days:
            return
        last_date = days[-1]
        last_bars = self.feed.bars_on(last_date)
        if not last_bars:
            return
        for ts_code, pos in list(self.portfolio.positions.items()):
            if pos.shares <= 0:
                continue
            bar = last_bars.get(ts_code)
            if not bar or bar.get("close") is None:
                continue
            close_px = float(bar["close"])
            order = Order(
                ts_code=ts_code,
                side=OrderSide.SELL,
                shares=pos.shares,
                planned_price=close_px,
                reason="liquidate_at_end",
            )
            fill = self.portfolio.execute(order, last_date)
            if fill is None:
                logger.info("liquidate skipped for %s (locked or no cash)", ts_code)
        # Re-mark and overwrite the last equity snapshot.
        self.portfolio.mark_to_market(last_bars)
        if equity_dicts and equity_dicts[-1]["date"] == last_date:
            equity_dicts[-1] = {
                "date": last_date,
                "equity": round(self.portfolio.equity(), 4),
                "cash": round(self.portfolio.cash, 4),
            }


def _fill_to_dict(fill, run_id: str, seq: int) -> dict:
    return {
        "run_id": run_id,
        "seq": seq,
        "date": fill.date,
        "ts_code": fill.ts_code,
        "side": fill.side.value if hasattr(fill.side, "value") else str(fill.side),
        "shares": fill.shares,
        "price": round(fill.price, 6),
        "commission": round(fill.commission, 4),
        "stamp_duty": round(fill.stamp_duty, 4),
        "realized_pnl": round(fill.realized_pnl, 4),
        "reason": fill.reason,
    }


def _hits_limit(bar: dict | None, side: OrderSide, ts_code: str) -> bool:
    """True if the bar shows a daily limit move blocking ``side``.

    Buy blocked when the bar shows ≥ limit-up (can't buy at the close).
    Sell blocked when the bar shows ≤ limit-down.

    We read ``pct_chg`` if present; otherwise derive from (close − pre_close)
    / pre_close. Conservative: if data is missing, we don't block.
    """
    if bar is None:
        return False
    pct = bar.get("pct_chg")
    if pct is None and bar.get("close") is not None and bar.get("pre_close"):
        pre = bar["pre_close"]
        if pre:
            pct = (bar["close"] - pre) / pre * 100.0
    if pct is None:
        return False
    bare = ts_code.split(".")[0]
    # ChiNext (30xxxx), STAR (688xxx), BSE (4xxxx/8xxxx) — wider band.
    if bare.startswith(("30", "688", "4", "8")):
        threshold = _CHINEXT_STAR_LIMIT_PCT
    else:
        threshold = _MAIN_BOARD_LIMIT_PCT
    if side is OrderSide.BUY and pct >= threshold:
        return True
    if side is OrderSide.SELL and pct <= -threshold:
        return True
    return False


def _prev_business_day(date_str: str) -> str:
    """``2026-03-02 → 2026-02-27`` for tagging the pre-trade equity baseline."""
    from datetime import datetime, timedelta
    d = datetime.strptime(date_str, "%Y-%m-%d") - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
