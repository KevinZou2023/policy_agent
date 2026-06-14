"""Deterministic MA-trend base signal — the "传统策略" leg.

The whole point of the calibration architecture: agents *can't* beat a simple
price strategy at generating raw signal, but they're good at saying "the trend
is/isn't supported right now." So we let a plain MA rule set the base position
and have the News / Market / Policy agents calibrate around it.

This module is the base. It is **deterministic and PIT-safe** — no LLM, no tool
protocol. We pull the close series up to and including ``trade_date`` (the same
``DataFeed`` the backtest replays on, so the MA the agent sees is computed from
the exact closes the backtest later marks against), take a trailing simple
moving average, and turn the price-vs-MA gap into a [0, 1] base position.

Mapping (see :class:`~tradingagents.baseline.schemas.BaseSignal`):

    gap_pct      = (close - MA) / MA
    base_signal  = clip(gap_pct / signal_scale, -1, +1)     # smooth trend strength
    base_position= 0.5 * (base_signal + 1)                  # 0.5 at the line

So a classic "long above the MA, flat below" rule shows up as base_position > 0.5
above the line and < 0.5 below it, but smoothly — which gives the calibration
agents a continuous quantity to nudge instead of a hard 0/1 step.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from .schemas import BaseSignal

logger = logging.getLogger(__name__)


def _lookback_start(trade_date: str, calendar_days: int) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=calendar_days)).strftime("%Y-%m-%d")


def compute_base_signal(
    ticker: str,
    trade_date: str,
    *,
    ma_window: int = 20,
    signal_scale: float = 0.05,
    calendar_lookback_days: int | None = None,
) -> BaseSignal:
    """Compute the MA-trend base for ``ticker`` as of ``trade_date``.

    ``ma_window`` trading days of close are needed; we fetch a calendar window
    wide enough to contain them (≈1.5 calendar days per trading day + a holiday
    buffer). ``signal_scale`` is the price-vs-MA gap (as a fraction) that
    saturates ``base_signal`` to ±1.
    """
    # Enough calendar days to be sure we capture ``ma_window`` trading bars even
    # across a long holiday (Spring Festival / National Day weeks).
    lookback = calendar_lookback_days or max(ma_window * 2 + 20, 45)
    start_date = _lookback_start(trade_date, lookback)

    try:
        # DataFeed handles ETF-vs-stock routing, storage-first + live fallback,
        # NaN coercion and ISO date keys — the same numeric series the backtest
        # uses. We only read closes ≤ trade_date, so it stays point-in-time.
        from tradingagents.backtest.data_feed import DataFeed

        feed = DataFeed([ticker], start_date, trade_date)
        feed.preload()
        series = feed._bars.get(ticker, {})  # {iso_date -> bar dict}
    except Exception as exc:  # noqa: BLE001
        logger.warning("base_signal: data fetch failed for %s @ %s: %s", ticker, trade_date, exc)
        return BaseSignal(available=False, ma_window=ma_window, note=f"data fetch failed: {exc}")

    closes = [
        series[d]["close"]
        for d in sorted(series)
        if d <= trade_date and series[d].get("close") is not None
    ]
    if len(closes) < ma_window:
        return BaseSignal(
            available=False,
            ma_window=ma_window,
            n_bars=len(closes),
            note=f"insufficient bars for MA{ma_window} (have {len(closes)})",
        )

    window = closes[-ma_window:]
    ma = sum(window) / ma_window
    close = closes[-1]
    gap_pct = (close - ma) / ma if ma else 0.0
    base_signal = max(-1.0, min(1.0, gap_pct / signal_scale)) if signal_scale else 0.0
    base_position = round(0.5 * (base_signal + 1.0), 4)

    return BaseSignal(
        available=True,
        close=round(close, 6),
        ma=round(ma, 6),
        ma_window=ma_window,
        gap_pct=round(gap_pct, 6),
        base_signal=round(base_signal, 4),
        base_position=base_position,
        n_bars=len(closes),
    )


def render_base_signal(base: BaseSignal) -> str:
    """One-line human summary for the trader prompt / CLI."""
    if not base.available:
        return f"（技术 base 不可用：{base.note or '数据不足'}；本次以中性仓位 0.50 作 base。）"
    side = "站上" if (base.gap_pct or 0) >= 0 else "跌破"
    return (
        f"MA{base.ma_window} 趋势 base：收盘 {base.close} {side} MA{base.ma_window}={base.ma} "
        f"(乖离 {base.gap_pct:+.2%})，趋势强度 base_signal={base.base_signal:+.2f} → "
        f"建议 base 仓位 {base.base_position:.2f}（0=空仓，1=满仓）。"
    )
