"""Deterministic strategy archetypes + regime features — the trading skeleton.

The selection architecture's thesis: LLM agents are good at *contextual
classification* (which regime are we in?) and bad at *stable signal generation*.
So the traditional strategies live here — deterministic, PIT-safe, no LLM — and
the agent only **picks** which one to deploy each period (see ``selector``).

Everything is computed from the close series up to and including ``trade_date``
(PIT-safe), reusing the backtest ``DataFeed`` so the prices match what the
backtest later replays on. Five archetypes span the regimes:

* ``TREND_FAST``  — MA10 binary (aggressive trend)
* ``TREND``       — MA20 binary (standard trend)
* ``DEFENSIVE``   — MA60, half size (slow / conservative)
* ``MEAN_REVERT`` — z-score fade (range-bound chop)
* ``CASH``        — flat (risk-off)

``compute_regime_features`` also produces the structured numbers the selector
reads, so the LLM's choice is grounded rather than freeform.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from statistics import median, pstdev
from typing import List, Tuple

from .schemas import RegimeFeatures, StrategyChoice, StrategyOutput

logger = logging.getLogger(__name__)

Closes = List[Tuple[str, float]]  # [(iso_date, close), ...] ascending, ≤ trade_date


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_closes(ticker: str, trade_date: str, calendar_lookback_days: int = 200) -> Closes:
    """Ascending ``[(date, close)]`` for ``[trade_date - lookback, trade_date]``.

    PIT-safe: only bars with date ≤ ``trade_date`` are returned. Uses the same
    ``DataFeed`` (storage-first + live fallback, ETF/stock routing, NaN coercion)
    the backtest marks against.
    """
    start_date = (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=calendar_lookback_days)).strftime("%Y-%m-%d")
    from tradingagents.backtest.data_feed import DataFeed

    feed = DataFeed([ticker], start_date, trade_date)
    feed.preload()
    series = feed._bars.get(ticker, {})  # {iso_date -> bar dict}
    return [
        (d, series[d]["close"])
        for d in sorted(series)
        if d <= trade_date and series[d].get("close") is not None
    ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sma(vals: List[float], window: int) -> float:
    w = vals[-window:]
    return sum(w) / len(w)


def _rsi(vals: List[float], window: int = 14) -> float | None:
    if len(vals) < window + 1:
        return None
    gains, losses = 0.0, 0.0
    for i in range(len(vals) - window, len(vals)):
        ch = vals[i] - vals[i - 1]
        if ch >= 0:
            gains += ch
        else:
            losses -= ch
    avg_gain = gains / window
    avg_loss = losses / window
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _ma20_crossings(vals: List[float], window: int = 20, lookback: int = 40) -> int:
    """How many times (close - MA20) flips sign over the last ``lookback`` bars.

    A high count means the price keeps crossing its MA — a choppy / whipsaw-prone
    regime where trend rules bleed and mean-reversion shines.
    """
    if len(vals) < window + 2:
        return 0
    signs = []
    start = max(window, len(vals) - lookback)
    for i in range(start, len(vals)):
        ma = sum(vals[i - window + 1:i + 1]) / window
        signs.append(1 if vals[i] >= ma else -1)
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def compute_regime_features(
    closes: Closes,
    *,
    ma_fast: int = 10,
    ma_std: int = 20,
    ma_long: int = 60,
) -> RegimeFeatures:
    """Deterministic regime features from the close series (PIT-safe)."""
    vals = [c for _, c in closes]
    n = len(vals)
    if n < ma_long:
        return RegimeFeatures(available=False, n_bars=n, note=f"insufficient bars for MA{ma_long} (have {n})")

    close = vals[-1]
    ma10 = _sma(vals, ma_fast)
    ma20 = _sma(vals, ma_std)
    ma60 = _sma(vals, ma_long)
    gap_ma20 = (close - ma20) / ma20 if ma20 else 0.0

    # MA20 slope over the last 20 bars (trend direction/strength of the mean).
    if n >= ma_std + 20:
        ma20_prev = sum(vals[-ma_std - 20:-20]) / ma_std
        ma20_slope = (ma20 - ma20_prev) / ma20_prev if ma20_prev else 0.0
    else:
        ma20_slope = 0.0

    rets = [vals[i] / vals[i - 1] - 1.0 for i in range(1, n) if vals[i - 1]]
    ret_20 = (vals[-1] / vals[-21] - 1.0) if n >= 21 and vals[-21] else 0.0
    last20_rets = rets[-20:]
    vol_20 = pstdev(last20_rets) if len(last20_rets) >= 2 else 0.0

    # Vol regime: current 20d vol vs the median of rolling 20d vols over the series.
    vol_series = [pstdev(rets[i - 20:i]) for i in range(20, len(rets) + 1)]
    vol_med = median(vol_series) if vol_series else vol_20
    vol_regime = (vol_20 / vol_med) if vol_med else 1.0

    peak = max(vals)
    drawdown = (close - peak) / peak if peak else 0.0
    rsi_14 = _rsi(vals, 14)
    crossings = _ma20_crossings(vals, ma_std, 40)
    last20_vals = vals[-20:]
    rng_mean = sum(last20_vals) / len(last20_vals)
    range_ratio = (max(last20_vals) - min(last20_vals)) / rng_mean if rng_mean else 0.0

    return RegimeFeatures(
        available=True,
        close=round(close, 6),
        ma10=round(ma10, 6),
        ma20=round(ma20, 6),
        ma60=round(ma60, 6),
        gap_ma20=round(gap_ma20, 6),
        ma20_slope=round(ma20_slope, 6),
        above_ma20=close >= ma20,
        above_ma60=close >= ma60,
        ret_20=round(ret_20, 6),
        vol_20=round(vol_20, 6),
        vol_regime=round(vol_regime, 4),
        drawdown=round(drawdown, 6),
        rsi_14=round(rsi_14, 2) if rsi_14 is not None else None,
        ma20_crossings=crossings,
        range_ratio=round(range_ratio, 6),
        n_bars=n,
    )


# ---------------------------------------------------------------------------
# Strategy archetypes — each (closes, features) -> StrategyOutput
# ---------------------------------------------------------------------------


def _trend_fast(closes: Closes, f: RegimeFeatures) -> StrategyOutput:
    pos = 1.0 if f.close >= f.ma10 else 0.0
    return StrategyOutput(name="TREND_FAST", target_position=pos,
                          rationale=f"close {f.close} {'≥' if pos else '<'} MA10 {f.ma10}")


def _trend(closes: Closes, f: RegimeFeatures) -> StrategyOutput:
    pos = 1.0 if f.above_ma20 else 0.0
    return StrategyOutput(name="TREND", target_position=pos,
                          rationale=f"close {f.close} {'≥' if pos else '<'} MA20 {f.ma20}")


def _defensive(closes: Closes, f: RegimeFeatures) -> StrategyOutput:
    pos = 0.5 if f.above_ma60 else 0.0
    return StrategyOutput(name="DEFENSIVE", target_position=pos,
                          rationale=f"半仓 if close≥MA60 {f.ma60}; close={f.close} → {pos}")


def _mean_revert(closes: Closes, f: RegimeFeatures) -> StrategyOutput:
    """Fade extremes: z-score of close vs MA20 in units of recent price stdev."""
    vals = [c for _, c in closes]
    window = vals[-20:]
    sd = pstdev(window) if len(window) >= 2 else 0.0
    if sd <= 0:
        pos = 0.5
        z = 0.0
    else:
        z = (f.close - f.ma20) / sd
        pos = max(0.0, min(1.0, 0.5 - 0.4 * z))  # z≈-1.25 → full; z≈+1.25 → flat
    return StrategyOutput(name="MEAN_REVERT", target_position=round(pos, 4),
                          rationale=f"z(close vs MA20)={z:+.2f} → 逆势仓位 {round(pos, 4)}")


def _cash(closes: Closes, f: RegimeFeatures) -> StrategyOutput:
    return StrategyOutput(name="CASH", target_position=0.0, rationale="空仓规避")


_ARCHETYPES = {
    StrategyChoice.TREND_FAST: _trend_fast,
    StrategyChoice.TREND: _trend,
    StrategyChoice.DEFENSIVE: _defensive,
    StrategyChoice.MEAN_REVERT: _mean_revert,
    StrategyChoice.CASH: _cash,
}


def run_all_strategies(closes: Closes, features: RegimeFeatures) -> dict[StrategyChoice, StrategyOutput]:
    """Evaluate every archetype's current target position."""
    if not features.available:
        # Degrade: only CASH is well-defined without enough history.
        return {StrategyChoice.CASH: _cash(closes, features)}
    return {choice: fn(closes, features) for choice, fn in _ARCHETYPES.items()}


def render_features(f: RegimeFeatures) -> str:
    """Compact one-block rendering of regime features for prompts / CLI."""
    if not f.available:
        return f"（regime 特征不可用：{f.note}）"
    return (
        f"收盘={f.close} | MA10={f.ma10} MA20={f.ma20} MA60={f.ma60} | "
        f"乖离MA20={f.gap_ma20:+.2%} MA20斜率(20d)={f.ma20_slope:+.2%} | "
        f"站上MA20={f.above_ma20} 站上MA60={f.above_ma60} | "
        f"20d动量={f.ret_20:+.2%} | 20d波动={f.vol_20:.4f} 波动regime={f.vol_regime:.2f}x | "
        f"回撤={f.drawdown:+.2%} | RSI14={f.rsi_14} | "
        f"MA20穿越(40d)={f.ma20_crossings} | 20d振幅={f.range_ratio:.2%}"
    )


def render_candidates(candidates: dict[StrategyChoice, StrategyOutput]) -> str:
    """Render the candidate strategies + their current positions for the selector."""
    from .schemas import STRATEGY_MENU

    lines = []
    for choice in StrategyChoice:
        out = candidates.get(choice)
        if out is None:
            continue
        desc = STRATEGY_MENU.get(choice.value, "")
        lines.append(f"- {choice.value}（当前仓位 {out.target_position:.2f}）：{desc}")
    return "\n".join(lines)
