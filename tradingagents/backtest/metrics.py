"""Performance metrics for a finished backtest.

Inputs (all optional except the first two):
    * ``equity_curve`` — list of ``(date, equity)`` sorted ascending.
    * ``trades`` — list of fill dicts. ``side`` / ``shares`` / ``price`` /
      ``commission`` / ``stamp_duty`` / ``realized_pnl`` are read.
    * ``starting_equity`` — pre-trade baseline so first-day costs land in
      the return.
    * ``benchmark_curve`` — list of ``(date, equity)`` for the comparison
      benchmark; enables ``alpha`` / ``info_ratio`` / ``beta``.
    * ``starting_cash`` — denominator for ``turnover`` and ``exposure``.

Annualisation uses 252 trading days. Returns are simple (not log).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

TRADING_DAYS_PER_YEAR = 252


def compute(
    equity_curve: list[tuple[str, float]],
    trades: Iterable[dict],
    *,
    starting_equity: float | None = None,
    benchmark_curve: Sequence[tuple[str, float]] | None = None,
    starting_cash: float | None = None,
) -> dict:
    """Return a metrics dict suitable for serialisation."""
    if len(equity_curve) < 2:
        return _empty_metrics()

    start_equity = starting_equity if starting_equity is not None else equity_curve[0][1]
    end_equity = equity_curve[-1][1]
    total_return = (end_equity / start_equity) - 1.0 if start_equity else 0.0

    daily_returns: list[float] = []
    for (_, prev), (_, curr) in zip(equity_curve, equity_curve[1:]):
        if prev <= 0:
            continue
        daily_returns.append(curr / prev - 1.0)

    days = len(equity_curve)
    cagr = (
        (1.0 + total_return) ** (TRADING_DAYS_PER_YEAR / max(days - 1, 1)) - 1.0
        if start_equity and end_equity > 0
        else 0.0
    )

    sharpe = _sharpe(daily_returns)
    sortino = _sortino(daily_returns)
    max_dd = _max_drawdown([eq for _, eq in equity_curve])
    drawdown_days = _drawdown_days([eq for _, eq in equity_curve])

    trades_list = list(trades)
    closed = [t for t in trades_list if t.get("side") == "sell"]
    wins = sum(1 for t in closed if (t.get("realized_pnl") or 0) > 0)
    win_rate = wins / len(closed) if closed else 0.0

    # New metrics ----------------------------------------------------------
    total_fees = sum(
        float(t.get("commission") or 0.0) + float(t.get("stamp_duty") or 0.0)
        for t in trades_list
    )
    # Turnover = sum(|gross trade value|) / starting_cash; how many times we
    # rolled over the book. Sky-high turnover with similar fees ≈ getting
    # eaten by spread.
    base_cash = starting_cash if starting_cash else start_equity
    gross_traded = sum(
        float(t.get("shares") or 0) * float(t.get("price") or 0) for t in trades_list
    )
    turnover = gross_traded / base_cash if base_cash else 0.0

    # Exposure = mean / max of (held_value / equity) per day. Needs the
    # equity curve as a proxy — strictly we'd want a separate "holdings"
    # series, but for one-instrument runs ``cash`` per bar lets us derive
    # exposure on the frontend; here we just report None to keep the
    # contract honest unless cash snapshots are passed in.
    avg_exposure, max_exposure = _exposure_from_curve(equity_curve)

    # Calmar = CAGR / |max_drawdown|. Common drawdown-sensitive ratio.
    calmar = cagr / abs(max_dd) if max_dd and abs(max_dd) > 1e-9 else 0.0

    # Benchmark-relative metrics -----------------------------------------
    alpha = 0.0
    info_ratio = 0.0
    beta = 0.0
    benchmark_return = 0.0
    if benchmark_curve and len(benchmark_curve) >= 2:
        bench_start = benchmark_curve[0][1]
        bench_end = benchmark_curve[-1][1]
        benchmark_return = (bench_end / bench_start - 1.0) if bench_start else 0.0
        alpha = total_return - benchmark_return

        bench_daily = []
        for (_, prev), (_, curr) in zip(benchmark_curve, benchmark_curve[1:]):
            if prev <= 0:
                continue
            bench_daily.append(curr / prev - 1.0)
        info_ratio, beta = _ir_beta(daily_returns, bench_daily)

    return {
        "total_return": _round(total_return),
        "cagr": _round(cagr),
        "sharpe": _round(sharpe),
        "sortino": _round(sortino),
        "max_drawdown": _round(max_dd),
        "win_rate": _round(win_rate),
        "trade_count": len(trades_list),
        "days": days,
        # New
        "total_fees": _round(total_fees),
        "turnover": _round(turnover),
        "average_exposure": _round(avg_exposure),
        "max_exposure": _round(max_exposure),
        "calmar": _round(calmar),
        "drawdown_days": drawdown_days,
        "alpha": _round(alpha),
        "benchmark_return": _round(benchmark_return),
        "info_ratio": _round(info_ratio),
        "beta": _round(beta),
    }


def _empty_metrics() -> dict:
    return {
        "total_return": 0.0, "cagr": 0.0, "sharpe": 0.0, "sortino": 0.0,
        "max_drawdown": 0.0, "win_rate": 0.0, "trade_count": 0, "days": 0,
        "total_fees": 0.0, "turnover": 0.0,
        "average_exposure": 0.0, "max_exposure": 0.0,
        "calmar": 0.0, "drawdown_days": 0,
        "alpha": 0.0, "benchmark_return": 0.0, "info_ratio": 0.0, "beta": 0.0,
    }


def _sharpe(returns: list[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(var)
    if std == 0:
        return 0.0
    return (mean / std) * math.sqrt(TRADING_DAYS_PER_YEAR)


def _sortino(returns: list[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    downside = [r for r in returns if r < 0]
    if not downside:
        return 0.0
    dd_var = sum(r ** 2 for r in downside) / len(downside)
    dd_std = math.sqrt(dd_var)
    if dd_std == 0:
        return 0.0
    return (mean / dd_std) * math.sqrt(TRADING_DAYS_PER_YEAR)


def _max_drawdown(equities: list[float]) -> float:
    if not equities:
        return 0.0
    peak = equities[0]
    max_dd = 0.0
    for e in equities:
        if e > peak:
            peak = e
        if peak > 0:
            dd = (e - peak) / peak
            if dd < max_dd:
                max_dd = dd
    return max_dd


def _drawdown_days(equities: list[float]) -> int:
    """Longest consecutive run of bars where equity is below its peak."""
    if not equities:
        return 0
    peak = equities[0]
    cur_run = 0
    max_run = 0
    for e in equities:
        if e >= peak:
            peak = e
            cur_run = 0
        else:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
    return max_run


def _exposure_from_curve(equity_curve: list[tuple[str, float]]) -> tuple[float, float]:
    """Approximate exposure from (date, equity) tuples — degraded shape.

    For one-instrument runs the engine snapshots ``cash`` separately; the
    UI computes exposure = 1 - cash/equity precisely there. Here we
    return zeros so the field exists but doesn't lie.
    """
    return 0.0, 0.0


def _ir_beta(strat: list[float], bench: list[float]) -> tuple[float, float]:
    n = min(len(strat), len(bench))
    if n < 2:
        return 0.0, 0.0
    s = strat[:n]
    b = bench[:n]
    s_mean = sum(s) / n
    b_mean = sum(b) / n
    diff = [si - bi for si, bi in zip(s, b)]
    diff_mean = sum(diff) / n
    diff_var = sum((d - diff_mean) ** 2 for d in diff) / max(n - 1, 1)
    diff_std = math.sqrt(diff_var)
    info_ratio = (diff_mean / diff_std) * math.sqrt(TRADING_DAYS_PER_YEAR) if diff_std else 0.0

    # Beta = Cov(s, b) / Var(b)
    cov = sum((si - s_mean) * (bi - b_mean) for si, bi in zip(s, b)) / max(n - 1, 1)
    b_var = sum((bi - b_mean) ** 2 for bi in b) / max(n - 1, 1)
    beta = cov / b_var if b_var else 0.0
    return info_ratio, beta


def _round(x: float) -> float:
    return round(float(x), 6)
