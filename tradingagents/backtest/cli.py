"""CLI for the backtest engine.

Example:
    python -m tradingagents.backtest run \\
        --strategy buy_and_hold --ticker 510300.SH \\
        --start 2026-03-01 --end 2026-04-30 --cash 1000000
"""

from __future__ import annotations

import argparse
import logging

from .engine import BacktestEngine
from .persistence import save_run
from .portfolio import CROSS_BORDER_ETF_COSTS, ETF_COSTS, STOCK_COSTS
from .strategies import BuyAndHold

_STRATEGIES = {
    "buy_and_hold": BuyAndHold,
}

_COST_PRESETS = {
    "etf": ETF_COSTS,                           # T+1 equity ETFs (default)
    "etf_t0": CROSS_BORDER_ETF_COSTS,           # cross-border / commodity / money / bond ETFs
    "stock": STOCK_COSTS,
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("python -m tradingagents.backtest")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a backtest and save to storage.docs")
    r.add_argument("--strategy", choices=list(_STRATEGIES), default="buy_and_hold")
    r.add_argument("--ticker", required=True, help="primary instrument, e.g. 510300.SH")
    r.add_argument("--start", required=True, help="YYYY-MM-DD")
    r.add_argument("--end", required=True, help="YYYY-MM-DD")
    r.add_argument("--cash", type=float, default=1_000_000.0)
    r.add_argument("--costs", choices=list(_COST_PRESETS), default="etf")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)

    strat_cls = _STRATEGIES[args.strategy]
    strategy = strat_cls(ts_code=args.ticker)

    engine = BacktestEngine(
        strategy=strategy,
        universe=[args.ticker],
        start_date=args.start,
        end_date=args.end,
        starting_cash=args.cash,
        costs=_COST_PRESETS[args.costs],
        params={"ticker": args.ticker, "cost_preset": args.costs},
    )
    result = engine.run()
    run_id = save_run(result)

    m = result.metrics
    print(f"run_id        : {run_id}")
    print(f"status        : {result.status}")
    print(f"days          : {m['days']}")
    print(f"trades        : {m['trade_count']}")
    print(f"total_return  : {m['total_return']:.4%}")
    print(f"cagr          : {m['cagr']:.4%}")
    print(f"sharpe        : {m['sharpe']:.4f}")
    print(f"sortino       : {m['sortino']:.4f}")
    print(f"max_drawdown  : {m['max_drawdown']:.4%}")
    print(f"win_rate      : {m['win_rate']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
