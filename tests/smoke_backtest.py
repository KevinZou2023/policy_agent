"""End-to-end smoke test for the backtest skeleton.

Runs entirely offline:
    * monkey-patches DataFeed to inject a synthetic upward-drifting bar series
    * uses the file storage backend in a temp dir
    * verifies that BacktestEngine runs, save_run writes all three collections,
      load_run round-trips, and metrics are computed.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["POLICY_AGENT_STORAGE_DIR"] = tempfile.mkdtemp(prefix="bt_smoke_")
print(f"storage root: {os.environ['POLICY_AGENT_STORAGE_DIR']}")

from tradingagents import storage  # noqa: E402
from tradingagents.backtest import (  # noqa: E402
    BacktestEngine,
    ETF_COSTS,
)
from tradingagents.backtest.strategies import BuyAndHold  # noqa: E402
from tradingagents.backtest import persistence  # noqa: E402
from tradingagents.backtest import data_feed as _data_feed  # noqa: E402
from tradingagents.backtest import trade_calendar as _tcal  # noqa: E402

storage.reset()


def _fake_bars(start: str = "2026-03-02", days: int = 40, base: float = 4.00) -> dict:
    """Build a deterministic, mildly upward-drifting price series."""
    from datetime import datetime, timedelta

    out = {}
    d = datetime.strptime(start, "%Y-%m-%d")
    price = base
    while len(out) < days:
        if d.weekday() < 5:  # skip weekends
            iso = d.strftime("%Y-%m-%d")
            close = round(price, 4)
            out[iso] = {
                "open": round(close * 0.998, 4),
                "high": round(close * 1.005, 4),
                "low": round(close * 0.995, 4),
                "close": close,
                "pre_close": round(close * 0.999, 4),
                "vol": 1_000_000,
                "amount": close * 1_000_000,
            }
            price *= 1.002   # ~0.2%/day drift
        d += timedelta(days=1)
    return out


# Monkey-patch DataFeed to return our synthetic series, and the calendar so
# we don't hit Tushare for trade dates.
_synthetic = _fake_bars()


def _fake_preload(self):
    self._bars = {self.ts_codes[0]: _synthetic}


_data_feed.DataFeed.preload = _fake_preload
_tcal.trading_days = lambda start, end, exchange="SSE": sorted(_synthetic.keys())

# --- run ---
strategy = BuyAndHold(ts_code="TEST.SH")
engine = BacktestEngine(
    strategy=strategy,
    universe=["TEST.SH"],
    start_date="2026-03-02",
    end_date="2026-04-30",
    starting_cash=1_000_000.0,
    costs=ETF_COSTS,
)
result = engine.run()

assert result.status == "completed", result.status
assert len(result.equity_curve) > 30, f"expected ~40 bars, got {len(result.equity_curve)}"
assert len(result.trades) == 1, f"buy_and_hold should fill exactly once, got {len(result.trades)}"
trade = result.trades[0]
assert trade["side"] == "buy"
assert trade["shares"] > 0
print(f"PASS engine ran: {len(result.equity_curve)} days, {len(result.trades)} trade(s)")
print(f"  total_return = {result.metrics['total_return']:.4%}")
print(f"  sharpe = {result.metrics['sharpe']:.4f}")
print(f"  max_dd = {result.metrics['max_drawdown']:.4%}")

# --- persistence round-trip ---
run_id = persistence.save_run(result)
print(f"PASS save_run -> run_id={run_id[:8]}")

loaded = persistence.load_run(run_id)
assert loaded is not None
assert loaded["summary"]["status"] == "completed"
assert loaded["summary"]["trades_count"] == 1
assert len(loaded["trades"]) == 1
assert len(loaded["equity_curve"]) == len(result.equity_curve)
print(f"PASS load_run round-trip: {len(loaded['trades'])} trade(s), "
      f"{len(loaded['equity_curve'])} equity points")

# --- list_runs ---
runs = persistence.list_runs(limit=10)
assert any(r["_id"] == run_id for r in runs)
print(f"PASS list_runs: {len(runs)} run(s) total")

print()
print("ALL PASS")
