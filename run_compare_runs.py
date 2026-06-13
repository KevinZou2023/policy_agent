"""Backtest & compare any set of decision_runs on one ticker, plus Buy&Hold.

IMPORTANT — sizing semantics:
* baseline_agent runs carry an explicit per-day ``target_position`` (the
  trader's actual intended weight, e.g. 0.2-0.6). We backtest those with
  ``TargetWeightSeries`` so the curve reflects what the trader actually wanted.
  (Mapping rating→fixed weight via RollingDecision is LOSSY here: a Buy/Hold-only
  series with a Buy first decision pins the weight at 100% → collapses to B&H,
  discarding the trader's real 0.2-0.6 sizing.)
* llm_batch (TradingAgent) runs only emit a 5-tier rating, so they're backtested
  with RollingDecision's weight_map — that's the only sizing signal they carry.

So each run is backtested using its own genuine output. Note the two sizing
conventions differ; that's inherent to comparing a position-aware baseline with
a rating-only graph.

Usage:
    python run_compare_runs.py <ticker> <start> <end> <run_id:label> [run_id:label ...]
"""
import sys
from collections import Counter
from dataclasses import dataclass, field

import tradingagents  # loads .env
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies import BuyAndHold, RollingDecision
from tradingagents.backtest.strategy_base import Signal, Strategy

TICKER = sys.argv[1]
START = sys.argv[2]
END = sys.argv[3]
SPECS = sys.argv[4:]

docs = storage.docs()


@dataclass
class TargetWeightSeries(Strategy):
    """Rebalance to an explicit ``{date → target_weight}`` series (forward-filled)."""

    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03  # ignore sub-3% drift to curb churn

    def __post_init__(self):
        if not self.ts_code or not self.weights:
            raise ValueError("TargetWeightSeries needs ts_code + weights")
        self._sorted = sorted(self.weights)
        self.name = f"target_weight[{self.ts_code},{len(self.weights)}]"
        self.state.setdefault("current_target", 0.0)

    def _effective(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, portfolio):
        if self.ts_code not in bars:
            return []
        target = self._effective(date)
        if target is None:
            return []
        cur_val = portfolio.position(self.ts_code).market_value()
        eq = portfolio.equity()
        cur_w = (cur_val / eq) if eq > 0 else 0.0
        if abs(cur_w - target) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=target, reason=f"{date} w={target:.2f}")]


def load(run_id):
    rows = docs.find("daily_decisions", {"decision_run_id": run_id}, sort=[("trade_date", 1)])
    dec, pos = {}, {}
    for r in rows:
        if r.get("extraction_failed") or not r.get("rating"):
            continue
        td = r["trade_date"]
        dec[td] = r["rating"]
        if r.get("target_position") is not None:
            pos[td] = float(r["target_position"])
    return dec, pos


def bt(strategy, label):
    m = BacktestEngine(
        strategy=strategy, universe=[TICKER], start_date=START, end_date=END,
        starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    ).run().metrics
    print(f"{label:<34} ret={m['total_return']*100:>+7.2f}%  sharpe={m['sharpe']:>+6.3f}  "
          f"sortino={m['sortino']:>+6.3f}  maxDD={m['max_drawdown']*100:>+6.2f}%  trades={m['trade_count']:>3}")


loaded = []
for spec in SPECS:
    run_id, _, label = spec.partition(":")
    label = label or run_id
    dec, pos = load(run_id)
    loaded.append((label, dec, pos))
    avg = f" 实际仓位均值={sum(pos.values())/len(pos):.2f}" if pos else " (无仓位字段，用rating档位)"
    print(f"[{label}] {len(dec)} 决策  dist={dict(Counter(dec.values()))}{avg}")

print(f"\n=== 回测对比 ({TICKER} {START}~{END}, ETF T+1 成本) ===")
for label, dec, pos in loaded:
    if not dec:
        print(f"{label:<34} (无有效决策，跳过)")
        continue
    if pos:  # baseline: use the trader's REAL target_position
        bt(TargetWeightSeries(ts_code=TICKER, weights=pos), f"{label} [真实仓位]")
    else:    # TradingAgent: only has a rating
        bt(RollingDecision(ts_code=TICKER, decisions=dec), f"{label} [rating档位]")
bt(BuyAndHold(ts_code=TICKER), "B&H 基准")
