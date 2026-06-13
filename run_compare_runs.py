"""Backtest comparison across multiple runs on the same ticker/period.

Usage: run_compare_runs.py <ticker> <start_date> <end_date> <run_id_1:label_1> [<run_id_2:label_2> ...]
Example: run_compare_runs.py 512010.SH 2024-01-01 2024-12-31 "512010_2024d_policy_v2:政策v2" "512010_2024d_nopolicy:无政策"
"""
import sys
from datetime import datetime

import tradingagents
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.backtest.strategies import BuyAndHold
from dataclasses import dataclass, field

if len(sys.argv) < 5:
    print(__doc__)
    sys.exit(1)

ticker, start_date, end_date = sys.argv[1], sys.argv[2], sys.argv[3]
runs = {}
for spec in sys.argv[4:]:
    rid, label = spec.split(":", 1)
    runs[rid] = label

docs = storage.docs()

@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03
    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"
        self.state.setdefault("current_target", 0.0)
    def _eff(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None
    def on_bar(self, date, bars, pf):
        if self.ts_code not in bars:
            return []
        t = self._eff(date)
        if t is None:
            return []
        eq = pf.equity()
        cur = pf.position(self.ts_code).market_value() / eq if eq > 0 else 0.0
        if abs(cur - t) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=t, reason=date)]

def bt(weights_dict):
    m = BacktestEngine(
        strategy=TargetWeightSeries(ts_code=ticker, weights=weights_dict),
        universe=[ticker],
        start_date=start_date,
        end_date=end_date,
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=10,
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run().metrics
    return m

print(f"\n=== 回测对比 ({ticker} {start_date}~{end_date}, ETF T+1 成本) ===\n")
results = []
for run_id, label in runs.items():
    docs_list = list(docs.find("daily_decisions", {"decision_run_id": run_id}))
    n = len(docs_list)
    if n == 0:
        print(f"[{label}] 无决策数据")
        continue

    dist = {}
    for doc in docs_list:
        rating = doc.get("rating", "N/A")
        dist[rating] = dist.get(rating, 0) + 1

    avg_pos = sum(doc.get("target_position", 0) for doc in docs_list) / n if n > 0 else 0
    print(f"[{label}] {n} 决策  dist={dist} 实际仓位均值={avg_pos:.2f}")

    w = {doc["trade_date"]: doc.get("target_position", 0) for doc in docs_list if doc.get("target_position") is not None}
    if w:
        m = bt(w)
        results.append((label, m["total_return"], m["sharpe"], m["max_drawdown"], m["trade_count"]))

# B&H
bnh = BacktestEngine(
    strategy=BuyAndHold(ts_code=ticker),
    universe=[ticker],
    start_date=start_date,
    end_date=end_date,
    starting_cash=1_000_000,
    costs=ETF_COSTS,
    slippage_bps=10,
    liquidate_at_end=True,
    forbid_limit_up_down=True,
).run().metrics
results.append(("B&H 基准", bnh["total_return"], bnh["sharpe"], bnh["max_drawdown"], 2))

for label, ret, sharpe, dd, trades in results:
    print(f"{label:<30} ret={ret*100:>+7.2f}%  sharpe={sharpe:>+6.3f}  maxDD={dd*100:>+6.2f}%  trades={trades:>3}")
