"""Evaluate transport 2023 under strict T+1 PIT policy events."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.runner import build_dates
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies


START = "2023-02-13"
END = "2023-12-31"
FREQ = "daily"
TICKER = "159666.SZ"
LABEL = "交通运输"
RUN_ID = "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_strict_t1_daily_c20_mapfix_20260629"
OLD_RUN_ID = "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_20260627"
EVENTS = ROOT / "codex_tmp" / "sensitive8_api_filter" / "policy_events_2023_2025_sensitive8_api_filtered_all_leak5_strict_t1.jsonl"
OUT = ROOT / "codex_tmp" / "transport_2023_multibase_policy_leak5_strict_t1_mapfix.json"

BASES = [
    StrategyChoice.TREND_FAST,
    StrategyChoice.TREND,
    StrategyChoice.DEFENSIVE,
    StrategyChoice.MEAN_REVERT,
    StrategyChoice.CASH,
]


@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"
        self.state.setdefault("current_target", 0.0)

    def _target(self, date: str):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, pf):
        if self.ts_code not in bars:
            return []
        target = self._target(date)
        if target is None:
            return []
        equity = pf.equity()
        current = pf.position(self.ts_code).market_value() / equity if equity > 0 else 0.0
        if abs(current - target) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=target, reason=date)]


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def docs(run_id: str) -> list[dict]:
    return list(storage.docs().find("daily_decisions", {"decision_run_id": run_id}))


def metrics(weights: dict | None = None, *, buy_hold: bool = False) -> dict:
    strategy = BuyAndHold(ts_code=TICKER) if buy_hold else TargetWeightSeries(ts_code=TICKER, weights=weights or {})
    m = BacktestEngine(
        strategy=strategy,
        universe=[TICKER],
        start_date=START,
        end_date=END,
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=10,
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run().metrics
    return {
        "ret": round(m["total_return"] * 100, 4),
        "sharpe": round(m["sharpe"], 6),
        "dd": round(m["max_drawdown"] * 100, 4),
        "calmar": round(m.get("calmar", 0), 6),
        "trades": m["trade_count"],
    }


def fixed_series() -> dict[StrategyChoice, dict]:
    dates = build_dates(START, END, frequency=FREQ)
    span_days = (datetime.strptime(END, "%Y-%m-%d") - datetime.strptime(START, "%Y-%m-%d")).days
    closes = load_closes(TICKER, END, calendar_lookback_days=span_days + 260)
    out = {choice: {} for choice in StrategyChoice}
    for date in dates:
        sub = [(dt, close) for dt, close in closes if dt <= date]
        features = compute_regime_features(sub)
        candidates = run_all_strategies(sub, features)
        for choice in StrategyChoice:
            strat = candidates.get(choice)
            out[choice][date] = strat.target_position if strat is not None else 0.0
    return out


def adj_summary(rows: list[dict]) -> dict:
    adjs = [float(row.get("policy_adj") or 0.0) for row in rows]
    tradables = [float(row.get("policy_tradable") or 0.0) for row in rows]
    dirs = {}
    for row in rows:
        key = row.get("policy_direction") or "NA"
        dirs[key] = dirs.get(key, 0) + 1
    return {
        "n": len(rows),
        "avg_adj": round(sum(adjs) / len(adjs), 6) if adjs else 0,
        "avg_abs_adj": round(sum(abs(x) for x in adjs) / len(adjs), 6) if adjs else 0,
        "adj_pos": sum(1 for x in adjs if x > 0),
        "adj_neg": sum(1 for x in adjs if x < 0),
        "adj_zero": sum(1 for x in adjs if x == 0),
        "tradable_avg": round(sum(tradables) / len(tradables), 6) if tradables else 0,
        "tradable_max": round(max(tradables), 6) if tradables else 0,
        "directions": dirs,
    }


def main() -> int:
    expected = len(build_dates(START, END, frequency=FREQ))
    current_docs = docs(RUN_ID)
    old_docs = docs(OLD_RUN_ID)
    adj_by_date = {row["trade_date"]: float(row.get("policy_adj") or 0.0) for row in current_docs}
    fixed = fixed_series()

    bases = {}
    for choice in BASES:
        base_weights = fixed[choice]
        policy_weights = {date: clip01(pos + adj_by_date.get(date, 0.0)) for date, pos in base_weights.items()}
        base_m = metrics(base_weights)
        policy_m = metrics(policy_weights)
        bases[choice.value] = {
            "base": base_m,
            "base_plus_policy_leak5_strict_t1": policy_m,
            "delta_pp": round(policy_m["ret"] - base_m["ret"], 4),
            "delta_sharpe": round(policy_m["sharpe"] - base_m["sharpe"], 6),
        }

    result = {
        "label": LABEL,
        "ticker": TICKER,
        "start": START,
        "end": END,
        "freq": FREQ,
        "events": str(EVENTS),
        "run_id": RUN_ID,
        "old_policy_off_run_id": OLD_RUN_ID,
        "expected_decisions": expected,
        "decisions": len(current_docs),
        "complete": len(current_docs) >= expected,
        "policy_events_2023_count_in_filtered_leak5": 202,
        "old_policy_off_adj": adj_summary(old_docs),
        "policy_adj": adj_summary(current_docs),
        "bh": metrics(buy_hold=True),
        "bases": bases,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    print("label,ticker,base,base_ret,policy_ret,delta_pp,adj_pos,adj_neg,tradable_avg,tradable_max")
    adj = result["policy_adj"]
    for key, val in bases.items():
        print(
            f"{LABEL},{TICKER},{key},{val['base']['ret']},"
            f"{val['base_plus_policy_leak5_strict_t1']['ret']},{val['delta_pp']},"
            f"{adj['adj_pos']},{adj['adj_neg']},{adj['tradable_avg']},{adj['tradable_max']}"
        )
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
