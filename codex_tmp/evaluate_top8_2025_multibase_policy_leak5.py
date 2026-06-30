"""Replay the same 2025 leak5 policy tilt on multiple deterministic bases."""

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


OUT = ROOT / "codex_tmp" / "top8_2025_multibase_policy_usable_leak5.json"
EVENTS = ROOT / "codex_tmp" / "policy_2025_all_api_judge" / "policy_events_2025_all_api_judged_usable_leak5.jsonl"
START = "2025-01-01"
END = "2025-12-31"
FREQ = "daily"
RUN_TAG = "top8_alljudge_usable_leak5_daily_c20_20260629"

SECTORS = [
    ("电力设备", "515030.SH", "power_equipment", 163),
    ("医药生物", "512010.SH", "medical", 161),
    ("社会服务", "159766.SZ", "social_service", 151),
    ("计算机", "512720.SH", "computer", 134),
    ("汽车", "516110.SH", "auto", 118),
    ("交通运输", "159666.SZ", "transport", 116),
    ("非银金融", "512880.SH", "nonbank_finance", 98),
    ("电子", "512480.SH", "electronics", 96),
]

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

    def _effective_target(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, pf):
        if self.ts_code not in bars:
            return []
        target = self._effective_target(date)
        if target is None:
            return []
        equity = pf.equity()
        current = pf.position(self.ts_code).market_value() / equity if equity > 0 else 0.0
        if abs(current - target) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=target, reason=date)]


def run_id(slug: str) -> str:
    return f"mod2025_{slug}_mr_policy_{RUN_TAG}"


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def metrics(ticker: str, weights: dict | None = None, *, buy_hold: bool = False) -> dict:
    strategy = BuyAndHold(ts_code=ticker) if buy_hold else TargetWeightSeries(ts_code=ticker, weights=weights or {})
    m = BacktestEngine(
        strategy=strategy,
        universe=[ticker],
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


def fixed_strategy_series(ticker: str) -> dict[StrategyChoice, dict]:
    dates = build_dates(START, END, frequency=FREQ)
    span_days = (datetime.strptime(END, "%Y-%m-%d") - datetime.strptime(START, "%Y-%m-%d")).days
    all_closes = load_closes(ticker, END, calendar_lookback_days=span_days + 260)
    out = {choice: {} for choice in StrategyChoice}
    for date in dates:
        sub = [(dt, close) for dt, close in all_closes if dt <= date]
        features = compute_regime_features(sub)
        candidates = run_all_strategies(sub, features)
        for choice in StrategyChoice:
            strat = candidates.get(choice)
            out[choice][date] = strat.target_position if strat is not None else 0.0
    return out


def decision_docs(rid: str) -> list[dict]:
    return list(storage.docs().find("daily_decisions", {"decision_run_id": rid}))


def adj_summary(docs: list[dict]) -> dict:
    adjs = [float(doc.get("policy_adj") or 0) for doc in docs]
    tradables = [float(doc.get("policy_tradable") or 0) for doc in docs]
    return {
        "n": len(docs),
        "avg_adj": round(sum(adjs) / len(adjs), 6) if adjs else 0,
        "avg_abs_adj": round(sum(abs(x) for x in adjs) / len(adjs), 6) if adjs else 0,
        "adj_pos": sum(1 for x in adjs if x > 0),
        "adj_neg": sum(1 for x in adjs if x < 0),
        "adj_zero": sum(1 for x in adjs if x == 0),
        "tradable_avg": round(sum(tradables) / len(tradables), 6) if tradables else 0,
        "tradable_max": round(max(tradables), 6) if tradables else 0,
    }


def main() -> int:
    expected = len(build_dates(START, END, frequency=FREQ))
    rows = []
    for label, ticker, slug, usable_policy_events_2025 in SECTORS:
        rid = run_id(slug)
        docs = decision_docs(rid)
        adj_by_date = {d["trade_date"]: float(d.get("policy_adj") or 0.0) for d in docs}
        fixed = fixed_strategy_series(ticker)
        base_rows = {}
        for choice in BASES:
            base_weights = fixed[choice]
            policy_weights = {
                date: clip01(pos + adj_by_date.get(date, 0.0))
                for date, pos in base_weights.items()
            }
            base_m = metrics(ticker, base_weights)
            policy_m = metrics(ticker, policy_weights)
            base_rows[choice.value] = {
                "base": base_m,
                "base_plus_policy_leak5": policy_m,
                "delta_pp": round(policy_m["ret"] - base_m["ret"], 4),
                "delta_sharpe": round(policy_m["sharpe"] - base_m["sharpe"], 6),
            }
        rows.append({
            "label": label,
            "ticker": ticker,
            "slug": slug,
            "usable_policy_events_2025": usable_policy_events_2025,
            "policy_run_id": rid,
            "expected_decisions": expected,
            "policy_decisions": len(docs),
            "complete": len(docs) >= expected,
            "policy_adj": adj_summary(docs),
            "bh": metrics(ticker, buy_hold=True),
            "bases": base_rows,
        })

    complete = [r for r in rows if r["complete"]]
    summary = {}
    if complete:
        for choice in BASES:
            key = choice.value
            vals = [r["bases"][key] for r in complete]
            summary[key] = {
                "n_complete": len(vals),
                "base_ret_avg": round(sum(v["base"]["ret"] for v in vals) / len(vals), 6),
                "policy_ret_avg": round(sum(v["base_plus_policy_leak5"]["ret"] for v in vals) / len(vals), 6),
                "delta_avg_pp": round(sum(v["delta_pp"] for v in vals) / len(vals), 6),
                "delta_sharpe_avg": round(sum(v["delta_sharpe"] for v in vals) / len(vals), 6),
            }

    result = {
        "start": START,
        "end": END,
        "freq": FREQ,
        "events": str(EVENTS),
        "note": "Same 2025 usable leak5 policy_adj replayed on multiple deterministic bases.",
        "summary": summary,
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {OUT}")
    print("base,base_ret_avg,policy_ret_avg,delta_avg_pp,delta_sharpe_avg")
    for key, val in summary.items():
        print(f"{key},{val['base_ret_avg']},{val['policy_ret_avg']},{val['delta_avg_pp']},{val['delta_sharpe_avg']}")
    print("\nlabel,ticker,base,base_ret,policy_ret,delta_pp,adj_pos,adj_neg")
    for row in rows:
        adj = row["policy_adj"]
        for key, val in row["bases"].items():
            print(
                f"{row['label']},{row['ticker']},{key},"
                f"{val['base']['ret']},{val['base_plus_policy_leak5']['ret']},"
                f"{val['delta_pp']},{adj['adj_pos']},{adj['adj_neg']}"
            )
    return 0 if len(complete) == len(SECTORS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
