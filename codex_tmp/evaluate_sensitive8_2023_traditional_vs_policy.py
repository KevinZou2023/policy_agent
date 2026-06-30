"""Evaluate 2023 traditional strategy baselines vs MR+policy leak5 runs."""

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


OUT = ROOT / "codex_tmp" / "sensitive8_2023_traditional_vs_mr_policy_leak5.json"
START = "2023-01-01"
END = "2023-12-31"
FREQ = "daily"
RUN_TAG = "sensitive8_api_only_leak5_daily_c20_20260627"

SECTORS = [
    ("电子/半导体", "512480.SH", "semi"),
    ("汽车", "516110.SH", "auto"),
    ("非银金融/证券", "512880.SH", "securities"),
    ("房地产", "512200.SH", "realestate"),
    ("医药生物", "512010.SH", "medical"),
    ("国防军工", "512660.SH", "defense"),
    ("计算机", "512720.SH", "computer"),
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
    if slug == "auto":
        return "auto2023_mr_policy_sensitive8_api_only_leak5_daily_c20_20260627"
    return f"mod2023_{slug}_mr_policy_{RUN_TAG}"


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


def run_series(rid: str) -> tuple[dict, list[dict]]:
    docs = list(storage.docs().find("daily_decisions", {"decision_run_id": rid}))
    weights = {
        doc["trade_date"]: doc.get("target_position", 0)
        for doc in docs
        if doc.get("target_position") is not None
    }
    return weights, docs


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
    for label, ticker, slug in SECTORS:
        rid = run_id(slug)
        fixed = fixed_strategy_series(ticker)
        policy_weights, docs = run_series(rid)
        row = {
            "label": label,
            "ticker": ticker,
            "slug": slug,
            "run_id": rid,
            "expected_decisions": expected,
            "policy_decisions": len(docs),
            "complete": len(docs) >= expected,
            "traditional": {},
            "mr_policy_leak5": None,
            "bh": metrics(ticker, buy_hold=True),
            "policy_adj": adj_summary(docs),
        }
        for choice, weights in fixed.items():
            row["traditional"][choice.value] = metrics(ticker, weights)
        if policy_weights:
            row["mr_policy_leak5"] = metrics(ticker, policy_weights)
            row["delta_vs_mr_pp"] = round(
                row["mr_policy_leak5"]["ret"] - row["traditional"][StrategyChoice.MEAN_REVERT.value]["ret"],
                4,
            )
            row["delta_sharpe_vs_mr"] = round(
                row["mr_policy_leak5"]["sharpe"] - row["traditional"][StrategyChoice.MEAN_REVERT.value]["sharpe"],
                6,
            )
        rows.append(row)

    complete_rows = [r for r in rows if r["complete"] and r["mr_policy_leak5"]]
    summary = {}
    if complete_rows:
        def avg_metric(path: tuple[str, ...]) -> float:
            vals = []
            for row in complete_rows:
                x = row
                for key in path:
                    x = x[key]
                vals.append(float(x))
            return round(sum(vals) / len(vals), 6)

        summary = {
            "n_complete": len(complete_rows),
            "mean_revert_ret_avg": avg_metric(("traditional", StrategyChoice.MEAN_REVERT.value, "ret")),
            "mr_policy_ret_avg": avg_metric(("mr_policy_leak5", "ret")),
            "bh_ret_avg": avg_metric(("bh", "ret")),
            "policy_delta_avg_pp": round(sum(r["delta_vs_mr_pp"] for r in complete_rows) / len(complete_rows), 6),
            "policy_delta_sharpe_avg": round(sum(r["delta_sharpe_vs_mr"] for r in complete_rows) / len(complete_rows), 6),
        }

    result = {
        "start": START,
        "end": END,
        "freq": FREQ,
        "events": str(ROOT / "codex_tmp" / "sensitive8_api_filter" / "policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"),
        "excluded": [{"label": "电力设备/新能源车", "ticker": "515030.SH", "reason": "user requested not to test 515030"}],
        "summary": summary,
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {OUT}")
    print("label,ticker,complete,MR_ret,MR_policy_ret,delta_pp,MR_sharpe,MR_policy_sharpe,decisions")
    for row in rows:
        mr = row["traditional"][StrategyChoice.MEAN_REVERT.value]
        mp = row["mr_policy_leak5"] or {}
        print(
            f"{row['label']},{row['ticker']},{row['complete']},"
            f"{mr['ret']},{mp.get('ret')},{row.get('delta_vs_mr_pp')},"
            f"{mr['sharpe']},{mp.get('sharpe')},{row['policy_decisions']}/{expected}"
        )
    if summary:
        print("summary", json.dumps(summary, ensure_ascii=False))
    return 0 if len(complete_rows) == len(SECTORS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
