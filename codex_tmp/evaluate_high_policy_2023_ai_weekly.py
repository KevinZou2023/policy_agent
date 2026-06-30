"""Evaluate 2023 weekly AI baseline policy vs no-policy on high-policy sectors."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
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


OUT = ROOT / "codex_tmp" / "high_policy_2023_ai_weekly_policy_vs_nopolicy.json"
EVENTS = ROOT / "codex_tmp" / "sensitive8_api_filter" / "policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"
START = "2023-01-01"
END = "2023-12-31"
FREQ = "weekly"
RUN_TAG = "highpolicy_filtered_all_leak5_weekly_c10_20260627"

SECTORS = [
    ("农林牧渔", "516810.SH", "agri", 130),
    ("环保", "512580.SH", "environment", 116),
    ("机械设备", "159886.SZ", "machinery", 114),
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


def run_id(slug: str, policy: bool) -> str:
    arm = "policy" if policy else "nopolicy"
    return f"ai2023_{slug}_{arm}_{RUN_TAG}"


def docs_for(rid: str) -> list[dict]:
    return list(storage.docs().find("daily_decisions", {"decision_run_id": rid}))


def weights(docs: list[dict]) -> dict:
    return {
        doc["trade_date"]: float(doc.get("target_position") or 0.0)
        for doc in docs
        if doc.get("target_position") is not None
    }


def metrics(ticker: str, w: dict | None = None, *, buy_hold: bool = False) -> dict:
    strategy = BuyAndHold(ts_code=ticker) if buy_hold else TargetWeightSeries(ts_code=ticker, weights=w or {})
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


def dist(docs: list[dict]) -> dict:
    out = {}
    for doc in docs:
        r = doc.get("rating") or "NA"
        out[r] = out.get(r, 0) + 1
    return out


def changed_days(policy_docs: list[dict], nopolicy_docs: list[dict]) -> tuple[int, list[dict]]:
    p = {d["trade_date"]: d for d in policy_docs}
    n = {d["trade_date"]: d for d in nopolicy_docs}
    diffs = []
    for date in sorted(set(p) & set(n)):
        dp = float(p[date].get("target_position") or 0)
        dn = float(n[date].get("target_position") or 0)
        if abs(dp - dn) >= 1e-9 or p[date].get("rating") != n[date].get("rating"):
            diffs.append({
                "date": date,
                "policy_pos": dp,
                "nopolicy_pos": dn,
                "delta_pos": round(dp - dn, 4),
                "policy_rating": p[date].get("rating"),
                "nopolicy_rating": n[date].get("rating"),
                "policy_state": p[date].get("policy_state"),
                "policy_industry": p[date].get("policy_industry"),
            })
    diffs.sort(key=lambda x: abs(x["delta_pos"]), reverse=True)
    return len(diffs), diffs[:10]


def main() -> int:
    expected = len(build_dates(START, END, frequency=FREQ))
    rows = []
    for label, ticker, slug, policy_events_2023 in SECTORS:
        pid = run_id(slug, True)
        nid = run_id(slug, False)
        pdocs = docs_for(pid)
        ndocs = docs_for(nid)
        changed, top = changed_days(pdocs, ndocs)
        pm = metrics(ticker, weights(pdocs))
        nm = metrics(ticker, weights(ndocs))
        rows.append({
            "label": label,
            "ticker": ticker,
            "policy_events_2023": policy_events_2023,
            "policy_run": pid,
            "nopolicy_run": nid,
            "n_policy": len(pdocs),
            "n_nopolicy": len(ndocs),
            "complete": len(pdocs) >= expected and len(ndocs) >= expected,
            "policy": {"dist": dist(pdocs), "avg_pos": round(sum(weights(pdocs).values()) / max(1, len(weights(pdocs))), 4), "metrics": pm},
            "nopolicy": {"dist": dist(ndocs), "avg_pos": round(sum(weights(ndocs).values()) / max(1, len(weights(ndocs))), 4), "metrics": nm},
            "bh": metrics(ticker, buy_hold=True),
            "delta_policy_vs_nopolicy_pp": round(pm["ret"] - nm["ret"], 4),
            "delta_sharpe": round(pm["sharpe"] - nm["sharpe"], 6),
            "changed_days": changed,
            "top_diffs": top,
        })

    complete = [r for r in rows if r["complete"]]
    summary = {}
    if complete:
        summary = {
            "n_complete": len(complete),
            "policy_ret_avg": round(sum(r["policy"]["metrics"]["ret"] for r in complete) / len(complete), 6),
            "nopolicy_ret_avg": round(sum(r["nopolicy"]["metrics"]["ret"] for r in complete) / len(complete), 6),
            "delta_avg_pp": round(sum(r["delta_policy_vs_nopolicy_pp"] for r in complete) / len(complete), 6),
            "delta_sharpe_avg": round(sum(r["delta_sharpe"] for r in complete) / len(complete), 6),
        }

    result = {
        "start": START,
        "end": END,
        "freq": FREQ,
        "events": str(EVENTS),
        "note": "AI baseline means BaselineAgent market/news/trader, with policy gate enabled vs --no-policy.",
        "summary": summary,
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {OUT}")
    print("label,ticker,complete,n_policy,n_nopolicy,nopolicy_ret,policy_ret,delta_pp,changed_days")
    for r in rows:
        print(
            f"{r['label']},{r['ticker']},{r['complete']},{r['n_policy']},{r['n_nopolicy']},"
            f"{r['nopolicy']['metrics']['ret']},{r['policy']['metrics']['ret']},"
            f"{r['delta_policy_vs_nopolicy_pp']},{r['changed_days']}"
        )
    if summary:
        print("summary", json.dumps(summary, ensure_ascii=False))
    return 0 if len(complete) == len(SECTORS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
