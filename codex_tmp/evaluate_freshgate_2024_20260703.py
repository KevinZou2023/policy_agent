"""2024 basket: does a calendar freshness gate fix the sell side?

A fire on day d only (re)latches if the industry corpus has an event visible
within the last 3 calendar days — i.e. holds extend only while genuinely new
news keeps arriving; rehash-driven fires let the position expire on schedule.
This replaces the judge's rarely-firing already_priced label with a hard
calendar fact. Zero LLM. Engine backtests (costs included), H=10, MR base.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Signal, Strategy

H = 10
FRESH_DAYS = 3
EV_ONLY = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"
EV_ALL = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"

RUNS = [
    ("医药", "医药生物", EV_ONLY,
     "mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
     "mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c25_briefdecay_20260703"),
    ("汽车", "汽车", EV_ONLY,
     "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701",
     "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c25_briefdecay_20260703"),
    ("证券", "非银金融", EV_ONLY,
     "mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
     "mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c25_briefdecay_20260703"),
    ("计算机", "计算机", EV_ONLY,
     "mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702",
     "mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c25_briefdecay_20260703"),
    ("交通", "交通运输", EV_ALL,
     "mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702",
     "mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c25_briefdecay_20260703"),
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


def clip01(x):
    return max(0.0, min(1.0, float(x)))


def ret_pct(ticker, start, end, weights):
    m = BacktestEngine(
        strategy=TargetWeightSeries(ts_code=ticker, weights=weights),
        universe=[ticker], start_date=start, end_date=end,
        starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    ).run().metrics
    return round(m["total_return"] * 100, 4)


def event_dates(path, industry):
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("industry") == industry:
                out.add(str(e.get("pub_date"))[:10])
    return sorted(out)


def latch(rows, *, gate=None):
    ov, rem, out = 0.0, 0, {}
    for r in rows:
        d = str(r["trade_date"])
        a = float(r.get("policy_adj") or 0.0)
        fire = abs(a) > 1e-9 and (gate is None or gate(r, d))
        if fire:
            ov, rem = a, H
        elif rem > 0:
            rem -= 1
        else:
            ov = 0.0
        out[d] = clip01(float(r.get("base_mr") or 0.0) + ov)
    return out


def main():
    print(f"H={H} fresh<={FRESH_DAYS}d  (engine, MR base, edge vs base, pp)")
    print(f"{'行业':<6} {'brief':<6} {'无门':>7} {'冷饭门':>7} {'新鲜门':>7}")
    agg = {}
    for label, industry, evfile, old_rid, new_rid in RUNS:
        evd = event_dates(evfile, industry)

        def fresh_gate(r, d, _evd=evd):
            lo = (datetime.strptime(d, "%Y-%m-%d") - timedelta(days=FRESH_DAYS)).strftime("%Y-%m-%d")
            return any(lo < x <= d for x in _evd)

        def priced_gate(r, d):
            return not bool(r.get("policy_already_priced"))

        for tag, rid in (("旧", old_rid), ("decay", new_rid)):
            rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
            tk = str(rows[0]["ticker"])
            dates = [str(r["trade_date"]) for r in rows]
            start, end = dates[0], dates[-1]
            base = {str(r["trade_date"]): clip01(float(r.get("base_mr") or 0.0)) for r in rows}
            b = ret_pct(tk, start, end, base)
            e_none = ret_pct(tk, start, end, latch(rows)) - b
            e_priced = ret_pct(tk, start, end, latch(rows, gate=priced_gate)) - b
            e_fresh = ret_pct(tk, start, end, latch(rows, gate=fresh_gate)) - b
            print(f"{label:<6} {tag:<6} {e_none:>+6.2f} {e_priced:>+6.2f} {e_fresh:>+6.2f}", flush=True)
            agg.setdefault(tag, []).append((e_none, e_priced, e_fresh))
    print()
    print("=== 2024 篮子均值 ===")
    print(f"{'brief':<6} {'无门':>7} {'冷饭门':>7} {'新鲜门':>7}")
    for tag, vals in agg.items():
        n = len(vals)
        print(f"{tag:<6} {sum(v[0] for v in vals)/n:>+6.2f} {sum(v[1] for v in vals)/n:>+6.2f} {sum(v[2] for v in vals)/n:>+6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
