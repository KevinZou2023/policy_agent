"""Replay latest5 + lightweight state-novelty gates.

This is a zero-LLM diagnostic.  It keeps the canonical latest5 judge rows and
the fixed MR base, then changes only the latch refresh rule:

baseline_no_priced
    existing winner: policy_already_priced=True cannot refresh H.

event_progress
    additionally require the latest visible policy event date to have advanced
    since the last same-direction refresh, unless direction flips or conviction
    materially strengthens.  This is the narrow "latest5 + state memory" arm:
    old event text is not shown again; state is only last refresh date/event.

fresh_or_progress
    event_progress, but also allows fresh <=3 calendar-day events to refresh.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Signal, Strategy

H = 10
FRESH_DAYS = 3
STRENGTHEN_DELTA = 0.05

EV_ONLY = ROOT / "codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"
EV_ALL = ROOT / "codex_tmp/sensitive8_api_filter_2023_recrawl_v2_20260702/policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"
EV_ONLY_MAIN = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"
EV_ALL_MAIN = ROOT / "codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"
EV_TOP8 = ROOT / "codex_tmp/policy_2025_all_api_judge/policy_events_2025_all_api_judged_usable_leak5.jsonl"


PANEL = [
    # label, industry, event file, run id
    ("2023", "汽车", "汽车", EV_ONLY, "auto2023_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    ("2023", "计算机", "计算机", EV_ONLY, "mod2023_computer_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    ("2023", "医药", "医药生物", EV_ONLY, "mod2023_medical_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    ("2023", "证券", "非银金融", EV_ONLY, "mod2023_securities_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    ("2023", "交通", "交通运输", EV_ALL, "mod2023_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c80_mapfix_recrawl2023_20260702"),
    ("2023", "地产", "房地产", EV_ONLY, "mod2023_realestate_mr_policy_sensitive8_api_only_leak5_daily_c80_recrawl2023_20260702"),
    ("2024", "汽车", "汽车", EV_ONLY_MAIN, "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260701"),
    ("2024", "计算机", "计算机", EV_ONLY_MAIN, "mod2024_computer_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    ("2024", "医药", "医药生物", EV_ONLY_MAIN, "mod2024_medical_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    ("2024", "证券", "非银金融", EV_ONLY_MAIN, "mod2024_securities_mr_policy_sensitive8_api_only_leak5_daily_c20_step2_20260702"),
    ("2024", "交通", "交通运输", EV_ALL_MAIN, "mod2024_transport_mr_policy_highpolicy_filtered_all_leak5_daily_c20_step2_20260702"),
    ("2025", "汽车", "汽车", EV_TOP8, "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    ("2025", "计算机", "计算机", EV_TOP8, "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    ("2025", "医药", "医药生物", EV_TOP8, "mod2025_medical_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    ("2025", "证券", "非银金融", EV_TOP8, "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    ("2025", "交通", "交通运输", EV_TOP8, "mod2025_transport_mr_policy_top8_alljudge_usable_leak5_daily_c20_step2_20260701"),
    ("2025", "地产", "房地产", EV_TOP8, "mod2025_realestate_mr_policy_alljudge_usable_leak5_daily_c20_step2_20260702"),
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


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def ret_pct(ticker: str, start: str, end: str, weights: dict[str, float]) -> float:
    metrics = BacktestEngine(
        strategy=TargetWeightSeries(ts_code=ticker, weights=weights),
        universe=[ticker],
        start_date=start,
        end_date=end,
        starting_cash=1_000_000,
        costs=ETF_COSTS,
        slippage_bps=10,
        liquidate_at_end=True,
        forbid_limit_up_down=True,
    ).run().metrics
    return metrics["total_return"] * 100.0


def event_dates(path: Path, industry: str) -> list[str]:
    out = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("industry") == industry:
                out.add(str(event.get("pub_date"))[:10])
    return sorted(out)


def latest_event_on_or_before(dates: list[str], date: str) -> str | None:
    idx = bisect_right(dates, date) - 1
    return dates[idx] if idx >= 0 else None


def has_fresh_event(dates: list[str], date: str) -> bool:
    lo = (datetime.strptime(date, "%Y-%m-%d") - timedelta(days=FRESH_DAYS)).strftime("%Y-%m-%d")
    idx = bisect_right(dates, date) - 1
    return idx >= 0 and dates[idx] > lo


def latch_weights(rows: list[dict], events: list[str], mode: str) -> tuple[dict[str, float], dict[str, int]]:
    overlay = 0.0
    remaining = 0
    last_dir: str | None = None
    last_event: str | None = None
    last_abs_adj = 0.0
    out: dict[str, float] = {}
    stats = {"fires": 0, "passed": 0, "blocked_priced": 0, "blocked_state": 0}
    for row in rows:
        date = str(row["trade_date"])[:10]
        adj = float(row.get("policy_adj") or 0.0)
        direction = str(row.get("policy_direction") or "")
        already_priced = bool(row.get("policy_already_priced"))
        event = latest_event_on_or_before(events, date)
        is_fire = abs(adj) > 1e-9
        passes = False
        if is_fire:
            stats["fires"] += 1
            if already_priced:
                stats["blocked_priced"] += 1
            else:
                if mode == "baseline_no_priced":
                    passes = True
                else:
                    event_advanced = event is not None and event != last_event
                    direction_flip = last_dir is not None and direction and direction != last_dir
                    stronger = abs(adj) > last_abs_adj + STRENGTHEN_DELTA
                    fresh = has_fresh_event(events, date)
                    passes = event_advanced or direction_flip or stronger
                    if mode == "fresh_or_progress":
                        passes = passes or fresh
                    if not passes:
                        stats["blocked_state"] += 1
        if is_fire and passes:
            stats["passed"] += 1
            overlay = adj
            remaining = H
            last_dir = direction
            last_event = event
            last_abs_adj = abs(adj)
        elif remaining > 0:
            remaining -= 1
        else:
            overlay = 0.0
        out[date] = clip01(float(row.get("base_mr") or 0.0) + overlay)
    return out, stats


def main() -> int:
    modes = ("baseline_no_priced", "event_progress", "fresh_or_progress")
    by_year = {mode: {} for mode in modes}
    print(f"H={H}, fixed persisted MR base, latest5 rows only")
    print(f"{'year':<5} {'label':<6} {'mode':<19} {'edge':>8} {'fires':>5} {'pass':>5} {'priced':>6} {'state':>5}")
    for year, label, industry, evfile, rid in PANEL:
        rows = storage.docs().find("daily_decisions", {"decision_run_id": rid}, sort=[("trade_date", 1)])
        if not rows:
            raise RuntimeError(f"missing rows: {rid}")
        ticker = str(rows[0]["ticker"])
        dates = [str(r["trade_date"])[:10] for r in rows]
        start, end = dates[0], dates[-1]
        base = {str(r["trade_date"])[:10]: clip01(float(r.get("base_mr") or 0.0)) for r in rows}
        base_ret = ret_pct(ticker, start, end, base)
        events = event_dates(evfile, industry)
        for mode in modes:
            weights, stats = latch_weights(rows, events, mode)
            edge = ret_pct(ticker, start, end, weights) - base_ret
            by_year[mode].setdefault(year, []).append(edge)
            print(
                f"{year:<5} {label:<6} {mode:<19} {edge:+7.2f} "
                f"{stats['fires']:5d} {stats['passed']:5d} {stats['blocked_priced']:6d} {stats['blocked_state']:5d}"
            )
    print("\n=== basket means ===")
    print(f"{'year':<5} " + " ".join(f"{mode:>19}" for mode in modes))
    for year in ("2023", "2024", "2025"):
        vals = []
        for mode in modes:
            xs = by_year[mode].get(year, [])
            vals.append(sum(xs) / len(xs))
        print(f"{year:<5} " + " ".join(f"{v:+18.2f}" for v in vals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
