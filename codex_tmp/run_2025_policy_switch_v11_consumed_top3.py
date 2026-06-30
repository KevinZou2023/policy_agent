"""Run 2025 policy base-switch v1.1 with consumed-signal suppression.

This is an additive experiment over v1:

* reuses the same persisted judge rows from the leak5 runs;
* keeps long -> TREND, short -> CASH, default -> MEAN_REVERT, Hmax=10;
* suppresses long triggers whose judge rationale says the event is already
  digested / stale / missing a fresh acute catalyst;
* suppresses same-direction retriggers while already active when policy_state
  is ``reversed`` so a policy reversal cannot keep extending the Hmax window.
"""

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
from tradingagents.baseline.policy_base_switch import BaseSwitchConfig, materialize_switch_run
from tradingagents.baseline.runner import build_dates
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies


START = "2025-01-01"
END = "2025-12-31"
FREQ = "daily"
RUN_TAG = "top8_alljudge_usable_leak5_daily_c20_20260629"
OUT = ROOT / "codex_tmp" / "policy_switch_v11_consumed_2025_top3.json"

SECTORS = [
    ("汽车", "516110.SH", "auto"),
    ("计算机", "512720.SH", "computer"),
    ("非银金融", "512880.SH", "nonbank_finance"),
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


def old_run_id(slug: str) -> str:
    return f"mod2025_{slug}_mr_policy_{RUN_TAG}"


def v1_run_id(slug: str) -> str:
    return f"switch2025_{slug}_leak5_h10_trend_cash_all_20260629"


def v11_run_id(slug: str) -> str:
    return f"switch2025_{slug}_leak5_h10_trend_cash_consumed_v11_20260630"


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
        "trades": int(m["trade_count"]),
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


def series_from_run(rid: str) -> dict:
    rows = list(storage.docs().find("daily_decisions", {"decision_run_id": rid}))
    return {
        row["trade_date"]: float(row.get("target_position") or 0.0)
        for row in rows
        if row.get("target_position") is not None
    }


def target_turnover(weights: dict) -> float:
    prev = 0.0
    total = 0.0
    for date in sorted(weights):
        cur = float(weights[date])
        total += abs(cur - prev)
        prev = cur
    total += abs(prev)
    return round(total, 4)


def switch_summary(rows: list[dict]) -> dict:
    modes: dict[str, int] = {}
    suppress_reasons: dict[str, int] = {}
    for row in rows:
        mode = str(row.get("switch_mode") or "NA")
        modes[mode] = modes.get(mode, 0) + 1
        reason = row.get("switch_suppress_reason")
        if reason:
            suppress_reasons[str(reason)] = suppress_reasons.get(str(reason), 0) + 1
    return {
        "n": len(rows),
        "raw_fires": sum(1 for row in rows if row.get("switch_raw_fire")),
        "fires": sum(1 for row in rows if row.get("switch_fire")),
        "suppressed_fires": sum(1 for row in rows if row.get("switch_fire_suppressed")),
        "consumed_suppressed": sum(1 for row in rows if row.get("switch_consumed_signal")),
        "active_days": sum(1 for row in rows if row.get("switch_active")),
        "modes": modes,
        "suppress_reasons": suppress_reasons,
    }


def arm(label: str, ticker: str, weights: dict | None = None, *, buy_hold: bool = False) -> dict:
    out = metrics(ticker, weights, buy_hold=buy_hold)
    out["target_turnover"] = None if buy_hold else target_turnover(weights or {})
    out["label"] = label
    return out


def main() -> int:
    cfg = BaseSwitchConfig(
        start=START,
        end=END,
        frequency=FREQ,
        hmax=10,
        long_base=StrategyChoice.TREND,
        short_base=StrategyChoice.CASH,
        default_base=StrategyChoice.MEAN_REVERT,
        min_abs_adj=0.0,
        delay_days=0,
        suppress_consumed_signals=True,
        suppress_consumed_directions=("long",),
        suppress_retrigger_states=("reversed",),
    )
    expected = len(build_dates(START, END, frequency=FREQ))
    rows = []
    print("industry,ticker,old_run,v1_run,v11_run,old_n,v11_n,raw_fires,fires,suppressed,active_days")
    for label, ticker, slug in SECTORS:
        old_id = old_run_id(slug)
        v1_id = v1_run_id(slug)
        v11_id = v11_run_id(slug)
        old_n = len(list(storage.docs().find("daily_decisions", {"decision_run_id": old_id})))
        switch_rows = materialize_switch_run(
            old_run_id=old_id,
            new_run_id=v11_id,
            ticker=ticker,
            cfg=cfg,
            demo_only=True,
        )
        ss = switch_summary(switch_rows)
        print(
            f"{label},{ticker},{old_id},{v1_id},{v11_id},{old_n},{len(switch_rows)},"
            f"{ss['raw_fires']},{ss['fires']},{ss['suppressed_fires']},{ss['active_days']}"
        )
        fixed = fixed_strategy_series(ticker)
        old_weights = series_from_run(old_id)
        v1_weights = series_from_run(v1_id)
        v11_weights = series_from_run(v11_id)
        arms = {
            "MR": arm("MR", ticker, fixed[StrategyChoice.MEAN_REVERT]),
            "TREND": arm("TREND", ticker, fixed[StrategyChoice.TREND]),
            "old_pulse": arm("old_pulse", ticker, old_weights),
            "switch_v1": arm("switch_v1", ticker, v1_weights),
            "switch_v11": arm("switch_v11", ticker, v11_weights),
            "BH": arm("BH", ticker, buy_hold=True),
        }
        rows.append({
            "label": label,
            "ticker": ticker,
            "slug": slug,
            "old_run_id": old_id,
            "switch_v1_run_id": v1_id,
            "switch_v11_run_id": v11_id,
            "expected_decisions": expected,
            "old_decisions": old_n,
            "switch_v11": ss,
            "arms": arms,
        })

    arm_names = ["MR", "TREND", "old_pulse", "switch_v1", "switch_v11", "BH"]
    summary = {}
    for arm_name in arm_names:
        vals = [row["arms"][arm_name] for row in rows]
        summary[arm_name] = {
            "ret_avg": round(sum(v["ret"] for v in vals) / len(vals), 6),
            "sharpe_avg": round(sum(v["sharpe"] for v in vals) / len(vals), 6),
            "dd_avg": round(sum(v["dd"] for v in vals) / len(vals), 6),
            "trades_avg": round(sum(v["trades"] for v in vals) / len(vals), 6),
            "target_turnover_avg": None if arm_name == "BH" else round(
                sum(v["target_turnover"] for v in vals if v["target_turnover"] is not None) / len(vals), 6
            ),
        }

    result = {
        "start": START,
        "end": END,
        "frequency": FREQ,
        "config": {
            "hmax": cfg.hmax,
            "long_base": cfg.long_base.value,
            "short_base": cfg.short_base.value,
            "default_base": cfg.default_base.value,
            "min_abs_adj": cfg.min_abs_adj,
            "delay_days": cfg.delay_days,
            "suppress_consumed_signals": cfg.suppress_consumed_signals,
            "suppress_consumed_directions": list(cfg.suppress_consumed_directions),
            "suppress_retrigger_states": list(cfg.suppress_retrigger_states),
            "trigger": "policy_adj != 0 and policy_direction in {long, short}, then suppress consumed/reversed retriggers",
        },
        "summary": summary,
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nwrote {OUT}")
    print("\narm,ret_avg,sharpe_avg,dd_avg,trades_avg,target_turnover_avg")
    for name, val in summary.items():
        print(
            f"{name},{val['ret_avg']},{val['sharpe_avg']},{val['dd_avg']},"
            f"{val['trades_avg']},{val['target_turnover_avg']}"
        )
    print("\nindustry,arm,ret,sharpe,dd,trades,target_turnover,delta_vs_MR_pp,delta_vs_v1_pp")
    for row in rows:
        mr_ret = row["arms"]["MR"]["ret"]
        v1_ret = row["arms"]["switch_v1"]["ret"]
        for name, val in row["arms"].items():
            print(
                f"{row['label']},{name},{val['ret']},{val['sharpe']},{val['dd']},"
                f"{val['trades']},{val['target_turnover']},"
                f"{round(val['ret'] - mr_ret, 4)},{round(val['ret'] - v1_ret, 4)}"
            )
    print("\nindustry,raw_fires,fires,suppressed,consumed_suppressed,active_days,suppress_reasons")
    for row in rows:
        ss = row["switch_v11"]
        print(
            f"{row['label']},{ss['raw_fires']},{ss['fires']},{ss['suppressed_fires']},"
            f"{ss['consumed_suppressed']},{ss['active_days']},"
            f"{json.dumps(ss['suppress_reasons'], ensure_ascii=False)}"
        )
    return 0 if all(row["old_decisions"] >= expected and row["switch_v11"]["n"] >= expected for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
