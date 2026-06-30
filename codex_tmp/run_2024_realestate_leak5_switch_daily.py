"""Evaluate 2024 real-estate filtered leak5 daily run with policy switch v1."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tradingagents  # noqa: F401
from pydantic import BaseModel, Field

from tradingagents import storage
from tradingagents.agents.utils.structured import bind_structured
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.config import BaselineConfig
from tradingagents.baseline.policy_base_switch import BaseSwitchConfig, materialize_switch_run
from tradingagents.baseline.runner import build_dates
from tradingagents.baseline.schemas import StrategyChoice
from tradingagents.baseline.strategy_lib import compute_regime_features, load_closes, run_all_strategies
from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client


OLD_RUN_ID = os.getenv("SWITCH_OLD_RUN_ID", "mod2024_realestate_mr_policy_sensitive8_api_only_leak5_daily_c20_20260630")
TICKER = os.getenv("SWITCH_TICKER", "512200.SH")
LABEL = os.getenv("SWITCH_LABEL", "房地产")
START = "2024-01-02"
END = "2024-12-31"
RUN_SUFFIX = "20260630"
SLUG = os.getenv("SWITCH_SLUG", "realestate")
OUT = ROOT / "codex_tmp" / f"policy_switch_{SLUG}_2024_filtered_only_leak5_daily.json"
AI_CACHE = ROOT / "codex_tmp" / f"ai_consumed_judge_2024_{SLUG}_leak5_reversed_long.json"


class ConsumedSignalVerdict(BaseModel):
    suppress: bool = Field(description="是否应阻止这条 long 触发开启/续命 10 个交易日 TREND 窗口。")
    horizon: str = Field(description="fresh_acute/imminent_known_event/digested/slow_background/unclear")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"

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


def _parse_date(value: str) -> datetime:
    return datetime.strptime(str(value), "%Y-%m-%d")


def _make_llm():
    set_config(DEFAULT_CONFIG)
    cfg = BaselineConfig()
    return create_llm_client(
        provider=cfg.llm_provider,
        model=cfg.trader_model,
        base_url=cfg.backend_url,
    ).get_llm()


def _load_cache() -> dict:
    if AI_CACHE.exists():
        return json.loads(AI_CACHE.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    AI_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def candidate_rows() -> list[dict]:
    rows = list(storage.docs().find("daily_decisions", {"decision_run_id": OLD_RUN_ID}, sort=[("trade_date", 1)]))
    return [
        row for row in rows
        if float(row.get("policy_adj") or 0.0) > 0
        and str(row.get("policy_direction") or "").lower() == "long"
        and str(row.get("policy_state") or "") == "reversed"
    ]


def judge_consumed(llm, row: dict) -> ConsumedSignalVerdict:
    structured = bind_structured(llm, ConsumedSignalVerdict, "ConsumedPolicySignalJudge2024RealEstateLeak5")
    if structured is None:
        return ConsumedSignalVerdict(suppress=False, horizon="unclear", confidence=0.0, reason="结构化输出不可用")
    system = (
        "你是A股政策择时的二级判官。只判断一条已经被上游判为 long 的政策触发，"
        "在当前决策日是否还应该开启或续命一个最多10个交易日的TREND窗口。"
        "若政策已被市场/时间充分消化、只是慢性背景或重复续命，则 suppress=True；"
        "若有新的具体公告、明确量级、即将落地窗口或急性传导，则 suppress=False。"
        "只能使用给定字段和判官理由，不要引入外部新闻或未来价格。"
    )
    user = (
        f"行业：{LABEL}\n标的：{TICKER}\n决策日：{row.get('trade_date')}\n"
        f"policy_state：{row.get('policy_state')}\npolicy_adj：{row.get('policy_adj')}\n"
        f"policy_tradable：{row.get('policy_tradable')}\npolicy_conviction：{row.get('policy_conviction')}\n\n"
        f"上游政策判官理由：\n{row.get('policy_rationale') or ''}\n\n"
        "请判断是否应压制这条 long 触发。"
    )
    result = structured.invoke([{"role": "system", "content": system}, {"role": "user", "content": user}])
    if isinstance(result, ConsumedSignalVerdict):
        return result
    return ConsumedSignalVerdict.model_validate(result)


def build_ai_suppressions() -> dict[str, str]:
    rows = candidate_rows()
    cache = _load_cache()
    suppressions: dict[str, str] = {}
    llm = _make_llm() if rows else None
    for row in rows:
        key = f"{OLD_RUN_ID}|{row.get('trade_date')}"
        if key not in cache:
            verdict = judge_consumed(llm, row)
            cache[key] = verdict.model_dump()
            _save_cache(cache)
        data = cache[key]
        if data.get("suppress"):
            suppressions[str(row["trade_date"])] = (
                f"{data.get('horizon')}|conf={float(data.get('confidence') or 0):.2f}|{data.get('reason')}"
            )
    return suppressions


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
        "trades": int(m["trade_count"]),
    }


def fixed_strategy_series() -> dict[StrategyChoice, dict]:
    dates = build_dates(START, END, frequency="daily")
    span_days = (_parse_date(END) - _parse_date(START)).days
    all_closes = load_closes(TICKER, END, calendar_lookback_days=span_days + 260)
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
    return {
        row["trade_date"]: float(row.get("target_position") or 0.0)
        for row in storage.docs().find("daily_decisions", {"decision_run_id": rid})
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
    return {
        "n": len(rows),
        "raw_fires": sum(1 for row in rows if row.get("switch_raw_fire")),
        "fires": sum(1 for row in rows if row.get("switch_fire")),
        "suppressed_fires": sum(1 for row in rows if row.get("switch_fire_suppressed")),
        "active_days": sum(1 for row in rows if row.get("switch_active")),
        "modes": {mode: sum(1 for row in rows if row.get("switch_mode") == mode) for mode in ("MR", "TREND", "DERISK")},
    }


def arm(label: str, weights: dict | None = None, *, buy_hold: bool = False) -> dict:
    out = metrics(weights, buy_hold=buy_hold)
    out["target_turnover"] = None if buy_hold else target_turnover(weights or {})
    out["label"] = label
    return out


def main() -> int:
    old_rows = list(storage.docs().find("daily_decisions", {"decision_run_id": OLD_RUN_ID}))
    if len(old_rows) != 242:
        print(f"incomplete old run: {len(old_rows)} rows", file=sys.stderr)
        return 2

    v1_id = f"switch2024_{SLUG}_filtered_only_leak5_h10_trend_cash_v1_{RUN_SUFFIX}"
    ai_id = f"switch2024_{SLUG}_filtered_only_leak5_h10_trend_cash_ai_consumed_{RUN_SUFFIX}"

    v1_cfg = BaseSwitchConfig(start=START, end=END, frequency="daily", hmax=10)
    v1_rows = materialize_switch_run(old_run_id=OLD_RUN_ID, new_run_id=v1_id, ticker=TICKER, cfg=v1_cfg, demo_only=True)

    suppressions = build_ai_suppressions()
    ai_cfg = BaseSwitchConfig(
        start=START,
        end=END,
        frequency="daily",
        hmax=10,
        suppress_consumed_signals=True,
        suppress_consumed_directions=("long",),
        suppress_date_reasons=suppressions,
        suppress_text_consumed_markers=False,
    )
    ai_rows = materialize_switch_run(old_run_id=OLD_RUN_ID, new_run_id=ai_id, ticker=TICKER, cfg=ai_cfg, demo_only=True)

    fixed = fixed_strategy_series()
    arms = {
        "MR": arm("MR", fixed[StrategyChoice.MEAN_REVERT]),
        "TREND": arm("TREND", fixed[StrategyChoice.TREND]),
        "old_pulse": arm("old_pulse", series_from_run(OLD_RUN_ID)),
        "switch_v1": arm("switch_v1", series_from_run(v1_id)),
        "switch_ai": arm("switch_ai", series_from_run(ai_id)),
        "BH": arm("BH", buy_hold=True),
    }
    result = {
        "label": LABEL,
        "ticker": TICKER,
        "events": str(ROOT / "codex_tmp" / "sensitive8_api_filter" / "policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"),
        "old_run_id": OLD_RUN_ID,
        "switch_v1_run_id": v1_id,
        "switch_ai_run_id": ai_id,
        "ai_scope": "long triggers with policy_state == reversed",
        "ai_suppressed_dates": suppressions,
        "old_run_nonzero_policy_adj": sum(1 for row in old_rows if abs(float(row.get("policy_adj") or 0.0)) > 1e-12),
        "old_run_long_fires": sum(1 for row in old_rows if float(row.get("policy_adj") or 0.0) > 0 and str(row.get("policy_direction") or "").lower() == "long"),
        "policy_state_counts": {
            state: sum(1 for row in old_rows if row.get("policy_state") == state)
            for state in sorted({str(row.get("policy_state")) for row in old_rows})
        },
        "switch_v1": switch_summary(v1_rows),
        "switch_ai": switch_summary(ai_rows),
        "arms": arms,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {OUT}")
    print("arm,ret,sharpe,dd,trades,target_turnover,delta_vs_MR_pp,delta_vs_v1_pp")
    mr_ret = arms["MR"]["ret"]
    v1_ret = arms["switch_v1"]["ret"]
    for name, val in arms.items():
        print(
            f"{name},{val['ret']},{val['sharpe']},{val['dd']},{val['trades']},{val['target_turnover']},"
            f"{round(val['ret'] - mr_ret, 4)},{round(val['ret'] - v1_ret, 4)}"
        )
    print("switch,raw_fires,fires,suppressed,active_days,modes")
    for name, summary in (("v1", result["switch_v1"]), ("ai", result["switch_ai"])):
        print(
            f"{name},{summary['raw_fires']},{summary['fires']},{summary['suppressed_fires']},"
            f"{summary['active_days']},{json.dumps(summary['modes'], ensure_ascii=False)}"
        )
    print(f"old_nonzero={result['old_run_nonzero_policy_adj']} old_long_fires={result['old_run_long_fires']} ai_suppressed={len(suppressions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
