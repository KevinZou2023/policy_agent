"""Run 2025 policy switch v1.1 using an AI consumed-signal judge.

The AI judge does not re-score policy direction. It only decides whether a
persisted long trigger is stale/digested enough that it should *not* open or
extend a 10-day TREND switch window.

Scope for this experiment is deliberately narrow: long triggers in
``policy_state == reversed``. That targets the nonbank-finance failure mode
without applying brittle text rules to every industry.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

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
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.dataflows.config import set_config
from tradingagents.llm_clients import create_llm_client


START = "2025-01-01"
END = "2025-12-31"
FREQ = "daily"
RUN_TAG = "top8_alljudge_usable_leak5_daily_c20_20260629"
OUT = ROOT / "codex_tmp" / "policy_switch_v11_ai_consumed_2025_top3.json"
AI_CACHE = ROOT / "codex_tmp" / "ai_consumed_judge_2025_top3_reversed_long.json"

SECTORS = [
    ("汽车", "516110.SH", "auto"),
    ("计算机", "512720.SH", "computer"),
    ("非银金融", "512880.SH", "nonbank_finance"),
]


class ConsumedSignalVerdict(BaseModel):
    suppress: bool = Field(
        description=(
            "是否应阻止这条政策触发开启/续命 10 个交易日 TREND 窗口。"
            "True=政策已经被消化、只是慢性背景、或没有新的急性催化；False=仍有新的明确交易窗口。"
        )
    )
    horizon: Literal["fresh_acute", "imminent_known_event", "digested", "slow_background", "unclear"] = Field(
        description="当前触发的时效类型。"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="对 suppress 判断的置信度。")
    reason: str = Field(description="一句中文理由，说明为什么保留或压制。")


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
    return f"switch2025_{slug}_leak5_h10_trend_cash_ai_consumed_v11_20260630"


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


def _candidate_rows(old_id: str) -> list[dict]:
    rows = list(storage.docs().find("daily_decisions", {"decision_run_id": old_id}, sort=[("trade_date", 1)]))
    out = []
    for row in rows:
        adj = float(row.get("policy_adj") or 0.0)
        direction = str(row.get("policy_direction") or "").lower()
        state = str(row.get("policy_state") or "")
        if adj > 0 and direction == "long" and state == "reversed":
            out.append(row)
    return out


def judge_consumed(llm, *, label: str, ticker: str, row: dict) -> ConsumedSignalVerdict:
    structured = bind_structured(llm, ConsumedSignalVerdict, "ConsumedPolicySignalJudge")
    if structured is None:
        return ConsumedSignalVerdict(
            suppress=False,
            horizon="unclear",
            confidence=0.0,
            reason="结构化输出不可用，默认保留触发。",
        )
    system = (
        "你是A股政策择时的二级判官。你不重新判断政策方向，也不预测未来行情；"
        "只判断一条已经被上游判为 long 的政策触发，在当前决策日是否还应该开启或续命一个最多10个交易日的TREND窗口。\n"
        "压制 suppress=True 的条件：政策已被市场/时间充分消化；公告或落地已过去，缺少新增量级/新时点/新约束；"
        "只是慢性制度背景或长期规划；只是同一主题的重复续命。\n"
        "保留 suppress=False 的条件：当天或近两三日有新的具体公告、明确量级、即将落地的未完成时间窗口，"
        "或对券商/行业有新的急性传导。\n"
        "只能使用给定字段和判官理由，不要引入外部新闻或未来价格。"
    )
    user = (
        f"行业：{label}\n"
        f"标的：{ticker}\n"
        f"决策日：{row.get('trade_date')}\n"
        f"policy_state：{row.get('policy_state')}\n"
        f"policy_adj：{row.get('policy_adj')}\n"
        f"policy_tradable：{row.get('policy_tradable')}\n"
        f"policy_conviction：{row.get('policy_conviction')}\n\n"
        f"上游政策判官理由：\n{row.get('policy_rationale') or ''}\n\n"
        "请判断：这条 long 触发是否已经消化/过期，因此不应该开启或续命10日TREND窗口？"
    )
    try:
        result = structured.invoke([
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ])
    except Exception as exc:  # noqa: BLE001
        return ConsumedSignalVerdict(
            suppress=False,
            horizon="unclear",
            confidence=0.0,
            reason=f"AI判官异常，默认保留触发：{exc}",
        )
    if isinstance(result, ConsumedSignalVerdict):
        return result
    return ConsumedSignalVerdict.model_validate(result)


def build_ai_suppressions() -> dict[str, dict[str, str]]:
    cache = _load_cache()
    llm = None
    suppressions: dict[str, dict[str, str]] = {}
    for label, ticker, slug in SECTORS:
        old_id = old_run_id(slug)
        suppressions[slug] = {}
        rows = _candidate_rows(old_id)
        if rows and llm is None:
            llm = _make_llm()
        for row in rows:
            key = f"{old_id}|{row.get('trade_date')}"
            if key not in cache:
                verdict = judge_consumed(llm, label=label, ticker=ticker, row=row)
                cache[key] = verdict.model_dump()
                _save_cache(cache)
            data = cache[key]
            if data.get("suppress"):
                reason = f"{data.get('horizon')}|conf={float(data.get('confidence') or 0):.2f}|{data.get('reason')}"
                suppressions[slug][str(row["trade_date"])] = reason
    return suppressions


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
            key = str(reason).split("|", 1)[0]
            suppress_reasons[key] = suppress_reasons.get(key, 0) + 1
    return {
        "n": len(rows),
        "raw_fires": sum(1 for row in rows if row.get("switch_raw_fire")),
        "fires": sum(1 for row in rows if row.get("switch_fire")),
        "suppressed_fires": sum(1 for row in rows if row.get("switch_fire_suppressed")),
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
    suppressions = build_ai_suppressions()
    expected = len(build_dates(START, END, frequency=FREQ))
    rows = []
    print("industry,ticker,old_run,v1_run,ai_v11_run,ai_suppressed_dates")
    for label, ticker, slug in SECTORS:
        old_id = old_run_id(slug)
        v1_id = v1_run_id(slug)
        ai_id = v11_run_id(slug)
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
            suppress_retrigger_states=(),
            suppress_date_reasons=suppressions.get(slug, {}),
            suppress_text_consumed_markers=False,
        )
        switch_rows = materialize_switch_run(
            old_run_id=old_id,
            new_run_id=ai_id,
            ticker=ticker,
            cfg=cfg,
            demo_only=True,
        )
        ss = switch_summary(switch_rows)
        print(f"{label},{ticker},{old_id},{v1_id},{ai_id},{len(suppressions.get(slug, {}))}")

        fixed = fixed_strategy_series(ticker)
        arms = {
            "MR": arm("MR", ticker, fixed[StrategyChoice.MEAN_REVERT]),
            "TREND": arm("TREND", ticker, fixed[StrategyChoice.TREND]),
            "old_pulse": arm("old_pulse", ticker, series_from_run(old_id)),
            "switch_v1": arm("switch_v1", ticker, series_from_run(v1_id)),
            "switch_ai_v11": arm("switch_ai_v11", ticker, series_from_run(ai_id)),
            "BH": arm("BH", ticker, buy_hold=True),
        }
        rows.append({
            "label": label,
            "ticker": ticker,
            "slug": slug,
            "old_run_id": old_id,
            "switch_v1_run_id": v1_id,
            "switch_ai_v11_run_id": ai_id,
            "switch_ai_v11": ss,
            "suppressions": suppressions.get(slug, {}),
            "arms": arms,
        })

    arm_names = ["MR", "TREND", "old_pulse", "switch_v1", "switch_ai_v11", "BH"]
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
        "ai_scope": "long triggers with policy_state == reversed",
        "ai_cache": str(AI_CACHE),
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
    print("\nindustry,raw_fires,fires,suppressed,active_days,suppress_reasons")
    for row in rows:
        ss = row["switch_ai_v11"]
        print(
            f"{row['label']},{ss['raw_fires']},{ss['fires']},{ss['suppressed_fires']},"
            f"{ss['active_days']},{json.dumps(ss['suppress_reasons'], ensure_ascii=False)}"
        )
    return 0 if all(row["switch_ai_v11"]["n"] >= expected for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
