"""Run 2024 weekly policy switch with AI consumed-signal suppression.

Uses existing persisted ``mod_<slug>_policy_v1`` judge rows. The AI consumed
judge is scoped to long triggers in ``policy_state == reversed`` and decides
only whether the trigger should be suppressed for the stateful TREND window.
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
from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client


START = "2024-01-01"
END = "2024-12-31"
FREQ = "weekly"
OUT = ROOT / "codex_tmp" / "policy_switch_ai_consumed_2024_weekly.json"
AI_CACHE = ROOT / "codex_tmp" / "ai_consumed_judge_2024_weekly_reversed_long.json"

SECTORS = [
    ("煤炭", "515220.SH", "coal"),
    ("有色", "512400.SH", "metal"),
    ("房地产", "512200.SH", "realestate"),
    ("传媒", "512980.SH", "media"),
    ("医药", "512010.SH", "medical"),
    ("半导体", "512480.SH", "semi"),
    ("白酒", "512690.SH", "liquor"),
    ("计算机", "512720.SH", "computer"),
    ("新能源车", "515030.SH", "newenergy"),
]


class ConsumedSignalVerdict(BaseModel):
    suppress: bool = Field(description="是否应阻止这条 long 触发开启/续命 10 周 TREND 窗口。")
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
    return f"mod_{slug}_policy_v1"


def switch_v1_run_id(slug: str) -> str:
    return f"switch2024_{slug}_policy_v1_h10_trend_cash_weekly_20260630"


def switch_ai_run_id(slug: str) -> str:
    return f"switch2024_{slug}_policy_v1_h10_trend_cash_ai_consumed_weekly_20260630"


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
    structured = bind_structured(llm, ConsumedSignalVerdict, "ConsumedPolicySignalJudge2024")
    if structured is None:
        return ConsumedSignalVerdict(
            suppress=False,
            horizon="unclear",
            confidence=0.0,
            reason="结构化输出不可用，默认保留触发。",
        )
    system = (
        "你是A股政策择时的二级判官。你不重新判断政策方向，也不预测未来行情；"
        "只判断一条已经被上游判为 long 的政策触发，在当前决策日是否还应该开启或续命一个最多10周的TREND窗口。\n"
        "压制 suppress=True 的条件：政策已被市场/时间充分消化；公告或落地已过去，缺少新增量级/新时点/新约束；"
        "只是慢性制度背景或长期规划；只是同一主题的重复续命。\n"
        "保留 suppress=False 的条件：本周有新的具体公告、明确量级、即将落地的未完成时间窗口，或对行业有新的急性传导。\n"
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
        "请判断：这条 long 触发是否已经消化/过期，因此不应该开启或续命10周TREND窗口？"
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
        rows = _candidate_rows(old_id)
        suppressions[slug] = {}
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
    reasons: dict[str, int] = {}
    modes: dict[str, int] = {}
    for row in rows:
        mode = str(row.get("switch_mode") or "NA")
        modes[mode] = modes.get(mode, 0) + 1
        reason = row.get("switch_suppress_reason")
        if reason:
            key = str(reason).split("|", 1)[0]
            reasons[key] = reasons.get(key, 0) + 1
    return {
        "n": len(rows),
        "raw_fires": sum(1 for row in rows if row.get("switch_raw_fire")),
        "fires": sum(1 for row in rows if row.get("switch_fire")),
        "suppressed_fires": sum(1 for row in rows if row.get("switch_fire_suppressed")),
        "active_days": sum(1 for row in rows if row.get("switch_active")),
        "modes": modes,
        "suppress_reasons": reasons,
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
    print("industry,ticker,old_run,v1_run,ai_run,old_n,ai_suppressed_dates")
    for label, ticker, slug in SECTORS:
        old_id = old_run_id(slug)
        old_n = len(list(storage.docs().find("daily_decisions", {"decision_run_id": old_id})))
        if old_n < expected:
            print(f"{label},{ticker},{old_id},SKIP,SKIP,{old_n},missing")
            continue
        v1_id = switch_v1_run_id(slug)
        ai_id = switch_ai_run_id(slug)
        base_cfg = BaseSwitchConfig(
            start=START,
            end=END,
            frequency=FREQ,
            hmax=10,
            long_base=StrategyChoice.TREND,
            short_base=StrategyChoice.CASH,
            default_base=StrategyChoice.MEAN_REVERT,
            min_abs_adj=0.0,
            delay_days=0,
        )
        v1_rows = materialize_switch_run(
            old_run_id=old_id,
            new_run_id=v1_id,
            ticker=ticker,
            cfg=base_cfg,
            demo_only=True,
        )
        ai_cfg = BaseSwitchConfig(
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
            suppress_date_reasons=suppressions.get(slug, {}),
            suppress_text_consumed_markers=False,
        )
        ai_rows = materialize_switch_run(
            old_run_id=old_id,
            new_run_id=ai_id,
            ticker=ticker,
            cfg=ai_cfg,
            demo_only=True,
        )
        print(f"{label},{ticker},{old_id},{v1_id},{ai_id},{old_n},{len(suppressions.get(slug, {}))}")
        fixed = fixed_strategy_series(ticker)
        arms = {
            "MR": arm("MR", ticker, fixed[StrategyChoice.MEAN_REVERT]),
            "TREND": arm("TREND", ticker, fixed[StrategyChoice.TREND]),
            "old_pulse": arm("old_pulse", ticker, series_from_run(old_id)),
            "switch_v1": arm("switch_v1", ticker, series_from_run(v1_id)),
            "switch_ai": arm("switch_ai", ticker, series_from_run(ai_id)),
            "BH": arm("BH", ticker, buy_hold=True),
        }
        rows.append({
            "label": label,
            "ticker": ticker,
            "slug": slug,
            "old_run_id": old_id,
            "switch_v1_run_id": v1_id,
            "switch_ai_run_id": ai_id,
            "switch_v1": switch_summary(v1_rows),
            "switch_ai": switch_summary(ai_rows),
            "suppressions": suppressions.get(slug, {}),
            "arms": arms,
        })

    arm_names = ["MR", "TREND", "old_pulse", "switch_v1", "switch_ai", "BH"]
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
    print("\nindustry,raw_fires_v1,fires_v1,raw_fires_ai,fires_ai,suppressed,active_ai,reasons")
    for row in rows:
        v1 = row["switch_v1"]
        ai = row["switch_ai"]
        print(
            f"{row['label']},{v1['raw_fires']},{v1['fires']},{ai['raw_fires']},{ai['fires']},"
            f"{ai['suppressed_fires']},{ai['active_days']},"
            f"{json.dumps(ai['suppress_reasons'], ensure_ascii=False)}"
        )
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
