"""Post-process policy judge rows into a stateful base-switch position series.

This module intentionally does not call an LLM. It reuses persisted policy judge
fields from ``daily_decisions`` and changes only the position construction layer:
policy events open a short-lived state window that selects a deterministic base.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from tradingagents import storage

from .runner import build_dates
from .schemas import ACTION_TO_RATING, BaselineAction, StrategyChoice
from .strategy_lib import compute_regime_features, load_closes, run_all_strategies


@dataclass(frozen=True)
class BaseSwitchConfig:
    start: str
    end: str
    frequency: str = "daily"
    hmax: int = 10
    long_base: StrategyChoice = StrategyChoice.TREND
    short_base: StrategyChoice = StrategyChoice.CASH
    default_base: StrategyChoice = StrategyChoice.MEAN_REVERT
    min_abs_adj: float = 0.0
    delay_days: int = 0
    suppress_consumed_signals: bool = False
    suppress_consumed_directions: tuple[str, ...] = ("long",)
    suppress_retrigger_states: tuple[str, ...] = ()
    suppress_date_reasons: dict[str, str] = field(default_factory=dict)
    suppress_text_consumed_markers: bool = True


_CONSUMED_TEXT_MARKERS: tuple[tuple[str, str], ...] = (
    ("已消化", "text:已消化"),
    ("充分消化", "text:充分消化"),
    ("市场充分消化", "text:市场充分消化"),
    ("市场已有消化", "text:市场已有消化"),
    ("急性窗口已过", "text:急性窗口已过"),
    ("窗口已过", "text:窗口已过"),
    ("即时冲击已", "text:即时冲击已过/已消化"),
    ("边际冲击减弱", "text:边际冲击减弱"),
    ("边际动能衰减", "text:边际动能衰减"),
    ("缺乏新的急性催化", "text:缺乏新的急性催化"),
    ("缺少新的急性催化", "text:缺少新的急性催化"),
    ("缺乏新催化", "text:缺乏新催化"),
    ("缺乏新的边际", "text:缺乏新的边际变化"),
    ("缺乏新的边际变化", "text:缺乏新的边际变化"),
    ("不再构成突发冲击", "text:不再构成突发冲击"),
    ("非急性交易窗口", "text:非急性交易窗口"),
    ("慢性支持背景", "text:慢性支持背景"),
    ("已知日程", "text:已知日程"),
)


def _action_from_position(pos: float) -> BaselineAction:
    if pos >= 0.55:
        return BaselineAction.BUY
    if pos <= 0.2:
        return BaselineAction.SELL
    return BaselineAction.HOLD


def _choice_for_mode(mode: str, cfg: BaseSwitchConfig) -> StrategyChoice:
    if mode == "TREND":
        return cfg.long_base
    if mode == "DERISK":
        return cfg.short_base
    return cfg.default_base


def _trigger_from_row(row: dict | None, cfg: BaseSwitchConfig) -> tuple[bool, str, float]:
    if not row:
        return False, "neutral", 0.0
    adj = float(row.get("policy_adj") or 0.0)
    direction = str(row.get("policy_direction") or "neutral").lower()
    if direction not in {"long", "short"}:
        return False, direction, adj
    if abs(adj) <= max(0.0, cfg.min_abs_adj):
        return False, direction, adj
    return True, direction, adj


def _consumed_signal_reason(row: dict | None, direction: str, cfg: BaseSwitchConfig) -> str | None:
    """Return a reason when a judge rationale says the event is already stale."""

    if not cfg.suppress_consumed_signals or not row:
        return None
    if direction not in set(cfg.suppress_consumed_directions):
        return None
    date_reason = cfg.suppress_date_reasons.get(str(row.get("trade_date") or ""))
    if date_reason:
        return f"ai:{date_reason}"
    if not cfg.suppress_text_consumed_markers:
        return None
    text = str(row.get("policy_rationale") or "")
    if not text:
        return None
    for marker, reason in _CONSUMED_TEXT_MARKERS:
        if marker in text:
            return reason
    return None


def _retrigger_suppression_reason(
    row: dict | None,
    *,
    mode: str,
    current_trigger_direction: str,
    fire_direction: str,
    cfg: BaseSwitchConfig,
) -> str | None:
    """Return a reason when an active same-direction state should not extend Hmax."""

    if not row or mode == "MR" or not cfg.suppress_retrigger_states:
        return None
    if fire_direction != current_trigger_direction:
        return None
    state = str(row.get("policy_state") or "")
    if state in set(cfg.suppress_retrigger_states):
        return f"active same-direction {state} retrigger"
    return None


def build_switch_series(ticker: str, judge_rows: Iterable[dict], cfg: BaseSwitchConfig) -> list[dict]:
    """Build daily target positions from persisted judge rows.

    The state machine is PIT-safe: on each date it uses closes up to that date
    and policy fields already stored for that date. ``delay_days`` can defer a
    trigger by trading days, but defaults to same-day to match old ablations.
    """

    dates = build_dates(cfg.start, cfg.end, frequency=cfg.frequency)
    span_days = (datetime.strptime(cfg.end, "%Y-%m-%d") - datetime.strptime(cfg.start, "%Y-%m-%d")).days
    all_closes = load_closes(ticker, cfg.end, calendar_lookback_days=span_days + 260)
    rows_by_date = {str(row["trade_date"]): row for row in judge_rows if row.get("trade_date")}

    mode = "MR"
    entry_idx: int | None = None
    trigger_date: str | None = None
    trigger_direction = "neutral"
    trigger_adj = 0.0
    delayed: dict[int, tuple[str, str, float, dict]] = {}
    out: list[dict] = []

    for idx, date in enumerate(dates):
        row = rows_by_date.get(date)
        fire, direction, adj = _trigger_from_row(row, cfg)
        raw_fire = fire
        consumed_reason = _consumed_signal_reason(row, direction, cfg) if raw_fire else None
        suppress_reason = consumed_reason
        if raw_fire and suppress_reason is None:
            suppress_reason = _retrigger_suppression_reason(
                row,
                mode=mode,
                current_trigger_direction=trigger_direction,
                fire_direction=direction,
                cfg=cfg,
            )
        if suppress_reason is not None:
            fire = False
        delayed_fire = None
        if fire:
            if cfg.delay_days <= 0:
                delayed_fire = (date, direction, adj, row or {})
            else:
                delayed[idx + cfg.delay_days] = (date, direction, adj, row or {})
        if idx in delayed:
            delayed_fire = delayed.pop(idx)

        fired_today = False
        if delayed_fire is not None:
            source_date, fire_direction, fire_adj, _source_row = delayed_fire
            if fire_direction == "long":
                mode = "TREND"
            elif fire_direction == "short":
                mode = "DERISK"
            entry_idx = idx
            trigger_date = source_date
            trigger_direction = fire_direction
            trigger_adj = fire_adj
            fired_today = True

        if mode != "MR" and entry_idx is not None and idx - entry_idx > cfg.hmax:
            mode = "MR"
            entry_idx = None
            trigger_date = None
            trigger_direction = "neutral"
            trigger_adj = 0.0

        sub = [(dt, close) for dt, close in all_closes if dt <= date]
        features = compute_regime_features(sub)
        candidates = run_all_strategies(sub, features)
        selected_choice = _choice_for_mode(mode, cfg)
        selected = candidates.get(selected_choice) or candidates[StrategyChoice.CASH]
        target = float(selected.target_position)
        action = _action_from_position(target)
        active_age = idx - entry_idx if entry_idx is not None else None

        out.append({
            "ticker": ticker,
            "trade_date": date,
            "target_position": target,
            "rating": ACTION_TO_RATING[action.value],
            "action": action.value,
            "confidence": abs(trigger_adj) if mode != "MR" else 0.0,
            "reasoning": (
                f"[policy base switch] mode={mode}, selected={selected_choice.value}, "
                f"trigger_date={trigger_date}, age={active_age}, source_adj={trigger_adj:+.4f}. "
                f"{selected.rationale}"
            ),
            "switch_mode": mode,
            "switch_selected_base": selected_choice.value,
            "switch_active": mode != "MR",
            "switch_fire": fired_today,
            "switch_trigger_date": trigger_date,
            "switch_trigger_direction": trigger_direction,
            "switch_trigger_adj": trigger_adj,
            "switch_age": active_age,
            "switch_hmax": cfg.hmax,
            "switch_min_abs_adj": cfg.min_abs_adj,
            "switch_delay_days": cfg.delay_days,
            "switch_raw_fire": raw_fire,
            "switch_fire_suppressed": bool(raw_fire and not fire),
            "switch_suppress_reason": suppress_reason,
            "switch_consumed_signal": consumed_reason is not None,
            "switch_consumed_reason": consumed_reason,
            "switch_suppress_consumed_signals": cfg.suppress_consumed_signals,
            "switch_suppress_consumed_directions": list(cfg.suppress_consumed_directions),
            "switch_suppress_retrigger_states": list(cfg.suppress_retrigger_states),
            "policy_adj": float(row.get("policy_adj") or 0.0) if row else 0.0,
            "policy_direction": row.get("policy_direction") if row else None,
            "policy_tradable": row.get("policy_tradable") if row else None,
            "policy_conviction": row.get("policy_conviction") if row else None,
            "policy_state": row.get("policy_state") if row else None,
            "policy_rationale": row.get("policy_rationale") if row else None,
            "candidates": {k.value: v.target_position for k, v in candidates.items()},
        })
    return out


def materialize_switch_run(
    *,
    old_run_id: str,
    new_run_id: str,
    ticker: str,
    cfg: BaseSwitchConfig,
    demo_only: bool = True,
) -> list[dict]:
    """Read an old judge run and persist the derived switch run."""

    docs = storage.docs()
    old_rows = list(docs.find("daily_decisions", {"decision_run_id": old_run_id}))
    rows = build_switch_series(ticker, old_rows, cfg)
    for row in rows:
        body = dict(row)
        body.update({
            "_id": f"{new_run_id}|{ticker}|{row['trade_date']}",
            "decision_run_id": new_run_id,
            "task_id": new_run_id,
            "source": "policy_base_switch",
            "source_decision_run_id": old_run_id,
            "demo_only": demo_only,
        })
        if docs.get("daily_decisions", body["_id"]) is None:
            docs.insert("daily_decisions", body)
        else:
            docs.update("daily_decisions", body["_id"], body)
    return rows
