"""Data adapters for the differentiable PolicyGate training path."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


NUMERIC_MARKET_FIELDS = (
    "sector_return_7d",
    "sector_return_20d",
    "relative_return_7d",
    "relative_return_20d",
    "volatility_20d",
    "drawdown",
)
BOOLEAN_MARKET_FIELDS = ("above_ma20",)
MARKET_FEATURE_SIZE = 2 * (len(NUMERIC_MARKET_FIELDS) + len(BOOLEAN_MARKET_FIELDS))

GATE_ENCODER_SYSTEM_PROMPT = (
    "Encode the point-in-time policy information for an A-share sector ETF. "
    "Compare the current policy with the supplied earlier same-sector policies. "
    "Do not output a trading decision or JSON; return a useful internal representation."
)

DEFAULT_INDUSTRY_TO_SECTOR = {
    "汽车": "auto",
    "计算机": "computer",
    "医药生物": "medical",
    "非银金融": "securities",
    "交通运输": "transport",
    "房地产": "realestate",
    "电子": "semiconductor",
    "电力设备": "power_equipment",
    "国防军工": "military",
}


def read_gate_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _record(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("record") or {}


def _meta_value(row: dict[str, Any], name: str, *aliases: str) -> str:
    meta = row.get("meta") or {}
    record = _record(row)
    for key in (name, *aliases):
        value = meta.get(key, record.get(key))
        if value is not None:
            return str(value)
    return ""


def row_date(row: dict[str, Any]) -> str:
    return _meta_value(row, "date", "trade_date")[:10]


def row_sector(row: dict[str, Any]) -> str:
    return _meta_value(row, "sector", "policy_industry")


def row_ticker(row: dict[str, Any]) -> str:
    return _meta_value(row, "ticker", "etf")


def row_base(row: dict[str, Any]) -> str:
    return _meta_value(row, "base", "base_name") or "MR"


def _policy_summary(record: dict[str, Any]) -> str:
    return str(record.get("policy_summary") or record.get("policy_brief") or "").strip()


def _is_distinct_event(record: dict[str, Any], previous_summary: str) -> bool:
    if record.get("policy_new_event_ids"):
        return True
    update_type = str(record.get("policy_update_type") or "").strip().lower()
    if update_type in {"new_policy", "material_update", "implementation_followup"}:
        return True
    summary = _policy_summary(record)
    return bool(summary and summary != previous_summary and abs(_finite(record.get("policy_adj"))) > 1e-12)


def build_recent_history_lookup(
    rows: Iterable[dict[str, Any]], *, max_history: int = 5
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Build a strict prior-date same-sector history ledger.

    Rows are often replicated across base strategies.  The ledger first
    deduplicates them by sector/ticker/date, then attaches history before adding
    the current day's event, so a sample can never retrieve itself or the future.
    """

    if max_history < 0:
        raise ValueError("max_history must be non-negative")
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row_sector(row), row_ticker(row), row_date(row))
        unique.setdefault(key, row)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (sector, ticker, _), row in unique.items():
        grouped[(sector, ticker)].append(row)

    lookup: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for (sector, ticker), group in grouped.items():
        ledger: list[dict[str, Any]] = []
        previous_summary = ""
        for row in sorted(group, key=row_date):
            day = row_date(row)
            lookup[(sector, ticker, day)] = [dict(item) for item in ledger[-max_history:]]
            record = _record(row)
            summary = _policy_summary(record)
            if _is_distinct_event(record, previous_summary):
                ledger.append(
                    {
                        "date": day,
                        "summary": summary,
                        "direction": record.get("policy_direction") or record.get("direction"),
                        "expected_horizon": record.get("policy_expected_horizon")
                        or record.get("expected_horizon"),
                    }
                )
                previous_summary = summary
    return lookup


def read_policy_event_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return read_gate_jsonl(path)


def build_event_history_lookup(
    rows: Iterable[dict[str, Any]],
    events: Iterable[dict[str, Any]],
    *,
    max_history: int = 5,
    industry_to_sector: dict[str, str] | None = None,
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Attach the latest raw policy events strictly before each decision day.

    This is preferred over the legacy summary-change fallback because it uses
    actual event identities rather than one daily LLM verdict per ETF.
    """

    if max_history < 0:
        raise ValueError("max_history must be non-negative")
    mapping = industry_to_sector or DEFAULT_INDUSTRY_TO_SECTOR
    events_by_sector: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    for event in events:
        event_id = str(event.get("event_id") or "")
        if event_id and event_id in seen_ids:
            continue
        if event_id:
            seen_ids.add(event_id)
        industry = str(event.get("industry") or "")
        sector = mapping.get(industry, industry)
        day = str(event.get("pub_date") or "")[:10]
        if not sector or not day:
            continue
        evidence = event.get("evidence") or []
        if isinstance(evidence, str):
            evidence = [evidence]
        summary = "；".join(str(item).strip() for item in evidence[:2] if str(item).strip())
        events_by_sector[sector].append(
            {
                "event_id": event_id,
                "date": day,
                "source": event.get("source"),
                "summary": summary or event.get("theme") or event.get("tool_type") or "",
                "direction": event.get("direction"),
                "expected_horizon": event.get("period"),
                "theme": event.get("theme"),
                "tool_type": event.get("tool_type"),
                "strength": event.get("strength"),
            }
        )
    for sector_events in events_by_sector.values():
        sector_events.sort(key=lambda item: (item["date"], item["event_id"]))

    unique_rows = {
        (row_sector(row), row_ticker(row), row_date(row)) for row in rows
    }
    lookup: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for sector, ticker, day in sorted(unique_rows):
        prior = [event for event in events_by_sector.get(sector, []) if event["date"] < day]
        lookup[(sector, ticker, day)] = [dict(item) for item in prior[-max_history:]]
    return lookup


def build_gate_encoder_messages(
    record: dict[str, Any], recent_history: Sequence[dict[str, Any]]
) -> list[dict[str, str]]:
    """Create a gate input that excludes precomputed admission answers."""

    payload = {
        "date": record.get("date") or record.get("trade_date"),
        "sector": record.get("sector") or record.get("policy_industry"),
        "etf": record.get("etf") or record.get("ticker"),
        "base_strategy": record.get("base") or record.get("base_name") or "MR",
        "current_policy": {
            "summary": _policy_summary(record),
            "direction": record.get("policy_direction") or record.get("direction"),
            "tradability": record.get("policy_tradable", record.get("tradability")),
            "conviction": record.get("policy_conviction", record.get("conviction")),
            "expected_horizon": record.get("policy_expected_horizon")
            or record.get("expected_horizon"),
            "rationale": record.get("policy_rationale") or record.get("rationale") or "",
        },
        "recent_same_sector_policies": list(recent_history),
    }
    return [
        {"role": "system", "content": GATE_ENCODER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]


def raw_market_features(record: dict[str, Any]) -> list[float]:
    values: list[float] = []
    missing: list[float] = []
    aliases = {"drawdown": "regime_drawdown", "above_ma20": "regime_above_ma20"}
    for field in NUMERIC_MARKET_FIELDS:
        raw = record.get(field, record.get(aliases.get(field, "")))
        values.append(_finite(raw))
        missing.append(float(raw is None))
    for field in BOOLEAN_MARKET_FIELDS:
        raw = record.get(field, record.get(aliases.get(field, "")))
        values.append(float(bool(raw)) if raw is not None else 0.0)
        missing.append(float(raw is None))
    return values + missing


@dataclass(frozen=True)
class MarketFeatureStats:
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def to_dict(self) -> dict[str, list[float]]:
        return {key: list(value) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MarketFeatureStats":
        return cls(tuple(value["mean"]), tuple(value["std"]))


def fit_market_feature_stats(rows: Iterable[dict[str, Any]]) -> MarketFeatureStats:
    matrix = [raw_market_features(_record(row)) for row in rows]
    if not matrix:
        raise ValueError("cannot fit market feature statistics on zero rows")
    columns = list(zip(*matrix))
    mean = [sum(column) / len(column) for column in columns]
    std = []
    for column, center in zip(columns, mean):
        variance = sum((value - center) ** 2 for value in column) / len(column)
        std.append(max(math.sqrt(variance), 1e-6))
    return MarketFeatureStats(tuple(mean), tuple(std))


def normalize_market_features(
    record: dict[str, Any], stats: MarketFeatureStats
) -> list[float]:
    raw = raw_market_features(record)
    if len(raw) != len(stats.mean):
        raise ValueError("market feature statistics have the wrong dimension")
    return [
        (value - center) / scale
        for value, center, scale in zip(raw, stats.mean, stats.std)
    ]


def _transition(label: dict[str, Any]) -> dict[str, Any]:
    return label.get("state_transition") or {}


def build_gate_example(
    row: dict[str, Any],
    *,
    history_lookup: dict[tuple[str, str, str], list[dict[str, Any]]],
    market_stats: MarketFeatureStats,
) -> dict[str, Any]:
    record = _record(row)
    label = row.get("label") or {}
    trace = label.get("gate_trace") or {}
    transition = _transition(label)
    history_key = (row_sector(row), row_ticker(row), row_date(row))
    messages = build_gate_encoder_messages(record, history_lookup.get(history_key, []))

    digestion = str(trace.get("digestion_gate") or "not_evaluated")
    price = str(trace.get("price_confirmation") or "not_evaluated")
    raw_adjustment = _finite(transition.get("raw_adjustment"))
    cash_h = str(trace.get("cash_h") or "inactive")
    next_return_raw = next(
        (
            record.get(name)
            for name in ("next_open_return", "forward_return_1d", "execution_return_1d")
            if record.get(name) is not None
        ),
        None,
    )
    return {
        "messages": messages,
        "market_features": normalize_market_features(record, market_stats),
        "base_exposure": _finite(
            record.get("current_base_exposure", record.get("base_mr"))
        ),
        "previous_state": [
            _finite(record.get("policy_hard_overlay_before")),
            _finite(record.get("policy_state_before")),
            _finite(record.get("policy_cash_remaining_before"))
            / max(1.0, _finite(record.get("gate_h"), 10.0)),
        ],
        "teacher_novelty": float(digestion == "passed"),
        "novelty_mask": float(digestion in {"passed", "blocked"}),
        "teacher_price": float(price == "pass"),
        "price_mask": float(price in {"pass", "fail"}),
        "teacher_risk": float(cash_h == "triggered"),
        "risk_mask": float(raw_adjustment < -1e-12),
        "teacher_impact": _finite(transition.get("accepted_adjustment")),
        "teacher_state": [
            _finite(transition.get("hard_overlay_after")),
            _finite(transition.get("decaying_state_after")),
            _finite(transition.get("cash_remaining_after"))
            / max(1.0, _finite(record.get("gate_h"), 10.0)),
        ],
        "teacher_target": _finite(label.get("target_exposure")),
        "next_return": _finite(next_return_raw),
        "return_mask": float(next_return_raw is not None),
        "previous_target": _finite(
            record.get("previous_target_exposure"),
            _finite(record.get("current_base_exposure", record.get("base_mr"))),
        ),
        "meta": {
            "date": row_date(row),
            "sector": row_sector(row),
            "ticker": row_ticker(row),
            "base": row_base(row),
        },
    }


class GateSequenceDataset:
    """Chronological fixed-length windows grouped by ETF and base strategy."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        history_lookup: dict[tuple[str, str, str], list[dict[str, Any]]],
        market_stats: MarketFeatureStats,
        sequence_length: int = 1,
        stride: int | None = None,
    ):
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        stride = sequence_length if stride is None else stride
        if stride <= 0:
            raise ValueError("stride must be positive")
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            key = (row_sector(row), row_ticker(row), row_base(row))
            grouped[key].append(
                build_gate_example(
                    row,
                    history_lookup=history_lookup,
                    market_stats=market_stats,
                )
            )
        self.windows: list[dict[str, Any]] = []
        for key, examples in sorted(grouped.items()):
            examples.sort(key=lambda item: item["meta"]["date"])
            for start in range(0, len(examples), stride):
                steps = examples[start : start + sequence_length]
                if steps:
                    self.windows.append({"group": key, "steps": steps})

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.windows[index]


class GateDataCollator:
    """Tokenize chronological windows and pad both tokens and time steps."""

    LABEL_FIELDS = (
        "teacher_novelty",
        "novelty_mask",
        "teacher_price",
        "price_mask",
        "teacher_risk",
        "risk_mask",
        "teacher_impact",
        "teacher_target",
        "next_return",
        "return_mask",
        "previous_target",
    )

    def __init__(self, tokenizer: Any, *, max_length: int = 1536):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _render(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        return "\n".join(f"{item['role']}: {item['content']}" for item in messages)

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        batch_size = len(features)
        max_steps = max(len(item["steps"]) for item in features)
        prompts: list[str] = []
        for item in features:
            rendered = [self._render(step["messages"]) for step in item["steps"]]
            rendered.extend([""] * (max_steps - len(rendered)))
            prompts.extend(rendered)
        tokens = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        token_count = tokens["input_ids"].shape[-1]
        batch: dict[str, Any] = {
            "input_ids": tokens["input_ids"].reshape(batch_size, max_steps, token_count),
            "attention_mask": tokens["attention_mask"].reshape(
                batch_size, max_steps, token_count
            ),
        }

        def padded(field: str, width: int | None = None) -> Any:
            rows = []
            for item in features:
                values = [step[field] for step in item["steps"]]
                filler: Any = [0.0] * width if width is not None else 0.0
                values.extend([filler] * (max_steps - len(values)))
                rows.append(values)
            return torch.tensor(rows, dtype=torch.float32)

        batch["market_features"] = padded("market_features", MARKET_FEATURE_SIZE)
        batch["base_exposure"] = padded("base_exposure")
        batch["previous_state"] = padded("previous_state", 3)
        batch["teacher_state"] = padded("teacher_state", 3)
        for field in self.LABEL_FIELDS:
            batch[field] = padded(field)
        batch["step_mask"] = torch.tensor(
            [
                [1.0] * len(item["steps"])
                + [0.0] * (max_steps - len(item["steps"]))
                for item in features
            ],
            dtype=torch.float32,
        )
        return batch
