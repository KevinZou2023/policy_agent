"""Diagnose whether persisted policy-judge fields separate good/bad signals.

Step-0 diagnostic for the latch-overlay experiment:

* Sample unit: a policy episode, defined as the first non-zero ``policy_adj``
  row in a consecutive same-direction firing streak.
* Forward return: signed ETF close-to-close return from T to T+H trading bars.
  Long signals use +return; short signals use -return.
* Buckets: tradable, conviction, policy_state, and event period joined from the
  policy events file by industry/date.

The script is read-only: no LLM calls, no database writes.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.baseline.strategy_lib import load_closes


DEFAULT_RUNS = [
    "mod2025_auto_mr_policy_top8_alljudge_usable_leak5_daily_c20_20260629",
    "mod2025_computer_mr_policy_top8_alljudge_usable_leak5_daily_c20_20260629",
    "mod2025_nonbank_finance_mr_policy_top8_alljudge_usable_leak5_daily_c20_20260629",
    "mod2024_realestate_mr_policy_sensitive8_api_only_leak5_daily_c20_20260630",
    "mod2024_auto_mr_policy_sensitive8_api_only_leak5_daily_c20_20260630",
]

EVENTS_2025 = Path("codex_tmp/policy_2025_all_api_judge/policy_events_2025_all_api_judged_usable_leak5.jsonl")
EVENTS_2024 = Path("codex_tmp/sensitive8_api_filter/policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl")
HORIZONS = (3, 5, 10)


@dataclass(frozen=True)
class Episode:
    run_id: str
    label: str
    ticker: str
    date: str
    direction: str
    sign: float
    tradable: float
    conviction: float
    state: str
    expected_horizon: str | None
    already_priced: bool | None
    industry: str
    period: str | None
    raw_returns: dict[int, float]
    signed_returns: dict[int, float]


def parse_slug_year(run_id: str, fallback_date: str) -> tuple[str, int]:
    match = re.search(r"mod(?P<year>20\d{2})(?:h\d+)?_(?P<slug>.+?)_mr_policy_", run_id)
    if match:
        return match.group("slug"), int(match.group("year"))
    return run_id, int(str(fallback_date)[:4])


def events_path_for_run(run_id: str) -> Path:
    if run_id.startswith("mod2025"):
        return EVENTS_2025
    if run_id.startswith("mod2024"):
        return EVENTS_2024
    return EVENTS_2024


def load_events(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            industry = str(event.get("industry") or "")
            date = str(event.get("pub_date") or "")[:10]
            if not industry or not date:
                continue
            out[industry].append({
                "date": date,
                "period": str(event.get("period") or ""),
                "strength": float(event.get("strength") or 0.0),
            })
    for rows in out.values():
        rows.sort(key=lambda x: (x["date"], x["strength"]))
    return out


def period_for(industry: str, trade_date: str, events_by_industry: dict[str, list[dict]]) -> str | None:
    # The policy brief uses the latest 90 calendar days. Use the latest matching
    # event at or before the decision date, preferring stronger events on ties.
    rows = events_by_industry.get(industry) or []
    best = None
    for event in rows:
        if event["date"] <= trade_date:
            best = event
        else:
            break
    if not best:
        return None
    return best["period"] or None


def load_run_rows(run_id: str) -> list[dict]:
    rows = storage.docs().find(
        "daily_decisions",
        {"decision_run_id": run_id},
        sort=[("trade_date", 1)],
    )
    if not rows:
        raise ValueError(f"no rows for {run_id}")
    return rows


def close_return_by_horizon(ticker: str, start: str, end: str) -> tuple[list[str], dict[str, float]]:
    span_days = 520 if start[:4] == end[:4] else 900
    closes = load_closes(ticker, end, span_days)
    dates = [d for d, _ in closes if start <= d <= end]
    px = {d: float(c) for d, c in closes}
    return dates, px


def is_fire(row: dict) -> bool:
    return abs(float(row.get("policy_adj") or 0.0)) > 1e-9


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def episode_rows(rows: list[dict]) -> list[dict]:
    out = []
    prev_fire = False
    prev_direction = "neutral"
    for row in rows:
        fire = is_fire(row)
        direction = str(row.get("policy_direction") or "neutral").lower()
        if fire and (not prev_fire or direction != prev_direction):
            out.append(row)
        prev_fire = fire
        prev_direction = direction if fire else "neutral"
    return out


def build_episodes(run_id: str) -> tuple[list[Episode], dict]:
    rows = load_run_rows(run_id)
    ticker = str(rows[0].get("ticker"))
    dates = [str(row["trade_date"]) for row in rows]
    start, end = min(dates), max(dates)
    slug, year = parse_slug_year(run_id, start)
    label = f"{year}:{slug}"
    events = load_events(events_path_for_run(run_id))
    price_dates, px = close_return_by_horizon(ticker, start, end)
    idx = {d: i for i, d in enumerate(price_dates)}

    episodes: list[Episode] = []
    period_hits = 0
    for row in episode_rows(rows):
        date = str(row["trade_date"])
        if date not in idx:
            continue
        i = idx[date]
        p0 = px.get(date)
        if not p0:
            continue
        direction = str(row.get("policy_direction") or "neutral").lower()
        sign = {"long": 1.0, "short": -1.0}.get(direction, 0.0)
        if sign == 0.0:
            continue
        raw_returns: dict[int, float] = {}
        signed_returns: dict[int, float] = {}
        for h in HORIZONS:
            if i + h >= len(price_dates):
                continue
            d1 = price_dates[i + h]
            ret = px[d1] / p0 - 1.0
            raw_returns[h] = ret
            signed_returns[h] = sign * ret
        if not signed_returns:
            continue
        industry = str(row.get("policy_industry") or "")
        period = period_for(industry, date, events)
        if period:
            period_hits += 1
        episodes.append(Episode(
            run_id=run_id,
            label=label,
            ticker=ticker,
            date=date,
            direction=direction,
            sign=sign,
            tradable=float(row.get("policy_tradable") or 0.0),
            conviction=float(row.get("policy_conviction") or 0.0),
            state=str(row.get("policy_state") or ""),
            expected_horizon=str(row.get("policy_expected_horizon") or "") or None,
            already_priced=parse_bool(row.get("policy_already_priced")) if "policy_already_priced" in row else None,
            industry=industry,
            period=period,
            raw_returns=raw_returns,
            signed_returns=signed_returns,
        ))
    meta = {
        "run_id": run_id,
        "label": label,
        "ticker": ticker,
        "rows": len(rows),
        "fire_rows": sum(1 for row in rows if is_fire(row)),
        "episodes": len(episodes),
        "period_hits": period_hits,
        "period_coverage": period_hits / len(episodes) if episodes else 0.0,
    }
    return episodes, meta


def mean(values: Iterable[float]) -> float | None:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def fmt(value: float | None, pct: bool = True) -> str:
    if value is None:
        return "NA"
    return f"{value * 100:+.2f}%" if pct else f"{value:+.3f}"


def summarize_bucket(episodes: list[Episode], name: str, high_fn, low_fn) -> dict:
    high = [e for e in episodes if high_fn(e)]
    low = [e for e in episodes if low_fn(e)]
    out = {"name": name, "high_n": len(high), "low_n": len(low), "h": {}}
    for h in HORIZONS:
        high_mean = mean(e.signed_returns[h] for e in high if h in e.signed_returns)
        low_mean = mean(e.signed_returns[h] for e in low if h in e.signed_returns)
        out["h"][h] = {
            "high": high_mean,
            "low": low_mean,
            "delta": (high_mean - low_mean) if high_mean is not None and low_mean is not None else None,
        }
    return out


def bucket_specs():
    return [
        ("tradable_hi>=0.5_vs_low", lambda e: e.tradable >= 0.5, lambda e: e.tradable < 0.5),
        ("tradable_hi>=0.7_vs_low", lambda e: e.tradable >= 0.7, lambda e: e.tradable < 0.7),
        ("conviction_hi>=0.6_vs_low", lambda e: e.conviction >= 0.6, lambda e: e.conviction < 0.6),
        ("state_nonreversed_vs_reversed", lambda e: e.state != "reversed", lambda e: e.state == "reversed"),
        ("period_short_vs_midlong", lambda e: e.period == "short", lambda e: e.period in {"mid", "long"}),
        ("expected_long_vs_short", lambda e: e.expected_horizon == "long", lambda e: e.expected_horizon == "short"),
        ("expected_long_vs_mid", lambda e: e.expected_horizon == "long", lambda e: e.expected_horizon == "mid"),
        ("fresh_vs_already_priced", lambda e: e.already_priced is False, lambda e: e.already_priced is True),
    ]


def print_run_summary(label: str, episodes: list[Episode]) -> None:
    print(f"\n=== {label} episodes={len(episodes)} directions={dict(Counter(e.direction for e in episodes))} ===")
    print(f"states={dict(Counter(e.state or 'NA' for e in episodes))}")
    print(f"expected_horizon={dict(Counter(e.expected_horizon or 'NA' for e in episodes))}")
    print(f"already_priced={dict(Counter('NA' if e.already_priced is None else str(e.already_priced) for e in episodes))}")
    print(f"periods={dict(Counter(e.period or 'NA' for e in episodes))}")
    for name, high_fn, low_fn in bucket_specs():
        summary = summarize_bucket(episodes, name, high_fn, low_fn)
        print(f"\n{name}  high_n={summary['high_n']} low_n={summary['low_n']}")
        print(f"{'H':>3} {'high':>10} {'low':>10} {'delta':>10}")
        for h in HORIZONS:
            row = summary["h"][h]
            print(f"{h:>3} {fmt(row['high']):>10} {fmt(row['low']):>10} {fmt(row['delta']):>10}")


def print_cross_sector(episodes_by_run: dict[str, list[Episode]]) -> None:
    print("\n=== Cross-sector lever check: positive delta count ===")
    print(f"{'dimension':<32} {'H':>3} {'pos/valid':>9} {'avg_delta':>10} {'verdict':>10}")
    for name, high_fn, low_fn in bucket_specs():
        for h in HORIZONS:
            deltas = []
            for episodes in episodes_by_run.values():
                summary = summarize_bucket(episodes, name, high_fn, low_fn)["h"][h]
                if summary["delta"] is not None:
                    deltas.append(summary["delta"])
            pos = sum(1 for d in deltas if d > 0)
            verdict = "lever" if pos >= 2 and mean(deltas) and mean(deltas) > 0 else ""
            print(f"{name:<32} {h:>3} {pos:>2}/{len(deltas):<6} {fmt(mean(deltas)):>10} {verdict:>10}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="*", default=DEFAULT_RUNS)
    args = parser.parse_args()

    all_eps: dict[str, list[Episode]] = {}
    print("run_id\trows\tfire_rows\tepisodes\tperiod_coverage")
    for run_id in args.run_ids or DEFAULT_RUNS:
        episodes, meta = build_episodes(run_id)
        all_eps[run_id] = episodes
        print(
            f"{run_id}\t{meta['rows']}\t{meta['fire_rows']}\t{meta['episodes']}\t"
            f"{meta['period_coverage'] * 100:.1f}%"
        )
    for run_id, episodes in all_eps.items():
        print_run_summary(run_id, episodes)
    print_cross_sector(all_eps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
