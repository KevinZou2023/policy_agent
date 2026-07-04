from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TRADING_POLICY = Path(r"E:\trading_policy")
sys.path.insert(0, str(TRADING_POLICY))

from extractor.llm_client import chat_json  # noqa: E402


SENSITIVE8 = {
    "电子",
    "电力设备",
    "汽车",
    "非银金融",
    "房地产",
    "医药生物",
    "国防军工",
    "计算机",
}

DEFAULT_SOURCE_FILES = [
    ("2023", Path(r"E:\policy_gate\exports_full\policy_events_3y.jsonl")),
    ("2024", Path(r"E:\policy_gate\exports_augmented_2024\policy_events_v3_sw.jsonl")),
    ("2025", Path(r"E:\policy_gate\exports_recrawl_2025_20260627\policy_events_v2_sw_strict.jsonl")),
]


SYSTEM = """你是A股政策事件与申万一级行业映射的审查员。
你的任务不是抽取新政策，而是审核已抽取事件是否应该进入指定行业的交易型政策库。
只输出合法JSON，不要Markdown，不要解释性文字。
"""


USER_TEMPLATE = """请审核下面这些政策事件与其当前行业的关系，输出 JSON。

目标：为政策门控/AI baseline 构建“交易可用”的行业政策库，降低噪声。

八个政策敏感行业：
- 电子：半导体、集成电路、芯片、封测、电子信息制造、消费电子、终端设备、算力硬件、光模块、传感器等。
- 电力设备：新能源、光伏、风电、储能、电池、电网设备、充换电、特高压、电力装备等。
- 汽车：整车、零部件、新能源车、车贷、以旧换新、积分、智能网联、公共领域车辆电动化等。
- 非银金融：证券、券商、保险、资本市场制度、IPO/再融资/并购重组/科创板、公募基金、险资入市等。
- 房地产：房地产、住房、保交房、城中村、物业、REITs、地产金融、房贷、公积金等。
- 医药生物：医药、医疗器械、医保、创新药、中药、集采、公卫、医疗服务、生物科技等。
- 国防军工：军工、航空航天、船舶、低空经济/无人机/eVTOL中偏军工和装备链部分、卫星军工应用等。
- 计算机：软件、AI、数据要素、云计算、工业软件、信创、网络安全、数字政府、算力服务等。

审核原则：
1. keep：政策对“当前行业”有明确产业链/需求/融资/监管/补贴/采购/税收/重大项目传导，或是该行业典型政策主题。
2. drop：只是泛宏观、泛区域、普通会议、人才就业、知识产权/营商环境泛化、社会民生、长期口号，且证据句不能证明对当前行业有交易价值。
3. 不要因为出现“科技、创新、高质量发展、数字化、绿色、消费”等泛词就保留。
4. 不要机械依赖原字段 ticker_relevance/tradability_type；如果证据强，即使原字段 unknown 也可 keep。
5. 消费电子补贴、集成电路税收、科创融资、汽车以旧换新、光伏/储能/充电设施、电网项目、医保集采、证券市场制度等通常可 keep。
6. 低相关但可能长期有背景意义的政策，如果缺少明确交易催化，标为 drop 或 keep=false/relevance=low。
7. 如果保留，请给出修正后的 relevance、tradability_type、urgency、is_routine、is_repeat_policy。

tradability_type 只能取：
direct_subsidy, purchase_subsidy, credit_easing, tax_cut, capital_market,
procurement_relaxation, procurement_tightening, regulation_easing,
regulation_tightening, major_project, funding_support, industry_plan,
routine_supervision, speech_expectation, other, unknown

urgency 只能取：short, mid, long, unknown
relevance 只能取：high, mid, low, noise

输出格式：
{
  "decisions": [
    {
      "key": "原样返回输入key",
      "keep": true,
      "relevance": "high|mid|low|noise",
      "tradability_type": "...",
      "urgency": "short|mid|long|unknown",
      "is_routine": false,
      "is_repeat_policy": false,
      "reason": "不超过40字，说明保留或剔除原因"
    }
  ]
}

待审核事件：
{events_json}
"""


def _parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def _event_key(year: str, source_name: str, line_no: int, ev: dict[str, Any]) -> str:
    base = f"{year}|{source_name}|{line_no}|{ev.get('event_id') or ''}|{ev.get('source_doc_id') or ''}|{ev.get('industry') or ''}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]


def build_source_files(args: argparse.Namespace) -> list[tuple[str, Path]]:
    overrides = {
        "2023": getattr(args, "source_2023", None),
        "2024": getattr(args, "source_2024", None),
        "2025": getattr(args, "source_2025", None),
    }
    return [(year, Path(overrides.get(year) or path)) for year, path in DEFAULT_SOURCE_FILES]


def add_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-2023", default=argparse.SUPPRESS, help="override 2023 policy_events JSONL")
    parser.add_argument("--source-2024", default=argparse.SUPPRESS, help="override 2024 policy_events JSONL")
    parser.add_argument("--source-2025", default=argparse.SUPPRESS, help="override 2025 policy_events JSONL")


def load_events(source_files: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year, path in source_files:
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                ev = json.loads(line)
                pub = str(ev.get("pub_date") or "")
                if not pub.startswith(year):
                    continue
                ev = dict(ev)
                ev["_filter_key"] = _event_key(year, path.name, line_no, ev)
                ev["_source_year"] = year
                ev["_source_file"] = str(path)
                ev["_source_line"] = line_no
                rows.append(ev)
    return rows


def _compact_event(ev: dict[str, Any]) -> dict[str, Any]:
    evidence = ev.get("evidence") or []
    if not isinstance(evidence, list):
        evidence = [str(evidence)]
    return {
        "key": ev["_filter_key"],
        "pub_date": str(ev.get("pub_date") or "")[:10],
        "industry": ev.get("industry"),
        "direction": ev.get("direction"),
        "period": ev.get("period"),
        "theme": ev.get("theme"),
        "tool_type": ev.get("tool_type"),
        "strength": ev.get("strength"),
        "ticker_relevance": ev.get("ticker_relevance", "unknown"),
        "tradability_type": ev.get("tradability_type", "unknown"),
        "urgency": ev.get("urgency", "unknown"),
        "is_routine": bool(ev.get("is_routine", False)),
        "is_repeat_policy": bool(ev.get("is_repeat_policy", False)),
        "evidence": evidence[:2],
        "source_doc_id": ev.get("source_doc_id"),
    }


def make_batches(events: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    targets = [ev for ev in events if ev.get("industry") in SENSITIVE8]
    targets.sort(key=lambda e: (e.get("industry") or "", str(e.get("pub_date") or ""), e["_filter_key"]))
    return [targets[i : i + batch_size] for i in range(0, len(targets), batch_size)]


def _json_loads_object(raw: str) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = s.removeprefix("```json").removeprefix("```").strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    return json.loads(s)


def call_batch(batch: list[dict[str, Any]], *, max_tokens: int) -> tuple[list[dict[str, Any]], dict[str, int], str]:
    payload = [_compact_event(ev) for ev in batch]
    prompt = USER_TEMPLATE.replace("{events_json}", json.dumps(payload, ensure_ascii=False, indent=2))
    raw, usage = chat_json(prompt, system=SYSTEM, temperature=0.0, max_tokens=max_tokens, timeout=120.0)
    obj = _json_loads_object(raw)
    decisions = obj.get("decisions")
    if not isinstance(decisions, list):
        raise ValueError("missing decisions list")
    return decisions, usage, raw


def load_existing(decisions_path: Path) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if not decisions_path.exists():
        return existing
    with decisions_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            key = d.get("key")
            if key:
                existing[key] = d
    return existing


def run_api(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = out_dir / "sensitive8_api_filter_decisions.jsonl"
    raw_dir = out_dir / "raw_responses"
    raw_dir.mkdir(exist_ok=True)

    events = load_events(build_source_files(args))
    batches = make_batches(events, args.batch_size)
    existing = load_existing(decisions_path)
    pending = []
    for idx, batch in enumerate(batches):
        if all(ev["_filter_key"] in existing for ev in batch):
            continue
        pending.append((idx, batch))
    if args.limit_batches is not None:
        pending = pending[: max(0, args.limit_batches)]

    print(f"events_total={len(events)} target_events={sum(len(b) for b in batches)} batches={len(batches)} pending={len(pending)} existing_decisions={len(existing)}")
    if args.dry_run:
        return

    def worker(item):
        idx, batch = item
        last_err = None
        for attempt in range(1, args.retries + 1):
            try:
                decisions, usage, raw = call_batch(batch, max_tokens=args.max_tokens)
                keys = {ev["_filter_key"] for ev in batch}
                normalized = []
                for d in decisions:
                    if d.get("key") in keys:
                        d["_batch_index"] = idx
                        d["_usage"] = usage
                        d["_review_time"] = datetime.now().isoformat()
                        normalized.append(d)
                if len({d.get("key") for d in normalized}) != len(batch):
                    raise ValueError(f"decision count mismatch batch={len(batch)} got={len(normalized)}")
                (raw_dir / f"batch_{idx:04d}.txt").write_text(raw, encoding="utf-8")
                return idx, normalized, None
            except Exception as exc:  # noqa: BLE001
                last_err = repr(exc)
                time.sleep(min(20, attempt * 3))
        return idx, [], last_err

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, decisions_path.open("a", encoding="utf-8", newline="\n") as out:
        futures = {pool.submit(worker, item): item[0] for item in pending}
        for fut in as_completed(futures):
            idx, decisions, err = fut.result()
            if err:
                print(f"FAIL batch={idx} err={err}", flush=True)
                continue
            for d in decisions:
                out.write(json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()
            done += 1
            if done % 10 == 0 or done == len(pending):
                print(f"done_batches={done}/{len(pending)}", flush=True)


def apply_decisions(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = load_events(build_source_files(args))
    decisions = load_existing(out_dir / "sensitive8_api_filter_decisions.jsonl")
    target_keys = {ev["_filter_key"] for ev in events if ev.get("industry") in SENSITIVE8}
    missing = sorted(target_keys - set(decisions))
    if missing:
        raise RuntimeError(f"missing decisions: {len(missing)}")

    all_out = out_dir / "policy_events_2023_2025_sensitive8_api_filtered_all.jsonl"
    focus_out = out_dir / "policy_events_2023_2025_sensitive8_api_filtered_only.jsonl"
    leak5_all = out_dir / "policy_events_2023_2025_sensitive8_api_filtered_all_leak5.jsonl"
    leak5_focus = out_dir / "policy_events_2023_2025_sensitive8_api_filtered_only_leak5.jsonl"
    report = out_dir / "sensitive8_api_filter_report.json"

    stats: dict[str, Any] = {
        "total_events": len(events),
        "target_events": len(target_keys),
        "by_industry": {},
        "missing": len(missing),
    }
    kept_focus = []
    all_rows = []
    for ev in events:
        if ev.get("industry") not in SENSITIVE8:
            all_rows.append(ev)
            continue
        d = decisions[ev["_filter_key"]]
        ind = ev.get("industry")
        stats["by_industry"].setdefault(ind, {"total": 0, "kept": 0, "dropped": 0, "relevance": {}, "tradability_type": {}})
        s = stats["by_industry"][ind]
        s["total"] += 1
        if bool(d.get("keep")):
            ev = dict(ev)
            ev["ticker_relevance"] = d.get("relevance", ev.get("ticker_relevance", "unknown"))
            ev["tradability_type"] = d.get("tradability_type", ev.get("tradability_type", "unknown"))
            ev["urgency"] = d.get("urgency", ev.get("urgency", "unknown"))
            ev["is_routine"] = bool(d.get("is_routine", ev.get("is_routine", False)))
            ev["is_repeat_policy"] = bool(d.get("is_repeat_policy", ev.get("is_repeat_policy", False)))
            ev["_api_filter"] = {
                "keep": True,
                "reason": d.get("reason", ""),
                "review_time": d.get("_review_time"),
            }
            s["kept"] += 1
            s["relevance"][ev["ticker_relevance"]] = s["relevance"].get(ev["ticker_relevance"], 0) + 1
            s["tradability_type"][ev["tradability_type"]] = s["tradability_type"].get(ev["tradability_type"], 0) + 1
            all_rows.append(ev)
            kept_focus.append(ev)
        else:
            s["dropped"] += 1

    def clean(ev: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ev.items() if not k.startswith("_")}

    def write_jsonl(path: Path, rows: list[dict[str, Any]], *, leak_days: int = 0) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for ev in rows:
                o = clean(dict(ev))
                if leak_days and o.get("pub_date"):
                    o["pub_date"] = (_parse_dt(o["pub_date"]) - timedelta(days=leak_days)).isoformat()
                f.write(json.dumps(o, ensure_ascii=False, separators=(",", ":")) + "\n")

    write_jsonl(all_out, all_rows)
    write_jsonl(focus_out, kept_focus)
    write_jsonl(leak5_all, all_rows, leak_days=5)
    write_jsonl(leak5_focus, kept_focus, leak_days=5)
    report.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"all={all_out}")
    print(f"focus={focus_out}")
    print(f"leak5_all={leak5_all}")
    print(f"leak5_focus={leak5_focus}")
    print(f"report={report}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=r"E:\policy_agent\codex_tmp\sensitive8_api_filter")
    add_source_args(parser)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-api")
    add_source_args(p_run)
    p_run.add_argument("--batch-size", type=int, default=8)
    p_run.add_argument("--workers", type=int, default=12)
    p_run.add_argument("--max-tokens", type=int, default=4096)
    p_run.add_argument("--retries", type=int, default=3)
    p_run.add_argument("--limit-batches", type=int, default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=run_api)

    p_apply = sub.add_parser("apply")
    add_source_args(p_apply)
    p_apply.set_defaults(func=apply_decisions)

    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
