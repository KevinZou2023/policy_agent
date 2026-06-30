"""Event-conditional policy value — the MVP for the 'policy fills price's blindspot' thesis.

Price-only strategies are blind to policy. If the agent's policy input adds real
value, that value should *concentrate in weeks around actual policy events*, not
spread evenly. This decomposes the policy arm's edge over the no-policy arm:

  policy_edge(t) = (pos_policy(t) - pos_nopolicy(t)) * fwd_ret(t)

i.e. the realized PnL of the policy-induced position *difference* that week.
We split weeks into POLICY-EVENT weeks (a strength>=0.6 policy event was
published for the sector in the prior `EVENT_WINDOW_DAYS`) vs QUIET weeks, and
ask: does the edge concentrate in event weeks?

Post-hoc on the existing clean-policy (A-group) selection runs — no LLM.
Single-period close-to-close proxy (ignores T+1/costs); fine for attribution.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import tradingagents  # noqa: F401
from tradingagents import storage
from tradingagents.baseline.config import BaselineConfig
from tradingagents.baseline.strategy_lib import load_closes
from tradingagents.integrations.industry_mapping import normalize_policy_industry
from tradingagents.integrations.policy_gate_advisor import _lookup_industry
from policy_gate.adapters.jsonl_source import JsonlSource

END = "2024-12-31"
EVENT_WINDOW_DAYS = 14      # a policy event in (t-14, t] makes week t a "policy-event week"
STRENGTH_MIN = 0.6         # only count substantial events

# A-group (policy DB has real two-sided signal), with their committed selection run-ids.
SECTORS = [
    ("煤炭", "515220.SH", "sel_coal_policy_c", "sel_coal_nopolicy_c"),
    ("钢铁", "515210.SH", "sel_steel_policy_b", "sel_steel_nopolicy_b"),
    ("有色", "512400.SH", "sel_metal_policy_b", "sel_metal_nopolicy_b"),
    ("房地产", "512200.SH", "sel_realestate_policy_b", "sel_realestate_nopolicy_b"),
    ("传媒", "512980.SH", "sel_media_policy_b", "sel_media_nopolicy_b"),
]


def _positions(rid):
    rows = storage.docs().find("daily_decisions", {"decision_run_id": rid})
    return {r["trade_date"]: r.get("target_position", 0.0) for r in rows if r.get("target_position") is not None}


def _load_events():
    src = JsonlSource(BaselineConfig().policy_events_path)
    try:
        it = src.iter_validated_events()
    except TypeError:
        it = src.iter_validated_events(until=datetime(2025, 1, 1, tzinfo=timezone.utc))
    by_ind: dict[str, list[datetime]] = {}
    for ev in it:
        if ev.strength < STRENGTH_MIN:
            continue
        ind = normalize_policy_industry(ev.industry)
        by_ind.setdefault(ind, []).append(ev.pub_date)
    return by_ind


def main() -> int:
    events_by_ind = _load_events()
    print(f"\n=== 事件条件化政策价值 (A组, 事件=前{EVENT_WINDOW_DAYS}天内强度>={STRENGTH_MIN}的政策, {END[:4]}) ===\n")
    print("%-7s %7s %9s %9s %8s %9s %9s" % ("板块", "事件周", "事件edge", "安静edge", "总edge", "事件/周", "安静/周"))

    tot_e_edge = tot_q_edge = 0.0
    tot_e_n = tot_q_n = 0
    for label, tk, pol, nop in SECTORS:
        pos_p, pos_n = _positions(pol), _positions(nop)
        dates = sorted(set(pos_p) & set(pos_n))
        if len(dates) < 3:
            print(f"{label:<7} 数据不足"); continue
        closes = dict(load_closes(tk, END, 400))
        ind = _lookup_industry(tk)
        evdates = sorted(events_by_ind.get(ind, []))

        def is_event(d):
            dt = datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            lo = dt - timedelta(days=EVENT_WINDOW_DAYS)
            return any(lo < e <= dt for e in evdates)

        e_edge = q_edge = 0.0
        e_n = q_n = 0
        for t, t1 in zip(dates, dates[1:]):
            c0, c1 = closes.get(t), closes.get(t1)
            if c0 is None or c1 is None or c0 == 0:
                continue
            fwd = c1 / c0 - 1.0
            edge = (pos_p[t] - pos_n[t]) * fwd * 100.0  # in pp
            if is_event(t):
                e_edge += edge; e_n += 1
            else:
                q_edge += edge; q_n += 1
        tot_e_edge += e_edge; tot_q_edge += q_edge; tot_e_n += e_n; tot_q_n += q_n
        epw = e_edge / e_n if e_n else 0.0
        qpw = q_edge / q_n if q_n else 0.0
        print("%-7s %5d/%-2d %+8.2fpp %+8.2fpp %+7.2fpp %+8.3f %+8.3f" % (
            label, e_n, e_n + q_n, e_edge, q_edge, e_edge + q_edge, epw, qpw))

    print("\n--- 汇总 (A组合计) ---")
    tot = tot_e_edge + tot_q_edge
    print("总政策edge = %+.2fpp   |   事件周 %+.2fpp (%d周)   安静周 %+.2fpp (%d周)" % (
        tot, tot_e_edge, tot_e_n, tot_q_edge, tot_q_n))
    if tot_e_n and tot_q_n:
        epw = tot_e_edge / tot_e_n
        qpw = tot_q_edge / tot_q_n
        share = (tot_e_edge / tot * 100) if tot else 0
        wk_share = tot_e_n / (tot_e_n + tot_q_n) * 100
        print("每事件周 %+.3fpp  vs  每安静周 %+.3fpp   (倍数 %.1fx)" % (epw, qpw, (epw / qpw) if qpw else float('inf')))
        print("事件周占 %.0f%% 的周，却贡献 %.0f%% 的政策edge" % (wk_share, share))
        print("\n→ 结论：" + ("✅ 政策价值集中在事件周 — idea WORK" if epw > qpw and tot_e_edge > 0
                              else "❌ 政策价值未集中在事件周 — idea 不成立"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
