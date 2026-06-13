"""诊断:512010 医药政策前置为何拖累 —— 是门控逻辑(state machine)还是消息清洗(事件质量)？"""
import statistics
from collections import Counter
from datetime import datetime, timezone

import tradingagents  # loads .env
from tradingagents.baseline.config import BaselineConfig
from tradingagents.baseline.policy_node import _get_advisor

cfg = BaselineConfig()
adv = _get_advisor(cfg.policy_events_path)
events = adv._all_events()  # 已归一化行业、按 pub_date 排序

med = [e for e in events if e.industry == "医药生物"]
med24 = [e for e in med if e.pub_date.year == 2024]
print(f"=== 医药生物 events: 全量={len(med)}, 2024={len(med24)} ===")
print("方向分布 :", dict(Counter(e.direction for e in med24)))
print("周期分布 :", dict(Counter(e.period for e in med24)))
ss = [e.strength for e in med24]
if ss:
    print(f"强度     : min={min(ss):.2f} max={max(ss):.2f} mean={statistics.mean(ss):.2f}")

print("\n=== 关键词扫描(医药真实驱动:集采/反腐 利空; 创新药/医保 多空都有)===")
def scan(kw):
    hits = [e for e in med24 if kw in (e.theme or "") or any(kw in (x or "") for x in (e.evidence or []))]
    return len(hits), dict(Counter(e.direction for e in hits))
for kw in ["集采", "带量采购", "医保", "反腐", "腐败", "创新药", "器械", "降价", "价格"]:
    n, dirs = scan(kw)
    print(f"  '{kw}': {n} 条  方向={dirs}")

print("\n=== 抽样 12 条(看清洗质量:方向对不对、相不相关)===")
for e in med24[:12]:
    ev = (e.evidence[0] if e.evidence else "")[:55]
    print(f"  {e.pub_date.date()} [{e.period}/{e.direction}/{e.strength:.1f}] {e.theme}: {ev}")

print("\n=== 全年状态轨迹(看门控是否一直钉死在 +1.0 不更新)===")
from policy_gate import conflict, state_machine
from policy_gate.pipeline import tick_industry
for ds in ["2024-01-31", "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31"]:
    dt = datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    store = adv._store_for(dt)
    tick_industry("医药生物", dt, store)
    rep = conflict.detect("医药生物", store)
    st = state_machine.compute_state("医药生物", store, rep, dt)
    print(f"  {ds}: state={st.state:20} L/M/S={st.long_bias:+.2f}/{st.mid_bias:+.2f}/{st.short_bias:+.2f} conf={st.confidence:.2f}")
