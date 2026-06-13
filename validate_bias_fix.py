"""零风险离线验证 Option A：不改 policy_gate，就地重算 bias 轨迹。
对比三种口径，看哪种能让 bias 去饱和（<1 且随时间波动、负向期转谨慎）。"""
import tradingagents
from collections import Counter
from datetime import datetime, timezone

from tradingagents.baseline.config import BaselineConfig
from tradingagents.baseline.policy_node import _get_advisor
from policy_gate.config import CONFIG
from policy_gate.pipeline import tick_industry

adv = _get_advisor(BaselineConfig().policy_events_path)
SIGN = {"positive": 1, "negative": -1, "neutral": 0}
HL = {"short": CONFIG.half_life_short_days, "mid": CONFIG.half_life_mid_days, "long": CONFIG.half_life_long_days}


def _ratio(pairs):  # pairs: list[(sign, weight)]
    t = sum(w for _, w in pairs)
    if t <= 0:
        return 0.0
    return max(-1.0, min(1.0, sum(s * w for s, w in pairs) / t))


def bias_old(cells):  # 仅 active，当前公式
    return _ratio([(SIGN[c.direction], c.intensity) for c in cells if c.status == "active"])


def bias_A(cells):  # active+historical+suppressed，当前(已衰减)intensity
    keep = [c for c in cells if c.status in ("active", "historical", "suppressed")]
    return _ratio([(SIGN[c.direction], c.intensity) for c in keep])


def bias_ev(events, period, now, window_days=180):  # 近窗口事件的衰减净方向
    out = []
    for e in events:
        if e.period != period:
            continue
        age = (now - e.pub_date).days
        if age < 0 or age > window_days:
            continue
        out.append((SIGN[e.direction], e.strength * 0.5 ** (age / HL[period])))
    return _ratio(out)


events_all = adv._all_events()
DATES = ["2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31"]

for IND in ["医药生物", "房地产"]:
    ind_events = [e for e in events_all if e.industry == IND]
    print(f"\n========== {IND}  (事件:{len(ind_events)}, 负向:{sum(1 for e in ind_events if e.direction=='negative')}) ==========")
    print(f"{'date':12} | {'OLD(active) L/M/S':22} | {'A(+hist) L/M/S':22} | {'EV(events) L/M/S':22} | negcells(a/h)")
    for ds in DATES:
        dt = datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        store = adv._store_for(dt)
        tick_industry(IND, dt, store)
        cells = list(store.find_cells(industry=IND, statuses=("active", "historical", "suppressed")))
        byp = {p: [c for c in cells if c.period == p] for p in ("long", "mid", "short")}
        old = {p: bias_old(byp[p]) for p in ("long", "mid", "short")}
        A = {p: bias_A(byp[p]) for p in ("long", "mid", "short")}
        EV = {p: bias_ev(ind_events, p, dt) for p in ("long", "mid", "short")}
        na = sum(1 for c in cells if c.direction == "negative" and c.status == "active")
        nh = sum(1 for c in cells if c.direction == "negative" and c.status != "active")
        f = lambda d: f"{d['long']:+.2f}/{d['mid']:+.2f}/{d['short']:+.2f}"
        print(f"{ds:12} | {f(old):22} | {f(A):22} | {f(EV):22} | {na}/{nh}")

# 细看房地产 2024-09-30 的负向 cell 强度，判断 A 为何动/不动
print("\n--- 房地产 2024-09-30 负向 cell 明细 (看 intensity 是否已被衰减殆尽) ---")
dt = datetime(2024, 9, 30, tzinfo=timezone.utc)
store = adv._store_for(dt); tick_industry("房地产", dt, store)
for c in store.find_cells(industry="房地产", statuses=("active", "historical", "suppressed")):
    if c.direction == "negative":
        print(f"  {c.period}/{c.status} intensity={c.intensity:.3f} last_updated={c.last_updated.date()} superseded_by={c.superseded_by}")
