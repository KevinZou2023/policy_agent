"""Audit all sectors' net policy bias (post-gatefix) — non-LLM deterministic scan.

Shows which sectors have policy support (+bias) vs opposition (-bias).
Reveals whether clearing/shallow cleaning is skewing signal distribution.
"""
from collections import Counter
from datetime import datetime, timezone

import tradingagents
from tradingagents.baseline.config import BaselineConfig
from tradingagents.baseline.policy_node import _get_advisor
from policy_gate import conflict, state_machine
from policy_gate.pipeline import tick_industry

adv = _get_advisor(BaselineConfig().policy_events_path)
events = adv._all_events()
inds = Counter(e.industry for e in events)

DATES = ["2024-06-30", "2024-12-31"]
rows = []
for ind, n in inds.items():
    if n < 20:
        continue
    ev = [e for e in events if e.industry == ind]
    pos = sum(1 for e in ev if e.direction == "positive")
    neg = sum(1 for e in ev if e.direction == "negative")
    biases = {}
    for ds in DATES:
        dt = datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        store = adv._store_for(dt)
        tick_industry(ind, dt, store)
        rep = conflict.detect(ind, store)
        st = state_machine.compute_state(ind, store, rep, dt)
        biases[ds] = (st.long_bias + st.mid_bias) / 2  # 中长期净 stance
    net = min(biases.values())
    rows.append((ind, n, pos, neg, biases["2024-06-30"], biases["2024-12-31"], net))

rows.sort(key=lambda r: r[6])
print(f"{'行业':<10} {'事件':>4} {'正':>4} {'负':>4} {'负比':>5} | {'净bias 6/30':>10} {'12/31':>7} {'最空':>6}")
print("-" * 70)
for ind, n, pos, neg, b6, b12, net in rows:
    negpct = neg / n
    flag = "  ← 净看空!" if net < -0.05 else ("  ~中性" if net < 0.2 else "")
    print(f"{ind:<10} {n:>4} {pos:>4} {neg:>4} {negpct:>5.0%} | {b6:>+10.2f} {b12:>+7.2f} {net:>+6.2f}{flag}")

bearish = [r for r in rows if r[6] < -0.05]
neutralish = [r for r in rows if -0.05 <= r[6] < 0.2]
print(f"\n共 {len(rows)} 个行业(≥20事件): 净看空 {len(bearish)} 个, 中性偏弱 {len(neutralish)} 个, 其余净看多 {len(rows)-len(bearish)-len(neutralish)} 个")
if bearish:
    print("净看空板块(可用来验政策方向价值):", [r[0] for r in bearish])
