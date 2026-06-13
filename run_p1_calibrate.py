"""P1 concept validation: event-study calibrated policy multipliers,
walk-forward validated. Single industry (医药 512010).

Core idea: instead of hand-set 1.3/0.4, CALIBRATE each policy-state's
multiplier from "what the industry index actually did N days after
entering that state" — measured ONLY in the calibration window. Then
apply those multipliers out-of-sample.

Walk-forward folds:
    calibrate 2023        → validate 2024
    calibrate 2023-2024   → validate 2025  (true OOS, never seen)

Baselines compared in each validation window:
    - no_policy     : mechanical strategy raw
    - handset       : mechanical × hand-set multiplier (1.3/0.4 from trade_gate)
    - calibrated    : mechanical × event-study multiplier (learned in-fold)
"""
import os
for _k in ("HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy","ALL_PROXY"):
    os.environ.pop(_k, None)
os.environ["POLICY_GATE_ENABLED"]="1"
os.environ["POLICY_GATE_EVENTS_PATH"]=r"E:\policy_gate\exports_full\policy_events_3y.jsonl"

from dataclasses import dataclass, field
from collections import deque, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from statistics import mean, pstdev
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Strategy, Signal
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.integrations.policy_gate_advisor import PolicyGateAdvisor
from tradingagents.backtest.trade_calendar import trading_days

TICKER="512010.SH"
EVENTS=r"E:\policy_gate\exports_full\policy_events_3y.jsonl"
HORIZON=20  # 政策状态后看 20 个交易日的行业收益

# --- 行业指数日收益(用 512010 close 当医药指数代理) ---
def load_closes():
    rows=storage.docs().find('etf_daily',{'ts_code':TICKER},sort=[('trade_date',1)])
    out={}
    for r in rows:
        td=str(r['trade_date']); iso=f"{td[:4]}-{td[4:6]}-{td[6:8]}"
        if r.get('close') is not None: out[iso]=float(r['close'])
    return out
CLOSES=load_closes()
DATES=sorted(CLOSES)

def fwd_return(date, n=HORIZON):
    """date 之后 n 个交易日的收益 (date 不在交易日则取下一个)。"""
    import bisect
    i=bisect.bisect_left(DATES,date)
    if i>=len(DATES): return None
    if i+n>=len(DATES): return None
    return CLOSES[DATES[i+n]]/CLOSES[DATES[i]]-1

# --- policy state per date (cache) ---
_adv=PolicyGateAdvisor(Path(EVENTS))
_state_cache={}
def policy_state(date):
    if date in _state_cache: return _state_cache[date]
    dt=datetime.strptime(date,"%Y-%m-%d").replace(tzinfo=timezone.utc)
    adj=_adv.judge(TICKER,dt,"Buy")
    # 用 reason 区分状态(judge 输出 reason 含状态名)
    st = (adj.reason.split('_')[0]+'_'+adj.reason.split('_')[1]) if adj and '_' in adj.reason else 'none'
    handset = float(getattr(adj,'confidence_multiplier',1.0)) if adj else 1.0
    _state_cache[date]=(st,handset)
    return _state_cache[date]

# --- 事件研究法标定: 在标定窗口, 每个state后HORIZON日收益 → 倍率 ---
def calibrate(cal_start, cal_end):
    """返回 {state: calibrated_mult}。倍率 = clip(1 + k*mean_fwd_ret*scale, 0.2, 1.5)。"""
    days=[d for d in trading_days(cal_start,cal_end) if d in CLOSES]
    by_state=defaultdict(list)
    for d in days:
        st,_=policy_state(d)
        fr=fwd_return(d)
        if fr is not None: by_state[st].append(fr)
    table={}
    for st,rets in by_state.items():
        if len(rets)<5: table[st]=1.0; continue
        mu=mean(rets)
        # 把"后续平均收益"映射到倍率: 正收益→加仓, 负→减仓。
        # scale 让 ±3% 的月收益大致对应 ±0.5 的倍率偏移。
        mult=max(0.2,min(1.5, 1.0 + mu*16))
        table[st]=round(mult,3)
    return table, {st:(len(by_state[st]),round(mean(by_state[st])*100,2)) for st in by_state}

# --- 机械策略(MeanRev,医药最优) + 倍率叠加 ---
@dataclass
class MR(Strategy):
    ts_code:str=""; w:int=20; band:float=0.03; mode:str="none"; table:dict=field(default_factory=dict)
    closes:deque=field(default_factory=lambda:deque(maxlen=20)); ct:float=0.0
    def __post_init__(self): self.closes=deque(maxlen=self.w); self.name=f"MR-{self.mode}"
    def on_bar(self,d,bars,p):
        b=bars.get(self.ts_code)
        if not b or b.get("close") is None: return []
        self.closes.append(b["close"])
        if len(self.closes)<self.w: return []
        ma=sum(self.closes)/self.w; c=b["close"]
        if c<ma*(1-self.band): self.ct=1.0
        elif c>ma*(1+self.band): self.ct=0.0
        t=self.ct
        if self.mode!="none":
            st,handset=policy_state(d)
            m = handset if self.mode=="handset" else self.table.get(st,1.0)
            t=max(0.0,min(1.0,t*m))
        return [Signal(ts_code=self.ts_code,side="buy",target_weight=t,reason="MR")]

def run(mode, table, start, end):
    s=MR(ts_code=TICKER, mode=mode, table=table)
    m=BacktestEngine(strategy=s,universe=[TICKER],start_date=start,end_date=end,
        starting_cash=1_000_000,costs=ETF_COSTS,slippage_bps=10,
        liquidate_at_end=True,forbid_limit_up_down=True).run().metrics
    return m

FOLDS=[("2023-01-01","2023-12-31","2024-01-01","2024-12-31","fold1: cal2023→val2024"),
       ("2023-01-01","2024-12-31","2025-01-01","2025-12-31","fold2: cal2023-24→val2025(真OOS)")]

for cs,ce,vs,ve,tag in FOLDS:
    table,diag=calibrate(cs,ce)
    print(f"\n{'='*70}\n{tag}")
    print(f"  标定倍率表(事件研究 {HORIZON}日): {table}")
    print(f"  各状态样本数+后续{HORIZON}日均收益%: {diag}")
    print(f"  --- 验证窗口 {vs}~{ve} (MeanRev医药) ---")
    for mode in ["none","handset","calibrated"]:
        m=run(mode,table,vs,ve)
        print(f"    {mode:<11} ret={m['total_return']*100:>+7.2f}% sharpe={m['sharpe']:>+6.3f} maxDD={m['max_drawdown']*100:>+6.2f}% trades={m['trade_count']}")
