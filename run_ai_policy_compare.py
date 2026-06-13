"""统一对比: 2024 医药 AI 决策 + 三种事后政策融合方式 (统一 ETF 成本).

都基于同一批 AI 决策 (OFF run dc79a471e86e, trader 没看政策的原始决策):
  1. none       : AI 原始 rating, 无政策
  2. handset    : AI rating × 手设硬门控 (trade_gate 改档 Sell→Hold)
  3. calibrated : AI 目标仓位 × P1事件研究优化倍率 (标定窗学的)

P1 倍率用 walk-forward: 标定 2023 → 应用到 2024 (2024对标定是样本外).
全部 costs=etf, 跟方案二(trader注入,+0.66%)口径一致.
"""
import os
for _k in ("HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy","ALL_PROXY"):
    os.environ.pop(_k, None)
os.environ["POLICY_GATE_ENABLED"]="1"
os.environ["POLICY_GATE_HARD"]="1"
os.environ["POLICY_GATE_EVENTS_PATH"]=r"E:\policy_gate\exports_full\policy_events_3y.jsonl"

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import bisect
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Strategy, Signal
from tradingagents.backtest.strategies import RollingDecision, BuyAndHold
from tradingagents.integrations.policy_gate_advisor import apply_to_final_signal, PolicyGateAdvisor
from tradingagents.backtest.trade_calendar import trading_days

TICKER="512010.SH"; RUN="dc79a471e86e"; START,END="2024-01-01","2024-12-31"
WEIGHT_MAP={"Buy":1.0,"Overweight":0.6,"Hold":None,"Underweight":0.3,"Sell":0.0}

# --- AI 原始决策 ---
rows=storage.docs().find("daily_decisions",{"decision_run_id":RUN},sort=[("trade_date",1)])
ai={r["trade_date"]:r["rating"] for r in rows if r.get("rating") and not r.get("extraction_failed")}
print(f"AI 决策(2024医药): {len(ai)} 天")

# --- 1. handset: 手设硬门控改档 ---
handset_dec={}
for d,rt in ai.items():
    gated,_=apply_to_final_signal(rt, TICKER, d)
    handset_dec[d]=gated

# --- P1 标定倍率: 标定 2023 (2024的样本外) ---
adv=PolicyGateAdvisor(Path(os.environ["POLICY_GATE_EVENTS_PATH"]))
_clo=storage.docs().find("etf_daily",{"ts_code":TICKER},sort=[("trade_date",1)])
CLOSES={f"{str(r['trade_date'])[:4]}-{str(r['trade_date'])[4:6]}-{str(r['trade_date'])[6:8]}":float(r['close']) for r in _clo if r.get('close') is not None}
DATES=sorted(CLOSES)
def fwd(date,n=20):
    i=bisect.bisect_left(DATES,date)
    if i+n>=len(DATES): return None
    return CLOSES[DATES[i+n]]/CLOSES[DATES[i]]-1
def pstate(date):
    dt=datetime.strptime(date,"%Y-%m-%d").replace(tzinfo=timezone.utc)
    adj=adv.judge(TICKER,dt,"Buy")
    st=(adj.reason.split('_')[0]+'_'+adj.reason.split('_')[1]) if adj and '_' in adj.reason else 'none'
    return st
def calibrate(cs,ce):
    by=defaultdict(list)
    for d in [x for x in trading_days(cs,ce) if x in CLOSES]:
        fr=fwd(d)
        if fr is not None: by[pstate(d)].append(fr)
    return {st:(max(0.2,min(1.5,1.0+mean(v)*16)) if len(v)>=5 else 1.0) for st,v in by.items()}
TABLE=calibrate("2023-01-01","2023-12-31")
print(f"P1标定倍率(学2023): {TABLE}")

# --- 策略: AI rating → 仓位, calibrated 模式再 ×倍率 ---
@dataclass
class AIStrat(Strategy):
    ts_code:str=""; decisions:dict=field(default_factory=dict); mode:str="none"; table:dict=field(default_factory=dict)
    _last:float=0.3
    def __post_init__(self): self.name=f"AI-{self.mode}"; self._sorted=sorted(self.decisions)
    def _eff(self,date):
        import bisect as _b; i=_b.bisect_right(self._sorted,date)-1
        return self.decisions[self._sorted[i]] if i>=0 else None
    def on_bar(self,d,bars,p):
        if self.ts_code not in bars: return []
        rt=self._eff(d)
        if rt is None: return []
        w=WEIGHT_MAP.get(rt)
        if w is None: w=self._last
        self._last=w
        if self.mode=="calibrated":
            w=max(0.0,min(1.0, w*self.table.get(pstate(d),1.0)))
        return [Signal(ts_code=self.ts_code,side="buy",target_weight=w,reason=rt)]

def run(strat):
    m=BacktestEngine(strategy=strat,universe=[TICKER],start_date=START,end_date=END,
        starting_cash=1_000_000,costs=ETF_COSTS,slippage_bps=10,
        liquidate_at_end=True,forbid_limit_up_down=True).run().metrics
    return m

print(f"\n=== 2024 医药 AI + 政策融合对比 (costs=etf 统一口径) ===")
print(f"{'方式':<22} {'ret':>8} {'sharpe':>7} {'sortino':>8} {'maxDD':>8} {'trades':>6}")
print("-"*70)
configs=[
    ("1.AI无政策(baseline)", AIStrat(ts_code=TICKER,decisions=ai,mode="none")),
    ("2.AI×手设硬门控",       AIStrat(ts_code=TICKER,decisions=handset_dec,mode="none")),
    ("3.AI×P1优化倍率",       AIStrat(ts_code=TICKER,decisions=ai,mode="calibrated",table=TABLE)),
]
for name,s in configs:
    m=run(s)
    print(f"{name:<22} {m['total_return']*100:>+7.2f}% {m['sharpe']:>+7.3f} {m['sortino']:>+8.3f} {m['max_drawdown']*100:>+7.2f}% {m['trade_count']:>6}")
bah=run(BuyAndHold(ts_code=TICKER))
print(f"{'(参照)B&H':<22} {bah['total_return']*100:>+7.2f}% {bah['sharpe']:>+7.3f} {bah['sortino']:>+8.3f} {bah['max_drawdown']*100:>+7.2f}% {bah['trade_count']:>6}")
print(f"\n(参照)方案二 trader决策时注入政策: ON +0.66% vs OFF -3.74% (另一batch 44f26e66a809)")
