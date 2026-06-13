"""Overlay policy_gate multiplier onto mechanical strategies.

final_weight = clip(mechanical_target * policy_multiplier, 0, 1)

policy_multiplier comes from policy_gate.judge() for the ticker's industry
on each trade_date (PIT-safe per-date store). For 医药 it's 1.3 (利好) or
0.4 (观察). We run each mechanical strategy in two variants — raw vs
policy-overlaid — to isolate whether the gate adds value on top of a
clean, deterministic price strategy.
"""
import os
for _k in ("HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy","ALL_PROXY"):
    os.environ.pop(_k, None)
os.environ["POLICY_GATE_ENABLED"]="1"
os.environ["POLICY_GATE_EVENTS_PATH"]=r"E:\policy_gate\exports\policy_events_v2.jsonl"

from dataclasses import dataclass, field
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Strategy, Signal
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.integrations.policy_gate_advisor import PolicyGateAdvisor

TICKER="512010.SH"; START,END="2024-01-01","2024-12-31"

# --- precompute policy multiplier per trade_date (cache) ---
_adv = PolicyGateAdvisor(Path(os.environ["POLICY_GATE_EVENTS_PATH"]))
_mult_cache: dict[str, float] = {}
def policy_mult(date: str) -> float:
    if date in _mult_cache:
        return _mult_cache[date]
    dt = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    adj = _adv.judge(TICKER, dt, "Buy")
    m = float(getattr(adj, "confidence_multiplier", 1.0)) if adj else 1.0
    _mult_cache[date] = m
    return m


# --- mechanical strategies, each with optional policy overlay ---
@dataclass
class Base(Strategy):
    ts_code: str = ""
    overlay: bool = False
    def _emit(self, date, target, reason):
        if self.overlay:
            target = max(0.0, min(1.0, target * policy_mult(date)))
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=target, reason=reason)]

@dataclass
class MA(Base):
    short: int = 5; long: int = 20
    closes: deque = field(default_factory=lambda: deque(maxlen=20))
    def __post_init__(self): self.closes=deque(maxlen=self.long); self.name="MA(5,20)"
    def on_bar(self, d, bars, p):
        b=bars.get(self.ts_code)
        if not b or b.get("close") is None: return []
        self.closes.append(b["close"])
        if len(self.closes)<self.long: return []
        t=1.0 if sum(list(self.closes)[-self.short:])/self.short > sum(self.closes)/self.long else 0.0
        return self._emit(d,t,"MA")

@dataclass
class MACD(Base):
    ef: float=None; es: float=None; dea: float=None
    def __post_init__(self): self.name="MACD"
    def on_bar(self,d,bars,p):
        b=bars.get(self.ts_code)
        if not b or b.get("close") is None: return []
        c=b["close"]; self.ef=c if self.ef is None else self.ef+2/13*(c-self.ef); self.es=c if self.es is None else self.es+2/27*(c-self.es)
        dif=self.ef-self.es; self.dea=dif if self.dea is None else self.dea+2/10*(dif-self.dea)
        return self._emit(d, 1.0 if dif>self.dea else 0.0, "MACD")

@dataclass
class RSI(Base):
    period:int=14; pc:float=None
    g:deque=field(default_factory=lambda:deque(maxlen=14)); l:deque=field(default_factory=lambda:deque(maxlen=14)); ct:float=0.0
    def __post_init__(self): self.g=deque(maxlen=self.period); self.l=deque(maxlen=self.period); self.name="RSI(14)"
    def on_bar(self,d,bars,p):
        b=bars.get(self.ts_code)
        if not b or b.get("close") is None: return []
        c=b["close"]
        if self.pc is None: self.pc=c; return []
        dd=c-self.pc; self.g.append(max(dd,0)); self.l.append(abs(min(dd,0))); self.pc=c
        if len(self.g)<self.period: return []
        ag=sum(self.g)/self.period; al=sum(self.l)/self.period; rsi=100 if al==0 else 100-100/(1+ag/al)
        if rsi<30: self.ct=1.0
        elif rsi>70: self.ct=0.0
        return self._emit(d, self.ct, "RSI")

@dataclass
class Mom(Base):
    lb:int=20; closes:deque=field(default_factory=lambda:deque(maxlen=21))
    def __post_init__(self): self.closes=deque(maxlen=self.lb+1); self.name="Mom(20)"
    def on_bar(self,d,bars,p):
        b=bars.get(self.ts_code)
        if not b or b.get("close") is None: return []
        self.closes.append(b["close"])
        if len(self.closes)<self.lb+1: return []
        return self._emit(d, 1.0 if self.closes[-1]/self.closes[0]-1>0 else 0.0, "Mom")

@dataclass
class MR(Base):
    w:int=20; band:float=0.03; closes:deque=field(default_factory=lambda:deque(maxlen=20)); ct:float=0.0
    def __post_init__(self): self.closes=deque(maxlen=self.w); self.name="MeanRev"
    def on_bar(self,d,bars,p):
        b=bars.get(self.ts_code)
        if not b or b.get("close") is None: return []
        self.closes.append(b["close"])
        if len(self.closes)<self.w: return []
        ma=sum(self.closes)/self.w; c=b["close"]
        if c<ma*(1-self.band): self.ct=1.0
        elif c>ma*(1+self.band): self.ct=0.0
        return self._emit(d, self.ct, "MR")

STRATS = [("MA(5,20)",MA),("MACD",MACD),("RSI(14)",RSI),("Mom(20)",Mom),("MeanRev",MR)]

def run(strat):
    m=BacktestEngine(strategy=strat, universe=[TICKER], start_date=START, end_date=END,
        starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True).run().metrics
    return m

print(f"=== 政策倍率叠加 (512010 医药ETF 2024, mult: 利好1.3/观察0.4) ===\n")
print(f"{'策略':<12} {'原版ret':>9} {'×政策ret':>10} {'Δ':>8}  {'原sharpe':>9} {'×政sharpe':>10}")
print("-"*70)
for name, cls in STRATS:
    raw = run(cls(ts_code=TICKER, overlay=False))
    ov  = run(cls(ts_code=TICKER, overlay=True))
    dr = (ov['total_return']-raw['total_return'])*100
    print(f"{name:<12} {raw['total_return']*100:>+8.2f}% {ov['total_return']*100:>+9.2f}% {dr:>+7.2f}pp  {raw['sharpe']:>+9.3f} {ov['sharpe']:>+10.3f}")

# B&H + B&H×policy 作参照(B&H 恒满仓,叠政策=纯政策择时)
bah_raw = run(BuyAndHold(ts_code=TICKER))
@dataclass
class BAHov(Base):
    _done:bool=False
    def __post_init__(self): self.name="B&H×政策"
    def on_bar(self,d,bars,p):
        b=bars.get(self.ts_code)
        if not b or b.get("close") is None: return []
        return self._emit(d, 1.0, "BAH")  # 恒定目标1.0,叠政策倍率
bah_ov = run(BAHov(ts_code=TICKER, overlay=True))
print("-"*70)
print(f"{'B&H':<12} {bah_raw['total_return']*100:>+8.2f}% {bah_ov['total_return']*100:>+9.2f}% {(bah_ov['total_return']-bah_raw['total_return'])*100:>+7.2f}pp  {bah_raw['sharpe']:>+9.3f} {bah_ov['sharpe']:>+10.3f}")
