"""Plan B compare: ON (trader sees policy) vs OFF (no policy) on medical ETF.
Both runs already done — just backtest both decision sets + traditionals + B&H.
"""
import sys
from collections import deque, Counter
from dataclasses import dataclass, field
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategy_base import Strategy, Signal
from tradingagents.backtest.strategies import RollingDecision, BuyAndHold

TICKER='512010.SH'; START,END='2024-01-01','2024-12-31'
OFF_RUN='dc79a471e86e'; ON_RUN='44f26e66a809'

def decisions(run):
    rows=storage.docs().find('daily_decisions',{'decision_run_id':run},sort=[('trade_date',1)])
    v=[r for r in rows if r.get('rating') and not r.get('extraction_failed')]
    return {r['trade_date']:r['rating'] for r in v}, Counter(r['rating'] for r in v)

off_d,off_c=decisions(OFF_RUN); on_d,on_c=decisions(ON_RUN)
print(f"OFF(无政策): {len(off_d)} 决策  {dict(off_c)}")
print(f"ON (有政策): {len(on_d)} 决策  {dict(on_c)}")
# 同日 rating 差异
common=set(off_d)&set(on_d)
diff=[(d,off_d[d],on_d[d]) for d in sorted(common) if off_d[d]!=on_d[d]]
print(f"\n同日共有 {len(common)} 天, 政策改变了 {len(diff)} 天的 rating ({len(diff)/len(common)*100:.0f}%)")
for d,o,n in diff[:15]: print(f"  {d}: {o} → {n}")

def run(dec,label):
    eng=BacktestEngine(strategy=RollingDecision(ts_code=TICKER,decisions=dec),universe=[TICKER],
        start_date=START,end_date=END,starting_cash=1_000_000,costs=ETF_COSTS,slippage_bps=10,
        liquidate_at_end=True,forbid_limit_up_down=True)
    m=eng.run().metrics
    print(f"{label:<20} ret={m['total_return']*100:>+7.2f}% sharpe={m['sharpe']:>+6.3f} sortino={m['sortino']:>+6.3f} maxDD={m['max_drawdown']*100:>+6.2f}% trades={m['trade_count']:>3}")
    return m

print(f"\n=== 回测对比 (512010 医药ETF {START}~{END}, costs=etf) ===")
run(off_d,"OFF 无政策")
run(on_d,"ON 政策注入")
bah=BacktestEngine(strategy=BuyAndHold(ts_code=TICKER),universe=[TICKER],start_date=START,end_date=END,
    starting_cash=1_000_000,costs=ETF_COSTS,slippage_bps=10,liquidate_at_end=True,forbid_limit_up_down=True).run().metrics
print(f"{'B&H 基准':<20} ret={bah['total_return']*100:>+7.2f}% sharpe={bah['sharpe']:>+6.3f} sortino={bah['sortino']:>+6.3f} maxDD={bah['max_drawdown']*100:>+6.2f}% trades={bah['trade_count']:>3}")
