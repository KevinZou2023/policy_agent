"""Offline policy_gate ON/OFF comparison on an EXISTING decision_run.

No LLM. Reads stored ratings (baseline = ungated, since the run was made
with POLICY_GATE_ENABLED=0), applies the gate offline per trade_date
(PIT-safe), then backtests both + B&H reference.

Usage: python run_pg_offline.py <decision_run_id> <ticker>
"""
import os
import sys

os.environ.setdefault("POLICY_GATE_ENABLED", "1")
os.environ.setdefault("POLICY_GATE_EVENTS_PATH", r"E:\policy_gate\exports\policy_events_v2.jsonl")

from collections import Counter
from tradingagents import storage
from tradingagents.integrations.policy_gate_advisor import apply_to_final_signal
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import STOCK_COSTS
from tradingagents.backtest.strategies import RollingDecision, BuyAndHold

RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "58cf64cc4c78"
TICKER = sys.argv[2] if len(sys.argv) > 2 else "000002.SZ"
START, END = "2024-01-01", "2024-12-31"

docs = storage.docs()
rows = docs.find("daily_decisions", {"decision_run_id": RUN_ID}, sort=[("trade_date", 1)])
valid = [r for r in rows if r.get("rating") and not r.get("extraction_failed")]
print(f"run {RUN_ID} ({TICKER}): {len(valid)} baseline decisions")

baseline_decisions = {}
gated_decisions = {}
changed = []
for r in valid:
    td = r["trade_date"]
    base = r["rating"]  # run was ENABLED=0 → stored rating IS the ungated baseline
    gated, adj = apply_to_final_signal(base, TICKER, td)
    baseline_decisions[td] = base
    gated_decisions[td] = gated
    if gated != base:
        changed.append((td, base, gated, (adj or {}).get("reason", "")))

print(f"\n=== policy_gate 改了 {len(changed)}/{len(valid)} 个决策 ===")
for td, b, g, reason in changed:
    print(f"  {td}  {b:11} -> {g:11}  [{reason}]")

print(f"\nbaseline dist: {dict(Counter(baseline_decisions.values()))}")
print(f"gated    dist: {dict(Counter(gated_decisions.values()))}")


def run(decisions, label):
    eng = BacktestEngine(
        strategy=RollingDecision(ts_code=TICKER, decisions=decisions),
        universe=[TICKER], start_date=START, end_date=END,
        starting_cash=1_000_000, costs=STOCK_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    )
    m = eng.run().metrics
    print(f"{label:<22} ret={m['total_return']*100:>+7.2f}% sharpe={m['sharpe']:>+6.3f} "
          f"sortino={m['sortino']:>+6.3f} maxDD={m['max_drawdown']*100:>+6.2f}% "
          f"trades={m['trade_count']:>3} fees={m['total_fees']:>6.0f}")
    return m


print(f"\n=== 回测对比 ({TICKER} {START}~{END}, costs=stock) ===")
b = run(baseline_decisions, "baseline (gate OFF)")
g = run(gated_decisions, "policy_gate ON")
bah = BacktestEngine(
    strategy=BuyAndHold(ts_code=TICKER), universe=[TICKER], start_date=START, end_date=END,
    starting_cash=1_000_000, costs=STOCK_COSTS, slippage_bps=10,
    liquidate_at_end=True, forbid_limit_up_down=True,
).run().metrics
print(f"{'B&H reference':<22} ret={bah['total_return']*100:>+7.2f}% sharpe={bah['sharpe']:>+6.3f} "
      f"sortino={bah['sortino']:>+6.3f} maxDD={bah['max_drawdown']*100:>+6.2f}% trades={bah['trade_count']:>3}")
print(f"\npolicy_gate vs baseline: {(g['total_return']-b['total_return'])*100:+.2f}pp")
