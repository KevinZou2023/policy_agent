"""Compare policy_gate ON vs OFF on the SAME batch of LLM decisions.

Reads a decision_run's daily_decisions (rating = gated, since the run was
POLICY_GATE_ENABLED=1) plus each raw_decision, then re-extracts the
ungated baseline rating offline. Same raw LLM output → only variable is
the gate. Backtests both + B&H reference.

Usage: python run_policygate_compare.py <decision_run_id> <ticker>
"""
import sys
from collections import Counter
from tradingagents import storage
from backend.services.rating_extractor import extract_rating
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import STOCK_COSTS
from tradingagents.backtest.strategies import RollingDecision, BuyAndHold

RUN_ID = sys.argv[1]
TICKER = sys.argv[2] if len(sys.argv) > 2 else "000002.SZ"
START, END = "2024-01-01", "2024-12-31"

docs = storage.docs()
rows = docs.find("daily_decisions", {"decision_run_id": RUN_ID}, sort=[("trade_date", 1)])
print(f"decision_run {RUN_ID}: {len(rows)} rows")

gated_decisions = {}
baseline_decisions = {}
changed = []
no_raw = 0
for r in rows:
    if r.get("extraction_failed"):
        continue
    td = r["trade_date"]
    gated = r.get("rating")
    raw = r.get("raw_decision", "")
    if not raw:
        no_raw += 1
        if gated:
            gated_decisions[td] = gated
            baseline_decisions[td] = gated
        continue
    base = extract_rating(raw)
    if gated:
        gated_decisions[td] = gated
    if base:
        baseline_decisions[td] = base
    if base and gated and base != gated:
        changed.append((td, base, gated))

print(f"gated: {len(gated_decisions)}, baseline: {len(baseline_decisions)}, rows w/o raw_decision: {no_raw}")
print(f"\n=== policy_gate 改了 {len(changed)} 个决策 (baseline -> gated) ===")
for td, b, g in changed:
    print(f"  {td}: {b:11} -> {g}")

print(f"\n=== baseline rating 分布 ===")
for rt, n in Counter(baseline_decisions.values()).most_common():
    print(f"  {rt:12} {n}")
print(f"=== gated rating 分布 ===")
for rt, n in Counter(gated_decisions.values()).most_common():
    print(f"  {rt:12} {n}")


def run(decisions, label):
    eng = BacktestEngine(
        strategy=RollingDecision(ts_code=TICKER, decisions=decisions),
        universe=[TICKER], start_date=START, end_date=END,
        starting_cash=1_000_000, costs=STOCK_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    )
    r = eng.run()
    m = r.metrics
    print(f"{label:<22} ret={m['total_return']*100:>+7.2f}% sharpe={m['sharpe']:>+6.3f} "
          f"sortino={m['sortino']:>+6.3f} maxDD={m['max_drawdown']*100:>+6.2f}% "
          f"trades={m['trade_count']:>3} fees={m['total_fees']:>6.0f}")
    return m


print(f"\n=== 回测对比 ({TICKER} {START}~{END}) ===")
run(baseline_decisions, "baseline (gate OFF)")
run(gated_decisions, "policy_gate ON")
bah = BacktestEngine(
    strategy=BuyAndHold(ts_code=TICKER), universe=[TICKER], start_date=START, end_date=END,
    starting_cash=1_000_000, costs=STOCK_COSTS, slippage_bps=10,
    liquidate_at_end=True, forbid_limit_up_down=True,
).run()
bm = bah.metrics
print(f"{'B&H reference':<22} ret={bm['total_return']*100:>+7.2f}% sharpe={bm['sharpe']:>+6.3f} "
      f"sortino={bm['sortino']:>+6.3f} maxDD={bm['max_drawdown']*100:>+6.2f}% "
      f"trades={bm['trade_count']:>3} fees={bm['total_fees']:>6.0f}")
