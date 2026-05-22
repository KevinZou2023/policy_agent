"""Generic ticker comparison: AI (default + O=0.8/U=0.2) vs B&H vs 5 traditional strategies.

Usage:
    python run_ticker_compare.py <ticker> <decision_run_id> [start] [end]

Example:
    python run_ticker_compare.py 000725.SZ 94593a884881 2024-01-01 2024-12-31
"""
import sys
from dataclasses import dataclass, field
from collections import deque, Counter, defaultdict
from tradingagents import storage
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import STOCK_COSTS
from tradingagents.backtest.strategy_base import Strategy, Signal
from tradingagents.backtest.strategies import RollingDecision, BuyAndHold


@dataclass
class MovingAverage(Strategy):
    ts_code: str = ""
    short: int = 5
    long: int = 20
    closes: deque = field(default_factory=lambda: deque(maxlen=20))

    def __post_init__(self):
        self.closes = deque(maxlen=self.long)
        self.name = f"MA({self.short},{self.long})"

    def on_bar(self, date, bars, portfolio):
        b = bars.get(self.ts_code)
        if not b or b.get("close") is None:
            return []
        self.closes.append(b["close"])
        if len(self.closes) < self.long:
            return []
        ma_s = sum(list(self.closes)[-self.short:]) / self.short
        ma_l = sum(self.closes) / self.long
        return [Signal(ts_code=self.ts_code, side="buy",
                       target_weight=(1.0 if ma_s > ma_l else 0.0), reason="MA")]


@dataclass
class MACD(Strategy):
    ts_code: str = ""
    fast: int = 12
    slow: int = 26
    sig: int = 9
    ema_f: float = None
    ema_s: float = None
    dea: float = None

    def __post_init__(self):
        self.name = "MACD"

    def on_bar(self, date, bars, portfolio):
        b = bars.get(self.ts_code)
        if not b or b.get("close") is None:
            return []
        c = b["close"]
        kf, ks, kd = 2/(self.fast+1), 2/(self.slow+1), 2/(self.sig+1)
        self.ema_f = c if self.ema_f is None else self.ema_f + kf*(c-self.ema_f)
        self.ema_s = c if self.ema_s is None else self.ema_s + ks*(c-self.ema_s)
        dif = self.ema_f - self.ema_s
        self.dea = dif if self.dea is None else self.dea + kd*(dif-self.dea)
        return [Signal(ts_code=self.ts_code, side="buy",
                       target_weight=(1.0 if dif > self.dea else 0.0), reason="MACD")]


@dataclass
class RSI(Strategy):
    ts_code: str = ""
    period: int = 14
    oversold: float = 30
    overbought: float = 70
    prev_close: float = None
    gains: deque = field(default_factory=lambda: deque(maxlen=14))
    losses: deque = field(default_factory=lambda: deque(maxlen=14))
    current_target: float = 0.0

    def __post_init__(self):
        self.gains = deque(maxlen=self.period)
        self.losses = deque(maxlen=self.period)
        self.name = "RSI(14)"

    def on_bar(self, date, bars, portfolio):
        b = bars.get(self.ts_code)
        if not b or b.get("close") is None:
            return []
        c = b["close"]
        if self.prev_close is None:
            self.prev_close = c
            return []
        d = c - self.prev_close
        self.gains.append(max(d, 0))
        self.losses.append(abs(min(d, 0)))
        self.prev_close = c
        if len(self.gains) < self.period:
            return []
        ag = sum(self.gains)/self.period
        al = sum(self.losses)/self.period
        rsi = 100 if al == 0 else 100 - 100/(1 + ag/al)
        if rsi < self.oversold:
            self.current_target = 1.0
        elif rsi > self.overbought:
            self.current_target = 0.0
        return [Signal(ts_code=self.ts_code, side="buy",
                       target_weight=self.current_target, reason=f"RSI={rsi:.1f}")]


@dataclass
class Momentum(Strategy):
    ts_code: str = ""
    lookback: int = 20
    closes: deque = field(default_factory=lambda: deque(maxlen=21))

    def __post_init__(self):
        self.closes = deque(maxlen=self.lookback+1)
        self.name = f"Mom({self.lookback})"

    def on_bar(self, date, bars, portfolio):
        b = bars.get(self.ts_code)
        if not b or b.get("close") is None:
            return []
        self.closes.append(b["close"])
        if len(self.closes) < self.lookback+1:
            return []
        ret = self.closes[-1]/self.closes[0] - 1
        return [Signal(ts_code=self.ts_code, side="buy",
                       target_weight=(1.0 if ret > 0 else 0.0), reason="mom")]


@dataclass
class MeanReversion(Strategy):
    ts_code: str = ""
    window: int = 20
    band: float = 0.03
    closes: deque = field(default_factory=lambda: deque(maxlen=20))
    current_target: float = 0.0

    def __post_init__(self):
        self.closes = deque(maxlen=self.window)
        self.name = "MeanRev"

    def on_bar(self, date, bars, portfolio):
        b = bars.get(self.ts_code)
        if not b or b.get("close") is None:
            return []
        self.closes.append(b["close"])
        if len(self.closes) < self.window:
            return []
        ma = sum(self.closes)/self.window
        c = b["close"]
        if c < ma*(1-self.band):
            self.current_target = 1.0
        elif c > ma*(1+self.band):
            self.current_target = 0.0
        return [Signal(ts_code=self.ts_code, side="buy",
                       target_weight=self.current_target, reason="MR")]


def main():
    if len(sys.argv) < 3:
        print("Usage: python run_ticker_compare.py <ticker> <decision_run_id> [start=2024-01-01] [end=2024-12-31]")
        sys.exit(2)

    TICKER = sys.argv[1]
    DECISION_RUN_ID = sys.argv[2]
    START = sys.argv[3] if len(sys.argv) > 3 else "2024-01-01"
    END = sys.argv[4] if len(sys.argv) > 4 else "2024-12-31"

    docs = storage.docs()
    rows = docs.find("daily_decisions", {"decision_run_id": DECISION_RUN_ID}, sort=[("trade_date", 1)])
    valid = [r for r in rows if r.get("rating") and not r.get("extraction_failed")]
    decisions = {r["trade_date"]: r["rating"] for r in valid}
    print(f"== {TICKER} {START}..{END} ==")
    print(f"AI decisions: {len(decisions)} ({len(rows)-len(valid)} failed)")

    c = Counter(d["rating"] for d in valid)
    total_v = max(len(valid), 1)
    print("rating distribution:")
    for r, n in c.most_common():
        print(f"  {r:<13} {n:3} ({n/total_v*100:5.1f}%)")

    wmap_opt = {"Buy": 1.0, "Overweight": 0.8, "Hold": None, "Underweight": 0.2, "Sell": 0.0}

    strategies = [
        ("AI O=0.8 U=0.2", RollingDecision(ts_code=TICKER, decisions=decisions, weight_map=wmap_opt)),
        ("AI default",     RollingDecision(ts_code=TICKER, decisions=decisions)),
        ("B&H",            BuyAndHold(ts_code=TICKER)),
        ("MA(5,20)",       MovingAverage(ts_code=TICKER, short=5, long=20)),
        ("MACD",           MACD(ts_code=TICKER)),
        ("RSI(14)",        RSI(ts_code=TICKER)),
        ("Mom(20)",        Momentum(ts_code=TICKER, lookback=20)),
        ("MeanRev",        MeanReversion(ts_code=TICKER, window=20, band=0.03)),
    ]

    print(f"\nRunning 8 strategies on {TICKER}...")
    results = []
    for label, strat in strategies:
        eng = BacktestEngine(strategy=strat, universe=[TICKER], start_date=START, end_date=END,
                             starting_cash=1_000_000, costs=STOCK_COSTS, slippage_bps=10,
                             liquidate_at_end=True, forbid_limit_up_down=True)
        r = eng.run()
        results.append((label, r))
        print(f"  {label:<18} ret={r.metrics['total_return']*100:+7.2f}% trades={r.metrics['trade_count']:3} done")

    print()
    print(f"{'strategy':<18} {'ret':>8} {'cagr':>8} {'sharpe':>7} {'sortino':>8} {'maxDD':>8} {'ddDays':>7} {'calmar':>7} {'win':>5} {'trades':>6} {'turnov':>7} {'fees':>6}")
    print("-"*130)
    results.sort(key=lambda x: -x[1].metrics["total_return"])
    for label, r in results:
        m = r.metrics
        print(f"{label:<18} {m['total_return']*100:>+7.2f}% {m['cagr']*100:>+7.2f}% {m['sharpe']:>+7.3f} {m['sortino']:>+8.3f} {m['max_drawdown']*100:>+7.2f}% {m['drawdown_days']:>7} {m['calmar']:>+7.3f} {m['win_rate']*100:>4.0f}% {m['trade_count']:>6} {m['turnover']:>7.2f} {m['total_fees']:>6.0f}")

    print(f"\n=== AI (O=0.8 U=0.2) vs B&H Monthly ===")
    ai_run = next(r for l, r in results if l == "AI O=0.8 U=0.2")
    bah_run = next(r for l, r in results if l == "B&H")
    ai_e = {p["date"][:7]: p["equity"] for p in ai_run.equity_curve}
    bah_e = {p["date"][:7]: p["equity"] for p in bah_run.equity_curve}
    rating_by_m = defaultdict(Counter)
    for r in valid:
        rating_by_m[r["trade_date"][:7]][r["rating"]] += 1
    months = sorted(set(ai_e) & set(bah_e))
    prev_ai = 1_000_000
    prev_bah = 1_000_000
    print(f"{'month':<8} {'B&H_eq':>10} {'AI_eq':>10} {'B&H_MoM':>9} {'AI_MoM':>9} {'diff':>9}  rating")
    for m in months:
        ai_v = ai_e[m]
        bah_v = bah_e[m]
        ai_r = (ai_v/prev_ai - 1)*100
        bah_r = (bah_v/prev_bah - 1)*100
        cnt = rating_by_m[m]
        dist = " ".join(f"{rt[0]}={n}" for rt, n in cnt.most_common())
        flag = " *AI win" if ai_r > bah_r else ""
        print(f"{m:<8} {bah_v:>10,.0f} {ai_v:>10,.0f} {bah_r:>+8.2f}% {ai_r:>+8.2f}% {ai_r-bah_r:>+8.2f}pp  {dist}{flag}")
        prev_ai = ai_v
        prev_bah = bah_v


if __name__ == "__main__":
    main()
