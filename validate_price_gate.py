"""零风险离线验证「价格确认门」的择时半边(纯价格+政策倍率，无 LLM）。
规则:政策看多的板块，只在价格站上均线时才做多，跌破则空仓。
对照 B&H(=无脑听多、永远满仓)。看价格门能否在房地产(涨)接近 B&H、同时在医药(跌)不亏。"""
import io
from datetime import datetime, timezone

import pandas as pd
import tradingagents
from tradingagents.agents.utils.core_stock_tools import get_stock_data
from tradingagents.backtest.engine import BacktestEngine
from tradingagents.backtest.portfolio import ETF_COSTS
from tradingagents.backtest.strategies import BuyAndHold
from tradingagents.backtest.strategy_base import Signal, Strategy
from tradingagents.baseline.config import BaselineConfig
from tradingagents.baseline.policy_node import _get_advisor
from dataclasses import dataclass, field

adv = _get_advisor(BaselineConfig().policy_events_path)
START, END = "2024-01-01", "2024-12-31"


@dataclass
class TargetWeightSeries(Strategy):
    ts_code: str = ""
    weights: dict = field(default_factory=dict)
    rebalance_threshold: float = 0.03

    def __post_init__(self):
        self._sorted = sorted(self.weights)
        self.name = f"tw[{self.ts_code}]"
        self.state.setdefault("current_target", 0.0)

    def _eff(self, date):
        for d in reversed(self._sorted):
            if d <= date:
                return self.weights[d]
        return None

    def on_bar(self, date, bars, portfolio):
        if self.ts_code not in bars:
            return []
        tgt = self._eff(date)
        if tgt is None:
            return []
        eq = portfolio.equity()
        cur = portfolio.position(self.ts_code).market_value() / eq if eq > 0 else 0.0
        if abs(cur - tgt) < self.rebalance_threshold:
            return []
        return [Signal(ts_code=self.ts_code, side="buy", target_weight=tgt, reason=date)]


def load_closes(ticker):
    txt = get_stock_data.func(ticker, START, END)
    df = pd.read_csv(io.StringIO(txt), comment="#")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"]).reset_index(drop=True)
    return df


def policy_mult(ticker, date):
    dt = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    try:
        adj = adv.judge(ticker, dt, "Buy")
        return adj.confidence_multiplier if adj else 1.0
    except Exception:
        return 1.0


def bt(ticker, strat):
    m = BacktestEngine(
        strategy=strat, universe=[ticker], start_date=START, end_date=END,
        starting_cash=1_000_000, costs=ETF_COSTS, slippage_bps=10,
        liquidate_at_end=True, forbid_limit_up_down=True,
    ).run().metrics
    return m


for TICKER, NAME in [("512010.SH", "医药(跌)"), ("512200.SH", "房地产(涨)")]:
    df = load_closes(TICKER)
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()
    dates = df["Date"].tolist()
    mult = {d: policy_mult(TICKER, d) for d in dates}

    def make(rule):
        w = {}
        for _, r in df.iterrows():
            d, c, ma20, ma50, mu = r["Date"], r["Close"], r["MA20"], r["MA50"], mult[r["Date"]]
            if rule == "ma20":
                w[d] = 1.0 if (pd.notna(ma20) and c > ma20) else 0.0
            elif rule == "ma50":
                w[d] = 1.0 if (pd.notna(ma50) and c > ma50) else 0.0
            elif rule == "mult_ma50":
                base = min(1.0, max(0.0, mu))  # 政策倍率(看多→可能>1，截到1)
                w[d] = base if (pd.notna(ma50) and c > ma50) else 0.0
        return w

    print(f"\n========== {TICKER} {NAME} (政策倍率均值={sum(mult.values())/len(mult):.2f}) ==========")
    bnh = bt(TICKER, BuyAndHold(ts_code=TICKER))
    print(f"{'B&H(无脑听多/满仓)':<26} ret={bnh['total_return']*100:>+7.2f}%  sharpe={bnh['sharpe']:>+6.3f}  maxDD={bnh['max_drawdown']*100:>+6.2f}%")
    for rule, lab in [("ma20", "价格门 MA20"), ("ma50", "价格门 MA50"), ("mult_ma50", "政策倍率×价格门MA50")]:
        m = bt(TICKER, TargetWeightSeries(ts_code=TICKER, weights=make(rule)))
        print(f"{lab:<26} ret={m['total_return']*100:>+7.2f}%  sharpe={m['sharpe']:>+6.3f}  maxDD={m['max_drawdown']*100:>+6.2f}%  trades={m['trade_count']}")
