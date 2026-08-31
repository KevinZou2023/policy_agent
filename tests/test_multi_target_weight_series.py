from types import SimpleNamespace

from tradingagents.backtest.strategies import MultiTargetWeightSeries


class FakePosition:
    def __init__(self, value):
        self._value = value

    def market_value(self):
        return self._value


class FakePortfolio:
    def __init__(self, values, equity=1_000.0):
        self.values = values
        self._equity = equity

    def equity(self):
        return self._equity

    def position(self, ticker):
        return FakePosition(self.values.get(ticker, 0.0))


def test_multi_target_series_uses_shared_portfolio_weights_and_sells_first():
    strategy = MultiTargetWeightSeries(
        weights={
            "AAA": {"2025-01-02": 0.2},
            "BBB": {"2025-01-02": 0.3},
        },
        rebalance_threshold=0.001,
    )
    portfolio = FakePortfolio({"AAA": 400.0, "BBB": 100.0})
    signals = strategy.on_bar(
        "2025-01-02",
        {"AAA": SimpleNamespace(), "BBB": SimpleNamespace()},
        portfolio,
    )
    assert [signal.ts_code for signal in signals] == ["AAA", "BBB"]
    assert [signal.target_weight for signal in signals] == [0.2, 0.3]


def test_multi_target_series_carries_last_target_forward():
    strategy = MultiTargetWeightSeries(
        weights={"AAA": {"2025-01-02": 0.2}},
        rebalance_threshold=0.001,
    )
    signals = strategy.on_bar(
        "2025-01-03",
        {"AAA": SimpleNamespace()},
        FakePortfolio({"AAA": 0.0}),
    )
    assert len(signals) == 1
    assert signals[0].target_weight == 0.2
