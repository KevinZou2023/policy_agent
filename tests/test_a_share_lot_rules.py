from tradingagents.backtest.portfolio import Portfolio, STOCK_COSTS


def test_target_weight_buy_rounds_down_to_lot_size():
    pf = Portfolio(starting_cash=10_000, costs=STOCK_COSTS)

    side, shares = pf.resolve_target_weight("600519.SH", 1.0, 10.0)

    assert side.value == "buy"
    assert shares > 0
    assert shares % STOCK_COSTS.lot_size == 0


def test_target_weight_sell_can_liquidate_odd_lot_shares():
    pf = Portfolio(starting_cash=0, costs=STOCK_COSTS)
    pos = pf.position("600519.SH")
    pos.shares = 153
    pos.last_price = 10.0

    side, shares = pf.resolve_target_weight("600519.SH", 0.0, 10.0)

    assert side.value == "sell"
    assert shares == 153


def test_target_weight_sell_can_reduce_by_odd_share_count():
    pf = Portfolio(starting_cash=0, costs=STOCK_COSTS)
    pos = pf.position("600519.SH")
    pos.shares = 153
    pos.last_price = 10.0

    side, shares = pf.resolve_target_weight("600519.SH", 0.5, 10.0)

    assert side.value == "sell"
    assert shares == 76
