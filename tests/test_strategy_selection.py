"""Deterministic tests for the strategy-selection core (no LLM, no network).

Covers regime features + the five archetypes on synthetic price series, plus the
position→action mapping. The selector itself is an LLM call and isn't tested here.
"""

from tradingagents.baseline.schemas import BaselineAction, StrategyChoice
from tradingagents.baseline.selection_pipeline import _action_from_position
from tradingagents.baseline.strategy_lib import (
    compute_regime_features,
    run_all_strategies,
)


def _closes(prices):
    """Wrap a price list as ascending (date, close) tuples (dates only sort)."""
    return [(f"d{i:03d}", float(p)) for i, p in enumerate(prices)]


def test_uptrend_picks_trend_positions_full():
    closes = _closes([100 + i for i in range(80)])  # strict uptrend
    f = compute_regime_features(closes)
    assert f.available
    assert f.above_ma20 and f.above_ma60
    cand = run_all_strategies(closes, f)
    assert cand[StrategyChoice.TREND_FAST].target_position == 1.0
    assert cand[StrategyChoice.TREND].target_position == 1.0
    assert cand[StrategyChoice.DEFENSIVE].target_position == 0.5
    assert cand[StrategyChoice.CASH].target_position == 0.0
    # Price well above MA20 → mean-reversion fades it → light/zero position.
    assert cand[StrategyChoice.MEAN_REVERT].target_position < 0.5


def test_downtrend_flattens_trend_and_lifts_mean_revert():
    closes = _closes([200 - i for i in range(80)])  # strict downtrend
    f = compute_regime_features(closes)
    assert f.available
    assert not f.above_ma20 and not f.above_ma60
    cand = run_all_strategies(closes, f)
    assert cand[StrategyChoice.TREND_FAST].target_position == 0.0
    assert cand[StrategyChoice.TREND].target_position == 0.0
    assert cand[StrategyChoice.DEFENSIVE].target_position == 0.0
    # Price well below MA20 → mean-reversion buys the dip.
    assert cand[StrategyChoice.MEAN_REVERT].target_position > 0.5


def test_insufficient_history_degrades_to_cash_only():
    closes = _closes([100 + i for i in range(30)])  # < MA60
    f = compute_regime_features(closes)
    assert not f.available
    cand = run_all_strategies(closes, f)
    assert set(cand) == {StrategyChoice.CASH}
    assert cand[StrategyChoice.CASH].target_position == 0.0


def test_drawdown_and_crossings_are_computed():
    # Up then sharp pullback → negative drawdown, some MA20 crossings near the turn.
    prices = [100 + i for i in range(60)] + [160 - 2 * i for i in range(20)]
    f = compute_regime_features(_closes(prices))
    assert f.available
    assert f.drawdown < 0  # below the peak
    assert f.ma20_crossings >= 1


def test_action_mapping():
    assert _action_from_position(0.6) is BaselineAction.BUY
    assert _action_from_position(0.55) is BaselineAction.BUY
    assert _action_from_position(0.4) is BaselineAction.HOLD
    assert _action_from_position(0.2) is BaselineAction.SELL
    assert _action_from_position(0.0) is BaselineAction.SELL
