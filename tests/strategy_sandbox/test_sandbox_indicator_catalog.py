"""Tests for the indicators a sandbox strategy can use."""

from __future__ import annotations

import numpy as np
import pytest

import strategy_sandbox  # noqa: F401 - puts the strategies' own helpers on the import path
from strategy_sandbox.candle_store import IndexCandles
from strategy_sandbox.indicator_catalog import CATALOG, compute, defaults

# isort: split
import misc_strategy_common as strategies_own
from regime_common import attach_opening_range


@pytest.fixture(scope="module")
def candles(wandering_minutes):
    return IndexCandles(wandering_minutes)


@pytest.mark.parametrize("size", [5, 60])
@pytest.mark.parametrize("indicator", sorted(CATALOG))
def test_no_value_ever_changes_when_later_candles_arrive(wandering_minutes, indicator, size):
    """The rule that makes a backtest honest: nothing may see the future.

    Each indicator is computed on the full history and again on a history cut in the
    middle of a session. Every value they share must be identical.
    """

    cut = 375 * 21 + 140  # 21 whole sessions plus part of the next
    whole = IndexCandles(wandering_minutes).bars(size)
    partial = IndexCandles(wandering_minutes.iloc[:cut].reset_index(drop=True)).bars(size)
    known = len(partial.frame)
    for name, values in compute(partial, indicator, defaults(indicator)).items():
        full = compute(whole, indicator, defaults(indicator))[name]
        assert len(full) == len(whole.frame)
        np.testing.assert_allclose(values, full[:known], rtol=0, atol=1e-9, err_msg=f"{indicator}.{name}")
        assert np.isfinite(values).any(), f"{indicator}.{name} never has a value; this checks nothing"


def test_the_averages_are_the_ones_the_live_strategies_use(candles):
    bars = candles.bars(5)
    close = bars.frame["close"]
    np.testing.assert_array_equal(compute(bars, "ema", {"period": 21})["ema"], strategies_own.ema(close, 21))
    np.testing.assert_array_equal(compute(bars, "rsi", {"period": 14})["rsi"], strategies_own.rsi(close, 14))
    line, _direction = strategies_own.supertrend(bars.frame, 10, 3.0)
    np.testing.assert_array_equal(compute(bars, "supertrend", {"period": 10, "multiplier": 3})["supertrend"], line)


def test_yesterdays_levels_come_from_the_whole_previous_session(candles, wandering_minutes):
    bars = candles.bars(60)
    days = wandering_minutes.groupby(wandering_minutes["timestamp"].dt.date)
    high, low, close = days["high"].max().iloc[0], days["low"].min().iloc[0], days["close"].last().iloc[0]
    second_day = np.flatnonzero(bars.session == np.unique(bars.session)[1])
    previous = compute(bars, "previous_day", {})
    assert set(previous["high"][second_day]) == {high}
    assert set(previous["close"][second_day]) == {close}
    pivot = (high + low + close) / 3
    cpr = compute(bars, "cpr", {})
    np.testing.assert_allclose(cpr["pivot"][second_day], pivot)
    np.testing.assert_allclose(cpr["r1"][second_day], 2 * pivot - low)
    assert np.isnan(cpr["pivot"][: second_day[0]]).all(), "the first day has no yesterday"


@pytest.mark.parametrize("minutes", [15, 20])
@pytest.mark.parametrize("size", [1, 5, 15, 30, 60])
def test_the_opening_range_is_the_same_on_every_candle_size(candles, wandering_minutes, size, minutes):
    """Fifteen minutes are fifteen minutes, also on a chart whose first candle lasts an hour."""

    bars = candles.bars(size)
    day = np.flatnonzero(bars.session == bars.session[-1])
    found = {name: values[day] for name, values in compute(bars, "opening_range", {"minutes": minutes}).items()}
    opening = wandering_minutes.iloc[-375:].iloc[:minutes]
    finished = bars.decision_minute[day] > 9 * 60 + 15 + minutes
    assert finished.any()
    for name, expected in (("high", opening["high"].max()), ("low", opening["low"].min())):
        assert (found[name][finished] == expected).all()
        assert np.isnan(found[name][~finished]).all(), "a range still being built must stay unknown"


def test_the_opening_range_is_the_live_strategies_own_where_theirs_is_exact(candles):
    """Their helper counts whole candles, which is exact when the candles fit into the range."""

    bars = candles.bars(5)
    own = attach_opening_range(bars.frame, 15)
    found = compute(bars, "opening_range", {"minutes": 15})
    np.testing.assert_array_equal(found["high"], own["or_high"])
    np.testing.assert_array_equal(found["low"], own["or_low"])


def test_a_day_with_a_missing_opening_minute_has_no_opening_range(wandering_minutes):
    """The missing minute may have held the high. It must not move the range along either."""

    bars = IndexCandles(wandering_minutes.drop(index=[375 + 4]).reset_index(drop=True)).bars(5)
    high = compute(bars, "opening_range", {"minutes": 15})["high"]
    first, second, third = np.unique(bars.session)[:3]
    assert np.isnan(high[bars.session == second]).all()
    assert np.isfinite(high[bars.session == first]).any() and np.isfinite(high[bars.session == third]).any()


def test_breakout_levels_leave_out_the_current_candle(candles):
    """A close can never cross above a high that already contains it."""

    bars = candles.bars(5)
    high = bars.frame["high"].to_numpy()
    upper = compute(bars, "donchian", {"period": 20})["upper"]
    assert upper[20] == high[:20].max()
    day = np.flatnonzero(bars.session == bars.session[-1])
    so_far = compute(bars, "day_range", {})["high"][day]
    assert np.isnan(so_far[0])
    assert so_far[4] == high[day[:4]].max()


def test_the_catalogue_describes_every_indicator_for_the_page():
    for indicator in CATALOG.values():
        assert indicator.label and indicator.group and indicator.lines
        for param in indicator.params:
            assert param.minimum <= param.default <= param.maximum
