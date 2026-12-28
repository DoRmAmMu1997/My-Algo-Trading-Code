"""Tests for turning a strategy's rules into yes/no per candle."""

from __future__ import annotations

import numpy as np
import pytest

from strategy_sandbox.candle_store import IndexCandles
from strategy_sandbox.indicator_catalog import compute
from strategy_sandbox.rule_evaluator import block_mask, operand_values
from strategy_sandbox.strategy_spec import parse_strategy
from tests.strategy_sandbox.sandbox_support import block, cross_strategy, ema, number

CLOSE = {"kind": "price", "field": "close", "ago": 0}


@pytest.fixture(scope="module")
def bars(wandering_minutes):
    """A month of wandering prices as 5-minute bars."""

    return IndexCandles(wandering_minutes).bars(5)


def mask(bars, *conditions, match="all"):
    """Where these rules hold: one True or False per bar."""

    document = cross_strategy(long={"entry": block(*conditions, match=match), "exit": block()})
    return block_mask(bars, parse_strategy(document).long.entry)


def test_a_cross_fires_once_on_the_candle_that_makes_it(bars):
    """Not on every candle afterwards, which is what "is above" does."""

    fast, slow = compute(bars, "ema", {"period": 10})["ema"], compute(bars, "ema", {"period": 25})["ema"]
    fired = mask(bars, {"left": ema(10), "op": "crosses_above", "right": ema(25)})
    expected = [i for i in range(1, len(fast)) if fast[i] > slow[i] and fast[i - 1] <= slow[i - 1]]
    assert np.flatnonzero(fired).tolist() == expected
    assert len(expected) > 5
    down = mask(bars, {"left": ema(10), "op": "crosses_below", "right": ema(25)})
    assert not (fired & down).any()


@pytest.mark.parametrize("op", ["above", "below", "crosses_above", "crosses_below", "rising", "falling"])
def test_an_indicator_that_is_still_warming_up_never_signals(bars, op):
    """An unknown value is not a small value."""

    right = None if op in ("rising", "falling") else number(0 if "above" in op else 1e6)
    fired = mask(bars, {"left": ema(200), "op": op, "right": right})
    assert not fired[:199].any()


def test_a_value_from_candles_ago_is_the_older_one(bars):
    """Counting the wrong way would look into the future."""

    spec = parse_strategy(
        cross_strategy(
            long={"entry": block({"left": {**CLOSE, "ago": 3}, "op": "above", "right": number(1)}), "exit": block()}
        )
    )
    values = operand_values(bars, spec.long.entry.conditions[0].left)
    assert np.isnan(values[:3]).all()
    np.testing.assert_array_equal(values[3:], bars.frame["close"].to_numpy()[:-3])


def test_all_needs_every_rule_and_any_needs_one(bars):
    """The two ways of joining rules, against each rule on its own."""

    high, low = {"left": CLOSE, "op": "above", "right": ema(10)}, {"left": CLOSE, "op": "above", "right": ema(50)}
    both, either = mask(bars, high, low), mask(bars, high, low, match="any")
    np.testing.assert_array_equal(both, mask(bars, high) & mask(bars, low))
    np.testing.assert_array_equal(either, mask(bars, high) | mask(bars, low))
    assert both.sum() < either.sum()


def test_no_rules_never_signal(bars):
    """An empty ALL would otherwise be true on every candle."""

    document = cross_strategy()
    document["long"]["exit"] = block()
    assert not block_mask(bars, parse_strategy(document).long.exit).any()


def test_a_level_can_be_crossed_by_a_price(bars):
    """A price against a fixed number, such as a round level."""

    level = float(np.median(bars.frame["close"]))
    fired = mask(bars, {"left": CLOSE, "op": "crosses_above", "right": number(level)})
    assert fired.any()
    assert (bars.frame["close"].to_numpy()[fired] > level).all()
