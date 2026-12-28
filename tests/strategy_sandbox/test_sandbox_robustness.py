"""Tests for the overfitting check."""

from __future__ import annotations

import copy

import pytest

from strategy_sandbox.candle_store import IndexCandles
from strategy_sandbox.robustness import check, settings_of
from strategy_sandbox.strategy_spec import SpecError, load_examples, parse_strategy
from strategy_sandbox.trade_simulator import simulate
from tests.strategy_sandbox.sandbox_support import (
    INTRADAY,
    OPTION,
    block,
    business_days,
    cross_strategy,
    ema,
    minute_frame,
    number,
)


@pytest.fixture(scope="module")
def candles():
    """A month of candles, enough for a grid of small runs."""

    return IndexCandles(minute_frame(business_days("2026-01-05", 20)))


def run_on(candles):
    """The function `check` calls to test one document."""

    return lambda document: simulate(parse_strategy(document), candles)


def quiet(_done, _total):
    """A progress callback nobody watches."""


def test_the_same_number_is_one_setting_wherever_it_appears():
    """EMA 10 is in the entry and in the exit; varying only one would test a different idea."""

    settings = {setting.key: setting for setting in settings_of(cross_strategy())}
    assert set(settings) == {"ema.period=10", "ema.period=25"}
    assert settings["ema.period=10"].label == "EMA period (10)"
    assert len(settings["ema.period=10"].paths) == 2


def test_levels_stops_and_the_option_can_be_varied_too():
    """Not only periods: every number that could have been tuned."""

    rsi = {"kind": "indicator", "id": "rsi", "params": {"period": 14}, "line": "rsi", "ago": 0}
    document = cross_strategy(
        long={"entry": block({"left": rsi, "op": "below", "right": number(30)}), "exit": block()},
        stop={"unit": "atr", "value": 2},
        trade=OPTION,
    )
    assert [setting.label for setting in settings_of(document)] == [
        "RSI period (14)",
        "Level for RSI(14) (30)",
        "Stop (2 x ATR)",
        "Option premium (₹100)",
    ]
    strike = settings_of(cross_strategy(trade={**OPTION, "pick": "strike", "steps": 1}))[-1]
    assert (strike.label, strike.neighbours()) == ("Strike distance (1)", [-1, 0, 1, 2, 3])


@pytest.mark.parametrize(
    ("value", "expected"),
    [(10, [6, 8, 10, 12, 14]), (25, [15, 20, 25, 30, 35]), (3, [2, 3, 4, 5]), (400, [240, 320, 400])],
)
def test_neighbours_are_about_a_fifth_apart_and_stay_in_range(value, expected):
    """Close enough to be the same idea, far enough to be another setting."""

    document = cross_strategy(
        long={"entry": block({"left": ema(value), "op": "rising", "right": None}), "exit": block()}
    )
    assert settings_of(document)[0].neighbours() == expected


def test_every_starter_strategy_has_something_to_vary():
    """Otherwise the check would be empty on the first strategy anybody opens."""

    for document in load_examples():
        assert settings_of(document)


def test_the_grid_runs_every_combination_and_ranks_the_chosen_one(candles):
    """All 25 runs, the user's own among them, and its rank counted again here."""

    document, before, seen = cross_strategy(timeframe=5), None, []
    before = copy.deepcopy(document)
    found = check(document, ["ema.period=10", "ema.period=25"], run_on(candles), lambda *step: seen.append(step))
    assert document == before
    assert len(found["cells"]) == 25
    assert found["cells"][found["current"]]["values"] == (10, 25)
    assert seen[0] == (0, 25) and seen[-1] == (25, 25)
    nets = [cell["net"] for cell in found["cells"]]
    assert found["tried"] == 25
    assert found["profitable"] == sum(net > 0 for net in nets)
    assert found["rank"] == 1 + sum(net > nets[found["current"]] for net in nets)
    # The chosen cell is the plain run, and changing EMA 10 changed the entry AND the exit.
    plain_run = run_on(candles)(document)
    assert nets[found["current"]] == round(sum(trade.money.net for trade in plain_run.trades), 2)
    other = cross_strategy(
        timeframe=5,
        long={
            "entry": block({"left": ema(6), "op": "crosses_above", "right": ema(15)}),
            "exit": block({"left": ema(6), "op": "crosses_below", "right": ema(15)}),
        },
    )
    assert nets[0] == round(sum(trade.money.net for trade in run_on(candles)(other).trades), 2)


def test_the_halves_add_up_and_the_first_halfs_best_is_judged_on_the_second(candles):
    """The sentence the page ends with, recomputed from the cells."""

    # Closed every day, so no trade is open between the halves and nothing is cut in two.
    document = cross_strategy(timeframe=5, hours=INTRADAY)
    found = check(document, ["ema.period=10"], run_on(candles), quiet)
    for cell in found["cells"]:
        assert cell["first"]["trades"] + cell["second"]["trades"] == cell["trades"]
        assert (cell["first"]["net"] or 0) + (cell["second"]["net"] or 0) == pytest.approx(cell["net"], abs=0.02)
    assert found["split"] == "2026-01-19"
    firsts = [cell["first"]["net"] for cell in found["cells"]]
    seconds = [cell["second"]["net"] for cell in found["cells"]]
    best = firsts.index(max(firsts))
    assert found["best_first_half"] == {
        "values": found["cells"][best]["values"],
        "net_first": firsts[best],
        "net_second": seconds[best],
        "rank_second": 1 + sum(net > seconds[best] for net in seconds),
    }


def test_the_first_half_knows_nothing_of_what_comes_after_it():
    """The point of the split: a trade held across it must not bring later prices back."""

    frame = minute_frame(business_days("2026-01-05", 20))
    crash = frame.copy()
    later = crash["timestamp"] >= "2026-01-19"
    crash.loc[later, ["open", "high", "low", "close"]] -= 3_000
    # In the market from the first signal to the last candle.
    held = {"entry": block({"left": ema(10), "op": "above", "right": number(1)}), "exit": block()}
    settings = ["ema.period=10"]
    calm, crashed = (
        check(cross_strategy(long=held), settings, run_on(IndexCandles(prices)), quiet) for prices in (frame, crash)
    )
    assert calm["split"] == crashed["split"] == "2026-01-19"
    assert [cell["first"] for cell in calm["cells"]] == [cell["first"] for cell in crashed["cells"]]
    assert calm["best_first_half"]["net_first"] == crashed["best_first_half"]["net_first"]
    for prices, found in ((frame, calm), (crash, crashed)):
        # The second half opens its own trade on its own first day, and holds it to the end.
        half = found["cells"][found["current"]]["second"]
        opened = prices.loc[prices["timestamp"] == "2026-01-19 09:30", "open"].item()
        assert (half["trades"], half["points"]) == (1, pytest.approx(prices["close"].iloc[-1] - opened, abs=0.01))


def test_lots_start_again_in_the_second_half(candles):
    """Lots earned in the first half would make a lucky setting look better in the second."""

    size = {"lot_size": 65, "lots": 1, "capital": 100000, "scaling": {"step": 5000, "cut": False, "max_lots": 0}}
    document = cross_strategy(timeframe=5, size=size)
    found = check(document, ["ema.period=10"], run_on(candles), quiet)
    alone = run_on(candles)({**document, "start": found["split"]})
    expected = round(sum(trade.money.net for trade in alone.trades), 2)
    assert found["cells"][found["current"]]["second"]["net"] == expected


def test_a_period_that_cannot_be_split_is_refused(candles):
    """One day has no two halves."""

    document = cross_strategy(timeframe=5, start="2026-01-20", end="2026-01-20")
    with pytest.raises(SpecError, match="too short"):
        check(document, ["ema.period=10"], run_on(candles), quiet)


def test_a_neighbour_that_is_not_allowed_is_marked_and_skipped(candles):
    """A stop cannot go below its smallest value, and the rest of the grid still runs."""

    document = cross_strategy(stop={"unit": "points", "value": 0.05})
    found = check(document, ["stop"], run_on(candles), quiet)
    assert [cell["values"] for cell in found["cells"]] == [(0.05,), (0.1,), (0.15,)]


def test_a_setting_that_does_not_exist_is_refused(candles):
    """The page and the server could be from different versions."""

    for keys in ([], ["nope"], ["ema.period=10", "ema.period=25", "stop"]):
        with pytest.raises(SpecError):
            check(cross_strategy(), keys, run_on(candles), quiet)
