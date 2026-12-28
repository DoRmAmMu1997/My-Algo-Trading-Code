"""Tests for the chart of a single trade."""

from __future__ import annotations

import pandas as pd
import pytest

from strategy_sandbox.candle_store import IndexCandles
from strategy_sandbox.indicator_catalog import compute
from strategy_sandbox.premium_store import PremiumStore
from strategy_sandbox.strategy_spec import parse_strategy
from strategy_sandbox.trade_chart import MAX_BARS, trade_chart
from strategy_sandbox.trade_simulator import simulate
from tests.strategy_sandbox.option_files import write_option_folder
from tests.strategy_sandbox.sandbox_support import (
    INTRADAY,
    OPTION,
    OVERNIGHT,
    block,
    business_days,
    cross_strategy,
    ema,
    minute_frame,
    number,
)


def clock(seconds):
    """A chart time as the text a person reads."""

    return str(pd.Timestamp(seconds, unit="s"))


@pytest.fixture(scope="module")
def simulation():
    """One finished run whose trades are drawn below."""

    return simulate(
        parse_strategy(cross_strategy(timeframe=5)), IndexCandles(minute_frame(business_days("2026-01-05", 12)))
    )


def test_the_chart_shows_the_trade_with_room_around_it(simulation):
    """What led to the trade matters as much as the trade."""

    tape = simulation.candles.tape
    chart = trade_chart(simulation, 3, None)
    trade = simulation.trades[2]
    times = [candle["time"] for candle in chart["candles"]]
    assert times == sorted(set(times))
    assert times.index(chart["entry"]["time"]) == 60
    # The marked candle is the one that contains the minute of the fill.
    entry_minute = tape.minute[trade.entry]
    assert clock(chart["entry"]["time"])[11:16] == f"{entry_minute // 60:02d}:{entry_minute % 60 // 5 * 5:02d}"
    assert (chart["entry"]["price"], chart["exit"]["price"]) == (
        round(trade.entry_price, 2),
        round(trade.exit_price, 2),
    )


def test_the_lines_are_the_values_the_backtest_used(simulation):
    """A redrawn indicator could differ from the one that decided."""

    chart = trade_chart(simulation, 3, None)
    assert [(line["label"], line["pane"]) for line in chart["lines"]] == [("EMA(10)", None), ("EMA(25)", None)]
    bars = simulation.candles.bars(5)
    stamps = [int(stamp.timestamp()) for stamp in bars.frame["timestamp"]]
    start = stamps.index(chart["candles"][0]["time"])
    expected = compute(bars, "ema", {"period": 10.0})["ema"][start : start + len(chart["candles"])]
    assert chart["lines"][0]["values"] == pytest.approx(expected.round(4))


def test_an_oscillator_gets_one_pane_with_the_levels_the_rules_use():
    """RSI above 65 needs the 65 drawn beside it."""

    k, d = (
        {"kind": "indicator", "id": "stochastic", "params": {"period": 14, "smooth": 3, "d": 3}, "line": line, "ago": 0}
        for line in ("k", "d")
    )
    rules = {
        "entry": block({"left": k, "op": "crosses_above", "right": d}, {"left": k, "op": "below", "right": number(40)}),
        "exit": block({"left": k, "op": "above", "right": number(80)}),
    }
    result = simulate(
        parse_strategy(cross_strategy(timeframe=5, long=rules)),
        IndexCandles(minute_frame(business_days("2026-01-05", 5))),
    )
    lines = trade_chart(result, 1, None)["lines"]
    assert [(line["label"], line["levels"]) for line in lines] == [
        ("Stochastic(14, 3, 3) %K", [40, 80]),
        ("Stochastic(14, 3, 3) %D", []),
    ]
    assert lines[0]["pane"] == lines[1]["pane"] is not None


def test_a_trade_that_does_not_exist_has_no_chart(simulation):
    """Counting starts at 1, so 0 is not a trade either."""

    assert trade_chart(simulation, 0, None) is None
    assert trade_chart(simulation, len(simulation.trades) + 1, None) is None


def test_a_very_long_trade_is_cut_and_says_so():
    """The page then writes that the exit is not shown."""

    always = {"entry": block({"left": ema(2), "op": "above", "right": number(1)}), "exit": block()}
    result = simulate(
        parse_strategy(cross_strategy(timeframe=1, long=always, hours=OVERNIGHT)),
        IndexCandles(minute_frame(business_days("2026-01-05", 6))),
    )
    chart = trade_chart(result, 1, None)
    assert len(chart["candles"]) == MAX_BARS
    assert chart["exit"] is None, "its exit is beyond the last candle sent"


def test_an_option_trade_brings_the_options_own_candles(tmp_path):
    """What was really bought or sold, beside the index that gave the signal."""

    frame = minute_frame(["2026-01-06", "2026-01-07"])
    write_option_folder(tmp_path / "nifty", frame[frame["timestamp"].dt.minute % 5 == 0])
    store = PremiumStore.open([tmp_path / "nifty"], tmp_path / "cache")
    always = {"entry": block({"left": ema(2), "op": "above", "right": number(1)}), "exit": block()}
    result = simulate(
        parse_strategy(cross_strategy(timeframe=15, long=always, hours=INTRADAY, trade={**OPTION, "pick": "strike"})),
        IndexCandles(frame),
        store,
    )
    option = trade_chart(result, 1, store)["option"]
    assert clock(option["candles"][0]["time"]) == "2026-01-06 09:15:00"
    assert clock(option["candles"][-1]["time"]) == "2026-01-06 15:15:00"
    assert option["entry"]["price"] == result.trades[0].entry_premium
    assert (option["exit"], option["action"]) == ({"price": result.trades[0].exit_premium, "estimated": False}, "BUY")
