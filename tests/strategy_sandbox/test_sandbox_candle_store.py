"""Tests for how the sandbox turns 1-minute candles into decision candles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_files.signal_port_backtest_common import resample_complete
from strategy_sandbox.candle_store import TIMEFRAMES, IndexCandles
from tests.strategy_sandbox.sandbox_support import business_days, minute_frame


@pytest.mark.parametrize("minutes", [1, 3, 5, 15])
def test_bars_match_the_resampler_the_other_backtests_use(wandering_minutes, minutes):
    """Same candles in, same bars out, so results stay comparable across backtests."""

    ours = IndexCandles(wandering_minutes).bars(minutes).frame
    theirs = resample_complete(wandering_minutes, minutes)
    pd.testing.assert_frame_equal(ours[["timestamp", "open", "high", "low", "close"]], theirs, check_dtype=False)


@pytest.mark.parametrize("minutes", TIMEFRAMES)
def test_every_timeframe_counts_from_the_market_open(wandering_minutes, minutes):
    """A 30-minute candle starts 09:15, not 09:00, and the day's last one may be shorter."""

    bars = IndexCandles(wandering_minutes).bars(minutes)
    first_day = bars.frame[bars.frame["session_date"] == bars.frame["session_date"].iloc[0]]
    assert str(first_day["timestamp"].iloc[0].time()) == "09:15:00"
    assert len(first_day) == -(-375 // minutes)
    assert first_day["close"].iloc[-1] == wandering_minutes["close"].iloc[374]


def test_a_bar_with_a_missing_minute_is_left_out():
    """Its high, low or close could be wrong, and the live bot never uses such a bar."""

    frame = minute_frame(["2026-01-05"]).drop(index=17).reset_index(drop=True)  # 09:32
    stamps = {str(stamp.time()) for stamp in IndexCandles(frame).bars(5).frame["timestamp"]}
    assert "09:30:00" not in stamps
    assert {"09:25:00", "09:35:00"} <= stamps


def test_a_decision_fills_at_the_next_minute_that_exists():
    """A missing minute delays the fill. It must not make the order disappear."""

    frame = minute_frame(business_days("2026-01-08", 3)).drop(index=5).reset_index(drop=True)  # 09:20, Thursday
    candles = IndexCandles(frame)
    bars = candles.bars(5)
    # The 09:15 bar is complete at 09:20. That minute is missing, so the fill is 09:21.
    assert candles.tape.minute[bars.fill[0]] == 9 * 60 + 21
    # The day's last bar fills at the next session's open, here over nothing but a night.
    last = np.flatnonzero(bars.session == bars.session[0])[-1]
    assert candles.tape.minute[bars.fill[last]] == 9 * 60 + 15
    assert candles.tape.session[bars.fill[last]] == bars.session[0] + 1
    # The very last bar of all has nothing after it.
    assert bars.fill[-1] == len(candles.tape.open)


def test_a_print_after_the_close_is_ignored():
    """Some sessions in the file carry a 15:30 candle and most do not."""

    frame = minute_frame(["2026-01-05"])
    late = frame.iloc[[-1]].assign(timestamp=pd.Timestamp("2026-01-05 15:30"), close=1.0)
    candles = IndexCandles(pd.concat([frame, late], ignore_index=True))
    assert candles.tape.minute.max() == 15 * 60 + 29


def test_short_special_sessions_are_recognised():
    """The Diwali session lasts an hour and has no 15:15."""

    evening = minute_frame(["2026-01-06"]).iloc[200:260]
    candles = IndexCandles(pd.concat([minute_frame(["2026-01-05"]), evening], ignore_index=True))
    assert [str(day) for day in candles.short_sessions] == ["2026-01-06"]
