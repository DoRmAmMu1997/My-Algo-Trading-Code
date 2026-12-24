"""Tests for the Renko replay: it must trade like the live worker, not like a futures backtest."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from renko_live_replay_backtest import SESSION_OPEN, RenkoReplay, make_position
from signal_port_backtest_common import RunSettings, SpotTape, replay_signal_engine


def _candles(day: str, closes: list[float]) -> pd.DataFrame:
    """One-minute candles from 09:15; each opens where the one before it closed."""
    opens = [closes[0], *closes[:-1]]
    return pd.DataFrame({
        "timestamp": pd.date_range(f"{day} 09:15", periods=len(closes), freq="1min"),
        "open": opens, "high": [max(p) for p in zip(opens, closes, strict=True)],
        "low": [min(p) for p in zip(opens, closes, strict=True)], "close": closes,
    })


# 70 green bricks on the day before, ending at 25,100.
YESTERDAY = _candles("2026-12-22", [23_000.0 + 30 * i for i in range(71)])


def _replay(today: list[float], *, history_days: int = 40, orb_minutes: int = 0, history: pd.DataFrame = YESTERDAY):
    spot = pd.concat([history, _candles("2026-12-23", today)], ignore_index=True)
    replay = RenkoReplay(spot, history_days, orb_minutes)
    trades, _ = replay_signal_engine(
        spot, SpotTape(spot), None, make_engine=replay.new_day_engine, build_frame=replay.build_frame,
        make_position=make_position, settings=RunSettings(timeframe=1), start=date(2026, 12, 23),
        trading_start=SESSION_OPEN,
    )
    return [(t.direction, t.entry_minute, t.entry_spot, t.exit_minute, t.exit_reason) for t in trades]


def test_it_first_looks_after_0915_has_closed_and_fills_at_the_next_open() -> None:
    """A gap down: the red bricks of 09:15 decide, not yesterday's last green one."""
    today = [24_400.0] * 10

    assert _replay(today) == [("SHORT", SESSION_OPEN + 1, 24_400.0, 915, "SQUARE_OFF")]


def test_one_brick_is_one_decision() -> None:
    """After the stop, the same brick must not open the trade again on every quiet minute."""
    today = [25_130.0, 25_130.0, 25_065.0, 25_069.0, 25_069.0, 25_069.0]

    assert _replay(today) == [("LONG", SESSION_OPEN + 1, 25_130.0, SESSION_OPEN + 3, "STOP")]


def test_too_little_history_means_no_trade() -> None:
    assert _replay([25_130.0] * 5, history=YESTERDAY.iloc[-40:]) == []


@pytest.mark.parametrize(("last", "trades"), [(25_225.0, 1), (25_155.0, 0)])
def test_the_opening_range_filter_needs_a_close_beyond_a_finished_range(last: float, trades: int) -> None:
    """09:15-09:29 reaches 25,160. A new brick after that counts only beyond it."""
    today = [25_100.0, 25_160.0, *[25_110.0] * 13, 25_110.0, last, last]

    assert len(_replay(today, orb_minutes=15)) == trades


def test_the_filter_never_delays_an_exit() -> None:
    today = [25_100.0] * 15 + [25_130.0, 25_130.0, 25_060.0, 25_060.0]

    assert _replay(today, orb_minutes=15) == [("LONG", SESSION_OPEN + 16, 25_130.0, SESSION_OPEN + 18, "STOP")]
