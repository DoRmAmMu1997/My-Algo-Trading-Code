"""Rules of the Short Straddle VWAP generator, checked on hand-built option candles.

Every expected number below can be worked out on paper. The generator is the ONE
place the rule lives -- the live worker and the backtest both call it -- so these
tests are what stops the two from drifting apart.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

# tests/signal_generators/<this file> -> the repository root is two levels up.
_PATH = Path(__file__).resolve().parents[2] / "signal_generators" / "short_straddle_vwap_signal_generator.py"
_SPEC = importlib.util.spec_from_file_location("test_short_straddle_vwap_logic", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
logic = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = logic
_SPEC.loader.exec_module(logic)

DAY = "2026-12-24"


def candles(bars: dict[str, tuple[float, float]], *, day: str = DAY) -> pd.DataFrame:
    """1-minute candles where each 5-min bar is flat: ``{"09:15": (price, volume per minute)}``."""

    rows = []
    for start, (price, volume) in bars.items():
        first = pd.Timestamp(f"{day} {start}")
        rows.extend(
            {
                "timestamp": first + pd.Timedelta(minutes=offset),
                "open": price, "high": price, "low": price, "close": price, "volume": volume,
            }
            for offset in range(5)
        )
    return pd.DataFrame(rows)


def at(clock: str, day: str = DAY) -> pd.Timestamp:
    """``"09:25"`` as a full timestamp on the test day."""

    return pd.Timestamp(f"{day} {clock}")


def test_vwap_is_the_combined_typical_price_weighted_by_the_combined_volume():
    """The formula itself, with the numbers of the module's worked example."""

    # Bar 1: combined 220 on 5 x (100 + 300) = 2,000 contracts.
    # Bar 2: combined 200 on 5 x (200 + 600) = 4,000 contracts.
    ce = candles({"09:15": (120.0, 100), "09:20": (110.0, 200)})
    pe = candles({"09:15": (100.0, 300), "09:20": (90.0, 600)})

    frame = logic.build_straddle_frame(ce, pe, as_of=at("09:25"))

    assert list(frame["timestamp"]) == [at("09:15"), at("09:20")]
    assert frame["comb_close"].tolist() == [220.0, 200.0]
    assert frame["comb_volume"].tolist() == [2000.0, 4000.0]
    assert frame["vwap"].iloc[0] == pytest.approx(220.0)
    assert frame["vwap"].iloc[1] == pytest.approx((220 * 2000 + 200 * 4000) / 6000)


def test_typical_price_uses_the_five_minute_high_low_and_close():
    ce = candles({"09:15": (100.0, 10)})
    ce.loc[1, "high"] = 112.0  # 09:16 spikes
    ce.loc[2, "low"] = 94.0  # 09:17 dips
    pe = candles({"09:15": (50.0, 10)})

    row = logic.build_straddle_frame(ce, pe, as_of=at("09:20")).iloc[0]

    assert row["comb_tp"] == pytest.approx((112 + 94 + 100) / 3 + 50)
    assert row["comb_close"] == 150.0


@pytest.mark.parametrize(
    ("second_bar", "in_position", "action"),
    [
        (90.0, False, "ENTER"),  # combined falls under VWAP while flat
        (90.0, True, "HOLD"),  # already short: stay short
        (110.0, True, "EXIT"),  # combined rises over VWAP while short
        (110.0, False, "HOLD"),  # flat and above VWAP: nothing to do
        (100.0, False, "HOLD"),  # exactly at VWAP is neither below...
        (100.0, True, "HOLD"),  # ...nor above
    ],
)
def test_entry_below_exit_above_and_nothing_at_vwap(second_bar, in_position, action):
    ce = candles({"09:15": (100.0, 10), "09:20": (second_bar, 10)})
    pe = candles({"09:15": (100.0, 10), "09:20": (second_bar, 10)})
    frame = logic.build_straddle_frame(ce, pe, as_of=at("09:25"))

    signal = logic.get_straddle_signal(frame, at("09:20"), in_position=in_position)

    assert signal.ready
    assert signal.action == action


def test_first_bar_of_the_day_can_already_signal():
    # 09:15 bar: closes under its own typical price, so 09:20 is a valid entry.
    ce = candles({"09:15": (100.0, 10)})
    ce.loc[0, "high"] = 130.0
    pe = candles({"09:15": (100.0, 10)})
    frame = logic.build_straddle_frame(ce, pe, as_of=at("09:20"))

    assert logic.get_straddle_signal(frame, at("09:15"), in_position=False).action == "ENTER"


def test_yesterday_and_the_pre_open_never_enter_todays_vwap():
    old = candles({"15:20": (900.0, 1_000_000)}, day="2026-12-23")
    pre_open = candles({"09:05": (900.0, 1_000_000)})
    today = candles({"09:15": (100.0, 10)})
    mixed = pd.concat([old, pre_open, today], ignore_index=True)

    frame = logic.build_straddle_frame(mixed, today, as_of=at("09:20"))

    assert len(frame) == 1
    assert frame["vwap"].iloc[0] == pytest.approx(200.0)


def test_the_bar_still_forming_is_never_used():
    """At 09:24 the 09:20 bar is unfinished: its close is not a close yet."""

    ce = candles({"09:15": (100.0, 10), "09:20": (50.0, 10)})
    frame = logic.build_straddle_frame(ce, ce, as_of=at("09:24"))

    assert list(frame["timestamp"]) == [at("09:15")]


@pytest.mark.parametrize("leg", ["ce", "pe"])
def test_newest_bar_missing_a_minute_in_either_leg_is_not_ready(leg):
    legs = {name: candles({"09:15": (100.0, 10), "09:20": (90.0, 10)}) for name in ("ce", "pe")}
    legs[leg] = legs[leg].drop(index=9)  # the 09:24 minute has not arrived yet
    frame = logic.build_straddle_frame(legs["ce"], legs["pe"], as_of=at("09:25"))

    signal = logic.get_straddle_signal(frame, at("09:20"), in_position=False)

    assert (signal.action, signal.ready) == ("HOLD", False)
    assert signal.reason == "INCOMPLETE_BAR"


def test_an_older_bar_with_a_missing_minute_still_counts_towards_vwap():
    ce = candles({"09:15": (100.0, 10), "09:20": (90.0, 10)}).drop(index=2).reset_index(drop=True)
    pe = candles({"09:15": (100.0, 10), "09:20": (90.0, 10)})
    frame = logic.build_straddle_frame(ce, pe, as_of=at("09:25"))

    assert frame["comb_volume"].tolist() == [90.0, 100.0]
    assert logic.get_straddle_signal(frame, at("09:20"), in_position=False).action == "ENTER"


def test_a_bar_that_has_not_arrived_is_not_ready():
    """Late data must read as "ask again", never as the answer of an older bar."""

    ce = candles({"09:15": (100.0, 10)})
    frame = logic.build_straddle_frame(ce, ce, as_of=at("09:25"))

    signal = logic.get_straddle_signal(frame, at("09:20"), in_position=True)

    assert (signal.action, signal.ready, signal.reason) == ("HOLD", False, "BAR_NOT_AVAILABLE")


def test_no_volume_means_no_vwap_and_no_trade():
    ce = candles({"09:15": (100.0, 0)})
    frame = logic.build_straddle_frame(ce, ce, as_of=at("09:20"))

    signal = logic.get_straddle_signal(frame, at("09:15"), in_position=False)

    assert (signal.action, signal.ready, signal.reason) == ("HOLD", False, "NO_VOLUME")


@pytest.mark.parametrize("bad", [float("nan"), -5.0, float("inf")])
def test_a_minute_with_impossible_volume_is_treated_as_missing(bad):
    ce = candles({"09:15": (100.0, 10), "09:20": (90.0, 10)}).astype({"volume": float})
    ce.loc[1, "volume"] = bad
    pe = candles({"09:15": (100.0, 10), "09:20": (90.0, 10)})
    frame = logic.build_straddle_frame(ce, pe, as_of=at("09:25"))

    assert frame["comb_volume"].iloc[0] == 90.0
    assert not frame["complete"].iloc[0]
    assert frame["complete"].iloc[1]


@pytest.mark.parametrize("empty", ["ce", "pe"])
def test_an_empty_leg_gives_an_empty_frame_and_no_signal(empty):
    legs = {"ce": candles({"09:15": (100.0, 10)}), "pe": candles({"09:15": (100.0, 10)})}
    legs[empty] = legs[empty].iloc[0:0]
    frame = logic.build_straddle_frame(legs["ce"], legs["pe"], as_of=at("09:20"))

    assert frame.empty
    assert not logic.get_straddle_signal(frame, at("09:15"), in_position=False).ready


def test_missing_volume_column_is_an_error_not_a_guess():
    """Without the column the VWAP is a different number, so refuse to continue."""

    ce = candles({"09:15": (100.0, 10)})
    with pytest.raises(ValueError, match="volume"):
        logic.build_straddle_frame(ce.drop(columns="volume"), ce, as_of=at("09:20"))


def test_a_whole_day_frame_gives_the_same_answers_as_building_it_bar_by_bar():
    """The backtest builds one frame per day; the live worker rebuilds it every bar."""
    prices = [100.0, 97.0, 104.0, 99.0, 101.0, 93.0]
    starts = [f"09:{minute}" for minute in range(15, 45, 5)]
    ce = candles({s: (p, 10 + i) for i, (s, p) in enumerate(zip(starts, prices, strict=True))})
    pe = candles({s: (200 - p / 2, 20 + i) for i, (s, p) in enumerate(zip(starts, prices, strict=True))})
    whole = logic.build_straddle_frame(ce, pe, as_of=at("15:30"))

    for start in starts:
        partial = logic.build_straddle_frame(ce, pe, as_of=at(start) + pd.Timedelta(minutes=5))
        for in_position in (False, True):
            assert logic.get_straddle_signal(partial, at(start), in_position=in_position) == (
                logic.get_straddle_signal(whole, at(start), in_position=in_position)
            )
