"""Behaviour tests for the broker-free BTST option-buying engine.

Each test hand-builds a few 1-minute option bars and checks one rule from the
strategy: pick the premium nearest 62.5 inside 50-75 at 09:20, buy on a 50%
rise, stop 50% under the fill, and sell at the next session's 09:25.
"""

from __future__ import annotations

from datetime import date

import pytest
from btst_option_buying_signal_generator import (
    BTSTConfig,
    BTSTEngine,
    OptionBar,
    minute_of_day,
    select_contract,
)

DAY1 = date(2026, 1, 5)
DAY2 = date(2026, 1, 6)
DAY3 = date(2026, 1, 7)
CE = "CE-23150"
PE = "PE-22900"


def bar(hhmm: str, open_: float, high: float, low: float, close: float) -> OptionBar:
    """A 1-minute bar stamped with its START minute, like the Dhan CSVs."""

    return OptionBar(minute_of_day(hhmm), open_, high, low, close)


def flat(hhmm: str, price: float) -> OptionBar:
    return bar(hhmm, price, price, price, price)


def engine_with_ce(ref: float = 60.0) -> BTSTEngine:
    engine = BTSTEngine(BTSTConfig())
    engine.start_session(DAY1, {"CE": {CE: ref}, "PE": {}})
    return engine


# --- strike selection -------------------------------------------------------


def test_select_contract_picks_nearest_to_target_inside_band() -> None:
    chain = {"a": 79.3, "b": 60.0, "c": 44.0}
    assert select_contract(chain, BTSTConfig()) == ("b", 60.0)


def test_select_contract_prefers_closer_price_even_above_target() -> None:
    assert select_contract({"a": 68.4, "b": 55.0}, BTSTConfig()) == ("a", 68.4)


def test_select_contract_none_when_nearest_is_outside_band() -> None:
    # The video's example: 77 and 49 bracket 62.5, but neither is in 50-75.
    assert select_contract({"a": 77.0, "b": 49.0}, BTSTConfig()) is None


def test_select_contract_band_edges_are_inclusive() -> None:
    assert select_contract({"a": 50.0}, BTSTConfig()) == ("a", 50.0)
    assert select_contract({"a": 75.0}, BTSTConfig()) == ("a", 75.0)


def test_select_contract_tie_goes_to_lower_price() -> None:
    assert select_contract({"hi": 65.0, "lo": 60.0}, BTSTConfig()) == ("lo", 60.0)


def test_select_contract_ignores_non_positive_or_nan_prices() -> None:
    assert select_contract({"a": float("nan"), "b": 0.0}, BTSTConfig()) is None


# --- entry ------------------------------------------------------------------


def test_entry_fills_at_trigger_when_bar_trades_through_it() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("09:21"), {CE: bar("09:21", 80, 92, 79, 91)})
    leg = engine.legs[0]
    assert leg.state == "OPEN"
    assert leg.entry_price == pytest.approx(90.0)
    assert leg.stop_price == pytest.approx(45.0)


def test_entry_fills_at_open_when_bar_gaps_above_trigger() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("10:00"), {CE: bar("10:00", 95, 99, 94, 97)})
    leg = engine.legs[0]
    assert leg.entry_price == pytest.approx(95.0)
    assert leg.stop_price == pytest.approx(47.5)


def test_bars_at_or_before_scan_minute_cannot_trigger() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("09:20"), {CE: bar("09:20", 95, 99, 94, 97)})
    assert engine.legs[0].state == "WATCHING"


def test_untriggered_leg_expires_after_the_entry_session() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("15:29"), {CE: flat("15:29", 70)})
    engine.start_session(DAY2, {"CE": {}, "PE": {}})
    engine.on_minute(DAY2, minute_of_day("09:30"), {CE: flat("09:30", 200)})
    assert engine.legs[0].state == "EXPIRED"
    assert engine.closed_trades() == []


# --- stop -------------------------------------------------------------------


def test_stop_fills_at_stop_level() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("09:30"), {CE: bar("09:30", 85, 90, 85, 88)})
    engine.on_minute(DAY1, minute_of_day("11:00"), {CE: bar("11:00", 50, 50, 44, 46)})
    (trade,) = engine.closed_trades()
    assert trade.exit_reason == "STOP"
    assert trade.exit_price == pytest.approx(45.0)


def test_stop_fills_at_open_on_gap_below_stop() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("09:30"), {CE: bar("09:30", 85, 90, 85, 88)})
    engine.on_minute(DAY1, minute_of_day("11:00"), {CE: bar("11:00", 40, 41, 38, 39)})
    assert engine.closed_trades()[0].exit_price == pytest.approx(40.0)


def test_stop_touched_on_entry_bar_counts_as_stopped() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("09:30"), {CE: bar("09:30", 85, 92, 40, 50)})
    (trade,) = engine.closed_trades()
    assert trade.entry_price == pytest.approx(90.0)
    assert trade.exit_reason == "STOP"
    assert trade.exit_price == pytest.approx(45.0)


def test_no_reentry_on_same_side_after_stop() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("09:30"), {CE: bar("09:30", 85, 90, 85, 88)})
    engine.on_minute(DAY1, minute_of_day("10:00"), {CE: bar("10:00", 45, 45, 44, 44)})
    engine.on_minute(DAY1, minute_of_day("11:00"), {CE: bar("11:00", 95, 99, 95, 98)})
    assert len(engine.legs) == 1
    assert len(engine.closed_trades()) == 1


def test_call_and_put_can_both_trade_the_same_day() -> None:
    engine = BTSTEngine(BTSTConfig())
    engine.start_session(DAY1, {"CE": {CE: 60.0}, "PE": {PE: 64.0}})
    engine.on_minute(DAY1, minute_of_day("09:40"), {CE: bar("09:40", 85, 90, 85, 88), PE: flat("09:40", 50)})
    engine.on_minute(DAY1, minute_of_day("10:30"), {CE: flat("10:30", 44), PE: bar("10:30", 90, 97, 90, 96)})
    states = {leg.side: leg.state for leg in engine.legs}
    assert states == {"CE": "CLOSED", "PE": "OPEN"}
    pe_leg = next(leg for leg in engine.legs if leg.side == "PE")
    assert pe_leg.entry_price == pytest.approx(96.0)


# --- next-day exit ----------------------------------------------------------


def test_open_position_exits_at_next_session_0925_open() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("14:00"), {CE: bar("14:00", 85, 90, 85, 89)})
    engine.start_session(DAY2, {"CE": {}, "PE": {}})
    engine.on_minute(DAY2, minute_of_day("09:24"), {CE: flat("09:24", 130)})
    assert engine.legs[0].state == "OPEN"
    engine.on_minute(DAY2, minute_of_day("09:25"), {CE: bar("09:25", 140, 150, 139, 149)})
    (trade,) = engine.closed_trades()
    assert trade.exit_reason == "NEXT_DAY_0925"
    assert trade.exit_session == DAY2
    assert trade.exit_price == pytest.approx(140.0)
    assert trade.points == pytest.approx(50.0)


def test_stop_stays_live_overnight_and_fills_at_gap_open() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("14:00"), {CE: bar("14:00", 85, 90, 85, 89)})
    engine.start_session(DAY2, {"CE": {}, "PE": {}})
    engine.on_minute(DAY2, minute_of_day("09:15"), {CE: bar("09:15", 30, 33, 28, 31)})
    (trade,) = engine.closed_trades()
    assert trade.exit_reason == "STOP"
    assert trade.exit_price == pytest.approx(30.0)


def test_new_session_scan_runs_while_yesterdays_position_is_open() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("14:00"), {CE: bar("14:00", 85, 90, 85, 89)})
    new_ce = "CE-23300"
    engine.start_session(DAY2, {"CE": {new_ce: 62.0}, "PE": {}})
    assert [leg.state for leg in engine.legs] == ["OPEN", "WATCHING"]
    # One minute feeds both: yesterday's leg is still before 09:25, today's triggers.
    engine.on_minute(DAY2, minute_of_day("09:21"), {CE: flat("09:21", 100), new_ce: bar("09:21", 90, 95, 90, 94)})
    assert [leg.state for leg in engine.legs] == ["OPEN", "OPEN"]
    engine.on_minute(DAY2, minute_of_day("09:25"), {CE: flat("09:25", 101), new_ce: flat("09:25", 94)})
    assert [leg.state for leg in engine.legs] == ["CLOSED", "OPEN"]


def test_force_exit_closes_open_leg_with_flag() -> None:
    engine = engine_with_ce(60.0)
    engine.on_minute(DAY1, minute_of_day("14:00"), {CE: bar("14:00", 85, 90, 85, 89)})
    leg = engine.legs[0]
    engine.force_exit(leg, DAY3, minute_of_day("09:25"), 70.0, "DATA_GAP")
    (trade,) = engine.closed_trades()
    assert trade.exit_reason == "DATA_GAP"
    assert trade.points == pytest.approx(-20.0)


def test_scan_skips_side_with_no_eligible_contract() -> None:
    engine = BTSTEngine(BTSTConfig())
    picked = engine.start_session(DAY1, {"CE": {"x": 80.0}, "PE": {PE: 62.0}})
    assert picked == {"CE": None, "PE": (PE, 62.0)}
    assert [leg.side for leg in engine.legs] == ["PE"]
