"""Tests for the hedged option-selling replay (Supertrend Bullish / Donchian Bearish)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import pytest
from expired_option_book import Contract, OptionBook, day_offset, round_trip_costs
from hedged_option_selling_backtest_common import HedgedSpec, Spread, _pick, replay_hedged, spread_pnl

DAY = date(2025, 1, 6)
EXPIRY = date(2025, 1, 9)
SESSION = day_offset(DAY)

# The Donchian Bearish rules with min_rows=1, so tests need no warm-up history.
BEARISH = HedgedSpec(
    key="t", display="t", right="CE", timeframe=5, min_rows=1, start_minute=9 * 60 + 25,
    entry_cutoff_minute=10 * 60 + 59, square_off_minute=15 * 60 + 14, cooldown_minutes=0,
    entry_column="enter", exit_column=None, spot_stop_pct=0.002, spot_target_pct=0.004,
)


def spot_session(prices: dict[int, float], default: float = 23500.0) -> pd.DataFrame:
    """A 09:15-15:29 session; ``prices`` overrides the close (and high/low) at given minutes."""

    base = datetime.combine(DAY, datetime.min.time())
    rows = []
    for minute in range(555, 930):
        price = prices.get(minute, default)
        rows.append((base + timedelta(minutes=minute), price, price, price, price))
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])


def book(rows: dict[tuple[str, int], float]) -> OptionBook:
    """Flat premiums all session for each (right, strike)."""

    data = [{"session": SESSION, "minute": m, "expiry": day_offset(EXPIRY), "strike": strike // 50,
             "open": premium, "high": premium, "low": premium, "close": premium, "oi": 0.0,
             "right": 0 if right == "CE" else 1}
            for (right, strike), premium in rows.items() for m in range(555, 930)]
    return OptionBook(pd.DataFrame(data))


def signal_on(bar_start: str):
    """A signals() stand-in that flags ``enter`` only on the bar starting at ``bar_start``."""

    def signals(window: pd.DataFrame) -> pd.DataFrame:
        """Return the window with an ``enter`` flag on one bar and no ``leave`` flags."""

        frame = window.copy()
        # The harness reads only the LAST row, so this fires on the decision for
        # the bar that starts at `bar_start` and on no other.
        frame["enter"] = frame["timestamp"].dt.strftime("%H:%M") == bar_start
        frame["leave"] = False
        return frame

    return signals


# A small current-week chain: CE 23700 is the ~Rs 160 main leg, CE 24200/24250
# tie for the ~Rs 10 hedge, and one PE for the bullish picks.
CHAIN = {("CE", 23700): 158.0, ("CE", 23750): 130.0, ("CE", 24200): 11.0, ("CE", 24250): 9.0,
         ("PE", 23300): 160.0}


def test_pick_takes_the_nearest_premium_and_skips_the_main_leg():
    """Strike picking: nearest premium wins, ties go to the lower strike, the hedge never reuses the main leg."""

    chain = {Contract(r, EXPIRY, k): (p, 0.0) for (r, k), p in CHAIN.items()}
    main = _pick(chain, "CE", 160.0)
    assert main == Contract("CE", EXPIRY, 23700)
    # 11 and 9 are equally near 10: the tie goes to the lower strike.
    assert _pick(chain, "CE", 10.0, exclude=main) == Contract("CE", EXPIRY, 24200)
    assert _pick(chain, "PE", 160.0) == Contract("PE", EXPIRY, 23300)
    assert _pick({}, "CE", 160.0) is None


def test_spread_pnl_books_the_short_and_the_long_leg_with_costs():
    """Spread P&L: the SOLD leg earns as its premium falls, the BOUGHT hedge earns as its premium rises."""

    spread = Spread(session=DAY, entry_minute=600, entry_spot=23500.0, main=Contract("CE", EXPIRY, 23700),
                    hedge=Contract("CE", EXPIRY, 24200), main_entry=160.0, hedge_entry=10.0)
    net, costs = spread_pnl(spread, 100.0, 6.0, 65, 0.0, 20.0)
    gross = (160.0 - 100.0) * 65 + (6.0 - 10.0) * 65
    assert costs == pytest.approx(round_trip_costs(100.0, 160.0, 65, 20.0) + round_trip_costs(10.0, 6.0, 65, 20.0))
    assert net == pytest.approx(gross - costs)


def test_bearish_spread_stops_when_spot_rises_two_tenths_of_a_percent():
    """The Donchian call spread is stopped the minute spot trades 0.20% above the entry spot."""

    # Entry signal on the 10:00 bar -> filled at 10:05 with spot 23500;
    # stop = 23500 x 1.002 = 23547 touched at 10:40.
    spot = spot_session(dict.fromkeys(range(640, 650), 23560.0))
    spreads, notes = replay_hedged(BEARISH, spot, book(CHAIN), signal_on("10:00"), qty=65, slippage_pct=0.0,
                                   brokerage=20.0, max_loss=0.0, start=None, end=None)
    first = spreads[0]
    assert (first.entry_minute, first.exit_minute, first.exit_reason) == (605, 640, "EXIT_SL")
    assert first.main == Contract("CE", EXPIRY, 23700) and first.hedge == Contract("CE", EXPIRY, 24200)
    assert first.exit_spot == pytest.approx(23500.0 * 1.002)
    assert notes["signals"] >= 1


def test_no_entry_after_the_bearish_cutoff_and_time_exit_at_1514():
    """No entry after 10:59; an untouched spread is closed at the 15:14 square-off."""

    late = replay_hedged(BEARISH, spot_session({}), book(CHAIN), signal_on("11:00"), qty=65, slippage_pct=0.0,
                         brokerage=20.0, max_loss=0.0, start=None, end=None)[0]
    assert late == []  # the 11:00 bar completes at 11:05, after 10:59
    held = replay_hedged(BEARISH, spot_session({}), book(CHAIN), signal_on("10:00"), qty=65, slippage_pct=0.0,
                         brokerage=20.0, max_loss=0.0, start=None, end=None)[0]
    assert (held[0].exit_minute, held[0].exit_reason) == (15 * 60 + 14, "TIME_CUTOFF")


def test_bullish_put_spread_exits_on_its_signal_and_respects_the_cooldown():
    """The Supertrend put spread closes on its exit flag and waits 5 minutes before entering again."""

    bullish = replace(BEARISH, right="PE", timeframe=3, entry_cutoff_minute=15 * 60 + 14, cooldown_minutes=5,
                      exit_column="leave", spot_stop_pct=None, spot_target_pct=None, start_minute=9 * 60 + 18)

    def signals(window: pd.DataFrame) -> pd.DataFrame:
        """Scripted flags: entries on three bars, an exit on the 10:06 bar in between."""

        frame = window.copy()
        stamp = frame["timestamp"].dt.strftime("%H:%M")
        frame["enter"] = stamp.isin(["10:00", "10:09", "10:15"])
        frame["leave"] = stamp == "10:06"
        return frame

    chain = {("PE", 23300): 160.0, ("PE", 22800): 10.0}
    spreads, _ = replay_hedged(bullish, spot_session({}), book(chain), signals, qty=65, slippage_pct=0.0,
                               brokerage=20.0, max_loss=0.0, start=None, end=None)
    # In at 10:03, out on the 10:06 bar's flag at 10:09; the 10:09 bar (10:12) is
    # inside the 5-minute cool-off, the 10:15 bar (10:18) is not.
    assert [(s.entry_minute, s.exit_minute, s.exit_reason) for s in spreads] == [
        (603, 609, "SIGNAL_EXIT"), (618, 914, "TIME_CUTOFF")]
