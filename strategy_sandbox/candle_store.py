"""Index candles, arranged for a backtest that has to finish in seconds.

Two views of the same prices:

- the TAPE: every 1-minute candle as plain number arrays. Trades are filled and stops
  are checked on it;
- BARS: the candles the strategy looks at (1 to 60 minutes each). Indicators are computed
  on them once, and each bar knows which minute an order placed at its close would reach.

Time is kept as whole numbers, like in the other backtests: a "session" counts days from
a fixed date and a "minute" counts minutes after midnight (09:15 = 555).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest_files.expired_option_book import EPOCH, session_offsets
from dependencies.dashboard_history import load_history_frame

#: Bar sizes on offer, in minutes.
TIMEFRAMES = (1, 3, 5, 10, 15, 30, 60)
MARKET_OPEN = 9 * 60 + 15
MARKET_CLOSE = 15 * 60 + 30
#: A session with fewer minutes than this is a special one, such as the one-hour Diwali
#: session. Nothing is entered on it: there is no 15:15 to square off at.
SHORT_SESSION_MINUTES = 200
#: Minutes in one day, rounded up to a power of two, so (session, minute) packs into one
#: number that sorts in time order.
_DAY = 2048

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "backtest_outputs"
#: The files `python algo.py fetch-data --index <name>` writes.
CANDLE_FILES = {
    "NIFTY": OUTPUT_DIR / "nifty_renko_futures_5y_1min_data.csv",
    "BANKNIFTY": OUTPUT_DIR / "banknifty_renko_futures_5y_1min_data.csv",
}


def session_date(session: int) -> date:
    """The calendar day of a session number."""

    return date.fromordinal(EPOCH + int(session))


def time_key(session: Any, minute: Any) -> Any:
    """(session, minute) as one number that sorts in time order. Works on whole arrays."""

    return session * _DAY + minute


@dataclass(frozen=True)
class Tape:
    """Every 1-minute candle, oldest first, one array per column."""

    session: np.ndarray
    minute: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    @cached_property
    def key(self) -> np.ndarray:
        """Each candle's time as one sortable number."""

        return time_key(self.session, self.minute)

    def at_or_after(self, session: int, minute: int) -> int:
        """Index of the first candle at or after a moment (may be past the end)."""

        return int(np.searchsorted(self.key, time_key(session, minute)))

    def last_of_session(self, session: int) -> int:
        """Index of the last candle on or before the end of a session."""

        return int(np.searchsorted(self.key, time_key(session + 1, 0))) - 1


@dataclass(frozen=True)
class Bars:
    """The candles a strategy decides on. All arrays have one entry per bar."""

    minutes: int
    frame: pd.DataFrame  # timestamp (the bar's START), open, high, low, close, session_date
    session: np.ndarray
    #: Minute of the day at which the bar is complete and a decision can be made.
    decision_minute: np.ndarray
    #: Tape index an order sent at that moment is filled on: the next minute that exists.
    #: Equal to the tape's length when no later candle exists.
    fill: np.ndarray
    #: One row per session, for levels that come from the day before.
    days: pd.DataFrame
    #: The 1-minute candles underneath, for levels measured in minutes.
    tape: Tape
    #: Indicator values already computed for these bars. See `indicator_catalog.compute`.
    cache: dict[Any, dict[str, np.ndarray]] = field(default_factory=dict, compare=False, repr=False)


class IndexCandles:
    """One index's history. Bars of each size are built once and kept."""

    def __init__(self, frame: pd.DataFrame) -> None:
        """``frame`` holds 1-minute candles: timestamp, open, high, low, close, in time order."""

        clock = frame["timestamp"].dt.hour * 60 + frame["timestamp"].dt.minute
        inside = (clock >= MARKET_OPEN) & (clock < MARKET_CLOSE)
        self._frame = frame.loc[inside, ["timestamp", "open", "high", "low", "close"]].reset_index(drop=True)
        self.tape = Tape(
            session=session_offsets(self._frame["timestamp"]).to_numpy(np.int64),
            minute=clock[inside].to_numpy(np.int64),
            **{name: self._frame[name].to_numpy(float) for name in ("open", "high", "low", "close")},
        )
        self._bars: dict[int, Bars] = {}

    @classmethod
    def load(cls, path: Path) -> IndexCandles:
        """Read one `fetch-data` CSV. Raises `HistoryUnavailable` when it is not usable."""

        return cls(load_history_frame(path))

    @property
    def first_day(self) -> date:
        """The first day with candles."""

        return session_date(self.tape.session[0])

    @property
    def last_day(self) -> date:
        """The last day with candles."""

        return session_date(self.tape.session[-1])

    @cached_property
    def short_session_numbers(self) -> np.ndarray:
        """The special short sessions, as session numbers."""

        sessions, counts = np.unique(self.tape.session, return_counts=True)
        return sessions[counts < SHORT_SESSION_MINUTES]

    @property
    def short_sessions(self) -> list[date]:
        """The special short sessions, as dates."""

        return [session_date(session) for session in self.short_session_numbers]

    def bars(self, minutes: int) -> Bars:
        """The bars of one size, counted from 09:15 as Indian charts do.

        A bar is kept only when every one of its minutes exists. One with a missing minute
        could have a wrong high, low or close, and the live bot never uses such a bar. The
        day's last bar may be shorter than the rest: the 15:15 bar of a 60-minute chart
        covers 15 minutes.
        """

        if minutes not in self._bars:
            self._bars[minutes] = self._build(minutes)
        return self._bars[minutes]

    def _build(self, minutes: int) -> Bars:
        """Fold the minutes into bars of one size.

        A bar is found by its slot: minutes 0-14 after the open are slot 0 of a 15-minute chart,
        15-29 slot 1, and so on. The tape is in time order, so a new bar starts wherever the
        slot or the day changes.
        """

        tape = self.tape
        slot = (tape.minute - MARKET_OPEN) // minutes
        starts = np.flatnonzero(np.r_[True, np.diff(time_key(tape.session, slot)) != 0])
        counts = np.diff(np.r_[starts, len(slot)])
        begins = MARKET_OPEN + slot[starts] * minutes
        ends = np.minimum(begins + minutes, MARKET_CLOSE)
        # Minutes are unique and sorted, so having as many as the bar is long means having
        # every one of them.
        whole = counts == ends - begins
        bars = pd.DataFrame(
            {
                "timestamp": self._frame["timestamp"].to_numpy()[starts],
                "open": tape.open[starts],
                "high": np.maximum.reduceat(tape.high, starts),
                "low": np.minimum.reduceat(tape.low, starts),
                "close": tape.close[starts + counts - 1],
            }
        )[whole].reset_index(drop=True)
        bars["session_date"] = bars["timestamp"].dt.date
        session, decision_minute = tape.session[starts][whole], ends[whole]
        return Bars(
            minutes=minutes,
            frame=bars,
            session=session,
            decision_minute=decision_minute,
            fill=np.searchsorted(tape.key, time_key(session, decision_minute)),
            days=self._days,
            tape=tape,
        )

    @cached_property
    def _days(self) -> pd.DataFrame:
        """One row per session. Built from the minutes, so it never depends on the bar size."""

        grouped = self._frame.groupby(self.tape.session)
        days = grouped.agg(
            timestamp=("timestamp", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        )
        return days.rename_axis("session").reset_index()
