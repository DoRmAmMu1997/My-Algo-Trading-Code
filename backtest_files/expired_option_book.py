"""
Contract-keyed lookups over the expired-option history, shared by backtests.

Why this exists
---------------
``python algo.py fetch-expired-options`` writes one CSV per RELATIVE strike
(``nifty_1m_WEEK_ATM+3_CALL.csv`` ...): at every minute "ATM+3" is whichever
strike sits three steps above spot at that minute. A real position does not
work like that -- it holds ONE contract, and spot drifts away from it. So this
module re-keys every row by the real contract (expiry, absolute strike, CE/PE)
and answers the questions a backtest asks about a held option:

- ``bars(contract, session)``      every 1-minute bar of that contract that day;
- ``price_at(contract, session, minute)``  the price the live worker would get
  for a market order placed at that minute (the bar's open), falling back to
  the most recent earlier close when the contract has no bar exactly then;
- ``oi_at(contract, session, minute)``  the open interest last reported by then;
- ``expiry_on(session)``           which expiry the folder holds for a session
  (near week for ``--expiry-code 1``, next week for ``--expiry-code 2``);
- ``chain(session, minute, expiry)`` every contract's close at one minute, with
  open interest, for strategies that pick a strike by premium or read PCR;
- ``candles(contract, session)``   the same day as a DataFrame WITH volume, for
  strategies that need a VWAP (only after ``load_option_frame(with_volume=True)``).

A worked example of the re-keying
---------------------------------
Say spot is 23,510 at 09:16 and 23,560 at 09:17. The file ``..._ATM_CALL.csv``
then holds the 23,500 CE at 09:16 but the 23,550 CE at 09:17 -- same file, two
different contracts. If we bought the 23,500 CE at 09:16, its 09:17 price is no
longer in the ATM file at all; it moved to ``..._ATM-1_CALL.csv``. Re-keying
every row by (CE, expiry, 23500) gathers that contract's bars back together, no
matter which relative file each minute came from.

How lookups stay fast
---------------------
Five years of 1-minute data across 21 strikes x 2 rights is tens of millions of
rows. Filtering a DataFrame for every price lookup would be far too slow, so
each row's five coordinates are packed into ONE 64-bit integer (see ``_key``)
and the keys are sorted once. Finding "all bars of this contract on this day"
is then two binary searches (``np.searchsorted``) -- microseconds, not seconds.

``btst_option_buying_backtest.py`` has its own older copy of this idea; new
backtests should use this module.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# NIFTY strikes are 50 points apart, so a strike is stored as "number of 50-point
# steps" (23,500 -> 470). That keeps the strike small enough to fit its bit field.
STRIKE_STEP = 50
# Dates are stored as whole days counted from this fixed day, which turns a date
# into a small integer that can be packed into a key.
EPOCH = date(2015, 1, 1).toordinal()
# Bit widths of the five packed fields. Each must hold its largest value:
#   minute  11 bits -> up to 2047 (a day has 1440 minutes)
#   session 14 bits -> up to 16383 days after EPOCH (about the year 2059)
#   strike  12 bits -> up to 4095 steps of 50 (204,750 points)
#   expiry  14 bits -> same range as session
# plus 1 bit for the right (CE = 0, PE = 1): 52 bits in all, inside an int64.
_MINUTE_BITS, _SESSION_BITS, _STRIKE_BITS, _EXPIRY_BITS = 11, 14, 12, 14


@dataclass(frozen=True)
class Contract:
    """A real option contract (not a relative ATM+n label).

    ``frozen=True`` makes it hashable, so a Contract can be a dictionary key
    (``chain()`` returns ``{Contract: (close, oi)}``) and two Contracts with the
    same fields compare equal.
    """

    right: str  # "CE" (call) or "PE" (put)
    expiry: date  # the contract's expiry day
    strike: int  # absolute strike in index points, e.g. 23500


def day_offset(day: date) -> int:
    """Days from EPOCH, the integer form every key uses (2015-01-02 -> 1)."""

    return day.toordinal() - EPOCH


def session_offsets(stamps: pd.Series) -> pd.Series:
    """Day offsets from EPOCH for a Series of timestamps (the ``session`` key).

    ``normalize()`` drops the time of day, so every minute of one trading day
    maps to the same integer.
    """

    return (stamps.dt.normalize() - pd.Timestamp(date.fromordinal(EPOCH))).dt.days


def _key(right, expiry, strike, session, minute) -> np.ndarray:
    """Pack right | expiry | strike-step | session | minute into int64 keys.

    Think of it as writing the five numbers side by side in binary, most
    important first. Because ``right`` and ``expiry`` sit in the highest bits,
    sorting the keys sorts rows by contract first, then by day, then by minute
    -- so one contract's bars on one day end up next to each other.

    Each argument may be a single value or a whole numpy array (one per row).

    Worked example (small numbers to keep it readable): right=1 (PE), then
    expiry, strike 470 (= 23,500), session and minute 555 (09:15) are each
    shifted in to the left of the previous fields. Reading a field back is
    the reverse: shift right past the fields below it, then mask with
    ``(1 << bits) - 1`` -- e.g. ``key & 2047`` is the minute.
    """

    key = np.asarray(right).astype(np.int64)
    for value, bits in ((expiry, _EXPIRY_BITS), (strike, _STRIKE_BITS), (session, _SESSION_BITS),
                        (minute, _MINUTE_BITS)):
        # Shift what we have so far left to make room, then drop the next field
        # into the freed low bits with a bitwise OR.
        key = (key << bits) | np.asarray(value).astype(np.int64)
    return key


def _read_series(path: Path, *, with_volume: bool = False) -> pd.DataFrame:
    """Read one relative-strike CSV down to compact numeric columns.

    The output has one row per minute with integer ``session``, ``minute``,
    ``expiry`` and ``strike`` (in 50-point steps) plus OHLC and open interest.
    The relative label ("ATM+3") is deliberately thrown away: from here on a
    row is identified only by the real contract it belongs to.

    ``with_volume`` adds the traded volume. It is opt-in because five years of an
    extra column is memory that most backtests would pay for and never use.
    """

    wanted = ["timestamp", "open", "high", "low", "close", "oi", "strike_price", "expiry_date"]
    if with_volume:
        wanted.append("volume")
    # Read only the header first, so a file without an "oi" column (older
    # downloads) still loads instead of failing on a missing column.
    header = pd.read_csv(path, nrows=0).columns
    columns = [name for name in wanted if name in header]
    try:
        # pyarrow parses large CSVs several times faster than the default engine.
        raw = pd.read_csv(path, usecols=columns, engine="pyarrow")
    except (ImportError, ValueError):
        raw = pd.read_csv(path, usecols=columns)
    stamps = pd.to_datetime(raw["timestamp"])
    epoch = pd.Timestamp(date.fromordinal(EPOCH))
    frame = pd.DataFrame({
        "session": (stamps.dt.normalize() - epoch).dt.days.astype(np.int32),
        "minute": (stamps.dt.hour * 60 + stamps.dt.minute).astype(np.int32),  # 09:15 -> 555
        "expiry": (pd.to_datetime(raw["expiry_date"]) - epoch).dt.days,
        "strike": np.round(raw["strike_price"] / STRIKE_STEP),  # 23500 -> 470
        "open": raw["open"].astype(np.float64),
        "high": raw["high"].astype(np.float64),
        "low": raw["low"].astype(np.float64),
        "close": raw["close"].astype(np.float64),
        "oi": raw["oi"].astype(np.float64) if "oi" in raw else np.nan,
    })
    if with_volume:
        # Deliberately a KeyError when the file has none: a VWAP without volume
        # would be a different strategy, not a slightly worse one.
        frame["volume"] = raw["volume"].astype(np.float64)
    # Rows with no derivable expiry (the tail past the calendar) or no strike
    # cannot be keyed to a contract, so they are dropped rather than guessed.
    frame = frame.dropna(subset=["expiry", "strike", "open", "high", "low", "close"])
    # Only now, with the NaNs gone, can these become integers.
    frame["expiry"] = frame["expiry"].astype(np.int32)
    frame["strike"] = frame["strike"].astype(np.int32)
    return frame


def load_option_frame(options_dir: Path, sessions: set[int] | None = None, *,
                      with_volume: bool = False) -> pd.DataFrame:
    """Merge every ATM+-n CALL/PUT file of one folder into one contract-keyed frame.

    ``sessions`` (day offsets) keeps only those days, which saves memory when a
    backtest needs a few sessions out of five years. ``with_volume`` also loads the
    traded volume, which ``OptionBook.candles`` needs.

    Raises FileNotFoundError when the folder has no CALL or no PUT files, so a
    wrong ``--options-dir`` fails loudly instead of producing zero trades.
    """

    parts = []
    # right_code is what goes into the key: 0 for calls, 1 for puts.
    for right_code, suffix in ((0, "CALL"), (1, "PUT")):
        paths = sorted(glob.glob(str(Path(options_dir) / f"nifty_1m_WEEK_ATM*_{suffix}.csv")))
        if not paths:
            raise FileNotFoundError(f"No {suffix} files in {options_dir}")
        for path in paths:
            part = _read_series(Path(path), with_volume=with_volume)
            if sessions is not None:
                part = part.loc[part["session"].isin(sessions)]
            # `assign` returns a new frame, avoiding pandas' "setting on a copy"
            # trap that a plain `part["right"] = ...` on a filtered frame hits.
            part = part.assign(right=np.int8(right_code))
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


class OptionBook:
    """Contract-keyed 1-minute option bars, built once from ``load_option_frame``.

    Internally it keeps three parallel numpy arrays, all in key order:
    ``_keys`` (the packed int64 keys), ``_values`` (open, high, low, close, oi
    per row) and ``_minutes`` (the minute field, unpacked once for speed).
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        """Index ``frame`` (from ``load_option_frame``) for fast binary-search lookups.

        All the heavy work happens once, here: every row gets its packed key,
        rows are sorted by key, and duplicates are dropped. After that every
        lookup (``bars``, ``price_at``, ``oi_at``) is a pair of binary searches.
        """

        keys = _key(frame["right"].to_numpy(), frame["expiry"].to_numpy(), frame["strike"].to_numpy(),
                    frame["session"].to_numpy(), frame["minute"].to_numpy())
        # `order` lists the row numbers in sorted-key order; using it on the
        # values keeps every value lined up with its key.
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        # One contract can appear in two relative files at the same minute only
        # through a data glitch; keep the first row so lookups stay unique.
        unique, first = np.unique(sorted_keys, return_index=True)
        self._keys = unique
        values = frame[["open", "high", "low", "close", "oi"]].to_numpy(dtype=float)[order][first]
        self._values = values
        # Same row order as `_values`, in an array of its own: None marks a book
        # loaded without volume, which `candles` refuses instead of guessing.
        self._volume = (
            frame["volume"].to_numpy(dtype=float)[order][first] if "volume" in frame.columns else None
        )
        # The minute is the lowest 11 bits of the key: mask everything else off.
        self._minutes = (unique & ((1 << _MINUTE_BITS) - 1)).astype(int)
        # The expiry each session's rows carry (the smallest one when a folder
        # holds two). Used to resolve "this folder's expiry" for a session.
        per_session = frame.groupby("session")["expiry"].min()
        self._expiry_by_session = {int(s): int(e) for s, e in per_session.items()}

    @property
    def sessions(self) -> list[int]:
        """Every session (day offset) the book has data for, ascending."""

        return sorted(self._expiry_by_session)

    def expiry_on(self, session: int) -> date | None:
        """The expiry this folder's rows carry on ``session``, or None if absent.

        For the default near-week folder that is the current-week expiry; for a
        folder fetched with ``--expiry-code 2`` it is the NEXT week's -- the
        "next-next" contract the ATM workers buy.
        """

        expiry = self._expiry_by_session.get(int(session))
        return None if expiry is None else date.fromordinal(EPOCH + expiry)

    def _range(self, contract: Contract, session: int) -> tuple[int, int]:
        """Index range [lo, hi) of ``contract``'s rows on ``session`` in the sorted arrays.

        The smallest possible key for that contract and day has minute 0; the
        largest is just below minute 2048. Every key in between belongs to it,
        so two binary searches bracket exactly that day's bars.
        """

        base = _key(np.array([0 if contract.right == "CE" else 1]), np.array([day_offset(contract.expiry)]),
                    np.array([contract.strike // STRIKE_STEP]), np.array([session]), np.array([0]))[0]
        lo, hi = np.searchsorted(self._keys, [base, base + (1 << _MINUTE_BITS)])
        return int(lo), int(hi)

    def bars(self, contract: Contract, session: int) -> dict[int, tuple[float, float, float, float]]:
        """All (open, high, low, close) bars of one contract on one session, by minute.

        An empty dict means the contract never appeared in the files that day
        (for example it sat outside the ATM+-n band the whole session).
        """

        lo, hi = self._range(contract, session)
        return {int(self._minutes[i]): tuple(map(float, self._values[i, :4])) for i in range(lo, hi)}

    def candles(self, contract: Contract, session: int) -> pd.DataFrame:
        """One contract's day as 1-minute candles with volume, in time order.

        The shape matches what the live worker gets from Dhan (``timestamp``,
        open, high, low, close, volume), so a signal generator can read either.

        A contract with no candles that day gives an empty table with the same
        columns. Raises ValueError when the book was loaded without volume.
        """

        if self._volume is None:
            raise ValueError("This book has no volume; load it with load_option_frame(..., with_volume=True)")
        lo, hi = self._range(contract, session)
        # Turn the packed integers back into times: day number -> midnight of that
        # day, plus the minute of the day (555 -> 09:15).
        day = pd.Timestamp(date.fromordinal(EPOCH + int(session)))
        return pd.DataFrame({
            "timestamp": day + pd.to_timedelta(self._minutes[lo:hi], unit="min"),
            "open": self._values[lo:hi, 0], "high": self._values[lo:hi, 1],
            "low": self._values[lo:hi, 2], "close": self._values[lo:hi, 3],
            "volume": self._volume[lo:hi],
        })

    def price_at(self, contract: Contract, session: int, minute: int) -> tuple[float, bool] | None:
        """Fill price of a market order at ``minute``: that bar's open.

        Returns ``(price, exact)``. When the contract has no bar at that exact
        minute, the most recent EARLIER close that day is used and ``exact`` is
        False, so callers can count how often the data forced a stale price.
        None means the contract has no bar at or before ``minute`` that day.

        Why the OPEN: a backtest decides at the moment a bar completes, so the
        order reaches the market at the start of the next minute -- the price
        at that instant is that minute's open.
        """

        lo, hi = self._range(contract, session)
        if lo == hi:
            return None
        minutes = self._minutes[lo:hi]
        # Position of the first bar at or after `minute`.
        at = int(np.searchsorted(minutes, minute))
        if at < len(minutes) and minutes[at] == minute:
            return float(self._values[lo + at, 0]), True  # column 0 = open
        if at == 0:
            return None  # nothing earlier today either
        return float(self._values[lo + at - 1, 3]), False  # column 3 = close of the bar before

    def oi_at(self, contract: Contract, session: int, minute: int) -> float | None:
        """Open interest last reported at or before ``minute`` that day, or None.

        Exchange OI is published every few minutes, and a strike only appears in
        the files while it sits inside ATM+-n, so "the latest known value" is the
        honest reading -- the same number a live option-chain call would show.
        """

        lo, hi = self._range(contract, session)
        if lo == hi:
            return None
        minutes = self._minutes[lo:hi]
        # side="right" puts `at` just AFTER any bar exactly at `minute`, so the
        # walk below starts with that bar.
        at = int(np.searchsorted(minutes, minute, side="right"))
        # Walk backwards past minutes whose OI field is blank (NaN).
        for i in range(at - 1, -1, -1):
            value = self._values[lo + i, 4]  # column 4 = oi
            if np.isfinite(value):
                return float(value)
        return None

    def chain(self, session: int, minute: int, expiry: date) -> dict[Contract, tuple[float, float]]:
        """Every contract of ``expiry`` printing at ``minute``: (close, open interest).

        This is a snapshot of the option chain as the files saw it at one
        minute -- what a strategy that picks "the option priced nearest Rs 160"
        needs. Only strikes inside the files' ATM+-n band can appear.
        """

        out: dict[Contract, tuple[float, float]] = {}
        exp = day_offset(expiry)
        for right_code, right in ((0, "CE"), (1, "PE")):
            # All keys of this right and expiry lie between strike 0 / day 0 /
            # minute 0 and the next expiry value; bracket them, then filter the
            # (much smaller) slice for the wanted day and minute.
            lo_key = _key(np.array([right_code]), np.array([exp]), np.array([0]), np.array([0]), np.array([0]))[0]
            hi_key = lo_key + (1 << (_STRIKE_BITS + _SESSION_BITS + _MINUTE_BITS))
            lo, hi = np.searchsorted(self._keys, [lo_key, hi_key])
            keys = self._keys[lo:hi]
            # Unpack the session field: shift the minute bits away, mask the rest.
            sessions = (keys >> _MINUTE_BITS) & ((1 << _SESSION_BITS) - 1)
            hit = np.nonzero((sessions == session) & (self._minutes[lo:hi] == minute))[0]
            for i in hit:
                # Unpack the strike field the same way (it sits above session and minute).
                strike = int((keys[i] >> (_SESSION_BITS + _MINUTE_BITS)) & ((1 << _STRIKE_BITS) - 1))
                close, oi = self._values[lo + i, 3], self._values[lo + i, 4]
                out[Contract(right, expiry, strike * STRIKE_STEP)] = (float(close), float(oi))
        return out


# ---------------------------------------------------------------------------
# Indian option trading costs (current NSE/SEBI rates, applied to every year
# alike so the years compare like-for-like)
# ---------------------------------------------------------------------------
STT_SELL = 0.0015  # Securities Transaction Tax: 0.15% of the SELL premium only (0.1% before April 2026)
EXCHANGE_TXN = 0.0003503  # NSE transaction charge on premium turnover (buy + sell)
SEBI_FEE = 10 / 1e7  # SEBI turnover fee: Rs 10 per crore
STAMP_BUY = 0.00003  # stamp duty: 0.003% of the BUY side only
GST = 0.18  # 18% GST, charged on brokerage + exchange charge + SEBI fee


def round_trip_costs(buy_price: float, sell_price: float, qty: int, brokerage: float) -> float:
    """Rupee charges for one bought-then-sold (or sold-then-bought) option round trip.

    ``buy_price`` / ``sell_price`` are per-unit premiums (already including any
    slippage), ``qty`` is the number of units (lots x lot size) and
    ``brokerage`` is rupees per ORDER -- a round trip is two orders.

    Example: buy 65 units at 100, sell at 120, Rs 20 per order ->
    brokerage 40 + exchange (14,300 x 0.035%) + STT (7,800 x 0.15%) + stamp
    (6,500 x 0.003%) + GST on the first two -- about Rs 65 in all.
    """

    buy_value, sell_value = buy_price * qty, sell_price * qty
    turnover = buy_value + sell_value
    exchange = turnover * EXCHANGE_TXN
    sebi = turnover * SEBI_FEE
    total_brokerage = 2 * brokerage
    return (
        total_brokerage + exchange + sebi
        + sell_value * STT_SELL + buy_value * STAMP_BUY
        + GST * (total_brokerage + exchange + sebi)
    )
