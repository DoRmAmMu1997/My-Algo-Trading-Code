"""NIFTY option prices by real contract, small enough to keep open and quick to search.

`algo.py fetch-expired-options` leaves about 2.4 GB of CSV files, one per RELATIVE strike
("ATM+3"). `backtest_files/expired_option_book.py` explains why a held option has to be
looked up by its real strike and expiry instead, and this file reuses its key format.

Reading those files takes about a minute, which is too long to wait on every start. So the
prices are written once into two plain number files under `backtest_outputs/sandbox/`, and
after that they are opened without being read: the system loads only the parts a backtest
touches. The files are rebuilt when any CSV changes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from backtest_files.expired_option_book import (
    _EXPIRY_BITS,
    _MINUTE_BITS,
    _SESSION_BITS,
    _STRIKE_BITS,
    STRIKE_STEP,
    Contract,
    _key,
    _read_series,
    day_offset,
)
from dependencies.atomic_json import write_json_atomic
from strategy_sandbox.candle_store import OUTPUT_DIR, session_date
from strategy_sandbox.strategy_spec import STRIKE_BAND

logger = logging.getLogger(__name__)

#: The current week's contracts for every day, and next week's for expiry days.
OPTION_FOLDERS = (OUTPUT_DIR / "expired_options" / "nifty", OUTPUT_DIR / "expired_options" / "nifty_next")
CACHE_DIR = OUTPUT_DIR / "sandbox" / "premium_cache"
#: Raise this when the layout of the cache files changes, so old ones are rebuilt.
_LAYOUT = 1
_OPEN, _HIGH, _LOW, _CLOSE = range(4)


class PremiumsUnavailable(RuntimeError):
    """There are no option files to read. The message tells the user what to run."""


@dataclass(frozen=True)
class Span:
    """One contract's 1-minute candles over a stretch of time, oldest first."""

    session: np.ndarray
    minute: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


def _option_files(folders: Sequence[Path]) -> list[Path]:
    """Every option CSV in the folders, or `PremiumsUnavailable` with the command that downloads
    them.
    """

    files = [path for folder in folders for path in sorted(folder.glob("nifty_1m_WEEK_ATM*_*.csv"))]
    if not files:
        raise PremiumsUnavailable(
            "No option prices were found. Run `python algo.py fetch-expired-options --index nifty --lookback 5y`, "
            "or test on index points."
        )
    return files


def _fingerprint(files: Sequence[Path]) -> str:
    """Changes whenever any option file does, without reading them."""

    facts = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in files]
    return hashlib.sha256(json.dumps([_LAYOUT, facts]).encode()).hexdigest()


def one_key(contract: Contract, session: int, minute: int) -> int:
    """`expired_option_book._key` for a single moment, in plain integers.

    That function works on whole arrays and is 40 times slower for one value, which adds up:
    a backtest looks up tens of thousands.
    """

    key = 0 if contract.right == "CE" else 1
    key = key << _EXPIRY_BITS | day_offset(contract.expiry)
    key = key << _STRIKE_BITS | contract.strike // STRIKE_STEP
    key = key << _SESSION_BITS | session
    return key << _MINUTE_BITS | minute


class PremiumStore:
    """Sorted option candles. Build one with `PremiumStore.open`."""

    def __init__(self, keys: np.ndarray, prices: np.ndarray, expiries: dict[int, list[int]]) -> None:
        """``keys`` are packed contract-and-time numbers in order; ``prices`` are O, H, L, C per key."""

        self._keys = keys
        self._prices = prices
        self._expiries = expiries

    # -- opening -----------------------------------------------------------
    @classmethod
    def open(
        cls,
        folders: Sequence[Path] = OPTION_FOLDERS,
        cache_dir: Path = CACHE_DIR,
        progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> PremiumStore:
        """Open the cache, building it first when it is missing or out of date.

        ``progress(files_read, files_in_all)`` is called while it is being built.
        """

        files = _option_files(folders)
        fingerprint = _fingerprint(files)
        try:
            index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
            if index["fingerprint"] == fingerprint:
                return cls._opened(cache_dir, index)
        except (OSError, ValueError, KeyError, TypeError):
            # Missing on the first run. Later it means that somebody deleted or damaged one of
            # the files; they are large and easy to mistake for leftovers. Both are rebuilt.
            logger.info("The option price cache is missing or not readable, so it is built now.")
        return cls._opened(cache_dir, cls._build(files, fingerprint, cache_dir, progress))

    @classmethod
    def _opened(cls, cache_dir: Path, index: dict) -> PremiumStore:
        """The cache that ``index`` describes. Raises OSError or ValueError when a file is unusable."""

        return cls(
            np.load(cache_dir / index["keys"], mmap_mode="r"),
            np.load(cache_dir / index["prices"], mmap_mode="r"),
            {int(session): expiries for session, expiries in index["expiries"].items()},
        )

    @staticmethod
    def _build(files: Sequence[Path], fingerprint: str, cache_dir: Path, progress: Callable[[int, int], None]) -> dict:
        """Read every CSV once and write the two number files and their index.

        The index is written last. Until then the old cache stays the valid one, so a build that
        is cancelled or interrupted leaves nothing half finished behind.
        """

        keys, prices = [], []
        expiries: dict[int, set[int]] = {}
        for done, path in enumerate(files, start=1):
            rows = _read_series(path)
            right = 0 if path.stem.endswith("CALL") else 1
            columns = (rows[name].to_numpy() for name in ("expiry", "strike", "session", "minute"))
            keys.append(_key(np.full(len(rows), right), *columns))
            prices.append(rows[["open", "high", "low", "close"]].to_numpy(np.float32))
            for session, expiry in rows[["session", "expiry"]].drop_duplicates().itertuples(index=False):
                expiries.setdefault(int(session), set()).add(int(expiry))
            progress(done, len(files))
        all_keys = np.concatenate(keys)
        del keys
        # `return_index` gives the first row of each key, so a doubled candle is kept once.
        unique, first = np.unique(all_keys, return_index=True)
        del all_keys

        cache_dir.mkdir(parents=True, exist_ok=True)
        # New names for every build: a running sandbox may still have the old files open,
        # and Windows does not allow replacing those. The index switches over at the end.
        names = {"keys": f"keys_{fingerprint[:12]}.npy", "prices": f"prices_{fingerprint[:12]}.npy"}
        np.save(cache_dir / names["keys"], unique)
        np.save(cache_dir / names["prices"], np.concatenate(prices)[first])
        index = {
            "fingerprint": fingerprint,
            **names,
            "expiries": {str(session): sorted(found) for session, found in sorted(expiries.items())},
        }
        write_json_atomic(cache_dir / "index.json", index, durable=False)
        for stale in cache_dir.glob("*.npy"):
            if stale.name not in names.values():
                # It may still be open in another sandbox; the next build removes it then.
                with contextlib.suppress(OSError):
                    stale.unlink()
        return index

    # -- looking up --------------------------------------------------------
    def _bound(self, contract: Contract, session: int, minute: int) -> int:
        """Position of the first candle of ``contract`` at or after a moment."""

        return int(np.searchsorted(self._keys, one_key(contract, session, minute)))

    def _row(self, contract: Contract, session: int, minute: int, *, since_session: int) -> tuple[float, bool] | None:
        """The open at ``minute``, else the last close since the start of ``since_session``."""

        at = self._bound(contract, session, minute)
        if at < len(self._keys) and at < self._bound(contract, session, minute + 1):
            return round(float(self._prices[at, _OPEN]), 2), True
        if at > self._bound(contract, since_session, 0):
            return round(float(self._prices[at - 1, _CLOSE]), 2), False
        return None

    def price_at(self, contract: Contract, session: int, minute: int) -> tuple[float, bool] | None:
        """What an order at ``minute`` pays: that candle's open.

        Returns ``(price, exact)``. Without a candle at that minute it is the last close
        earlier the same day, and ``exact`` is False. None when there is neither.
        """

        return self._row(contract, session, minute, since_session=session)

    def last_seen(self, contract: Contract, session: int, minute: int) -> float | None:
        """The contract's most recent price on any day up to that moment, or None."""

        found = self._row(contract, session, minute, since_session=0)
        return found[0] if found else None

    def span(self, contract: Contract, start: tuple[int, int], end: tuple[int, int]) -> Span:
        """Every candle from ``start`` up to, but not including, ``end`` (session, minute)."""

        low, high = self._bound(contract, *start), self._bound(contract, *end)
        keys, prices = np.asarray(self._keys[low:high]), np.asarray(self._prices[low:high], dtype=float).round(2)
        return Span(
            session=(keys >> _MINUTE_BITS) & ((1 << _SESSION_BITS) - 1),
            minute=keys & ((1 << _MINUTE_BITS) - 1),
            open=prices[:, _OPEN],
            high=prices[:, _HIGH],
            low=prices[:, _LOW],
            close=prices[:, _CLOSE],
        )

    def expiry_for(self, session: int, on_expiry_day: str) -> date | None:
        """The weekly expiry to trade on a day, or None when that day has no option data.

        ``on_expiry_day`` is "same" or "next": which week to use when the day IS an expiry.
        """

        ahead = [expiry for expiry in self._expiries.get(session, []) if expiry >= session]
        if on_expiry_day == "next":
            ahead = [expiry for expiry in ahead if expiry > session]
        return session_date(ahead[0]) if ahead else None

    def nearest_premium(
        self, right: str, expiry: date, session: int, minute: int, spot: float, target: float
    ) -> Contract | None:
        """The contract trading nearest ``target`` rupees, among the strikes the files hold."""

        steps = np.arange(-STRIKE_BAND, STRIKE_BAND + 1) + round(spot / STRIKE_STEP)
        code = 0 if right == "CE" else 1
        # `price_at` for all 21 strikes in one search: where each one's day starts, where
        # this minute is, and where the next minute is.
        day, now, after = (
            np.searchsorted(self._keys, _key(np.full(len(steps), code), day_offset(expiry), steps, session, moment))
            for moment in (0, minute, minute + 1)
        )
        exact = now < after
        traded = exact | (now > day)
        if not traded.any():
            return None
        rows = np.where(exact, now, now - 1)[traded]
        prices = np.asarray(self._prices[rows], dtype=float).round(2)
        paid = np.where(exact[traded], prices[:, _OPEN], prices[:, _CLOSE])
        nearest = steps[traded][np.argmin(np.abs(paid - target))]
        return Contract(right, expiry, int(nearest) * STRIKE_STEP)
