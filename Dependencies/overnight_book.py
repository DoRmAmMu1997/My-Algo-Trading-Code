"""Crash-durable "overnight book" of option legs carried past the close.

The BTST (buy-today-sell-tomorrow) worker holds positions overnight.  The
process may restart before the next morning, so every carried leg is written
to a small JSON file here.  The next session reads it back to restore the legs
and to excuse exactly those broker positions in the startup account audit.

This module is pure: it knows nothing about brokers or the runner.  It only
saves and loads :class:`CarriedLeg` records.

Safety rule: a book is all-or-nothing.  If the file is corrupt, has the wrong
schema, or ANY leg has a missing or wrongly typed field, the whole book is
reported unreadable (``readable=False``) and the file is left on disk
untouched, so a human can inspect it.  A half-loaded book could hide a real
open position.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Sibling modules are imported by bare name (like the broker adapters), so this
# file resolves the same whether the master imports it as ``Dependencies.x`` or
# a test imports it directly.
_DEPENDENCIES_DIR = Path(__file__).resolve().parent
if str(_DEPENDENCIES_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPENDENCIES_DIR))

from atomic_json import write_json_atomic  # noqa: E402

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

# Fixed vocabulary notes: safe to put in logs and Telegram (no free text).
NOTE_UNREADABLE = "book=unreadable"
NOTE_STALE_PAPER_PREFIX = "book=stale_paper_dropped:"

_IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class CarriedLeg:
    """One option leg held overnight. Every field is JSON-plain.

    ``quantity`` is signed: long is positive, short is negative.  ``role``,
    ``correlation_id`` and ``owner_id`` are what rebuild the ledger ``LegSpec``.
    """

    leg_id: str
    side: str  # "CE" or "PE"
    mode: str  # "PAPER" or "LIVE"
    broker: str
    broker_symbol: str
    security_id: int
    exchange_segment: str
    expiry: date
    strike: int
    quantity: int
    product: str  # "NRML" for live legs
    entry_fill: float
    entry_session: date
    entry_time: str
    stop: float
    correlation_id: str
    role: str
    owner_id: str


@dataclass(frozen=True)
class DayRecord:
    """Small per-session facts that must survive a restart, saved beside the legs.

    The legs alone cannot answer two questions a restarted worker needs:

    * ``sides_done`` -- which sides ("CE"/"PE") already ENTERED in ``session``.
      Each side trades at most once a day; without this, a restart after a
      side was stopped out could arm and buy it a second time.
    * ``today_realized_pnl`` / ``carried_realized_pnl`` -- realised P&L in
      ``session`` from legs opened that day versus legs carried in from an
      earlier day. Only the first counts against the daily max loss.

    The record is optional in the file: a book written without one still loads
    (``BookLoad.day`` is then ``None``).  If it IS present it must be valid,
    or the whole book is unreadable, exactly like a bad leg.
    """

    session: date
    sides_done: tuple[str, ...]
    today_realized_pnl: float
    carried_realized_pnl: float


@dataclass(frozen=True)
class BookLoad:
    """Result of reading the book: the legs, fixed-vocabulary notes, and trust.

    ``day`` is the optional :class:`DayRecord` (``None`` when the file has none).
    """

    legs: tuple[CarriedLeg, ...]
    notes: tuple[str, ...]
    readable: bool
    day: DayRecord | None = None


# Field name -> declared type, used to validate and decode each leg.
# Relies on ``from __future__ import annotations`` making each field type a string.
_FIELD_TYPES: dict[str, str] = {f.name: str(f.type) for f in fields(CarriedLeg)}
# The same for the day record; ``sides_done`` (a tuple) is checked on its own.
_DAY_FIELD_TYPES: dict[str, str] = {
    f.name: str(f.type) for f in fields(DayRecord) if f.name != "sides_done"
}


class _BadBook(Exception):
    """Internal: the file's content is not a valid book."""


def _decode_value(name: str, kind: str, value: Any) -> Any:
    """Check one JSON value against its declared type; convert dates back."""
    if kind == "str":
        if isinstance(value, str):
            return value
    elif kind == "int":
        # bool is an int subclass in Python; a True quantity is certainly wrong.
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif kind == "float":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):  # NaN / inf are never valid prices
                return number
    elif kind == "date" and isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise _BadBook(name)


def _decode_leg(raw: Any) -> CarriedLeg:
    """Build one CarriedLeg from its JSON dict, or raise _BadBook."""
    if not isinstance(raw, dict):
        raise _BadBook("leg")
    values = {}
    for name, kind in _FIELD_TYPES.items():
        if name not in raw:
            raise _BadBook(name)
        values[name] = _decode_value(name, kind, raw[name])
    return CarriedLeg(**values)


def _check_values(legs: Sequence[CarriedLeg]) -> None:
    """Reject a hand-edited book whose values are well-typed but nonsensical."""
    seen: set[str] = set()
    for leg in legs:
        if leg.mode not in ("PAPER", "LIVE"):
            raise _BadBook("mode")
        if leg.side not in ("CE", "PE"):
            raise _BadBook("side")
        if leg.quantity == 0:
            raise _BadBook("quantity")
        if leg.strike <= 0:
            raise _BadBook("strike")
        if leg.leg_id in seen:
            raise _BadBook("leg_id")
        seen.add(leg.leg_id)


def _decode_day(raw: Any) -> DayRecord:
    """Build the optional DayRecord from its JSON dict, or raise _BadBook."""
    if not isinstance(raw, dict):
        raise _BadBook("day")
    values = {}
    for name, kind in _DAY_FIELD_TYPES.items():
        if name not in raw:
            raise _BadBook(name)
        values[name] = _decode_value(name, kind, raw[name])
    sides = raw.get("sides_done")
    # A list of distinct "CE"/"PE" strings, nothing else.
    if (
        not isinstance(sides, list)
        or any(side not in ("CE", "PE") for side in sides)
        or len(set(sides)) != len(sides)
    ):
        raise _BadBook("sides_done")
    return DayRecord(sides_done=tuple(sides), **values)


def _encode_day(day: DayRecord) -> dict[str, Any]:
    """JSON form of the day record."""
    return {
        "session": day.session.isoformat(),
        "sides_done": list(day.sides_done),
        "today_realized_pnl": float(day.today_realized_pnl),
        "carried_realized_pnl": float(day.carried_realized_pnl),
    }


def _encode_leg(leg: CarriedLeg) -> dict[str, Any]:
    """JSON form of one leg: dates become ISO strings, the rest is plain."""
    out: dict[str, Any] = {}
    for name in _FIELD_TYPES:
        value = getattr(leg, name)
        out[name] = value.isoformat() if isinstance(value, date) else value
    return out


def load_overnight_book(path: Path, *, previous_session: date) -> BookLoad:
    """Read the book at ``path``.

    * Missing file: readable, no legs, no notes.
    * Corrupt/wrong-schema/badly typed file: unreadable, no legs, note
      ``book=unreadable``; the file is NOT touched.
    * PAPER legs entered before ``previous_session`` are stale and dropped
      (note ``book=stale_paper_dropped:<n>``).  LIVE legs are never dropped
      for age: a real broker position stays real until it is closed.
    * The optional top-level ``day`` record is returned as ``BookLoad.day``
      (``None`` when absent); a malformed one makes the book unreadable.
    """
    if not path.exists():
        return BookLoad(legs=(), notes=(), readable=True)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
            raise _BadBook("schema")
        raw_legs = document.get("legs")
        if not isinstance(raw_legs, list):
            raise _BadBook("legs")
        # Decode EVERY leg before keeping any, so one bad leg fails the lot
        # (a half-loaded book could hide a real open position).
        legs = [_decode_leg(raw) for raw in raw_legs]
        _check_values(legs)
        day = _decode_day(document["day"]) if "day" in document else None
    except (OSError, ValueError, RecursionError, OverflowError, _BadBook) as exc:
        # ValueError covers json.JSONDecodeError and bad unicode.
        log.error("Overnight book at %s is unreadable (%s); leaving it untouched.",
                  path, type(exc).__name__)
        return BookLoad(legs=(), notes=(NOTE_UNREADABLE,), readable=False)

    # Age filter: only PAPER legs expire. A LIVE leg is a real broker position,
    # so dropping it silently would leave exposure the runner no longer knows about.
    kept = [
        leg for leg in legs
        if not (leg.mode == "PAPER" and leg.entry_session < previous_session)
    ]
    dropped = len(legs) - len(kept)
    notes: tuple[str, ...] = ()
    if dropped:
        notes = (f"{NOTE_STALE_PAPER_PREFIX}{dropped}",)
    return BookLoad(legs=tuple(kept), notes=notes, readable=True, day=day)


class OvernightBook:
    """Writer for the overnight book. Every save is durable (fsync'd)."""

    def __init__(self, path: Path, *, broker: str) -> None:
        """Remember where the book lives and which broker it belongs to.

        ``path`` is the JSON file (nothing is read or created here).  ``broker``
        is stamped into every saved document so a book is traceable to the
        account whose positions it describes.  ``_lock`` serialises saves from
        different threads, and ``_archived`` makes sure the copy-aside of the
        previous file happens only before this process's FIRST save.
        """
        self.path = path
        self.broker = broker
        self._lock = threading.Lock()
        self._archived = False

    def _archive_previous_file(self) -> None:
        """Copy an existing book aside before this process's first save.

        The active book is COPIED, never moved: the original stays in place
        until `write_json_atomic` atomically replaces it with the new document.
        Moving it first would leave NO active book if the process crashed (or
        the write failed) in between -- and the loader treats a missing book as
        an empty one, so the carried legs would silently drop out of the next
        restore. The copy is durable (temp file, flush + fsync, then rename),
        so an archive is either complete or absent, and it is byte-for-byte,
        so even an unreadable book is preserved as it was.

        A previous book that is readable but holds no legs and no day record
        has nothing worth keeping, so it is simply overwritten (otherwise every
        quiet day would leave one more ``.recovery`` file behind).  A book with
        legs, a day record, or one that cannot be read is always archived.
        """
        if not self.path.is_file():
            return
        existing = load_overnight_book(self.path, previous_session=date.min)
        if existing.readable and not existing.legs and existing.day is None:
            return
        timestamp = datetime.now(_IST).strftime("%Y%m%dT%H%M%S%f")
        suffix = self.path.suffix
        stem = self.path.name[: -len(suffix)] if suffix else self.path.name
        archive = self.path.with_name(f"{stem}.{timestamp}.recovery{suffix}")
        data = self.path.read_bytes()
        tmp_path = archive.with_name(archive.name + ".tmp")
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, archive)
        log.warning("Archived a copy of the previous overnight book before saving: %s", archive)

    def save(self, legs: Sequence[CarriedLeg], *, day: DayRecord | None = None) -> None:
        """Durably write the full set of carried legs (an empty set is written, not deleted).

        ``day`` (optional) is written as the top-level ``day`` record; without
        it the file has no ``day`` key, exactly as before the field existed.
        """
        document: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "broker": self.broker,
            "saved_at": datetime.now(_IST).isoformat(),
            "legs": [_encode_leg(leg) for leg in legs],
        }
        if day is not None:
            document["day"] = _encode_day(day)
        with self._lock:
            if not self._archived:
                self._archive_previous_file()
                self._archived = True
            write_json_atomic(self.path, document, durable=True)
