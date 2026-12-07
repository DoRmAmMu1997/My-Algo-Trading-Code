"""Tests for the crash-durable overnight book of carried BTST legs."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Any
from unittest import mock

import overnight_book
from overnight_book import (
    SCHEMA_VERSION,
    CarriedLeg,
    DayRecord,
    OvernightBook,
    load_overnight_book,
)

TODAY = date(2026, 12, 7)


def _leg(**overrides: Any) -> CarriedLeg:
    """Build one CarriedLeg with sensible LIVE defaults; keyword overrides change single fields."""
    base: dict[str, Any] = {
        "leg_id": "L1", "side": "CE", "mode": "LIVE", "broker": "ZERODHA",
        "broker_symbol": "NIFTY26DEC24000CE", "security_id": 12345,
        "exchange_segment": "NSE_FNO", "expiry": date(2026, 12, 15), "strike": 24000,
        "quantity": -75, "product": "NRML", "entry_fill": 62.5,
        "entry_session": date(2026, 12, 4), "entry_time": "15:10:00", "stop": 31.25,
        "correlation_id": "corr-1", "role": "BTST_CE", "owner_id": "BTST",
    }
    base.update(overrides)
    return CarriedLeg(**base)


class OvernightBookTests(unittest.TestCase):
    """Tests for the crash-durable overnight book: saving, loading, and failing closed on any doubt."""
    def setUp(self) -> None:
        """Give each test its own temporary book path that is cleaned up afterwards."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "overnight_book.json"

    def test_roundtrip_keeps_every_field(self) -> None:
        """Save then load returns equal legs (dates restored, signed quantity kept), so nothing is lost across a
        restart.
        """
        legs = [_leg(), _leg(leg_id="L2", side="PE", mode="PAPER", quantity=75)]
        OvernightBook(self.path, broker="ZERODHA").save(legs)
        loaded = load_overnight_book(self.path, previous_session=date(2026, 12, 4))
        self.assertTrue(loaded.readable)
        self.assertEqual(loaded.notes, ())
        self.assertEqual(list(loaded.legs), legs)
        self.assertIsInstance(loaded.legs[0].expiry, date)
        self.assertEqual(loaded.legs[0].quantity, -75)

    def test_missing_book_is_empty_and_readable(self) -> None:
        """No file means a readable, empty book (a normal first run), not an error."""
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertTrue(loaded.readable)
        self.assertEqual(loaded.legs, ())
        self.assertEqual(loaded.notes, ())

    def test_corrupt_book_restores_nothing_and_keeps_file(self) -> None:
        """A corrupt file is reported unreadable and left byte-for-byte on disk so a human can inspect it."""
        self.path.write_bytes(b"{not json at all")
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertFalse(loaded.readable)
        self.assertEqual(loaded.legs, ())
        self.assertEqual(loaded.notes, ("book=unreadable",))
        self.assertEqual(self.path.read_bytes(), b"{not json at all")

    def test_wrong_schema_is_unreadable(self) -> None:
        """A wrong schema version or wrong top-level shape makes the whole book unreadable instead of guessed
        at.
        """
        for doc in (
            {"schema_version": SCHEMA_VERSION + 1, "legs": []},
            {"schema_version": SCHEMA_VERSION},
            {"schema_version": SCHEMA_VERSION, "legs": "x"},
            [1, 2],
        ):
            self.path.write_text(json.dumps(doc), encoding="utf-8")
            loaded = load_overnight_book(self.path, previous_session=TODAY)
            self.assertFalse(loaded.readable, doc)
            self.assertEqual(loaded.notes, ("book=unreadable",))

    def test_one_bad_leg_makes_whole_book_unreadable(self) -> None:
        """One bad leg (missing or mistyped field) makes the WHOLE book unreadable, because a half-loaded book
        could hide a real position.
        """
        OvernightBook(self.path, broker="ZERODHA").save([_leg(), _leg(leg_id="L2")])
        doc = json.loads(self.path.read_text("utf-8"))
        mutations = [
            lambda leg: leg.pop("stop"),
            lambda leg: leg.__setitem__("quantity", "75"),
            lambda leg: leg.__setitem__("quantity", True),
            lambda leg: leg.__setitem__("strike", 24000.5),
            lambda leg: leg.__setitem__("expiry", "not-a-date"),
            lambda leg: leg.__setitem__("expiry", 5),
            lambda leg: leg.__setitem__("entry_fill", "x"),
            lambda leg: leg.__setitem__("side", None),
        ]
        for mutate in mutations:
            bad = json.loads(json.dumps(doc))
            mutate(bad["legs"][1])
            self.path.write_text(json.dumps(bad), encoding="utf-8")
            loaded = load_overnight_book(self.path, previous_session=TODAY)
            self.assertFalse(loaded.readable)
            self.assertEqual(loaded.legs, ())
        bad = json.loads(json.dumps(doc))
        bad["legs"][0] = "nope"
        self.path.write_text(json.dumps(bad), encoding="utf-8")
        self.assertFalse(load_overnight_book(self.path, previous_session=TODAY).readable)

    def test_deeply_nested_json_fails_closed(self) -> None:
        """Absurdly nested JSON (which raises RecursionError) fails closed rather than crashing startup."""
        self.path.write_text("[" * 100000, encoding="utf-8")
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertFalse(loaded.readable)
        self.assertEqual(loaded.notes, ("book=unreadable",))

    def test_huge_integer_in_float_field_fails_closed(self) -> None:
        """A 400-digit number in a price field (OverflowError on float conversion) fails closed."""
        OvernightBook(self.path, broker="ZERODHA").save([_leg()])
        text = self.path.read_text("utf-8").replace('"entry_fill": 62.5', '"entry_fill": ' + "9" * 400)
        self.path.write_text(text, encoding="utf-8")
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertFalse(loaded.readable)
        self.assertEqual(loaded.notes, ("book=unreadable",))

    def test_unreadable_path_fails_closed(self) -> None:
        """A path that cannot be read as a file (a directory is there) fails closed as unreadable."""
        self.path.mkdir()  # a directory where the file should be -> OSError
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertFalse(loaded.readable)
        self.assertEqual(loaded.legs, ())
        self.assertEqual(loaded.notes, ("book=unreadable",))

    def test_nonsensical_values_make_whole_book_unreadable(self) -> None:
        """Well-typed but nonsensical values (bad mode/side, zero quantity, NaN/inf, bad strike) make the book
        unreadable.
        """
        cases = {
            "bad mode": ("mode", "live"),
            "bad side": ("side", "XX"),
            "zero quantity": ("quantity", 0),
            "nan fill": ("entry_fill", float("nan")),
            "inf stop": ("stop", float("inf")),
            "zero strike": ("strike", 0),
            "negative strike": ("strike", -5),
        }
        for label, (field, value) in cases.items():
            with self.subTest(label):
                OvernightBook(self.path, broker="ZERODHA").save([_leg(), _leg(leg_id="L2")])
                doc = json.loads(self.path.read_text("utf-8"))
                doc["legs"][1][field] = value
                self.path.write_text(json.dumps(doc), encoding="utf-8")
                loaded = load_overnight_book(self.path, previous_session=TODAY)
                self.assertFalse(loaded.readable)
                self.assertEqual(loaded.legs, ())

    def test_duplicate_leg_ids_make_book_unreadable(self) -> None:
        """Two legs sharing a leg_id make the book unreadable, since ids key the ledger and the restore."""
        OvernightBook(self.path, broker="ZERODHA").save([_leg(), _leg()])
        loaded = load_overnight_book(self.path, previous_session=date(2026, 12, 4))
        self.assertFalse(loaded.readable)

    def test_int_entry_fill_is_accepted_as_float(self) -> None:
        """A whole-number JSON entry_fill is accepted and read back as a float."""
        OvernightBook(self.path, broker="KOTAK").save([_leg()])
        doc = json.loads(self.path.read_text("utf-8"))
        doc["legs"][0]["entry_fill"] = 60
        self.path.write_text(json.dumps(doc), encoding="utf-8")
        loaded = load_overnight_book(self.path, previous_session=date(2026, 12, 4))
        self.assertEqual(loaded.legs[0].entry_fill, 60.0)

    def test_stale_paper_legs_dropped_live_legs_kept(self) -> None:
        """Old PAPER legs are dropped (and counted in a note) but old LIVE legs are always kept, since a real
        broker position never ages out.
        """
        old = date(2026, 12, 1)
        legs = [
            _leg(leg_id="live-old", mode="LIVE", entry_session=old),
            _leg(leg_id="paper-old", mode="PAPER", entry_session=old),
            _leg(leg_id="paper-old2", mode="PAPER", entry_session=old),
            _leg(leg_id="paper-fresh", mode="PAPER", entry_session=date(2026, 12, 4)),
        ]
        OvernightBook(self.path, broker="ZERODHA").save(legs)
        loaded = load_overnight_book(self.path, previous_session=date(2026, 12, 4))
        self.assertTrue(loaded.readable)
        self.assertEqual([x.leg_id for x in loaded.legs], ["live-old", "paper-fresh"])
        self.assertEqual(loaded.notes, ("book=stale_paper_dropped:2",))

    def test_first_save_archives_previous_file_then_overwrites(self) -> None:
        """The first save in a process copies the previous file aside (so it can be recovered) and only then
        overwrites it; later saves do not archive again.
        """
        self.path.write_text('{"old": true}', encoding="utf-8")
        book = OvernightBook(self.path, broker="ZERODHA")
        book.save([_leg()])
        archives = list(self.path.parent.glob("overnight_book.*.recovery.json"))
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0].read_text("utf-8"), '{"old": true}')
        self.assertEqual(len(load_overnight_book(self.path, previous_session=TODAY).legs), 1)
        # A second save in the same process must not archive again.
        book.save([_leg(), _leg(leg_id="L2")])
        self.assertEqual(len(list(self.path.parent.glob("*.recovery.json"))), 1)

    def test_failed_first_save_keeps_the_active_book_in_place(self) -> None:
        """If the first save's write fails, the active book is still in place with its legs, so a failure never
        turns the book into an empty one.
        """
        # The archive is a COPY: if the write that follows fails (or the
        # process dies in between), the active book must still hold its legs,
        # never vanish and reload as an empty book.
        OvernightBook(self.path, broker="ZERODHA").save([_leg()])
        before = self.path.read_bytes()
        book = OvernightBook(self.path, broker="ZERODHA")
        failing_write = mock.patch.object(
            overnight_book, "write_json_atomic", side_effect=OSError("disk full")
        )
        with failing_write, self.assertRaises(OSError):
            book.save([])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(load_overnight_book(self.path, previous_session=TODAY).legs), 1)
        archives = list(self.path.parent.glob("*.recovery.json"))
        self.assertEqual([a.read_bytes() for a in archives], [before])
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])

    def test_first_save_skips_archiving_an_empty_previous_book(self) -> None:
        """An empty previous book (no legs, no day record) has nothing worth keeping, so it is overwritten
        without leaving a .recovery file.
        """
        # Nothing worth keeping (no legs, no day record): overwrite, no archive.
        OvernightBook(self.path, broker="ZERODHA").save([])
        OvernightBook(self.path, broker="ZERODHA").save([_leg()])
        self.assertEqual(list(self.path.parent.glob("*.recovery.json")), [])
        self.assertEqual(len(load_overnight_book(self.path, previous_session=TODAY).legs), 1)

    def test_first_save_archives_a_previous_book_with_legs_or_a_day_record(self) -> None:
        """A previous book holding legs, or only a day record, is archived before being overwritten."""
        day = DayRecord(
            session=TODAY, sides_done=(), today_realized_pnl=0.0, carried_realized_pnl=0.0
        )
        for name, (legs, record) in {"legs": ([_leg()], None), "day": ([], day)}.items():
            with self.subTest(name):
                for old in self.path.parent.glob("*.recovery.json"):
                    old.unlink()
                OvernightBook(self.path, broker="ZERODHA").save(legs, day=record)
                OvernightBook(self.path, broker="ZERODHA").save([])
                self.assertEqual(len(list(self.path.parent.glob("*.recovery.json"))), 1)

    def test_first_save_with_no_existing_file_makes_no_archive(self) -> None:
        """With no existing file there is nothing to archive on the first save."""
        OvernightBook(self.path, broker="ZERODHA").save([_leg()])
        self.assertEqual(list(self.path.parent.glob("*.recovery.json")), [])

    def test_save_empty_writes_empty_legs_not_deletes(self) -> None:
        """Saving zero legs rewrites the file with an empty list instead of deleting it, so 'nothing carried' is
        a recorded fact.
        """
        book = OvernightBook(self.path, broker="ZERODHA")
        book.save([_leg()])
        book.save([])
        self.assertTrue(self.path.is_file())
        self.assertEqual(json.loads(self.path.read_text("utf-8"))["legs"], [])
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertTrue(loaded.readable)
        self.assertEqual(loaded.legs, ())

    def test_carried_leg_is_frozen(self) -> None:
        """CarriedLeg is immutable, so a saved record cannot be altered by accident after it is written."""
        with self.assertRaises(dataclasses.FrozenInstanceError):
            _leg().stop = 1.0  # type: ignore[misc]

    # ----- the optional day record --------------------------------------------
    def test_day_record_roundtrips(self) -> None:
        """The day record (sides already traded, both P&L buckets) survives a save and load with float P&L."""
        day = DayRecord(
            session=TODAY, sides_done=("CE", "PE"),
            today_realized_pnl=-1250.5, carried_realized_pnl=3000,
        )
        OvernightBook(self.path, broker="ZERODHA").save([_leg()], day=day)
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertTrue(loaded.readable)
        self.assertEqual(loaded.day, day)
        assert loaded.day is not None
        self.assertIsInstance(loaded.day.carried_realized_pnl, float)

    def test_book_without_day_record_still_loads(self) -> None:
        """A book saved without a day record still loads, with day=None and no 'day' key in the file."""
        # A book written before the field existed (or saved without one).
        OvernightBook(self.path, broker="ZERODHA").save([_leg()])
        loaded = load_overnight_book(self.path, previous_session=TODAY)
        self.assertTrue(loaded.readable)
        self.assertIsNone(loaded.day)
        self.assertNotIn("day", json.loads(self.path.read_text("utf-8")))

    def test_malformed_day_record_makes_book_unreadable(self) -> None:
        """If a day record is present but malformed in any way, the whole book is unreadable, exactly like a bad
        leg.
        """
        good = {
            "session": TODAY.isoformat(), "sides_done": ["CE"],
            "today_realized_pnl": 0.0, "carried_realized_pnl": 0.0,
        }
        bad_days: list[Any] = [
            "x",
            {**good, "session": "07/12/2026"},
            {**good, "sides_done": "CE"},
            {**good, "sides_done": ["XE"]},
            {**good, "sides_done": ["CE", "CE"]},
            {**good, "today_realized_pnl": float("nan")},
            {**good, "carried_realized_pnl": True},
            {key: value for key, value in good.items() if key != "sides_done"},
            {key: value for key, value in good.items() if key != "session"},
        ]
        for bad in bad_days:
            OvernightBook(self.path, broker="ZERODHA").save([_leg()])
            doc = json.loads(self.path.read_text("utf-8"))
            doc["day"] = bad
            self.path.write_text(json.dumps(doc), encoding="utf-8")
            loaded = load_overnight_book(self.path, previous_session=TODAY)
            self.assertFalse(loaded.readable, bad)
            self.assertEqual(loaded.legs, ())


if __name__ == "__main__":
    unittest.main()
