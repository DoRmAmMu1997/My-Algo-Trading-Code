"""The swing book must never lose a position, and never half-believe a damaged file."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime

import pytest
import swing_book
from swing_book import SwingPosition, load_swing_book, save_swing_book

LONG = SwingPosition(
    instrument="NIFTY", direction="LONG", contract_symbol="NIFTY-Jan2027-FUT", contract_security_id=54749,
    contract_segment="NSE_FNO", contract_expiry=date(2027, 1, 25), lot_size=65, quantity=65,
    entry_fill=26110.0, entry_underlying=26000.0, stop=25920.0, target=26480.0,
    entry_time=datetime(2027, 1, 4, 10, 15, 6),
)
SHORT = replace(LONG, instrument="ITC", direction="SHORT", entry_underlying=400.0, stop=404.0, target=376.0)
DECIDED = {"NIFTY": datetime(2027, 1, 4, 10, 0), "ITC": datetime(2027, 1, 4, 14, 45)}


@pytest.fixture
def path(tmp_path):
    """Where the book of this test lives."""

    return tmp_path / "ema_swing_book.json"


def test_everything_survives_a_restart(path):
    save_swing_book(path, [LONG, SHORT], DECIDED)
    load = load_swing_book(path)
    assert load.readable
    assert load.positions == (LONG, SHORT)
    assert dict(load.decided) == DECIDED


def test_a_position_is_never_too_old(path):
    """BTST's book drops paper legs after a day; a swing trade may run for weeks."""

    old = replace(LONG, entry_time=datetime(2026, 11, 2, 10, 15))
    save_swing_book(path, [old], {})
    assert load_swing_book(path).positions == (old,)


def test_no_file_means_nothing_is_open(path):
    load = load_swing_book(path)
    assert (load.positions, dict(load.decided), load.readable) == ((), {}, True)


def test_saving_keeps_the_previous_version_and_an_empty_book_is_written_too(path):
    save_swing_book(path, [LONG], DECIDED)
    save_swing_book(path, [], DECIDED)
    assert load_swing_book(path).positions == ()
    assert load_swing_book(path.with_name("ema_swing_book.previous.json")).positions == (LONG,)


def damage(path, change):
    """Save a good book, then apply ``change`` to its JSON by hand."""

    save_swing_book(path, [LONG, SHORT], DECIDED)
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(schema_version=2),
        lambda d: d.update(mode="LIVE"),
        lambda d: d.pop("decided"),
        lambda d: d.update(positions={}),
        lambda d: d["positions"].append("text"),
        lambda d: d["positions"][1].pop("stop"),
        lambda d: d["positions"][1].update(quantity=0),
        lambda d: d["positions"][1].update(quantity=True),
        lambda d: d["positions"][1].update(quantity=65.5),
        lambda d: d["positions"][1].update(entry_fill=float("nan")),
        lambda d: d["positions"][1].update(contract_symbol=""),
        lambda d: d["positions"][1].update(contract_expiry="soon"),
        lambda d: d["positions"][1].update(direction="UP"),
        lambda d: d["positions"][1].update(stop=390.0),  # a short's stop must lie above its entry
        lambda d: d["positions"][1].update(instrument="NIFTY"),  # two NIFTY positions
        lambda d: d["decided"].update(NIFTY="yesterday"),
    ],
)
def test_one_bad_value_makes_the_whole_book_unreadable_and_leaves_it_alone(path, change):
    damage(path, change)
    before = path.read_bytes()
    load = load_swing_book(path)
    assert (load.readable, load.positions) == (False, ())
    assert path.read_bytes() == before


def test_a_truncated_file_is_unreadable(path):
    save_swing_book(path, [LONG], DECIDED)
    path.write_text(path.read_text(encoding="utf-8")[:80], encoding="utf-8")
    assert not load_swing_book(path).readable


def test_a_failed_save_leaves_the_last_good_book(path, monkeypatch):
    """A crash or a full disk while writing must not cost the positions already saved."""

    save_swing_book(path, [LONG], DECIDED)

    def disk_full(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(swing_book, "write_json_atomic", disk_full)
    with pytest.raises(OSError, match="disk full"):
        save_swing_book(path, [], DECIDED)
    assert load_swing_book(path).positions == (LONG,)
