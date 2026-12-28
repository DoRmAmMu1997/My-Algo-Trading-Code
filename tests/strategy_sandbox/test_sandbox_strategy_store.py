"""Tests for saved strategies."""

from __future__ import annotations

import pytest

from strategy_sandbox.strategy_store import SpecError, StrategyStore
from tests.strategy_sandbox.sandbox_support import cross_strategy


@pytest.fixture()
def store(tmp_path):
    """An empty folder that does not exist yet, as on the first start."""

    return StrategyStore(tmp_path / "strategies")


def test_a_saved_strategy_comes_back_as_it_was(store):
    """Saved as it was sent, not as the program read it."""

    assert store.names() == []
    key = store.save(cross_strategy(name="My EMA (10/25)!"))
    assert key == "my_ema_10_25"
    assert store.load(key) == cross_strategy(name="My EMA (10/25)!")
    assert store.names() == [{"id": key, "name": "My EMA (10/25)!"}]


def test_the_same_name_replaces_and_a_similar_one_does_not(store):
    """EMA+ and EMA- would get the same file name, and must not overwrite each other."""

    first = store.save(cross_strategy(name="EMA+"))
    assert store.save(cross_strategy(name=" ema+ ", timeframe=5)) == first
    assert store.load(first)["timeframe"] == 5
    second = store.save(cross_strategy(name="EMA-"))
    assert (first, second) == ("ema", "ema_2")
    assert len(store.names()) == 2


def test_a_name_without_letters_still_gets_a_file(store):
    """A name in Hindi is a perfectly good name."""

    assert store.save(cross_strategy(name="परीक्षा")) == "strategy"


def test_an_invalid_strategy_is_never_written(store):
    """It could not be opened again."""

    with pytest.raises(SpecError):
        store.save(cross_strategy(timeframe=7))
    assert store.names() == []


def test_a_damaged_file_is_not_listed_and_not_overwritten(store, tmp_path):
    """Somebody may still want to repair it by hand."""

    folder = tmp_path / "strategies"
    folder.mkdir()
    (folder / "ema_cross.json").write_text("{half a", encoding="utf-8")
    assert store.names() == []
    assert store.save(cross_strategy(name="EMA cross")) == "ema_cross_2"
    assert (folder / "ema_cross.json").read_text(encoding="utf-8") == "{half a"


@pytest.mark.parametrize("key", ["../secrets", "..\\x", "", "a/b", "nope", "C:"])
def test_only_a_known_id_can_be_opened_or_deleted(store, tmp_path, key):
    """An id is looked up, never used as a path, so "../" leads nowhere."""

    outside = tmp_path / "secrets.json"
    outside.write_text('{"name": "x"}', encoding="utf-8")
    store.save(cross_strategy())
    assert store.load(key) is None
    assert store.delete(key) is False
    assert outside.exists()


def test_deleting(store):
    """A deleted strategy is gone from the list."""

    key = store.save(cross_strategy())
    assert store.delete(key) is True
    assert store.names() == []
