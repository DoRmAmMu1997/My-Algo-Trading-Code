"""Tests for the entry rules of the live Renko variant (``renko_strategy_logic_9_21.py``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[2] / "signal_generators" / "renko_strategy_logic_9_21.py"
_SPEC = importlib.util.spec_from_file_location("renko_9_21_under_test", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
renko = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(renko)


def _bricks(color: str, close: float, ema9: float, ema21: float) -> pd.DataFrame:
    """Three bricks whose newest one carries the values under test."""
    older = {"low": close - 60.0, "high": close + 60.0, "close": close, "color": color, "ema9": ema9, "ema21": ema21}
    return pd.DataFrame([older, older, older])


def test_a_new_brick_needs_a_move_of_30_points() -> None:
    candles = pd.DataFrame({
        "timestamp": pd.date_range("2026-12-24 09:15", periods=4, freq="1min"),
        "close": [25_000.0, 25_029.9, 25_030.0, 25_059.9],
    })

    bricks = renko.build_renko_with_indicators(candles)

    assert bricks["close"].tolist() == [25_030.0]
    assert bricks["box_size"].tolist() == [30.0]


@pytest.mark.parametrize(
    ("color", "close", "ema9", "ema21", "action"),
    [
        ("green", 110.0, 105.0, 100.0, "ENTER_LONG"),
        ("green", 110.0, 100.0, 105.0, "HOLD"),  # Above both averages, but they still point down.
        ("red", 90.0, 95.0, 100.0, "ENTER_SHORT"),
        ("red", 90.0, 100.0, 95.0, "HOLD"),  # Below both averages, but they still point up.
    ],
)
def test_an_entry_follows_the_direction_of_the_two_averages(color, close, ema9, ema21, action) -> None:
    assert renko.RenkoSignalEngine().evaluate_candle(_bricks(color, close, ema9, ema21)).action == action


@pytest.mark.parametrize(("allowed", "action"), [(False, "HOLD"), (True, "ENTER_LONG")])
def test_pullback_entries_are_off_unless_asked_for(allowed, action) -> None:
    """After a dip, a green brick back above only the slower average is a re-entry, not a fresh entry."""
    engine = renko.RenkoSignalEngine(allow_pullback_reentries=allowed)
    engine.evaluate_candle(_bricks("red", 95.0, 105.0, 100.0))  # The dip below both averages.

    assert engine.evaluate_candle(_bricks("green", 102.0, 105.0, 100.0)).action == action
