"""Rules of the EMA Swing generator, checked on small hand-built candle tables.

Most tests hand ``decide`` a table whose indicator columns are typed in directly.
That keeps each rule visible: one test changes one number and watches the answer
change. The arithmetic behind those columns has its own tests at the end.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# tests/signal_generators/<this file> -> the repository root is two levels up.
GEN_DIR = Path(__file__).resolve().parents[2] / "signal_generators"
if str(GEN_DIR) not in sys.path:  # the module imports misc_strategy_common by bare name
    sys.path.insert(0, str(GEN_DIR))
_SPEC = importlib.util.spec_from_file_location("test_ema_swing_logic", GEN_DIR / "ema_swing_signal_generator.py")
assert _SPEC is not None and _SPEC.loader is not None
logic = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = logic
_SPEC.loader.exec_module(logic)

CONFIG = logic.EMASwingConfig()
# A perfect long candle: 8 > 9 > 20 > 21 > 200, close above the 200, RSI above 60.
LONG_ROW = {
    "close": 110.0, "ema_8": 109.0, "ema_9": 108.0, "ema_20": 106.0, "ema_21": 105.0, "ema_200": 100.0,
    "rsi": 65.0, "band_low": 102.0, "band_high": 108.5,
}
# Its mirror image around 100.
SHORT_ROW = {
    "close": 90.0, "ema_8": 91.0, "ema_9": 92.0, "ema_20": 94.0, "ema_21": 95.0, "ema_200": 100.0,
    "rsi": 35.0, "band_low": 91.5, "band_high": 98.0,
}


def table(*rows: dict) -> pd.DataFrame:
    """Rows as consecutive 15-minute candles; the last one is the newest finished candle."""

    frame = pd.DataFrame(list(rows))
    frame.insert(0, "timestamp", pd.date_range("2026-12-24 10:00", periods=len(rows), freq="15min"))
    return frame


def before_cross(row: dict) -> dict:
    """The same candle with EMA 8 still on the wrong side of EMA 9."""

    return {**row, "ema_8": row["ema_9"], "ema_9": row["ema_8"]}


@pytest.mark.parametrize(("row", "direction", "stop"), [(LONG_ROW, "LONG", 102.0), (SHORT_ROW, "SHORT", 98.0)])
def test_enters_on_the_crossover_candle_with_the_band_as_stop(row, direction, stop):
    decision = logic.decide(table(before_cross(row), row), holding="", fresh=1, config=CONFIG)
    assert (decision.action, decision.direction, decision.stop) == ("ENTER", direction, stop)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"rsi": 60.0}, "RSI must be above 60, not at it"),
        ({"ema_9": 105.5}, "9 is below 20"),
        ({"ema_20": 105.0}, "20 equals 21"),
        ({"ema_21": 99.0, "ema_20": 99.5}, "21 is below 200"),
        ({"close": 99.0}, "the price is below the 200 EMA"),
    ],
)
def test_every_long_condition_is_needed(change, why):
    row = {**LONG_ROW, **change}
    assert logic.decide(table(before_cross(LONG_ROW), row), holding="", fresh=1, config=CONFIG).action == "HOLD", why


@pytest.mark.parametrize(
    "change", [{"rsi": 40.0}, {"ema_9": 94.5}, {"ema_20": 95.0}, {"ema_21": 101.0, "ema_20": 100.5}, {"close": 101.0}]
)
def test_every_short_condition_is_needed(change):
    row = {**SHORT_ROW, **change}
    assert logic.decide(table(before_cross(SHORT_ROW), row), holding="", fresh=1, config=CONFIG).action == "HOLD"


def test_a_standing_pattern_without_a_new_crossover_is_not_an_entry():
    """Otherwise a stopped-out trade would be reopened on the very next candle."""

    assert logic.decide(table(LONG_ROW, LONG_ROW), holding="", fresh=1, config=CONFIG).action == "HOLD"


def test_overnight_a_crossover_on_either_of_the_two_missed_candles_counts():
    """The runner is off when the 15:00 and 15:15 candles close, so both are judged next morning."""

    frame = table(before_cross(LONG_ROW), LONG_ROW, LONG_ROW)
    assert logic.decide(frame, holding="", fresh=2, config=CONFIG).action == "ENTER"
    assert logic.decide(frame, holding="", fresh=1, config=CONFIG).action == "HOLD"
    # ... but the pattern must still stand on the newest one.
    faded = table(before_cross(LONG_ROW), LONG_ROW, {**LONG_ROW, "rsi": 55.0})
    assert logic.decide(faded, holding="", fresh=2, config=CONFIG).action == "HOLD"


@pytest.mark.parametrize(("row", "holding"), [(LONG_ROW, "LONG"), (SHORT_ROW, "SHORT")])
def test_holds_while_the_pattern_stands_and_leaves_at_the_first_break(row, holding):
    assert logic.decide(table(row, row), holding=holding, fresh=1, config=CONFIG).action == "HOLD"
    broken = logic.decide(table(row, before_cross(row)), holding=holding, fresh=1, config=CONFIG)
    assert (broken.action, broken.reason) == ("EXIT", "EMA_PATTERN_BROKEN")
    # RSI and the close play no part in the trailing exit, only the five averages do.
    weak = {**row, "rsi": 50.0, "close": 100.0}
    assert logic.decide(table(row, weak), holding=holding, fresh=1, config=CONFIG).action == "HOLD"


def test_a_break_on_the_first_of_two_missed_candles_still_ends_the_trade():
    frame = table(LONG_ROW, before_cross(LONG_ROW), LONG_ROW)
    assert logic.decide(frame, holding="LONG", fresh=2, config=CONFIG).action == "EXIT"
    assert logic.decide(frame, holding="LONG", fresh=1, config=CONFIG).action == "HOLD"


def test_each_side_can_be_switched_off():
    long_off = logic.EMASwingConfig(long_enabled=False)
    short_off = logic.EMASwingConfig(short_enabled=False)
    longs, shorts = (table(before_cross(row), row) for row in (LONG_ROW, SHORT_ROW))
    assert logic.decide(longs, holding="", fresh=1, config=long_off).action == "HOLD"
    assert logic.decide(shorts, holding="", fresh=1, config=long_off).action == "ENTER"
    assert logic.decide(shorts, holding="", fresh=1, config=short_off).action == "HOLD"
    # An open trade is still managed after its side was switched off.
    broken = table(LONG_ROW, before_cross(LONG_ROW))
    assert logic.decide(broken, holding="LONG", fresh=1, config=long_off).action == "EXIT"


def test_missing_indicators_never_trade_and_never_close():
    """At the start of the history the averages do not exist yet; that is not a broken pattern."""

    unknown = {**LONG_ROW, "ema_200": np.nan}
    for holding in ("", "LONG", "SHORT"):
        decision = logic.decide(table(unknown, unknown), holding=holding, fresh=1, config=CONFIG)
        assert (decision.action, decision.ready) == ("HOLD", False)
    assert not logic.decide(table(LONG_ROW).iloc[0:0], holding="", fresh=1, config=CONFIG).ready
    assert not logic.decide(table(LONG_ROW), holding="", fresh=1, config=CONFIG).ready  # no candle before it


@pytest.mark.parametrize(
    ("direction", "entry", "stop", "target"), [("LONG", 110.0, 102.0, 158.0), ("SHORT", 90.0, 98.0, 42.0)]
)
def test_target_is_six_times_the_risk(direction, entry, stop, target):
    plan = logic.plan_trade(direction, entry, stop, CONFIG)
    assert (plan.stop, plan.target) == (stop, target)


def test_no_trade_when_the_price_is_already_past_the_stop():
    """An overnight gap can do that: the trade would be stopped the moment it opens."""

    assert logic.plan_trade("LONG", 102.0, 102.0, CONFIG) is None
    assert logic.plan_trade("SHORT", 99.0, 98.0, CONFIG) is None


@pytest.mark.parametrize(
    ("direction", "price", "answer"),
    [("LONG", 102.0, "STOP"), ("LONG", 158.0, "TARGET"), ("LONG", 120.0, ""),
     ("SHORT", 98.0, "STOP"), ("SHORT", 42.0, "TARGET"), ("SHORT", 80.0, "")],
)
def test_level_hit(direction, price, answer):
    plan = logic.plan_trade(direction, 110.0 if direction == "LONG" else 90.0, 102.0 if direction == "LONG" else 98.0,
                            CONFIG)
    assert logic.level_hit(direction, price, plan.stop, plan.target) == answer


# ---------------------------------------------------------------- candles and indicators
def minutes(day: str, closes: list[float], start: str = "09:15") -> pd.DataFrame:
    """1-minute candles, each one flat at its price."""

    stamps = pd.date_range(f"{day} {start}", periods=len(closes), freq="1min")
    return pd.DataFrame({"timestamp": stamps, "open": closes, "high": closes, "low": closes, "close": closes})


def test_fifteen_minute_candles():
    one = minutes("2026-12-24", [100.0 + i for i in range(30)])
    bars = logic.build_fifteen_minute_bars(one)
    assert list(bars["timestamp"]) == [pd.Timestamp("2026-12-24 09:15"), pd.Timestamp("2026-12-24 09:30")]
    assert bars.loc[0, ["open", "high", "low", "close"]].tolist() == [100.0, 114.0, 100.0, 114.0]
    assert bars["has_last_minute"].all()
    # A missing middle minute changes nothing; a missing last one is reported.
    gaps = one.drop(index=[5, 29]).reset_index(drop=True)
    assert logic.build_fifteen_minute_bars(gaps)["has_last_minute"].tolist() == [True, False]


def test_pre_open_and_after_hours_minutes_are_ignored():
    frame = pd.concat([minutes("2026-12-24", [1.0], "09:08"), minutes("2026-12-24", [100.0] * 15),
                       minutes("2026-12-24", [1.0], "15:30")], ignore_index=True)
    bars = logic.build_fifteen_minute_bars(frame)
    assert bars["close"].tolist() == [100.0]


def wave(count: int) -> pd.DataFrame:
    """Enough ordinary-looking candles for the 200 EMA to exist."""

    step = np.arange(count)
    close = 1000 + 30 * np.sin(step / 17) + 12 * np.sin(step / 5) + step * 0.05
    return pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=count, freq="15min"),
                         "open": close, "high": close + 2, "low": close - 2, "close": close})


def test_bands_use_the_ema_as_middle_line_and_one_deviation():
    frame = logic.add_indicators(wave(300), CONFIG)
    last21 = frame["close"].iloc[-21:]
    spread = float(np.std(last21))  # population deviation around the plain average, as charting tools draw it
    assert frame["band_low"].iloc[-1] == pytest.approx(frame["ema_21"].iloc[-1] - spread)
    assert frame["band_high"].iloc[-1] == pytest.approx(frame["ema_21"].iloc[-1] + spread)


def test_no_indicator_changes_when_later_candles_are_added():
    """The property that keeps the backtest honest: nothing looks into the future."""

    bars = wave(400)
    whole = logic.add_indicators(bars, CONFIG)
    for cut in (230, 301, 399):
        pd.testing.assert_frame_equal(logic.add_indicators(bars.iloc[:cut], CONFIG), whole.iloc[:cut])


def test_ninety_days_of_history_give_the_same_200_ema_as_years_of_it():
    """The worker loads about 1,500 candles; the backtest uses five years."""

    bars = wave(6000)
    recent = logic.add_indicators(bars.iloc[-1500:].reset_index(drop=True), CONFIG)
    full = logic.add_indicators(bars, CONFIG)
    for name in ("ema_200", "ema_21", "rsi", "band_low"):
        assert recent[name].iloc[-1] == pytest.approx(full[name].iloc[-1], rel=1e-6)
