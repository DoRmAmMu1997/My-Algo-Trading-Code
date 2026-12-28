"""Keeps the chart's reference indicator values equal to the strategies' own TA-Lib.

The dashboard's indicator menu is computed in the browser, so its maths is a SECOND
copy of algebra this repository already has in `signal_generators/misc_strategy_common.py`
(ADR-0020 explains why). A second copy is only safe while something compares the two.

That comparison is split in half, because the two copies speak different languages:

* THIS test proves that `frontend/tests/fixtures/talib_indicators.json` still holds
  exactly what the strategies' helpers compute today.
* `frontend/tests/live/chart/chart_indicators.test.js` proves that the browser's
  functions reproduce that file, value by value, warm-up included.

Each half runs in its own language's test suite and neither one can skip. Before
ADR-0027 a single Python test ran the page's file under Node, and it was silently
skipped on every machine without Node.

After a DELIBERATE change to the helpers or to the cases below, rewrite the file:

    python tests/dependencies/test_dashboard_indicator_fixture.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "frontend" / "tests" / "fixtures" / "talib_indicators.json"
sys.path.insert(0, str(ROOT / "signal_generators"))

import misc_strategy_common as misc  # noqa: E402 - needs the folder on sys.path first

#: Decimals kept in the file. Finer than the browser test's own tolerance (1e-6).
DECIMALS = 8

#: (indicator id in the menu, its parameters). One period could agree by luck, so
#: short and long ones are both here: period 2 has almost no warm-up to get wrong,
#: and period 200 leaves half of the bars empty.
CASES: list[tuple[str, dict[str, float]]] = [
    ("ema", {"period": 21}), ("ema", {"period": 5}), ("ema", {"period": 200}),
    ("sma", {"period": 50}), ("sma", {"period": 3}),
    ("bbands", {"period": 20, "stddev": 2}),
    ("supertrend", {"period": 10, "multiplier": 3}),
    ("rsi", {"period": 14}), ("rsi", {"period": 2}),
    ("macd", {"fast": 12, "slow": 26, "signal": 9}),
    ("atr", {"period": 14}), ("atr", {"period": 50}),
    ("adx", {"period": 14}), ("adx", {"period": 7}),
]


def _bars(count: int = 400) -> list[dict[str, float]]:
    """Deterministic candles with a real shape: trend, swings and chop.

    Not random, and not a straight line. A ramp pins RSI at 100 and gives ADX nothing
    to measure, so a broken copy would agree with a correct one. The sine terms put
    turning points at different scales, so every branch is exercised.
    """

    rows = []
    for index in range(count):
        close = (
            24500.0 + 120.0 * math.sin(index / 41.0) + 30.0 * math.sin(index / 7.0) + 6.0 * math.sin(index / 2.0)
        )
        spread = 4.0 + 2.0 * abs(math.sin(index / 13.0))
        rows.append({
            "time": 1_700_000_000 + index * 60,
            "open": round(close - spread / 2, 4),
            "high": round(close + spread, 4),
            "low": round(close - spread, 4),
            "close": round(close, 4),
        })
    return rows


def _lines(frame: pd.DataFrame, indicator: str, params: dict[str, float]) -> list[pd.Series]:
    """The strategies' own values, one Series per line the chart draws."""

    close = frame["close"]
    period = int(params.get("period", 0))
    if indicator == "ema":
        return [misc.ema(close, period)]
    if indicator == "sma":
        return [misc.sma(close, period)]
    if indicator == "bbands":
        return list(misc.bollinger_bands(close, period, float(params["stddev"])))
    if indicator == "supertrend":
        return [misc.supertrend(frame, period, float(params["multiplier"]))[0]]
    if indicator == "rsi":
        return [misc.rsi(close, period)]
    if indicator == "macd":
        return list(misc.macd(close, int(params["fast"]), int(params["slow"]), int(params["signal"]))[:2])
    if indicator == "atr":
        return [misc.atr(frame, period)]
    if indicator == "adx":
        return [misc.adx(frame, period)]
    raise AssertionError(f"no reference values are defined for {indicator}")


def reference_document() -> dict[str, Any]:
    """Everything the fixture file should contain, computed now."""

    bars = _bars()
    frame = pd.DataFrame(bars)
    cases = [
        {
            "id": indicator,
            "params": params,
            # A warm-up value is NaN in pandas and null in the browser.
            "lines": [
                [None if pd.isna(value) else round(float(value), DECIMALS) for value in line]
                for line in _lines(frame, indicator, params)
            ],
        }
        for indicator, params in CASES
    ]
    return {"bars": bars, "cases": cases}


def write_fixture() -> None:
    """Rewrite the committed file from today's helpers."""

    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(reference_document(), separators=(",", ":"), allow_nan=False)
    FIXTURE.write_text(text + "\n", encoding="utf-8", newline="\n")


def test_the_committed_reference_values_are_what_the_strategies_compute():
    """A changed helper must also change the file, which then fails the browser's test."""

    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    expected = reference_document()

    assert committed["bars"] == expected["bars"]
    assert [(case["id"], case["params"]) for case in committed["cases"]] == CASES
    for stored, fresh in zip(committed["cases"], expected["cases"], strict=True):
        name = f"{fresh['id']} {fresh['params']}"
        assert len(stored["lines"]) == len(fresh["lines"]), name
        for stored_line, fresh_line in zip(stored["lines"], fresh["lines"], strict=True):
            assert any(value is not None for value in fresh_line), f"{name}: checks nothing"
            for index, (mine, theirs) in enumerate(zip(stored_line, fresh_line, strict=True)):
                if theirs is None:
                    assert mine is None, f"{name}[{index}]"
                else:
                    assert mine is not None and abs(mine - theirs) <= 1e-7, f"{name}[{index}]"


if __name__ == "__main__":
    write_fixture()
