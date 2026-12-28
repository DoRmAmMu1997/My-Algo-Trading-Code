"""Every indicator a sandbox strategy can use, described once.

The page builds its menus from this list and the backtest computes from it, so the two
can never offer different things. The maths comes from the live strategies' own helpers
wherever they have one: a sandbox EMA is the same EMA the bot trades on.

Two rules hold for every entry, and a test checks the first one for all of them:

- **No peeking.** A value may depend on its own candle and earlier ones, never on a later
  one. A bar is only used once it is complete.
- **Empty means unknown.** During an indicator's warm-up its value is NaN, and a rule that
  needs it is simply not met.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import talib

from strategy_sandbox.candle_store import MARKET_OPEN, Bars

# isort: split
# Bare names: `strategy_sandbox/__init__.py` puts the strategies' folders on the import path.
import misc_strategy_common as shared
from cpr_strategy_logic import _add_daily_cpr
from regime_common import attach_session_vwap

Params = Mapping[str, float]
Lines = Mapping[str, "np.ndarray | pd.Series"]

#: How many computed indicators one set of bars remembers. The overfitting check asks for
#: many settings in a row, and five years of 1-minute values are about 4 MB each.
_CACHE_SIZE = 150


@dataclass(frozen=True)
class Param:
    """One number the user can change. A step of 1 means whole numbers only."""

    name: str
    label: str
    default: float
    minimum: float
    maximum: float
    step: float = 1


@dataclass(frozen=True)
class Indicator:
    """One indicator: what the page shows, and how to compute it."""

    id: str
    label: str
    group: str
    params: tuple[Param, ...]
    #: (key, label) of each line it draws. A rule compares one line.
    lines: tuple[tuple[str, str], ...]
    #: True when it has its own scale (RSI) rather than sharing the price's (EMA).
    own_pane: bool
    compute: Callable[[Bars, Params], Lines]
    note: str = ""


CATALOG: dict[str, Indicator] = {}


def _add(
    indicator_id: str,
    label: str,
    group: str,
    params: list[Param],
    lines: str | list[tuple[str, str]],
    compute: Callable[[Bars, Params], Lines],
    *,
    own_pane: bool = False,
    note: str = "",
) -> None:
    """Register one indicator. ``lines`` may be a plain label when there is only one."""

    named = ((indicator_id, lines),) if isinstance(lines, str) else tuple(lines)
    CATALOG[indicator_id] = Indicator(indicator_id, label, group, tuple(params), named, own_pane, compute, note)


def defaults(indicator_id: str) -> dict[str, float]:
    """The starting value of each of an indicator's settings."""

    return {param.name: param.default for param in CATALOG[indicator_id].params}


def compute(bars: Bars, indicator_id: str, params: Params) -> dict[str, np.ndarray]:
    """Every line of one indicator, one value per bar. Repeated requests are free."""

    key = (indicator_id, tuple(sorted(params.items())))
    # Read once and kept in `found`: the page draws trades on another thread, which may empty
    # the cache between two looks.
    found = bars.cache.get(key)
    if found is None:
        lines = CATALOG[indicator_id].compute(bars, params)
        found = {name: np.asarray(values, dtype=float) for name, values in lines.items()}
        if len(bars.cache) >= _CACHE_SIZE:
            bars.cache.clear()
        bars.cache[key] = found
    return found


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _period(default: int, label: str = "Period", name: str = "period", minimum: int = 2) -> Param:
    """The setting almost every indicator has: how many candles it looks at. 400 is the most, so
    that a warm-up never eats more than a few days of 5-minute candles.
    """

    return Param(name, label, default, minimum, 400)


def _close(bars: Bars) -> pd.Series:
    """The closing prices, as the shared helpers want them."""

    return bars.frame["close"]


def _hlc(bars: Bars) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High, low and close as plain arrays, in the order TA-Lib takes them."""

    frame = bars.frame
    return frame["high"].to_numpy(), frame["low"].to_numpy(), frame["close"].to_numpy()


def _per_day(bars: Bars, days: pd.DataFrame, columns: Mapping[str, str]) -> dict[str, np.ndarray]:
    """Spread one-value-per-day columns over that day's bars."""

    row = np.searchsorted(days["session"].to_numpy(), bars.session)
    return {line: days[column].to_numpy(float)[row] for line, column in columns.items()}


# ---------------------------------------------------------------------------
# Trend
# ---------------------------------------------------------------------------
_add("ema", "EMA", "Trend", [_period(20)], "EMA", lambda bars, p: {"ema": shared.ema(_close(bars), int(p["period"]))})
_add("sma", "SMA", "Trend", [_period(50)], "SMA", lambda bars, p: {"sma": shared.sma(_close(bars), int(p["period"]))})
_add(
    "wma",
    "WMA",
    "Trend",
    [_period(20)],
    "WMA",
    lambda bars, p: {"wma": talib.WMA(_close(bars).to_numpy(), int(p["period"]))},
    note="Weighted average: the newest candle counts most.",
)
_add(
    "supertrend",
    "Supertrend",
    "Trend",
    [_period(10, "ATR period"), Param("multiplier", "Multiplier", 3, 0.5, 20, 0.1)],
    "Supertrend",
    lambda bars, p: {"supertrend": shared.supertrend(bars.frame, int(p["period"]), float(p["multiplier"]))[0]},
    note="Below the price in an uptrend, above it in a downtrend.",
)
_add(
    "psar",
    "Parabolic SAR",
    "Trend",
    [Param("step", "Step", 0.02, 0.01, 0.2, 0.01), Param("maximum", "Maximum", 0.2, 0.05, 1, 0.05)],
    "SAR",
    lambda bars, p: {"psar": shared.parabolic_sar(bars.frame, p["step"], p["step"], p["maximum"])[0]},
)


def _macd(bars: Bars, p: Params) -> Lines:
    """The distance between a fast and a slow EMA, its own average (the signal line), and the gap
    between those two (the histogram).
    """

    line, signal, histogram = shared.macd(_close(bars), int(p["fast"]), int(p["slow"]), int(p["signal"]))
    return {"macd": line, "signal": signal, "histogram": histogram}


_add(
    "macd",
    "MACD",
    "Trend",
    [_period(12, "Fast", "fast"), _period(26, "Slow", "slow"), _period(9, "Signal", "signal")],
    [("macd", "MACD line"), ("signal", "Signal line"), ("histogram", "Histogram")],
    _macd,
    own_pane=True,
)


def _adx(bars: Bars, p: Params) -> Lines:
    """How strong the trend is (ADX), and the pressure upward (+DI) and downward (-DI) it is made
    from.
    """

    high, low, close = _hlc(bars)
    period = int(p["period"])
    return {
        "adx": shared.adx(bars.frame, period),
        "plus_di": talib.PLUS_DI(high, low, close, period),
        "minus_di": talib.MINUS_DI(high, low, close, period),
    }


_add(
    "adx",
    "ADX",
    "Trend",
    [_period(14)],
    [("adx", "ADX"), ("plus_di", "+DI"), ("minus_di", "-DI")],
    _adx,
    own_pane=True,
    note="ADX measures how strong a trend is, not its direction.",
)

# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------
_add(
    "rsi",
    "RSI",
    "Momentum",
    [_period(14)],
    "RSI",
    lambda bars, p: {"rsi": shared.rsi(_close(bars), int(p["period"]))},
    own_pane=True,
)


def _stochastic(bars: Bars, p: Params) -> Lines:
    """Where the close sits inside the recent high-low range, 0 to 100, and an average of that."""

    k, d = shared.stochastic(bars.frame, int(p["period"]), int(p["d"]), int(p["smooth"]))
    return {"k": k, "d": d}


def _stochastic_rsi(bars: Bars, p: Params) -> Lines:
    """Where RSI sits inside its own recent range, 0 to 100, smoothed as charts do."""

    rsi = shared.rsi(_close(bars), int(p["period"]))
    window = rsi.rolling(int(p["period"]))
    spread = window.max() - window.min()
    raw = 100 * (rsi - window.min()) / spread.where(spread > 0)
    k = raw.rolling(int(p["smooth"])).mean()
    return {"k": k, "d": k.rolling(int(p["d"])).mean()}


_K_AND_D = [("k", "%K"), ("d", "%D")]
_add(
    "stochastic",
    "Stochastic",
    "Momentum",
    [_period(14), _period(3, "Smoothing", "smooth", 1), _period(3, "%D", "d", 1)],
    _K_AND_D,
    _stochastic,
    own_pane=True,
)
_add(
    "stochastic_rsi",
    "Stochastic RSI",
    "Momentum",
    [_period(14), _period(3, "Smoothing", "smooth", 1), _period(3, "%D", "d", 1)],
    _K_AND_D,
    _stochastic_rsi,
    own_pane=True,
)
_add(
    "cci",
    "CCI",
    "Momentum",
    [_period(20)],
    "CCI",
    lambda bars, p: {"cci": talib.CCI(*_hlc(bars), int(p["period"]))},
    own_pane=True,
)
_add(
    "williams_r",
    "Williams %R",
    "Momentum",
    [_period(14)],
    "%R",
    lambda bars, p: {"williams_r": talib.WILLR(*_hlc(bars), int(p["period"]))},
    own_pane=True,
    note="From -100 (at the bottom of the range) to 0 (at the top).",
)
_add(
    "roc",
    "Rate of change",
    "Momentum",
    [_period(10, minimum=1)],
    "Change %",
    lambda bars, p: {"roc": talib.ROC(_close(bars).to_numpy(), int(p["period"]))},
    own_pane=True,
    note="Percent change over this many candles.",
)
_add(
    "zscore",
    "Z-score",
    "Momentum",
    [_period(20)],
    "Z-score",
    lambda bars, p: {"zscore": shared.rolling_zscore(_close(bars), int(p["period"]))},
    own_pane=True,
    note="How many standard deviations the close is from its own average.",
)

# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------
_add(
    "atr",
    "ATR",
    "Volatility",
    [_period(14)],
    "ATR",
    lambda bars, p: {"atr": shared.atr(bars.frame, int(p["period"]))},
    own_pane=True,
    note="The usual size of a candle, in points.",
)
_BANDS = [("upper", "Upper"), ("middle", "Middle"), ("lower", "Lower")]


def _bands(values: tuple[pd.Series, pd.Series, pd.Series]) -> Lines:
    """Name the three lines of a channel. The shared helpers return them as (upper, middle, lower)."""

    return dict(zip(("upper", "middle", "lower"), values, strict=True))


def _donchian(bars: Bars, p: Params) -> Lines:
    """The highest high and lowest low of the candles BEFORE this one.

    Leaving the current candle out is what makes a breakout possible at all: its close can
    never be above a high that already includes it.
    """

    period = int(p["period"])
    upper = bars.frame["high"].shift(1).rolling(period).max()
    lower = bars.frame["low"].shift(1).rolling(period).min()
    return {"upper": upper, "middle": (upper + lower) / 2, "lower": lower}


_add(
    "bollinger",
    "Bollinger Bands",
    "Volatility",
    [_period(20), Param("stddev", "Std dev", 2, 0.5, 10, 0.1)],
    _BANDS,
    lambda bars, p: _bands(shared.bollinger_bands(_close(bars), int(p["period"]), float(p["stddev"]))),
)
_add(
    "keltner",
    "Keltner Channel",
    "Volatility",
    [_period(20), _period(20, "ATR period", "atr_period"), Param("multiplier", "Multiplier", 1.5, 0.5, 20, 0.1)],
    _BANDS,
    lambda bars, p: _bands(
        shared.keltner_channels(bars.frame, int(p["period"]), int(p["atr_period"]), float(p["multiplier"]))
    ),
)
_add(
    "donchian",
    "Donchian Channel",
    "Volatility",
    [_period(20)],
    _BANDS,
    _donchian,
    note="High and low of the candles before the current one, so a close can break them.",
)


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------
def _day_range(bars: Bars, _p: Params) -> Lines:
    """The session's high and low before the current candle.

    Nothing comes before the first candle, so it gets its own high and low. Its close cannot
    be beyond those, so it can never look like a breakout, and the second candle has something
    to cross.
    """

    by_day = bars.frame.groupby(bars.session)
    return {
        "high": by_day["high"].cummax().groupby(bars.session).shift(1).fillna(bars.frame["high"]),
        "low": by_day["low"].cummin().groupby(bars.session).shift(1).fillna(bars.frame["low"]),
        "open": by_day["open"].transform("first"),
    }


def _previous_day(bars: Bars, _p: Params) -> Lines:
    """Yesterday's high, low and close on every bar of today. The first day has no yesterday, so
    there they are unknown.
    """

    days = bars.days.assign(**{name: bars.days[name].shift(1) for name in ("high", "low", "close")})
    return _per_day(bars, days, {"high": "high", "low": "low", "close": "close"})


_CPR_LINES = [
    ("pivot", "Pivot"),
    ("bc", "BC"),
    ("tc", "TC"),
    *[(f"r{n}", f"R{n}") for n in range(1, 5)],
    *[(f"s{n}", f"S{n}") for n in range(1, 5)],
]


def _cpr(bars: Bars, _p: Params) -> Lines:
    """The CPR strategies' own formula, on one row per day."""

    days = _add_daily_cpr(bars.days)
    return _per_day(bars, days, {name: name for name, _label in _CPR_LINES})


def _opening_range(bars: Bars, p: Params) -> Lines:
    """High and low of the session's first minutes, the same on every candle size.

    Measured on the 1-minute candles. The live helper (`attach_opening_range`) counts whole
    candles, so on 60-minute ones its 15-minute range would hold the first hour. Where the
    candles fit into the range, both give the same values; a test compares them.
    """

    minutes = int(p["minutes"])
    ends, tape = MARKET_OPEN + minutes, bars.tape
    opening = tape.minute < ends
    by_day = pd.DataFrame({"high": tape.high[opening], "low": tape.low[opening]}).groupby(tape.session[opening])
    # A missing minute may have held the high, so that day has no range.
    ranges = by_day.agg({"high": "max", "low": "min"})[by_day.size() == minutes].reindex(bars.session)
    # Known from the candle that completes the range. That one is inside it and cannot break
    # it, but "crosses above" compares two candles: without a value here, a breakout on the
    # very next candle was never seen.
    finished = bars.decision_minute >= ends
    return {name: ranges[name].where(finished) for name in ("high", "low")}


_add(
    "vwap",
    "VWAP (session)",
    "Levels",
    [],
    "VWAP",
    lambda bars, _p: {"vwap": attach_session_vwap(bars.frame)["vwap"]},
    note="Equal weight per candle, like the live bot's: the index has no volume.",
)
_add(
    "cpr",
    "CPR",
    "Levels",
    [],
    _CPR_LINES,
    _cpr,
    note="From the whole previous session, as the CPR strategies compute it.",
)
_add(
    "previous_day", "Previous day", "Levels", [], [("high", "High"), ("low", "Low"), ("close", "Close")], _previous_day
)
_add(
    "opening_range",
    "Opening range",
    "Levels",
    [Param("minutes", "First minutes", 15, 5, 120, 5)],
    [("high", "High"), ("low", "Low")],
    _opening_range,
    note="Unknown until the range is finished.",
)
_add(
    "day_range",
    "Today so far",
    "Levels",
    [],
    [("high", "High"), ("low", "Low"), ("open", "Open")],
    _day_range,
    note="High and low before the current candle, so a close can break them.",
)
