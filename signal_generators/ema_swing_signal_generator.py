"""
EMA Swing signal generator (15-minute candles, futures, held for days).

Where the idea comes from
-------------------------
A rule sheet by Sanket Thakkar for NIFTY, Sensex, BankNIFTY and share futures.
It is a trend-following swing strategy: wait until five moving averages line up
in order, join the move on a fresh crossover, and stay until the order breaks.

Words used below
----------------
- EMA n: exponential moving average of the last n closes. A small n follows the
  price closely, a large n shows the long trend.
- "The pattern": EMA 8 > 9 > 20 > 21 > 200. Every shorter average above every
  longer one means the price has been rising on all time scales at once.
- Bollinger bands: a middle line (here EMA 21) plus and minus one standard
  deviation of the last 21 closes. The distance shows how much prices vary.
- RSI: 0 to 100; above 60 means recent rises clearly outweigh recent falls.

The rules for a LONG (a SHORT mirrors every one of them)
--------------------------------------------------------
Enter when, on a finished 15-minute candle, ALL of these are true:
    1. EMA 8 has just crossed above EMA 9          (short: below)
    2. EMA 8 > 9 > 20 > 21 > 200                   (short: 8 < 9 < 20 < 21 < 200)
    3. the close is above EMA 200                  (short: below)
    4. RSI(14) is above 60                         (short: below 40)
Leave at whichever comes first:
    - Stop: the lower band of the candle we entered on (short: the upper band).
      It is fixed at entry and never moves.
    - Target: six times the distance from entry to stop.
    - Trailing exit: the first finished candle where the pattern no longer holds.

Worked example
--------------
We buy at 25,000 and the lower band is 24,920. The risk is 80 points, so the stop
is 24,920 and the target is 25,000 + 6 x 80 = 25,480. Two days later EMA 8 drops
below EMA 9 while the price is 25,150: the pattern is broken, so we leave with
150 points, long before the target. That is the usual ending.

Why a crossover is needed for every entry
-----------------------------------------
The pattern can stand for hours. If "the pattern holds" were enough, a trade that
was just stopped out would be reopened on the next candle, again and again. A new
crossover is a new event, so each one can start at most one trade.

What this module is (and is not)
--------------------------------
PURE calculation: no broker, no clock, no files. The worker
(``trading_runtime/workers/ema_swing.py``) and the backtest
(``backtest_files/ema_swing_futures_backtest.py``) both call it, so the rule means
the same in both. Which future to trade, when to ask, and what to remember
overnight belong to the callers.

How a caller uses it
--------------------
    bars = build_fifteen_minute_bars(one_minute_candles)
    frame = add_indicators(bars, config)
    decision = decide(frame, holding="", fresh=1, config=config)
    plan = plan_trade(decision.direction, entry_price, decision.stop, config)
    level_hit("LONG", price_now, plan.stop, plan.target)   # on every price check
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from itertools import pairwise

import numpy as np
import pandas as pd
from misc_strategy_common import ema, rsi

BAR_MINUTES = 15
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)

LONG = "LONG"
SHORT = "SHORT"
# +1 for a long, -1 for a short. Multiplying a price difference by it turns every
# "above" into "below", so each rule is written once instead of twice.
SIGN = {LONG: 1.0, SHORT: -1.0}

ENTER = "ENTER"
EXIT = "EXIT"
HOLD = "HOLD"

STOP = "STOP"
TARGET = "TARGET"

# The averages in the order the pattern wants them, shortest first.
EMA_PERIODS = (8, 9, 20, 21, 200)
_EMA_COLUMNS = tuple(f"ema_{period}" for period in EMA_PERIODS)
# Everything `decide` reads. A candle with any of these missing is "not ready".
_NEEDED = (*_EMA_COLUMNS, "close", "rsi", "band_low", "band_high")


@dataclass(frozen=True)
class EMASwingConfig:
    """The numbers of the rule sheet, plus one switch per side.

    The EMA periods are constants above, not settings: the pattern IS those five
    numbers, and a different set would be a different strategy.
    """

    band_period: int = 21
    band_deviations: float = 1.0
    rsi_period: int = 14
    rsi_long_above: float = 60.0
    rsi_short_below: float = 40.0
    target_multiple: float = 6.0
    # A switched-off side opens no new trades. One already open is still managed.
    long_enabled: bool = True
    short_enabled: bool = True


@dataclass(frozen=True)
class SwingDecision:
    """What to do after the newest finished candle.

    ``ready`` is False when the indicators do not exist yet. The action is then
    HOLD, which is not the same as "I looked and there is nothing to do".
    """

    action: str  # ENTER, EXIT or HOLD
    reason: str  # a short fixed word for logs and Telegram
    ready: bool = True
    direction: str = ""  # LONG or SHORT, only with ENTER
    stop: float = 0.0  # the hard stop's price, only with ENTER


@dataclass(frozen=True)
class TradePlan:
    """The two fixed price levels of one trade, in index or share points."""

    stop: float
    target: float


def build_fifteen_minute_bars(one_minute: pd.DataFrame) -> pd.DataFrame:
    """Combine 1-minute candles into 15-minute ones, labelled with their START.

    Only the regular session counts (09:15 to 15:30), which gives 25 candles a day;
    the quarter hours happen to start exactly at 09:15, so no shifting is needed.

    A share can have a minute in which nobody trades, and then no candle exists for
    it. That is harmless inside a bar. At its END it is not: the close could be an
    old price, or the data may simply not have arrived yet. ``has_last_minute``
    reports that, and the live caller waits for it.
    """

    stamps = pd.to_datetime(one_minute["timestamp"])
    clock = stamps.dt.time
    inside = (clock >= SESSION_OPEN) & (clock < SESSION_CLOSE)
    frame = one_minute.loc[inside, ["open", "high", "low", "close"]].assign(
        minute=stamps[inside], bar=stamps[inside].dt.floor(f"{BAR_MINUTES}min")
    )
    bars = (
        frame.sort_values("minute")  # "first" and "last" below mean first and last in TIME
        .groupby("bar")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            newest_minute=("minute", "max"),
        )
        .reset_index(names="timestamp")
    )
    last_minute = bars["timestamp"] + pd.Timedelta(minutes=BAR_MINUTES - 1)
    bars["has_last_minute"] = bars["newest_minute"] == last_minute
    return bars.drop(columns="newest_minute")


def add_indicators(bars: pd.DataFrame, config: EMASwingConfig) -> pd.DataFrame:
    """Add the five EMAs, the RSI and the two bands to 15-minute candles.

    Every value uses its own and earlier candles only. The first 199 rows have no
    EMA 200 and hold NaN there; `decide` treats those as "not ready".
    """

    frame = bars.copy()
    close = frame["close"].astype(float)
    for period, column in zip(EMA_PERIODS, _EMA_COLUMNS, strict=True):
        frame[column] = ema(close, period)
    frame["rsi"] = rsi(close, config.rsi_period)
    # The sheet asks for bands around the EMA. The deviation is still measured the
    # usual way, around the plain 21-candle average, as charting tools draw it.
    spread = close.rolling(config.band_period).std(ddof=0) * config.band_deviations
    frame["band_low"] = frame["ema_21"] - spread
    frame["band_high"] = frame["ema_21"] + spread
    return frame


def pattern_holds(rows: pd.DataFrame, direction: str) -> pd.Series:
    """For each candle: are all five averages in the right order for ``direction``?"""

    sign = SIGN[direction]
    holds = pd.Series(True, index=rows.index)
    # Compare each average with its neighbour: 8 with 9, 9 with 20, 20 with 21, 21 with 200.
    for shorter, longer in pairwise(_EMA_COLUMNS):
        holds &= sign * (rows[shorter] - rows[longer]) > 0
    return holds


def crossed(rows: pd.DataFrame, direction: str) -> pd.Series:
    """For each candle: did EMA 8 move to the right side of EMA 9 on exactly this one?"""

    gap = SIGN[direction] * (rows["ema_8"] - rows["ema_9"])
    return (gap > 0) & (gap.shift(1) <= 0)


def decide(frame: pd.DataFrame, *, holding: str, fresh: int, config: EMASwingConfig) -> SwingDecision:
    """Decide at the close of the newest candle in ``frame``.

    ``holding`` is LONG or SHORT for an open trade and "" when flat. Flat callers
    can only be told to ENTER, and callers in a trade can only be told to EXIT.

    ``fresh`` is how many of the newest candles have not been decided on yet.
    During the day that is 1. In the morning it is 2, because the runner stops at
    15:15 and the day's last two candles (15:00 and 15:15) close without it.
    Then a crossover on either counts, as long as every condition is still true on
    the newest one; and a pattern broken on either ends an open trade.
    """

    # One extra candle in front: a crossover compares a candle with the one before.
    rows = frame.iloc[-(fresh + 1) :]
    if len(rows) < fresh + 1 or not np.isfinite(rows[list(_NEEDED)].to_numpy(dtype=float)).all():
        return SwingDecision(HOLD, "NOT_ENOUGH_HISTORY", ready=False)
    new_rows = rows.iloc[-fresh:]

    if holding:
        if not pattern_holds(new_rows, holding).all():
            return SwingDecision(EXIT, "EMA_PATTERN_BROKEN")
        return SwingDecision(HOLD, "PATTERN_HOLDS")

    newest = rows.iloc[-1]
    sides = (
        (LONG, config.long_enabled, newest["rsi"] > config.rsi_long_above, newest["band_low"]),
        (SHORT, config.short_enabled, newest["rsi"] < config.rsi_short_below, newest["band_high"]),
    )
    for direction, enabled, rsi_agrees, band in sides:
        if (
            enabled
            and rsi_agrees
            and SIGN[direction] * (newest["close"] - newest["ema_200"]) > 0
            and pattern_holds(new_rows, direction).iloc[-1]
            and crossed(rows, direction).iloc[-fresh:].any()
        ):
            return SwingDecision(ENTER, "EMA_CROSSOVER", direction=direction, stop=float(band))
    return SwingDecision(HOLD, "NO_SIGNAL")


def overnight_jumps(frame: pd.DataFrame) -> pd.Series:
    """For each candle that opens a day: how far its open lies from the previous close.

    0.5 means 50%, up or down; candles inside a day get 0. A share price cannot really
    move that far overnight. A number that large means the share was split or bonus
    shares were issued, and averages that mix both price levels are worthless.
    """

    opens_a_day = frame["timestamp"].dt.date != frame["timestamp"].shift(1).dt.date
    change = (frame["open"] / frame["close"].shift(1) - 1).abs()
    return change.where(opens_a_day, 0.0).fillna(0.0)


def plan_trade(direction: str, entry_price: float, stop: float, config: EMASwingConfig) -> TradePlan | None:
    """Work out the target from the real entry price; None when the trade makes no sense.

    The price can move between the candle's close and the entry, most of all
    overnight. If it is already at or past the stop there is no distance left to
    risk, so the trade is skipped.
    """

    risk = SIGN[direction] * (entry_price - stop)
    if risk <= 0:
        return None
    return TradePlan(stop=stop, target=entry_price + SIGN[direction] * config.target_multiple * risk)


def level_hit(direction: str, price: float, stop: float, target: float) -> str:
    """STOP, TARGET or "" for one current price. Touching a level counts as hitting it."""

    sign = SIGN[direction]
    if sign * (price - stop) <= 0:
        return STOP
    if sign * (price - target) >= 0:
        return TARGET
    return ""
