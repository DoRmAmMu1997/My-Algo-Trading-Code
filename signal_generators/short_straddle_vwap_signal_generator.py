"""
Short Straddle VWAP signal generator (NIFTY weekly options, 5-minute candles).

What a short straddle is
------------------------
SELL one call (CE) and one put (PE) of the SAME strike and expiry. We collect
both premiums up front and profit when the pair gets cheaper, which happens when
NIFTY stays quiet and time value melts away. It LOSES when the pair gets dearer:
a strong move either way. Nothing here caps that loss -- the runner's daily
max-loss limit does.

The rule
--------
Treat the pair as one instrument whose price is "CE + PE" and compare that price
with its own volume-weighted average price (VWAP) since the 09:15 open:

    c_ce, c_pe = 5-minute closes          tp = (high + low + close) / 3
    comb_close = c_ce + c_pe              comb_tp = tp_ce + tp_pe

                 sum( comb_tp x (volume_ce + volume_pe) )
    VWAP_comb =  ----------------------------------------      (from 09:15 today)
                 sum( volume_ce + volume_pe )

    flat      and comb_close < VWAP_comb  ->  ENTER (sell both)
    in trade  and comb_close > VWAP_comb  ->  EXIT  (buy both back)
    anything else, including exactly equal ->  HOLD

Everything is recalculated after each 5-minute candle closes, and the pair may be
sold again whenever the entry condition is true again.

Worked example
--------------
    09:15 bar: CE 120 + PE 100 = 220, 2,000 contracts traded
    09:20 bar: CE 110 + PE  90 = 200, 4,000 contracts traded
    VWAP = (220 x 2000 + 200 x 4000) / 6000 = 206.67
    200 < 206.67, so at 09:25 we sell both.

Why not weight each leg by its own volume?
------------------------------------------
Another version found online is (P_ce x V_ce + P_pe x V_pe) / (V_ce + V_pe).
That is the average price of ONE option (about 100 in the example), while
comb_close is the price of TWO (about 200). The close would almost never be
below it, so the strategy would never trade.

What this module is (and is not)
--------------------------------
PURE calculation: no broker, no clock, no files. The live worker
(``trading_runtime/workers/straddle.py``) and the backtest
(``backtest_files/short_straddle_vwap_backtest.py``) both call it, so the rule
cannot mean two different things. Choosing the strike, placing orders, the
max-loss limit and the 15:15 square-off belong to the callers.

Missing data
------------
The bar being decided on must have all five of its minutes in BOTH legs;
otherwise the answer is HOLD with ``ready=False`` ("ask me again when the data
is here"). An OLDER bar with a missing minute is still used: a minute in which
nobody traded has no candle, and it would add nothing to a volume-weighted
average anyway. A minute whose volume is impossible (Dhan very rarely sends a
negative one, on expiry afternoons) is dropped, i.e. treated as missing.

How to use it
-------------
    frame = build_straddle_frame(ce_candles, pe_candles, as_of=now)
    signal = get_straddle_signal(frame, bar_start, in_position=False)
    if signal.action == ENTER: ...

Step one does the arithmetic for the whole day so far; step two reads one row of
it and says what to do. They are separate so that the backtest can do step one
once per day and step two 71 times, instead of repeating all the work.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

import numpy as np
import pandas as pd

BAR_MINUTES = 5
SESSION_OPEN = time(9, 15)  # NSE's regular session; VWAP restarts here every day

# The three possible answers. Callers compare against these names rather than
# typing the text again, so a typo becomes an error instead of a silent HOLD.
ENTER = "ENTER"
EXIT = "EXIT"
HOLD = "HOLD"

# What each option's candle table must contain. "open" is not needed by the rule.
_LEG_COLUMNS = ("timestamp", "high", "low", "close", "volume")
FRAME_COLUMNS = (
    "timestamp",  # START of the 5-minute bar, like every candle in this project
    "ce_close",
    "pe_close",
    "comb_close",  # ce_close + pe_close: the price the rule compares
    "comb_tp",  # typical price of the pair: the price the VWAP averages
    "comb_volume",  # contracts traded in both options during this bar
    "vwap",  # average of comb_tp from 09:15 up to and including this bar
    "complete",  # True when both legs have all five minutes of this bar
)


@dataclass(frozen=True)
class StraddleSignal:
    """The answer for one 5-minute bar.

    ``ready`` is False when the data needed for a decision is not there. The
    action is then always HOLD, and a live caller should ask again shortly.

    So there are two very different kinds of HOLD: "I looked, and there is nothing
    to do" (``ready=True``, wait for the next candle) and "I could not look yet"
    (``ready=False``, ask again about this one).
    """

    action: str  # ENTER, EXIT or HOLD
    reason: str  # why, in a short fixed word that logs and Telegram can show
    ready: bool
    # The two numbers that were compared, for the log. Zero while not ready.
    comb_close: float = 0.0
    vwap: float = 0.0


def _five_minute_leg(ohlcv: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Turn one option's 1-minute candles into today's finished 5-minute bars.

    The result is indexed by bar start and has the typical price (``tp``), the
    ``close``, the ``volume`` and how many ``minutes`` the bar was built from.

    Example: the minutes 09:15 to 09:19 become one row labelled 09:15. Its high is
    the highest of the five highs, its low the lowest of the five lows, its close
    the close of 09:19, and its volume the sum of the five volumes.
    """

    missing = [name for name in _LEG_COLUMNS if name not in ohlcv.columns]
    if missing:
        raise ValueError(f"Option candles are missing required columns: {', '.join(missing)}")

    stamps = pd.to_datetime(ohlcv["timestamp"])
    volume = pd.to_numeric(ohlcv["volume"], errors="coerce")
    session_open = pd.Timestamp(datetime.combine(as_of.date(), SESSION_OPEN))
    # Only bars that have already CLOSED at `as_of`: at 09:24 the 09:20 bar is
    # still being printed, so the cut is the start of the current bar.
    cutoff = as_of.floor(f"{BAR_MINUTES}min")
    # NaN fails `>= 0` and infinity fails `isfinite`, so every bad volume drops out.
    keep = (stamps >= session_open) & (stamps < cutoff) & (volume >= 0) & np.isfinite(volume)

    # Label every remaining minute with the bar it belongs to (09:17 -> 09:15), so
    # that the grouping below can collect the five minutes of each bar. Sorting
    # matters because "last" means last in table order, not latest in time.
    minutes = pd.DataFrame(
        {
            "bar": stamps[keep].dt.floor(f"{BAR_MINUTES}min"),
            "minute": stamps[keep],
            "high": ohlcv.loc[keep, "high"],
            "low": ohlcv.loc[keep, "low"],
            "close": ohlcv.loc[keep, "close"],
            "volume": volume[keep],
        }
    ).sort_values("minute")
    bars = minutes.groupby("bar").agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        # Distinct minutes, so a repeated candle cannot stand in for a missing one.
        minutes=("minute", "nunique"),
    )
    bars["tp"] = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    return bars


def build_straddle_frame(ce_1m: pd.DataFrame, pe_1m: pd.DataFrame, *, as_of: datetime) -> pd.DataFrame:
    """Combine the two legs' 1-minute candles into today's straddle bars with VWAP.

    Both inputs need ``timestamp`` (start of the minute, naive IST), ``high``,
    ``low``, ``close`` and ``volume``. Candles from earlier days are allowed and
    ignored: VWAP starts fresh at 09:15 on the date of ``as_of``.

    Each row only uses that bar and earlier ones, so a frame built for the whole
    day gives, bar by bar, the same answers as frames built live during the day.
    That property is what makes the backtest honest, and a test checks it.
    """

    moment = pd.Timestamp(as_of)
    # Inner join: a bar counts only when BOTH legs traded in it.
    joined = _five_minute_leg(ce_1m, moment).add_suffix("_ce").join(
        _five_minute_leg(pe_1m, moment).add_suffix("_pe"), how="inner"
    )
    frame = pd.DataFrame(
        {
            "timestamp": joined.index,
            "ce_close": joined["close_ce"].to_numpy(dtype=float),
            "pe_close": joined["close_pe"].to_numpy(dtype=float),
            "comb_close": (joined["close_ce"] + joined["close_pe"]).to_numpy(dtype=float),
            "comb_tp": (joined["tp_ce"] + joined["tp_pe"]).to_numpy(dtype=float),
            "comb_volume": (joined["volume_ce"] + joined["volume_pe"]).to_numpy(dtype=float),
            "complete": (
                (joined["minutes_ce"] == BAR_MINUTES) & (joined["minutes_pe"] == BAR_MINUTES)
            ).to_numpy(dtype=bool),
        }
    )
    # `cumsum` is a running total: row N holds the sum of rows 1 to N. Dividing the
    # running "price x volume" by the running volume gives the average so far.
    traded = frame["comb_volume"].cumsum()
    # With no volume at all there is no average: NaN, never zero or a guess.
    frame["vwap"] = (frame["comb_tp"] * frame["comb_volume"]).cumsum() / traded.where(traded > 0)
    return frame[list(FRAME_COLUMNS)]


def get_straddle_signal(frame: pd.DataFrame, bar_start: datetime, *, in_position: bool) -> StraddleSignal:
    """Decide what to do at the close of the 5-minute bar that STARTED at ``bar_start``.

    The caller names the bar it expects instead of this function taking the last
    row, so late data can never be mistaken for the current bar.

    ``in_position`` says whether the straddle is already sold. It decides which of
    the two rules applies: a flat caller can only be told to ENTER, and one in a
    trade can only be told to EXIT.
    """

    rows = frame.loc[frame["timestamp"] == pd.Timestamp(bar_start)]
    if rows.empty:
        return StraddleSignal(HOLD, "BAR_NOT_AVAILABLE", ready=False)
    row = rows.iloc[0]
    if not bool(row["complete"]):
        return StraddleSignal(HOLD, "INCOMPLETE_BAR", ready=False)
    comb_close, vwap = float(row["comb_close"]), float(row["vwap"])
    if not np.isfinite(vwap):
        return StraddleSignal(HOLD, "NO_VOLUME", ready=False)

    # Both comparisons are strict, so a close exactly at the VWAP changes nothing.
    if in_position and comb_close > vwap:
        return StraddleSignal(EXIT, "CLOSE_ABOVE_VWAP", True, comb_close, vwap)
    if not in_position and comb_close < vwap:
        return StraddleSignal(ENTER, "CLOSE_BELOW_VWAP", True, comb_close, vwap)
    return StraddleSignal(HOLD, "NO_CHANGE", True, comb_close, vwap)
