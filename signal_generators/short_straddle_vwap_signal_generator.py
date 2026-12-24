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
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

import numpy as np
import pandas as pd

BAR_MINUTES = 5
SESSION_OPEN = time(9, 15)

ENTER = "ENTER"
EXIT = "EXIT"
HOLD = "HOLD"

_LEG_COLUMNS = ("timestamp", "high", "low", "close", "volume")
FRAME_COLUMNS = (
    "timestamp",  # START of the 5-minute bar, like every candle in this project
    "ce_close",
    "pe_close",
    "comb_close",
    "comb_tp",
    "comb_volume",
    "vwap",
    "complete",  # True when both legs have all five minutes of this bar
)


@dataclass(frozen=True)
class StraddleSignal:
    """The answer for one 5-minute bar.

    ``ready`` is False when the data needed for a decision is not there. The
    action is then always HOLD, and a live caller should ask again shortly.
    """

    action: str
    reason: str
    ready: bool
    comb_close: float = 0.0
    vwap: float = 0.0


def _five_minute_leg(ohlcv: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Turn one option's 1-minute candles into today's finished 5-minute bars.

    The result is indexed by bar start and has the typical price (``tp``), the
    ``close``, the ``volume`` and how many ``minutes`` the bar was built from.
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
    traded = frame["comb_volume"].cumsum()
    # With no volume at all there is no average: NaN, never zero or a guess.
    frame["vwap"] = (frame["comb_tp"] * frame["comb_volume"]).cumsum() / traded.where(traded > 0)
    return frame[list(FRAME_COLUMNS)]


def get_straddle_signal(frame: pd.DataFrame, bar_start: datetime, *, in_position: bool) -> StraddleSignal:
    """Decide what to do at the close of the 5-minute bar that STARTED at ``bar_start``.

    The caller names the bar it expects instead of this function taking the last
    row, so late data can never be mistaken for the current bar.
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

    if in_position and comb_close > vwap:
        return StraddleSignal(EXIT, "CLOSE_ABOVE_VWAP", True, comb_close, vwap)
    if not in_position and comb_close < vwap:
        return StraddleSignal(ENTER, "CLOSE_BELOW_VWAP", True, comb_close, vwap)
    return StraddleSignal(HOLD, "NO_CHANGE", True, comb_close, vwap)
