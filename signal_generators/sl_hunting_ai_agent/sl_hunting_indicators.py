"""Deterministic price-action detectors for the SL Hunting AI Agent.

Beginner note (why this file exists)
------------------------------------
The Claude agent should reason about *facts*, not eyeball a candle dump. So this
module computes the SL-Hunting method's building blocks deterministically from a
plain OHLC candle table:

- `pivot_and_levels(...)`  → day pivot, previous-day OHLC, today O/H/L, first-candle
                             hi/lo, nearby psychological levels, previous close.
- `fibo_levels(...)`       → 50/61/78 retracement + 161/261 extension of the most
                             recent significant swing, and where price sits.
- `candle_patterns(...)`   → reversal patterns (hammer/doji, engulfing, inside-bar,
                             reversal-bar, star) on recent candles, each tagged with
                             whether a CONFIRMATION candle has already printed.
- `market_structure(...)`  → swing points, trend, fast/slow read, trendline points,
                             W/M and double top/bottom.

Everything here is a pure function of (candles, config) — no randomness, no network
— so the agent's per-bar decisions are reproducible and cacheable. The functions
return plain JSON-serialisable dicts/lists so the MCP tools in `tools.py` can wrap
them directly.

Input contract: a pandas DataFrame with columns ``open, high, low, close`` (and
optionally ``volume``) plus a ``timestamp`` column OR a DatetimeIndex, ordered
oldest → newest. Helper `prepare_candles` normalises this.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import time as dt_time
from typing import Any, cast

import numpy as np
import pandas as pd

# Fibonacci ratios used by the method (retracements + extensions).
_RETRACEMENTS = (0.5, 0.618, 0.786)
_EXTENSIONS = (1.272, 1.618, 2.618)

# SLH-017: where "flat" stops and "gap" starts, as a PERCENTAGE of the prior
# session's close. The number is not arbitrary -- it is the calibration v4t
# already carries in the knowledge: a quarter of a percent is not a gap, and
# "something in the region of half a percent" is where the gap reading starts
# to earn itself. Anything below reads FLAT, because v4t also says that
# hesitation between the two words resolves to flat.
GAP_CLASSIFICATION_THRESHOLD_PCT = 0.5

# SLH-023: from 15:15 the index prints SETTLEMENT values, not trading. The 1-min
# bars go flat (open == high == low == close) and the 15:29 bar carries the
# closing-auction jump -- on 12 Oct 2026 they sat at 22,316.85 from 15:15 to
# 15:28 and 15:29 jumped to 22,363.35. Nobody traded around those prints, so the
# open is measured from the bar before them (the "3:15 level", v4u) and the
# pattern scan never sees an earlier session's copies of them.
SETTLEMENT_PRINTS_FROM = dt_time(15, 15)

# v6j (operator, 8 Dec): the OPENING RANGE is the 09:15-09:29 high and low. It is
# published only once a bar at or after 09:30 exists, so the agent never reads a
# range that is still forming -- the rule built on it starts at 09:30 on purpose,
# to keep the first fifteen minutes' noise out.
OPENING_RANGE_START = dt_time(9, 15)
OPENING_RANGE_END = dt_time(9, 30)  # exclusive: the 09:29 bar is the last one in it

# v6c (operator, 29 Oct): the OPENING FOLLOW. When yesterday closed near one end of
# its range but made that extreme by 13:30 and then faded (its crowd booked and
# left), a FLAT open is followed in yesterday's direction -- but only in the first
# two decisions of the session. The agent decides as each new minute appears, so its
# first call fills about 09:15:50 and its second about 09:16:35. Measured on five
# years of NIFTY (84 sessions, a 16-point stop judged on the close, 45-point target):
# +0.38R and +0.21R at those fills, both halves of the data positive; ~0 by the
# third call. The window is therefore "today's frame still ends at the 09:16 candle".
SESSION_FIRST_CANDLE = dt_time(9, 15)
OPENING_FOLLOW_LAST_CANDLE = dt_time(9, 16)
OPENING_FOLLOW_STALL_BY = dt_time(13, 30)
OPENING_FOLLOW_MIN_FADE_PCT = 0.15
OPENING_FOLLOW_STOP_POINTS = 16.0
OPENING_FOLLOW_TARGET_POINTS = 45.0

# v6e (operator, 14 Nov): after FOUR or more straight up days -- each session's 3:15
# level above the one before -- a FLAT open is not shorted. On five years of NIFTY
# the fixed-minute short on a FLAT open scored +0.18R at 09:20 over all 934 such
# sessions, but -0.18R after four or more up days (104 sessions; negative in both
# halves and in every full year 2022-25); the long did not take its place (~0).
# The agent shorted three FLAT opens deep in such a run (6, 9, 13 Nov), all stopped.
UP_RUN_SHORT_VETO_MIN_DAYS = 4

# v6k (2026-12-14): a strong up day, then a weekend or holiday, then a FLAT open --
# the first minutes lean SHORT. Five years of NIFTY, 30 such sessions outside v6e's
# run and v6c's UP_STALLED shape: short +1.01R at 09:16, +0.38R at 09:20, +0.54R at
# 09:25 (positive in both halves at all three); the long lost at all three. On
# consecutive trading days the same setup carried no edge.
WEEKEND_FADE_MIN_GAP_DAYS = 3  # calendar days from the previous session to today
WEEKEND_FADE_MIN_RISE_PCT = 0.5  # yesterday's 3:15 level vs the day before's
WEEKEND_FADE_MIN_CLOSE_POSITION = 2 / 3  # yesterday's 3:15 level in its range
WEEKEND_FADE_LAST_CANDLE = dt_time(9, 25)

# v6l (2026-12-16): a session that made its low in the morning and then retraced
# into the middle of its range leaves its buyers seated; a FLAT or GAP_DOWN open
# the next day leans SHORT once the open has settled. Five years of NIFTY, 124
# such sessions: the short at every minute from 09:23 to 09:28 was positive in
# both halves (+0.14R to +0.26R; about +0.15R across the window), while entries
# from 09:16 to 09:22 averaged about zero.
RETRACE_FADE_LOW_BY = dt_time(11, 0)
RETRACE_FADE_MIN_POSITION = 0.35
RETRACE_FADE_MAX_POSITION = 0.65
RETRACE_FADE_FIRST_CANDLE = dt_time(9, 23)
RETRACE_FADE_LAST_CANDLE = dt_time(9, 28)

# v6m (2026-12-17): after a one-way SELLING day (the 3:15 level fell 0.5% or more and
# closed in the bottom third of its range), a FLAT open leans SHORT in the first
# minutes -- follow the selling. Five years of NIFTY, 154 such sessions: the short at
# every minute from 09:16 to 09:22 was positive in both halves (about +0.21R across
# the window), while the long lost or did nothing; from 09:30 the short turned
# negative. It took the place of v5x, the retired buy-side exception for these days.
# Narrowed 2026-12-28: after a break of three or more calendar days (a weekend or a
# longer holiday; 42 sessions) the short was no better than on any flat open (+0.13R
# against +0.12R) and lost -0.35R from 09:23 to 09:29, so the block stays off there.
# Extended 2026-12-29: those days were what made 09:23 onward look negative. On the 118
# ordinary next days left in scope the short is positive in both halves at every minute
# from 09:23 to 09:27 (+0.26R), so the window now ends there and not at 09:22. Over
# 09:16-09:27 it makes +0.26R (+0.23 / +0.28) against +0.13R on other flat opens.
SELLING_DAY_FADE_BREAK_DAYS = 3  # calendar days from the previous session to today
SELLING_DAY_FADE_MAX_CHANGE_PCT = -0.5
SELLING_DAY_FADE_MAX_POSITION = 1 / 3
SELLING_DAY_FADE_FIRST_CANDLE = dt_time(9, 16)
SELLING_DAY_FADE_LAST_CANDLE = dt_time(9, 27)

# v6n (2026-12-18): a FLAT or GAP_UP open whose first candle closes 0.3% or more
# below its open is a sharp opening rejection; follow it SHORT early. Five years of
# NIFTY, 57 such sessions: the short at every minute from 09:16 to 09:19 was
# positive in both halves (about +0.33R across the window, +0.31 / +0.34 by half),
# and the edge grew with the size of the red candle. From 09:20 the halves split.
OPENING_REJECTION_MAX_BODY_PCT = -0.3
OPENING_REJECTION_FIRST_CANDLE = dt_time(9, 16)
OPENING_REJECTION_LAST_CANDLE = dt_time(9, 19)

# v6o (2026-12-22): a DOWN day that made its low after 11:00 and recovered into the
# middle of its range, then a FLAT open AT OR BELOW its 3:15 level, leans SHORT. Five
# years of NIFTY, 26 such sessions: short +0.81R over 09:19-09:28 (+0.67 / +0.89 by
# half) against +0.21R on other flat opens below the level. A flat open ABOVE the
# level has no edge (35 sessions, -0.03R; -0.26R in 2024-26), so it is out of scope.
# It is the late-low counterpart of v6l, whose low must come BY 11:00.
LATE_LOW_FADE_LOW_AFTER = dt_time(11, 0)
LATE_LOW_FADE_MIN_POSITION = 0.35
LATE_LOW_FADE_MAX_POSITION = 0.65
LATE_LOW_FADE_FIRST_CANDLE = dt_time(9, 19)
LATE_LOW_FADE_LAST_CANDLE = dt_time(9, 28)

# v6r (2026-12-30): a FLAT or GAP_UP open that has run straight up by the 09:22 candle
# keeps going for a few more minutes. Five years of NIFTY, 46 non-expiry sessions: long
# +0.52R over 09:22-09:29 (+0.18 / +0.75 by half) against -0.13R on the other flat and
# gap-up opens. With the same rise but a deeper pullback it made -0.09R (21), and on the
# days v6k, v6l, v6m or v6o covers it made -0.01R (32), so those blocks govern. It ends
# at 09:29 because v6i and v6j lean short from 09:30.
STRAIGHT_RUN_MIN_RISE_PCT = 0.25  # the 09:22 candle's close against today's open
STRAIGHT_RUN_MAX_PULLBACK_PCT = 0.2  # deepest fall below the run's high, % of the open
STRAIGHT_RUN_FIRST_CANDLE = dt_time(9, 22)
STRAIGHT_RUN_LAST_CANDLE = dt_time(9, 29)

# v6s (2026-12-30): yesterday gapped up, sold off and closed with almost no bounce; a
# FLAT open then leans SHORT once the opening range is done. Five years of NIFTY, 16
# sessions: short +0.80R over 09:30-09:37 (+0.92 / +0.67 by half) against 0.00R on
# other flat opens. When the closing bounce took back more than 15% of the fall the
# same short lost -0.21R (10). From 09:40 to 09:45 it lost in both halves even in scope.
GAP_DAY_FADE_MIN_GAP_PCT = 0.3  # yesterday's open against the 3:15 level before it
GAP_DAY_FADE_MIN_FALL_PCT = 1.0  # yesterday's high to its later low
GAP_DAY_FADE_MAX_BOUNCE_SHARE = 0.15  # closing bounce as a share of that fall
GAP_DAY_FADE_BOUNCE_FROM = dt_time(15, 0)
GAP_DAY_FADE_SESSION_END = dt_time(15, 30)  # the 15:30 print is left out
GAP_DAY_FADE_FIRST_CANDLE = dt_time(9, 30)
GAP_DAY_FADE_LAST_CANDLE = dt_time(9, 37)

# v6t (2026-12-31): the first strong up day after a fall, with its high at 14:30 or later;
# a FLAT open the next day leans LONG once the first minutes are over. Five years of
# NIFTY, 30 non-expiry sessions: long +0.47R over 09:24-09:29 (+0.37 / +0.54 by half)
# against -0.13R on other flat opens. After a high made before 14:30 it lost -0.38R (14),
# and from 09:16 to 09:22 it lost even in scope, so the window does not start earlier.
# Narrowed 2027-01-02: today must open ABOVE yesterday's 3:15 level. At or below it the
# same days made -0.15R (8), no better than any flat open.
LATE_HIGH_FOLLOW_MIN_RISE_PCT = 0.5
LATE_HIGH_FOLLOW_MIN_POSITION = 2 / 3
LATE_HIGH_FOLLOW_HIGH_FROM = dt_time(14, 30)
LATE_HIGH_FOLLOW_FIRST_CANDLE = dt_time(9, 24)
LATE_HIGH_FOLLOW_LAST_CANDLE = dt_time(9, 29)

# v6u (2027-01-02): on a FLAT open the stops of whoever held overnight sit just past
# yesterday's 3:15 level, and the first candle to close past it tends to mark the turn.
# Five years of NIFTY, non-expiry days, mean of the three entry candles: LONG after an
# up day +0.68R (66 sessions, +0.81 / +0.57 by half) against -0.07R at the same minutes
# on other flat opens; SHORT after a down day +0.55R (34, +0.53 / +0.55) against +0.17R.
# The short needs a poke of 0.1%: at the level itself it had no edge. When the 09:15
# candle had already closed past the level the long lost -0.41R (37).
LEVEL_SWEEP_MIN_OPEN_GAP_PCT = 0.05  # how far today must open on yesterday's side
LEVEL_SWEEP_SHORT_BEYOND_PCT = 0.1  # the poke above the level; the dip below needs none
LEVEL_SWEEP_LAST_CANDLE = dt_time(9, 59)
LEVEL_SWEEP_ENTRY_CANDLES = 3  # the sweep candle and the two after it


@dataclass(frozen=True)
class SLHuntingIndicatorConfig:
    """All tunable detector settings in one beginner-friendly place.

    The bar-count / ratio defaults work on the agent's default **1-minute** NIFTY
    timeframe (and on 5-minute too). The agent does the final judgement, so these only
    need to surface useful, deterministic facts — not be perfect.
    """

    # Candle anatomy thresholds (fractions of the candle's full range).
    doji_body_max_ratio: float = 0.10          # body <= 10% of range → doji
    long_wick_min_ratio: float = 0.55          # one wick >= 55% of range → long-wick
    full_body_min_ratio: float = 0.55          # body >= 55% of range → "full body" (confirmation)
    # How many of the most recent COMPLETED candles to scan for patterns.
    pattern_lookback: int = 12
    # Engulfing tolerance (fraction) when comparing bodies.
    engulf_tolerance: float = 0.0
    # Inside-bar: child range must be within parent range (no tolerance by default).
    # Swing detection: a pivot needs this many lower/higher bars on each side.
    swing_left: int = 2
    swing_right: int = 2
    swing_lookback: int = 120                  # bars to scan for swings / fibo
    # Two swings count as a "double"/equal level if within this fraction.
    double_tolerance_pct: float = 0.25
    # Psychological levels: nearest round numbers. NIFTY ≈ 25000, so 50/100-point
    # steps are the meaningful psych grid; we surface the nearby ones.
    psych_step: float = 100.0
    psych_window: int = 3                       # how many psych levels each side of price
    # "Fast vs slow": compare the average body of the latest third of the window to
    # the prior portion; ratio above/below these flags acceleration/deceleration.
    speed_window: int = 20
    # Cross-index (NF/BNF): how close (fraction of price) the last price must be to a
    # level to count as "at" that level / pivot.
    cross_index_band_pct: float = 0.15
    # v6c kill switch: False makes `opening_follow` read "switched off", so the
    # agent never sees an active window (`SL_HUNTING_OPENING_FOLLOW_ENABLED`).
    opening_follow_enabled: bool = True

    def __post_init__(self) -> None:
        """Reject settings the detectors cannot work with, as soon as the config is built.

        Every number must be finite, candle ratios must lie between 0 and 1, lookbacks must be
        positive, and tolerances must be sensible percentages.
        """
        invalid_finite = [
            name
            for name, value in vars(self).items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not math.isfinite(float(value))
        ]
        if invalid_finite:
            raise ValueError(
                "SL Hunting indicator configuration values must be finite. Invalid: "
                + ", ".join(invalid_finite)
            )

        ratios = {
            "doji_body_max_ratio": self.doji_body_max_ratio,
            "long_wick_min_ratio": self.long_wick_min_ratio,
            "full_body_min_ratio": self.full_body_min_ratio,
            "engulf_tolerance": self.engulf_tolerance,
        }
        invalid_ratios = [
            name for name, value in ratios.items() if not (0.0 <= float(value) <= 1.0)
        ]
        if invalid_ratios:
            raise ValueError(
                "SL Hunting candle ratios must be between 0 and 1. Invalid: "
                + ", ".join(invalid_ratios)
            )
        positive_ints = {
            "pattern_lookback": self.pattern_lookback,
            "swing_left": self.swing_left,
            "swing_right": self.swing_right,
            "swing_lookback": self.swing_lookback,
            "psych_window": self.psych_window,
            "speed_window": self.speed_window,
        }
        invalid_positive = [
            name for name, value in positive_ints.items() if int(value) <= 0
        ]
        if invalid_positive:
            raise ValueError(
                "SL Hunting lookbacks must be positive. Invalid: "
                + ", ".join(invalid_positive)
            )
        if not (0.0 <= float(self.double_tolerance_pct) <= 100.0):
            raise ValueError("double_tolerance_pct must be between 0 and 100.")
        if not (0.0 <= float(self.cross_index_band_pct) <= 100.0):
            raise ValueError("cross_index_band_pct must be between 0 and 100.")
        if float(self.psych_step) <= 0.0:
            raise ValueError("psych_step must be positive.")


# ---------------------------------------------------------------------------
# Frame preparation
# ---------------------------------------------------------------------------

def _drop_prior_settlement_prints(df: pd.DataFrame) -> pd.DataFrame:
    """Remove EARLIER sessions' 15:15-onward settlement bars (SLH-023).

    The latest session is kept whole: its own bars are what the agent is trading.
    Earlier sessions lose their flat 15:15-15:28 prints and the 15:29 auction bar,
    which otherwise sit inside the pattern lookback at every open and read as
    dojis, inside bars and engulfings that no crowd ever traded. `df` must be
    `prepare_candles` output (sorted, with a `timestamp` column).
    """
    if df.empty:
        return df
    dates = df["timestamp"].dt.date
    keep = (dates == dates.iloc[-1]) | (df["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM)
    return df[keep].reset_index(drop=True)


def prepare_candles(candles: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, time-sorted OHLC frame with a ``timestamp`` column.

    Accepts a ``timestamp`` column or a DatetimeIndex; coerces OHLC to float;
    drops rows with missing OHLC; sorts oldest → newest; resets the index.
    """
    if candles is None or len(candles) == 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = candles.copy()
    if "timestamp" not in df.columns:
        # Fall back to the index if it looks like a datetime.
        df = df.reset_index()
        # After reset_index the datetime index becomes a column; find it.
        for cand in ("timestamp", "index", "date", "datetime", "Datetime", "Date"):
            if cand in df.columns:
                df = df.rename(columns={cand: "timestamp"})
                break
    if "timestamp" not in df.columns:
        raise ValueError("prepare_candles: need a 'timestamp' column or a DatetimeIndex.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            raise ValueError(f"prepare_candles: missing required column '{col}'.")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)

    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


# ---------------------------------------------------------------------------
# Candle anatomy helpers
# ---------------------------------------------------------------------------

def _anatomy(row: pd.Series, cfg: SLHuntingIndicatorConfig) -> dict[str, Any]:
    """Describe ONE candle as numbers + simple shape flags.

    Beginner note: a candle has four prices — open/high/low/close (OHLC). We turn
    those into the parts a trader eyeballs:
    - ``range``  = high - low  (the candle's total height; the denominator for every
      ratio below, floored at a tiny number so we never divide by zero).
    - ``body``   = |close - open|  (the thick part).
    - ``upper_wick`` = the thin line ABOVE the body (high down to the body's top).
    - ``lower_wick`` = the thin line BELOW the body (body's bottom down to the low).
    The boolean flags then label the shape by comparing those parts to the
    fractions in ``cfg`` (e.g. "is this basically all wick and no body?").
    """
    o, h, lo, c = float(row.open), float(row.high), float(row.low), float(row.close)
    rng = max(h - lo, 1e-9)           # total height; 1e-9 floor avoids divide-by-zero
    body = abs(c - o)                 # thick part (direction-agnostic)
    upper = h - max(o, c)            # wick above the body
    lower = min(o, c) - lo           # wick below the body
    is_bull = c > o                   # green candle (close above open)
    return {
        "open": round(o, 2),
        "high": round(h, 2),
        "low": round(lo, 2),
        "close": round(c, 2),
        "range": round(rng, 2),
        "body": round(body, 2),
        "upper_wick": round(upper, 2),
        "lower_wick": round(lower, 2),
        "is_bull": bool(is_bull),
        "is_bear": bool(c < o),
        "is_doji": bool(body <= cfg.doji_body_max_ratio * rng),
        "is_full_body": bool(body >= cfg.full_body_min_ratio * rng),
        # Hammer: a long LOWER wick (price was pushed down, then rejected back up) with
        # almost no upper wick — a classic bullish-reversal shape at a support level.
        "is_hammer": bool(lower >= cfg.long_wick_min_ratio * rng and upper <= 0.25 * rng),
        # Shooting star: the mirror image — long UPPER wick, tiny lower wick (bearish at resistance).
        "is_shooting_star": bool(upper >= cfg.long_wick_min_ratio * rng and lower <= 0.25 * rng),
        # Long-wick (either side): marks where stop-losses / money are parked (a reversal/target zone).
        "is_long_wick": bool(max(upper, lower) >= cfg.long_wick_min_ratio * rng),
    }


# ---------------------------------------------------------------------------
# Pivot, OHLC and key levels
# ---------------------------------------------------------------------------

def _opening_follow(
    prev_df: pd.DataFrame | None,
    level_315: float | None,
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    cfg: SLHuntingIndicatorConfig,
) -> dict[str, Any]:
    """v6c: is the opening-follow window open right now, and in which direction?

    Worked example (29 Oct 2026): 28 Oct's 3:15 level, 22,707.05, sat in the top
    quarter of its range; its high, 22,777.85, came at 13:00 and the close faded
    0.31% from it, so the shape is UP_STALLED. 29 Oct opened FLAT. While today's
    frame ended at the 09:15 or 09:16 candle the block read active, direction LONG;
    from the 09:17 candle on it reads expired. Everything is deterministic, like the
    open verdict beside it: the model reads it, it does not re-derive it.
    """
    window = (
        "today's 09:15 and 09:16 candles only -- the first two decisions of the "
        "session; expired from the 09:17 candle on"
    )
    if not cfg.opening_follow_enabled:
        return {"available": False, "active": False, "direction": None,
                "reason": "switched off (SL_HUNTING_OPENING_FOLLOW_ENABLED=false)"}
    if prev_df is None or prev_df.empty or level_315 is None or not open_classification.get("available"):
        return {"available": False, "active": False, "direction": None,
                "reason": "no previous session in the candle window"}

    pre = prev_df[prev_df["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM]
    pre = pre if not pre.empty else prev_df
    high, low = float(pre["high"].max()), float(pre["low"].min())
    shape, setup_direction = "NONE", None
    prior: dict[str, Any] = {"shape": shape}
    if high > low:
        position = (level_315 - low) / (high - low)
        high_time = pre["timestamp"].iloc[int(np.argmax(pre["high"].to_numpy()))].time()
        low_time = pre["timestamp"].iloc[int(np.argmin(pre["low"].to_numpy()))].time()
        fade_from_high = 100.0 * (high - level_315) / high
        lift_from_low = 100.0 * (level_315 - low) / low
        if position >= 2 / 3 and high_time <= OPENING_FOLLOW_STALL_BY and fade_from_high >= OPENING_FOLLOW_MIN_FADE_PCT:
            shape, setup_direction, extreme_time, faded = "UP_STALLED", "LONG", high_time, fade_from_high
        elif position <= 1 / 3 and low_time <= OPENING_FOLLOW_STALL_BY and lift_from_low >= OPENING_FOLLOW_MIN_FADE_PCT:
            shape, setup_direction, extreme_time, faded = "DOWN_STALLED", "SHORT", low_time, lift_from_low
        prior = {"shape": shape, "close_position_in_range": round(position, 3)}
        if setup_direction is not None:
            prior.update({"extreme_time": extreme_time.strftime("%H:%M"), "faded_pct": round(faded, 3)})

    verdict = open_classification.get("verdict")
    first_time = today_df["timestamp"].iloc[0].time()
    last_time = today_df["timestamp"].iloc[-1].time()
    in_window = first_time == SESSION_FIRST_CANDLE and last_time <= OPENING_FOLLOW_LAST_CANDLE
    if setup_direction is None:
        reason = ("yesterday did not close in the outer third of its range after making that "
                  "extreme by 13:30 and fading at least 0.15% from it")
    elif verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif not in_window:
        reason = "expired: the window covers the session's first two decisions only"
    else:
        reason = None
    active = reason is None
    return {
        "available": True,
        "active": active,
        "direction": setup_direction if active else None,
        "prior_session": prior,
        "open_verdict": verdict,
        "window": window,
        "stop_points": OPENING_FOLLOW_STOP_POINTS,
        "target_points": OPENING_FOLLOW_TARGET_POINTS,
        "reason": reason,
    }


def _level_315(session: pd.DataFrame) -> float:
    """The session's 3:15 level: the close of its last bar before 15:15 (SLH-023).

    A session with no bar before 15:15 falls back to its last bar.
    """
    pre = session[session["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM]
    return float((pre if not pre.empty else session)["close"].iloc[-1])


def session_315_levels(candles: pd.DataFrame) -> list[tuple[Any, float]]:
    """Every session's 3:15 level in `candles`, oldest first, as (date, level).

    v6e's history input: the worker fetches a longer NIFTY window once per session
    and passes these levels in, so the up-run count is not capped by the 7-day frame
    every strategy shares. Only the levels travel -- never the bars -- so nothing
    else the agent reads changes.
    """
    df = prepare_candles(candles)
    if df.empty:
        return []
    df = df.assign(_date=df["timestamp"].dt.date)
    return [(day, _level_315(session)) for day, session in df.groupby("_date", sort=True)]


def _up_run(
    df: pd.DataFrame,
    dates: list[Any],
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    prev_day: dict[str, Any] | None,
    history: Sequence[tuple[Any, float]] | None = None,
) -> dict[str, Any]:
    """v6e: how many straight up days came before today, and is the short vetoed?

    Worked example (6 Nov 2026): the 3:15 level had risen on each of the six
    sessions before. The agent's 7-day candle window (30 Oct - 5 Nov) holds five
    of them, so it counts the four rises it can see and reports `at_least: true`.
    6 Nov opened FLAT (-0.02%), so the veto read active; it would have ended had
    NIFTY traded below 5 Nov's low.

    Counting walks back from yesterday while each session's 3:15 level is above
    the one before it. From the frame alone it sees only the sessions in the
    candle window: in a week with a holiday the 7-day window holds four, so at
    most three rises are visible (13 Nov, after the 10 Nov holiday, would read
    three with `at_least: true`) -- which is why the worker passes `history`.
    When every comparison it could make was a rise the true run may be longer,
    and `at_least` says so. Like the open verdict, the
    model reads this; it does not re-derive it.

    `history` (from `session_315_levels` on a longer fetch) adds sessions OLDER than
    the frame's first one; where both cover a date, the frame wins. The worker
    fetches ten days, so a holiday week no longer hides the fourth rise.
    """
    today = dates[-1]
    by_date = {day: level for day, level in (history or ()) if day < today}
    by_date.update({day: _level_315(df[df["_date"] == day]) for day in dates[:-1]})
    if len(by_date) < 2 or not open_classification.get("available"):
        return {"available": False, "straight_up_days": None, "short_veto_active": False,
                "reason": "fewer than two previous sessions in the candle window"}

    levels = [by_date[day] for day in sorted(by_date)]
    up_days = 0
    while up_days < len(levels) - 1 and levels[-1 - up_days] > levels[-2 - up_days]:
        up_days += 1
    at_least = up_days == len(levels) - 1

    verdict = open_classification.get("verdict")
    yesterday_low = cast(float, prev_day["low"]) if prev_day else None
    today_low = float(today_df["low"].min())
    broke_low = yesterday_low is not None and today_low < yesterday_low
    if up_days < UP_RUN_SHORT_VETO_MIN_DAYS:
        reason = (f"{up_days} straight up day(s) visible before today; the veto needs "
                  f"{UP_RUN_SHORT_VETO_MIN_DAYS}")
        if at_least:
            reason += (" (the candle window ran out while every session was still rising, "
                       "so the true run may be longer)")
    elif verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif broke_low:
        reason = "ended: NIFTY has traded below yesterday's low today"
    else:
        reason = None
    active = reason is None
    return {
        "available": True,
        "straight_up_days": up_days,
        # v6k reads this: yesterday's 3:15 level against the session before's.
        "yesterday_change_pct": round(100.0 * (levels[-1] / levels[-2] - 1.0), 3),
        # v6s reads this: the 3:15 level yesterday's own open is measured against.
        "level_before_yesterday": round(levels[-2], 2),
        "at_least": at_least,
        "sessions_seen": len(levels),
        "open_verdict": verdict,
        "yesterday_low": yesterday_low,
        "short_veto_active": active,
        "reason": reason,
        "note": (
            "v6e: while short_veto_active is true, do NOT open a SHORT. It ends for the "
            "session once NIFTY trades below yesterday's low. It never creates a long."
        ),
    }


def _weekend_fade(
    dates: list[Any],
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    up_run: dict[str, Any],
    opening_follow: dict[str, Any] | None,
) -> dict[str, Any]:
    """v6k: after a strong up day and a weekend/holiday, does a FLAT open lean short?

    Worked example (14 Dec 2026): 11 Dec's 3:15 level rose 0.66% and closed at
    0.90 of its range; Saturday and Sunday followed, so today is three calendar
    days on. 14 Dec opened FLAT (+0.31%), the run was one day (v6e off) and 11 Dec
    made its high at 15:28 (not v6c's UP_STALLED). The block read active until the
    09:25 candle; the 09:16 short reached target. Deterministic, like the blocks
    beside it: the model reads it, it does not re-derive it.
    """
    window = "from the first candle's close through the 09:25 candle"
    if len(dates) < 2 or not up_run.get("available") or not open_classification.get("available"):
        return {"available": False, "active": False,
                "reason": "no previous session (or no up-run read) to measure against"}
    gap_days = (dates[-1] - dates[-2]).days
    rise = cast(float, up_run.get("yesterday_change_pct"))
    prior = (opening_follow or {}).get("prior_session") or {}
    position = prior.get("close_position_in_range")
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    if gap_days < WEEKEND_FADE_MIN_GAP_DAYS:
        reason = "no weekend or holiday between yesterday and today"
    elif rise < WEEKEND_FADE_MIN_RISE_PCT:
        reason = f"yesterday's 3:15 level rose {rise:.2f}%, below {WEEKEND_FADE_MIN_RISE_PCT}%"
    elif position is None or position < WEEKEND_FADE_MIN_CLOSE_POSITION:
        reason = "yesterday's 3:15 level was not in the top third of its range"
    elif verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif cast(int, up_run.get("straight_up_days") or 0) >= UP_RUN_SHORT_VETO_MIN_DAYS:
        reason = "inside v6e's up run (four or more up days): v6e governs"
    elif prior.get("shape") == "UP_STALLED":
        reason = "yesterday's shape is v6c's UP_STALLED: v6c governs"
    elif last_time > WEEKEND_FADE_LAST_CANDLE:
        reason = "expired: the window closes with the 09:25 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "calendar_days_since_previous_session": gap_days,
        "yesterday_change_pct": rise,
        "yesterday_close_position": position,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6k: while active, a SHORT on the ordinary pattern + confirmation gets one "
            "more reason. A notch, not a trigger: it creates no entry and no long."
        ),
    }


def _retrace_fade(
    prev_df: pd.DataFrame | None,
    level_315: float | None,
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
) -> dict[str, Any]:
    """v6l: did yesterday low early and retrace to its middle, and is it 09:23-09:28?

    Worked example (16 Dec 2026): 15 Dec made its low (25,815.25) at 09:55 and its
    3:15 level, 25,913.00, closed at 0.42 of its range. 16 Dec opened FLAT, so the
    block read active from the 09:23 candle through the 09:28 candle; the 09:25 short
    reached target. It does not read the expiry calendar: on NIFTY's expiry day v6h
    governs, which the rule text says. Deterministic: the model reads it.
    """
    window = "the 09:23 through 09:28 candles only"
    if prev_df is None or prev_df.empty or level_315 is None or not open_classification.get("available"):
        return {"available": False, "active": False,
                "reason": "no previous session in the candle window"}
    pre = prev_df[prev_df["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM]
    pre = pre if not pre.empty else prev_df
    high, low = float(pre["high"].max()), float(pre["low"].min())
    if high <= low:
        return {"available": False, "active": False,
                "reason": "yesterday's range is empty"}
    position = round((level_315 - low) / (high - low), 3)
    low_time = pre["timestamp"].iloc[int(np.argmin(pre["low"].to_numpy()))].time()
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    if low_time > RETRACE_FADE_LOW_BY:
        reason = "yesterday's low came after 11:00"
    elif not RETRACE_FADE_MIN_POSITION <= position <= RETRACE_FADE_MAX_POSITION:
        reason = "yesterday's 3:15 level did not close in the middle (0.35-0.65) of its range"
    elif verdict not in ("FLAT", "GAP_DOWN"):
        reason = f"today's open is {verdict}, not FLAT or GAP_DOWN"
    elif last_time < RETRACE_FADE_FIRST_CANDLE:
        reason = "not yet: the window opens with the 09:23 candle"
    elif last_time > RETRACE_FADE_LAST_CANDLE:
        reason = "expired: the window closes with the 09:28 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "yesterday_low_time": low_time.strftime("%H:%M"),
        "yesterday_close_position": position,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6l: while active (and not on NIFTY's expiry day), a SHORT on the ordinary "
            "pattern + confirmation gets one more reason. A notch, not a trigger."
        ),
    }


def _selling_day_fade(
    dates: list[Any],
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    up_run: dict[str, Any],
    opening_follow: dict[str, Any] | None,
) -> dict[str, Any]:
    """v6m: after a one-way selling day, does a FLAT open lean short at 09:16-09:27?

    Worked example (17 Dec 2026): 16 Dec's 3:15 level fell 0.99% and closed at 0.03
    of its range. 17 Dec opened FLAT (-0.23%), so the block read active for the
    09:16 through 09:27 candles. It reads yesterday's change from `up_run` and the
    close position from v6c's prior-session read, so all three blocks agree.
    Deterministic: the model reads it, it does not re-derive it.

    Counter-example (28 Dec 2026): 24 Dec fell 0.63% and closed at 0.08 of its range
    and 28 Dec opened FLAT, but four calendar days lay between them, so the block is
    off. It read active that day, before the narrowing, and the short hit the max loss.
    """
    window = "the 09:16 through 09:27 candles only"
    prior = (opening_follow or {}).get("prior_session") or {}
    position = prior.get("close_position_in_range")
    if (
        len(dates) < 2 or not up_run.get("available")
        or not open_classification.get("available") or position is None
    ):
        return {"available": False, "active": False,
                "reason": "no previous session (or no up-run read) to measure against"}
    gap_days = (dates[-1] - dates[-2]).days
    change = cast(float, up_run.get("yesterday_change_pct"))
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    if gap_days >= SELLING_DAY_FADE_BREAK_DAYS:
        reason = f"{gap_days} calendar days since the last session: v6m needs an ordinary next day"
    elif change > SELLING_DAY_FADE_MAX_CHANGE_PCT:
        reason = f"yesterday's 3:15 level changed {change:+.2f}%, not a fall of 0.5% or more"
    elif position > SELLING_DAY_FADE_MAX_POSITION:
        reason = "yesterday's 3:15 level did not close in the bottom third of its range"
    elif verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif last_time < SELLING_DAY_FADE_FIRST_CANDLE:
        reason = "not yet: the window opens with the 09:16 candle"
    elif last_time > SELLING_DAY_FADE_LAST_CANDLE:
        reason = "expired: the window closes with the 09:27 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "calendar_days_since_previous_session": gap_days,
        "yesterday_change_pct": change,
        "yesterday_close_position": position,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6m: while active, a SHORT on a CONFIRMED pattern + confirmation gets one "
            "more reason. A notch, not a trigger: it creates no entry and no long."
        ),
    }


def _opening_rejection(
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
) -> dict[str, Any]:
    """v6n: did a FLAT or GAP_UP open print a red first candle of 0.3% or more?

    Worked example (18 Dec 2026): NIFTY opened FLAT (+0.27%) at 25,709.60 and its
    09:15 candle closed at 25,589.00, a body of -0.47%. The block read active for
    the 09:16 through 09:19 candles; the short at the 09:16 candle's close was
    paid. Only the first candle's own open and close are read, so the block cannot
    drift from the open verdict. Deterministic: the model reads it.
    """
    window = "the 09:16 through 09:19 candles only"
    if not open_classification.get("available") or today_df.empty:
        return {"available": False, "active": False,
                "reason": "no open verdict to measure against"}
    first = today_df.iloc[0]
    if first["timestamp"].time() != SESSION_FIRST_CANDLE:
        return {"available": False, "active": False,
                "reason": "today's first candle is not the 09:15 candle"}
    first_open, first_close = float(first["open"]), float(first["close"])
    if first_open <= 0:
        return {"available": False, "active": False,
                "reason": "today's first candle has no usable open"}
    body_pct = round((first_close / first_open - 1) * 100, 3)
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    if verdict not in ("FLAT", "GAP_UP"):
        reason = f"today's open is {verdict}, not FLAT or GAP_UP"
    elif body_pct > OPENING_REJECTION_MAX_BODY_PCT:
        reason = f"the first candle's body was {body_pct:+.2f}%, not a fall of 0.3% or more"
    elif last_time < OPENING_REJECTION_FIRST_CANDLE:
        reason = "not yet: the window opens with the 09:16 candle"
    elif last_time > OPENING_REJECTION_LAST_CANDLE:
        reason = "expired: the window closes with the 09:19 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "first_candle_body_pct": body_pct,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6n: while active, a SHORT on a CONFIRMED pattern + confirmation gets one "
            "more reason. A notch, not a trigger: it creates no entry and no long."
        ),
    }


def _covers_today(block: dict[str, Any]) -> bool:
    """Is today in this measured block's scope, whatever the minute?

    v6k, v6l, v6m and v6o check their window LAST, so a "not yet" or "expired" reason
    means every other condition was met.
    """
    return bool(block["active"]) or str(block.get("reason")).startswith(("not yet", "expired"))


def _straight_run(
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    short_leans: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """v6r: has a FLAT or GAP_UP open run straight up by the 09:22 candle?

    Worked example (30 Dec 2026): NIFTY gapped up 0.58% to 25,322.30 and its 09:22
    candle closed 0.46% higher, with no candle more than 0.18% below the high before
    it. The block read active for the 09:22 through 09:29 candles. The run is judged
    once, on the candles up to 09:22, so a later pullback does not switch it off.
    `short_leans` holds the v6k, v6l, v6m and v6o blocks. When one of them covers
    today's open it leans SHORT and governs the whole morning, so this block stays
    off. Deterministic: the model reads it.
    """
    window = "the 09:22 through 09:29 candles only"
    if not open_classification.get("available") or today_df.empty:
        return {"available": False, "active": False,
                "reason": "no open verdict to measure against"}
    first_open = float(today_df["open"].iloc[0])
    if today_df["timestamp"].iloc[0].time() != SESSION_FIRST_CANDLE or first_open <= 0:
        return {"available": False, "active": False,
                "reason": "today's first candle is not a usable 09:15 candle"}
    run = today_df[today_df["timestamp"].dt.time <= STRAIGHT_RUN_FIRST_CANDLE]
    rise_pct = round((float(run["close"].iloc[-1]) / first_open - 1) * 100, 3)
    # The first candle is left out: its low usually comes before its high.
    falls = (run["high"].cummax() - run["low"]).iloc[1:]
    pullback_pct = round(float(falls.max()) / first_open * 100, 3) if len(falls) else 0.0
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    governing = [name for name, block in short_leans.items() if _covers_today(block)]
    if verdict not in ("FLAT", "GAP_UP"):
        reason = f"today's open is {verdict}, not FLAT or GAP_UP"
    elif governing:
        reason = f"{governing[0]} covers this open and leans short: it governs"
    elif last_time < STRAIGHT_RUN_FIRST_CANDLE:
        reason = "not yet: the run is judged on the 09:22 candle"
    elif rise_pct < STRAIGHT_RUN_MIN_RISE_PCT:
        reason = f"NIFTY stood {rise_pct:+.2f}% from its open at 09:22, not up 0.25% or more"
    elif pullback_pct > STRAIGHT_RUN_MAX_PULLBACK_PCT:
        reason = f"a candle fell {pullback_pct:.2f}% below the run's high by 09:22: not a straight run"
    elif last_time > STRAIGHT_RUN_LAST_CANDLE:
        reason = "expired: the window closes with the 09:29 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "rise_from_open_pct": rise_pct,
        "max_pullback_pct": pullback_pct,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6r: while active (and not on NIFTY's expiry day), a LONG on a CONFIRMED "
            "pattern + confirmation gets one more reason. A notch, not a trigger."
        ),
    }


def _gap_day_fade(
    prev_df: pd.DataFrame | None,
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    up_run: dict[str, Any],
    selling_day_fade: dict[str, Any],
) -> dict[str, Any]:
    """v6s: did yesterday's gap-up sell off and close with almost no bounce?

    Counter-example (30 Dec 2026): NIFTY gapped up 0.58% and fell 1.84% from its high,
    but it rose 122 of those 469 points from 15:01 to the close. That bounce is 26% of
    the fall, so a FLAT open on 31 Dec does not read active. At 3:15 only 7% had come
    back, which is why the bounce runs to the last candle and not to the 3:15 level.
    On v6m's days the block stays off, so the two never lean on the same session.
    Deterministic: the model reads it, it does not re-derive it.
    """
    window = "the 09:30 through 09:37 candles only"
    if (
        prev_df is None or prev_df.empty
        or not open_classification.get("available") or not up_run.get("available")
    ):
        return {"available": False, "active": False,
                "reason": "no previous session (or no up-run read) to measure against"}
    session = prev_df[prev_df["timestamp"].dt.time < GAP_DAY_FADE_SESSION_END]
    pre = session[session["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM]
    closing = session[session["timestamp"].dt.time >= GAP_DAY_FADE_BOUNCE_FROM]
    if pre.empty or closing.empty:
        return {"available": False, "active": False,
                "reason": "yesterday's morning or closing candles are missing"}
    high_at = int(np.argmax(pre["high"].to_numpy()))
    high = float(pre["high"].iloc[high_at])
    fall = high - float(session["low"].iloc[high_at:].min())
    if fall <= 0:
        return {"available": False, "active": False, "reason": "yesterday's range is empty"}
    gap_pct = round((float(session["open"].iloc[0]) / up_run["level_before_yesterday"] - 1) * 100, 3)
    fall_pct = round(fall / high * 100, 3)
    bounce = round((float(session["close"].iloc[-1]) - float(closing["low"].min())) / fall, 3)
    change = cast(float, up_run.get("yesterday_change_pct"))
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    if gap_pct < GAP_DAY_FADE_MIN_GAP_PCT:
        reason = f"yesterday opened {gap_pct:+.2f}% from the level before it, not up 0.3% or more"
    elif change >= 0:
        reason = f"yesterday's 3:15 level changed {change:+.2f}%, not a fall"
    elif fall_pct < GAP_DAY_FADE_MIN_FALL_PCT:
        reason = f"yesterday fell {fall_pct:.2f}% from its high, not 1% or more"
    elif bounce > GAP_DAY_FADE_MAX_BOUNCE_SHARE:
        reason = f"yesterday bounced {bounce:.0%} of its fall by the close, more than 15%"
    elif verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif _covers_today(selling_day_fade):
        reason = "v6m covers this open: its short loses by 09:30, so v6s stays off"
    elif last_time < GAP_DAY_FADE_FIRST_CANDLE:
        reason = "not yet: the window opens with the 09:30 candle"
    elif last_time > GAP_DAY_FADE_LAST_CANDLE:
        reason = "expired: the window closes with the 09:37 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "yesterday_gap_pct": gap_pct,
        "yesterday_change_pct": change,
        "yesterday_fall_pct": fall_pct,
        "closing_bounce_share": bounce,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6s: while active, a SHORT on a CONFIRMED pattern + confirmation gets one "
            "more reason. A notch, not a trigger: it creates no entry and no long."
        ),
    }


def _level_sweep(
    level_315: float | None,
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    up_run: dict[str, Any],
    opposing: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """v6u: has price just swept the stops behind yesterday's 3:15 level?

    After an UP day a FLAT open above the level that then closes below it has taken the
    buyers' stops, and the block leans LONG. After a DOWN day a FLAT open below the level
    that then closes 0.1% above it has taken the sellers' stops, and it leans SHORT.

    Worked example: the level is 25,000 after an up day and today opens at 25,040. The
    09:21 candle is the first to close below 25,000, so the block reads active, LONG, on
    the 09:21, 09:22 and 09:23 candles. A second dip later in the morning does not count.

    `opposing` names, per direction, the blocks that lean the other way; while one of
    them is active it governs. Deterministic: the model reads it, it does not re-derive it.
    """
    window = "the sweep candle and the next two, for a sweep from 09:16 to 09:59"
    if level_315 is None or not open_classification.get("available") or not up_run.get("available"):
        return {"available": False, "active": False,
                "reason": "no previous session (or no up-run read) to measure against"}
    if today_df["timestamp"].iloc[0].time() != SESSION_FIRST_CANDLE:
        return {"available": False, "active": False,
                "reason": "today's first candle is not the 09:15 candle"}
    change = cast(float, up_run.get("yesterday_change_pct"))
    gap_pct = cast(float, open_classification.get("gap_pct"))
    verdict = open_classification.get("verdict")
    direction: str | None = None
    if change > 0 and gap_pct >= LEVEL_SWEEP_MIN_OPEN_GAP_PCT:
        direction = "LONG"
    elif change < 0 and gap_pct <= -LEVEL_SWEEP_MIN_OPEN_GAP_PCT:
        direction = "SHORT"

    sweep_at: int | None = None
    times = today_df["timestamp"].dt.time
    if direction is not None:
        closes = today_df["close"]
        swept = (
            closes < level_315 if direction == "LONG"
            else closes >= level_315 * (1 + LEVEL_SWEEP_SHORT_BEYOND_PCT / 100)
        ) & (times <= LEVEL_SWEEP_LAST_CANDLE)
        sweep_at = int(np.argmax(swept.to_numpy())) if swept.any() else None
    since = len(today_df) - 1 - sweep_at if sweep_at is not None else None
    against = [
        name for name, block in opposing.get(direction or "", {}).items() if block["active"]
    ]
    if verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif direction is None:
        reason = "today did not open on the side of the level that yesterday moved to"
    elif sweep_at is None:
        reason = (
            "no sweep by 09:59" if times.iloc[-1] > LEVEL_SWEEP_LAST_CANDLE
            else "not yet: no candle has closed past the level"
        )
    elif sweep_at == 0:
        reason = "the first candle already closed past the level: that is not a later sweep"
    elif cast(int, since) >= LEVEL_SWEEP_ENTRY_CANDLES:
        reason = f"expired: {since} candles since the sweep, and the edge lasts three"
    elif against:
        reason = f"{against[0]} is active and leans the other way: it governs"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "direction": direction,
        "level": round(level_315, 2),
        "sweep_time": times.iloc[sweep_at].strftime("%H:%M") if sweep_at is not None else None,
        "candles_since_sweep": since,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6u: while active (and not on NIFTY's expiry day), a trade in `direction` on a "
            "CONFIRMED pattern + confirmation gets one more reason. A notch, not a trigger."
        ),
    }


def _late_high_follow(
    dates: list[Any],
    prev_df: pd.DataFrame | None,
    level_315: float | None,
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    up_run: dict[str, Any],
) -> dict[str, Any]:
    """v6t: was yesterday the first strong up day after a fall, with its high near the close?

    Worked example (31 Dec 2026): the 3:15 level rose 0.73% to 25,243.00 after two
    falling days, the high came at 15:13 and the level sat at 0.96 of the range. A FLAT
    open on 1 Jan ABOVE 25,243.00 would have read active from the 09:24 through the 09:29
    candle; it opened below, at 25,206.30, so the block is off. A high made before 14:30
    is a different day: the buying had already stopped, and there the long lost.
    Deterministic: the model reads it, it does not re-derive it.
    """
    window = "the 09:24 through 09:29 candles only"
    if (
        prev_df is None or prev_df.empty or level_315 is None
        or not open_classification.get("available") or not up_run.get("available")
    ):
        return {"available": False, "active": False,
                "reason": "no previous session (or no up-run read) to measure against"}
    # The closing-auction prints from 15:15 on are left out, as in v6o.
    pre = prev_df[prev_df["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM]
    pre = pre if not pre.empty else prev_df
    high, low = float(pre["high"].max()), float(pre["low"].min())
    if high <= low:
        return {"available": False, "active": False, "reason": "yesterday's range is empty"}
    position = round((level_315 - low) / (high - low), 3)
    high_time = pre["timestamp"].iloc[int(np.argmax(pre["high"].to_numpy()))].time()
    gap_days = (dates[-1] - dates[-2]).days
    change = cast(float, up_run.get("yesterday_change_pct"))
    up_days = up_run.get("straight_up_days")
    gap_points = cast(float, open_classification.get("gap_points"))
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    if gap_days >= WEEKEND_FADE_MIN_GAP_DAYS:
        reason = f"{gap_days} calendar days since the last session: v6t needs an ordinary next day"
    elif change < LATE_HIGH_FOLLOW_MIN_RISE_PCT:
        reason = f"yesterday's 3:15 level changed {change:+.2f}%, not a rise of 0.5% or more"
    elif up_days != 1:
        reason = f"{up_days} straight up days: v6t needs the first one after a fall"
    elif up_run.get("at_least"):
        reason = "the fall before yesterday is not in view, so the up run may be longer"
    elif position < LATE_HIGH_FOLLOW_MIN_POSITION:
        reason = "yesterday's 3:15 level did not close in the top third of its range"
    elif high_time < LATE_HIGH_FOLLOW_HIGH_FROM:
        reason = f"yesterday's high came at {high_time:%H:%M}, before 14:30"
    elif verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif gap_points <= 0:
        reason = "today opened at or below yesterday's 3:15 level"
    elif last_time < LATE_HIGH_FOLLOW_FIRST_CANDLE:
        reason = "not yet: the window opens with the 09:24 candle"
    elif last_time > LATE_HIGH_FOLLOW_LAST_CANDLE:
        reason = "expired: the window closes with the 09:29 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "yesterday_change_pct": change,
        "straight_up_days": up_days,
        "yesterday_high_time": high_time.strftime("%H:%M"),
        "yesterday_close_position": position,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6t: while active (and not on NIFTY's expiry day), a LONG on a CONFIRMED "
            "pattern + confirmation gets one more reason. A notch, not a trigger."
        ),
    }


def _late_low_fade(
    prev_df: pd.DataFrame | None,
    level_315: float | None,
    open_classification: dict[str, Any],
    today_df: pd.DataFrame,
    up_run: dict[str, Any],
) -> dict[str, Any]:
    """v6o: did a down day recover from a late low, and did today open at or below it?

    Worked example (22 Dec 2026): the 3:15 level fell 0.43% to 25,433.15, the low
    came at 12:41 and the level sat at 0.51 of the range. A FLAT open on 23 Dec at or
    below 25,433.15 reads active from the 09:19 through the 09:28 candle; a FLAT open
    above it never does. Yesterday's change comes from `up_run`, so this block and
    v6e's cannot disagree. Deterministic: the model reads it, it does not re-derive it.
    """
    window = "the 09:19 through 09:28 candles only"
    if (
        prev_df is None or prev_df.empty or level_315 is None
        or not open_classification.get("available") or not up_run.get("available")
    ):
        return {"available": False, "active": False,
                "reason": "no previous session (or no up-run read) to measure against"}
    # The closing-auction prints from 15:15 on are left out, as in v6l.
    pre = prev_df[prev_df["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM]
    pre = pre if not pre.empty else prev_df
    high, low = float(pre["high"].max()), float(pre["low"].min())
    if high <= low:
        return {"available": False, "active": False,
                "reason": "yesterday's range is empty"}
    position = round((level_315 - low) / (high - low), 3)
    low_time = pre["timestamp"].iloc[int(np.argmin(pre["low"].to_numpy()))].time()
    change = cast(float, up_run.get("yesterday_change_pct"))
    gap_points = cast(float, open_classification.get("gap_points"))
    verdict = open_classification.get("verdict")
    last_time = today_df["timestamp"].iloc[-1].time()
    if change >= 0:
        reason = f"yesterday's 3:15 level changed {change:+.2f}%, not a fall"
    elif low_time <= LATE_LOW_FADE_LOW_AFTER:
        reason = "yesterday's low came by 11:00 (v6l's case, not this one)"
    elif not LATE_LOW_FADE_MIN_POSITION <= position <= LATE_LOW_FADE_MAX_POSITION:
        reason = "yesterday's 3:15 level did not close in the middle (0.35-0.65) of its range"
    elif verdict != "FLAT":
        reason = f"today's open is {verdict}, not FLAT"
    elif gap_points > 0:
        reason = "today opened above yesterday's 3:15 level"
    elif last_time < LATE_LOW_FADE_FIRST_CANDLE:
        reason = "not yet: the window opens with the 09:19 candle"
    elif last_time > LATE_LOW_FADE_LAST_CANDLE:
        reason = "expired: the window closes with the 09:28 candle"
    else:
        reason = None
    return {
        "available": True,
        "active": reason is None,
        "yesterday_change_pct": change,
        "yesterday_low_time": low_time.strftime("%H:%M"),
        "yesterday_close_position": position,
        "open_gap_points": gap_points,
        "open_verdict": verdict,
        "window": window,
        "reason": reason,
        "note": (
            "v6o: while active, a SHORT on a CONFIRMED pattern + confirmation gets one "
            "more reason. A notch, not a trigger: it creates no entry and no long."
        ),
    }


def pivot_and_levels(
    candles: pd.DataFrame,
    cfg: SLHuntingIndicatorConfig | None = None,
    *,
    include_opening_follow: bool = True,
    include_up_run: bool = True,
    up_run_history: Sequence[tuple[Any, float]] | None = None,
) -> dict[str, Any]:
    """Compute the day pivot, previous-day OHLC, today's levels and psych levels.

    Splits the intraday frame by calendar date: the latest date is "today", the
    date before it is the "previous day". Pivot = (prevHigh + prevLow + prevClose)/3.
    Psychological levels are the round numbers (``psych_step`` grid) nearest the
    current price. Distances are reported in points and percent so the agent can
    judge "near a level".
    """
    cfg = cfg or SLHuntingIndicatorConfig()
    df = prepare_candles(candles)
    if df.empty:
        return {"available": False, "reason": "no candles"}

    df = df.assign(_date=df["timestamp"].dt.date)
    dates = list(dict.fromkeys(df["_date"].tolist()))  # unique, order-preserving
    today = dates[-1]
    today_df = df[df["_date"] == today]
    last_price = float(today_df["close"].iloc[-1])

    prev_day: dict[str, Any] | None = None
    pivot: float | None = None
    level_315: float | None = None
    prev_df: pd.DataFrame | None = None
    if len(dates) >= 2:
        prev = dates[-2]
        prev_df = df[df["_date"] == prev]
        ph, pl, pc, po = (
            float(prev_df["high"].max()),
            float(prev_df["low"].min()),
            float(prev_df["close"].iloc[-1]),
            float(prev_df["open"].iloc[0]),
        )
        prev_day = {"open": round(po, 2), "high": round(ph, 2), "low": round(pl, 2), "close": round(pc, 2)}
        pivot = round((ph + pl + pc) / 3.0, 2)
        # SLH-023: the open is compared with the 3:15 level -- the close of the
        # prior session's last bar BEFORE the settlement prints -- not with its
        # last bar, which is the 15:29 closing-auction print. Measured over five
        # years, the two references disagree on the verdict in 5.6% of sessions.
        # A session with no bar before 15:15 falls back to its last bar.
        pre_settlement = prev_df[prev_df["timestamp"].dt.time < SETTLEMENT_PRINTS_FROM]
        level_315 = float((pre_settlement if not pre_settlement.empty else prev_df)["close"].iloc[-1])

    first = today_df.iloc[0]
    # v6j: the 09:15-09:29 range, or None until the 09:30 bar has printed.
    bar_times = today_df["timestamp"].dt.time
    range_df = today_df[(bar_times >= OPENING_RANGE_START) & (bar_times < OPENING_RANGE_END)]
    range_complete = bool((bar_times >= OPENING_RANGE_END).any()) and not range_df.empty
    today_levels = {
        "open": round(float(today_df["open"].iloc[0]), 2),
        "high": round(float(today_df["high"].max()), 2),
        "low": round(float(today_df["low"].min()), 2),
        "last": round(last_price, 2),
        "first_candle_high": round(float(first.high), 2),
        "first_candle_low": round(float(first.low), 2),
        "first_candle_time": str(first.timestamp),
        "opening_range_high": round(float(range_df["high"].max()), 2) if range_complete else None,
        "opening_range_low": round(float(range_df["low"].min()), 2) if range_complete else None,
    }

    # Psychological round-number levels around current price.
    step = cfg.psych_step
    base = round(last_price / step) * step
    psych = sorted(
        {round(base + k * step, 2) for k in range(-cfg.psych_window, cfg.psych_window + 1)}
    )

    def _dist(level: float | None) -> dict[str, Any] | None:
        if level is None:
            return None
        pts = round(last_price - level, 2)
        return {"level": round(level, 2), "points_away": pts, "pct_away": round(100.0 * pts / max(level, 1e-9), 3)}

    # SLH-017: classify the open HERE rather than leaving the model to derive
    # it. This one word selects the branch of a conditional pre-open plan, and
    # three sessions in this book were decided by getting it wrong (31 Aug,
    # 01 Sep, 16 Sep) -- on 16 Sep the model computed "+82pts (0.36%)"
    # correctly, called it a gap-up anyway, and took four losing longs. The
    # arithmetic and the threshold are mechanical, so they belong in code; what
    # the classification MEANS is still the model's to reason about.
    if prev_day is None or level_315 is None:
        open_classification: dict[str, Any] = {
            "available": False,
            "verdict": None,
            "reason": "no previous session in the candle window to measure against",
        }
    else:
        today_open = float(cast(float, today_levels["open"]))
        gap_points = round(today_open - level_315, 2)
        gap_pct = round(100.0 * gap_points / max(abs(level_315), 1e-9), 3)
        if abs(gap_pct) >= GAP_CLASSIFICATION_THRESHOLD_PCT:
            verdict = "GAP_UP" if gap_points > 0 else "GAP_DOWN"
        else:
            verdict = "FLAT"
        open_classification = {
            "available": True,
            "reference_level": round(level_315, 2),
            "today_open": round(today_open, 2),
            "gap_points": gap_points,
            "gap_pct": gap_pct,
            "threshold_pct": GAP_CLASSIFICATION_THRESHOLD_PCT,
            "verdict": verdict,
            # v4u / SLH-023: the 3:15 level, deliberately not the 15:29 auction
            # bar or the official 15:30 close -- those carry settlement prints no
            # crowd traded around, and positioning is the only thing this
            # classification is trying to read.
            "reference": (
                "previous session's 3:15 level (the close of its last bar before 15:15), "
                "not the 15:29 closing-auction print or the official 15:30 close"
            ),
            "note": (
                "This verdict selects the branch of a conditional pre-open plan. "
                "It is measured, not estimated -- do not re-derive it. Below the "
                "threshold the open is FLAT whatever the sign, because a move too "
                "small to act before the crowd can decide has recruited nobody."
            ),
        }

    opening_follow = (
        _opening_follow(prev_df, level_315, open_classification, today_df, cfg)
        if include_opening_follow else None
    )
    up_run = (
        _up_run(df, dates, open_classification, today_df, prev_day, up_run_history)
        if include_up_run else None
    )
    # The four measured blocks that lean SHORT, built first because v6r reads them.
    short_leans = {} if up_run is None else {
        "weekend_fade": _weekend_fade(dates, open_classification, today_df, up_run, opening_follow),
        "retrace_fade": _retrace_fade(prev_df, level_315, open_classification, today_df),
        "selling_day_fade": _selling_day_fade(dates, open_classification, today_df, up_run, opening_follow),
        "late_low_fade": _late_low_fade(prev_df, level_315, open_classification, today_df, up_run),
    }
    opening_rejection = _opening_rejection(open_classification, today_df)
    straight_run = _straight_run(open_classification, today_df, short_leans)
    return {
        "available": True,
        "last_price": round(last_price, 2),
        "pivot": pivot,
        "previous_day_ohlc": prev_day,
        "previous_close": prev_day["close"] if prev_day else None,
        "open_classification": open_classification,
        "today": today_levels,
        "psych_levels": psych,
        "psych_step": step,
        "distance_to": {
            "pivot": _dist(pivot),
            "previous_close": _dist(prev_day["close"]) if prev_day else None,
            "previous_high": _dist(prev_day["high"]) if prev_day else None,
            "previous_low": _dist(prev_day["low"]) if prev_day else None,
            "today_open": _dist(cast(float, today_levels["open"])),
            "nearest_psych": _dist(min(psych, key=lambda p: abs(p - last_price))) if psych else None,
        },
        "note": (
            "Above pivot = buyers' market; below = sellers'. A WICK at a level = "
            "trap/reversal; a clean BREAK = continuation."
        ),
    } | (
        # v6c: NIFTY's payload only -- the rule was measured on NIFTY, so BankNIFTY's
        # levels leave it out rather than show a second, unmeasured window.
        {"opening_follow": opening_follow} if opening_follow is not None else {}
    ) | (
        # v6e: NIFTY's payload only, for the same reason as v6c -- measured on NIFTY.
        {"up_run": up_run} if up_run is not None else {}
    ) | (
        # v6k: NIFTY's payload only; it reads v6c's prior shape and v6e's run.
        {"weekend_fade": short_leans["weekend_fade"]} if up_run is not None else {}
    ) | (
        # v6l: NIFTY's payload only (the same flag as v6e and v6k marks it).
        {"retrace_fade": short_leans["retrace_fade"]} if up_run is not None else {}
    ) | (
        # v6m: NIFTY's payload only; it reads v6e's change and v6c's close position.
        {"selling_day_fade": short_leans["selling_day_fade"]} if up_run is not None else {}
    ) | (
        # v6n: NIFTY's payload only; it reads the open verdict and the 09:15 candle.
        {"opening_rejection": opening_rejection} if up_run is not None else {}
    ) | (
        # v6o: NIFTY's payload only; it reads v6e's change and yesterday's late low.
        {"late_low_fade": short_leans["late_low_fade"]} if up_run is not None else {}
    ) | (
        # v6r: NIFTY's payload only; it steps aside for the four short leans above.
        {"straight_run": straight_run} if up_run is not None else {}
    ) | (
        # v6s: NIFTY's payload only; it reads yesterday's gap, fall and closing bounce.
        {"gap_day_fade": _gap_day_fade(
            prev_df, open_classification, today_df, up_run, short_leans["selling_day_fade"])}
        if up_run is not None else {}
    ) | (
        # v6t: NIFTY's payload only; it reads v6e's run and yesterday's high time.
        {"late_high_follow": _late_high_follow(
            dates, prev_df, level_315, open_classification, today_df, up_run)}
        if up_run is not None else {}
    ) | (
        # v6u: NIFTY's payload only; it steps aside while an opposing block is active.
        {"level_sweep": _level_sweep(level_315, open_classification, today_df, up_run, {
            "LONG": {**short_leans, "opening_rejection": opening_rejection},
            "SHORT": {"straight_run": straight_run},
        })}
        if up_run is not None else {}
    )


# ---------------------------------------------------------------------------
# Swings (used by fibo + structure)
# ---------------------------------------------------------------------------

def _swings(df: pd.DataFrame, cfg: SLHuntingIndicatorConfig) -> list[dict[str, Any]]:
    """Return "fractal" swing highs/lows in the recent window (oldest → newest).

    Beginner note: a swing HIGH is a candle that is taller than its neighbours — its
    high is the highest within ``swing_left`` bars to its left and ``swing_right`` to
    its right (a local peak). A swing LOW is the opposite (a local trough/valley).
    These peaks and troughs are the skeleton the fibo + structure tools build on.
    We only look at the last ``swing_lookback`` bars to stay "recent".
    """
    window = df.tail(cfg.swing_lookback).reset_index(drop=True)
    n = len(window)
    left, right = cfg.swing_left, cfg.swing_right
    swings: list[dict[str, Any]] = []
    # Skip the first ``left`` and last ``right`` bars — they don't have enough
    # neighbours on both sides to be confirmed as a peak/trough.
    for i in range(left, n - right):
        hi = float(window.high.iloc[i])
        lo = float(window.low.iloc[i])
        # Peak/trough test: compare candle i against every neighbour in the window
        # [i-left .. i+right] (excluding itself). >= / <= so flat ties still qualify.
        is_high = all(hi >= float(window.high.iloc[j]) for j in range(i - left, i + right + 1) if j != i)
        is_low = all(lo <= float(window.low.iloc[j]) for j in range(i - left, i + right + 1) if j != i)
        if is_high:
            swings.append({"kind": "high", "price": round(hi, 2),
                           "time": str(window.timestamp.iloc[i]), "bars_ago": n - 1 - i})
        elif is_low:
            swings.append({"kind": "low", "price": round(lo, 2),
                           "time": str(window.timestamp.iloc[i]), "bars_ago": n - 1 - i})
    return swings


# ---------------------------------------------------------------------------
# Fibonacci
# ---------------------------------------------------------------------------

def fibo_levels(
    candles: pd.DataFrame,
    cfg: SLHuntingIndicatorConfig | None = None,
) -> dict[str, Any]:
    """Compute fibo retracement/extension off the most recent significant swing.

    Uses the latest swing high and latest swing low in the window to define the
    impulse (direction = whichever of the two is more recent is the END of the
    move). Reports 50/61/78 retracements, 161/261 extensions, and where the
    current price sits relative to them.
    """
    cfg = cfg or SLHuntingIndicatorConfig()
    df = prepare_candles(candles)
    if len(df) < (cfg.swing_left + cfg.swing_right + 2):
        return {"available": False, "reason": "not enough candles"}

    swings = _swings(df, cfg)
    highs = [s for s in swings if s["kind"] == "high"]
    lows = [s for s in swings if s["kind"] == "low"]
    if not highs or not lows:
        return {"available": False, "reason": "no clear swing high/low"}

    last_high = min(highs, key=lambda s: s["bars_ago"])
    last_low = min(lows, key=lambda s: s["bars_ago"])
    hi, lo = last_high["price"], last_low["price"]
    if hi <= lo:
        return {"available": False, "reason": "degenerate swing"}

    # Direction: if the high is more recent than the low → up-swing (low→high), so
    # retracements pull DOWN from the high. Else down-swing (high→low), retraces UP.
    up_swing = last_high["bars_ago"] <= last_low["bars_ago"]
    span = hi - lo
    last_price = round(float(df["close"].iloc[-1]), 2)

    # Truncate (not round) so the labels read the method's vocabulary exactly:
    # 0.618 -> "61%", 0.786 -> "78%", 1.618 -> "161%", 2.618 -> "261%".
    retr: dict[str, float] = {}
    for r in _RETRACEMENTS:
        level = hi - span * r if up_swing else lo + span * r
        retr[f"{int(r * 100)}%"] = round(level, 2)
    ext: dict[str, float] = {}
    for e in _EXTENSIONS:
        level = lo + span * e if up_swing else hi - span * e
        ext[f"{int(e * 100)}%"] = round(level, 2)

    # Which retracement band is price nearest to right now?
    nearest = min(retr.items(), key=lambda kv: abs(kv[1] - last_price))
    return {
        "available": True,
        "swing_direction": "up" if up_swing else "down",
        "swing_high": hi,
        "swing_low": lo,
        "last_price": last_price,
        "retracements": retr,
        "extensions": ext,
        "nearest_retracement": {
            "level_name": nearest[0],
            "price": nearest[1],
            "points_away": round(last_price - nearest[1], 2),
        },
        "note": (
            "Only 50/61/78 are valid reversal zones (need pattern + confirmation); "
            "161/261 are targets. 78% is the deepest valid zone."
        ),
    }


# ---------------------------------------------------------------------------
# Candlestick patterns + confirmation
# ---------------------------------------------------------------------------

def _confirmation(
    df: pd.DataFrame, pattern_idx: int, direction: str, pattern_high: float, pattern_low: float,
    cfg: SLHuntingIndicatorConfig,
) -> dict[str, Any]:
    """Check whether any candle after `pattern_idx` confirms the pattern.

    A bullish confirmation = a later full-body candle that closes ABOVE the
    pattern's high; bearish = closes BELOW the pattern's low. Returns the first
    such candle, plus a `trap` flag if a later candle's wick poked back through the
    pattern (the doc's invalidation rule).
    """
    n = len(df)
    for j in range(pattern_idx + 1, n):
        a = _anatomy(df.iloc[j], cfg)
        if direction == "bullish" and a["close"] > pattern_high and a["is_full_body"] and a["is_bull"]:
            return {
                "confirmed": True, "bars_after": j - pattern_idx,
                "close": a["close"], "time": str(df.timestamp.iloc[j]),
            }
        if direction == "bearish" and a["close"] < pattern_low and a["is_full_body"] and a["is_bear"]:
            return {
                "confirmed": True, "bars_after": j - pattern_idx,
                "close": a["close"], "time": str(df.timestamp.iloc[j]),
            }
    # No confirmation yet — flag a trap if price poked back through after a wick test.
    return {"confirmed": False, "bars_after": None, "close": None, "time": None}


def candle_patterns(
    candles: pd.DataFrame,
    cfg: SLHuntingIndicatorConfig | None = None,
) -> dict[str, Any]:
    """Detect reversal patterns on recent completed candles, each with confirmation.

    Scans the last `pattern_lookback` candles for: hammer / shooting-star / doji
    (long-wick), bullish/bearish engulfing, inside-bar (harami), reversal-bar, and
    morning/evening star. Each detection carries its implied direction, the
    pattern's high/low (for the stop), and whether a confirmation candle has
    already printed beyond it (the method's mandatory rule).
    """
    cfg = cfg or SLHuntingIndicatorConfig()
    # SLH-023: an earlier session's settlement prints are not candles anyone traded.
    df = _drop_prior_settlement_prints(prepare_candles(candles))
    n = len(df)
    if n < 3:
        return {"available": False, "reason": "not enough candles"}

    start = max(2, n - cfg.pattern_lookback)
    found: list[dict[str, Any]] = []

    for i in range(start, n):
        cur = _anatomy(df.iloc[i], cfg)
        prev = _anatomy(df.iloc[i - 1], cfg)
        prev2 = _anatomy(df.iloc[i - 2], cfg)
        bars_ago = n - 1 - i
        p_high, p_low = cur["high"], cur["low"]

        # Bind the loop variables as defaults so the helper is safe even if a
        # future refactor stores it past this iteration (ruff B023).
        def _add(ptype: str, direction: str, hi: float, lo: float, *, i: int = i, bars_ago: int = bars_ago) -> None:
            conf = _confirmation(df, i, direction, hi, lo, cfg)
            found.append({
                "type": ptype,
                "direction": direction,
                "bars_ago": bars_ago,
                "time": str(df.timestamp.iloc[i]),
                "pattern_high": round(hi, 2),
                "pattern_low": round(lo, 2),
                **conf,
            })

        # Hammer / shooting star (long-wick single candle) — direction set by where
        # the confirmation closes, so we record BOTH potential directions' levels but
        # bias by wick side.
        if cur["is_hammer"]:
            _add("hammer", "bullish", p_high, p_low)
        if cur["is_shooting_star"]:
            _add("shooting_star", "bearish", p_high, p_low)
        if cur["is_doji"] and not cur["is_hammer"] and not cur["is_shooting_star"]:
            # A doji at a level can go either way; record as neutral-ish via both checks.
            _add("doji", "bullish", p_high, p_low)
            _add("doji", "bearish", p_high, p_low)

        # Engulfing (2-candle): the current candle's BODY fully swallows the previous
        # candle's body in the OPPOSITE colour. Bullish = a green candle whose body
        # covers a prior red body (close ≥ prev open AND open ≤ prev close); bearish is
        # the mirror. Colour matters here (unlike a hammer). Both bodies must be non-zero.
        if cur["body"] > 0 and prev["body"] > 0:
            bull_engulf = (
                cur["is_bull"] and prev["is_bear"]
                and cur["close"] >= prev["open"] and cur["open"] <= prev["close"]
            )
            bear_engulf = (
                cur["is_bear"] and prev["is_bull"]
                and cur["close"] <= prev["open"] and cur["open"] >= prev["close"]
            )
            if bull_engulf:
                _add("bullish_engulfing", "bullish", max(cur["high"], prev["high"]), min(cur["low"], prev["low"]))
            if bear_engulf:
                _add("bearish_engulfing", "bearish", max(cur["high"], prev["high"]), min(cur["low"], prev["low"]))

        # Inside bar / harami: the current candle sits ENTIRELY inside the previous
        # ("mother") candle's high-low range — a pause/coil. The trade is the breakout
        # of the mother candle, so we record both its high and low as the levels and
        # let the confirmation candle decide which way it actually breaks.
        if cur["high"] <= prev["high"] and cur["low"] >= prev["low"]:
            # Direction = breakout of the mother candle; record both edges.
            _add("inside_bar", "bullish", prev["high"], prev["low"])
            _add("inside_bar", "bearish", prev["high"], prev["low"])

        # Morning / evening star (3-candle reversal): a big candle, then a SMALL-bodied
        # candle (indecision — body ≤ half the first's), then a big candle the other way
        # that closes back past the MIDPOINT of the first. Morning star = down→pause→up
        # (bullish); evening star = up→pause→down (bearish).
        small_middle = prev["body"] <= 0.5 * max(prev2["body"], 1e-9)
        if prev2["is_bear"] and small_middle and cur["is_bull"] and cur["close"] > (prev2["open"] + prev2["close"]) / 2:
            _add("morning_star", "bullish",
                 max(cur["high"], prev["high"], prev2["high"]),
                 min(cur["low"], prev["low"], prev2["low"]))
        if prev2["is_bull"] and small_middle and cur["is_bear"] and cur["close"] < (prev2["open"] + prev2["close"]) / 2:
            _add("evening_star", "bearish",
                 max(cur["high"], prev["high"], prev2["high"]),
                 min(cur["low"], prev["low"], prev2["low"]))

    confirmed = [p for p in found if p.get("confirmed")]
    return {
        "available": True,
        "latest_candle": _anatomy(df.iloc[-1], cfg),
        "patterns": found[-cfg.pattern_lookback:],
        "confirmed_patterns": confirmed[-5:],
        "note": (
            "A tradeable setup needs a pattern AT a level AND a confirmation candle "
            "that already closed beyond it. No confirmation = no trade."
        ),
    }


# ---------------------------------------------------------------------------
# Market structure
# ---------------------------------------------------------------------------

def market_structure(
    candles: pd.DataFrame,
    cfg: SLHuntingIndicatorConfig | None = None,
) -> dict[str, Any]:
    """Report swings, trend, fast/slow read, trendline points, W/M and doubles."""
    cfg = cfg or SLHuntingIndicatorConfig()
    df = prepare_candles(candles)
    if len(df) < (cfg.swing_left + cfg.swing_right + 3):
        return {"available": False, "reason": "not enough candles"}

    swings = _swings(df, cfg)
    highs = [s for s in swings if s["kind"] == "high"]
    lows = [s for s in swings if s["kind"] == "low"]

    # Trend from the last two highs and last two lows.
    trend = "sideways"
    if len(highs) >= 2 and len(lows) >= 2:
        hh = highs[-1]["price"] > highs[-2]["price"]
        hl = lows[-1]["price"] > lows[-2]["price"]
        lh = highs[-1]["price"] < highs[-2]["price"]
        ll = lows[-1]["price"] < lows[-2]["price"]
        if hh and hl:
            trend = "uptrend"
        elif lh and ll:
            trend = "downtrend"

    # Fast vs slow: average body of the most recent third vs the prior portion.
    win = df.tail(cfg.speed_window)
    if len(win) >= 6:
        bodies = (win["close"] - win["open"]).abs().to_numpy()
        third = max(2, len(bodies) // 3)
        recent_avg = float(np.mean(bodies[-third:]))
        prior_avg = float(np.mean(bodies[:-third])) if len(bodies) > third else recent_avg
        ratio = recent_avg / max(prior_avg, 1e-9)
        speed = "accelerating" if ratio > 1.3 else "decelerating" if ratio < 0.7 else "steady"
    else:
        speed = "unknown"

    # Double top / bottom: last two highs (or lows) within tolerance.
    def _double(points: list[dict[str, Any]]) -> dict[str, Any] | None:
        if len(points) < 2:
            return None
        a, b = points[-2]["price"], points[-1]["price"]
        if abs(a - b) <= cfg.double_tolerance_pct / 100.0 * max(a, b):
            return {"price": round((a + b) / 2, 2), "points": [points[-2], points[-1]]}
        return None

    double_top = _double(highs)
    double_bottom = _double(lows)

    # Trendline points: the last few same-kind swings define an ascending/descending
    # line; we surface them so the agent can apply the "3rd point / break" rule.
    asc_line = lows[-4:] if len(lows) >= 2 else []
    desc_line = highs[-4:] if len(highs) >= 2 else []

    return {
        "available": True,
        "trend": trend,
        "speed": speed,
        "recent_swings": swings[-8:],
        "last_swing_high": highs[-1] if highs else None,
        "last_swing_low": lows[-1] if lows else None,
        "ascending_trendline_points": asc_line,
        "descending_trendline_points": desc_line,
        "double_top": double_top,
        "double_bottom": double_bottom,
        "note": (
            "Trade a trendline only on the 3rd touch or a confirmed break (4th+). "
            "For W/M, trade the activation after the neckline break, not the breakout itself."
        ),
    }


# ---------------------------------------------------------------------------
# Cross-index (NIFTY vs BankNIFTY) confirmation
# ---------------------------------------------------------------------------

def index_position(
    candles: pd.DataFrame,
    cfg: SLHuntingIndicatorConfig | None = None,
) -> dict[str, Any]:
    """Classify one index's current position vs its own pivot and key levels.

    Returns a compact read used by `cross_index_signal`: where the last price sits
    relative to the day pivot, the nearest support/resistance among {pivot, prev-day
    H/L, today H/L, prev close, nearest psych}, whether it is *at* support/resistance
    (within a small band), and whether it has recently broken the pivot up/down.
    Heuristic but deterministic — the agent applies the nuance.
    """
    cfg = cfg or SLHuntingIndicatorConfig()
    pl = pivot_and_levels(candles, cfg)
    if not pl.get("available"):
        return {"available": False}
    df = prepare_candles(candles)
    last = float(pl["last_price"])
    band = max(cfg.cross_index_band_pct / 100.0 * last, 1e-6)
    pivot = pl.get("pivot")
    prev = pl.get("previous_day_ohlc") or {}

    levels: list[tuple[str, float]] = []
    if pivot is not None:
        levels.append(("pivot", float(pivot)))
    # Stable levels only (pivot, prev-day OHLC, nearest psych). Today's H/L are
    # excluded — they sit right next to price and would make "at a level" trivial.
    for name, val in (
        ("prev_high", prev.get("high")), ("prev_low", prev.get("low")),
        ("prev_close", pl.get("previous_close")),
    ):
        if val is not None:
            levels.append((name, float(val)))
    psych = pl.get("psych_levels") or []
    if psych:
        levels.append(("psych", float(min(psych, key=lambda p: abs(p - last)))))

    # Split the levels by where they sit vs the current price: anything at/below price
    # could act as support; anything strictly above could act as resistance.
    supports = [(n, v) for n, v in levels if v <= last]
    resistances = [(n, v) for n, v in levels if v > last]
    # "Nearest" support is the HIGHEST support (closest up to price from below) → max();
    # nearest resistance is the LOWEST resistance (closest down to price from above) → min().
    nearest_support = max(supports, key=lambda nv: nv[1]) if supports else None
    nearest_resistance = min(resistances, key=lambda nv: nv[1]) if resistances else None
    # "At" a level = price is within ``band`` (a small % of price) of it — i.e. touching it.
    at_support = bool(nearest_support and (last - nearest_support[1]) <= band)
    at_resistance = bool(nearest_resistance and (nearest_resistance[1] - last) <= band)

    if pivot is None:
        vs_pivot = "unknown"
    elif abs(last - pivot) <= band:
        vs_pivot = "at"
    else:
        vs_pivot = "above" if last > pivot else "below"

    # Detect a FRESH pivot break in the last few bars (not just "opened far from it").
    # Broke DOWN = price is now clearly below the pivot, yet some recent bar still
    # reached up to/above it — i.e. price was at the pivot and then crossed below.
    # Broke UP is the mirror. This is what the SL-hunting "clean break" rule keys on.
    broke_pivot_down = broke_pivot_up = False
    if pivot is not None and len(df) >= 2:
        recent = df.tail(6)
        if last < pivot - band and float(recent["high"].max()) >= pivot:
            broke_pivot_down = True
        if last > pivot + band and float(recent["low"].min()) <= pivot:
            broke_pivot_up = True

    return {
        "available": True,
        "last": round(last, 2),
        "pivot": round(pivot, 2) if pivot is not None else None,
        "vs_pivot": vs_pivot,
        "at_support": at_support,
        "at_resistance": at_resistance,
        "nearest_support": (
            {"name": nearest_support[0], "price": round(nearest_support[1], 2)}
            if nearest_support else None
        ),
        "nearest_resistance": (
            {"name": nearest_resistance[0], "price": round(nearest_resistance[1], 2)}
            if nearest_resistance else None
        ),
        "broke_pivot_down": broke_pivot_down,
        "broke_pivot_up": broke_pivot_up,
    }


def cross_index_signal(
    nifty_df: pd.DataFrame,
    bnf_df: pd.DataFrame | None,
    cfg: SLHuntingIndicatorConfig | None = None,
) -> dict[str, Any]:
    """Compare NIFTY vs BankNIFTY and emit the doc's NF/BNF alignment verdict.

    Faithful to the method's NF/BNF rules (advisory):
    - both at support   -> bias DOWN (operator likely breaks the support / SL-hunt)
    - both breakdown     -> bias UP   (the breakdown reverses)
    - both at resistance -> bias UP;  both breakup -> bias DOWN
    - one breaks, the other holds -> the break likely FAILS; bias toward the holder
    - opposite sides of pivot -> treat pivot as a normal level; WAIT for alignment
    Returns {"available": false, ...} when BankNIFTY data is missing.
    """
    cfg = cfg or SLHuntingIndicatorConfig()
    normalized_nifty = prepare_candles(nifty_df)
    normalized_bnf = prepare_candles(bnf_df) if bnf_df is not None else None
    if (
        normalized_bnf is not None
        and not normalized_nifty.empty
        and not normalized_bnf.empty
        and normalized_nifty["timestamp"].iloc[-1] != normalized_bnf["timestamp"].iloc[-1]
    ):
        return {
            "available": False,
            "reason": "NIFTY and BankNIFTY timestamps are not current/aligned.",
        }
    n = index_position(normalized_nifty, cfg)
    b = index_position(normalized_bnf, cfg) if normalized_bnf is not None else {"available": False}
    if not (n.get("available") and b.get("available")):
        return {
            "available": False,
            "reason": "BankNIFTY data unavailable; judge on NIFTY alone (be more conservative).",
        }

    # Verdict ladder, checked MOST-SPECIFIC first (both-break and both-at-a-level beat
    # the looser "same side of pivot" context). Remember the SL-hunting inversion: both
    # indices agreeing AT a level means that level likely FAILS (so fade it), while a
    # shared clean BREAK tends to reverse. ``bias`` is the suggested NIFTY direction.
    alignment, bias, reason = "neutral", "none", ""
    if n["broke_pivot_down"] and b["broke_pivot_down"]:
        alignment, bias = "both_breakdown", "up"
        reason = "Both indices broke down through pivot -> breakdown reverses; bias UP."
    elif n["broke_pivot_up"] and b["broke_pivot_up"]:
        alignment, bias = "both_breakup", "down"
        reason = "Both indices broke up through pivot -> breakup reverses; bias DOWN."
    elif n["at_support"] and b["at_support"]:
        alignment, bias = "both_at_support", "down"
        reason = "Both indices at support -> support likely fails; bias DOWN."
    elif n["at_resistance"] and b["at_resistance"]:
        alignment, bias = "both_at_resistance", "up"
        reason = "Both indices at resistance -> continuation up; bias UP."
    elif (n["broke_pivot_down"] != b["broke_pivot_down"]) and (n["at_support"] or b["at_support"]):
        holder = "BankNIFTY" if n["broke_pivot_down"] else "NIFTY"
        alignment, bias = "divergence_breakdown", "up"
        reason = (
            f"One index broke down while {holder} held support -> "
            "breakdown likely fails; bias UP toward the holder."
        )
    elif n["vs_pivot"] in ("above", "below") and b["vs_pivot"] in ("above", "below") and n["vs_pivot"] != b["vs_pivot"]:
        alignment, bias = "opposite_sides_of_pivot", "wait"
        reason = (
            "Indices are on opposite sides of their pivots -> "
            "treat pivot as a normal level and WAIT for alignment."
        )
    elif n["vs_pivot"] == b["vs_pivot"] == "above":
        alignment, bias = "both_above_pivot", "up_context"
        reason = "Both above pivot -> buyers' market on both; bullish context."
    elif n["vs_pivot"] == b["vs_pivot"] == "below":
        alignment, bias = "both_below_pivot", "down_context"
        reason = "Both below pivot -> sellers' market on both; bearish context."

    return {
        "available": True,
        "alignment": alignment,
        "bias": bias,
        "reason": reason,
        "nifty": n,
        "bank_nifty": b,
        "note": (
            "Advisory: weigh with the NIFTY setup. 'wait' = require alignment; "
            "if this disagrees with your NIFTY read, prefer HOLD."
        ),
    }
