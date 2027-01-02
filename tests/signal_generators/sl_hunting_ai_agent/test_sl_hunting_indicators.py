"""Tests for the deterministic SL-Hunting detectors."""

from __future__ import annotations

import pandas as pd
from sl_hunting_indicators import (
    candle_patterns,
    fibo_levels,
    market_structure,
    pivot_and_levels,
    prepare_candles,
)


def _ohlc(rows, start="2026-06-26 09:15"):
    """Build an OHLC frame from (o,h,l,c) tuples at 5-min steps."""
    ts = pd.date_range(start=start, periods=len(rows), freq="5min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [100] * len(rows),
        }
    )


def _closes_to_ohlc(closes, start="2026-06-26 09:15"):
    rows = []
    prev = closes[0]
    for c in closes:
        o = prev
        hi = max(o, c) + 1.0
        lo = min(o, c) - 1.0
        rows.append((o, hi, lo, c))
        prev = c
    return _ohlc(rows, start=start)


def test_prepare_candles_accepts_datetime_index():
    df = _ohlc([(100, 101, 99, 100)]).set_index("timestamp")
    prepared = prepare_candles(df)
    assert "timestamp" in prepared.columns
    assert len(prepared) == 1


def test_pivot_uses_previous_day_ohlc():
    # Previous day (2026-06-25): high 110, low 90, close 100 -> pivot = 100.0
    prev = _ohlc(
        [(95, 110, 90, 100), (100, 105, 98, 100)],
        start="2026-06-25 09:15",
    )
    today = _ohlc([(101, 103, 100, 102)], start="2026-06-26 09:15")
    df = pd.concat([prev, today], ignore_index=True)

    result = pivot_and_levels(df)
    assert result["available"] is True
    assert result["pivot"] == round((110 + 90 + 100) / 3.0, 2)
    assert result["previous_day_ohlc"] == {"open": 95.0, "high": 110.0, "low": 90.0, "close": 100.0}
    assert result["today"]["first_candle_high"] == 103.0
    assert result["previous_close"] == 100.0


def test_v6j_opening_range_is_published_only_once_the_0930_bar_exists():
    """v6j: today's 09:15-09:29 high/low appear only after the range is complete."""
    prev = _ohlc([(95, 110, 90, 100)], start="2026-06-25 09:15")
    # 5-min bars 09:15, 09:20, 09:25: the range is still forming.
    forming = _ohlc([(101, 105, 99, 102), (102, 108, 101, 107), (107, 107, 97, 98)], start="2026-06-26 09:15")
    today = pivot_and_levels(pd.concat([prev, forming], ignore_index=True))["today"]
    assert today["opening_range_high"] is None
    assert today["opening_range_low"] is None

    # Add the 09:30 bar, which reaches beyond the range but is not part of it.
    done = _ohlc(
        [(101, 105, 99, 102), (102, 108, 101, 107), (107, 107, 97, 98), (98, 120, 90, 110)],
        start="2026-06-26 09:15",
    )
    today = pivot_and_levels(pd.concat([prev, done], ignore_index=True))["today"]
    assert today["opening_range_high"] == 108.0
    assert today["opening_range_low"] == 97.0


def _v6k_frame(today_start, today_rows):
    """Thursday flat, Friday +1.2% closing at its high, then `today_rows`."""
    thu = _ohlc([(100, 100.5, 99.5, 100)], start="2026-06-25 09:15")
    fri = _ohlc([(100, 100.6, 99.9, 100.5), (100.5, 101.2, 100.4, 101.2)], start="2026-06-26 09:15")
    today = _ohlc(today_rows, start=today_start)
    return pd.concat([thu, fri, today], ignore_index=True)


def test_v6k_weekend_fade_reads_active_on_a_flat_monday_after_a_strong_friday():
    frame = _v6k_frame("2026-06-29 09:15", [(101.3, 101.5, 101.0, 101.2), (101.2, 101.3, 100.9, 101.0)])
    block = pivot_and_levels(frame)["weekend_fade"]
    assert block["active"] is True
    assert block["calendar_days_since_previous_session"] == 3
    assert block["yesterday_change_pct"] == 1.2
    assert block["yesterday_close_position"] == 1.0


def test_v6k_weekend_fade_expires_after_0925_and_needs_the_weekend():
    late = _v6k_frame("2026-06-29 09:15", [(101.3, 101.5, 101.0, 101.2)] * 3)  # 09:15, 09:20, 09:25
    assert pivot_and_levels(late)["weekend_fade"]["active"] is True
    later = _v6k_frame("2026-06-29 09:15", [(101.3, 101.5, 101.0, 101.2)] * 4)  # ... 09:30
    assert pivot_and_levels(later)["weekend_fade"]["reason"].startswith("expired")

    thu = _ohlc([(100, 100.5, 99.5, 100)], start="2026-06-24 09:15")
    fri = _ohlc([(100, 100.6, 99.9, 100.5), (100.5, 101.2, 100.4, 101.2)], start="2026-06-25 09:15")
    today = _ohlc([(101.3, 101.5, 101.0, 101.2)], start="2026-06-26 09:15")
    block = pivot_and_levels(pd.concat([thu, fri, today], ignore_index=True))["weekend_fade"]
    assert block["active"] is False
    assert block["reason"] == "no weekend or holiday between yesterday and today"


def _v6l_frame(prev_rows, today_rows):
    """A Thursday, a Friday built from `prev_rows` (5-min bars), then today's bars."""
    thu = _ohlc([(100, 100.5, 99.5, 100)], start="2026-06-25 09:15")
    fri = _ohlc(prev_rows, start="2026-06-26 09:15")
    today = _ohlc(today_rows, start="2026-06-29 09:15")
    return pd.concat([thu, fri, today], ignore_index=True)


# Friday: low (96) on the 09:20 bar, high (104) later, 3:15 level 100 -> position 0.5.
_V6L_PREV = [(100, 100.5, 99, 99.5), (99.5, 99.5, 96, 97), (97, 104, 97, 103), (103, 103, 99.5, 100)]


def test_v6l_retrace_fade_is_active_from_0923_to_0928_only():
    # 5-min bars from 09:15: the frame ending at 09:25 sits inside the window.
    inside = pivot_and_levels(_v6l_frame(_V6L_PREV, [(100.1, 100.3, 99.8, 100)] * 3))["retrace_fade"]
    assert inside["active"] is True
    assert inside["yesterday_low_time"] == "09:20"
    assert inside["yesterday_close_position"] == 0.5

    early = pivot_and_levels(_v6l_frame(_V6L_PREV, [(100.1, 100.3, 99.8, 100)] * 2))["retrace_fade"]  # ends 09:20
    assert early["reason"].startswith("not yet")
    late = pivot_and_levels(_v6l_frame(_V6L_PREV, [(100.1, 100.3, 99.8, 100)] * 4))["retrace_fade"]  # ends 09:30
    assert late["reason"].startswith("expired")


def test_v6l_retrace_fade_needs_a_morning_low_and_a_middle_close():
    # The same morning low, but the 3:15 level closes near the top of the range
    # (position about 0.97), so the middle-close condition fails.
    top_close = [(100, 100.5, 99, 99.5), (99.5, 99.5, 96, 97), (97, 104, 97, 103.8)]
    block = pivot_and_levels(_v6l_frame(top_close, [(100.1, 100.3, 99.8, 100)] * 3))["retrace_fade"]
    assert block["active"] is False
    assert "middle" in block["reason"]


def _v6m_frame(today_rows, today="2026-06-26"):
    """Wednesday flat, Thursday down 1.5% and closing at its low, then today's 1-min bars.

    `today` moves the last session away from Thursday 25 June, to put a break between.
    """
    wed = _ohlc([(100, 100.5, 99.5, 100)], start="2026-06-24 09:15")
    thu = _ohlc([(100, 100.2, 99.5, 99.6), (99.6, 99.7, 98.5, 98.5)], start="2026-06-25 09:15")
    ts = pd.date_range(start=f"{today} 09:15", periods=len(today_rows), freq="1min")
    bars = pd.DataFrame({
        "timestamp": ts,
        "open": [r[0] for r in today_rows], "high": [r[1] for r in today_rows],
        "low": [r[2] for r in today_rows], "close": [r[3] for r in today_rows],
        "volume": [100] * len(today_rows),
    })
    return pd.concat([wed, thu, bars], ignore_index=True)


def test_v6m_selling_day_fade_is_active_from_0916_to_0927_on_a_flat_open():
    bar = (98.4, 98.6, 98.2, 98.4)  # FLAT against Thursday's 98.5 3:15 level
    assert pivot_and_levels(_v6m_frame([bar]))["selling_day_fade"]["reason"].startswith("not yet")
    block = pivot_and_levels(_v6m_frame([bar] * 2))["selling_day_fade"]  # ends 09:16
    assert block["active"] is True
    assert block["yesterday_change_pct"] == -1.5
    assert block["yesterday_close_position"] == 0.0
    # 09:23 to 09:27 were added on 29 Dec, once the days after a break were out of scope.
    assert pivot_and_levels(_v6m_frame([bar] * 9))["selling_day_fade"]["active"] is True  # 09:23
    assert pivot_and_levels(_v6m_frame([bar] * 13))["selling_day_fade"]["active"] is True  # 09:27
    late = pivot_and_levels(_v6m_frame([bar] * 14))["selling_day_fade"]  # 09:28
    assert late["reason"].startswith("expired")


def test_v6m_selling_day_fade_needs_a_flat_open():
    gap_down = pivot_and_levels(_v6m_frame([(97.5, 97.6, 97.3, 97.4)] * 3))["selling_day_fade"]
    assert gap_down["active"] is False
    assert gap_down["reason"] == "today's open is GAP_DOWN, not FLAT"


def test_v6m_selling_day_fade_is_off_after_a_break_of_three_or_more_days():
    """Narrowed 28 Dec: one holiday in between (2 days) still counts as the next day,
    but a weekend (3) or a longer break (4) switches the block off for the session."""
    bars = [(98.4, 98.6, 98.2, 98.4)] * 2  # the same FLAT open, ending at 09:16
    one_holiday = pivot_and_levels(_v6m_frame(bars, today="2026-06-27"))["selling_day_fade"]
    assert one_holiday["active"] is True
    assert one_holiday["calendar_days_since_previous_session"] == 2
    for day, days in (("2026-06-28", 3), ("2026-06-29", 4)):
        block = pivot_and_levels(_v6m_frame(bars, today=day))["selling_day_fade"]
        assert block["available"] is True
        assert block["active"] is False
        assert block["calendar_days_since_previous_session"] == days
        assert block["reason"] == f"{days} calendar days since the last session: v6m needs an ordinary next day"


# v6n: a FLAT open (98.6 against Thursday's 98.5 3:15 level) whose 09:15 candle closes
# 0.41% below its own open, followed by quiet bars.
_V6N_RED = (98.6, 98.7, 98.1, 98.2)
_V6N_QUIET = (98.2, 98.3, 98.1, 98.2)


def test_v6n_opening_rejection_is_active_from_0916_to_0919_after_a_sharp_red_candle():
    first = pivot_and_levels(_v6m_frame([_V6N_RED]))["opening_rejection"]
    assert first["reason"].startswith("not yet")
    block = pivot_and_levels(_v6m_frame([_V6N_RED, _V6N_QUIET]))["opening_rejection"]  # ends 09:16
    assert block["active"] is True
    assert block["first_candle_body_pct"] == -0.406
    assert block["open_verdict"] == "FLAT"
    assert pivot_and_levels(_v6m_frame([_V6N_RED] + [_V6N_QUIET] * 4))["opening_rejection"]["active"] is True  # 09:19
    late = pivot_and_levels(_v6m_frame([_V6N_RED] + [_V6N_QUIET] * 5))["opening_rejection"]  # 09:20
    assert late["reason"].startswith("expired")


def test_v6n_opening_rejection_needs_a_red_body_of_0_3_pct_and_no_gap_down():
    small = pivot_and_levels(_v6m_frame([(98.6, 98.7, 98.3, 98.4), _V6N_QUIET]))["opening_rejection"]
    assert small["active"] is False
    assert small["reason"].startswith("the first candle's body was -0.20%")
    gap_down = pivot_and_levels(_v6m_frame([(97.5, 97.6, 97.0, 97.1), _V6N_QUIET]))["opening_rejection"]
    assert gap_down["active"] is False
    assert gap_down["reason"] == "today's open is GAP_DOWN, not FLAT or GAP_UP"


def test_v6n_opening_rejection_is_unavailable_without_a_0915_candle():
    frame = _v6m_frame([_V6N_RED, _V6N_QUIET])
    frame = frame.drop(index=len(frame) - 2).reset_index(drop=True)  # today starts 09:16
    block = pivot_and_levels(frame)["opening_rejection"]
    assert block["available"] is False
    assert block["reason"] == "today's first candle is not the 09:15 candle"


# v6r: a GAP_UP open (+1.02% on Thursday's 98.5) that climbs 0.04 a minute, so the 09:22
# candle closes 0.28% above the open and no candle falls far from the high before it.
def _v6r_rows(minutes, step=0.04, start=99.5):
    closes = [round(start + step * i, 2) for i in range(minutes)]
    return [(c, round(c + 0.02, 2), round(c - 0.02, 2), c) for c in closes]


def test_v6r_straight_run_is_active_from_0922_to_0929_after_a_straight_run():
    early = pivot_and_levels(_v6m_frame(_v6r_rows(7)))["straight_run"]  # ends 09:21
    assert early["active"] is False
    assert early["reason"].startswith("not yet")
    block = pivot_and_levels(_v6m_frame(_v6r_rows(8)))["straight_run"]  # ends 09:22
    assert block["active"] is True
    assert block["rise_from_open_pct"] == 0.281
    assert block["max_pullback_pct"] == 0.04
    assert block["open_verdict"] == "GAP_UP"
    assert pivot_and_levels(_v6m_frame(_v6r_rows(15)))["straight_run"]["active"] is True  # 09:29
    late = pivot_and_levels(_v6m_frame(_v6r_rows(16)))["straight_run"]  # 09:30
    assert late["active"] is False
    assert late["reason"].startswith("expired")


def test_v6r_straight_run_is_judged_once_on_the_0922_candle():
    """A pullback after 09:22 is ordinary trade management, not a change of scope."""
    rows = [*_v6r_rows(8), (99.78, 99.8, 99.3, 99.4)]
    block = pivot_and_levels(_v6m_frame(rows))["straight_run"]
    assert block["active"] is True
    assert block["max_pullback_pct"] == 0.04


def test_v6r_straight_run_needs_the_rise_a_shallow_pullback_and_no_gap_down():
    slow = pivot_and_levels(_v6m_frame(_v6r_rows(8, step=0.03)))["straight_run"]
    assert slow["active"] is False
    assert slow["reason"].startswith("NIFTY stood +0.21% from its open at 09:22")
    rows = _v6r_rows(8)
    rows[4] = (99.66, 99.68, 99.42, 99.66)  # one candle dips 0.26% of the open below the high
    deep = pivot_and_levels(_v6m_frame(rows))["straight_run"]
    assert deep["active"] is False
    assert "not a straight run" in deep["reason"]
    gap_down = pivot_and_levels(_v6m_frame(_v6r_rows(8, start=97.5)))["straight_run"]
    assert gap_down["active"] is False
    assert gap_down["reason"] == "today's open is GAP_DOWN, not FLAT or GAP_UP"


def test_v6r_straight_run_steps_aside_for_a_short_leaning_block():
    """The same FLAT run: v6m's on the next day; v6r's once a four-day break ends v6m."""
    rows = _v6r_rows(8, start=98.6)
    owned = pivot_and_levels(_v6m_frame(rows))
    assert owned["selling_day_fade"]["active"] is True
    assert owned["straight_run"]["active"] is False
    assert owned["straight_run"]["reason"] == "selling_day_fade covers this open and leans short: it governs"
    # Still v6m's day at 09:29, after v6m's own window has closed.
    late = pivot_and_levels(_v6m_frame(_v6r_rows(15, start=98.6)))
    assert late["selling_day_fade"]["reason"].startswith("expired")
    assert late["straight_run"]["active"] is False
    free = pivot_and_levels(_v6m_frame(rows, today="2026-06-29"))["straight_run"]
    assert free["active"] is True
    assert free["open_verdict"] == "FLAT"


def test_v6r_straight_run_is_unavailable_without_a_0915_candle():
    frame = _v6m_frame(_v6r_rows(9))
    frame = frame.drop(index=len(frame) - 9).reset_index(drop=True)  # today starts 09:16
    block = pivot_and_levels(frame)["straight_run"]
    assert block["available"] is False
    assert block["active"] is False


def _v6u_frame(closes, up_day=True, opened=None):
    """Two sessions ending at a 3:15 level of 100.1, then 1-min bars through `closes`.

    The up day rises 0.3% and closes near its high; the down day falls 0.3% and closes
    near its low. Neither is in the scope of v6k, v6l, v6m or v6o. Today opens at
    `opened` (the first close by default), and each bar opens at the close before it.
    """
    prior = 99.8 if up_day else 100.4
    yesterday = (99.8, 100.2, 99.0, 100.1) if up_day else (100.4, 101.0, 100.0, 100.1)
    opens = [closes[0] if opened is None else opened, *closes[:-1]]
    today = pd.DataFrame({
        "timestamp": pd.date_range("2026-06-26 09:15", periods=len(closes), freq="1min"),
        "open": opens, "high": [max(o, c) + 0.01 for o, c in zip(opens, closes, strict=True)],
        "low": [min(o, c) - 0.01 for o, c in zip(opens, closes, strict=True)],
        "close": closes, "volume": 100,
    })
    return pd.concat([
        _ohlc([(prior, prior + 0.2, prior - 0.2, prior)], start="2026-06-24 09:15"),
        _ohlc([yesterday], start="2026-06-25 09:15"),
        today,
    ], ignore_index=True)


def test_v6u_level_sweep_leans_long_for_three_candles_after_a_dip_below_the_level():
    closes = [100.3, 100.25, 100.2, 100.05, 100.05, 100.05, 100.05]  # 09:18 closes below 100.1
    before = pivot_and_levels(_v6u_frame(closes[:3]))["level_sweep"]
    assert before["active"] is False
    assert before["direction"] == "LONG"
    assert before["reason"].startswith("not yet")
    block = pivot_and_levels(_v6u_frame(closes[:4]))["level_sweep"]
    assert block["active"] is True
    assert block["sweep_time"] == "09:18"
    assert block["candles_since_sweep"] == 0
    assert pivot_and_levels(_v6u_frame(closes[:6]))["level_sweep"]["active"] is True  # 09:20
    late = pivot_and_levels(_v6u_frame(closes))["level_sweep"]  # 09:21
    assert late["active"] is False
    assert late["reason"].startswith("expired")


def test_v6u_level_sweep_leans_short_only_after_a_poke_of_a_tenth_of_a_percent():
    closes = [99.95, 100.0, 100.15, 100.25]  # 0.05% past the level, then 0.15%
    early = pivot_and_levels(_v6u_frame(closes[:3], up_day=False))["level_sweep"]
    assert early["active"] is False
    assert early["direction"] == "SHORT"
    assert early["reason"].startswith("not yet")
    block = pivot_and_levels(_v6u_frame(closes, up_day=False))["level_sweep"]
    assert block["active"] is True
    assert block["sweep_time"] == "09:18"


def test_v6u_level_sweep_only_counts_the_first_sweep():
    """Back above the level and below it again: the second dip is not a new sweep."""
    closes = [100.3, 100.05, 100.2, 100.2, 100.2, 100.2, 100.05]
    block = pivot_and_levels(_v6u_frame(closes))["level_sweep"]
    assert block["sweep_time"] == "09:16"
    assert block["active"] is False


def test_v6u_level_sweep_needs_the_open_on_yesterdays_side_and_a_later_sweep():
    wrong_side = pivot_and_levels(_v6u_frame([99.9, 99.9]))["level_sweep"]  # up day, open below
    assert wrong_side["active"] is False
    assert wrong_side["direction"] is None
    at_level = pivot_and_levels(_v6u_frame([100.12, 100.05]))["level_sweep"]  # only 0.02% above
    assert at_level["direction"] is None
    first = pivot_and_levels(_v6u_frame([100.05, 100.0], opened=100.3))["level_sweep"]
    assert first["active"] is False
    assert first["reason"].startswith("the first candle already closed past the level")
    gap_up = pivot_and_levels(_v6u_frame([100.8, 100.05]))["level_sweep"]
    assert gap_up["reason"] == "today's open is GAP_UP, not FLAT"
    quiet = pivot_and_levels(_v6u_frame([100.3] * 46))["level_sweep"]  # ends 10:00
    assert quiet["reason"].startswith("no sweep by 09:59")


def test_v6u_level_sweep_steps_aside_while_an_opposing_block_is_active():
    """A straight run up (v6r) carries price through the level: no short against it."""
    closes = [round(99.9 + 0.04 * i, 2) for i in range(9)]  # 09:23 closes at 100.22
    levels = pivot_and_levels(_v6u_frame(closes, up_day=False))
    assert levels["straight_run"]["active"] is True
    assert levels["level_sweep"]["sweep_time"] == "09:23"
    assert levels["level_sweep"]["active"] is False
    assert levels["level_sweep"]["reason"] == "straight_run is active and leans the other way: it governs"


def _v6t_frame(
    minutes, today="2026-06-26", first=100.0, prior=99.5, level=100.1,
    high_bar="2026-06-25 14:50", today_open=100.2,
):
    """Tuesday at `first`, Wednesday at `prior`, Thursday at `level` with its high at `high_bar`.

    By default Wednesday falls, Thursday rises 0.6% and closes at the top of its range,
    and today opens FLAT, 0.1% above Thursday's level. `today` moves the last session, to put a weekend in between.
    """
    today_bars = pd.DataFrame({
        "timestamp": pd.date_range(f"{today} 09:15", periods=minutes, freq="1min"),
        "open": today_open, "high": today_open + 0.1, "low": today_open - 0.1,
        "close": today_open, "volume": 100,
    })
    return pd.concat([
        _ohlc([(first, first + 0.3, first - 0.3, first)], start="2026-06-23 09:15"),
        _ohlc([(prior, prior + 0.3, prior - 0.3, prior)], start="2026-06-24 09:15"),
        _ohlc([(99.4, 99.6, 99.0, 99.5)], start="2026-06-25 09:15"),
        _ohlc([(99.8, 100.2, 99.7, 100.0)], start=high_bar),
        _ohlc([(100.0, 100.1, 99.9, level)], start="2026-06-25 15:05"),
        today_bars,
    ], ignore_index=True)


def test_v6t_late_high_follow_is_active_from_0924_to_0929_after_a_strong_close():
    early = pivot_and_levels(_v6t_frame(9))["late_high_follow"]  # ends 09:23
    assert early["active"] is False
    assert early["reason"].startswith("not yet")
    block = pivot_and_levels(_v6t_frame(10))["late_high_follow"]  # ends 09:24
    assert block["active"] is True
    assert block["yesterday_change_pct"] == 0.603
    assert block["yesterday_high_time"] == "14:50"
    assert block["straight_up_days"] == 1
    assert pivot_and_levels(_v6t_frame(15))["late_high_follow"]["active"] is True  # 09:29
    late = pivot_and_levels(_v6t_frame(16))["late_high_follow"]  # 09:30
    assert late["active"] is False
    assert late["reason"].startswith("expired")


def test_v6t_late_high_follow_needs_a_first_strong_up_day_a_late_high_and_a_flat_open():
    cases = {
        "yesterday's 3:15 level changed +0.40%": {"level": 99.9, "today_open": 99.9},
        "2 straight up days": {"first": 99.2},
        "yesterday's high came at 13:00": {"high_bar": "2026-06-25 13:00"},
        "today's open is GAP_UP": {"today_open": 100.8},
        "4 calendar days since the last session": {"today": "2026-06-29"},
    }
    for start, change in cases.items():
        block = pivot_and_levels(_v6t_frame(10, **change))["late_high_follow"]
        assert block["active"] is False
        assert block["reason"].startswith(start), block["reason"]


def test_v6t_late_high_follow_needs_an_open_above_yesterdays_level():
    """Narrowed 2 Jan 2027: at or below the level the same days showed no edge."""
    for today_open in (100.1, 99.9):
        block = pivot_and_levels(_v6t_frame(10, today_open=today_open))["late_high_follow"]
        assert block["active"] is False
        assert block["open_verdict"] == "FLAT"
        assert block["reason"] == "today opened at or below yesterday's 3:15 level"


def test_v6t_late_high_follow_needs_to_see_the_fall_before_the_up_day():
    """With only one earlier session in view the run may be longer, so the block stays off."""
    frame = _v6t_frame(10)
    frame = frame[frame["timestamp"] >= "2026-06-24"].reset_index(drop=True)
    block = pivot_and_levels(frame)["late_high_follow"]
    assert block["active"] is False
    assert block["reason"].startswith("the fall before yesterday is not in view")


def _v6s_frame(minutes, prior=100.0, opened=100.4, high=101.2, low=99.6, level=99.7, close=99.75, today_open=99.7):
    """Wednesday at `prior`; Thursday gaps up to `opened`, peaks at `high` and sells off.

    `low` prints at 15:05, `level` is the 3:15 level and `close` the last candle, so the
    default day falls 1.58% and gives 9% of it back by the close. Then 1-min bars.
    """
    wed = _ohlc([(100, 101, 99.5, prior)], start="2026-06-24 09:15")
    thu = pd.concat([
        _ohlc([(opened, high, 100.2, 100.4)], start="2026-06-25 09:15"),
        _ohlc([(100.4, 100.4, 99.9, 100.0)], start="2026-06-25 13:00"),
        _ohlc([(100.0, 100.0, low, level)], start="2026-06-25 15:05"),
        _ohlc([(level, max(level, close), min(level, close), close)], start="2026-06-25 15:25"),
    ])
    today = pd.DataFrame({
        "timestamp": pd.date_range("2026-06-26 09:15", periods=minutes, freq="1min"),
        "open": today_open, "high": today_open + 0.1, "low": today_open - 0.1,
        "close": today_open, "volume": 100,
    })
    return pd.concat([wed, thu, today], ignore_index=True)


def test_v6s_gap_day_fade_is_active_from_0930_to_0937_after_a_sold_off_gap_day():
    early = pivot_and_levels(_v6s_frame(15))["gap_day_fade"]  # ends 09:29
    assert early["active"] is False
    assert early["reason"].startswith("not yet")
    block = pivot_and_levels(_v6s_frame(16))["gap_day_fade"]  # ends 09:30
    assert block["active"] is True
    assert block["yesterday_gap_pct"] == 0.4
    assert block["yesterday_fall_pct"] == 1.581
    assert block["closing_bounce_share"] == 0.094
    assert pivot_and_levels(_v6s_frame(23))["gap_day_fade"]["active"] is True  # 09:37
    late = pivot_and_levels(_v6s_frame(24))["gap_day_fade"]  # 09:38
    assert late["active"] is False
    assert late["reason"].startswith("expired")


def test_v6s_gap_day_fade_is_off_after_a_real_closing_bounce():
    """The bounce runs to the last candle: 30 Dec 2026 gave back 26% after 15:15."""
    block = pivot_and_levels(_v6s_frame(16, close=100.0))["gap_day_fade"]
    assert block["active"] is False
    assert block["closing_bounce_share"] == 0.25
    assert block["reason"].startswith("yesterday bounced 25% of its fall by the close")


def test_v6s_gap_day_fade_needs_a_gap_up_a_lower_level_a_one_percent_fall_and_a_flat_open():
    cases = {
        "yesterday opened +0.20% from the level before it": {"opened": 100.2},
        "yesterday's 3:15 level changed +0.20%": {"prior": 99.5},
        "yesterday fell 0.90% from its high": {"high": 100.5},
        "today's open is GAP_DOWN": {"today_open": 99.0},
    }
    for start, change in cases.items():
        block = pivot_and_levels(_v6s_frame(16, **change))["gap_day_fade"]
        assert block["active"] is False
        assert block["reason"].startswith(start), block["reason"]


def test_v6s_gap_day_fade_steps_aside_on_v6m_days():
    levels = pivot_and_levels(_v6s_frame(16, low=99.3, level=99.4, close=99.45, today_open=99.4))
    assert levels["selling_day_fade"]["reason"].startswith("expired")  # v6m's day, window closed
    assert levels["gap_day_fade"]["active"] is False
    assert levels["gap_day_fade"]["reason"].startswith("v6m covers this open")


def _v6o_frame(minutes, today_open=99.9, low_bar="2026-06-25 13:00", close=100.0, prior=100.6):
    """Wednesday at `prior`; Thursday 98-102 with its low at `low_bar`; then 1-min bars."""
    wed = _ohlc([(100, 101, 99.5, prior)], start="2026-06-24 09:15")
    thu = pd.concat([
        _ohlc([(100.5, 102, 100, 100.2)], start="2026-06-25 09:15"),
        _ohlc([(100.2, 100.3, 98, 98.5)], start=low_bar),
        _ohlc([(98.5, 100.2, 98.4, close)], start="2026-06-25 15:00"),
    ])
    today = pd.DataFrame({
        "timestamp": pd.date_range("2026-06-26 09:15", periods=minutes, freq="1min"),
        "open": today_open, "high": today_open + 0.1, "low": today_open - 0.1,
        "close": today_open, "volume": 100,
    })
    return pd.concat([wed, thu, today], ignore_index=True)


def test_v6o_late_low_fade_is_active_from_0919_to_0928_on_a_flat_open_below_the_level():
    early = pivot_and_levels(_v6o_frame(4))["late_low_fade"]  # ends 09:18
    assert early["reason"].startswith("not yet")
    block = pivot_and_levels(_v6o_frame(5))["late_low_fade"]  # ends 09:19
    assert block["active"] is True
    assert block["yesterday_low_time"] == "13:00"
    assert block["yesterday_close_position"] == 0.5
    assert block["yesterday_change_pct"] < 0
    assert pivot_and_levels(_v6o_frame(14))["late_low_fade"]["active"] is True  # 09:28
    assert pivot_and_levels(_v6o_frame(15))["late_low_fade"]["reason"].startswith("expired")  # 09:29


def test_v6o_late_low_fade_needs_an_open_at_or_below_the_level():
    assert pivot_and_levels(_v6o_frame(8, today_open=100.0))["late_low_fade"]["active"] is True
    above = pivot_and_levels(_v6o_frame(8, today_open=100.2))["late_low_fade"]
    assert above["active"] is False
    assert above["open_verdict"] == "FLAT"
    assert above["reason"] == "today opened above yesterday's 3:15 level"
    gap = pivot_and_levels(_v6o_frame(8, today_open=99.0))["late_low_fade"]
    assert gap["reason"] == "today's open is GAP_DOWN, not FLAT"


def test_v6o_late_low_fade_needs_a_fall_a_late_low_and_a_middle_close():
    rose = pivot_and_levels(_v6o_frame(8, prior=99.5))["late_low_fade"]
    assert rose["reason"].endswith("not a fall")
    # A low by 11:00 belongs to v6l, so the two blocks never fire on the same day.
    morning = pivot_and_levels(_v6o_frame(10, low_bar="2026-06-25 10:30"))
    assert morning["late_low_fade"]["reason"].startswith("yesterday's low came by 11:00")
    assert morning["retrace_fade"]["active"] is True
    assert pivot_and_levels(_v6o_frame(10))["retrace_fade"]["active"] is False
    one_way = pivot_and_levels(_v6o_frame(8, today_open=98.7, close=98.8))["late_low_fade"]
    assert "middle" in one_way["reason"]


def test_fibo_levels_available_with_swings():
    closes = (
        list(range(100, 116))      # up to ~115
        + list(range(115, 105, -1))  # pull back to ~106
        + list(range(106, 122))    # up to ~121
        + list(range(121, 112, -1))  # pull back
    )
    df = _closes_to_ohlc([float(c) for c in closes])
    result = fibo_levels(df)
    assert result["available"] is True
    assert set(result["retracements"]) == {"50%", "61%", "78%"}
    assert result["swing_direction"] in ("up", "down")


def test_candle_patterns_detects_confirmed_bullish_engulfing():
    rows = [
        (100, 101, 99, 100.0),   # filler
        (100, 101, 99, 100.0),   # filler
        (100, 101, 95, 96.0),    # bearish (engulf target)
        (95, 103, 94, 102.0),    # bullish engulfing of the prior body
        (103, 109, 102.5, 108.0),  # full-body bullish confirmation closing above pattern high
    ]
    df = _ohlc(rows)
    result = candle_patterns(df)
    assert result["available"] is True
    kinds = {p["type"] for p in result["patterns"]}
    assert "bullish_engulfing" in kinds
    confirmed = [p for p in result["confirmed_patterns"] if p["type"] == "bullish_engulfing"]
    assert confirmed and confirmed[0]["confirmed"] is True


def test_market_structure_reports_trend_and_speed():
    closes = [float(c) for c in (list(range(100, 130)) )]
    df = _closes_to_ohlc(closes)
    result = market_structure(df)
    assert result["available"] is True
    assert result["trend"] in ("uptrend", "downtrend", "sideways")
    assert result["speed"] in ("accelerating", "decelerating", "steady", "unknown")


def test_empty_frame_is_handled():
    empty = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])
    assert pivot_and_levels(empty)["available"] is False
    assert fibo_levels(empty)["available"] is False


# ---------------------------------------------------------------------------
# SLH-017: the open is CLASSIFIED in code, not derived by the model
# ---------------------------------------------------------------------------

def _two_sessions(prev_close, today_open):
    """Prior session ending at `prev_close`, today opening at `today_open`."""
    prev = _ohlc(
        [(prev_close, prev_close + 5, prev_close - 5, prev_close)],
        start="2026-09-15 09:15",
    )
    today = _ohlc(
        [(today_open, today_open + 2, today_open - 2, today_open)],
        start="2026-09-16 09:15",
    )
    return pd.concat([prev, today], ignore_index=True)


def test_the_open_classification_measures_the_gap_against_the_prior_session_close():
    """SLH-017. The arithmetic the model kept doing by hand, done once in code.

    On 2026-09-16 the model computed "+82pts (0.36%)" correctly and then called
    it a gap-up, which flipped the pre-open note's branch and produced four
    losing longs. v4t already calibrated the threshold; nothing applied it.
    """
    result = pivot_and_levels(_two_sessions(23118.60, 23200.60))

    oc = result["open_classification"]
    assert oc["available"] is True
    assert oc["reference_level"] == 23118.60
    assert oc["today_open"] == 23200.60
    assert oc["gap_points"] == 82.0
    assert oc["gap_pct"] == round(100.0 * 82.0 / 23118.60, 3)


def test_a_third_of_a_percent_is_classified_FLAT_not_a_gap():
    """The 16 Sep open itself: +0.355%, below the half-percent line -> FLAT."""
    oc = pivot_and_levels(_two_sessions(23118.60, 23200.60))["open_classification"]

    assert oc["gap_pct"] < 0.5
    assert oc["verdict"] == "FLAT"


def test_half_a_percent_or_more_earns_the_gap_reading():
    """v4t: "something in the region of half a percent" is where a gap starts."""
    up = pivot_and_levels(_two_sessions(20000.0, 20100.0))["open_classification"]
    assert up["gap_pct"] == 0.5
    assert up["verdict"] == "GAP_UP"

    down = pivot_and_levels(_two_sessions(20000.0, 19900.0))["open_classification"]
    assert down["gap_pct"] == -0.5
    assert down["verdict"] == "GAP_DOWN"


def test_just_under_the_threshold_still_reads_FLAT_on_both_sides():
    """Hesitation resolves to flat, so the boundary is inclusive of the gap side
    and everything below it is flat -- in BOTH directions."""
    up = pivot_and_levels(_two_sessions(20000.0, 20099.0))["open_classification"]
    assert up["verdict"] == "FLAT"

    down = pivot_and_levels(_two_sessions(20000.0, 19901.0))["open_classification"]
    assert down["verdict"] == "FLAT"


def test_the_classification_names_its_reference_and_its_threshold():
    """A verdict the model cannot audit is one it will re-derive its own way."""
    oc = pivot_and_levels(_two_sessions(23118.60, 23200.60))["open_classification"]

    assert oc["threshold_pct"] == 0.5
    # v4u / SLH-023: the reference is the prior session's 3:15 level, not the
    # 15:29 auction print or the official 15:30 close, because settlement
    # prints are not positioning.
    assert "3:15" in oc["reference"]
    assert "15:30" in oc["reference"]


def test_the_gap_is_measured_from_the_OPEN_and_does_not_drift_intraday():
    """Caught by mutation testing: every other fixture here opens and closes at
    the same price, so swapping the OPEN for the last price passed them all.

    It matters because the classification is a statement about the OPEN. If it
    read the live price instead, a flat open would quietly become a "gap up" by
    mid-morning and re-select the branch of the pre-open plan hours after the
    fact -- the exact failure this block exists to prevent, arriving by a
    different door.
    """
    prev = _ohlc([(20000.0, 20005.0, 19995.0, 20000.0)], start="2026-09-15 09:15")
    # Opens +0.05% (flat), then rallies 1.5% during the session.
    today = _ohlc(
        [
            (20010.0, 20015.0, 20005.0, 20012.0),
            (20012.0, 20310.0, 20010.0, 20300.0),
        ],
        start="2026-09-16 09:15",
    )

    oc = pivot_and_levels(pd.concat([prev, today], ignore_index=True))["open_classification"]

    assert oc["today_open"] == 20010.0
    assert oc["gap_points"] == 10.0
    assert oc["verdict"] == "FLAT"


def test_a_single_session_cannot_classify_its_own_open():
    """With no prior day there is no reference, and the block says so rather
    than guessing from today's first candle."""
    today = _ohlc([(100, 103, 99, 102)], start="2026-09-16 09:15")

    oc = pivot_and_levels(today)["open_classification"]

    assert oc["available"] is False
    assert oc["verdict"] is None


# ---------------------------------------------------------------------------
# SLH-023: the 15:15-onward settlement prints are not trading
# ---------------------------------------------------------------------------

def _bars(day, rows):
    """1-min bars on `day` from (HH:MM, o, h, l, c) tuples."""
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime([f"{day} {r[0]}" for r in rows]),
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
            "volume": [100] * len(rows),
        }
    )


def _settled_session(day, close_315, auction_close):
    """A session that trades into 15:14, prints flat to 15:28 and jumps at 15:29,
    as the real NIFTY feed does (12 Oct 2026: flat at 22,316.85, then 22,363.35)."""
    rows = [
        ("15:13", close_315 - 4, close_315 + 1, close_315 - 6, close_315 - 2),
        ("15:14", close_315 - 2, close_315 + 3, close_315 - 3, close_315),
    ]
    rows += [(f"15:{m:02d}", close_315, close_315, close_315, close_315) for m in range(15, 29)]
    rows.append(("15:29", close_315, auction_close, close_315, auction_close))
    return _bars(day, rows)


def test_the_gap_is_measured_from_the_3_15_level_not_the_closing_auction():
    """SLH-023, the 13 Oct case. The reference used to be the prior session's
    LAST bar -- the 15:29 auction print -- which turned a +0.21% open into
    "+0.8 points". The 3:15 level is what v4u and the code's own comment meant."""
    prev = _settled_session("2026-10-12", 22316.90, 22363.35)
    today = _bars("2026-10-13", [("09:15", 22364.15, 22370.0, 22288.0, 22355.45)])

    oc = pivot_and_levels(pd.concat([prev, today], ignore_index=True))["open_classification"]

    assert oc["reference_level"] == 22316.90
    assert oc["gap_points"] == 47.25
    assert "3:15" in oc["reference"] and "auction" in oc["reference"]


def test_an_auction_jump_can_no_longer_hide_a_gap():
    """The worst five-year case, 5 Aug 2026: +0.84% on the 3:15 level read FLAT
    because the prior auction print had jumped 0.62%. Measured over five years,
    the two references disagreed on the verdict in 69 of 1,227 sessions."""
    prev = _settled_session("2026-08-04", 20000.0, 20124.0)
    today = _bars("2026-08-05", [("09:15", 20168.0, 20180.0, 20150.0, 20170.0)])

    oc = pivot_and_levels(pd.concat([prev, today], ignore_index=True))["open_classification"]

    assert oc["gap_pct"] == 0.84
    assert oc["verdict"] == "GAP_UP"


def test_a_session_with_no_bar_before_15_15_falls_back_to_its_last_bar():
    prev = _bars(
        "2026-10-12",
        [("15:20", 100.0, 100.0, 100.0, 100.0), ("15:29", 100.0, 101.0, 100.0, 101.0)],
    )
    today = _bars("2026-10-13", [("09:15", 101.2, 102.0, 101.0, 101.5)])

    oc = pivot_and_levels(pd.concat([prev, today], ignore_index=True))["open_classification"]

    assert oc["available"] is True
    assert oc["reference_level"] == 101.0


def test_candle_patterns_ignore_an_earlier_sessions_settlement_prints():
    """SLH-023, the other half. Seven decisions on 13 Oct had to discard
    'confirmed' patterns that were the prior session's flat settlement prints."""
    prev = _settled_session("2026-10-12", 22316.90, 22363.35)
    today = _bars(
        "2026-10-13",
        [
            ("09:15", 22364.15, 22370.0, 22288.0, 22355.45),
            ("09:16", 22355.0, 22390.0, 22350.0, 22385.0),
        ],
    )

    result = candle_patterns(pd.concat([prev, today], ignore_index=True))

    assert result["available"] is True
    assert result["patterns"]
    # Today's two bars are bars_ago 1 and 0. Every pattern must sit on one of
    # them: before SLH-023 the lookback reached back into the flat 15:15-15:29
    # prints and reported inside bars and dojis there.
    assert all(p["bars_ago"] <= 1 for p in result["patterns"]), result["patterns"]


def test_the_latest_session_keeps_its_own_late_bars():
    """Only EARLIER sessions lose their settlement prints; today's bars are what
    the agent trades, so a 15:15 bar of the latest session is still scanned."""
    today = _bars(
        "2026-10-13",
        [
            ("15:12", 100.0, 103.0, 99.0, 102.0),
            ("15:13", 102.0, 104.0, 98.0, 99.0),
            ("15:14", 99.0, 102.0, 98.5, 101.0),
            ("15:15", 101.0, 101.0, 101.0, 101.0),
        ],
    )

    result = candle_patterns(today)

    # The flat 15:15 bar is still the latest candle, and the scan read it.
    assert result["latest_candle"]["high"] == result["latest_candle"]["low"] == 101.0
    assert any(p["type"] == "inside_bar" and p["bars_ago"] == 0 for p in result["patterns"])
