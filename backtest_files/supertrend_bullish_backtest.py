"""
Backtest the Supertrend Bullish hedged-put worker (NIFTY).

The live rules (``SupertrendBullishWorker`` in the master, all defaults):
- every completed 3-minute bar, rebuild Supertrend(ATR 14, factor 3) from
  ``supertrend_signal_generator_bullish.py``;
- a flip from red to green (``startLongTrade``) SELLS the current-week PE
  priced nearest Rs 160 and BUYS the current-week PE nearest Rs 10;
- the flip back to red (``endLongTrade``) closes both legs, after which no
  entry is considered for 5 minutes;
- entries from 09:18, everything closed at 15:14, and the day stops once the
  spread has lost Rs 5,500 (``BULLISH_MAX_LOSS``).

The minute-by-minute replay and the option pricing live in
``hedged_option_selling_backtest_common.py``, shared with the Donchian
Bearish call spread.

Run:  python algo.py backtest --strategy supertrend-bullish
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the sibling harness importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hedged_option_selling_backtest_common import (
    SIGNAL_GEN_DIR,
    HedgedSpec,
    load_module,
    run_hedged_backtest,
)

# The SAME generator file the live worker loads, with the master's defaults
# (SUPERTREND_ATR_LENGTH=14, SUPERTREND_FACTOR=3).
LOGIC = load_module(SIGNAL_GEN_DIR / "supertrend_signal_generator_bullish.py")
SETTINGS = LOGIC.SupertrendSettings(atr_length=14, factor=3.0)

SPEC = HedgedSpec(
    key="supertrend_bullish",
    display="Supertrend Bullish (hedged puts)",
    right="PE",  # bullish: sell puts (they lose value as NIFTY rises)
    timeframe=3,  # SUPERTREND_TIMEFRAME_MINUTES
    min_rows=14 + 5,  # SUPERTREND_ATR_LENGTH + 5, the worker's warm-up
    start_minute=9 * 60 + 18,  # SUPERTREND_TRADING_START 09:18 (the first 3-minute bar is complete)
    entry_cutoff_minute=15 * 60 + 14,  # entries allowed right up to the square-off
    square_off_minute=15 * 60 + 14,  # SUPERTREND_SQUARE_OFF 15:14
    cooldown_minutes=5,  # POST_EXIT_COOLDOWN_MINUTES
    entry_column="startLongTrade",  # set on the bar where Supertrend flips red -> green
    exit_column="endLongTrade",  # set on the bar where it flips back green -> red
    spot_stop_pct=None,  # no spot stop: only the flip (and max loss / 15:14) closes it
    spot_target_pct=None,
)


def signals(window):
    """What the worker's ``build_strategy_frame`` returns for one 3-minute window."""

    return LOGIC.generate_supertrend_signals(window, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(run_hedged_backtest(SPEC, signals))
