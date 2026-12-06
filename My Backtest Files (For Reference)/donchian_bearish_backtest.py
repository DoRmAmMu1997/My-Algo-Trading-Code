"""
Backtest the Donchian Bearish hedged-call worker (NIFTY).

The live rules (``DonchianBearishWorker`` in the master, all defaults):
- every completed 5-minute bar, rebuild the Donchian(20) signal from
  ``donchian_signal_generator_bearish.py``;
- ``startShortTrade`` between 09:25 and 10:59 SELLS the current-week CE priced
  nearest Rs 160 and BUYS the current-week CE nearest Rs 10;
- the generator emits no exit. Every poll the worker compares live spot with
  the entry spot: +0.20% is the stop, -0.40% the target;
- everything closes at 15:14, and the day stops once the spread has lost
  Rs 5,500 (``BEARISH_MAX_LOSS``).

The minute-by-minute replay and the option pricing live in
``hedged_option_selling_backtest_common.py``, shared with the Supertrend
Bullish put spread.

Run:  python algo.py backtest --strategy donchian-bearish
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

# The SAME generator file the live worker loads, with the master's default
# channel length (DONCHIAN_LENGTH=20).
LOGIC = load_module(SIGNAL_GEN_DIR / "donchian_signal_generator_bearish.py")
SETTINGS = LOGIC.DonchianSettings(length=20)

SPEC = HedgedSpec(
    key="donchian_bearish",
    display="Donchian Bearish (hedged calls)",
    right="CE",  # bearish: sell calls (they lose value as NIFTY falls)
    timeframe=5,  # BEARISH_TIMEFRAME_MINUTES
    min_rows=20 + 5,  # DONCHIAN_LENGTH + 5, the worker's warm-up
    start_minute=9 * 60 + 25,  # BEARISH_TRADING_START 09:25
    entry_cutoff_minute=10 * 60 + 59,  # BEARISH_ENTRY_CUTOFF: no new entry from 10:59
    square_off_minute=15 * 60 + 14,  # shares the 15:14 square-off with the bullish worker
    cooldown_minutes=0,  # this worker has no post-exit cool-off
    entry_column="startShortTrade",  # the only flag the generator emits
    exit_column=None,  # exits come from the spot stop/target below, not the generator
    spot_stop_pct=0.0020,  # BEARISH_SL_UP_PCT: spot 0.20% ABOVE entry -> stop
    spot_target_pct=0.0040,  # BEARISH_TARGET_DOWN_PCT: spot 0.40% BELOW entry -> target
)


def signals(window):
    """What the worker's ``build_strategy_frame`` returns for one 5-minute window."""

    return LOGIC.generate_donchian_bearish_signals(window, SETTINGS)


if __name__ == "__main__":
    raise SystemExit(run_hedged_backtest(SPEC, signals))
