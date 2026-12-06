"""
Backtest the Stochastic Oscillator port (NIFTY, ATM option buying).

The idea: a %K/%D cross out of the 20/80 zones, filtered by an SMA(50) trend.

This file only names the strategy. The replay -- the 5-minute bars rebuilt
from the live 7-day window, the 09:25 start, the 15:15 square-off, the daily
max-loss switch, and option P&L on the ATM next-next-expiry contract -- lives
in ``signal_port_backtest_common.py`` and is shared by all fourteen ported
strategies, so they are measured the same way the live worker trades them.

Run:  python algo.py backtest --strategy stochastic-oscillator
      (add --no-options for spot points only, --start/--end to narrow it)
Outputs: Backtest Outputs/nifty_stochastic_oscillator_trades.csv, _daily.csv, _summary.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the shared harness (a sibling file) importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from signal_port_backtest_common import SIGNAL_GEN_DIR, PortSpec, run_port_backtest

# The same names the master's worker table uses for this strategy. The harness
# loads the module and looks each name up, so nothing here re-implements a rule.
SPEC = PortSpec(
    key="stochastic_oscillator",  # output-file stem
    display="Stochastic Oscillator",  # name shown in logs and the summary
    # the live signal generator file
    module_path=SIGNAL_GEN_DIR / "stochastic_oscillator_signal_generator.py",
    engine_attr="StochasticOscillatorSignalEngine",  # decides HOLD / ENTER_LONG / ENTER_SHORT / EXIT
    build_attr="build_stochastic_oscillator_with_indicators",  # adds the indicator columns it reads
    position_attr="StochasticOscillatorPositionContext",  # tells the engine about an open trade
    config_attr="StochasticOscillatorConfig",  # settings; its defaults equal the master's
)

if __name__ == "__main__":
    raise SystemExit(run_port_backtest(SPEC))
