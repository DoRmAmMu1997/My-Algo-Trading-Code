"""The strategy sandbox: build a strategy from rules and backtest it in seconds.

Started with ``python algo.py sandbox`` and used from a browser page. It is a separate
program from the trading runner on purpose (docs/adr/0028): nothing in this package
imports the runner, a strategy worker or a broker, so no backtest can touch a live trade.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The strategies' shared indicator helpers import each other by bare name (`import
# misc_strategy_common`), so their folders have to be on the import path. Using the same
# bare names here means the sandbox computes with the very modules the strategies use.
_SIGNAL_GENERATORS = Path(__file__).resolve().parents[1] / "signal_generators"
for _folder in (
    _SIGNAL_GENERATORS,
    _SIGNAL_GENERATORS / "cpr_strategy",
    _SIGNAL_GENERATORS / "regime_adaptive_strategy",
):
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))
