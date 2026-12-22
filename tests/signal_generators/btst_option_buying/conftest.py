"""Make the BTST option-buying module importable by its bare name.

The strategy folder is not a Python package (it has no ``__init__.py``), so the
tests write ``import btst_option_buying_signal_generator`` just as the backtest
does. That works only when the folder is on the import path. Pytest loads this
file before collecting nearby tests, so it adds only that SOURCE folder under
``signal_generators/`` to the import search path (never this mirrored test
folder) -- the tests import the real module the backtest uses.
"""

from __future__ import annotations

import os
import sys

# tests/signal_generators/btst_option_buying/<this file> -> repository root is three up.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_STRATEGY_DIR = os.path.join(_REPO_ROOT, "signal_generators", "btst_option_buying")
# Insert only when absent so repeated collection does not grow sys.path.
if _STRATEGY_DIR not in sys.path:
    sys.path.insert(0, _STRATEGY_DIR)
