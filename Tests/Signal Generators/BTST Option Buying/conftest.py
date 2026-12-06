"""Make the BTST Option Buying module importable despite its space-containing folder.

Python cannot use a normal dotted import for a directory named
``BTST Option Buying``. Pytest loads this file before collecting nearby tests,
so it adds only that SOURCE folder under ``Signal Generators/`` to the import
search path (never this mirrored test folder) -- the tests import the real
module the backtest uses.
"""

from __future__ import annotations

import os
import sys

# Tests/Signal Generators/BTST Option Buying/<this file> -> repository root is three up.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_STRATEGY_DIR = os.path.join(_REPO_ROOT, "Signal Generators", "BTST Option Buying")
# Insert only when absent so repeated collection does not grow sys.path.
if _STRATEGY_DIR not in sys.path:
    sys.path.insert(0, _STRATEGY_DIR)
