"""Make the backtest modules importable by their bare names.

The backtests are scripts, not a package, and they import their shared helpers by
bare name (``import signal_port_backtest_common``). Pytest loads this file before
collecting nearby tests, so it adds only that SOURCE folder to the import search
path (never this mirrored test folder) -- the tests import the very modules
``python algo.py backtest`` runs.
"""

from __future__ import annotations

import os
import sys

# tests/backtest_files/<this file> -> repository root is two up.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_BACKTEST_DIR = os.path.join(_REPO_ROOT, "backtest_files")
# Insert only when absent so repeated collection does not grow sys.path.
if _BACKTEST_DIR not in sys.path:
    sys.path.insert(0, _BACKTEST_DIR)
