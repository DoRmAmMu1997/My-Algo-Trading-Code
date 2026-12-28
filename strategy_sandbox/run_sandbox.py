"""Starts the strategy sandbox: this is the file ``python algo.py sandbox`` runs.

It exists because a file started as a script finds only the modules of its own folder, and
the sandbox is a package that also needs its neighbours one level up. So this puts the
repository's own folder on the import path first, and everything else stays an ordinary
import.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from strategy_sandbox.sandbox_server import main  # noqa: E402 - needs the path above

if __name__ == "__main__":
    raise SystemExit(main())
