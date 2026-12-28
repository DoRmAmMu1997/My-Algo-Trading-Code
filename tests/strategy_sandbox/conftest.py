"""Shared candles for the sandbox tests, and the import path the sandbox itself uses."""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.strategy_sandbox.sandbox_support import business_days, minute_frame  # noqa: E402


@pytest.fixture(scope="session")
def wandering_minutes() -> pd.DataFrame:
    """Thirty sessions, enough for every indicator to finish warming up."""

    return minute_frame(business_days("2026-01-05", 30))
