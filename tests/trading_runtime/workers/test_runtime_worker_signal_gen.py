"""Tests for ``trading_runtime/workers/signal_gen.py``: the signal-generator factory, its spread-gate
defaults and the strategy -> env-prefix map.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import os
import sys
import unittest
from unittest.mock import patch

import tests.trading_runtime.runtime_test_support as _support
from tests.trading_runtime.runtime_test_support import (
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestSpreadGateDefaults(unittest.TestCase):
    """The spread and liquidity gates ship ARMED for Regime Adaptive and OFF for every other
    strategy, even when the `.env` line is missing.
    """
    def test_regime_adaptive_ships_with_the_gate_armed(self):
        """A deleted .env line must not silently disarm it."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("REGIME_ADAPTIVE_MAX_SPREAD_PCT", None)
            self.assertEqual(
                master_file._signal_gen_ops("REGIME_ADAPTIVE")["max_spread_pct"], 2.0
            )

    def test_regime_adaptive_ships_with_the_liquidity_floor_armed(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("REGIME_ADAPTIVE_MIN_LIQUIDITY_SCORE", None)
            self.assertEqual(
                master_file._signal_gen_ops("REGIME_ADAPTIVE")["min_liquidity_score"], 30.0
            )

    def test_every_other_strategy_defaults_to_off(self):
        for prefix in ("SMA_CROSSOVER", "RENKO", "SUPERTREND_PORT", "SL_HUNTING"):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(f"{prefix}_MAX_SPREAD_PCT", None)
                os.environ.pop(f"{prefix}_MIN_LIQUIDITY_SCORE", None)
                ops = master_file._signal_gen_ops(prefix)
                self.assertEqual(ops["max_spread_pct"], 0.0,
                                 f"{prefix} must be unaffected by the spread gate")
                self.assertEqual(ops["min_liquidity_score"], 0.0,
                                 f"{prefix} must be unaffected by the liquidity gate")


class TestStrategyEnvPrefixMap(unittest.TestCase):
    """Every worker's `strategy_name` must map to an env prefix, or it can never
    be switched live (it would silently stay paper)."""

    #: The workers whose P&L is expected to reach the tracker Sheet. Kept as one
    #: list because both tests below need exactly the same set.
    def _tracked_workers(self):
        core = [
            master_file.RenkoStrategyWorker, master_file.EMATrendStrategyWorker,
            master_file.HeikinAshiStrategyWorker, master_file.ProfitShooterStrategyWorker,
            master_file.GoldmineStrategyWorker, master_file.MoneyMachineStrategyWorker,
            master_file.OpeningStrikePCRVWAPATRWorker, master_file.CPRStrategyWorker,
            master_file.CPRAlgo3StrategyWorker, master_file.CPRAlgo4StrategyWorker,
            master_file.CPRAIWorker,
            master_file.SupertrendBullishWorker, master_file.DonchianBearishWorker,
            master_file.Delta20HedgedSpreadWorker, master_file.LongStrangleWorker,
            master_file.ShortStraddleVWAPWorker, master_file.EMASwingWorker,
        ]
        return core + list(master_file.SIGNAL_GEN_WORKERS)

    def test_all_worker_strategy_names_are_mapped(self):
        for cls in self._tracked_workers():
            self.assertIn(
                cls.strategy_name, master_file.STRATEGY_ENV_PREFIX,
                f"{cls.__name__} ({cls.strategy_name}) missing from STRATEGY_ENV_PREFIX",
            )

    def test_all_worker_strategy_names_have_a_sheet_row_label(self):
        """A worker missing from `_PNL_SHEET_ROW_LABELS` trades normally and is
        never written to the Google Sheet -- silent, permanent P&L loss with no
        error anywhere. Nothing else enforces this mapping, so this test does."""
        for cls in self._tracked_workers():
            self.assertIn(
                cls.strategy_name, master_file._PNL_SHEET_ROW_LABELS,
                f"{cls.__name__} ({cls.strategy_name}) missing from "
                "_PNL_SHEET_ROW_LABELS -- its P&L would never reach the Sheet",
            )

    def test_no_empty_prefixes(self):
        for name, prefix in master_file.STRATEGY_ENV_PREFIX.items():
            self.assertTrue(prefix, f"empty env prefix for strategy {name}")

    def test_effective_flag_requires_master_and_strategy(self):
        """Effective live = master switch AND per-strategy toggle (mirrors main())."""
        with patch.dict(os.environ, {"LIVE_TRADING_ENABLED": "false",
                                     "RENKO_LIVE_TRADING": "true"}):
            master = master_file._env_bool("LIVE_TRADING_ENABLED", False)
            per = master_file._env_bool("RENKO_LIVE_TRADING", False)
            self.assertFalse(master and per)
        with patch.dict(os.environ, {"LIVE_TRADING_ENABLED": "true",
                                     "RENKO_LIVE_TRADING": "true"}):
            master = master_file._env_bool("LIVE_TRADING_ENABLED", False)
            per = master_file._env_bool("RENKO_LIVE_TRADING", False)
            self.assertTrue(master and per)


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
