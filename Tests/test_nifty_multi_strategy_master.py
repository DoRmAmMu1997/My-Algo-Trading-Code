import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs

import pandas as pd

from Dependencies.broker_contract import BrokerQueryResult, OrderResult, OrderStatus
from Dependencies.execution_ledger import OrderAttempt

# =============================================================================
# DYNAMIC MODULE IMPORT
# =============================================================================
# Python usually expects file names without spaces (e.g. "my_script.py").
# Since the original strategy file has spaces in its name, we must use
# 'importlib' to manually load the file as a module so we can test its contents.
#
# This suite lives under "Tests/", so every path below is anchored on the
# REPOSITORY ROOT rather than on this file's own folder.
REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "trading_runtime"
file_path = REPO_ROOT / "nifty_multi_strategy_master.py"
spec = importlib.util.spec_from_file_location("master_file", file_path)
master_file = importlib.util.module_from_spec(spec)
sys.modules["master_file"] = master_file

# =============================================================================
# KEEPING Dependencies/.env OUT OF THE SUITE
# =============================================================================
# Several repository modules call load_dotenv() on Dependencies/.env as they are
# imported. Every repository import below goes through _isolated_from_dotenv, and
# the environment is snapshotted before the first and after the last, so a guard
# can prove the tests were handed back exactly the environment they started with.
_ENV_BEFORE_REPO_IMPORTS = dict(os.environ)
_DOTENV_ISOLATED_LOADS: list[str] = []


@contextmanager
def _isolated_from_dotenv(name: str, env: dict[str, str] | None = None):
    """Run a repository module's import as if Dependencies/.env did not exist.

    The master, dhan_execution and flattrade_execution all call load_dotenv() at
    IMPORT time. Unguarded, that did two separate things on the trading machine,
    and CI -- which has no .env -- saw neither:

    * it copied the operator's whole .env (flags and broker credentials alike)
      into os.environ for every test that followed; and
    * it let those values decide the modules' import-time CONSTANTS, so a test
      could pass in CI and fail on the operator's box, or the other way round.

    Measured 2026-09-23 with a throwaway .env of 616 placeholder keys: all 616
    leaked into os.environ and 21 tests changed outcome. Stubbing load_dotenv
    stops the file being read at all; patch.dict restores the environment
    exactly, and carries any value a load genuinely needs via ``env``.
    """
    _DOTENV_ISOLATED_LOADS.append(name)
    with patch.dict(os.environ, env or {}), patch("dotenv.load_dotenv", return_value=False):
        yield


# =============================================================================
# MOCKING (FAKE DATA) FOR SAFE TESTING
# =============================================================================
# We do not want our tests to accidentally place real trades or connect to
# the DhanHQ API. So we "mock" (fake) the API connections.
# The patch of 'dhanhq.dhanhq' completely disables the real SDK while the
# script loads.
#
# SL_HUNTING_ENABLED is switched on for the LOAD only, so the master imports the
# optional SL Hunting modules and their worker tests actually run. Until this was
# added they ran only on a machine whose private Dependencies/.env happened to
# switch the agent on -- CI has no .env, so every one of them skipped there, under
# a message blaming missing packages that were in fact installed. Production is
# unaffected: the master reads the flag ONCE, into a module constant at import,
# its default stays off, and the environment is restored the moment the load
# finishes. The .env is not read during the load at all (see _isolated_from_dotenv
# above), so every environment agrees.
_SL_HUNTING_ENV_BEFORE_LOAD = os.environ.get("SL_HUNTING_ENABLED")
with (
    _isolated_from_dotenv(
        "master_file",
        {"DHAN_CLIENT_CODE": "test", "DHAN_TOKEN_ID": "test", "SL_HUNTING_ENABLED": "true"},
    ),
    patch("dhanhq.dhanhq"),
):
    try:
        # We execute the file so that all classes and functions become available
        spec.loader.exec_module(master_file)
    except Exception as e:
        print(f"Failed to load master_file for testing: {e}")
# Read back the moment the load ends, not later, so the guard below pins what THIS
# loader put back, independent of anything imported after it. (Before the Flattrade
# imports were isolated too, a later load_dotenv() re-read .env on the operator's
# machine, which made the live environment the wrong thing to check.)
_SL_HUNTING_ENV_AFTER_LOAD = os.environ.get("SL_HUNTING_ENABLED")


def _sl_hunting_skip_reason() -> str:
    """Why the SL Hunting worker is missing -- the actual cause, never a guess.

    The old messages all blamed claude-agent-sdk / pydantic being absent, when the
    real cause was nearly always the flag being off. Only pydantic is needed at
    import (the Claude Agent SDK loads lazily, at decision time), so a genuine
    import failure and a switched-off flag are different problems with different
    fixes, and the skip should name the right one.
    """
    if not hasattr(master_file, "SL_HUNTING_ENABLED"):
        return "SL Hunting worker unavailable: the master module itself failed to load"
    if not master_file.SL_HUNTING_ENABLED:
        return (
            "SL Hunting worker unavailable: SL_HUNTING_ENABLED is off, so the master "
            "never imported the SL Hunting modules"
        )
    return (
        "SL Hunting worker unavailable: SL_HUNTING_ENABLED is on but the SL Hunting "
        "modules failed to import -- the master logged the cause at load as "
        "'SL Hunting AI Agent unavailable (...)'"
    )


SL_HUNTING_SKIP_REASON = _sl_hunting_skip_reason()


_LTP_WAIT_PATCHER = None


def setUpModule():
    """Collapse the first-tick wait for the whole suite.

    MAT-113 makes every worker subscribe a leg and then wait up to
    MARKET_DATA_LTP_WAIT_SECONDS for the feed's first tick. Tests drive fake
    brokers that never tick, so each entry that legitimately fails to find a price
    would sit through that wait for real -- it took the suite from 7s to 54s. The
    wait's own behaviour is covered directly by
    TestSLHuntingBnfMirror.test_mirror_waits_for_a_late_first_tick, which passes
    an explicit wait_seconds and is therefore unaffected by this patch.
    """
    global _LTP_WAIT_PATCHER
    _LTP_WAIT_PATCHER = patch.object(master_file, "MARKET_DATA_LTP_WAIT_SECONDS", 0.0)
    _LTP_WAIT_PATCHER.start()


def tearDownModule():
    if _LTP_WAIT_PATCHER is not None:
        _LTP_WAIT_PATCHER.stop()


# The Flattrade helper is loaded separately so its low-level REST behaviour can
# be tested without starting the master runner or making any network requests.
flattrade_file_path = REPO_ROOT / "Dependencies" / "Flattrade API" / "flattrade_execution.py"
flattrade_module = None
if flattrade_file_path.is_file():
    flattrade_spec = importlib.util.spec_from_file_location(
        "flattrade_execution_under_test", flattrade_file_path
    )
    flattrade_module = importlib.util.module_from_spec(flattrade_spec)
    sys.modules["flattrade_execution_under_test"] = flattrade_module
    with _isolated_from_dotenv("flattrade_execution_under_test"):
        flattrade_spec.loader.exec_module(flattrade_module)

flattrade_diagnostic_path = (
    REPO_ROOT
    / "Dependencies"
    / "Flattrade API"
    / "diagnose_flattrade_symbol.py"
)
flattrade_diagnostic_module = None
if flattrade_diagnostic_path.is_file():
    flattrade_diagnostic_spec = importlib.util.spec_from_file_location(
        "diagnose_flattrade_symbol_under_test", flattrade_diagnostic_path
    )
    flattrade_diagnostic_module = importlib.util.module_from_spec(
        flattrade_diagnostic_spec
    )
    sys.modules["diagnose_flattrade_symbol_under_test"] = flattrade_diagnostic_module
    # The diagnostic imports its sibling module by name, just like a standalone
    # invocation. Temporarily expose the already-loaded, network-free test copy.
    with (
        patch.dict(sys.modules, {"flattrade_execution": flattrade_module}),
        _isolated_from_dotenv("diagnose_flattrade_symbol_under_test"),
    ):
        flattrade_diagnostic_spec.loader.exec_module(flattrade_diagnostic_module)

# The last module-level repository import. What the guards compare against.
_ENV_AFTER_REPO_IMPORTS = dict(os.environ)


# =============================================================================
# TEST SUITE: UTILITIES
# =============================================================================
class TestMasterFileUtilities(unittest.TestCase):
    """
    This class tests the small "helper" functions in the strategy file.
    Helper functions do basic jobs like safely converting text to numbers.
    """

    def test_safe_float(self):
        """Verify that strings are safely converted to decimals (floats), falling back on error."""
        self.assertEqual(master_file._safe_float("123.45"), 123.45)
        self.assertEqual(master_file._safe_float("abc", 10.0), 10.0)
        self.assertEqual(master_file._safe_float(None, 0.0), 0.0)

    def test_to_int_safe(self):
        """Verify that strings are safely converted to whole numbers (integers), falling back on error."""
        self.assertEqual(master_file._to_int_safe("123.45"), 123)
        self.assertEqual(master_file._to_int_safe("abc", 10), 10)
        self.assertEqual(master_file._to_int_safe(None, 0), 0)

    def test_infer_epoch_unit(self):
        """Ensure the system can guess if a timestamp is in seconds, ms, or us based on its size."""
        self.assertEqual(master_file._infer_epoch_unit(pd.Series([1672531200])), "s")
        self.assertEqual(master_file._infer_epoch_unit(pd.Series([1672531200000])), "ms")
        self.assertEqual(master_file._infer_epoch_unit(pd.Series([1672531200000000])), "us")

    def test_build_last_row_signature(self):
        """Test the fingerprinting mechanism used to detect if a candle's price has changed."""
        df = pd.DataFrame({
            "timestamp": ["2023-01-01 10:00:00"],
            "open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0]
        })
        sig = master_file.build_last_row_signature(df)
        self.assertIsNotNone(sig)
        self.assertEqual(sig[0], 1)
        self.assertEqual(sig[2], 100.0)
        self.assertEqual(sig[5], 102.0)

        self.assertIsNone(master_file.build_last_row_signature(None))
        self.assertIsNone(master_file.build_last_row_signature(pd.DataFrame()))


# =============================================================================
# TEST SUITE: SHARED MARKET DATA STORE
# =============================================================================
class TestSharedMarketDataStore(unittest.TestCase):
    """
    This tests the 'SharedMarketDataStore', which is like a central bulletin board.
    One thread fetches the data and pins it to the board, while the strategy threads
    read from it. We need to make sure the board works correctly.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()

    def test_update_and_get_ohlc(self):
        """Verify that simulated Open/High/Low/Close data is correctly saved and fetched from the store."""
        df = pd.DataFrame({
            "timestamp": ["2023-01-01 10:00:00"],
            "open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0]
        })
        snapshot = self.store.update("1", df)
        self.assertEqual(snapshot.timeframe, "1")

        fetched = self.store.get("1")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.timeframe, "1")
        self.assertEqual(fetched.frame.iloc[-1]["close"], 102.0)

    def test_ltp_cache(self):
        """Verify that the Last Traded Price (LTP) cache stores prices properly and ignores glitches."""
        self.store.update_ltp_map({("NSE_FNO", 1234): 150.5, ("IDX_I", 13): 20000.0})

        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)
        self.assertEqual(self.store.get_ltp_by_secid("IDX_I", 13), 20000.0)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 9999, fallback=10.0), 10.0)

        self.store.update_ltp_map({("NSE_FNO", 1234): -50.0})
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)

        self.store.update_ltp_map({("NSE_FNO", 1234): float("inf")})
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)

        self.store.update_ltp_map({("NSE_FNO", 1234): "not-a-price"})
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)

    def test_invalid_ohlc_does_not_replace_last_good_snapshot(self):
        """Publication is atomic: invalid replacement data leaves the prior snapshot intact."""
        good = pd.DataFrame({
            "timestamp": ["2026-05-15 10:00:00"],
            "open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0],
        })
        self.store.update("1", good)
        invalid = good.copy()
        invalid.loc[0, "close"] = float("inf")

        with self.assertRaises(master_file.MarketDataValidationError):
            self.store.update("1", invalid)

        self.assertEqual(self.store.get("1").frame.iloc[-1]["close"], 102.0)

    def test_subscriptions(self):
        """Check if option subscriptions can be correctly registered and unregistered."""
        sub = master_file.OptionSubscription(
            security_id=123, exchange_segment="NSE_FNO", trading_symbol="OPT1",
            right="CE", strike=20000.0, expiry=date(2023, 1, 26)
        )
        self.store.register_option_subscription(sub, owner_id="TEST")

        subs = self.store.snapshot_option_subscriptions()
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0].security_id, 123)

        self.store.unregister_option_subscription(
            "NSE_FNO",
            123,
            owner_id="TEST",
        )
        self.assertEqual(len(self.store.snapshot_option_subscriptions()), 0)


class TestWorkerMarketDataSafety(unittest.TestCase):
    """The feed gate and stale-feed unwind protect REAL money: live workers only.

    Operator decision (2026-07-17): a paper worker keeps entering and keeps its
    virtual position on the last-good snapshot -- the gate had blocked every
    paper strategy through the 17 Jul opening window while the feed warmed up.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            self.store,
            threading.Event(),
            MagicMock(),
        )

    def test_live_entry_is_blocked_until_feed_recovers(self):
        self.worker.live_trading = True
        self.store.begin_market_data_monitoring()
        with patch.object(self.worker, "_get_underlying_spot") as get_spot:
            self.assertFalse(self.worker.enter_position("LONG", 22500.0))
        get_spot.assert_not_called()

    def test_paper_entry_allowed_while_feed_unhealthy(self):
        """A paper (virtual) worker sails through the feed gate: the entry
        attempt must reach the spot lookup instead of being blocked."""
        self.assertFalse(self.worker.live_trading)
        self.store.begin_market_data_monitoring()
        with patch.object(self.worker, "_get_underlying_spot", return_value=0.0) as get_spot:
            # Returns False further down (no spot LTP in this synthetic setup),
            # but the market-data gate itself must have been passed.
            self.assertFalse(self.worker.enter_position("LONG", 22500.0))
        get_spot.assert_called_once()

    def test_thirty_second_unhealthy_state_invokes_square_off_for_live(self):
        self.worker.live_trading = True
        health = MagicMock(
            monitoring=True,
            entry_allowed=False,
            liquidation_required=True,
            healthy_streak=0,
            unhealthy_seconds=31.0,
            reasons=("LTP IDX_I/13 is stale (41.0s)",),
        )
        self.worker.pos.active = True
        self.worker.exit_position = MagicMock()
        self.worker._flatten_additional_positions = MagicMock()
        self.worker._sweep_orphan_live_legs = MagicMock()

        with patch.object(self.store.market_data_health, "snapshot", return_value=health):
            consumed = self.worker._handle_market_data_health()

        self.assertTrue(consumed)
        self.worker.exit_position.assert_called_once_with("MARKET_DATA_UNHEALTHY")
        self.worker._flatten_additional_positions.assert_called_once_with(
            "MARKET_DATA_UNHEALTHY"
        )
        self.worker._sweep_orphan_live_legs.assert_called_once_with(force=True)

    def test_paper_worker_skips_market_data_square_off(self):
        """A paper worker's virtual position must survive a 30s+ feed outage:
        no forced close, no orphan sweep, and the poll is NOT consumed (the
        strategy keeps running on the last-good snapshot)."""
        self.assertFalse(self.worker.live_trading)
        health = MagicMock(
            monitoring=True,
            entry_allowed=False,
            liquidation_required=True,
            healthy_streak=0,
            unhealthy_seconds=31.0,
            reasons=("LTP IDX_I/13 is stale (41.0s)",),
        )
        self.worker.pos.active = True
        self.worker.exit_position = MagicMock()
        self.worker._flatten_additional_positions = MagicMock()
        self.worker._sweep_orphan_live_legs = MagicMock()

        with patch.object(self.store.market_data_health, "snapshot", return_value=health):
            consumed = self.worker._handle_market_data_health()

        self.assertFalse(consumed)
        self.worker.exit_position.assert_not_called()
        self.worker._flatten_additional_positions.assert_not_called()
        self.worker._sweep_orphan_live_legs.assert_not_called()
        # The 30s+ outage is still logged once for the operator's audit trail.
        self.assertTrue(self.worker._market_data_liquidation_logged)

    def test_unhealthy_primary_close_error_cannot_skip_other_exposure(self):
        self.worker.live_trading = True
        health = MagicMock(
            monitoring=True,
            entry_allowed=False,
            liquidation_required=True,
            healthy_streak=0,
            unhealthy_seconds=31.0,
            reasons=("newest completed one-minute bar is stale",),
        )
        self.worker.pos.active = True
        self.worker.exit_position = MagicMock(side_effect=RuntimeError("primary close failed"))
        self.worker._flatten_additional_positions = MagicMock()
        self.worker._sweep_orphan_live_legs = MagicMock()

        with patch.object(self.store.market_data_health, "snapshot", return_value=health):
            consumed = self.worker._handle_market_data_health()

        self.assertTrue(consumed)
        self.worker._flatten_additional_positions.assert_called_once_with(
            "MARKET_DATA_UNHEALTHY"
        )
        self.worker._sweep_orphan_live_legs.assert_called_once_with(force=True)


class _CarryingTestWorker(master_file.AtmSingleLegStrategyWorker):
    """Minimal worker that opts in to the carry-on-shutdown hooks.

    The class attribute lets each test choose whether the "persist the
    legs to the durable book" step succeeds.
    """

    persist_ok = True

    def _carries_on_shutdown(self, reason: str) -> bool:
        """Always opt in to carrying, whatever the shutdown reason."""
        return True

    def _prepare_carry(self, reason: str) -> bool:
        """Record the reason and return ``persist_ok``, so a test decides whether the durable save 'worked'.
        """
        self.prepare_carry_calls = [*getattr(self, "prepare_carry_calls", []), reason]
        return self.persist_ok


class TestCarryOnShutdownHook(unittest.TestCase):
    """Overnight workers persist their legs and stop WITHOUT selling.

    Both hooks default to False, so every existing worker keeps flattening.
    """

    def _make(self, worker_class):
        """Build a store and a worker of ``worker_class`` with every order/sweep hook mocked, so a test can
        assert nothing was sold.
        """
        store = master_file.SharedMarketDataStore()
        worker = worker_class(store, threading.Event(), MagicMock())
        worker.pos.active = True
        worker.exit_position = MagicMock()
        worker._flatten_additional_positions = MagicMock()
        worker._sweep_orphan_live_legs = MagicMock()
        worker.publish_trade_event = MagicMock()
        return store, worker

    def test_carrying_worker_stops_without_flattening_after_persist(self):
        """When the legs are persisted, shutdown walks to STOPPED without one sell order (the overnight hold).
        """
        _store, worker = self._make(_CarryingTestWorker)
        worker.request_worker_shutdown("TIME_CUTOFF")

        worker._advance_shutdown_lifecycle()

        self.assertEqual(worker.prepare_carry_calls, ["TIME_CUTOFF"])
        worker.exit_position.assert_not_called()
        worker._flatten_additional_positions.assert_not_called()
        worker._sweep_orphan_live_legs.assert_not_called()
        self.assertIs(worker.lifecycle.snapshot().state, master_file.LifecycleState.STOPPED)

    def test_carrying_worker_flattens_when_persist_fails(self):
        """If persisting fails, the worker flattens as usual: a leg nothing remembers must never be held
        overnight.
        """
        _store, worker = self._make(_CarryingTestWorker)
        worker.persist_ok = False
        worker.request_worker_shutdown("TIME_CUTOFF")

        worker._advance_shutdown_lifecycle()

        # A leg that could not be recorded must not be held: sell it.
        worker.exit_position.assert_called_once_with("TIME_CUTOFF")
        worker._flatten_additional_positions.assert_called_once_with("TIME_CUTOFF")
        worker._sweep_orphan_live_legs.assert_called_once_with(force=True)

    def test_carrying_worker_flattens_when_prepare_carry_raises(self):
        """A crash inside the carry hook is treated like a failed persist, so the worker flattens instead of
        stalling in FLATTENING.
        """
        _store, worker = self._make(_CarryingTestWorker)
        worker._prepare_carry = MagicMock(side_effect=RuntimeError("disk full"))
        worker.request_worker_shutdown("TIME_CUTOFF")

        worker._advance_shutdown_lifecycle()

        worker.exit_position.assert_called_once_with("TIME_CUTOFF")
        worker._flatten_additional_positions.assert_called_once_with("TIME_CUTOFF")
        self.assertIsNot(worker.lifecycle.snapshot().state, master_file.LifecycleState.FLATTENING)

    def test_non_carrying_worker_shutdown_unchanged(self):
        """A worker that does not opt in keeps today's behaviour: both hooks default to False and shutdown
        flattens.
        """
        _store, worker = self._make(master_file.AtmSingleLegStrategyWorker)
        self.assertFalse(worker._carries_on_shutdown("TIME_CUTOFF"))
        self.assertFalse(worker._prepare_carry("TIME_CUTOFF"))
        worker.request_worker_shutdown("TIME_CUTOFF")

        worker._advance_shutdown_lifecycle()

        worker.exit_position.assert_called_once_with("TIME_CUTOFF")
        worker._flatten_additional_positions.assert_called_once_with("TIME_CUTOFF")
        worker._sweep_orphan_live_legs.assert_called_once_with(force=True)

    def test_feed_loss_blocks_entries_but_does_not_flatten_carrier(self):
        """On a dead feed a carrier blocks entries and is NOT flattened (selling blind is not a price decision
        it may make).
        """
        store, worker = self._make(_CarryingTestWorker)
        worker.live_trading = True
        health = MagicMock(
            monitoring=True,
            entry_allowed=False,
            liquidation_required=True,
            healthy_streak=0,
            unhealthy_seconds=31.0,
            reasons=("LTP IDX_I/13 is stale (41.0s)",),
        )
        worker._market_data_entries_allowed = MagicMock(return_value=False)

        with patch.object(store.market_data_health, "snapshot", return_value=health):
            consumed = worker._handle_market_data_health()

        self.assertTrue(consumed)
        worker._market_data_entries_allowed.assert_called_once()
        worker.exit_position.assert_not_called()
        worker._flatten_additional_positions.assert_not_called()
        worker._sweep_orphan_live_legs.assert_not_called()
        self.assertTrue(worker._market_data_liquidation_logged)
        actions = [c.args[0]["action"] for c in worker.publish_trade_event.call_args_list]
        self.assertIn("MARKET_DATA_HOLD_CARRIED", actions)
        self.assertNotIn("MARKET_DATA_AUTO_SQUARE_OFF", actions)

    def test_feed_loss_non_carrier_still_publishes_auto_square_off(self):
        """A normal worker on a dead feed still flattens and publishes MARKET_DATA_AUTO_SQUARE_OFF, unchanged by
        the carry feature.
        """
        store, worker = self._make(master_file.AtmSingleLegStrategyWorker)
        worker.live_trading = True
        health = MagicMock(
            monitoring=True, entry_allowed=False, liquidation_required=True,
            healthy_streak=0, unhealthy_seconds=31.0, reasons=("stale",),
        )
        with patch.object(store.market_data_health, "snapshot", return_value=health):
            worker._handle_market_data_health()
        actions = [c.args[0]["action"] for c in worker.publish_trade_event.call_args_list]
        self.assertIn("MARKET_DATA_AUTO_SQUARE_OFF", actions)
        worker.exit_position.assert_called_once_with("MARKET_DATA_UNHEALTHY")


# =============================================================================
# TEST SUITE: DATA CLASSES
# =============================================================================
class TestDataclasses(unittest.TestCase):
    """
    Dataclasses are like blueprints for storing structured information.
    Here we test if the blueprints assemble the objects correctly.
    """

    def test_paper_position(self):
        """Test that the PaperPosition container correctly stores properties of a single ongoing trade."""
        pos = master_file.PaperPosition(active=True, direction="LONG", quantity=50, entry_trade_price=105.5)
        self.assertTrue(pos.active)
        self.assertEqual(pos.direction, "LONG")
        self.assertEqual(pos.quantity, 50)
        self.assertEqual(pos.entry_trade_price, 105.5)

    def test_hedged_paper_position(self):
        """Test that HedgedPaperPosition correctly stores info about a spread trade with two legs."""
        pos = master_file.HedgedPaperPosition(
            active=True, direction="BULLISH",
            main_quantity=50, main_entry_price=160.0,
            hedge_quantity=50, hedge_entry_price=10.0
        )
        self.assertTrue(pos.active)
        self.assertEqual(pos.main_quantity, 50)
        self.assertEqual(pos.hedge_entry_price, 10.0)


# =============================================================================
# TEST SUITE: PURE HELPER FUNCTIONS (extends TestMasterFileUtilities)
# =============================================================================
class TestPureHelpers(unittest.TestCase):
    """
    Tests the small deterministic helpers in the master file that don't need
    any broker, store, or worker setup: time gates, env loaders, OHLC
    resampling, and column-name resolution.
    """

    def test_live_mirror_requires_confirmed_live_nifty_fill(self):
        """A paper fallback must never trigger a real BankNIFTY mirror order."""

        self.assertTrue(master_file._should_open_bnf_mirror(False, False))
        self.assertTrue(master_file._should_open_bnf_mirror(True, True))
        self.assertFalse(master_file._should_open_bnf_mirror(True, False))

    def test_indeterminate_alert_includes_escaped_broker_evidence(self):
        """Operators must see the exact exposure evidence in the Telegram alert."""

        message = master_file.format_trade_message(
            {
                "action": "INDETERMINATE_EXPOSURE",
                "strategy": "Unsafe & Test",
                "mode": "LIVE_INDETERMINATE",
                "side": "BUY",
                "symbol": "NIFTY<CE>",
                "order_id": "ORD<1>",
                "requested_quantity": 50,
                "filled_quantity": 20,
                "remaining_quantity": 30,
                "status": "PARTIAL",
                "broker_state": "OPEN&PENDING",
                "reason": "response <lost>",
            }
        )

        self.assertIn("NIFTY&lt;CE&gt;", message)
        self.assertIn("ORD&lt;1&gt;", message)
        self.assertIn("20 / 50", message)
        self.assertIn("remaining 30", message)
        self.assertIn("OPEN&amp;PENDING", message)
        self.assertIn("response &lt;lost&gt;", message)

    def test_exit_failed_alert_includes_escaped_reason(self):
        """A failed close alert is actionable only when its reason is visible."""

        message = master_file.format_trade_message(
            {
                "action": "EXIT_FAILED",
                "strategy": "Risk & Test",
                "mode": "LIVE_REJECTED",
                "direction": "LONG",
                "reason": "broker <rejected> & position remains open",
            }
        )

        self.assertIn("broker &lt;rejected&gt; &amp; position remains open", message)

    def test_env_str_strips_quotes_and_uses_default(self):
        """`_env_str` strips surrounding quotes and falls back when unset."""
        with patch.dict(os.environ, {"DUMMY_KEY": '"abc"'}, clear=False):
            self.assertEqual(master_file._env_str("DUMMY_KEY", "fallback"), "abc")
        with patch.dict(os.environ, {"DUMMY_KEY": "'xyz'"}, clear=False):
            self.assertEqual(master_file._env_str("DUMMY_KEY", "fallback"), "xyz")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DUMMY_KEY", None)
            self.assertEqual(master_file._env_str("DUMMY_KEY", "fallback"), "fallback")

    def test_env_float_handles_bad_input(self):
        """`_env_float` returns the default on garbage rather than crashing."""
        with patch.dict(os.environ, {"DUMMY_F": "1.5"}, clear=False):
            self.assertEqual(master_file._env_float("DUMMY_F", 9.9), 1.5)
        with patch.dict(os.environ, {"DUMMY_F": "not-a-number"}, clear=False):
            self.assertEqual(master_file._env_float("DUMMY_F", 9.9), 9.9)

    def test_env_int_handles_bad_input(self):
        """`_env_int` accepts float strings and falls back on garbage."""
        with patch.dict(os.environ, {"DUMMY_I": "12.7"}, clear=False):
            self.assertEqual(master_file._env_int("DUMMY_I", 0), 12)
        with patch.dict(os.environ, {"DUMMY_I": "junk"}, clear=False):
            self.assertEqual(master_file._env_int("DUMMY_I", 5), 5)

    def test_first_existing_col_case_insensitive(self):
        """`_first_existing_col` looks up case-insensitively and returns the first match."""
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close"])
        self.assertEqual(master_file._first_existing_col(df, ["open"]), "Open")
        self.assertEqual(master_file._first_existing_col(df, ["CLOSE"]), "Close")
        self.assertEqual(
            master_file._first_existing_col(df, ["missing", "high"]), "High"
        )
        self.assertIsNone(master_file._first_existing_col(df, ["volume"]))

    def test_is_before_time_and_after_time(self):
        """Time gates compare wall-clock against the supplied HH:MM threshold."""
        # Mock now() to 12:30 -> before 13:00, after 11:00.
        fake_now = datetime(2026, 5, 15, 12, 30, 0)
        with patch.object(master_file, "datetime") as mock_dt:
            mock_dt.now.return_value = fake_now
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
            self.assertTrue(master_file.is_before_time(13, 0))
            self.assertFalse(master_file.is_before_time(11, 0))
            self.assertTrue(master_file.is_after_time(11, 0))
            self.assertFalse(master_file.is_after_time(13, 0))

    def test_time_gates_convert_utc_now_to_ist(self):
        """Market cutoffs use Asia/Kolkata even when the host clock is UTC."""

        # 07:30 UTC is 13:00 IST. A host-local comparison would incorrectly
        # report that noon has not arrived yet.
        utc_now = datetime(2026, 5, 15, 7, 30, tzinfo=UTC)
        with patch.object(master_file, "datetime") as mock_dt:
            mock_dt.now.return_value = utc_now
            self.assertTrue(master_file.is_after_time(12, 0))
            self.assertFalse(master_file.is_before_time(12, 0))

    def test_resample_ohlc_from_1m_passthrough(self):
        """1-minute resampling is a no-op."""
        ohlc = pd.DataFrame({
            "timestamp": pd.date_range("2026-05-15 09:15", periods=3, freq="1min"),
            "open": [100, 101, 102],
            "high": [101, 102, 103],
            "low":  [99, 100, 101],
            "close": [101, 102, 103],
        })
        result = master_file.resample_ohlc_from_1m(ohlc, 1)
        self.assertEqual(len(result), 3)

    def test_resample_ohlc_from_1m_drops_incomplete_buckets(self):
        """Only fully-formed 5-min buckets (5 source bars) survive."""
        # 7 bars - one complete 5-min bucket (rows 0-4), one partial (rows 5-6).
        ts = pd.date_range("2026-05-15 09:15", periods=7, freq="1min")
        ohlc = pd.DataFrame({
            "timestamp": ts,
            "open":  [100, 101, 102, 103, 104, 105, 106],
            "high":  [101, 102, 103, 104, 105, 106, 107],
            "low":   [99,  100, 101, 102, 103, 104, 105],
            "close": [101, 102, 103, 104, 105, 106, 107],
        })
        result = master_file.resample_ohlc_from_1m(ohlc, 5)
        # Only the complete bucket survives.
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["open"], 100)
        self.assertEqual(result.iloc[0]["high"], 105)
        self.assertEqual(result.iloc[0]["low"], 99)
        self.assertEqual(result.iloc[0]["close"], 105)

    def test_resample_ohlc_raises_on_missing_columns(self):
        """Missing required OHLC columns is an error, not a silent skip."""
        ohlc = pd.DataFrame({"timestamp": [pd.Timestamp("2026-05-15 09:15")]})
        with self.assertRaises(ValueError):
            master_file.resample_ohlc_from_1m(ohlc, 5)

    def test_resample_rejects_count_complete_but_slot_incomplete_bucket(self):
        """A duplicate minute cannot hide a missing minute in a five-row bucket."""
        timestamps = pd.to_datetime([
            "2026-05-15 09:15", "2026-05-15 09:15", "2026-05-15 09:17",
            "2026-05-15 09:18", "2026-05-15 09:19",
        ])
        ohlc = pd.DataFrame({
            "timestamp": timestamps,
            "open": [100, 100, 102, 103, 104],
            "high": [101, 101, 103, 104, 105],
            "low": [99, 99, 101, 102, 103],
            "close": [100.5, 100.5, 102.5, 103.5, 104.5],
        })
        result = master_file.resample_ohlc_from_1m(ohlc, 5)
        self.assertTrue(result.empty)

    def test_color_pnl_text_static(self):
        """`_color_pnl_text` colors positive green, negative red, zero plain."""
        pos = master_file.BasePaperStrategyWorker._color_pnl_text(12.5)
        neg = master_file.BasePaperStrategyWorker._color_pnl_text(-3.2)
        zero = master_file.BasePaperStrategyWorker._color_pnl_text(0.0)
        self.assertIn("12.50", pos)
        self.assertIn(master_file.ANSI_GREEN, pos)
        self.assertIn("-3.20", neg)
        self.assertIn(master_file.ANSI_RED, neg)
        self.assertEqual(zero, "0.00")


# =============================================================================
# TEST SUITE: DHANHQ INTRADAY RESPONSE NORMALIZATION
# =============================================================================
class TestNormalizeDhanResponse(unittest.TestCase):
    """
    `normalize_dhan_intraday_response` parses every OHLC response from the
    broker. The downstream pipeline cannot survive a malformed shape so the
    parser is the first line of defense.
    """

    def _make_dict_resp(self, n_bars):
        """Build a valid dhanhq-style response with `n_bars` 1-min candles."""
        base_ts = int(datetime(2026, 5, 15, 9, 15, tzinfo=None).timestamp())
        return {
            "status": "success",
            "data": {
                "timestamp": [base_ts + i * 60 for i in range(n_bars)],
                "open":   [100.0 + i for i in range(n_bars)],
                "high":   [101.0 + i for i in range(n_bars)],
                "low":    [99.0 + i for i in range(n_bars)],
                "close":  [100.5 + i for i in range(n_bars)],
                "volume": [1000 for _ in range(n_bars)],
            },
        }

    def test_normalize_happy_path(self):
        """Well-formed response is normalized into a sorted, IST-localized frame."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 10)
        out = master_file.normalize_dhan_intraday_response(resp)
        self.assertEqual(
            list(out.columns), ["timestamp", "open", "high", "low", "close"]
        )
        self.assertGreaterEqual(len(out), master_file.MIN_BARS)
        # Sorted ascending.
        self.assertTrue(out["timestamp"].is_monotonic_increasing)
        # Timezone has been stripped (naive Asia/Kolkata time).
        self.assertTrue(
            all(ts.tzinfo is None for ts in pd.DatetimeIndex(out["timestamp"]))
        )

    def test_normalize_rejects_non_dict(self):
        """A non-dict response is unrecoverable - raise rather than corrupt."""
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response("not a dict")

    def test_normalize_rejects_failure_status(self):
        """Status != success raises with a remarks-bearing message."""
        with self.assertRaises(ValueError) as ctx:
            master_file.normalize_dhan_intraday_response(
                {"status": "failure", "remarks": "rate limit"}
            )
        self.assertIn("rate limit", str(ctx.exception))

    def test_normalize_rejects_missing_data(self):
        """Response with no `data` key is rejected."""
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response({"status": "success"})

    def test_normalize_rejects_missing_ohlc_columns(self):
        """A timestamp-only payload has no OHLC and must raise."""
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response(
                {"status": "success", "data": {"timestamp": [1672531200]}}
            )

    def test_normalize_rejects_too_few_bars(self):
        """Below-MIN_BARS frames are rejected to avoid corrupt warm-up."""
        resp = self._make_dict_resp(master_file.MIN_BARS - 5)
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response(resp)

    def test_normalize_rejects_non_finite_and_impossible_ohlc(self):
        """Infinity and impossible high/low geometry fail closed at ingestion."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 1)
        resp["data"]["close"][3] = float("inf")
        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(resp)

        resp = self._make_dict_resp(master_file.MIN_BARS + 1)
        resp["data"]["high"][3] = resp["data"]["close"][3] - 1.0
        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(resp)

    def test_normalize_rejects_mixed_epoch_units(self):
        """One millisecond value among second epochs cannot corrupt the whole timeline."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 1)
        resp["data"]["timestamp"][3] *= 1000
        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(resp)


# =============================================================================
# TEST SUITE: OPTION-CHAIN PARSERS (PCR/VWAP + Delta-0.2 workers)
# =============================================================================
class TestOptionChainParsers(unittest.TestCase):
    """
    Static parsers for the DhanHQ option-chain payload. Both are `@staticmethod`
    so they're trivial to test without instantiating their worker classes.
    """

    def _chain_resp(self):
        """A minimal but realistic /optionchain payload."""
        return {
            "status": "success",
            "data": {
                "last_price": 22411.85,
                "oc": {
                    "22000.000000": {
                        "ce": {"last_price": 481.7, "oi": 1000.0,
                               "greeks": {"delta": 0.74}},
                        "pe": {"last_price": 22.1, "oi": 2500.0,
                               "greeks": {"delta": -0.10}},
                    },
                    "22500.000000": {
                        "ce": {"last_price": 100.0, "oi": 1500.0,
                               "greeks": {"delta": 0.20}},
                        "pe": {"last_price": 80.0,  "oi": 3000.0,
                               "greeks": {"delta": -0.40}},
                    },
                    # Strike with both legs at zero OI - dropped from OI parser.
                    "23000.000000": {
                        "ce": {"last_price": 5.0, "oi": 0.0,
                               "greeks": {"delta": 0.05}},
                        "pe": {"last_price": 0.0,  "oi": 0.0,
                               "greeks": {"delta": -0.95}},
                    },
                },
            },
        }

    def test_parse_oi_happy_path(self):
        """OI parser flattens `oc` to {strike: {ce_oi, pe_oi}} and drops zero-OI strikes."""
        parsed = master_file.OpeningStrikePCRVWAPATRWorker._parse_option_chain_for_oi(
            self._chain_resp()
        )
        self.assertIn(22000.0, parsed)
        self.assertIn(22500.0, parsed)
        # 23000 has zero OI on both legs -> dropped.
        self.assertNotIn(23000.0, parsed)
        self.assertEqual(parsed[22000.0]["ce_oi"], 1000.0)
        self.assertEqual(parsed[22000.0]["pe_oi"], 2500.0)

    def test_parse_oi_rejects_bad_payloads(self):
        """Non-dict / failure-status / non-dict data all return {} cleanly."""
        parse = master_file.OpeningStrikePCRVWAPATRWorker._parse_option_chain_for_oi
        self.assertEqual(parse(None), {})
        self.assertEqual(parse({"status": "failure"}), {})
        self.assertEqual(parse({"status": "success", "data": "not a dict"}), {})
        # Status missing is treated as success (empty `oc`).
        self.assertEqual(parse({"data": {"oc": "not a dict"}}), {})

    def test_parse_deltas_happy_path(self):
        """Delta parser returns {strike: {ce: {delta, ltp}, pe: {delta, ltp}}}."""
        parsed = (
            master_file.Delta20HedgedSpreadWorker
            ._parse_option_chain_for_deltas(self._chain_resp())
        )
        self.assertEqual(parsed[22500.0]["ce"]["delta"], 0.20)
        self.assertEqual(parsed[22500.0]["ce"]["ltp"], 100.0)
        self.assertEqual(parsed[22500.0]["pe"]["delta"], -0.40)
        # Zero-LTP legs are dropped: 23000 PE has ltp=0 so its 'pe' key is absent.
        self.assertNotIn("pe", parsed.get(23000.0, {}))

    def test_pick_strike_by_delta_chooses_closest(self):
        """Picker returns the (strike, leg) with delta closest to the target."""
        parsed = {
            22000.0: {"ce": {"delta": 0.74, "ltp": 481.7}},
            22500.0: {"ce": {"delta": 0.20, "ltp": 100.0}},
            23000.0: {"ce": {"delta": 0.05, "ltp": 5.0}},
        }
        pick = master_file.Delta20HedgedSpreadWorker._pick_strike_by_delta(
            parsed, target_delta=0.20, right="ce"
        )
        self.assertEqual(pick[0], 22500.0)
        self.assertEqual(pick[1]["ltp"], 100.0)

    def test_pick_strike_by_delta_rejects_bad_right(self):
        """An invalid `right` returns None cleanly."""
        self.assertIsNone(
            master_file.Delta20HedgedSpreadWorker._pick_strike_by_delta(
                {}, target_delta=0.2, right="bogus"
            )
        )

    def test_pick_strike_by_delta_empty_chain(self):
        """No candidates -> None."""
        self.assertIsNone(
            master_file.Delta20HedgedSpreadWorker._pick_strike_by_delta(
                {}, target_delta=0.2, right="ce"
            )
        )


class TestOpeningStrikeEntryAcknowledgement(unittest.TestCase):
    """The one-shot setup belongs to a successful entry, not an emitted signal."""

    def setUp(self):
        self.worker = master_file.OpeningStrikePCRVWAPATRWorker(
            master_file.SharedMarketDataStore(),
            threading.Event(),
            MagicMock(),
        )
        self.worker.signal_engine = MagicMock()
        self.worker.signal_engine._entry_signal_sent = False
        self.worker.signal_engine.evaluate.return_value = (
            master_file.OPENING_STRIKE_LOGIC.NiftyOpeningStrikePCRVWAPATRDecision(
                action="BUY_CALL",
                signal_triggered=True,
                entry_underlying=25000.0,
            )
        )
        self.worker._build_option_chain_oi_change = MagicMock(
            return_value=pd.DataFrame({"strike": [25000.0]})
        )
        self.frame = pd.DataFrame(
            {
                "timestamp": [datetime(2026, 7, 16, 10, 0)],
                "open": [24990.0],
                "close": [25000.0],
            }
        )

    def test_failed_entry_does_not_consume_one_shot_signal(self):
        self.worker.enter_position = MagicMock(return_value=False)

        self.worker.process_strategy_frame(self.frame)

        self.worker.signal_engine.acknowledge_entry.assert_not_called()

    def test_successful_entry_consumes_one_shot_signal(self):
        self.worker.enter_position = MagicMock(return_value=True)

        self.worker.process_strategy_frame(self.frame)

        self.worker.signal_engine.acknowledge_entry.assert_called_once_with()


# =============================================================================
# TEST SUITE: OPTIONS CONTRACT RESOLVER
# =============================================================================
class TestOptionsContractResolver(unittest.TestCase):
    """
    Resolver tests use a small synthetic instrument-master CSV in a temp dir.
    The CSV's required columns (EXCH_ID, SEGMENT, INSTRUMENT, SYMBOL_NAME,
    SM_EXPIRY_DATE, SECURITY_ID, STRIKE_PRICE, OPTION_TYPE) match the real
    DhanHQ master schema.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.csv_path = Path(cls.tmpdir.name) / "all_instrument 1.csv"
        # Use far-future expiries so the resolver's `expiry >= today` filter
        # always passes regardless of when the test is run.
        cls.exp1 = (date.today() + timedelta(days=7)).isoformat()
        cls.exp2 = (date.today() + timedelta(days=14)).isoformat()
        cls.exp3 = (date.today() + timedelta(days=21)).isoformat()
        rows = []
        sec = 10000
        for exp in (cls.exp1, cls.exp2, cls.exp3):
            for strike in (22000, 22500, 23000, 23500):
                for right in ("CE", "PE"):
                    rows.append({
                        "EXCH_ID": "NSE",
                        "SEGMENT": "D",
                        "INSTRUMENT": "OPTIDX",
                        "SYMBOL_NAME": f"NIFTY-{exp}-{strike}-{right}",
                        "DISPLAY_NAME": f"NIFTY {exp} {strike} {right}",
                        "SM_EXPIRY_DATE": exp,
                        "LOT_SIZE": "50",
                        "SECURITY_ID": str(sec),
                        "STRIKE_PRICE": str(strike),
                        "OPTION_TYPE": right,
                        "UNDERLYING_SYMBOL": "NIFTY",
                    })
                    sec += 1
        pd.DataFrame(rows).to_csv(cls.csv_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def _make_resolver(self):
        import logging
        log = logging.getLogger("test_resolver")
        glob_pattern = str(Path(self.tmpdir.name) / "all_instrument *.csv")
        return master_file.OptionsContractResolver(
            underlying="NIFTY",
            instrument_master_glob=glob_pattern,
            log=log,
        )

    def test_get_target_expiry_returns_second_expiry(self):
        """next-next expiry = the second future expiry."""
        resolver = self._make_resolver()
        self.assertEqual(resolver.get_target_expiry().isoformat(), self.exp2)

    def test_get_current_week_expiry_returns_first_expiry(self):
        """Current-week expiry = the first future expiry."""
        resolver = self._make_resolver()
        self.assertEqual(resolver.get_current_week_expiry().isoformat(), self.exp1)

    def test_get_atm_option_long_returns_ce(self):
        """LONG -> CE at the strike nearest to spot."""
        resolver = self._make_resolver()
        contract = resolver.get_atm_option(spot_price=22510.0, direction="LONG")
        self.assertEqual(contract["option_type"], "CE")
        self.assertEqual(contract["strike"], 22500.0)
        self.assertEqual(contract["lot_size"], 50)
        self.assertEqual(contract["exchange_segment"], master_file.OPTION_EXCHANGE_SEGMENT)

    def test_get_atm_option_short_returns_pe(self):
        """SHORT -> PE at the strike nearest to spot."""
        resolver = self._make_resolver()
        contract = resolver.get_atm_option(spot_price=22510.0, direction="SHORT")
        self.assertEqual(contract["option_type"], "PE")
        self.assertEqual(contract["strike"], 22500.0)

    def test_get_atm_option_rejects_invalid_direction(self):
        """Direction must be LONG or SHORT - anything else raises."""
        resolver = self._make_resolver()
        with self.assertRaises(ValueError):
            resolver.get_atm_option(spot_price=22500.0, direction="UPWARD")

    def test_get_atm_option_rejects_invalid_spot(self):
        """Non-positive spot is rejected."""
        resolver = self._make_resolver()
        with self.assertRaises(ValueError):
            resolver.get_atm_option(spot_price=0, direction="LONG")

    def test_list_puts_for_expiry(self):
        """`list_puts_for_expiry` returns PE rows for the given expiry only."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        puts = resolver.list_puts_for_expiry(exp)
        self.assertEqual(len(puts), 4)  # 4 strikes
        self.assertTrue((puts["option_type"] == "PE").all())
        # Sorted ascending by strike.
        self.assertTrue(puts["strike"].is_monotonic_increasing)

    def test_pick_put_by_target_premium(self):
        """Pick the PE whose LTP is closest to the target premium."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        puts = resolver.list_puts_for_expiry(exp)
        ltp_map = {
            (master_file.OPTION_EXCHANGE_SEGMENT, int(row["security_id"])): ltp
            for row, ltp in zip(
                [r for _, r in puts.iterrows()],
                [10.0, 50.0, 160.0, 350.0],
                strict=False,
            )
        }
        pick = resolver.pick_put_by_target_premium(
            puts, ltp_map, target_premium=160.0
        )
        self.assertEqual(pick["option_type"], "PE")
        self.assertAlmostEqual(pick["entry_ltp"], 160.0)

    def test_pick_call_by_target_premium_excludes_used_strike(self):
        """`exclude_security_ids` prevents picking the same strike twice."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        calls = resolver.list_calls_for_expiry(exp)
        ltp_map = {
            (master_file.OPTION_EXCHANGE_SEGMENT, int(row["security_id"])): ltp
            for row, ltp in zip(
                [r for _, r in calls.iterrows()],
                [350.0, 160.0, 50.0, 10.0],
                strict=False,
            )
        }
        # First pick - landed at the 160-Rs strike.
        first = resolver.pick_call_by_target_premium(
            calls, ltp_map, target_premium=160.0
        )
        # Exclude that sec_id; the next-closest should win.
        second = resolver.pick_call_by_target_premium(
            calls,
            ltp_map,
            target_premium=160.0,
            exclude_security_ids={int(first["security_id"])},
        )
        self.assertNotEqual(first["security_id"], second["security_id"])

    def test_get_option_for_strike(self):
        """Exact (expiry, strike, right) lookup returns the matching row."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        result = resolver.get_option_for_strike(exp, 22500.0, "CE")
        self.assertIsNotNone(result)
        self.assertEqual(result["strike"], 22500.0)
        self.assertEqual(result["option_type"], "CE")

    def test_get_option_for_strike_out_of_range(self):
        """A strike far outside the listed range returns None, not a raise."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        self.assertIsNone(resolver.get_option_for_strike(exp, 50000.0, "CE"))


# =============================================================================
# TEST SUITE: RESOLVER PER-UNDERLYING FILTER + MIRROR EXPIRY RULE (BNF-001)
# =============================================================================
class TestOptionsContractResolverUnderlyings(unittest.TestCase):
    """
    BNF-001 regression suite. The instrument-master filter used to hardcode
    `~startswith("BANKNIFTY-")`-style exclusions regardless of the resolver's
    own underlying, so a BANKNIFTY resolver could never see a single row
    ("No valid BANKNIFTY option rows found" even though the CSV had them).
    These tests pin the fixed behaviour: each resolver sees ONLY its own
    underlying's rows, and the SL Hunting mirror's monthly-rollover expiry
    picker chooses the current expiry unless it is about to expire.
    """

    @staticmethod
    def _option_rows(underlying: str, expiries, strikes, lot_size: str, sec_start: int):
        """Build DhanHQ-master-schema rows for one underlying (CE+PE per strike)."""
        rows = []
        sec = sec_start
        for exp in expiries:
            for strike in strikes:
                for right in ("CE", "PE"):
                    rows.append({
                        "EXCH_ID": "NSE",
                        "SEGMENT": "D",
                        "INSTRUMENT": "OPTIDX",
                        "SYMBOL_NAME": f"{underlying}-{exp}-{strike}-{right}",
                        "DISPLAY_NAME": f"{underlying} {exp} {strike} {right}",
                        "SM_EXPIRY_DATE": str(exp),
                        "LOT_SIZE": lot_size,
                        "SECURITY_ID": str(sec),
                        "STRIKE_PRICE": str(strike),
                        "OPTION_TYPE": right,
                        "UNDERLYING_SYMBOL": underlying,
                    })
                    sec += 1
        return rows

    def _write_master(self, rows) -> tempfile.TemporaryDirectory:
        """Write one synthetic instrument master; caller owns the tempdir."""
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        pd.DataFrame(rows).to_csv(Path(tmpdir.name) / "all_instrument 1.csv", index=False)
        return tmpdir

    def _resolver(self, tmpdir, underlying: str):
        import logging
        return master_file.OptionsContractResolver(
            underlying=underlying,
            instrument_master_glob=str(Path(tmpdir.name) / "all_instrument *.csv"),
            log=logging.getLogger("test_resolver_underlyings"),
        )

    def _mixed_master(self):
        """One CSV holding NIFTY + BANKNIFTY + FINNIFTY rows over two expiries."""
        self.exp_first = date.today() + timedelta(days=10)
        self.exp_second = date.today() + timedelta(days=40)
        expiries = (self.exp_first.isoformat(), self.exp_second.isoformat())
        rows = (
            self._option_rows("NIFTY", expiries, (24200, 24300, 24400), "75", 20000)
            + self._option_rows("BANKNIFTY", expiries, (57800, 57900, 58000), "35", 30000)
            + self._option_rows("FINNIFTY", expiries, (26300, 26400), "65", 40000)
        )
        return self._write_master(rows)

    def test_banknifty_resolver_returns_banknifty_atm_contract(self):
        """A BANKNIFTY resolver must resolve a BANKNIFTY contract from a mixed master."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        contract = resolver.get_atm_option(spot_price=57910.0, direction="LONG")
        self.assertTrue(str(contract["trading_symbol"]).startswith("BANKNIFTY-"))
        self.assertEqual(contract["option_type"], "CE")
        self.assertEqual(contract["strike"], 57900.0)
        self.assertEqual(contract["lot_size"], 35)

    def test_banknifty_chain_contains_only_banknifty_rows(self):
        """The BANKNIFTY chain must include every BNF row and nothing else."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        chain = resolver._load_option_chain()
        self.assertEqual(len(chain), 12)  # 2 expiries x 3 strikes x CE/PE
        self.assertTrue(chain["trading_symbol"].str.startswith("BANKNIFTY-").all())

    def test_nifty_resolver_excludes_other_underlyings(self):
        """The NIFTY chain must still exclude BANKNIFTY/FINNIFTY rows (regression lock)."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "NIFTY")
        chain = resolver._load_option_chain()
        self.assertEqual(len(chain), 12)  # 2 expiries x 3 strikes x CE/PE
        self.assertTrue(chain["trading_symbol"].str.startswith("NIFTY-").all())

    def test_get_atm_option_accepts_explicit_expiry(self):
        """An explicit expiry overrides the default next-next rule (mirror wiring)."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "NIFTY")
        contract = resolver.get_atm_option(
            spot_price=24310.0, direction="LONG", expiry_date=self.exp_first
        )
        self.assertEqual(contract["expiry_date"], self.exp_first)
        # And the default still lands on the next-next expiry.
        default_contract = resolver.get_atm_option(spot_price=24310.0, direction="LONG")
        self.assertEqual(default_contract["expiry_date"], self.exp_second)

    def _bnf_two_expiry_master(self, days_to_first: int, days_to_second: int = 40):
        self.exp_near = date.today() + timedelta(days=days_to_first)
        self.exp_far = date.today() + timedelta(days=days_to_second)
        rows = self._option_rows(
            "BANKNIFTY",
            (self.exp_near.isoformat(), self.exp_far.isoformat()),
            (57900,),
            "35",
            30000,
        )
        return self._write_master(rows)

    def test_nearest_monthly_expiry_when_far(self):
        """Plenty of time left -> the nearest expiry."""
        tmpdir = self._bnf_two_expiry_master(days_to_first=10)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_near)

    def test_nearest_monthly_expiry_never_rolls_in_expiry_week(self):
        """BNF-002: even deep inside expiry week the mirror must NOT roll to the
        next month -- Kotak rejects MIS orders on next-month contracts, which
        silently killed the live mirror leg. Expiry week is handled on the
        strike axis instead (see the ITM tests below)."""
        tmpdir = self._bnf_two_expiry_master(days_to_first=3)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_near)
        self.assertNotEqual(resolver.get_nearest_monthly_expiry(), self.exp_far)

    def test_nearest_monthly_expiry_on_expiry_day_itself(self):
        """Expiry day (0 days left) still resolves to that same expiry."""
        tmpdir = self._bnf_two_expiry_master(days_to_first=0)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_near)

    def test_nearest_monthly_expiry_returns_only_expiry_when_single(self):
        """With a single listed expiry, return it."""
        self.exp_only = date.today() + timedelta(days=3)
        rows = self._option_rows("BANKNIFTY", (self.exp_only.isoformat(),), (57900,), "35", 30000)
        tmpdir = self._write_master(rows)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_only)

    def test_itm_option_uses_banknifty_100_point_step_on_correct_side(self):
        """BNF-002: 4-step ITM on BankNIFTY must move 400 points (100-pt grid),
        and to the correct side -- CE below spot, PE above it.

        Uses a WIDE strike ladder so the ITM strike is genuinely listed; a narrow
        ladder would only exercise the closest-available fallback and hide a
        wrong step size or a flipped sign.
        """
        self.exp_wide = date.today() + timedelta(days=20)
        rows = self._option_rows(
            "BANKNIFTY",
            (self.exp_wide.isoformat(),),
            tuple(range(57400, 58601, 100)),
            "35",
            30000,
        )
        tmpdir = self._write_master(rows)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        # Spot 58000 is already on the grid: ATM 58000, 4 steps ITM CE -> 57600.
        ce = resolver.get_itm_option(58000.0, "LONG", 4, expiry_date=self.exp_wide)
        self.assertEqual(ce["option_type"], "CE")
        self.assertEqual(ce["target_strike"], 57600.0)
        self.assertEqual(ce["strike"], 57600.0)   # listed, so taken exactly
        self.assertLess(ce["strike"], 58000.0)    # ITM calls sit below spot
        # ...and for a PE it targets 58400 (above spot).
        pe = resolver.get_itm_option(58000.0, "SHORT", 4, expiry_date=self.exp_wide)
        self.assertEqual(pe["option_type"], "PE")
        self.assertEqual(pe["target_strike"], 58400.0)
        self.assertEqual(pe["strike"], 58400.0)
        self.assertGreater(pe["strike"], 58000.0)  # ITM puts sit above spot

    def test_itm_option_zero_steps_is_atm_and_negative_rejected(self):
        """0 steps degenerates to ATM; a negative step count is a programming error."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        atm = resolver.get_atm_option(57960.0, "LONG", expiry_date=self.exp_first)
        itm0 = resolver.get_itm_option(57960.0, "LONG", 0, expiry_date=self.exp_first)
        self.assertEqual(itm0["strike"], atm["strike"])
        with self.assertRaises(ValueError):
            resolver.get_itm_option(57960.0, "LONG", -1, expiry_date=self.exp_first)

    def test_banknifty_atm_uses_100_point_strike_step(self):
        """BankNIFTY strikes are 100-point. A 57,960 spot must resolve to the
        nearest listed 58,000 -- the old global 50-point seed rounded to 57,950,
        which ties 57,900/58,000 and the lower-strike tie-break wrongly bought
        57,900 (Codex P2 on PR #40)."""
        tmpdir = self._mixed_master()  # BANKNIFTY strikes 57800/57900/58000
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        contract = resolver.get_atm_option(spot_price=57960.0, direction="LONG")
        self.assertEqual(contract["strike"], 58000.0)
        self.assertEqual(contract["atm_strike_rounded"], 58000.0)

    def test_nifty_atm_keeps_50_point_strike_step(self):
        """NIFTY must be untouched: a 50-point step still seeds the ATM strike,
        so a spot 40 points above a strike rounds up to it."""
        exp = (date.today() + timedelta(days=10)).isoformat()
        rows = self._option_rows("NIFTY", (exp,), (24950, 25000, 25050), "75", 20000)
        tmpdir = self._write_master(rows)
        resolver = self._resolver(tmpdir, "NIFTY")
        # 24,990 rounds to 25,000 on a 50-step; a 100-step would wrongly seed 25,000
        # too here, so use 24,940 -> 50-step seeds 24,950 (its nearest listed strike).
        contract = resolver.get_atm_option(spot_price=24940.0, direction="LONG", expiry_date=date.fromisoformat(exp))
        self.assertEqual(contract["strike"], 24950.0)


# =============================================================================
# TEST SUITE: DHAN BROKER CLIENT (mocked dhanhq SDK)
# =============================================================================
class TestDhanBrokerClient(unittest.TestCase):
    """
    Tests the thin wrapper around the `dhanhq` SDK. We don't hit a real
    network; the underlying SDK methods (`intraday_minute_data`, `ticker_data`,
    `option_chain`) are replaced with MagicMocks that return canned dicts.
    """

    def _make_broker(self):
        broker = master_file.DhanBrokerClient.__new__(master_file.DhanBrokerClient)
        broker.dhan = MagicMock()
        broker._dhan_context = MagicMock()
        return broker

    def test_fetch_index_1m_ohlc_normalizes_response(self):
        """The wrapper delegates to `normalize_dhan_intraday_response`."""
        broker = self._make_broker()
        base_ts = int(datetime(2026, 5, 15, 9, 15).timestamp())
        n = master_file.MIN_BARS + 5
        broker.dhan.intraday_minute_data.return_value = {
            "status": "success",
            "data": {
                "timestamp": [base_ts + i * 60 for i in range(n)],
                "open":   [100.0 + i for i in range(n)],
                "high":   [101.0 + i for i in range(n)],
                "low":    [99.0 + i for i in range(n)],
                "close":  [100.5 + i for i in range(n)],
            },
        }
        out = broker.fetch_index_1m_ohlc(
            security_id=13, exchange_segment="IDX_I", instrument_type="INDEX",
            lookback_days=2,
        )
        self.assertGreaterEqual(len(out), master_file.MIN_BARS)
        broker.dhan.intraday_minute_data.assert_called_once()

    def test_fetch_ltp_map_flattens_response(self):
        """The wrapper flattens nested dict shape into (segment, sec_id) -> price."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {
            "status": "success",
            "data": {
                "NSE_FNO": {"49081": {"last_price": 150.5}},
                "IDX_I":   {"13":    {"last_price": 22500.0}},
            },
        }
        result = broker.fetch_ltp_map({
            "NSE_FNO": [49081],
            "IDX_I":   [13],
        })
        self.assertEqual(result[("NSE_FNO", 49081)], 150.5)
        self.assertEqual(result[("IDX_I", 13)], 22500.0)

    def test_fetch_ltp_map_unwraps_double_nested_data(self):
        """DhanHQ sometimes wraps response in {data: {data: {...}}}; unwrap it."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {
            "status": "success",
            "data": {
                "data": {
                    "NSE_FNO": {"49081": {"last_price": 150.5}},
                },
            },
        }
        result = broker.fetch_ltp_map({"NSE_FNO": [49081]})
        self.assertEqual(result[("NSE_FNO", 49081)], 150.5)

    def test_fetch_ltp_map_drops_negative_and_zero_prices(self):
        """Non-positive prices are silently dropped (data quality guard)."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {
            "status": "success",
            "data": {
                "NSE_FNO": {
                    "49081": {"last_price": 150.5},
                    "49082": {"last_price": 0.0},
                    "49083": {"last_price": -10.0},
                },
            },
        }
        result = broker.fetch_ltp_map({"NSE_FNO": [49081, 49082, 49083]})
        self.assertIn(("NSE_FNO", 49081), result)
        self.assertNotIn(("NSE_FNO", 49082), result)
        self.assertNotIn(("NSE_FNO", 49083), result)

    def test_fetch_ltp_map_empty_request_short_circuits(self):
        """No ids in request -> no API call, empty result."""
        broker = self._make_broker()
        result = broker.fetch_ltp_map({"NSE_FNO": []})
        self.assertEqual(result, {})
        broker.dhan.ticker_data.assert_not_called()

    def test_fetch_ltp_map_failure_status_returns_empty(self):
        """A failure-status response is treated as 'no data' rather than raising."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {"status": "failure"}
        self.assertEqual(broker.fetch_ltp_map({"NSE_FNO": [49081]}), {})

    def test_fetch_option_chain_unwraps_envelope(self):
        """SDK wraps {status, data: <api_response>}; wrapper returns the inner data."""
        broker = self._make_broker()
        inner = {"status": "success", "data": {"last_price": 22500.0, "oc": {}}}
        broker.dhan.option_chain.return_value = {"status": "success", "data": inner}
        out = broker.fetch_option_chain(
            under_security_id=13,
            under_exchange_segment="IDX_I",
            expiry=date.today() + timedelta(days=7),
        )
        # The wrapper returns the inner dict (one level peeled).
        self.assertEqual(out, inner)


# =============================================================================
# TEST SUITE: CENTRAL MARKET DATA FETCHER
# =============================================================================
class TestCentralMarketDataFetcher(unittest.TestCase):
    """
    Fetcher tests use a mocked broker so no real API calls are made. We
    verify that the fetcher builds the right LTP-request batch and pushes
    snapshots into the store correctly.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.fetcher = master_file.CentralMarketDataFetcher(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )

    def test_fetch_ohlc_rejects_non_1min_timeframe(self):
        """Source data is always 1-min; higher TFs are derived per-worker."""
        with self.assertRaises(ValueError):
            self.fetcher.fetch_ohlc("5")

    def test_fetch_ohlc_delegates_to_broker(self):
        """`fetch_ohlc('1')` calls `broker.fetch_index_1m_ohlc` once."""
        expected_df = pd.DataFrame(
            {"timestamp": pd.date_range("2026-05-15 09:15", periods=1, freq="1min"),
             "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]}
        )
        self.broker.fetch_index_1m_ohlc.return_value = expected_df
        result = self.fetcher.fetch_ohlc("1")
        self.broker.fetch_index_1m_ohlc.assert_called_once()
        self.assertTrue(result.equals(expected_df))

    def test_refresh_index_and_option_ltps_includes_subscriptions(self):
        """All subscribed option sec_ids are batched into one ticker_data call."""
        sub_ce = master_file.OptionSubscription(
            security_id=49081, exchange_segment="NSE_FNO",
            trading_symbol="OPT_CE", right="CE", strike=22500.0,
            expiry=date.today() + timedelta(days=7),
        )
        sub_pe = master_file.OptionSubscription(
            security_id=49082, exchange_segment="NSE_FNO",
            trading_symbol="OPT_PE", right="PE", strike=22500.0,
            expiry=date.today() + timedelta(days=7),
        )
        self.store.register_option_subscription(sub_ce, owner_id="TEST")
        self.store.register_option_subscription(sub_pe, owner_id="TEST")
        self.broker.fetch_ltp_map.return_value = {
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
             master_file.NIFTY_INDEX_SECURITY_ID): 22500.0,
            ("NSE_FNO", 49081): 100.0,
            ("NSE_FNO", 49082): 80.0,
        }
        self.fetcher.refresh_index_and_option_ltps()

        # The single call should include both subscribed legs PLUS the index.
        args, _ = self.broker.fetch_ltp_map.call_args
        request = args[0]
        self.assertIn(master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, request)
        self.assertIn("NSE_FNO", request)
        self.assertCountEqual(request["NSE_FNO"], [49081, 49082])

        # Returned LTPs were pushed into the store.
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49081), 100.0)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49082), 80.0)

    def test_refresh_swallows_broker_exceptions(self):
        """A broker failure must not propagate or kill the fetcher loop."""
        self.broker.fetch_ltp_map.side_effect = RuntimeError("network down")
        try:
            self.fetcher.refresh_index_and_option_ltps()
        except RuntimeError:
            self.fail("refresh_index_and_option_ltps should swallow broker errors")

    def test_rest_fetcher_marks_its_newest_candle_as_official(self):
        """Pure REST mode must satisfy the same watermark contract as true-up."""

        latest = pd.Timestamp("2026-08-12 09:29:00")
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [latest],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
            }
        )
        self.broker.fetch_ltp_map.return_value = {}

        # Stop after one real fetcher cycle.  Only the waiting primitive is
        # replaced; OHLC publication and SharedMarketDataStore remain real.
        self.stop_event.wait = MagicMock(side_effect=lambda _seconds: self.stop_event.set())
        self.fetcher.run()

        self.assertEqual(self.store.get("1").official_candle_ts, latest)

    def test_rest_publication_does_not_certify_a_provisional_final_minute(self):
        """A 09:29 request cannot claim its 09:29 REST row is final evidence."""

        request_started_at = datetime(2026, 8, 13, 9, 29, 59)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-08-13 09:28"), pd.Timestamp("2026-08-13 09:29")],
                "open": [100.0, 101.0],
                "high": [101.0, 102.0],
                "low": [99.0, 100.0],
                "close": [100.5, 101.5],
            }
        )
        self.broker.fetch_ltp_map.return_value = {}
        self.stop_event.wait = MagicMock(side_effect=lambda _seconds: self.stop_event.set())

        request_started_ist = request_started_at.replace(
            tzinfo=master_file.IST_TIMEZONE
        )
        with patch.object(master_file, "_ist_now", return_value=request_started_ist):
            self.fetcher.run()

        snapshot = self.store.get("1")
        self.assertEqual(snapshot.official_completed_minutes, frozenset({pd.Timestamp("2026-08-13 09:28")}))
        self.assertEqual(snapshot.official_candle_ts, pd.Timestamp("2026-08-13 09:28"))


# =============================================================================
# TEST SUITE: MARKET DATA SOURCE SELECTOR
# =============================================================================
class TestMarketDataHttpTimeout(unittest.TestCase):
    """
    The dhanhq SDK ships a 60-second HTTP default. The execution adapter already
    overrides it; the market-data client must too, so one slow Dhan response can
    never park a producer thread for a full minute.
    """

    def test_broker_client_bounds_sdk_http_timeout(self):
        http = MagicMock()
        http.timeout = 60
        with (
            patch.object(master_file, "DhanContext") as ctx_cls,
            patch.object(master_file, "dhanhq"),
        ):
            ctx_cls.return_value.get_dhan_http.return_value = http
            master_file.DhanBrokerClient("client", "token")
        self.assertEqual(http.timeout, master_file.MARKET_DATA_HTTP_TIMEOUT_SECONDS)
        self.assertLessEqual(master_file.MARKET_DATA_HTTP_TIMEOUT_SECONDS, 15)

    def test_missing_http_layer_does_not_crash_startup(self):
        """DhanContext can hand back a half-built object; degrade, don't crash."""
        with (
            patch.object(master_file, "DhanContext") as ctx_cls,
            patch.object(master_file, "dhanhq"),
        ):
            ctx_cls.return_value.get_dhan_http.return_value = None
            master_file.DhanBrokerClient("client", "token")  # must not raise


class TestMarketDataSourceSelector(unittest.TestCase):
    """
    The MARKET_DATA_SOURCE env flag picks the producer class. Anything that is
    not exactly "WEBSOCKET" must FAIL CLOSED to the battle-tested REST poller.
    """

    def test_rest_selects_central_fetcher(self):
        with patch.object(master_file, "MARKET_DATA_SOURCE", "REST"):
            self.assertIs(
                master_file._select_market_data_fetcher_class(),
                master_file.CentralMarketDataFetcher,
            )

    def test_websocket_selects_ws_fetcher(self):
        with patch.object(master_file, "MARKET_DATA_SOURCE", "WEBSOCKET"):
            self.assertIs(
                master_file._select_market_data_fetcher_class(),
                master_file.WebSocketMarketDataFetcher,
            )

    def test_unknown_value_fails_closed_to_rest(self):
        for bad_value in ("WEBSOKET", "ws", "", "TICKS"):
            with patch.object(master_file, "MARKET_DATA_SOURCE", bad_value):
                self.assertIs(
                    master_file._select_market_data_fetcher_class(),
                    master_file.CentralMarketDataFetcher,
                    bad_value,
                )


# =============================================================================
# TEST SUITE: STORE LTP FRESHNESS TOUCH (websocket health support)
# =============================================================================
class TestSharedMarketDataStoreLtpFreshnessTouch(unittest.TestCase):
    """
    `touch_ltp_freshness` re-stamps cached LTPs as fresh while the websocket
    connection is alive. It must only ever touch keys that already hold a
    positive price -- it can never invent a price for an unknown instrument.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()

    def test_restamps_existing_positive_key(self):
        key = ("NSE_FNO", 111)
        self.store.update_ltp_map({key: 55.5})
        stale = self.store._ltp_snapshots[key].fetched_at - timedelta(seconds=60)
        self.store._ltp_snapshots[key].fetched_at = stale
        self.store.touch_ltp_freshness({key})
        self.assertGreater(self.store._ltp_snapshots[key].fetched_at, stale)
        # The price itself must be untouched.
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 111), 55.5)

    def test_never_creates_missing_keys(self):
        self.store.touch_ltp_freshness({("NSE_FNO", 999)})
        self.assertNotIn(("NSE_FNO", 999), self.store._ltp_snapshots)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 999, fallback=0.0), 0.0)


# =============================================================================
# TEST SUITE: WEBSOCKET MARKET DATA FETCHER
# =============================================================================
class TestWebSocketMarketDataFetcher(unittest.TestCase):
    """
    Websocket producer tests drive the fetcher's internals directly with fake
    marketfeed packets and a MagicMock broker -- no threads, no sockets. The
    wall clock is injected (`now_ist=...`) so results do not depend on when
    the suite runs.
    """

    # A mid-session instant matching the packets below (naive IST).
    NOW = datetime(2026, 5, 15, 10, 17, 34)

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.fetcher = master_file.WebSocketMarketDataFetcher(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        self.index_key = (
            master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
            master_file.NIFTY_INDEX_SECURITY_ID,
        )

    def _index_tick(self, ltp="24238.50", ltt="10:17:33"):
        """Ticker packet in the exact shape dhanhq 2.2.0 emits for NIFTY."""
        return {
            "type": "Ticker Data",
            "exchange_segment": 0,
            "security_id": master_file.NIFTY_INDEX_SECURITY_ID,
            "LTP": ltp,
            "LTT": ltt,
        }

    def _option_tick(self, security_id=49081, ltp="139.45", ltt="10:17:33"):
        return {
            "type": "Ticker Data",
            "exchange_segment": 2,
            "security_id": security_id,
            "LTP": ltp,
            "LTT": ltt,
        }

    def _register_option(self, security_id=49081):
        self.store.register_option_subscription(
            master_file.OptionSubscription(
                security_id=security_id, exchange_segment="NSE_FNO",
                trading_symbol="OPT_CE", right="CE", strike=22500.0,
                expiry=date.today() + timedelta(days=7),
            ),
            owner_id="TEST",
        )

    def test_thread_name_matches_rest_fetcher(self):
        """Log/EOD tooling keys on the thread name; both producers share it."""
        self.assertEqual(self.fetcher.name, "MarketDataFetcher")

    def test_handle_packet_updates_ltp_cache_and_confirms(self):
        self.fetcher._handle_packet(self._index_tick(), now_ist=self.NOW)
        self.assertEqual(
            self.store.get_ltp_by_secid(*self.index_key), 24238.50
        )
        self.assertIn(self.index_key, self.fetcher._confirmed_keys)
        self.assertIsNotNone(self.fetcher._last_packet_monotonic)

    def test_previous_close_confirms_without_price(self):
        packet = {
            "type": "Previous Close",
            "exchange_segment": 2,
            "security_id": 49081,
            "prev_close": "216.95",
            "prev_OI": 0,
        }
        self.fetcher._handle_packet(packet, now_ist=self.NOW)
        self.assertIn(("NSE_FNO", 49081), self.fetcher._confirmed_keys)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49081), 0.0)

    def test_index_ticks_build_bars_and_published_frame_validates(self):
        self.fetcher._handle_packet(self._index_tick("24238.50", "10:17:33"), now_ist=self.NOW)
        self.fetcher._publish_frame_if_changed()
        snapshot = self.store.get("1")
        self.assertIsNotNone(snapshot)
        # The forming minute must be present as the last row.
        self.assertEqual(
            snapshot.frame.iloc[-1]["timestamp"], pd.Timestamp("2026-05-15 10:17:00")
        )
        self.assertEqual(snapshot.frame.iloc[-1]["close"], 24238.50)

    def test_option_ticks_never_become_bars(self):
        self.fetcher._handle_packet(self._option_tick(), now_ist=self.NOW)
        self.assertTrue(self.fetcher.aggregator.tick_bars_frame().empty)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49081), 139.45)

    def test_stale_snapshot_tick_feeds_ltp_but_not_bars(self):
        """The subscribe-replay tick carries an old LTT; cache it, never bar it."""
        self.fetcher._handle_packet(
            self._index_tick(ltp="24334.30", ltt="15:29:59"), now_ist=self.NOW
        )
        self.assertEqual(self.store.get_ltp_by_secid(*self.index_key), 24334.30)
        self.assertTrue(self.fetcher.aggregator.tick_bars_frame().empty)

    def test_utc_stamped_index_tick_builds_its_ist_bar(self):
        """25 Nov 2026 reproduction: Dhan's epoch went true-UTC, so dhanhq renders
        LTT 5h30m behind IST. Before the fix every such tick was rejected and the
        frame froze for the whole session."""
        now = datetime(2026, 11, 25, 9, 31, 40)
        self.fetcher._handle_packet(self._index_tick("25781.90", "04:01:38"), now_ist=now)
        bars = self.fetcher.aggregator.tick_bars_frame()
        self.assertEqual(list(bars["timestamp"]), [pd.Timestamp("2026-11-25 09:31:00")])
        self.assertEqual(bars.iloc[-1]["close"], 25781.90)

    def test_rejected_in_session_index_ticks_warn_once_per_minute(self):
        """A silent rejection cost all of 25 Nov; it must now reach the log."""
        now = datetime(2026, 11, 25, 9, 31, 40)
        bad = self._index_tick("25781.90", "22:01:38")  # neither IST nor UTC reading fits
        with self.assertLogs(self.fetcher.log, level="WARNING") as captured:
            self.fetcher._handle_packet(bad, now_ist=now)
            self.fetcher._handle_packet(bad, now_ist=now)
        self.assertEqual(len(captured.records), 1)
        message = captured.records[0].getMessage()
        self.assertIn("LTT=22:01:38", message)
        self.assertIn("2026-11-25 09:31:40", message)
        self.assertTrue(self.fetcher.aggregator.tick_bars_frame().empty)
        # The LTP cache still takes the price, exactly as before.
        self.assertEqual(self.store.get_ltp_by_secid(*self.index_key), 25781.90)

    def test_rejected_index_tick_outside_session_stays_quiet(self):
        """After-hours recomputes are expected rejections, not a feed fault."""
        with self.assertNoLogs(self.fetcher.log, level="WARNING"):
            self.fetcher._handle_packet(
                self._index_tick("25819.25", "13:01:38"),
                now_ist=datetime(2026, 11, 25, 18, 31, 40),
            )

    def test_minute_rollover_publishes_through_throttle(self):
        self.fetcher._handle_packet(self._index_tick("24238.50", "10:17:33"), now_ist=self.NOW)
        self.fetcher._publish_frame_if_changed()
        self.assertEqual(len(self.store.get("1").frame), 1)

        # Same-minute update inside the throttle window: not republished.
        self.fetcher._last_publish_monotonic = time.monotonic()
        self.fetcher._handle_packet(self._index_tick("24240.00", "10:17:35"),
                                    now_ist=datetime(2026, 5, 15, 10, 17, 36))
        self.fetcher._publish_frame_if_changed()
        self.assertEqual(self.store.get("1").frame.iloc[-1]["close"], 24238.50)

        # A minute rollover must bypass the throttle and publish immediately.
        self.fetcher._handle_packet(self._index_tick("24241.00", "10:18:01"),
                                    now_ist=datetime(2026, 5, 15, 10, 18, 2))
        self.fetcher._publish_frame_if_changed()
        frame = self.store.get("1").frame
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[-1]["timestamp"], pd.Timestamp("2026-05-15 10:18:00"))

    def test_desired_instruments_cover_index_and_subscriptions(self):
        self._register_option(49081)
        desired = self.fetcher._desired_instruments()
        self.assertIn(self.index_key, desired)
        self.assertIn(("NSE_FNO", 49081), desired)
        # Feed tuples use marketfeed codes and STRING security ids.
        self.assertEqual(desired[("NSE_FNO", 49081)][0], 2)
        self.assertEqual(desired[("NSE_FNO", 49081)][1], "49081")

    def test_sync_subscriptions_adds_removes_and_protects_index(self):
        feed = MagicMock()
        self.fetcher._feed = feed
        self.fetcher._subscribed_keys = {self.index_key}

        self._register_option(49081)
        self.fetcher._sync_subscriptions()
        feed.subscribe_symbols.assert_called_once()
        added = feed.subscribe_symbols.call_args[0][0]
        self.assertEqual([(t[0], t[1]) for t in added], [(2, "49081")])

        self.store.unregister_option_subscription(
            "NSE_FNO",
            49081,
            owner_id="TEST",
        )
        self.fetcher._sync_subscriptions()
        feed.unsubscribe_symbols.assert_called_once()
        removed = feed.unsubscribe_symbols.call_args[0][0]
        self.assertEqual([(t[0], t[1]) for t in removed], [(2, "49081")])
        # The index leg must never be unsubscribed.
        for call in feed.unsubscribe_symbols.call_args_list:
            for entry in call[0][0]:
                self.assertNotEqual(entry[1], str(master_file.NIFTY_INDEX_SECURITY_ID))

    def test_sync_subscriptions_skips_unknown_segment(self):
        feed = MagicMock()
        self.fetcher._feed = feed
        self.fetcher._subscribed_keys = {self.index_key}
        self.store.register_option_subscription(
            master_file.OptionSubscription(
                security_id=777, exchange_segment="MCX_WEIRD",
                trading_symbol="ODD", right="CE", strike=1.0, expiry=None,
            ),
            owner_id="TEST",
        )
        self.fetcher._sync_subscriptions()
        feed.subscribe_symbols.assert_not_called()

    def test_true_up_overwrites_completed_bar_keeps_forming(self):
        completed = pd.Timestamp("2026-05-15 10:16:00")
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(completed, 100.2)
        self.fetcher.aggregator.add_tick(completed, 100.4)
        self.fetcher.aggregator.add_tick(forming, 100.6)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-05-15 10:15:00"), completed],
                "open": [99.8, 100.0], "high": [100.4, 101.0],
                "low": [99.6, 99.5], "close": [100.1, 100.5],
            }
        )
        self.fetcher._run_true_up("test", now_ist=datetime(2026, 5, 15, 10, 17, 40))
        snapshot = self.store.get("1")
        frame = snapshot.frame
        self.assertEqual(len(frame), 3)
        self.assertEqual(snapshot.official_candle_ts, completed)
        by_ts = frame.set_index("timestamp")
        # Completed minute now carries the OFFICIAL candle...
        self.assertEqual(by_ts.loc[completed]["open"], 100.0)
        self.assertEqual(by_ts.loc[completed]["close"], 100.5)
        # ...while the forming minute keeps its tick-built values.
        self.assertEqual(by_ts.loc[forming]["close"], 100.6)

    def test_true_up_before_grace_keeps_just_closed_minute_tick_owned(self):
        """A clock-closed REST row stays provisional until the grace boundary.

        Although 10:16 has closed by the clock, its REST row must not overwrite
        the tick-built candle until a later request proves that row final.
        """

        stable = pd.Timestamp("2026-05-15 10:15:00")
        just_closed = pd.Timestamp("2026-05-15 10:16:00")
        self.fetcher.aggregator.add_tick(just_closed, 100.6)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [stable, just_closed],
                "open": [99.8, 100.0], "high": [100.4, 101.0],
                "low": [99.6, 99.5], "close": [100.1, 100.5],
            }
        )

        self.fetcher._run_true_up("reconnect", now_ist=datetime(2026, 5, 15, 10, 17, 3))

        snapshot = self.store.get("1")
        self.assertEqual(snapshot.official_completed_minutes, frozenset({stable}))
        self.assertEqual(snapshot.frame.set_index("timestamp").loc[just_closed, "close"], 100.6)

    def test_true_up_after_grace_uses_final_ohlc_and_prunes_only_stable_minutes(self):
        """At 10:17:07 the 10:16 REST candle is final and may replace ticks."""

        stable = pd.Timestamp("2026-05-15 10:15:00")
        just_closed = pd.Timestamp("2026-05-15 10:16:00")
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(just_closed, 100.6)
        self.fetcher.aggregator.add_tick(forming, 100.8)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [stable, just_closed, forming],
                "open": [99.8, 100.0, 100.1], "high": [100.4, 101.0, 101.1],
                "low": [99.6, 99.5, 99.7], "close": [100.1, 100.5, 100.2],
            }
        )

        self.fetcher._run_true_up("minute-close", now_ist=datetime(2026, 5, 15, 10, 17, 7))

        snapshot = self.store.get("1")
        self.assertEqual(snapshot.official_completed_minutes, frozenset({stable, just_closed}))
        self.assertEqual(snapshot.frame.set_index("timestamp").loc[just_closed, "close"], 100.5)
        self.assertEqual(snapshot.frame.set_index("timestamp").loc[forming, "close"], 100.8)
        self.assertEqual(self.fetcher.aggregator.tick_bars_frame()["timestamp"].tolist(), [forming])

    def test_true_up_prunes_trued_minutes_so_divergence_is_per_cycle(self):
        """Once official candles cover a minute, its tick bar must leave the
        aggregator -- otherwise every later true-up re-reports the same old
        mismatches forever (observed in the 2026-07-21 paper session)."""
        completed = pd.Timestamp("2026-05-15 10:16:00")
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(completed, 100.2)
        self.fetcher.aggregator.add_tick(forming, 100.6)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-05-15 10:15:00"), completed],
                "open": [99.8, 100.0], "high": [100.4, 101.0],
                "low": [99.6, 99.5], "close": [100.1, 100.5],
            }
        )
        self.fetcher._run_true_up("test", now_ist=datetime(2026, 5, 15, 10, 17, 40))
        # Only the still-tick-owned forming minute survives in the aggregator.
        remaining = self.fetcher.aggregator.tick_bars_frame()
        self.assertEqual(list(remaining["timestamp"]), [forming])
        # The published merge is unaffected: official rows + the forming bar.
        self.assertEqual(len(self.store.get("1").frame), 3)

    def test_true_up_rest_failure_keeps_tick_bars(self):
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(forming, 100.6)
        self.fetcher._publish_frame_if_changed()
        self.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("REST down")
        try:
            self.fetcher._run_true_up("test", now_ist=datetime(2026, 5, 15, 10, 17, 40))
        except RuntimeError:
            self.fail("_run_true_up must swallow REST errors and keep tick bars")
        frame = self.store.get("1").frame
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["close"], 100.6)

    def test_health_touches_only_confirmed_keys_while_alive(self):
        self._register_option(49081)
        self.store.touch_ltp_freshness = MagicMock()
        self.fetcher._confirmed_keys = {self.index_key}
        self.fetcher._last_packet_monotonic = time.monotonic()
        self.fetcher._record_health_if_due()
        self.store.touch_ltp_freshness.assert_called_once_with({self.index_key})

    def test_health_never_touches_when_socket_silent(self):
        self._register_option(49081)
        self.store.touch_ltp_freshness = MagicMock()
        self.fetcher._confirmed_keys = {self.index_key, ("NSE_FNO", 49081)}
        self.fetcher._last_packet_monotonic = (
            time.monotonic() - master_file.WS_CONN_LIVENESS_SECONDS - 5.0
        )
        self.fetcher._record_health_if_due()
        self.store.touch_ltp_freshness.assert_not_called()

    def test_health_publishes_required_keys_on_cadence(self):
        self._register_option(49081)
        self.store.record_market_data_refresh = MagicMock(
            return_value=MagicMock(reasons=[])
        )
        self.fetcher._record_health_if_due()
        self.fetcher._record_health_if_due()  # Inside the cadence window: skipped.
        self.assertEqual(self.store.record_market_data_refresh.call_count, 1)
        kwargs = self.store.record_market_data_refresh.call_args[1]
        self.assertEqual(
            kwargs["required_ltp_keys"], {self.index_key, ("NSE_FNO", 49081)}
        )

    def test_warmup_retries_until_success(self):
        good = pd.DataFrame(
            {"timestamp": [pd.Timestamp("2026-05-15 10:16:00")],
             "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]}
        )
        self.broker.fetch_index_1m_ohlc.side_effect = [RuntimeError("boom"), good]
        self.fetcher.WARMUP_RETRY_SECONDS = 0.01
        self.assertTrue(self.fetcher._warmup_official_history())
        self.assertEqual(len(self.fetcher.official_frame), 1)
        self.assertIsNotNone(self.store.get("1"))

    def test_pump_rebuilds_fresh_feed_with_full_desired_set(self):
        self._register_option(49081)
        feed_one = MagicMock()
        feed_one.get_data.side_effect = RuntimeError("socket died")
        feed_two = MagicMock()

        def _stop_then_raise():
            self.stop_event.set()
            raise RuntimeError("shutdown")

        feed_two.get_data.side_effect = _stop_then_raise
        self.broker.make_market_feed.side_effect = [feed_one, feed_two]
        self.fetcher.RECONNECT_BACKOFF_INITIAL_SECONDS = 0.01
        self.fetcher._pump_main()

        self.assertEqual(self.broker.make_market_feed.call_count, 2)
        for call in self.broker.make_market_feed.call_args_list:
            instruments = call[0][0]
            ids = {entry[1] for entry in instruments}
            self.assertIn(str(master_file.NIFTY_INDEX_SECURITY_ID), ids)
            self.assertIn("49081", ids)
        # A (re)connect requests an immediate true-up (the gap backfill).
        self.assertIsNotNone(self.fetcher._trueup_reason)

    def test_supervisor_cycle_never_calls_rest(self):
        """
        The supervisor publishes frames, syncs subscriptions and records health.
        It must NEVER make a REST call: dhanhq's HTTP default is 60s, so one slow
        true-up used to freeze the whole tick->store path (observed 2026-07-22:
        13 of 16 stalls began at a true-up and lasted 59-73s).
        """
        self.fetcher._supervisor_cycle()
        self.broker.fetch_index_1m_ohlc.assert_not_called()

    def test_true_up_loop_runs_off_the_supervisor_thread(self):
        """A slow true-up blocks only its own thread, never publishing."""
        started = threading.Event()
        release = threading.Event()

        def _slow_fetch(*args, **kwargs):
            started.set()
            release.wait(5)
            return pd.DataFrame(
                {"timestamp": [pd.Timestamp("2026-05-15 10:16:00")],
                 "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]}
            )

        self.broker.fetch_index_1m_ohlc.side_effect = _slow_fetch
        self.fetcher._trueup_reason = "test"
        worker = threading.Thread(target=self.fetcher._run_true_up, args=("test",), daemon=True)
        worker.start()
        self.assertTrue(started.wait(2), "true-up did not start")

        # While that REST call is in flight the supervisor must still publish.
        self.fetcher._handle_packet(self._index_tick("24238.50", "10:17:33"), now_ist=self.NOW)
        self.fetcher._publish_frame_if_changed()
        self.assertIsNotNone(self.store.get("1"))
        release.set()
        worker.join(5)

    def test_reconnect_closes_the_dead_feed(self):
        """
        Every reconnect builds a FRESH MarketFeed, and each one binds its own
        asyncio event loop. Dropping the reference without closing leaks that
        loop and its socket -- orphaned sockets accumulating in the kernel is
        exactly what a flaky WiFi driver handles worst.
        """
        feed_one = MagicMock()
        feed_one.get_data.side_effect = RuntimeError("socket died")
        feed_two = MagicMock()

        def _stop_then_raise():
            self.stop_event.set()
            raise RuntimeError("shutdown")

        feed_two.get_data.side_effect = _stop_then_raise
        self.broker.make_market_feed.side_effect = [feed_one, feed_two]
        self.fetcher.RECONNECT_BACKOFF_INITIAL_SECONDS = 0.01
        self.fetcher._pump_main()

        feed_one.close_connection.assert_called_once()

    def test_reconnect_close_failure_does_not_stop_reconnecting(self):
        """A dead socket often refuses to close; that must not end the pump."""
        feed_one = MagicMock()
        feed_one.get_data.side_effect = RuntimeError("socket died")
        feed_one.close_connection.side_effect = RuntimeError("already gone")
        feed_two = MagicMock()

        def _stop_then_raise():
            self.stop_event.set()
            raise RuntimeError("shutdown")

        feed_two.get_data.side_effect = _stop_then_raise
        self.broker.make_market_feed.side_effect = [feed_one, feed_two]
        self.fetcher.RECONNECT_BACKOFF_INITIAL_SECONDS = 0.01
        self.fetcher._pump_main()

        self.assertEqual(self.broker.make_market_feed.call_count, 2)

    def test_close_feed_swallows_sdk_errors(self):
        feed = MagicMock()
        feed.close_connection.side_effect = RuntimeError("loop not running")
        self.fetcher._feed = feed
        try:
            self.fetcher._close_feed()
        except RuntimeError:
            self.fail("_close_feed must swallow SDK shutdown errors")


# =============================================================================
# TEST SUITE: ADDITIONAL DATACLASS COVERAGE
# =============================================================================
class TestAdditionalDataclasses(unittest.TestCase):
    """Constructs the dataclasses that weren't tested by `TestDataclasses`."""

    def test_market_snapshot(self):
        """MarketSnapshot holds timeframe, frame, candle ts, signature, and fetched_at."""
        df = pd.DataFrame({
            "timestamp": pd.date_range("2026-05-15 09:15", periods=1, freq="1min"),
            "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5],
        })
        snap = master_file.MarketSnapshot(
            timeframe="1",
            frame=df,
            source_candle_ts=df["timestamp"].iloc[-1],
            candle_signature=master_file.build_last_row_signature(df),
            fetched_at=datetime.now(),
        )
        self.assertEqual(snap.timeframe, "1")
        self.assertEqual(snap.frame.iloc[-1]["close"], 100.5)
        self.assertIsNotNone(snap.candle_signature)

    def test_shared_store_snapshot_carries_an_optional_official_candle_watermark(self):
        """Consumers can distinguish official REST history from provisional ticks."""

        frame = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-08-12 09:29:00")],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
            }
        )
        store = master_file.SharedMarketDataStore()

        snapshot = store.update("1", frame)
        copied = store.get("1")

        self.assertTrue(hasattr(snapshot, "official_candle_ts"))
        self.assertIsNone(snapshot.official_candle_ts)
        self.assertIsNone(copied.official_candle_ts)

        watermark = pd.Timestamp("2026-08-12 09:29:00")
        self.assertIn(
            "official_candle_ts",
            inspect.signature(store.update).parameters,
        )
        store.update("1", frame, official_candle_ts=watermark)
        self.assertEqual(store.get("1").official_candle_ts, watermark)

    def test_shared_store_publishes_frame_exact_official_set_and_watermark_together(self):
        """Publish the immutable official-minute set and its watermark together.

        The immutable object is the exact minute-identity set. The DataFrame is
        still defensively copied for readers; this test does not claim that a
        pandas frame itself is immutable.
        """

        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-08-13 09:25", periods=5, freq="1min"),
                "open": [100.0] * 5,
                "high": [101.0] * 5,
                "low": [99.0] * 5,
                "close": [100.5] * 5,
            }
        )
        exact = frozenset(
            {
                pd.Timestamp("2026-08-13 09:25"),
                pd.Timestamp("2026-08-13 09:27"),
                pd.Timestamp("2026-08-13 09:29"),
            }
        )
        store = master_file.SharedMarketDataStore()

        snapshot = store.update("1", frame, official_completed_minutes=exact)
        copied = store.get("1")

        self.assertEqual(snapshot.official_completed_minutes, exact)
        self.assertEqual(copied.official_completed_minutes, exact)
        self.assertEqual(copied.official_candle_ts, pd.Timestamp("2026-08-13 09:29"))
        with self.assertRaises(AttributeError):
            copied.official_completed_minutes.add(pd.Timestamp("2026-08-13 09:26"))

    def test_ltp_snapshot(self):
        """LTPSnapshot identifies a leg and its latest price + fetched time."""
        snap = master_file.LTPSnapshot(
            segment="NSE_FNO",
            security_id=49081,
            ltp=150.5,
            fetched_at=datetime.now(),
        )
        self.assertEqual(snap.ltp, 150.5)
        self.assertEqual(snap.security_id, 49081)

    def test_option_subscription(self):
        """OptionSubscription carries everything needed to identify and refresh a leg."""
        sub = master_file.OptionSubscription(
            security_id=49081,
            exchange_segment="NSE_FNO",
            trading_symbol="NIFTY-22500-CE",
            right="CE",
            strike=22500.0,
            expiry=date(2026, 5, 22),
        )
        self.assertEqual(sub.security_id, 49081)
        self.assertEqual(sub.right, "CE")
        self.assertEqual(sub.strike, 22500.0)


# =============================================================================
# TEST SUITE: BASE PAPER STRATEGY WORKER
# =============================================================================
class TestBasePaperStrategyWorker(unittest.TestCase):
    """
    Base-class behaviour (LTP lookups, max-loss gate, cutoff handlers).
    We instantiate `AtmSingleLegStrategyWorker` because the base is abstract;
    the methods under test all live on the base.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        # AtmSingleLegStrategyWorker inherits everything from the base and
        # provides concrete `_get_open_position_pnl` / `exit_position`.
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        self.worker.max_loss = 1000.0

    def test_get_option_ltp_prefers_cache(self):
        """If the cache has a positive price, no broker call is made."""
        self.store.update_ltp_map({("NSE_FNO", 49081): 150.5})
        price = self.worker._get_option_ltp("NSE_FNO", 49081, fallback=99.0)
        self.assertEqual(price, 150.5)
        self.broker.fetch_ltp_map.assert_not_called()

    def test_get_option_ltp_falls_back_to_broker(self):
        """Cold cache -> direct broker fetch -> warm up the cache."""
        self.broker.fetch_ltp_map.return_value = {("NSE_FNO", 49081): 175.0}
        price = self.worker._get_option_ltp("NSE_FNO", 49081, fallback=99.0)
        self.assertEqual(price, 175.0)
        # Direct hit should also populate the cache for next time.
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49081), 175.0)

    def test_get_option_ltp_returns_fallback_on_broker_error(self):
        """Broker exception is caught - fallback is returned instead."""
        self.broker.fetch_ltp_map.side_effect = RuntimeError("network down")
        price = self.worker._get_option_ltp("NSE_FNO", 49081, fallback=99.0)
        self.assertEqual(price, 99.0)

    def test_get_underlying_spot_uses_cache_first(self):
        """Same cache-first preference for the NIFTY index spot."""
        self.store.update_ltp_map(
            {(master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
              master_file.NIFTY_INDEX_SECURITY_ID): 22500.0}
        )
        self.assertEqual(self.worker._get_underlying_spot(fallback=0.0), 22500.0)
        self.broker.fetch_ltp_map.assert_not_called()

    def test_is_max_loss_breached_at_threshold(self):
        """Total PnL at -max_loss triggers the breach gate."""
        self.worker.max_loss = 1000.0
        self.worker.realized_pnl = -1000.0
        breached, total, _ = self.worker.is_max_loss_breached()
        self.assertTrue(breached)
        self.assertEqual(total, -1000.0)

    def test_is_max_loss_breached_disabled_when_zero(self):
        """max_loss <= 0 disables the gate entirely."""
        self.worker.max_loss = 0.0
        self.worker.realized_pnl = -1e9
        breached, _, _ = self.worker.is_max_loss_breached()
        self.assertFalse(breached)

    def test_paper_order_id_format(self):
        """Synthetic order ids follow `PAPER-<SIDE>-<YYYYMMDDhhmmss>-<NNNN>`."""
        oid1 = self.worker._next_paper_order_id("BUY")
        oid2 = self.worker._next_paper_order_id("BUY")
        self.assertTrue(oid1.startswith("PAPER-BUY-"))
        # Counter increments per call.
        self.assertNotEqual(oid1, oid2)
        self.assertTrue(oid2.endswith("-0002"))

    def test_session_execution_mode_tracks_live_and_paper_fallbacks_without_telegram(self):
        """Mode telemetry is trading state, not a side effect of enabling Telegram."""
        self.assertEqual(self.worker.session_execution_mode(), "PAPER")

        self.worker.live_trading = True
        self.worker.publish_trade_event({"action": "ENTRY", "mode": "LIVE"})
        self.assertEqual(self.worker.session_execution_mode(), "LIVE")

        self.worker.publish_trade_event({"action": "ENTRY", "mode": "PAPER_FALLBACK"})
        self.assertEqual(self.worker.session_execution_mode(), "MIXED")

    def test_stop_event_flattens_before_worker_reaches_stopped(self):
        """A pre-set terminal event is translated into flatten-then-stop."""

        self.worker.pos.active = True
        self.stop_event.set()

        def close_position(_reason):
            self.worker.pos.active = False

        with patch.object(self.worker, "exit_position", side_effect=close_position) as close:
            self.assertTrue(self.worker._run_shutdown_cycle_if_requested())

        close.assert_called_once_with("STOP_EVENT")
        self.assertEqual(
            self.worker.lifecycle.snapshot().state,
            master_file.LifecycleState.STOPPED,
        )

    def test_transient_close_failure_retries_on_one_second_backoff(self):
        """A failed first close keeps ownership and a later retry reaches flat."""

        clock = [100.0]
        self.worker.lifecycle = master_file.TradingLifecycle(monotonic=lambda: clock[0])
        self.worker.pos.active = True
        attempts = []

        def close_position(reason):
            attempts.append(reason)
            if len(attempts) == 2:
                self.worker.pos.active = False

        with patch.object(self.worker, "exit_position", side_effect=close_position):
            self.worker.handle_square_off_and_stop()
            waiting = self.worker.lifecycle.snapshot()
            self.assertEqual(waiting.state, master_file.LifecycleState.RECONCILING)
            self.assertEqual(waiting.next_retry_at, 101.0)

            # Before the deadline, no duplicate close is submitted.
            self.assertTrue(self.worker._run_shutdown_cycle_if_requested())
            self.assertEqual(attempts, ["TIME_CUTOFF"])

            clock[0] = 101.0
            self.assertTrue(self.worker._run_shutdown_cycle_if_requested())

        self.assertEqual(attempts, ["TIME_CUTOFF", "TIME_CUTOFF"])
        self.assertEqual(
            self.worker.lifecycle.snapshot().state,
            master_file.LifecycleState.STOPPED,
        )

    def test_permanent_close_failure_never_reports_stopped(self):
        """Unresolved exposure remains in degraded reconciliation indefinitely."""

        self.worker.pos.active = True
        with patch.object(self.worker, "exit_position") as close:
            self.worker.handle_max_loss_and_stop(-1000.0, -1000.0)

        close.assert_called_once_with("MAX_LOSS_BREACH")
        snapshot = self.worker.lifecycle.snapshot()
        self.assertEqual(snapshot.state, master_file.LifecycleState.RECONCILING)
        self.assertFalse(snapshot.entry_allowed)


# =============================================================================
# TEST SUITE: ATM SINGLE-LEG STRATEGY WORKER
# =============================================================================
class TestAtmSingleLegStrategyWorker(unittest.TestCase):
    """
    Tests `enter_position` -> `_get_open_position_pnl` -> `exit_position`
    end-to-end for ATM single-leg BUY and SELL trades. The contract resolver is
    mocked to return a canned option contract so no CSV is needed; live tests
    use a recording fake and never call a broker.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        # Mock the resolver - we don't want to hit the instrument-master CSV.
        self.worker.contract_resolver = MagicMock()
        self.worker.contract_resolver.get_atm_option.return_value = {
            "security_id": 49081,
            "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": "NIFTY-22500-CE",
            "custom_symbol": "NIFTY 22500 CE",
            "strike": 22500.0,
            "option_type": "CE",
            "expiry_date": date.today() + timedelta(days=7),
            "days_to_expiry": 7,
            "lot_size": 50,
            "spot_reference": 22500.0,
            "atm_strike_rounded": 22500.0,
        }
        # Seed LTP cache: spot + option price.
        self.store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
             master_file.NIFTY_INDEX_SECURITY_ID): 22500.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 49081): 100.0,
        })

    def test_compute_entry_lots_default(self):
        """Default sizing returns the class-level `lots` attribute unchanged."""
        self.worker.lots = 3
        self.assertEqual(
            self.worker._compute_entry_lots(22500.0, 22400.0, lot_size=50), 3
        )

    def test_enter_position_opens_paper_trade(self):
        """`enter_position` resolves ATM, fills at LTP, and persists position state."""
        result = self.worker.enter_position(
            direction="LONG",
            entry_underlying=22500.0,
            stop_underlying=22400.0,
            target_underlying=22700.0,
        )
        self.assertTrue(result)
        self.assertTrue(self.worker.pos.active)
        self.assertEqual(self.worker.pos.direction, "LONG")
        self.assertEqual(self.worker.pos.option_security_id, 49081)
        self.assertEqual(self.worker.pos.entry_trade_price, 100.0)
        self.assertEqual(self.worker.pos.quantity, 50 * self.worker.lots)
        # Subscription was registered with the fetcher.
        subs = self.store.snapshot_option_subscriptions()
        self.assertTrue(any(s.security_id == 49081 for s in subs))

    def test_enter_position_supports_explicit_sell_open_on_current_expiry(self):
        """The shared path can sell a PE while retaining bullish spot direction."""

        parameters = inspect.signature(self.worker.enter_position).parameters
        self.assertIn("option_opening_side", parameters)
        self.assertIn("option_contract_direction", parameters)
        self.assertIn("use_current_expiry", parameters)
        current_expiry = date.today() + timedelta(days=2)
        self.worker.contract_resolver.get_current_week_expiry.return_value = current_expiry
        self.worker.contract_resolver.get_atm_option.return_value.update(
            {
                "trading_symbol": "NIFTY-22500-PE",
                "custom_symbol": "NIFTY 22500 PE",
                "option_type": "PE",
                "expiry_date": current_expiry,
                "days_to_expiry": 2,
            }
        )
        self.worker.publish_trade_event = MagicMock()

        with patch.object(
            self.worker,
            "_place_real_leg",
            wraps=self.worker._place_real_leg,
        ) as route_order:
            result = self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
                stop_underlying=22400.0,
                target_underlying=22700.0,
                option_opening_side="SELL",
                option_contract_direction="SHORT",
                use_current_expiry=True,
            )

        self.assertTrue(result)
        self.worker.contract_resolver.get_current_week_expiry.assert_called_once_with()
        self.worker.contract_resolver.get_atm_option.assert_called_once_with(
            22500.0,
            "SHORT",
            current_expiry,
        )
        route_order.assert_called_once()
        self.assertEqual(route_order.call_args.args[0], "SELL")
        self.assertTrue(route_order.call_args.kwargs["opens_exposure"])
        self.assertEqual(self.worker.pos.direction, "LONG")
        self.assertEqual(self.worker.pos.option_right, "PE")
        self.assertEqual(self.worker.pos.option_opening_side, "SELL")
        entry_event = self.worker.publish_trade_event.call_args.args[0]
        self.assertEqual(entry_event["legs"][0]["side"], "SELL")

    def test_sell_open_premium_pnl_and_paper_exit_are_side_aware(self):
        """A cheaper short option is profit and its paper close is a BUY."""

        self.assertIn(
            "option_opening_side",
            master_file.PaperPosition.__dataclass_fields__,
        )
        current_expiry = date.today() + timedelta(days=2)
        self.worker.contract_resolver.get_current_week_expiry.return_value = current_expiry
        self.worker.contract_resolver.get_atm_option.return_value.update(
            {
                "trading_symbol": "NIFTY-22500-PE",
                "option_type": "PE",
                "expiry_date": current_expiry,
            }
        )
        self.worker.publish_trade_event = MagicMock()
        self.assertTrue(
            self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
                stop_underlying=22400.0,
                target_underlying=22700.0,
                option_opening_side="SELL",
                option_contract_direction="SHORT",
                use_current_expiry=True,
            )
        )
        quantity = self.worker.pos.quantity
        self.store.update_ltp_map(
            {(master_file.OPTION_EXCHANGE_SEGMENT, 49081): 80.0}
        )

        self.assertAlmostEqual(
            self.worker._get_open_position_pnl(),
            (100.0 - 80.0) * quantity,
        )
        self.worker.publish_trade_event.reset_mock()
        self.worker.exit_position("TEST_SHORT_EXIT")

        self.assertFalse(self.worker.pos.active)
        self.assertAlmostEqual(
            self.worker.realized_pnl,
            (100.0 - 80.0) * quantity,
        )
        exit_event = self.worker.publish_trade_event.call_args.args[0]
        self.assertEqual(exit_event["legs"][0]["side"], "BUY")

    def test_invalid_option_opening_side_fails_before_subscription_or_order(self):
        """An unknown side cannot guess whether entry increases long or short risk."""

        self.assertIn(
            "option_opening_side",
            inspect.signature(self.worker.enter_position).parameters,
        )
        with patch.object(self.worker, "_place_real_leg") as route_order:
            result = self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
                option_opening_side="HOLD",
            )

        self.assertFalse(result)
        self.assertFalse(self.worker.pos.active)
        self.assertFalse(self.store.snapshot_option_subscriptions())
        route_order.assert_not_called()

    def test_spread_gate_blocks_a_real_entry_and_withdraws_its_subscription(self):
        """End-to-end: a wide book must stop `enter_position` AND leave no trace.

        The gate runs after the leg is already subscribed, so a refusal that
        forgot to unwind would leak a feed subscription on every skipped entry.
        """
        master_file._option_chain_quote_cache.clear()
        self.addCleanup(master_file._option_chain_quote_cache.clear)
        self.worker.max_spread_pct = 2.0
        self.broker.fetch_option_chain.return_value = {
            "status": "success",
            "data": {"oc": {"22500.000000": {"ce": {"top_bid_price": 90.0,
                                                    "top_ask_price": 110.0}}}},
        }

        result = self.worker.enter_position(
            direction="LONG",
            entry_underlying=22500.0,
            stop_underlying=22400.0,
            target_underlying=22700.0,
        )

        self.assertFalse(result)
        self.assertFalse(self.worker.pos.active)
        subs = self.store.snapshot_option_subscriptions()
        self.assertFalse(
            any(s.security_id == 49081 for s in subs),
            "a refused entry must not leave its option subscribed",
        )

    def test_spread_gate_lets_a_tight_book_trade_normally(self):
        master_file._option_chain_quote_cache.clear()
        self.addCleanup(master_file._option_chain_quote_cache.clear)
        self.worker.max_spread_pct = 2.0
        self.broker.fetch_option_chain.return_value = {
            "status": "success",
            "data": {"oc": {"22500.000000": {"ce": {"top_bid_price": 100.0,
                                                    "top_ask_price": 100.5}}}},
        }

        self.assertTrue(
            self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
                stop_underlying=22400.0,
                target_underlying=22700.0,
            )
        )
        self.assertTrue(self.worker.pos.active)

    def test_live_atm_pnl_uses_broker_entry_and_exit_fill_prices(self):
        """The ledger's broker fills, not local marks, drive live P&L."""
        self.worker.live_trading = True
        client = _FakeShoonya(fill_prices=[125.0, 115.0])
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(
                self.worker.enter_position(
                    direction="LONG",
                    entry_underlying=22500.0,
                    stop_underlying=22400.0,
                    target_underlying=22700.0,
                )
            )
            self.assertEqual(self.worker.pos.entry_trade_price, 125.0)
            self.assertEqual(
                self.worker.pos.entry_price_quality,
                master_file.PRICE_QUALITY_BROKER_FILL,
            )
            quantity = self.worker.pos.quantity
            self.worker.exit_position("TEST")

        self.assertAlmostEqual(self.worker.realized_pnl, -10.0 * quantity)
        self.assertFalse(self.worker.pos.active)

    def test_live_sell_entry_registers_sell_and_exit_buys_to_close(self):
        """The ledger and broker calls preserve a naked short's opening side."""

        self.worker.live_trading = True
        current_expiry = date.today() + timedelta(days=2)
        self.worker.contract_resolver.get_current_week_expiry.return_value = current_expiry
        self.worker.contract_resolver.get_atm_option.return_value.update(
            {
                "trading_symbol": "NIFTY-22500-PE",
                "option_type": "PE",
                "expiry_date": current_expiry,
            }
        )
        client = _FakeShoonya(fill_prices=[10.0, 8.0])
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(
                self.worker.enter_position(
                    direction="LONG",
                    entry_underlying=22500.0,
                    stop_underlying=22400.0,
                    target_underlying=22700.0,
                    option_opening_side="SELL",
                    option_contract_direction="SHORT",
                    use_current_expiry=True,
                )
            )
            self.assertEqual(self.worker.pos.live_leg.spec.opening_side, "SELL")
            quantity = self.worker.pos.quantity
            self.worker.exit_position("TEST_LIVE_SHORT")

        self.assertEqual([call[1] for call in client.calls], ["SELL", "BUY"])
        self.assertEqual(self.worker.realized_pnl, 2.0 * quantity)
        self.assertFalse(self.worker.pos.active)

    def test_rejected_live_sell_falls_back_to_paper_without_phantom_buy_exit(self):
        """A zero-fill rejection may paper-fallback, but BUY must not hit broker."""

        self.worker.live_trading = True
        current_expiry = date.today() + timedelta(days=2)
        self.worker.contract_resolver.get_current_week_expiry.return_value = current_expiry
        self.worker.contract_resolver.get_atm_option.return_value.update(
            {
                "trading_symbol": "NIFTY-22500-PE",
                "option_type": "PE",
                "expiry_date": current_expiry,
            }
        )
        client = _FakeShoonya(result_status=OrderStatus.REJECTED)
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(
                self.worker.enter_position(
                    direction="LONG",
                    entry_underlying=22500.0,
                    stop_underlying=22400.0,
                    target_underlying=22700.0,
                    option_opening_side="SELL",
                    option_contract_direction="SHORT",
                    use_current_expiry=True,
                )
            )
            self.assertIsNone(self.worker.pos.live_leg)
            self.worker.exit_position("PAPER_FALLBACK_SHORT")

        self.assertEqual([call[1] for call in client.calls], ["SELL"])
        self.assertFalse(self.worker.pos.active)

    def test_enter_position_skips_when_spot_unavailable(self):
        """No spot LTP -> no entry. The broker fallback also returns 0."""
        self.broker.fetch_ltp_map.return_value = {}
        # Wipe the cached spot to force a broker call.
        self.store._ltp_snapshots.clear()  # type: ignore[attr-defined]
        result = self.worker.enter_position(
            direction="LONG", entry_underlying=0.0,
        )
        self.assertFalse(result)
        self.assertFalse(self.worker.pos.active)

    def test_enter_position_skips_when_option_ltp_unavailable(self):
        """Option LTP missing -> entry refused."""
        # Wipe option price but keep spot.
        self.store._ltp_snapshots.pop(  # type: ignore[attr-defined]
            (master_file.OPTION_EXCHANGE_SEGMENT, 49081), None
        )
        self.broker.fetch_ltp_map.return_value = {}
        result = self.worker.enter_position(
            direction="LONG", entry_underlying=22500.0,
        )
        self.assertFalse(result)

    def test_live_entry_refuses_a_stale_option_mark(self):
        self.worker.live_trading = True
        snapshot = self.store._ltp_snapshots[
            (master_file.OPTION_EXCHANGE_SEGMENT, 49081)
        ]
        snapshot.fetched_at -= timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        self.broker.fetch_ltp_map.return_value = {}
        client = _FakeShoonya()

        with patch.object(master_file, "execution_client", client):
            result = self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
                stop_underlying=22400.0,
            )

        self.assertFalse(result)
        self.assertEqual(client.calls, [])

    def test_rejected_sizing_decision_skips_entry_before_order_routing(self):
        decision = master_file.SizingDecision.from_risk_budget(
            entry=22500.0,
            stop=22400.0,
            lot_size=50,
            budget=1000.0,
            max_lots=5,
        )
        self.assertFalse(decision.accepted)
        with (
            patch.object(
                self.worker,
                "_compute_entry_sizing",
                return_value=decision,
            ),
            patch.object(self.worker, "_place_real_leg") as route_order,
        ):
            result = self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
                stop_underlying=22400.0,
            )

        self.assertFalse(result)
        self.assertFalse(self.worker.pos.active)
        route_order.assert_not_called()

    def test_get_open_position_pnl_marks_to_market(self):
        """Open MTM = (live - entry) * qty for the BUY leg."""
        self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        # Move the option price up by 20.
        self.store.update_ltp_map(
            {(master_file.OPTION_EXCHANGE_SEGMENT, 49081): 120.0}
        )
        expected = (120.0 - 100.0) * (50 * self.worker.lots)
        self.assertAlmostEqual(self.worker._get_open_position_pnl(), expected)

    def test_exit_position_realizes_pnl(self):
        """`exit_position` closes, accumulates realized PnL, unsubscribes leg."""
        self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.store.update_ltp_map(
            {(master_file.OPTION_EXCHANGE_SEGMENT, 49081): 130.0}
        )
        self.worker.exit_position("TEST_EXIT")

        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.completed_trades, 1)
        self.assertAlmostEqual(
            self.worker.realized_pnl, (130.0 - 100.0) * (50 * self.worker.lots)
        )
        # Subscription was cleaned up.
        self.assertFalse(self.store.snapshot_option_subscriptions())

    def test_exit_position_noop_when_flat(self):
        """Exit called on a flat worker is a no-op (defensive)."""
        self.worker.exit_position("TEST_EXIT")
        self.assertEqual(self.worker.completed_trades, 0)
        self.assertEqual(self.worker.realized_pnl, 0.0)


# =============================================================================
# TEST SUITE: PROFIT SHOOTER DYNAMIC LOT SIZING
# =============================================================================
class TestSpreadEntryPriceFreshness(unittest.TestCase):
    """Every multi-leg entry family fails closed on an unbounded option mark."""

    def _store_and_broker(self):
        store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        store.update_ltp_map(
            {
                (
                    master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                    master_file.NIFTY_INDEX_SECURITY_ID,
                ): 22500.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 10.0,
            }
        )
        for security_id in (1001, 2002):
            store._ltp_snapshots[
                (master_file.OPTION_EXCHANGE_SEGMENT, security_id)
            ].fetched_at -= timedelta(
                seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
            )
        return store, broker

    @staticmethod
    def _leg(security_id, right, strike, entry_ltp):
        return {
            "security_id": security_id,
            "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": f"NIFTY-{strike}-{right}",
            "strike": float(strike),
            "option_type": right,
            "expiry_date": date.today() + timedelta(days=3),
            "lot_size": 50,
            "entry_ltp": float(entry_ltp),
        }

    def test_bullish_hedged_entry_refuses_stale_leg_marks(self):
        store, broker = self._store_and_broker()
        worker = master_file.SupertrendBullishWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker.live_trading = True
        picked = (
            self._leg(1001, "PE", 22000, 100),
            self._leg(2002, "PE", 21000, 10),
            date.today() + timedelta(days=3),
        )
        with (
            patch.object(worker, "_pick_hedged_puts", return_value=picked),
            patch.object(worker, "_place_real_hedged_entry") as place,
        ):
            accepted = worker._enter_hedged_bullish_position(22500.0, None)
        self.assertFalse(accepted)
        place.assert_not_called()

    def test_bearish_hedged_entry_refuses_stale_leg_marks(self):
        store, broker = self._store_and_broker()
        worker = master_file.DonchianBearishWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker.live_trading = True
        picked = (
            self._leg(1001, "CE", 23000, 100),
            self._leg(2002, "CE", 24000, 10),
            date.today() + timedelta(days=3),
        )
        with (
            patch.object(worker, "_pick_hedged_calls", return_value=picked),
            patch.object(worker, "_place_real_hedged_entry") as place,
        ):
            accepted = worker._enter_hedged_bearish_position(22500.0, None)
        self.assertFalse(accepted)
        place.assert_not_called()

    def test_delta20_entry_refuses_stale_leg_marks(self):
        store, broker = self._store_and_broker()
        worker = master_file.Delta20HedgedSpreadWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker.live_trading = True
        worker.ce_monitor_meta = self._leg(1001, "CE", 23000, 100)
        worker.ce_hedge_meta = self._leg(2002, "CE", 23200, 10)
        with patch.object(worker, "_place_real_hedged_entry") as place:
            accepted = worker._enter_side("CE", 100.0, 95.0)
        self.assertFalse(accepted)
        place.assert_not_called()

    def test_bullish_hedged_pnl_uses_each_broker_leg_fill(self):
        store, broker = self._store_and_broker()
        store.update_ltp_map(
            {
                (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 10.0,
            }
        )
        worker = master_file.SupertrendBullishWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker.live_trading = True
        picked = (
            self._leg(1001, "PE", 22000, 100),
            self._leg(2002, "PE", 21000, 10),
            date.today() + timedelta(days=3),
        )
        client = _FakeShoonya(fill_prices=[8.0, 120.0, 110.0, 7.0])
        with (
            patch.object(worker, "_pick_hedged_puts", return_value=picked),
            patch.object(master_file, "execution_client", client),
        ):
            self.assertTrue(
                worker._enter_hedged_bullish_position(22500.0, None)
            )
            self.assertEqual(worker.pos.main_entry_price, 120.0)
            self.assertEqual(worker.pos.hedge_entry_price, 8.0)
            quantity = worker.pos.main_quantity
            worker.exit_position("TEST")

        self.assertAlmostEqual(worker.realized_pnl, 9.0 * quantity)

    def test_delta20_pnl_uses_each_broker_leg_fill(self):
        store, broker = self._store_and_broker()
        store.update_ltp_map(
            {
                (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 10.0,
            }
        )
        worker = master_file.Delta20HedgedSpreadWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker.live_trading = True
        worker.ce_monitor_meta = self._leg(1001, "CE", 23000, 100)
        worker.ce_hedge_meta = self._leg(2002, "CE", 23200, 10)
        client = _FakeShoonya(fill_prices=[8.0, 120.0, 110.0, 7.0])
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(worker._enter_side("CE", 100.0, 95.0))
            self.assertEqual(worker.ce_pos.main_entry_price, 120.0)
            self.assertEqual(worker.ce_pos.hedge_entry_price, 8.0)
            quantity = worker.ce_pos.main_quantity
            worker._exit_side("CE", "TEST")

        self.assertAlmostEqual(worker.realized_pnl, 9.0 * quantity)

    def test_bearish_hedged_pnl_uses_each_broker_leg_fill(self):
        store, broker = self._store_and_broker()
        store.update_ltp_map(
            {
                (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 10.0,
            }
        )
        worker = master_file.DonchianBearishWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker.live_trading = True
        picked = (
            self._leg(1001, "CE", 23000, 100),
            self._leg(2002, "CE", 24000, 10),
            date.today() + timedelta(days=3),
        )
        client = _FakeShoonya(fill_prices=[8.0, 120.0, 110.0, 7.0])
        with (
            patch.object(worker, "_pick_hedged_calls", return_value=picked),
            patch.object(master_file, "execution_client", client),
        ):
            self.assertTrue(
                worker._enter_hedged_bearish_position(22500.0, None)
            )
            self.assertEqual(worker.pos.main_entry_price, 120.0)
            self.assertEqual(worker.pos.hedge_entry_price, 8.0)
            quantity = worker.pos.main_quantity
            worker.exit_position("TEST")

        self.assertAlmostEqual(worker.realized_pnl, 9.0 * quantity)


class TestProfitShooterStrategyWorker(unittest.TestCase):
    """
    Tests the Profit Shooter override that picks lots dynamically based on
    the distance between entry and stop on the underlying.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.worker = master_file.ProfitShooterStrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )

    def test_compute_entry_lots_returns_positive_integer(self):
        """For a reasonable SL distance, the override must return >= 1 lot."""
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0,
            stop_underlying=22450.0,
            lot_size=50,
        )
        self.assertIsInstance(lots, int)
        self.assertGreaterEqual(lots, 1)

    def test_compute_entry_lots_handles_zero_distance(self):
        """Zero SL distance fails closed instead of inventing fallback risk."""
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0,
            stop_underlying=22500.0,
            lot_size=50,
        )
        self.assertIsInstance(lots, int)
        self.assertEqual(lots, 0)

    def test_one_lot_over_budget_is_skipped(self):
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0,
            stop_underlying=22449.0,
            lot_size=50,
        )

        self.assertEqual(lots, 0)

    def test_tiny_stop_never_exceeds_namespaced_five_lot_cap(self):
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0,
            stop_underlying=22499.9,
            lot_size=50,
        )

        self.assertEqual(lots, master_file.PROFIT_SHOOTER_MAX_LOTS)

    def test_build_strategy_frame_resamples_to_five_minutes(self):
        """Profit Shooter is a 5-minute method: the strategy frame must be built
        from the 1-min source resampled to 5-min candles, not raw 1-min bars."""
        n = 400
        ts = pd.date_range("2026-05-15 09:15", periods=n, freq="1min")
        close = pd.Series([22500.0 + i * 0.5 for i in range(n)])
        ohlc = pd.DataFrame({
            "timestamp": ts,
            "open":  close.shift(1).fillna(22500.0).values,
            "high":  (close + 1.5).values,
            "low":   (close - 1.5).values,
            "close": close.values,
        })
        frame = self.worker.build_strategy_frame(ohlc)
        # 400 complete 1-min bars -> 80 complete 5-min buckets.
        self.assertEqual(len(frame), n // 5)
        spacing = pd.to_datetime(frame["timestamp"]).diff().dropna().unique()
        self.assertEqual(len(spacing), 1)
        self.assertEqual(pd.Timedelta(spacing[0]), pd.Timedelta(minutes=5))

    def test_open_position_bypasses_entry_indicator_warmup(self):
        """An existing trade's hard stop cannot wait for 200 entry bars."""

        self.worker.pos.active = True

        self.assertEqual(self.worker.minimum_strategy_rows(), 1)
        self.assertEqual(self.worker.minimum_source_rows(), 1)


# =============================================================================
# TEST SUITE: GOLDMINE DYNAMIC LOT SIZING
# =============================================================================
class _NextOpenWorkerTestMixin:
    """Shared acceptance tests for one-bar ``NEXT_OPEN`` worker intents."""

    worker = None
    decision_type = None

    def _next_open_decision(
        self,
        *,
        action="ENTER_LONG",
        entry=100.0,
        stop=95.0,
        target=110.0,
        signal_at=datetime(2026, 7, 16, 10, 0),
    ):
        return self.decision_type(
            action=action,
            entry_underlying=entry,
            stop_underlying=stop,
            target_underlying=target,
            signal_triggered=True,
            debug={"entry_timing": "NEXT_OPEN", "timestamp": signal_at},
        )

    def test_next_open_signal_is_queued_instead_of_entered_immediately(self):
        decision = self._next_open_decision()
        self.worker.signal_engine.evaluate_candle = MagicMock(return_value=decision)
        self.worker.enter_position = MagicMock(return_value=True)

        self.worker.process_strategy_frame(pd.DataFrame({"close": [100.0]}))

        self.worker.enter_position.assert_not_called()
        self.assertIsNotNone(self.worker._pending_next_open)
        self.assertEqual(
            self.worker._pending_next_open.expected_open_at,
            datetime(2026, 7, 16, 10, 5),
        )

    def test_long_gap_rebases_stop_and_target_from_observed_next_open(self):
        decision = self._next_open_decision()
        self.assertTrue(self.worker._queue_next_open_decision("LONG", decision))
        self.worker.enter_position = MagicMock(return_value=True)

        consumed = self.worker.process_pending_entry(
            pd.DataFrame(
                {
                    "timestamp": [datetime(2026, 7, 16, 10, 5)],
                    "open": [120.0],
                }
            )
        )

        self.assertTrue(consumed)
        self.worker.enter_position.assert_called_once_with(
            "LONG",
            120.0,
            115.0,
            target_underlying=130.0,
        )
        self.assertEqual(self.worker.entry_submit_count, 1)
        self.assertIsNone(self.worker._pending_next_open)

    def test_short_gap_rebases_stop_and_target_from_observed_next_open(self):
        decision = self._next_open_decision(
            action="ENTER_SHORT",
            entry=100.0,
            stop=105.0,
            target=90.0,
        )
        self.assertTrue(self.worker._queue_next_open_decision("SHORT", decision))
        self.worker.enter_position = MagicMock(return_value=True)

        consumed = self.worker.process_pending_entry(
            pd.DataFrame(
                {
                    "timestamp": [datetime(2026, 7, 16, 10, 5)],
                    "open": [80.0],
                }
            )
        )

        self.assertTrue(consumed)
        self.worker.enter_position.assert_called_once_with(
            "SHORT",
            80.0,
            85.0,
            target_underlying=70.0,
        )
        self.assertIsNone(self.worker._pending_next_open)

    def test_missing_expected_open_expires_after_one_bar(self):
        decision = self._next_open_decision()
        self.assertTrue(self.worker._queue_next_open_decision("LONG", decision))
        self.worker.enter_position = MagicMock(return_value=True)

        consumed = self.worker.process_pending_entry(
            pd.DataFrame(
                {
                    "timestamp": [datetime(2026, 7, 16, 10, 10)],
                    "open": [120.0],
                }
            )
        )

        self.assertTrue(consumed)
        self.worker.enter_position.assert_not_called()
        self.assertIsNone(self.worker._pending_next_open)

    def test_pending_intent_waits_until_expected_open_slot(self):
        decision = self._next_open_decision()
        self.assertTrue(self.worker._queue_next_open_decision("LONG", decision))
        self.worker.enter_position = MagicMock(return_value=True)

        consumed = self.worker.process_pending_entry(
            pd.DataFrame(
                {
                    "timestamp": [datetime(2026, 7, 16, 10, 4)],
                    "open": [101.0],
                }
            )
        )

        self.assertFalse(consumed)
        self.worker.enter_position.assert_not_called()
        self.assertIsNotNone(self.worker._pending_next_open)


class TestGoldmineStrategyWorker(_NextOpenWorkerTestMixin, unittest.TestCase):
    """Goldmine reuses Profit Shooter's risk-based `_compute_entry_lots`."""

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.worker = master_file.GoldmineStrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        self.decision_type = master_file.GOLDMINE_LOGIC.GoldmineDecision

    def test_compute_entry_lots_returns_positive_integer(self):
        """For a reasonable SL distance, the sizer returns >= 1 lot."""
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0, stop_underlying=22450.0, lot_size=50
        )
        self.assertIsInstance(lots, int)
        self.assertGreaterEqual(lots, 1)

    def test_compute_entry_lots_handles_zero_distance(self):
        """Zero SL distance is an explicit no-trade decision."""
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0, stop_underlying=22500.0, lot_size=50
        )
        self.assertIsInstance(lots, int)
        self.assertEqual(lots, 0)

    def test_namespaced_max_lots_caps_tiny_stop(self):
        with patch.object(master_file, "GOLDMINE_MAX_LOTS", 2):
            lots = self.worker._compute_entry_lots(
                entry_underlying=22500.0,
                stop_underlying=22499.9,
                lot_size=50,
            )

        self.assertEqual(lots, 2)


# =============================================================================
# TEST SUITE: MONEY MACHINE DYNAMIC LOT SIZING
# =============================================================================
class TestMoneyMachineStrategyWorker(_NextOpenWorkerTestMixin, unittest.TestCase):
    """Money Machine reuses the same risk-based `_compute_entry_lots`."""

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.worker = master_file.MoneyMachineStrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        self.decision_type = master_file.MONEY_MACHINE_LOGIC.MoneyMachineDecision

    def test_compute_entry_lots_returns_positive_integer(self):
        """For a reasonable SL distance, the sizer returns >= 1 lot."""
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0, stop_underlying=22450.0, lot_size=50
        )
        self.assertIsInstance(lots, int)
        self.assertGreaterEqual(lots, 1)

    def test_compute_entry_lots_handles_zero_distance(self):
        """Zero SL distance is an explicit no-trade decision."""
        lots = self.worker._compute_entry_lots(
            entry_underlying=22500.0, stop_underlying=22500.0, lot_size=50
        )
        self.assertIsInstance(lots, int)
        self.assertEqual(lots, 0)

    def test_namespaced_max_lots_caps_tiny_stop(self):
        with patch.object(master_file, "MONEY_MACHINE_MAX_LOTS", 3):
            lots = self.worker._compute_entry_lots(
                entry_underlying=22500.0,
                stop_underlying=22499.9,
                lot_size=50,
            )

        self.assertEqual(lots, 3)


# =============================================================================
# TEST SUITE: PER-STRATEGY build_strategy_frame SMOKE TESTS
# =============================================================================
class TestStrategyFrameBuilders(unittest.TestCase):
    """
    Smoke tests for each worker's `build_strategy_frame`. We feed a synthetic
    OHLC frame large enough to satisfy each strategy's warm-up requirements
    and verify the call returns a non-None DataFrame without raising.

    Deep signal-logic correctness is out of scope for these smoke tests -
    those tests would essentially re-implement each strategy's indicator
    library. The goal here is to catch shape / interface regressions.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        # 400 1-min bars: enough warm-up for SMA200, ATR, Supertrend, etc.
        n = 400
        ts = pd.date_range("2026-05-15 09:15", periods=n, freq="1min")
        # Slight uptrend + small noise so indicators are well-defined.
        close = pd.Series(
            [22500.0 + i * 0.5 + ((i * 7) % 13 - 6) * 0.3 for i in range(n)]
        )
        self.ohlc = pd.DataFrame({
            "timestamp": ts,
            "open":  close.shift(1).fillna(22500.0).values,
            "high":  (close + 1.5).values,
            "low":   (close - 1.5).values,
            "close": close.values,
        })

    def _smoke(self, worker_cls):
        """Run `build_strategy_frame(self.ohlc)` and assert it returns a DataFrame."""
        worker = worker_cls(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        result = worker.build_strategy_frame(self.ohlc)
        self.assertIsInstance(result, pd.DataFrame)

    def test_renko_build_strategy_frame(self):
        self._smoke(master_file.RenkoStrategyWorker)

    def test_ema_build_strategy_frame(self):
        self._smoke(master_file.EMATrendStrategyWorker)

    def test_heikin_ashi_build_strategy_frame(self):
        self._smoke(master_file.HeikinAshiStrategyWorker)

    def test_profit_shooter_build_strategy_frame(self):
        self._smoke(master_file.ProfitShooterStrategyWorker)

    def test_goldmine_build_strategy_frame(self):
        self._smoke(master_file.GoldmineStrategyWorker)

    def test_money_machine_build_strategy_frame(self):
        self._smoke(master_file.MoneyMachineStrategyWorker)

    def test_pcr_vwap_atr_build_strategy_frame(self):
        self._smoke(master_file.OpeningStrikePCRVWAPATRWorker)

    def test_supertrend_bullish_build_strategy_frame(self):
        self._smoke(master_file.SupertrendBullishWorker)

    def test_donchian_bearish_build_strategy_frame(self):
        self._smoke(master_file.DonchianBearishWorker)


# =============================================================================
# TEST SUITE: SHOONYA LIVE-TRADING TOGGLE
# =============================================================================
class _FakeShoonya:
    """A stand-in for the active `execution_client` that records calls instead of
    hitting the broker.
    - `fail_on(symbol, side)` simulates an order reject on a specific leg.
    - `resolve_returns` overrides the resolved Shoonya symbol; pass "" to simulate
      a symbol-master resolution miss."""

    def __init__(
        self,
        fail_on=None,
        resolve_returns=None,
        result_status=OrderStatus.FILLED,
        fill_prices=None,
    ):
        self.calls = []      # (shoonya_symbol, side, quantity)
        self.order_tags = []
        self.resolved = []   # (underlying, option_type, strike)
        self._fail_on = fail_on or (lambda symbol, side: False)
        self._resolve_returns = resolve_returns
        self._result_status = result_status
        self._fill_prices = list(fill_prices or [])

    def resolve_option_symbol(self, underlying, expiry, option_type, strike,
                              exchange_segment="NFO"):
        self.resolved.append((underlying, option_type, float(strike)))
        if self._resolve_returns is not None:
            return self._resolve_returns
        return f"SHOONYA-{underlying}-{int(strike)}-{option_type}"

    def place_market_order(self, symbol, side, quantity,
                           exchange_segment="NFO", product_type="INTRADAY",
                           *, order_tag=""):
        self.calls.append((symbol, side, quantity))
        self.order_tags.append(order_tag)
        status = (
            OrderStatus.REJECTED
            if self._fail_on(symbol, side)
            else self._result_status
        )
        if callable(status):
            status = status(symbol, side)
        filled = {
            OrderStatus.FILLED: int(quantity),
            OrderStatus.PARTIAL: max(1, int(quantity) // 2),
            OrderStatus.REJECTED: 0,
            OrderStatus.UNKNOWN: 0,
        }[status]
        return OrderResult(
            order_id=f"ORD-{len(self.calls)}",
            requested_quantity=int(quantity),
            filled_quantity=filled,
            remaining_quantity=int(quantity) - filled,
            status=status,
            broker_state=status.value,
            reason=f"simulated {status.value.lower()} outcome",
            average_fill_price=(
                float(self._fill_prices[len(self.calls) - 1])
                if len(self._fill_prices) >= len(self.calls)
                else 0.0
            ),
        )

    def extract_order_id(self, resp):
        return resp.order_id if isinstance(resp, OrderResult) else ""


class TestEnvBool(unittest.TestCase):
    """`_env_bool` parses .env booleans forgivingly."""

    def test_truthy_values(self):
        for raw in ("1", "true", "TRUE", "Yes", "on", '"true"'):
            with patch.dict(os.environ, {"X_FLAG": raw}):
                self.assertTrue(master_file._env_bool("X_FLAG", False), raw)

    def test_falsy_and_default(self):
        for raw in ("0", "false", "no", "off", "garbage"):
            with patch.dict(os.environ, {"X_FLAG": raw}):
                self.assertFalse(master_file._env_bool("X_FLAG", True), raw)
        # Blank / unset falls back to the supplied default.
        with patch.dict(os.environ, {"X_FLAG": ""}):
            self.assertTrue(master_file._env_bool("X_FLAG", True))
        os.environ.pop("X_FLAG", None)
        self.assertFalse(master_file._env_bool("X_FLAG", False))


class TestSelectExecutionClient(unittest.TestCase):
    """`_select_execution_client` routes brokers and fails closed on a typo.

    Its own docstring calls this out as the reason the decision lives in one
    small function: a typo must never route real-money orders to another
    broker, and an unrecognised name must disable live trading entirely.
    """

    def _select(self, broker, **clients):
        """Run the selector with every broker client patched to a sentinel."""
        defaults = {
            "kotak_execution_client": "KOTAK-CLIENT",
            "shoonya_execution_client": "SHOONYA-CLIENT",
            "flattrade_execution_client": "FLATTRADE-CLIENT",
            "dhan_execution_client": "DHAN-CLIENT",
            "zerodha_execution_client": "ZERODHA-CLIENT",
            "mstock_execution_client": "MSTOCK-CLIENT",
        }
        defaults.update(clients)
        with ExitStack() as stack:
            for name, value in defaults.items():
                stack.enter_context(patch.object(master_file, name, value))
            return master_file._select_execution_client(broker)

    def test_each_broker_routes_to_its_own_client_and_segment(self):
        # The exchange-segment string is broker-specific and is passed straight
        # through to the order call, so a wrong value would reject every order.
        expected = {
            "KOTAK": ("KOTAK-CLIENT", "nse_fo"),
            "SHOONYA": ("SHOONYA-CLIENT", "NFO"),
            "FLATTRADE": ("FLATTRADE-CLIENT", "NFO"),
            "DHAN": ("DHAN-CLIENT", "NSE_FNO"),
            "ZERODHA": ("ZERODHA-CLIENT", "NFO"),
            "MSTOCK": ("MSTOCK-CLIENT", "NFO"),
        }
        for broker, (client, segment) in expected.items():
            with self.subTest(broker=broker), patch.dict(os.environ, {}, clear=False):
                got_client, got_segment, got_product = self._select(broker)
                self.assertEqual(got_client, client)
                self.assertEqual(got_segment, segment)
                self.assertEqual(got_product, "INTRADAY")

    def test_broker_name_is_case_and_whitespace_insensitive(self):
        client, segment, _product = self._select("  dhan  ")
        self.assertEqual(client, "DHAN-CLIENT")
        self.assertEqual(segment, "NSE_FNO")

    def test_product_type_comes_from_the_brokers_own_env_key(self):
        with patch.dict(os.environ, {"DHAN_PRODUCT_TYPE": "normal"}):
            _client, _segment, product = self._select("DHAN")
        self.assertEqual(product, "NORMAL")

    def test_unknown_broker_fails_closed(self):
        # "ZERODHAA" and "M-STOCK" are near-misses of real choices: a typo must
        # disable live trading, never fall through to a similarly named broker.
        for broker in ("UPSTOX", "ZERODHAA", "M-STOCK", "", "dhann", None):
            with self.subTest(broker=broker):
                self.assertEqual(
                    self._select(broker),
                    (None, "", "INTRADAY"),
                )

    def test_missing_client_yields_none_so_startup_forces_paper(self):
        # A broker whose SDK failed to import is None; the selector still
        # returns it so `_configure_startup_live_trading` disables live mode.
        client, segment, _product = self._select("DHAN", dhan_execution_client=None)
        self.assertIsNone(client)
        self.assertEqual(segment, "NSE_FNO")


class TestTimezoneAssumption(unittest.TestCase):
    """MAT-103: trading windows are pinned to Asia/Kolkata explicitly."""

    def test_ist_offset_produces_no_warning(self):
        offset = timedelta(hours=5, minutes=30)
        self.assertIsNone(master_file._timezone_assumption_warning(offset))

    def test_non_ist_host_offset_no_longer_needs_a_warning(self):
        for offset in (timedelta(0), timedelta(hours=-5), timedelta(hours=5, minutes=45)):
            self.assertIsNone(master_file._timezone_assumption_warning(offset), offset)

    def test_default_uses_system_offset(self):
        # Kept as a compatibility helper for callers from older scripts.
        system_offset = datetime.now().astimezone().utcoffset()
        self.assertIsNone(master_file._timezone_assumption_warning())
        self.assertIsNone(master_file._timezone_assumption_warning(system_offset))

    def test_ist_clock_is_timezone_aware(self):
        now = master_file._ist_now()
        self.assertIsNotNone(now.tzinfo)
        self.assertEqual(now.utcoffset(), timedelta(hours=5, minutes=30))


class TestGoogleSheetRetry(unittest.TestCase):
    """OPS-001: one transient gspread/network hiccup used to skip the day's P&L
    write entirely. The writer now takes a few slow retries before giving up
    (still strictly non-fatal)."""

    def _fake_gspread(self, fail_times: int):
        import types as _types

        calls = {"oauth": 0, "updates": []}

        class _WorksheetNotFound(Exception):
            pass

        class _FakeWorksheet:
            def get_all_values(self):
                return [["Strategy", "2026-07-07"], ["Renko", ""]]

            def update_cells(self, cells, value_input_option=""):
                calls["updates"].append(list(cells))

        class _FakeSpreadsheet:
            def worksheet(self, name):
                return _FakeWorksheet()

        class _FakeClient:
            def open_by_key(self, key):
                return _FakeSpreadsheet()

        def _oauth(**kwargs):
            calls["oauth"] += 1
            if calls["oauth"] <= fail_times:
                raise ConnectionError("simulated transient Google outage")
            return _FakeClient()

        module = _types.ModuleType("gspread")
        module.oauth = _oauth
        module.WorksheetNotFound = _WorksheetNotFound
        module.Cell = lambda row, col, value: (row, col, value)
        return module, calls

    def _run_writer(self, fake_module):
        with (
            patch.dict(sys.modules, {"gspread": fake_module}),
            patch.dict(os.environ, {"GSHEET_ID": "sheet-id"}),
            patch.object(master_file, "_parse_eod_pnl_by_day",
                         return_value={"2026-07-07": {"Renko": 123.0}}),
            patch.object(master_file, "_compute_pnl_sheet_updates",
                         return_value=([(1, 1, 123.0)], [])),
            patch.object(master_file.time, "sleep"),   # retries must not slow tests
        ):
            return master_file._update_pnl_google_sheet()

    def test_transient_failure_is_retried_then_writes(self):
        fake, calls = self._fake_gspread(fail_times=1)
        published = self._run_writer(fake)
        self.assertEqual(calls["oauth"], 2)            # failed once, then succeeded
        self.assertEqual(len(calls["updates"]), 1)     # the day's P&L was written
        self.assertTrue(published)

    def test_persistent_failure_stays_bounded_and_nonfatal(self):
        fake, calls = self._fake_gspread(fail_times=99)
        published = self._run_writer(fake)              # must not raise
        self.assertEqual(calls["oauth"], 3)             # bounded attempts
        self.assertEqual(calls["updates"], [])
        self.assertFalse(published)


class TestExecutionModeResults(unittest.TestCase):
    """End-of-day logs, Telegram, and Sheet rows must retain execution provenance."""

    @staticmethod
    def _worker(name: str, mode: str, pnl: float, trades: int):
        worker = MagicMock()
        worker.strategy_name = name
        worker.realized_pnl = pnl
        worker.completed_trades = trades
        worker.session_execution_mode.return_value = mode
        return worker

    def test_eod_summary_reports_mixed_mode_and_per_strategy_modes(self):
        event_queue = master_file.queue.Queue()
        workers = [
            self._worker("Renko", "LIVE", 100.0, 1),
            self._worker("EMA", "PAPER", -25.0, 2),
        ]

        master_file._publish_eod_summary(workers, event_queue)

        event = event_queue.get_nowait()
        self.assertEqual(event["mode"], "MIXED")
        self.assertEqual([row["mode"] for row in event["rows"]], ["LIVE", "PAPER"])
        self.assertIn("[MIXED]", master_file.format_trade_message(event))

    def test_log_parser_keeps_new_modes_and_legacy_paper_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-07-16 15:15:00,000 | INFO | RenkoThread | "
                "Result summary | Mode=LIVE | Trades=1 | RealizedPnL=100.00\n"
                "2026-07-16 15:16:00,000 | INFO | EMAThread | "
                "Result summary | Mode=MIXED | Trades=2 | RealizedPnL=-25.00\n"
                "2026-07-15 15:15:00,000 | INFO | RenkoThread | "
                "Paper summary | Trades=1 | RealizedPnL=50.00\n",
                encoding="utf-8",
            )

            parsed = master_file._parse_eod_pnl_by_day(path)

        # `trades` rides along so a restarted runner's empty summary cannot erase
        # a finished session; only pnl/mode reach the sheet.
        self.assertEqual(
            parsed["2026-07-16"]["Renko"], {"pnl": 100.0, "mode": "LIVE", "trades": 1}
        )
        self.assertEqual(
            parsed["2026-07-16"]["EMA"], {"pnl": -25.0, "mode": "MIXED", "trades": 2}
        )
        self.assertEqual(
            parsed["2026-07-15"]["Renko"], {"pnl": 50.0, "mode": "PAPER", "trades": 1}
        )

    def test_pnl_window_reaches_the_market_close(self):
        """2026-08-03: the window ended at 15:21 and shutdown ran late.

        Summaries normally land at 15:20, so the old cutoff left ONE MINUTE of
        margin. That day 53 of 54 lines fell outside it and were discarded; the
        only cell that reached the Sheet was the one strategy whose summary
        happened to be logged at 11:00. The end is now the market close.
        """
        self.assertEqual(master_file._PNL_LOG_WINDOW_END, (15, 30))
        # The exact times seen on 2026-08-03 must now be accepted...
        for stamp in ("2026-08-03 15:28:04,444", "2026-08-03 15:30:59,000"):
            self.assertTrue(master_file._asctime_in_pnl_window(stamp), stamp)
        # ...while an after-market run still cannot overwrite a real session.
        for stamp in ("2026-08-03 15:31:00,000", "2026-08-03 17:02:11,000",
                      "2026-08-03 09:14:59,000"):
            self.assertFalse(master_file._asctime_in_pnl_window(stamp), stamp)

    def test_discarded_summaries_for_today_are_reported(self):
        """The old failure was SILENT: a clean-looking run and a blank Sheet."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                # Inside the window -> parsed.
                "2026-08-03 15:20:00,000 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=100.00\n"
                # Today but too late -> dropped, and must be announced.
                "2026-08-03 15:44:00,000 | INFO | EMAThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=-25.00\n"
                # A different day outside the window must NOT be reported today.
                "2026-07-16 18:00:00,000 | INFO | GoldmineThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=5.00\n",
                encoding="utf-8",
            )
            with self.assertLogs(master_file.logger, level="WARNING") as captured:
                parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")

        self.assertEqual(parsed["2026-08-03"]["Renko"]["pnl"], 100.0)
        self.assertNotIn("EMA", parsed.get("2026-08-03", {}))
        warning = "\n".join(captured.output)
        self.assertIn("P&L SHEET", warning)
        self.assertIn("1 of today", warning)          # only today's line counted
        self.assertNotIn("2 of today", warning)

    def test_a_restarted_runner_cannot_erase_a_finished_session(self):
        """2026-08-03: the runner was restarted at ~15:29.

        Every worker in the fresh process logged "Trades=0 | RealizedPnL=0.00" as
        soon as it reached square-off -- seven minutes after the real figures.
        Under plain last-write-wins, widening the window to catch the real 15:28
        lines would have let those zeros overwrite a whole trading day, writing 27
        cells of 0.00. A later summary may only win if it saw at least as many
        trades.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 15:28:05,033 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=2 | RealizedPnL=3165.50\n"
                "2026-08-03 15:30:22,528 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=0 | RealizedPnL=0.00\n"
                # A strategy that genuinely did nothing all day still records 0.00.
                "2026-08-03 15:30:22,530 | INFO | MoneyMachineThread | "
                "Result summary | Mode=PAPER | Trades=0 | RealizedPnL=0.00\n",
                encoding="utf-8",
            )
            parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")

        self.assertEqual(parsed["2026-08-03"]["Renko"]["pnl"], 3165.50)
        self.assertEqual(parsed["2026-08-03"]["MoneyMachine"]["pnl"], 0.00)

    def test_a_later_summary_with_more_trades_still_wins(self):
        """Last-write-wins must survive for the ordinary re-entry case."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 11:00:00,000 | INFO | LongStrangleThread | "
                "Result summary | Mode=PAPER | Trades=4 | RealizedPnL=100.00\n"
                "2026-08-03 15:20:00,000 | INFO | LongStrangleThread | "
                "Result summary | Mode=PAPER | Trades=12 | RealizedPnL=-760.50\n",
                encoding="utf-8",
            )
            parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")

        self.assertEqual(parsed["2026-08-03"]["LongStrangle"]["pnl"], -760.50)

    def test_no_warning_when_every_summary_is_inside_the_window(self):
        """A normal day must stay quiet -- this warning has to mean something."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 15:20:00,000 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=100.00\n",
                encoding="utf-8",
            )
            with patch.object(master_file.logger, "warning") as warn:
                master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")
        warn.assert_not_called()

    def test_sheet_uses_mode_specific_labels_without_turning_pnl_into_text(self):
        values = [
            ["Strategy", "2026-07-16"],
            ["Renko Strategy [LIVE]", ""],
            ["EMA Strategy [MIXED]", ""],
            ["Renko Strategy", ""],
        ]
        pnl_by_day = {
            "2026-07-16": {
                "Renko": {"pnl": 100.0, "mode": "LIVE"},
                "EMA": {"pnl": -25.0, "mode": "MIXED"},
            }
        }

        updates, unmatched = master_file._compute_pnl_sheet_updates(
            values, pnl_by_day, "2026-07-16"
        )

        self.assertEqual(updates, [(1, 1, 100.0), (2, 1, -25.0)])
        self.assertEqual(unmatched, [])

    def test_cpr_ai_paper_live_and_mixed_results_reach_their_dedicated_rows(self):
        """Route CPR AI PAPER, LIVE, and MIXED totals to three distinct rows.

        The log text is synthetic, but it follows the real end-of-day summary
        format. Distinct row indices prove a broker-backed result cannot silently
        overwrite the paper strategy's historical series.
        """

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 15:20:00,000 | INFO | CPR AIThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=10.00\n"
                "2026-08-04 15:20:00,000 | INFO | CPR AIThread | "
                "Result summary | Mode=LIVE | Trades=2 | RealizedPnL=20.00\n"
                "2026-08-05 15:20:00,000 | INFO | CPR AIThread | "
                "Result summary | Mode=MIXED | Trades=3 | RealizedPnL=30.00\n",
                encoding="utf-8",
            )
            parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-05")

        values = [
            ["Strategy", "2026-08-03", "2026-08-04", "2026-08-05"],
            ["CPR AI Agent Strategy", "", "", ""],
            ["CPR AI Agent Strategy [LIVE]", "", "", ""],
            ["CPR AI Agent Strategy [MIXED]", "", "", ""],
        ]
        updates, unmatched = master_file._compute_pnl_sheet_updates(
            values,
            parsed,
            "2026-08-05",
        )

        self.assertEqual(
            updates,
            [(1, 1, 10.0), (2, 2, 20.0), (3, 3, 30.0)],
        )
        self.assertEqual(unmatched, [])


class TestOptionChainQuoteParsing(unittest.TestCase):
    """The pure half of the spread gate: getting a bid/ask out of the payload."""

    def test_reads_the_documented_dhan_fields(self):
        bid, ask = master_file._extract_quote_from_chain_node(
            {"top_bid_price": 100.0, "top_ask_price": 101.0}
        )
        self.assertEqual((bid, ask), (100.0, 101.0))

    def test_accepts_alternate_key_spellings(self):
        """The SDK has shifted key casing between minor releases before."""
        bid, ask = master_file._extract_quote_from_chain_node(
            {"best_bid": 10.0, "best_ask": 10.5}
        )
        self.assertEqual((bid, ask), (10.0, 10.5))

    def test_falls_back_to_the_depth_ladder(self):
        bid, ask = master_file._extract_quote_from_chain_node(
            {"depth": {"buy": [{"price": 20.0}], "sell": [{"price": 21.0}]}}
        )
        self.assertEqual((bid, ask), (20.0, 21.0))

    def test_malformed_nodes_are_no_quote_not_an_exception(self):
        for node in (None, "nonsense", {}, {"top_bid_price": "abc"}, {"depth": {"buy": []}}):
            self.assertEqual(master_file._extract_quote_from_chain_node(node), (0.0, 0.0))

    def test_finds_the_right_strike_and_side(self):
        resp = {
            "status": "success",
            "data": {"oc": {
                "22500.000000": {
                    "ce": {"top_bid_price": 100.0, "top_ask_price": 101.0},
                    "pe": {"top_bid_price": 50.0, "top_ask_price": 52.0},
                },
                "22600.000000": {"ce": {"top_bid_price": 1.0, "top_ask_price": 9.0}},
            }},
        }
        self.assertEqual(master_file._parse_option_chain_quote(resp, 22500.0, "CE"), (100.0, 101.0))
        self.assertEqual(master_file._parse_option_chain_quote(resp, 22500.0, "PE"), (50.0, 52.0))
        # Strike keys are stringified floats, so the match must be numeric.
        self.assertEqual(master_file._parse_option_chain_quote(resp, 22600, "CE"), (1.0, 9.0))

    def test_absent_strike_or_failed_status_is_no_quote(self):
        ok = {"status": "success", "data": {"oc": {"1.0": {"ce": {"top_bid_price": 1.0,
                                                                 "top_ask_price": 2.0}}}}}
        self.assertEqual(master_file._parse_option_chain_quote(ok, 99999.0, "CE"), (0.0, 0.0))
        failed = {"status": "failure", "data": {"oc": {"1.0": {"ce": {"top_bid_price": 1.0,
                                                                     "top_ask_price": 2.0}}}}}
        self.assertEqual(master_file._parse_option_chain_quote(failed, 1.0, "CE"), (0.0, 0.0))
        self.assertEqual(master_file._parse_option_chain_quote(None, 1.0, "CE"), (0.0, 0.0))


class TestRelativeSpreadPct(unittest.TestCase):
    def test_spread_is_measured_against_the_mid(self):
        # bid 99 / ask 101 -> mid 100 -> 2 wide -> 2%.
        self.assertAlmostEqual(master_file._relative_spread_pct(99.0, 101.0), 2.0)

    def test_a_broken_book_is_unknown_never_tight(self):
        """None, not 0.0 -- a crossed or empty book must never read as a tight one."""
        for bid, ask in ((0.0, 10.0), (10.0, 0.0), (11.0, 10.0), (-1.0, 5.0)):
            self.assertIsNone(master_file._relative_spread_pct(bid, ask))


class TestSpreadGate(unittest.TestCase):
    """The decision half: who gets refused, and what happens when it cannot check."""

    def setUp(self):
        master_file._option_chain_quote_cache.clear()
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=threading.Event(), broker=self.broker
        )
        self.expiry = date.today() + timedelta(days=7)

    def tearDown(self):
        master_file._option_chain_quote_cache.clear()

    def _chain(self, bid, ask):
        return {"status": "success",
                "data": {"oc": {"22500.000000": {"ce": {"top_bid_price": bid,
                                                        "top_ask_price": ask}}}}}

    def _gate(self):
        return self.worker._spread_gate_allows_entry(
            "LONG", "NIFTY-22500-CE", 22500.0, "CE", self.expiry
        )

    def test_disabled_gate_never_calls_the_rate_limited_endpoint(self):
        self.worker.max_spread_pct = 0.0
        self.assertTrue(self._gate())
        self.broker.fetch_option_chain.assert_not_called()

    def test_tight_spread_passes(self):
        self.worker.max_spread_pct = 2.0
        self.broker.fetch_option_chain.return_value = self._chain(100.0, 100.5)
        self.assertTrue(self._gate())

    def test_wide_spread_is_refused_in_paper_AND_live(self):
        """Deterministic market property -> same answer both ways, so the Sheet's
        paper rows stay predictive of live behaviour."""
        self.worker.max_spread_pct = 2.0
        self.broker.fetch_option_chain.return_value = self._chain(90.0, 110.0)  # 20%
        self.worker.live_trading = False
        self.assertFalse(self._gate())
        master_file._option_chain_quote_cache.clear()
        self.worker.live_trading = True
        self.assertFalse(self._gate())

    def test_unknown_quote_refuses_live_but_lets_paper_through(self):
        """Mirrors `_get_dealable_option_ltp`: real money is not spent on a check
        we could not run, but paper keeps the observation."""
        self.worker.max_spread_pct = 2.0
        self.broker.fetch_option_chain.return_value = self._chain(0.0, 0.0)
        self.worker.live_trading = True
        self.assertFalse(self._gate())
        self.worker.live_trading = False
        self.assertTrue(self._gate())

    def test_chain_exception_is_treated_as_unknown_not_as_a_pass(self):
        self.worker.max_spread_pct = 2.0
        self.broker.fetch_option_chain.side_effect = RuntimeError("rate limited")
        self.worker.live_trading = True
        self.assertFalse(self._gate())

    def test_chain_response_is_shared_within_the_rate_limit_window(self):
        """Dhan allows one /optionchain per 3s per (underlying, expiry)."""
        self.worker.max_spread_pct = 2.0
        self.broker.fetch_option_chain.return_value = self._chain(100.0, 100.5)
        self.assertTrue(self._gate())
        self.assertTrue(self._gate())
        self.assertEqual(self.broker.fetch_option_chain.call_count, 1)


class TestChainLiquidityScore(unittest.TestCase):
    """Reproduces the upstream compute_chain_metrics arithmetic."""

    @staticmethod
    def _chain(nodes):
        return {"status": "success", "data": {"oc": nodes}}

    def test_matches_the_upstream_formula(self):
        # One strike, CE only: bid 99 / ask 101 -> spread 2%, oi 5000.
        # spread_score = 100 - 2*8 = 84 ; oi_score = 5000/100 = 50
        # liquidity = 84*0.6 + 50*0.4 = 50.4 + 20 = 70.4
        score, parts = master_file._chain_liquidity_score(self._chain({
            "22500.000000": {"ce": {"top_bid_price": 99.0, "top_ask_price": 101.0, "oi": 5000}},
        }))
        self.assertAlmostEqual(score, 70.4, places=6)
        self.assertAlmostEqual(parts["spread_score"], 84.0)
        self.assertAlmostEqual(parts["oi_score"], 50.0)

    def test_scores_are_clamped_at_both_ends(self):
        # Spread 20% -> 100-160 = -60, clamped to 0. OI 2,000,000 -> clamped to 100.
        score, parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"top_bid_price": 90.0, "top_ask_price": 110.0, "oi": 2000000}},
        }))
        self.assertEqual(parts["spread_score"], 0.0)
        self.assertEqual(parts["oi_score"], 100.0)
        self.assertAlmostEqual(score, 40.0)

    def test_uses_the_upper_median_like_upstream(self):
        """`sorted(x)[len(x)//2]`, NOT the mean of the two middle values."""
        # Four quoted legs with spreads 0%, 2%, 4%, 20%; upper median = 4%.
        _score, parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"top_bid_price": 100.0, "top_ask_price": 100.0, "oi": 100},
                    "pe": {"top_bid_price": 99.0, "top_ask_price": 101.0, "oi": 100}},
            "2.0": {"ce": {"top_bid_price": 98.0, "top_ask_price": 102.0, "oi": 100},
                    "pe": {"top_bid_price": 90.0, "top_ask_price": 110.0, "oi": 100}},
        }))
        self.assertAlmostEqual(parts["median_spread_pct"], 4.0)
        self.assertEqual(parts["strikes"], 4)

    def test_both_ce_and_pe_legs_count(self):
        _score, parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"top_bid_price": 1.0, "top_ask_price": 1.0, "oi": 10},
                    "pe": {"top_bid_price": 1.0, "top_ask_price": 1.0, "oi": 10}},
        }))
        self.assertEqual(parts["strikes"], 2)

    def test_missing_components_fall_back_to_fifty_like_upstream(self):
        """A chain with strikes but no usable quotes/OI scores 50, not 0."""
        score, _parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"last_price": 5.0}},
        }))
        self.assertAlmostEqual(score, 50.0)

    def test_an_empty_or_broken_chain_is_unknown_not_liquid(self):
        """Deliberate deviation: upstream scores an EMPTY chain 50 and lets it
        through. Here it is None, so live fails closed."""
        for resp in (None, {}, {"status": "failure", "data": {"oc": {"1.0": {}}}},
                     self._chain({})):
            score, _ = master_file._chain_liquidity_score(resp)
            self.assertIsNone(score)


class TestLiquidityGate(unittest.TestCase):
    def setUp(self):
        master_file._option_chain_quote_cache.clear()
        self.addCleanup(master_file._option_chain_quote_cache.clear)
        self.broker = MagicMock()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(),
            broker=self.broker,
        )
        self.expiry = date.today() + timedelta(days=7)

    def _gate(self):
        return self.worker._liquidity_gate_allows_entry("LONG", "NIFTY-22500-CE", self.expiry)

    def _chain(self, bid, ask, oi):
        return {"status": "success",
                "data": {"oc": {"22500.000000": {"ce": {"top_bid_price": bid,
                                                        "top_ask_price": ask,
                                                        "oi": oi}}}}}

    def test_disabled_gate_never_calls_the_endpoint(self):
        self.worker.min_liquidity_score = 0.0
        self.assertTrue(self._gate())
        self.broker.fetch_option_chain.assert_not_called()

    def test_liquid_chain_passes(self):
        self.worker.min_liquidity_score = 30.0
        self.broker.fetch_option_chain.return_value = self._chain(99.0, 101.0, 5000)
        self.assertTrue(self._gate())

    def test_illiquid_chain_is_refused_in_paper_and_live(self):
        self.worker.min_liquidity_score = 30.0
        # 20% spread -> spread_score 0 ; OI 100 -> oi_score 1 -> score 0.4
        self.broker.fetch_option_chain.return_value = self._chain(90.0, 110.0, 100)
        self.worker.live_trading = False
        self.assertFalse(self._gate())
        master_file._option_chain_quote_cache.clear()
        self.worker.live_trading = True
        self.assertFalse(self._gate())

    def test_unscorable_chain_refuses_live_but_lets_paper_through(self):
        self.worker.min_liquidity_score = 30.0
        self.broker.fetch_option_chain.side_effect = RuntimeError("rate limited")
        self.worker.live_trading = True
        self.assertFalse(self._gate())
        self.worker.live_trading = False
        self.assertTrue(self._gate())

    def test_both_gates_share_one_chain_fetch(self):
        """The whole point of the shared cache: two gates, one rate-limited call."""
        self.worker.max_spread_pct = 2.0
        self.worker.min_liquidity_score = 30.0
        self.broker.fetch_option_chain.return_value = self._chain(99.0, 101.0, 5000)
        self.assertTrue(
            self.worker._spread_gate_allows_entry(
                "LONG", "NIFTY-22500-CE", 22500.0, "CE", self.expiry
            )
        )
        self.assertTrue(self._gate())
        self.assertEqual(self.broker.fetch_option_chain.call_count, 1)


class TestSpreadGateDefaults(unittest.TestCase):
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


class TestVirtualTradingToggle(unittest.TestCase):
    """The per-strategy virtual (paper) gate: a strategy runs unless its
    `<PREFIX>_VIRTUAL_TRADING` is explicitly false. Default is everything runs,
    and there is deliberately NO global master switch."""

    def test_default_is_enabled_when_key_absent(self):
        os.environ.pop("RENKO_VIRTUAL_TRADING", None)
        self.assertTrue(master_file._strategy_virtual_trading_enabled("Renko"))

    def test_explicit_false_disables(self):
        with patch.dict(os.environ, {"RENKO_VIRTUAL_TRADING": "false"}):
            self.assertFalse(master_file._strategy_virtual_trading_enabled("Renko"))

    def test_explicit_true_enables(self):
        with patch.dict(os.environ, {"RENKO_VIRTUAL_TRADING": "true"}):
            self.assertTrue(master_file._strategy_virtual_trading_enabled("Renko"))

    def test_unmapped_strategy_fails_open(self):
        """A strategy name with no env prefix must never be silently disabled."""
        self.assertTrue(master_file._strategy_virtual_trading_enabled("NoSuchStrategy"))

    def test_toggle_is_independent_per_strategy(self):
        """Disabling one strategy does not affect another."""
        with patch.dict(os.environ, {"RENKO_VIRTUAL_TRADING": "false"}):
            self.assertFalse(master_file._strategy_virtual_trading_enabled("Renko"))
            self.assertTrue(master_file._strategy_virtual_trading_enabled("EMA"))

    def test_sl_hunting_prefix_respected(self):
        """The optional agent maps to SL_HUNTING; its virtual gate must work too."""
        if "SL Hunting AI" not in master_file.STRATEGY_ENV_PREFIX:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        with patch.dict(os.environ, {"SL_HUNTING_VIRTUAL_TRADING": "false"}):
            self.assertFalse(master_file._strategy_virtual_trading_enabled("SL Hunting AI"))


# =============================================================================
# TEST SUITE: LONG STRANGLE WORKER
# =============================================================================
class TestLongStrangleWorker(unittest.TestCase):
    """
    OTM1 strike resolution, the trailing-stop ladder (pure function),
    independent per-leg exits, registry coverage, and paper-by-default.
    """

    @classmethod
    def setUpClass(cls):
        # The shared resolver test uses 500-point strike gaps; the strangle
        # needs adjacent 50-point strikes to exercise the OTM1 offset, so we
        # build a dedicated synthetic instrument master here.
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.csv_path = Path(cls.tmpdir.name) / "all_instrument 1.csv"
        cls.exp1 = (date.today() + timedelta(days=7)).isoformat()
        cls.exp2 = (date.today() + timedelta(days=14)).isoformat()
        rows = []
        sec = 50000
        for exp in (cls.exp1, cls.exp2):
            for strike in (22400, 22450, 22500, 22550, 22600):
                for right in ("CE", "PE"):
                    rows.append({
                        "EXCH_ID": "NSE", "SEGMENT": "D", "INSTRUMENT": "OPTIDX",
                        "SYMBOL_NAME": f"NIFTY-{exp}-{strike}-{right}",
                        "DISPLAY_NAME": f"NIFTY {exp} {strike} {right}",
                        "SM_EXPIRY_DATE": exp, "LOT_SIZE": "75",
                        "SECURITY_ID": str(sec), "STRIKE_PRICE": str(strike),
                        "OPTION_TYPE": right, "UNDERLYING_SYMBOL": "NIFTY",
                    })
                    sec += 1
        pd.DataFrame(rows).to_csv(cls.csv_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def _make_resolver(self):
        import logging
        glob_pattern = str(Path(self.tmpdir.name) / "all_instrument *.csv")
        return master_file.OptionsContractResolver(
            underlying="NIFTY",
            instrument_master_glob=glob_pattern,
            log=logging.getLogger("test_strangle_resolver"),
        )

    # ----- get_otm_option resolver -----------------------------------------
    def test_get_otm_option_ce_is_one_strike_above_atm(self):
        """CE OTM1 sits one step ABOVE the ATM strike, current-week expiry."""
        resolver = self._make_resolver()
        # spot 22510 -> ATM 22500 -> OTM1 CE = 22550.
        contract = resolver.get_otm_option(spot_price=22510.0, right="CE", otm_steps=1)
        self.assertEqual(contract["option_type"], "CE")
        self.assertEqual(contract["strike"], 22550.0)
        self.assertEqual(contract["lot_size"], 75)
        self.assertEqual(contract["expiry_date"].isoformat(), self.exp1)

    def test_get_otm_option_pe_is_one_strike_below_atm(self):
        """PE OTM1 sits one step BELOW the ATM strike."""
        resolver = self._make_resolver()
        # spot 22510 -> ATM 22500 -> OTM1 PE = 22450.
        contract = resolver.get_otm_option(spot_price=22510.0, right="PE", otm_steps=1)
        self.assertEqual(contract["option_type"], "PE")
        self.assertEqual(contract["strike"], 22450.0)

    def test_get_otm_option_rejects_bad_right(self):
        resolver = self._make_resolver()
        with self.assertRaises(ValueError):
            resolver.get_otm_option(spot_price=22500.0, right="XX", otm_steps=1)

    def test_get_otm_option_rejects_invalid_spot(self):
        resolver = self._make_resolver()
        with self.assertRaises(ValueError):
            resolver.get_otm_option(spot_price=0, right="CE", otm_steps=1)

    # ----- _compute_trailing_sl ladder (pure function) ---------------------
    def test_trailing_sl_initial_is_five_pct_below_entry(self):
        sl = master_file.LongStrangleWorker._compute_trailing_sl(
            entry_premium=100.0, high_water_premium=100.0,
            sl_pct=0.05, trail_trigger_pct=1.0, trail_step_pct=1.0,
        )
        self.assertAlmostEqual(sl, 95.0)

    def test_trailing_sl_reaches_breakeven_at_five_pct_gain(self):
        sl = master_file.LongStrangleWorker._compute_trailing_sl(
            entry_premium=100.0, high_water_premium=105.0,
            sl_pct=0.05, trail_trigger_pct=1.0, trail_step_pct=1.0,
        )
        self.assertAlmostEqual(sl, 100.0)

    def test_trailing_sl_locks_profit_above_breakeven(self):
        sl = master_file.LongStrangleWorker._compute_trailing_sl(
            entry_premium=100.0, high_water_premium=110.0,
            sl_pct=0.05, trail_trigger_pct=1.0, trail_step_pct=1.0,
        )
        self.assertAlmostEqual(sl, 105.0)

    def test_trailing_sl_safe_on_zero_entry(self):
        sl = master_file.LongStrangleWorker._compute_trailing_sl(
            entry_premium=0.0, high_water_premium=0.0,
            sl_pct=0.05, trail_trigger_pct=1.0, trail_step_pct=1.0,
        )
        self.assertEqual(sl, 0.0)

    # ----- Worker behaviour with a fake store + mocked resolver ------------
    def _make_worker(self):
        store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        # Any cache-miss LTP lookup returns "no price" rather than a MagicMock,
        # so a deliberately-absent leg resolves cleanly to its fallback.
        broker.fetch_ltp_map.return_value = {}
        worker = master_file.LongStrangleWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )

        # Canned OTM contracts so the worker never touches a CSV.
        def fake_otm(spot, right, otm_steps=1, expiry=None):
            if right == "CE":
                return {
                    "security_id": 1001, "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
                    "trading_symbol": "NIFTY-CE", "custom_symbol": "NIFTY CE",
                    "strike": 22550.0, "option_type": "CE", "expiry_date": date.today(),
                    "days_to_expiry": 2, "lot_size": 75, "spot_reference": spot,
                    "atm_strike_rounded": 22500.0, "target_strike": 22550.0,
                }
            return {
                "security_id": 2002, "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
                "trading_symbol": "NIFTY-PE", "custom_symbol": "NIFTY PE",
                "strike": 22450.0, "option_type": "PE", "expiry_date": date.today(),
                "days_to_expiry": 2, "lot_size": 75, "spot_reference": spot,
                "atm_strike_rounded": 22500.0, "target_strike": 22450.0,
            }

        worker.contract_resolver = MagicMock()
        worker.contract_resolver.get_otm_option.side_effect = fake_otm
        return worker, store

    def test_enter_both_legs_opens_two_independent_positions(self):
        worker, store = self._make_worker()
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._enter_both_legs()
        self.assertTrue(worker.ce_pos.active)
        self.assertTrue(worker.pe_pos.active)
        self.assertTrue(worker.entered_today)
        self.assertEqual(worker.ce_pos.entry_trade_price, 100.0)
        self.assertEqual(worker.pe_pos.entry_trade_price, 90.0)
        self.assertEqual(worker.ce_pos.quantity, 75)  # 1 lot * 75

    def test_live_strangle_entry_refuses_a_stale_leg_mark(self):
        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map(
            {
                (
                    master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                    master_file.NIFTY_INDEX_SECURITY_ID,
                ): 22510.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            }
        )
        snapshot = store._ltp_snapshots[
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001)
        ]
        snapshot.fetched_at -= timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        client = _FakeShoonya()

        with patch.object(master_file, "execution_client", client):
            worker._enter_both_legs()

        self.assertFalse(worker.ce_pos.active)
        self.assertEqual(client.calls, [])

    def test_live_strangle_uses_broker_prices_for_each_leg(self):
        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map(
            {
                (
                    master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                    master_file.NIFTY_INDEX_SECURITY_ID,
                ): 22510.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
            }
        )
        client = _FakeShoonya(fill_prices=[125.0, 95.0, 115.0])

        with patch.object(master_file, "execution_client", client):
            worker._enter_both_legs()
            self.assertEqual(worker.ce_pos.entry_trade_price, 125.0)
            self.assertEqual(worker.pe_pos.entry_trade_price, 95.0)
            quantity = worker.ce_pos.quantity
            worker._exit_leg("CE", "TEST")

        self.assertAlmostEqual(worker.realized_pnl, -10.0 * quantity)

    def test_order_product_defaults_to_live_product_and_is_overridable(self):
        """Live orders carry the worker's own product; the default is unchanged.

        An ordinary worker must keep sending the module-level
        ``LIVE_PRODUCT_TYPE``; a worker whose ``order_product_type`` is set
        (as BTST will, to the overnight "NORMAL") must send that instead.
        """

        class ProductRecordingFake(_FakeShoonya):
            """Fake broker that records the ``product_type`` each live order was sent with."""
            def __init__(self):
                """Start with an empty list of recorded products."""
                super().__init__()
                self.products = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                """Record the product, then place the order as the plain Shoonya fake would."""
                self.products.append(kwargs.get("product_type"))
                return super().place_market_order(
                    symbol, side, quantity, order_tag=kwargs.get("order_tag", "")
                )

        def run_live_entry(worker, store):
            """Arm the worker live, give it prices, enter both legs through the fake broker and return the
            products used.
            """
            worker.live_trading = True
            store.update_ltp_map({
                (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                 master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
                (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
            })
            fake = ProductRecordingFake()
            with patch.object(master_file, "execution_client", fake):
                worker._enter_both_legs()
            return fake.products

        worker, store = self._make_worker()
        self.assertEqual(worker.order_product_type, master_file.LIVE_PRODUCT_TYPE)
        default_products = run_live_entry(worker, store)
        self.assertTrue(default_products)
        self.assertEqual(set(default_products), {master_file.LIVE_PRODUCT_TYPE})

        worker, store = self._make_worker()
        worker.order_product_type = "NORMAL"
        override_products = run_live_entry(worker, store)
        self.assertTrue(override_products)
        self.assertEqual(set(override_products), {"NORMAL"})

    def test_stopping_ce_leaves_pe_active(self):
        """Independent legs: a CE stop-out must not disturb the PE leg."""
        worker, store = self._make_worker()
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._enter_both_legs()
        # Drop the CE premium below its 5% stop (100 -> 90); PE unchanged.
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 90.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._manage_leg("CE")
        self.assertFalse(worker.ce_pos.active)   # CE stopped out
        self.assertTrue(worker.pe_pos.active)    # PE untouched
        self.assertEqual(worker.exit_count, 1)
        self.assertEqual(worker.completed_trades, 1)

    def test_paper_by_default(self):
        worker, _ = self._make_worker()
        self.assertFalse(worker.live_trading)

    def test_partial_entry_is_force_closed_by_strangle_cutoff_override(self):
        """The custom cutoff path must sweep a live leg with no ce_pos owner."""

        class TerminalPartialThenCloseFake(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if side == "BUY":
                    filled, status, broker_state = 20, OrderStatus.PARTIAL, "CANCELLED"
                else:
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                return OrderResult(
                    order_id=f"STRANGLE-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted strangle cutoff recovery",
                )

        worker, store = self._make_worker()
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
             master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
        })
        worker.live_trading = True
        fake = TerminalPartialThenCloseFake()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertFalse(worker._enter_leg("CE", 22510.0))
            self.assertFalse(worker.ce_pos.active)
            self.assertEqual(len(worker._orphan_live_legs), 1)
            worker.handle_square_off_and_stop()

        self.assertEqual(
            [(side, quantity) for _symbol, side, quantity in fake.calls],
            [("BUY", 75), ("SELL", 20)],
        )
        self.assertEqual(worker._orphan_live_legs, [])

    def test_pnl_sheet_label_present(self):
        self.assertIn("LongStrangle", master_file._PNL_SHEET_ROW_LABELS)

    # ----- Phase 2: momentum re-entry --------------------------------------
    def _enter_and_stop_ce(self, worker, store):
        """Helper: open both legs then stop the CE leg out (100 -> 90)."""
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._enter_both_legs()
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 90.0,   # CE hits its 5% stop
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._manage_leg("CE")

    def test_stop_out_arms_momentum_reentry(self):
        """A per-leg stop-out arms the leg and records the stop-out price."""
        worker, store = self._make_worker()
        self._enter_and_stop_ce(worker, store)
        self.assertFalse(worker.ce_pos.active)
        self.assertTrue(worker.ce_awaiting_reentry)
        self.assertAlmostEqual(worker.ce_stop_out_price, 90.0)
        self.assertEqual(worker.ce_reentry_count, 0)  # armed, not yet re-entered

    def test_momentum_rebound_triggers_reentry(self):
        """Re-entry fires only once the premium rebounds +5% above the stop."""
        worker, store = self._make_worker()
        self._enter_and_stop_ce(worker, store)  # stop_out_price = 90 -> trigger 94.5

        # Still below the +5% trigger: no re-entry.
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 93.0})
        worker._manage_reentry("CE")
        self.assertFalse(worker.ce_pos.active)
        self.assertTrue(worker.ce_awaiting_reentry)

        # Rebounds past +5%: re-enter the SAME strike at the new premium.
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 95.0})
        worker._manage_reentry("CE")
        self.assertTrue(worker.ce_pos.active)
        self.assertFalse(worker.ce_awaiting_reentry)
        self.assertEqual(worker.ce_reentry_count, 1)
        self.assertEqual(worker.reentry_count, 1)
        self.assertEqual(worker.ce_pos.entry_trade_price, 95.0)
        self.assertEqual(worker.ce_high_water_premium, 95.0)  # high-water reset
        self.assertTrue(worker.pe_pos.active)  # PE untouched throughout

    def test_reentry_respects_max_cap(self):
        """At the re-entry cap, a stop-out does not arm again."""
        worker, store = self._make_worker()
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._enter_both_legs()
        worker.ce_reentry_count = master_file.STRANGLE_MAX_REENTRIES  # cap reached
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 90.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._manage_leg("CE")
        self.assertFalse(worker.ce_pos.active)
        self.assertFalse(worker.ce_awaiting_reentry)  # not re-armed

    def test_reentry_disabled_leaves_leg_flat(self):
        """With re-entry disabled, a stopped-out leg is not armed."""
        worker, store = self._make_worker()
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        worker._enter_both_legs()
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 90.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        with patch.object(master_file, "STRANGLE_REENTRY_ENABLED", False):
            worker._manage_leg("CE")
        self.assertFalse(worker.ce_pos.active)
        self.assertFalse(worker.ce_awaiting_reentry)

    def test_partial_initial_entry_does_not_refresh_stopped_leg(self):
        """A pending initial leg must not cause a fresh re-open of the OTHER
        leg after it has been stopped out (re-fills are momentum-only)."""
        worker, store = self._make_worker()
        # CE fills at 100; PE LTP deliberately absent -> PE initial entry defers.
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
        })
        worker._enter_both_legs()
        self.assertTrue(worker.ce_pos.active)
        self.assertTrue(worker.ce_initial_done)
        self.assertFalse(worker.pe_pos.active)
        self.assertFalse(worker.pe_initial_done)
        self.assertFalse(worker.entered_today)

        # CE stops out -> armed, flat.
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 90.0})
        worker._manage_leg("CE")
        self.assertFalse(worker.ce_pos.active)
        self.assertTrue(worker.ce_awaiting_reentry)

        # Re-call the initial-entry path (PE still pending). CE must stay flat -
        # its initial entry is done, so it is never fresh-entered again.
        worker._enter_both_legs()
        self.assertFalse(worker.ce_pos.active)
        self.assertEqual(worker.ce_reentry_count, 0)

    def test_paper_fallback_leg_then_exit_sends_no_real_order_but_flattens(self):
        """P1 (LongStrangle sibling of PR #42 / HEDGE-001 and the single-leg guard):
        a LIVE worker whose leg BUY fell back to paper (rejected order / symbol-master
        miss) opened no real leg at the broker, so closing that leg must NOT send a
        real SELL -- that would be a naked short of an OTM option we never bought.
        The exit still flattens the paper books (nothing real is open to keep for
        retry). Mirrors TestLiveOrderRouting.<same name for the single-leg worker>."""
        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        # Every real order is rejected -> both legs are recorded as paper (no live leg).
        reject_fake = _FakeShoonya(fail_on=lambda symbol, side: True)
        with patch.object(master_file, "execution_client", reject_fake):
            worker._enter_both_legs()
        self.assertTrue(worker.ce_pos.active)               # tracked as paper
        self.assertTrue(worker.pe_pos.active)
        self.assertIsNone(worker.ce_pos.live_leg)           # ...but no real leg opened
        self.assertIsNone(worker.pe_pos.live_leg)

        # A fresh client for the exits must receive ZERO orders...
        exit_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", exit_fake):
            worker._exit_leg("CE", "TEST_EXIT")
            worker._exit_leg("PE", "TEST_EXIT")
        self.assertEqual(exit_fake.calls, [])               # no phantom naked short
        self.assertFalse(worker.ce_pos.active)              # ...yet both legs flattened
        self.assertFalse(worker.pe_pos.active)
        self.assertEqual(worker.completed_trades, 2)

    def test_confirmed_live_leg_marks_legs_open_and_exit_sells(self):
        """The invariant's other side (non-regression): a confirmed live leg BUY marks
        an entry-complete live-leg snapshot, and closing it sends one real SELL.
        Also covers the shared `_buy_leg` path used by momentum re-entries."""
        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        entry_fake = _FakeShoonya()                          # every order fills
        with patch.object(master_file, "execution_client", entry_fake):
            worker._enter_both_legs()
        self.assertTrue(worker.ce_pos.live_leg.entry_complete)  # both legs really open
        self.assertTrue(worker.pe_pos.live_leg.entry_complete)

        # Closing the CE leg sends exactly one real SELL for that leg; PE untouched.
        exit_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", exit_fake):
            worker._exit_leg("CE", "TEST_EXIT")
        self.assertEqual([s for (_sym, s, _q) in exit_fake.calls], ["SELL"])
        self.assertFalse(worker.ce_pos.active)
        self.assertTrue(worker.pe_pos.active)

    def test_initial_live_legs_share_correlation_but_have_distinct_roles(self):
        """The CE/PE basket is traceable as one correlation without conflating legs."""
        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })

        with patch.object(master_file, "execution_client", _FakeShoonya()):
            worker._enter_both_legs()

        self.assertIsNotNone(worker.ce_pos.live_leg)
        self.assertIsNotNone(worker.pe_pos.live_leg)
        self.assertEqual(worker.ce_pos.live_leg.spec.role, "C")
        self.assertEqual(worker.pe_pos.live_leg.spec.role, "P")
        self.assertEqual(
            worker.ce_pos.live_leg.spec.correlation_id,
            worker.pe_pos.live_leg.spec.correlation_id,
        )

    def test_reentry_gets_new_correlation_after_prior_leg_is_confirmed_flat(self):
        """A stopped leg's new life never reuses its broker-audit identity."""
        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        client = _FakeShoonya()
        with patch.object(master_file, "execution_client", client):
            worker._enter_both_legs()
            old_live_leg = worker.ce_pos.live_leg

            store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 90.0})
            worker._manage_leg("CE")
            self.assertTrue(store.execution_ledger.get(old_live_leg.exposure_id).broker_confirmed_flat)

            store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 95.0})
            worker._manage_reentry("CE")

        self.assertTrue(worker.ce_pos.live_leg.entry_complete)
        self.assertNotEqual(
            worker.ce_pos.live_leg.spec.correlation_id,
            old_live_leg.spec.correlation_id,
        )

    def test_partial_close_keeps_leg_active_then_retries_only_remaining_quantity(self):
        """A terminal partial SELL preserves 50 open units and retries exactly 50."""

        class PartialCloseClient(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.sell_count = 0

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if side == "SELL":
                    self.sell_count += 1
                    if self.sell_count == 1:
                        return OrderResult(
                            order_id="SELL-PARTIAL",
                            requested_quantity=int(quantity),
                            filled_quantity=25,
                            remaining_quantity=int(quantity) - 25,
                            status=OrderStatus.PARTIAL,
                            broker_state="CANCELLED",
                            reason="terminal partial close",
                        )
                return OrderResult(
                    order_id=f"ORD-{len(self.calls)}",
                    requested_quantity=int(quantity),
                    filled_quantity=int(quantity),
                    remaining_quantity=0,
                    status=OrderStatus.FILLED,
                    broker_state="FILLED",
                    reason="simulated fill",
                )

        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        client = PartialCloseClient()
        with patch.object(master_file, "execution_client", client):
            worker._enter_both_legs()
            worker._exit_leg("CE", "TEST_PARTIAL")

            self.assertTrue(worker.ce_pos.active)
            self.assertIsNotNone(worker.ce_pos.live_leg)
            self.assertEqual(worker.ce_pos.live_leg.confirmed_live_quantity, 50)

            worker._exit_leg("CE", "TEST_RETRY")

        sell_quantities = [qty for (_symbol, side, qty) in client.calls if side == "SELL"]
        self.assertEqual(sell_quantities, [75, 50])
        self.assertFalse(worker.ce_pos.active)
        self.assertTrue(worker.pe_pos.active)

    def test_partial_initial_leg_stays_tracked_and_retries_only_remaining_quantity(self):
        """A partial CE retries 50, then its planned PE companion may open."""

        class PartialEntryClient(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.buy_count = 0

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                self.buy_count += 1
                if self.buy_count > 1:
                    return OrderResult(
                        order_id="BUY-REMAINDER",
                        requested_quantity=int(quantity),
                        filled_quantity=int(quantity),
                        remaining_quantity=0,
                        status=OrderStatus.FILLED,
                        broker_state="FILLED",
                        reason="remaining entry filled",
                    )
                return OrderResult(
                    order_id="BUY-PARTIAL",
                    requested_quantity=int(quantity),
                    filled_quantity=25,
                    remaining_quantity=int(quantity) - 25,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial entry",
                )

        worker, store = self._make_worker()
        worker.live_trading = True
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        client = PartialEntryClient()
        with patch.object(master_file, "execution_client", client):
            worker._enter_both_legs()

            active = store.execution_ledger.active_states()
            self.assertFalse(worker.ce_pos.active)
            self.assertFalse(worker.ce_initial_done)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].spec.role, "C")
            self.assertEqual(active[0].confirmed_live_quantity, 25)
            self.assertEqual(active[0].remaining_quantity, 50)

            worker._enter_both_legs()

        buy_quantities = [qty for (_symbol, side, qty) in client.calls if side == "BUY"]
        self.assertEqual(buy_quantities, [75, 50, 75])
        self.assertTrue(worker.ce_pos.active)
        self.assertTrue(worker.ce_pos.live_leg.entry_complete)
        self.assertTrue(worker.pe_pos.active)
        self.assertTrue(worker.pe_pos.live_leg.entry_complete)
        self.assertEqual(
            worker.ce_pos.live_leg.spec.correlation_id,
            worker.pe_pos.live_leg.spec.correlation_id,
        )

    def test_paper_fallback_leg_exit_is_tagged_paper_fallback(self):
        """Codex on PR #47 (propagated to this stacked PR): a paper-fallback
        LongStrangle leg exit sends no broker order, so its EXIT event must read
        PAPER_FALLBACK, not LIVE."""
        worker, store = self._make_worker()
        worker.live_trading = True
        events = MagicMock()
        worker.trade_event_queue = events
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22510.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 2002): 90.0,
        })
        with patch.object(master_file, "execution_client", _FakeShoonya(fail_on=lambda s, side: True)):
            worker._enter_both_legs()
        self.assertIsNone(worker.ce_pos.live_leg)
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            worker._exit_leg("CE", "TEST_EXIT")
        exit_modes = [c.args[0].get("mode") for c in events.put_nowait.call_args_list
                      if c.args[0].get("action") == "EXIT"]
        self.assertEqual(exit_modes, ["PAPER_FALLBACK"])


class TestSuiteImportsLeaveTheEnvironmentAlone(unittest.TestCase):
    """The suite must run the same with or without a Dependencies/.env.

    See _isolated_from_dotenv for what went wrong without this. Failures here name
    environment variables ONLY, never their values: on the trading machine a value
    can be a live broker credential.
    """

    def test_the_suites_imports_changed_no_environment_variable(self):
        """Behavioural: catches ANY repository import that alters the environment,
        wherever a .env exists. (Blind in CI, which has none -- hence the two below.)"""
        before, after = _ENV_BEFORE_REPO_IMPORTS, _ENV_AFTER_REPO_IMPORTS
        added = sorted(after.keys() - before.keys())
        removed = sorted(before.keys() - after.keys())
        changed = sorted(key for key in before.keys() & after.keys() if before[key] != after[key])
        self.assertEqual(
            (added, removed, changed),
            ([], [], []),
            "this module's imports altered os.environ (variable names only): "
            f"added={added} removed={removed} changed={changed}",
        )

    def test_an_isolated_load_reads_nothing_from_a_real_dotenv(self):
        """Provable anywhere, with no real .env: a throwaway module and .env in a temp
        dir, loaded with the REAL load_dotenv. The bare load is the control -- it must
        pick the value up, or this test would prove nothing."""
        canary = "MAT_HERMETIC_IMPORT_CANARY"
        self.assertNotIn(canary, os.environ)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(f"{canary}=leaked\n", encoding="utf-8")
            (root / "dotenv_probe.py").write_text(
                "import os\n"
                "from pathlib import Path\n"
                "from dotenv import load_dotenv\n"
                "load_dotenv(dotenv_path=Path(__file__).with_name('.env'), override=False)\n"
                f"CAPTURED = os.environ.get({canary!r})\n",
                encoding="utf-8",
            )

            def load(isolated: bool):
                spec = importlib.util.spec_from_file_location("dotenv_probe", root / "dotenv_probe.py")
                module = importlib.util.module_from_spec(spec)
                if isolated:
                    with _isolated_from_dotenv("dotenv_probe"):
                        spec.loader.exec_module(module)
                else:
                    spec.loader.exec_module(module)
                return module

            try:
                bare = load(isolated=False)
                bare_leaked = canary in os.environ
                os.environ.pop(canary, None)
                isolated = load(isolated=True)
                isolated_leaked = canary in os.environ
            finally:
                os.environ.pop(canary, None)

        self.assertEqual(bare.CAPTURED, "leaked", "control failed: the probe never read its .env")
        self.assertTrue(bare_leaked, "control failed: the bare load left nothing behind")
        self.assertIsNone(isolated.CAPTURED, "an isolated load baked a .env value into a constant")
        self.assertFalse(isolated_leaked, "an isolated load left a .env value in os.environ")

    def test_every_dotenv_loading_import_goes_through_the_isolation(self):
        """Structural, and the one that holds in CI: a bare exec_module for any of
        these would pass there and misbehave only on the trading machine -- exactly
        the green-in-CI, red-on-the-box failure this class exists for."""
        for name in ("master_file", "flattrade_execution_under_test", "diagnose_flattrade_symbol_under_test"):
            self.assertIn(name, _DOTENV_ISOLATED_LOADS)


class TestSlHuntingWorkerActuallyLoads(unittest.TestCase):
    """The SL Hunting worker tests must RUN wherever they can, not skip quietly.

    Around sixty of this suite's tests exercise the SL Hunting worker -- the
    BankNIFTY mirror, basket P&L, one-leg exits, the post-exit cooldown, the
    executor's exit routing. For months CI skipped every one of them and still
    reported OK, because the master imports those modules only behind a flag CI
    never set. This test turns that silent skip into a failure: if pydantic (the
    one thing the import needs) is installed, the worker MUST have loaded.
    """

    def test_the_worker_loads_whenever_its_one_dependency_is_installed(self):
        try:
            import pydantic  # noqa: F401  -- probing availability only
        except ImportError:
            self.skipTest("pydantic is not installed, so the SL Hunting worker cannot load here")
        self.assertIsNotNone(getattr(master_file, "SLHuntingAIWorker", None), SL_HUNTING_SKIP_REASON)
        self.assertIsNotNone(getattr(master_file, "SL_HUNTING_EXECUTOR_MODULE", None), SL_HUNTING_SKIP_REASON)

    def test_the_loader_puts_back_the_flag_it_set(self):
        """The flag is set for the master's load only, and is gone when the load ends.

        Compared at that moment rather than now. Checking the live environment
        here failed on the operator's machine: a later import (flattrade_execution)
        runs load_dotenv() itself and re-reads Dependencies/.env, which has nothing
        to do with this loader -- and passed in CI and in worktrees only because
        neither has a .env.
        """
        self.assertEqual(_SL_HUNTING_ENV_AFTER_LOAD, _SL_HUNTING_ENV_BEFORE_LOAD)

    def test_the_skip_reason_names_the_real_cause(self):
        """A switched-off flag and a failed import need different fixes, so the
        message must say which -- the old one blamed packages that were installed."""
        with patch.object(master_file, "SL_HUNTING_ENABLED", False):
            flag_off = _sl_hunting_skip_reason()
        with patch.object(master_file, "SL_HUNTING_ENABLED", True):
            import_failed = _sl_hunting_skip_reason()
        self.assertIn("SL_HUNTING_ENABLED is off", flag_off)
        self.assertIn("failed to import", import_failed)
        self.assertNotIn("failed to import", flag_off)
        self.assertNotIn("is off", import_failed)

    def test_production_default_stays_off(self):
        """The fix is in the TEST loader. Flipping the runtime default instead would
        make an opt-in, LLM-driven, live-capable strategy opt-OUT on every box."""
        source = (RUNTIME_DIR / "config.py").read_text(encoding="utf-8")
        self.assertIn('SL_HUNTING_ENABLED = _env_bool("SL_HUNTING_ENABLED", False)', source)


@unittest.skipIf(getattr(master_file, "SLHuntingAIWorker", None) is None, SL_HUNTING_SKIP_REASON)
class TestSLHuntingBnfMirror(unittest.TestCase):
    """
    The Intraday-Hunter-style BankNIFTY mirror: every NIFTY entry opens an
    equal-LOT-count BankNIFTY ATM leg, and every NIFTY exit closes it (one
    basket). The mirror is fail-soft and must never disturb the NIFTY leg.
    """

    NIFTY_CONTRACT = {
        "security_id": 1001, "exchange_segment": None,  # segment filled in setUp
        "trading_symbol": "NIFTY-24300-CE", "custom_symbol": "NIFTY CE",
        "strike": 24300.0, "option_type": "CE", "expiry_date": None,
        "days_to_expiry": 2, "lot_size": 75, "spot_reference": 24300.0,
        "atm_strike_rounded": 24300.0,
    }
    BNF_CONTRACT = {
        "security_id": 3003, "exchange_segment": None,
        "trading_symbol": "BANKNIFTY-57900-CE", "custom_symbol": "BANKNIFTY CE",
        "strike": 57900.0, "option_type": "CE", "expiry_date": None,
        "days_to_expiry": 20, "lot_size": 35, "spot_reference": 57900.0,
        "atm_strike_rounded": 57900.0,
    }

    def _make_worker(self):
        store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        worker = master_file.SLHuntingAIWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker._mirror_enabled = True
        nifty_c = dict(self.NIFTY_CONTRACT,
                       exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
                       expiry_date=date.today())
        bnf_c = dict(self.BNF_CONTRACT,
                     exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
                     expiry_date=date.today() + timedelta(days=20))
        worker.contract_resolver = MagicMock()
        worker.contract_resolver.get_atm_option.return_value = nifty_c
        worker._bnf_resolver = MagicMock()
        worker._bnf_resolver.get_atm_option.return_value = bnf_c
        worker._bnf_resolver.get_itm_option.return_value = bnf_c
        # A REAL date (not a MagicMock): the mirror subtracts today's date from
        # it to decide ATM-vs-ITM, and a mock would make that comparison truthy
        # and silently take the expiry-week branch in every test.
        worker._bnf_resolver.get_nearest_monthly_expiry.return_value = (
            date.today() + timedelta(days=20)
        )
        worker._last_bnf_close = 57910.0
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 24300.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 500.0,
        })
        return worker, store

    def test_subscribe_then_price_joins_the_feed_first(self):
        """MAT-113 generalised: the shared helper every worker now uses.

        The leg must be in the subscription pool at the moment it is priced, and
        the caller must learn whether IT added the leg so a fallen-through entry
        withdraws only what it opened.
        """
        worker, store = self._make_worker()
        contract = dict(
            self.BNF_CONTRACT,
            exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
            expiry_date=date.today() + timedelta(days=20),
        )
        subscribed_at_pricing = {}
        real_getter = worker._get_dealable_option_ltp

        def _spy(segment, security_id, **kwargs):
            subscribed_at_pricing["seen"] = any(
                sub.security_id == int(security_id)
                for sub in store.snapshot_option_subscriptions()
            )
            return real_getter(segment, security_id, **kwargs)

        worker._get_dealable_option_ltp = _spy
        price, _fresh, owned = worker._subscribe_then_price(contract)
        self.assertTrue(subscribed_at_pricing["seen"], "must subscribe before pricing")
        self.assertEqual(price, 500.0)
        self.assertEqual(owned, (master_file.OPTION_EXCHANGE_SEGMENT, 3003))

        # A second call by the SAME owner is not a new acquisition, so an abort
        # there must not tear down the leg the first call is still using.
        _p2, _f2, owned_again = worker._subscribe_then_price(contract)
        self.assertIsNone(owned_again)
        worker._release_feed_legs(owned_again)
        self.assertTrue(
            any(s.security_id == 3003 for s in store.snapshot_option_subscriptions())
        )
        # Releasing the key this worker really owns does remove it.
        worker._release_feed_legs(owned)
        self.assertFalse(
            any(s.security_id == 3003 for s in store.snapshot_option_subscriptions())
        )

    def test_mirror_subscribes_before_it_prices_the_leg(self):
        """MAT-113: the mirror used to ask for a price before joining the feed.

        A tick feed cannot quote an instrument it does not carry, so a strike the
        feed had never seen -- or one whose snapshot was evicted when a previous
        mirror closed -- had no price and no way to obtain one. On 2026-07-31 that
        skipped three mirrors, one on a strike traded ten minutes earlier.
        """
        worker, store = self._make_worker()
        subscribed_when_priced = {}
        real_getter = worker._get_dealable_option_ltp

        def _spy(segment, security_id, **kwargs):
            subscribed_when_priced[int(security_id)] = any(
                sub.security_id == int(security_id)
                for sub in store.snapshot_option_subscriptions()
            )
            return real_getter(segment, security_id, **kwargs)

        worker._get_dealable_option_ltp = _spy
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24330.0))
        # 3003 is the canned BankNIFTY mirror contract from _make_worker.
        self.assertTrue(
            subscribed_when_priced.get(3003),
            "the mirror leg must be in the feed before it is priced",
        )

    def test_mirror_waits_for_a_late_first_tick(self):
        """A leg priced moments after subscribing gets a second chance."""
        worker, store = self._make_worker()
        segment = master_file.OPTION_EXCHANGE_SEGMENT
        # The fixture pre-seeds a price for this leg; drop it so the first read
        # misses exactly as it would for a strike the feed has never carried.
        store._ltp_snapshots.pop((segment, 3003), None)
        calls = {"n": 0}

        def _late(_request):
            calls["n"] += 1
            if calls["n"] == 1:
                return {}          # first ask: the feed has not delivered a tick yet
            return {(segment, 3003): 512.0}

        worker.broker.fetch_ltp_map.side_effect = _late
        with patch.object(master_file, "MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS", 0.01):
            price, fresh = worker._get_dealable_option_ltp(
                segment, 3003, wait_seconds=1.0
            )
        self.assertEqual((price, fresh), (512.0, True))
        self.assertGreaterEqual(calls["n"], 2)

    def test_mirror_releases_its_feed_leg_when_no_price_ever_arrives(self):
        """Giving up must not leave a subscription behind for a trade never opened."""
        worker, store = self._make_worker()
        worker.broker.fetch_ltp_map.return_value = {}
        # No cached price for the mirror leg, and the broker never supplies one.
        store._ltp_snapshots.pop((master_file.OPTION_EXCHANGE_SEGMENT, 3003), None)
        with patch.object(master_file, "MARKET_DATA_LTP_WAIT_SECONDS", 0.02), \
             patch.object(master_file, "MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS", 0.01):
            worker._open_bnf_mirror("LONG")
        self.assertFalse(worker._mirror_pos.active)
        self.assertFalse(
            any(
                sub.security_id == 3003
                for sub in store.snapshot_option_subscriptions()
            ),
            "an unused mirror subscription must be withdrawn",
        )

    def test_sl_hunting_worker_construction_cannot_kill_the_runner(self):
        """The OPTIONAL agent must never take the other 26 strategies down with it.

        Constructing SLHuntingAIWorker builds the agent, which validates its own
        system-prompt size and reads the optional lessons / pre-open note. Any of
        those can raise. Unguarded, that propagates out of main() and the whole
        runner fails to start -- so a knowledge-only edit that pushed the prompt
        past its cap would stop every strategy, not just this one.

        Structural check because main() needs a full live environment to run.
        """
        source = (RUNTIME_DIR / "runner" / "main.py").read_text(encoding="utf-8")
        marker = "workers.append(SLHuntingAIWorker(store, stop_event, broker))"
        self.assertIn(marker, source)
        window = "\n".join(source[: source.index(marker)].split("\n")[-6:])
        self.assertIn("try:", window, "the optional agent's construction must be guarded")
        following = source[source.index(marker):].split("\n")[:12]
        self.assertTrue(
            any("except" in line for line in following),
            "a failed agent build must be caught and logged, not raised into main()",
        )
        self.assertTrue(
            any("continuing WITHOUT it" in line for line in following),
            "the operator must be told the agent was dropped",
        )

    def test_stale_cached_ltp_is_not_dealable(self):
        """MAT-112: a mark older than the bound must not be usable to book a trade.

        The 2026-07-30 case exactly: a snapshot left behind by an earlier trade on
        the SAME strike was handed out ~24 minutes later.
        """
        worker, store = self._make_worker()
        key_segment, key_secid = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        store.update_ltp_map({(key_segment, key_secid): 112.55})
        # Age the snapshot past the bound, exactly as an unsubscribed leg would.
        snapshot = store._ltp_snapshots[(key_segment, key_secid)]
        snapshot.fetched_at = snapshot.fetched_at - timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        # Unbounded read still sees it; a bounded read must not.
        self.assertEqual(store.get_ltp_by_secid(key_segment, key_secid, 0.0), 112.55)
        self.assertEqual(
            store.get_ltp_by_secid(
                key_segment,
                key_secid,
                0.0,
                max_age_seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS,
            ),
            0.0,
        )
        # With the direct quote answering, the FRESH broker price wins.
        worker.broker.fetch_ltp_map.return_value = {(key_segment, key_secid): 125.0}
        price, fresh = worker._get_dealable_option_ltp(key_segment, key_secid)
        self.assertEqual((price, fresh), (125.0, True))

    def test_dealable_ltp_reports_stale_when_direct_quote_also_fails(self):
        """Both sources failing surfaces the old price AND says it is not fresh."""
        worker, store = self._make_worker()
        key_segment, key_secid = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        store.update_ltp_map({(key_segment, key_secid): 112.55})
        snapshot = store._ltp_snapshots[(key_segment, key_secid)]
        snapshot.fetched_at = snapshot.fetched_at - timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        worker.broker.fetch_ltp_map.side_effect = RuntimeError("feed down")
        price, fresh = worker._get_dealable_option_ltp(key_segment, key_secid)
        self.assertEqual(price, 112.55)
        self.assertFalse(fresh)

    def test_live_mirror_entry_refuses_a_stale_mark(self):
        worker, store = self._make_worker()
        worker.live_trading = True
        worker._mirror_enabled = False
        client = _FakeShoonya(fill_prices=[100.0])
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(
                worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
            )
        worker._mirror_enabled = True
        snapshot = store._ltp_snapshots[
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003)
        ]
        snapshot.fetched_at -= timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        worker.broker.fetch_ltp_map.return_value = {}

        with patch.object(master_file, "execution_client", client):
            worker._open_bnf_mirror("LONG")

        self.assertFalse(worker._mirror_pos.active)
        self.assertEqual(len(client.calls), 1)

    def test_last_subscription_owner_drops_the_cached_price(self):
        """The physical feed leg and its cached price leave with the final owner."""
        _worker, store = self._make_worker()
        key_segment, key_secid = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        sub = master_file.OptionSubscription(
            security_id=key_secid,
            exchange_segment=key_segment,
            trading_symbol="NIFTY-24300-CE",
            right="CE",
            strike=24300.0,
            expiry=date.today(),
        )
        store.register_option_subscription(sub, owner_id="WORKER-A")
        store.update_ltp_map({(key_segment, key_secid): 112.55})
        self.assertEqual(store.get_ltp_by_secid(key_segment, key_secid, 0.0), 112.55)
        store.unregister_option_subscription(
            key_segment,
            key_secid,
            owner_id="WORKER-A",
        )
        self.assertEqual(store.get_ltp_by_secid(key_segment, key_secid, 0.0), 0.0)

    def test_shared_subscription_survives_until_every_owner_releases_it(self):
        """One worker's exit cannot cut market data for another open position."""
        _worker, store = self._make_worker()
        sub = master_file.OptionSubscription(
            security_id=1001,
            exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
            trading_symbol="NIFTY-24300-CE",
            right="CE",
            strike=24300.0,
            expiry=date.today(),
        )
        self.assertTrue(store.register_option_subscription(sub, owner_id="WORKER-A"))
        self.assertTrue(store.register_option_subscription(sub, owner_id="WORKER-B"))
        self.assertFalse(store.register_option_subscription(sub, owner_id="WORKER-A"))
        store.update_ltp_map(
            {(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 112.55}
        )

        store.unregister_option_subscription(
            master_file.OPTION_EXCHANGE_SEGMENT,
            1001,
            owner_id="WORKER-A",
        )

        self.assertEqual(len(store.snapshot_option_subscriptions()), 1)
        self.assertEqual(
            store.get_ltp_by_secid(
                master_file.OPTION_EXCHANGE_SEGMENT,
                1001,
                0.0,
            ),
            112.55,
        )

    def test_invalid_or_future_freshness_evidence_fails_closed(self):
        """A corrupt bound or timestamp must never make an old mark dealable."""
        _worker, store = self._make_worker()
        segment, security_id = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        store.update_ltp_map({(segment, security_id): 112.55})

        for invalid_bound in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(bound=invalid_bound):
                self.assertEqual(
                    store.get_ltp_by_secid(
                        segment,
                        security_id,
                        0.0,
                        max_age_seconds=invalid_bound,
                    ),
                    0.0,
                )

        store._ltp_snapshots[(segment, security_id)].fetched_at += timedelta(
            seconds=30
        )
        self.assertEqual(
            store.get_ltp_by_secid(
                segment,
                security_id,
                0.0,
                max_age_seconds=60.0,
            ),
            0.0,
        )

    def test_confirmed_flat_orphan_releases_its_subscription(self):
        """Recovery owns the early subscription when no PaperPosition was created."""
        worker, store = self._make_worker()
        sub = master_file.OptionSubscription(
            security_id=1001,
            exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
            trading_symbol="NIFTY-24300-CE",
            right="CE",
            strike=24300.0,
            expiry=date.today(),
        )
        store.register_option_subscription(
            sub,
            owner_id=worker._execution_owner_id,
        )
        store.update_ltp_map(
            {(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 112.55}
        )
        spec = master_file.LegSpec(
            strategy=worker.strategy_name,
            correlation_id="ABC12345",
            role="N",
            underlying="NIFTY",
            symbol=sub.trading_symbol,
            option_type="CE",
            strike=sub.strike,
            expiry=sub.expiry,
            opening_side="BUY",
            target_quantity=75,
            owner_id=worker._execution_owner_id,
        )
        state = store.execution_ledger.register(spec)
        open_handle = store.execution_ledger.start_attempt(
            state.exposure_id,
            master_file.OrderIntent.OPEN,
            75,
        )
        state = store.execution_ledger.apply_result(
            open_handle,
            master_file.OrderResult(
                order_id="OPEN-1",
                requested_quantity=75,
                filled_quantity=75,
                remaining_quantity=0,
                status=master_file.OrderStatus.FILLED,
                broker_state="COMPLETE",
                reason="filled",
            ),
        )
        close_handle = store.execution_ledger.start_attempt(
            state.exposure_id,
            master_file.OrderIntent.CLOSE,
            75,
        )
        state = store.execution_ledger.apply_result(
            close_handle,
            master_file.OrderResult(
                order_id="CLOSE-1",
                requested_quantity=75,
                filled_quantity=75,
                remaining_quantity=0,
                status=master_file.OrderStatus.FILLED,
                broker_state="COMPLETE",
                reason="filled",
            ),
        )
        worker._orphan_live_legs = [
            {
                "live_leg": state,
                "option_type": "CE",
                "strike": sub.strike,
                "option_subscription": sub,
            }
        ]

        worker._sweep_orphan_live_legs(force=True)

        self.assertEqual(store.snapshot_option_subscriptions(), [])
        self.assertEqual(
            store.get_ltp_by_secid(
                master_file.OPTION_EXCHANGE_SEGMENT,
                1001,
                0.0,
            ),
            0.0,
        )

    def test_live_fill_price_beats_a_stale_ltp(self):
        """MAT-112: a LIVE entry is recorded at the BROKER's price, not the LTP.

        On 2026-07-30 a cached LTP recorded a NIFTY entry at 112.55 against a real
        fill of 125.00, turning a Rs.760.50 loss into a Rs.4,095 "profit" in the
        journal, the Sheet and the coach's training data.
        """
        worker, _store = self._make_worker()
        filled = SimpleNamespace(average_fill_price=125.0)
        self.assertEqual(worker._entry_fill_price(filled, 112.55), 125.0)

    def test_paper_and_priceless_fills_keep_the_ltp(self):
        """Fail-soft: no broker price (paper, or a broker that reports none) keeps
        today's behaviour exactly, so this can never block or distort a trade."""
        worker, _store = self._make_worker()
        for result in (
            SimpleNamespace(average_fill_price=0.0),      # broker reported none
            SimpleNamespace(average_fill_price=float("nan")),
            SimpleNamespace(),                            # paper: no attribute at all
            None,
        ):
            self.assertEqual(worker._entry_fill_price(result, 112.55), 112.55)

    def test_slh008_nifty_leg_uses_current_week_expiry(self):
        """SLH-008: the NIFTY leg must resolve the CURRENT-WEEK contract.

        Two failures on 2026-07-29 traced to the next-next default: Kotak's RMS
        refuses MIS orders on it ("MIS ORDERS ALLOWED ONLY IN CURRENT WEEKY AND
        MONTHLY EXPIRY CONTRACT"), so every live entry was rejected and fell back
        to paper; and a 7-13 day contract is the wrong instrument for a strategy
        that holds for minutes and whose knowledge is distilled from a trader
        always in the near series.
        """
        worker, _store = self._make_worker()
        current_week = date.today() + timedelta(days=3)
        worker.contract_resolver.get_current_week_expiry.return_value = current_week
        worker.contract_resolver.get_target_expiry.return_value = (
            date.today() + timedelta(days=10)
        )

        self.assertEqual(worker._entry_expiry(), current_week)

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24330.0))
        # The resolver was asked for that expiry EXPLICITLY -- not left to default.
        _args, kwargs = worker.contract_resolver.get_atm_option.call_args
        passed = kwargs.get("expiry_date", _args[2] if len(_args) > 2 else None)
        self.assertEqual(passed, current_week)
        worker.contract_resolver.get_target_expiry.assert_not_called()

    def test_slh008_other_atm_workers_keep_the_next_next_default(self):
        """The hook must not change the seven ATM workers it does not belong to."""
        store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        renko = master_file.RenkoStrategyWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        # None means "resolver default", i.e. get_target_expiry / next-next.
        self.assertIsNone(renko._entry_expiry())

    def _expected_nifty_lots(self):
        """Expected lots for this class's canonical 10-pt-stop entry.

        Derived from the master's EFFECTIVE constants (already scaled by
        SL_HUNTING_SIZE_MULTIPLIER at import), so these tests hold under
        whatever multiplier the operator's .env sets, not just the default.
        At defaults: min(floor(2500 / (10*75)), 5) = 3 NIFTY lots.
        The sizing formula itself is covered by risk_sizing's own tests;
        this class only checks the mirror's bookkeeping around it.
        """
        return min(
            int(master_file.SL_HUNTING_RISK_BUDGET // (10 * 75)),
            master_file.SL_HUNTING_MAX_LOTS,
        )

    def test_mirror_opens_with_same_lot_count(self):
        worker, _ = self._make_worker()
        # 10-pt stop -> floor(budget / (10*75)) lots (3 at the default 2500).
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        nifty_lots = worker.pos.quantity // 75
        self.assertEqual(nifty_lots, self._expected_nifty_lots())
        self.assertTrue(worker._mirror_pos.active)
        self.assertEqual(worker._mirror_pos.quantity, nifty_lots * 35)
        self.assertEqual(worker._mirror_pos.option_right, "CE")
        # The mirror asked BankNIFTY's resolver with the BNF spot + direction,
        # pinning the expiry to the nearest monthly (BNF-001/BNF-002).
        worker._bnf_resolver.get_atm_option.assert_called_once_with(
            57910.0, "LONG",
            expiry_date=worker._bnf_resolver.get_nearest_monthly_expiry.return_value,
        )
        # Far from expiry -> ATM, never the expiry-week ITM branch.
        worker._bnf_resolver.get_itm_option.assert_not_called()

    def test_slh024_a_sizing_refusal_records_its_reason(self):
        """SLH-024. The SL Hunting order tool relays `last_entry_refusal` to the
        model; on 2026-10-14 it had only a generic message to give."""
        worker, _ = self._make_worker()
        budget = master_file.SL_HUNTING_RISK_BUDGET
        wide = budget / 75.0 + 5.0  # one lot at this stop breaks the budget

        self.assertFalse(worker.enter_position("LONG", 24300.0, 24300.0 - wide, 24400.0))

        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        refusal = worker.last_entry_refusal
        self.assertIsInstance(refusal, str)
        self.assertTrue(refusal.startswith("sizing:"), refusal)
        self.assertIn(f"{budget:.2f}", refusal)
        self.assertIn("nothing was placed", refusal)

    def test_slh024_a_successful_entry_clears_the_last_refusal(self):
        worker, _ = self._make_worker()
        worker.last_entry_refusal = "stale reason from an earlier call"

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertIsNone(worker.last_entry_refusal)

    # -- SLH-031: entry-drift sizing guard ---------------------------------
    # On 3 and 7 Dec 2026 the agent's decision priced the entry 32-35 points
    # below the live spot the 09:15 order filled at, so lots sized on a 9- and
    # 16-point stop carried a 44- and 48-point real distance, and the daily
    # max-loss fired within minutes. The guard re-sizes off the live spot when
    # it is at least SL_HUNTING_MAX_ENTRY_DRIFT_POINTS worse than the agent's
    # entry. The tests below pin the threshold at 20 so they hold whatever the
    # operator's .env sets.

    @staticmethod
    def _set_nifty_spot(store, price):
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): price,
        })

    @staticmethod
    def _lots_for(points):
        return min(
            int(master_file.SL_HUNTING_RISK_BUDGET // (points * 75)),
            master_file.SL_HUNTING_MAX_LOTS,
        )

    def test_slh031_adverse_drift_resizes_a_long_off_the_live_spot(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24325.0)  # 25 points above the agent's 24300
        self.assertGreaterEqual(self._lots_for(30), 1, "precondition: 30 points fits the budget")

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24295.0, 24400.0))

        # Sized on 24325 -> 24295 (30 points), not on the agent's 5 points.
        self.assertEqual(worker.pos.quantity // 75, self._lots_for(30))
        self.assertLess(self._lots_for(30), self._lots_for(5))
        self.assertEqual(worker._mirror_pos.quantity, (worker.pos.quantity // 75) * 35)
        # The trade's geometry still uses the agent's levels; only the size moved.
        self.assertEqual(worker.pos.stop_underlying, 24295.0)
        self.assertEqual(worker.pos.target_underlying, 24400.0)

    def test_slh031_drift_that_breaks_the_budget_refuses_and_says_why(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24330.0)  # 30 points worse; 40 from the stop
        self.assertEqual(self._lots_for(40), 0, "precondition: 40 points breaks the budget")

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertFalse(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        refusal = worker.last_entry_refusal
        self.assertTrue(refusal.startswith("sizing:"), refusal)
        self.assertIn("live spot 24330.00", refusal)
        self.assertIn("30.00 points", refusal)
        self.assertIn("nothing was placed", refusal)

    def test_slh031_adverse_drift_on_a_short_is_below_the_entry(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24270.0)  # a SHORT filled 30 points lower

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertFalse(worker.enter_position("SHORT", 24300.0, 24310.0, 24200.0))

        self.assertFalse(worker.pos.active)
        self.assertIn("live spot 24270.00", worker.last_entry_refusal)

    def test_slh031_drift_under_the_threshold_keeps_the_agents_sizing(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24310.0)  # 10 points worse: ordinary slippage

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24295.0, 24400.0))

        self.assertEqual(worker.pos.quantity // 75, self._lots_for(5))

    def test_slh031_favourable_drift_never_adds_lots(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24280.0)  # a LONG filled 20 points BETTER
        self.assertGreater(self._lots_for(10), self._lots_for(30), "precondition")

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24270.0, 24400.0))

        # Still sized on the agent's 30 points, never on the spot's smaller 10.
        self.assertEqual(worker.pos.quantity // 75, self._lots_for(30))

    def test_slh031_zero_threshold_disables_the_guard(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24330.0)

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 0.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24295.0, 24400.0))

        self.assertEqual(worker.pos.quantity // 75, self._lots_for(5))

    def test_slh031_default_threshold_is_twenty_points(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", None)
            self.assertEqual(
                master_file._env_float("SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0), 20.0
            )
        self.assertGreaterEqual(master_file.SL_HUNTING_MAX_ENTRY_DRIFT_POINTS, 0.0)

    # --- SLH-032: stop-room guard (operator 2026-12-13, OFF by default) ---------
    # On 11 Dec a short sized off 25,619.65 filled with the spot at 25,641.00, four
    # points under its 25,645 stop, and was stopped the next minute. When
    # SL_HUNTING_MIN_STOP_ROOM_POINTS is above 0, an entry whose LIVE spot leaves
    # less room than that to the stop is refused. Default 0: across 40 logged
    # entries a 5-point guard would have refused two winners and one loser.

    def test_slh032_is_off_by_default_so_a_tight_fill_still_enters(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24321.0)  # 4 points under the SHORT's stop
        self.assertEqual(master_file._env_float("SL_HUNTING_MIN_STOP_ROOM_POINTS", 0.0), 0.0)

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 0.0):
            self.assertTrue(worker.enter_position("SHORT", 24300.0, 24325.0, 24200.0))

    def test_slh032_refuses_a_short_whose_live_spot_sits_too_close_to_the_stop(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24321.0)

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 5.0):
            self.assertFalse(worker.enter_position("SHORT", 24300.0, 24325.0, 24200.0))

        self.assertFalse(worker.pos.active)
        refusal = worker.last_entry_refusal or ""
        self.assertTrue(refusal.startswith("sizing:"), refusal)
        self.assertIn("live spot 24321.00", refusal)
        self.assertIn("4.00 points", refusal)
        self.assertIn("nothing was placed", refusal)

    def test_slh032_refuses_a_long_whose_live_spot_is_already_through_the_stop(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24288.0)  # below the LONG's 24290 stop

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 5.0):
            self.assertFalse(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertFalse(worker.pos.active)
        self.assertIn("live spot 24288.00", worker.last_entry_refusal or "")

    def test_slh032_enough_room_enters_with_the_agents_sizing(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24310.0)  # 15 points under the SHORT's stop

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 5.0):
            self.assertTrue(worker.enter_position("SHORT", 24300.0, 24325.0, 24200.0))

        self.assertEqual(worker.pos.quantity // 75, self._lots_for(25))

    def test_modify_target_raise_moves_the_mechanical_target(self):
        """Operator, 2026-10-21: MODIFY_TARGET raises the level the per-poll check
        enforces. Once raised, the OLD target must no longer close the trade, and
        nothing else about the basket -- the stop, the mirror -- may change."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertTrue(worker.raise_target_underlying(24450.0, "run has not pulled back"))

        self.assertEqual(worker.pos.target_underlying, 24450.0)
        self.assertEqual(worker.pos.stop_underlying, 24290.0)
        self.assertTrue(worker._mirror_pos.active)
        hit = master_file.SL_HUNTING_EXECUTOR_MODULE.stop_or_target_hit(
            worker.pos.direction, worker.pos.stop_underlying, worker.pos.target_underlying, 24420.0
        )
        self.assertIsNone(hit)  # the old 24400 target would have closed it at 24420

    def test_modify_target_refuses_a_closer_target_and_a_flat_worker(self):
        """Raise-only at the worker too: the executor validates first, and the hook
        keeps the same invariant so nothing outside it can pull a target in."""
        worker, _ = self._make_worker()
        self.assertFalse(worker.raise_target_underlying(24450.0, "nothing open"))

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertFalse(worker.raise_target_underlying(24380.0, "closer target"))

        self.assertEqual(worker.pos.target_underlying, 24400.0)

    # ----- SLH-027: the stop fires on a candle CLOSE, with an intrabar backstop -----
    # LONG 24300, stop 24290 (10 points), target 24400, entered 10:18:30, so the
    # 1.5x backstop sits at 24285. Candles are stamped with their START minute.
    def _slh027_worker(self):
        worker, store = self._make_worker()
        worker._stop_on_close = True
        worker._stop_backstop_multiple = 1.5
        entered = datetime(2026, 10, 22, 10, 18, 30, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=entered):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        return worker, store

    def _slh027_poll(self, worker, store, spot, bars, now):
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): spot,
        })
        closes = [close for _, close in bars]
        frame = pd.DataFrame({
            "timestamp": [pd.Timestamp(f"2026-10-22 {start}") for start, _ in bars],
            "open": closes, "high": closes, "low": closes, "close": closes,
        })
        # The decision bar is already "seen", so the poll runs only the risk checks.
        worker._last_decision_bar = frame["timestamp"].iloc[-1]
        clock = datetime(2026, 10, 22, *now, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=clock), \
                patch.object(worker, "exit_position", wraps=worker.exit_position) as exits:
            worker.process_strategy_frame(frame)
        return exits

    def test_slh027_a_wick_through_the_stop_does_not_exit(self):
        """22 Oct, 10:19: the low went 2.15 through the stop and the candle closed
        5 above it. Spot below the stop with no completed candle CLOSED beyond it --
        the 10:19 candle is still forming -- must leave the trade open."""
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(
            worker, store, 24288.0, [("10:18", 24292.0), ("10:19", 24288.0)], (10, 19, 30)
        )
        exits.assert_not_called()
        self.assertTrue(worker.pos.active)

    def test_slh027_a_completed_candle_closing_beyond_the_stop_exits_the_basket(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(
            worker, store, 24292.0, [("10:18", 24292.0), ("10:19", 24289.0)], (10, 20, 5)
        )
        exits.assert_called_once_with("AI_STOP")
        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)  # hard risk still closes both legs

    def test_slh027_a_candle_that_closed_before_the_entry_is_ignored(self):
        """The 10:17 candle ended at 10:18:00, before the 10:18:30 fill: its close says
        nothing about this trade, however far beyond the stop it sits."""
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24295.0, [("10:17", 24280.0)], (10, 18, 45))
        exits.assert_not_called()
        self.assertTrue(worker.pos.active)

    def test_slh027_the_backstop_exits_intrabar(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24285.0, [("10:18", 24300.0)], (10, 18, 45))
        exits.assert_called_once_with("AI_STOP")

    def test_slh027_short_of_the_backstop_a_forming_candle_cannot_stop_it(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24285.5, [("10:18", 24285.5)], (10, 18, 45))
        exits.assert_not_called()

    def test_slh027_the_target_still_fires_on_a_touch(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24400.0, [("10:18", 24390.0)], (10, 18, 45))
        exits.assert_called_once_with("AI_TARGET")

    def test_slh027_switched_off_restores_the_intrabar_stop(self):
        worker, store = self._slh027_worker()
        worker._stop_on_close = False
        exits = self._slh027_poll(worker, store, 24289.5, [("10:18", 24295.0)], (10, 18, 45))
        exits.assert_called_once_with("AI_STOP")

    def test_slh027_an_unreadable_frame_falls_back_to_the_intrabar_stop(self):
        """A bug in the closing read must never switch the stop OFF."""
        worker, store = self._slh027_worker()
        with patch.object(worker, "_last_close_since_entry", side_effect=RuntimeError("bad")):
            exits = self._slh027_poll(worker, store, 24295.0, [("10:18", 24295.0)], (10, 18, 45))
            exits.assert_not_called()
            exits = self._slh027_poll(worker, store, 24289.5, [("10:18", 24295.0)], (10, 18, 50))
        exits.assert_called_once_with("AI_STOP")

    def test_slh027_position_state_says_how_the_stop_fires(self):
        worker, _store = self._slh027_worker()
        state = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker).snapshot()
        self.assertIn("CLOSES beyond the stop", state["stop_fires"])
        self.assertIn("backstop 24285.00", state["stop_fires"])

        worker._stop_on_close = False
        state = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker).snapshot()
        self.assertEqual(state["stop_fires"], "the moment NIFTY spot touches the stop")

    def test_v6a_position_state_says_whether_the_held_contract_expires_today(self):
        """v6a: no MODIFY_TARGET raise on the day the held NIFTY contract expires,
        so position_state must say which day that is -- judged on the IST trading
        date, from the contract the worker actually holds."""
        worker, _store = self._slh027_worker()
        worker.pos.option_expiry = date(2026, 10, 27)
        executor = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker)
        expiry_day = datetime(2026, 10, 27, 9, 40, tzinfo=master_file.IST_TIMEZONE)
        day_before = datetime(2026, 10, 26, 15, 0, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertEqual(state["contract_expiry"], "2026-10-27")
        self.assertIs(state["contract_expires_today"], True)
        with patch.object(master_file, "_ist_now", return_value=day_before):
            state = executor.snapshot()
        self.assertEqual(state["contract_expiry"], "2026-10-27")
        self.assertIs(state["contract_expires_today"], False)
        # No expiry recorded on the position: say nothing rather than guess.
        worker.pos.option_expiry = None
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertNotIn("contract_expiry", state)
        self.assertNotIn("contract_expires_today", state)

    def test_v6h_position_state_says_whether_today_is_niftys_expiry_even_when_flat(self):
        """v6h reads the OPENING gap, before any entry, so position_state must say
        whether today is NIFTY's weekly expiry while flat -- from the resolver's
        current-week expiry, on the IST date -- and say nothing when it cannot."""
        worker, _store = self._make_worker()
        worker.contract_resolver.get_current_week_expiry.return_value = date(2026, 11, 23)
        executor = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker)
        expiry_day = datetime(2026, 11, 23, 9, 16, tzinfo=master_file.IST_TIMEZONE)
        day_before = datetime(2026, 11, 20, 9, 16, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertIs(state["in_position"], False)
        self.assertEqual(state["nifty_weekly_expiry"], "2026-11-23")
        self.assertIs(state["nifty_expiry_today"], True)
        with patch.object(master_file, "_ist_now", return_value=day_before):
            state = executor.snapshot()
        self.assertIs(state["nifty_expiry_today"], False)
        # The resolver failing (no instrument master, say): the keys are absent.
        worker.contract_resolver.get_current_week_expiry.side_effect = ValueError("no chain")
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertNotIn("nifty_expiry_today", state)
        self.assertNotIn("nifty_weekly_expiry", state)

    def test_v6h_position_state_carries_niftys_expiry_while_in_a_position_too(self):
        worker, _store = self._slh027_worker()
        worker.contract_resolver = MagicMock()
        worker.contract_resolver.get_current_week_expiry.return_value = date(2026, 11, 23)
        executor = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker)
        expiry_day = datetime(2026, 11, 23, 9, 40, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertIs(state["in_position"], True)
        self.assertIs(state["nifty_expiry_today"], True)

    def test_slh027_a_backstop_multiple_outside_one_to_three_blocks_live(self):
        worker, _store = self._make_worker()
        message = "SL_HUNTING_STOP_BACKSTOP_MULTIPLE must be a number from 1 to 3"
        for raw, blocked in (("0.5", True), ("3.5", True), ("1.5", False), ("3", False)):
            with self.subTest(raw=raw), \
                    patch.dict(os.environ, {"SL_HUNTING_STOP_BACKSTOP_MULTIPLE": raw}):
                errors = master_file._live_config_errors(worker, "SL_HUNTING")
                self.assertEqual(message in errors, blocked)

    def test_slh031_a_negative_or_garbled_drift_threshold_blocks_live(self):
        worker, _store = self._make_worker()
        name = "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS"
        for raw, blocked in (("-5", True), ("abc", True), ("0", False), ("20", False)):
            with self.subTest(raw=raw), patch.dict(os.environ, {name: raw}):
                errors = master_file._live_config_errors(worker, "SL_HUNTING")
                self.assertEqual(any(e.startswith(name) for e in errors), blocked)

    def test_slh032_a_negative_or_garbled_stop_room_blocks_live(self):
        worker, _store = self._make_worker()
        name = "SL_HUNTING_MIN_STOP_ROOM_POINTS"
        for raw, blocked in (("-5", True), ("abc", True), ("0", False), ("5", False)):
            with self.subTest(raw=raw), patch.dict(os.environ, {name: raw}):
                errors = master_file._live_config_errors(worker, "SL_HUNTING")
                self.assertEqual(any(e.startswith(name) for e in errors), blocked)

    def test_v6c_opening_follow_is_on_by_default_in_the_agents_indicator_config(self):
        """The kill switch defaults ON and reaches the config the agent's tools read;
        the master builds that config from SL_HUNTING_OPENING_FOLLOW_ENABLED."""
        self.assertTrue(master_file.SL_HUNTING_INDICATOR_CONFIG.opening_follow_enabled)
        source = (RUNTIME_DIR / "config.py").read_text(encoding="utf-8")
        self.assertIn('opening_follow_enabled=_env_bool("SL_HUNTING_OPENING_FOLLOW_ENABLED", True)', source)

    @staticmethod
    def _sessions_frame(days_and_levels):
        """A 1-min NIFTY frame of whole sessions, each closing pre-15:15 at its level."""
        frames = []
        for day, level in days_and_levels:
            stamps = pd.date_range(f"{day} 09:15", f"{day} 15:29", freq="1min")
            frames.append(pd.DataFrame({"timestamp": stamps, "open": level, "high": level + 1.0,
                                        "low": level - 1.0, "close": level}))
        return pd.concat(frames, ignore_index=True)

    def test_v6e_up_run_history_is_fetched_once_per_session_over_ten_days(self):
        """v6e: one longer NIFTY fetch per session; only earlier days' 3:15 levels kept."""
        worker, _store = self._make_worker()
        today = datetime.now().date()
        earlier = [(today - timedelta(days=k), 24000.0 + 100 * (9 - k)) for k in range(9, 0, -1)]
        frame = self._sessions_frame([*earlier, (today, 25000.0)])
        worker.broker.fetch_index_1m_ohlc.return_value = frame
        self.assertEqual(worker._up_run_lookback_days, 10)

        worker._refresh_up_run_history()
        worker._refresh_up_run_history()

        worker.broker.fetch_index_1m_ohlc.assert_called_once_with(
            master_file.NIFTY_INDEX_SECURITY_ID,
            master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
            master_file.NIFTY_INDEX_INSTRUMENT_TYPE,
            lookback_days=10,
        )
        self.assertEqual(worker._up_run_history, earlier)      # today's own session excluded
        self.assertEqual(worker._up_run_history_date, today)

    def test_v6e_up_run_history_failure_falls_back_and_waits_before_retrying(self):
        worker, _store = self._make_worker()
        worker.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("DH-901")
        with self.assertLogs(worker.log, level="WARNING") as logs:
            worker._refresh_up_run_history()
        self.assertIn("up-run history fetch failed", "\n".join(logs.output))
        self.assertIsNone(worker._up_run_history)
        worker._refresh_up_run_history()                       # inside the 5-minute wait
        self.assertEqual(worker.broker.fetch_index_1m_ohlc.call_count, 1)
        worker._up_run_history_retry_at = 0.0
        worker.broker.fetch_index_1m_ohlc.side_effect = None
        worker.broker.fetch_index_1m_ohlc.return_value = self._sessions_frame(
            [(datetime.now().date() - timedelta(days=1), 24000.0)]
        )
        worker._refresh_up_run_history()
        self.assertEqual(len(worker._up_run_history), 1)

    def test_v6e_up_run_lookback_never_falls_below_the_shared_frame(self):
        with patch.dict(os.environ, {"SL_HUNTING_UP_RUN_LOOKBACK_DAYS": "3"}):
            worker, _store = self._make_worker()
        self.assertEqual(worker._up_run_lookback_days, master_file.INTRADAY_LOOKBACK_DAYS)

    def test_v6e_inference_pass_hands_the_history_to_the_agent(self):
        worker, _store = self._make_worker()
        worker._up_run_history = [(date(2026, 11, 5), 24542.45)]
        seen = {}

        def decide(*_args, **kwargs):
            seen.update(kwargs)
            return master_file.SL_HUNTING_AGENT_MODULE.SLHuntingDecision(
                action="HOLD", confidence=0, setup="none", reasoning="test", model_used="m"
            )

        worker.agent = MagicMock()
        worker.agent.decide.side_effect = decide
        frame = self._sessions_frame([(date(2026, 11, 6), 24500.0)])
        self.assertTrue(worker._start_agent_inference(frame, None))
        worker._agent_inference_thread.join(5)
        self.assertEqual(seen["up_run_history"], ((date(2026, 11, 5), 24542.45),))

    def test_live_basket_pnl_uses_nifty_and_bnf_broker_fills(self):
        worker, _store = self._make_worker()
        worker.live_trading = True
        client = _FakeShoonya(fill_prices=[125.0, 510.0, 115.0, 520.0])
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(
                worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
            )
            nifty_quantity = worker.pos.quantity
            bnf_quantity = worker._mirror_pos.quantity
            self.assertEqual(worker.pos.entry_trade_price, 125.0)
            self.assertEqual(worker._mirror_pos.entry_trade_price, 510.0)
            worker.exit_position("TEST")

        expected = (-10.0 * nifty_quantity) + (10.0 * bnf_quantity)
        self.assertAlmostEqual(worker.realized_pnl, expected)

    def test_mirror_uses_itm_strike_inside_expiry_week(self):
        """BNF-002: inside the near-expiry window the mirror buys a deep ITM
        strike on the SAME (nearest) expiry -- it must never roll to next month,
        because Kotak rejects MIS orders there and the live leg never fired."""
        worker, _ = self._make_worker()
        near = date.today() + timedelta(days=3)   # inside the default 7-day window
        worker._bnf_resolver.get_nearest_monthly_expiry.return_value = near

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertTrue(worker._mirror_pos.active)
        worker._bnf_resolver.get_itm_option.assert_called_once_with(
            57910.0,
            "LONG",
            master_file.SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS,
            expiry_date=near,
        )
        worker._bnf_resolver.get_atm_option.assert_not_called()

    # ----- SLH-005: post-exit re-entry cooldown --------------------------
    def test_cooldown_is_zero_before_any_exit(self):
        """The day's FIRST entry must never be delayed."""
        worker, _ = self._make_worker()
        self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)
        self.assertEqual(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_no_new_entry_cutoff_fallback_is_not_masked_by_local_env(self):
        """The cutoff FALLBACK must be asserted with its env vars UNSET.

        The earlier version of this test read `worker.no_new_entry_hour`, which
        is resolved from the environment at import time. That made it pass
        wherever `Dependencies/.env` is absent -- CI and a fresh worktree -- and
        FAIL on the operator's machine, whose .env sets 10:30. In other words it
        was green everywhere except the one box that trades real money, so CI
        could never catch it. Assert the fallback path directly instead.

        Pre-existing drift, deliberately NOT settled here: the code fallback is
        10:30 while env.example and CLAUDE.md document 12:00. That disagreement
        predates MAT-111 and deserves its own decision; this test only pins the
        code's own fallback so the gap cannot widen unnoticed.
        """
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SL_HUNTING_NO_NEW_ENTRY_HOUR", None)
            os.environ.pop("SL_HUNTING_NO_NEW_ENTRY_MINUTE", None)
            hour = master_file._env_int("SL_HUNTING_NO_NEW_ENTRY_HOUR", 10)
            minute = master_file._env_int("SL_HUNTING_NO_NEW_ENTRY_MINUTE", 30)
            self.assertEqual((hour, minute), (10, 30))

            # ...and a set value must still win, so the knob is not inert.
            os.environ["SL_HUNTING_NO_NEW_ENTRY_HOUR"] = "11"
            self.assertEqual(master_file._env_int("SL_HUNTING_NO_NEW_ENTRY_HOUR", 10), 11)

        # Whatever the environment says, the resolved cutoff must be a real HH:MM.
        worker, _ = self._make_worker()
        self.assertTrue(0 <= worker.no_new_entry_hour <= 23)
        self.assertTrue(0 <= worker.no_new_entry_minute <= 59)

    def test_cooldown_arms_on_exit_and_expires(self):
        """A fully closed basket arms one monotonic interval, which then expires."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        with patch.object(master_file.time, "monotonic", return_value=200.0):
            worker.exit_position("AI_TARGET")

        expected_deadline = (
            200.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0
        )
        self.assertEqual(
            worker._post_exit_cooldown_deadline_monotonic,
            expected_deadline,
        )
        with patch.object(master_file.time, "monotonic", return_value=201.0):
            self.assertEqual(
                worker.post_exit_cooldown_remaining_seconds(),
                master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0 - 1.0,
            )

        with patch.object(master_file.time, "monotonic", return_value=expected_deadline + 1.0):
            self.assertEqual(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_cooldown_arms_on_a_stop_out_too(self):
        """A stop-out is exactly when the re-entry reflex is most expensive, so the
        window must arm for mechanical exits as well as the agent's own EXIT."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        worker.exit_position("AI_STOP")
        self.assertGreater(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_cooldown_can_be_disabled(self):
        """0 disables the guard outright (operator escape hatch)."""
        worker, _ = self._make_worker()
        worker._post_exit_cooldown_deadline_monotonic = time.monotonic() + 300.0
        with patch.object(master_file, "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 0):
            self.assertEqual(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_cooldown_waits_for_final_mirror_close(self):
        """A NIFTY-only premise exit is not a closed trade while BNF still rides."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        with patch.object(master_file.time, "monotonic", return_value=100.0):
            worker.exit_nifty_leg_only("NIFTY_PREMISE_INVALID")
        self.assertFalse(worker.pos.active)
        self.assertTrue(worker._mirror_pos.active)
        self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)

        with patch.object(master_file.time, "monotonic", return_value=200.0):
            worker.exit_bnf_mirror_only("BNF_PREMISE_INVALID")
        self.assertEqual(
            worker._post_exit_cooldown_deadline_monotonic,
            200.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0,
        )

    def test_cooldown_waits_for_final_nifty_close(self):
        """A BNF-only premise exit is not a closed trade while NIFTY still rides."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        with patch.object(master_file.time, "monotonic", return_value=100.0):
            worker.exit_bnf_mirror_only("BNF_PREMISE_INVALID")
        self.assertTrue(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)

        with patch.object(master_file.time, "monotonic", return_value=300.0):
            worker.exit_position("NIFTY_PREMISE_INVALID")
        self.assertEqual(
            worker._post_exit_cooldown_deadline_monotonic,
            300.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0,
        )

    def test_mirror_boundary_day_still_uses_atm(self):
        """Exactly the threshold is NOT 'fewer than' -> ATM, as before."""
        worker, _ = self._make_worker()
        boundary = date.today() + timedelta(
            days=master_file.SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS
        )
        worker._bnf_resolver.get_nearest_monthly_expiry.return_value = boundary

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        worker._bnf_resolver.get_atm_option.assert_called_once()
        worker._bnf_resolver.get_itm_option.assert_not_called()

    def test_hung_inference_cannot_delay_square_off_and_does_not_stack(self):
        """The LLM runs off-loop: cutoff closes exposure while one pass is hung."""
        worker, _ = self._make_worker()
        worker._mirror_enabled = False
        worker._use_bnf = False
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        release = threading.Event()
        calls = {"count": 0}

        def _hung_decide(*args, **kwargs):
            calls["count"] += 1
            release.wait(5)
            return MagicMock(action="HOLD", confidence=0, setup="none", stop=0, target=0)

        worker.agent.decide = _hung_decide
        frame = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-07-16 10:00:00")],
                "open": [24300.0], "high": [24305.0], "low": [24295.0], "close": [24300.0],
            }
        )

        poll = threading.Thread(target=worker.process_strategy_frame, args=(frame,))
        poll.start()
        poll.join(timeout=0.5)
        self.assertFalse(poll.is_alive())

        later = frame.copy()
        later["timestamp"] = pd.Timestamp("2026-07-16 10:01:00")
        worker.process_strategy_frame(later)
        self.assertEqual(calls["count"], 1)

        square_off = threading.Thread(target=worker.handle_square_off_and_stop)
        square_off.start()
        square_off.join(timeout=0.5)
        self.assertFalse(square_off.is_alive())
        self.assertFalse(worker.pos.active)
        release.set()

    def test_basket_exits_together_and_pnl_includes_both_legs(self):
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        nifty_qty = worker.pos.quantity
        bnf_qty = worker._mirror_pos.quantity
        # NIFTY option +10, BNF option +20.
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 110.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0,
        })
        expected = 10.0 * nifty_qty + 20.0 * bnf_qty
        self.assertAlmostEqual(worker._get_open_position_pnl(), expected)
        worker.exit_position("AI_TARGET")
        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        self.assertAlmostEqual(worker.realized_pnl, expected)

    def test_slh019_exit_reports_the_basket_the_worker_actually_booked(self):
        """SLH-019 on the REAL worker: the reported figure is what both legs booked.

        Recreates 23 Sep's shape -- NIFTY against the trade, BankNIFTY for it -- so
        a figure taken from one leg, or from the day's running total, is visibly
        wrong. (Runs only with SL_HUNTING_ENABLED set; CI does not set it.)
        """
        worker, store = self._make_worker()
        worker.realized_pnl = 250.0  # an earlier trade today must not leak in
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 95.0,   # NIFTY option -5
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0,  # BNF option  +20
        })
        res = self._executor(worker).exit("reversal cluster", 24295.0, leg="BOTH")
        expected = -5.0 * nifty_qty + 20.0 * bnf_qty
        self.assertTrue(res["accepted"])
        self.assertAlmostEqual(res["realised_pnl"], round(expected, 2))
        self.assertAlmostEqual(worker.realized_pnl - 250.0, expected)
        self.assertEqual(res["open_legs_after"], [])

    def test_slh019_a_one_leg_exit_reports_only_what_closed(self):
        """Cutting one leg books that leg alone and says which leg is still open."""
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 95.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0,
        })
        ex = self._executor(worker)
        first = ex.exit("nifty premise dead", 24295.0, leg="NIFTY")
        self.assertAlmostEqual(first["realised_pnl"], round(-5.0 * nifty_qty, 2))
        self.assertEqual(first["open_legs_after"], ["BNF"])
        second = ex.exit("bnf premise dead", 24295.0, leg="BNF")
        self.assertAlmostEqual(second["realised_pnl"], round(20.0 * bnf_qty, 2))
        self.assertEqual(second["open_legs_after"], [])

    def test_slh020_a_mechanical_winning_close_is_stated_to_a_same_side_reentry(self):
        """SLH-020 on the REAL worker: the close is recorded at the basket-flat
        transition every path shares -- here a mechanical AI_TARGET, not the
        agent's EXIT -- and a same-side re-entry after that WIN is told about it,
        never refused. The cooldown is off so the re-entry can be made at once,
        which also proves the record does not depend on the cooldown.
        """
        worker, store = self._make_worker()
        worker.realized_pnl = 250.0  # an earlier trade today must not leak into this booking
        ex = self._executor(worker)
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        with patch.object(master_file, "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 0):
            self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "first leg", 24300.0)["accepted"])
            nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
            store.update_ltp_map({(seg, 1001): 110.0, (seg, 3003): 520.0})
            worker.exit_position("AI_TARGET")
            booked = round(10.0 * nifty_qty + 20.0 * bnf_qty, 2)
            last = worker.last_closed_trade_today()
            self.assertEqual(last["direction"], "LONG")
            self.assertAlmostEqual(last["booked_pnl"], booked)
            self.assertEqual(last["nifty_when_flat"], 24300.0)
            self.assertEqual(ex.snapshot(), {"in_position": False, "last_closed_trade_today": last})
            store.update_ltp_map({(seg, 1001): 100.0, (seg, 3003): 500.0})
            res = ex.enter("LONG", 24290.0, 24400.0, "same move, second time", 24300.0)
        self.assertTrue(res["accepted"])
        self.assertTrue(worker.pos.active)
        self.assertAlmostEqual(res["same_side_after_winning_exit"]["booked_pnl"], booked)

    def test_slh020_a_losing_close_is_recorded_but_never_flagged(self):
        worker, store = self._make_worker()
        ex = self._executor(worker)
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        with patch.object(master_file, "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 0):
            self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "first leg", 24300.0)["accepted"])
            store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
            self.assertTrue(ex.exit("premise dead", 24295.0, leg="BOTH")["accepted"])
            self.assertLess(worker.last_closed_trade_today()["booked_pnl"], 0)
            store.update_ltp_map({(seg, 1001): 100.0, (seg, 3003): 500.0})
            res = ex.enter("LONG", 24290.0, 24400.0, "again", 24300.0)
        self.assertTrue(res["accepted"])
        self.assertNotIn("same_side_after_winning_exit", res)

    def test_slh020_a_record_from_another_session_is_never_reported(self):
        worker, _ = self._make_worker()
        worker._last_closed_trade = {"session_date": "2000-01-01", "direction": "LONG",
                                     "closed_at": "10:00:00", "booked_pnl": 999.0}
        self.assertIsNone(worker.last_closed_trade_today())
        self.assertEqual(self._executor(worker).snapshot(), {"in_position": False})

    # ----- SLH-021: a trade that opens and closes inside its own pass ----------
    def _harvest_pass(self, worker, *, generation):
        """Hand the worker a finished pass, as the inference thread would."""
        decision = SimpleNamespace(
            action="ENTER_LONG", confidence=7, setup="pass_setup",
            stop=24290.0, target=24400.0, reasoning="the pass's own reason",
        )
        worker._agent_inference_thread = SimpleNamespace(is_alive=lambda: False)
        worker._agent_inference_result = (generation, decision, False, pd.DataFrame(), None)
        with patch.object(master_file.SL_HUNTING_JOURNAL_MODULE, "make_entry_record",
                          side_effect=lambda **kw: kw):
            worker._consume_agent_decision()

    def _journalled_worker(self):
        worker, store = self._make_worker()
        worker._journal = MagicMock()
        worker._journal.open_trade.return_value = "row-1"
        worker._decisions_path = None
        return worker, store

    def test_slh021_a_trade_stopped_inside_its_own_pass_is_journalled(self):
        """The 30 Sep 2026 sequence on the REAL worker: the pass enters, the
        per-poll stop invalidates it and closes the basket four seconds later,
        and the late result is harvested as stale. The trade must reach the
        journal with the pass's own reasoning and THIS trade's basket P&L."""
        worker, store = self._journalled_worker()
        worker.realized_pnl = 250.0  # earlier P&L today must not leak into this row
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "opened during the pass", 24300.0)["accepted"])
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        pass_generation = worker._agent_generation
        store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
        worker._invalidate_agent_inference("AI_STOP")
        worker.exit_position("AI_STOP")

        worker._journal.open_trade.assert_not_called()  # no row yet: the pass is in flight
        self.assertIsNotNone(worker._closed_inside_pass)
        self.assertIsNone(ex.last_entry_order)           # consumed by the park

        self._harvest_pass(worker, generation=pass_generation)

        worker._journal.open_trade.assert_called_once()
        entry = worker._journal.open_trade.call_args[0][0]
        self.assertEqual(entry["direction"], "LONG")
        self.assertEqual((entry["stop"], entry["target"], entry["entry_underlying"]),
                         (24290.0, 24400.0, 24300.0))
        self.assertEqual(entry["setup"], "pass_setup")
        self.assertEqual(entry["reasoning"], "the pass's own reason")
        self.assertEqual(entry["lots"], nifty_qty // self.NIFTY_CONTRACT["lot_size"])
        worker._journal.close_trade.assert_called_once()
        row_id, payload = worker._journal.close_trade.call_args[0]
        self.assertEqual(row_id, "row-1")
        self.assertEqual(payload["exit_reason"], "AI_STOP")
        self.assertAlmostEqual(payload["option_pnl"], round(-5.0 * nifty_qty - 10.0 * bnf_qty, 2))
        self.assertIsNone(worker._open_trade_id)
        self.assertIsNone(worker._closed_inside_pass)

    def test_slh021_a_nifty_only_cut_inside_the_pass_waits_for_the_mirror(self):
        """The parked row defers behind a surviving mirror, exactly like the
        ordinary path, so option_pnl still covers both legs."""
        worker, store = self._journalled_worker()
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "opened during the pass", 24300.0)["accepted"])
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        store.update_ltp_map({(seg, 1001): 95.0})
        self.assertTrue(ex.exit("nifty premise dead", 24295.0, leg="NIFTY")["accepted"])

        self._harvest_pass(worker, generation=worker._agent_generation)  # agent EXIT: not stale

        worker._journal.open_trade.assert_called_once()
        worker._journal.close_trade.assert_not_called()   # deferred behind the mirror
        self.assertIsNotNone(worker._pending_journal_exit)
        store.update_ltp_map({(seg, 3003): 520.0})
        worker.exit_bnf_mirror_only("bnf premise dead")
        worker._journal.close_trade.assert_called_once()
        _row, payload = worker._journal.close_trade.call_args[0]
        self.assertAlmostEqual(payload["option_pnl"], round(-5.0 * nifty_qty + 20.0 * bnf_qty, 2))

    def test_slh021_an_ordinary_journalled_trade_is_never_parked(self):
        worker, store = self._journalled_worker()
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "harvested while open", 24300.0)["accepted"])
        worker._open_trade_id = "t1"          # the harvest already wrote the row
        worker._entry_realized_pnl = 0.0
        ex.last_entry_order = None            # ...and consumed the payload
        store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
        worker.exit_position("AI_STOP")

        worker._journal.close_trade.assert_called_once()
        self.assertIsNone(worker._closed_inside_pass)

    def test_slh021_a_close_with_no_pending_entry_order_parks_nothing(self):
        """No unconsumed order means no pass placed this trade (e.g. its journal
        open already failed): nothing is parked for a later pass to claim."""
        worker, store = self._journalled_worker()
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "x", 24300.0)["accepted"])
        ex.last_entry_order = None
        store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
        worker.exit_position("AI_STOP")

        self.assertIsNone(worker._closed_inside_pass)
        worker._journal.close_trade.assert_not_called()

    def test_mirror_failure_never_blocks_the_nifty_leg(self):
        worker, _ = self._make_worker()
        worker._bnf_resolver.get_atm_option.side_effect = ValueError("no BNF chain")
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertTrue(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)

    def test_mirror_skipped_without_bnf_spot(self):
        worker, _ = self._make_worker()
        worker._last_bnf_close = 0.0
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertFalse(worker._mirror_pos.active)

    def test_a_failed_banknifty_bar_does_not_erase_the_close_the_mirror_needs(self):
        """An ENTER that lands after a later bar's BankNIFTY fetch failed must
        still mirror.

        The agent's inference runs on its own thread with a 90-second deadline,
        so the order tool for bar N can fire AFTER bar N+1 has already begun.
        `process_strategy_frame` must therefore not destroy the last aligned
        BankNIFTY close it recorded: doing so leaves the NIFTY leg unmirrored,
        which is exactly what the entry-evaluation guard above it exists to
        prevent ("a flat worker must not create an unmirrored NIFTY position").

        Measured on 2026-09-11 at 10:18:03, where a 3-lot NIFTY entry opened
        with no mirror and the log blamed a session-wide feed failure that had
        not happened -- two mirrors had already been placed that morning.
        """
        worker, _ = self._make_worker()
        worker._use_bnf = True
        aligned_close = worker._last_bnf_close
        self.assertGreater(aligned_close, 0.0)

        # The next bar's BankNIFTY fetch fails. The worker is flat, so this bar
        # returns early without evaluating an entry -- but the in-flight
        # inference from the PREVIOUS bar can still fire its order tool.
        worker.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("BNF feed hiccup")
        # The worker is flat, so the 10:30 entry cutoff would otherwise return
        # before the BankNIFTY block is reached at all.
        with patch.object(master_file, "is_after_time", return_value=False):
            worker.process_strategy_frame(
                pd.DataFrame(
                    {
                        "timestamp": [pd.Timestamp("2026-09-11 10:18:00")],
                        "open": [24300.0], "high": [24305.0],
                        "low": [24295.0], "close": [24300.0],
                    }
                )
            )

        self.assertEqual(worker._last_bnf_close, aligned_close)
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertTrue(worker._mirror_pos.active)

    def test_mirror_disabled_flag_trades_nifty_only(self):
        worker, _ = self._make_worker()
        worker._mirror_enabled = False
        self.assertTrue(worker.enter_position("SHORT", 24300.0, 24310.0, 24200.0))
        self.assertTrue(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        worker._bnf_resolver.get_atm_option.assert_not_called()

    def test_real_leg_uses_banknifty_underlying_for_mirror(self):
        """_place_real_leg must resolve the mirror's broker symbol as BANKNIFTY."""
        worker, _ = self._make_worker()
        captured = []
        original_place_real_leg = worker._place_real_leg

        def capturing_real_leg(side, leg, *, opens_exposure):
            captured.append((side, dict(leg)))
            return original_place_real_leg(
                side,
                leg,
                opens_exposure=opens_exposure,
            )

        worker._place_real_leg = capturing_real_leg
        # Exit orders are now gated on live_legs_open, which is only set True when the
        # entry ran live and confirmed. Run this worker live so both legs' exits fire
        # and we can assert the BANKNIFTY underlying on every real call.
        worker.live_trading = True
        with (
            patch.object(master_file, "execution_client", _FakeShoonya()),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
            worker.exit_position("AI_TARGET")
        mirror_legs = [(s, leg) for s, leg in captured if leg.get("underlying") == "BANKNIFTY"]
        self.assertEqual([s for s, _ in mirror_legs], ["BUY", "SELL"])
        # The NIFTY legs carry no underlying override (default applies).
        nifty_legs = [(s, leg) for s, leg in captured if "underlying" not in leg]
        self.assertEqual([s for s, _ in nifty_legs], ["BUY", "SELL"])

    # ----- Per-leg exit independence (premise-invalidation) -----------------
    def test_exit_nifty_leg_only_keeps_mirror(self):
        """Cutting the NIFTY leg alone must leave the BankNIFTY mirror running."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertTrue(worker._mirror_pos.active)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        self.assertFalse(worker.pos.active)
        self.assertTrue(worker._mirror_pos.active)     # mirror rides on
        self.assertFalse(worker._suppress_mirror_close)  # flag reset

    def test_exit_bnf_mirror_only_keeps_nifty(self):
        """Cutting the mirror alone must leave the NIFTY leg running."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_bnf_mirror_only("bnf_premise_dead")
        self.assertFalse(worker._mirror_pos.active)
        self.assertTrue(worker.pos.active)             # NIFTY rides on

    def test_executor_routes_exit_leg(self):
        """The MasterWorkerExecutor routes NIFTY/BNF/BOTH to the right leg."""
        ex_mod = master_file.SL_HUNTING_EXECUTOR_MODULE
        if ex_mod is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        ex = ex_mod.MasterWorkerExecutor(worker)
        # BNF leg only.
        res = ex.exit("bnf gone", 24300.0, leg="BNF")
        self.assertTrue(res["accepted"])
        self.assertFalse(worker._mirror_pos.active)
        self.assertTrue(worker.pos.active)
        # BNF again with no mirror -> clean reject.
        res2 = ex.exit("bnf gone", 24300.0, leg="BNF")
        self.assertFalse(res2["accepted"])
        # BOTH now closes the surviving NIFTY leg.
        res3 = ex.exit("all done", 24300.0, leg="BOTH")
        self.assertTrue(res3["accepted"])
        self.assertFalse(worker.pos.active)

    def test_square_off_sweeps_lone_mirror(self):
        """After a NIFTY-only cut, the 15:15 square-off must still close the orphan mirror."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        self.assertTrue(worker._mirror_pos.active)
        worker.handle_square_off_and_stop()
        self.assertFalse(worker._mirror_pos.active)

    def test_max_loss_sweeps_lone_mirror(self):
        """Same orphan sweep on a max-loss breach."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        worker.handle_max_loss_and_stop(-9999.0, -9999.0)
        self.assertFalse(worker._mirror_pos.active)

    def test_mirror_snapshot_exposes_the_leg(self):
        """position_state must be able to see the mirror as its own leg."""
        worker, _ = self._make_worker()
        self.assertIsNone(worker.mirror_snapshot())
        worker.enter_position("SHORT", 24300.0, 24310.0, 24200.0)
        snap = worker.mirror_snapshot()
        self.assertEqual(snap["underlying"], "BANKNIFTY")
        self.assertEqual(snap["direction"], "SHORT")
        self.assertIn("unrealized_pnl", snap)

    # ----- P1: a lone mirror must not read as "flat" ------------------------
    def _executor(self, worker):
        ex_mod = master_file.SL_HUNTING_EXECUTOR_MODULE
        if ex_mod is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        return ex_mod.MasterWorkerExecutor(worker)

    def test_lone_mirror_reads_as_in_position(self):
        """After a NIFTY-only cut, position_state must report in_position (not flat)."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        snap = self._executor(worker).snapshot()
        self.assertTrue(snap["in_position"])
        self.assertIn("mirror", snap)
        self.assertTrue(snap.get("nifty_leg_flat"))

    def test_entry_rejected_while_lone_mirror_open(self):
        """A fresh entry must be refused while a lone BankNIFTY mirror is still open."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        res = self._executor(worker).enter("LONG", 24290.0, 24400.0, "new setup", 24300.0)
        self.assertFalse(res["accepted"])
        self.assertIn("mirror", res["reason"].lower())
        self.assertTrue(worker._mirror_pos.active)  # unchanged

    # ----- P2: journal close defers until BOTH legs are flat ----------------
    def test_journal_close_deferred_until_mirror_closes(self):
        """A NIFTY-only cut must NOT close the journal row until the mirror closes, so
        option_pnl reflects the whole basket (both legs)."""
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        # Simulate an open journal row (process_strategy_frame opens it live).
        worker._journal = MagicMock()
        worker._open_trade_id = "t1"
        worker._entry_realized_pnl = 0.0
        worker.exit_nifty_leg_only("nifty_premise_dead")
        worker._journal.close_trade.assert_not_called()   # deferred
        self.assertIsNotNone(worker._pending_journal_exit)
        self.assertEqual(worker._open_trade_id, "t1")
        # Mirror option +20 -> a positive mirror leg; then close it.
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})
        worker.exit_bnf_mirror_only("bnf_premise_dead")
        worker._journal.close_trade.assert_called_once()
        _tid, payload = worker._journal.close_trade.call_args[0]
        self.assertEqual(_tid, "t1")
        self.assertGreater(payload["option_pnl"], 0.0)    # mirror P&L is captured
        self.assertTrue(payload["pnl_evidence_eligible"])
        self.assertIsNone(worker._pending_journal_exit)
        self.assertIsNone(worker._open_trade_id)

    def test_stale_paper_exit_stays_operational_but_is_not_coach_eligible(self):
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker._journal = MagicMock()
        worker._open_trade_id = "stale"
        worker._entry_realized_pnl = 0.0
        worker._journal_pnl_evidence_eligible = True
        for security_id in (1001, 3003):
            snapshot = store._ltp_snapshots[
                (master_file.OPTION_EXCHANGE_SEGMENT, security_id)
            ]
            snapshot.fetched_at -= timedelta(
                seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
            )
        worker.broker.fetch_ltp_map.return_value = {}

        worker.exit_position("stale paper mark test")

        worker._journal.close_trade.assert_called_once()
        _trade_id, payload = worker._journal.close_trade.call_args[0]
        self.assertEqual(_trade_id, "stale")
        self.assertFalse(payload["pnl_evidence_eligible"])

    # ----- P1: a paper-fallback mirror must not phantom-short (sibling of PR #42) --
    def test_mirror_paper_fallback_close_sends_no_real_order(self):
        """If the BankNIFTY mirror BUY fell back to paper (rejected / symbol-master
        miss) the mirror opened no real leg, so closing it must NOT send a real
        SELL -- that would be a phantom BankNIFTY short of an option never bought.
        The NIFTY leg (really open) still sells; the mirror books flatten silently."""
        worker, store = self._make_worker()
        worker.live_trading = True
        # Only the BankNIFTY mirror leg is rejected at the broker; the NIFTY leg fills.
        entry_fake = _FakeShoonya(fail_on=lambda symbol, side: "BANKNIFTY" in symbol)
        with patch.object(master_file, "execution_client", entry_fake):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertTrue(worker.pos.live_legs_open)           # NIFTY leg really open
        self.assertTrue(worker._mirror_pos.active)           # mirror tracked (paper)
        self.assertFalse(worker._mirror_pos.live_legs_open)  # ...but no real BNF leg

        exit_fake = _FakeShoonya()
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})
        with patch.object(master_file, "execution_client", exit_fake):
            worker.exit_position("AI_TARGET")
        self.assertFalse(worker._mirror_pos.active)          # mirror books flattened
        self.assertFalse(worker.pos.active)
        bnf_orders = [c for c in exit_fake.calls if "BANKNIFTY" in c[0]]
        self.assertEqual(bnf_orders, [])                     # no phantom BNF short
        # The real NIFTY leg still sold exactly once.
        self.assertEqual([s for (_sym, s, _q) in exit_fake.calls], ["SELL"])

    def test_confirmed_live_mirror_close_sends_real_sell(self):
        """Non-regression: when BOTH legs opened live, closing the basket still
        SELLs the BankNIFTY mirror leg exactly once."""
        worker, _ = self._make_worker()
        worker.live_trading = True
        ok_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", ok_fake):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertTrue(worker._mirror_pos.live_legs_open)
        exit_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", exit_fake):
            worker.exit_position("AI_TARGET")
        bnf_sells = [c for c in exit_fake.calls if "BANKNIFTY" in c[0] and c[1] == "SELL"]
        self.assertEqual(len(bnf_sells), 1)

    def test_live_mirror_shares_correlation_with_nifty_and_uses_distinct_roles(self):
        """The two broker legs must be recognizable as one strategy basket."""

        worker, _ = self._make_worker()
        worker.live_trading = True
        fake = _FakeShoonya()

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertIsNotNone(worker.pos.live_leg)
        self.assertIsNotNone(worker._mirror_pos.live_leg)
        self.assertEqual(
            worker.pos.live_leg.spec.correlation_id,
            worker._mirror_pos.live_leg.spec.correlation_id,
        )
        self.assertEqual(worker.pos.live_leg.spec.role, "N")
        self.assertEqual(worker._mirror_pos.live_leg.spec.role, "B")

    def test_partial_mirror_entry_stays_tracked_and_closes_only_confirmed_quantity(self):
        """An asymmetric BNF fill must remain reachable by the worker's exit path."""

        class PartialMirrorEntryFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self._partial_bnf_entry_sent = False
                self.status_queries = []

            def place_market_order(
                self,
                symbol,
                side,
                quantity,
                exchange_segment="NFO",
                product_type="INTRADAY",
                *,
                order_tag="",
            ):
                if side == "BUY" and "BANKNIFTY" in symbol and not self._partial_bnf_entry_sent:
                    self._partial_bnf_entry_sent = True
                    self.calls.append((symbol, side, quantity))
                    self.order_tags.append(order_tag)
                    return OrderResult(
                        order_id="BNF-ENTRY-1",
                        requested_quantity=int(quantity),
                        filled_quantity=35,
                        remaining_quantity=int(quantity) - 35,
                        status=OrderStatus.PARTIAL,
                        broker_state="OPEN",
                        reason="simulated asymmetric mirror entry",
                    )
                return super().place_market_order(
                    symbol,
                    side,
                    quantity,
                    exchange_segment,
                    product_type,
                    order_tag=order_tag,
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=int(requested_quantity),
                    filled_quantity=35,
                    remaining_quantity=int(requested_quantity) - 35,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal asymmetric mirror entry",
                )

        worker, _ = self._make_worker()
        worker.live_trading = True
        fake = PartialMirrorEntryFake()

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
            self.assertTrue(worker.pos.active)
            self.assertTrue(worker._mirror_pos.active)
            # MAT-104 floor sizing: same lot count as the NIFTY leg, in BNF
            # units (3 lots x 35 = 105 at the default config); only the fake's
            # single BNF lot (35) is confirmed live.
            mirror_qty = self._expected_nifty_lots() * 35
            self.assertEqual(worker._mirror_pos.quantity, mirror_qty)
            self.assertEqual(worker._mirror_pos.live_leg.confirmed_live_quantity, 35)
            self.assertEqual(worker._mirror_pos.live_leg.risk_quantity, mirror_qty)

            worker.exit_position("ASYMMETRIC_ENTRY_RECOVERY")

        bnf_orders = [
            (side, quantity)
            for symbol, side, quantity in fake.calls
            if "BANKNIFTY" in symbol
        ]
        self.assertEqual(bnf_orders, [("BUY", mirror_qty), ("SELL", 35)])
        self.assertEqual(fake.status_queries, [("BNF-ENTRY-1", mirror_qty)])
        self.assertFalse(worker._mirror_pos.active)

    def test_unknown_mirror_entry_uses_conservative_risk_quantity_for_mtm(self):
        """Zero confirmed units cannot make a possibly filled mirror look harmless."""

        class UnknownMirrorEntryFake(_FakeShoonya):
            def place_market_order(
                self,
                symbol,
                side,
                quantity,
                exchange_segment="NFO",
                product_type="INTRADAY",
                *,
                order_tag="",
            ):
                if side == "BUY" and "BANKNIFTY" in symbol:
                    self.calls.append((symbol, side, quantity))
                    self.order_tags.append(order_tag)
                    return OrderResult(
                        order_id="BNF-UNKNOWN-1",
                        requested_quantity=int(quantity),
                        filled_quantity=0,
                        remaining_quantity=int(quantity),
                        status=OrderStatus.UNKNOWN,
                        broker_state="OPEN",
                        reason="mirror acknowledgement lost",
                    )
                return super().place_market_order(
                    symbol,
                    side,
                    quantity,
                    exchange_segment,
                    product_type,
                    order_tag=order_tag,
                )

        worker, store = self._make_worker()
        worker.live_trading = True
        fake = UnknownMirrorEntryFake()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        mirror = worker._mirror_pos
        self.assertTrue(mirror.active)
        self.assertEqual(mirror.live_leg.confirmed_live_quantity, 0)
        # MAT-104 floor sizing: same lot count as the NIFTY leg, in BNF units
        # (3 lots x 35 = 105 at the default config).
        mirror_qty = self._expected_nifty_lots() * 35
        self.assertEqual(mirror.live_leg.risk_quantity, mirror_qty)
        self.assertEqual(mirror.quantity, mirror_qty)
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 490.0})
        # Adverse MTM counts the FULL intended quantity at -10/unit.
        self.assertEqual(worker._mirror_leg_pnl(), -10.0 * mirror_qty)
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            worker.exit_bnf_mirror_only("UNKNOWN_ENTRY_RECOVERY")
        self.assertTrue(worker._mirror_pos.active)
        self.assertEqual(worker._mirror_pos.quantity, mirror_qty)
        self.assertFalse(
            any(
                side == "SELL" and "BANKNIFTY" in symbol
                for symbol, side, _quantity in fake.calls
            )
        )
        # Possible-but-unconfirmed quantity is counted for adverse MTM only;
        # phantom upside must never mask a max-loss breach on the NIFTY leg.
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 510.0})
        self.assertEqual(worker._mirror_leg_pnl(), 0.0)

    def test_partial_mirror_close_retries_only_remaining_and_defers_journal(self):
        """A partial BNF sell stays owned until only its confirmed remainder closes."""

        class PartialMirrorCloseFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self._partial_bnf_sell_sent = False
                self.status_queries = []

            def place_market_order(
                self,
                symbol,
                side,
                quantity,
                exchange_segment="NFO",
                product_type="INTRADAY",
                *,
                order_tag="",
            ):
                if side == "SELL" and "BANKNIFTY" in symbol and not self._partial_bnf_sell_sent:
                    self._partial_bnf_sell_sent = True
                    self.calls.append((symbol, side, quantity))
                    self.order_tags.append(order_tag)
                    filled = 35
                    return OrderResult(
                        order_id="BNF-EXIT-1",
                        requested_quantity=int(quantity),
                        filled_quantity=filled,
                        remaining_quantity=int(quantity) - filled,
                        status=OrderStatus.PARTIAL,
                        broker_state="OPEN",
                        reason="simulated partial mirror close",
                    )
                return super().place_market_order(
                    symbol,
                    side,
                    quantity,
                    exchange_segment,
                    product_type,
                    order_tag=order_tag,
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=int(requested_quantity),
                    filled_quantity=35,
                    remaining_quantity=int(requested_quantity) - 35,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial mirror close",
                )

        worker, store = self._make_worker()
        worker.live_trading = True
        fake = PartialMirrorCloseFake()
        worker._journal = MagicMock()
        worker._open_trade_id = "partial-mirror"
        worker._entry_realized_pnl = 0.0

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
            original_quantity = worker._mirror_pos.quantity
            exposure_id = worker._mirror_pos.live_leg.exposure_id
            store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})

            worker.exit_position("AI_TARGET")

            self.assertFalse(worker.pos.active)
            self.assertTrue(worker._mirror_pos.active)
            self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)
            self.assertEqual(worker._mirror_pos.quantity, original_quantity - 35)
            self.assertEqual(
                worker._mirror_pos.live_leg.confirmed_live_quantity,
                original_quantity - 35,
            )
            worker._journal.close_trade.assert_not_called()
            self.assertIsNotNone(worker._pending_journal_exit)

            with patch.object(master_file.time, "monotonic", return_value=400.0):
                worker.exit_bnf_mirror_only("RETRY_PARTIAL_CLOSE")
            armed_deadline = worker._post_exit_cooldown_deadline_monotonic
            with patch.object(master_file.time, "monotonic", return_value=450.0):
                worker.exit_bnf_mirror_only("IDEMPOTENT_RETRY")

        bnf_sell_quantities = [
            quantity
            for symbol, side, quantity in fake.calls
            if side == "SELL" and "BANKNIFTY" in symbol
        ]
        self.assertEqual(bnf_sell_quantities, [original_quantity, original_quantity - 35])
        self.assertEqual(fake.status_queries, [("BNF-EXIT-1", original_quantity)])
        self.assertFalse(worker._mirror_pos.active)
        self.assertEqual(
            armed_deadline,
            400.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0,
        )
        self.assertEqual(worker._post_exit_cooldown_deadline_monotonic, armed_deadline)
        self.assertTrue(store.execution_ledger.get(exposure_id).broker_confirmed_flat)
        worker._journal.close_trade.assert_called_once()
        self.assertIsNone(worker._pending_journal_exit)
        self.assertIsNone(worker._open_trade_id)

    def test_mirror_paper_fallback_close_is_tagged_paper_fallback(self):
        """Codex on PR #47: a paper-fallback mirror close sends no broker SELL, so
        its MIRROR EXIT event must read PAPER_FALLBACK, not LIVE."""
        worker, store = self._make_worker()
        worker.live_trading = True
        events = MagicMock()
        worker.trade_event_queue = events
        with patch.object(master_file, "execution_client",
                          _FakeShoonya(fail_on=lambda symbol, side: "BANKNIFTY" in symbol)):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertFalse(worker._mirror_pos.live_legs_open)
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            worker.exit_position("AI_TARGET")

        def _is_mirror_exit(ev):
            legs = ev.get("legs") or [{}]
            return ev.get("action") == "EXIT" and "BANKNIFTY" in str(legs[0].get("symbol", ""))

        mirror_exit_modes = [c.args[0].get("mode") for c in events.put_nowait.call_args_list
                             if _is_mirror_exit(c.args[0])]
        self.assertEqual(mirror_exit_modes, ["PAPER_FALLBACK"])

    # ----- BNF-001/002: the REAL resolver must be able to open the mirror ----
    def test_mirror_opens_with_real_resolver_itm_on_nearest_expiry(self):
        """Integration lock for BNF-001 + BNF-002: with a real
        OptionsContractResolver over a synthetic instrument master, the mirror
        must open a BANKNIFTY contract on the NEAREST monthly expiry and NEVER
        roll to the next month (Kotak rejects MIS orders there, which killed the
        live leg). Because that nearest expiry is inside the
        SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS window here, the leg must also come
        back deep ITM rather than ATM.
        (The other mirror tests mock `_bnf_resolver`, which is exactly how the
        original always-empty-chain bug slipped through.)"""
        import logging

        worker, store = self._make_worker()
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        near = date.today() + timedelta(days=3)    # < 7 days -> expiry week
        far = date.today() + timedelta(days=40)
        rows = []
        sec = 30000
        # A wide enough ladder that the 4-step ITM strike (57500 for a 57910
        # spot) is genuinely LISTED -- otherwise the test would only prove the
        # closest-available fallback, not the ITM arithmetic.
        for exp in (near.isoformat(), far.isoformat()):
            for strike in (57400, 57500, 57600, 57700, 57800, 57900, 58000):
                for right in ("CE", "PE"):
                    rows.append({
                        "EXCH_ID": "NSE", "SEGMENT": "D", "INSTRUMENT": "OPTIDX",
                        "SYMBOL_NAME": f"BANKNIFTY-{exp}-{strike}-{right}",
                        "DISPLAY_NAME": f"BANKNIFTY {exp} {strike} {right}",
                        "SM_EXPIRY_DATE": exp, "LOT_SIZE": "35",
                        "SECURITY_ID": str(sec), "STRIKE_PRICE": str(strike),
                        "OPTION_TYPE": right, "UNDERLYING_SYMBOL": "BANKNIFTY",
                    })
                    sec += 1
        csv_path = Path(tmpdir.name) / "all_instrument 1.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        worker._bnf_resolver = master_file.OptionsContractResolver(
            underlying="BANKNIFTY",
            instrument_master_glob=str(Path(tmpdir.name) / "all_instrument *.csv"),
            log=logging.getLogger("test_bnf_mirror_real_resolver"),
        )
        # Give every synthetic BNF option a live LTP so whichever row the
        # resolver picks has a price in the shared cache.
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, int(row["SECURITY_ID"])): 500.0
            for row in rows
        })

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertTrue(worker._mirror_pos.active)
        self.assertTrue(worker._mirror_pos.symbol.startswith("BANKNIFTY-"))
        self.assertEqual(worker._mirror_pos.option_right, "CE")
        # NEVER rolled: the leg sits on the nearest expiry, not `far`.
        self.assertEqual(worker._mirror_pos.option_expiry, near)
        self.assertNotEqual(worker._mirror_pos.option_expiry, far)
        # Expiry week -> 4 steps ITM on BankNIFTY's 100-pt grid: ATM 57900 - 400.
        self.assertEqual(worker._mirror_pos.option_strike, 57500.0)


class TestLiveOrderRouting(unittest.TestCase):
    """
    Drives the single-leg take-trade methods with `live_trading=True` and a fake
    Shoonya client, asserting real orders are routed correctly AND that the paper
    bookkeeping is preserved. Only explicit zero-fill rejection falls back to
    paper; partial or unknown exposure freezes live entry.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        self.worker.contract_resolver = MagicMock()
        self.worker.contract_resolver.get_atm_option.return_value = {
            "security_id": 49081,
            "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": "NIFTY-22500-CE",
            "custom_symbol": "NIFTY 22500 CE",
            "strike": 22500.0,
            "option_type": "CE",
            "expiry_date": date.today() + timedelta(days=7),
            "days_to_expiry": 7,
            "lot_size": 50,
            "spot_reference": 22500.0,
            "atm_strike_rounded": 22500.0,
        }
        self.store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
             master_file.NIFTY_INDEX_SECURITY_ID): 22500.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 49081): 100.0,
        })

    def test_paper_mode_places_no_real_order(self):
        """Default (paper) worker never calls the Shoonya client."""
        fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", fake):
            self.assertFalse(self.worker.live_trading)
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertEqual(fake.calls, [])
        self.assertTrue(self.worker.pos.active)

    @staticmethod
    def _sides(fake):
        """(side, quantity) pairs in call order, ignoring the resolved symbol."""
        return [(side, qty) for (_sym, side, qty) in fake.calls]

    def test_live_entry_resolves_symbol_places_buy_and_records_position(self):
        fake = _FakeShoonya()
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(ok)
        # The contract was resolved to a Shoonya symbol (CE @ 22500) ...
        self.assertIn(("CE", 22500.0), [(ot, st) for (_u, ot, st) in fake.resolved])
        # ... and the order used that resolved symbol, BUY side, correct qty.
        self.assertEqual(len(fake.calls), 1)
        sym, side, qty = fake.calls[0]
        self.assertTrue(sym.startswith("SHOONYA-"))
        self.assertEqual((side, qty), ("BUY", 50 * self.worker.lots))
        # Paper bookkeeping is preserved in live mode.
        self.assertTrue(self.worker.pos.active)
        self.assertEqual(self.worker.pos.entry_trade_price, 100.0)

    def test_shutdown_request_blocks_entry_before_broker_submission(self):
        """The final execution lock rechecks lifecycle entry permission."""

        fake = _FakeShoonya()
        self.worker.live_trading = True
        self.worker.lifecycle.request_shutdown("Ctrl+C")

        with patch.object(master_file, "execution_client", fake):
            opened = self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
            )

        self.assertFalse(opened)
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(fake.calls, [])

    def test_live_exit_places_sell_and_realizes_pnl(self):
        fake = _FakeShoonya()
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
            self.store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 49081): 130.0})
            self.worker.exit_position("TEST_EXIT")
        self.assertIn(("SELL", 50 * self.worker.lots), self._sides(fake))
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.completed_trades, 1)
        self.assertAlmostEqual(
            self.worker.realized_pnl, (130.0 - 100.0) * (50 * self.worker.lots)
        )

    def test_entry_falls_back_to_paper_on_order_failure(self):
        """An explicit zero-fill rejection still records a paper fallback."""
        fake = _FakeShoonya(fail_on=lambda symbol, side: True)
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(ok)             # not skipped
        self.assertTrue(self.worker.pos.active)   # recorded as paper

    def test_partial_live_entry_freezes_and_never_becomes_paper(self):
        """A partial fill freezes every worker and starts broker reconciliation."""

        class ReconciliationFake(_FakeShoonya):
            def __init__(self):
                super().__init__(result_status=OrderStatus.PARTIAL)
                self.status_queries = []
                self.reconciliation_complete = threading.Event()

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=max(1, requested_quantity // 2),
                    remaining_quantity=requested_quantity - max(1, requested_quantity // 2),
                    status=OrderStatus.PARTIAL,
                    broker_state="PARTIAL",
                    reason="still partially filled",
                )

            def list_open_orders(self):
                return BrokerQueryResult.success(())

            def list_open_positions(self):
                self.reconciliation_complete.set()
                return BrokerQueryResult.success(())

        fake = ReconciliationFake()
        events = MagicMock()
        self.worker.live_trading = True
        self.worker.trade_event_queue = events
        second_worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store,
            stop_event=self.stop_event,
            broker=self.broker,
        )
        second_worker.contract_resolver = self.worker.contract_resolver
        second_worker.live_trading = True

        with patch.object(master_file, "execution_client", fake):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
            second_ok = second_worker.enter_position(
                direction="LONG", entry_underlying=22500.0
            )
            self.assertTrue(fake.reconciliation_complete.wait(1.0))

        self.assertFalse(ok)
        self.assertFalse(second_ok)
        self.assertFalse(self.worker.pos.active)
        self.assertTrue(self.worker._live_execution_frozen)
        self.assertEqual(len(fake.calls), 1)
        indeterminate = [
            call.args[0]
            for call in events.put_nowait.call_args_list
            if call.args[0].get("action") == "INDETERMINATE_EXPOSURE"
        ]
        self.assertEqual(len(indeterminate), 1)
        self.assertEqual(indeterminate[0]["status"], "PARTIAL")
        self.assertEqual(fake.status_queries, [("ORD-1", 50 * self.worker.lots)])
        frozen, reason = self.store.execution_safety.entry_freeze_snapshot()
        self.assertTrue(frozen)
        self.assertEqual(reason, "simulated partial outcome")

    def test_terminal_partial_entry_retries_only_the_unfinished_quantity(self):
        """A cancelled partial fill may continue, but only for the exact remainder."""

        class PartialThenFillFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if len(self.calls) == 1:
                    return OrderResult(
                        order_id="ENTRY-1",
                        requested_quantity=quantity,
                        filled_quantity=20,
                        remaining_quantity=quantity - 20,
                        status=OrderStatus.PARTIAL,
                        broker_state="OPEN",
                        reason="entry still working",
                    )
                return OrderResult(
                    order_id="ENTRY-2",
                    requested_quantity=quantity,
                    filled_quantity=quantity,
                    remaining_quantity=0,
                    status=OrderStatus.FILLED,
                    broker_state="COMPLETE",
                    reason="remainder filled",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=20,
                    remaining_quantity=requested_quantity - 20,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial entry",
                )

        fake = PartialThenFillFake()
        self.worker.live_trading = True
        leg = self._leg("CE", 22500.0, 50, "NIFTY-22500-CE")

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            first = self.worker._place_real_leg("BUY", leg, opens_exposure=True)
            state = leg["live_leg"]
            second = self.worker._place_real_leg("BUY", leg, opens_exposure=True)

        self.assertEqual(first.status, OrderStatus.PARTIAL)
        self.assertEqual(second.status, OrderStatus.FILLED)
        self.assertEqual(fake.status_queries, [("ENTRY-1", 50)])
        self.assertEqual(self._sides(fake), [("BUY", 50), ("BUY", 30)])
        state = self.store.execution_ledger.get(state.exposure_id)
        self.assertEqual(state.confirmed_live_quantity, 50)
        self.assertTrue(state.entry_complete)
        self.assertEqual(len(set(fake.order_tags)), 2)

    def test_terminal_partial_entry_is_force_closed_at_cutoff_without_new_signal(self):
        """A partial entry must retain a shutdown owner even when its signal vanishes."""

        class TerminalPartialThenCloseFake(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if side == "BUY":
                    filled = 20
                    status = OrderStatus.PARTIAL
                    broker_state = "CANCELLED"
                else:
                    filled = quantity
                    status = OrderStatus.FILLED
                    broker_state = "COMPLETE"
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted cutoff recovery",
                )

        fake = TerminalPartialThenCloseFake()
        self.worker.live_trading = True
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.assertFalse(
                self.worker.enter_position("LONG", entry_underlying=22500.0)
            )
            self.assertFalse(self.worker.pos.active)
            self.assertEqual(len(self.worker._orphan_live_legs), 1)
            self.worker.handle_square_off_and_stop()

        self.assertEqual(self._sides(fake), [("BUY", 50), ("SELL", 20)])
        self.assertEqual(self.worker._orphan_live_legs, [])
        self.assertEqual(self.store.execution_ledger.active_states(), ())

    def test_rebuilt_entry_uses_original_ledger_target_when_sizing_changes(self):
        """A later smaller signal cannot shrink bookkeeping for an older live leg."""

        class PartialThenFillFake(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                first = len(self.calls) == 1
                filled = 20 if first else quantity
                return OrderResult(
                    order_id=f"ENTRY-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=OrderStatus.PARTIAL if first else OrderStatus.FILLED,
                    broker_state="CANCELLED" if first else "COMPLETE",
                    reason="scripted target normalization",
                )

        fake = PartialThenFillFake()
        self.worker.live_trading = True
        self.worker.lots = 5
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.assertFalse(
                self.worker.enter_position("LONG", entry_underlying=22500.0)
            )
            self.worker.lots = 1
            self.assertTrue(
                self.worker.enter_position("LONG", entry_underlying=22500.0)
            )

        self.assertEqual(self._sides(fake), [("BUY", 250), ("BUY", 230)])
        self.assertEqual(self.worker.pos.live_leg.spec.target_quantity, 250)
        self.assertEqual(self.worker.pos.quantity, 250)
        self.assertEqual(self.worker._orphan_live_legs, [])

    def test_terminal_partial_close_retries_only_confirmed_remaining_exposure(self):
        """A partial close subtracts fills and never re-sends the original quantity."""

        class EntryThenPartialCloseFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if side == "BUY":
                    filled = quantity
                    status = OrderStatus.FILLED
                    state = "COMPLETE"
                elif len([call for call in self.calls if call[1] == "SELL"]) == 1:
                    filled = 12
                    status = OrderStatus.PARTIAL
                    state = "OPEN"
                else:
                    filled = quantity
                    status = OrderStatus.FILLED
                    state = "COMPLETE"
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=state,
                    reason="simulated quantity-aware close",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=12,
                    remaining_quantity=requested_quantity - 12,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial close",
                )

        fake = EntryThenPartialCloseFake()
        self.worker.live_trading = True
        entry_leg = self._leg("CE", 22500.0, 50, "NIFTY-22500-CE")

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.worker._place_real_leg("BUY", entry_leg, opens_exposure=True)
            state = entry_leg["live_leg"]
            close_leg = dict(entry_leg)
            close_leg["live_leg"] = state
            first = self.worker._place_real_leg("SELL", close_leg, opens_exposure=False)
            second = self.worker._place_real_leg("SELL", close_leg, opens_exposure=False)

        self.assertEqual(first.status, OrderStatus.PARTIAL)
        self.assertEqual(second.status, OrderStatus.FILLED)
        self.assertEqual(fake.status_queries, [("ORDER-2", 50)])
        self.assertEqual(
            self._sides(fake),
            [("BUY", 50), ("SELL", 50), ("SELL", 38)],
        )
        state = self.store.execution_ledger.get(state.exposure_id)
        self.assertEqual(state.confirmed_live_quantity, 0)
        self.assertTrue(state.broker_confirmed_flat)

    def test_public_single_leg_flow_retains_quantity_through_entry_and_close(self):
        """Strategy-owned state survives rebuilt leg dictionaries and partial retries."""

        class ScriptedQuantityFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                call_number = len(self.calls)
                scripted = {
                    1: ("ENTRY-1", 20, OrderStatus.PARTIAL, "OPEN"),
                    2: ("ENTRY-2", quantity, OrderStatus.FILLED, "COMPLETE"),
                    3: ("EXIT-1", 12, OrderStatus.PARTIAL, "OPEN"),
                    4: ("EXIT-2", quantity, OrderStatus.FILLED, "COMPLETE"),
                }
                order_id, filled, status, broker_state = scripted[call_number]
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason=f"scripted call {call_number}",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                filled = 20 if order_id == "ENTRY-1" else 12
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=filled,
                    remaining_quantity=requested_quantity - filled,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal scripted partial",
                )

        fake = ScriptedQuantityFake()
        self.worker.live_trading = True
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.assertFalse(
                self.worker.enter_position("LONG", entry_underlying=22500.0)
            )
            pending = self.store.execution_ledger.active_states()
            self.assertEqual(len(pending), 1)
            exposure_id = pending[0].exposure_id
            self.assertEqual(pending[0].confirmed_live_quantity, 20)

            self.assertTrue(
                self.worker.enter_position("LONG", entry_underlying=22500.0)
            )
            self.assertTrue(self.worker.pos.active)
            self.assertEqual(self.worker.pos.live_leg.exposure_id, exposure_id)
            self.assertEqual(self.worker.pos.live_leg.confirmed_live_quantity, 50)

            self.worker.exit_position("SCRIPTED_PARTIAL_CLOSE")
            self.assertTrue(self.worker.pos.active)
            self.assertEqual(self.worker.pos.live_leg.confirmed_live_quantity, 38)

            self.worker.exit_position("SCRIPTED_CLOSE_RETRY")

        self.assertFalse(self.worker.pos.active)
        final_state = self.store.execution_ledger.get(exposure_id)
        self.assertTrue(final_state.broker_confirmed_flat)
        self.assertEqual(
            self._sides(fake),
            [("BUY", 50), ("BUY", 30), ("SELL", 50), ("SELL", 38)],
        )
        self.assertEqual(
            fake.status_queries,
            [("ENTRY-1", 50), ("EXIT-1", 50)],
        )

    def test_concurrent_worker_cannot_queue_past_shared_entry_freeze(self):
        """A queued entry must recheck the shared gate after ambiguity is known."""

        class RaceFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.first_started = threading.Event()
                self.release_first = threading.Event()
                self.second_submitted = threading.Event()
                self._calls_lock = threading.Lock()

            def place_market_order(self, symbol, side, quantity, **kwargs):
                with self._calls_lock:
                    call_number = len(self.calls) + 1
                    self.calls.append((symbol, side, quantity))
                if call_number == 1:
                    self.first_started.set()
                    self.release_first.wait(1.0)
                    status = OrderStatus.PARTIAL
                    filled = max(1, int(quantity) // 2)
                else:
                    self.second_submitted.set()
                    status = OrderStatus.FILLED
                    filled = int(quantity)
                return OrderResult(
                    order_id=f"RACE-{call_number}",
                    requested_quantity=int(quantity),
                    filled_quantity=filled,
                    remaining_quantity=int(quantity) - filled,
                    status=status,
                    broker_state=status.value,
                    reason=f"race {status.value.lower()}",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                filled = max(1, requested_quantity // 2)
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=filled,
                    remaining_quantity=requested_quantity - filled,
                    status=OrderStatus.PARTIAL,
                    broker_state="PARTIAL",
                    reason="still partial",
                )

            def list_open_orders(self):
                return BrokerQueryResult.success(())

            def list_open_positions(self):
                return BrokerQueryResult.success(())

        second_worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store,
            stop_event=self.stop_event,
            broker=self.broker,
        )
        second_worker.contract_resolver = self.worker.contract_resolver
        self.worker.live_trading = True
        second_worker.live_trading = True
        fake = RaceFake()
        results = {}

        def enter(name, worker):
            results[name] = worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
            )

        with patch.object(master_file, "execution_client", fake):
            first = threading.Thread(target=enter, args=("first", self.worker))
            second = threading.Thread(target=enter, args=("second", second_worker))
            first.start()
            self.assertTrue(fake.first_started.wait(0.5))
            second.start()
            try:
                self.assertFalse(fake.second_submitted.wait(0.1))
            finally:
                fake.release_first.set()
                first.join(timeout=1)
                second.join(timeout=1)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(results, {"first": False, "second": False})
        self.assertEqual(len(fake.calls), 1)
        self.assertFalse(self.worker.pos.active)
        self.assertFalse(second_worker.pos.active)

    def test_shutdown_after_attempt_staging_aborts_entry_before_broker_submission(self):
        """The final broker boundary must recheck a concurrently requested stop."""

        fake = _FakeShoonya()
        self.worker.live_trading = True
        attempt_staged = threading.Event()
        release_attempt = threading.Event()
        original_start_attempt = self.store.execution_ledger.start_attempt

        def stage_then_pause(*args, **kwargs):
            handle = original_start_attempt(*args, **kwargs)
            attempt_staged.set()
            release_attempt.wait(1.0)
            return handle

        result = {}

        def enter():
            result["entered"] = self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
            )

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(
                self.store.execution_ledger,
                "start_attempt",
                side_effect=stage_then_pause,
            ),
        ):
            thread = threading.Thread(target=enter)
            thread.start()
            self.assertTrue(attempt_staged.wait(0.5))
            self.worker.request_worker_shutdown("TEST_SHUTDOWN_RACE")
            release_attempt.set()
            thread.join(timeout=1.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(result, {"entered": False})
        self.assertEqual(fake.calls, [])
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.store.execution_ledger.active_states(), ())

    def test_worker_shutdown_blocks_only_its_own_entries(self):
        """One strategy's shutdown must not freeze the shared account gate.

        A paper strategy's max-loss stop (or the earliest 15:15 square-off)
        blocks new entries for THAT worker through its own lifecycle gate; the
        other live strategies keep trading. The shared freeze stays reserved
        for genuinely account-wide conditions (indeterminate exposure, a
        failed startup audit).
        """

        self.worker.live_trading = True
        self.worker.request_worker_shutdown("MAX_LOSS_BREACH")

        # The shared account-wide gate is untouched...
        frozen, _reason = self.store.execution_safety.entry_freeze_snapshot()
        self.assertFalse(frozen)

        # ...but this worker's own entries are refused at the order boundary.
        fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", fake):
            entered = self.worker.enter_position(
                direction="LONG",
                entry_underlying=22500.0,
            )
        self.assertFalse(entered)
        self.assertEqual(fake.calls, [])
        self.assertFalse(self.worker.pos.active)

    def test_live_exit_still_reduces_after_entry_gate_is_disabled(self):
        """Turning off future entries must never suppress a known live close."""

        fake = _FakeShoonya()
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            self.assertTrue(
                self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
            )
            self.worker.live_trading = False
            self.worker.exit_position("LIVE_GATE_DISABLED")

        self.assertEqual(
            self._sides(fake),
            [("BUY", 50 * self.worker.lots), ("SELL", 50 * self.worker.lots)],
        )
        self.assertFalse(self.worker.pos.active)

    def test_failed_live_exit_after_gate_disable_keeps_position_open(self):
        """A disabled entry gate must not let a rejected close erase exposure."""

        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            self.assertTrue(
                self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
            )
        self.worker.live_trading = False
        reject_exit = _FakeShoonya(fail_on=lambda _symbol, side: side == "SELL")

        with patch.object(master_file, "execution_client", reject_exit):
            self.worker.exit_position("LIVE_GATE_DISABLED")

        self.assertEqual(self._sides(reject_exit), [("SELL", 50 * self.worker.lots)])
        self.assertTrue(self.worker.pos.active)
        self.assertEqual(self.worker.completed_trades, 0)

    def test_unknown_or_legacy_truthy_result_freezes_without_paper_fallback(self):
        """Response loss and old truthy payloads both fail closed as UNKNOWN."""

        class LegacyTruthyClient(_FakeShoonya):
            def place_market_order(self, *args, **kwargs):
                self.calls.append((kwargs["symbol"], kwargs["side"], kwargs["quantity"]))
                return {"stat": "Ok", "norenordno": "LEGACY"}

        for fake in (
            _FakeShoonya(result_status=OrderStatus.UNKNOWN),
            LegacyTruthyClient(),
        ):
            with self.subTest(fake=type(fake).__name__):
                worker = master_file.AtmSingleLegStrategyWorker(
                    store=self.store,
                    stop_event=self.stop_event,
                    broker=self.broker,
                )
                worker.contract_resolver = self.worker.contract_resolver
                worker.live_trading = True
                with patch.object(master_file, "execution_client", fake):
                    ok = worker.enter_position(
                        direction="LONG",
                        entry_underlying=22500.0,
                    )
                self.assertFalse(ok)
                self.assertFalse(worker.pos.active)
                self.assertTrue(worker._live_execution_frozen)

    def test_entry_falls_back_to_paper_on_symbol_resolution_miss(self):
        """If the Shoonya symbol can't be resolved, no order is sent; paper fallback."""
        fake = _FakeShoonya(resolve_returns="")  # scrip-master miss
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(ok)
        self.assertEqual(fake.calls, [])          # never attempted an order
        self.assertTrue(self.worker.pos.active)   # recorded as paper

    def _carried_symbol(self):
        """The broker symbol the fake resolves this worker's ATM contract to."""
        return f"SHOONYA-{master_file.UNDERLYING}-22500-CE"

    def test_entry_on_a_declared_carried_contract_sends_no_order(self):
        """ADR-0023: the runner never opens exposure on the very contract of a
        carried leg the account audit excused. Nothing is sent; this one trade
        falls back to paper, exactly like an unresolvable symbol."""
        fake = _FakeShoonya()
        self.worker.live_trading = True
        self.store.declared_carried_symbols = frozenset({self._carried_symbol()})
        with patch.object(master_file, "execution_client", fake):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(ok)
        self.assertEqual(fake.calls, [])          # never attempted an order
        self.assertTrue(self.worker.pos.active)   # recorded as paper
        # A refusal is not an ambiguous order: nothing is frozen.
        self.assertFalse(self.worker._live_execution_frozen)
        self.assertFalse(self.store.execution_safety.entry_freeze_snapshot()[0])

    def test_other_worker_live_entry_on_btst_contract_falls_back_to_paper(self):
        """BTST's own overnight-book legs (excused by the audit) feed the same
        collision guard: another worker's live entry on that contract sends
        nothing and is recorded as paper. There is no exemption to test for
        BTST itself -- the guard only ever refuses OPENING orders."""
        from Dependencies.broker_contract import OpenPosition

        symbol = self._carried_symbol()
        self.store.overnight_declared_legs = {(symbol, "NRML"): 75}
        books = TestDeclaredCarriedLegs._Books([OpenPosition(symbol, 75, "NRML")])
        with (
            patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False),
            patch.object(master_file, "LIVE_PRODUCT_TYPE", "INTRADAY"),
        ):
            audit = master_file._audit_live_account(books, self.store)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertEqual(self.store.declared_carried_symbols, frozenset({symbol}))
        fake = _FakeShoonya()
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(ok)
        self.assertEqual(fake.calls, [])          # never attempted an order
        self.assertTrue(self.worker.pos.active)   # recorded as paper

    def test_a_declared_carried_leg_on_another_contract_does_not_block_the_entry(self):
        fake = _FakeShoonya()
        self.worker.live_trading = True
        self.store.declared_carried_symbols = frozenset({"SHOONYA-NIFTY-23000-PE"})
        with patch.object(master_file, "execution_client", fake):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(ok)
        self.assertEqual(self._sides(fake), [("BUY", 50 * self.worker.lots)])

    def test_a_live_exit_is_never_refused_by_the_carried_leg_guard(self):
        """The guard stops NEW exposure only. A live position the runner already
        holds must stay closable even if its contract is declared afterwards."""
        fake = _FakeShoonya()
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
            self.store.declared_carried_symbols = frozenset({self._carried_symbol()})
            self.worker.exit_position("TEST_EXIT")
        self.assertEqual(
            self._sides(fake),
            [("BUY", 50 * self.worker.lots), ("SELL", 50 * self.worker.lots)],
        )
        self.assertFalse(self.worker.pos.active)

    def test_failed_live_exit_keeps_position_open(self):
        """A failed/unconfirmed LIVE exit must NOT flatten - the real position is
        still open, so we keep it active for retry rather than going flat."""
        ok_fake = _FakeShoonya()
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", ok_fake):
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(self.worker.pos.active)
        fail_fake = _FakeShoonya(fail_on=lambda symbol, side: True)
        with patch.object(master_file, "execution_client", fail_fake):
            self.worker.exit_position("TEST_EXIT")
        self.assertTrue(self.worker.pos.active)            # kept OPEN for retry
        self.assertEqual(self.worker.completed_trades, 0)  # not booked as completed

    def test_unknown_live_exit_is_not_resubmitted_before_reconciliation(self):
        """Response loss on an exit must not trigger a duplicate full-size SELL."""

        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        unknown = _FakeShoonya(result_status=OrderStatus.UNKNOWN)

        with patch.object(master_file, "execution_client", unknown):
            self.worker.exit_position("TEST_EXIT")
            self.worker.exit_position("TEST_EXIT_RETRY")

        self.assertTrue(self.worker.pos.active)
        self.assertEqual(self._sides(unknown), [("SELL", 50 * self.worker.lots)])

    def test_heikin_reversal_waits_for_confirmed_flat_exit(self):
        """A rejected reversal SELL must not be followed by an opposite BUY."""

        worker = master_file.HeikinAshiStrategyWorker(
            store=self.store,
            stop_event=self.stop_event,
            broker=self.broker,
        )
        worker.contract_resolver = self.worker.contract_resolver
        worker.live_trading = True
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            self.assertTrue(
                worker.enter_position(direction="LONG", entry_underlying=22500.0)
            )

        worker.signal_engine = MagicMock()
        worker.signal_engine.evaluate_candle.return_value = MagicMock(
            action="REVERSE_TO_SHORT",
            exit_reason="REVERSAL_TO_SHORT",
            entry_underlying=22500.0,
        )
        reject_exit = _FakeShoonya(
            fail_on=lambda _symbol, side: side == "SELL"
        )
        with patch.object(master_file, "execution_client", reject_exit):
            worker.process_strategy_frame(pd.DataFrame({"close": [22500.0]}))

        self.assertTrue(worker.pos.active)
        self.assertEqual(self._sides(reject_exit), [("SELL", 50 * worker.lots)])

    def test_heikin_reversal_retries_close_remainder_before_opposite_entry(self):
        """A partial reversal closes exactly the remainder before opening opposite."""

        worker = master_file.HeikinAshiStrategyWorker(
            store=self.store,
            stop_event=self.stop_event,
            broker=self.broker,
        )
        worker.contract_resolver = self.worker.contract_resolver
        worker.live_trading = True
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            self.assertTrue(worker.enter_position("LONG", 22500.0))
        old_exposure_id = worker.pos.live_leg.exposure_id

        class PartialReversalFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                call_number = len(self.calls)
                filled = 20 if call_number == 1 else quantity
                status = OrderStatus.PARTIAL if call_number == 1 else OrderStatus.FILLED
                return OrderResult(
                    order_id=f"REV-{call_number}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state="OPEN" if call_number == 1 else "COMPLETE",
                    reason=f"reversal call {call_number}",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=20,
                    remaining_quantity=requested_quantity - 20,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial reversal close",
                )

            def list_open_orders(self):
                return BrokerQueryResult.success(())

            def list_open_positions(self):
                return BrokerQueryResult.success(())

            def recover_after_reconciliation(self):
                return True

        worker.signal_engine = MagicMock()
        worker.signal_engine.evaluate_candle.return_value = MagicMock(
            action="REVERSE_TO_SHORT",
            exit_reason="REVERSAL_TO_SHORT",
            entry_underlying=22500.0,
        )
        fake = PartialReversalFake()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            worker.process_strategy_frame(pd.DataFrame({"close": [22500.0]}))
            self.assertTrue(worker.pos.active)
            self.assertEqual(worker.pos.direction, "LONG")
            self.assertEqual(worker.pos.live_leg.confirmed_live_quantity, 30)
            worker.signal_engine.consume_short_setup.assert_not_called()

            worker.process_strategy_frame(pd.DataFrame({"close": [22500.0]}))

        self.assertEqual(
            self._sides(fake),
            [("SELL", 50), ("SELL", 30), ("BUY", 50)],
        )
        self.assertTrue(
            self.store.execution_ledger.get(old_exposure_id).broker_confirmed_flat
        )
        self.assertTrue(worker.pos.active)
        self.assertEqual(worker.pos.direction, "SHORT")
        worker.signal_engine.consume_short_setup.assert_called_once()

    def test_paper_exit_always_flattens(self):
        """Paper mode (or live success) still flattens normally."""
        self.worker.live_trading = False
        self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.worker.exit_position("TEST_EXIT")
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.completed_trades, 1)

    def test_missing_client_falls_back_to_paper(self):
        """live_trading True but client is None -> paper fallback, no crash."""
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", None):
            ok = self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(ok)
        self.assertTrue(self.worker.pos.active)

    def test_paper_fallback_entry_then_exit_sends_no_real_order_but_flattens(self):
        """P1 (single-leg sibling of PR #42 / HEDGE-001): a LIVE worker whose ENTRY
        fell back to paper (rejected order / symbol-master miss) opened no real leg,
        so its exit must NOT send a real SELL -- that would be a naked short of an
        option we never bought at the broker. The exit still flattens the paper
        books (the position is not a real one to keep open for retry)."""
        # Entry rejected at the broker -> position recorded as paper (no live leg).
        reject_fake = _FakeShoonya(fail_on=lambda symbol, side: True)
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", reject_fake):
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.assertTrue(self.worker.pos.active)             # tracked as paper
        self.assertFalse(self.worker.pos.live_legs_open)    # but no real leg opened

        # A fresh client for the exit must receive ZERO orders...
        exit_fake = _FakeShoonya()
        self.store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 49081): 130.0})
        with patch.object(master_file, "execution_client", exit_fake):
            self.worker.exit_position("TEST_EXIT")
        self.assertEqual(exit_fake.calls, [])               # no phantom naked short
        self.assertFalse(self.worker.pos.active)            # ...yet books flattened
        self.assertEqual(self.worker.completed_trades, 1)

    def test_confirmed_live_entry_marks_legs_open_and_exit_sells(self):
        """The invariant's other side (non-regression): a confirmed live entry marks
        live_legs_open True and its exit DOES send the real SELL."""
        fake = _FakeShoonya()
        self.worker.live_trading = True
        with patch.object(master_file, "execution_client", fake):
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
            self.assertTrue(self.worker.pos.live_legs_open)
            self.store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 49081): 130.0})
            self.worker.exit_position("TEST_EXIT")
        self.assertIn(("SELL", 50 * self.worker.lots), self._sides(fake))
        self.assertFalse(self.worker.pos.active)

    def test_paper_fallback_single_leg_exit_is_tagged_paper_fallback(self):
        """Codex on PR #47: a paper-fallback single-leg exit sends no broker order,
        so its EXIT event must read PAPER_FALLBACK, not LIVE."""
        self.worker.live_trading = True
        events = MagicMock()
        self.worker.trade_event_queue = events
        with patch.object(master_file, "execution_client", _FakeShoonya(fail_on=lambda s, side: True)):
            self.worker.enter_position(direction="LONG", entry_underlying=22500.0)
        self.store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 49081): 130.0})
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            self.worker.exit_position("TEST_EXIT")
        exit_modes = [c.args[0].get("mode") for c in events.put_nowait.call_args_list
                      if c.args[0].get("action") == "EXIT"]
        self.assertEqual(exit_modes, ["PAPER_FALLBACK"])

    # --- Hedged helpers: leg dicts as built by the call sites. ---
    def _leg(self, option_type, strike, qty, dhan):
        return {"option_type": option_type, "strike": strike,
                "expiry": date.today() + timedelta(days=2), "quantity": qty,
                "dhan_symbol": dhan}

    def test_hedged_entry_buys_hedge_then_sells_main(self):
        """Hedged entry order: BUY hedge first, then SELL main."""
        fake = _FakeShoonya()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")
        with patch.object(master_file, "execution_client", fake):
            result = self.worker._place_real_hedged_entry(main_leg, hedge_leg)
        self.assertEqual(result.status, OrderStatus.FILLED)
        self.assertEqual(self._sides(fake), [("BUY", 25), ("SELL", 50)])
        self.assertTrue(main_leg["live_leg"].entry_complete)
        self.assertTrue(hedge_leg["live_leg"].entry_complete)
        self.assertEqual(main_leg["live_leg"].spec.role, "M")
        self.assertEqual(hedge_leg["live_leg"].spec.role, "H")
        self.assertEqual(
            main_leg["live_leg"].spec.correlation_id,
            hedge_leg["live_leg"].spec.correlation_id,
        )

    def test_completed_partial_hedge_can_authorize_its_main_companion(self):
        """A resolved role H retry may finish the planned role M basket leg."""

        class PartialHedgeThenFillFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                first = len(self.calls) == 1
                filled = 10 if first else quantity
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=OrderStatus.PARTIAL if first else OrderStatus.FILLED,
                    broker_state="OPEN" if first else "COMPLETE",
                    reason="scripted companion authorization",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=10,
                    remaining_quantity=requested_quantity - 10,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal first hedge partial",
                )

        fake = PartialHedgeThenFillFake()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            first = self.worker._place_real_hedged_entry(main_leg, hedge_leg)
            second = self.worker._place_real_hedged_entry(main_leg, hedge_leg)

        self.assertEqual(first.status, OrderStatus.PARTIAL)
        self.assertEqual(second.status, OrderStatus.FILLED)
        self.assertEqual(
            self._sides(fake),
            [("BUY", 25), ("BUY", 15), ("SELL", 50)],
        )
        self.assertTrue(main_leg["live_leg"].entry_complete)
        self.assertTrue(hedge_leg["live_leg"].entry_complete)
        self.assertEqual(self.worker._orphan_live_legs, [])

    def test_companion_exception_cannot_bypass_another_baskets_freeze(self):
        """Freeze attribution, not merely terminality, controls companion orders."""

        class CrossBasketFake(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                is_other_partial = "22500" in symbol
                filled = 20 if is_other_partial else quantity
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=OrderStatus.PARTIAL if is_other_partial else OrderStatus.FILLED,
                    broker_state="CANCELLED" if is_other_partial else "COMPLETE",
                    reason="scripted cross-basket freeze",
                )

        other = master_file.AtmSingleLegStrategyWorker(
            store=self.store,
            stop_event=self.stop_event,
            broker=self.broker,
        )
        self.worker.live_trading = True
        other.live_trading = True
        anchor = self._leg("PE", 21000.0, 25, "HEDGE")
        anchor.update({"role": "H", "correlation_id": "BASKET01"})
        other_leg = self._leg("CE", 22500.0, 50, "OTHER")
        other_leg.update({"role": "N", "correlation_id": "OTHER001"})
        companion = self._leg("PE", 22000.0, 50, "MAIN")
        companion.update({"role": "M", "correlation_id": "BASKET01"})
        fake = CrossBasketFake()

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
            patch.object(other, "_start_execution_reconciliation"),
        ):
            self.assertEqual(
                self.worker._place_real_leg("BUY", anchor, opens_exposure=True).status,
                OrderStatus.FILLED,
            )
            self.assertEqual(
                other._place_real_leg("BUY", other_leg, opens_exposure=True).status,
                OrderStatus.PARTIAL,
            )
            result = self.worker._place_real_leg(
                "SELL",
                companion,
                opens_exposure=True,
            )

        self.assertEqual(result.status, OrderStatus.UNKNOWN)
        self.assertEqual(
            self._sides(fake),
            [("BUY", 25), ("BUY", 50)],
        )
        self.assertNotIn("live_leg", companion)

    def test_hedged_entry_partial_main_keeps_protective_hedge(self):
        """A partially opened short keeps its confirmed protective long hedge."""

        fake = _FakeShoonya(
            result_status=lambda symbol, side: (
                OrderStatus.PARTIAL
                if side == "SELL" and "22000" in symbol
                else OrderStatus.FILLED
            )
        )
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")
        with patch.object(master_file, "execution_client", fake):
            result = self.worker._place_real_hedged_entry(main_leg, hedge_leg)
        self.assertEqual(result.status, OrderStatus.PARTIAL)
        self.assertTrue(self.worker._live_execution_frozen)
        # Do not unwind protection while an unknown amount of the short is live.
        self.assertEqual(self._sides(fake), [("BUY", 25), ("SELL", 50)])

    def test_hedged_entry_retries_only_terminal_partial_main_remainder(self):
        """A full hedge is never rebought while the short finishes its remainder."""

        class TerminalPartialMainFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                main_calls = [call for call in self.calls if call[1] == "SELL"]
                if side == "SELL" and len(main_calls) == 1:
                    filled, status, broker_state = 20, OrderStatus.PARTIAL, "OPEN"
                else:
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted asymmetric hedge entry",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=20,
                    remaining_quantity=requested_quantity - 20,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial main",
                )

        fake = TerminalPartialMainFake()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            first = self.worker._place_real_hedged_entry(main_leg, hedge_leg)
            second = self.worker._place_real_hedged_entry(main_leg, hedge_leg)

        self.assertEqual(first.status, OrderStatus.PARTIAL)
        self.assertEqual(second.status, OrderStatus.FILLED)
        self.assertEqual(self._sides(fake), [("BUY", 25), ("SELL", 50), ("SELL", 30)])
        self.assertEqual(fake.status_queries, [("ORDER-2", 50)])
        self.assertTrue(main_leg["live_leg"].entry_complete)
        self.assertEqual(main_leg["live_leg"].confirmed_live_quantity, 50)
        self.assertEqual(hedge_leg["live_leg"].confirmed_live_quantity, 25)

    def test_rejected_main_remainder_cannot_become_paper_fallback(self):
        """A later zero-fill reject cannot hide the short quantity filled earlier."""

        class PartialThenRejectFake(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                main_calls = [call for call in self.calls if call[1] == "SELL"]
                if side == "SELL" and len(main_calls) == 1:
                    filled, status, broker_state = 20, OrderStatus.PARTIAL, "OPEN"
                elif side == "SELL":
                    filled, status, broker_state = 0, OrderStatus.REJECTED, "REJECTED"
                else:
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted main remainder rejection",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=20,
                    remaining_quantity=requested_quantity - 20,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal initial partial",
                )

        fake = PartialThenRejectFake()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.worker._place_real_hedged_entry(main_leg, hedge_leg)
            result = self.worker._place_real_hedged_entry(main_leg, hedge_leg)

        self.assertNotEqual(result.status, OrderStatus.REJECTED)
        self.assertFalse(self.worker._entry_outcome_allows_position(result))
        self.assertEqual(self._sides(fake), [("BUY", 25), ("SELL", 50), ("SELL", 30)])
        self.assertEqual(main_leg["live_leg"].confirmed_live_quantity, 20)
        self.assertEqual(hedge_leg["live_leg"].confirmed_live_quantity, 25)

    def test_rejected_hedge_remainder_cannot_become_paper_fallback(self):
        """A later reject cannot erase a protective hedge's earlier partial fill."""

        class PartialThenRejectHedgeFake(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if len(self.calls) == 1:
                    filled, status, broker_state = 10, OrderStatus.PARTIAL, "OPEN"
                else:
                    filled, status, broker_state = 0, OrderStatus.REJECTED, "REJECTED"
                return OrderResult(
                    order_id=f"HEDGE-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted hedge remainder rejection",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=10,
                    remaining_quantity=requested_quantity - 10,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal initial hedge partial",
                )

        fake = PartialThenRejectHedgeFake()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.worker._place_real_hedged_entry(main_leg, hedge_leg)
            result = self.worker._place_real_hedged_entry(main_leg, hedge_leg)

        self.assertNotEqual(result.status, OrderStatus.REJECTED)
        self.assertFalse(self.worker._entry_outcome_allows_position(result))
        self.assertEqual(self._sides(fake), [("BUY", 25), ("BUY", 15)])
        self.assertEqual(hedge_leg["live_leg"].confirmed_live_quantity, 10)
        self.assertNotIn("live_leg", main_leg)

    def test_hedged_entry_rejected_main_unwinds_hedge(self):
        """A known zero-fill main rejection safely unwinds the filled hedge."""

        fake = _FakeShoonya(
            fail_on=lambda symbol, side: side == "SELL" and "22000" in symbol
        )
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")
        with patch.object(master_file, "execution_client", fake):
            result = self.worker._place_real_hedged_entry(main_leg, hedge_leg)
        self.assertEqual(result.status, OrderStatus.REJECTED)
        # BUY hedge (filled) -> SELL main (rejected) -> SELL hedge (filled unwind).
        self.assertEqual(self._sides(fake), [("BUY", 25), ("SELL", 50), ("SELL", 25)])

    def test_hedged_entry_missing_main_symbol_unwinds_hedge(self):
        """A locally unsubmitted main leg must not strand the filled hedge."""

        class MissingMainSymbolFake(_FakeShoonya):
            def resolve_option_symbol(
                self, underlying, expiry, option_type, strike, exchange_segment="NFO"
            ):
                self.resolved.append((underlying, option_type, float(strike)))
                if float(strike) == 22000.0:
                    return ""
                return f"SHOONYA-{underlying}-{int(strike)}-{option_type}"

        fake = MissingMainSymbolFake()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")

        with patch.object(master_file, "execution_client", fake):
            result = self.worker._place_real_hedged_entry(main_leg, hedge_leg)

        self.assertEqual(result.status, OrderStatus.REJECTED)
        self.assertEqual(self._sides(fake), [("BUY", 25), ("SELL", 25)])
        self.assertTrue(hedge_leg["live_leg"].broker_confirmed_flat)
        self.assertEqual(self.worker._orphan_live_legs, [])

    def test_hedged_exit_buys_main_sells_hedge(self):
        """Hedged exit: BUY-to-close main, SELL-to-close hedge (real legs open)."""
        fake = _FakeShoonya()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")
        with patch.object(master_file, "execution_client", fake):
            self.worker._place_real_hedged_entry(main_leg, hedge_leg)
            fake.calls.clear()
            result = self.worker._place_real_hedged_exit(main_leg, hedge_leg)
        self.assertEqual(result.status, OrderStatus.FILLED)
        self.assertEqual(self._sides(fake), [("BUY", 50), ("SELL", 25)])
        self.assertTrue(main_leg["live_leg"].broker_confirmed_flat)
        self.assertTrue(hedge_leg["live_leg"].broker_confirmed_flat)

    def test_hedged_exit_partial_hedge_does_not_rebuy_closed_main(self):
        """A terminal partial hedge retries its remainder without rebuying main."""

        class PartialHedgeExitFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []
                self.exit_started = False

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if self.exit_started and side == "SELL" and quantity == 25:
                    filled, status, broker_state = 10, OrderStatus.PARTIAL, "OPEN"
                else:
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted asymmetric hedge exit",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=10,
                    remaining_quantity=requested_quantity - 10,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial hedge close",
                )

        fake = PartialHedgeExitFake()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.worker._place_real_hedged_entry(main_leg, hedge_leg)
            fake.calls.clear()
            fake.exit_started = True
            first = self.worker._place_real_hedged_exit(main_leg, hedge_leg)
            second = self.worker._place_real_hedged_exit(main_leg, hedge_leg)

        self.assertEqual(first.status, OrderStatus.PARTIAL)
        self.assertEqual(second.status, OrderStatus.FILLED)
        self.assertEqual(self._sides(fake), [("BUY", 50), ("SELL", 25), ("SELL", 15)])
        self.assertEqual(fake.status_queries, [("ORDER-2", 25)])
        self.assertTrue(main_leg["live_leg"].broker_confirmed_flat)
        self.assertTrue(hedge_leg["live_leg"].broker_confirmed_flat)

    def test_hedged_exit_sends_no_orders_for_paper_fallback_position(self):
        """A live worker whose entry fell back to paper (live_legs_open False) must
        NOT send closing orders -- there are no real legs, and a BUY main / SELL
        hedge here would open phantom exposure (P1, Codex on PR #42)."""
        fake = _FakeShoonya()
        self.worker.live_trading = True
        main_leg = self._leg("PE", 22000.0, 50, "MAIN")
        hedge_leg = self._leg("PE", 21000.0, 25, "HEDGE")
        with patch.object(master_file, "execution_client", fake):
            result = self.worker._place_real_hedged_exit(main_leg, hedge_leg)
        self.assertEqual(result.status, OrderStatus.FILLED)
        self.assertEqual(fake.calls, [])  # but nothing was sent to the broker


class TestOrphanHedgeLegRecovery(unittest.TestCase):
    """
    HEDGE-001: when a hedged entry DOUBLE-fails live (the hedge BUY filled, then
    the main SELL and the unwind SELL both failed), a real bought option is open
    with no paper record. Recovery used to be a log line + Telegram alert only.
    The worker must REMEMBER the orphan and keep trying to close it itself -- on
    a slow poll cadence, and one final forced attempt at the daily shutdown --
    so an unnoticed alert cannot leave real money bleeding all afternoon.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=threading.Event(), broker=MagicMock()
        )
        self.worker.live_trading = True
        self.main_leg = {"option_type": "PE", "strike": 22000.0,
                         "expiry": date.today() + timedelta(days=2), "quantity": 50,
                         "dhan_symbol": "MAIN"}
        self.hedge_leg = {"option_type": "PE", "strike": 21000.0,
                          "expiry": date.today() + timedelta(days=2), "quantity": 25,
                          "dhan_symbol": "HEDGE"}

    @staticmethod
    def _sides(fake):
        return [(side, qty) for (_sym, side, qty) in fake.calls]

    def _double_fail_entry(self):
        """Drive the double failure: hedge BUY fills, every SELL is rejected."""
        fake = _FakeShoonya(fail_on=lambda symbol, side: side == "SELL")
        with patch.object(master_file, "execution_client", fake):
            result = self.worker._place_real_hedged_entry(self.main_leg, self.hedge_leg)
        self.assertEqual(result.status, OrderStatus.UNKNOWN)
        return fake

    def test_double_failure_records_the_orphaned_hedge_leg(self):
        self._double_fail_entry()
        self.assertEqual(len(self.worker._orphan_live_legs), 1)
        orphan = self.worker._orphan_live_legs[0]
        self.assertEqual(orphan["quantity"], 25)       # the bought hedge, not the main
        self.assertEqual(orphan["strike"], 21000.0)
        self.assertEqual(orphan["live_leg"].confirmed_live_quantity, 25)
        self.assertFalse(orphan["live_leg"].broker_confirmed_flat)

    def test_orphan_reconciliation_never_reuses_the_filled_entry_order_id(self):
        """A rejected close with no ID must not poll the earlier filled BUY.

        The reconciliation probe is bound to the latest ledger attempt.  If its
        synthetic result carries the hedge entry's order ID, a FILLED status for
        that BUY can be applied to the rejected SELL attempt and falsely subtract
        the entire live hedge from local exposure.
        """

        class MissingRejectionIdsFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                del kwargs
                self.calls.append((symbol, side, quantity))
                is_hedge_entry = side == "BUY"
                return OrderResult(
                    order_id="HEDGE-ENTRY" if is_hedge_entry else "",
                    requested_quantity=quantity,
                    filled_quantity=quantity if is_hedge_entry else 0,
                    remaining_quantity=0 if is_hedge_entry else quantity,
                    status=OrderStatus.FILLED if is_hedge_entry else OrderStatus.REJECTED,
                    broker_state="COMPLETE" if is_hedge_entry else "REJECTED",
                    reason="scripted missing rejection order id",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=requested_quantity,
                    remaining_quantity=0,
                    status=OrderStatus.FILLED,
                    broker_state="COMPLETE",
                    reason="filled hedge entry status",
                )

        class ImmediateThread:
            def __init__(self, *, target, **kwargs):
                del kwargs
                self._target = target

            def start(self):
                self._target()

        fake = MissingRejectionIdsFake()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(master_file.threading, "Thread", ImmediateThread),
        ):
            result = self.worker._place_real_hedged_entry(self.main_leg, self.hedge_leg)

        self.assertEqual(result.status, OrderStatus.UNKNOWN)
        self.assertEqual(result.order_id, "")
        self.assertEqual(fake.status_queries, [])
        orphan = self.worker._orphan_live_legs[0]["live_leg"]
        self.assertEqual(orphan.confirmed_live_quantity, 25)
        self.assertFalse(orphan.broker_confirmed_flat)

    def test_single_failure_with_clean_unwind_records_nothing(self):
        # Only the MAIN SELL fails (strike 22000); the unwind SELL succeeds.
        fake = _FakeShoonya(fail_on=lambda symbol, side: side == "SELL" and "22000" in symbol)
        with patch.object(master_file, "execution_client", fake):
            result = self.worker._place_real_hedged_entry(self.main_leg, self.hedge_leg)
        self.assertEqual(result.status, OrderStatus.REJECTED)
        self.assertEqual(self.worker._orphan_live_legs, [])

    def test_sweep_retries_and_closes_orphan_when_broker_recovers(self):
        self._double_fail_entry()
        events = MagicMock()
        self.worker.trade_event_queue = events
        ok_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", ok_fake):
            self.worker._sweep_orphan_live_legs(force=True)
        self.assertEqual(self.worker._orphan_live_legs, [])
        self.assertEqual(self._sides(ok_fake), [("SELL", 25)])  # closed the bought leg
        actions = [c.args[0].get("action") for c in events.put_nowait.call_args_list]
        self.assertIn("UNHEDGED_LEG_CLOSED", actions)

    def test_sweep_is_rate_limited_between_retries(self):
        self._double_fail_entry()
        fail_fake = _FakeShoonya(fail_on=lambda symbol, side: True)
        with patch.object(master_file, "execution_client", fail_fake):
            self.worker._sweep_orphan_live_legs(force=True)    # one attempt, fails
            attempts_after_first = len(fail_fake.calls)
            self.worker._sweep_orphan_live_legs()              # inside the cadence -> skipped
        self.assertEqual(len(fail_fake.calls), attempts_after_first)
        self.assertEqual(len(self.worker._orphan_live_legs), 1)   # still tracked

    def test_terminal_partial_orphan_unwind_retries_only_remainder(self):
        """A 10/25 close can retry 15 after cancellation, never the original 25."""

        class PartialThenFillFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if len(self.calls) == 1:
                    filled, status, broker_state = 10, OrderStatus.PARTIAL, "OPEN"
                else:
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                return OrderResult(
                    order_id=f"ORPHAN-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted orphan recovery",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=10,
                    remaining_quantity=requested_quantity - 10,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial orphan close",
                )

        self._double_fail_entry()
        partial_fake = PartialThenFillFake()
        self.worker._next_orphan_retry_ts = 0.0

        with (
            patch.object(master_file, "execution_client", partial_fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            self.worker._sweep_orphan_live_legs(force=True)
            self.worker._sweep_orphan_live_legs(force=True)

        self.assertEqual(self._sides(partial_fake), [("SELL", 25), ("SELL", 15)])
        self.assertEqual(partial_fake.status_queries, [("ORPHAN-1", 25)])
        self.assertEqual(self.worker._orphan_live_legs, [])

    def test_forced_sweep_keeps_hedge_when_partial_short_cannot_close(self):
        """A failed main BUY-to-close must never expose a naked short basket."""

        class PartialMainCloseRejectFake(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if "21000" in symbol and side == "BUY":
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                elif "22000" in symbol and side == "SELL":
                    filled, status, broker_state = 20, OrderStatus.PARTIAL, "CANCELLED"
                elif "22000" in symbol and side == "BUY":
                    filled, status, broker_state = 0, OrderStatus.REJECTED, "REJECTED"
                else:
                    # This is the unsafe protective-hedge SELL the regression
                    # test must prove is never submitted.
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                return OrderResult(
                    order_id=f"ORDER-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted correlated orphan recovery",
                )

        fake = PartialMainCloseRejectFake()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            result = self.worker._place_real_hedged_entry(self.main_leg, self.hedge_leg)
            self.assertEqual(result.status, OrderStatus.PARTIAL)
            self.assertEqual(len(self.worker._orphan_live_legs), 2)
            self.worker.handle_square_off_and_stop()

        self.assertEqual(
            self._sides(fake),
            [("BUY", 25), ("SELL", 50), ("BUY", 20)],
        )
        states = {
            leg["live_leg"].spec.role: leg["live_leg"]
            for leg in self.worker._orphan_live_legs
        }
        self.assertEqual(states["M"].confirmed_live_quantity, 20)
        self.assertEqual(states["H"].confirmed_live_quantity, 25)
        self.assertEqual(len(self.worker._orphan_live_legs), 2)

    def test_wait_for_next_poll_sweeps_orphans_each_cadence(self):
        self._double_fail_entry()
        self.worker.poll_seconds = 0
        self.worker._next_orphan_retry_ts = 0.0                # cadence elapsed
        ok_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", ok_fake):
            self.worker.wait_for_next_poll()
        self.assertEqual(self.worker._orphan_live_legs, [])

    def test_square_off_shutdown_takes_a_final_forced_attempt(self):
        self._double_fail_entry()
        ok_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", ok_fake):
            self.worker.handle_square_off_and_stop()
        self.assertEqual(self.worker._orphan_live_legs, [])


class TestHedgedPaperFallbackExit(unittest.TestCase):
    """P1 (Codex on PR #42): a live hedged worker whose entry fell back to paper
    (live_legs_open False -- explicit zero-fill rejection or a locally skipped
    order) must NOT send real closing orders at exit. A BUY for the never-opened
    main leg plus a SELL for the already-closed hedge would open phantom live
    exposure. The exit still flattens the paper books."""

    def _make_bullish_worker(self, *, live_legs_open: bool):
        store = master_file.SharedMarketDataStore()
        worker = master_file.SupertrendBullishWorker(
            store=store, stop_event=threading.Event(), broker=MagicMock()
        )
        worker.live_trading = True
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        main_live_leg = None
        hedge_live_leg = None
        if live_legs_open:
            main_leg = {
                "option_type": "PE", "strike": 22000.0,
                "expiry": date.today() + timedelta(days=2), "quantity": 50,
                "dhan_symbol": "NIFTY-22000-PE",
            }
            hedge_leg = {
                "option_type": "PE", "strike": 21000.0,
                "expiry": date.today() + timedelta(days=2), "quantity": 50,
                "dhan_symbol": "NIFTY-21000-PE",
            }
            with patch.object(master_file, "execution_client", _FakeShoonya()):
                worker._place_real_hedged_entry(main_leg, hedge_leg)
            main_live_leg = main_leg["live_leg"]
            hedge_live_leg = hedge_leg["live_leg"]
        worker.pos = master_file.HedgedPaperPosition(
            active=True, direction="LONG",
            main_live_leg=main_live_leg, hedge_live_leg=hedge_live_leg,
            entry_underlying=22500.0,
            main_symbol="NIFTY-22000-PE", main_side="SELL", main_security_id=5001,
            main_exchange_segment=seg, main_right="PE", main_strike=22000.0,
            main_quantity=50, main_entry_price=160.0,
            hedge_symbol="NIFTY-21000-PE", hedge_side="BUY", hedge_security_id=5002,
            hedge_exchange_segment=seg, hedge_right="PE", hedge_strike=21000.0,
            hedge_quantity=50, hedge_entry_price=10.0,
        )
        store.update_ltp_map({(seg, 5001): 120.0, (seg, 5002): 8.0})
        return worker

    def test_paper_fallback_exit_sends_no_real_orders_but_flattens(self):
        worker = self._make_bullish_worker(live_legs_open=False)
        fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", fake):
            worker.exit_position("TIME_CUTOFF")
        self.assertEqual(fake.calls, [])            # no phantom broker orders
        self.assertFalse(worker.pos.active)         # paper books flattened

    def test_confirmed_live_exit_still_sends_both_closing_orders(self):
        worker = self._make_bullish_worker(live_legs_open=True)
        fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", fake):
            worker.exit_position("TIME_CUTOFF")
        sides = [(side, qty) for (_sym, side, qty) in fake.calls]
        self.assertEqual(sides, [("BUY", 50), ("SELL", 50)])  # BUY main, SELL hedge
        self.assertFalse(worker.pos.active)

    def test_paper_fallback_exit_is_tagged_paper_fallback_not_live(self):
        """Codex on PR #47: the EXIT event for a paper-fallback position must NOT
        claim `LIVE` -- no broker order was sent -- or an operator would think a
        real leg was closed. It must read PAPER_FALLBACK."""
        worker = self._make_bullish_worker(live_legs_open=False)
        events = MagicMock()
        worker.trade_event_queue = events
        fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", fake):
            worker.exit_position("TIME_CUTOFF")
        modes = [c.args[0].get("mode") for c in events.put_nowait.call_args_list
                 if c.args[0].get("action") == "EXIT"]
        self.assertEqual(modes, ["PAPER_FALLBACK"])

    def test_confirmed_live_exit_is_tagged_live(self):
        worker = self._make_bullish_worker(live_legs_open=True)
        events = MagicMock()
        worker.trade_event_queue = events
        fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", fake):
            worker.exit_position("TIME_CUTOFF")
        modes = [c.args[0].get("mode") for c in events.put_nowait.call_args_list
                 if c.args[0].get("action") == "EXIT"]
        self.assertEqual(modes, ["LIVE"])

    def test_partial_hedge_close_updates_position_and_retries_only_remainder(self):
        """Public exit keeps asymmetric state until both broker legs are flat."""

        class PartialThenFinishFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self.status_queries = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                self.order_tags.append(kwargs.get("order_tag", ""))
                if side == "SELL" and len(self.calls) == 2:
                    filled, status, broker_state = 20, OrderStatus.PARTIAL, "OPEN"
                else:
                    filled, status, broker_state = quantity, OrderStatus.FILLED, "COMPLETE"
                return OrderResult(
                    order_id=f"EXIT-{len(self.calls)}",
                    requested_quantity=quantity,
                    filled_quantity=filled,
                    remaining_quantity=quantity - filled,
                    status=status,
                    broker_state=broker_state,
                    reason="scripted public hedged exit",
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=requested_quantity,
                    filled_quantity=20,
                    remaining_quantity=requested_quantity - 20,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal public hedge partial",
                )

        worker = self._make_bullish_worker(live_legs_open=True)
        fake = PartialThenFinishFake()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            worker.exit_position("FIRST_ATTEMPT")
            self.assertTrue(worker.pos.active)
            self.assertTrue(worker.pos.main_live_leg.broker_confirmed_flat)
            self.assertEqual(worker.pos.hedge_live_leg.confirmed_live_quantity, 30)
            worker.exit_position("SECOND_ATTEMPT")

        self.assertFalse(worker.pos.active)
        self.assertEqual(
            [(side, quantity) for _symbol, side, quantity in fake.calls],
            [("BUY", 50), ("SELL", 50), ("SELL", 30)],
        )
        self.assertEqual(fake.status_queries, [("EXIT-2", 50)])


class TestExecModeTag(unittest.TestCase):
    """`_exec_mode_tag` labels how a trade actually executed (Codex PR #47)."""

    def _worker(self, *, live: bool):
        w = master_file.AtmSingleLegStrategyWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(), broker=MagicMock(),
        )
        w.live_trading = live
        return w

    @staticmethod
    def _result(status: OrderStatus) -> OrderResult:
        filled = 50 if status is OrderStatus.FILLED else 0
        return OrderResult(
            order_id="TEST",
            requested_quantity=50,
            filled_quantity=filled,
            remaining_quantity=50 - filled,
            status=status,
            broker_state=status.value,
            reason="test result",
        )

    def test_paper_worker_is_always_paper(self):
        w = self._worker(live=False)
        filled = self._result(OrderStatus.FILLED)
        self.assertEqual(w._exec_mode_tag(filled), "PAPER")
        self.assertEqual(w._exec_mode_tag(filled, live_legs_open=False), "PAPER")

    def test_live_worker_labels(self):
        w = self._worker(live=True)
        filled = self._result(OrderStatus.FILLED)
        rejected = self._result(OrderStatus.REJECTED)
        unknown = self._result(OrderStatus.UNKNOWN)
        self.assertEqual(w._exec_mode_tag(filled), "LIVE")
        self.assertEqual(w._exec_mode_tag(rejected), "PAPER_FALLBACK")
        self.assertEqual(w._exec_mode_tag(unknown), "LIVE_INDETERMINATE")
        self.assertEqual(w._exec_mode_tag(rejected, is_exit=True), "LIVE_REJECTED")
        # No live legs open means no broker close was needed.
        self.assertEqual(
            w._exec_mode_tag(filled, live_legs_open=False, is_exit=True),
            "PAPER_FALLBACK",
        )

    def test_disabled_entry_gate_still_labels_known_live_exit_as_live(self):
        """Execution telemetry follows actual exposure, not a mutable entry flag."""

        worker = self._worker(live=False)
        self.assertEqual(
            worker._exec_mode_tag(
                self._result(OrderStatus.FILLED),
                live_legs_open=True,
                is_exit=True,
            ),
            "LIVE",
        )


class TestShoonyaOrderAck(unittest.TestCase):
    """
    NorenApi.place_order preserves both success and error dictionaries. The
    wrapper's `_is_order_ack` must tell a real acknowledgement apart from a
    rejection or indeterminate response.
    """

    def setUp(self):
        self.client = master_file.shoonya_execution_client
        if self.client is None:
            self.skipTest("Shoonya execution layer not importable in this environment.")

    def test_acknowledged_payloads(self):
        self.assertTrue(self.client._is_order_ack(
            {"stat": "Ok", "norenordno": "250612000123"}))
        self.assertTrue(self.client._is_order_ack(
            {"stat": "ok", "norenordno": "ABC123", "request_time": "..."}))

    def test_rejected_or_error_payloads(self):
        for bad in (
            {"stat": "Not_Ok", "emsg": "RMS rejected"},
            {"norenordno": "ABC123"},          # missing stat == Ok
            {"stat": "Ok"},                    # missing norenordno
            {},
            None,
            "oops",
        ):
            self.assertFalse(self.client._is_order_ack(bad), bad)

    def test_generate_totp_blank_secret_returns_empty(self):
        """No secret -> "" (caller then prompts / aborts), never a crash."""
        self.assertEqual(type(self.client)._generate_totp(""), "")
        self.assertEqual(type(self.client)._generate_totp("   "), "")


class _StubNoren:
    """Minimal stand-in for the NorenApi client exposing only single_order_history."""

    def __init__(self, history):
        self._history = history

    def single_order_history(self, orderno=None):
        return self._history


class TestShoonyaFillConfirmation(unittest.TestCase):
    """
    Shoonya's place_order only ACKNOWLEDGES an order; the wrapper must confirm a
    real fill via single_order_history before reporting success.
    """

    def setUp(self):
        # Same guard as TestShoonyaOrderAck: without the optional Shoonya deps
        # the master binds shoonya_execution_client to None, and type(None)()
        # below would blow up instead of skipping.
        if master_file.shoonya_execution_client is None:
            self.skipTest("Shoonya execution layer not importable in this environment.")

    def _client(self, history):
        c = type(master_file.shoonya_execution_client)()  # fresh instance, not the singleton
        c.client = _StubNoren(history)
        c.is_logged_in = True
        return c

    @staticmethod
    def _hist(state, fld=75, qty=75, rej="--", avgprc="0"):
        # single_order_history returns a LIST of rows (newest first).
        return [{
            "status": state,
            "fillshares": fld,
            "qty": qty,
            "rejreason": rej,
            "avgprc": avgprc,
        }]

    def test_order_status_parses_latest_row(self):
        c = self._client(self._hist("COMPLETE", fld=50, qty=75, avgprc="125.25"))
        state, filled, qty, _reason, average = c._order_status("ORD1")
        self.assertEqual((state, filled, qty), ("complete", 50, 75))
        self.assertEqual(average, 125.25)

    def test_get_order_status_exposes_documented_average_price(self):
        c = self._client(self._hist("COMPLETE", avgprc="125.25"))

        result = c.get_order_status("ORD1", requested_quantity=75)

        self.assertEqual(result.average_fill_price, 125.25)

    def test_confirm_fill_returns_on_complete(self):
        c = self._client(self._hist("COMPLETE", fld=75, qty=75))
        result = c._confirm_fill("ORD1", 75)
        self.assertEqual(result.status, OrderStatus.FILLED)
        self.assertEqual(result.filled_quantity, 75)

    def test_confirm_fill_returns_explicit_rejection(self):
        c = self._client(self._hist("REJECTED", fld=0, qty=75, rej="RMS: margin"))
        result = c._confirm_fill("ORD1", 75)
        self.assertEqual(result.status, OrderStatus.REJECTED)
        self.assertEqual(result.filled_quantity, 0)
        self.assertIn("margin", result.reason)

    def test_confirm_fill_timeout_is_unknown(self):
        c = self._client(self._hist("OPEN", fld=0, qty=75))
        mod = type(c).__module__
        smod = sys.modules[mod]
        with patch.object(smod, "_FILL_TIMEOUT_SECONDS", 0.05), \
             patch.object(smod, "_FILL_POLL_INTERVAL", 0.01):
            result = c._confirm_fill("ORD1", 75)
        self.assertEqual(result.status, OrderStatus.UNKNOWN)
        self.assertIn("indeterminate", result.reason.lower())

    def test_confirm_fill_timeout_preserves_last_known_average_price(self):
        c = self._client(
            self._hist("OPEN", fld=25, qty=75, avgprc="101.50")
        )
        mod = type(c).__module__
        smod = sys.modules[mod]
        with patch.object(smod, "_FILL_TIMEOUT_SECONDS", 0.05), \
             patch.object(smod, "_FILL_POLL_INTERVAL", 0.01):
            result = c._confirm_fill("ORD1", 75)

        self.assertEqual(result.filled_quantity, 25)
        self.assertEqual(result.average_fill_price, 101.50)


class _StubKotak:
    """Official v2 order-history row wrapper used without a broker session."""

    def __init__(self, row):
        self._row = row

    def order_history(self, order_id=None):
        return {"data": {"stat": "Ok", "data": [self._row]}}


class TestKotakFillPrice(unittest.TestCase):
    """Kotak v2 documents the traded average as ``avgPrc``."""

    def setUp(self):
        if master_file.kotak_execution_client is None:
            self.skipTest("Kotak execution layer not importable in this environment.")
        self.client = type(master_file.kotak_execution_client)()
        self.client.client = _StubKotak({
            "ordSt": "complete",
            "fldQty": "75",
            "qty": "75",
            "rejRsn": "--",
            "avgPrc": "125.25",
        })
        self.client.is_logged_in = True

    def test_order_status_exposes_documented_average_price(self):
        with patch.object(
            self.client,
            "_sdk_call",
            side_effect=lambda _name, call, **_kwargs: call(),
        ):
            result = self.client.get_order_status(
                "KOTAK-1",
                requested_quantity=75,
            )

        self.assertEqual(result.average_fill_price, 125.25)

    def test_confirm_fill_timeout_preserves_last_known_average_price(self):
        partial = OrderResult(
            order_id="KOTAK-1",
            requested_quantity=75,
            filled_quantity=25,
            remaining_quantity=50,
            status=OrderStatus.PARTIAL,
            broker_state="OPEN",
            reason="partial",
            average_fill_price=101.5,
        )
        module = sys.modules[type(self.client).__module__]
        with patch.object(
            self.client,
            "get_order_status",
            return_value=partial,
        ), patch.object(module, "_FILL_TIMEOUT_SECONDS", 0.05), patch.object(
            module,
            "_FILL_POLL_INTERVAL",
            0.01,
        ):
            result = self.client._confirm_fill("KOTAK-1", 75)

        self.assertEqual(result.filled_quantity, 25)
        self.assertEqual(result.average_fill_price, 101.5)


class TestShoonyaSymbolResolution(unittest.TestCase):
    """
    Shoonya's place_order needs a tsym shaped <UNDERLYING><DDMMMYY><C|P><STRIKE>.
    The resolver BUILDS that string and, when the NFO symbol master is loaded,
    validates membership (returning "" on a miss).
    """

    def _client(self):
        client = master_file.shoonya_execution_client
        if client is None:
            self.skipTest("Shoonya execution layer not importable in this environment.")
        return type(client)()  # fresh instance, not the singleton (clean cache)

    def test_builds_tsym_when_master_not_loaded(self):
        c = self._client()  # _symbol_set is None -> trust the construction
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "CE", 22500),
            "NIFTY25JUN26C22500",
        )
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "PE", 22500),
            "NIFTY25JUN26P22500",
        )

    def test_validates_against_loaded_master(self):
        c = self._client()
        c._symbol_set = {"NIFTY25JUN26C22500"}  # only this contract exists
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "CE", 22500),
            "NIFTY25JUN26C22500",
        )

    def test_resolution_miss_returns_empty(self):
        c = self._client()
        c._symbol_set = {"NIFTY25JUN26C23000"}  # wanted strike absent
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "CE", 22500), ""
        )


class _FakeHttpResponse:
    """Small requests.Response stand-in used by the offline Flattrade tests."""

    def __init__(self, payload, text=""):
        self._payload = payload
        self.text = text

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeClock:
    """Controllable monotonic clock so rate-limit tests never really sleep."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class TestFlattradeAuthentication(unittest.TestCase):
    """Flattrade login must validate a token or perform the documented code exchange."""

    def setUp(self):
        self.assertIsNotNone(
            flattrade_module,
            "Dependencies/Flattrade API/flattrade_execution.py has not been implemented",
        )
        self.client = flattrade_module.FlattradeExecutionClient()
        self.session = MagicMock()
        self.client.client = self.session

    def test_existing_access_token_is_validated_with_user_details(self):
        self.session.post.return_value = _FakeHttpResponse(
            {"stat": "Ok", "actid": "FT123", "exarr": ["NFO"]}
        )
        env = {
            "FLATTRADE_CLIENT_ID": "FT123",
            "FLATTRADE_ACCESS_TOKEN": "daily-token",
            "FLATTRADE_API_KEY": "",
            "FLATTRADE_API_SECRET": "",
        }
        with patch.dict(os.environ, env, clear=False):
            self.assertTrue(self.client.ensure_logged_in())

        self.assertTrue(self.client.is_logged_in)
        self.assertEqual(self.client._access_token, "daily-token")
        _, kwargs = self.session.post.call_args
        self.assertEqual(kwargs["timeout"], flattrade_module._API_TIMEOUT_SECONDS)
        posted = parse_qs(kwargs["data"])
        self.assertEqual(json.loads(posted["jData"][0]), {"uid": "FT123"})
        self.assertEqual(posted["jKey"], ["daily-token"])
        self.assertEqual(kwargs["headers"], {"Content-Type": "application/json"})

    def test_browser_request_code_is_hashed_exchanged_and_validated(self):
        self.session.post.side_effect = [
            _FakeHttpResponse({"status": "Ok", "token": "issued-token", "client": "FT123"}),
            _FakeHttpResponse({"stat": "Ok", "actid": "FT123", "exarr": ["NFO"]}),
        ]
        env = {
            "FLATTRADE_CLIENT_ID": "FT123",
            "FLATTRADE_ACCESS_TOKEN": "",
            "FLATTRADE_API_KEY": "public-key",
            "FLATTRADE_API_SECRET": "raw-secret",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.object(flattrade_module.webbrowser, "open", return_value=True) as open_browser, \
             patch("builtins.input", return_value="request-code"):
            self.assertTrue(self.client.ensure_logged_in())

        expected_hash = hashlib.sha256(
            b"public-keyrequest-coderaw-secret"
        ).hexdigest()
        open_browser.assert_called_once_with(
            "https://auth.flattrade.in/?app_key=public-key"
        )
        token_call = self.session.post.call_args_list[0]
        self.assertEqual(token_call.args[0], flattrade_module._TOKEN_URL)
        self.assertEqual(
            token_call.kwargs["json"],
            {
                "api_key": "public-key",
                "request_code": "request-code",
                "api_secret": expected_hash,
            },
        )
        self.assertEqual(self.client._access_token, "issued-token")

    def test_missing_credentials_fail_closed_without_network(self):
        env = {
            "FLATTRADE_CLIENT_ID": "",
            "FLATTRADE_ACCESS_TOKEN": "",
            "FLATTRADE_API_KEY": "",
            "FLATTRADE_API_SECRET": "",
        }
        with patch.dict(os.environ, env, clear=False):
            self.assertFalse(self.client.ensure_logged_in())
        self.session.post.assert_not_called()

    def test_failed_exchange_logs_no_secret_or_request_code(self):
        self.session.post.return_value = _FakeHttpResponse(
            {"status": "Not_Ok", "emsg": "invalid input"}
        )
        env = {
            "FLATTRADE_CLIENT_ID": "FT123",
            "FLATTRADE_ACCESS_TOKEN": "",
            "FLATTRADE_API_KEY": "public-key",
            "FLATTRADE_API_SECRET": "raw-secret",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.object(flattrade_module.webbrowser, "open", return_value=True), \
             patch("builtins.input", return_value="request-code"), \
             self.assertLogs(flattrade_module.log, level="ERROR") as captured:
            self.assertFalse(self.client.ensure_logged_in())
        joined = "\n".join(captured.output)
        self.assertNotIn("raw-secret", joined)
        self.assertNotIn("request-code", joined)


class TestFlattradeRateLimits(unittest.TestCase):
    """The client must wait for short bursts and fail before stale minute waits."""

    def setUp(self):
        self.assertIsNotNone(flattrade_module)

    def test_short_per_second_limit_waits_for_a_slot(self):
        clock = _FakeClock()
        limiter = flattrade_module._RollingWindowRateLimiter(
            per_second=2,
            per_minute=10,
            max_wait_seconds=2.0,
            clock=clock.monotonic,
            sleeper=clock.sleep,
            label="test",
        )
        limiter.acquire()
        limiter.acquire()
        limiter.acquire()
        self.assertTrue(clock.sleeps)
        self.assertGreaterEqual(clock.now, 1.0)

    def test_exhausted_minute_limit_raises_before_http_request(self):
        clock = _FakeClock()
        limiter = flattrade_module._RollingWindowRateLimiter(
            per_second=10,
            per_minute=2,
            max_wait_seconds=0.0,
            clock=clock.monotonic,
            sleeper=clock.sleep,
            label="test",
        )
        limiter.acquire()
        limiter.acquire()

        client = flattrade_module.FlattradeExecutionClient()
        client.client = MagicMock()
        client._access_token = "token"
        client._client_id = "FT123"
        client._api_limiter = limiter
        with self.assertRaises(RuntimeError):
            client._post_api("UserDetails", {"uid": "FT123"})
        client.client.post.assert_not_called()


class TestFlattradeSymbolResolution(unittest.TestCase):
    """Option resolution must use exact rows from Flattrade's official CSV schema."""

    def setUp(self):
        self.assertIsNotNone(flattrade_module)
        self.client = flattrade_module.FlattradeExecutionClient()
        raw = pd.DataFrame(
            [
                {
                    "Exchange": "NFO",
                    "Token": "51377",
                    "Lotsize": "65",
                    "Symbol": "NIFTY",
                    "Tradingsymbol": "NIFTY14JUL26C24150",
                    "Instrument": "OPTIDX",
                    "Expiry": "14-JUL-2026",
                    "Strike": "24150.00",
                    "Optiontype": "CE",
                }
            ]
        )
        self.client._scrip_df = self.client._prepare_scrip_master(raw)

    def test_exact_contract_resolves_and_is_cached(self):
        with patch.object(self.client, "ensure_logged_in", return_value=True):
            symbol = self.client.resolve_option_symbol(
                "NIFTY", date(2026, 7, 14), "CE", 24150
            )
            self.client._scrip_df = pd.DataFrame()
            cached = self.client.resolve_option_symbol(
                "NIFTY", date(2026, 7, 14), "CE", 24150
            )
        self.assertEqual(symbol, "NIFTY14JUL26C24150")
        self.assertEqual(cached, symbol)

    def test_nonexistent_contract_returns_empty(self):
        with patch.object(self.client, "ensure_logged_in", return_value=True):
            self.assertEqual(
                self.client.resolve_option_symbol(
                    "NIFTY", date(2026, 7, 14), "PE", 24150
                ),
                "",
            )

    def test_malformed_master_is_rejected(self):
        with self.assertRaises(ValueError):
            self.client._prepare_scrip_master(pd.DataFrame({"Symbol": ["NIFTY"]}))


class TestFlattradeOrders(unittest.TestCase):
    """Market orders must use Flattrade mappings and confirm the complete fill."""

    def setUp(self):
        self.assertIsNotNone(flattrade_module)
        self.client = flattrade_module.FlattradeExecutionClient()
        self.client._client_id = "FT123"
        self.client._account_id = "FT123"
        self.client._access_token = "token"
        self.client.is_logged_in = True

    def test_market_order_payload_uses_documented_codes(self):
        ack = {"stat": "Ok", "norenordno": "260703000001"}
        filled = OrderResult(
            order_id="260703000001",
            requested_quantity=65,
            filled_quantity=65,
            remaining_quantity=0,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
            reason="simulated fill",
        )
        with patch.dict(os.environ, {"FLATTRADE_MARKET_PROTECTION": "5"}), \
             patch.object(self.client, "ensure_logged_in", return_value=True), \
             patch.object(self.client, "_post_api", return_value=ack) as post_api, \
             patch.object(self.client, "_confirm_fill", return_value=filled) as confirm:
            result = self.client.place_market_order(
                symbol="NIFTY14JUL26C24150",
                side="BUY",
                quantity=65,
                exchange_segment="NFO",
                product_type="INTRADAY",
            )

        self.assertEqual(result, filled)
        endpoint, payload = post_api.call_args.args
        self.assertEqual(endpoint, "PlaceOrder")
        self.assertEqual(
            payload,
            {
                "uid": "FT123",
                "actid": "FT123",
                "exch": "NFO",
                "tsym": "NIFTY14JUL26C24150",
                "qty": "65",
                "prc": "0",
                "dscqty": "0",
                "prd": "I",
                "trantype": "B",
                "prctyp": "MKT",
                "ret": "DAY",
                "ordersource": "API",
                "mkt_protection": "5",
            },
        )
        self.assertTrue(post_api.call_args.kwargs["is_order"])
        confirm.assert_called_once_with("260703000001", 65)

    def test_invalid_order_inputs_raise_before_submission(self):
        with patch.object(self.client, "_post_api") as post_api:
            for kwargs in (
                {"symbol": "X", "side": "HOLD", "quantity": 65},
                {"symbol": "X", "side": "BUY", "quantity": 0},
                {
                    "symbol": "X",
                    "side": "BUY",
                    "quantity": 65,
                    "exchange_segment": "NSE",
                },
                {
                    "symbol": "X",
                    "side": "BUY",
                    "quantity": 65,
                    "product_type": "DELIVERY",
                },
            ):
                with self.assertRaises(ValueError):
                    self.client.place_market_order(**kwargs)
        post_api.assert_not_called()

    def test_acknowledgement_requires_ok_and_order_id(self):
        self.assertTrue(
            self.client._is_order_ack({"stat": "Ok", "norenordno": "ORD1"})
        )
        for bad in (
            {"stat": "Not_Ok", "norenordno": "ORD1"},
            {"stat": "Ok"},
            {"norenordno": "ORD1"},
            None,
        ):
            self.assertFalse(self.client._is_order_ack(bad))

    def test_order_status_parses_single_order_history(self):
        history = [
            {
                "stat": "Ok",
                "status": "COMPLETE",
                "fillshares": "65",
                "qty": "65",
                "rejreason": "",
                "avgprc": "125.25",
            }
        ]
        with patch.object(self.client, "_post_api", return_value=history):
            self.assertEqual(
                self.client._order_status("ORD1"),
                ("complete", 65, 65, "", 125.25),
            )
            result = self.client.get_order_status("ORD1", requested_quantity=65)
        self.assertEqual(result.average_fill_price, 125.25)

    def test_fill_confirmation_handles_complete_rejected_and_timeout(self):
        with patch.object(
            self.client,
            "_order_status",
            return_value=("complete", 65, 65, "", 125.25),
        ):
            complete = self.client._confirm_fill("ORD1", 65)
        self.assertEqual(complete.status, OrderStatus.FILLED)
        self.assertEqual(complete.average_fill_price, 125.25)

        with patch.object(
            self.client,
            "_order_status",
            return_value=("rejected", 0, 65, "RMS: margin", 0.0),
        ):
            rejected = self.client._confirm_fill("ORD2", 65)
        self.assertEqual(rejected.status, OrderStatus.REJECTED)

        with patch.object(
            self.client,
            "_order_status",
            return_value=("open", 25, 65, "", 101.5),
        ), patch.object(flattrade_module, "_FILL_TIMEOUT_SECONDS", 0.02), \
             patch.object(flattrade_module, "_FILL_POLL_INTERVAL", 0.005):
            unknown = self.client._confirm_fill("ORD3", 65)
        self.assertEqual(unknown.status, OrderStatus.PARTIAL)
        self.assertEqual(unknown.filled_quantity, 25)
        self.assertEqual(unknown.average_fill_price, 101.5)
        self.assertIn("indeterminate", unknown.reason.lower())

    def test_recursive_order_id_extraction_and_local_logout(self):
        self.assertEqual(
            self.client.extract_order_id({"data": [{"norenordno": "ORD9"}]}),
            "ORD9",
        )
        self.client.client = MagicMock()
        response = self.client.logout()
        self.assertEqual(response["stat"], "Ok")
        self.assertFalse(self.client.is_logged_in)
        self.assertEqual(self.client._access_token, "")
        self.client.client.close.assert_called_once()


class TestFlattradeDiagnostic(unittest.TestCase):
    """The diagnostic is read-only unless the operator explicitly confirms."""

    def setUp(self):
        self.assertIsNotNone(
            flattrade_diagnostic_module,
            "diagnose_flattrade_symbol.py has not been implemented",
        )
        raw = pd.DataFrame(
            [
                {
                    "Exchange": "NFO",
                    "Token": "1",
                    "Lotsize": "65",
                    "Symbol": "NIFTY",
                    "Tradingsymbol": "NIFTY14JUL26C24150",
                    "Instrument": "OPTIDX",
                    "Expiry": "14-JUL-2026",
                    "Strike": "24150.00",
                    "Optiontype": "CE",
                },
                {
                    "Exchange": "NFO",
                    "Token": "2",
                    "Lotsize": "65",
                    "Symbol": "NIFTY",
                    "Tradingsymbol": "NIFTY21JUL26C24150",
                    "Instrument": "OPTIDX",
                    "Expiry": "21-JUL-2026",
                    "Strike": "24150.00",
                    "Optiontype": "CE",
                },
            ]
        )
        self.client = flattrade_module.FlattradeExecutionClient()
        self.client._scrip_df = self.client._prepare_scrip_master(raw)

    def test_nearest_matching_expiry_and_lot_size_are_selected(self):
        expiry, symbol, lot_size = flattrade_diagnostic_module.select_contract(
            self.client,
            underlying="NIFTY",
            option_type="CE",
            strike=24150,
            requested_expiry=None,
            today=date(2026, 7, 3),
        )
        self.assertEqual(expiry, date(2026, 7, 14))
        self.assertEqual(symbol, "NIFTY14JUL26C24150")
        self.assertEqual(lot_size, 65)

    def test_explicit_expiry_selects_exact_contract(self):
        expiry, symbol, lot_size = flattrade_diagnostic_module.select_contract(
            self.client,
            underlying="NIFTY",
            option_type="CE",
            strike=24150,
            requested_expiry=date(2026, 7, 21),
            today=date(2026, 7, 3),
        )
        self.assertEqual((expiry, symbol, lot_size), (
            date(2026, 7, 21), "NIFTY21JUL26C24150", 65
        ))

    def test_round_trip_aborts_without_exact_yes(self):
        fake_client = MagicMock()
        with patch("builtins.input", return_value="yes"):
            placed = flattrade_diagnostic_module.place_round_trip_test_order(
                fake_client, "NIFTY14JUL26C24150", 65
            )
        self.assertFalse(placed)
        fake_client.place_market_order.assert_not_called()

    def test_real_order_requires_explicit_quantity_before_login(self):
        """The diagnostic never guesses a live quantity from a changing lot size."""

        with patch.object(
            flattrade_diagnostic_module.fe,
            "flattrade_execution_client",
        ) as client:
            result = flattrade_diagnostic_module.main(
                ["CE", "24150", "--place-order"]
            )

        self.assertEqual(result, 2)
        client.preload_scrip_master.assert_not_called()

    def test_round_trip_buys_then_sells_after_confirmation(self):
        fake_client = MagicMock()
        fake_client.place_market_order.side_effect = [
            OrderResult(
                order_id="BUY1", requested_quantity=65, filled_quantity=65,
                remaining_quantity=0, status=OrderStatus.FILLED,
                broker_state="COMPLETE", reason="simulated entry fill",
            ),
            OrderResult(
                order_id="SELL1", requested_quantity=65, filled_quantity=65,
                remaining_quantity=0, status=OrderStatus.FILLED,
                broker_state="COMPLETE", reason="simulated exit fill",
            ),
        ]
        with patch("builtins.input", return_value="YES"):
            placed = flattrade_diagnostic_module.place_round_trip_test_order(
                fake_client, "NIFTY14JUL26C24150", 65
            )
        self.assertTrue(placed)
        self.assertEqual(
            [call.kwargs["side"] for call in fake_client.place_market_order.call_args_list],
            ["BUY", "SELL"],
        )

    def test_unconfirmed_entry_warns_that_a_live_position_may_exist(self):
        fake_client = MagicMock()
        fake_client.place_market_order.side_effect = TimeoutError("fill unknown")
        with patch("builtins.input", return_value="YES"), \
             patch("builtins.print") as printed:
            placed = flattrade_diagnostic_module.place_round_trip_test_order(
                fake_client, "NIFTY14JUL26C24150", 65
            )
        self.assertFalse(placed)
        output = "\n".join(" ".join(map(str, call.args)) for call in printed.call_args_list)
        self.assertIn("MAY BE OPEN", output)


class TestFlattradeMasterIntegration(unittest.TestCase):
    """The master and friendly CLI must expose Flattrade without network access."""

    def test_master_guarded_loads_flattrade_singleton(self):
        self.assertIsNotNone(
            getattr(master_file, "flattrade_execution_client", None)
        )

    def test_master_selector_uses_flattrade_nfo_product_settings(self):
        self.assertTrue(hasattr(master_file, "_select_execution_client"))
        with patch.dict(
            os.environ, {"FLATTRADE_PRODUCT_TYPE": "NORMAL"}, clear=False
        ):
            client, exchange, product = master_file._select_execution_client(
                "FLATTRADE"
            )
        self.assertIs(client, master_file.flattrade_execution_client)
        self.assertEqual((exchange, product), ("NFO", "NORMAL"))

    def test_master_selector_routes_zerodha_and_mstock(self):
        for broker, attribute, env_key in (
            ("ZERODHA", "zerodha_execution_client", "ZERODHA_PRODUCT_TYPE"),
            ("MSTOCK", "mstock_execution_client", "MSTOCK_PRODUCT_TYPE"),
        ):
            with self.subTest(broker=broker), patch.dict(os.environ, {env_key: "NORMAL"}, clear=False):
                client, exchange, product = master_file._select_execution_client(broker.lower())
                self.assertIs(client, getattr(master_file, attribute))
                self.assertIsNotNone(client)
                self.assertEqual((exchange, product), ("NFO", "NORMAL"))
                # Selectable as LIVE_BROKER means the whole shared contract.
                self.assertIsInstance(client, master_file.ExecutionClient)

    def test_master_selector_fails_closed_for_unknown_broker(self):
        self.assertTrue(hasattr(master_file, "_select_execution_client"))
        with self.assertLogs(master_file.logging.getLogger(master_file.LOGGER_NAME), level="ERROR"):
            selected = master_file._select_execution_client("FLAT-TYPO")
        self.assertEqual(selected, (None, "", "INTRADAY"))

    def test_algo_cli_maps_flattrade_diagnostic(self):
        import algo

        self.assertEqual(
            algo.BROKER_DIAGNOSTICS.get("flattrade"),
            "Dependencies/Flattrade API/diagnose_flattrade_symbol.py",
        )


# =============================================================================
# CUSTOM TEST RUNNER — per-test pass/fail log + final pretty summary
# =============================================================================
# Goal: when running this file (either via `python file.py` OR `python -m
# unittest file`) always show one line per test with PASS/FAIL/ERROR, and a
# final summary table that counts the totals.
#
# Why this exists:
# - `unittest.main(verbosity=2)` only prints verbose output when the file is
#   run directly. `python -m unittest` defaults to verbosity 1 (dots) unless
#   the user remembers to pass `-v`. The runner below forces verbosity 2 in
#   both invocation modes.
# - The standard `Ran N tests / OK` line is fine, but a per-test status list
#   (saved to disk too) is much more useful when scanning a long run.

class _LoggingTestResult(unittest.TextTestResult):
    """
    `TextTestResult` subclass that also records each test's outcome in a list
    so we can render a final summary table. Verbose per-test output is still
    delegated to the parent class (it prints the `... ok` / `... FAIL` line
    using `verbosity=2`).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Each entry: {"name": "TestClass.test_method", "status": "PASS" | "FAIL" | "ERROR" | "SKIP"}
        self.outcomes: list[dict] = []

    def _record(self, test, status: str) -> None:
        self.outcomes.append({"name": test.id(), "status": status})

    def addSuccess(self, test):
        super().addSuccess(test)
        self._record(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._record(test, "FAIL")

    def addError(self, test, err):
        super().addError(test, err)
        self._record(test, "ERROR")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._record(test, "SKIP")


def _print_final_summary(result: _LoggingTestResult) -> None:
    """Render a counts table + per-test status list at the end of a run."""
    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0, "SKIP": 0}
    for outcome in result.outcomes:
        counts[outcome["status"]] += 1
    total = sum(counts.values())

    print("\n" + "=" * 72)
    print("PER-TEST RESULTS")
    print("=" * 72)
    for outcome in result.outcomes:
        # Right-pad the status so the test names align in a column.
        print(f"  {outcome['status']:<6} {outcome['name']}")

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  Total tests run : {total}")
    print(f"  Passed          : {counts['PASS']}")
    print(f"  Failed          : {counts['FAIL']}")
    print(f"  Errored         : {counts['ERROR']}")
    print(f"  Skipped         : {counts['SKIP']}")
    print(f"  Overall         : {'OK' if result.wasSuccessful() else 'FAILED'}")
    print("=" * 72)


def _run_with_logging() -> bool:
    """Run every test in this module with verbose output and a summary."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2, resultclass=_LoggingTestResult)
    result = runner.run(suite)
    _print_final_summary(result)
    return result.wasSuccessful()


class TestCPRAlgo3StrategyWorker(unittest.TestCase):
    """
    CPR Algo 3 worker WIRING: observation-strike selection, signal dispatch into
    the shared ATM `enter_position` path, "no fetch while in a position", and the
    spot target/stop exit. Algo 3's multi-instrument decision LOGIC is covered by
    the generator's own suite (Signal Generators/CPR Strategy/), so the generator
    decision is stubbed here.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.worker = master_file.CPRAlgo3StrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        # Mock the resolver so no instrument-master CSV is touched.
        self.worker.contract_resolver = MagicMock()
        self.worker.contract_resolver.get_current_week_expiry.return_value = (
            date.today() + timedelta(days=3)
        )

        def fake_strike(expiry, strike, right):
            if right == "CE":
                return {
                    "security_id": 1001, "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
                    "trading_symbol": "NIFTY-22400-CE", "custom_symbol": "NIFTY 22400 CE",
                    "strike": float(strike), "option_type": "CE",
                    "expiry_date": expiry, "lot_size": 50,
                }
            return {
                "security_id": 2002, "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
                "trading_symbol": "NIFTY-22600-PE", "custom_symbol": "NIFTY 22600 PE",
                "strike": float(strike), "option_type": "PE",
                "expiry_date": expiry, "lot_size": 50,
            }

        self.worker.contract_resolver.get_option_for_strike.side_effect = fake_strike
        # The trade itself buys the ATM CE/PE (next-next expiry) via the shared path.
        self.worker.contract_resolver.get_atm_option.return_value = {
            "security_id": 49081, "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": "NIFTY-22500-CE", "custom_symbol": "NIFTY 22500 CE",
            "strike": 22500.0, "option_type": "CE",
            "expiry_date": date.today() + timedelta(days=10), "days_to_expiry": 10,
            "lot_size": 50, "spot_reference": 22500.0, "atm_strike_rounded": 22500.0,
        }
        # Seed spot + ATM-option LTPs.
        self.store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22500.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 49081): 100.0,
        })
        # A non-empty 1-min OHLC frame so the option fetch + spot snapshot are truthy.
        self._dummy = pd.DataFrame([{
            "timestamp": pd.Timestamp("2026-06-25 09:20"),
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1,
        }])
        self.broker.fetch_index_1m_ohlc.return_value = self._dummy
        self.store.update("1", self._dummy)

    def test_observation_strikes_picked_around_atm(self):
        self.assertTrue(self.worker._ensure_observation_strikes())
        self.assertEqual(self.worker.itm_ce["security_id"], 1001)
        self.assertEqual(self.worker.itm_pe["security_id"], 2002)
        # CE ~100 ITM below ATM(22500); PE ~100 above. (Spot 22500, offset 100.)
        ce_call = next(c for c in self.worker.contract_resolver.get_option_for_strike.call_args_list
                       if c.args[2] == "CE")
        pe_call = next(c for c in self.worker.contract_resolver.get_option_for_strike.call_args_list
                       if c.args[2] == "PE")
        self.assertEqual(ce_call.args[1], 22400.0)
        self.assertEqual(pe_call.args[1], 22600.0)

    def test_enter_long_dispatches_to_atm_entry(self):
        decision = master_file.CPR_ALGO3_LOGIC.CPRDecision(
            action="ENTER_LONG", strategy_name="CPR_ALGO3", signal_triggered=True,
            entry_underlying=22500.0, stop_underlying=22450.0, target_underlying=22700.0,
        )
        with patch.object(master_file.CPR_ALGO3_LOGIC, "get_latest_nifty_cpr_algo3_signal",
                          return_value=decision):
            self.worker.process_strategy_frame(self._dummy)
        self.assertTrue(self.worker.pos.active)
        self.assertEqual(self.worker.pos.direction, "LONG")
        self.assertEqual(self.worker.pos.option_security_id, 49081)  # bought the ATM leg
        self.assertEqual(self.worker.entry_submit_count, 1)

    def test_no_option_fetch_while_in_position(self):
        """While holding, the worker only checks the exit - it must not re-fetch options."""
        self.worker._ensure_observation_strikes()
        self.broker.fetch_index_1m_ohlc.reset_mock()
        self.worker.enter_position("LONG", 22500.0, 22450.0, 22700.0)
        # A fresh candle whose close has NOT hit the target or stop.
        frame = pd.DataFrame([{
            "timestamp": pd.Timestamp("2026-06-25 09:25"),
            "open": 22500.0, "high": 22510.0, "low": 22490.0, "close": 22500.0, "volume": 1,
        }])
        self.worker.process_strategy_frame(frame)
        self.broker.fetch_index_1m_ohlc.assert_not_called()
        self.assertTrue(self.worker.pos.active)

    def test_spot_target_hit_exits_long(self):
        self.worker.enter_position("LONG", 22500.0, 22450.0, 22700.0)
        self.assertTrue(self.worker.pos.active)
        self.worker._check_spot_target_stop_and_exit(22750.0)  # spot >= target
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.exit_count, 1)
        self.assertEqual(self.worker.completed_trades, 1)

    def test_spot_stop_hit_exits_long(self):
        self.worker.enter_position("LONG", 22500.0, 22450.0, 22700.0)
        self.worker._check_spot_target_stop_and_exit(22440.0)  # spot <= stop
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.exit_count, 1)

    def test_paper_by_default(self):
        self.assertFalse(self.worker.live_trading)


class TestCPRAlgo4StrategyWorker(unittest.TestCase):
    """
    CPR Algo 4 worker WIRING: engine decisions reaching the shared ATM entry,
    catch-up replay, the every-poll spot exits, the copied R1-add and two-leg
    exit mechanics, and the live-config refusals. The playbook's decision LOGIC
    is covered by the generator's own suite
    (Tests/Signal Generators/CPR Strategy/test_cpr_algo4_signal_generator.py).
    """

    TREND_LEVELS = {
        "s2": 21700.0, "s1": 21800.0, "prev_low": 21780.0, "cpr_lower": 21895.0,
        "pivot": 21900.0, "cpr_upper": 21905.0, "prev_high": 22020.0, "r1": 22000.0,
        "r2": 22100.0,
    }

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.worker = master_file.CPRAlgo4StrategyWorker(
            store=self.store, stop_event=threading.Event(), broker=self.broker
        )
        self.worker.contract_resolver = MagicMock()
        self.worker.contract_resolver.get_atm_option.return_value = {
            "security_id": 49081, "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": "NIFTY-22050-CE", "custom_symbol": "NIFTY 22050 CE",
            "strike": 22050.0, "option_type": "CE",
            "expiry_date": date.today() + timedelta(days=10), "days_to_expiry": 10,
            "lot_size": 50, "spot_reference": 22040.0, "atm_strike_rounded": 22050.0,
        }
        self.store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 22040.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 49081): 100.0,
        })
        # Wall-clock independent: the cutoff itself has a dedicated test below.
        cutoff = patch.object(self.worker, "_at_or_after_entry_cutoff", return_value=False)
        cutoff.start()
        self.addCleanup(cutoff.stop)

    # -- helpers --------------------------------------------------------------
    def _plan(self, **overrides):
        values = {
            "direction": "LONG",
            "premise": master_file.CPR_ALGO4_LOGIC.PREMISE_CONTINUATION,
            "entry": 22040.0,
            "risk": 10.0,
            "original_stop": 22030.0,
            "current_stop": 22030.0,
            "first_milestone": 22050.0,
            "following_milestone": 22060.0,
            "target": 22050.0,
            "final_target": 22098.0,
            "exit_mode": "TARGET",
        }
        values.update(overrides)
        return master_file.CPR_ALGO4_LOGIC.CPRAlgo4TradePlan(**values)

    def _open(self, plan=None):
        plan = plan or self._plan()
        self.worker._act_on_decision(
            SimpleNamespace(action="ENTER_LONG", plan=plan, reason=""), is_newest=True
        )
        self.assertTrue(self.worker.pos.active)
        return plan

    def _bar(self, clock, o, h, lo, c, **extra):
        row = {
            "timestamp": pd.Timestamp(f"2026-05-06 {clock}"),
            "open": float(o), "high": float(h), "low": float(lo), "close": float(c),
            "vwap": float(c), "rsi": 50.0, "ema5": float(c), "ema20": float(c),
            "srsi_k": 50.0, "srsi_d": 50.0, **self.TREND_LEVELS,
        }
        row.update(extra)
        return row

    def _continuation_rows(self):
        """TRENDING UP day: close below VWAP at 09:30, back above it at 09:35."""
        return [
            self._bar("09:15", 22025, 22030, 22020, 22028),
            self._bar("09:20", 22028, 22034, 22024, 22030),
            self._bar("09:25", 22030, 22036, 22026, 22032),
            self._bar("09:30", 22032, 22034, 22028, 22030, vwap=22031.0, ema5=22031.0, ema20=22028.0),
            self._bar("09:35", 22030, 22042, 22029, 22040, vwap=22032.0, rsi=58.0, ema5=22033.0, ema20=22029.0),
        ]

    @staticmethod
    def _live_state(role, *, filled=50, confirmed=None, indeterminate=False, entry_price=10.0,
                    latest_attempt=None, closing_started=False, close_price=0.0):
        confirmed_quantity = filled if confirmed is None else confirmed
        spec = master_file.LegSpec(
            strategy="CPRAlgo4", correlation_id=f"ABCD123{role}", role=role, underlying="NIFTY",
            symbol="NIFTY-LOCKED", option_type="CE", strike=25000.0, expiry=date(2026, 8, 13),
            opening_side="BUY", target_quantity=50, owner_id="EFGH5678",
        )
        closed_quantity = filled - confirmed_quantity
        return master_file.LiveLegState(
            exposure_id=f"test-{role}", spec=spec, requested_quantity=50, filled_quantity=filled,
            remaining_quantity=50 - filled, confirmed_live_quantity=confirmed_quantity,
            exposure_indeterminate=indeterminate, latest_attempt=latest_attempt,
            closing_started=closing_started,
            entry_priced_quantity=filled if entry_price > 0 else 0,
            entry_fill_notional=filled * entry_price,
            close_priced_quantity=closed_quantity if close_price > 0 else 0,
            close_fill_notional=closed_quantity * close_price,
        )

    def _live_position(self, plan=None, add_live_leg=None):
        self.worker.live_trading = True
        self.worker.pos = master_file.PaperPosition(
            active=True, direction="LONG", symbol="NIFTY-LOCKED", quantity=50,
            entry_trade_price=10.0, option_security_id=123, option_exchange_segment="NSE_FNO",
            option_right="CE", option_strike=25000.0, option_expiry=date(2026, 8, 13),
            live_leg=self._live_state("N", entry_price=10.0),
        )
        self.worker._algo4_state = master_file.CPRAlgo4TradeState(
            plan=plan or self._plan(), initial_filled_quantity=50,
            primary_entry_trade_price=10.0, add_live_leg=add_live_leg,
        )
        return self.worker._algo4_state

    # -- registration -----------------------------------------------------------
    def test_paper_by_default_and_registered(self):
        self.assertFalse(self.worker.live_trading)
        self.assertEqual(master_file.STRATEGY_ENV_PREFIX["CPRAlgo4"], "CPR_ALGO4")
        self.assertEqual(master_file._PNL_SHEET_ROW_LABELS["CPRAlgo4"], "CPR Algo 4 Strategy")

    # -- engine decisions -> shared ATM path -------------------------------------
    def test_real_engine_entry_reaches_the_shared_atm_path_once(self):
        frame = pd.DataFrame(self._continuation_rows())
        self.worker.process_strategy_frame(frame)
        self.assertTrue(self.worker.pos.active)
        self.assertEqual(self.worker.pos.direction, "LONG")
        self.assertEqual(self.worker.pos.option_security_id, 49081)
        self.assertEqual(self.worker.pos.stop_underlying, 22029.0)  # entry candle low
        self.assertEqual(self.worker.pos.target_underlying, 22051.0)  # 1R
        self.assertEqual(self.worker._algo4_state.initial_filled_quantity, self.worker.pos.quantity)
        # The same frame again feeds nothing new, so nothing is re-entered.
        self.worker.process_strategy_frame(frame)
        self.assertEqual(self.worker.entry_submit_count, 1)

    def test_replayed_bar_never_opens_exposure(self):
        # The entry bar arrives together with a later bar (a catch-up after a
        # gap): its ENTER is stale and must be ignored.
        rows = [*self._continuation_rows(), self._bar("09:40", 22040, 22044, 22036, 22041)]
        self.worker.process_strategy_frame(pd.DataFrame(rows))
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.entry_submit_count, 0)

    def test_exit_on_a_replayed_bar_is_still_honoured(self):
        self._open()
        decisions = iter([
            SimpleNamespace(action="EXIT", reason="CPR_ALGO4_SRSI_EXIT", plan=None),
            SimpleNamespace(action="HOLD", reason="", plan=None),
        ])
        self.worker.engine.on_bar = MagicMock(side_effect=lambda row, plan: next(decisions))
        self.worker.process_strategy_frame(pd.DataFrame(self._continuation_rows()[-2:]))
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.exit_count, 1)

    def test_trailing_ratchet_is_mirrored_onto_the_position(self):
        plan = self._open(self._plan(exit_mode="TRAIL", target=float("nan")))

        def ratchet(row, open_plan):
            open_plan.ratchet_stop(22040.0)
            return SimpleNamespace(action="HOLD", reason="", plan=None)

        self.worker.engine.on_bar = MagicMock(side_effect=ratchet)
        self.worker.process_strategy_frame(pd.DataFrame(self._continuation_rows()[-1:]))
        self.assertEqual(plan.current_stop, 22040.0)
        self.assertEqual(self.worker.pos.stop_underlying, 22040.0)

    # -- every-poll exits -------------------------------------------------------
    def test_every_poll_spot_stop_exits_between_bars(self):
        self._open()
        with patch.object(self.worker, "_get_underlying_spot", return_value=22035.0):
            self.assertFalse(self.worker._check_spot_boundaries())
        self.assertTrue(self.worker.pos.active)
        with patch.object(self.worker, "_get_underlying_spot", return_value=22029.5):
            self.assertTrue(self.worker._check_spot_boundaries())
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.exit_count, 1)

    def test_every_poll_target_books(self):
        self._open()
        with patch.object(self.worker, "_get_underlying_spot", return_value=22050.0):
            self.assertTrue(self.worker._check_spot_boundaries())
        self.assertFalse(self.worker.pos.active)

    def test_intrabar_exit_blocks_reentry_on_the_forming_bar(self):
        self.worker._last_fed_ts = pd.Timestamp("2026-05-06 09:35")
        self._open()
        with patch.object(self.worker, "_get_underlying_spot", return_value=22000.0):
            self.worker._check_spot_boundaries()
        self.assertEqual(self.worker.engine._blocked_entry_bar, pd.Timestamp("2026-05-06 09:40"))

    def test_one_shot_exit_is_retried_every_poll_until_flat(self):
        self._open()
        self.worker.exit_position = MagicMock()  # a live close that has not confirmed flat
        self.worker._exit_algo4("CPR_ALGO4_SRSI_EXIT")
        self.assertEqual(self.worker._pending_exit_reason, "CPR_ALGO4_SRSI_EXIT")
        self.assertTrue(self.worker._check_spot_boundaries())
        self.worker.exit_position.assert_called_with("CPR_ALGO4_SRSI_EXIT")
        self.assertEqual(self.worker.exit_position.call_count, 2)

    def test_forming_minute_is_dropped_before_resampling(self):
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(["2026-05-06 09:57", "2026-05-06 09:58", "2026-05-06 09:59"]),
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
        })
        now = datetime(2026, 5, 6, 9, 59, 30, tzinfo=master_file.IST_TIMEZONE)
        kept = master_file.CPRAlgo4StrategyWorker._completed_minutes_only(frame, now)
        self.assertEqual(list(kept["timestamp"].dt.strftime("%H:%M")), ["09:57", "09:58"])
        naive_now = datetime(2026, 5, 6, 9, 59, 30)
        self.assertEqual(len(master_file.CPRAlgo4StrategyWorker._completed_minutes_only(frame, naive_now)), 2)

    def test_frame_is_rebuilt_only_when_completed_minutes_change(self):
        minutes = pd.DataFrame({
            "timestamp": pd.date_range("2026-05-06 09:15", periods=10, freq="1min"),
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
        })
        built = pd.DataFrame({"timestamp": [pd.Timestamp("2026-05-06 09:15")]})
        with patch.object(master_file.CPR_ALGO4_LOGIC, "build_cpr_algo4_frame", return_value=built) as build:
            first = self.worker.build_strategy_frame(minutes)
            again = self.worker.build_strategy_frame(minutes.copy())  # the same completed minutes
            self.assertEqual(build.call_count, 1)
            self.assertIs(again, first)
            one_more = pd.concat(
                [minutes, minutes.tail(1).assign(timestamp=pd.Timestamp("2026-05-06 09:25"))],
                ignore_index=True,
            )
            self.worker.build_strategy_frame(one_more)
            self.assertEqual(build.call_count, 2)

    def test_no_spurious_trend_flip_log_when_a_new_session_starts(self):
        # Yesterday ended TRENDING UP; today's first bar resets the engine and
        # the day type is not known until 09:25, so nothing must be logged.
        self.worker._logged_regime_session = date(2026, 5, 5)
        self.worker._logged_trend_dir = "UP"
        self.worker.engine.on_bar(self._bar("09:15", 22025, 22030, 22020, 22028))
        with self.assertNoLogs(self.worker.log, level="INFO"):
            self.worker._log_session_state()

    def test_paper_add_is_reported_as_its_own_open_position(self):
        self._open()
        self.assertEqual([slot for slot, _ in self.worker._owned_open_positions()], ["pos"])
        self.worker._get_dealable_option_ltp = MagicMock(return_value=(114.0, True))
        self.assertTrue(self.worker._execute_scale_in())
        state = self.worker._algo4_state
        slots = dict(self.worker._owned_open_positions())
        self.assertEqual(set(slots), {"pos", "add_pos"})
        self.assertIs(slots["pos"], self.worker.pos)
        self.assertEqual(slots["add_pos"].quantity, state.add_quantity)
        self.assertEqual(slots["add_pos"].entry_trade_price, 114.0)
        # The primary position itself is untouched (the two-leg exit relies on it).
        self.assertEqual(self.worker.pos.quantity, state.initial_filled_quantity)

    def _one_poll(self):
        """Run exactly one iteration of the (shared) run loop."""

        def stop_after_this_poll():
            raise StopIteration("one poll")

        self.worker.wait_for_next_poll = stop_after_this_poll
        self.worker.minimum_source_rows = lambda: 1
        self.store.update("1", pd.DataFrame([{
            "timestamp": pd.Timestamp("2026-05-06 09:35"),
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1,
        }]))
        with patch.object(master_file, "is_before_time", return_value=False), \
                patch.object(master_file, "is_after_time", return_value=False), \
                patch.object(self.worker, "_handle_market_data_health", return_value=False), \
                self.assertRaisesRegex(StopIteration, "one poll"):
            self.worker.run()

    def test_run_checks_the_spot_stop_every_poll_before_any_bar_work(self):
        calls = MagicMock()
        calls.spot.return_value = False
        calls.build.return_value = pd.DataFrame()
        self.worker._check_spot_boundaries = calls.spot
        self.worker.build_strategy_frame = calls.build
        self._one_poll()
        self.assertEqual([name for name, _args, _kwargs in calls.mock_calls][:2], ["spot", "build"])

    def test_run_skips_bar_work_on_a_poll_that_attempted_an_exit(self):
        calls = MagicMock()
        calls.spot.return_value = True
        self.worker._check_spot_boundaries = calls.spot
        self.worker.build_strategy_frame = calls.build
        self._one_poll()
        calls.spot.assert_called_once()
        calls.build.assert_not_called()

    def test_entry_cutoff_blocks_new_entries(self):
        with patch.object(self.worker, "_at_or_after_entry_cutoff", return_value=True):
            self.worker._act_on_decision(
                SimpleNamespace(action="ENTER_LONG", plan=self._plan(), reason=""), is_newest=True
            )
        self.assertFalse(self.worker.pos.active)
        self.assertEqual(self.worker.signal_count, 1)

    # -- the R1 add ---------------------------------------------------------------
    def test_paper_add_books_the_initial_quantity_once_and_counts_in_max_loss(self):
        plan = self._open()
        state = self.worker._algo4_state
        self.worker._get_dealable_option_ltp = MagicMock(return_value=(114.0, True))
        self.assertTrue(self.worker._execute_scale_in())
        self.assertTrue(plan.scale_in_used)
        self.assertEqual(state.add_quantity, state.initial_filled_quantity)
        self.assertFalse(self.worker._execute_scale_in())
        quantity = state.initial_filled_quantity
        with patch.object(self.worker, "_get_option_ltp", return_value=90.0):
            expected = (90.0 - self.worker.pos.entry_trade_price) * quantity + (90.0 - 114.0) * quantity
            self.assertAlmostEqual(self.worker._get_open_position_pnl(), expected)

    def test_add_refused_for_short_sideways_or_disabled(self):
        logic = master_file.CPR_ALGO4_LOGIC
        cases = {
            "short": (self._plan(direction="SHORT", current_stop=22060.0, original_stop=22060.0), None),
            "sideways": (self._plan(premise=logic.PREMISE_SIDEWAYS), None),
            "disabled": (self._plan(), logic.CPRAlgo4Config(scale_in_enabled=False)),
        }
        for label, (plan, config) in cases.items():
            with self.subTest(label):
                if config is not None:
                    self.worker.config = config
                self.worker.pos = master_file.PaperPosition(
                    active=True, direction=plan.direction, quantity=50, entry_trade_price=10.0,
                    option_security_id=123, option_exchange_segment="NSE_FNO",
                )
                self.worker._algo4_state = master_file.CPRAlgo4TradeState(plan=plan, initial_filled_quantity=50)
                self.worker._get_dealable_option_ltp = MagicMock(return_value=(114.0, True))
                self.assertFalse(self.worker._execute_scale_in())
                self.assertFalse(plan.scale_in_used)
                self.worker._get_dealable_option_ltp.assert_not_called()

    def test_live_partial_or_unknown_add_is_never_retried(self):
        for status in (master_file.OrderStatus.PARTIAL, master_file.OrderStatus.UNKNOWN):
            with self.subTest(status=status):
                plan = self._plan()
                state = self._live_position(plan)
                self.worker._get_dealable_option_ltp = MagicMock(return_value=(11.0, True))
                filled = 25 if status is master_file.OrderStatus.PARTIAL else 0
                add_state = self._live_state("A", filled=filled, indeterminate=True, entry_price=12.0)

                def place(_side, leg, *, opens_exposure, outcome=add_state, outcome_status=status,
                          outcome_filled=filled):
                    self.assertTrue(opens_exposure)
                    self.assertEqual(leg["role"], "A")
                    self.assertEqual(leg["quantity"], 50)
                    leg["live_leg"] = outcome
                    return master_file.OrderResult(
                        order_id="ADD", requested_quantity=50, filled_quantity=outcome_filled,
                        remaining_quantity=50 - outcome_filled, status=outcome_status,
                        broker_state=outcome_status.value, reason="synthetic",
                        average_fill_price=12.0 if outcome_filled else 0.0,
                    )

                self.worker._place_real_leg = MagicMock(side_effect=place)
                self.assertFalse(self.worker._execute_scale_in())
                self.assertTrue(plan.scale_in_used)
                self.assertIs(state.add_live_leg, add_state)
                self.assertFalse(self.worker._execute_scale_in())
                self.assertEqual(self.worker._place_real_leg.call_count, 1)

    def test_unknown_live_add_counts_its_full_risk_quantity(self):
        add_state = self._live_state("A", filled=0, indeterminate=True, entry_price=0.0)
        state = self._live_position(add_live_leg=add_state)
        state.add_entry_trade_price = 11.0
        with patch.object(self.worker, "_get_option_ltp", return_value=8.0):
            expected = (8.0 - 10.0) * 50 + (8.0 - 11.0) * int(add_state.risk_quantity)
            self.assertAlmostEqual(self.worker._get_open_position_pnl(), expected)
        self.assertGreater(add_state.risk_quantity, 0)

    def test_two_live_legs_keep_state_until_both_are_confirmed_flat(self):
        add_open = self._live_state("A", filled=25, entry_price=12.0)
        state = self._live_position(add_live_leg=add_open)
        state.add_quantity = 25
        self.worker.store.unregister_option_subscription = MagicMock()
        self.worker._get_dealable_option_ltp = MagicMock(return_value=(8.0, True))

        def attempt(tag, requested, filled, status, terminal):
            return OrderAttempt(
                intent=master_file.OrderIntent.CLOSE, sequence=2, order_tag=tag,
                requested_quantity=requested, filled_quantity=filled,
                remaining_quantity=requested - filled, order_id=tag, status=status,
                broker_state=status.value, reason="synthetic", terminal=terminal,
                average_fill_price=8.0,
            )

        filled_status = master_file.OrderStatus.FILLED
        primary_flat = self._live_state(
            "N", confirmed=0, latest_attempt=attempt("N", 50, 50, filled_status, True),
            closing_started=True, close_price=8.0,
        )
        add_still_open = self._live_state(
            "A", filled=25, confirmed=15, entry_price=12.0,
            latest_attempt=attempt("A1", 25, 10, master_file.OrderStatus.PARTIAL, False),
            closing_started=True, close_price=8.0,
        )
        add_flat = self._live_state(
            "A", filled=25, confirmed=0, entry_price=12.0,
            latest_attempt=attempt("A2", 15, 15, filled_status, True),
            closing_started=True, close_price=8.0,
        )
        rounds = {"add": 0}

        def close_leg(_side, leg, *, opens_exposure):
            self.assertFalse(opens_exposure)
            if leg["role"] == "N":
                leg["live_leg"] = primary_flat
            else:
                leg["live_leg"] = add_still_open if rounds["add"] == 0 else add_flat
                rounds["add"] += 1
            return self.worker._synthetic_order_result(
                int(leg["quantity"]), filled_status, "synthetic close", filled_quantity=int(leg["quantity"])
            )

        self.worker._place_real_leg = MagicMock(side_effect=close_leg)
        self.worker._exit_algo4("CPR_ALGO4_STOP")
        self.assertTrue(self.worker.pos.active)
        self.assertIs(self.worker._algo4_state, state)
        self.assertEqual(self.worker._pending_exit_reason, "CPR_ALGO4_STOP")
        self.worker.store.unregister_option_subscription.assert_not_called()

        self.assertTrue(self.worker._check_spot_boundaries())  # the retry
        self.assertFalse(self.worker.pos.active)
        self.assertIsNone(self.worker._algo4_state)
        self.assertIsNone(self.worker._pending_exit_reason)
        self.assertEqual(self.worker.completed_trades, 1)
        # Primary (8-10)*50 plus add (8-12)*25.
        self.assertAlmostEqual(self.worker.realized_pnl, -200.0)
        self.worker.store.unregister_option_subscription.assert_called_once()

    # -- live configuration ---------------------------------------------------------
    def _algo4_errors(self):
        errors = master_file._live_config_errors(self.worker, "CPR_ALGO4")
        return [error for error in errors if "ALGO4" in error or "Algo 4" in error]

    def test_default_configuration_is_live_valid(self):
        self.assertEqual(self._algo4_errors(), [])

    def test_unknown_exit_mode_runs_paper_as_target_but_blocks_live(self):
        with patch.object(master_file, "CPR_ALGO4_EXIT_MODE_RAW", "SOMETIMES"):
            self.assertIn("CPR_ALGO4_EXIT_MODE must be TARGET or TRAIL", self._algo4_errors())
        self.assertEqual(master_file.CPR_ALGO4_EXIT_MODE, "TARGET")

    def test_entry_cutoff_must_sit_between_start_and_square_off(self):
        for hour, minute in ((9, 0), (15, 30)):
            with self.subTest(cutoff=(hour, minute)), \
                    patch.object(master_file, "CPR_ALGO4_ENTRY_CUTOFF_HOUR", hour), \
                    patch.object(master_file, "CPR_ALGO4_ENTRY_CUTOFF_MINUTE", minute):
                self.assertTrue(self._algo4_errors())

    def test_impossible_cutoff_falls_back_for_paper_and_is_reported_for_live(self):
        with patch.object(master_file, "CPR_ALGO4_ENTRY_CUTOFF_HOUR", 25):
            config, error = master_file._build_cpr_algo4_config()
        self.assertTrue(error)
        self.assertEqual(config.entry_cutoff, master_file.dt_time(15, 0))
        with patch.object(master_file, "CPR_ALGO4_CONFIG_ERROR", error):
            self.assertTrue(any("configuration was rejected" in e for e in self._algo4_errors()))


class TestStartupLiveExposureWiring(unittest.TestCase):
    """Prove that startup cannot enable a worker before both books are safe."""

    class _Worker:
        def __init__(self, strategy_name: str) -> None:
            self.strategy_name = strategy_name
            # Starting true makes the test prove that the startup helper first
            # clears stale state rather than relying on constructor defaults.
            self.live_trading = True
            self.lots = 1
            self.max_loss = 5500.0
            self.trading_start_hour = 9
            self.trading_start_minute = 15
            self.square_off_hour = 15
            self.square_off_minute = 15

    class _Client:
        def __init__(
            self,
            workers,
            *,
            orders,
            positions,
            login_ok: bool = True,
            preload_ok: bool = True,
        ) -> None:
            self.workers = workers
            self.orders = orders
            self.positions = positions
            self.login_ok = login_ok
            self.preload_ok = preload_ok
            self.calls = []
            self.mutations = []

        def _record_read(self, name: str) -> None:
            # Login, preload and both reconciliation reads must all happen while
            # every strategy is still paper-only.
            if any(worker.live_trading for worker in self.workers):
                raise AssertionError(f"{name} ran after a live worker was enabled")
            self.calls.append(name)

        def ensure_logged_in(self):
            self._record_read("login")
            return self.login_ok

        def preload_scrip_master(self):
            self._record_read("preload")
            return self.preload_ok

        def list_open_orders(self):
            self._record_read("orders")
            return self.orders

        def list_open_positions(self):
            self._record_read("positions")
            return self.positions

        def place_market_order(self, *args, **kwargs):
            self.mutations.append("place_market_order")
            raise AssertionError("startup must not place orders")

        def cancel_order(self, *args, **kwargs):
            self.mutations.append("cancel_order")
            raise AssertionError("startup must not cancel orders")

        def recover(self, *args, **kwargs):
            self.mutations.append("recover")
            raise AssertionError("startup must not recover broker state")

    def _workers_and_store(self):
        workers = [self._Worker("Renko"), self._Worker("EMA")]
        return workers, master_file.SharedMarketDataStore()

    def _live_env(self, name, default=False):
        del default
        return name == "RENKO_LIVE_TRADING"

    def test_clean_books_enable_only_intended_candidates_after_preload(self):
        workers, store = self._workers_and_store()

        def checked_env(name, default=False):
            self.assertTrue(all(not worker.live_trading for worker in workers))
            return self._live_env(name, default)

        client = self._Client(
            workers,
            orders=BrokerQueryResult.success(()),
            positions=BrokerQueryResult.success(()),
            # A symbol-master failure is non-fatal, but the attempt must still
            # finish before either broker book is audited.
            preload_ok=False,
        )
        with patch.object(master_file, "_env_bool", side_effect=checked_env):
            live_count, audit = master_file._configure_startup_live_trading(
                workers,
                store,
                master_live=True,
                client=client,
            )

        self.assertEqual(client.calls, ["login", "preload", "orders", "positions"])
        self.assertEqual([worker.live_trading for worker in workers], [True, False])
        self.assertEqual(live_count, 1)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertIs(store.startup_exposure_audit, audit)
        self.assertEqual(client.mutations, [])

    def test_open_order_blocks_every_candidate_and_queues_safe_alert(self):
        from Dependencies.broker_contract import OpenOrder

        workers, store = self._workers_and_store()
        client = self._Client(
            workers,
            orders=BrokerQueryResult.success(
                (
                    OpenOrder(
                        order_id="SECRET-ORDER-ID",
                        symbol="NIFTY16JUL2622500CE",
                        side="BUY",
                        requested_quantity=50,
                        filled_quantity=10,
                        remaining_quantity=40,
                        broker_state="OPEN",
                    ),
                )
            ),
            positions=BrokerQueryResult.success(()),
        )
        with patch.object(master_file, "_env_bool", side_effect=self._live_env):
            live_count, audit = master_file._configure_startup_live_trading(
                workers,
                store,
                master_live=True,
                client=client,
            )

        self.assertEqual(live_count, 0)
        self.assertTrue(all(not worker.live_trading for worker in workers))
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(client.calls, ["login", "preload", "orders", "positions"])
        self.assertEqual(client.mutations, [])
        self.assertTrue(store.execution_safety.entry_freeze_snapshot()[0])

        event_queue = master_file.queue.Queue()
        self.assertTrue(master_file._enqueue_startup_exposure_alert(audit, event_queue))
        alert = event_queue.get_nowait()
        self.assertEqual(alert["action"], "STARTUP_LIVE_BLOCKED")
        self.assertIn("Broker reported 1 open order.", alert["reason"])
        self.assertNotIn("SECRET-ORDER-ID", repr(alert))

    def test_indeterminate_book_blocks_live_without_broker_mutation(self):
        workers, store = self._workers_and_store()
        client = self._Client(
            workers,
            orders=BrokerQueryResult.indeterminate("token=DO-NOT-LOG"),
            positions=BrokerQueryResult.success(()),
        )
        with patch.object(master_file, "_env_bool", side_effect=self._live_env):
            live_count, audit = master_file._configure_startup_live_trading(
                workers,
                store,
                master_live=True,
                client=client,
            )

        self.assertEqual(live_count, 0)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(client.calls, ["login", "preload", "orders", "positions"])
        self.assertEqual(client.mutations, [])
        self.assertNotIn("DO-NOT-LOG", repr(audit))

    def test_missing_client_or_failed_login_stays_paper(self):
        for case in ("missing", "login_failed"):
            with self.subTest(case=case):
                workers, store = self._workers_and_store()
                client = None
                if case == "login_failed":
                    client = self._Client(
                        workers,
                        orders=BrokerQueryResult.success(()),
                        positions=BrokerQueryResult.success(()),
                        login_ok=False,
                    )
                with patch.object(master_file, "_env_bool", side_effect=self._live_env):
                    live_count, audit = master_file._configure_startup_live_trading(
                        workers,
                        store,
                        master_live=True,
                        client=client,
                    )

                self.assertEqual(live_count, 0)
                self.assertTrue(all(not worker.live_trading for worker in workers))
                self.assertIsNotNone(audit)
                self.assertFalse(audit.safe_to_enable_live)
                self.assertIs(store.startup_exposure_audit, audit)
                self.assertTrue(store.execution_safety.entry_freeze_snapshot()[0])
                if client is not None:
                    self.assertEqual(client.calls, ["login"])
                    self.assertEqual(client.mutations, [])

    def test_invalid_numeric_live_config_skips_broker_login_and_stays_paper(self):
        workers = [self._Worker("Renko")]
        store = master_file.SharedMarketDataStore()
        client = self._Client(
            workers,
            orders=BrokerQueryResult.success(()),
            positions=BrokerQueryResult.success(()),
        )
        with (
            patch.dict(os.environ, {"RENKO_MAX_LOSS": "not-a-number"}),
            patch.object(master_file, "_env_bool", side_effect=self._live_env),
        ):
            live_count, audit = master_file._configure_startup_live_trading(
                workers,
                store,
                master_live=True,
                client=client,
            )

        self.assertEqual(live_count, 0)
        self.assertFalse(workers[0].live_trading)
        self.assertEqual(client.calls, [])
        self.assertIsNotNone(audit)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertIn("RENKO_MAX_LOSS", " ".join(audit.evidence))

    def test_one_invalid_requested_strategy_blocks_every_live_candidate(self):
        workers = [self._Worker("Renko"), self._Worker("EMA")]
        store = master_file.SharedMarketDataStore()
        client = self._Client(
            workers,
            orders=BrokerQueryResult.success(()),
            positions=BrokerQueryResult.success(()),
        )
        with (
            patch.dict(os.environ, {"RENKO_MAX_LOSS": "invalid"}),
            patch.object(
                master_file,
                "_env_bool",
                side_effect=lambda name, default=False: name
                in {"RENKO_LIVE_TRADING", "EMA_LIVE_TRADING"},
            ),
        ):
            live_count, audit = master_file._configure_startup_live_trading(
                workers,
                store,
                master_live=True,
                client=client,
            )

        self.assertEqual(live_count, 0)
        self.assertTrue(all(not worker.live_trading for worker in workers))
        self.assertEqual(client.calls, [])
        self.assertIsNotNone(audit)
        self.assertFalse(audit.safe_to_enable_live)

    def test_nonpositive_lots_and_bad_cutoff_disable_only_live_mode(self):
        worker = self._Worker("Renko")
        worker.lots = 0
        worker.square_off_hour = 25

        errors = master_file._live_config_errors(worker, "RENKO")

        self.assertTrue(any("lots" in error.lower() for error in errors))
        self.assertTrue(any("cutoff" in error.lower() for error in errors))
        # Virtual/paper worker construction is intentionally unaffected.
        self.assertTrue(worker.live_trading)

    def test_shared_hedged_clock_env_names_are_strictly_validated(self):
        for strategy_name, prefix in (
            ("SupertrendBullish", "BULLISH"),
            ("DonchianBearish", "BEARISH"),
        ):
            with self.subTest(strategy_name=strategy_name):
                worker = self._Worker(strategy_name)
                with patch.dict(
                    os.environ,
                    {"SUPERTREND_SQUARE_OFF_HOUR": "not-an-hour"},
                ):
                    errors = master_file._live_config_errors(worker, prefix)

                self.assertIn(
                    "SUPERTREND_SQUARE_OFF_HOUR is not numeric",
                    errors,
                )

    def test_malformed_raw_trading_start_cannot_hide_behind_default(self):
        worker = self._Worker("Renko")
        with patch.dict(os.environ, {"RENKO_TRADING_START_HOUR": "bad"}):
            errors = master_file._live_config_errors(worker, "RENKO")

        self.assertIn("RENKO_TRADING_START_HOUR is not numeric", errors)

    def test_option_ltp_freshness_bound_is_strictly_validated_for_live(self):
        """A non-finite or non-positive global bound cannot disable stale-price safety."""
        worker = self._Worker("Renko")
        for raw in ("0", "-1", "nan", "inf", "not-a-number"):
            with self.subTest(raw=raw), patch.dict(
                os.environ,
                {"MARKET_DATA_MAX_LTP_AGE_SECONDS": raw},
            ):
                errors = master_file._live_config_errors(worker, "RENKO")

            self.assertTrue(
                any("MARKET_DATA_MAX_LTP_AGE_SECONDS" in error for error in errors),
                f"{raw!r} must block live trading, got {errors}",
            )

    def test_resolved_option_ltp_freshness_bound_fails_closed_for_live(self):
        worker = self._Worker("Renko")
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value), patch.object(
                master_file,
                "MARKET_DATA_MAX_LTP_AGE_SECONDS",
                value,
            ):
                errors = master_file._live_config_errors(worker, "RENKO")

            self.assertIn(
                "resolved MARKET_DATA_MAX_LTP_AGE_SECONDS must be finite and positive",
                errors,
            )

    def test_sl_hunting_entry_controls_are_strictly_validated_for_live(self):
        """Malformed cooldown/cutoff text cannot hide behind paper defaults."""
        worker = self._Worker("SL Hunting AI")
        worker.no_new_entry_hour = 12
        worker.no_new_entry_minute = 0
        cases = {
            "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES": "-1",
            "SL_HUNTING_NO_NEW_ENTRY_HOUR": "24",
            "SL_HUNTING_NO_NEW_ENTRY_MINUTE": "60",
        }
        for name, raw in cases.items():
            with self.subTest(name=name), patch.dict(os.environ, {name: raw}):
                errors = master_file._live_config_errors(worker, "SL_HUNTING")

            self.assertTrue(
                any(name in error for error in errors),
                f"{name}={raw!r} must block live trading, got {errors}",
            )

    def test_sl_hunting_resolved_entry_controls_fail_closed_for_live(self):
        """Forgiving paper values cannot reach live mode after resolution."""
        worker = self._Worker("SL Hunting AI")
        worker.no_new_entry_hour = 24
        worker.no_new_entry_minute = 0
        with patch.object(
            master_file,
            "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES",
            -1,
            create=True,
        ):
            errors = master_file._live_config_errors(worker, "SL_HUNTING")

        self.assertIn(
            "resolved SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES must be a "
            "non-negative integer",
            errors,
        )
        self.assertIn(
            "resolved SL Hunting no-new-entry cutoff must be a valid HH:MM value",
            errors,
        )

    def test_valid_risk_budget_settings_pass_the_live_gate(self):
        """A clean config must not be refused for its own risk budget or lot cap.

        The sibling tests only prove an error APPEARS for a bad value, so they
        stayed green when the split moved `<PREFIX>_RISK_BUDGET` / `_MAX_LOTS`
        out of the module whose `globals()` the gate read: every risk-budget
        strategy was then refused live with a "resolved ..." error. This pins
        the other direction -- the resolved defaults are accepted.
        """
        workers = {
            "PROFIT_SHOOTER": "ProfitShooter",
            "GOLDMINE": "Goldmine",
            "MONEY_MACHINE": "MoneyMachine",
            "SL_HUNTING": "SL Hunting AI",
        }
        for prefix, strategy_name in workers.items():
            worker = self._Worker(strategy_name)
            worker.no_new_entry_hour = 10
            worker.no_new_entry_minute = 30
            with self.subTest(prefix=prefix):
                errors = master_file._live_config_errors(worker, prefix)
                resolved = [error for error in errors if error.startswith("resolved ")]
                self.assertEqual(resolved, [], f"{prefix}: {errors}")

    def test_risk_budget_max_lots_must_be_a_positive_integer_for_live(self):
        worker = self._Worker("ProfitShooter")
        with patch.dict(os.environ, {"PROFIT_SHOOTER_MAX_LOTS": "2.5"}):
            errors = master_file._live_config_errors(worker, "PROFIT_SHOOTER")

        self.assertIn(
            "PROFIT_SHOOTER_MAX_LOTS must be a positive integer",
            errors,
        )

    def test_resolved_risk_budget_max_lots_fails_closed_for_live(self):
        worker = self._Worker("MoneyMachine")
        with patch.object(master_file, "MONEY_MACHINE_MAX_LOTS", 0):
            errors = master_file._live_config_errors(worker, "MONEY_MACHINE")

        self.assertIn(
            "resolved MONEY_MACHINE_MAX_LOTS must be a positive integer",
            errors,
        )

    def test_malformed_size_multiplier_blocks_live_trading(self):
        """The multiplier scales lots, budget, cap AND max-loss together, so a
        malformed one must REFUSE live rather than fall back to 1 and trade a
        size the operator did not configure. (Paper still falls back to 1.)"""
        worker = self._Worker("Renko")
        for raw in ("0", "-1", "2.5", "26", "two"):
            with self.subTest(raw=raw), patch.dict(
                os.environ, {"RENKO_SIZE_MULTIPLIER": raw}
            ):
                errors = master_file._live_config_errors(worker, "RENKO")

            self.assertTrue(
                any("RENKO_SIZE_MULTIPLIER" in error for error in errors),
                f"{raw!r} must block live trading, got {errors}",
            )

    def test_valid_and_absent_size_multipliers_are_accepted_for_live(self):
        worker = self._Worker("Renko")
        for raw in ("1", "2", "25"):
            with self.subTest(raw=raw), patch.dict(
                os.environ, {"RENKO_SIZE_MULTIPLIER": raw}
            ):
                errors = master_file._live_config_errors(worker, "RENKO")

            self.assertFalse(
                any("SIZE_MULTIPLIER" in error for error in errors),
                f"{raw!r} is valid but was rejected: {errors}",
            )


class TestStrategySizeMultiplier(unittest.TestCase):
    """`<PREFIX>_SIZE_MULTIPLIER` scales one strategy's whole size/risk set.

    The multiplier exists so position size can grow with the account by editing
    ONE number per strategy. Because it moves real-money size in both
    directions, the tests below pin three separate properties: the default is a
    no-op, a valid multiplier scales every size-bearing knob exactly once, and
    a malformed one can never quietly resize a live strategy.
    """

    @staticmethod
    def _without(*names):
        """Patch os.environ with the given keys guaranteed ABSENT."""
        patcher = patch.dict(os.environ)
        patcher.start()
        for name in names:
            os.environ.pop(name, None)
        return patcher

    def test_absent_multiplier_is_a_no_op(self):
        """The safety-critical case: an unset multiplier must leave every knob
        byte-identical to the pre-feature behaviour."""
        patcher = self._without("RENKO_SIZE_MULTIPLIER", "GOLDMINE_SIZE_MULTIPLIER")
        self.addCleanup(patcher.stop)

        self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 1)
        self.assertEqual(
            master_file._scaled_int("RENKO", "RENKO_LOTS", 1),
            master_file._env_int("RENKO_LOTS", 1),
        )
        self.assertEqual(
            master_file._scaled_float("GOLDMINE", "GOLDMINE_RISK_BUDGET", 2500.0),
            master_file._env_float("GOLDMINE_RISK_BUDGET", 2500.0),
        )

    def test_whole_number_multiplier_scales_lots_budget_cap_and_max_loss(self):
        """The operator's own figures: 5 lots -> 10, Rs.5,500 -> Rs.11,000."""
        with patch.dict(
            os.environ,
            {
                "GOLDMINE_SIZE_MULTIPLIER": "2",
                "RENKO_SIZE_MULTIPLIER": "2",
            },
        ):
            self.assertEqual(master_file._strategy_size_multiplier("GOLDMINE"), 2)
            # Lot cap 5 -> 10.
            self.assertEqual(
                master_file._scaled_int("GOLDMINE", "GOLDMINE_MAX_LOTS", 5), 10
            )
            # Per-trade budget 2500 -> 5000.
            self.assertEqual(
                master_file._scaled_float("GOLDMINE", "GOLDMINE_RISK_BUDGET", 2500.0),
                5000.0,
            )
            # Daily kill-switch 5500 -> 11000.
            self.assertEqual(
                master_file._scaled_float("RENKO", "RENKO_MAX_LOSS", 5500.0),
                11000.0,
            )

    def test_multiplier_is_scoped_to_its_own_strategy(self):
        """Per-strategy only: scaling one worker must not touch any other."""
        with patch.dict(os.environ, {"RENKO_SIZE_MULTIPLIER": "3"}):
            self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 3)
            self.assertEqual(master_file._strategy_size_multiplier("EMA"), 1)

    def test_signal_gen_ops_scales_lots_and_daily_max_loss(self):
        """One helper feeds 14 workers (13 ported + SL Hunting), so its two
        size-bearing values must both scale -- and the max-loss must scale
        exactly ONCE despite being a capital x percentage product."""
        env = {
            "SMA_CROSSOVER_LOTS": "2",
            "SMA_CROSSOVER_STARTING_CAPITAL": "600000",
            "SMA_CROSSOVER_DAILY_MAX_LOSS_PCT": "0.03",
        }
        with patch.dict(os.environ, {**env, "SMA_CROSSOVER_SIZE_MULTIPLIER": "1"}):
            base = master_file._signal_gen_ops("SMA_CROSSOVER")
        with patch.dict(os.environ, {**env, "SMA_CROSSOVER_SIZE_MULTIPLIER": "3"}):
            scaled = master_file._signal_gen_ops("SMA_CROSSOVER")

        self.assertEqual(base["lots"], 2)
        self.assertEqual(scaled["lots"], 6)
        self.assertAlmostEqual(base["max_loss"], 18000.0)
        self.assertAlmostEqual(scaled["max_loss"], 54000.0)
        # Non-size knobs are untouched.
        self.assertEqual(base["poll_seconds"], scaled["poll_seconds"])
        self.assertEqual(base["square_off_hour"], scaled["square_off_hour"])

    def test_malformed_values_fall_back_to_one_for_paper(self):
        """Forgiving like _env_int/_env_float: a typo must not crash a paper
        run, and must never resolve to a SMALLER-or-larger surprise size."""
        for raw in ("0", "-1", "2.5", "30", "two", "", "  "):
            with self.subTest(raw=raw), patch.dict(
                os.environ, {"RENKO_SIZE_MULTIPLIER": raw}
            ):
                self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 1)

    def test_ceiling_is_twenty_five_inclusive(self):
        """25 is accepted; 26 falls back to 1 rather than sizing at 26x."""
        with patch.dict(os.environ, {"RENKO_SIZE_MULTIPLIER": "25"}):
            self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 25)
        with patch.dict(os.environ, {"RENKO_SIZE_MULTIPLIER": "26"}):
            self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 1)
        self.assertEqual(master_file.MAX_SIZE_MULTIPLIER, 25)

    def test_delta20_absolute_cap_is_never_double_scaled(self):
        """DELTA20_MAX_LOSS is PER_LOT x LOTS, so it inherits the multiplier
        through LOTS. Scaling PER_LOT as well would square it (M^2)."""
        self.assertAlmostEqual(
            master_file.DELTA20_MAX_LOSS,
            master_file.DELTA20_MAX_LOSS_PER_LOT * master_file.DELTA20_LOTS,
        )

    def test_every_size_knob_is_wired_through_the_scaled_helpers(self):
        """Drift guard: a strategy added later must not read a size knob with
        the raw _env_* helpers, or its multiplier would silently do nothing.

        Deliberately excluded: *_MAX_LOSS_PER_LOT (a per-lot figure whose
        absolute cap already scales via LOTS) and *_STARTING_CAPITAL /
        *_DAILY_MAX_LOSS_PCT (their PRODUCT carries the multiplier instead).
        """
        source_paths = [RUNTIME_DIR / "config.py", *sorted((RUNTIME_DIR / "workers").glob("*.py"))]
        source = "\n".join(path.read_text(encoding="utf-8") for path in source_paths)
        unscaled = re.findall(
            r"^[A-Z][A-Z0-9_]*_(?:LOTS|MAX_LOTS|RISK_BUDGET|MAX_LOSS) = _env_(?:int|float)\(.*$",
            source,
            flags=re.MULTILINE,
        )
        self.assertEqual(
            unscaled,
            [],
            "these size knobs bypass the size multiplier: " + "; ".join(unscaled),
        )

    def test_risk_budget_sizing_doubles_the_accepted_lots(self):
        """End-to-end through the real sizing authority: a setup that takes 3
        lots unscaled takes 6 at 2x, and still respects the scaled budget."""
        entry, stop, lot_size = 24300.0, 24290.0, 75  # one lot risks Rs.750

        base = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=2500.0, max_lots=5
        )
        scaled = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=5000.0, max_lots=10
        )

        self.assertEqual(base.lots, 3)
        self.assertEqual(scaled.lots, 6)
        self.assertEqual(scaled.quantity, 2 * base.quantity)
        self.assertLessEqual(scaled.total_risk, 5000.0)

    def test_scaled_budget_may_exceed_a_pure_multiple_but_stays_inside_it(self):
        """Documented consequence: floor(M*b/r) >= M*floor(b/r). A 2x of a
        Rs.2,500 budget against a Rs.1,500 one-lot risk gives 3 lots, not 2 --
        more than a pure doubling, yet still strictly within the scaled budget."""
        entry, stop, lot_size = 24300.0, 24280.0, 75  # one lot risks Rs.1500

        base = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=2500.0, max_lots=5
        )
        scaled = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=5000.0, max_lots=10
        )

        self.assertEqual(base.lots, 1)
        self.assertEqual(scaled.lots, 3)
        self.assertGreater(scaled.lots, 2 * base.lots)
        self.assertLessEqual(scaled.total_risk, 5000.0)


class TestCoordinatedShutdownSupervisor(unittest.TestCase):
    """Process finalization is forbidden until local and broker books are flat."""

    class _RuntimeWorker:
        def __init__(self, *, start_error=None, interrupt_shutdown_once=False):
            self.start_error = start_error
            self.interrupt_shutdown_once = interrupt_shutdown_once
            self.started = False
            self.alive = False
            self.shutdown_requests = []

        def start(self):
            if self.start_error is not None:
                raise self.start_error
            self.started = True
            self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            if self.shutdown_requests:
                self.alive = False

        def request_worker_shutdown(self, reason):
            if self.interrupt_shutdown_once:
                self.interrupt_shutdown_once = False
                raise KeyboardInterrupt
            self.shutdown_requests.append(reason)

    class _ShutdownClient:
        def __init__(self, audits):
            self.is_logged_in = True
            self._audits = list(audits)
            self.logout_calls = 0

        def list_open_orders(self):
            outcome = self._audits[0]
            return outcome[0]

        def list_open_positions(self):
            outcome = self._audits.pop(0) if len(self._audits) > 1 else self._audits[0]
            return outcome[1]

        def logout(self):
            self.logout_calls += 1

    @staticmethod
    def _flat_books():
        return (BrokerQueryResult.success(()), BrokerQueryResult.success(()))

    @staticmethod
    def _indeterminate_books():
        return (
            BrokerQueryResult.indeterminate("status timeout"),
            BrokerQueryResult.success(()),
        )

    @staticmethod
    def _store_with_tracked_leg():
        """Build a store whose execution ledger tracks one unresolved live leg."""
        from Dependencies.execution_ledger import LegSpec

        store = master_file.SharedMarketDataStore()
        spec = LegSpec(
            strategy="Renko",
            correlation_id="ABCD1234",
            role="N",
            underlying="NIFTY",
            symbol="NIFTY16JUL2622500CE",
            option_type="CE",
            strike=22500.0,
            expiry=None,
            opening_side="BUY",
            target_quantity=75,
        )
        state = store.execution_ledger.register(spec)
        return store, state

    @staticmethod
    def _flatten_tracked_leg(store, state):
        """Resolve the tracked leg with a terminal zero-fill rejection (flat)."""
        from Dependencies.broker_contract import OrderResult, OrderStatus
        from Dependencies.execution_ledger import OrderIntent

        handle = store.execution_ledger.start_attempt(
            state.exposure_id, OrderIntent.OPEN, 75
        )
        store.execution_ledger.apply_result(
            handle,
            OrderResult(
                order_id="TEST-FLAT-1",
                requested_quantity=75,
                filled_quantity=0,
                remaining_quantity=75,
                status=OrderStatus.REJECTED,
                broker_state="REJECTED",
                reason="test rejection",
            ),
        )

    def test_ctrl_c_requests_worker_shutdown_without_setting_terminal_event(self):
        workers = [MagicMock(), MagicMock()]
        terminal_event = threading.Event()

        count = master_file._request_worker_shutdown(workers, "KEYBOARD_INTERRUPT")

        self.assertEqual(count, 2)
        self.assertFalse(terminal_event.is_set())
        for worker in workers:
            worker.request_worker_shutdown.assert_called_once_with("KEYBOARD_INTERRUPT")

    def test_partial_thread_start_failure_still_coordinates_started_worker(self):
        fetcher = MagicMock()
        first = self._RuntimeWorker()
        second = self._RuntimeWorker(start_error=RuntimeError("start failed"))

        natural_eod = master_file._start_and_supervise_runtime_threads(
            fetcher,
            None,
            [first, second],
        )

        self.assertFalse(natural_eod)
        self.assertTrue(first.started)
        self.assertFalse(first.alive)
        self.assertEqual(first.shutdown_requests, ["SUPERVISOR_EXCEPTION"])

    def test_interrupt_during_shutdown_request_is_ignored_until_worker_stops(self):
        fetcher = MagicMock()
        worker = self._RuntimeWorker(interrupt_shutdown_once=True)

        def interrupt_after_start():
            worker.started = True
            worker.alive = True
            raise KeyboardInterrupt

        worker.start = interrupt_after_start

        natural_eod = master_file._start_and_supervise_runtime_threads(
            fetcher,
            None,
            [worker],
        )

        self.assertFalse(natural_eod)
        self.assertFalse(worker.alive)
        self.assertEqual(worker.shutdown_requests, ["KEYBOARD_INTERRUPT"])

    def test_wait_retries_until_runner_ledger_confirms_flat(self):
        """Unresolved RUNNER exposure blocks; account books never block here."""

        client = self._ShutdownClient([self._indeterminate_books()])
        store, state = self._store_with_tracked_leg()
        sleeps = []

        def flattening_sleep(delay):
            sleeps.append(delay)
            self._flatten_tracked_leg(store, state)

        flat = master_file._wait_for_shutdown_account_flat(
            store,
            client,
            sleep=flattening_sleep,
            max_attempts=3,
        )

        self.assertTrue(flat)
        self.assertEqual(sleeps, [1.0])

    def test_permanent_runner_exposure_never_allows_clean_finalization(self):
        client = self._ShutdownClient([self._flat_books()])
        store, _state = self._store_with_tracked_leg()
        sleeps = []

        flat = master_file._wait_for_shutdown_account_flat(
            store,
            client,
            sleep=sleeps.append,
            max_attempts=4,
        )

        self.assertFalse(flat)
        self.assertEqual(sleeps, [1.0, 2.0, 5.0])

    def test_missing_client_after_live_session_is_not_treated_as_flat(self):
        store = master_file.SharedMarketDataStore()
        store.live_session_started = True

        audit = master_file._advisory_account_audit(store, None)

        self.assertFalse(audit.safe_to_enable_live)
        self.assertIn("unavailable", " ".join(audit.reasons).lower())

    def test_shutdown_audit_recovers_logged_out_live_session_before_query(self):
        class RecoveringClient(self._ShutdownClient):
            def __init__(self):
                super().__init__([TestCoordinatedShutdownSupervisor._flat_books()])
                self.is_logged_in = False
                self.ensure_calls = 0

            def ensure_logged_in(self):
                self.ensure_calls += 1
                self.is_logged_in = True
                return True

        store = master_file.SharedMarketDataStore()
        store.live_session_started = True
        client = RecoveringClient()

        audit = master_file._advisory_account_audit(store, client)

        self.assertTrue(audit.safe_to_enable_live)
        self.assertEqual(client.ensure_calls, 1)

    def test_shutdown_audit_keeps_failed_session_recovery_indeterminate(self):
        client = self._ShutdownClient([self._flat_books()])
        client.is_logged_in = False
        client.ensure_logged_in = MagicMock(return_value=False)
        store = master_file.SharedMarketDataStore()
        store.live_session_started = True

        audit = master_file._advisory_account_audit(store, client)

        self.assertFalse(audit.safe_to_enable_live)
        client.ensure_logged_in.assert_called_once_with()

    def test_additional_interrupt_cannot_bypass_final_runner_reconciliation(self):
        client = self._ShutdownClient([self._flat_books()])
        store, state = self._store_with_tracked_leg()
        sleeps = []

        def interrupted_flattening_sleep(delay):
            sleeps.append(delay)
            self._flatten_tracked_leg(store, state)
            raise KeyboardInterrupt

        flat = master_file._wait_for_shutdown_account_flat(
            store,
            client,
            sleep=interrupted_flattening_sleep,
            max_attempts=3,
        )

        self.assertTrue(flat)
        self.assertEqual(sleeps, [1.0])

    def test_logout_results_and_refresh_are_blocked_while_runner_exposure_open(self):
        client = self._ShutdownClient([self._flat_books()])
        store, _state = self._store_with_tracked_leg()
        workers = [MagicMock()]
        with (
            patch.object(master_file, "_publish_eod_summary") as summary,
            patch.object(master_file, "_update_pnl_google_sheet") as sheet,
            patch.object(master_file, "_refresh_instrument_master_for_next_day") as refresh,
        ):
            finalized = master_file._finalize_flat_session(
                workers,
                store,
                client,
                trade_event_queue=None,
                natural_eod=True,
            )

        self.assertFalse(finalized)
        self.assertEqual(client.logout_calls, 0)
        summary.assert_not_called()
        sheet.assert_not_called()
        refresh.assert_not_called()

    def test_manual_account_exposure_warns_but_does_not_block_finalization(self):
        """The operator's own positions alert loudly; results/logout proceed."""
        from Dependencies.broker_contract import OpenPosition

        client = self._ShutdownClient(
            [
                (
                    BrokerQueryResult.success(()),
                    BrokerQueryResult.success(
                        (
                            OpenPosition(
                                symbol="NIFTY16JUL2622500CE",
                                quantity=75,
                                product_type="NRML",
                            ),
                        )
                    ),
                )
            ]
        )
        store = master_file.SharedMarketDataStore()
        store.live_session_started = True
        event_queue = master_file.queue.Queue()
        with (
            patch.object(master_file, "_publish_eod_summary") as summary,
            patch.object(master_file, "_update_pnl_google_sheet") as sheet,
            patch.object(master_file, "_refresh_instrument_master_for_next_day") as refresh,
        ):
            finalized = master_file._finalize_flat_session(
                [MagicMock()],
                store,
                client,
                trade_event_queue=event_queue,
                natural_eod=True,
            )

        self.assertTrue(finalized)
        self.assertTrue(finalized.results_published)
        self.assertEqual(client.logout_calls, 1)
        summary.assert_called_once()
        sheet.assert_called_once_with()
        refresh.assert_called_once_with()
        alert = event_queue.get_nowait()
        self.assertEqual(alert["action"], "SHUTDOWN_ACCOUNT_WARNING")
        self.assertIn("position", alert["reason"].lower())
        # Fixed vocabulary only: the operator's symbol never reaches the alert.
        self.assertNotIn("NIFTY16JUL2622500CE", repr(alert))

    def test_interrupt_during_final_flat_audit_blocks_finalization(self):
        client = self._ShutdownClient([self._flat_books()])
        with (
            patch.object(
                master_file,
                "_runner_exposure_audit",
                side_effect=KeyboardInterrupt,
            ),
            patch.object(master_file, "_publish_eod_summary") as summary,
            patch.object(master_file, "_update_pnl_google_sheet") as sheet,
            patch.object(master_file, "_refresh_instrument_master_for_next_day") as refresh,
        ):
            finalized = master_file._finalize_flat_session(
                [MagicMock()],
                master_file.SharedMarketDataStore(),
                client,
                trade_event_queue=None,
                natural_eod=True,
            )

        self.assertFalse(finalized)
        self.assertEqual(client.logout_calls, 0)
        summary.assert_not_called()
        sheet.assert_not_called()
        refresh.assert_not_called()

    def test_flat_session_may_logout_and_refresh_after_final_audit(self):
        client = self._ShutdownClient([self._flat_books()])
        workers = [MagicMock()]
        with (
            patch.object(master_file, "_publish_eod_summary") as summary,
            patch.object(master_file, "_update_pnl_google_sheet") as sheet,
            patch.object(master_file, "_refresh_instrument_master_for_next_day") as refresh,
        ):
            finalized = master_file._finalize_flat_session(
                workers,
                master_file.SharedMarketDataStore(),
                client,
                trade_event_queue=None,
                natural_eod=False,
            )

        self.assertTrue(finalized)
        self.assertFalse(finalized.results_published)
        self.assertEqual(client.logout_calls, 1)
        summary.assert_not_called()
        sheet.assert_not_called()
        refresh.assert_called_once_with()

    def test_sheet_failure_keeps_results_marked_unpublished(self):
        """Flat exposure and a successful Sheet export are separate facts."""

        client = self._ShutdownClient([self._flat_books()])
        with (
            patch.object(master_file, "_publish_eod_summary"),
            patch.object(master_file, "_update_pnl_google_sheet", return_value=False),
            patch.object(master_file, "_refresh_instrument_master_for_next_day"),
        ):
            finalized = master_file._finalize_flat_session(
                [MagicMock()],
                master_file.SharedMarketDataStore(),
                client,
                trade_event_queue=None,
                natural_eod=True,
            )

        self.assertTrue(finalized)
        self.assertFalse(finalized.results_published)

    def test_runner_flat_audit_ignores_only_book_carried_states(self):
        """The end-of-day runner-flat check ignores ONLY ledger legs the book declared carried; any other open
        leg still blocks.
        """
        def spec(role: str) -> master_file.LegSpec:
            """Build a one-leg NIFTY BTST LegSpec for the given role letter."""
            return master_file.LegSpec(
                strategy="BTST",
                correlation_id="4F8D2Q7J",
                role=role,
                underlying="NIFTY",
                symbol=f"NIFTY-22500-{role}",
                option_type="CE",
                strike=22500.0,
                expiry=date(2031, 1, 30),
                opening_side="BUY",
                target_quantity=65,
            )

        store = master_file.SharedMarketDataStore()
        self.assertEqual(store.carried_exposure_ids, set())
        carried = store.execution_ledger.adopt_carried(spec("C"), 65)
        # Nothing is declared carried yet: the leg blocks exactly as before.
        blocked = master_file._runner_exposure_audit(store)
        self.assertFalse(blocked.safe_to_enable_live)
        self.assertNotIn("carried_legs=1", blocked.evidence)

        # Declared carried: it alone no longer blocks.
        store.carried_exposure_ids.add(carried.exposure_id)
        audit = master_file._runner_exposure_audit(store)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertEqual(audit.reasons, ())
        self.assertIn("carried_legs=1", audit.evidence)

        # An ordinary, normally registered (not yet filled) leg beside it still
        # blocks, with the old reasons.
        store.execution_ledger.register(spec("D"))
        audit = master_file._runner_exposure_audit(store)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(
            audit.reasons, ("The local execution ledger still tracks live exposure.",)
        )
        self.assertIn("tracked_legs=1", audit.evidence)
        self.assertIn("carried_legs=1", audit.evidence)


class TestCPRAIMasterImportBoundary(unittest.TestCase):
    """Exercise lazy CPR imports exactly as the master exposes them at runtime.

    The focused CPR tests permanently add the spaced source directory to
    ``sys.path`` through their local ``conftest.py``.  Production does not run
    that test hook, so these checks belong in the master suite and deliberately
    use the module objects created while the master itself was imported.
    """

    def test_master_loaded_agent_can_resolve_lazy_prompt_and_schema(self):
        """A completed-bar turn must reach an injected runner after startup."""

        sentinel = object()
        captured: dict[str, object] = {}

        def fake_runner(**kwargs):
            """Capture advisory inputs without starting Codex or an MCP server."""

            captured.update(kwargs)
            return sentinel

        agent = master_file.CPR_AI_AGENT_LOGIC.CPRAgent(runner=fake_runner)

        result = agent._run_turn({}, "production-loader-regression")

        self.assertIs(result, sentinel)
        self.assertIn("prompt", captured)
        self.assertIn("output_schema", captured)

    def test_lazy_codex_runner_reuses_the_master_agent_result_types(self):
        """Delayed runner imports must not create a second agent module copy."""
        # Other CPR tests import this module during pytest collection, before
        # the master installs its production ``cpr_ai_agent`` alias. Exercise
        # the delayed import with a fresh runner module so the test checks the
        # production boundary instead of whichever collection order ran first.
        cached_runner = sys.modules.pop("cpr_ai_codex_runner", None)
        try:
            runner_module = importlib.import_module("cpr_ai_codex_runner")
            self.assertIs(
                runner_module.CPRAgentRunResult,
                master_file.CPR_AI_AGENT_LOGIC.CPRAgentRunResult,
            )
            self.assertIs(
                runner_module.CPRToolCallRecord,
                master_file.CPR_AI_AGENT_LOGIC.CPRToolCallRecord,
            )
        finally:
            if cached_runner is None:
                sys.modules.pop("cpr_ai_codex_runner", None)
            else:
                sys.modules["cpr_ai_codex_runner"] = cached_runner


_TREND_DAY_CANDIDATE = {
    "eligible": True,
    "reason": "eligible",
    "direction": "LONG",
    "bar_start": "2026-08-03T11:30:00",
    "entry": 100.0,
    "stop": 95.0,
    "confluence_score": 2,
}


def _eligible_structure(*, direction: str = "LONG") -> dict[str, object]:
    """A frozen ``market_structure`` holding an eligible Trend-Day Rider candidate."""

    candidate = dict(_TREND_DAY_CANDIDATE, direction=direction)
    if direction == "SHORT":
        candidate["stop"] = 105.0
    return {"trend_day_candidate": candidate}


class TestCPRAIWorkerFoundation(unittest.TestCase):
    """Specify CPR AI cadence, mechanics, provenance, and live-ledger safety.

    All agent decisions, market frames, broker outcomes, and clocks are local
    fakes. The class intentionally exercises the real master worker while
    preventing network, authenticated Codex, or real order activity.
    """

    def setUp(self):
        """Pin every test to a deterministic healthy 10:00 IST session clock.

        Individual cutoff/square-off tests override this patch explicitly. The
        shared default prevents wall-clock test runs after 15:00 from changing
        worker behavior.
        """

        safe_now = datetime(2026, 8, 3, 10, 0, tzinfo=master_file.IST_TIMEZONE)
        self._ist_now_patcher = patch.object(
            master_file,
            "_ist_now",
            return_value=safe_now,
        )
        self._ist_now = self._ist_now_patcher.start()
        self.addCleanup(self._ist_now_patcher.stop)

    def _worker(self):
        """Build a network-free worker whose default decision is advisory HOLD.

        Agent and logger mocks are returned with the worker so each test can
        assert cadence/audit calls or replace only the outcome fields it needs.
        """

        agent = MagicMock()
        agent.decide.return_value = SimpleNamespace(
            action="HOLD",
            accepted=False,
            accepted_regime="SIDEWAYS",
            validation_code="accepted_hold",
            validation_reason="Synthetic hold.",
            proposal=None,
            latency_ms=3,
            token_usage={"total_tokens": 1},
            tool_evidence=(),
            entry_price=None,
            stop_price=None,
            risk_points=None,
        )
        logger = MagicMock()
        worker = master_file.CPRAIWorker(
            master_file.SharedMarketDataStore(),
            threading.Event(),
            MagicMock(),
            agent=agent,
            decision_logger=logger,
        )
        return worker, agent, logger

    @staticmethod
    def _live_state(
        role,
        *,
        filled=50,
        confirmed=None,
        indeterminate=False,
        entry_price=10.0,
        latest_attempt=None,
        closing_started=False,
        close_price=0.0,
        opening_side="BUY",
    ):
        """Build a live-leg ledger with controllable fill and close certainty.

        Role ``N`` is the position's only leg (CPR AI no longer has an add).
        ``filled`` models opening fills, ``confirmed`` models remaining broker
        exposure after a close, and ``indeterminate`` exercises conservative
        reconciliation/MTM behavior. ``opening_side`` defaults to the historical
        BUY path; sold-premium tests override it to prove BUY-to-close semantics.
        """

        target = 50
        confirmed_quantity = filled if confirmed is None else confirmed
        spec = master_file.LegSpec(
            strategy="CPR AI",
            correlation_id=f"ABCD123{role}",
            role=role,
            underlying="NIFTY",
            symbol="NIFTY-LOCKED",
            option_type="CE",
            strike=25000.0,
            expiry=date(2026, 8, 13),
            opening_side=opening_side,
            target_quantity=target,
            owner_id="EFGH5678",
        )
        closed_quantity = filled - confirmed_quantity
        return master_file.LiveLegState(
            exposure_id=f"test-{role}",
            spec=spec,
            requested_quantity=target,
            filled_quantity=filled,
            remaining_quantity=target - filled,
            confirmed_live_quantity=confirmed_quantity,
            exposure_indeterminate=indeterminate,
            latest_attempt=latest_attempt,
            closing_started=closing_started,
            entry_priced_quantity=filled if entry_price > 0 else 0,
            entry_fill_notional=filled * entry_price,
            close_priced_quantity=closed_quantity if close_price > 0 else 0,
            close_fill_notional=closed_quantity * close_price,
        )

    def _open_long_worker(self, signature):
        """Build an open live long (a sold ATM PE) poised at the post-inference boundary.

        The frozen context is intentionally minimal and hand-authored: these
        race tests isolate lifecycle/health/spot changes after inference rather
        than retesting deterministic indicator calculations. The default
        accepted outcome is HOLD; tests switch it to EXIT when needed.
        """

        worker, agent, logger = self._worker()
        worker.live_trading = True
        worker.pos = master_file.PaperPosition(
            active=True,
            direction="LONG",
            symbol="NIFTY-LOCKED",
            quantity=50,
            entry_trade_price=10.0,
            option_security_id=123,
            option_exchange_segment="NSE_FNO",
            option_right="PE",
            option_strike=25000.0,
            option_expiry=date(2026, 8, 13),
            option_opening_side="SELL",
            live_leg=self._live_state("N", entry_price=10.0, opening_side="SELL"),
        )
        worker._cpr_state = master_file.CPRAITradeState(
            original_entry_price=100.0,
            original_risk_points=5.0,
            original_protective_stop=95.0,
            premise="TREND_DAY_CONTINUATION",
            accepted_regime="TRENDING",
            candidate={},
        )
        worker._latest_frozen_context = lambda: {
            "session_levels": {
                "prior_accepted_regime": worker._prior_accepted_regime,
            },
            "momentum_vwap": {"candle": {"close": 101.0}},
            "market_structure": {},
            "position_state": {"is_flat": False, "direction": "LONG"},
        }
        worker._completed_bar_signature = lambda _frame: signature
        worker._current_completed_spot_signature = lambda: signature
        worker.store.update_ltp_map(
            {
                (
                    master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                    master_file.NIFTY_INDEX_SECURITY_ID,
                ): 101.0,
                (
                    worker.pos.option_exchange_segment,
                    worker.pos.option_security_id,
                ): 10.0,
            }
        )
        worker._get_dealable_option_ltp = MagicMock(return_value=(11.0, True))
        worker._place_real_leg = MagicMock()
        outcome = agent.decide.return_value
        outcome.action = "HOLD"
        outcome.accepted = True
        outcome.proposal = SimpleNamespace(setup="NONE")
        return worker, agent, logger, outcome

    def test_worker_inherits_directly_and_has_no_legacy_cpr_decision_dependency(self):
        """The replacement must not retain the old Algo arbiter through inheritance."""

        import inspect

        source = inspect.getsource(master_file.CPRAIWorker)

        self.assertEqual(
            master_file.CPRAIWorker.__bases__,
            (master_file.AtmSingleLegStrategyWorker,),
        )
        for forbidden in (
            "CPR_LOGIC",
            "CPR_ALGO3_LOGIC",
            "algo1_generator",
            "algo2_generator",
            "algo3_generator",
            "_fetch_option_1m",
            "paper_only",
        ):
            self.assertNotIn(forbidden, source)

    def test_worker_runs_one_agent_turn_per_completed_five_minute_signature(self):
        """Repeated polls of one completed bar cannot repeat inference."""

        worker, agent, logger = self._worker()
        frozen = {
            "session_levels": {"prior_accepted_regime": None},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        worker._latest_frozen_context = lambda: frozen
        worker._completed_bar_signature = lambda _frame: "bar-0930"
        worker._current_completed_spot_signature = lambda: "bar-0930"
        completed = pd.DataFrame(
            [{"timestamp": pd.Timestamp("2026-08-03 09:30"), "open": 100, "high": 102, "low": 99, "close": 101}]
        )

        worker.process_strategy_frame(completed)
        worker.process_strategy_frame(completed.copy())

        agent.decide.assert_called_once()
        self.assertEqual(agent.decide.call_args.kwargs["bar_signature"], "bar-0930")
        self.assertEqual(agent.decide.call_args.kwargs["current_signature"](), "bar-0930")
        self.assertEqual(worker._prior_accepted_regime, "SIDEWAYS")
        logger.write.assert_called_once()

    def test_worker_marks_pre_and_post_audits_with_one_frozen_coverage_snapshot(self):
        """An entry blocked after inference must still retain both distinct audit stages.

        The bar/coverage evidence belongs to the inference snapshot, so a later
        execution outcome must not rebuild or silently alter it.
        """

        worker, agent, logger = self._worker()
        outcome = agent.decide.return_value
        outcome.action = "ENTER_LONG"
        outcome.accepted = True
        outcome.entry_price = 100.0
        outcome.stop_price = 95.0
        outcome.validation_current_signature = "validated-0930"
        worker._latest_frozen_context = lambda: {
            "session_levels": {},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        worker._completed_bar_signature = lambda _frame: "frozen-0930"
        worker._current_completed_spot_signature = lambda: "validated-0930"
        worker._post_inference_exposure_block_reason = lambda **_kwargs: "entry_cutoff"
        # These sentinels stand for the exact five one-minute REST rows that
        # produced the decided 09:30 bucket. PRE_ACTION and POST_ACTION must
        # retain this same frozen list instead of resampling a newer store.
        metadata = {
            "bar_timestamp": "2026-08-13T09:30:00+05:30",
            "frozen_signature": "frozen-0930",
            "required_official_minutes": ["one", "two", "three", "four", "five"],
            "present_official_minutes": ["one", "two", "three", "four", "five"],
            "official_coverage": True,
        }

        worker.process_strategy_frame(
            pd.DataFrame([{"timestamp": pd.Timestamp("2026-08-13 09:30"), "close": 100.0}]),
            audit_metadata=metadata,
        )

        self.assertEqual(logger.write.call_count, 2)
        pre_action, post_action = logger.write.call_args_list
        self.assertEqual(pre_action.kwargs["audit_stage"], "PRE_ACTION")
        self.assertEqual(post_action.kwargs["audit_stage"], "POST_ACTION")
        self.assertEqual(pre_action.kwargs["bar_metadata"], metadata)
        self.assertEqual(post_action.kwargs["bar_metadata"], metadata)

    def test_forming_websocket_minute_waits_for_close_and_true_up_never_repeats_bucket(self):
        """Model forming websocket revisions and an official REST correction.

        The same 09:19 start-stamped row changes while its minute is open, so
        neither revision may complete the 09:15 bucket. At 09:20 the bucket may
        infer once. A later official OHLC true-up changes content freshness but
        must not create a second turn for that already-consumed bucket identity.
        """

        worker, agent, _logger = self._worker()
        worker._latest_frozen_context = lambda: {
            "session_levels": {"prior_accepted_regime": None},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        start = datetime(2026, 8, 3, 9, 15)
        minutes = pd.DataFrame(
            [
                {
                    "timestamp": start + timedelta(minutes=offset),
                    "open": 100.0 + offset,
                    "high": 101.0 + offset,
                    "low": 99.0 + offset,
                    "close": 100.5 + offset,
                    "volume": 0.0,
                }
                for offset in range(5)
            ]
        )
        before_close = datetime(2026, 8, 3, 9, 19, 40, tzinfo=master_file.IST_TIMEZONE)

        first_revision = worker.build_strategy_frame(minutes, as_of=before_close)
        minutes.loc[4, ["high", "close"]] = [110.0, 109.0]
        second_revision = worker.build_strategy_frame(minutes, as_of=before_close)
        self.assertTrue(first_revision.empty)
        self.assertTrue(second_revision.empty)
        agent.decide.assert_not_called()

        at_close = datetime(2026, 8, 3, 9, 20, tzinfo=master_file.IST_TIMEZONE)
        completed = worker.build_strategy_frame(minutes, as_of=at_close)
        worker.process_strategy_frame(completed)
        self.assertEqual(agent.decide.call_count, 1)

        # The official REST candle may correct OHLC after the call. Its content
        # signature changes, but its immutable 09:15 bucket identity does not.
        minutes.loc[4, ["high", "close"]] = [112.0, 111.0]
        corrected = worker.build_strategy_frame(minutes, as_of=at_close)
        worker.process_strategy_frame(corrected)
        self.assertEqual(agent.decide.call_count, 1)

    def test_run_waits_for_the_bucket_final_minute_to_be_official_before_inference(self):
        """A clock-complete tick bucket cannot race its minute-close REST true-up.

        At 10:00 the 09:55 five-minute bucket is clock-complete, but its final
        09:59 minute is initially still tick-owned.  The first real worker poll
        must leave the bucket identity unconsumed.  Once the same atomic store
        snapshot says REST covers 09:59, the next poll may infer exactly once.
        """

        worker, agent, _logger = self._worker()
        worker._run_prebar_safety = MagicMock(return_value=False)
        worker._latest_frozen_context = lambda: {
            "session_levels": {"prior_accepted_regime": None},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        start = pd.Timestamp("2026-08-03 09:55:00")
        minutes = pd.DataFrame(
            [
                {
                    "timestamp": start + pd.Timedelta(minutes=offset),
                    "open": 100.0 + offset,
                    "high": 101.0 + offset,
                    "low": 99.0 + offset,
                    "close": 100.5 + offset,
                }
                for offset in range(5)
            ]
        )
        worker.store.update(
            "1",
            minutes,
            official_completed_minutes=frozenset(
                pd.Timestamp("2026-08-03 09:55:00") + pd.Timedelta(minutes=offset)
                for offset in range(4)
            ),
        )
        poll_count = 0

        def advance_true_up_then_stop():
            nonlocal poll_count
            poll_count += 1
            if poll_count == 1:
                self.assertEqual(agent.decide.call_count, 0)
                self.assertIsNone(worker._last_agent_bar_identity)
                worker.store.update(
                    "1",
                    minutes,
                    official_completed_minutes=frozenset(
                        pd.Timestamp("2026-08-03 09:55:00") + pd.Timedelta(minutes=offset)
                        for offset in range(5)
                    ),
                )
                return
            self.assertEqual(agent.decide.call_count, 1)
            raise StopIteration("test completed two worker polls")

        worker.wait_for_next_poll = advance_true_up_then_stop

        with self.assertRaisesRegex(StopIteration, "two worker polls"):
            worker.run()

        self.assertEqual(agent.decide.call_count, 1)

    def test_bucket_identity_is_stable_while_content_signature_detects_true_up(self):
        """Cadence keys on session/bucket; stale-result checks key on frozen OHLC content."""

        worker, _agent, _logger = self._worker()
        original = pd.DataFrame(
            [
                {
                    "timestamp": pd.Timestamp("2026-08-03 09:15"),
                    "open": 100.0,
                    "high": 102.0,
                    "low": 99.0,
                    "close": 101.0,
                }
            ]
        )
        corrected = original.copy(deep=True)
        corrected.loc[0, ["high", "close"]] = [103.0, 102.0]

        self.assertEqual(
            worker._completed_bar_identity(original),
            worker._completed_bar_identity(corrected),
        )
        self.assertNotEqual(
            worker._completed_bar_signature(original),
            worker._completed_bar_signature(corrected),
        )

    def test_official_gate_requires_every_exact_source_minute_in_bucket(self):
        """A final-minute watermark cannot hide an intermediate REST hole."""

        worker, _agent, _logger = self._worker()
        minutes = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-08-03 09:55", periods=5, freq="1min"),
                "open": [100.0] * 5,
                "high": [101.0] * 5,
                "low": [99.0] * 5,
                "close": [100.5] * 5,
            }
        )
        completed = pd.DataFrame(
            [{"timestamp": pd.Timestamp("2026-08-03 09:55"), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}]
        )
        missing_intermediate = frozenset(
            pd.Timestamp("2026-08-03 09:55") + pd.Timedelta(minutes=offset)
            for offset in (0, 1, 3, 4)
        )
        worker.store.update("1", minutes, official_completed_minutes=missing_intermediate)

        self.assertFalse(worker._official_snapshot_covers_completed_bar(worker.store.get("1"), completed))

        all_five = frozenset(
            pd.Timestamp("2026-08-03 09:55") + pd.Timedelta(minutes=offset)
            for offset in range(5)
        )
        worker.store.update("1", minutes, official_completed_minutes=all_five)
        self.assertTrue(worker._official_snapshot_covers_completed_bar(worker.store.get("1"), completed))

    def test_later_official_correction_stays_stale_and_does_not_repeat_inference(self):
        """One nominal bucket consumes one turn even when final OHLC is corrected."""

        worker, agent, _logger = self._worker()
        worker._latest_frozen_context = lambda: {
            "session_levels": {"prior_accepted_regime": None},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        original = pd.DataFrame(
            [{"timestamp": pd.Timestamp("2026-08-03 09:55"), "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5}]
        )
        corrected = original.copy(deep=True)
        corrected.loc[0, "close"] = 100.75

        worker.process_strategy_frame(original)
        worker.process_strategy_frame(corrected)

        self.assertEqual(agent.decide.call_count, 1)

    def test_final_entry_audit_uses_actual_broker_and_position_provenance(self):
        """Paper fallback and indeterminate live exposure cannot inherit the configured LIVE tag."""

        cases = (
            ("paper", False, True, None, "PAPER", "ENTRY_SUBMITTED"),
            ("live", True, True, self._live_state("N"), "LIVE", "ENTRY_SUBMITTED"),
            ("paper_fallback", True, True, None, "PAPER_FALLBACK", "ENTRY_SUBMITTED"),
            ("host_blocked", True, False, None, "NOT_SUBMITTED", "ENTRY_BLOCKED"),
            (
                "unconfirmed_live",
                True,
                False,
                self._live_state("N", filled=0, confirmed=0, indeterminate=True, entry_price=0.0),
                "LIVE_INDETERMINATE",
                "ENTRY_UNCONFIRMED",
            ),
        )
        for name, live_trading, submitted, live_state, expected_mode, expected_status in cases:
            with self.subTest(name=name):
                worker, agent, logger = self._worker()
                worker.live_trading = live_trading
                worker._get_underlying_spot = MagicMock(return_value=100.0)
                worker._latest_frozen_context = lambda: {
                    "session_levels": {},
                    "momentum_vwap": {},
                    "market_structure": _eligible_structure(),
                    "position_state": {"is_flat": True},
                }
                worker._completed_bar_signature = lambda _frame, value=name: value
                worker._current_completed_spot_signature = lambda value=name: value
                outcome = agent.decide.return_value
                outcome.action = "ENTER_LONG"
                outcome.accepted = True
                outcome.entry_price = 100.0
                outcome.stop_price = 95.0
                outcome.risk_points = 5.0
                outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")

                def enter(
                    direction,
                    entry,
                    stop,
                    target,
                    *,
                    state=live_state,
                    accepted=submitted,
                    current_worker=worker,
                    **_terms,
                ):
                    del entry, stop, target
                    if accepted:
                        current_worker.pos = master_file.PaperPosition(
                            active=True,
                            direction=direction,
                            quantity=50,
                            entry_trade_price=10.0,
                            live_leg=state,
                        )
                    elif state is not None:
                        current_worker._orphan_live_legs = [{"live_leg": state}]
                    return accepted

                worker.enter_position = MagicMock(side_effect=enter)
                worker.process_strategy_frame(
                    pd.DataFrame([{"timestamp": pd.Timestamp("2026-08-03 09:30"), "close": 100.0}])
                )

                final_execution = logger.write.call_args.kwargs["execution"]
                self.assertEqual(final_execution["mode"], expected_mode)
                self.assertEqual(final_execution["status"], expected_status)

    def test_final_exit_audit_captures_provenance_before_position_state_is_cleared(self):
        """Confirmed live, unconfirmed live, paper, and paper-fallback exits remain distinguishable."""

        cases = (
            ("paper", False, None, True, "PAPER"),
            ("live", True, self._live_state("N"), True, "LIVE"),
            ("paper_fallback", True, None, True, "PAPER_FALLBACK"),
            (
                "unconfirmed_live",
                True,
                self._live_state("N", confirmed=25, indeterminate=True),
                False,
                "LIVE_INDETERMINATE",
            ),
        )
        for name, live_trading, live_state, closes, expected_mode in cases:
            with self.subTest(name=name):
                worker, agent, logger = self._worker()
                worker.live_trading = live_trading
                worker.pos = master_file.PaperPosition(
                    active=True,
                    direction="LONG",
                    quantity=50,
                    entry_trade_price=10.0,
                    live_leg=live_state,
                )
                worker._cpr_state = MagicMock()
                worker._latest_frozen_context = lambda: {
                    "session_levels": {},
                    "momentum_vwap": {},
                    "market_structure": _eligible_structure(),
                    "position_state": {"is_flat": False, "direction": "LONG"},
                }
                worker._completed_bar_signature = lambda _frame, value=name: value
                worker._current_completed_spot_signature = lambda value=name: value
                outcome = agent.decide.return_value
                outcome.action = "EXIT"
                outcome.accepted = True

                def exit_position(
                    _reason,
                    *,
                    should_close=closes,
                    current_worker=worker,
                ):
                    if should_close:
                        current_worker.pos = master_file.PaperPosition()

                worker.exit_position = MagicMock(side_effect=exit_position)
                worker.process_strategy_frame(
                    pd.DataFrame([{"timestamp": pd.Timestamp("2026-08-03 09:35"), "close": 101.0}])
                )

                final_execution = logger.write.call_args.kwargs["execution"]
                self.assertEqual(final_execution["mode"], expected_mode)
                self.assertEqual(
                    final_execution["status"],
                    "EXIT_CONFIRMED" if closes else "EXIT_UNCONFIRMED",
                )

    def test_startup_allows_independent_cpr_workers_and_the_normal_live_gate(self):
        """CPR AI no longer requires sibling workers off or rejects live mode."""

        values = {
            "CPR_AI_ENABLED": True,
            "CPR_AI_LIVE_TRADING": True,
            "CPR_VIRTUAL_TRADING": True,
            "CPR_ALGO3_VIRTUAL_TRADING": True,
        }
        with (
            patch.object(master_file, "_env_bool", side_effect=lambda key, default=False: values.get(key, default)),
            patch.object(master_file.importlib.util, "find_spec", return_value=object()),
        ):
            self.assertEqual(master_file._cpr_ai_startup_errors(), ())

        self.assertFalse(hasattr(master_file.CPRAIWorker, "paper_only"))
        self.assertEqual(master_file.CPR_AI_TRADING_START_MINUTE, 30)
        self.assertEqual(master_file.CPR_AI_ENTRY_CUTOFF_MINUTE, 0)
        self.assertEqual(master_file.CPR_AI_BAR_MINUTES, 5)

    def test_flat_skips_at_1500_but_open_position_still_gets_exit_inference(self):
        """The entry cutoff does not silence premise exits before 15:15."""

        flat, flat_agent, _logger = self._worker()
        flat._at_or_after_entry_cutoff = MagicMock(return_value=True)
        flat.process_strategy_frame(pd.DataFrame([{"close": 100.0}]))
        flat_agent.decide.assert_not_called()

        opened, open_agent, _logger = self._worker()
        opened._at_or_after_entry_cutoff = MagicMock(return_value=True)
        opened.pos = master_file.PaperPosition(active=True, direction="LONG")
        opened._cpr_state = master_file.CPRAITradeState(
            original_entry_price=100.0,
            original_risk_points=5.0,
            original_protective_stop=95.0,
            premise="TREND_DAY_CONTINUATION",
            accepted_regime="TRENDING",
            candidate={},
        )
        opened._latest_frozen_context = lambda: {
            "session_levels": {},
            "momentum_vwap": {
                "stochastic_rsi": {"cross_down": False, "cross_up": False},
                "candle": {"close": 101.0},
            },
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": False, "direction": "LONG"},
        }
        opened._completed_bar_signature = lambda _frame: "after-cutoff"
        opened._current_completed_spot_signature = lambda: "after-cutoff"
        open_agent.decide.return_value.action = "EXIT"
        open_agent.decide.return_value.accepted = True
        opened.exit_position = MagicMock()

        opened.process_strategy_frame(pd.DataFrame([{"close": 101.0}]))

        open_agent.decide.assert_called_once()
        opened.exit_position.assert_called_once_with("CPR_AI_PREMISE_EXIT")

    def test_vwap_spot_stop_exits_without_calling_the_agent_and_there_is_no_target(self):
        """Latest spot owns the fixed VWAP stop each poll; no price books a target."""

        for direction, stop, safe, breach in (("LONG", 95.0, 1000.0, 95.0), ("SHORT", 105.0, 1.0, 105.0)):
            with self.subTest(direction=direction):
                worker, agent, _logger = self._worker()
                worker.pos = master_file.PaperPosition(active=True, direction=direction)
                worker._cpr_state = master_file.CPRAITradeState(
                    original_entry_price=100.0,
                    original_risk_points=5.0,
                    original_protective_stop=stop,
                    premise="TREND_DAY_CONTINUATION",
                    accepted_regime="TRENDING",
                    candidate={},
                )
                worker.exit_position = MagicMock()

                # Any favourable distance is held: there is no target to book.
                self.assertFalse(worker._check_cpr_spot_boundaries(safe))
                worker.exit_position.assert_not_called()
                self.assertTrue(worker._check_cpr_spot_boundaries(breach))
                worker.exit_position.assert_called_once_with("CPR_AI_VWAP_STOP")
                agent.decide.assert_not_called()

    def test_prebar_safety_checks_latest_spot_on_every_poll(self):
        """Hard protection runs even when no new five-minute bar exists."""

        worker, agent, _logger = self._worker()
        worker._run_shutdown_cycle_if_requested = MagicMock(return_value=False)
        worker.is_max_loss_breached = MagicMock(return_value=(False, 0.0, 0.0))
        worker._handle_market_data_health = MagicMock(return_value=False)
        worker._get_underlying_spot = MagicMock(return_value=95.0)
        worker._check_cpr_spot_boundaries = MagicMock(return_value=True)
        with patch.object(master_file, "is_after_time", return_value=False):
            consumed = worker._run_prebar_safety()

        self.assertTrue(consumed)
        worker._check_cpr_spot_boundaries.assert_called_once_with(95.0)
        agent.decide.assert_not_called()

    def test_audit_failure_blocks_entries_but_does_not_block_an_open_position_exit(self):
        """An audit outage fails closed for exposure and fail-open for reduction."""

        worker, agent, logger = self._worker()
        logger.write.side_effect = OSError("disk full")
        worker._latest_frozen_context = lambda: {
            "session_levels": {}, "momentum_vwap": {}, "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        worker._completed_bar_signature = lambda _frame: "entry"
        worker._current_completed_spot_signature = lambda: "entry"
        agent.decide.return_value = agent.decide.return_value.__class__(**vars(agent.decide.return_value))
        agent.decide.return_value.action = "ENTER_LONG"
        agent.decide.return_value.accepted = True
        agent.decide.return_value.entry_price = 100.0
        agent.decide.return_value.stop_price = 95.0
        agent.decide.return_value.risk_points = 5.0
        agent.decide.return_value.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")
        worker.enter_position = MagicMock(return_value=True)

        worker.process_strategy_frame(pd.DataFrame([{"timestamp": pd.Timestamp("2026-08-03 09:30"), "close": 100.0}]))

        worker.enter_position.assert_not_called()

    def test_accepted_entry_logs_the_final_submission_outcome_and_exact_geometry(self):
        """The audit trail ends with what the host actually submitted."""

        worker, agent, logger = self._worker()
        worker._latest_frozen_context = lambda: {
            "session_levels": {}, "momentum_vwap": {}, "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        worker._completed_bar_signature = lambda _frame: "accepted-entry"
        worker._get_underlying_spot = MagicMock(return_value=100.0)
        worker._current_completed_spot_signature = lambda: "accepted-entry"
        outcome = agent.decide.return_value
        outcome.action = "ENTER_LONG"
        outcome.accepted = True
        outcome.accepted_regime = "TRENDING"
        outcome.entry_price = 100.0
        outcome.stop_price = 95.0
        outcome.risk_points = 5.0
        outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")

        def enter(direction, entry, stop, target, **_terms):
            worker.pos = master_file.PaperPosition(
                active=True,
                direction=direction,
                quantity=50,
                entry_underlying=entry,
                stop_underlying=stop,
                target_underlying=target,
                entry_trade_price=10.0,
            )
            return True

        worker.enter_position = MagicMock(side_effect=enter)
        worker.process_strategy_frame(pd.DataFrame([{"close": 100.0}]))

        worker.enter_position.assert_called_once_with(
            "LONG",
            100.0,
            95.0,
            0.0,
            option_opening_side="SELL",
            option_contract_direction="SHORT",
            use_current_expiry=True,
        )
        # The sidecar keeps the host geometry and the candidate it was taken on.
        self.assertEqual(worker._cpr_state.original_protective_stop, 95.0)
        self.assertEqual(worker._cpr_state.candidate["direction"], "LONG")
        self.assertEqual(logger.write.call_count, 2)
        self.assertEqual(
            logger.write.call_args.kwargs["execution"],
            {"mode": "PAPER", "submitted": True, "status": "ENTRY_SUBMITTED"},
        )

    def test_every_entry_sells_the_opposite_atm_option_on_current_expiry(self):
        """Economic direction stays LONG/SHORT; the option expression is always a sale.

        Bullish sells the PE (contract direction SHORT) and bearish sells the
        CE (contract direction LONG), both on the current weekly expiry, with
        no target.
        """

        for action, direction, stop, contract_direction in (
            ("ENTER_LONG", "LONG", 95.0, "SHORT"),
            ("ENTER_SHORT", "SHORT", 105.0, "LONG"),
        ):
            with self.subTest(direction=direction):
                worker, agent, _logger = self._worker()
                worker._latest_frozen_context = lambda direction=direction: {
                    "session_levels": {},
                    "momentum_vwap": {},
                    "market_structure": _eligible_structure(direction=direction),
                    "position_state": {"is_flat": True},
                }
                worker._completed_bar_signature = lambda _frame, value=direction: value
                worker._current_completed_spot_signature = lambda value=direction: value
                worker._get_underlying_spot = MagicMock(return_value=100.0)
                outcome = agent.decide.return_value
                outcome.action = action
                outcome.accepted = True
                outcome.accepted_regime = "TRENDING"
                outcome.entry_price = 100.0
                outcome.stop_price = stop
                outcome.risk_points = 5.0
                outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")
                worker.enter_position = MagicMock(return_value=False)

                worker.process_strategy_frame(
                    pd.DataFrame([{"timestamp": pd.Timestamp("2026-08-03 11:30"), "close": 100.0}])
                )

                call = worker.enter_position.call_args
                self.assertEqual(call.args, (direction, 100.0, stop, 0.0))
                self.assertEqual(
                    call.kwargs,
                    {
                        "option_opening_side": "SELL",
                        "option_contract_direction": contract_direction,
                        "use_current_expiry": True,
                    },
                )

    def test_sold_premium_mtm_and_paper_exit_use_sell_math(self):
        """CPR aggregate accounting treats falling sold premium as profit."""

        worker, _agent, _logger = self._worker()
        worker.pos = master_file.PaperPosition(
            active=True,
            direction="LONG",
            symbol="NIFTY-CURRENT-PE",
            quantity=50,
            entry_underlying=100.0,
            stop_underlying=95.0,
            target_underlying=118.0,
            entry_trade_price=10.0,
            option_security_id=456,
            option_exchange_segment="NSE_FNO",
            option_right="PE",
            option_strike=25000.0,
            option_expiry=date(2026, 8, 27),
            option_opening_side="SELL",
        )
        worker._cpr_state = master_file.CPRAITradeState(
            original_entry_price=100.0,
            original_risk_points=5.0,
            original_protective_stop=95.0,
            premise="TREND_DAY_CONTINUATION",
            accepted_regime="TRENDING",
            candidate={},
        )
        worker._get_option_ltp = MagicMock(return_value=8.0)
        worker._get_dealable_option_ltp = MagicMock(return_value=(8.0, True))
        worker.publish_trade_event = MagicMock()

        self.assertEqual(worker._get_open_position_pnl(), 100.0)
        worker.exit_position("CPR_AI_PREMISE_EXIT")

        self.assertFalse(worker.pos.active)
        self.assertEqual(worker.realized_pnl, 100.0)
        event = worker.publish_trade_event.call_args.args[0]
        self.assertEqual(event["direction"], "LONG")
        self.assertEqual(event["legs"][0]["side"], "BUY")

    def test_rising_sold_premium_counts_toward_max_loss(self):
        """A sold option getting dearer is an open loss, never hidden profit."""

        worker, _agent, _logger = self._worker()
        worker.pos = master_file.PaperPosition(
            active=True,
            direction="LONG",
            quantity=50,
            entry_trade_price=10.0,
            option_security_id=456,
            option_exchange_segment="NSE_FNO",
            option_right="PE",
            option_opening_side="SELL",
        )
        worker._cpr_state = master_file.CPRAITradeState(
            original_entry_price=100.0,
            original_risk_points=5.0,
            original_protective_stop=95.0,
            premise="TREND_DAY_CONTINUATION",
            accepted_regime="TRENDING",
            candidate={},
        )
        worker._get_option_ltp = MagicMock(return_value=12.0)
        worker.max_loss = 50.0

        breached, total_pnl, open_pnl = worker.is_max_loss_breached()

        self.assertTrue(breached)
        self.assertEqual((total_pnl, open_pnl), (-100.0, -100.0))

    def test_live_sold_premium_closes_with_buy_and_broker_fill_pnl(self):
        """A confirmed live SELL leg is reduced only by a confirmed BUY fill."""

        worker, _agent, _logger = self._worker()
        worker.live_trading = True
        worker.pos = master_file.PaperPosition(
            active=True,
            direction="SHORT",
            symbol="NIFTY-CURRENT-CE",
            quantity=50,
            entry_underlying=100.0,
            stop_underlying=105.0,
            target_underlying=82.0,
            entry_trade_price=10.0,
            option_security_id=456,
            option_exchange_segment="NSE_FNO",
            option_right="CE",
            option_strike=25000.0,
            option_expiry=date(2026, 8, 27),
            option_opening_side="SELL",
            live_leg=self._live_state(
                "N",
                entry_price=10.0,
                opening_side="SELL",
            ),
        )
        worker._cpr_state = master_file.CPRAITradeState(
            original_entry_price=100.0,
            original_risk_points=5.0,
            original_protective_stop=105.0,
            premise="TREND_DAY_CONTINUATION",
            accepted_regime="TRENDING",
            candidate={},
        )
        worker._get_dealable_option_ltp = MagicMock(return_value=(8.0, True))
        # Broker-confirmed flat requires a terminal CLOSE attempt in addition to
        # zero remaining quantity; an order acknowledgement alone is not proof.
        close_attempt = OrderAttempt(
            intent=master_file.OrderIntent.CLOSE,
            sequence=2,
            order_tag="SIDE-BUY",
            requested_quantity=50,
            filled_quantity=50,
            remaining_quantity=0,
            order_id="CLOSE-1",
            status=master_file.OrderStatus.FILLED,
            broker_state="COMPLETE",
            reason="flat",
            terminal=True,
            average_fill_price=8.0,
        )

        def close(side, leg, *, opens_exposure):
            self.assertEqual(side, "BUY")
            self.assertFalse(opens_exposure)
            leg["live_leg"] = self._live_state(
                "N",
                confirmed=0,
                entry_price=10.0,
                latest_attempt=close_attempt,
                closing_started=True,
                close_price=8.0,
                opening_side="SELL",
            )
            return master_file.OrderResult(
                order_id="CLOSE-1",
                requested_quantity=50,
                filled_quantity=50,
                remaining_quantity=0,
                status=master_file.OrderStatus.FILLED,
                broker_state="FILLED",
                reason="synthetic close",
                average_fill_price=8.0,
            )

        worker._place_real_leg = MagicMock(side_effect=close)
        worker.exit_position("CPR_AI_VWAP_STOP")

        worker._place_real_leg.assert_called_once()
        self.assertFalse(worker.pos.active)
        self.assertEqual(worker.realized_pnl, 100.0)

    def test_entry_cutoff_is_rechecked_after_inference_before_submission(self):
        """A turn accepted before 15:00 cannot enter after the clock crosses it."""

        worker, agent, logger = self._worker()
        worker._latest_frozen_context = lambda: {
            "session_levels": {}, "momentum_vwap": {}, "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        worker._completed_bar_signature = lambda _frame: "late-cutoff"
        worker._current_completed_spot_signature = lambda: "late-cutoff"
        worker._at_or_after_entry_cutoff = MagicMock(side_effect=[False, True])
        outcome = agent.decide.return_value
        outcome.action = "ENTER_LONG"
        outcome.accepted = True
        outcome.entry_price = 100.0
        outcome.stop_price = 95.0
        outcome.risk_points = 5.0
        outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")
        worker.enter_position = MagicMock(return_value=True)

        worker.process_strategy_frame(pd.DataFrame([{"close": 100.0}]))

        worker.enter_position.assert_not_called()
        self.assertEqual(
            logger.write.call_args.kwargs["execution"]["blocked_reason"],
            "entry_cutoff",
        )

    def test_market_data_health_is_rechecked_after_inference(self):
        """A feed-health transition during inference blocks the late entry."""

        worker, agent, logger = self._worker()
        worker._latest_frozen_context = lambda: {
            "session_levels": {},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        worker._completed_bar_signature = lambda _frame: "late-market-health"
        worker._current_completed_spot_signature = lambda: "late-market-health"
        worker._market_data_entries_allowed = MagicMock(return_value=False)
        outcome = agent.decide.return_value
        outcome.action = "ENTER_LONG"
        outcome.accepted = True
        outcome.entry_price = 100.0
        outcome.stop_price = 95.0
        outcome.risk_points = 5.0
        outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")
        worker.enter_position = MagicMock(return_value=True)

        worker.process_strategy_frame(pd.DataFrame([{"close": 100.0}]))

        agent.decide.assert_called_once()
        worker.enter_position.assert_not_called()
        self.assertFalse(worker.pos.active)
        self.assertEqual(
            logger.write.call_args.kwargs["execution"]["blocked_reason"],
            "market_data_unhealthy",
        )

    def test_square_off_is_rechecked_after_inference(self):
        """An agent turn crossing 15:15 cannot submit a new position."""

        worker, agent, logger = self._worker()
        worker._latest_frozen_context = lambda: {
            "session_levels": {},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True},
        }
        worker._completed_bar_signature = lambda _frame: "late-square-off"
        worker._current_completed_spot_signature = lambda: "late-square-off"
        outcome = agent.decide.return_value
        outcome.action = "ENTER_LONG"
        outcome.accepted = True
        outcome.entry_price = 100.0
        outcome.stop_price = 95.0
        outcome.risk_points = 5.0
        outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")

        def cross_square_off(*_args, **_kwargs):
            self._ist_now.return_value = datetime(
                2026,
                8,
                3,
                15,
                15,
                tzinfo=master_file.IST_TIMEZONE,
            )
            return outcome

        agent.decide.side_effect = cross_square_off
        worker.enter_position = MagicMock(return_value=True)

        worker.process_strategy_frame(pd.DataFrame([{"close": 100.0}]))

        agent.decide.assert_called_once()
        worker.enter_position.assert_not_called()
        self.assertFalse(worker.pos.active)
        self.assertEqual(
            logger.write.call_args.kwargs["execution"]["blocked_reason"],
            "square_off_cutoff",
        )

    def test_stop_and_lifecycle_are_rechecked_after_inference(self):
        """A stop-event or lifecycle shutdown during inference blocks entry.

        The two transitions use one matrix because they share the exposure
        boundary but must retain distinct audit reasons for operations review.
        """

        for transition, expected_reason in (
            ("stop_event", "stop_event"),
            ("lifecycle", "worker_not_running"),
        ):
            with self.subTest(transition=transition):
                worker, agent, logger = self._worker()
                worker._latest_frozen_context = lambda: {
                    "session_levels": {},
                    "momentum_vwap": {},
                    "market_structure": _eligible_structure(),
                    "position_state": {"is_flat": True},
                }
                signature = f"late-{transition}"
                worker._completed_bar_signature = lambda _frame, value=signature: value
                worker._current_completed_spot_signature = lambda value=signature: value
                outcome = agent.decide.return_value
                outcome.action = "ENTER_LONG"
                outcome.accepted = True
                outcome.entry_price = 100.0
                outcome.stop_price = 95.0
                outcome.risk_points = 5.0
                outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")

                def decide(
                    *_args,
                    transition_name=transition,
                    active_worker=worker,
                    accepted_outcome=outcome,
                    **_kwargs,
                ):
                    if transition_name == "stop_event":
                        active_worker.stop_event.set()
                    else:
                        active_worker.lifecycle.request_shutdown("TEST_TRANSITION")
                    return accepted_outcome

                agent.decide.side_effect = decide
                worker.enter_position = MagicMock(return_value=True)

                worker.process_strategy_frame(pd.DataFrame([{"close": 100.0}]))

                worker.enter_position.assert_not_called()
                self.assertEqual(
                    logger.write.call_args.kwargs["execution"]["blocked_reason"],
                    expected_reason,
                )

    def test_hold_rechecks_fresh_spot_stop_after_inference(self):
        """A VWAP stop crossed during a slow turn exits before HOLD is honored."""

        worker, agent, _logger, outcome = self._open_long_worker("hold-late-stop")

        def decide(*_args, **_kwargs):
            worker.store.update_ltp_map(
                {
                    (
                        master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                        master_file.NIFTY_INDEX_SECURITY_ID,
                    ): 94.0
                }
            )
            return outcome

        def exit_position(_reason):
            worker.pos.active = False
            worker._cpr_state = None

        agent.decide.side_effect = decide
        worker.exit_position = MagicMock(side_effect=exit_position)

        worker.process_strategy_frame(pd.DataFrame([{"close": 101.0}]))

        worker.exit_position.assert_called_once_with("CPR_AI_VWAP_STOP")
        self.assertFalse(worker.pos.active)

    def test_hold_rechecks_fresh_max_loss_after_inference(self):
        """A mark loss incurred during inference flattens the sold leg."""

        worker, agent, _logger, outcome = self._open_long_worker("hold-late-max-loss")
        worker.max_loss = 400.0
        option_key = (
            worker.pos.option_exchange_segment,
            worker.pos.option_security_id,
        )
        worker.store.update_ltp_map({option_key: 10.0})

        def decide(*_args, **_kwargs):
            # A sold option getting dearer (10 -> 19) is a 450-rupee open loss.
            worker.store.update_ltp_map({option_key: 19.0})
            return outcome

        def handle_max_loss(_total_pnl, _open_pnl):
            worker.pos.active = False
            worker._cpr_state = None

        agent.decide.side_effect = decide
        worker.handle_max_loss_and_stop = MagicMock(side_effect=handle_max_loss)

        worker.process_strategy_frame(pd.DataFrame([{"close": 101.0}]))

        worker.handle_max_loss_and_stop.assert_called_once_with(-450.0, -450.0)
        self.assertFalse(worker.pos.active)

    def test_stale_exit_cannot_close_a_replacement_position(self):
        """A decision frozen for a closed trade cannot act on its successor."""

        worker, agent, logger, outcome = self._open_long_worker("exit-replaced-position")
        worker._prior_accepted_regime = "SIDEWAYS"
        outcome.action = "EXIT"
        outcome.accepted_regime = "TRENDING"
        outcome.proposal = SimpleNamespace(setup="PREMISE_EXIT")

        def decide(*_args, **_kwargs):
            worker.pos = master_file.PaperPosition(
                active=True,
                direction="LONG",
                symbol="NIFTY-REPLACEMENT",
                quantity=50,
                entry_trade_price=20.0,
                option_security_id=456,
                option_exchange_segment="NSE_FNO",
                option_right="PE",
                option_strike=25100.0,
                option_expiry=date(2026, 8, 13),
                option_opening_side="SELL",
                live_leg=self._live_state("N", entry_price=20.0, opening_side="SELL"),
            )
            worker._cpr_state = master_file.CPRAITradeState(
                original_entry_price=110.0,
                original_risk_points=5.0,
                original_protective_stop=105.0,
                premise="TREND_DAY_CONTINUATION",
                accepted_regime="TRENDING",
                candidate={},
            )
            return outcome

        agent.decide.side_effect = decide
        worker.exit_position = MagicMock()

        worker.process_strategy_frame(pd.DataFrame([{"close": 101.0}]))

        worker.exit_position.assert_not_called()
        self.assertEqual(worker.pos.symbol, "NIFTY-REPLACEMENT")
        logger.write.assert_called_once()
        self.assertEqual(
            logger.write.call_args.kwargs["execution"],
            {
                "mode": "LIVE",
                "submitted": False,
                "status": "STALE_POSITION_RESPONSE",
            },
        )
        self.assertEqual(worker._prior_accepted_regime, "SIDEWAYS")

    def test_post_inference_exposure_gate_does_not_block_exit(self):
        """Risk-reducing EXIT remains fail-open when entry gates close."""

        worker, agent, logger, outcome = self._open_long_worker("exit-race")
        outcome.action = "EXIT"

        def decide(*_args, **_kwargs):
            worker.stop_event.set()
            worker._market_data_entries_allowed = lambda: False
            return outcome

        def exit_position(_reason):
            worker.pos.active = False

        agent.decide.side_effect = decide
        worker.exit_position = MagicMock(side_effect=exit_position)

        worker.process_strategy_frame(pd.DataFrame([{"close": 101.0}]))

        worker.exit_position.assert_called_once_with("CPR_AI_PREMISE_EXIT")
        self.assertFalse(worker.pos.active)
        self.assertEqual(
            logger.write.call_args.kwargs["execution"]["status"],
            "EXIT_CONFIRMED",
        )

    def _entry_worker(self, *, submitted=True, live_state=None):
        """Flat worker whose Codex turn accepts the bullish candidate at 11:30."""

        worker, agent, logger = self._worker()
        worker._latest_frozen_context = lambda: {
            "session_levels": {},
            "momentum_vwap": {},
            "market_structure": _eligible_structure(),
            "position_state": {"is_flat": True, "entries_today": worker._entries_today()},
        }
        # The mocked agent never compares signatures; bar identity (the
        # timestamp) is what the worker itself dedupes on.
        worker._completed_bar_signature = lambda frame: str(frame.iloc[-1]["timestamp"])
        worker._get_underlying_spot = MagicMock(return_value=100.0)
        outcome = agent.decide.return_value
        outcome.action = "ENTER_LONG"
        outcome.accepted = True
        outcome.accepted_regime = "TRENDING"
        outcome.entry_price = 100.0
        outcome.stop_price = 95.0
        outcome.risk_points = 5.0
        outcome.proposal = SimpleNamespace(setup="TREND_DAY_CONTINUATION")

        def enter(direction, entry, stop, target, **_terms):
            if submitted:
                worker.pos = master_file.PaperPosition(
                    active=True, direction=direction, quantity=50, entry_trade_price=10.0,
                    entry_underlying=entry, stop_underlying=stop, option_opening_side="SELL",
                )
            elif live_state is not None:
                worker._orphan_live_legs = [{"live_leg": live_state}]
            return submitted

        worker.enter_position = MagicMock(side_effect=enter)
        return worker, agent, logger

    @staticmethod
    def _bar(stamp):
        """One completed bar starting at ``stamp`` (naive IST)."""

        return pd.DataFrame([{"timestamp": pd.Timestamp(stamp), "close": 100.0}])

    def test_flat_worker_never_consults_codex_without_a_host_candidate(self):
        """No eligible candidate means nothing to accept or veto: no model turn at all."""

        for structure in ({}, {"trend_day_candidate": {"eligible": False, "reason": "range_not_expanded"}}):
            with self.subTest(structure=structure):
                worker, agent, logger = self._worker()
                worker._latest_frozen_context = lambda structure=structure: {
                    "session_levels": {},
                    "momentum_vwap": {},
                    "market_structure": structure,
                    "position_state": {"is_flat": True},
                }
                worker._completed_bar_signature = lambda _frame: "no-candidate"

                worker.process_strategy_frame(self._bar("2026-08-03 11:30"))

                agent.decide.assert_not_called()
                logger.write.assert_not_called()

    def test_one_entry_per_session_then_no_codex_until_the_next_session(self):
        """After today's entry -- even once flat again -- Codex is not consulted until tomorrow."""

        worker, agent, _logger = self._entry_worker()
        worker.process_strategy_frame(self._bar("2026-08-03 11:30"))
        worker.enter_position.assert_called_once()
        self.assertEqual(worker._position_state_payload()["entries_today"], 1)

        worker.pos = master_file.PaperPosition()  # stopped out, flat again
        worker._cpr_state = None
        agent.decide.reset_mock()
        worker.process_strategy_frame(self._bar("2026-08-03 11:35"))
        agent.decide.assert_not_called()

        worker.process_strategy_frame(self._bar("2026-08-04 11:30"))
        agent.decide.assert_called_once()
        self.assertEqual(worker.enter_position.call_count, 2)

    def test_clean_refusal_keeps_the_entry_but_indeterminate_exposure_consumes_it(self):
        """A clean broker/host refusal can retry on a later bar; possible exposure cannot."""

        refused, _agent, _logger = self._entry_worker(submitted=False)
        refused.process_strategy_frame(self._bar("2026-08-03 11:30"))
        refused.process_strategy_frame(self._bar("2026-08-03 11:35"))
        self.assertEqual(refused.enter_position.call_count, 2)

        unknown = self._live_state("N", filled=0, confirmed=0, indeterminate=True, entry_price=0.0)
        risky, _agent, _logger = self._entry_worker(submitted=False, live_state=unknown)
        risky.process_strategy_frame(self._bar("2026-08-03 11:30"))
        risky.process_strategy_frame(self._bar("2026-08-03 11:35"))
        self.assertEqual(risky.enter_position.call_count, 1)

    def test_entry_is_blocked_when_fresh_spot_already_crossed_the_vwap_stop(self):
        """A slow turn cannot open a trade its own stop would close on the first poll."""

        for spot, reason in ((95.0, "stop_already_breached"), (0.0, "spot_unavailable")):
            with self.subTest(reason=reason):
                worker, _agent, logger = self._entry_worker()
                worker._get_underlying_spot = MagicMock(return_value=spot)

                worker.process_strategy_frame(self._bar("2026-08-03 11:30"))

                worker.enter_position.assert_not_called()
                self.assertEqual(logger.write.call_args.kwargs["execution"]["blocked_reason"], reason)
                # The blocked bar did not use up the session's single entry.
                self.assertEqual(worker._entries_today(), 0)

    def test_open_position_payload_exposes_fixed_stop_and_entries_today(self):
        """Codex sees the fixed VWAP stop and the used entry, never quantities or symbols."""

        worker, _agent, _logger = self._worker()
        worker._decision_session_date = date(2026, 8, 3)
        worker._entry_session_date = date(2026, 8, 3)
        worker.pos = master_file.PaperPosition(active=True, direction="SHORT", symbol="SECRET", quantity=50)
        worker._cpr_state = master_file.CPRAITradeState(
            original_entry_price=100.0,
            original_risk_points=6.0,
            original_protective_stop=106.0,
            premise="TREND_DAY_CONTINUATION",
            accepted_regime="TRENDING",
            candidate={},
        )

        payload = worker._position_state_payload()

        self.assertEqual(
            payload,
            {
                "is_flat": False,
                "direction": "SHORT",
                "original_entry_price": 100.0,
                "original_risk_points": 6.0,
                "original_protective_stop": 106.0,
                "current_protective_stop": 106.0,
                "premise": "TREND_DAY_CONTINUATION",
                "setup": "TREND_DAY_CONTINUATION",
                "entries_today": 1,
            },
        )
        # The payload must pass the real, strict allowlist.
        self.assertEqual(
            master_file.CPR_AI_CONTEXT_LOGIC.validate_position_state(payload)["entries_today"], 1
        )

    def test_rejected_live_exit_keeps_the_sold_leg_and_its_stop_open(self):
        """An unconfirmed BUY-to-close leaves the position and sidecar for reconciliation."""

        worker, _agent, _logger, _outcome = self._open_long_worker("exit-rejected")
        state = worker._cpr_state

        def reject(side, leg, *, opens_exposure):
            self.assertEqual(side, "BUY")
            self.assertFalse(opens_exposure)
            return master_file.OrderResult(
                order_id="",
                requested_quantity=50,
                filled_quantity=0,
                remaining_quantity=50,
                status=master_file.OrderStatus.REJECTED,
                broker_state="REJECTED",
                reason="synthetic rejection",
            )

        worker._place_real_leg = MagicMock(side_effect=reject)
        worker.exit_position("CPR_AI_VWAP_STOP")

        self.assertTrue(worker.pos.active)
        self.assertIs(worker._cpr_state, state)
        self.assertEqual(worker.realized_pnl, 0.0)


class TestSessionStatePersistence(unittest.TestCase):
    """The runner half of crash-durable state.

    The module's own rules are covered in Tests/Dependencies/test_session_state.py;
    what matters here is that the runner actually FEEDS it -- every trade event,
    and every open position with the entry price a resume depends on.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=threading.Event(), broker=MagicMock()
        )
        self.worker.strategy_name = "Renko"

    def _open_position(self):
        # LONG/SHORT is what every single-leg entry path writes (enter_position);
        # a "BULLISH" fixture here hid the 25 Nov 2026 restore failure.
        return master_file.PaperPosition(
            active=True,
            direction="LONG",
            symbol="NIFTY-Aug2026-24550-CE",
            quantity=75,
            entry_trade_price=112.35,
            entry_underlying=24561.2,
            stop_underlying=24510.0,
            target_underlying=24640.0,
            option_security_id=43210,
            option_exchange_segment="NSE_FNO",
            option_right="CE",
            option_strike=24550.0,
            option_expiry=date(2026, 8, 11),
            option_lot_size=75,
        )

    # -- end-of-day cleanup ----------------------------------------------
    def test_session_state_files_are_removed_only_after_a_published_natural_eod(self):
        """The files are the only durable record when the Sheet write fails, so
        a Ctrl+C or an unpublished day must keep them for reconciliation."""
        outcome = master_file.SessionFinalizationOutcome
        cases = [
            (True, outcome(finalized=True, results_published=True), True),
            (True, outcome(finalized=True, results_published=False), False),
            (False, outcome(finalized=True, results_published=False), False),
            (False, outcome(finalized=True, results_published=True), False),
        ]
        for natural_eod, finalization, expect_removed in cases:
            with self.subTest(natural_eod=natural_eod, finalization=finalization):
                state = MagicMock()
                master_file._remove_published_session_state(
                    state, finalization, natural_eod=natural_eod
                )
                self.assertEqual(state.remove_session_files.called, expect_removed)
        # Persistence disabled: nothing to remove, and nothing raises.
        master_file._remove_published_session_state(
            None, outcome(finalized=True, results_published=True), natural_eod=True
        )

    def test_main_removes_session_state_only_after_marking_it_clean(self):
        """Read as source, like the dashboard ordering test: the cleanup must
        follow the final snapshot and mark_clean_shutdown, never precede them."""
        main_source = (RUNTIME_DIR / "runner" / "main.py").read_text(encoding="utf-8")
        self.assertLess(
            main_source.index("session_state.mark_clean_shutdown("),
            main_source.index("_remove_published_session_state("),
        )

    # -- the choke point -------------------------------------------------
    def test_every_trade_event_reaches_the_state_store(self):
        """One hook on publish_trade_event covers all 25 call sites."""
        state = MagicMock()
        self.worker.session_state = state
        self.worker.publish_trade_event({"action": "EXIT", "pnl": -929.5})

        state.record_trade_event.assert_called_once()
        recorded = state.record_trade_event.call_args.args[0]
        self.assertEqual(recorded["pnl"], -929.5)
        # publish_trade_event stamps these before handing the event over.
        self.assertEqual(recorded["strategy"], "Renko")
        self.assertEqual(recorded["mode"], "PAPER")

    def test_state_is_recorded_even_without_telegram(self):
        """Notifications are optional; losing the day's books is not."""
        state = MagicMock()
        self.worker.session_state = state
        self.worker.trade_event_queue = None
        self.worker.publish_trade_event({"action": "EXIT", "pnl": 1.0})
        state.record_trade_event.assert_called_once()

    def test_a_failing_state_store_never_breaks_telegram_or_trading(self):
        state = MagicMock()
        state.record_trade_event.side_effect = RuntimeError("disk full")
        self.worker.session_state = state
        self.worker.trade_event_queue = master_file.queue.Queue(maxsize=10)

        self.worker.publish_trade_event({"action": "EXIT", "pnl": 1.0})  # must not raise
        # publish_trade_event swallows the failure; trading continues either way.
        self.assertTrue(state.record_trade_event.called)

    def test_no_state_store_is_a_silent_no_op(self):
        self.worker.session_state = None
        self.worker.trade_event_queue = master_file.queue.Queue(maxsize=10)
        self.worker.publish_trade_event({"action": "EXIT", "pnl": 1.0})
        self.assertEqual(self.worker.trade_event_queue.qsize(), 1)

    # -- snapshots -------------------------------------------------------
    def test_snapshot_captures_entry_price_stop_target_and_live_mark(self):
        self.worker.pos = self._open_position()
        self.worker.realized_pnl = -929.5
        self.worker.completed_trades = 2
        self.store.update_ltp_map({("NSE_FNO", 43210): 98.1})

        snapshot = master_file._worker_session_state_snapshot(self.worker)

        self.assertEqual(snapshot["strategy"], "Renko")
        self.assertEqual(snapshot["realized_pnl"], -929.5)
        self.assertEqual(snapshot["completed_trades"], 2)
        self.assertFalse(snapshot["live_trading"])
        position = snapshot["open_position"]
        self.assertEqual(position["entry_trade_price"], 112.35)
        self.assertEqual(position["stop_underlying"], 24510.0)
        self.assertEqual(position["target_underlying"], 24640.0)
        self.assertEqual(position["last_mark_ltp"], 98.1)
        # (98.10 - 112.35) * 75
        self.assertAlmostEqual(position["unrealized_pnl"], -1068.75, places=2)

    def test_flat_worker_snapshots_no_position(self):
        snapshot = master_file._worker_session_state_snapshot(self.worker)
        self.assertNotIn("open_position", snapshot)

    def test_leg_marks_read_the_cache_only(self):
        """This runs on the supervisor thread; a broker call would stall it."""
        self.worker.pos = self._open_position()
        broker = self.worker.broker
        marks = master_file._position_leg_marks(self.worker.pos, self.store)

        self.assertEqual(marks, {})  # cache cold -> no mark, and...
        broker.fetch_ltp_map.assert_not_called()  # ...no network fallback.

    def test_snapshot_of_a_broken_worker_does_not_blind_the_others(self):
        broken = MagicMock()
        broken.strategy_name = "Broken"
        type(broken).completed_trades = property(
            lambda _self: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        snapshots = master_file._session_state_snapshots([broken, self.worker])
        self.assertEqual([s["strategy"] for s in snapshots], ["Broken", "Renko"])
        self.assertFalse(snapshots[0]["snapshot_valid"])
        self.assertTrue(snapshots[1]["snapshot_valid"])

    # -- supervisor heartbeat -------------------------------------------
    def test_heartbeat_is_throttled_to_its_interval(self):
        """~75 lines a session, not one per supervised tick."""
        state = MagicMock()
        state.health.return_value = {
            "marks_writes": 3, "marks_age_seconds": 4.0, "open_positions": 1,
            "trades_recorded": 7, "write_failures_logged": False,
        }
        now = time.monotonic()
        # A heartbeat emitted moments ago must NOT produce another...
        fresh = master_file._emit_supervisor_heartbeat(state, [self.worker], now)
        self.assertEqual(fresh, now, "must not re-emit inside the interval")
        state.health.assert_not_called()

        # ...but one from long ago must.
        stale = now - master_file.SESSION_STATE_HEARTBEAT_SECONDS - 1
        emitted = master_file._emit_supervisor_heartbeat(state, [self.worker], stale)
        self.assertGreater(emitted, stale)
        state.health.assert_called_once()

    def test_heartbeat_checks_for_a_stalled_snapshot_loop(self):
        """The heartbeat is also where the 2026-08-12 stall would surface."""
        state = MagicMock()
        state.health.return_value = {
            "marks_writes": 12, "marks_age_seconds": 9000.0, "open_positions": 11,
            "trades_recorded": 108, "write_failures_logged": False,
        }
        master_file._emit_supervisor_heartbeat(state, [self.worker], None)
        state.warn_if_marks_stalled.assert_called_once()

    def test_heartbeat_never_breaks_supervision(self):
        """A diagnostic that can kill the supervisor is worse than none."""
        state = MagicMock()
        state.health.side_effect = RuntimeError("boom")
        before = time.monotonic()
        stamp = master_file._emit_supervisor_heartbeat(state, [self.worker], None)
        # It still advances the stamp, so a broken health() cannot spin the log.
        self.assertGreaterEqual(stamp, before)

    def test_first_heartbeat_always_fires_regardless_of_the_monotonic_origin(self):
        """`None` means "never emitted"; 0.0 would be platform-dependent.

        `time.monotonic()` has an arbitrary origin -- machine uptime on Windows,
        near zero in a freshly booted Linux container. Seeding the stamp with
        0.0 therefore reads as "long ago" on one and "just now" on the other,
        which is exactly how this slipped through locally and failed in CI: the
        first heartbeat fired here and was suppressed for five minutes there.
        """
        state = MagicMock()
        state.health.return_value = {
            "marks_writes": 0, "marks_age_seconds": 0.0, "open_positions": 0,
            "trades_recorded": 0, "write_failures_logged": False,
        }
        master_file._emit_supervisor_heartbeat(state, [self.worker], None)
        state.health.assert_called_once()

    # -- resume ----------------------------------------------------------
    def test_position_record_round_trips_through_the_file(self):
        original = self._open_position()
        record = master_file.serialize_position(original, leg_marks={"option": 98.1})
        # Force it through JSON: that is what a real recovery reads.
        rebuilt = master_file._paper_position_from_record(json.loads(json.dumps(record)))

        self.assertTrue(rebuilt.active)
        self.assertEqual(rebuilt.entry_trade_price, original.entry_trade_price)
        self.assertEqual(rebuilt.quantity, original.quantity)
        self.assertEqual(rebuilt.stop_underlying, original.stop_underlying)
        self.assertEqual(rebuilt.target_underlying, original.target_underlying)
        self.assertEqual(rebuilt.option_expiry, original.option_expiry)
        self.assertEqual(rebuilt.option_security_id, original.option_security_id)
        self.assertEqual(getattr(rebuilt, "option_opening_side", None), "BUY")
        # Broker exposure is never asserted by this file.
        self.assertIsNone(rebuilt.live_leg)

    def test_legacy_position_record_without_opening_side_defaults_to_buy(self):
        """Marks written before side-aware positions remain safely resumable."""

        record = master_file.serialize_position(self._open_position())
        self.assertIsNotNone(record)
        record.pop("option_opening_side", None)

        rebuilt = master_file._paper_position_from_record(record)

        self.assertEqual(getattr(rebuilt, "option_opening_side", None), "BUY")

    def test_incomplete_record_is_rejected_rather_than_half_restored(self):
        for broken in (
            {"quantity": 0, "entry_trade_price": 112.35, "option_security_id": 1},
            {"quantity": 75, "entry_trade_price": 0.0, "option_security_id": 1},
            {"quantity": 75, "entry_trade_price": 112.35, "option_security_id": 0},
        ):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                master_file._paper_position_from_record(broken)

    def test_nonfunctional_position_contract_is_rejected_before_resume(self):
        """A record needs executable risk and contract data, not merely a size."""

        valid = master_file.serialize_position(self._open_position())
        self.assertIsNotNone(valid)
        invalid_mutations = (
            ("direction", ""),
            ("direction", "SIDEWAYS"),
            # Hedged positions say BULLISH/BEARISH; no single-leg entry does.
            ("direction", "BULLISH"),
            ("symbol", ""),
            ("option_exchange_segment", ""),
            ("option_right", "XX"),
            ("option_expiry", None),
            ("option_strike", 0),
            ("option_lot_size", 0),
            ("entry_underlying", 0),
            ("stop_underlying", -1.0),
            ("target_underlying", -1.0),
            ("stop_underlying", float("nan")),
            ("target_underlying", float("inf")),
        )
        for key, value in invalid_mutations:
            with self.subTest(key=key, value=value):
                broken = dict(valid)
                broken[key] = value
                with self.assertRaises(ValueError):
                    master_file._paper_position_from_record(broken)

        for direction, right, stop, target in (
            ("LONG", "CE", 24600.0, 24700.0),
            ("SHORT", "PE", 24400.0, 24300.0),
            ("LONG", "PE", 24500.0, 24700.0),
            ("SHORT", "CE", 24700.0, 24500.0),
            # Only a level that is SET is checked, and it still must sit on its side.
            ("LONG", "CE", 24600.0, 0.0),
            ("LONG", "CE", 0.0, 24500.0),
            ("SHORT", "PE", 24500.0, 0.0),
            ("SHORT", "PE", 0.0, 24600.0),
        ):
            with self.subTest(direction=direction, right=right, stop=stop, target=target):
                broken = dict(valid)
                broken.update(
                    direction=direction,
                    option_right=right,
                    stop_underlying=stop,
                    target_underlying=target,
                )
                with self.assertRaises(ValueError):
                    master_file._paper_position_from_record(broken)

    def test_the_25_nov_records_that_failed_to_restore_now_rebuild(self):
        """Reproduction: at 09:28 on 25 Nov 2026 five open paper positions were
        refused with "incomplete or unsafe persisted position" and those workers
        started FLAT. The validator demanded BULLISH/BEARISH, which no single-leg
        worker writes, and a positive target, which Supertrend never sets. These
        are the records from that log, field for field."""
        common = {
            "quantity": 65, "entry_underlying": 25724.75,
            "option_exchange_segment": "NSE_FNO", "option_expiry": "2026-12-29",
            "option_lot_size": 65, "option_opening_side": "BUY",
        }
        records = {
            "ML Ensemble": dict(
                common, direction="SHORT", symbol="NIFTY-Dec2026-25700-PE",
                entry_trade_price=297.65, stop_underlying=26367.868749999998,
                target_underlying=24438.512499999997, option_security_id=42751,
                option_right="PE", option_strike=25700.0,
            ),
            "Opening Range Breakout": dict(
                common, direction="LONG", symbol="NIFTY-Dec2026-25750-CE",
                entry_trade_price=320.25, stop_underlying=25338.87875,
                target_underlying=26496.4925, option_security_id=42752,
                option_right="CE", option_strike=25750.0,
            ),
            "Supertrend": dict(
                common, direction="LONG", symbol="NIFTY-Dec2026-25750-CE",
                entry_trade_price=320.25, stop_underlying=25517.810616440132,
                target_underlying=0.0, option_security_id=42752,
                option_right="CE", option_strike=25750.0,
            ),
        }
        for name, record in records.items():
            with self.subTest(strategy=name):
                rebuilt = master_file._paper_position_from_record(json.loads(json.dumps(record)))
                self.assertTrue(rebuilt.active)
                self.assertEqual(rebuilt.direction, record["direction"])
                self.assertEqual(rebuilt.stop_underlying, record["stop_underlying"])
                self.assertEqual(rebuilt.target_underlying, record["target_underlying"])
                self.assertEqual(rebuilt.entry_trade_price, record["entry_trade_price"])

    def test_a_position_without_stop_or_target_round_trips_unchanged(self):
        """Renko and Heikin-Ashi enter with no stop or target (0.0 = none); they
        exit on their own signals. The restored position must be the same."""
        original = self._open_position()
        original.stop_underlying = 0.0
        original.target_underlying = 0.0
        record = master_file.serialize_position(original)
        rebuilt = master_file._paper_position_from_record(json.loads(json.dumps(record)))
        self.assertEqual(rebuilt.stop_underlying, 0.0)
        self.assertEqual(rebuilt.target_underlying, 0.0)

    def _write_state(
        self, tmpdir, *, live=False, clean=False, session_date=None, marks_lag_seconds=0.0
    ):
        """Write the PAIR of files the store really produces.

        The state is split across a durable document and a `.marks.` sibling, and
        `load_session_state` derives the marks lag from their two `updated_at`
        stamps. Writing only the durable half here would leave the lag unknown,
        which the stale-marks guard correctly refuses -- so the fixture has to
        mirror the real on-disk shape. `marks_lag_seconds` ages the marks file to
        exercise that guard.
        """
        record = master_file.serialize_position(
            self._open_position(), leg_marks={"option": 98.1}
        )
        day = (
            session_date or datetime.now(master_file.IST_TIMEZONE).date()
        ).isoformat()
        durable_at = datetime.now(master_file.IST_TIMEZONE)
        marks_at = durable_at - timedelta(seconds=float(marks_lag_seconds))
        durable = {
            "schema_version": 1,
            "session_date": day,
            "updated_at": durable_at.isoformat(),
            "clean_shutdown": clean,
            "strategies": {"Renko": {"recorded_pnl": -929.5, "recorded_trades": 2}},
            "trades": [],
        }
        marks = {
            "schema_version": 1,
            "session_date": day,
            "updated_at": marks_at.isoformat(),
            "strategies": {
                "Renko": {
                    "live_trading": live,
                    "execution_mode": "LIVE" if live else "PAPER",
                    "realized_pnl": -929.5,
                    "completed_trades": 2,
                    "open_position": record,
                }
            },
        }
        path = Path(tmpdir) / "session_state.json"
        path.write_text(json.dumps(durable), encoding="utf-8")
        Path(str(path).replace(".json", ".marks.json")).write_text(
            json.dumps(marks), encoding="utf-8"
        )
        return str(path)

    def test_resume_refuses_a_stale_marks_file(self):
        """The 2026-08-12 freeze: marks 2h40m behind the durable trade log.

        Restoring that set would invent exposure that had been closed and omit
        exposure that had been opened -- 11 positions against 23 truly open.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_state(tmpdir, marks_lag_seconds=2 * 3600 + 40 * 60)
            restored = master_file._resume_open_positions([self.worker], path)
        self.assertEqual(restored, 0)
        self.assertFalse(self.worker.pos.active)

    def test_resume_restores_position_pnl_and_the_ltp_subscription(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_state(tmpdir)
            restored = master_file._resume_open_positions([self.worker], path)

        self.assertEqual(restored, 1)
        self.assertTrue(self.worker.pos.active)
        self.assertEqual(self.worker.pos.entry_trade_price, 112.35)
        self.assertEqual(self.worker.pos.stop_underlying, 24510.0)
        # The day's books carry over so the max-loss switch is not reset.
        self.assertEqual(self.worker.realized_pnl, -929.5)
        self.assertEqual(self.worker.completed_trades, 2)
        # Without the subscription the resumed leg would never be priced again.
        subscribed = {
            (sub.exchange_segment, sub.security_id)
            for sub in self.store.snapshot_option_subscriptions()
        }
        self.assertIn(("NSE_FNO", 43210), subscribed)

    def test_bookkeeping_restores_even_when_strategy_is_flat(self):
        """A restart cannot grant a fresh daily loss budget to a flat worker."""

        state = {
            "schema_version": 1,
            "session_date": datetime.now(master_file.IST_TIMEZONE).date().isoformat(),
            "clean_shutdown": False,
            "strategies": {
                "Renko": {
                    "recorded_pnl": -1550.0,
                    "recorded_trades": 3,
                    # Deliberately stale snapshot values: event-derived totals win.
                    "realized_pnl": -1000.0,
                    "completed_trades": 2,
                }
            },
            "trades": [],
        }

        restored = master_file._restore_session_bookkeeping([self.worker], state)

        self.assertEqual(restored, 1)
        self.assertEqual(self.worker.realized_pnl, -1550.0)
        self.assertEqual(self.worker.completed_trades, 3)
        self.assertFalse(self.worker.pos.active)

    def test_bookkeeping_restore_is_safe_for_a_live_enabled_worker(self):
        """The broker owns exposure; the local file still owns today's loss total."""

        self.worker.live_trading = True
        state = {
            "schema_version": 1,
            "session_date": datetime.now(master_file.IST_TIMEZONE).date().isoformat(),
            "clean_shutdown": False,
            "strategies": {
                "Renko": {"recorded_pnl": -700.0, "recorded_trades": 1}
            },
            "trades": [],
        }

        self.assertEqual(
            master_file._restore_session_bookkeeping([self.worker], state), 1
        )
        self.assertEqual(self.worker.realized_pnl, -700.0)
        self.assertEqual(self.worker.completed_trades, 1)
        self.assertFalse(self.worker.pos.active)

    def test_resume_refuses_a_live_enabled_worker(self):
        """The broker account, not this file, decides what is open in live."""
        self.worker.live_trading = True
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_state(tmpdir, live=False)  # file says PAPER...
            restored = master_file._resume_open_positions([self.worker], path)
        # ...but THIS session is live-enabled, so it still refuses.
        self.assertEqual(restored, 0)
        self.assertFalse(self.worker.pos.active)

    def test_resume_refuses_a_clean_shutdown_and_a_stale_date(self):
        for kwargs in (
            {"clean": True},
            {"session_date": date(2020, 1, 1)},
        ):
            with self.subTest(**kwargs), tempfile.TemporaryDirectory() as tmpdir:
                self.worker.pos = master_file.PaperPosition()
                path = self._write_state(tmpdir, **kwargs)
                self.assertEqual(
                    master_file._resume_open_positions([self.worker], path), 0
                )
                self.assertFalse(self.worker.pos.active)

    def test_resume_skips_a_strategy_that_is_not_running(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_state(tmpdir)
            self.assertEqual(master_file._resume_open_positions([], path), 0)

    def _patch_marks(self, path, **fields):
        """Open positions live in the `.marks.` sibling, not the durable file."""
        marks_path = Path(str(path).replace(".json", ".marks.json"))
        marks = json.loads(marks_path.read_text(encoding="utf-8"))
        marks["strategies"]["Renko"]["open_position"].update(fields)
        marks_path.write_text(json.dumps(marks), encoding="utf-8")

    def test_resume_leaves_the_worker_flat_when_the_record_is_unusable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_state(tmpdir)
            self._patch_marks(path, quantity=0)
            restored = master_file._resume_open_positions([self.worker], path)

        self.assertEqual(restored, 0)
        self.assertFalse(self.worker.pos.active)

    def test_resume_refuses_an_unsupported_position_shape(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._write_state(tmpdir)
            self._patch_marks(path, position_type="HedgedPaperPosition")
            self.assertEqual(
                master_file._resume_open_positions([self.worker], path), 0
            )
        self.assertFalse(self.worker.pos.active)

    def test_resume_with_no_state_file_is_a_no_op(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = str(Path(tmpdir) / "nothing.json")
            self.assertEqual(
                master_file._resume_open_positions([self.worker], missing), 0
            )


# --------------------------------------------------------------------------
# SLH-012: a stale inference pass that still left a position open.
#
# The generation guard exists so a decision computed against old market state
# can never ACT. It was also dropping the bookkeeping, and that is not just a
# missing log line: `_finalize_journal` returns early when `_open_trade_id is
# None`, so a trade whose open row was skipped gets no close row either and is
# absent from the per-trade journal the reflection coach reads.
#
# Measured on 2026-08-26: the 09:15 long executed through the locked tool
# context, the pass was discarded as "stale generation 2", and that trade
# (+842.25, closed by the mechanical stop) never reached the journal at all.
# --------------------------------------------------------------------------

class SLHuntingStaleGenerationJournalTests(unittest.TestCase):
    """`_consume_agent_decision` is called unbound against a light stub.

    Building a real worker would drag in the SDK, a broker and a data store to
    exercise ten lines of bookkeeping; the method only touches the attributes
    stubbed below, so this keeps the test honest about what it covers.
    """

    def _stub(self, *, generation, current_generation, position_open, was_active=False):
        decision = SimpleNamespace(
            action="ENTER_LONG", confidence=7, setup="stale_pass_setup",
            stop=24338.0, target=24400.0, reasoning="opened during the pass",
        )
        stub = SimpleNamespace(
            _agent_inference_lock=threading.Lock(),
            _agent_inference_thread=SimpleNamespace(is_alive=lambda: False),
            _agent_inference_result=(
                generation, decision, was_active, pd.DataFrame(), None,
            ),
            _agent_generation=current_generation,
            _journal=object(),
            _open_trade_id=None,
            _decisions_path=None,          # decision-journal append is skipped
            _closed_inside_pass=None,      # SLH-021: nothing parked by default
            pos=SimpleNamespace(active=position_open),
            log=MagicMock(),
        )
        stub.opened_rows = []
        stub._journal_open_row = lambda *a: stub.opened_rows.append(a)
        stub.closed_inside_rows = []
        stub._journal_closed_inside_pass = lambda *a: stub.closed_inside_rows.append(a)
        return stub

    def _consume(self, stub):
        worker_cls = getattr(master_file, "SLHuntingAIWorker", None)
        if worker_cls is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        worker_cls._consume_agent_decision(stub)

    def test_stale_pass_that_opened_a_position_is_journalled_and_warned(self):
        stub = self._stub(generation=2, current_generation=3, position_open=True)
        self._consume(stub)

        # The trade reaches the journal instead of vanishing.
        self.assertEqual(len(stub.opened_rows), 1)
        # ...and the operator is told, at WARNING.
        warned = " ".join(str(c) for c in stub.log.warning.call_args_list)
        self.assertIn("stale generation", warned)
        self.assertIn("OPEN", warned)
        self.assertIn("NOT acted on", warned)

    def test_stale_pass_that_opened_nothing_is_still_simply_dropped(self):
        """The guard's ordinary case must not become noisy."""
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        self._consume(stub)

        self.assertEqual(stub.opened_rows, [])
        self.assertEqual(stub.log.warning.call_count, 0)
        info = " ".join(str(c) for c in stub.log.info.call_args_list)
        self.assertIn("Discarding late SL Hunting result", info)

    def test_a_fresh_pass_is_unaffected(self):
        """Same generation: normal path, journalled, no warning."""
        stub = self._stub(generation=4, current_generation=4, position_open=True)
        self._consume(stub)

        self.assertEqual(len(stub.opened_rows), 1)
        self.assertEqual(stub.log.warning.call_count, 0)

    def test_a_stale_pass_never_reopens_an_already_journalled_trade(self):
        """`_open_trade_id` set means the row exists; do not write a second."""
        stub = self._stub(generation=2, current_generation=3, position_open=True)
        stub._open_trade_id = "already-open"
        self._consume(stub)

        self.assertEqual(stub.opened_rows, [])
        self.assertEqual(stub.log.warning.call_count, 0)

    # ----- SLH-021: the pass's trade already CLOSED before the harvest --------
    def test_slh021_a_stale_pass_whose_trade_already_closed_is_journalled(self):
        """4 Sep, 15 Sep and 30 Sep 2026: stopped three to four seconds after the
        fill, so the position is FLAT at the harvest. SLH-012 keyed on an OPEN
        position and discarded the pass; the parked close must be written."""
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        parked = {"static": {"exit_reason": "AI_STOP"}}
        stub._closed_inside_pass = parked
        self._consume(stub)

        self.assertEqual(len(stub.closed_inside_rows), 1)
        self.assertIs(stub.closed_inside_rows[0][3], parked)
        self.assertEqual(stub.opened_rows, [])          # flat: nothing else to open
        self.assertIsNone(stub._closed_inside_pass)     # consumed, never reused
        warned = " ".join(str(c) for c in stub.log.warning.call_args_list)
        self.assertIn("CLOSED", warned)
        self.assertIn("NOT acted on", warned)
        info = " ".join(str(c) for c in stub.log.info.call_args_list)
        self.assertNotIn("Discarding", info)

    def test_slh021_the_decision_of_that_pass_reaches_the_decisions_log(self):
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        stub._closed_inside_pass = {"static": {}}
        stub._decisions_path = "decisions.jsonl"
        journal_mod = master_file.SL_HUNTING_JOURNAL_MODULE
        if journal_mod is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        with patch.object(journal_mod, "append_decision") as append, \
                patch.object(journal_mod, "make_decision_record", return_value={"row": 1}):
            self._consume(stub)
        append.assert_called_once_with("decisions.jsonl", {"row": 1})

    def test_slh021_a_fresh_pass_whose_trade_already_closed_is_journalled(self):
        """The agent's own EXIT inside the pass does not bump the generation."""
        stub = self._stub(generation=4, current_generation=4, position_open=False)
        stub._closed_inside_pass = {"static": {}}
        self._consume(stub)

        self.assertEqual(len(stub.closed_inside_rows), 1)
        self.assertEqual(stub.log.warning.call_count, 0)

    def test_slh021_a_deferred_parked_row_is_never_overwritten_by_a_second_open(self):
        """A parked NIFTY-only cut still waiting on its mirror owns the row id; a
        second position the same pass opened must not clobber it."""
        stub = self._stub(generation=4, current_generation=4, position_open=True)
        stub._closed_inside_pass = {"static": {}}

        def _defer(*_a):
            stub._open_trade_id = "deferred-behind-mirror"

        stub._journal_closed_inside_pass = _defer
        self._consume(stub)

        self.assertEqual(stub.opened_rows, [])
        self.assertEqual(stub._open_trade_id, "deferred-behind-mirror")

    def test_slh021_a_parked_close_is_dropped_with_an_empty_payload(self):
        """Never left behind for the NEXT pass to claim as its own."""
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        stub._agent_inference_result = None
        stub._closed_inside_pass = {"static": {}}
        self._consume(stub)

        self.assertIsNone(stub._closed_inside_pass)
        self.assertEqual(stub.closed_inside_rows, [])

if __name__ == "__main__":
    # Use the custom runner so both `python file.py` and any other direct
    # invocation produce verbose per-test output PLUS the final summary.
    sys.exit(0 if _run_with_logging() else 1)


class SheetEmptyUpdateDiagnosisTests(unittest.TestCase):
    """OPS-002: an empty Google Sheet update must say WHY when it is a fault.

    On 2026-09-01 the runner logged one bland INFO line, "nothing to write",
    and the day's P&L never reached the tracker. The new "September 2026" tab
    had been copied from August and still carried 2026-08-01..2026-08-30 as its
    date headers, so every day was skipped: today for the missing column, and
    August for the wrong month. Both `updates` and `unmatched` came back empty,
    because `unmatched` only tracks strategy ROW labels and the loop never
    reached the strategy inner loop -- so nothing warned, for a whole session.
    """

    HEADER_SEPT = ["", "2026-09-01", "2026-09-02"]
    HEADER_AUG = ["", "2026-08-01", "2026-08-02"]

    def _diagnose(self, values, pnl_by_day, today="2026-09-01", tab="September 2026"):
        if master_file is None:
            self.skipTest("master module unavailable")
        return master_file._diagnose_empty_sheet_update(values, pnl_by_day, today, tab)

    def test_month_boundary_tab_with_stale_date_headers_is_reported(self):
        """The 2026-09-01 incident itself: right tab, previous month's headers."""
        values = [self.HEADER_AUG, ["Renko Strategy", "", ""]]
        pnl = {"2026-09-01": {"Renko": 100.0, "CPR": -50.0}}

        message = self._diagnose(values, pnl)

        self.assertIsNotNone(message, "a stale-header tab must not fail silently")
        # It has to name the date, the tab, and the count, or the operator cannot
        # tell this from an ordinary quiet day.
        self.assertIn("2026-09-01", message)
        self.assertIn("September 2026", message)
        self.assertIn("2 strategy figures", message)
        self.assertIn("month-boundary trap", message)
        # And it must say the data is recoverable, so nobody re-keys it by hand.
        self.assertIn("backfills today automatically", message)

    def test_completely_empty_tab_is_reported(self):
        message = self._diagnose([], {"2026-09-01": {"Renko": 1.0}})
        self.assertIsNotNone(message)
        self.assertIn("EMPTY", message)

    def test_a_genuinely_quiet_day_stays_quiet(self):
        """The column exists and today has figures -> not this helper's business.

        Asserted so the warning cannot decay into noise on every normal run.
        """
        values = [self.HEADER_SEPT, ["Renko Strategy", "", ""]]
        self.assertIsNone(self._diagnose(values, {"2026-09-01": {"Renko": 1.0}}))

    def test_no_figures_for_today_at_all_is_not_a_fault(self):
        """A day the runner produced nothing for is quiet, not broken."""
        values = [self.HEADER_SEPT, ["Renko Strategy", "", ""]]
        self.assertIsNone(self._diagnose(values, {"2026-08-31": {"Renko": 1.0}}))


class TestOwnedOpenPositions(unittest.TestCase):
    """The hook that answers "what, exactly, is open?".

    `_paper_positions_active` has always answered "is anything open?", but
    every reporting surface -- the crash-durable marks file, and now the
    monitoring dashboard -- needs the second question. Before this hook they
    read `worker.pos` alone, so the three families that keep exposure
    elsewhere were invisible: a mid-session crash lost them entirely.
    """

    def _atm_worker(self):
        worker = master_file.AtmSingleLegStrategyWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(),
            broker=MagicMock(),
        )
        worker.strategy_name = "Renko"
        return worker

    def _single_leg(self, symbol="NIFTY-24550-CE", security_id=43210, side="BUY"):
        return master_file.PaperPosition(
            active=True,
            direction="BULLISH",
            symbol=symbol,
            quantity=75,
            entry_trade_price=100.0,
            option_security_id=security_id,
            option_exchange_segment="NSE_FNO",
            option_right="CE",
            option_strike=24550.0,
            option_lot_size=75,
            option_opening_side=side,
        )

    # -- the base implementation ----------------------------------------
    def test_flat_worker_owns_nothing(self):
        self.assertEqual(self._atm_worker()._owned_open_positions(), ())

    def test_open_worker_owns_its_pos_under_the_pos_slot(self):
        worker = self._atm_worker()
        worker.pos = self._single_leg()
        owned = worker._owned_open_positions()
        self.assertEqual([slot for slot, _ in owned], ["pos"])
        self.assertIs(owned[0][1], worker.pos)

    # -- the three families that keep exposure outside `pos` -------------
    def test_delta20_enumerates_both_spreads(self):
        worker = master_file.Delta20HedgedSpreadWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(),
            broker=MagicMock(),
        )
        self.assertEqual(worker._owned_open_positions(), ())
        worker.ce_pos = master_file.HedgedPaperPosition(active=True, direction="CE")
        worker.pe_pos = master_file.HedgedPaperPosition(active=True, direction="PE")
        self.assertEqual(
            [slot for slot, _ in worker._owned_open_positions()], ["ce_pos", "pe_pos"]
        )
        # One side closing must drop exactly that side.
        worker.ce_pos = master_file.HedgedPaperPosition()
        self.assertEqual([slot for slot, _ in worker._owned_open_positions()], ["pe_pos"])

    def test_long_strangle_enumerates_both_legs(self):
        worker = master_file.LongStrangleWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(),
            broker=MagicMock(),
        )
        self.assertEqual(worker._owned_open_positions(), ())
        worker.ce_pos = self._single_leg(symbol="NIFTY-CE", security_id=1001)
        worker.pe_pos = self._single_leg(symbol="NIFTY-PE", security_id=1002)
        self.assertEqual(
            [slot for slot, _ in worker._owned_open_positions()], ["ce_pos", "pe_pos"]
        )

    @unittest.skipIf(getattr(master_file, "SLHuntingAIWorker", None) is None, SL_HUNTING_SKIP_REASON)
    def test_sl_hunting_enumerates_the_banknifty_mirror_beside_the_nifty_leg(self):
        worker = master_file.SLHuntingAIWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(),
            broker=MagicMock(),
        )
        worker.pos = self._single_leg(symbol="NIFTY-24550-CE", security_id=1)
        worker._mirror_pos = self._single_leg(symbol="BANKNIFTY-57900-CE", security_id=2)
        self.assertEqual(
            [slot for slot, _ in worker._owned_open_positions()], ["pos", "mirror_pos"]
        )
        # A lone mirror is still owned exposure -- that asymmetry is the whole
        # point of the mirror being evaluated independently of the NIFTY leg.
        worker.pos = master_file.PaperPosition()
        self.assertEqual([slot for slot, _ in worker._owned_open_positions()], ["mirror_pos"])

    # -- the two hooks must never disagree -------------------------------
    def test_the_two_hooks_agree_for_every_family(self):
        """`bool(owned) == is anything active`, checked per family.

        These are separate methods -- one gates flattening, a live-money path;
        the other is reporting -- so nothing structurally forces them to
        agree. Drift would mean either a flatten that skips real exposure or a
        report that hides it.
        """
        store, stop = master_file.SharedMarketDataStore(), threading.Event()
        cases = [
            (
                master_file.AtmSingleLegStrategyWorker(
                    store=store, stop_event=stop, broker=MagicMock()
                ),
                lambda w: setattr(w, "pos", self._single_leg()),
            ),
            (
                master_file.Delta20HedgedSpreadWorker(
                    store=store, stop_event=stop, broker=MagicMock()
                ),
                lambda w: setattr(
                    w, "pe_pos", master_file.HedgedPaperPosition(active=True, direction="PE")
                ),
            ),
            (
                master_file.LongStrangleWorker(
                    store=store, stop_event=stop, broker=MagicMock()
                ),
                lambda w: setattr(w, "ce_pos", self._single_leg()),
            ),
        ]
        for worker, open_one in cases:
            with self.subTest(worker=type(worker).__name__):
                self.assertEqual(
                    bool(worker._owned_open_positions()), worker._paper_positions_active()
                )
                open_one(worker)
                self.assertEqual(
                    bool(worker._owned_open_positions()), worker._paper_positions_active()
                )

    def test_a_class_that_overrides_one_hook_must_override_the_other(self):
        """Reflective guard for the NEXT worker family, not today's three.

        A new worker that keeps positions outside `self.pos` must override
        `_paper_positions_active` (or shutdown misses its exposure) and can
        silently forget the reporting hook -- which is exactly the bug this
        change exists to fix. Fail the build instead of shipping the blind spot.
        """
        offenders = []
        for name, obj in vars(master_file).items():
            if not isinstance(obj, type):
                continue
            if not issubclass(obj, master_file.BasePaperStrategyWorker):
                continue
            if "_paper_positions_active" in vars(obj) and "_owned_open_positions" not in vars(obj):
                offenders.append(name)
        self.assertEqual(
            offenders,
            [],
            "these workers override _paper_positions_active without "
            "_owned_open_positions, so their exposure is invisible to the "
            f"marks file and the dashboard: {offenders}",
        )

    def test_enumeration_never_raises_on_a_broken_worker(self):
        """Reporting must degrade, not interrupt the supervision loop."""
        broken = MagicMock()
        broken.strategy_name = "Broken"
        broken._owned_open_positions.side_effect = RuntimeError("boom")
        self.assertEqual(master_file._worker_owned_positions(broken), ())
        # A stand-in with no hook at all is equally harmless.
        self.assertEqual(master_file._worker_owned_positions(object()), ())


class TestPositionUnrealizedPnl(unittest.TestCase):
    """Mark-to-market for reporting: the right sign, or an honest None.

    The arithmetic this replaced assumed every leg was BOUGHT, so a CPR-AI
    position that SOLD premium had its persisted `unrealized_pnl` written with
    the wrong sign.
    """

    def _bought(self):
        return master_file.PaperPosition(
            active=True, quantity=75, entry_trade_price=100.0, option_opening_side="BUY"
        )

    def _sold(self):
        return master_file.PaperPosition(
            active=True, quantity=75, entry_trade_price=100.0, option_opening_side="SELL"
        )

    def test_a_bought_leg_gains_when_the_mark_rises(self):
        self.assertAlmostEqual(
            master_file._position_unrealized_pnl(self._bought(), {"option": 110.0}), 750.0
        )

    def test_a_sold_leg_loses_when_the_mark_rises(self):
        """The regression that motivated this helper."""
        self.assertAlmostEqual(
            master_file._position_unrealized_pnl(self._sold(), {"option": 110.0}), -750.0
        )

    def test_a_hedged_pair_uses_each_legs_own_quantity(self):
        position = master_file.HedgedPaperPosition(
            active=True,
            main_side="SELL",
            main_entry_price=120.0,
            main_quantity=150,
            hedge_side="BUY",
            hedge_entry_price=8.0,
            hedge_quantity=75,
        )
        # SELL 150 @120 -> 110 = +1500 ; BUY 75 @8 -> 7 = -75
        self.assertAlmostEqual(
            master_file._position_unrealized_pnl(position, {"main": 110.0, "hedge": 7.0}),
            1425.0,
        )

    def test_a_missing_mark_is_a_dash_not_a_zero(self):
        self.assertIsNone(master_file._position_unrealized_pnl(self._bought(), {}))
        # Half a hedged pair is a wrong answer, not a partial one: the unpriced
        # leg is exactly the one that offsets the other.
        position = master_file.HedgedPaperPosition(active=True)
        self.assertIsNone(master_file._position_unrealized_pnl(position, {"main": 110.0}))

    def test_indeterminate_live_exposure_has_no_honest_mark(self):
        position = self._bought()
        position.live_leg = SimpleNamespace(exposure_indeterminate=True)
        self.assertIsNone(master_file._position_unrealized_pnl(position, {"option": 110.0}))

    def test_an_unknown_position_shape_is_never_guessed(self):
        self.assertIsNone(
            master_file._position_unrealized_pnl(SimpleNamespace(), {"option": 110.0})
        )


class TestOwnedPositionsReachTheSnapshot(unittest.TestCase):
    """The hook is only useful if it survives all the way to the marks file."""

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.worker = master_file.Delta20HedgedSpreadWorker(
            store=self.store, stop_event=threading.Event(), broker=MagicMock()
        )

    def _side(self, main_id, hedge_id):
        return master_file.HedgedPaperPosition(
            active=True,
            direction="CE",
            main_symbol="NIFTY-23000-CE",
            main_side="SELL",
            main_security_id=main_id,
            main_exchange_segment="NSE_FNO",
            main_quantity=75,
            main_entry_price=120.0,
            hedge_symbol="NIFTY-23200-CE",
            hedge_side="BUY",
            hedge_security_id=hedge_id,
            hedge_exchange_segment="NSE_FNO",
            hedge_quantity=75,
            hedge_entry_price=8.0,
        )

    def test_both_delta20_spreads_appear_with_their_slot_labels(self):
        self.worker.ce_pos = self._side(1001, 2002)
        self.worker.pe_pos = self._side(3003, 4004)
        self.store.update_ltp_map(
            {
                ("NSE_FNO", 1001): 110.0,
                ("NSE_FNO", 2002): 7.0,
                ("NSE_FNO", 3003): 110.0,
                ("NSE_FNO", 4004): 7.0,
            }
        )

        snapshot = master_file._worker_session_state_snapshot(self.worker)

        owned = snapshot["owned_positions"]
        self.assertEqual([record["position_slot"] for record in owned], ["ce_pos", "pe_pos"])
        # SELL 75 @120 -> 110 = +750 ; BUY 75 @8 -> 7 = -75
        self.assertAlmostEqual(owned[0]["unrealized_pnl"], 675.0, places=2)
        self.assertEqual(owned[0]["leg_marks"], {"main": 110.0, "hedge": 7.0})
        # This worker never uses `self.pos`, so the resume-facing key stays out.
        self.assertNotIn("open_position", snapshot)

    def test_a_flat_worker_writes_no_owned_positions_key(self):
        snapshot = master_file._worker_session_state_snapshot(self.worker)
        self.assertNotIn("owned_positions", snapshot)

    def test_the_single_leg_family_reports_pos_under_both_keys(self):
        """`open_position` keeps its resume contract; `owned_positions` is the
        complete book, so the single-leg family appears in both."""
        worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=threading.Event(), broker=MagicMock()
        )
        worker.strategy_name = "Renko"
        worker.pos = master_file.PaperPosition(
            active=True,
            direction="BULLISH",
            symbol="NIFTY-24550-CE",
            quantity=75,
            entry_trade_price=112.35,
            option_security_id=43210,
            option_exchange_segment="NSE_FNO",
            option_lot_size=75,
        )
        self.store.update_ltp_map({("NSE_FNO", 43210): 98.1})

        snapshot = master_file._worker_session_state_snapshot(worker)

        self.assertAlmostEqual(snapshot["open_position"]["unrealized_pnl"], -1068.75, places=2)
        self.assertEqual([r["position_slot"] for r in snapshot["owned_positions"]], ["pos"])
        self.assertAlmostEqual(
            snapshot["owned_positions"][0]["unrealized_pnl"], -1068.75, places=2
        )

    def test_marks_are_still_read_from_the_cache_only(self):
        """This runs on the supervisor thread; a broker call would stall it."""
        self.worker.ce_pos = self._side(1001, 2002)
        master_file._worker_session_state_snapshot(self.worker)
        self.worker.broker.fetch_ltp_map.assert_not_called()


class TestPaperPositionEntryTimestamp(unittest.TestCase):
    """Entry time is reporting data, so it is recorded but never validated."""

    @staticmethod
    def _resumable_record():
        return {
            "direction": "LONG",
            "symbol": "NIFTY-24550-CE",
            "quantity": 75,
            "entry_trade_price": 112.35,
            "entry_underlying": 24561.2,
            "stop_underlying": 24510.0,
            "target_underlying": 24640.0,
            "option_security_id": 43210,
            "option_exchange_segment": "NSE_FNO",
            "option_right": "CE",
            "option_strike": 24550.0,
            "option_expiry": "2026-08-11",
            "option_lot_size": 75,
            "option_opening_side": "BUY",
        }

    def test_a_fresh_position_defaults_to_no_entry_time(self):
        self.assertIsNone(master_file.PaperPosition().entry_timestamp)

    def test_a_resumed_record_without_the_field_still_resumes(self):
        """Records written before this field existed must not be rejected."""
        record = self._resumable_record()
        record.pop("entry_timestamp", None)
        position = master_file._paper_position_from_record(record)
        self.assertTrue(position.active)
        self.assertIsNone(position.entry_timestamp)

    def test_a_resumed_record_carries_its_entry_time_back(self):
        record = dict(self._resumable_record(), entry_timestamp="2026-09-10T10:17:45")
        position = master_file._paper_position_from_record(record)
        self.assertEqual(position.entry_timestamp, datetime(2026, 9, 10, 10, 17, 45))

    def test_an_unreadable_entry_time_never_blocks_a_resume(self):
        record = dict(self._resumable_record(), entry_timestamp="not a timestamp")
        position = master_file._paper_position_from_record(record)
        self.assertTrue(position.active)
        self.assertIsNone(position.entry_timestamp)

    def test_the_parser_normalises_away_a_timezone(self):
        """Every other timestamp the runner stamps is naive local."""
        parsed = master_file._parse_naive_timestamp("2026-09-10T10:17:45+05:30")
        self.assertIsNone(parsed.tzinfo)
        self.assertEqual(parsed, datetime(2026, 9, 10, 10, 17, 45))
        self.assertIsNone(master_file._parse_naive_timestamp(None))
        self.assertIsNone(master_file._parse_naive_timestamp("  "))


class TestDashboardCollector(unittest.TestCase):
    """The runner half of the read-only monitoring dashboard.

    The pure shaping is covered in Tests/Dependencies/test_dashboard_snapshot.py
    and the transport in test_dashboard_server.py. What matters here is the
    part that reaches into live runner state: that it reads the right things,
    and -- far more important -- that it never reaches anything that could
    move a trading decision.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=threading.Event(), broker=self.broker
        )
        self.worker.strategy_name = "Renko"
        self.cache = master_file._DashboardChartCache(max_bars=375)

        # The document takes one cache PER INSTRUMENT. These suites are
        # about the collector rather than the second index, so they carry
        # the primary alone -- which is also the shipped default.
        self.caches = {master_file.PRIMARY_INSTRUMENT: self.cache}

    def _open_position(self, **overrides):
        defaults = {
            "active": True,
            "direction": "BULLISH",
            "symbol": "NIFTY-24550-CE",
            "quantity": 75,
            "entry_trade_price": 112.35,
            "entry_timestamp": datetime(2026, 9, 10, 10, 17, 45),
            "entry_price_quality": "LTP",
            "option_security_id": 43210,
            "option_exchange_segment": "NSE_FNO",
            "option_right": "CE",
            "option_strike": 24550.0,
            "option_lot_size": 75,
        }
        defaults.update(overrides)
        return master_file.PaperPosition(**defaults)

    def _frame(self, rows=5):
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-09-10 09:15", periods=rows, freq="1min"),
                "open": [100.0 + i for i in range(rows)],
                "high": [101.0 + i for i in range(rows)],
                "low": [99.0 + i for i in range(rows)],
                "close": [100.5 + i for i in range(rows)],
            }
        )

    # -- THE safety test -------------------------------------------------
    def test_building_a_document_never_reaches_the_broker_or_a_mutating_gate(self):
        """The single most important assertion about this whole feature.

        `market_data_health.snapshot()` MUTATES the healthy-streak and
        unhealthy-since fields that drive the 30-second liquidation clock, so
        a monitor polling it once a second could pull a real risk decision
        earlier. `_get_open_position_pnl` and friends fall back to
        `broker.fetch_ltp_map` on a cold cache. `SessionStateStore.snapshot()`
        serializes the whole document under the lock trading threads take on
        the exit path.
        """
        self.worker.pos = self._open_position()
        self.store.update("1", self._frame())
        health = MagicMock()
        self.store.market_data_health = health
        session_state = MagicMock()
        self.worker.session_state = session_state
        sink = master_file.DashboardEventSink(maxlen=10)

        master_file._dashboard_document([self.worker], self.store, sink, self.caches)

        health.snapshot.assert_not_called()
        self.broker.fetch_ltp_map.assert_not_called()
        session_state.snapshot.assert_not_called()

    # -- position rendering ----------------------------------------------
    def test_an_open_position_renders_with_its_mark_and_signed_pnl(self):
        self.worker.pos = self._open_position()
        self.store.update_ltp_map({("NSE_FNO", 43210): 98.1})
        sink = master_file.DashboardEventSink(maxlen=10)

        document = master_file._dashboard_document(
            [self.worker], self.store, sink, self.caches
        )

        position = document["open_positions"][0]
        self.assertEqual(position["strategy"], "Renko")
        self.assertEqual(position["slot"], "pos")
        self.assertEqual(position["entry_time"], "10:17:45")
        self.assertAlmostEqual(position["unrealized_pnl"], -1068.75, places=2)
        leg = position["legs"][0]
        self.assertEqual(leg["symbol"], "NIFTY-24550-CE")
        self.assertEqual(leg["ltp"], 98.1)

    def test_a_position_with_no_cached_mark_shows_no_pnl_rather_than_zero(self):
        self.worker.pos = self._open_position()
        sink = master_file.DashboardEventSink(maxlen=10)

        document = master_file._dashboard_document(
            [self.worker], self.store, sink, self.caches
        )

        position = document["open_positions"][0]
        self.assertIsNone(position["legs"][0]["ltp"])
        self.assertIsNone(position["unrealized_pnl"])
        # And that unknown must propagate, not be silently treated as zero.
        self.assertIsNone(document["strategies"][0]["open"])
        self.assertIsNone(document["strategies"][0]["total"])

    def test_the_entry_time_comes_from_the_event_stream_when_the_position_lacks_one(self):
        """A position resumed or opened before the field existed still has an
        entry time in the published ENTRY event."""
        self.worker.pos = self._open_position(entry_timestamp=None)
        sink = master_file.DashboardEventSink(maxlen=10)
        sink.record(
            {
                "action": "ENTRY", "strategy": "Renko", "ts": "2026-09-10 09:31:02",
                "direction": "BULLISH", "quantity": 75,
                "legs": [{"symbol": "NIFTY-24550-CE", "side": "BUY", "entry_price": 112.35}],
            }
        )

        document = master_file._dashboard_document(
            [self.worker], self.store, sink, self.caches
        )
        self.assertEqual(document["open_positions"][0]["entry_time"], "09:31:02")

    def test_an_unconfirmed_exit_is_flagged_as_still_open(self):
        self.worker.pos = self._open_position()
        sink = master_file.DashboardEventSink(maxlen=10)
        legs = [{"symbol": "NIFTY-24550-CE", "side": "BUY", "entry_price": 112.35}]
        sink.record({"action": "ENTRY", "strategy": "Renko", "ts": "2026-09-10 09:31:02",
                     "direction": "BULLISH", "legs": legs})
        sink.record({"action": "EXIT_FAILED", "strategy": "Renko", "ts": "2026-09-10 10:00:00",
                     "direction": "BULLISH", "legs": legs})

        document = master_file._dashboard_document(
            [self.worker], self.store, sink, self.caches
        )
        self.assertIn("EXIT FAILED - STILL OPEN", document["open_positions"][0]["flags"])

    def test_a_position_the_collector_cannot_render_does_not_hide_the_others(self):
        exploding = MagicMock()
        exploding.strategy_name = "Broken"
        exploding.realized_pnl = 5.0
        exploding.completed_trades = 1
        exploding.live_trading = False
        exploding._owned_open_positions.return_value = (("pos", object()),)
        exploding.session_execution_mode.return_value = "PAPER"
        self.worker.pos = self._open_position()

        with patch.object(master_file, "_dashboard_position_view",
                          side_effect=RuntimeError("boom")):
            document = master_file._dashboard_document(
                [exploding, self.worker], self.store, None, self.caches
            )

        self.assertEqual(
            [row["strategy"] for row in document["strategies"]], ["Broken", "Renko"]
        )
        self.assertTrue(all(row["snapshot_valid"] is False for row in document["strategies"]))

    # -- chart -----------------------------------------------------------
    def test_the_chart_reports_no_data_before_the_first_candle(self):
        payload = master_file._dashboard_chart_payload(self.store, self.cache)
        self.assertEqual(payload["state"], "NO_DATA")
        self.assertIsNone(payload["last_bar"])

    def test_an_unchanged_snapshot_is_never_copied_again(self):
        """`store.get()` copies ~2,200 rows; the once-a-second "anything new?"
        question must not pay that price."""
        self.store.update("1", self._frame())
        first = master_file._dashboard_chart_payload(self.store, self.cache)

        with patch.object(self.store, "get", side_effect=AssertionError("copied!")) as gets:
            second = master_file._dashboard_chart_payload(self.store, self.cache)
            gets.assert_not_called()

        self.assertEqual(first["series_version"], second["series_version"])
        self.assertEqual(second["bars"], 5)

    def test_a_new_minute_bumps_the_series_version(self):
        self.store.update("1", self._frame(rows=5))
        first = master_file._dashboard_chart_payload(self.store, self.cache)
        self.store.update("1", self._frame(rows=6))
        second = master_file._dashboard_chart_payload(self.store, self.cache)
        self.assertEqual(second["series_version"], first["series_version"] + 1)
        self.assertEqual(
            master_file._dashboard_chart_series(self.cache)["series_version"],
            second["series_version"],
        )

    def test_candles_carry_the_exchange_wall_clock(self):
        """lightweight-charts renders every timestamp as UTC and has no
        timezone setting, so IST wall-clock minutes are labelled UTC. Getting
        this wrong draws the session starting at 03:45."""
        self.store.update("1", self._frame(rows=1))
        master_file._dashboard_chart_payload(self.store, self.cache)
        bar = master_file._dashboard_chart_series(self.cache)["timeframes"]["1"]["bars"][0]
        self.assertEqual(
            datetime.fromtimestamp(bar["time"], UTC).strftime("%H:%M"), "09:15"
        )

    # -- feed ------------------------------------------------------------
    def test_the_feed_view_reports_the_spot_and_the_newest_bar(self):
        self.store.update_ltp_map({("IDX_I", 13): 24561.2})
        self.store.update("1", self._frame())
        feed = master_file._dashboard_feed_view(self.store)
        self.assertEqual(feed["spot"], 24561.2)
        self.assertEqual(feed["newest_bar"], "09:19")
        self.assertIsNotNone(feed["fetch_age_seconds"])

    def test_the_feed_view_is_honest_before_any_data_arrives(self):
        feed = master_file._dashboard_feed_view(self.store)
        self.assertIsNone(feed["spot"])
        self.assertIsNone(feed["newest_bar"])

    # -- store peek ------------------------------------------------------
    def test_peeking_at_snapshot_metadata_does_not_copy_the_frame(self):
        self.store.update("1", self._frame())
        signature, source_candle_ts, fetched_at = self.store.peek_snapshot_meta("1")
        self.assertEqual(signature, self.store.get("1").candle_signature)
        self.assertIsNotNone(source_candle_ts)
        self.assertIsNotNone(fetched_at)
        self.assertIsNone(self.store.peek_snapshot_meta("5"))


class TestDashboardEventSinkWiring(unittest.TestCase):
    """The three lines this feature adds to a live-money choke point."""

    def setUp(self):
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(),
            broker=MagicMock(),
        )
        self.worker.strategy_name = "Renko"

    def test_no_sink_is_the_default_and_costs_one_attribute_read(self):
        self.assertIsNone(self.worker.dashboard_event_sink)
        self.worker.trade_event_queue = master_file.queue.Queue(maxsize=10)
        self.worker.publish_trade_event({"action": "EXIT", "pnl": 1.0})
        self.assertEqual(self.worker.trade_event_queue.qsize(), 1)

    def test_a_sink_receives_every_event_the_state_store_does(self):
        sink = master_file.DashboardEventSink(maxlen=10)
        self.worker.dashboard_event_sink = sink
        self.worker.publish_trade_event({"action": "EXIT", "pnl": -929.5})

        recorded = sink.events()
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0]["pnl"], -929.5)
        self.assertEqual(recorded[0]["strategy"], "Renko")
        self.assertEqual(recorded[0]["mode"], "PAPER")

    def test_an_exploding_sink_breaks_neither_persistence_nor_telegram(self):
        """A monitor must never disturb trading, and must never displace the
        two hand-offs it sits between."""
        state = MagicMock()
        sink = MagicMock()
        sink.record.side_effect = RuntimeError("monitor is broken")
        self.worker.session_state = state
        self.worker.dashboard_event_sink = sink
        self.worker.trade_event_queue = master_file.queue.Queue(maxsize=10)

        self.worker.publish_trade_event({"action": "EXIT", "pnl": 1.0})  # must not raise

        state.record_trade_event.assert_called_once()
        self.assertEqual(self.worker.trade_event_queue.qsize(), 1)

    def test_a_sink_still_records_when_telegram_is_switched_off(self):
        """The `event_queue is None` early return must not skip the sink."""
        sink = master_file.DashboardEventSink(maxlen=10)
        self.worker.dashboard_event_sink = sink
        self.worker.trade_event_queue = None
        self.worker.publish_trade_event({"action": "ENTRY"})
        self.assertEqual(len(sink.events()), 1)


class TestDashboardConfiguration(unittest.TestCase):
    """Config lives in the master, and every knob is clamped rather than trusted."""

    def test_the_dashboard_is_off_by_default(self):
        """The DEFAULT must be asserted with the env var UNSET.

        The earlier version read `master_file.DASHBOARD_ENABLED`, which is
        resolved from the environment at import time. That made it pass in CI
        and in a fresh worktree, where `Dependencies/.env` is absent, and FAIL
        on the operator's own box the moment the dashboard was switched on --
        green everywhere except the machine that actually runs it. Identical
        failure mode to
        `test_no_new_entry_cutoff_fallback_is_not_masked_by_local_env`.

        Two halves, because either alone is insufficient: the helper must fall
        back to OFF with the knob unset, AND the master must be the thing
        passing that default -- otherwise flipping the source to `True` would
        still leave this test green.
        """
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DASHBOARD_ENABLED", None)
            self.assertFalse(master_file._env_bool("DASHBOARD_ENABLED", False))

            # ...and a set value must still win, so the knob is not inert.
            os.environ["DASHBOARD_ENABLED"] = "true"
            self.assertTrue(master_file._env_bool("DASHBOARD_ENABLED", False))

        # Read as source for the same reason as the shutdown-order test below:
        # this machine's .env has already bound the module constant, so the
        # call site is the only place the code's OWN default can be pinned.
        # Whitespace is stripped so reformatting cannot silently void it.
        source = (RUNTIME_DIR / "config.py").read_text(encoding="utf-8")
        self.assertIn(
            'DASHBOARD_ENABLED=_env_bool("DASHBOARD_ENABLED",False)',
            "".join(source.split()),
        )

    def test_the_clamped_knobs_stay_inside_their_documented_ranges(self):
        self.assertGreaterEqual(master_file.DASHBOARD_REFRESH_SECONDS, 0.25)
        self.assertLessEqual(master_file.DASHBOARD_REFRESH_SECONDS, 30.0)
        self.assertGreaterEqual(master_file.DASHBOARD_CHART_BARS, 60)
        self.assertLessEqual(master_file.DASHBOARD_CHART_BARS, 2200)
        self.assertGreaterEqual(master_file.DASHBOARD_MAX_TRADE_EVENTS, 100)
        self.assertLessEqual(master_file.DASHBOARD_MAX_TRADE_EVENTS, 20000)
        self.assertGreaterEqual(master_file.DASHBOARD_STALE_MARK_SECONDS, 1.0)
        self.assertLessEqual(master_file.DASHBOARD_STALE_MARK_SECONDS, 300.0)

    def test_there_is_no_bind_host_setting_anywhere(self):
        """Making the dashboard reachable off-box must stay a reviewed code
        change plus a token, not a line in `.env`."""
        template = (REPO_ROOT / "Dependencies" / "env.example").read_text(encoding="utf-8")
        for forbidden in ("DASHBOARD_HOST", "DASHBOARD_BIND", "DASHBOARD_PUBLIC"):
            self.assertNotIn(forbidden, template)

    def test_main_stops_the_dashboard_only_after_the_session_is_finalized(self):
        """Read as source, because reaching this line in a test would mean
        running a whole session. The ORDER is the safety property: flatten,
        confirm flat, finalize, publish results, mark clean -- and only then
        stop the monitor, so it can never delay any of them."""
        source = (RUNTIME_DIR / "runner" / "main.py").read_text(encoding="utf-8")
        stop_at = source.index("dashboard.stop(timeout=DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS)")
        self.assertLess(source.index("mark_clean_shutdown("), stop_at)
        self.assertLess(stop_at, source.index("# Only a fully finalized flat session"))


class TestDashboardChartIndicators(unittest.TestCase):
    """CPR, VWAP, stochastic and the 5-minute view, wired into the collector.

    The pure maths is covered in Tests/Dependencies/test_dashboard_indicators.py.
    What matters here is the wiring: that the chart reuses the STRATEGIES' own
    helpers rather than a copy, that the expensive work happens once a minute
    rather than once a poll, and that a broken indicator costs its own line and
    nothing else.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.cache = master_file._DashboardChartCache(max_bars=120)

        # The document takes one cache PER INSTRUMENT. These suites are
        # about the collector rather than the second index, so they carry
        # the primary alone -- which is also the shipped default.
        self.caches = {master_file.PRIMARY_INSTRUMENT: self.cache}

    def _frame(self, rows=400, session="2026-09-11", start="09:15"):
        """A single session of 1-minute bars with a non-degenerate shape."""
        opening = pd.Timestamp(f"{session} {start}")
        closes = [
            24500.0 + 40.0 * math.sin(index / 17.0) + 12.0 * math.sin(index / 3.0)
            for index in range(rows)
        ]
        return pd.DataFrame(
            {
                "timestamp": [opening + pd.Timedelta(minutes=i) for i in range(rows)],
                "open": [round(c - 1.5, 2) for c in closes],
                "high": [round(c + 3.0, 2) for c in closes],
                "low": [round(c - 3.0, 2) for c in closes],
                "close": [round(c, 2) for c in closes],
            }
        )

    def _two_sessions(self, prior_rows=375, today_rows=40):
        return pd.concat(
            [self._frame(prior_rows, "2026-09-10"), self._frame(today_rows, "2026-09-11")],
            ignore_index=True,
        )

    # -- the chart uses the strategies' own maths ------------------------
    def test_the_indicator_helpers_are_the_strategies_own_objects(self):
        """Not a second copy: `load_module` returns the instance already loaded.

        A parallel copy would type-check, run, and silently diverge the moment
        anyone retuned a strategy helper.
        """
        deps = master_file._DASHBOARD_CHART_DEPS
        self.assertIs(deps.stochastic_fn, sys.modules["misc_strategy_common"].stochastic)
        self.assertIs(
            deps.attach_session_vwap, sys.modules["regime_common"].attach_session_vwap
        )
        self.assertIs(deps.width_classifier, master_file.CPR_LOGIC.classify_daily_cpr_width)

    def test_the_stochastic_tracks_the_strategys_configured_periods(self):
        deps = master_file._DASHBOARD_CHART_DEPS
        self.assertEqual(deps.k_period, master_file.STOCHASTIC_CONFIG.k_period)
        self.assertEqual(deps.d_period, master_file.STOCHASTIC_CONFIG.d_period)
        self.assertEqual(deps.smooth_k, master_file.STOCHASTIC_CONFIG.smooth_k)

    # -- the payload -----------------------------------------------------
    def test_both_timeframes_arrive_in_one_payload(self):
        """One payload is what makes the toggle instant and unable to fail."""
        self.store.update("1", self._two_sessions())
        master_file._dashboard_chart_payload(self.store, self.cache)
        payload = master_file._dashboard_chart_series(self.cache)

        self.assertEqual(set(payload["timeframes"]), {"1", "5"})
        one, five = payload["timeframes"]["1"], payload["timeframes"]["5"]
        self.assertEqual(one["minutes"], 1)
        self.assertEqual(five["minutes"], 5)
        self.assertTrue(one["bars"] and five["bars"])
        # Indicator columns are right-aligned to their bars.
        for block in (one, five):
            for column in ("vwap", "stoch_k", "stoch_d"):
                self.assertEqual(len(block[column]), len(block["bars"]), column)

    def test_the_leftmost_visible_bar_is_already_warm(self):
        """Indicators run over more history than is shown, so the chart does
        not open with a run of nulls."""
        self.store.update("1", self._two_sessions(375, 300))
        master_file._dashboard_chart_payload(self.store, self.cache)
        one = master_file._dashboard_chart_series(self.cache)["timeframes"]["1"]
        self.assertIsNotNone(one["stoch_k"][0])
        self.assertIsNotNone(one["vwap"][0])

    def test_cpr_is_identical_in_both_timeframes(self):
        """A daily level is horizontal: it cannot depend on the bar size."""
        self.store.update("1", self._two_sessions())
        master_file._dashboard_chart_payload(self.store, self.cache)
        payload = master_file._dashboard_chart_series(self.cache)
        self.assertTrue(payload["cpr"]["available"])
        self.assertTrue(payload["cpr"]["chart_only"])
        self.assertEqual(payload["cpr"]["window"], "09:15-15:15")

    def test_the_payload_survives_the_json_renderer(self):
        """`allow_nan=False`: one NaN freezes the dashboard for the session."""
        for rows in (1, 5, 30, 400):
            with self.subTest(rows=rows):
                cache = master_file._DashboardChartCache(max_bars=120)
                store = master_file.SharedMarketDataStore()
                store.update("1", self._frame(rows))
                store.get = store.get  # explicit: the real store, no mocks
                master_file._dashboard_chart_payload(store, cache)
                payload = master_file._dashboard_chart_series(cache)
                self.assertTrue(master_file.dashboard_snapshot.render_document_bytes(payload))

    def test_the_forming_five_minute_bar_is_named_not_hidden(self):
        """It is not what the 5-minute strategies act on, so the page says so."""
        self.store.update("1", self._frame(rows=17))  # 09:15..09:31 -> 09:30 forming
        state = master_file._dashboard_chart_payload(self.store, self.cache)
        self.assertIsNotNone(state["last_bar_5m"])
        payload = master_file._dashboard_chart_series(self.cache)
        self.assertIn("forming_from", payload["timeframes"]["5"])

    # -- cadence: what stops the cheap path rotting ----------------------
    def test_the_expensive_work_happens_once_a_minute_not_once_a_poll(self):
        """The whole performance argument, pinned.

        A future edit that moves indicator work onto the per-poll path turns a
        ~90 ms build into a ~400 ms one and takes the store lock every second.
        """
        frame = self._two_sessions(375, 60)
        self.store.update("1", frame)
        deps = master_file._DASHBOARD_CHART_DEPS
        spy = SimpleNamespace(resample=0, vwap=0, stoch=0)

        def counted(name, real):
            def wrapper(*args, **kwargs):
                setattr(spy, name, getattr(spy, name) + 1)
                return real(*args, **kwargs)
            return wrapper

        traced = master_file._DashboardChartDeps(
            stochastic_fn=counted("stoch", deps.stochastic_fn),
            attach_session_date=deps.attach_session_date,
            attach_session_vwap=counted("vwap", deps.attach_session_vwap),
            width_classifier=deps.width_classifier,
            resample=counted("resample", deps.resample),
            k_period=deps.k_period, d_period=deps.d_period, smooth_k=deps.smooth_k,
        )

        master_file._dashboard_chart_payload(self.store, self.cache, traced)
        after_first = (spy.resample, spy.vwap, spy.stoch)

        # Twenty polls with NOTHING new: the store must not even be read.
        with patch.object(self.store, "get", side_effect=AssertionError("copied!")):
            for _ in range(20):
                master_file._dashboard_chart_payload(self.store, self.cache, traced)
        self.assertEqual((spy.resample, spy.vwap, spy.stoch), after_first)

        # Twenty NEW MINUTES: the 5-minute resample runs at most once per
        # bucket, not once per minute.
        for extra in range(1, 21):
            self.store.update("1", frame.iloc[: len(frame) + 0].pipe(
                lambda f, n=extra: pd.concat([f, self._frame(n, "2026-09-11", "15:16")],
                                             ignore_index=True)
            ))
            master_file._dashboard_chart_payload(self.store, self.cache, traced)
        self.assertLessEqual(spy.resample - after_first[0], 6, "resample ran too often")
        self.assertLessEqual(spy.vwap - after_first[1], 42)

    def test_cpr_is_computed_once_per_session_not_once_per_minute(self):
        frame = self._two_sessions(375, 30)
        self.store.update("1", frame)
        calls = {"n": 0}
        deps = master_file._DASHBOARD_CHART_DEPS

        def counting(*args):
            calls["n"] += 1
            return deps.width_classifier(*args)

        traced = master_file._DashboardChartDeps(
            stochastic_fn=deps.stochastic_fn,
            attach_session_date=deps.attach_session_date,
            attach_session_vwap=deps.attach_session_vwap,
            width_classifier=counting, resample=deps.resample,
            k_period=deps.k_period, d_period=deps.d_period, smooth_k=deps.smooth_k,
        )
        for extra in range(1, 11):
            self.store.update("1", pd.concat(
                [frame, self._frame(extra, "2026-09-11", "09:46")], ignore_index=True))
            master_file._dashboard_chart_payload(self.store, self.cache, traced)
        self.assertEqual(calls["n"], 1, "CPR recomputed more than once in a session")

    # -- the back days the history CSV has not caught up with ------------
    def _three_sessions(self):
        """09-09, 09-10 and 09-11: two completed sessions and today."""
        return pd.concat(
            [
                self._frame(375, "2026-09-09"),
                self._frame(375, "2026-09-10"),
                self._frame(40, "2026-09-11"),
            ],
            ignore_index=True,
        )

    def test_the_store_supplies_bands_for_the_days_the_csv_has_not_got(self):
        """The chart draws days the stored ladder has never heard of.

        That ladder is built once from the history CSV, which is only as fresh
        as the last `fetch-data`, while the candles beside it come from a store
        seeded with `INTRADAY_LOOKBACK_DAYS` of REST history. Those days used
        to carry the previous band's levels, stretched across them.
        """
        ladder = master_file._live_day_ladder(self._three_sessions())

        # 09-09 opens the frame, so it has no predecessor to take levels from;
        # 09-11 is today and the page draws it from the live `cpr` block.
        self.assertEqual([band["date"] for band in ladder], ["2026-09-10"])
        self.assertIn("pivot", ladder[0]["levels"])

    def test_those_bands_are_the_history_modules_own_algebra(self):
        """One CPR implementation, called twice -- not two that agree today."""
        frame = self._three_sessions()
        clipped = master_file.dashboard_history.clip_to_session(frame)
        expected = [
            band
            for band in master_file.dashboard_history.day_segments(clipped)
            if band["date"] != "2026-09-11"
        ]
        self.assertEqual(master_file._live_day_ladder(frame), expected)

    def test_a_partial_leading_session_is_dropped_rather_than_believed(self):
        """Its high and low describe only the part of the day the store holds.

        Nothing marks a number as partial once it is a number, so the band
        taking its levels from that session would be quietly wrong -- worse
        than absent, on a chart an operator reads levels off.
        """
        partial = pd.concat(
            [
                self._frame(60, "2026-09-08", "13:00"),  # store starts mid-session
                self._frame(375, "2026-09-09"),
                self._frame(375, "2026-09-10"),
                self._frame(40, "2026-09-11"),
            ],
            ignore_index=True,
        )
        ladder = master_file._live_day_ladder(partial)

        # 09-10 still gets its band, from the COMPLETE 09-09. What must not
        # appear is 09-09's, which could only have come from the truncated day.
        self.assertEqual([band["date"] for band in ladder], ["2026-09-10"])

    def test_the_back_days_ride_in_the_chart_payload(self):
        self.store.update("1", self._three_sessions())
        master_file._dashboard_chart_payload(self.store, self.cache)
        document = master_file._dashboard_chart_series(self.cache)

        self.assertEqual([band["date"] for band in document["cpr_days"]], ["2026-09-10"])
        # `allow_nan=False`: one NaN freezes the dashboard for the session.
        json.loads(master_file.dashboard_snapshot.render_document_bytes(document))

    def test_the_back_days_are_rebuilt_once_a_session_not_once_a_minute(self):
        frame = self._three_sessions()
        self.store.update("1", frame)
        calls = {"n": 0}
        original = master_file._live_day_ladder

        def counting(inner):
            calls["n"] += 1
            return original(inner)

        with patch.object(master_file, "_live_day_ladder", counting):
            for extra in range(1, 11):
                self.store.update("1", pd.concat(
                    [frame, self._frame(extra, "2026-09-11", "09:56")], ignore_index=True))
                master_file._dashboard_chart_payload(self.store, self.cache)
        self.assertEqual(calls["n"], 1, "the back-day ladder was rebuilt mid-session")

    # -- fail-soft -------------------------------------------------------
    def test_a_broken_indicator_costs_its_own_line_and_nothing_else(self):
        """A chart with no stochastic still beats no chart at all."""
        self.store.update("1", self._two_sessions())
        deps = master_file._DASHBOARD_CHART_DEPS

        def explode(*_args, **_kwargs):
            raise RuntimeError("indicator is broken")

        broken = master_file._DashboardChartDeps(
            stochastic_fn=explode,
            attach_session_date=deps.attach_session_date,
            attach_session_vwap=explode,
            width_classifier=deps.width_classifier,
            resample=explode,
            k_period=deps.k_period, d_period=deps.d_period, smooth_k=deps.smooth_k,
        )
        state = master_file._dashboard_chart_payload(self.store, self.cache, broken)
        payload = master_file._dashboard_chart_series(self.cache, broken)

        self.assertEqual(state["state"], "OK")
        self.assertTrue(payload["timeframes"]["1"]["bars"], "candles must survive")
        self.assertTrue(all(v is None for v in payload["timeframes"]["1"]["stoch_k"]))
        self.assertTrue(master_file.dashboard_snapshot.render_document_bytes(payload))

    def test_a_gap_in_the_five_minute_buckets_rebuilds_rather_than_skips(self):
        """After a stall the incremental path would silently miss buckets."""
        self.store.update("1", self._frame(rows=60))
        master_file._dashboard_chart_payload(self.store, self.cache)
        first = len(self.cache.series_5m)

        # Jump forward an hour: far more than one bucket.
        self.store.update("1", self._frame(rows=120))
        master_file._dashboard_chart_payload(self.store, self.cache)
        self.assertGreater(len(self.cache.series_5m), first)
        bars = self.cache.series_5m
        gaps = {bars[i + 1]["time"] - bars[i]["time"] for i in range(len(bars) - 1)}
        self.assertEqual(gaps, {300}, "the 5-minute series must have no holes")

    def test_the_safety_contract_still_holds_with_indicators_on(self):
        """The assertion that matters most, re-run on a realistic frame."""
        self.store.update("1", self._two_sessions())
        health = MagicMock()
        self.store.market_data_health = health
        worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=threading.Event(), broker=MagicMock()
        )
        worker.strategy_name = "Renko"
        session_state = MagicMock()
        worker.session_state = session_state

        master_file._dashboard_document(
            [worker], self.store, master_file.DashboardEventSink(maxlen=10), self.caches
        )

        health.snapshot.assert_not_called()
        worker.broker.fetch_ltp_map.assert_not_called()
        session_state.snapshot.assert_not_called()

    def test_the_five_minute_view_survives_a_session_boundary(self):
        """Regression: a TIME-based lookback emptied this chart every morning.

        Anchored to "now minus 575 minutes", the window reaches back past
        midnight at 09:15 and so excludes the entire previous session -- while
        the 1-minute chart beside it still shows yesterday's close. Counting
        ROWS keeps both views over the same bars.
        """
        cache = master_file._DashboardChartCache(max_bars=375)
        yesterday = pd.concat(
            [self._frame(375, "2026-09-09"), self._frame(375, "2026-09-10")], ignore_index=True
        )
        self.store.update("1", yesterday)
        master_file._dashboard_chart_payload(self.store, cache)
        self.assertEqual(len(cache.series_5m), cache.max_bars_5m)

        # The first few minutes of a new session must not blank the pane.
        for minutes_in in (1, 3, 7, 20):
            with self.subTest(minutes_in=minutes_in):
                self.store.update(
                    "1",
                    pd.concat(
                        [yesterday, self._frame(minutes_in, "2026-09-11")], ignore_index=True
                    ),
                )
                master_file._dashboard_chart_payload(self.store, cache)
                self.assertEqual(len(cache.series_5m), cache.max_bars_5m)

    def test_the_five_minute_series_is_strictly_ascending(self):
        """lightweight-charts silently drops bars on a repeated timestamp.

        The bulk rebuild can already hold the bucket the incremental append
        re-derives, when the newest minute happened to complete it. The result
        was a chart that rendered with most of its candles missing and no
        console error to explain why.
        """
        cache = master_file._DashboardChartCache(max_bars=375)
        base = pd.concat(
            [self._frame(375, "2026-09-10"), self._frame(240, "2026-09-11")], ignore_index=True
        )
        # Walk a minute at a time across several bucket boundaries, which is
        # exactly the sequence that produced the duplicate.
        for extra in range(0, 24):
            self.store.update(
                "1",
                base if extra == 0
                else pd.concat(
                    [base, self._frame(extra, "2026-09-11", "13:15")], ignore_index=True
                ),
            )
            master_file._dashboard_chart_payload(self.store, cache)
            times = [bar["time"] for bar in cache.series_5m]
            with self.subTest(extra=extra):
                self.assertEqual(len(times), len(set(times)), "duplicate bar timestamp")
                self.assertEqual(times, sorted(times), "bars are out of order")


class TestSecondaryInstrumentFeed(unittest.TestCase):
    """BankNIFTY on the chart, and how thoroughly it is kept off the trading path.

    The store gained an instrument dimension for one reason: so the monitoring
    chart can show a second index. Nothing trades off that index, and the tests
    that matter most here are the ones proving it can do no harm -- above all
    that it cannot reach the feed-health gate driving the 30-second liquidation
    clock.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        # A mock rather than a real logger: the publisher only ever calls
        # .info/.warning on it, and this keeps the suite's output clean.
        self.log = MagicMock()

    def _frame(self, rows=20, session="2026-09-11", base=24500.0):
        opening = pd.Timestamp(f"{session} 09:15")
        closes = [base + index for index in range(rows)]
        return pd.DataFrame(
            {
                "timestamp": [opening + pd.Timedelta(minutes=i) for i in range(rows)],
                "open": [round(c - 1.5, 2) for c in closes],
                "high": [round(c + 3.0, 2) for c in closes],
                "low": [round(c - 3.0, 2) for c in closes],
                "close": [round(c, 2) for c in closes],
            }
        )

    def _publisher(self, **overrides):
        settings = {"enabled": True, "refresh_seconds": 60.0}
        settings.update(overrides)
        return master_file.SecondaryIndexPublisher(
            self.store, self.broker, self.log, **settings
        )

    # -- the dimension itself ------------------------------------------------
    def test_the_two_instruments_frames_do_not_overwrite_each_other(self):
        """The whole point of the key: one index's bars are not the other's.

        A shared keyspace would have the chart draw BankNIFTY prices under the
        NIFTY candles the strategies are reading -- and worse, could hand a
        worker a frame from the wrong index.
        """

        self.store.update("1", self._frame(base=24500.0))
        self.store.update(
            "1", self._frame(base=55000.0), instrument=master_file.SECONDARY_INSTRUMENT
        )

        primary = self.store.get("1")
        secondary = self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT)
        self.assertAlmostEqual(primary.frame["close"].iloc[0], 24500.0, places=2)
        self.assertAlmostEqual(secondary.frame["close"].iloc[0], 55000.0, places=2)

    def test_a_worker_reading_the_store_still_gets_nifty_without_asking(self):
        """~29 workers call `store.get("1")` and none of them was changed.

        The instrument is keyword-only with a default for exactly that reason,
        so this pins the default rather than the plumbing.
        """

        self.store.update("1", self._frame(base=24500.0))
        self.store.update(
            "1", self._frame(base=55000.0), instrument=master_file.SECONDARY_INSTRUMENT
        )

        self.assertAlmostEqual(
            self.store.get("1").frame["close"].iloc[0], 24500.0, places=2
        )
        signature, _ts, _at = self.store.peek_snapshot_meta("1")
        self.assertEqual(signature, self.store.get("1").candle_signature)

    def test_an_unpublished_instrument_reads_as_absent_not_as_empty(self):
        self.store.update("1", self._frame())

        self.assertIsNone(self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT))
        self.assertIsNone(
            self.store.peek_snapshot_meta(
                "1", instrument=master_file.SECONDARY_INSTRUMENT
            )
        )

    # -- the gate that must never move ---------------------------------------
    def test_the_health_gate_reads_the_primary_frame_alone(self):
        """THE load-bearing test of this whole change.

        `record_market_data_refresh` feeds the 30-second liquidation clock. If
        it could see the secondary instrument then a BankNIFTY frame that is
        stale -- which it routinely will be, on a cadence 30x slower than the
        NIFTY feed's -- could mark the feed unhealthy and pull a real
        auto-square-off forward. So the comparison is against a run where no
        secondary frame exists at all: the two results must be identical.
        """

        keys = {
            (
                master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                master_file.NIFTY_INDEX_SECURITY_ID,
            )
        }

        def refresh(with_secondary):
            """One store, one refresh, so the healthy streak is comparable.

            Two independent stores rather than two refreshes of one: the
            streak counts refreshes, so a second call on the same store
            would differ for a reason that has nothing to do with the
            secondary instrument and would mask the thing being measured.
            """

            store = master_file.SharedMarketDataStore()
            store.update("1", self._frame(session="2026-09-11"))
            if with_secondary:
                # A frame from two years ago, which fails every freshness
                # rule the gate has, published under its own key.
                store.update(
                    "1",
                    self._frame(session="2024-01-02", base=55000.0),
                    instrument=master_file.SECONDARY_INSTRUMENT,
                )
            store.begin_market_data_monitoring()
            return store.record_market_data_refresh(
                ohlc_ok=True, required_ltp_keys=keys
            )

        # Identical in FULL, not field by field: anything the secondary could
        # reach would show up here.
        self.assertEqual(refresh(False), refresh(True))

    # -- the publisher --------------------------------------------------------
    def test_it_publishes_banknifty_under_its_own_key(self):
        self.broker.fetch_index_1m_ohlc.return_value = self._frame(base=55000.0)

        self.assertTrue(self._publisher().publish_if_due())

        _args, kwargs = self.broker.fetch_index_1m_ohlc.call_args
        self.assertEqual(kwargs["security_id"], master_file.BANKNIFTY_INDEX_SECURITY_ID)
        self.assertIsNotNone(
            self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT)
        )
        self.assertIsNone(self.store.get("1"), "the primary key must stay untouched")

    def test_it_is_silent_and_makes_no_call_when_disabled(self):
        """The shipped default. Off, it costs one boolean read."""

        self.assertFalse(self._publisher(enabled=False).publish_if_due())
        self.broker.fetch_index_1m_ohlc.assert_not_called()

    def test_a_failing_fetch_is_swallowed_rather_than_raised_at_the_producer(self):
        """A cycle that cannot price BankNIFTY must still publish NIFTY.

        The call site sits in the producer's loop, so an exception escaping here
        would skip the rest of that cycle -- including, in the websocket
        producer, the subscription sync.
        """

        self.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("Dhan said no")

        self.assertFalse(self._publisher().publish_if_due())

    def test_a_frame_the_primary_feed_would_reject_is_rejected_here_too(self):
        """`validate_ohlc_frame` is not relaxed for a monitoring instrument."""

        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {"timestamp": [pd.Timestamp("2026-09-11 09:15")], "close": [55000.0]}
        )

        self.assertFalse(self._publisher().publish_if_due())
        self.assertIsNone(
            self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT)
        )

    def test_it_honours_its_own_cadence_rather_than_the_poll_interval(self):
        """FETCH_POLL_SECONDS is 2 and the chart draws one bar a minute.

        At the poll rate this would add roughly 1,800 broker calls a session for
        nothing, so the interval is the publisher's own.
        """

        self.broker.fetch_index_1m_ohlc.return_value = self._frame(base=55000.0)
        publisher = self._publisher(refresh_seconds=60.0)

        self.assertTrue(publisher.publish_if_due())
        for _ in range(30):
            self.assertFalse(publisher.publish_if_due())

        self.assertEqual(self.broker.fetch_index_1m_ohlc.call_count, 1)

    def test_a_failed_fetch_waits_for_the_next_interval_rather_than_retrying(self):
        """The deadline is re-armed BEFORE the call, deliberately.

        Re-arming afterwards would turn a broker that is refusing into a fetch
        on every single cycle -- the opposite of what the cadence is for, and at
        the worst possible moment.
        """

        self.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("Dhan said no")
        publisher = self._publisher(refresh_seconds=60.0)

        for _ in range(10):
            publisher.publish_if_due()

        self.assertEqual(self.broker.fetch_index_1m_ohlc.call_count, 1)

    def test_both_producers_own_one(self):
        """Both feed modes serve the chart, and neither grows a second copy.

        The websocket producer deliberately does NOT build BankNIFTY bars from
        ticks: it has one aggregator gated on the NIFTY security id, and a
        minute-latency REST bar is the right answer for an index nothing trades
        off.
        """

        for producer in (
            master_file.CentralMarketDataFetcher,
            master_file.WebSocketMarketDataFetcher,
        ):
            with self.subTest(producer=producer.__name__):
                fetcher = producer(
                    store=self.store, stop_event=threading.Event(), broker=self.broker
                )
                self.assertIsInstance(
                    fetcher.secondary_index, master_file.SecondaryIndexPublisher
                )

    # -- the chart payload ----------------------------------------------------
    def test_each_instrument_gets_its_own_chart_payload(self):
        self.store.update("1", self._frame(rows=60, base=24500.0))
        self.store.update(
            "1",
            self._frame(rows=60, base=55000.0),
            instrument=master_file.SECONDARY_INSTRUMENT,
        )
        names = (master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT)
        caches = {name: master_file._DashboardChartCache(max_bars=120) for name in names}

        for name, cache in caches.items():
            master_file._dashboard_chart_payload(self.store, cache, instrument=name)

        series = {
            name: master_file._dashboard_chart_series(caches[name], instrument=name)
            for name in names
        }

        for name in names:
            self.assertEqual(series[name]["instrument"], name)
        self.assertAlmostEqual(
            series[master_file.PRIMARY_INSTRUMENT]["timeframes"]["1"]["bars"][0]["close"],
            24500.0,
            places=2,
        )
        self.assertAlmostEqual(
            series[master_file.SECONDARY_INSTRUMENT]["timeframes"]["1"]["bars"][0]["close"],
            55000.0,
            places=2,
        )

    def test_an_instrument_with_no_frame_reports_no_data_rather_than_raising(self):
        """The default config publishes NIFTY alone, and the page must cope."""

        self.store.update("1", self._frame(rows=60))
        cache = master_file._DashboardChartCache(max_bars=120)

        block = master_file._dashboard_chart_payload(
            self.store, cache, instrument=master_file.SECONDARY_INSTRUMENT
        )

        self.assertEqual(block["state"], "NO_DATA")

    def test_the_document_carries_one_chart_block_per_offered_instrument(self):
        self.store.update("1", self._frame(rows=60))
        caches = {
            name: master_file._DashboardChartCache(max_bars=120)
            for name in (
                master_file.PRIMARY_INSTRUMENT,
                master_file.SECONDARY_INSTRUMENT,
            )
        }

        document = master_file._dashboard_document([], self.store, None, caches)

        self.assertEqual(
            set(document["chart"]),
            {master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT},
        )
        self.assertEqual(
            document["chart"][master_file.SECONDARY_INSTRUMENT]["state"], "NO_DATA"
        )

    def test_the_offered_set_is_just_the_primary_until_the_knob_is_on(self):
        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", False):
            self.assertEqual(
                master_file._dashboard_chart_instruments(),
                (master_file.PRIMARY_INSTRUMENT,),
            )
        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", True):
            self.assertEqual(
                master_file._dashboard_chart_instruments(),
                (master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT),
            )

    def test_history_is_loaded_for_the_secondary_only_when_it_is_offered(self):
        """The second CSV costs ~29 seconds and ~63 MB; it is not loaded unasked."""

        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", False):
            self.assertEqual(
                list(master_file._dashboard_history_instruments()),
                [master_file.PRIMARY_INSTRUMENT],
            )
        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", True):
            wanted = master_file._dashboard_history_instruments()

        self.assertEqual(
            list(wanted),
            [master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT],
            "the primary must load FIRST, so its scroll-back is ready as early as before",
        )
        self.assertIn("banknifty", str(wanted[master_file.SECONDARY_INSTRUMENT]).lower())


class TestPositionGroupMonitorWiring(unittest.TestCase):
    """The optional position-group monitor's touch points in the master.

    The monitor itself is tested in Tests/Dependencies/test_position_group_monitor.py;
    these cases pin how the master hosts it, above all that its watched legs can
    never reach the feed-health gate that drives the 30-second liquidation.
    """

    def _sub(self, security_id=49081, *, health=True):
        return master_file.OptionSubscription(
            security_id=security_id, exchange_segment="NSE_FNO", trading_symbol="OPT",
            right="CE", strike=24500.0, expiry=date.today() + timedelta(days=30),
            affects_feed_health=health,
        )

    def test_subscription_defaults_to_health_gated(self):
        sub = master_file.OptionSubscription(
            security_id=1, exchange_segment="NSE_FNO", trading_symbol="X",
            right="CE", strike=1.0, expiry=None,
        )
        self.assertTrue(sub.affects_feed_health)

    def test_shared_contract_stays_gated_while_a_worker_holds_it(self):
        store = master_file.SharedMarketDataStore()
        store.register_option_subscription(self._sub(), owner_id="WORKER")
        store.register_option_subscription(self._sub(health=False), owner_id="position_group_monitor")
        (snapshot,) = store.snapshot_option_subscriptions()
        self.assertTrue(snapshot.affects_feed_health)
        store.unregister_option_subscription("NSE_FNO", 49081, owner_id="WORKER")
        (snapshot,) = store.snapshot_option_subscriptions()
        self.assertFalse(snapshot.affects_feed_health)
        # Registering the worker again, after the monitor, gates it again.
        store.register_option_subscription(self._sub(), owner_id="WORKER")
        (snapshot,) = store.snapshot_option_subscriptions()
        self.assertTrue(snapshot.affects_feed_health)

    def test_rest_producer_fetches_watched_legs_but_does_not_require_them(self):
        store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        fetcher = master_file.CentralMarketDataFetcher(
            store=store, stop_event=threading.Event(), broker=broker
        )
        store.register_option_subscription(self._sub(1), owner_id="WORKER")
        store.register_option_subscription(self._sub(2, health=False), owner_id="position_group_monitor")
        required = fetcher.refresh_index_and_option_ltps()
        requested = broker.fetch_ltp_map.call_args[0][0]
        self.assertCountEqual(requested["NSE_FNO"], [1, 2])
        self.assertIn(("NSE_FNO", 1), required)
        self.assertNotIn(("NSE_FNO", 2), required)

    def test_websocket_producer_touches_watched_legs_but_does_not_require_them(self):
        store = master_file.SharedMarketDataStore()
        fetcher = master_file.WebSocketMarketDataFetcher(
            store=store, stop_event=threading.Event(), broker=MagicMock()
        )
        store.register_option_subscription(self._sub(2, health=False), owner_id="position_group_monitor")
        index_key = (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID)
        store.touch_ltp_freshness = MagicMock()
        store.record_market_data_refresh = MagicMock(return_value=MagicMock(reasons=[]))
        fetcher._confirmed_keys = {index_key, ("NSE_FNO", 2)}
        fetcher._last_packet_monotonic = time.monotonic()
        fetcher._record_health_if_due()
        store.touch_ltp_freshness.assert_called_once_with({index_key, ("NSE_FNO", 2)})
        self.assertEqual(
            store.record_market_data_refresh.call_args[1]["required_ltp_keys"], {index_key}
        )

    @staticmethod
    def _fake_client(*, logs_in, master_loads=True):
        client = MagicMock()
        client.ensure_logged_in.return_value = logs_in
        client.preload_scrip_master.return_value = master_loads
        client.is_logged_in = logs_in
        return client

    def _build(self, store, events, broker_clients, quote_broker=None):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            master_file, "GROUP_MONITOR_STATE_FILE", str(Path(folder) / "s.json")
        ):
            return master_file._build_position_group_monitor(
                store, events, quote_broker=quote_broker, broker_clients=broker_clients
            )

    def test_builder_logs_in_configured_brokers_and_alerts_on_failure(self):
        store = master_file.SharedMarketDataStore()
        events = master_file.queue.Queue()
        good = self._fake_client(logs_in=True)
        with patch.dict(os.environ, {"FAKE_API_KEY": "k"}):
            failed = self._build(store, events, {"FAKE": self._fake_client(logs_in=False)})
            ok = self._build(store, events, {"FAKE": good})
        self.assertEqual(dict(failed.clients), {})
        self.assertEqual(list(ok.clients), ["FAKE"])
        self.assertEqual(events.get_nowait()["action"], "GROUP_BROKER_LOGIN_FAILED")
        self.assertTrue(events.empty())
        # The contract list is fetched at startup, never when a target is hit.
        good.preload_scrip_master.assert_called_once()

    def test_builder_keeps_a_broker_whose_contract_list_did_not_load(self):
        # Closing a carried leg needs the position book, not the contract list.
        client = self._fake_client(logs_in=True, master_loads=False)
        with patch.dict(os.environ, {"FAKE_API_KEY": "k"}):
            monitor = self._build(master_file.SharedMarketDataStore(), None, {"FAKE": client})
        self.assertEqual(list(monitor.clients), ["FAKE"])

    def test_builder_survives_a_login_that_raises(self):
        client = self._fake_client(logs_in=True)
        client.ensure_logged_in.side_effect = RuntimeError("sdk blew up")
        with patch.dict(os.environ, {"FAKE_API_KEY": "k"}):
            monitor = self._build(master_file.SharedMarketDataStore(), None, {"FAKE": client})
        self.assertEqual(dict(monitor.clients), {})

    def test_monitor_brokers_are_the_live_broker_singletons(self):
        # One account, one session: when the monitor's broker is also
        # LIVE_BROKER they must be the very same client object.
        clients = master_file._position_group_broker_clients()
        self.assertIs(clients["ZERODHA"], master_file.zerodha_execution_client)
        self.assertIs(clients["MSTOCK"], master_file.mstock_execution_client)
        self.assertIsNotNone(clients["ZERODHA"])
        self.assertIsNotNone(clients["MSTOCK"])

    def test_builder_reads_the_bid_ask_from_the_dhan_option_chain(self):
        quote_broker = MagicMock()
        quote_broker.fetch_option_chain.return_value = {
            "status": "success",
            "data": {"oc": {"24500.000000": {"ce": {"top_bid_price": 88.5, "top_ask_price": 90.0}}}},
        }
        monitor = self._build(master_file.SharedMarketDataStore(), None, {}, quote_broker)
        leg = SimpleNamespace(symbol="S", right="CE", strike=24500.0, expiry=date(2031, 1, 30))
        contract = SimpleNamespace(
            segment="NSE_FNO", security_id=777, underlying_security_id=13, underlying_segment="IDX_I"
        )
        self.assertEqual(monitor._read_quote(leg, contract), (88.5, 90.0))
        quote_broker.fetch_option_chain.assert_called_once_with(13, "IDX_I", date(2031, 1, 30))
        # No underlying id (a contract the Dhan list could not place): no quote.
        orphan = SimpleNamespace(
            segment="NSE_FNO", security_id=778, underlying_security_id=0, underlying_segment=""
        )
        self.assertEqual(monitor._read_quote(leg, orphan), (0.0, 0.0))

    def test_end_of_day_logout_spares_a_session_the_monitor_still_uses(self):
        shared = MagicMock()
        shared.is_logged_in = True
        monitor = MagicMock()
        monitor.is_alive.return_value = True
        monitor.clients = {"ZERODHA": shared}
        store = master_file.SharedMarketDataStore()
        flat = master_file.StartupExposureAudit(True, (), ())
        with patch.object(master_file, "_runner_exposure_audit", return_value=flat), patch.object(
            master_file, "_warn_if_account_not_flat"
        ), patch.object(master_file, "_refresh_instrument_master_for_next_day"):
            master_file._finalize_flat_session(
                [], store, shared, trade_event_queue=None, natural_eod=False, group_monitor=monitor
            )
            shared.logout.assert_not_called()
            # Without a monitor (or once it has stopped) the logout happens as before.
            master_file._finalize_flat_session(
                [], store, shared, trade_event_queue=None, natural_eod=False
            )
            shared.logout.assert_called_once()

    def test_monitor_sessions_are_logged_out_once_it_has_stopped(self):
        client = MagicMock()
        client.is_logged_in = True
        monitor = MagicMock()
        monitor.is_alive.side_effect = [True, False, False]
        monitor.clients = {"ZERODHA": client}
        master_file._wait_for_position_group_monitor(monitor, natural_eod=False)
        client.logout.assert_called_once()

    def test_a_monitor_that_will_not_stop_keeps_its_session(self):
        # It may be mid-order: pulling the session away could strand an exit.
        client = MagicMock()
        client.is_logged_in = True
        monitor = MagicMock()
        monitor.is_alive.return_value = True
        monitor.clients = {"ZERODHA": client}
        with patch.object(master_file, "GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS", 0.05):
            master_file._wait_for_position_group_monitor(monitor, natural_eod=False)
        client.logout.assert_not_called()

    def test_builder_skips_brokers_without_an_api_key(self):
        client = self._fake_client(logs_in=True)
        with patch.dict(os.environ, {"FAKE_API_KEY": ""}):
            monitor = self._build(master_file.SharedMarketDataStore(), None, {"FAKE": client})
        client.ensure_logged_in.assert_not_called()
        self.assertEqual(dict(monitor.clients), {})

    def test_builder_subscribes_legs_exempt_from_feed_health(self):
        store = master_file.SharedMarketDataStore()
        monitor = self._build(store, None, {})
        leg = SimpleNamespace(symbol="S", right="CE", strike=24500.0, expiry=date(2026, 11, 26))
        contract = SimpleNamespace(segment="NSE_FNO", security_id=777)
        monitor._subscribe(leg, contract)
        (sub,) = store.snapshot_option_subscriptions()
        self.assertEqual(sub.security_id, 777)
        self.assertFalse(sub.affects_feed_health)
        store.update_ltp_map({("NSE_FNO", 777): 12.5})
        self.assertEqual(monitor._read_ltp(contract), 12.5)

    def test_interrupted_session_stops_the_monitor_at_once(self):
        monitor = MagicMock()
        monitor.is_alive.side_effect = [True, False, False]
        master_file._wait_for_position_group_monitor(monitor, natural_eod=False)
        monitor.request_stop.assert_called_once()
        monitor.join.assert_called_once()

    def test_ctrl_c_during_the_final_join_lets_a_square_off_finish(self):
        monitor = MagicMock()
        monitor.is_alive.side_effect = [True, True, False, False]
        monitor.join.side_effect = [KeyboardInterrupt, None]
        master_file._wait_for_position_group_monitor(monitor, natural_eod=False)
        self.assertEqual(monitor.join.call_count, 2)

    def test_builder_unsubscribe_releases_the_leg(self):
        store = master_file.SharedMarketDataStore()
        monitor = self._build(store, None, {})
        leg = SimpleNamespace(symbol="S", right="CE", strike=24500.0, expiry=date(2026, 11, 26))
        contract = SimpleNamespace(segment="NSE_FNO", security_id=777)
        monitor._subscribe(leg, contract)
        monitor._unsubscribe(contract)
        self.assertEqual(store.snapshot_option_subscriptions(), [])

    def test_natural_end_keeps_watching_until_the_stop_time(self):
        monitor = MagicMock()
        # Alive until it has been joined twice inside the watch loop, i.e. the
        # monitor ended on its own while the master was still waiting.
        monitor.is_alive.side_effect = lambda: monitor.join.call_count < 2
        before_stop = datetime(2026, 10, 23, 15, 20, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=before_stop):
            master_file._wait_for_position_group_monitor(monitor, natural_eod=True)
        self.assertGreaterEqual(monitor.join.call_count, 2)
        monitor.request_stop.assert_called_once()

    def test_wait_is_a_no_op_without_a_monitor(self):
        master_file._wait_for_position_group_monitor(None, natural_eod=True)

    def test_group_alerts_render_reason_and_pnl(self):
        text = master_file.format_trade_message({
            "action": "GROUP_EXIT_FAILED", "strategy": "Position Groups", "direction": "Nov IC",
            "reason": "stopped at BUY 75 X: REJECTED", "pnl": 15100.0, "mode": "LIVE", "ts": "t",
        })
        self.assertIn("stopped at BUY 75 X", text)
        self.assertIn("Group P&amp;L", text)

    def test_monitor_is_off_by_default_in_the_template(self):
        template = (REPO_ROOT / "Dependencies" / "env.example").read_text(encoding="utf-8")
        self.assertIn("\nGROUP_MONITOR_ENABLED=false", template)


class TestDashboardLiveModeToggle(unittest.TestCase):
    """ADR-0021: the dashboard may REQUEST a mode change; only the worker applies it.

    The order path reads `live_trading` more than once per order, so the flag
    must only ever change on the worker's own thread and only while flat.
    These tests pin that, and pin the promotion gate's refusals.
    """

    class _Client:
        def __init__(self, *, login_ok=True, orders=(), positions=()):
            self.login_ok = login_ok
            self.orders = orders
            self.positions = positions
            self.calls = []

        def ensure_logged_in(self):
            self.calls.append("login")
            return self.login_ok

        def preload_scrip_master(self):
            self.calls.append("preload")
            return True

        def list_open_orders(self):
            self.calls.append("orders")
            return BrokerQueryResult.success(self.orders)

        def list_open_positions(self):
            self.calls.append("positions")
            return BrokerQueryResult.success(self.positions)

        def place_market_order(self, *args, **kwargs):
            raise AssertionError("a toggle must never place an order")

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.stop_event = threading.Event()
        self.worker = master_file.AtmSingleLegStrategyWorker(
            store=self.store, stop_event=self.stop_event, broker=MagicMock()
        )
        self.worker.strategy_name = "Renko"
        self.events = master_file.queue.Queue()
        self.worker.trade_event_queue = self.events
        patcher = patch.object(master_file, "_live_config_errors", return_value=())
        patcher.start()
        self.addCleanup(patcher.stop)

    def _drain(self):
        out = []
        while not self.events.empty():
            out.append(self.events.get_nowait())
        return out

    def _handle(self, target, *, client=None, master_live=True, others=None):
        workers = {"Renko": self.worker, **(others or {})}
        master_file._handle_live_mode_request(
            master_file.LiveModeRequest("Renko", target),
            workers,
            self.store,
            client,
            master_live=master_live,
            stop_event=self.stop_event,
            event_queue=self.events,
        )

    # -- the worker-side safe point ------------------------------------
    def test_the_handler_never_writes_live_trading_itself(self):
        self._handle("LIVE", client=self._Client())
        self.assertFalse(self.worker.live_trading)
        self.assertIs(self.worker.live_mode_slot.pending(), True)

    def test_a_flat_worker_applies_the_request_on_its_own_loop(self):
        self._handle("LIVE", client=self._Client())
        self.assertFalse(self.worker._run_shutdown_cycle_if_requested())
        self.assertTrue(self.worker.live_trading)
        self.assertEqual(self.worker.live_mode_slot.view()["toggle_status"], "APPLIED")
        actions = [event["action"] for event in self._drain()]
        self.assertEqual(actions, ["LIVE_MODE_REQUESTED", "LIVE_MODE_APPLIED"])

    def test_a_request_waits_while_a_position_is_open(self):
        self.worker.pos.active = True
        self._handle("LIVE", client=self._Client())
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)
        self.assertEqual(self.worker.live_mode_slot.view()["toggle_status"], "PENDING")

        self.worker.pos.active = False
        self.worker._run_shutdown_cycle_if_requested()
        self.assertTrue(self.worker.live_trading)

    def test_asking_for_the_current_mode_withdraws_a_pending_promotion(self):
        """The dashboard's Cancel button: withdrawn before the position closes."""
        self.worker.pos.active = True
        self._handle("LIVE", client=self._Client())
        self._handle("PAPER")
        self.worker._run_shutdown_cycle_if_requested()  # resolves while still in position
        self.assertIsNone(self.worker.live_mode_slot.pending())

        self.worker.pos.active = False
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)

    def test_asking_for_the_current_mode_withdraws_a_pending_demotion(self):
        self.worker.live_trading = True
        self.worker.pos.active = True
        self._handle("PAPER")
        self._handle("LIVE", client=None, master_live=False)  # no gate: already live
        self.worker.pos.active = False
        self.worker._run_shutdown_cycle_if_requested()
        self.assertTrue(self.worker.live_trading)

    def test_demotion_also_waits_for_flat(self):
        """Live -> paper mid-trade would switch off live-only protections."""
        self.worker.live_trading = True
        self.worker.pos.active = True
        self._handle("PAPER")
        self.worker._run_shutdown_cycle_if_requested()
        self.assertTrue(self.worker.live_trading)

        self.worker.pos.active = False
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)

    def test_demotion_needs_no_broker_and_ignores_the_global_switch(self):
        self.worker.live_trading = True
        self._handle("PAPER", client=None, master_live=False)
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)

    def test_an_orphan_live_leg_keeps_the_request_pending(self):
        self.worker._orphan_live_legs.append({"quantity": 75})
        self._handle("LIVE", client=self._Client())
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)

    def test_a_freeze_that_appears_after_the_gate_refuses_at_apply(self):
        self._handle("LIVE", client=self._Client())
        self.store.execution_safety.freeze_entries("ambiguous fill elsewhere")
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)
        view = self.worker.live_mode_slot.view()
        self.assertEqual(view["toggle_status"], "REFUSED")
        self.assertIn("frozen", view["toggle_reason"])

    def test_a_shutting_down_worker_never_applies(self):
        self._handle("LIVE", client=self._Client())
        self.stop_event.set()
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)

    def test_a_request_for_the_current_mode_resolves_without_change(self):
        self._handle("PAPER")
        self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)
        self.assertEqual(self.worker.live_mode_slot.view()["toggle_status"], "APPLIED")
        self.assertIsNone(self.worker.live_mode_slot.pending())

    # -- the promotion gate --------------------------------------------
    def test_promotion_is_refused_when_the_global_switch_was_off(self):
        client = self._Client()
        self._handle("LIVE", client=client, master_live=False)
        self.assertEqual(client.calls, [])
        view = self.worker.live_mode_slot.view()
        self.assertEqual(view["toggle_status"], "REFUSED")
        self.assertIn("LIVE_TRADING_ENABLED", view["toggle_reason"])
        self.assertIsNone(self.worker.live_mode_slot.pending())
        self.assertEqual(self._drain()[-1]["action"], "LIVE_MODE_REFUSED")

    def test_promotion_is_refused_on_invalid_live_config(self):
        with patch.object(master_file, "_live_config_errors", return_value=("RENKO_LOTS bad",)):
            self._handle("LIVE", client=self._Client())
        self.assertIn("RENKO_LOTS bad", self.worker.live_mode_slot.view()["toggle_reason"])

    def test_promotion_is_refused_while_entries_are_frozen(self):
        self.store.execution_safety.freeze_entries("unreconciled")
        client = self._Client()
        self._handle("LIVE", client=client)
        self.assertEqual(client.calls, [])
        self.assertEqual(self.worker.live_mode_slot.view()["toggle_status"], "REFUSED")

    def test_promotion_is_refused_without_an_execution_client(self):
        self._handle("LIVE", client=None)
        self.assertIn("unavailable", self.worker.live_mode_slot.view()["toggle_reason"])

    def test_first_promotion_runs_the_full_startup_sequence(self):
        client = self._Client()
        self._handle("LIVE", client=client)
        self.assertEqual(client.calls, ["login", "preload", "orders", "positions"])
        self.assertTrue(self.store.live_session_started)
        self.assertIs(self.worker.live_mode_slot.pending(), True)

    def test_first_promotion_is_refused_when_the_account_is_not_flat(self):
        from Dependencies.broker_contract import OpenOrder

        client = self._Client(
            orders=(
                OpenOrder(
                    order_id="X", symbol="NIFTY", side="BUY", requested_quantity=75,
                    filled_quantity=0, remaining_quantity=75, broker_state="OPEN",
                ),
            )
        )
        self._handle("LIVE", client=client)
        self.assertFalse(self.store.live_session_started)
        self.assertIn("not proven flat", self.worker.live_mode_slot.view()["toggle_reason"])
        # A refusal never freezes: nothing is armed, and the next click re-runs the gate.
        self.assertFalse(self.store.execution_safety.entry_freeze_snapshot()[0])

    def test_first_promotion_is_refused_when_login_fails(self):
        client = self._Client(login_ok=False)
        self._handle("LIVE", client=client)
        self.assertEqual(client.calls, ["login"])
        self.assertFalse(self.store.live_session_started)
        self.assertEqual(self.worker.live_mode_slot.view()["toggle_status"], "REFUSED")

    def _armed_live_worker(self):
        return {"EMA": SimpleNamespace(live_trading=True)}

    def test_a_later_promotion_skips_the_flat_audit(self):
        """Other strategies may legitimately hold live positions by now."""
        self.store.live_session_started = True
        client = self._Client(positions=(object(),))  # would fail a flat audit
        self._handle("LIVE", client=client, others=self._armed_live_worker())
        self.assertEqual(client.calls, ["login"])
        self.assertIs(self.worker.live_mode_slot.pending(), True)

    def test_a_pending_promotion_does_not_waive_the_next_flat_audit(self):
        """`live_session_started` turns on at gate time; only ARMED workers skip the audit."""
        self.store.live_session_started = True  # an earlier promotion still PENDING
        client = self._Client(positions=(object(),))
        self._handle("LIVE", client=client)
        self.assertEqual(client.calls, ["login", "preload", "orders", "positions"])
        self.assertEqual(self.worker.live_mode_slot.view()["toggle_status"], "REFUSED")

    def test_a_later_promotion_is_refused_when_login_fails(self):
        self.store.live_session_started = True
        self._handle(
            "LIVE", client=self._Client(login_ok=False), others=self._armed_live_worker()
        )
        self.assertEqual(
            self.worker.live_mode_slot.view()["toggle_reason"], "Broker login failed."
        )

    def test_a_worker_that_orders_off_thread_can_defer_the_flip(self):
        """SL Hunting places orders from its inference thread; the flip must wait."""
        self._handle("LIVE", client=self._Client())
        with patch.object(self.worker, "_live_mode_change_deferred", return_value=True):
            self.worker._run_shutdown_cycle_if_requested()
        self.assertFalse(self.worker.live_trading)
        self.worker._run_shutdown_cycle_if_requested()
        self.assertTrue(self.worker.live_trading)

    def test_sl_hunting_defers_while_an_inference_pass_exists(self):
        worker_cls = master_file.SLHuntingAIWorker
        fake = SimpleNamespace(
            _agent_inference_lock=threading.Lock(), _agent_inference_thread=object()
        )
        self.assertTrue(worker_cls._live_mode_change_deferred(fake))
        fake._agent_inference_thread = None
        self.assertFalse(worker_cls._live_mode_change_deferred(fake))

    def test_toggle_alerts_never_reach_the_trade_books(self):
        """A toggle is not a trade: no session-state row, no MIXED provenance."""
        self.worker.session_state = MagicMock()
        self._handle("LIVE", client=self._Client())
        self.worker._run_shutdown_cycle_if_requested()
        self.worker.session_state.record_trade_event.assert_not_called()
        self.assertEqual(self.worker.session_execution_mode(), "LIVE")

    def test_the_dashboard_row_carries_the_toggle_state(self):
        self._handle("LIVE", client=self._Client())
        view = master_file._dashboard_worker_view(
            self.worker, self.store, master_file.dashboard_snapshot.pair_trade_events([])
        )
        self.assertEqual(view["requested_mode"], "LIVE")
        self.assertEqual(view["toggle_status"], "PENDING")


class TestOvernightBookExcusal(unittest.TestCase):
    """The audit excuses EXACT legs the store names from the BTST overnight book."""

    SYMBOL = "NIFTY25N2724500CE"

    @staticmethod
    def _position(symbol=SYMBOL, quantity=75, product="NRML"):
        """A broker position row with the test symbol, quantity and product."""
        from Dependencies.broker_contract import OpenPosition

        return OpenPosition(symbol, quantity, product)

    @staticmethod
    def _store(legs):
        """A store whose overnight book already names ``legs`` as the excused positions."""
        store = master_file.SharedMarketDataStore()
        store.overnight_declared_legs = dict(legs)
        return store

    @contextmanager
    def _live(self, *, product="INTRADAY", switch=False):
        """Context manager that patches the live config (broker ZERODHA, chosen product, tolerate-switch) for
        one audit.
        """
        with ExitStack() as stack:
            for name, value in (
                ("LIVE_TOLERATE_DECLARED_CARRIED_LEGS", switch),
                ("LIVE_PRODUCT_TYPE", product),
                ("LIVE_BROKER", "ZERODHA"),
            ):
                stack.enter_context(patch.object(master_file, name, value))
            yield

    def test_book_leg_exact_match_is_excused(self):
        """A broker row that matches the book leg's symbol, product and quantity exactly is excused by the
        audit.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = TestDeclaredCarriedLegs._Books([self._position()])
        with self._live():
            audit = master_file._audit_live_account(client, store)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertIn("declared_carried_positions=1", audit.evidence)

    def test_audit_symbol_write_keeps_btst_legs_added_after_its_read(self):
        """A BTST leg added between the audit's read and its symbol write is not lost from the collision guard,
        and the write is lock-guarded.
        """
        # The audit reads the excusal, then (on another thread) BTST adds a
        # leg before the audit writes the collision-guard symbols. The write
        # happens under the store's lock and folds in BTST's CURRENT legs, so
        # neither the groups-file symbol nor BTST's new one is lost.
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = TestDeclaredCarriedLegs._Books([self._position()])
        safety = importlib.import_module("trading_runtime.live_safety")
        real = safety._declared_carried_legs

        def read_then_btst_adds(passed_store):
            """Run the real read, then simulate BTST adding another leg before the audit writes its symbols.
            """
            result = real(passed_store)
            passed_store.overnight_declared_legs = {
                **passed_store.overnight_declared_legs, ("NEWBTSTLEG", "NRML"): 65,
            }
            return result

        with self._live(), patch.object(safety, "_declared_carried_legs", read_then_btst_adds):
            master_file._audit_live_account(client, store)
        self.assertEqual(store.declared_carried_symbols, frozenset({self.SYMBOL, "NEWBTSTLEG"}))
        self.assertIsInstance(store.declared_symbols_lock, type(threading.Lock()))

    def test_book_leg_quantity_mismatch_is_not_excused(self):
        """A broker quantity different from the book's (75 vs 150) is NOT excused, so the audit fails closed.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = TestDeclaredCarriedLegs._Books([self._position(quantity=150)])
        with self._live():
            audit = master_file._audit_live_account(client, store)
        self.assertFalse(audit.safe_to_enable_live)

    def test_no_book_legs_and_switch_off_is_historical_call(self):
        """With no book legs and the switch off, the audit takes the historical single-argument path unchanged.
        """
        store = self._store({})
        client = TestDeclaredCarriedLegs._Books([])
        verdict = master_file.StartupExposureAudit(
            safe_to_enable_live=True, reasons=(), evidence=()
        )
        safety = importlib.import_module("trading_runtime.live_safety")
        with self._live(), patch.object(
            safety, "audit_startup_exposure", return_value=verdict
        ) as audit:
            self.assertEqual(master_file._declared_carried_legs(store), (None, ""))
            master_file._audit_live_account(client, store)
        audit.assert_called_once_with(client)

    def test_book_and_groups_conflict_tolerates_nothing(self):
        """If the book and the groups file disagree on one contract's quantity, nothing is tolerated
        (declared_legs=conflict).
        """
        helper = TestDeclaredCarriedLegs
        text = json.dumps({
            "schema_version": 1,
            "groups": [{
                "name": "g", "broker": "ZERODHA", "target": 1000,
                "legs": [helper._leg(self.SYMBOL, quantity=-75)],
            }],
            "unassigned": [],
        })
        store = self._store({(self.SYMBOL, "NRML"): 75})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "position_groups.json"
            path.write_text(text, encoding="utf-8")
            with self._live(switch=True), patch.object(master_file, "GROUP_MONITOR_FILE", str(path)):
                declared, note = master_file._declared_carried_legs(store)
                audit = master_file._audit_live_account(
                    helper._Books([self._position()]), store
                )
        self.assertEqual((declared, note), ({}, "declared_legs=conflict"))
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(audit.evidence[-1], "declared_legs=conflict")

    def test_book_and_groups_same_quantity_is_one_excusal(self):
        """If the book and the groups file agree on a contract's quantity it is a single excusal, not a
        conflict.
        """
        helper = TestDeclaredCarriedLegs
        text = json.dumps({
            "schema_version": 1,
            "groups": [{
                "name": "g", "broker": "ZERODHA", "target": 1000,
                "legs": [helper._leg(self.SYMBOL, quantity=75)],
            }],
            "unassigned": [],
        })
        store = self._store({(self.SYMBOL, "NRML"): 75})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "position_groups.json"
            path.write_text(text, encoding="utf-8")
            with self._live(switch=True), patch.object(master_file, "GROUP_MONITOR_FILE", str(path)):
                declared, note = master_file._declared_carried_legs(store)
        self.assertEqual((declared, note), ({(self.SYMBOL, "NRML"): 75}, ""))

    def test_book_legs_need_an_isolated_product(self):
        """Book legs are excused only when other strategies trade INTRADAY; with LIVE_PRODUCT_TYPE=NORMAL their
        orders could merge into BTST's legs.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = TestDeclaredCarriedLegs._Books([self._position()])
        with self._live(product="NORMAL"):
            audit = master_file._audit_live_account(client, store)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(audit.evidence[-1], "declared_legs=product_not_isolated")

    def test_book_symbols_feed_collision_guard(self):
        """Excused book symbols feed the order path's collision guard, so an ordinary entry cannot trade onto a
        carried contract.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = TestDeclaredCarriedLegs._Books([self._position()])
        with self._live():
            master_file._audit_live_account(client, store)
        self.assertEqual(store.declared_carried_symbols, frozenset({self.SYMBOL}))


class TestDeclaredCarriedLegs(unittest.TestCase):
    """ADR-0023: the account audit may excuse carried legs the operator declared.

    ``LIVE_TOLERATE_DECLARED_CARRIED_LEGS`` lets live trading arm while multi-week
    option positions sit in the SAME broker account, provided each one is listed
    inside a group of the position-groups file. These tests pin which legs count
    as declared, that every failure tolerates nothing, and that all four account
    checks (startup, dashboard promotion, resume after a freeze, the shutdown
    warning) go through one helper.
    """

    CARRIED = "NIFTY25N2724500CE"

    class _Books:
        """A logged-in broker whose two books are fixed. It can place nothing."""

        is_logged_in = True

        def __init__(self, positions=(), orders=()):
            self._positions = tuple(positions)
            self._orders = tuple(orders)

        def list_open_orders(self):
            return BrokerQueryResult.success(self._orders)

        def list_open_positions(self):
            return BrokerQueryResult.success(self._positions)

    @classmethod
    def _position(cls, symbol=None, quantity=-75, product="NRML"):
        from Dependencies.broker_contract import OpenPosition

        return OpenPosition(symbol or cls.CARRIED, quantity, product)

    @staticmethod
    def _leg(symbol, *, quantity=-75, product="NRML", **extra):
        return {
            "symbol": symbol, "exchange": "NFO", "product": product,
            "quantity": quantity, "entry_price": 120.5, "underlying": "NIFTY",
            "expiry": "2025-11-27", "strike": 24500, "right": "CE", **extra,
        }

    @classmethod
    def _document_text(cls):
        """A groups file with one leg of every kind the rule must tell apart."""
        return json.dumps({
            "schema_version": 1,
            "groups": [
                {
                    "name": "Zerodha condor", "broker": "ZERODHA", "target": 15000,
                    "legs": [
                        cls._leg(cls.CARRIED),                                     # declared
                        cls._leg("NIFTY25N2725000CE", quantity=75, product="MIS"),  # intraday
                    ],
                },
                {
                    "name": "mStock strangle", "broker": "MSTOCK", "target": 9000,
                    "legs": [cls._leg("NIFTY25N2723500PE")],                       # other broker
                },
            ],
            # `algo.py group-legs` parks whatever the broker holds here.
            "unassigned": [cls._leg("NIFTY25N2723000PE", broker="ZERODHA")],
        })

    _DEFAULT = object()

    @contextmanager
    def _switched_on(self, file_text=_DEFAULT, *, broker="ZERODHA", product="INTRADAY"):
        """Switch the tolerance on against a temporary groups file.

        ``file_text=None`` leaves the file missing.
        """
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            path = Path(folder) / "position_groups.json"
            if file_text is self._DEFAULT:
                file_text = self._document_text()
            if file_text is not None:
                path.write_text(file_text, encoding="utf-8")
            for name, value in (
                ("LIVE_TOLERATE_DECLARED_CARRIED_LEGS", True),
                ("GROUP_MONITOR_FILE", str(path)),
                ("LIVE_BROKER", broker),
                ("LIVE_PRODUCT_TYPE", product),
            ):
                stack.enter_context(patch.object(master_file, name, value))
            yield

    # ---- the switch -------------------------------------------------------

    def test_the_switch_ships_off(self):
        root = Path(master_file.ROOT_DIR)
        source = (root / "trading_runtime" / "config.py").read_text(encoding="utf-8")
        self.assertIn('_env_bool("LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False)', source)
        template = (root / "Dependencies" / "env.example").read_text(encoding="utf-8")
        self.assertEqual(
            [
                line
                for line in template.splitlines()
                if line.startswith("LIVE_TOLERATE_DECLARED_CARRIED_LEGS")
            ],
            ["LIVE_TOLERATE_DECLARED_CARRIED_LEGS=false"],
        )

    def test_switch_off_makes_the_historical_audit_call(self):
        """Off must mean UNCHANGED: the same call, argument for argument."""
        client = self._Books([self._position()])
        store = master_file.SharedMarketDataStore()
        store.declared_carried_symbols = frozenset({"LEFT-OVER"})
        verdict = master_file.StartupExposureAudit(
            safe_to_enable_live=True, reasons=(), evidence=("relevant_positions=0",)
        )
        with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False), \
                patch.object(master_file, "audit_startup_exposure", return_value=verdict) as audit:
            self.assertEqual(master_file._declared_carried_legs(), (None, ""))
            result = master_file._audit_live_account(client, store)
        audit.assert_called_once_with(client)
        self.assertIs(result, verdict)
        self.assertEqual(store.declared_carried_symbols, frozenset())

    # ---- which legs count as declared ------------------------------------

    def test_only_grouped_carry_legs_of_the_live_broker_are_declared(self):
        with self._switched_on():
            declared, note = master_file._declared_carried_legs()
        self.assertEqual(declared, {(self.CARRIED, "NRML"): -75})
        self.assertEqual(note, "")

    def test_groups_follow_the_live_broker(self):
        with self._switched_on(broker="MSTOCK"):
            declared, _note = master_file._declared_carried_legs()
        self.assertEqual(declared, {("NIFTY25N2723500PE", "NRML"): -75})
        with self._switched_on(broker="KOTAK"):
            self.assertEqual(master_file._declared_carried_legs(), ({}, ""))

    def test_strategies_trading_the_carry_product_tolerate_nothing(self):
        """A strategy order in NRML would MERGE into the operator's position."""
        with self._switched_on(product="NORMAL"):
            self.assertEqual(
                master_file._declared_carried_legs(),
                ({}, "declared_legs=product_not_isolated"),
            )

    def test_an_unreadable_groups_file_tolerates_nothing(self):
        broken = (
            "{not json",
            json.dumps([]),
            json.dumps({"schema_version": 99, "groups": [], "unassigned": []}),
        )
        for text in broken:
            with self.subTest(text=text), self._switched_on(text):
                self.assertEqual(
                    master_file._declared_carried_legs(),
                    ({}, "declared_legs=unreadable"),
                )

    def test_a_missing_groups_file_declares_nothing(self):
        with self._switched_on(None):
            self.assertEqual(master_file._declared_carried_legs(), ({}, ""))

    # ---- the one account check -------------------------------------------

    def test_a_declared_leg_passes_the_audit_and_is_remembered_for_the_order_path(self):
        store = master_file.SharedMarketDataStore()
        client = self._Books([self._position()])
        with self._switched_on():
            audit = master_file._audit_live_account(client, store)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertIn("declared_carried_positions=1", audit.evidence)
        self.assertEqual(store.declared_carried_symbols, frozenset({self.CARRIED}))

    def test_the_same_books_block_live_with_the_switch_off(self):
        client = self._Books([self._position()])
        with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False):
            audit = master_file._audit_live_account(client)
        self.assertFalse(audit.safe_to_enable_live)

    def test_an_undeclared_position_beside_a_declared_one_still_blocks_live(self):
        client = self._Books([self._position(), self._position("NIFTY25N2724000PE")])
        with self._switched_on():
            audit = master_file._audit_live_account(client)
        self.assertFalse(audit.safe_to_enable_live)

    def test_a_leg_that_is_only_unassigned_still_blocks_live(self):
        """One `group-legs` run must not let a stray position excuse itself."""
        client = self._Books([self._position("NIFTY25N2723000PE")])
        with self._switched_on():
            audit = master_file._audit_live_account(client)
        self.assertFalse(audit.safe_to_enable_live)

    def test_why_nothing_was_tolerated_reaches_the_evidence(self):
        store = master_file.SharedMarketDataStore()
        client = self._Books([self._position()])
        with self._switched_on(product="NORMAL"):
            audit = master_file._audit_live_account(client, store)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(audit.evidence[-1], "declared_legs=product_not_isolated")
        self.assertEqual(store.declared_carried_symbols, frozenset())

    # ---- all four decisions use it ---------------------------------------

    @staticmethod
    def _calls_by_function(called_name):
        """{function name: [call nodes]} for every call to ``called_name`` in the runner."""
        import ast

        root = Path(master_file.ROOT_DIR)
        trees = [
            ast.parse(path.read_text(encoding="utf-8"))
            for package_dir in (
                root / "trading_runtime",
                root / "trading_runtime" / "runner",
                root / "trading_runtime" / "workers",
            )
            for path in package_dir.glob("*.py")
        ]
        found = {}
        for function in (node for tree in trees for node in ast.walk(tree)):
            if not isinstance(function, ast.FunctionDef):
                continue
            for node in ast.walk(function):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == called_name
                ):
                    found.setdefault(function.name, []).append(node)
        return found

    def test_no_account_audit_in_the_runner_bypasses_the_helper(self):
        """A fifth call site that forgot the tolerance (or applied its own) fails here."""
        self.assertEqual(
            list(self._calls_by_function("audit_startup_exposure")), ["_audit_live_account"]
        )

    def test_all_four_decisions_reach_the_helper_and_hand_over_the_store(self):
        """Without the store the order path's collision guard would see no legs."""
        direct = self._calls_by_function("_audit_live_account")
        self.assertEqual(
            set(direct),
            {
                "_try_unfreeze_after_flat_reconciliation",   # resume after a freeze
                "_preload_and_audit_live_account",           # startup + promotion
                "_advisory_account_audit",                   # shutdown warning
            },
        )
        through_preload = self._calls_by_function("_preload_and_audit_live_account")
        self.assertEqual(
            set(through_preload), {"_configure_startup_live_trading", "_live_promotion_refusal"}
        )
        for calls in (*direct.values(), *through_preload.values()):
            for call in calls:
                self.assertEqual(len(call.args), 2, "client AND store must be passed")

    def test_startup_arms_live_beside_a_declared_leg(self):
        workers = [TestStartupLiveExposureWiring._Worker("Renko")]
        store = master_file.SharedMarketDataStore()
        client = TestStartupLiveExposureWiring._Client(
            workers,
            orders=BrokerQueryResult.success(()),
            positions=BrokerQueryResult.success((self._position(),)),
        )

        def live_env(name, default=False):
            del default
            return name == "RENKO_LIVE_TRADING"

        with self._switched_on(), patch.object(master_file, "_env_bool", side_effect=live_env):
            live_count, audit = master_file._configure_startup_live_trading(
                workers, store, master_live=True, client=client
            )
        self.assertEqual(live_count, 1)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertTrue(workers[0].live_trading)
        self.assertFalse(store.execution_safety.entry_freeze_snapshot()[0])
        self.assertEqual(store.declared_carried_symbols, frozenset({self.CARRIED}))
        self.assertEqual(client.mutations, [])

    def test_resume_after_a_freeze_is_not_blocked_by_a_declared_leg(self):
        store = master_file.SharedMarketDataStore()
        worker = master_file.AtmSingleLegStrategyWorker(
            store=store, stop_event=threading.Event(), broker=MagicMock()
        )
        client = self._Books([self._position()])
        with patch.object(master_file, "execution_client", client):
            with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False):
                self.assertFalse(worker._try_unfreeze_after_flat_reconciliation())
            with self._switched_on():
                self.assertTrue(worker._try_unfreeze_after_flat_reconciliation())
        self.assertEqual(store.declared_carried_symbols, frozenset({self.CARRIED}))

    def test_the_shutdown_warning_ignores_a_declared_leg(self):
        store = master_file.SharedMarketDataStore()
        store.live_session_started = True
        client = self._Books([self._position()])
        with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False):
            self.assertTrue(master_file._warn_if_account_not_flat(store, client, None))
        with self._switched_on():
            self.assertFalse(master_file._warn_if_account_not_flat(store, client, None))


# =============================================================================
# BTST (buy today, sell tomorrow) WORKER
# =============================================================================
class BTSTWorkerTests(unittest.TestCase):
    """The BTST worker end to end: scan, buy-stop, stop, max loss, carry, restore.

    Covers the 09:20 scan, the 1.5x buy-stop, the 45% stop and today-only max
    loss; the overnight carry and the book; the next-morning restore, 09:15
    stop and 09:25 exit; and the live startup wiring. Everything runs on a fake
    store, a fake option chain, fake brokers and a frozen IST clock, so no real
    broker or real time is touched (book files live in a temp folder).
    """

    TODAY = date(2026, 12, 8)  # a Tuesday: not an expiry day in these fakes
    EXPIRY = date(2026, 12, 10)
    NEXT_EXPIRY = date(2026, 12, 17)
    SEG = None  # filled in setUp (master constant)

    def setUp(self):
        """Build a BTST worker on a fake store/broker with its overnight book redirected into a private temp
        folder.
        """
        self.SEG = master_file.OPTION_EXCHANGE_SEGMENT
        # Every worker built by these tests writes its overnight book into a
        # private temp folder, never into the repository's Dependencies/.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.book_path = Path(tmp.name) / "btst_overnight_book.json"
        self.default_book_file = master_file.BTST_BOOK_FILE
        book_patch = patch.object(master_file, "BTST_BOOK_FILE", str(self.book_path))
        book_patch.start()
        self.addCleanup(book_patch.stop)
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        # A cache miss must read as "no price", never as a MagicMock.
        self.broker.fetch_ltp_map.return_value = {}
        self.worker = master_file.BTSTWorker(
            store=self.store, stop_event=threading.Event(), broker=self.broker
        )
        resolver = MagicMock()
        resolver.get_current_week_expiry.return_value = self.EXPIRY
        resolver.get_target_expiry.return_value = self.NEXT_EXPIRY
        resolver.get_option_for_strike.side_effect = self._contract_for
        self.worker.contract_resolver = resolver
        self.chain_calls = []

    # ----- fakes ---------------------------------------------------------------
    def _contract_for(self, expiry, strike, right):
        """A fake instrument-master row for one strike (lot size 75), standing in for the contract resolver.
        """
        security_id = (1 if right == "CE" else 2) * 100000 + int(strike)
        return {
            "security_id": security_id,
            "exchange_segment": self.SEG,
            "trading_symbol": f"NIFTY-{int(strike)}-{right}",
            "custom_symbol": f"NIFTY {int(strike)} {right}",
            "strike": float(strike),
            "option_type": right,
            "expiry_date": expiry,
            "lot_size": 75,
            "freeze_qty": 1800,
        }

    @staticmethod
    def _chain(ce: dict, pe: dict) -> dict:
        """A `/optionchain`-shaped payload from {strike: ltp} per side."""
        oc: dict = {}
        for strike, ltp in ce.items():
            oc.setdefault(f"{float(strike):.6f}", {})["ce"] = {"last_price": ltp}
        for strike, ltp in pe.items():
            oc.setdefault(f"{float(strike):.6f}", {})["pe"] = {"last_price": ltp}
        return {"status": "success", "data": {"last_price": 22450.0, "oc": oc}}

    def _clock(self, hhmm: str, day: date | None = None):
        """Freeze the IST clock at ``hhmm`` (5 seconds in) on ``day`` (default: TODAY) for the ``with`` block.
        """
        hour, minute = (int(part) for part in hhmm.split(":"))
        day = day or self.TODAY
        moment = datetime(day.year, day.month, day.day, hour, minute, 5,
                          tzinfo=master_file.IST_TIMEZONE)
        return patch.object(master_file, "_ist_now", return_value=moment)

    def _fake_fetch(self, payload=None, error=None):
        """Patch the cached option-chain read to return ``payload`` (or raise ``error``), recording each expiry
        asked for.
        """
        def fetch(broker, under_security_id, under_segment, expiry):
            """The stand-in chain read: log the requested expiry, then fail or return the canned payload."""
            self.chain_calls.append(expiry)
            if error is not None:
                raise error
            return payload
        return patch.object(master_file, "_fetch_option_chain_cached", side_effect=fetch)

    def _set_ltp(self, side: str, price: float):
        """Push a fresh LTP for one side's armed contract into the store."""
        contract = self.worker._sides[side].contract
        self.store.update_ltp_map({(self.SEG, int(contract["security_id"])): price})

    def _scan(self, ce=None, pe=None, at="09:20"):
        """Run the 09:20 scan once on a canned chain (CE nearest 62.5 is 64, PE is 61) at the given time."""
        ce = {22500: 110.0, 22600: 64.0, 22700: 40.0} if ce is None else ce
        pe = {22300: 61.0, 22200: 48.0, 22400: 90.0} if pe is None else pe
        with self._clock(at), self._fake_fetch(self._chain(ce, pe)):
            self.worker._run_scan_if_due()

    def _open_ce(self, fill=97.0, at="10:00"):
        """Scan, push a premium above the 96 trigger and poll once, returning the now-OPEN CE side."""
        self._scan()
        self._set_ltp("CE", fill)
        with self._clock(at):
            self.worker.poll_safety_checks()
        side = self.worker._sides["CE"]
        self.assertEqual(side.state, master_file.BTST_OPEN)
        return side

    # ----- config / registration ---------------------------------------------
    def test_btst_config_matches_env_defaults(self):
        """The built config, the worker defaults and env.example all carry the same documented defaults, so
        copying the template changes nothing.
        """
        config, error = master_file._build_btst_config()
        self.assertEqual(error, "")
        self.assertEqual(config.target_premium, 62.5)
        self.assertEqual(config.min_premium, 50.0)
        self.assertEqual(config.max_premium, 75.0)
        self.assertEqual(config.trigger_pct, 0.50)
        self.assertEqual(config.stop_pct, 0.45)
        self.assertEqual(config.scan_minute, 9 * 60 + 20)
        self.assertEqual(config.exit_minute, 9 * 60 + 25)
        self.assertEqual(config.last_entry_minute, 915)
        self.assertEqual(master_file.BTST_LOTS, 1)
        self.assertEqual(master_file.BTST_MAX_LOSS, 6000.0)
        self.assertEqual(self.default_book_file, "Dependencies/btst_overnight_book.json")
        self.assertIs(self.worker.config, master_file.BTST_CONFIG)
        self.assertEqual(self.worker.order_product_type, "NORMAL")
        self.assertEqual(self.worker.strategy_name, "BTST")
        # The committed template documents the same defaults the code falls
        # back to, so an operator copying it changes nothing.
        template = {
            key.strip(): value.strip()
            for line in (REPO_ROOT / "Dependencies" / "env.example").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#") and "=" in line
            for key, value in [line.split("=", 1)]
        }
        expected = {
            "BTST_ENABLED": "false",
            "BTST_VIRTUAL_TRADING": "true",
            "BTST_LIVE_TRADING": "false",
            "BTST_SIZE_MULTIPLIER": "1",
            "BTST_LOTS": "1",
            "BTST_MAX_LOSS": "6000",
            "BTST_TARGET_PREMIUM": "62.5",
            "BTST_MIN_PREMIUM": "50",
            "BTST_MAX_PREMIUM": "75",
            "BTST_TRIGGER_PCT": "0.5",
            "BTST_STOP_PCT": "0.45",
            "BTST_SCAN_TIME": "09:20",
            "BTST_EXIT_TIME": "09:25",
            "BTST_LAST_ENTRY_TIME": "15:15",
            "BTST_BOOK_FILE": "Dependencies/btst_overnight_book.json",
        }
        self.assertEqual({key: template.get(key) for key in expected}, expected)

    def test_btst_malformed_time_falls_back_and_reports_an_error(self):
        """A malformed BTST_*_TIME falls back to its default for paper but is reported as a config error (which
        blocks live).
        """
        with patch.dict(os.environ, {"BTST_SCAN_TIME": "9h20"}):
            config, error = master_file._build_btst_config()
        self.assertEqual(config.scan_minute, 9 * 60 + 20)
        self.assertIn("BTST_SCAN_TIME", error)

    def test_btst_registered_only_when_enabled(self):
        """BTST exists only when BTST_ENABLED is on, a construction failure disables just this worker, and it is
        wired into main, the env prefix map and the Sheet labels.
        """
        stop = threading.Event()
        with patch.object(master_file, "_env_bool", side_effect=lambda key, default=False: default):
            self.assertEqual(master_file._optional_btst_workers(self.store, stop, self.broker), [])
        values = {"BTST_ENABLED": True}
        with patch.object(
            master_file, "_env_bool",
            side_effect=lambda key, default=False: values.get(key, default),
        ):
            built = master_file._optional_btst_workers(self.store, stop, self.broker)
        self.assertEqual([type(worker) for worker in built], [master_file.BTSTWorker])
        # A construction failure disables only this optional worker.
        with (
            patch.object(
                master_file, "_env_bool",
                side_effect=lambda key, default=False: values.get(key, default),
            ),
            patch.object(master_file, "BTSTWorker", side_effect=RuntimeError("boom")),
        ):
            self.assertEqual(master_file._optional_btst_workers(self.store, stop, self.broker), [])
        self.assertIn("_optional_btst_workers(", inspect.getsource(master_file.main))
        self.assertEqual(master_file.STRATEGY_ENV_PREFIX["BTST"], "BTST")
        self.assertEqual(master_file._PNL_SHEET_ROW_LABELS["BTST"], "BTST Strategy")
        self.assertFalse(self.worker.live_trading)

    # ----- 09:20 scan ----------------------------------------------------------
    def test_scan_picks_nearest_in_band_per_side_and_arms_1_5x(self):
        """The scan arms each side on the in-band premium nearest 62.5 with a 1.5x buy-stop, subscribes both to
        the feed, and runs only once per day.
        """
        with self._clock("09:19"), self._fake_fetch(self._chain({}, {})):
            self.worker._run_scan_if_due()
        self.assertEqual(self.chain_calls, [], "no scan before 09:20")

        self._scan()
        self.assertEqual(self.chain_calls, [self.EXPIRY])
        ce, pe = self.worker._sides["CE"], self.worker._sides["PE"]
        self.assertEqual(ce.state, master_file.BTST_WATCHING)
        self.assertEqual(ce.contract["strike"], 22600.0)
        self.assertEqual(ce.contract["expiry_date"], self.EXPIRY)
        self.assertAlmostEqual(ce.trigger, 96.0)
        self.assertEqual(pe.state, master_file.BTST_WATCHING)
        self.assertEqual(pe.contract["strike"], 22300.0)
        self.assertAlmostEqual(pe.trigger, 91.5)
        # Both armed contracts are on the feed so their LTPs keep refreshing.
        subscribed = {sub.security_id for sub in self.store.snapshot_option_subscriptions()}
        self.assertTrue({ce.contract["security_id"], pe.contract["security_id"]} <= subscribed)
        # Scanning is once a day.
        self._scan(at="09:21")
        self.assertEqual(self.chain_calls, [self.EXPIRY])

    def test_scan_failure_skips_the_side_for_the_day(self):
        """A failed chain read is retried only after the cache window and only until the scan deadline; a side
        with nothing in band sits the day out.
        """
        # (a) The chain read fails: retried, but never faster than the cache
        # window and never past the 09:25 deadline.
        with self._clock("09:20"), self._fake_fetch(error=RuntimeError("rate limited")):
            self.worker._run_scan_if_due()
            self.worker._run_scan_if_due()  # same instant: inside the cache window
        self.assertEqual(len(self.chain_calls), 1)
        self.assertEqual(self.worker._sides, {})
        with (
            self._clock("09:22"),
            self._fake_fetch(error=RuntimeError("still down")),
            patch.object(master_file.time, "monotonic", return_value=time.monotonic() + 60),
        ):
            self.worker._run_scan_if_due()
        self.assertEqual(len(self.chain_calls), 2)
        with (
            self._clock("09:26"),
            self._fake_fetch(self._chain({22600: 64.0}, {22300: 61.0})),
            patch.object(master_file.time, "monotonic", return_value=time.monotonic() + 120),
        ):
            self.worker._run_scan_if_due()
        self.assertEqual(len(self.chain_calls), 2, "no scan after the 09:25 deadline")
        self.assertTrue(self.worker._scan_done)
        self.assertEqual(self.worker._sides, {})

        # (b) The read succeeds but one side has nothing in band: that side is
        # out for the day, the other still arms, and nothing re-scans.
        fresh = master_file.BTSTWorker(
            store=self.store, stop_event=threading.Event(), broker=self.broker
        )
        fresh.contract_resolver = self.worker.contract_resolver
        self.worker = fresh
        self.chain_calls.clear()
        self._scan(ce={22500: 80.0, 22700: 45.0}, pe={22300: 61.0})
        self.assertNotIn("CE", self.worker._sides)
        self.assertEqual(self.worker._sides["PE"].state, master_file.BTST_WATCHING)
        self._scan(at="09:21")
        self.assertEqual(len(self.chain_calls), 1)

    def test_expiry_day_scans_next_week(self):
        """On an expiry day the scan reads NEXT week's chain, so nothing BTST buys expires overnight."""
        self.assertEqual(self.worker._scan_expiry(self.TODAY), self.EXPIRY)
        self.worker.contract_resolver.get_current_week_expiry.return_value = self.TODAY
        self.assertEqual(self.worker._scan_expiry(self.TODAY), self.NEXT_EXPIRY)
        # ...and the scan really reads that chain.
        self._scan()
        self.assertEqual(self.chain_calls, [self.NEXT_EXPIRY])
        self.assertEqual(self.worker._sides["CE"].contract["expiry_date"], self.NEXT_EXPIRY)

    def test_btst_scan_skips_a_side_whose_contract_is_held_open(self):
        """A contract already held open by a carried leg is never re-armed, so two legs cannot merge into one
        broker position.
        """
        held = self._contract_for(self.EXPIRY, 22600, "CE")
        carried = master_file._BTSTSide(
            side="CE", contract=dict(held), trigger=96.0, ref_price=64.0,
            state=master_file.BTST_OPEN, entry_fill=96.0, stop=48.0,
            opened_session=self.TODAY - timedelta(days=1),
        )
        self.worker._carried_sides.append(carried)
        self.assertTrue(self.worker._contract_is_held_open(held))
        self.assertFalse(
            self.worker._contract_is_held_open(self._contract_for(self.EXPIRY, 22300, "PE"))
        )
        self._scan()
        self.assertNotIn("CE", self.worker._sides, "a held contract is never re-armed")
        self.assertEqual(self.worker._sides["PE"].state, master_file.BTST_WATCHING)

    # ----- trigger / stop --------------------------------------------------------
    def test_trigger_buys_at_market_and_sets_the_stop_from_the_fill(self):
        """A premium below the trigger buys nothing; at/above it BUYs at market and the stop is 45% under the
        actual fill.
        """
        self._scan()
        self._set_ltp("CE", 95.0)
        with self._clock("10:00"):
            self.worker.poll_safety_checks()
        self.assertEqual(self.worker._sides["CE"].state, master_file.BTST_WATCHING)

        side = self._open_ce(fill=97.0)
        self.assertEqual(side.entry_fill, 97.0)
        self.assertAlmostEqual(side.stop, 97.0 * 0.55)  # 45% under the 97 fill
        self.assertEqual(side.opened_session, self.TODAY)
        self.assertTrue(side.position.active)
        self.assertEqual(side.position.quantity, 75 * master_file.BTST_LOTS)
        self.assertEqual(side.position.option_opening_side, "BUY")
        self.assertTrue(side.leg_id)
        self.assertRegex(side.correlation_id, r"^[A-Z0-9]{8}$")
        self.assertEqual(self.worker.entry_submit_count, 1)
        # The PE side is independent and still watching.
        self.assertEqual(self.worker._sides["PE"].state, master_file.BTST_WATCHING)
        self.assertTrue(self.worker._paper_positions_active())

    def test_btst_both_sides_get_distinct_leg_and_correlation_ids(self):
        """Each side's leg id and correlation id are unique, because the book, ledger and broker tag all key off
        them.
        """
        self._scan()
        self._set_ltp("CE", 97.0)
        self._set_ltp("PE", 92.0)
        with self._clock("10:00"):
            self.worker.poll_safety_checks()
        ce, pe = self.worker._sides["CE"], self.worker._sides["PE"]
        self.assertEqual((ce.state, pe.state), (master_file.BTST_OPEN, master_file.BTST_OPEN))
        self.assertNotEqual(ce.leg_id, pe.leg_id)
        self.assertNotEqual(ce.correlation_id, pe.correlation_id)
        self.assertEqual(
            [slot for slot, _ in self.worker._owned_open_positions()], ["ce_pos", "pe_pos"]
        )

    def test_stop_sells_and_side_never_reenters_today(self):
        """A premium above the stop does nothing; at/below it the side is sold, books its loss, and never re-
        enters that day.
        """
        side = self._open_ce(fill=97.0)
        quantity = side.position.quantity
        self._set_ltp("CE", 54.0)
        with self._clock("11:00"):
            self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_OPEN, "54 is above the 53.35 stop (45% under the 97 fill)")
        self._set_ltp("CE", 48.0)
        with self._clock("11:01"):
            self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_DONE)
        self.assertFalse(side.position.active)
        self.assertAlmostEqual(self.worker.realized_pnl, (48.0 - 97.0) * quantity)
        self.assertAlmostEqual(self.worker._today_realized_pnl, (48.0 - 97.0) * quantity)
        self.assertEqual(self.worker.completed_trades, 1)
        # A fresh breakout the same day is ignored: one entry per side per day.
        self._set_ltp("CE", 150.0)
        with self._clock("12:00"):
            self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_DONE)
        self.assertEqual(self.worker.entry_submit_count, 1)
        self.assertFalse(self.worker._paper_positions_active())

    def test_no_entry_after_last_entry_time(self):
        """Entries are accepted strictly before the last entry time (15:14 buys, 15:15 refuses), and the square-
        off stays the roster's 15:15.
        """
        # Entries are accepted strictly BEFORE the last entry time (R5).
        self._scan()
        self._set_ltp("CE", 97.0)
        with self._clock("15:14"):
            self.worker.poll_safety_checks()
        self.assertEqual(self.worker._sides["CE"].state, master_file.BTST_OPEN)
        # BTST keeps the roster's 15:15 cutoff, not one derived from the entry time.
        self.assertEqual(
            (self.worker.square_off_hour, self.worker.square_off_minute), (15, 15)
        )

        late = master_file.BTSTWorker(
            store=master_file.SharedMarketDataStore(),
            stop_event=threading.Event(), broker=self.broker,
        )
        late.contract_resolver = self.worker.contract_resolver
        self.worker, self.store = late, late.store
        self._scan()
        self._set_ltp("CE", 97.0)
        with self._clock("15:15"):
            self.worker.poll_safety_checks()
        self.assertEqual(self.worker._sides["CE"].state, master_file.BTST_DONE)
        self.assertEqual(self.worker.entry_submit_count, 0)

    def test_btst_last_entry_later_than_square_off_blocks_live(self):
        """Live is refused when BTST_LAST_ENTRY_TIME is later than the square-off or the config was rejected;
        paper is unaffected.
        """
        def btst_errors():
            """The BTST-related live config errors for the worker under test."""
            return [
                error for error in master_file._live_config_errors(self.worker, "BTST")
                if "BTST" in error
            ]

        self.assertEqual(btst_errors(), [])
        late = master_file.BTST_CONFIG.__class__(last_entry_minute=15 * 60 + 20)
        with patch.object(master_file, "BTST_CONFIG", late):
            self.assertTrue(any("BTST_LAST_ENTRY_TIME" in error for error in btst_errors()))
        with patch.object(master_file, "BTST_CONFIG_ERROR", "BTST_SCAN_TIME='x' is bad"):
            self.assertTrue(any("BTST configuration was rejected" in e for e in btst_errors()))

    def test_btst_stop_never_fires_on_a_stale_price(self):
        """A stale cached price never triggers the stop; only a fresh tick at the same price does."""
        side = self._open_ce(fill=97.0)
        self._set_ltp("CE", 40.0)
        snapshot = self.store._ltp_snapshots[(self.SEG, int(side.contract["security_id"]))]
        snapshot.fetched_at -= timedelta(seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30)
        with self._clock("11:00"):
            self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_OPEN, "a stale print decides nothing")
        self._set_ltp("CE", 40.0)  # a fresh tick at the same price does
        with self._clock("11:01"):
            self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_DONE)

    def test_btst_restart_restores_pnl_into_todays_budget(self):
        """A restart that restores realised P&L must not hand BTST a fresh budget."""
        self.worker.max_loss = 1000.0
        state = {
            "schema_version": master_file.SESSION_STATE_SCHEMA_VERSION,
            "session_date": datetime.now(master_file.IST_TIMEZONE).date().isoformat(),
            "strategies": {"BTST": {"recorded_pnl": -1200.0, "recorded_trades": 1}},
        }
        self.assertEqual(master_file._restore_session_bookkeeping([self.worker], state), 1)
        self.assertAlmostEqual(self.worker.realized_pnl, -1200.0)
        self.assertAlmostEqual(self.worker._today_realized_pnl, -1200.0)
        with self._clock("10:00"):
            breached, total, _open = self.worker.is_max_loss_breached()
        self.assertTrue(breached)
        self.assertAlmostEqual(total, -1200.0)

    # ----- max loss ------------------------------------------------------------
    def test_max_loss_sells_todays_legs_only(self):
        """Max loss counts only today's legs: a carried leg's big loss is excluded, a breach sells today's legs,
        latches, and blocks new entries.
        """
        self.worker.max_loss = 1000.0
        side = self._open_ce(fill=97.0)
        quantity = side.position.quantity
        # A carried leg from yesterday, deep in loss: it must not count.
        carried_contract = self._contract_for(self.EXPIRY, 22650, "CE")
        carried = master_file._BTSTSide(
            side="CE", contract=carried_contract, trigger=90.0, ref_price=60.0,
            state=master_file.BTST_OPEN, entry_fill=90.0, stop=10.0,
            opened_session=self.TODAY - timedelta(days=1),
        )
        carried.position = master_file.PaperPosition(
            active=True, direction="CE", symbol=carried_contract["trading_symbol"],
            quantity=quantity, entry_trade_price=90.0,
            option_security_id=carried_contract["security_id"],
            option_exchange_segment=self.SEG, option_right="CE",
            option_strike=22650.0, option_expiry=self.EXPIRY, option_lot_size=75,
        )
        self.worker._carried_sides.append(carried)
        self.store.update_ltp_map({(self.SEG, carried_contract["security_id"]): 20.0})
        self._set_ltp("CE", 96.0)
        with self._clock("11:00"):
            breached, _total, _open = self.worker.is_max_loss_breached()
        self.assertFalse(breached, "the carried leg's loss is not today's budget")

        # Today's CE drops enough to breach on its own.
        self._set_ltp("CE", 80.0)  # (80 - 97) * 75 = -1275 <= -1000
        with self._clock("11:01"):
            breached, total, open_pnl = self.worker.is_max_loss_breached()
            self.assertTrue(breached)
            self.assertAlmostEqual(open_pnl, (80.0 - 97.0) * quantity)
            self.worker.handle_max_loss_and_stop(total, open_pnl)
        self.assertEqual(side.state, master_file.BTST_DONE)
        self.assertEqual(carried.state, master_file.BTST_OPEN)
        self.assertTrue(carried.position.active)
        # The thread keeps running (carried legs still need it) ...
        self.assertIs(self.worker.lifecycle.snapshot().state, master_file.LifecycleState.RUNNING)
        # ... the breach is latched so the loop reaches its other checks ...
        with self._clock("11:02"):
            self.assertFalse(self.worker.is_max_loss_breached()[0])
        # ... and no new entry happens today, even on a PE breakout.
        self._set_ltp("PE", 120.0)
        with self._clock("11:03"):
            self.worker.poll_safety_checks()
        self.assertNotEqual(self.worker._sides["PE"].state, master_file.BTST_OPEN)
        self.assertEqual(self.worker.entry_submit_count, 1)
        # That 11:03 poll is past 09:25, so the carried leg goes by its OWN
        # next-day rule -- into the carried bucket, never today's budget.
        self.assertEqual(carried.state, master_file.BTST_DONE)
        self.assertAlmostEqual(self.worker._carried_realized_pnl, (20.0 - 90.0) * quantity)
        self.assertAlmostEqual(self.worker._today_realized_pnl, (80.0 - 97.0) * quantity)

    # ----- live order path -------------------------------------------------------
    def test_btst_live_orders_use_normal_product_through_the_ledger(self):
        """Live BTST orders carry the NORMAL product both ways, book the broker's real fill, and leave the
        ledger empty once the leg is closed.
        """
        class ProductRecordingFake(_FakeShoonya):
            """Fake Shoonya broker that fills at scripted prices and records the product of each order."""
            def __init__(self):
                """Script the two fills (entry 98, exit 47) and start with no recorded products."""
                super().__init__(fill_prices=[98.0, 47.0])
                self.products = []

            def place_market_order(self, symbol, side, quantity, **kwargs):
                """Record the product, then place the order as the plain fake would."""
                self.products.append(kwargs.get("product_type"))
                return super().place_market_order(
                    symbol, side, quantity, order_tag=kwargs.get("order_tag", "")
                )

        self._scan()
        self.worker.live_trading = True
        self._set_ltp("CE", 97.0)
        fake = ProductRecordingFake()
        with patch.object(master_file, "execution_client", fake):
            with self._clock("10:00"):
                self.worker.poll_safety_checks()
            side = self.worker._sides["CE"]
            self.assertEqual(side.state, master_file.BTST_OPEN)
            self.assertEqual(side.entry_fill, 98.0, "the broker fill, not the mark")
            self.assertAlmostEqual(side.stop, 98.0 * 0.55)  # 45% under the 98 fill
            self.assertIsNotNone(side.position.live_leg)
            self._set_ltp("CE", 48.0)
            with self._clock("10:30"):
                self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_DONE)
        self.assertEqual([call[1] for call in fake.calls], ["BUY", "SELL"])
        self.assertEqual(set(fake.products), {"NORMAL"})
        self.assertEqual(self.store.execution_ledger.active_states(), ())

    # ----- failure outcomes of the live order path ----------------------------
    class _ScriptedBroker(_FakeShoonya):
        """A fake broker whose per-order outcome is scripted by a callable."""

        def __init__(self, outcome):
            """Remember the callable that decides each order's outcome."""
            super().__init__()
            self._outcome = outcome
            self.status_queries = []
            self.status_result = None

        def place_market_order(self, symbol, side, quantity, **kwargs):
            """Record the order, ask the script for its outcome, and return it as an OrderResult."""
            self.calls.append((symbol, side, quantity))
            self.order_tags.append(kwargs.get("order_tag", ""))
            filled, status, broker_state = self._outcome(side, quantity)
            return OrderResult(
                order_id=f"BTST-{len(self.calls)}",
                requested_quantity=quantity,
                filled_quantity=filled,
                remaining_quantity=quantity - filled,
                status=status,
                broker_state=broker_state,
                reason="scripted BTST outcome",
            )

        def get_order_status(self, order_id, *, requested_quantity):
            """Record the status query and answer it (default: still PENDING/UNKNOWN) unless a test supplied
            ``status_result``.
            """
            self.status_queries.append(order_id)
            if self.status_result is not None:
                return self.status_result(order_id, requested_quantity)
            return OrderResult(
                order_id=order_id,
                requested_quantity=requested_quantity,
                filled_quantity=0,
                remaining_quantity=requested_quantity,
                status=OrderStatus.UNKNOWN,
                broker_state="PENDING",
                reason="still unknown",
            )

    def _events(self):
        """Capture every published trade event into a list the test can inspect."""
        events: list[dict] = []
        self.worker.publish_trade_event = lambda event: events.append(event)
        return events

    def test_btst_indeterminate_entry_goes_to_the_orphan_sweep(self):
        """An indeterminate live entry is never booked, goes to the orphan sweep, retires the side, and is never
        bought a second time.
        """
        def outcome(side, quantity):
            """Entry: a 20-lot partial that is still open (indeterminate)."""
            return 20, OrderStatus.PARTIAL, "OPEN"  # non-terminal partial

        self._scan()
        self.worker.live_trading = True
        self._set_ltp("CE", 97.0)
        fake = self._ScriptedBroker(outcome)
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
            self._clock("10:00"),
        ):
            self.worker.poll_safety_checks()
            side = self.worker._sides["CE"]
            self.assertEqual(side.state, master_file.BTST_DONE)
            self.assertFalse(side.position.active, "never booked as a fill")
            self.assertEqual(self.worker.entry_submit_count, 0)
            self.assertEqual(len(self.worker._orphan_live_legs), 1)
            # The feed leg stays subscribed so the orphan can still be marked.
            subscribed = {sub.security_id for sub in self.store.snapshot_option_subscriptions()}
            self.assertIn(side.contract["security_id"], subscribed)
            # A later breakout never buys the side a second time.
            self._set_ltp("CE", 130.0)
            self.worker.poll_safety_checks()
        self.assertEqual([call[1] for call in fake.calls], ["BUY"])

    def test_btst_unconfirmed_exit_stays_open_and_retries_only_the_remainder(self):
        """An exit the broker did not fully confirm leaves the side OPEN (EXIT_FAILED) and the retry sells only
        the unsold remainder.
        """
        def outcome(side, quantity):
            """Buy fills fully; the first sell fills 20 and cancels the rest; later sells fill fully."""
            if side == "BUY":
                return quantity, OrderStatus.FILLED, "COMPLETE"
            if len(fake.calls) == 2:  # first SELL: 20 filled, rest cancelled
                return 20, OrderStatus.PARTIAL, "CANCELLED"
            return quantity, OrderStatus.FILLED, "COMPLETE"

        self._scan()
        self.worker.live_trading = True
        events = self._events()
        self._set_ltp("CE", 97.0)
        fake = self._ScriptedBroker(outcome)
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            with self._clock("10:00"):
                self.worker.poll_safety_checks()
            side = self.worker._sides["CE"]
            quantity = side.position.quantity
            self._set_ltp("CE", 40.0)
            with self._clock("10:30"):
                self.worker.poll_safety_checks()
            self.assertEqual(side.state, master_file.BTST_OPEN)
            self.assertTrue(side.position.active)
            self.assertIn("EXIT_FAILED", [event["action"] for event in events])
            self._set_ltp("CE", 40.0)
            with self._clock("10:31"):
                self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_DONE)
        self.assertEqual(
            [(call[1], call[2]) for call in fake.calls],
            [("BUY", quantity), ("SELL", quantity), ("SELL", quantity - 20)],
        )
        self.assertEqual(self.store.execution_ledger.active_states(), ())

    def test_btst_max_loss_with_unconfirmed_exit_never_resends_full_quantity(self):
        """After a max-loss breach with an unconfirmed sell, later polls only query that order and never resend
        the full quantity.
        """
        def outcome(side, quantity):
            """Buy fills fully; every sell stays UNKNOWN/PENDING."""
            if side == "BUY":
                return quantity, OrderStatus.FILLED, "COMPLETE"
            return 0, OrderStatus.UNKNOWN, "PENDING"  # the SELL's fate is unknown

        self.worker.max_loss = 1000.0
        self._scan()
        self.worker.live_trading = True
        self._set_ltp("CE", 97.0)
        fake = self._ScriptedBroker(outcome)
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            with self._clock("10:00"):
                self.worker.poll_safety_checks()
            side = self.worker._sides["CE"]
            quantity = side.position.quantity
            self._set_ltp("CE", 70.0)  # (70-97)*75 breaches, but above the 48.5 stop
            with self._clock("10:30"):
                breached, total, open_pnl = self.worker.is_max_loss_breached()
                self.assertTrue(breached)
                self.worker.handle_max_loss_and_stop(total, open_pnl)
            self.assertEqual(side.state, master_file.BTST_OPEN)
            for minute in ("10:31", "10:32", "10:33"):
                self._set_ltp("CE", 70.0)
                with self._clock(minute):
                    self.worker.poll_safety_checks()
            self.assertEqual([call[1] for call in fake.calls], ["BUY", "SELL"])
            self.assertTrue(fake.status_queries, "the open SELL is polled, not resent")
            self.assertEqual(side.state, master_file.BTST_OPEN)

            # The broker finally confirms the original SELL: booked, no new order.
            fake.status_result = lambda order_id, requested: OrderResult(
                order_id=order_id, requested_quantity=requested,
                filled_quantity=requested, remaining_quantity=0,
                status=OrderStatus.FILLED, broker_state="COMPLETE", reason="done",
            )
            self._set_ltp("CE", 70.0)
            with self._clock("10:34"):
                self.worker.poll_safety_checks()
        self.assertEqual(side.state, master_file.BTST_DONE)
        self.assertEqual([(c[1], c[2]) for c in fake.calls], [("BUY", quantity), ("SELL", quantity)])

    def test_btst_stop_and_max_loss_retry_send_one_sell_per_poll(self):
        """When the stop and the max-loss latch both want the same side sold, only one sell goes out per poll.
        """
        def outcome(side, quantity):
            """Buy fills fully; sells stay UNKNOWN/PENDING."""
            if side == "BUY":
                return quantity, OrderStatus.FILLED, "COMPLETE"
            return 0, OrderStatus.REJECTED, "REJECTED"

        self._scan()
        self.worker.live_trading = True
        self._set_ltp("CE", 97.0)
        fake = self._ScriptedBroker(outcome)
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            with self._clock("10:00"):
                self.worker.poll_safety_checks()
            self.worker._max_loss_latched = True
            self._set_ltp("CE", 40.0)  # also below the stop
            with self._clock("10:30"):
                self.worker.poll_safety_checks()
        self.assertEqual([call[1] for call in fake.calls], ["BUY", "SELL"])

    # ===== overnight carry, the book, restore and the next-morning exit =========
    YESTERDAY = date(2026, 12, 7)

    def _notices(self):
        """Capture BTST's off-the-books notices (they go straight to the queue)."""
        self.worker.trade_event_queue = master_file.queue.Queue()

        def drain():
            """Pull every notice currently waiting on the trade-event queue and return them as a list."""
            out = []
            event_queue = self.worker.trade_event_queue
            while not event_queue.empty():
                out.append(event_queue.get_nowait())
            return out

        return drain

    def _book_leg(self, **overrides):
        """Build a one-lot PAPER CE CarriedLeg entered YESTERDAY (fill 96, stop 48); keyword overrides change
        single fields.
        """
        base = {
            "leg_id": "BTST-20261207-CE-AAAA1111", "side": "CE", "mode": "PAPER",
            "broker": str(master_file.LIVE_BROKER), "broker_symbol": "NIFTY-22600-CE",
            "security_id": 122600, "exchange_segment": self.SEG, "expiry": self.EXPIRY,
            "strike": 22600, "quantity": 75, "product": "NRML", "entry_fill": 96.0,
            "entry_session": self.YESTERDAY, "entry_time": "2026-12-07T14:00:00",
            "stop": 48.0, "correlation_id": "AAAA1111", "role": "C", "owner_id": "OWNER001",
        }
        base.update(overrides)
        return master_file.CarriedLeg(**base)

    def _write_book(self, legs, day=None):
        """Write ``legs`` (and an optional day record) into the test's overnight book file."""
        master_file.OvernightBook(self.book_path, broker="TEST").save(legs, day=day)

    def _load_book(self):
        """Read the overnight book back from disk, treating YESTERDAY as the previous session."""
        from Dependencies.overnight_book import load_overnight_book

        return load_overnight_book(self.book_path, previous_session=self.YESTERDAY)

    def _restart(self):
        """A brand-new worker on a brand-new store, as after a process restart."""
        self.store = master_file.SharedMarketDataStore()
        fresh = master_file.BTSTWorker(
            store=self.store, stop_event=threading.Event(), broker=self.broker
        )
        fresh.contract_resolver = self.worker.contract_resolver
        self.worker = fresh
        return fresh

    def _restore(self, live_confirmed=None, at="09:15"):
        """Restore the worker from the book on disk at ``at`` (``live_confirmed`` = the broker's confirmed
        quantities, None when not live).
        """
        with self._clock(at):
            return self.worker.restore_carried_legs(
                self._load_book(), live_confirmed=live_confirmed
            )

    def _carried_ltp(self, price, security_id=122600):
        """Push a fresh LTP for a carried leg's contract."""
        self.store.update_ltp_map({(self.SEG, security_id): price})

    def _poll(self, at):
        """Run one poll of the safety cycle at the given IST time with an empty option chain."""
        with self._clock(at), self._fake_fetch(self._chain({}, {})):
            self.worker.poll_safety_checks()

    def test_square_off_carries_and_writes_book_without_selling(self):
        """At the 15:15 square-off a PAPER leg is carried (not sold), the book already holds it from the entry,
        the armed PE buy-stop is cancelled, and the BTST_CARRYING notice stays off the trade books.
        """
        from Dependencies.session_state import PNL_BEARING_ACTIONS

        drain = self._notices()
        events = self._events()
        side = self._open_ce(fill=97.0)
        # The book is written on the entry fill itself, not only at the close.
        book = self._load_book()
        self.assertEqual([leg.leg_id for leg in book.legs], [side.leg_id])
        self.assertEqual(book.legs[0].mode, "PAPER")
        self.assertEqual(book.legs[0].entry_fill, 97.0)
        self.assertAlmostEqual(book.legs[0].stop, 97.0 * 0.55)  # 45% under the 97 fill
        self.assertEqual(book.day.sides_done, ("CE",))

        self._set_ltp("CE", 101.0)
        with self._clock("15:15"):
            self.worker.handle_square_off_and_stop()
        self.assertIs(self.worker.lifecycle.snapshot().state, master_file.LifecycleState.STOPPED)
        self.assertEqual(side.state, master_file.BTST_OPEN, "carried, not sold")
        self.assertTrue(side.position.active)
        self.assertNotIn("EXIT", [event["action"] for event in events])
        self.assertEqual(self.worker._sides["PE"].state, master_file.BTST_DONE, "buy-stop cancelled")
        self.assertEqual([leg.leg_id for leg in self._load_book().legs], [side.leg_id])
        carrying = [n for n in drain() if n["action"] == "BTST_CARRYING"]
        self.assertEqual(len(carrying), 1)
        self.assertEqual(carrying[0]["leg_count"], 1)
        self.assertEqual(carrying[0]["legs"][0]["mark"], 101.0)
        # Off the trade books: never through publish_trade_event, never P&L.
        self.assertNotIn("BTST_CARRYING", [event["action"] for event in events])
        notices = {"BTST_CARRYING", "BTST_RESTORED", "BTST_BOOK_SAVE_FAILED"}
        self.assertTrue(notices <= master_file.dashboard_snapshot.NOTICE_ACTIONS)
        self.assertFalse(notices & PNL_BEARING_ACTIONS)

    def test_keyboard_interrupt_carries(self):
        """Only the listed shutdown reasons carry (Ctrl+C included); MAX_LOSS_BREACH and any unknown reason
        flatten, and a Ctrl+C leaves the leg open in the book.
        """
        for reason in (
            "TIME_CUTOFF", "STOP_EVENT", "KEYBOARD_INTERRUPT",
            "SUPERVISOR_EXCEPTION", "MARKET_DATA_UNHEALTHY",
        ):
            self.assertTrue(self.worker._carries_on_shutdown(reason), reason)
        for reason in ("MAX_LOSS_BREACH", "SOMETHING_NEW", ""):
            self.assertFalse(self.worker._carries_on_shutdown(reason), reason)

        events = self._events()
        side = self._open_ce()
        with self._clock("11:00"):
            self.worker.request_worker_shutdown("KEYBOARD_INTERRUPT")
            self.worker._advance_shutdown_lifecycle()
        self.assertIs(self.worker.lifecycle.snapshot().state, master_file.LifecycleState.STOPPED)
        self.assertEqual(side.state, master_file.BTST_OPEN)
        self.assertNotIn("EXIT", [event["action"] for event in events])
        self.assertEqual([leg.leg_id for leg in self._load_book().legs], [side.leg_id])

    def test_restart_before_0925_restores_and_exits_at_0925(self):
        """After a restart a carried leg is restored, held through 09:24, and sold at 09:25 with its P&L booked
        in the carried bucket and the book emptied.
        """
        self._write_book([self._book_leg()])
        self._restart()
        drain = self._notices()
        events = self._events()
        self.assertEqual(self._restore(at="09:21"), 1)
        restored = [n for n in drain() if n["action"] == "BTST_RESTORED"]
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0]["leg_count"], 1)
        [carried] = self.worker._carried_sides
        self.assertEqual(carried.state, master_file.BTST_OPEN)
        self.assertEqual((carried.entry_fill, carried.stop), (96.0, 48.0))
        self.assertEqual(carried.position.entry_trade_price, 96.0)
        self.assertEqual(carried.opened_session, self.YESTERDAY)
        subscribed = {sub.security_id for sub in self.store.snapshot_option_subscriptions()}
        self.assertIn(122600, subscribed)

        for minute in ("09:22", "09:24"):
            self._carried_ltp(70.0)
            self._poll(minute)
            self.assertEqual(carried.state, master_file.BTST_OPEN, minute)
        self._carried_ltp(70.0)
        self._poll("09:25")
        self.assertEqual(carried.state, master_file.BTST_DONE)
        exits = [event for event in events if event["action"] == "EXIT"]
        self.assertEqual(len(exits), 1)
        self.assertEqual(exits[0]["reason"], "NEXT_DAY_0925")
        self.assertAlmostEqual(exits[0]["pnl"], (70.0 - 96.0) * 75)
        self.assertAlmostEqual(self.worker.realized_pnl, (70.0 - 96.0) * 75)
        self.assertAlmostEqual(self.worker._carried_realized_pnl, (70.0 - 96.0) * 75)
        self.assertAlmostEqual(self.worker._today_realized_pnl, 0.0)
        self.assertEqual(self._load_book().legs, ())

    def test_carried_stop_fires_from_0915(self):
        """A carried leg's 45% stop is live from 09:15 (not 09:25), using the book's stop level."""
        self._write_book([self._book_leg()])
        self._restart()
        events = self._events()
        self._restore()
        [carried] = self.worker._carried_sides
        self._carried_ltp(49.0)
        self._poll("09:15")
        self.assertEqual(carried.state, master_file.BTST_OPEN, "49 is above the 48 stop")
        self._carried_ltp(47.5)
        self._poll("09:15")
        self.assertEqual(carried.state, master_file.BTST_DONE)
        [exit_event] = [event for event in events if event["action"] == "EXIT"]
        self.assertEqual(exit_event["reason"], "STOP")
        self.assertAlmostEqual(exit_event["pnl"], (47.5 - 96.0) * 75)

    def test_expired_or_expiring_carried_leg_exits_at_first_poll(self):
        """A carried leg whose contract already expired is sold at the first poll; one expiring today waits for
        the 09:25 exit (it trades until 15:30).
        """
        legs = [
            self._book_leg(expiry=self.TODAY),
            self._book_leg(
                leg_id="BTST-20261207-PE-BBBB2222", side="PE", broker_symbol="NIFTY-22300-PE",
                security_id=222300, strike=22300, expiry=self.YESTERDAY,
                correlation_id="BBBB2222", role="P",
            ),
        ]
        self._write_book(legs)
        self._restart()
        events = self._events()
        self.assertEqual(self._restore(), 2)
        self._carried_ltp(80.0)  # the expiring CE has a price; the expired PE has none
        self._poll("09:15")
        # Only the already-EXPIRED PE leaves at the open; the CE expiring today
        # still trades until 15:30, so it waits for the rule's 09:25 exit.
        self.assertEqual(
            [side.state for side in self.worker._carried_sides],
            [master_file.BTST_OPEN, master_file.BTST_DONE],
        )
        exits = [event for event in events if event["action"] == "EXIT"]
        self.assertEqual([(e["direction"], e["reason"]) for e in exits], [("PE", "EXPIRY_DAY")])
        self._poll("09:25")
        self.assertEqual(
            [side.state for side in self.worker._carried_sides],
            [master_file.BTST_DONE, master_file.BTST_DONE],
        )
        exits = [event for event in events if event["action"] == "EXIT"]
        self.assertEqual(
            [(e["direction"], e["reason"]) for e in exits],
            [("PE", "EXPIRY_DAY"), ("CE", str(master_file.BTST_LOGIC.EXIT_NEXT_DAY))],
        )
        self.assertEqual(self._load_book().legs, ())

    def test_carried_pnl_excluded_from_todays_max_loss(self):
        """A carried leg's gap-down loss never counts against today's max loss, but after a crash the restored
        day record may only tighten that budget, never loosen it.
        """
        self._write_book([self._book_leg()])
        self._restart()
        self.worker.max_loss = 1000.0
        events = self._events()
        self._restore()
        self._carried_ltp(20.0)  # gap-down far below the 48 stop: (20 - 96) * 75 = -5700
        self._poll("09:16")
        [exit_event] = [event for event in events if event["action"] == "EXIT"]
        self.assertAlmostEqual(exit_event["pnl"], -5700.0)
        self.assertAlmostEqual(self.worker.realized_pnl, -5700.0)
        self.assertAlmostEqual(self.worker._carried_realized_pnl, -5700.0)
        self.assertAlmostEqual(self.worker._today_realized_pnl, 0.0)
        with self._clock("09:17"):
            self.assertFalse(self.worker.is_max_loss_breached()[0])

        # A crash after that exit. The day record may only TIGHTEN the budget:
        # * session state did NOT restore realized_pnl -> nothing to charge;
        # * session state DID restore it -> the carried loss stays charged
        #   (the cautious choice: a hand-editable record cannot excuse it).
        for session_state_restored, expected in ((False, 0.0), (True, -5700.0)):
            with self.subTest(session_state_restored=session_state_restored):
                self._restart()
                self.worker.max_loss = 1000.0
                if session_state_restored:
                    self.worker.realized_pnl = -5700.0
                self.assertEqual(self._restore(at="09:30"), 0)
                self.assertAlmostEqual(self.worker._carried_realized_pnl, -5700.0)
                self.assertAlmostEqual(self.worker._today_realized_pnl, expected)
                with self._clock("09:31"):
                    self.assertEqual(
                        self.worker.is_max_loss_breached()[0], session_state_restored
                    )

    def test_crash_resume_skips_btst(self):
        """Crash-resume from session state skips BTST (its book is the only restore path), so a leg is never
        restored twice.
        """
        record = {"position_type": "PaperPosition"}
        with (
            patch.object(master_file, "resumable_open_positions", return_value={"BTST": record}),
            self.assertLogs(master_file.logger, level="INFO") as logs,
        ):
            restored = master_file._resume_open_positions([self.worker], {"strategies": {}})
        self.assertEqual(restored, 0)
        self.assertFalse(self.worker.pos.active)
        self.assertFalse(self.worker._carried_sides)
        self.assertEqual(sum("overnight book" in line for line in logs.output), 1)

    def test_book_save_failure_falls_back_to_flatten(self):
        """If the book cannot be saved at the cutoff, the carry is refused and the leg is SOLD (never hold a leg
        nothing remembers), with a save-failed alert.
        """
        events = self._events()
        drain = self._notices()
        side = self._open_ce()
        self._set_ltp("CE", 90.0)
        with (
            patch.object(self.worker._book, "save", side_effect=OSError("disk full")),
            self._clock("15:15"),
        ):
            self.assertFalse(self.worker._prepare_carry("TIME_CUTOFF"))
            self.worker.handle_square_off_and_stop()
        self.assertEqual(side.state, master_file.BTST_DONE, "an unrecorded leg is sold")
        [exit_event] = [event for event in events if event["action"] == "EXIT"]
        self.assertEqual(exit_event["reason"], "TIME_CUTOFF")
        self.assertIs(self.worker.lifecycle.snapshot().state, master_file.LifecycleState.STOPPED)
        self.assertIn("BTST_BOOK_SAVE_FAILED", [n["action"] for n in drain()])

    def test_btst_live_leg_joins_carried_ids_only_after_a_saved_book(self):
        """A LIVE leg's ledger id joins the carried-ids set only after a save that holds it succeeds, is
        replaced not mutated, and leaves again once the leg is sold.
        """
        self._scan()
        self.worker.live_trading = True
        drain = self._notices()
        before = self.store.carried_exposure_ids
        fake = _FakeShoonya(fill_prices=[98.0, 93.0, 40.0])
        with patch.object(master_file, "execution_client", fake):
            self._set_ltp("CE", 97.0)
            with (
                patch.object(self.worker._book, "save", side_effect=OSError("disk full")),
                self._clock("10:00"),
            ):
                self.worker.poll_safety_checks()
            ce = self.worker._sides["CE"]
            self.assertEqual(ce.state, master_file.BTST_OPEN)
            self.assertIsNotNone(ce.position.live_leg)
            self.assertEqual(self.store.carried_exposure_ids, set(), "never before a saved book")
            self.assertIn("BTST_BOOK_SAVE_FAILED", [n["action"] for n in drain()])

            # The PE entry's save succeeds and writes BOTH open legs.
            self._set_ltp("CE", 97.0)
            self._set_ltp("PE", 92.0)
            with self._clock("10:05"):
                self.worker.poll_safety_checks()
            pe = self.worker._sides["PE"]
            self.assertEqual(pe.state, master_file.BTST_OPEN)
            ids = self.store.carried_exposure_ids
            self.assertEqual(
                ids, {ce.position.live_leg.exposure_id, pe.position.live_leg.exposure_id}
            )
            self.assertIsNot(ids, before, "replaced, never mutated in place")
            book = self._load_book()
            self.assertEqual({leg.mode for leg in book.legs}, {"LIVE"})
            self.assertEqual(
                {leg.broker_symbol for leg in book.legs},
                {ce.position.live_leg.spec.symbol, pe.position.live_leg.spec.symbol},
            )

            # A confirmed exit takes the id out of the set and the leg out of the book.
            self._set_ltp("CE", 40.0)
            self._set_ltp("PE", 92.0)
            with self._clock("10:30"):
                self.worker.poll_safety_checks()
        self.assertEqual(ce.state, master_file.BTST_DONE)
        self.assertEqual(self.store.carried_exposure_ids, {pe.position.live_leg.exposure_id})
        self.assertEqual([leg.leg_id for leg in self._load_book().legs], [pe.leg_id])

    def test_btst_restore_adopts_only_broker_confirmed_live_legs(self):
        """Restore adopts only LIVE legs the broker confirms at the booked size; unconfirmed/foreign legs stay
        in the book unmanaged, a gone leg is dropped with an alert, and the 09:25 sell books P&L from the
        book's fill.
        """
        live = {"mode": "LIVE", "broker": str(master_file.LIVE_BROKER)}
        leg_a = self._book_leg(**live, broker_symbol="BRK-22600-CE")
        leg_b = self._book_leg(
            **live, leg_id="L-B", side="PE", broker_symbol="BRK-22300-PE",
            security_id=222300, strike=22300, correlation_id="BBBB2222", role="P",
        )
        leg_c = self._book_leg(
            **live, leg_id="L-C", broker_symbol="BRK-22700-CE",
            security_id=122700, strike=22700, correlation_id="CCCC3333",
        )
        foreign = self._book_leg(
            mode="LIVE", broker="SOME_OTHER_BROKER", leg_id="L-F", broker_symbol="OTH-1",
            security_id=122800, strike=22800, correlation_id="FFFF4444",
        )
        self._write_book([leg_a, leg_b, leg_c, foreign])
        everything = {leg_a.leg_id, "L-B", "L-C", "L-F"}

        # (1) No broker confirmation (BTST not live this session): nothing live
        # is restored, and nothing is dropped from the book either.
        self._restart()
        self.assertEqual(self._restore(live_confirmed=None), 0)
        self.assertEqual(self.worker._carried_sides, [])
        self.assertEqual({leg.leg_id for leg in self._load_book().legs}, everything)
        self.assertEqual(self.store.carried_exposure_ids, set())

        # (2) The broker confirms A exactly, holds C at another quantity, and
        # no longer holds B at all.
        self._restart()
        self.worker.live_trading = True
        drain = self._notices()
        confirmed = {"BRK-22600-CE": 75, "BRK-22700-CE": 50}
        self.assertEqual(self._restore(live_confirmed=confirmed), 1)
        [carried] = self.worker._carried_sides
        state = carried.position.live_leg
        self.assertIsNotNone(state)
        self.assertEqual(state.spec.symbol, "BRK-22600-CE")
        self.assertEqual(state.confirmed_live_quantity, 75)
        self.assertEqual(self.store.carried_exposure_ids, {state.exposure_id})
        self.assertEqual(
            {leg.leg_id for leg in self._load_book().legs}, {leg_a.leg_id, "L-C", "L-F"}
        )
        notices = drain()
        self.assertIn("BTST_RESTORED", [n["action"] for n in notices])
        self.assertTrue(
            any("L-B" in str(n) and "closed outside the runner" in str(n) for n in notices)
        )

        # (3) 09:25 sells it at the broker; the P&L uses the BOOK's entry fill.
        events = self._events()
        fake = _FakeShoonya(fill_prices=[70.0])
        self._carried_ltp(71.0)
        with patch.object(master_file, "execution_client", fake):
            self._poll("09:25")
        self.assertEqual([(call[1], call[2]) for call in fake.calls], [("SELL", 75)])
        self.assertEqual(carried.state, master_file.BTST_DONE)
        [exit_event] = [event for event in events if event["action"] == "EXIT"]
        self.assertAlmostEqual(exit_event["pnl"], (70.0 - 96.0) * 75)
        self.assertEqual(self.store.execution_ledger.active_states(), ())
        self.assertEqual(self.store.carried_exposure_ids, set())
        self.assertEqual({leg.leg_id for leg in self._load_book().legs}, {"L-C", "L-F"})

    def test_btst_once_a_day_survives_a_restart(self):
        """After a restart mid-day the open side returns to today's slot (it counts for max loss) and a side
        that already traded is never re-armed.
        """
        self._scan()
        self._set_ltp("CE", 97.0)
        self._set_ltp("PE", 92.0)
        with self._clock("09:21"):
            self.worker.poll_safety_checks()
        self._set_ltp("CE", 40.0)  # CE stops out; PE stays open
        self._set_ltp("PE", 92.0)
        with self._clock("09:22"):
            self.worker.poll_safety_checks()
        self.assertEqual(self.worker._sides["CE"].state, master_file.BTST_DONE)
        pe_leg_id = self.worker._sides["PE"].leg_id

        self._restart()
        self.assertEqual(self._restore(at="09:23"), 1)
        pe = self.worker._sides["PE"]
        self.assertEqual((pe.state, pe.leg_id), (master_file.BTST_OPEN, pe_leg_id))
        self.assertEqual(pe.opened_session, self.TODAY)
        self.assertEqual(self.worker._todays_open_sides(), [pe], "today's leg counts for max loss")
        self._scan(at="09:23")
        self.assertNotIn("CE", self.worker._sides, "a side that traded today never re-arms")
        self.assertIs(self.worker._sides["PE"], pe)

    def test_btst_feed_hold_alert_names_the_carried_legs(self):
        """A dead feed with a carried LIVE leg publishes ONE MARKET_DATA_HOLD_CARRIED alert naming the leg (once
        per episode), not a square-off.
        """
        self._write_book([self._book_leg(mode="LIVE", broker_symbol="BRK-22600-CE")])
        self._restart()
        self.worker.live_trading = True
        self._restore(live_confirmed={"BRK-22600-CE": 75})
        events = self._events()
        health = SimpleNamespace(
            monitoring=True, entry_allowed=False, liquidation_required=True,
            reasons=("feed stale",), unhealthy_seconds=31.0, healthy_streak=0,
        )
        with (
            patch.object(self.store.market_data_health, "snapshot", return_value=health),
            self._clock("09:20"),
        ):
            self.assertTrue(self.worker._handle_market_data_health())
            self.assertTrue(self.worker._handle_market_data_health())
        holds = [event for event in events if event["action"] == "MARKET_DATA_HOLD_CARRIED"]
        self.assertEqual(len(holds), 1, "once per episode")
        self.assertEqual([leg["symbol"] for leg in holds[0]["legs"]], ["BRK-22600-CE"])
        self.assertEqual(self.worker._carried_sides[0].state, master_file.BTST_OPEN)

    def test_published_eod_cleanup_keeps_the_overnight_book(self):
        """End-of-day cleanup of a published session deletes the session state but never the overnight book or
        its recovery archives, which are the only record of carried legs.
        """
        folder = self.book_path.parent
        self._write_book([self._book_leg()])
        archive = folder / "btst_overnight_book.20261207T151500000000.recovery.json"
        archive.write_text("{}", encoding="utf-8")
        state = master_file.SessionStateStore(
            folder / "session_state.json", session_date=self.TODAY, log=master_file.logger
        )
        state.record_trade_event({"action": "EXIT", "strategy": "BTST", "pnl": 1.0})
        master_file._remove_published_session_state(
            state,
            master_file.SessionFinalizationOutcome(finalized=True, results_published=True),
            natural_eod=True,
        )
        self.assertFalse((folder / "session_state.json").exists())
        self.assertTrue(self.book_path.is_file())
        self.assertTrue(archive.is_file())
        self.assertEqual(len(self._load_book().legs), 1)

    def test_btst_save_before_any_restore_keeps_the_existing_book_legs(self):
        """A save made before any restore keeps the book's existing legs (unmanaged, with a BTST_LEGS_UNMANAGED
        alert) instead of silently overwriting them.
        """
        kept = self._book_leg(mode="LIVE", broker_symbol="BRK-22600-CE")
        self._write_book([kept])
        self._restart()  # startup never called restore_carried_legs
        drain = self._notices()
        side = self._open_ce()
        self.assertEqual(
            {leg.leg_id for leg in self._load_book().legs}, {kept.leg_id, side.leg_id}
        )
        self.assertEqual(self.worker._carried_sides, [], "kept, but not managed")
        self.assertEqual(self.store.carried_exposure_ids, set())
        unmanaged = [n for n in drain() if n["action"] == "BTST_LEGS_UNMANAGED"]
        self.assertEqual(len(unmanaged), 1)
        self.assertIn(kept.leg_id, unmanaged[0]["direction"])
        self.assertIn("BTST_LEGS_UNMANAGED", master_file.dashboard_snapshot.NOTICE_ACTIONS)

    def test_btst_inflated_day_record_never_loosens_the_budget(self):
        """A hand-edited day record can never loosen today's max-loss budget (an inflated one is ignored), while
        a real recorded loss can tighten it and add sides already traded.
        """
        def budget(day):
            """Restart from a book with the given day record and return the worker's resulting daily-loss
            figure.
            """
            self._write_book([], day=day)
            self._restart()
            self.worker.realized_pnl = -5000.0  # restored by session state
            self._restore(at="10:00")
            return self.worker._today_realized_pnl

        baseline = budget(None)
        self.assertAlmostEqual(baseline, -5000.0)
        inflated = master_file.DayRecord(
            session=self.TODAY, sides_done=(),
            today_realized_pnl=100000.0, carried_realized_pnl=-100000.0,
        )
        self.assertLessEqual(budget(inflated), baseline)
        # A day record that reports a real loss DOES tighten a budget that
        # session state did not restore, and its sides_done adds sides.
        self._write_book([], day=master_file.DayRecord(
            session=self.TODAY, sides_done=("CE",),
            today_realized_pnl=-2000.0, carried_realized_pnl=0.0,
        ))
        self._restart()
        self._restore(at="10:00")
        self.assertAlmostEqual(self.worker._today_realized_pnl, -2000.0)
        self.assertEqual(self.worker._sides_done_today, frozenset({"CE"}))

    def test_btst_restore_preserves_a_leg_whose_adoption_raises(self):
        """If adopting one live leg raises, that leg is kept in the book unmanaged with an alert, and the other
        leg is still restored.
        """
        live = {"mode": "LIVE", "broker": str(master_file.LIVE_BROKER)}
        bad = self._book_leg(**live, broker_symbol="BRK-22600-CE")
        good = self._book_leg(
            **live, leg_id="L-G", side="PE", broker_symbol="BRK-22300-PE",
            security_id=222300, strike=22300, correlation_id="GGGG7777", role="P",
        )
        self._write_book([bad, good])
        self._restart()
        drain = self._notices()
        real_adopt = self.store.execution_ledger.adopt_carried

        def adopt(spec, quantity):
            """Raise for the CE leg, otherwise adopt normally."""
            if spec.symbol == "BRK-22600-CE":
                raise RuntimeError("ledger exploded")
            return real_adopt(spec, quantity)

        with patch.object(self.store.execution_ledger, "adopt_carried", side_effect=adopt):
            restored = self._restore(
                live_confirmed={"BRK-22600-CE": 75, "BRK-22300-PE": 75}
            )
        self.assertEqual(restored, 1)
        self.assertEqual([side.leg_id for side in self.worker._carried_sides], ["L-G"])
        self.assertEqual({leg.leg_id for leg in self._load_book().legs}, {bad.leg_id, "L-G"})
        self.assertTrue(any(bad.leg_id in str(n) for n in drain()))

    def test_btst_second_todays_leg_on_a_taken_side_is_preserved_not_carried(self):
        """A second leg dated today on an already-taken side is preserved in the book for a manual check, never
        turned into a carried leg with no 09:25 exit.
        """
        first = self._book_leg(leg_id="T-1", entry_session=self.TODAY)
        second = self._book_leg(
            leg_id="T-2", entry_session=self.TODAY, broker_symbol="NIFTY-22700-CE",
            security_id=122700, strike=22700, correlation_id="TTTT2222",
        )
        self._write_book([first, second])
        self._restart()
        drain = self._notices()
        self.assertEqual(self._restore(at="10:00"), 1)
        self.assertEqual(self.worker._sides["CE"].leg_id, "T-1")
        self.assertEqual(self.worker._carried_sides, [])
        self.assertEqual({leg.leg_id for leg in self._load_book().legs}, {"T-1", "T-2"})
        self.assertTrue(any("T-2" in str(n) for n in drain()))

    def test_btst_expired_live_leg_resell_is_throttled(self):
        """A failed sell of an expired live leg is retried only after the throttle window, so a rejecting broker
        is not hammered every 2-second poll.
        """
        def outcome(side, quantity):
            """Every sell is rejected with nothing filled."""
            return 0, OrderStatus.REJECTED, "REJECTED"

        self._write_book([self._book_leg(
            mode="LIVE", broker_symbol="BRK-22600-CE", expiry=self.YESTERDAY,
        )])
        self._restart()
        self.worker.live_trading = True
        self._restore(live_confirmed={"BRK-22600-CE": 75})
        events = self._events()
        fake = self._ScriptedBroker(outcome)
        start = time.monotonic()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(self.worker, "_start_execution_reconciliation"),
        ):
            for offset in (0.0, 2.0, 10.0):
                with patch.object(master_file.time, "monotonic", return_value=start + offset):
                    self._poll("09:15")
            self.assertEqual([call[1] for call in fake.calls], ["SELL"])
            with patch.object(master_file.time, "monotonic", return_value=start + 31.0):
                self._poll("09:16")
        self.assertEqual([call[1] for call in fake.calls], ["SELL", "SELL"])
        self.assertEqual(
            sum(event["action"] == "EXIT_FAILED" for event in events), 2,
            "one EXIT_FAILED per throttle window",
        )

    def test_btst_paper_exit_without_a_price_warns_it_used_the_entry_price(self):
        """A paper exit with no price at all (expired contract) books at the ENTRY price and logs a warning
        saying so.
        """
        self._write_book([self._book_leg(expiry=self.YESTERDAY)])
        self._restart()
        self._restore()
        with self.assertLogs(self.worker.log, level="WARNING") as logs:
            self._poll("09:15")
        self.assertEqual(self.worker._carried_sides[0].state, master_file.BTST_DONE)
        self.assertTrue(any("booked at the ENTRY price" in line for line in logs.output))

    # ----- live startup wiring ---------------------------------------------------
    # A NIFTY-looking symbol, so the account audit counts it as real exposure.
    LIVE_SYMBOL = "NIFTY26D1022600CE"

    class _StartupBroker(_FakeShoonya):
        """A logged-in broker with fixed books that can also fill exits.

        ``positions_result(read_number)`` (optional) scripts each position read,
        so a test can make the audit's read succeed and a later one fail.
        """

        def __init__(self, positions=(), *, positions_result=None, fill_prices=None):
            """Remember the scripted positions and count each read."""
            super().__init__(fill_prices=fill_prices)
            self.positions = tuple(positions)
            self.positions_result = positions_result
            self.position_reads = 0

        def ensure_logged_in(self):
            """Always logged in."""
            return True

        def preload_scrip_master(self):
            """Pretend the instrument master preload worked."""
            return True

        def list_open_orders(self):
            """No open orders."""
            return BrokerQueryResult.success(())

        def list_open_positions(self):
            """Return the scripted positions (or the per-read script), counting reads."""
            self.position_reads += 1
            if self.positions_result is not None:
                return self.positions_result(self.position_reads)
            return BrokerQueryResult.success(self.positions)

    def _broker_row(self, symbol=None, quantity=75, product="NRML"):
        """A broker position row for the live symbol (default quantity 75, product NRML)."""
        from Dependencies.broker_contract import OpenPosition

        return OpenPosition(symbol or self.LIVE_SYMBOL, quantity, product)

    def _live_leg(self, **overrides):
        """A LIVE book leg written for KOTAK on the live symbol; overrides change single fields."""
        base = {"mode": "LIVE", "broker": "KOTAK", "broker_symbol": self.LIVE_SYMBOL}
        base.update(overrides)
        return self._book_leg(**base)

    def _paper_pe_leg(self):
        """A PAPER PE book leg, used to check paper legs are restored but never excused."""
        return self._book_leg(
            leg_id="P-1", side="PE", broker_symbol="NIFTY-22300-PE", security_id=222300,
            strike=22300, correlation_id="PPPP1111", role="P",
        )

    def _start(self, client, *, live=("BTST",), others=(), master_live=True, at="09:12"):
        """Run the real startup order: the live gate, then the book restore."""
        workers = [self.worker, *others]
        live_keys = {f"{prefix}_LIVE_TRADING" for prefix in live}

        def live_env(name, default=False):
            """Environment stub: only the named strategies request live trading."""
            del default
            return name in live_keys

        with (
            self._clock(at),
            patch.object(master_file, "_env_bool", side_effect=live_env),
            patch.object(master_file, "LIVE_BROKER", "KOTAK"),
            patch.object(master_file, "LIVE_PRODUCT_TYPE", "INTRADAY"),
            patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False),
        ):
            count, audit = master_file._configure_startup_live_trading(
                workers, self.store, master_live=master_live, client=client
            )
            restored = master_file._restore_btst_carried_legs_at_startup(workers)
        return count, audit, restored

    def _btst_errors(self):
        """The BTST live-config errors for the worker under test."""
        return master_file._live_config_errors(self.worker, "BTST")

    def test_btst_live_refused_on_unsupported_broker(self):
        """BTST live needs a broker whose position product is NRML (KOTAK, ZERODHA, MSTOCK); other brokers are
        refused, and other strategies are unaffected.
        """
        for broker in ("SHOONYA", "FLATTRADE", "DHAN", "SOMETHING"):
            with self.subTest(broker=broker), patch.object(master_file, "LIVE_BROKER", broker):
                self.assertTrue(any("LIVE_BROKER" in error for error in self._btst_errors()))
        for broker in ("KOTAK", "ZERODHA", "MSTOCK"):
            with self.subTest(broker=broker), patch.object(master_file, "LIVE_BROKER", broker):
                self.assertFalse(any("LIVE_BROKER" in error for error in self._btst_errors()))
        # Other strategies are untouched by BTST's broker rule.
        with patch.object(master_file, "LIVE_BROKER", "SHOONYA"):
            renko = TestStartupLiveExposureWiring._Worker("Renko")
            self.assertFalse(
                any("LIVE_BROKER" in e for e in master_file._live_config_errors(renko, "RENKO"))
            )

    def test_btst_live_refused_when_product_not_intraday(self):
        """BTST live is refused unless LIVE_PRODUCT_TYPE is INTRADAY, so other strategies' orders can never
        merge into its overnight legs.
        """
        with patch.object(master_file, "LIVE_PRODUCT_TYPE", "NORMAL"):
            self.assertTrue(any("LIVE_PRODUCT_TYPE" in error for error in self._btst_errors()))
        with patch.object(master_file, "LIVE_PRODUCT_TYPE", "INTRADAY"):
            self.assertFalse(any("LIVE_PRODUCT_TYPE" in error for error in self._btst_errors()))

    def test_btst_live_refused_when_book_directory_not_writable(self):
        """BTST live is refused when the book's folder cannot be written (a file is in the way), but a folder
        that does not exist yet is fine.
        """
        blocker = self.book_path.parent / "a_file"
        blocker.write_text("x", encoding="utf-8")
        with patch.object(master_file, "BTST_BOOK_FILE", str(blocker / "book.json")):
            self.assertTrue(any("BTST_BOOK_FILE" in error for error in self._btst_errors()))
        # A folder that does not exist YET is fine: the save creates it.
        with patch.object(
            master_file, "BTST_BOOK_FILE", str(self.book_path.parent / "new" / "book.json")
        ):
            self.assertFalse(any("BTST_BOOK_FILE" in error for error in self._btst_errors()))
        self.assertFalse(any("BTST_BOOK_FILE" in error for error in self._btst_errors()))

    def test_startup_excuses_and_adopts_matching_book_legs(self):
        """Startup excuses and adopts only matching LIVE book legs for this broker (never paper or another
        broker's), places no order, and freezes nothing.
        """
        live = self._live_leg()
        foreign = self._live_leg(
            leg_id="L-Z", broker="ZERODHA", broker_symbol="NIFTY26D1022700CE",
            security_id=122700, strike=22700, correlation_id="ZZZZ1111",
        )
        self._write_book([live, foreign, self._paper_pe_leg()])
        self._restart()
        drain = self._notices()
        before = self.store.overnight_declared_legs
        renko = TestStartupLiveExposureWiring._Worker("Renko")
        client = self._StartupBroker([self._broker_row()])

        count, audit, restored = self._start(client, live=("BTST", "RENKO"), others=(renko,))

        self.assertEqual(count, 2)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertIn("declared_carried_positions=1", audit.evidence)
        self.assertTrue(self.worker.live_trading)
        self.assertTrue(renko.live_trading)
        # Only the LIVE leg for this LIVE_BROKER is excused -- never the paper
        # leg, never another broker's -- and as a NEW dict.
        self.assertEqual(self.store.overnight_declared_legs, {(self.LIVE_SYMBOL, "NRML"): 75})
        self.assertIsNot(self.store.overnight_declared_legs, before)
        self.assertEqual(self.store.declared_carried_symbols, frozenset({self.LIVE_SYMBOL}))
        self.assertEqual(client.calls, [], "startup places no order")
        self.assertEqual(restored, 2)  # the live leg AND the paper leg
        adopted = [s for s in self.worker._carried_sides if s.position.live_leg is not None]
        self.assertEqual([s.leg_id for s in adopted], [live.leg_id])
        self.assertEqual(self.store.carried_exposure_ids, {adopted[0].position.live_leg.exposure_id})
        self.assertEqual(
            {leg.leg_id for leg in self._load_book().legs}, {live.leg_id, "L-Z", "P-1"}
        )
        notices = drain()
        self.assertIn("BTST_RESTORED", [n["action"] for n in notices])
        # The clean path freezes nothing (the ZERODHA leg is another broker's).
        self.assertFalse(self.store.execution_safety.entry_freeze_snapshot()[0])
        self.assertNotIn("BTST_LEGS_UNMANAGED", [n["action"] for n in notices])

    def test_book_live_legs_without_btst_live_disarm_everyone_and_alert(self):
        """If the book holds LIVE legs but BTST is not armed live, nothing is excused so everyone stays on
        paper, and the operator is alerted.
        """
        live = self._live_leg()
        self._write_book([live, self._paper_pe_leg()])
        self._restart()
        drain = self._notices()
        renko = TestStartupLiveExposureWiring._Worker("Renko")
        client = self._StartupBroker([self._broker_row()])

        with self.assertLogs(master_file.logger, level="ERROR") as logs:
            count, audit, restored = self._start(client, live=("RENKO",), others=(renko,))

        self.assertEqual(count, 0)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertFalse(renko.live_trading)
        self.assertFalse(self.worker.live_trading)
        self.assertEqual(self.store.overnight_declared_legs, {})
        self.assertTrue(self.store.execution_safety.entry_freeze_snapshot()[0])
        self.assertTrue(
            any(self.LIVE_SYMBOL in line and "by hand" in line for line in logs.output)
        )
        notices = drain()
        unmanaged = [n for n in notices if n["action"] == "BTST_LEGS_UNMANAGED"]
        self.assertEqual(len(unmanaged), 1)
        self.assertIn(self.LIVE_SYMBOL, unmanaged[0]["direction"])
        # The paper leg is managed; the live one is kept in the book, NOT
        # paper-managed.
        self.assertEqual(restored, 1)
        self.assertEqual([s.leg_id for s in self.worker._carried_sides], ["P-1"])
        self.assertEqual({leg.leg_id for leg in self._load_book().legs}, {live.leg_id, "P-1"})

    def test_book_leg_missing_at_broker_removed_with_alert(self):
        """A book leg the broker no longer holds is dropped from the book with an alert (closed outside the
        runner).
        """
        live = self._live_leg()
        self._write_book([live])
        self._restart()
        drain = self._notices()
        count, audit, restored = self._start(self._StartupBroker([]))
        self.assertEqual(count, 1)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertEqual(restored, 0)
        self.assertEqual(self._load_book().legs, ())
        self.assertEqual(self.store.overnight_declared_legs, {}, "nothing left to excuse")
        self.assertTrue(any(
            live.leg_id in str(n) and "closed outside the runner" in str(n) for n in drain()
        ))

    def test_btst_exit_on_its_own_carried_contract_is_not_refused(self):
        """BTST selling its own carried contract is not refused by the collision guard that blocks other
        strategies from declared contracts.
        """
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()], fill_prices=[70.0])
        self._start(client)
        [carried] = self.worker._carried_sides
        # The guard knows the contract (and whatever the fake resolves to).
        self.store.declared_carried_symbols = frozenset(
            {self.LIVE_SYMBOL, f"SHOONYA-{master_file.UNDERLYING}-22600-CE"}
        )
        self._carried_ltp(71.0)
        with patch.object(master_file, "execution_client", client):
            self._poll("09:25")
        self.assertEqual([(call[1], call[2]) for call in client.calls], [("SELL", 75)])
        self.assertEqual(carried.state, master_file.BTST_DONE)

    def test_expired_book_leg_still_at_broker_is_restored_and_sold_at_first_poll(self):
        """An expired book leg still held at the broker is restored and sold at the first poll."""
        self._write_book([self._live_leg(expiry=self.YESTERDAY)])
        self._restart()
        client = self._StartupBroker([self._broker_row()], fill_prices=[1.0])
        count, _audit, restored = self._start(client)
        self.assertEqual((count, restored), (1, 1))
        self._carried_ltp(1.0)
        with patch.object(master_file, "execution_client", client):
            self._poll("09:15")
        self.assertEqual([call[1] for call in client.calls], ["SELL"])
        self.assertEqual(self.worker._carried_sides[0].state, master_file.BTST_DONE)

    def test_reconciliation_read_failure_disarms_everyone(self):
        """If the broker positions cannot be read during BTST reconciliation, nothing is armed live and all
        strategies stay on paper.
        """
        self._write_book([self._live_leg()])
        self._restart()

        def positions(read_number):
            """Let the audit's read succeed, then make the reconciliation's read fail."""
            if read_number == 1:  # the audit's read
                return BrokerQueryResult.success((self._broker_row(),))
            return BrokerQueryResult.indeterminate("timeout")

        renko = TestStartupLiveExposureWiring._Worker("Renko")
        client = self._StartupBroker(positions_result=positions)
        count, audit, restored = self._start(client, live=("BTST", "RENKO"), others=(renko,))
        self.assertEqual(count, 0)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertIn("btst_reconciliation=indeterminate", audit.evidence)
        self.assertFalse(self.worker.live_trading or renko.live_trading)
        self.assertEqual(self.store.overnight_declared_legs, {})
        self.assertEqual(restored, 0)
        self.assertEqual(self.worker._carried_sides, [])
        self.assertEqual(len(self._load_book().legs), 1, "kept for a manual check")

    def test_paper_start_restores_paper_legs_and_preserves_live_ones(self):
        """With BTST not live, paper legs are restored as usual and live legs are preserved in the book
        unmanaged.
        """
        live = self._live_leg()
        self._write_book([live, self._paper_pe_leg()])
        self._restart()
        count, audit, restored = self._start(None, live=(), master_live=False)
        self.assertEqual((count, audit, restored), (0, None, 1))
        self.assertEqual([s.leg_id for s in self.worker._carried_sides], ["P-1"])
        self.assertEqual({leg.leg_id for leg in self._load_book().legs}, {live.leg_id, "P-1"})

    def test_unreadable_book_sets_no_excusal_and_alerts(self):
        """An unreadable book excuses nothing and alerts, so the audit protects against whatever it may hold.
        """
        self.book_path.write_text("{not json", encoding="utf-8")
        self._restart()
        drain = self._notices()
        client = self._StartupBroker([self._broker_row()])
        count, audit, restored = self._start(client)
        self.assertEqual((count, restored), (0, 0))
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(self.store.overnight_declared_legs, {})
        self.assertEqual(self.book_path.read_text(encoding="utf-8"), "{not json")
        self.assertTrue(any("unreadable" in str(n) for n in drain()))

    def test_duplicate_book_symbols_are_never_excused(self):
        """Two book legs on one contract are never excused, since the broker's single netted row cannot be
        matched leg by leg.
        """
        first = self._live_leg()
        second = self._live_leg(
            leg_id="L-2", entry_session=self.TODAY, correlation_id="DDDD2222",
        )
        self._write_book([first, second])
        self._restart()
        client = self._StartupBroker([self._broker_row(quantity=150)])
        count, audit, _restored = self._start(client)
        self.assertEqual(count, 0)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(self.store.overnight_declared_legs, {})

    def test_live_enabled_log_prints_the_worker_product(self):
        """The 'LIVE TRADING ENABLED' log line prints each worker's own order product (BTST NORMAL, others
        INTRADAY), so the operator sees what will really be sent.
        """
        renko = TestStartupLiveExposureWiring._Worker("Renko")
        renko.order_product_type = "INTRADAY"
        with self.assertLogs(master_file.logger, level="WARNING") as logs:
            self._start(self._StartupBroker([]), live=("BTST", "RENKO"), others=(renko,))
        enabled = [line for line in logs.output if "LIVE TRADING ENABLED" in line]
        self.assertTrue(any("BTST" in line and "product=NORMAL" in line for line in enabled))
        self.assertTrue(any("Renko" in line and "product=INTRADAY" in line for line in enabled))

    def test_btst_restore_runs_only_once(self):
        """The book restore runs once per process: a second call restores nothing, logs an error and sends an
        alert instead of managing one leg twice.
        """
        self._write_book([self._paper_pe_leg()])
        self._restart()
        self.assertEqual(self._restore(), 1)
        drain = self._notices()
        with self.assertLogs(self.worker.log, level="ERROR"):
            self.assertEqual(self._restore(), 0)
        self.assertEqual([s.leg_id for s in self.worker._carried_sides], ["P-1"])
        self.assertTrue(any("second time" in str(n) for n in drain()), "never silent")

    def test_btst_restore_preserves_a_leg_whose_rebuild_or_subscription_fails(self):
        """A leg that cannot be rebuilt or subscribed is kept in the book unmanaged with an alert, while the
        other legs are still restored.
        """
        good = self._paper_pe_leg()
        bad_side = self._book_leg(leg_id="B-SIDE")
        bad_sub = self._book_leg(
            leg_id="B-SUB", broker_symbol="NIFTY-22700-CE", security_id=122700,
            strike=22700, correlation_id="SSSS1111",
        )
        self._write_book([bad_side, bad_sub, good])
        self._restart()
        drain = self._notices()
        real_side = self.worker._side_from_carried_leg
        real_register = self.store.register_option_subscription

        def side_from(leg, live_state):
            """Raise for the B-SIDE leg, otherwise rebuild normally."""
            if leg.leg_id == "B-SIDE":
                raise ValueError("corrupt leg")
            return real_side(leg, live_state)

        def register(subscription, *, owner_id):
            """Raise for the 122700 contract, otherwise subscribe normally."""
            if subscription.security_id == 122700:
                raise RuntimeError("pool exploded")
            return real_register(subscription, owner_id=owner_id)

        with (
            patch.object(self.worker, "_side_from_carried_leg", side_effect=side_from),
            patch.object(self.store, "register_option_subscription", side_effect=register),
        ):
            restored = self._restore()
        self.assertEqual(restored, 1)
        self.assertEqual([s.leg_id for s in self.worker._carried_sides], ["P-1"])
        self.assertEqual(
            {leg.leg_id for leg in self._load_book().legs}, {"B-SIDE", "B-SUB", "P-1"}
        )
        text = str(drain())
        self.assertIn("B-SIDE", text)
        self.assertIn("B-SUB", text)

    def test_confirmed_live_leg_whose_adoption_raises_freezes_entries_and_alerts(self):
        """If a broker-confirmed (excused) leg cannot be adopted, new live entries are FROZEN and the operator
        is alerted, because the audit's backstop is gone.
        """
        live = self._live_leg()
        self._write_book([live])
        self._restart()
        drain = self._notices()
        renko = TestStartupLiveExposureWiring._Worker("Renko")
        client = self._StartupBroker([self._broker_row()])
        with patch.object(
            self.store.execution_ledger, "adopt_carried", side_effect=RuntimeError("boom")
        ):
            count, audit, restored = self._start(
                client, live=("BTST", "RENKO"), others=(renko,)
            )
        self.assertEqual((count, restored), (2, 0))
        self.assertTrue(audit.safe_to_enable_live)
        frozen, reason = self.store.execution_safety.entry_freeze_snapshot()
        self.assertTrue(frozen)
        self.assertIn(self.LIVE_SYMBOL, reason)
        unmanaged = [n for n in drain() if n["action"] == "BTST_LEGS_UNMANAGED"]
        self.assertEqual(len(unmanaged), 1)
        self.assertIn(live.leg_id, unmanaged[0]["direction"])
        self.assertIn("FROZEN", unmanaged[0]["direction"])

    def test_confirmed_live_todays_leg_on_a_taken_slot_freezes_entries(self):
        """A confirmed live leg dated today whose slot is already taken stays unmanaged, so entries are frozen
        and the leg is named.
        """
        first = self._live_leg(leg_id="T-1", entry_session=self.TODAY)
        second = self._live_leg(
            leg_id="T-2", entry_session=self.TODAY, broker_symbol="NIFTY26D1022700CE",
            security_id=122700, strike=22700, correlation_id="TTTT2222",
        )
        self._write_book([first, second])
        self._restart()
        client = self._StartupBroker(
            [self._broker_row(), self._broker_row("NIFTY26D1022700CE")]
        )
        count, _audit, restored = self._start(client, at="10:00")
        self.assertEqual((count, restored), (1, 1))
        frozen, reason = self.store.execution_safety.entry_freeze_snapshot()
        self.assertTrue(frozen)
        self.assertIn("T-2", reason)

    def test_stale_paper_legs_dropped_are_counted_in_the_restore_notice(self):
        """Stale PAPER legs dropped by the loader are counted in the BTST_RESTORED notice, so the operator knows
        they existed.
        """
        stale = self._book_leg(entry_session=date(2026, 12, 1))
        self._write_book([stale])
        self._restart()
        drain = self._notices()
        self._start(None, live=(), master_live=False)
        restored = [n for n in drain() if n["action"] == "BTST_RESTORED"]
        self.assertEqual(len(restored), 1)
        self.assertIn("1 stale PAPER leg(s) dropped", restored[0]["direction"])

    def test_startup_notice_is_sent_on_a_pre_open_poll_not_at_0915(self):
        """A restore notice buffered before the notifier exists is delivered on the very next poll wait (even
        the 09:00 pre-open one), not at 09:15.
        """
        # A notice raised before the queue is attached (the startup restore)
        # is buffered; the very next poll wait -- even the pre-open one at
        # 09:00 -- must hand it over, not the first trading poll at 09:15.
        self.worker.trade_event_queue = None
        self.worker._publish_btst_notice({"action": "BTST_RESTORED", "leg_count": 0})
        self.assertEqual(len(self.worker._pending_notices), 1)
        drain = self._notices()
        self.worker.stop_event.set()  # so the wait returns at once
        with self._clock("09:00"):
            self.worker.wait_for_next_poll()
        self.assertEqual([n["action"] for n in drain()], ["BTST_RESTORED"])
        self.assertEqual(self.worker._pending_notices, [])

    def test_btst_candidate_left_unarmed_by_an_early_return_names_its_legs(self):
        """When live arming stops early (here: broker login fails), each BTST candidate still names its
        unmanaged live legs and the reason.
        """
        class LoginFails(self._StartupBroker):
            """A broker whose login always fails."""
            def ensure_logged_in(self):
                """Report the login as failed."""
                return False

        self._write_book([self._live_leg()])
        self._restart()
        drain = self._notices()
        count, audit, _restored = self._start(LoginFails([self._broker_row()]))
        self.assertEqual(count, 0)
        self.assertFalse(audit.safe_to_enable_live)
        unmanaged = [n for n in drain() if n["action"] == "BTST_LEGS_UNMANAGED"]
        self.assertEqual(len(unmanaged), 1)
        self.assertIn("broker login failed", unmanaged[0]["direction"])
        self.assertIn(self.LIVE_SYMBOL, unmanaged[0]["direction"])

    def test_btst_promotion_refusal_names_its_unmanaged_live_legs(self):
        """A live promotion is refused with a message naming BTST's unmanaged live book legs, so the dashboard
        cannot arm live over them.
        """
        live = self._live_leg()
        self._write_book([live])
        self._restart()
        self._start(None, live=(), master_live=False)
        with (
            patch.object(master_file, "LIVE_BROKER", "KOTAK"),
            patch.object(master_file, "LIVE_PRODUCT_TYPE", "INTRADAY"),
        ):
            reason = master_file._live_promotion_refusal(
                self.worker, self.store, self._StartupBroker([]),
                master_live=True, stop_event=threading.Event(), any_worker_live=True,
            )
        self.assertIn("BTST overnight book holds LIVE legs", reason)
        self.assertIn(live.leg_id, reason)

    # ----- excusal refresh, freeze lift, BTST-off alert, feed-hold timed exits --
    def _kotak(self):
        """The live-broker settings every BTST live test in this block runs under."""
        return (
            patch.object(master_file, "LIVE_BROKER", "KOTAK"),
            patch.object(master_file, "LIVE_PRODUCT_TYPE", "INTRADAY"),
            patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False),
        )

    def test_btst_todays_carried_live_leg_raises_no_shutdown_warning(self):
        """A leg BTST opened today and carries is its own excused exposure, so the nightly 'account not flat'
        warning stays quiet for it but still fires for any other broker row.
        """
        # F1: a leg BTST opened TODAY and carries is BTST's own, not "unknown
        # exposure" -- the nightly advisory must stay quiet about it.
        self._scan()
        self.worker.live_trading = True
        client = self._StartupBroker(fill_prices=[98.0])
        client.is_logged_in = True
        before = self.store.overnight_declared_legs
        b, p, t = self._kotak()
        with b, p, t, patch.object(master_file, "execution_client", client):
            self._set_ltp("CE", 97.0)
            with self._clock("10:00"):
                self.worker.poll_safety_checks()
            ce = self.worker._sides["CE"]
            symbol = ce.position.live_leg.spec.symbol
            self.assertEqual(self.store.overnight_declared_legs, {(symbol, "NRML"): 75})
            self.assertIsNot(self.store.overnight_declared_legs, before, "a NEW dict")
            self.assertIn(symbol, self.store.declared_carried_symbols)
            with self._clock("15:15"):
                self.assertTrue(self.worker._prepare_carry("TIME_CUTOFF"))
            client.positions = (self._broker_row(symbol),)
            self.assertFalse(master_file._warn_if_account_not_flat(self.store, client, None))
            # Any OTHER broker row is still unknown exposure.
            client.positions = (self._broker_row(symbol), self._broker_row("NIFTY26D1022700CE"))
            self.assertTrue(master_file._warn_if_account_not_flat(self.store, client, None))

    def test_btst_paper_worker_never_writes_the_excusal(self):
        """A paper BTST worker never writes the audit excusal."""
        self._open_ce()
        self.assertEqual(self.store.overnight_declared_legs, {})

    def test_btst_sold_carried_leg_stops_being_excused(self):
        """Once a carried leg is sold at 09:25 it leaves the excusal at once, so a leftover broker row would be
        flagged again.
        """
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()], fill_prices=[120.0])
        client.is_logged_in = True
        self._start(client)
        self.assertEqual(self.store.overnight_declared_legs, {(self.LIVE_SYMBOL, "NRML"): 75})
        b, p, t = self._kotak()
        with b, p, t, patch.object(master_file, "execution_client", client):
            self._carried_ltp(120.0)
            self._poll("09:25")
            self.assertEqual(self.worker._carried_sides[0].state, master_file.BTST_DONE)
            self.assertEqual(self.store.overnight_declared_legs, {})
            # Were the broker still to list it, it is no longer excused.
            self.assertTrue(master_file._warn_if_account_not_flat(self.store, client, None))

    def test_btst_failed_save_keeps_only_still_open_excused_legs(self):
        """When a book save fails the excusal only shrinks (never adds), and a sold leg still leaves it."""
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()], fill_prices=[120.0])
        self._start(client)
        with patch.object(self.worker._book, "save", side_effect=OSError("disk full")):
            self.assertFalse(self.worker._save_book("TEST"))
        self.assertEqual(self.store.overnight_declared_legs, {(self.LIVE_SYMBOL, "NRML"): 75})
        b, p, t = self._kotak()
        with (
            b, p, t, patch.object(master_file, "execution_client", client),
            patch.object(self.worker._book, "save", side_effect=OSError("disk full")),
        ):
            self._carried_ltp(120.0)
            self._poll("09:25")
        self.assertEqual(self.store.overnight_declared_legs, {}, "a sold leg always leaves")

    def test_freeze_lifts_while_btst_holds_a_carried_live_leg(self):
        """A freeze set by another strategy lifts even while BTST holds a cleanly open carried leg, so that leg
        does not pin the freeze all session.
        """
        # F2: another strategy's ambiguous order froze entries and then
        # resolved flat; BTST's cleanly open carried leg must not pin the
        # freeze for the rest of the session.
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()])
        client.is_logged_in = True
        count, _audit, restored = self._start(client)
        self.assertEqual((count, restored), (1, 1))
        self.store.execution_safety.freeze_entries("another strategy's order was UNKNOWN")
        b, p, t = self._kotak()
        with b, p, t, patch.object(master_file, "execution_client", client):
            self.assertTrue(self.worker._try_unfreeze_after_flat_reconciliation())
        self.assertFalse(self.store.execution_safety.entry_freeze_snapshot()[0])

    def test_freeze_stays_when_the_active_leg_is_not_carried(self):
        """An active ledger leg that is NOT declared carried still blocks the unfreeze (behaviour unchanged for
        everyone else).
        """
        # Unchanged behaviour: an active leg that is NOT a carried id blocks.
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()])
        client.is_logged_in = True
        self._start(client)
        self.store.carried_exposure_ids = set()
        self.store.execution_safety.freeze_entries("another strategy's order was UNKNOWN")
        b, p, t = self._kotak()
        with b, p, t, patch.object(master_file, "execution_client", client):
            self.assertFalse(self.worker._try_unfreeze_after_flat_reconciliation())
        self.assertTrue(self.store.execution_safety.entry_freeze_snapshot()[0])

    def test_freeze_stays_while_a_carried_leg_is_not_cleanly_open(self):
        """A carried leg that is not cleanly open (an exit has started) keeps the freeze in place."""
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()])
        client.is_logged_in = True
        self._start(client)
        [state] = self.store.execution_ledger.active_states()
        not_clean = master_file.replace(state, closing_started=True)
        self.store.execution_safety.freeze_entries("another strategy's order was UNKNOWN")
        b, p, t = self._kotak()
        with (
            b, p, t, patch.object(master_file, "execution_client", client),
            patch.object(
                self.store.execution_ledger, "active_states", return_value=(not_clean,)
            ),
        ):
            self.assertFalse(self.worker._try_unfreeze_after_flat_reconciliation())

    # ----- F3: BTST not built, its book still holds live legs ------------------
    def _no_btst_alert(self, workers=()):
        """Run the no-BTST-worker book check at 09:12 as KOTAK; return whether it alerted and every event it
        queued.
        """
        event_queue = master_file.queue.Queue()
        with (
            self._clock("09:12"),
            patch.object(master_file, "LIVE_BROKER", "KOTAK"),
        ):
            raised = master_file._alert_btst_book_without_worker(list(workers), event_queue)
        events = []
        while not event_queue.empty():
            events.append(event_queue.get_nowait())
        return raised, events

    def _book_files(self):
        """Sorted names of every file in the book's folder (to prove nothing was archived or added)."""
        return sorted(path.name for path in self.book_path.parent.iterdir())

    def test_btst_off_with_live_book_legs_alerts_without_touching_the_book(self):
        """With BTST off, a book holding LIVE legs alerts (naming only the live leg) and the book file is never
        written, moved or archived.
        """
        self._write_book([self._live_leg(), self._paper_pe_leg()])
        before = self.book_path.read_bytes()
        files = self._book_files()
        with self.assertLogs(master_file.logger, level="ERROR") as logs:
            raised, events = self._no_btst_alert([TestStartupLiveExposureWiring._Worker("Renko")])
        self.assertTrue(raised)
        [event] = events
        self.assertEqual(event["action"], "BTST_LEGS_UNMANAGED")
        self.assertIn(self.LIVE_SYMBOL, event["direction"])
        self.assertNotIn("NIFTY-22300-PE", event["direction"], "paper legs are not real money")
        self.assertTrue(any(self.LIVE_SYMBOL in line for line in logs.output))
        self.assertEqual(self.book_path.read_bytes(), before, "never written")
        self.assertEqual(self._book_files(), files, "never archived")

    def test_btst_off_with_unreadable_book_alerts(self):
        """With BTST off, an unreadable book also alerts, and the file is left exactly as it was."""
        self.book_path.write_text("{not json", encoding="utf-8")
        raised, events = self._no_btst_alert()
        self.assertTrue(raised)
        self.assertEqual([event["action"] for event in events], ["BTST_LEGS_UNMANAGED"])
        self.assertIn("unreadable", events[0]["direction"])
        self.assertEqual(self.book_path.read_text(encoding="utf-8"), "{not json")

    def test_btst_off_quiet_without_live_legs_or_when_btst_runs(self):
        """With BTST off the check stays quiet for no book, paper-only legs, another broker's legs, or when a
        BTST worker is running.
        """
        self.assertEqual(self._no_btst_alert(), (False, []), "no book at all")
        self._write_book([self._paper_pe_leg()])
        self.assertEqual(self._no_btst_alert(), (False, []), "paper legs only")
        self._write_book([self._live_leg(broker="ZERODHA")])
        self.assertEqual(self._no_btst_alert(), (False, []), "another broker's leg")
        self._write_book([self._live_leg()])
        self.assertEqual(self._no_btst_alert([self.worker]), (False, []), "BTST manages it")

    def test_main_checks_the_book_when_btst_is_not_built(self):
        """main() runs the BTST-off book check (and only main does)."""
        calls = TestDeclaredCarriedLegs._calls_by_function("_alert_btst_book_without_worker")
        self.assertEqual(list(calls), ["main"])

    # ----- F4 / R7: feed outage never strands a carried leg -------------------
    def _unhealthy(self):
        """Patch the feed-health snapshot to say 'unhealthy long enough to liquidate'."""
        health = SimpleNamespace(
            monitoring=True, entry_allowed=False, liquidation_required=True,
            reasons=("feed stale",), unhealthy_seconds=31.0, healthy_streak=0,
        )
        return patch.object(self.store.market_data_health, "snapshot", return_value=health)

    def test_feed_hold_still_runs_the_carried_0925_exit(self):
        """On a dead feed the carried leg's 09:25 exit still runs (it needs no price), and not before 09:25.
        """
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()], fill_prices=[110.0])
        self._start(client)
        [carried] = self.worker._carried_sides
        b, p, t = self._kotak()
        with b, p, t, patch.object(master_file, "execution_client", client), self._unhealthy():
            with self._clock("09:20"):
                self.assertTrue(self.worker._handle_market_data_health())
            self.assertEqual(carried.state, master_file.BTST_OPEN, "held before 09:25")
            self.assertEqual(client.calls, [])
            with self._clock("09:25"):
                self.assertTrue(self.worker._handle_market_data_health())
        self.assertEqual(carried.state, master_file.BTST_DONE)
        self.assertEqual([call[1] for call in client.calls], ["SELL"])
        self.assertEqual(self._load_book().legs, ())

    def test_feed_hold_keeps_a_leg_expiring_today_until_0925(self):
        """On a dead feed a leg expiring today is still held until 09:25; expiring today alone is not a reason
        to sell at the open.
        """
        self._write_book([self._live_leg(expiry=self.TODAY)])
        self._restart()
        client = self._StartupBroker([self._broker_row()], fill_prices=[3.0])
        self._start(client)
        [carried] = self.worker._carried_sides
        b, p, t = self._kotak()
        with (
            b, p, t, patch.object(master_file, "execution_client", client),
            self._unhealthy(), self._clock("09:15"),
        ):
            # Expiring today is NOT a reason to sell at the open, hold or not.
            self.assertTrue(self.worker._handle_market_data_health())
        self.assertEqual(carried.state, master_file.BTST_OPEN)
        self.assertEqual(client.calls, [])
        b, p, t = self._kotak()
        with (
            b, p, t, patch.object(master_file, "execution_client", client),
            self._unhealthy(), self._clock("09:25"),
        ):
            self.assertTrue(self.worker._handle_market_data_health())
        self.assertEqual(carried.state, master_file.BTST_DONE)
        self.assertEqual([call[1] for call in client.calls], ["SELL"])

    def test_feed_hold_never_fires_the_price_stop(self):
        """On a dead feed the price stop never fires (it needs a fresh price), even when the cached premium is
        under the stop.
        """
        self._write_book([self._live_leg()])
        self._restart()
        client = self._StartupBroker([self._broker_row()], fill_prices=[40.0])
        self._start(client)
        [carried] = self.worker._carried_sides
        self._carried_ltp(40.0)  # under the 48 stop, but the feed is on hold
        b, p, t = self._kotak()
        with (
            b, p, t, patch.object(master_file, "execution_client", client),
            self._unhealthy(), self._clock("09:16"),
        ):
            self.assertTrue(self.worker._handle_market_data_health())
        self.assertEqual(carried.state, master_file.BTST_OPEN)
        self.assertEqual(client.calls, [])

    def test_prepare_carry_sells_a_leg_opened_before_today(self):
        """At shutdown an older leg whose exit is already due is sold, never carried a second night."""
        self._write_book([self._book_leg()])  # a PAPER leg from yesterday
        self._restart()
        events = self._events()
        self._restore()
        [carried] = self.worker._carried_sides
        with self._clock("15:15"):
            self.assertTrue(self.worker._prepare_carry("MARKET_DATA_UNHEALTHY"))
        self.assertEqual(carried.state, master_file.BTST_DONE)
        self.assertEqual([e["action"] for e in events if e["action"] == "EXIT"], ["EXIT"])
        self.assertEqual(self._load_book().legs, (), "never carried a second night")

    def test_prepare_carry_keeps_an_old_leg_before_its_exit_is_due(self):
        """An older leg whose exit is not yet due (a morning Ctrl+C) is carried into the restart as usual."""
        # A morning Ctrl+C / stop before 09:25 carries yesterday's leg into the
        # restart (ADR-0024); only a DUE exit makes the carry sell it.
        for at, reason in (("09:10", "KEYBOARD_INTERRUPT"), ("09:18", "STOP_EVENT")):
            with self.subTest(at=at):
                self._write_book([self._live_leg()])
                self._restart()
                client = self._StartupBroker([self._broker_row()], fill_prices=[110.0])
                self._start(client)
                [carried] = self.worker._carried_sides
                b, p, t = self._kotak()
                with (
                    b, p, t, patch.object(master_file, "execution_client", client),
                    self._clock(at),
                ):
                    self.assertTrue(self.worker._prepare_carry(reason))
                self.assertEqual(carried.state, master_file.BTST_OPEN)
                self.assertEqual(client.calls, [], "no SELL before the exit is due")
                self.assertEqual(
                    [leg.leg_id for leg in self._load_book().legs], [carried.leg_id]
                )

    def test_prepare_carry_refuses_when_an_old_leg_sale_is_not_confirmed(self):
        """If the sale of an older leg is not confirmed, the carry is refused (the lifecycle flattens) while the
        book still records the leg.
        """
        self._write_book([self._live_leg()])
        self._restart()
        self._start(self._StartupBroker([self._broker_row()]))
        [carried] = self.worker._carried_sides

        def outcome(side, quantity):
            """Every sell is rejected with nothing filled."""
            return 0, OrderStatus.REJECTED, "REJECTED"

        b, p, t = self._kotak()
        with (
            b, p, t, patch.object(master_file, "execution_client", self._ScriptedBroker(outcome)),
            self._clock("15:15"),
        ):
            self.assertFalse(self.worker._prepare_carry("TIME_CUTOFF"))
        self.assertEqual(carried.state, master_file.BTST_OPEN)
        self.assertEqual(
            [leg.leg_id for leg in self._load_book().legs], [carried.leg_id],
            "the book still records it; the base lifecycle flattens instead of carrying",
        )

    # ----- minor 5: BTSTConfig range checks block live ------------------------
    def test_btst_config_range_errors_block_live(self):
        """Each out-of-range BTST config value (premium band, trigger, stop, scan time) yields exactly one
        fixed-vocabulary live error.
        """
        base = master_file.BTST_CONFIG
        cases = {
            "min_premium": master_file.replace(base, min_premium=80.0),
            "target_premium": master_file.replace(base, target_premium=90.0),
            "trigger_pct": master_file.replace(base, trigger_pct=0.0),
            "stop_pct": master_file.replace(base, stop_pct=1.0),
            "stop_pct ": master_file.replace(base, stop_pct=0.0),
            "scan time": master_file.replace(base, scan_minute=base.last_entry_minute),
        }
        b, p, t = self._kotak()
        with b, p, t:
            self.assertEqual(
                [e for e in self._btst_errors() if "BTST config out of range" in e], []
            )
            for name, config in cases.items():
                with self.subTest(name), patch.object(self.worker, "config", config):
                    errors = [e for e in self._btst_errors() if "BTST config out of range" in e]
                    self.assertEqual(len(errors), 1, errors)
