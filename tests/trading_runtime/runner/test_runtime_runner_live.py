"""Tests for ``trading_runtime/runner/live.py``: the live-trading gates: virtual-trading toggles,
startup arming and the dashboard LIVE/PAPER toggle.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import tests.trading_runtime.runtime_test_support as _support
from dependencies.broker_contract import BrokerQueryResult
from tests.trading_runtime.runtime_test_support import (
    SL_HUNTING_SKIP_REASON,
    _LiveGateClient,
    _LiveGateWorker,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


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


class TestStartupLiveExposureWiring(unittest.TestCase):
    """Prove that startup cannot enable a worker before both books are safe."""

    _Worker = _LiveGateWorker

    _Client = _LiveGateClient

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
        from dependencies.broker_contract import OpenOrder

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

    def test_renko_settings_that_would_disarm_a_guard_are_refused_for_live(self):
        """Paper replaces or blocks a bad value; live must not start with one at all."""
        worker = MagicMock(lots=1, max_loss=5500.0)
        for name, bad_values in {
            "RENKO_ORB_MINUTES": ("0", "-15", "7.5", "fifteen"),
            "RENKO_HISTORY_DAYS": ("0", "91", "forty"),
        }.items():
            for raw in bad_values:
                with self.subTest(name=name, raw=raw), patch.dict(os.environ, {name: raw}):
                    self.assertTrue(any(name in error for error in master_file._live_config_errors(worker, "RENKO")))
            with self.subTest(name=name, raw="15"), patch.dict(os.environ, {name: "15"}):
                self.assertFalse(any(name in error for error in master_file._live_config_errors(worker, "RENKO")))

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
        from dependencies.broker_contract import OpenOrder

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


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
