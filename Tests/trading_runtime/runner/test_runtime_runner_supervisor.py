"""Tests for ``trading_runtime/runner/supervisor.py``: coordinated shutdown and the position-group
monitor wiring.

Split out of the former single master suite. The runner is loaded once, by
``Tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import os
import sys
import tempfile
import threading
import time
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import Tests.trading_runtime.runtime_test_support as _support
from Dependencies.broker_contract import BrokerQueryResult
from Tests.trading_runtime.runtime_test_support import (
    REPO_ROOT,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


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


if __name__ == "__main__":
    # `python -m Tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
