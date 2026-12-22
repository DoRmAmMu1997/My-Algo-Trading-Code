"""Tests for ``trading_runtime/workers/base.py``: the shared worker run loop, the live order path,
carry-on-shutdown, orphan-hedge recovery and trade-event publishing.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import sys
import threading
import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from dependencies.broker_contract import BrokerQueryResult, OrderResult, OrderStatus
from tests.trading_runtime.runtime_test_support import (
    _FakeShoonya,
    _FixedBrokerBooks,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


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
        from dependencies.broker_contract import OpenPosition

        symbol = self._carried_symbol()
        self.store.overnight_declared_legs = {(symbol, "NRML"): 75}
        books = _FixedBrokerBooks([OpenPosition(symbol, 75, "NRML")])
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


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
