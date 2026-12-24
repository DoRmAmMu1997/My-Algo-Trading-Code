"""Tests for ``trading_runtime/workers/atm.py``: the ATM single-leg family and its spread/liquidity
gates.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import inspect
import sys
import threading
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from dependencies.broker_contract import OrderStatus
from tests.trading_runtime.runtime_test_support import (
    _FakeShoonya,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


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
# TEST SUITE: RENKO'S OWN HISTORY, FINISHED CANDLES AND OPENING-RANGE FILTER
# =============================================================================
def _candles(start, closes, *, high=None, low=None):
    """One-minute candles from ``start``; high and low default to the close."""
    closes = [float(value) for value in closes]
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=len(closes), freq="1min"),
        "open": closes,
        "high": [high if high is not None else value for value in closes],
        "low": [low if low is not None else value for value in closes],
        "close": closes,
    })


class _RenkoWorkerCase(unittest.TestCase):
    """A Renko worker whose clock the test sets; "today" is Thursday 2026-12-24."""

    def setUp(self):
        self.broker = MagicMock()
        self.worker = master_file.RenkoStrategyWorker(
            store=master_file.SharedMarketDataStore(), stop_event=threading.Event(), broker=self.broker
        )
        self.worker.log = MagicMock()
        # 70 rising 30-point steps on the day before: enough bricks to trade.
        self.history = _candles("2026-12-23 09:15", [23_000 + 30 * i for i in range(71)])
        self.broker.fetch_index_1m_ohlc.return_value = self.history

    def at(self, clock):
        """Freeze the runner's clock at ``clock`` (HH:MM:SS, Indian time) for a ``with`` block."""
        moment = datetime.fromisoformat(f"2026-12-24 {clock}").replace(tzinfo=master_file.IST_TIMEZONE)
        return patch.object(master_file, "_ist_now", return_value=moment)

    def official(self, *minutes):
        """Let the shared store list these minutes (HH:MM) of today as official candles."""
        snapshot = MagicMock(
            official_completed_minutes=frozenset(pd.Timestamp(f"2026-12-24 {minute}") for minute in minutes)
        )
        self.worker.store = MagicMock()
        self.worker.store.get.return_value = snapshot


class TestRenkoFrame(_RenkoWorkerCase):
    """30-point bricks are rare, so the shared 7-day candles are not enough for this worker."""

    def test_bricks_come_from_its_own_longer_history_plus_today(self):
        today = _candles("2026-12-24 09:15", [25_100, 25_130, 25_160])

        with self.at("09:18:30"):
            bricks = self.worker.build_strategy_frame(today)
            self.worker.build_strategy_frame(today)

        self.assertEqual(len(bricks), 72)  # 70 from the day before, two from today.
        self.assertEqual(bricks["close"].iloc[-1], 25_160.0)
        self.broker.fetch_index_1m_ohlc.assert_called_once()  # One call per session, not one per poll.
        self.assertEqual(
            self.broker.fetch_index_1m_ohlc.call_args.kwargs["lookback_days"], master_file.RENKO_HISTORY_DAYS
        )

    def test_the_unfinished_minute_never_prints_a_brick(self):
        """Otherwise a brick appears and disappears while the price hovers around its level.

        On the paper run up to 2026-12-24 that ended 412 of 771 trades within a minute.
        """
        candles = _candles("2026-12-24 09:15", [25_100, 25_135])  # 09:16 would print a brick.

        self.official("09:15")
        with self.at("09:16:40"):
            self.assertEqual(len(self.worker.build_strategy_frame(candles)), 70)

    def test_a_finished_minute_counts_once_its_official_candle_is_in(self):
        """The feed builds a minute from ticks first and corrects it 6 to 12 seconds later.

        A brick printed by the first price can be gone after the correction, and the
        worker would then sell what it had just bought.
        """
        candles = _candles("2026-12-24 09:15", [25_100, 25_135])

        self.official("09:15")
        with self.at("09:17:06"):  # Over, but the correction has not arrived yet.
            self.assertEqual(len(self.worker.build_strategy_frame(candles)), 70)
        self.official("09:15", "09:16")
        with self.at("09:17:06"):
            self.assertEqual(len(self.worker.build_strategy_frame(candles)), 71)

    def test_a_late_correction_delays_a_minute_by_at_most_15_seconds(self):
        """An exit must not wait for a correction that never comes."""
        candles = _candles("2026-12-24 09:15", [25_100, 25_135])

        self.official("09:15")
        with self.at("09:17:14"):
            self.assertEqual(len(self.worker.build_strategy_frame(candles)), 70)
        with self.at("09:17:15"):
            self.assertEqual(len(self.worker.build_strategy_frame(candles)), 71)

    def test_it_does_not_act_on_yesterdays_brick_when_the_market_opens(self):
        """After an overnight gap that brick points the wrong way.

        Replayed over 2022-2026, the trades taken at the open cost more than the
        strategy earned, because leaving them also used up the brick of the gap.
        """
        gap_down = _candles("2026-12-24 09:15", [24_900])

        with self.at("09:15:20"):
            self.assertTrue(self.worker.build_strategy_frame(gap_down).empty)
        self.official("09:15")
        with self.at("09:16:07"):
            self.assertEqual(self.worker.build_strategy_frame(gap_down)["color"].iloc[-1], "red")

    def test_without_history_it_waits_warns_and_tries_again_later(self):
        """Falling back to the short window would redraw every brick once the history arrives."""
        self.broker.fetch_index_1m_ohlc.side_effect = [RuntimeError("feed down"), self.history]
        today = _candles("2026-12-24 09:15", [25_100])

        with self.at("09:16:30"), patch("time.monotonic", return_value=1_000.0):
            self.assertTrue(self.worker.build_strategy_frame(today).empty)
            self.assertTrue(self.worker.build_strategy_frame(today).empty)
            self.assertEqual(self.broker.fetch_index_1m_ohlc.call_count, 1)
        self.worker.log.warning.assert_called_once()
        with self.at("09:17:30"), patch("time.monotonic", return_value=1_031.0):
            self.assertEqual(len(self.worker.build_strategy_frame(today)), 70)

    def test_history_that_holds_only_today_counts_as_missing(self):
        self.broker.fetch_index_1m_ohlc.return_value = _candles("2026-12-24 09:15", [25_100])

        with self.at("09:16:30"):
            self.assertTrue(self.worker.build_strategy_frame(_candles("2026-12-24 09:15", [25_100])).empty)
        self.worker.log.warning.assert_called_once()

    def test_one_impossible_candle_is_dropped_but_many_mean_wrong_data(self):
        """Dhan's history rarely holds a candle whose high is below its own close.

        Refusing 40 days for one of them would keep Renko from trading all day. The
        real Dhan client is used here, because its own strict check runs first.
        """
        closes = [23_000.0 + 30 * (i // 30) for i in range(2_100)]
        stamps = pd.date_range("2026-12-22 04:00", periods=2_100, freq="1min", tz="Asia/Kolkata")
        today = _candles("2026-12-24 09:15", [25_070])
        for bad_rows, bricks in ((0, 69), (1, 69), (50, 0)):
            with self.subTest(bad_rows=bad_rows), self.at("09:16:30"):
                self.setUp()
                client = object.__new__(master_file.DhanBrokerClient)
                client.dhan = MagicMock()
                client.dhan.intraday_minute_data.return_value = {
                    "status": "success",
                    "data": {
                        "timestamp": [int(stamp.timestamp()) for stamp in stamps],
                        "open": closes, "high": closes, "low": closes,
                        # Far above the candle's own high.
                        "close": [90_000.0 if 100 <= i < 100 + bad_rows else c for i, c in enumerate(closes)],
                    },
                }
                self.worker.broker = client
                self.assertEqual(len(self.worker.build_strategy_frame(today)), bricks)

    def test_too_few_bricks_are_reported_once_a_day(self):
        """The worker cannot trade then, and used to say nothing about it."""
        self.broker.fetch_index_1m_ohlc.return_value = self.history.iloc[:40]
        today = _candles("2026-12-24 09:15", [24_170])

        with self.at("09:16:30"):
            self.worker.build_strategy_frame(today)
            self.worker.build_strategy_frame(today)

        self.worker.log.warning.assert_called_once()
        self.assertIn(39, self.worker.log.warning.call_args.args)


class TestRenkoOpeningRangeFilter(_RenkoWorkerCase):
    """The optional filter must block whenever it cannot be sure."""

    def allowed(self, direction, today, clock="09:31:30", *, minutes=15, on=True):
        with (
            self.at(clock),
            patch.object(master_file, "RENKO_USE_ORB_FILTER", on),
            patch.object(master_file, "RENKO_ORB_MINUTES", minutes),
        ):
            self.worker.build_strategy_frame(today)
            return self.worker._orb_allows_entry(direction)

    def day(self, last_close, *, skip=()):
        """09:15-09:29 between 25,000 and 25,100, then one candle closing at ``last_close``."""
        opening = _candles("2026-12-24 09:15", [25_050] * 15, high=25_100.0, low=25_000.0).drop(index=list(skip))
        return pd.concat([opening, _candles("2026-12-24 09:30", [last_close])], ignore_index=True)

    def test_only_a_close_outside_the_range_in_the_trade_direction_passes(self):
        for direction, close, expected in (
            ("LONG", 25_100.5, True), ("LONG", 25_100.0, False), ("LONG", 24_999.0, False),
            ("SHORT", 24_999.5, True), ("SHORT", 25_000.0, False), ("SHORT", 25_101.0, False),
        ):
            with self.subTest(direction=direction, close=close):
                self.assertIs(self.allowed(direction, self.day(close)), expected)

    def test_a_spike_in_the_unfinished_minute_does_not_count(self):
        candles = pd.concat([self.day(25_050), _candles("2026-12-24 09:31", [25_140])], ignore_index=True)

        self.assertFalse(self.allowed("LONG", candles, "09:31:30"))
        self.assertTrue(self.allowed("LONG", candles, "09:32:30"))  # The minute really closed there.

    def test_any_missing_minute_of_the_range_blocks(self):
        for missing in (0, 7, 14):
            with self.subTest(missing=missing):
                self.assertFalse(self.allowed("LONG", self.day(25_140, skip=[missing])))
        self.assertFalse(self.allowed("LONG", _candles("2026-12-24 09:30", [25_140])))

    def test_nothing_passes_before_the_range_is_over(self):
        self.assertFalse(self.allowed("LONG", _candles("2026-12-24 09:15", [25_000, 25_140]), "09:20:30"))

    def test_a_length_that_makes_no_sense_blocks_instead_of_switching_the_filter_off(self):
        for minutes in (0, -15):
            with self.subTest(minutes=minutes):
                self.worker.log.reset_mock()
                self.assertFalse(self.allowed("LONG", self.day(25_140), minutes=minutes))
                self.worker.log.warning.assert_called_once()

    def test_switched_off_it_lets_everything_pass(self):
        self.assertTrue(self.allowed("LONG", _candles("2026-12-24 09:15", [25_000]), "09:16:30", on=False))

    def test_a_blocked_signal_opens_no_position(self):
        decision = master_file.RENKO_LOGIC.RenkoDecision(action="ENTER_LONG", entry_underlying=1.0, stop_underlying=0.5)
        self.worker.signal_engine = MagicMock()
        self.worker.signal_engine.evaluate_candle.return_value = decision
        self.worker.enter_position = MagicMock()
        for verdict, calls in ((False, 0), (True, 1)):
            self.worker._orb_allows_entry = MagicMock(return_value=verdict)
            with self.at("10:00:00"):
                self.worker.process_strategy_frame(pd.DataFrame({"close": [1, 2, 3]}))
            self.assertEqual(self.worker.enter_position.call_count, calls)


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


class TestLiquidityGate(unittest.TestCase):
    """`_liquidity_gate_allows_entry`: the opt-in whole-chain liquidity floor in front of an ATM entry.

    Each test feeds a canned `/optionchain` response through a mocked broker; the shared quote
    cache is cleared around every test so one test's chain cannot answer another's.
    """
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


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
