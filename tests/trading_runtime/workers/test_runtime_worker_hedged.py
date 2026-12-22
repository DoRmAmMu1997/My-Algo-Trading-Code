"""Tests for ``trading_runtime/workers/hedged.py``: the hedged option-selling workers.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import sys
import threading
import unittest
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import tests.trading_runtime.runtime_test_support as _support
from dependencies.broker_contract import OrderResult, OrderStatus
from tests.trading_runtime.runtime_test_support import (
    _FakeShoonya,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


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


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
