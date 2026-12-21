"""Tests for ``trading_runtime/workers/strangle.py``: the Long Strangle worker.

Split out of the former single master suite. The runner is loaded once, by
``Tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import sys
import tempfile
import threading
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

import Tests.trading_runtime.runtime_test_support as _support
from Dependencies.broker_contract import OrderResult, OrderStatus
from Tests.trading_runtime.runtime_test_support import (
    _FakeShoonya,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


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


if __name__ == "__main__":
    # `python -m Tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
