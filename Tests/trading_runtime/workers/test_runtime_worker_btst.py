"""Tests for ``trading_runtime/workers/btst.py``: the overnight BTST worker.

Split out of the former single master suite. The runner is loaded once, by
``Tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import inspect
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
from Dependencies.broker_contract import BrokerQueryResult, OrderResult, OrderStatus
from Tests.trading_runtime.runtime_test_support import (
    REPO_ROOT,
    _calls_by_function,
    _FakeShoonya,
    _LiveGateWorker,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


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
            renko = _LiveGateWorker("Renko")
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
        renko = _LiveGateWorker("Renko")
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
        renko = _LiveGateWorker("Renko")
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

        renko = _LiveGateWorker("Renko")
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
        renko = _LiveGateWorker("Renko")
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
        renko = _LiveGateWorker("Renko")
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
            raised, events = self._no_btst_alert([_LiveGateWorker("Renko")])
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
        calls = _calls_by_function("_alert_btst_book_without_worker")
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


if __name__ == "__main__":
    # `python -m Tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
