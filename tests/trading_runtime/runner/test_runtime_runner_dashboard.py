"""Tests for ``trading_runtime/runner/dashboard.py``: the dashboard collector and chart, and session
restore/resume.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import json
import math
import sys
import tempfile
import threading
import time
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from tests.trading_runtime.runtime_test_support import (
    RUNTIME_DIR,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestSessionStatePersistence(unittest.TestCase):
    """The runner half of crash-durable state.

    The module's own rules are covered in tests/dependencies/test_session_state.py;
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


class TestDashboardCollector(unittest.TestCase):
    """The runner half of the read-only monitoring dashboard.

    The pure shaping is covered in tests/dependencies/test_dashboard_snapshot.py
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


class TestDashboardChartIndicators(unittest.TestCase):
    """CPR, VWAP, stochastic and the 5-minute view, wired into the collector.

    The pure maths is covered in tests/dependencies/test_dashboard_indicators.py.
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


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
