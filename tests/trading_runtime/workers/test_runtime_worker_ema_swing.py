"""Tests for ``trading_runtime/workers/ema_swing.py``: futures held for days, on paper.

The trading rule has its own tests next to the generator. These cover what the worker
adds: when each candle is decided, which price does which job, what survives a restart,
and that nothing here can ever reach a broker or switch off another strategy.
"""

import os
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from dependencies.swing_book import load_swing_book, save_swing_book
from tests.trading_runtime.runtime_test_support import master_file

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule

logic = master_file.EMA_SWING_LOGIC
TODAY = date(2027, 1, 6)  # a Wednesday
YESTERDAY = date(2027, 1, 5)
NIFTY, ITC = ("IDX_I", 13), ("NSE_EQ", 1660)
NIFTY_FUT, NIFTY_FEB, ITC_FUT = ("NSE_FNO", 54749), ("NSE_FNO", 67118), ("NSE_FNO", 55032)
INSTRUMENTS = (
    "EXCH_ID,SEGMENT,SECURITY_ID,INSTRUMENT,UNDERLYING_SECURITY_ID,UNDERLYING_SYMBOL,SYMBOL_NAME,LOT_SIZE,SM_EXPIRY_DATE\n"
    "NSE,D,54749,FUTIDX,26000,NIFTY,N,65.0,2027-01-25\n"
    "NSE,D,67118,FUTIDX,26000,NIFTY,N,65.0,2027-02-23\n"
    "NSE,D,55032,FUTSTK,1660,ITC,I,1975.0,2027-01-25\n"
)
HOLD = logic.SwingDecision("HOLD", "NO_SIGNAL")
BREAK = logic.SwingDecision("EXIT", "EMA_PATTERN_BROKEN")


def enter(direction, stop):
    """The generator's answer for a new signal."""
    return logic.SwingDecision("ENTER", "EMA_CROSSOVER", direction=direction, stop=stop)


class _SwingCase(unittest.TestCase):
    """A worker with a fake clock, fake candles and fake prices, and a real book on disk.

    ``self.at("10:00:06")`` lets the worker poll as if it were that time. What the rule
    answers is set with ``self.answers``, because the rule is not what these tests are about.
    """

    names = "NIFTY,ITC"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.book = Path(folder.name) / "book.json"
        instruments = Path(folder.name) / "all_instrument 1.csv"
        instruments.write_text(INSTRUMENTS, encoding="utf-8")
        for name, value in (
            ("_ist_now", lambda: self.now),
            ("EMA_SWING_BOOK_FILE", str(self.book)),
            ("EMA_SWING_INSTRUMENTS", tuple(self.names.split(","))),
            ("INSTRUMENT_MASTER_GLOB", str(instruments)),
        ):
            patcher = patch.object(master_file, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.day = TODAY
        self.clock("09:00:00")
        self.missing_minutes = set()  # minutes Dhan has not delivered yet
        self.requests = []
        self.answers = {}  # instrument -> SwingDecision
        self.asked = []  # (instrument, holding, fresh) for every question to the rule
        self.events = []
        self.worker = self.start_worker()

    def clock(self, text):
        """Set the worker's clock on the current test day."""
        self.now = datetime.fromisoformat(f"{self.day} {text}").replace(tzinfo=master_file.IST_TIMEZONE)

    def start_worker(self):
        """A new process: everything it knows must come from the book."""
        self.store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        broker.fetch_index_1m_ohlc.side_effect = self.candles
        worker = master_file.EMASwingWorker(self.store, threading.Event(), broker)
        worker.trade_event_queue = MagicMock()
        worker.trade_event_queue.put_nowait.side_effect = self.events.append
        return worker

    def candles(self, *, security_id, lookback_days, **_kwargs):
        """Flat 1-minute candles of three earlier days and of today up to now."""
        self.requests.append((security_id, lookback_days))
        now = pd.Timestamp(self.now).tz_localize(None)
        stamps = []
        for back in (3, 2, 1, 0):
            day = pd.Timestamp(self.day) - pd.Timedelta(days=back)
            stamps += list(pd.date_range(day + pd.Timedelta(hours=9, minutes=15), periods=375, freq="1min"))
        stamps = [stamp for stamp in stamps if stamp <= now and f"{stamp:%H:%M}" not in self.missing_minutes]
        return pd.DataFrame({"timestamp": stamps, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0})

    def price(self, key, value):
        """Set the newest price of one index, share or future."""
        self.store.update_ltp_map({key: value})

    def open_market(self):
        """Publish today's first NIFTY candle, which is how the worker knows the market trades."""
        frame = pd.DataFrame({"timestamp": [pd.Timestamp(f"{self.day} 09:15")], "open": 1.0, "high": 1.0,
                              "low": 1.0, "close": 1.0})
        with patch.object(master_file, "validate_ohlc_frame", lambda value: value):
            self.store.update("1", frame)

    def at(self, clock, polls=1):
        """Poll the worker as if it were ``clock``."""
        self.clock(clock)

        def rule(_frame, *, holding, fresh, config):
            name = self.current
            self.asked.append((name, holding, fresh))
            return self.answers.pop(name, HOLD)

        real = self.worker._decide_if_due

        def remember(slot, now):
            self.current = slot.underlying.name
            return real(slot, now)

        with patch.object(logic, "decide", rule), patch.object(self.worker, "_decide_if_due", remember):
            remember.__name__ = "_decide_if_due"
            for _ in range(polls):
                for slot in self.worker._slots.values():
                    slot.retry_at = 0.0
                self.worker.poll_safety_checks()

    def ready(self, clock="09:31:00"):
        """History loaded, market open, and everything up to ``clock`` decided as HOLD."""
        self.at("09:00:02")
        self.price(NIFTY, 26000.0)
        self.price(NIFTY_FUT, 26110.0)
        self.price(ITC, 400.0)
        self.price(ITC_FUT, 401.0)
        self.open_market()
        self.at("09:15:02")
        self.at(clock)
        self.asked.clear()
        self.requests.clear()

    def open_nifty_long(self):
        """A NIFTY long from the 09:45 candle: stop 25,920, target 26,480."""
        self.ready("09:46:00")
        self.answers["NIFTY"] = enter("LONG", 25920.0)
        self.at("10:00:06")
        self.assertIsNotNone(self.position("NIFTY"))

    def position(self, name):
        return self.worker._slots[name].position

    def actions(self, action):
        return [event for event in self.events if event["action"] == action]


class TestEMASwingDecisions(_SwingCase):
    """When each candle is decided, and which price does which job."""

    def test_settings_and_registration(self):
        self.assertEqual(master_file.STRATEGY_ENV_PREFIX["EMASwing"], "EMA_SWING")
        self.assertEqual(master_file._PNL_SHEET_ROW_LABELS["EMASwing"], "EMA Swing Futures Strategy")
        self.assertEqual(master_file.EMA_SWING_MAX_LOSS, 130000.0)
        self.assertEqual(len(master_file.EMASwingWorker.__init__.__globals__["EMA_SWING_INSTRUMENTS"]), 2)
        self.assertTrue(self.worker.paper_only)
        self.assertEqual(self.worker.process_strategy_frame(self.worker.build_strategy_frame(None)), None)

    def test_history_is_loaded_before_the_open_a_few_requests_at_a_time(self):
        with patch.object(master_file, "EMA_SWING_REQUESTS_PER_POLL", 1):
            self.at("09:00:02")
            self.assertEqual(self.requests, [(13, 89)])
            self.at("09:00:04")
            self.assertEqual(self.requests, [(13, 89), (1660, 89)])
            self.at("09:00:06")
        self.assertEqual(len(self.requests), 2)  # once per day is enough
        history = self.worker._slots["NIFTY"].history
        self.assertEqual(history["timestamp"].iloc[-1], pd.Timestamp("2027-01-05 15:15"))

    def test_morning_decides_the_two_candles_that_closed_without_the_runner(self):
        self.at("09:00:02")
        self.at("09:15:02")
        self.assertEqual(self.asked, [])  # no candle of today yet: this could be a holiday
        self.open_market()
        self.at("09:15:04")
        self.assertEqual(self.asked, [("NIFTY", "", 2), ("ITC", "", 2)])
        self.at("09:15:06")
        self.assertEqual(len(self.asked), 2)  # each candle is decided once

    def test_nothing_happens_on_a_holiday(self):
        """Dhan still answers on a holiday, but its newest NIFTY candle is the last trading day's."""
        self.open_nifty_long()
        self.day = date(2027, 1, 7)
        self.clock("09:00:00")
        candles_of_yesterday = pd.DataFrame({"timestamp": [pd.Timestamp("2027-01-06 15:29")], "open": 1.0,
                                             "high": 1.0, "low": 1.0, "close": 1.0})
        self.worker = self.start_worker()
        with patch.object(master_file, "validate_ohlc_frame", lambda value: value):
            self.store.update("1", candles_of_yesterday)
        self.price(NIFTY, 20000.0)
        self.asked.clear()
        self.at("09:20:00", polls=2)
        self.assertEqual(self.asked, [])
        self.assertIsNotNone(self.position("NIFTY"))

    def test_during_the_day_one_candle_is_decided_every_fifteen_minutes(self):
        self.ready()
        self.at("09:44:59")
        self.at("09:45:03")  # Dhan may still correct the last minute
        self.assertEqual(self.asked, [])
        self.at("09:45:06")
        self.assertEqual(self.asked, [("NIFTY", "", 1), ("ITC", "", 1)])
        self.assertEqual(self.requests, [(13, 7), (1660, 7)])

    def test_a_candle_without_its_last_minute_is_waited_for(self):
        self.ready()
        self.missing_minutes = {"09:44"}
        self.at("09:45:06")
        self.assertEqual(self.asked, [])
        self.missing_minutes = set()
        self.at("09:45:16")
        self.assertEqual(len(self.asked), 2)

    def test_an_old_candle_never_opens_a_trade(self):
        self.ready()
        self.answers["NIFTY"] = enter("LONG", 25920.0)
        self.at("09:48:01")  # three minutes and a second after the close, e.g. a restart
        self.assertEqual(self.asked, [])
        self.assertIsNone(self.position("NIFTY"))

    def test_long_entry_levels_come_from_the_index_and_the_fill_from_the_future(self):
        self.open_nifty_long()
        position = self.position("NIFTY")
        self.assertEqual((position.entry_underlying, position.entry_fill), (26000.0, 26110.0))
        self.assertEqual((position.stop, position.target), (25920.0, 26000.0 + 6 * 80.0))
        self.assertEqual((position.contract_symbol, position.quantity), ("NIFTY-Jan2027-FUT", 65))
        (event,) = self.actions("ENTRY")
        self.assertEqual((event["mode"], event["legs"][0]["side"], event.get("pnl")),
                         ("PAPER", "BUY", None))
        self.assertEqual(load_swing_book(self.book).positions, (position,))

    def test_stop_and_target_watch_the_index_while_the_money_follows_the_future(self):
        self.open_nifty_long()
        self.price(NIFTY_FUT, 25900.0)  # the future alone moving is not a stop
        self.at("10:02:00")
        self.assertIsNotNone(self.position("NIFTY"))
        self.assertAlmostEqual(self.worker._get_open_position_pnl(), (25900.0 - 26110.0) * 65)
        self.price(NIFTY, 25920.0)
        self.price(NIFTY_FUT, 26025.0)
        self.at("10:02:02")
        self.assertIsNone(self.position("NIFTY"))
        (event,) = self.actions("EXIT")
        self.assertEqual((event["reason"], event["legs"][0]["side"]), ("STOP", "SELL"))
        self.assertAlmostEqual(event["pnl"], (26025.0 - 26110.0) * 65)
        self.assertAlmostEqual(self.worker.realized_pnl, event["pnl"])
        self.assertEqual(load_swing_book(self.book).positions, ())
        self.assertEqual(self.store.snapshot_option_subscriptions(), [])

    def test_short_trade_in_a_share_earns_when_the_price_falls(self):
        self.ready("09:46:00")
        self.answers["ITC"] = enter("SHORT", 404.0)
        self.at("10:00:06")
        position = self.position("ITC")
        self.assertEqual((position.direction, position.quantity, position.target), ("SHORT", 1975, 376.0))
        self.price(ITC, 376.0)
        self.price(ITC_FUT, 376.5)
        self.at("10:05:00")
        (event,) = self.actions("EXIT")
        self.assertEqual((event["reason"], event["legs"][0]["side"]), ("TARGET", "BUY"))
        self.assertAlmostEqual(event["pnl"], (401.0 - 376.5) * 1975)

    def test_a_broken_pattern_closes_the_trade(self):
        self.open_nifty_long()
        self.answers["NIFTY"] = BREAK
        self.at("10:15:06")
        self.assertEqual(self.asked[-2:], [("NIFTY", "LONG", 1), ("ITC", "", 1)])
        self.assertEqual(self.actions("EXIT")[0]["reason"], "EMA_PATTERN_BROKEN")

    def test_an_exit_may_be_late_and_looks_at_every_missed_candle(self):
        self.open_nifty_long()
        self.at("10:59:00")  # the 10:00, 10:15 and 10:30 candles passed unseen
        self.assertEqual(self.asked[-1], ("NIFTY", "LONG", 3))

    def test_an_open_trade_stops_waiting_for_a_minute_nobody_traded_in(self):
        self.open_nifty_long()
        self.missing_minutes = {"10:14"}
        self.at("10:15:30")
        self.assertEqual(self.asked[-1][0], "ITC")
        self.at("10:16:01")
        self.assertEqual(self.asked[-1], ("NIFTY", "LONG", 1))

    def test_reasons_not_to_open(self):
        cases = {
            "price already past the stop": lambda: self.price(NIFTY, 25900.0),
            "no current price": lambda: self.store._ltp_snapshots.clear(),
            "prices that cannot belong together": lambda: self.price(NIFTY_FUT, 5000.0),
        }
        for why, prepare in cases.items():
            with self.subTest(why=why):
                self.setUp()
                self.ready("09:46:00")
                self.answers["NIFTY"] = enter("LONG", 25920.0)
                prepare()
                self.at("10:00:06")
                self.assertIsNone(self.position("NIFTY"))
                self.assertEqual(self.store.snapshot_option_subscriptions(), [])

    def test_a_bonus_issue_in_the_history_blocks_new_trades_and_is_reported_once(self):
        self.ready("09:46:00")
        history = self.worker._slots["ITC"].history
        old = history["timestamp"] < pd.Timestamp(YESTERDAY)
        history.loc[old, ["open", "high", "low", "close"]] = 200.0  # halved overnight
        for clock in ("10:00:06", "10:15:06"):
            self.answers["ITC"] = enter("LONG", 390.0)
            self.at(clock)
        self.assertIsNone(self.position("ITC"))
        self.assertEqual([n["action"] for n in self.worker._notices], ["EMA_SWING_PRICE_JUMP"])
        self.assertIn("ITC jumped 50%", self.worker._notices[0]["direction"])

    def test_one_failing_instrument_does_not_stop_the_others(self):
        self.ready()
        good = self.worker.broker.fetch_index_1m_ohlc.side_effect

        def nifty_fails(**kwargs):
            if kwargs["security_id"] == 13:
                raise ValueError("rate limit")
            return good(**kwargs)

        self.worker.broker.fetch_index_1m_ohlc.side_effect = nifty_fails
        self.at("09:45:06")
        self.assertEqual(self.asked, [("ITC", "", 1)])

    def test_missing_candle_history_is_not_a_trade(self):
        self.ready()
        self.answers["NIFTY"] = logic.SwingDecision("HOLD", "NOT_ENOUGH_HISTORY", ready=False)
        self.at("09:45:06")
        self.assertIsNone(self.position("NIFTY"))

    def test_the_real_rule_runs_on_the_workers_candles(self):
        """No stand-in here: real candles go through the real indicators and the real rule."""
        self.at("09:00:02")
        self.open_market()
        self.clock("09:31:00")
        self.worker.poll_safety_checks()
        # Three days are 75 candles, too few for a 200 EMA, so the honest answer is "not ready".
        self.assertEqual(self.worker._decided["NIFTY"], datetime(2027, 1, 6, 9, 15))
        self.assertIsNone(self.position("NIFTY"))


class TestEMASwingOvernight(_SwingCase):
    """A trade must survive every kind of ending, and only ever be closed once."""

    def next_day(self, day):
        """Stop this process and start a new one on ``day``."""
        self.day = day
        self.clock("09:00:00")
        self.events.clear()
        self.asked.clear()
        self.worker = self.start_worker()
        self.at("09:00:02")
        self.open_market()

    def test_the_cutoff_keeps_the_trade_and_the_next_morning_continues_it(self):
        self.open_nifty_long()
        before = self.position("NIFTY")
        self.clock("15:15:00")
        self.worker.run()  # returns because the worker reached STOPPED
        self.assertEqual(self.actions("EXIT"), [])
        self.assertIn("Carried=1", self.worker.summary_text())

        self.next_day(date(2027, 1, 7))
        self.assertEqual(self.position("NIFTY"), before)
        self.assertEqual([name for name, _ in self.worker._owned_open_positions()], ["nifty"])
        self.assertIn("LONG NIFTY-Jan2027-FUT", self.worker._notices[0]["direction"])

    def test_a_gap_through_the_stop_fills_at_the_mornings_price(self):
        self.open_nifty_long()
        self.next_day(date(2027, 1, 7))
        self.price(NIFTY, 25700.0)
        self.price(NIFTY_FUT, 25800.0)
        self.at("09:15:02")
        (event,) = self.actions("EXIT")
        self.assertEqual(event["reason"], "STOP")
        self.assertAlmostEqual(event["pnl"], (25800.0 - 26110.0) * 65)  # far more than the 80 points risked

    def test_before_the_open_neither_stop_nor_loss_limit_acts_on_old_prices(self):
        self.open_nifty_long()
        self.day = date(2027, 1, 7)
        self.clock("09:00:00")
        self.worker = self.start_worker()
        self.price(NIFTY, 20000.0)
        self.price(NIFTY_FUT, 20000.0)
        self.at("09:05:00")
        self.assertFalse(self.worker.is_max_loss_breached()[0])
        self.assertIsNotNone(self.position("NIFTY"))

    def test_a_trade_survives_for_weeks(self):
        self.open_nifty_long()
        self.next_day(date(2027, 1, 22))
        self.assertIsNotNone(self.position("NIFTY"))

    def test_expiry_day_closes_at_1510_and_does_not_roll(self):
        self.open_nifty_long()
        self.next_day(date(2027, 1, 25))
        self.price(NIFTY, 26100.0)
        self.price(NIFTY_FUT, 26101.0)
        self.at("15:09:58")
        self.assertIsNotNone(self.position("NIFTY"))
        self.at("15:10:00")
        self.assertEqual(self.actions("EXIT")[0]["reason"], "EXPIRY")
        self.assertIsNone(self.position("NIFTY"))

    def test_a_contract_that_expired_while_the_runner_was_off_settles_at_the_index(self):
        self.open_nifty_long()
        self.next_day(date(2027, 1, 27))
        self.price(NIFTY, 26200.0)
        self.at("09:15:02")
        (event,) = self.actions("EXIT")
        self.assertAlmostEqual(event["pnl"], (26200.0 - 26110.0) * 65)

    def test_a_new_trade_on_expiry_day_uses_the_next_month(self):
        self.day = date(2027, 1, 25)
        self.price(NIFTY_FEB, 26200.0)
        self.ready("09:46:00")
        self.answers["NIFTY"] = enter("LONG", 25920.0)
        self.at("10:00:06")
        self.assertEqual(self.position("NIFTY").contract_expiry, date(2027, 2, 23))

    def test_restart_within_a_candle_does_not_reopen_a_stopped_trade(self):
        self.open_nifty_long()
        self.price(NIFTY, 25900.0)
        self.at("10:00:20")
        self.worker = self.start_worker()
        self.price(NIFTY, 26000.0)
        self.price(NIFTY_FUT, 26110.0)
        self.at("10:00:40", polls=2)
        self.open_market()
        self.asked.clear()
        self.answers["NIFTY"] = enter("LONG", 25920.0)
        self.at("10:00:50")
        self.assertEqual(self.asked, [])

    def test_removing_an_instrument_from_the_settings_does_not_abandon_its_trade(self):
        self.open_nifty_long()
        with patch.object(master_file, "EMA_SWING_INSTRUMENTS", ("ITC",)):
            self.worker = self.start_worker()
        self.assertEqual(list(self.worker._slots), ["ITC", "NIFTY"])
        self.assertIsNotNone(self.position("NIFTY"))

    def test_a_trade_in_an_unknown_instrument_is_kept_in_the_book(self):
        self.open_nifty_long()
        stranger = replace(self.position("NIFTY"), instrument="GONE")
        save_swing_book(self.book, [stranger], {})
        self.worker = self.start_worker()
        self.assertIn("GONE", self.worker._notices[0]["direction"])
        self.worker._save_book()
        self.assertEqual(load_swing_book(self.book).positions, (stranger,))

    def test_a_damaged_book_opens_nothing_and_is_never_overwritten(self):
        self.book.write_text("{damaged", encoding="utf-8")
        self.worker = self.start_worker()
        self.ready("09:46:00")
        self.answers["NIFTY"] = enter("LONG", 25920.0)
        self.at("10:00:06")
        self.assertIsNone(self.position("NIFTY"))
        self.assertEqual(self.book.read_text(encoding="utf-8"), "{damaged")
        self.assertEqual(self.worker._notices[0]["action"], "EMA_SWING_BOOK_UNREADABLE")
        self.assertTrue(self.worker._prepare_carry("TIME_CUTOFF"))  # nothing is open

    def test_a_disk_problem_alerts_once_and_an_unsaved_trade_is_not_carried(self):
        self.ready("09:46:00")
        self.answers["NIFTY"] = enter("LONG", 25920.0)
        with patch.object(master_file, "save_swing_book", side_effect=OSError("disk full")):
            self.at("10:00:06")
            self.at("10:00:08")
            self.assertEqual([n["action"] for n in self.worker._notices], ["EMA_SWING_BOOK_NOT_SAVED"])
            self.assertFalse(self.worker._prepare_carry("TIME_CUTOFF"))
        self.assertTrue(self.worker._prepare_carry("TIME_CUTOFF"))  # the disk works again
        self.assertEqual(len(load_swing_book(self.book).positions), 1)

    def test_loss_limit_closes_everything_and_ends_the_day(self):
        self.open_nifty_long()
        self.price(NIFTY_FUT, 26110.0 - self.worker.max_loss / 65 - 1)
        breached, total, open_pnl = self.worker.is_max_loss_breached()
        self.assertTrue(breached)
        self.worker.handle_max_loss_and_stop(total, open_pnl)
        self.assertEqual(self.actions("EXIT")[0]["reason"], "MAX_LOSS_BREACH")
        self.assertEqual(load_swing_book(self.book).positions, ())

    def test_which_endings_keep_the_trades(self):
        for reason in ("TIME_CUTOFF", "KEYBOARD_INTERRUPT", "SUPERVISOR_EXCEPTION", "STOP_EVENT"):
            self.assertTrue(self.worker._carries_on_shutdown(reason), reason)
        for reason in ("MAX_LOSS_BREACH", "SOMETHING_NEW"):
            self.assertFalse(self.worker._carries_on_shutdown(reason), reason)


class TestEMASwingIsPaperOnly(_SwingCase):
    """Nothing here may reach a broker, and asking for live must not hurt anyone else."""

    def test_no_order_is_ever_sent_even_if_the_flag_is_forced(self):
        client = MagicMock()
        with patch.object(master_file, "execution_client", client):
            self.worker.live_trading = True
            self.open_nifty_long()
            self.worker.exit_position("TEST")
        client.place_market_order.assert_not_called()
        self.assertEqual(self.actions("EXIT")[0]["mode"], "PAPER")

    def test_a_quiet_share_can_never_look_like_a_broken_feed(self):
        """A broken feed closes every LIVE position of every strategy after 30 seconds."""
        self.open_nifty_long()
        watched = self.store.snapshot_option_subscriptions()
        self.assertEqual({item.security_id for item in watched}, {13, 54749})
        self.assertFalse(any(item.affects_feed_health for item in watched))

    def test_live_setting_leaves_it_on_paper_and_the_others_untouched(self):
        other = MagicMock(spec=master_file.BasePaperStrategyWorker)
        other.strategy_name, other.paper_only, other.live_trading = "Renko", False, False
        store = master_file.SharedMarketDataStore()
        env = {"EMA_SWING_LIVE_TRADING": "true", "RENKO_LIVE_TRADING": "false"}
        with patch.dict(os.environ, env):
            count, audit = master_file._configure_startup_live_trading(
                [self.worker, other], store, master_live=True, client=MagicMock()
            )
        self.assertEqual((count, audit), (0, None))  # not "invalid", which would freeze everyone
        self.assertFalse(self.worker.live_trading)
        self.assertFalse(store.execution_safety.entry_freeze_snapshot()[0])

    def test_it_is_the_only_strategy_without_a_live_order_path(self):
        """Locking another strategy to paper by accident would silently stop its live trading."""
        found, stack = set(), [master_file.BasePaperStrategyWorker]
        while stack:
            worker_class = stack.pop()
            stack.extend(worker_class.__subclasses__())
            if worker_class.paper_only:
                found.add(worker_class.__name__)
        self.assertEqual(found, {"EMASwingWorker"})

    def test_the_dashboard_button_is_refused_before_the_broker_is_touched(self):
        client = MagicMock()
        answer = master_file._live_promotion_refusal(
            self.worker, self.store, client, master_live=True, stop_event=threading.Event(), any_worker_live=False
        )
        self.assertIn("paper only", answer)
        client.ensure_logged_in.assert_not_called()

    def test_it_is_opt_in_and_a_failure_only_costs_this_strategy(self):
        build = master_file._optional_ema_swing_workers
        arguments = (self.store, threading.Event(), MagicMock())
        with patch.dict(os.environ, {"EMA_SWING_ENABLED": "false"}):
            self.assertEqual(build(*arguments), [])
        with patch.dict(os.environ, {"EMA_SWING_ENABLED": "true"}):
            self.assertEqual([worker.strategy_name for worker in build(*arguments)], ["EMASwing"])
            with patch.object(master_file, "load_futures", side_effect=OSError("no file")):
                self.assertEqual(build(*arguments), [])

    def test_reports_show_the_right_profit_sign_for_both_directions(self):
        for direction, stop, now, expected in (("LONG", 25920.0, 26210.0, 6500.0), ("SHORT", 26080.0, 26010.0, 6500.0)):
            with self.subTest(direction=direction):
                self.setUp()
                self.ready("09:46:00")
                self.answers["NIFTY"] = enter(direction, stop)
                self.at("10:00:06")
                self.price(NIFTY_FUT, now)
                ((_name, paper),) = self.worker._owned_open_positions()
                marks = master_file._position_leg_marks(paper, self.store)
                self.assertAlmostEqual(master_file._position_unrealized_pnl(paper, marks), expected)
                self.assertAlmostEqual(self.worker._get_open_position_pnl(), expected)

    def test_notices_reach_telegram_and_the_dashboard(self):
        dashboard = MagicMock()
        dashboard.record.side_effect = RuntimeError("closed")  # must not matter
        self.worker.dashboard_event_sink = dashboard
        self.worker._notice("EMA_SWING_TEST", "hello")
        with patch.object(master_file.BasePaperStrategyWorker, "wait_for_next_poll"):
            self.worker.wait_for_next_poll()
        self.assertEqual([event["action"] for event in self.events], ["EMA_SWING_TEST"])
        self.assertEqual(self.worker._notices, [])


def replay_worker(minutes, name, first_day, carry_pct=6.5):
    """Run the REAL worker over recorded candles and return its finished trades.

    Every day is a new process, so the swing book has to carry each trade over. Inside a
    minute the worker sees the opening price, then the price worst for the trade, then the
    best one, which is the order the backtest assumes. A level that lies inside the minute
    is shown exactly, because a real price would pass through it.
    """
    import ema_swing_futures_backtest as backtest

    key = {"NIFTY": NIFTY, "BANKNIFTY": ("IDX_I", 25)}[name]
    minutes = minutes.reset_index(drop=True)
    stamps = minutes["timestamp"]
    days = sorted(stamps.dt.date.unique())
    expiries = backtest.monthly_expiry_dates(days, name)
    clock = {}
    trades, entry = [], None

    def candles(*, lookback_days, **_kwargs):
        now = clock["now"].replace(tzinfo=None)
        first = pd.Timestamp(now.date()) - pd.Timedelta(days=lookback_days)
        return minutes.iloc[stamps.searchsorted(first) : stamps.searchsorted(pd.Timestamp(now).floor("min"))]

    with tempfile.TemporaryDirectory() as folder:
        listing = Path(folder) / "all_instrument 1.csv"
        listing.write_text(
            INSTRUMENTS.splitlines()[0]
            + "".join(f"\nNSE,D,{9000 + i},FUTIDX,26000,{name},N,65.0,{day}" for i, day in enumerate(expiries)),
            encoding="utf-8",
        )
        with (
            patch.object(master_file, "_ist_now", lambda: clock["now"]),
            patch.object(master_file, "EMA_SWING_BOOK_FILE", str(Path(folder) / "book.json")),
            patch.object(master_file, "EMA_SWING_INSTRUMENTS", (name,)),
            patch.object(master_file, "INSTRUMENT_MASTER_GLOB", str(listing)),
            patch.object(master_file, "EMA_SWING_RETRY_SECONDS", 0.0),
            patch.object(master_file, "validate_ohlc_frame", lambda value: value),
        ):
            for day in [day for day in days if day >= first_day]:

                def at(text, day=day):
                    moment = datetime.fromisoformat(f"{day} {text}")
                    clock["now"] = moment.replace(tzinfo=master_file.IST_TIMEZONE)

                at("09:00:00")
                store = master_file.SharedMarketDataStore()
                broker = MagicMock()
                broker.fetch_index_1m_ohlc.side_effect = candles
                broker.fetch_ltp_map.return_value = {}
                worker = master_file.EMASwingWorker(store, threading.Event(), broker)
                worker.max_loss = float("inf")  # the backtest has no limit over all instruments
                slot = worker._slots[name]
                worker.poll_safety_checks()
                today = minutes[stamps.dt.date == day]
                store.update("1", today.iloc[:1])

                def poll(price, text, store=store, worker=worker, slot=slot, at=at, day=day):
                    nonlocal entry
                    at(text)
                    store.update_ltp_map({key: float(price)})
                    for contract in slot.underlying.contracts:
                        future = backtest.future_price(float(price), day, contract.expiry, carry_pct)
                        store.update_ltp_map({(contract.exchange_segment, contract.security_id): future})
                    before, booked = slot.position, worker.realized_pnl
                    worker.poll_safety_checks()
                    if before is not None and slot.position is None:
                        trades.append((before, entry, clock["now"], price, worker.realized_pnl - booked))
                    elif slot.position is not None and before is None:
                        entry = clock["now"]

                for row in today.itertuples():
                    minute = f"{row.timestamp:%H:%M}"
                    if minute >= "15:15":
                        break
                    decides = row.timestamp.minute % 15 == 0
                    if slot.position is None and not decides:
                        continue
                    poll(row.open, f"{minute}:06")
                    if slot.position is None:
                        continue
                    trade = slot.position
                    long = trade.direction == "LONG"
                    for price, level in ((row.low if long else row.high, trade.stop),
                                         (row.high if long else row.low, trade.target)):
                        if slot.position is not None:
                            inside = min(row.open, price) <= level <= max(row.open, price)
                            poll(level if inside else price, f"{minute}:30")
                assert worker._prepare_carry("TIME_CUTOFF")
    return [
        (
            trade.direction, f"{entry:%Y-%m-%d %H:%M}", round(trade.entry_underlying, 2), round(trade.stop, 2),
            round(trade.target, 2), trade.contract_expiry, f"{left:%Y-%m-%d %H:%M}", round(float(price), 2), round(pnl),
        )
        for trade, entry, left, price, pnl in trades
    ]


def replay_backtest(minutes, name, first_day, carry_pct=6.5):
    """The same trades from the backtest, in the same shape."""
    import ema_swing_futures_backtest as backtest

    replay = backtest.Replay(name, minutes, 65, backtest.LOGIC.EMASwingConfig())
    settings = backtest.Settings(carry_pct=carry_pct)
    return [
        (
            trade.direction, f"{trade.entry_time:%Y-%m-%d %H:%M}", round(trade.entry_spot, 2), round(trade.stop, 2),
            round(trade.target, 2), trade.expiry, f"{trade.exit_time:%Y-%m-%d %H:%M}", round(trade.exit_spot, 2),
            round(backtest.trade_rupees(trade, settings)[1]),
        )
        for trade in replay.run(first_day)
    ]


class TestWorkerAndBacktestAgree(unittest.TestCase):
    """The published results are only worth something if the worker really trades that way."""

    def test_same_trades_on_the_same_candles(self):
        backtests = str(Path(__file__).resolve().parents[3] / "backtest_files")
        if backtests not in sys.path:
            sys.path.insert(0, backtests)
        # Seed 184 gives both directions, an overnight hold, a stop and a broken pattern.
        rng = np.random.default_rng(184)
        days = pd.bdate_range("2026-09-01", periods=22)
        opens = [day + pd.Timedelta(hours=9, minutes=15) for day in days]
        stamps = [stamp for first in opens for stamp in pd.date_range(first, periods=375, freq="1min")]
        steps = rng.normal(0, 0.0005, len(stamps))
        steps[::375] += rng.normal(0, 0.006, len(days))  # overnight gaps
        close = 26000 * np.exp(np.cumsum(steps))
        opened = np.r_[26000.0, close[:-1]]
        opened[::375] = close[::375]
        frame = pd.DataFrame({"timestamp": stamps, "open": opened, "close": close})
        frame["high"] = frame[["open", "close"]].max(axis=1) + 2
        frame["low"] = frame[["open", "close"]].min(axis=1) - 2
        frame[["open", "high", "low", "close"]] = frame[["open", "high", "low", "close"]].round(2)
        first_day = days[12].date()
        expected = replay_backtest(frame, "NIFTY", first_day)
        self.assertEqual(len(expected), 5)
        self.assertTrue(any(trade[1][:10] != trade[6][:10] for trade in expected), "no trade was held overnight")
        self.assertEqual(replay_worker(frame, "NIFTY", first_day), expected)


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
