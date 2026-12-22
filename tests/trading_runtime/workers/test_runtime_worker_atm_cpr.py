"""Tests for ``trading_runtime/workers/atm.py``: the CPR Algo 3, CPR Algo 4 and CPR AI (Trend-Day
Rider) workers.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import sys
import threading
import unittest
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from dependencies.execution_ledger import OrderAttempt
from tests.trading_runtime.runtime_test_support import (
    _TREND_DAY_CANDIDATE,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestCPRAlgo3StrategyWorker(unittest.TestCase):
    """
    CPR Algo 3 worker WIRING: observation-strike selection, signal dispatch into
    the shared ATM `enter_position` path, "no fetch while in a position", and the
    spot target/stop exit. Algo 3's multi-instrument decision LOGIC is covered by
    the generator's own suite (signal_generators/cpr_strategy/), so the generator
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
    (tests/signal_generators/cpr_strategy/test_cpr_algo4_signal_generator.py).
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


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
