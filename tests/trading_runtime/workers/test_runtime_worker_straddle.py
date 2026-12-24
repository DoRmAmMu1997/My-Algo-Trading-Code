"""Tests for ``trading_runtime/workers/straddle.py``: the Short Straddle VWAP worker.

The rule itself (VWAP, below/above) is tested next to the generator. These tests
cover what the worker adds: WHEN it decides, WHICH strike it uses, the short-side
books, and -- most important -- that a live entry or exit can never leave one
unprotected leg unnoticed. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached as ``master_file``.
"""

import os
import sys
import threading
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from dependencies.broker_contract import OrderResult, OrderStatus
from tests.trading_runtime.runtime_test_support import _FakeShoonya, master_file

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule

DAY = "2026-12-24"
LOT = 65
BELOW, ABOVE = 90.0, 115.0  # per-leg close of a bar under / over the pair's VWAP


def _security_id(strike, side):
    """23,500 CE -> 235001, 23,500 PE -> 235002: readable ids for the fake market."""
    return int(strike) * 10 + (1 if side == "CE" else 2)


class _StraddleCase(unittest.TestCase):
    """A worker with a fake clock, fake option candles and fake option prices.

    How a test tells its story: put candles in ``self.bars``, option prices in
    ``self.price(...)``, NIFTY in ``self.spot(...)``, then call
    ``self.poll("09:25:06")`` to let the worker act as if it were that time. What it
    did is in the worker's books and in ``self.events`` (what Telegram would get).
    """

    def setUp(self):
        """A flat paper worker at 09:20:06, NIFTY at 23,510, both test strikes priced."""
        self.now = datetime.fromisoformat(f"{DAY} 09:20:06").replace(tzinfo=master_file.IST_TIMEZONE)
        clock = patch.object(master_file, "_ist_now", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

        self.store = master_file.SharedMarketDataStore()
        self.bars = {}  # strike -> {bar start: per-leg close}
        self.fetches = []  # security ids whose candles were requested
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        broker.fetch_index_1m_ohlc.side_effect = self._candles
        self.worker = master_file.ShortStraddleVWAPWorker(
            store=self.store, stop_event=threading.Event(), broker=broker
        )
        self.expiry = date.today() + timedelta(days=3)
        resolver = MagicMock()
        resolver.get_current_week_expiry.return_value = self.expiry
        resolver.get_atm_option.side_effect = self._contract
        self.worker.contract_resolver = resolver
        self.events = []
        self.worker.trade_event_queue = MagicMock()
        self.worker.trade_event_queue.put_nowait.side_effect = self.events.append

        self.spot(23510.0)
        for strike in (23500, 23600):
            self.price(strike, 100.0, 90.0)

    def _contract(self, spot, direction, expiry_date=None):
        """Stand-in for the real strike lookup: the 50-point strike nearest ``spot``."""
        side = "CE" if direction == "LONG" else "PE"
        strike = round(spot / 50) * 50
        return {
            "security_id": _security_id(strike, side),
            "exchange_segment": master_file.OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": f"NIFTY-{strike}-{side}",
            "option_type": side,
            "strike": float(strike),
            "expiry_date": expiry_date,
            "lot_size": LOT,
        }

    def _candles(self, *, security_id, include_volume, drop_impossible, **_kwargs):
        """Stand-in for Dhan's candle request, built from ``self.bars``. CE and PE get
        the same price, which keeps "below" and "above" the VWAP easy to see.
        """
        self.assertTrue(include_volume and drop_impossible)
        self.fetches.append(security_id)
        rows = []
        for start, close in self.bars.get(security_id // 10, {}).items():
            first = pd.Timestamp(f"{DAY} {start}")
            rows += [
                {"timestamp": first + pd.Timedelta(minutes=i), "open": close, "high": close,
                 "low": close, "close": close, "volume": 100.0}
                for i in range(5)
            ]
        return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])

    def spot(self, value):
        """Set NIFTY's current price."""
        key = (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID)
        self.store.update_ltp_map({key: value})

    def price(self, strike, ce, pe):
        """Set the current market price of both options of one strike."""
        segment = master_file.OPTION_EXCHANGE_SEGMENT
        self.store.update_ltp_map(
            {(segment, _security_id(strike, "CE")): ce, (segment, _security_id(strike, "PE")): pe}
        )

    def poll(self, clock):
        """Run one trading step at ``clock`` (HH:MM:SS), as the run loop would."""
        self.now = datetime.fromisoformat(f"{DAY} {clock}").replace(tzinfo=master_file.IST_TIMEZONE)
        self.worker._next_candle_fetch_ts = 0.0
        self.worker._next_exit_try_ts = 0.0
        self.worker._trade_step()

    def open_paper_straddle(self):
        """Get into a trade at 09:25 on the 23,500 strike: CE sold at 100, PE at 90."""
        self.bars[23500] = {"09:15": 100.0, "09:20": BELOW}
        self.poll("09:25:06")
        self.assertTrue(self.worker.ce_pos.active and self.worker.pe_pos.active)

    def actions(self, action):
        """Every published event of one kind, oldest first."""
        return [event for event in self.events if event["action"] == action]


class TestShortStraddleDecisions(_StraddleCase):
    """Timing, strike choice and re-entry, all in paper mode."""

    def test_settings_and_registration(self):
        self.assertEqual(master_file.STRATEGY_ENV_PREFIX["ShortStraddleVWAP"], "SHORT_STRADDLE")
        self.assertEqual(
            master_file._PNL_SHEET_ROW_LABELS["ShortStraddleVWAP"], "Short Straddle VWAP Strategy"
        )
        self.assertFalse(self.worker.live_trading)
        self.assertEqual(
            master_file.SHORT_STRADDLE_MAX_LOSS,
            master_file.SHORT_STRADDLE_MAX_LOSS_PER_LOT * master_file.SHORT_STRADDLE_LOTS,
        )
        self.assertEqual((self.worker.trading_start_hour, self.worker.trading_start_minute), (9, 20))
        self.assertEqual((self.worker.square_off_hour, self.worker.square_off_minute), (15, 15))
        self.assertEqual(master_file._live_config_errors(self.worker, "SHORT_STRADDLE"), ())

    def test_live_refuses_a_malformed_loss_limit(self):
        with patch.dict(os.environ, {"SHORT_STRADDLE_MAX_LOSS_PER_LOT": "5,000"}):
            self.assertTrue(master_file._live_config_errors(self.worker, "SHORT_STRADDLE"))

    def test_sells_both_legs_at_the_atm_strike_and_announces_one_entry(self):
        self.open_paper_straddle()
        for pos, side, price in ((self.worker.ce_pos, "CE", 100.0), (self.worker.pe_pos, "PE", 90.0)):
            self.assertEqual(pos.option_strike, 23500.0)
            self.assertEqual(pos.option_right, side)
            self.assertEqual(pos.option_opening_side, "SELL")
            self.assertEqual(pos.quantity, LOT)
            self.assertEqual(pos.entry_trade_price, price)
            self.assertEqual(pos.option_expiry, self.expiry)
        (entry,) = self.actions("ENTRY")
        self.assertEqual([leg["side"] for leg in entry["legs"]], ["SELL", "SELL"])
        self.assertEqual(entry["mode"], "PAPER")
        self.assertEqual([slot for slot, _ in self.worker._owned_open_positions()], ["ce_pos", "pe_pos"])

    def test_first_decision_uses_the_0915_candle(self):
        self.bars[23500] = {"09:15": 100.0}
        self.poll("09:20:06")
        self.assertEqual(self.worker._decided_bar, pd.Timestamp(f"{DAY} 09:15"))

    def test_nothing_is_fetched_before_the_candle_is_official(self):
        self.poll("09:20:02")  # Dhan may still revise the 09:19 minute
        self.poll("09:19:59")  # the 09:15 candle is still forming
        self.assertEqual(self.fetches, [])

    def test_one_decision_per_candle(self):
        self.bars[23500] = {"09:15": 100.0}
        self.poll("09:20:06")
        self.poll("09:20:08")
        self.assertEqual(len(self.fetches), 2)  # one CE and one PE request, once

    def test_late_candles_are_asked_for_again_but_not_every_poll(self):
        self.bars[23500] = {"09:15": 100.0}  # 09:20 has not arrived
        self.poll("09:25:06")
        self.worker._trade_step()  # two seconds later: too soon to ask again
        self.assertEqual(len(self.fetches), 2)
        self.bars[23500]["09:20"] = BELOW
        self.poll("09:25:12")
        self.assertTrue(self.worker.ce_pos.active)

    def test_an_old_candle_never_opens_a_trade(self):
        self.bars[23500] = {"09:15": 100.0, "09:20": BELOW}
        self.poll("09:26:01")  # 61 seconds after the 09:25 close, e.g. a restart
        self.assertEqual(self.fetches, [])
        self.assertFalse(self.worker.ce_pos.active)

    def test_an_exit_is_honoured_however_late_the_candle_is(self):
        self.open_paper_straddle()
        self.poll("09:30:06")  # 09:25 candle missing: hold
        self.assertTrue(self.worker.ce_pos.active)
        self.bars[23500]["09:25"] = ABOVE
        self.poll("09:33:40")
        self.assertFalse(self.worker.ce_pos.active or self.worker.pe_pos.active)

    def test_a_failed_fetch_keeps_the_trade_open_and_is_retried(self):
        self.open_paper_straddle()
        self.bars[23500]["09:25"] = ABOVE
        with patch.object(self.worker.broker, "fetch_index_1m_ohlc", side_effect=ValueError("rate limit")):
            self.poll("09:30:06")
        self.assertTrue(self.worker.ce_pos.active)
        self.poll("09:30:12")
        self.assertFalse(self.worker.ce_pos.active)

    def test_strike_is_locked_in_a_trade_and_repicked_when_flat(self):
        self.open_paper_straddle()
        self.spot(23610.0)
        self.bars[23600] = {"09:15": 100.0, "09:20": 100.0, "09:25": 100.0, "09:30": BELOW}
        self.bars[23500]["09:25"] = ABOVE
        self.fetches.clear()
        self.poll("09:30:06")  # exit is judged on the strike we HOLD
        self.assertEqual(self.fetches, [235001, 235002])
        self.assertFalse(self.worker.ce_pos.active)

        self.poll("09:30:20")  # same candle: no second action
        self.assertEqual(len(self.actions("ENTRY")), 1)
        self.poll("09:35:06")  # next candle: re-entry at the NEW nearest strike
        self.assertEqual(self.worker.ce_pos.option_strike, 23600.0)
        self.assertEqual(self.worker.pe_pos.option_strike, 23600.0)

    def test_different_listed_strikes_are_not_a_straddle(self):
        self.worker.contract_resolver.get_atm_option.side_effect = lambda spot, direction, expiry_date=None: (
            self._contract(spot + (50 if direction == "SHORT" else 0), direction, expiry_date)
        )
        self.assertIsNone(self.worker._pick_atm_pair())

    def test_no_price_for_one_leg_means_no_trade_and_no_leftover_subscription(self):
        # NIFTY moved to 23,700, a strike whose PE has never printed a price.
        self.spot(23710.0)
        self.store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, _security_id(23700, "CE")): 100.0})
        self.bars[23700] = {"09:15": 100.0, "09:20": BELOW}
        self.poll("09:25:06")
        self.assertEqual(self.worker.signal_count, 1)
        self.assertFalse(self.worker.ce_pos.active or self.worker.pe_pos.active)
        self.assertEqual(self.store.snapshot_option_subscriptions(), [])


class TestShortStraddleBooks(_StraddleCase):
    """A short position earns when prices FALL; the books must agree."""

    def test_falling_premiums_are_a_profit(self):
        self.open_paper_straddle()
        self.price(23500, 80.0, 85.0)
        self.assertAlmostEqual(self.worker._get_open_position_pnl(), (20 + 5) * LOT)
        self.worker.exit_position("TEST")
        self.assertAlmostEqual(self.worker.realized_pnl, 25 * LOT)
        self.assertEqual(self.worker.completed_trades, 1)
        (event,) = self.actions("EXIT")
        self.assertAlmostEqual(event["pnl"], 25 * LOT)
        self.assertEqual([leg["side"] for leg in event["legs"]], ["BUY", "BUY"])
        self.assertEqual(self.store.snapshot_option_subscriptions(), [])
        self.assertEqual(self.worker._get_open_position_pnl(), 0.0)

    def test_rising_premiums_trip_the_daily_loss_limit_and_stop_the_worker(self):
        self.open_paper_straddle()
        points = self.worker.max_loss / LOT
        self.price(23500, 100.0 + points / 2 + 1, 90.0 + points / 2 + 1)
        breached, total, open_pnl = self.worker.is_max_loss_breached()
        self.assertTrue(breached)
        self.worker.handle_max_loss_and_stop(total, open_pnl)
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.actions("EXIT")[0]["reason"], "MAX_LOSS_BREACH")
        self.assertIs(self.worker.lifecycle.snapshot().state, master_file.LifecycleState.STOPPED)

    def test_loss_limit_is_checked_again_between_the_two_candle_requests(self):
        """Each request may block for 10 seconds; an unhedged trade cannot wait for both."""
        self.open_paper_straddle()

        def slow_first_request(contract):
            self.fetches.append(contract["security_id"])
            self.price(23500, 500.0, 500.0)  # the market ran away meanwhile
            return pd.DataFrame()

        self.fetches.clear()
        with patch.object(self.worker, "_fetch_option_candles", side_effect=slow_first_request):
            self.poll("09:30:06")
        self.assertEqual(self.fetches, [_security_id(23500, "CE")])
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.actions("EXIT")[0]["reason"], "MAX_LOSS_BREACH")

    def test_run_loop_squares_off_at_1515_and_ends(self):
        self.open_paper_straddle()
        self.now = self.now.replace(hour=15, minute=15, second=0)
        self.worker.run()  # returns only because the worker reached STOPPED
        self.assertEqual(self.actions("EXIT")[0]["reason"], "TIME_CUTOFF")
        self.assertIn("Trades=1 | RealizedPnL=", self.worker.summary_text())

    def test_run_loop_waits_before_0920_and_survives_an_error(self):
        steps = []
        self.now = self.now.replace(hour=9, minute=19, second=0)

        def next_poll():
            steps.append(self.now)
            if len(steps) == 1:
                self.assertEqual(self.fetches, [])
                self.now = self.now.replace(minute=20, second=6)
            else:
                self.worker.stop_event.set()

        with (
            patch.object(self.worker, "wait_for_next_poll", side_effect=next_poll),
            patch.object(self.worker, "_trade_step", side_effect=RuntimeError("boom")) as step,
        ):
            self.worker.run()
        step.assert_called_once()
        self.assertEqual(len(steps), 2)


class TestShortStraddleLiveSafety(_StraddleCase):
    """Real orders against a fake broker: one naked leg must never be left behind."""

    def setUp(self):
        """Switch the worker to live, with an entry signal waiting at 09:25."""
        super().setUp()
        self.worker.live_trading = True
        self.bars[23500] = {"09:15": 100.0, "09:20": BELOW}

    def trade(self, client, clock="09:25:06"):
        """Run one poll with ``client`` as the broker."""
        with patch.object(master_file, "execution_client", client):
            self.poll(clock)

    @staticmethod
    def sides(client):
        """The orders a fake broker received, as [("CE", "SELL"), ...]."""
        return [(symbol.rsplit("-", 1)[1], side) for symbol, side, _qty in client.calls]

    def test_both_legs_fill_and_close_at_broker_prices(self):
        client = _FakeShoonya(fill_prices=[101.0, 91.0, 81.0, 86.0])
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("PE", "SELL")])
        self.assertTrue(self.worker.ce_pos.live_leg.entry_complete)
        specs = [self.worker.ce_pos.live_leg.spec, self.worker.pe_pos.live_leg.spec]
        self.assertEqual([spec.role for spec in specs], ["C", "P"])
        self.assertEqual(len({spec.correlation_id for spec in specs}), 1)

        self.bars[23500]["09:25"] = ABOVE
        self.trade(client, "09:30:06")
        self.assertEqual(self.sides(client)[2:], [("CE", "BUY"), ("PE", "BUY")])
        self.assertAlmostEqual(self.worker.realized_pnl, (101 - 81 + 91 - 86) * LOT)
        self.assertEqual(self.actions("EXIT")[0]["mode"], "LIVE")
        self.assertEqual(self.store.execution_ledger.active_states(), ())

    def test_ce_refused_sends_no_pe_order_and_simulates_the_pair(self):
        client = _FakeShoonya(fail_on=lambda symbol, side: True)
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL")])
        self.assertIsNone(self.worker.ce_pos.live_leg)
        self.assertTrue(self.worker.ce_pos.active and self.worker.pe_pos.active)
        self.assertEqual(self.actions("ENTRY")[0]["mode"], "PAPER_FALLBACK")

        exit_client = _FakeShoonya()
        with patch.object(master_file, "execution_client", exit_client):
            self.worker.exit_position("TEST")
        self.assertEqual(exit_client.calls, [])  # nothing real was open to buy back
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.actions("EXIT")[0]["mode"], "PAPER_FALLBACK")

    def test_pe_refused_buys_the_ce_back_and_books_the_real_loss(self):
        client = _FakeShoonya(
            fail_on=lambda symbol, side: symbol.endswith("PE"), fill_prices=[100.0, 0.0, 102.0]
        )
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("PE", "SELL"), ("CE", "BUY")])
        # The real CE round trip lost 2 points; it must count towards the limit.
        self.assertAlmostEqual(self.worker.realized_pnl, -2.0 * LOT)
        self.assertEqual(self.actions("EXIT")[0]["reason"], "PE_LEG_FAILED")
        self.assertEqual(self.store.execution_ledger.active_states(), ())
        # Only now, with the broker proven flat, is the pair simulated.
        self.assertEqual([event["mode"] for event in self.actions("ENTRY")], ["LIVE", "PAPER_FALLBACK"])
        self.assertIsNone(self.worker.ce_pos.live_leg)
        self.assertTrue(self.worker.pe_pos.active)

    def test_pe_refused_and_ce_buy_back_refused_keeps_retrying_and_never_simulates(self):
        client = _FakeShoonya(fail_on=lambda symbol, side: symbol.endswith("PE") or side == "BUY")
        self.trade(client)
        self.assertTrue(self.worker.ce_pos.active)
        self.assertFalse(self.worker.pe_pos.active)
        self.assertEqual(len(self.actions("ENTRY")), 1)
        self.assertEqual(len(self.actions("EXIT_FAILED")), 1)

        recovered = _FakeShoonya()
        self.trade(recovered, "09:25:08")  # the very next poll, not the next candle
        self.assertEqual(self.sides(recovered), [("CE", "BUY")])
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.worker.completed_trades, 1)

    def partial_seller(self, right, filled, fill_prices):
        """A broker that sells only ``filled`` units of one leg and cancels the rest.

        Every other order fills. ``fill_prices`` are used up one per order, in order.
        """
        prices = list(fill_prices)

        class PartialSell(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                self.calls.append((symbol, side, quantity))
                partial = side == "SELL" and symbol.endswith(right)
                done = filled if partial else quantity
                return OrderResult(
                    order_id=f"ORD-{len(self.calls)}", requested_quantity=quantity, filled_quantity=done,
                    remaining_quantity=quantity - done,
                    status=OrderStatus.PARTIAL if partial else OrderStatus.FILLED,
                    broker_state="CANCELLED" if partial else "FILLED", reason="simulated",
                    average_fill_price=prices[len(self.calls) - 1],
                )

        return PartialSell()

    def test_finished_partial_ce_is_closed_at_once_and_its_loss_is_booked(self):
        """The broker sold 25 and cancelled the rest: buy back exactly 25, and book it."""
        client = self.partial_seller("CE", 25, [100.0, 104.0])
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("CE", "BUY")])  # the PE is never sent
        self.assertEqual(client.calls[1][2], 25)
        self.assertAlmostEqual(self.worker.realized_pnl, -4.0 * 25)  # counts towards the loss limit
        self.assertAlmostEqual(self.actions("EXIT")[0]["pnl"], -4.0 * 25)
        self.assertEqual(self.actions("ENTRY")[0]["quantity"], 25)
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.store.execution_ledger.active_states(), ())
        self.assertEqual(self.worker._orphan_live_legs, [])

    def test_finished_partial_pe_closes_both_legs_at_their_own_quantities(self):
        client = self.partial_seller("PE", 40, [100.0, 90.0, 101.0, 92.0])
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("PE", "SELL"), ("CE", "BUY"), ("PE", "BUY")])
        self.assertEqual([qty for _symbol, _side, qty in client.calls], [LOT, LOT, LOT, 40])
        self.assertAlmostEqual(self.worker.realized_pnl, -1.0 * LOT - 2.0 * 40)
        self.assertEqual(self.worker.completed_trades, 1)
        self.assertEqual(self.store.execution_ledger.active_states(), ())

    def unclear_pe(self, *, fill_price=0.0):
        """Get into the hardest state: the CE is bought back, the PE order is unanswered.

        Returns the fake broker. Set ``client.answer`` to an OrderResult to let the
        broker finally say what happened to the PE sale (it is asked by order id).
        """

        class SlowAnswer(_FakeShoonya):
            answer = None

            def get_order_status(self, order_id, *, requested_quantity):
                return self.answer or OrderResult(
                    order_id=order_id, requested_quantity=requested_quantity, filled_quantity=0,
                    remaining_quantity=requested_quantity, status=OrderStatus.UNKNOWN,
                    broker_state="UNKNOWN", reason="no answer yet",
                )

        client = SlowAnswer(
            result_status=lambda symbol, side: (
                OrderStatus.UNKNOWN if symbol.endswith("PE") and side == "SELL" else OrderStatus.FILLED
            ),
            fill_prices=[100.0, 0.0, 100.0, fill_price],
        )
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("PE", "SELL"), ("CE", "BUY")])
        self.assertEqual(self.worker.realized_pnl, 0.0)  # the CE round trip was free
        return client

    @staticmethod
    def pe_answer(filled, price, status):
        """What the broker finally reports about the PE sale."""
        return OrderResult(
            order_id="ORD-2", requested_quantity=LOT, filled_quantity=filled, remaining_quantity=LOT - filled,
            status=status, broker_state=status.value, reason="late answer", average_fill_price=price,
        )

    def sweep(self, client):
        """One due retry of the shared orphan sweep, as the run loop would do it."""
        with patch.object(master_file, "execution_client", client):
            self.worker._sweep_orphan_live_legs(force=True)

    def subscribed(self):
        """Security ids whose prices the feed is still keeping current for us."""
        return {item.security_id for item in self.store.snapshot_option_subscriptions()}

    def test_an_unanswered_order_counts_at_its_worst_towards_the_loss_limit(self):
        """It may be a full short position, so a rise must hurt; a fall proves nothing."""
        self.unclear_pe()
        self.assertEqual(self.subscribed(), {_security_id(23500, "PE")})  # still needs a live price
        self.price(23500, 100.0, 10.0)
        self.assertEqual(self.worker._get_open_position_pnl(), 0.0)
        self.price(23500, 100.0, 190.0)  # sold near 90, so 100 points against us
        self.assertAlmostEqual(self.worker._get_open_position_pnl(), -100.0 * LOT)
        self.assertTrue(self.worker.is_max_loss_breached()[0])

    def test_a_late_fill_is_bought_back_and_booked_exactly_once(self):
        client = self.unclear_pe(fill_price=97.0)
        client.answer = self.pe_answer(LOT, 91.0, OrderStatus.FILLED)
        self.sweep(client)
        self.assertEqual(self.sides(client)[3:], [("PE", "BUY")])
        self.assertAlmostEqual(self.worker.realized_pnl, (91.0 - 97.0) * LOT)
        self.assertAlmostEqual(self.actions("EXIT")[-1]["pnl"], (91.0 - 97.0) * LOT)
        self.assertEqual(self.worker.completed_trades, 2)  # the CE alone, then the PE alone
        for _ in range(3):
            self.sweep(client)
        self.assertAlmostEqual(self.worker.realized_pnl, (91.0 - 97.0) * LOT)
        self.assertEqual(len(self.actions("EXIT")), 2)
        self.assertEqual(self.subscribed(), set())
        self.assertTrue(self.worker._shutdown_exposure_is_flat())

    def test_a_late_partial_fill_is_booked_at_the_quantity_really_sold(self):
        client = self.unclear_pe(fill_price=95.0)
        answer = self.pe_answer(25, 90.0, OrderStatus.PARTIAL)
        client.answer = replace(answer, broker_state="CANCELLED")  # partly filled, and finished
        self.sweep(client)
        self.assertEqual(client.calls[-1][1:], ("BUY", 25))
        self.assertAlmostEqual(self.worker.realized_pnl, -5.0 * 25)

    def test_an_answer_that_comes_at_once_does_not_lose_the_ce(self):
        """The PE is settled while the CE is sold but not yet in the books."""

        class QuickAnswer(_FakeShoonya):
            def get_order_status(self, order_id, *, requested_quantity):
                return TestShortStraddleLiveSafety.pe_answer(LOT, 90.0, OrderStatus.FILLED)

        client = QuickAnswer(
            result_status=lambda symbol, side: (
                OrderStatus.UNKNOWN if symbol.endswith("PE") and side == "SELL" else OrderStatus.FILLED
            ),
            fill_prices=[100.0, 0.0, 93.0, 104.0],
        )
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("PE", "SELL"), ("PE", "BUY"), ("CE", "BUY")])
        self.assertAlmostEqual(self.worker.realized_pnl, (90.0 - 93.0 + 100.0 - 104.0) * LOT)
        self.assertEqual(self.worker.completed_trades, 2)
        self.assertEqual(self.subscribed(), set())
        self.assertTrue(self.worker._shutdown_exposure_is_flat())

    def test_a_late_rejection_books_no_trade(self):
        client = self.unclear_pe()
        client.answer = self.pe_answer(0, 0.0, OrderStatus.REJECTED)
        self.sweep(client)
        self.assertEqual(len(client.calls), 3)  # nothing was sold, so nothing is bought
        self.assertEqual(self.worker.completed_trades, 1)
        self.assertEqual(self.subscribed(), set())
        self.assertTrue(self.worker._shutdown_exposure_is_flat())

    def test_a_late_fill_joins_a_ce_exit_that_is_still_unfinished(self):
        """Both legs of one entry end up in ONE booked trade, once both are flat."""
        client = self.unclear_pe(fill_price=95.0)
        ce_leg = next(iter(self.worker._unclear_legs.values()))
        self.assertEqual(ce_leg.side, "PE")
        self.worker.ce_pos = master_file.PaperPosition(
            active=True, symbol="CE", quantity=LOT, entry_trade_price=100.0, option_right="CE",
            option_strike=23500.0, option_expiry=self.expiry, option_security_id=235001,
            option_exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT, option_opening_side="SELL",
        )
        self.worker._pending_exit_reason = "PE_LEG_FAILED"
        client.answer = self.pe_answer(LOT, 90.0, OrderStatus.FILLED)
        real_close = self.worker._close_leg
        with patch.object(
            self.worker, "_close_leg", side_effect=lambda side, pos: real_close(side, pos) if side == "PE" else None
        ):
            self.sweep(client)
        self.assertEqual(self.worker.completed_trades, 1)  # not booked yet: the CE is open
        self.worker.exit_position("RETRY")
        self.assertEqual(self.worker.completed_trades, 2)
        self.assertAlmostEqual(self.worker.realized_pnl, (100.0 - 100.0 + 90.0 - 95.0) * LOT)

    def test_a_failed_booking_never_ends_the_worker_thread(self):
        """The sweep runs outside the run loop's safety net."""
        client = self.unclear_pe(fill_price=95.0)
        client.answer = self.pe_answer(LOT, 90.0, OrderStatus.FILLED)
        with patch.object(self.worker, "_open_position", side_effect=RuntimeError("boom")):
            self.sweep(client)

    def test_price_feed_stays_until_a_partly_sold_pe_is_really_closed(self):
        """Without the feed, max loss would keep judging a naked short by a frozen price."""

        class NoBuyBack(_FakeShoonya):
            def place_market_order(self, symbol, side, quantity, **kwargs):
                if side == "BUY" or symbol.endswith("CE"):
                    return super().place_market_order(symbol, side, quantity, **kwargs)
                self.calls.append((symbol, side, quantity))
                return OrderResult(
                    order_id="PE-PARTIAL", requested_quantity=quantity, filled_quantity=40,
                    remaining_quantity=quantity - 40, status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED", reason="terminal partial entry",
                )

        self.trade(NoBuyBack(fail_on=lambda symbol, side: side == "BUY" and symbol.endswith("PE")))
        self.assertTrue(self.worker.pe_pos.active)
        self.assertIn(_security_id(23500, "PE"), self.subscribed())

        self.trade(_FakeShoonya(), "09:25:08")
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.subscribed(), set())

    def test_an_error_while_selling_the_pe_still_buys_the_ce_back(self):
        """The CE is real by then; losing track of it would leave a naked short."""
        client = _FakeShoonya()
        real_order = self.worker._place_real_leg

        def explode_on_pe_entry(side, leg, *, opens_exposure):
            if opens_exposure and leg["option_type"] == "PE":
                raise ValueError("ledger refused the leg")
            return real_order(side, leg, opens_exposure=opens_exposure)

        with patch.object(self.worker, "_place_real_leg", side_effect=explode_on_pe_entry):
            self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("CE", "BUY")])
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.store.execution_ledger.active_states(), ())

    def test_a_lone_leg_in_the_books_is_closed_not_held(self):
        """However it came about, one leg without an exit in progress is a broken straddle."""
        self.trade(_FakeShoonya())
        self.worker.pe_pos = master_file.PaperPosition()
        client = _FakeShoonya()
        self.trade(client, "09:25:08")
        self.assertEqual(self.sides(client), [("CE", "BUY")])
        self.assertFalse(self.worker._paper_positions_active())

    def test_a_leg_the_runner_may_not_trade_is_found_before_the_ce_is_sold(self):
        """ADR-0023: the operator's own carried PE makes this strike paper-only."""
        self.store.declared_carried_symbols = frozenset({"SHOONYA-NIFTY-23500-PE"})
        client = _FakeShoonya()
        self.trade(client)
        self.assertEqual(client.calls, [])
        self.assertEqual(self.actions("ENTRY")[0]["mode"], "PAPER_FALLBACK")
        self.assertIsNone(self.worker.ce_pos.live_leg)
        self.assertTrue(self.worker.ce_pos.active and self.worker.pe_pos.active)

    def test_an_unknown_broker_symbol_is_found_before_the_ce_is_sold(self):
        class NoPut(_FakeShoonya):
            def resolve_option_symbol(self, underlying, expiry, option_type, strike, **kwargs):
                if option_type == "PE":
                    return ""
                return super().resolve_option_symbol(underlying, expiry, option_type, strike, **kwargs)

        class Broken(_FakeShoonya):
            def resolve_option_symbol(self, *args, **kwargs):
                raise RuntimeError("scrip master missing")

        for client in (NoPut(), Broken(), None):
            with self.subTest(client=type(client).__name__):
                self.setUp()
                self.trade(client)
                self.assertEqual(getattr(client, "calls", []), [])
                self.assertEqual(self.actions("ENTRY")[0]["mode"], "PAPER_FALLBACK")

    def test_partial_ce_still_working_at_the_broker_is_tracked_not_guessed(self):
        """While the order may still fill, buying back could overshoot, so it waits."""
        client = _FakeShoonya(result_status=OrderStatus.PARTIAL)
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL")])
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(len(self.worker._orphan_live_legs), 1)
        self.assertFalse(self.worker._shutdown_exposure_is_flat())

    def test_unknown_pe_closes_the_ce_and_blocks_every_later_entry(self):
        client = _FakeShoonya(
            result_status=lambda symbol, side: (
                OrderStatus.UNKNOWN if symbol.endswith("PE") else OrderStatus.FILLED
            )
        )
        self.trade(client)
        self.assertEqual(self.sides(client), [("CE", "SELL"), ("PE", "SELL"), ("CE", "BUY")])
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(len(self.worker._orphan_live_legs), 1)  # still being reconciled
        self.assertTrue(self.store.execution_safety.entry_freeze_snapshot()[0])
        self.assertFalse(self.worker._shutdown_exposure_is_flat())

        self.bars[23500]["09:25"] = BELOW
        later = _FakeShoonya()
        self.trade(later, "09:30:06")
        self.assertEqual(later.calls, [])

    def test_one_failed_exit_leg_does_not_stop_the_other_and_is_not_bought_twice(self):
        self.trade(_FakeShoonya(fill_prices=[100.0, 90.0]))
        self.bars[23500]["09:25"] = ABOVE
        broken = _FakeShoonya(
            fail_on=lambda symbol, side: symbol.endswith("CE"), fill_prices=[0.0, 95.0]
        )
        self.trade(broken, "09:30:06")
        self.assertEqual(self.sides(broken), [("CE", "BUY"), ("PE", "BUY")])
        self.assertEqual([slot for slot, _ in self.worker._owned_open_positions()], ["ce_pos"])
        self.assertEqual(self.worker.completed_trades, 0)
        self.assertEqual(self.actions("EXIT"), [])

        # The PE is worth its buy-back price from now on, whatever it trades at.
        self.price(23500, 110.0, 500.0)
        self.assertAlmostEqual(self.worker._get_open_position_pnl(), (-10 - 5) * LOT)

        healed = _FakeShoonya(fill_prices=[108.0])
        self.trade(healed, "09:30:08")
        self.assertEqual(self.sides(healed), [("CE", "BUY")])
        self.assertAlmostEqual(self.worker.realized_pnl, (100 - 108 + 90 - 95) * LOT)
        self.assertEqual(self.worker.completed_trades, 1)
        self.assertEqual(self.actions("EXIT")[0]["reason"], "CLOSE_ABOVE_VWAP")

    def test_an_error_while_closing_one_leg_still_closes_the_other(self):
        self.trade(_FakeShoonya())
        real_close = self.worker._close_leg

        def explode_on_ce(side, pos):
            if side == "CE":
                raise RuntimeError("boom")
            real_close(side, pos)

        client = _FakeShoonya()
        with (
            patch.object(master_file, "execution_client", client),
            patch.object(self.worker, "_close_leg", side_effect=explode_on_ce),
        ):
            self.worker.exit_position("TEST")
        self.assertEqual(self.sides(client), [("PE", "BUY")])
        self.assertTrue(self.worker._paper_positions_active())

    def test_repeated_exit_failures_do_not_flood_the_alerts(self):
        self.trade(_FakeShoonya())
        broken = _FakeShoonya(fail_on=lambda symbol, side: True)
        with patch.object(master_file, "execution_client", broken):
            for _ in range(5):
                self.worker.exit_position("TEST")
        self.assertEqual(len(broken.calls), 10)  # both legs retried every time...
        self.assertEqual(len(self.actions("EXIT_FAILED")), 1)  # ...with one alert

    def test_a_rejected_exit_backs_off_instead_of_flooding_the_broker(self):
        """2 s, 4 s, 8 s ... 30 s: a lasting rejection must not use up the order limit."""
        self.trade(_FakeShoonya())
        broken = _FakeShoonya(fail_on=lambda symbol, side: True)
        now = [1000.0]
        attempts = []
        with (
            patch.object(master_file, "execution_client", broken),
            patch.object(master_file.time, "monotonic", lambda: now[0]),
        ):
            self.worker.exit_position("TEST")
            sent = len(broken.calls)
            for _ in range(60):  # two minutes of 2-second polls
                now[0] += 2.0
                self.worker._trade_step()
                if len(broken.calls) > sent:
                    attempts.append(now[0] - 1000.0)
                    sent = len(broken.calls)
        self.assertEqual(attempts, [2.0, 6.0, 14.0, 30.0, 60.0, 90.0, 120.0])

        self.trade(_FakeShoonya(), "09:26:00")
        self.assertFalse(self.worker._paper_positions_active())
        self.assertEqual(self.worker._exit_tries, 0)  # the next exit starts fresh

    def test_a_stale_price_blocks_a_live_entry(self):
        with patch.object(self.worker, "_subscribe_then_price", return_value=(100.0, False, None)):
            client = _FakeShoonya()
            self.trade(client)
        self.assertEqual(client.calls, [])
        self.assertFalse(self.worker._paper_positions_active())

    def test_an_unhealthy_feed_blocks_a_live_entry(self):
        client = _FakeShoonya()
        with patch.object(self.worker, "_market_data_entries_allowed", return_value=False):
            self.trade(client)
        self.assertEqual(client.calls, [])

    def test_a_frozen_account_gets_no_second_naked_leg(self):
        """ADR-0026: the strangle's CE->PE exception is for BOUGHT legs only."""
        self.trade(_FakeShoonya())
        anchor = self.worker.ce_pos.live_leg
        self.store.execution_safety.freeze_entries("test", anchor.exposure_id)
        companion = {
            "correlation_id": anchor.spec.correlation_id, "role": "P", "option_type": "PE",
        }
        self.assertFalse(
            self.worker._frozen_companion_entry_is_authorized(
                companion, broker_symbol="SOME-OTHER-PE", opening_side="SELL"
            )
        )


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
