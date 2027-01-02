"""Tests for ``trading_runtime/market_data.py``: the shared store, position records, response
normalisation, the contract resolver, both fetchers and the option-chain quote helpers.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import inspect
import os
import sys
import tempfile
import threading
import time
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from tests.trading_runtime.runtime_test_support import (
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


# =============================================================================
# TEST SUITE: UTILITIES
# =============================================================================
class TestMasterFileUtilities(unittest.TestCase):
    """
    This class tests the small "helper" functions in the strategy file.
    Helper functions do basic jobs like safely converting text to numbers.
    """

    def test_safe_float(self):
        """Verify that strings are safely converted to decimals (floats), falling back on error."""
        self.assertEqual(master_file._safe_float("123.45"), 123.45)
        self.assertEqual(master_file._safe_float("abc", 10.0), 10.0)
        self.assertEqual(master_file._safe_float(None, 0.0), 0.0)

    def test_to_int_safe(self):
        """Verify that strings are safely converted to whole numbers (integers), falling back on error."""
        self.assertEqual(master_file._to_int_safe("123.45"), 123)
        self.assertEqual(master_file._to_int_safe("abc", 10), 10)
        self.assertEqual(master_file._to_int_safe(None, 0), 0)

    def test_infer_epoch_unit(self):
        """Ensure the system can guess if a timestamp is in seconds, ms, or us based on its size."""
        self.assertEqual(master_file._infer_epoch_unit(pd.Series([1672531200])), "s")
        self.assertEqual(master_file._infer_epoch_unit(pd.Series([1672531200000])), "ms")
        self.assertEqual(master_file._infer_epoch_unit(pd.Series([1672531200000000])), "us")

    def test_build_last_row_signature(self):
        """Test the fingerprinting mechanism used to detect if a candle's price has changed."""
        df = pd.DataFrame({
            "timestamp": ["2023-01-01 10:00:00"],
            "open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0]
        })
        sig = master_file.build_last_row_signature(df)
        self.assertIsNotNone(sig)
        self.assertEqual(sig[0], 1)
        self.assertEqual(sig[2], 100.0)
        self.assertEqual(sig[5], 102.0)

        self.assertIsNone(master_file.build_last_row_signature(None))
        self.assertIsNone(master_file.build_last_row_signature(pd.DataFrame()))


# =============================================================================
# TEST SUITE: SHARED MARKET DATA STORE
# =============================================================================
class TestSharedMarketDataStore(unittest.TestCase):
    """
    This tests the 'SharedMarketDataStore', which is like a central bulletin board.
    One thread fetches the data and pins it to the board, while the strategy threads
    read from it. We need to make sure the board works correctly.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()

    def test_update_and_get_ohlc(self):
        """Verify that simulated Open/High/Low/Close data is correctly saved and fetched from the store."""
        df = pd.DataFrame({
            "timestamp": ["2023-01-01 10:00:00"],
            "open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0]
        })
        snapshot = self.store.update("1", df)
        self.assertEqual(snapshot.timeframe, "1")

        fetched = self.store.get("1")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.timeframe, "1")
        self.assertEqual(fetched.frame.iloc[-1]["close"], 102.0)

    def test_ltp_cache(self):
        """Verify that the Last Traded Price (LTP) cache stores prices properly and ignores glitches."""
        self.store.update_ltp_map({("NSE_FNO", 1234): 150.5, ("IDX_I", 13): 20000.0})

        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)
        self.assertEqual(self.store.get_ltp_by_secid("IDX_I", 13), 20000.0)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 9999, fallback=10.0), 10.0)

        self.store.update_ltp_map({("NSE_FNO", 1234): -50.0})
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)

        self.store.update_ltp_map({("NSE_FNO", 1234): float("inf")})
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)

        self.store.update_ltp_map({("NSE_FNO", 1234): "not-a-price"})
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 1234), 150.5)

    def test_invalid_ohlc_does_not_replace_last_good_snapshot(self):
        """Publication is atomic: invalid replacement data leaves the prior snapshot intact."""
        good = pd.DataFrame({
            "timestamp": ["2026-05-15 10:00:00"],
            "open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0],
        })
        self.store.update("1", good)
        invalid = good.copy()
        invalid.loc[0, "close"] = float("inf")

        with self.assertRaises(master_file.MarketDataValidationError):
            self.store.update("1", invalid)

        self.assertEqual(self.store.get("1").frame.iloc[-1]["close"], 102.0)

    def test_subscriptions(self):
        """Check if option subscriptions can be correctly registered and unregistered."""
        sub = master_file.OptionSubscription(
            security_id=123, exchange_segment="NSE_FNO", trading_symbol="OPT1",
            right="CE", strike=20000.0, expiry=date(2023, 1, 26)
        )
        self.store.register_option_subscription(sub, owner_id="TEST")

        subs = self.store.snapshot_option_subscriptions()
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0].security_id, 123)

        self.store.unregister_option_subscription(
            "NSE_FNO",
            123,
            owner_id="TEST",
        )
        self.assertEqual(len(self.store.snapshot_option_subscriptions()), 0)


# =============================================================================
# TEST SUITE: DATA CLASSES
# =============================================================================
class TestDataclasses(unittest.TestCase):
    """
    Dataclasses are like blueprints for storing structured information.
    Here we test if the blueprints assemble the objects correctly.
    """

    def test_paper_position(self):
        """Test that the PaperPosition container correctly stores properties of a single ongoing trade."""
        pos = master_file.PaperPosition(active=True, direction="LONG", quantity=50, entry_trade_price=105.5)
        self.assertTrue(pos.active)
        self.assertEqual(pos.direction, "LONG")
        self.assertEqual(pos.quantity, 50)
        self.assertEqual(pos.entry_trade_price, 105.5)

    def test_hedged_paper_position(self):
        """Test that HedgedPaperPosition correctly stores info about a spread trade with two legs."""
        pos = master_file.HedgedPaperPosition(
            active=True, direction="BULLISH",
            main_quantity=50, main_entry_price=160.0,
            hedge_quantity=50, hedge_entry_price=10.0
        )
        self.assertTrue(pos.active)
        self.assertEqual(pos.main_quantity, 50)
        self.assertEqual(pos.hedge_entry_price, 10.0)


# =============================================================================
# TEST SUITE: PURE HELPER FUNCTIONS (extends TestMasterFileUtilities)
# =============================================================================
class TestPureHelpers(unittest.TestCase):
    """
    Tests the small deterministic helpers in the master file that don't need
    any broker, store, or worker setup: time gates, env loaders, OHLC
    resampling, and column-name resolution.
    """

    def test_live_mirror_requires_confirmed_live_nifty_fill(self):
        """A paper fallback must never trigger a real BankNIFTY mirror order."""

        self.assertTrue(master_file._should_open_bnf_mirror(False, False))
        self.assertTrue(master_file._should_open_bnf_mirror(True, True))
        self.assertFalse(master_file._should_open_bnf_mirror(True, False))

    def test_indeterminate_alert_includes_escaped_broker_evidence(self):
        """Operators must see the exact exposure evidence in the Telegram alert."""

        message = master_file.format_trade_message(
            {
                "action": "INDETERMINATE_EXPOSURE",
                "strategy": "Unsafe & Test",
                "mode": "LIVE_INDETERMINATE",
                "side": "BUY",
                "symbol": "NIFTY<CE>",
                "order_id": "ORD<1>",
                "requested_quantity": 50,
                "filled_quantity": 20,
                "remaining_quantity": 30,
                "status": "PARTIAL",
                "broker_state": "OPEN&PENDING",
                "reason": "response <lost>",
            }
        )

        self.assertIn("NIFTY&lt;CE&gt;", message)
        self.assertIn("ORD&lt;1&gt;", message)
        self.assertIn("20 / 50", message)
        self.assertIn("remaining 30", message)
        self.assertIn("OPEN&amp;PENDING", message)
        self.assertIn("response &lt;lost&gt;", message)

    def test_exit_failed_alert_includes_escaped_reason(self):
        """A failed close alert is actionable only when its reason is visible."""

        message = master_file.format_trade_message(
            {
                "action": "EXIT_FAILED",
                "strategy": "Risk & Test",
                "mode": "LIVE_REJECTED",
                "direction": "LONG",
                "reason": "broker <rejected> & position remains open",
            }
        )

        self.assertIn("broker &lt;rejected&gt; &amp; position remains open", message)

    def test_env_str_strips_quotes_and_uses_default(self):
        """`_env_str` strips surrounding quotes and falls back when unset."""
        with patch.dict(os.environ, {"DUMMY_KEY": '"abc"'}, clear=False):
            self.assertEqual(master_file._env_str("DUMMY_KEY", "fallback"), "abc")
        with patch.dict(os.environ, {"DUMMY_KEY": "'xyz'"}, clear=False):
            self.assertEqual(master_file._env_str("DUMMY_KEY", "fallback"), "xyz")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DUMMY_KEY", None)
            self.assertEqual(master_file._env_str("DUMMY_KEY", "fallback"), "fallback")

    def test_env_float_handles_bad_input(self):
        """`_env_float` returns the default on garbage rather than crashing."""
        with patch.dict(os.environ, {"DUMMY_F": "1.5"}, clear=False):
            self.assertEqual(master_file._env_float("DUMMY_F", 9.9), 1.5)
        with patch.dict(os.environ, {"DUMMY_F": "not-a-number"}, clear=False):
            self.assertEqual(master_file._env_float("DUMMY_F", 9.9), 9.9)

    def test_env_int_handles_bad_input(self):
        """`_env_int` accepts float strings and falls back on garbage."""
        with patch.dict(os.environ, {"DUMMY_I": "12.7"}, clear=False):
            self.assertEqual(master_file._env_int("DUMMY_I", 0), 12)
        with patch.dict(os.environ, {"DUMMY_I": "junk"}, clear=False):
            self.assertEqual(master_file._env_int("DUMMY_I", 5), 5)

    def test_first_existing_col_case_insensitive(self):
        """`_first_existing_col` looks up case-insensitively and returns the first match."""
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close"])
        self.assertEqual(master_file._first_existing_col(df, ["open"]), "Open")
        self.assertEqual(master_file._first_existing_col(df, ["CLOSE"]), "Close")
        self.assertEqual(
            master_file._first_existing_col(df, ["missing", "high"]), "High"
        )
        self.assertIsNone(master_file._first_existing_col(df, ["volume"]))

    def test_is_before_time_and_after_time(self):
        """Time gates compare wall-clock against the supplied HH:MM threshold."""
        # Mock now() to 12:30 -> before 13:00, after 11:00.
        fake_now = datetime(2026, 5, 15, 12, 30, 0)
        with patch.object(master_file, "datetime") as mock_dt:
            mock_dt.now.return_value = fake_now
            mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
            self.assertTrue(master_file.is_before_time(13, 0))
            self.assertFalse(master_file.is_before_time(11, 0))
            self.assertTrue(master_file.is_after_time(11, 0))
            self.assertFalse(master_file.is_after_time(13, 0))

    def test_time_gates_convert_utc_now_to_ist(self):
        """Market cutoffs use Asia/Kolkata even when the host clock is UTC."""

        # 07:30 UTC is 13:00 IST. A host-local comparison would incorrectly
        # report that noon has not arrived yet.
        utc_now = datetime(2026, 5, 15, 7, 30, tzinfo=UTC)
        with patch.object(master_file, "datetime") as mock_dt:
            mock_dt.now.return_value = utc_now
            self.assertTrue(master_file.is_after_time(12, 0))
            self.assertFalse(master_file.is_before_time(12, 0))

    def test_resample_ohlc_from_1m_passthrough(self):
        """1-minute resampling is a no-op."""
        ohlc = pd.DataFrame({
            "timestamp": pd.date_range("2026-05-15 09:15", periods=3, freq="1min"),
            "open": [100, 101, 102],
            "high": [101, 102, 103],
            "low":  [99, 100, 101],
            "close": [101, 102, 103],
        })
        result = master_file.resample_ohlc_from_1m(ohlc, 1)
        self.assertEqual(len(result), 3)

    def test_resample_ohlc_from_1m_drops_incomplete_buckets(self):
        """Only fully-formed 5-min buckets (5 source bars) survive."""
        # 7 bars - one complete 5-min bucket (rows 0-4), one partial (rows 5-6).
        ts = pd.date_range("2026-05-15 09:15", periods=7, freq="1min")
        ohlc = pd.DataFrame({
            "timestamp": ts,
            "open":  [100, 101, 102, 103, 104, 105, 106],
            "high":  [101, 102, 103, 104, 105, 106, 107],
            "low":   [99,  100, 101, 102, 103, 104, 105],
            "close": [101, 102, 103, 104, 105, 106, 107],
        })
        result = master_file.resample_ohlc_from_1m(ohlc, 5)
        # Only the complete bucket survives.
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["open"], 100)
        self.assertEqual(result.iloc[0]["high"], 105)
        self.assertEqual(result.iloc[0]["low"], 99)
        self.assertEqual(result.iloc[0]["close"], 105)

    def test_resample_ohlc_raises_on_missing_columns(self):
        """Missing required OHLC columns is an error, not a silent skip."""
        ohlc = pd.DataFrame({"timestamp": [pd.Timestamp("2026-05-15 09:15")]})
        with self.assertRaises(ValueError):
            master_file.resample_ohlc_from_1m(ohlc, 5)

    def test_resample_rejects_count_complete_but_slot_incomplete_bucket(self):
        """A duplicate minute cannot hide a missing minute in a five-row bucket."""
        timestamps = pd.to_datetime([
            "2026-05-15 09:15", "2026-05-15 09:15", "2026-05-15 09:17",
            "2026-05-15 09:18", "2026-05-15 09:19",
        ])
        ohlc = pd.DataFrame({
            "timestamp": timestamps,
            "open": [100, 100, 102, 103, 104],
            "high": [101, 101, 103, 104, 105],
            "low": [99, 99, 101, 102, 103],
            "close": [100.5, 100.5, 102.5, 103.5, 104.5],
        })
        result = master_file.resample_ohlc_from_1m(ohlc, 5)
        self.assertTrue(result.empty)

    def test_color_pnl_text_static(self):
        """`_color_pnl_text` colors positive green, negative red, zero plain."""
        pos = master_file.BasePaperStrategyWorker._color_pnl_text(12.5)
        neg = master_file.BasePaperStrategyWorker._color_pnl_text(-3.2)
        zero = master_file.BasePaperStrategyWorker._color_pnl_text(0.0)
        self.assertIn("12.50", pos)
        self.assertIn(master_file.ANSI_GREEN, pos)
        self.assertIn("-3.20", neg)
        self.assertIn(master_file.ANSI_RED, neg)
        self.assertEqual(zero, "0.00")


# =============================================================================
# TEST SUITE: DHANHQ INTRADAY RESPONSE NORMALIZATION
# =============================================================================
class TestNormalizeDhanResponse(unittest.TestCase):
    """
    `normalize_dhan_intraday_response` parses every OHLC response from the
    broker. The downstream pipeline cannot survive a malformed shape so the
    parser is the first line of defense.
    """

    def _make_dict_resp(self, n_bars):
        """Build a valid dhanhq-style response with `n_bars` 1-min candles."""
        base_ts = int(datetime(2026, 5, 15, 9, 15, tzinfo=None).timestamp())
        return {
            "status": "success",
            "data": {
                "timestamp": [base_ts + i * 60 for i in range(n_bars)],
                "open":   [100.0 + i for i in range(n_bars)],
                "high":   [101.0 + i for i in range(n_bars)],
                "low":    [99.0 + i for i in range(n_bars)],
                "close":  [100.5 + i for i in range(n_bars)],
                "volume": [1000 for _ in range(n_bars)],
            },
        }

    def test_normalize_happy_path(self):
        """Well-formed response is normalized into a sorted, IST-localized frame."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 10)
        out = master_file.normalize_dhan_intraday_response(resp)
        self.assertEqual(
            list(out.columns), ["timestamp", "open", "high", "low", "close"]
        )
        self.assertGreaterEqual(len(out), master_file.MIN_BARS)
        # Sorted ascending.
        self.assertTrue(out["timestamp"].is_monotonic_increasing)
        # Timezone has been stripped (naive Asia/Kolkata time).
        self.assertTrue(
            all(ts.tzinfo is None for ts in pd.DatetimeIndex(out["timestamp"]))
        )

    def test_volume_is_added_only_when_asked_for(self):
        """Option strategies need volume; every other caller keeps the old columns."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 10)
        resp["data"]["volume"][3] = -4253276221  # the counter glitch Dhan really sends
        out = master_file.normalize_dhan_intraday_response(resp, include_volume=True)
        self.assertEqual(list(out.columns), ["timestamp", "open", "high", "low", "close", "volume"])
        self.assertEqual(out["volume"].iloc[0], 1000)
        self.assertTrue(pd.isna(out["volume"].iloc[3]))

    def test_a_rare_candle_without_a_real_price_is_dropped_like_other_impossible_ones(self):
        """One zero price used to refuse the whole answer, and with it a held trade's exit."""
        for bad in (0.0, -1.0, None, float("inf")):
            with self.subTest(bad=bad):
                resp = self._make_dict_resp(1500)
                resp["data"]["open"][700] = bad
                out = master_file.normalize_dhan_intraday_response(resp, drop_impossible=True)
                self.assertEqual(len(out), 1499)
                with self.assertRaises(ValueError):  # without the flag it is still refused
                    master_file.normalize_dhan_intraday_response(resp)
        resp = self._make_dict_resp(1500)
        resp["data"]["close"][100] = resp["data"]["close"][200] = 0.0
        with self.assertRaises(ValueError):  # two in 1,500 is more than noise
            master_file.normalize_dhan_intraday_response(resp, drop_impossible=True)

    def test_missing_volume_is_refused_when_it_was_asked_for(self):
        """Zeros in place of absent volume would silently change a VWAP."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 10)
        del resp["data"]["volume"]
        with self.assertRaisesRegex(ValueError, "Volume"):
            master_file.normalize_dhan_intraday_response(resp, include_volume=True)

    def test_normalize_rejects_non_dict(self):
        """A non-dict response is unrecoverable - raise rather than corrupt."""
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response("not a dict")

    def test_normalize_rejects_failure_status(self):
        """Status != success raises with a remarks-bearing message."""
        with self.assertRaises(ValueError) as ctx:
            master_file.normalize_dhan_intraday_response(
                {"status": "failure", "remarks": "rate limit"}
            )
        self.assertIn("rate limit", str(ctx.exception))

    def test_normalize_rejects_missing_data(self):
        """Response with no `data` key is rejected."""
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response({"status": "success"})

    def test_normalize_rejects_missing_ohlc_columns(self):
        """A timestamp-only payload has no OHLC and must raise."""
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response(
                {"status": "success", "data": {"timestamp": [1672531200]}}
            )

    def test_normalize_rejects_too_few_bars(self):
        """Below-MIN_BARS frames are rejected to avoid corrupt warm-up."""
        resp = self._make_dict_resp(master_file.MIN_BARS - 5)
        with self.assertRaises(ValueError):
            master_file.normalize_dhan_intraday_response(resp)

    def test_normalize_rejects_non_finite_and_impossible_ohlc(self):
        """Infinity and impossible high/low geometry fail closed at ingestion."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 1)
        resp["data"]["close"][3] = float("inf")
        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(resp)

        resp = self._make_dict_resp(master_file.MIN_BARS + 1)
        resp["data"]["high"][3] = resp["data"]["close"][3] - 1.0
        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(resp)

    def test_a_rare_impossible_candle_is_dropped_only_when_the_caller_allows_it(self):
        """Long history may lose one; the live feed must keep refusing the whole answer."""
        def answer(bad_rows):
            resp = self._make_dict_resp(2_000)
            for i in range(bad_rows):
                resp["data"]["high"][3 + i] = resp["data"]["close"][3 + i] - 1.0
            return resp

        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(answer(1))
        self.assertEqual(len(master_file.normalize_dhan_intraday_response(answer(1), drop_impossible=True)), 1_999)
        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(answer(3), drop_impossible=True)

    def test_rounding_in_a_long_history_is_repaired_instead_of_refusing_it(self):
        """Without this, EMA Swing could never load Sensex: too many candles looked impossible."""
        resp = self._make_dict_resp(2_000)
        for i in range(10):
            resp["data"]["high"][i] = resp["data"]["close"][i] - 0.002
            resp["data"]["open"][i] = resp["data"]["close"][i]
        out = master_file.normalize_dhan_intraday_response(resp, drop_impossible=True)
        self.assertEqual(len(out), 2_000)
        self.assertEqual(out["high"].iloc[3], out["close"].iloc[3])
        with self.assertRaises(master_file.MarketDataValidationError):  # the live feed stays strict
            master_file.normalize_dhan_intraday_response(resp)

    def test_normalize_rejects_mixed_epoch_units(self):
        """One millisecond value among second epochs cannot corrupt the whole timeline."""
        resp = self._make_dict_resp(master_file.MIN_BARS + 1)
        resp["data"]["timestamp"][3] *= 1000
        with self.assertRaises(master_file.MarketDataValidationError):
            master_file.normalize_dhan_intraday_response(resp)


# =============================================================================
# TEST SUITE: OPTIONS CONTRACT RESOLVER
# =============================================================================
class TestOptionsContractResolver(unittest.TestCase):
    """
    Resolver tests use a small synthetic instrument-master CSV in a temp dir.
    The CSV's required columns (EXCH_ID, SEGMENT, INSTRUMENT, SYMBOL_NAME,
    SM_EXPIRY_DATE, SECURITY_ID, STRIKE_PRICE, OPTION_TYPE) match the real
    DhanHQ master schema.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.csv_path = Path(cls.tmpdir.name) / "all_instrument 1.csv"
        # Use far-future expiries so the resolver's `expiry >= today` filter
        # always passes regardless of when the test is run.
        cls.exp1 = (date.today() + timedelta(days=7)).isoformat()
        cls.exp2 = (date.today() + timedelta(days=14)).isoformat()
        cls.exp3 = (date.today() + timedelta(days=21)).isoformat()
        rows = []
        sec = 10000
        for exp in (cls.exp1, cls.exp2, cls.exp3):
            for strike in (22000, 22500, 23000, 23500):
                for right in ("CE", "PE"):
                    rows.append({
                        "EXCH_ID": "NSE",
                        "SEGMENT": "D",
                        "INSTRUMENT": "OPTIDX",
                        "SYMBOL_NAME": f"NIFTY-{exp}-{strike}-{right}",
                        "DISPLAY_NAME": f"NIFTY {exp} {strike} {right}",
                        "SM_EXPIRY_DATE": exp,
                        "LOT_SIZE": "50",
                        "SECURITY_ID": str(sec),
                        "STRIKE_PRICE": str(strike),
                        "OPTION_TYPE": right,
                        "UNDERLYING_SYMBOL": "NIFTY",
                    })
                    sec += 1
        pd.DataFrame(rows).to_csv(cls.csv_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def _make_resolver(self):
        import logging
        log = logging.getLogger("test_resolver")
        glob_pattern = str(Path(self.tmpdir.name) / "all_instrument *.csv")
        return master_file.OptionsContractResolver(
            underlying="NIFTY",
            instrument_master_glob=glob_pattern,
            log=log,
        )

    def test_get_target_expiry_returns_second_expiry(self):
        """next-next expiry = the second future expiry."""
        resolver = self._make_resolver()
        self.assertEqual(resolver.get_target_expiry().isoformat(), self.exp2)

    def test_get_current_week_expiry_returns_first_expiry(self):
        """Current-week expiry = the first future expiry."""
        resolver = self._make_resolver()
        self.assertEqual(resolver.get_current_week_expiry().isoformat(), self.exp1)

    def test_get_atm_option_long_returns_ce(self):
        """LONG -> CE at the strike nearest to spot."""
        resolver = self._make_resolver()
        contract = resolver.get_atm_option(spot_price=22510.0, direction="LONG")
        self.assertEqual(contract["option_type"], "CE")
        self.assertEqual(contract["strike"], 22500.0)
        self.assertEqual(contract["lot_size"], 50)
        self.assertEqual(contract["exchange_segment"], master_file.OPTION_EXCHANGE_SEGMENT)

    def test_get_atm_option_short_returns_pe(self):
        """SHORT -> PE at the strike nearest to spot."""
        resolver = self._make_resolver()
        contract = resolver.get_atm_option(spot_price=22510.0, direction="SHORT")
        self.assertEqual(contract["option_type"], "PE")
        self.assertEqual(contract["strike"], 22500.0)

    def test_get_atm_option_rejects_invalid_direction(self):
        """Direction must be LONG or SHORT - anything else raises."""
        resolver = self._make_resolver()
        with self.assertRaises(ValueError):
            resolver.get_atm_option(spot_price=22500.0, direction="UPWARD")

    def test_get_atm_option_rejects_invalid_spot(self):
        """Non-positive spot is rejected."""
        resolver = self._make_resolver()
        with self.assertRaises(ValueError):
            resolver.get_atm_option(spot_price=0, direction="LONG")

    def test_list_puts_for_expiry(self):
        """`list_puts_for_expiry` returns PE rows for the given expiry only."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        puts = resolver.list_puts_for_expiry(exp)
        self.assertEqual(len(puts), 4)  # 4 strikes
        self.assertTrue((puts["option_type"] == "PE").all())
        # Sorted ascending by strike.
        self.assertTrue(puts["strike"].is_monotonic_increasing)

    def test_pick_put_by_target_premium(self):
        """Pick the PE whose LTP is closest to the target premium."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        puts = resolver.list_puts_for_expiry(exp)
        ltp_map = {
            (master_file.OPTION_EXCHANGE_SEGMENT, int(row["security_id"])): ltp
            for row, ltp in zip(
                [r for _, r in puts.iterrows()],
                [10.0, 50.0, 160.0, 350.0],
                strict=False,
            )
        }
        pick = resolver.pick_put_by_target_premium(
            puts, ltp_map, target_premium=160.0
        )
        self.assertEqual(pick["option_type"], "PE")
        self.assertAlmostEqual(pick["entry_ltp"], 160.0)

    def test_pick_call_by_target_premium_excludes_used_strike(self):
        """`exclude_security_ids` prevents picking the same strike twice."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        calls = resolver.list_calls_for_expiry(exp)
        ltp_map = {
            (master_file.OPTION_EXCHANGE_SEGMENT, int(row["security_id"])): ltp
            for row, ltp in zip(
                [r for _, r in calls.iterrows()],
                [350.0, 160.0, 50.0, 10.0],
                strict=False,
            )
        }
        # First pick - landed at the 160-Rs strike.
        first = resolver.pick_call_by_target_premium(
            calls, ltp_map, target_premium=160.0
        )
        # Exclude that sec_id; the next-closest should win.
        second = resolver.pick_call_by_target_premium(
            calls,
            ltp_map,
            target_premium=160.0,
            exclude_security_ids={int(first["security_id"])},
        )
        self.assertNotEqual(first["security_id"], second["security_id"])

    def test_get_option_for_strike(self):
        """Exact (expiry, strike, right) lookup returns the matching row."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        result = resolver.get_option_for_strike(exp, 22500.0, "CE")
        self.assertIsNotNone(result)
        self.assertEqual(result["strike"], 22500.0)
        self.assertEqual(result["option_type"], "CE")

    def test_get_option_for_strike_out_of_range(self):
        """A strike far outside the listed range returns None, not a raise."""
        resolver = self._make_resolver()
        exp = resolver.get_current_week_expiry()
        self.assertIsNone(resolver.get_option_for_strike(exp, 50000.0, "CE"))


# =============================================================================
# TEST SUITE: RESOLVER PER-UNDERLYING FILTER + MIRROR EXPIRY RULE (BNF-001)
# =============================================================================
class TestOptionsContractResolverUnderlyings(unittest.TestCase):
    """
    BNF-001 regression suite. The instrument-master filter used to hardcode
    `~startswith("BANKNIFTY-")`-style exclusions regardless of the resolver's
    own underlying, so a BANKNIFTY resolver could never see a single row
    ("No valid BANKNIFTY option rows found" even though the CSV had them).
    These tests pin the fixed behaviour: each resolver sees ONLY its own
    underlying's rows, and the SL Hunting mirror's monthly-rollover expiry
    picker chooses the current expiry unless it is about to expire.
    """

    @staticmethod
    def _option_rows(underlying: str, expiries, strikes, lot_size: str, sec_start: int):
        """Build DhanHQ-master-schema rows for one underlying (CE+PE per strike)."""
        rows = []
        sec = sec_start
        for exp in expiries:
            for strike in strikes:
                for right in ("CE", "PE"):
                    rows.append({
                        "EXCH_ID": "NSE",
                        "SEGMENT": "D",
                        "INSTRUMENT": "OPTIDX",
                        "SYMBOL_NAME": f"{underlying}-{exp}-{strike}-{right}",
                        "DISPLAY_NAME": f"{underlying} {exp} {strike} {right}",
                        "SM_EXPIRY_DATE": str(exp),
                        "LOT_SIZE": lot_size,
                        "SECURITY_ID": str(sec),
                        "STRIKE_PRICE": str(strike),
                        "OPTION_TYPE": right,
                        "UNDERLYING_SYMBOL": underlying,
                    })
                    sec += 1
        return rows

    def _write_master(self, rows) -> tempfile.TemporaryDirectory:
        """Write one synthetic instrument master; caller owns the tempdir."""
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        pd.DataFrame(rows).to_csv(Path(tmpdir.name) / "all_instrument 1.csv", index=False)
        return tmpdir

    def _resolver(self, tmpdir, underlying: str):
        import logging
        return master_file.OptionsContractResolver(
            underlying=underlying,
            instrument_master_glob=str(Path(tmpdir.name) / "all_instrument *.csv"),
            log=logging.getLogger("test_resolver_underlyings"),
        )

    def _mixed_master(self):
        """One CSV holding NIFTY + BANKNIFTY + FINNIFTY rows over two expiries."""
        self.exp_first = date.today() + timedelta(days=10)
        self.exp_second = date.today() + timedelta(days=40)
        expiries = (self.exp_first.isoformat(), self.exp_second.isoformat())
        rows = (
            self._option_rows("NIFTY", expiries, (24200, 24300, 24400), "75", 20000)
            + self._option_rows("BANKNIFTY", expiries, (57800, 57900, 58000), "35", 30000)
            + self._option_rows("FINNIFTY", expiries, (26300, 26400), "65", 40000)
        )
        return self._write_master(rows)

    def test_banknifty_resolver_returns_banknifty_atm_contract(self):
        """A BANKNIFTY resolver must resolve a BANKNIFTY contract from a mixed master."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        contract = resolver.get_atm_option(spot_price=57910.0, direction="LONG")
        self.assertTrue(str(contract["trading_symbol"]).startswith("BANKNIFTY-"))
        self.assertEqual(contract["option_type"], "CE")
        self.assertEqual(contract["strike"], 57900.0)
        self.assertEqual(contract["lot_size"], 35)

    def test_banknifty_chain_contains_only_banknifty_rows(self):
        """The BANKNIFTY chain must include every BNF row and nothing else."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        chain = resolver._load_option_chain()
        self.assertEqual(len(chain), 12)  # 2 expiries x 3 strikes x CE/PE
        self.assertTrue(chain["trading_symbol"].str.startswith("BANKNIFTY-").all())

    def test_nifty_resolver_excludes_other_underlyings(self):
        """The NIFTY chain must still exclude BANKNIFTY/FINNIFTY rows (regression lock)."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "NIFTY")
        chain = resolver._load_option_chain()
        self.assertEqual(len(chain), 12)  # 2 expiries x 3 strikes x CE/PE
        self.assertTrue(chain["trading_symbol"].str.startswith("NIFTY-").all())

    def test_get_atm_option_accepts_explicit_expiry(self):
        """An explicit expiry overrides the default next-next rule (mirror wiring)."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "NIFTY")
        contract = resolver.get_atm_option(
            spot_price=24310.0, direction="LONG", expiry_date=self.exp_first
        )
        self.assertEqual(contract["expiry_date"], self.exp_first)
        # And the default still lands on the next-next expiry.
        default_contract = resolver.get_atm_option(spot_price=24310.0, direction="LONG")
        self.assertEqual(default_contract["expiry_date"], self.exp_second)

    def _bnf_two_expiry_master(self, days_to_first: int, days_to_second: int = 40):
        self.exp_near = date.today() + timedelta(days=days_to_first)
        self.exp_far = date.today() + timedelta(days=days_to_second)
        rows = self._option_rows(
            "BANKNIFTY",
            (self.exp_near.isoformat(), self.exp_far.isoformat()),
            (57900,),
            "35",
            30000,
        )
        return self._write_master(rows)

    def test_nearest_monthly_expiry_when_far(self):
        """Plenty of time left -> the nearest expiry."""
        tmpdir = self._bnf_two_expiry_master(days_to_first=10)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_near)

    def test_nearest_monthly_expiry_never_rolls_in_expiry_week(self):
        """BNF-002: even deep inside expiry week the mirror must NOT roll to the
        next month -- Kotak rejects MIS orders on next-month contracts, which
        silently killed the live mirror leg. Expiry week is handled on the
        strike axis instead (see the ITM tests below)."""
        tmpdir = self._bnf_two_expiry_master(days_to_first=3)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_near)
        self.assertNotEqual(resolver.get_nearest_monthly_expiry(), self.exp_far)

    def test_nearest_monthly_expiry_on_expiry_day_itself(self):
        """Expiry day (0 days left) still resolves to that same expiry."""
        tmpdir = self._bnf_two_expiry_master(days_to_first=0)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_near)

    def test_nearest_monthly_expiry_returns_only_expiry_when_single(self):
        """With a single listed expiry, return it."""
        self.exp_only = date.today() + timedelta(days=3)
        rows = self._option_rows("BANKNIFTY", (self.exp_only.isoformat(),), (57900,), "35", 30000)
        tmpdir = self._write_master(rows)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        self.assertEqual(resolver.get_nearest_monthly_expiry(), self.exp_only)

    def test_itm_option_uses_banknifty_100_point_step_on_correct_side(self):
        """BNF-002: 4-step ITM on BankNIFTY must move 400 points (100-pt grid),
        and to the correct side -- CE below spot, PE above it.

        Uses a WIDE strike ladder so the ITM strike is genuinely listed; a narrow
        ladder would only exercise the closest-available fallback and hide a
        wrong step size or a flipped sign.
        """
        self.exp_wide = date.today() + timedelta(days=20)
        rows = self._option_rows(
            "BANKNIFTY",
            (self.exp_wide.isoformat(),),
            tuple(range(57400, 58601, 100)),
            "35",
            30000,
        )
        tmpdir = self._write_master(rows)
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        # Spot 58000 is already on the grid: ATM 58000, 4 steps ITM CE -> 57600.
        ce = resolver.get_itm_option(58000.0, "LONG", 4, expiry_date=self.exp_wide)
        self.assertEqual(ce["option_type"], "CE")
        self.assertEqual(ce["target_strike"], 57600.0)
        self.assertEqual(ce["strike"], 57600.0)   # listed, so taken exactly
        self.assertLess(ce["strike"], 58000.0)    # ITM calls sit below spot
        # ...and for a PE it targets 58400 (above spot).
        pe = resolver.get_itm_option(58000.0, "SHORT", 4, expiry_date=self.exp_wide)
        self.assertEqual(pe["option_type"], "PE")
        self.assertEqual(pe["target_strike"], 58400.0)
        self.assertEqual(pe["strike"], 58400.0)
        self.assertGreater(pe["strike"], 58000.0)  # ITM puts sit above spot

    def test_itm_option_zero_steps_is_atm_and_negative_rejected(self):
        """0 steps degenerates to ATM; a negative step count is a programming error."""
        tmpdir = self._mixed_master()
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        atm = resolver.get_atm_option(57960.0, "LONG", expiry_date=self.exp_first)
        itm0 = resolver.get_itm_option(57960.0, "LONG", 0, expiry_date=self.exp_first)
        self.assertEqual(itm0["strike"], atm["strike"])
        with self.assertRaises(ValueError):
            resolver.get_itm_option(57960.0, "LONG", -1, expiry_date=self.exp_first)

    def test_banknifty_atm_uses_100_point_strike_step(self):
        """BankNIFTY strikes are 100-point. A 57,960 spot must resolve to the
        nearest listed 58,000 -- the old global 50-point seed rounded to 57,950,
        which ties 57,900/58,000 and the lower-strike tie-break wrongly bought
        57,900 (Codex P2 on PR #40)."""
        tmpdir = self._mixed_master()  # BANKNIFTY strikes 57800/57900/58000
        resolver = self._resolver(tmpdir, "BANKNIFTY")
        contract = resolver.get_atm_option(spot_price=57960.0, direction="LONG")
        self.assertEqual(contract["strike"], 58000.0)
        self.assertEqual(contract["atm_strike_rounded"], 58000.0)

    def test_nifty_atm_keeps_50_point_strike_step(self):
        """NIFTY must be untouched: a 50-point step still seeds the ATM strike,
        so a spot 40 points above a strike rounds up to it."""
        exp = (date.today() + timedelta(days=10)).isoformat()
        rows = self._option_rows("NIFTY", (exp,), (24950, 25000, 25050), "75", 20000)
        tmpdir = self._write_master(rows)
        resolver = self._resolver(tmpdir, "NIFTY")
        # 24,990 rounds to 25,000 on a 50-step; a 100-step would wrongly seed 25,000
        # too here, so use 24,940 -> 50-step seeds 24,950 (its nearest listed strike).
        contract = resolver.get_atm_option(spot_price=24940.0, direction="LONG", expiry_date=date.fromisoformat(exp))
        self.assertEqual(contract["strike"], 24950.0)


# =============================================================================
# TEST SUITE: DHAN BROKER CLIENT (mocked dhanhq SDK)
# =============================================================================
class TestDhanBrokerClient(unittest.TestCase):
    """
    Tests the thin wrapper around the `dhanhq` SDK. We don't hit a real
    network; the underlying SDK methods (`intraday_minute_data`, `ticker_data`,
    `option_chain`) are replaced with MagicMocks that return canned dicts.
    """

    def _make_broker(self):
        broker = master_file.DhanBrokerClient.__new__(master_file.DhanBrokerClient)
        broker.dhan = MagicMock()
        broker._dhan_context = MagicMock()
        return broker

    def test_fetch_index_1m_ohlc_normalizes_response(self):
        """The wrapper delegates to `normalize_dhan_intraday_response`."""
        broker = self._make_broker()
        base_ts = int(datetime(2026, 5, 15, 9, 15).timestamp())
        n = master_file.MIN_BARS + 5
        broker.dhan.intraday_minute_data.return_value = {
            "status": "success",
            "data": {
                "timestamp": [base_ts + i * 60 for i in range(n)],
                "open":   [100.0 + i for i in range(n)],
                "high":   [101.0 + i for i in range(n)],
                "low":    [99.0 + i for i in range(n)],
                "close":  [100.5 + i for i in range(n)],
            },
        }
        out = broker.fetch_index_1m_ohlc(
            security_id=13, exchange_segment="IDX_I", instrument_type="INDEX",
            lookback_days=2,
        )
        self.assertGreaterEqual(len(out), master_file.MIN_BARS)
        broker.dhan.intraday_minute_data.assert_called_once()

    def test_fetch_ltp_map_flattens_response(self):
        """The wrapper flattens nested dict shape into (segment, sec_id) -> price."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {
            "status": "success",
            "data": {
                "NSE_FNO": {"49081": {"last_price": 150.5}},
                "IDX_I":   {"13":    {"last_price": 22500.0}},
            },
        }
        result = broker.fetch_ltp_map({
            "NSE_FNO": [49081],
            "IDX_I":   [13],
        })
        self.assertEqual(result[("NSE_FNO", 49081)], 150.5)
        self.assertEqual(result[("IDX_I", 13)], 22500.0)

    def test_fetch_ltp_map_unwraps_double_nested_data(self):
        """DhanHQ sometimes wraps response in {data: {data: {...}}}; unwrap it."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {
            "status": "success",
            "data": {
                "data": {
                    "NSE_FNO": {"49081": {"last_price": 150.5}},
                },
            },
        }
        result = broker.fetch_ltp_map({"NSE_FNO": [49081]})
        self.assertEqual(result[("NSE_FNO", 49081)], 150.5)

    def test_fetch_ltp_map_drops_negative_and_zero_prices(self):
        """Non-positive prices are silently dropped (data quality guard)."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {
            "status": "success",
            "data": {
                "NSE_FNO": {
                    "49081": {"last_price": 150.5},
                    "49082": {"last_price": 0.0},
                    "49083": {"last_price": -10.0},
                },
            },
        }
        result = broker.fetch_ltp_map({"NSE_FNO": [49081, 49082, 49083]})
        self.assertIn(("NSE_FNO", 49081), result)
        self.assertNotIn(("NSE_FNO", 49082), result)
        self.assertNotIn(("NSE_FNO", 49083), result)

    def test_fetch_ltp_map_empty_request_short_circuits(self):
        """No ids in request -> no API call, empty result."""
        broker = self._make_broker()
        result = broker.fetch_ltp_map({"NSE_FNO": []})
        self.assertEqual(result, {})
        broker.dhan.ticker_data.assert_not_called()

    def test_fetch_ltp_map_failure_status_returns_empty(self):
        """A failure-status response is treated as 'no data' rather than raising."""
        broker = self._make_broker()
        broker.dhan.ticker_data.return_value = {"status": "failure"}
        self.assertEqual(broker.fetch_ltp_map({"NSE_FNO": [49081]}), {})

    def test_fetch_option_chain_unwraps_envelope(self):
        """SDK wraps {status, data: <api_response>}; wrapper returns the inner data."""
        broker = self._make_broker()
        inner = {"status": "success", "data": {"last_price": 22500.0, "oc": {}}}
        broker.dhan.option_chain.return_value = {"status": "success", "data": inner}
        out = broker.fetch_option_chain(
            under_security_id=13,
            under_exchange_segment="IDX_I",
            expiry=date.today() + timedelta(days=7),
        )
        # The wrapper returns the inner dict (one level peeled).
        self.assertEqual(out, inner)


# =============================================================================
# TEST SUITE: CENTRAL MARKET DATA FETCHER
# =============================================================================
class TestCentralMarketDataFetcher(unittest.TestCase):
    """
    Fetcher tests use a mocked broker so no real API calls are made. We
    verify that the fetcher builds the right LTP-request batch and pushes
    snapshots into the store correctly.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.fetcher = master_file.CentralMarketDataFetcher(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )

    def test_fetch_ohlc_rejects_non_1min_timeframe(self):
        """Source data is always 1-min; higher TFs are derived per-worker."""
        with self.assertRaises(ValueError):
            self.fetcher.fetch_ohlc("5")

    def test_fetch_ohlc_delegates_to_broker(self):
        """`fetch_ohlc('1')` calls `broker.fetch_index_1m_ohlc` once."""
        expected_df = pd.DataFrame(
            {"timestamp": pd.date_range("2026-05-15 09:15", periods=1, freq="1min"),
             "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]}
        )
        self.broker.fetch_index_1m_ohlc.return_value = expected_df
        result = self.fetcher.fetch_ohlc("1")
        self.broker.fetch_index_1m_ohlc.assert_called_once()
        self.assertTrue(result.equals(expected_df))

    def test_refresh_index_and_option_ltps_includes_subscriptions(self):
        """All subscribed option sec_ids are batched into one ticker_data call."""
        sub_ce = master_file.OptionSubscription(
            security_id=49081, exchange_segment="NSE_FNO",
            trading_symbol="OPT_CE", right="CE", strike=22500.0,
            expiry=date.today() + timedelta(days=7),
        )
        sub_pe = master_file.OptionSubscription(
            security_id=49082, exchange_segment="NSE_FNO",
            trading_symbol="OPT_PE", right="PE", strike=22500.0,
            expiry=date.today() + timedelta(days=7),
        )
        self.store.register_option_subscription(sub_ce, owner_id="TEST")
        self.store.register_option_subscription(sub_pe, owner_id="TEST")
        self.broker.fetch_ltp_map.return_value = {
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
             master_file.NIFTY_INDEX_SECURITY_ID): 22500.0,
            ("NSE_FNO", 49081): 100.0,
            ("NSE_FNO", 49082): 80.0,
        }
        self.fetcher.refresh_index_and_option_ltps()

        # The single call should include both subscribed legs PLUS the index.
        args, _ = self.broker.fetch_ltp_map.call_args
        request = args[0]
        self.assertIn(master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, request)
        self.assertIn("NSE_FNO", request)
        self.assertCountEqual(request["NSE_FNO"], [49081, 49082])

        # Returned LTPs were pushed into the store.
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49081), 100.0)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49082), 80.0)

    def test_refresh_swallows_broker_exceptions(self):
        """A broker failure must not propagate or kill the fetcher loop."""
        self.broker.fetch_ltp_map.side_effect = RuntimeError("network down")
        try:
            self.fetcher.refresh_index_and_option_ltps()
        except RuntimeError:
            self.fail("refresh_index_and_option_ltps should swallow broker errors")

    def test_rest_fetcher_marks_its_newest_candle_as_official(self):
        """Pure REST mode must satisfy the same watermark contract as true-up."""

        latest = pd.Timestamp("2026-08-12 09:29:00")
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [latest],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
            }
        )
        self.broker.fetch_ltp_map.return_value = {}

        # Stop after one real fetcher cycle.  Only the waiting primitive is
        # replaced; OHLC publication and SharedMarketDataStore remain real.
        self.stop_event.wait = MagicMock(side_effect=lambda _seconds: self.stop_event.set())
        self.fetcher.run()

        self.assertEqual(self.store.get("1").official_candle_ts, latest)

    def test_rest_publication_does_not_certify_a_provisional_final_minute(self):
        """A 09:29 request cannot claim its 09:29 REST row is final evidence."""

        request_started_at = datetime(2026, 8, 13, 9, 29, 59)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-08-13 09:28"), pd.Timestamp("2026-08-13 09:29")],
                "open": [100.0, 101.0],
                "high": [101.0, 102.0],
                "low": [99.0, 100.0],
                "close": [100.5, 101.5],
            }
        )
        self.broker.fetch_ltp_map.return_value = {}
        self.stop_event.wait = MagicMock(side_effect=lambda _seconds: self.stop_event.set())

        request_started_ist = request_started_at.replace(
            tzinfo=master_file.IST_TIMEZONE
        )
        with patch.object(master_file, "_ist_now", return_value=request_started_ist):
            self.fetcher.run()

        snapshot = self.store.get("1")
        self.assertEqual(snapshot.official_completed_minutes, frozenset({pd.Timestamp("2026-08-13 09:28")}))
        self.assertEqual(snapshot.official_candle_ts, pd.Timestamp("2026-08-13 09:28"))


# =============================================================================
# TEST SUITE: MARKET DATA SOURCE SELECTOR
# =============================================================================
class TestMarketDataHttpTimeout(unittest.TestCase):
    """
    The dhanhq SDK ships a 60-second HTTP default. The execution adapter already
    overrides it; the market-data client must too, so one slow Dhan response can
    never park a producer thread for a full minute.
    """

    def test_broker_client_bounds_sdk_http_timeout(self):
        http = MagicMock()
        http.timeout = 60
        with (
            patch.object(master_file, "DhanContext") as ctx_cls,
            patch.object(master_file, "dhanhq"),
        ):
            ctx_cls.return_value.get_dhan_http.return_value = http
            master_file.DhanBrokerClient("client", "token")
        self.assertEqual(http.timeout, master_file.MARKET_DATA_HTTP_TIMEOUT_SECONDS)
        self.assertLessEqual(master_file.MARKET_DATA_HTTP_TIMEOUT_SECONDS, 15)

    def test_missing_http_layer_does_not_crash_startup(self):
        """DhanContext can hand back a half-built object; degrade, don't crash."""
        with (
            patch.object(master_file, "DhanContext") as ctx_cls,
            patch.object(master_file, "dhanhq"),
        ):
            ctx_cls.return_value.get_dhan_http.return_value = None
            master_file.DhanBrokerClient("client", "token")  # must not raise


class TestMarketDataSourceSelector(unittest.TestCase):
    """
    The MARKET_DATA_SOURCE env flag picks the producer class. Anything that is
    not exactly "WEBSOCKET" must FAIL CLOSED to the battle-tested REST poller.
    """

    def test_rest_selects_central_fetcher(self):
        with patch.object(master_file, "MARKET_DATA_SOURCE", "REST"):
            self.assertIs(
                master_file._select_market_data_fetcher_class(),
                master_file.CentralMarketDataFetcher,
            )

    def test_websocket_selects_ws_fetcher(self):
        with patch.object(master_file, "MARKET_DATA_SOURCE", "WEBSOCKET"):
            self.assertIs(
                master_file._select_market_data_fetcher_class(),
                master_file.WebSocketMarketDataFetcher,
            )

    def test_unknown_value_fails_closed_to_rest(self):
        for bad_value in ("WEBSOKET", "ws", "", "TICKS"):
            with patch.object(master_file, "MARKET_DATA_SOURCE", bad_value):
                self.assertIs(
                    master_file._select_market_data_fetcher_class(),
                    master_file.CentralMarketDataFetcher,
                    bad_value,
                )


# =============================================================================
# TEST SUITE: STORE LTP FRESHNESS TOUCH (websocket health support)
# =============================================================================
class TestSharedMarketDataStoreLtpFreshnessTouch(unittest.TestCase):
    """
    `touch_ltp_freshness` re-stamps cached LTPs as fresh while the websocket
    connection is alive. It must only ever touch keys that already hold a
    positive price -- it can never invent a price for an unknown instrument.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()

    def test_restamps_existing_positive_key(self):
        key = ("NSE_FNO", 111)
        self.store.update_ltp_map({key: 55.5})
        stale = self.store._ltp_snapshots[key].fetched_at - timedelta(seconds=60)
        self.store._ltp_snapshots[key].fetched_at = stale
        self.store.touch_ltp_freshness({key})
        self.assertGreater(self.store._ltp_snapshots[key].fetched_at, stale)
        # The price itself must be untouched.
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 111), 55.5)

    def test_never_creates_missing_keys(self):
        self.store.touch_ltp_freshness({("NSE_FNO", 999)})
        self.assertNotIn(("NSE_FNO", 999), self.store._ltp_snapshots)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 999, fallback=0.0), 0.0)


# =============================================================================
# TEST SUITE: WEBSOCKET MARKET DATA FETCHER
# =============================================================================
class TestWebSocketMarketDataFetcher(unittest.TestCase):
    """
    Websocket producer tests drive the fetcher's internals directly with fake
    marketfeed packets and a MagicMock broker -- no threads, no sockets. The
    wall clock is injected (`now_ist=...`) so results do not depend on when
    the suite runs.
    """

    # A mid-session instant matching the packets below (naive IST).
    NOW = datetime(2026, 5, 15, 10, 17, 34)

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        self.stop_event = threading.Event()
        self.fetcher = master_file.WebSocketMarketDataFetcher(
            store=self.store, stop_event=self.stop_event, broker=self.broker
        )
        self.index_key = (
            master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
            master_file.NIFTY_INDEX_SECURITY_ID,
        )

    def _index_tick(self, ltp="24238.50", ltt="10:17:33"):
        """Ticker packet in the exact shape dhanhq 2.2.0 emits for NIFTY."""
        return {
            "type": "Ticker Data",
            "exchange_segment": 0,
            "security_id": master_file.NIFTY_INDEX_SECURITY_ID,
            "LTP": ltp,
            "LTT": ltt,
        }

    def _option_tick(self, security_id=49081, ltp="139.45", ltt="10:17:33"):
        return {
            "type": "Ticker Data",
            "exchange_segment": 2,
            "security_id": security_id,
            "LTP": ltp,
            "LTT": ltt,
        }

    def _register_option(self, security_id=49081):
        self.store.register_option_subscription(
            master_file.OptionSubscription(
                security_id=security_id, exchange_segment="NSE_FNO",
                trading_symbol="OPT_CE", right="CE", strike=22500.0,
                expiry=date.today() + timedelta(days=7),
            ),
            owner_id="TEST",
        )

    def test_thread_name_matches_rest_fetcher(self):
        """Log/EOD tooling keys on the thread name; both producers share it."""
        self.assertEqual(self.fetcher.name, "MarketDataFetcher")

    def test_handle_packet_updates_ltp_cache_and_confirms(self):
        self.fetcher._handle_packet(self._index_tick(), now_ist=self.NOW)
        self.assertEqual(
            self.store.get_ltp_by_secid(*self.index_key), 24238.50
        )
        self.assertIn(self.index_key, self.fetcher._confirmed_keys)
        self.assertIsNotNone(self.fetcher._last_packet_monotonic)

    def test_previous_close_confirms_without_price(self):
        packet = {
            "type": "Previous Close",
            "exchange_segment": 2,
            "security_id": 49081,
            "prev_close": "216.95",
            "prev_OI": 0,
        }
        self.fetcher._handle_packet(packet, now_ist=self.NOW)
        self.assertIn(("NSE_FNO", 49081), self.fetcher._confirmed_keys)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49081), 0.0)

    def test_index_ticks_build_bars_and_published_frame_validates(self):
        self.fetcher._handle_packet(self._index_tick("24238.50", "10:17:33"), now_ist=self.NOW)
        self.fetcher._publish_frame_if_changed()
        snapshot = self.store.get("1")
        self.assertIsNotNone(snapshot)
        # The forming minute must be present as the last row.
        self.assertEqual(
            snapshot.frame.iloc[-1]["timestamp"], pd.Timestamp("2026-05-15 10:17:00")
        )
        self.assertEqual(snapshot.frame.iloc[-1]["close"], 24238.50)

    def test_option_ticks_never_become_bars(self):
        self.fetcher._handle_packet(self._option_tick(), now_ist=self.NOW)
        self.assertTrue(self.fetcher.aggregator.tick_bars_frame().empty)
        self.assertEqual(self.store.get_ltp_by_secid("NSE_FNO", 49081), 139.45)

    def test_stale_snapshot_tick_feeds_ltp_but_not_bars(self):
        """The subscribe-replay tick carries an old LTT; cache it, never bar it."""
        self.fetcher._handle_packet(
            self._index_tick(ltp="24334.30", ltt="15:29:59"), now_ist=self.NOW
        )
        self.assertEqual(self.store.get_ltp_by_secid(*self.index_key), 24334.30)
        self.assertTrue(self.fetcher.aggregator.tick_bars_frame().empty)

    def test_utc_stamped_index_tick_builds_its_ist_bar(self):
        """25 Nov 2026 reproduction: Dhan's epoch went true-UTC, so dhanhq renders
        LTT 5h30m behind IST. Before the fix every such tick was rejected and the
        frame froze for the whole session."""
        now = datetime(2026, 11, 25, 9, 31, 40)
        self.fetcher._handle_packet(self._index_tick("25781.90", "04:01:38"), now_ist=now)
        bars = self.fetcher.aggregator.tick_bars_frame()
        self.assertEqual(list(bars["timestamp"]), [pd.Timestamp("2026-11-25 09:31:00")])
        self.assertEqual(bars.iloc[-1]["close"], 25781.90)

    def test_rejected_in_session_index_ticks_warn_once_per_minute(self):
        """A silent rejection cost all of 25 Nov; it must now reach the log."""
        now = datetime(2026, 11, 25, 9, 31, 40)
        bad = self._index_tick("25781.90", "22:01:38")  # neither IST nor UTC reading fits
        with self.assertLogs(self.fetcher.log, level="WARNING") as captured:
            self.fetcher._handle_packet(bad, now_ist=now)
            self.fetcher._handle_packet(bad, now_ist=now)
        self.assertEqual(len(captured.records), 1)
        message = captured.records[0].getMessage()
        self.assertIn("LTT=22:01:38", message)
        self.assertIn("2026-11-25 09:31:40", message)
        self.assertTrue(self.fetcher.aggregator.tick_bars_frame().empty)
        # The LTP cache still takes the price, exactly as before.
        self.assertEqual(self.store.get_ltp_by_secid(*self.index_key), 25781.90)

    def test_rejected_index_tick_outside_session_stays_quiet(self):
        """After-hours recomputes are expected rejections, not a feed fault."""
        with self.assertNoLogs(self.fetcher.log, level="WARNING"):
            self.fetcher._handle_packet(
                self._index_tick("25819.25", "13:01:38"),
                now_ist=datetime(2026, 11, 25, 18, 31, 40),
            )

    def test_minute_rollover_publishes_through_throttle(self):
        self.fetcher._handle_packet(self._index_tick("24238.50", "10:17:33"), now_ist=self.NOW)
        self.fetcher._publish_frame_if_changed()
        self.assertEqual(len(self.store.get("1").frame), 1)

        # Same-minute update inside the throttle window: not republished.
        self.fetcher._last_publish_monotonic = time.monotonic()
        self.fetcher._handle_packet(self._index_tick("24240.00", "10:17:35"),
                                    now_ist=datetime(2026, 5, 15, 10, 17, 36))
        self.fetcher._publish_frame_if_changed()
        self.assertEqual(self.store.get("1").frame.iloc[-1]["close"], 24238.50)

        # A minute rollover must bypass the throttle and publish immediately.
        self.fetcher._handle_packet(self._index_tick("24241.00", "10:18:01"),
                                    now_ist=datetime(2026, 5, 15, 10, 18, 2))
        self.fetcher._publish_frame_if_changed()
        frame = self.store.get("1").frame
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[-1]["timestamp"], pd.Timestamp("2026-05-15 10:18:00"))

    def test_desired_instruments_cover_index_and_subscriptions(self):
        self._register_option(49081)
        desired = self.fetcher._desired_instruments()
        self.assertIn(self.index_key, desired)
        self.assertIn(("NSE_FNO", 49081), desired)
        # Feed tuples use marketfeed codes and STRING security ids.
        self.assertEqual(desired[("NSE_FNO", 49081)][0], 2)
        self.assertEqual(desired[("NSE_FNO", 49081)][1], "49081")

    def test_sync_subscriptions_adds_removes_and_protects_index(self):
        feed = MagicMock()
        self.fetcher._feed = feed
        self.fetcher._subscribed_keys = {self.index_key}

        self._register_option(49081)
        self.fetcher._sync_subscriptions()
        feed.subscribe_symbols.assert_called_once()
        added = feed.subscribe_symbols.call_args[0][0]
        self.assertEqual([(t[0], t[1]) for t in added], [(2, "49081")])

        self.store.unregister_option_subscription(
            "NSE_FNO",
            49081,
            owner_id="TEST",
        )
        self.fetcher._sync_subscriptions()
        feed.unsubscribe_symbols.assert_called_once()
        removed = feed.unsubscribe_symbols.call_args[0][0]
        self.assertEqual([(t[0], t[1]) for t in removed], [(2, "49081")])
        # The index leg must never be unsubscribed.
        for call in feed.unsubscribe_symbols.call_args_list:
            for entry in call[0][0]:
                self.assertNotEqual(entry[1], str(master_file.NIFTY_INDEX_SECURITY_ID))

    def test_sync_subscriptions_skips_unknown_segment(self):
        feed = MagicMock()
        self.fetcher._feed = feed
        self.fetcher._subscribed_keys = {self.index_key}
        self.store.register_option_subscription(
            master_file.OptionSubscription(
                security_id=777, exchange_segment="MCX_WEIRD",
                trading_symbol="ODD", right="CE", strike=1.0, expiry=None,
            ),
            owner_id="TEST",
        )
        self.fetcher._sync_subscriptions()
        feed.subscribe_symbols.assert_not_called()

    def test_true_up_overwrites_completed_bar_keeps_forming(self):
        completed = pd.Timestamp("2026-05-15 10:16:00")
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(completed, 100.2)
        self.fetcher.aggregator.add_tick(completed, 100.4)
        self.fetcher.aggregator.add_tick(forming, 100.6)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-05-15 10:15:00"), completed],
                "open": [99.8, 100.0], "high": [100.4, 101.0],
                "low": [99.6, 99.5], "close": [100.1, 100.5],
            }
        )
        self.fetcher._run_true_up("test", now_ist=datetime(2026, 5, 15, 10, 17, 40))
        snapshot = self.store.get("1")
        frame = snapshot.frame
        self.assertEqual(len(frame), 3)
        self.assertEqual(snapshot.official_candle_ts, completed)
        by_ts = frame.set_index("timestamp")
        # Completed minute now carries the OFFICIAL candle...
        self.assertEqual(by_ts.loc[completed]["open"], 100.0)
        self.assertEqual(by_ts.loc[completed]["close"], 100.5)
        # ...while the forming minute keeps its tick-built values.
        self.assertEqual(by_ts.loc[forming]["close"], 100.6)

    def test_true_up_before_grace_keeps_just_closed_minute_tick_owned(self):
        """A clock-closed REST row stays provisional until the grace boundary.

        Although 10:16 has closed by the clock, its REST row must not overwrite
        the tick-built candle until a later request proves that row final.
        """

        stable = pd.Timestamp("2026-05-15 10:15:00")
        just_closed = pd.Timestamp("2026-05-15 10:16:00")
        self.fetcher.aggregator.add_tick(just_closed, 100.6)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [stable, just_closed],
                "open": [99.8, 100.0], "high": [100.4, 101.0],
                "low": [99.6, 99.5], "close": [100.1, 100.5],
            }
        )

        self.fetcher._run_true_up("reconnect", now_ist=datetime(2026, 5, 15, 10, 17, 3))

        snapshot = self.store.get("1")
        self.assertEqual(snapshot.official_completed_minutes, frozenset({stable}))
        self.assertEqual(snapshot.frame.set_index("timestamp").loc[just_closed, "close"], 100.6)

    def test_true_up_after_grace_uses_final_ohlc_and_prunes_only_stable_minutes(self):
        """At 10:17:07 the 10:16 REST candle is final and may replace ticks."""

        stable = pd.Timestamp("2026-05-15 10:15:00")
        just_closed = pd.Timestamp("2026-05-15 10:16:00")
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(just_closed, 100.6)
        self.fetcher.aggregator.add_tick(forming, 100.8)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [stable, just_closed, forming],
                "open": [99.8, 100.0, 100.1], "high": [100.4, 101.0, 101.1],
                "low": [99.6, 99.5, 99.7], "close": [100.1, 100.5, 100.2],
            }
        )

        self.fetcher._run_true_up("minute-close", now_ist=datetime(2026, 5, 15, 10, 17, 7))

        snapshot = self.store.get("1")
        self.assertEqual(snapshot.official_completed_minutes, frozenset({stable, just_closed}))
        self.assertEqual(snapshot.frame.set_index("timestamp").loc[just_closed, "close"], 100.5)
        self.assertEqual(snapshot.frame.set_index("timestamp").loc[forming, "close"], 100.8)
        self.assertEqual(self.fetcher.aggregator.tick_bars_frame()["timestamp"].tolist(), [forming])

    def test_true_up_prunes_trued_minutes_so_divergence_is_per_cycle(self):
        """Once official candles cover a minute, its tick bar must leave the
        aggregator -- otherwise every later true-up re-reports the same old
        mismatches forever (observed in the 2026-07-21 paper session)."""
        completed = pd.Timestamp("2026-05-15 10:16:00")
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(completed, 100.2)
        self.fetcher.aggregator.add_tick(forming, 100.6)
        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-05-15 10:15:00"), completed],
                "open": [99.8, 100.0], "high": [100.4, 101.0],
                "low": [99.6, 99.5], "close": [100.1, 100.5],
            }
        )
        self.fetcher._run_true_up("test", now_ist=datetime(2026, 5, 15, 10, 17, 40))
        # Only the still-tick-owned forming minute survives in the aggregator.
        remaining = self.fetcher.aggregator.tick_bars_frame()
        self.assertEqual(list(remaining["timestamp"]), [forming])
        # The published merge is unaffected: official rows + the forming bar.
        self.assertEqual(len(self.store.get("1").frame), 3)

    def test_true_up_rest_failure_keeps_tick_bars(self):
        forming = pd.Timestamp("2026-05-15 10:17:00")
        self.fetcher.aggregator.add_tick(forming, 100.6)
        self.fetcher._publish_frame_if_changed()
        self.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("REST down")
        try:
            self.fetcher._run_true_up("test", now_ist=datetime(2026, 5, 15, 10, 17, 40))
        except RuntimeError:
            self.fail("_run_true_up must swallow REST errors and keep tick bars")
        frame = self.store.get("1").frame
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["close"], 100.6)

    def test_health_touches_only_confirmed_keys_while_alive(self):
        self._register_option(49081)
        self.store.touch_ltp_freshness = MagicMock()
        self.fetcher._confirmed_keys = {self.index_key}
        self.fetcher._last_packet_monotonic = time.monotonic()
        self.fetcher._record_health_if_due()
        self.store.touch_ltp_freshness.assert_called_once_with({self.index_key})

    def test_health_never_touches_when_socket_silent(self):
        self._register_option(49081)
        self.store.touch_ltp_freshness = MagicMock()
        self.fetcher._confirmed_keys = {self.index_key, ("NSE_FNO", 49081)}
        self.fetcher._last_packet_monotonic = (
            time.monotonic() - master_file.WS_CONN_LIVENESS_SECONDS - 5.0
        )
        self.fetcher._record_health_if_due()
        self.store.touch_ltp_freshness.assert_not_called()

    def test_health_publishes_required_keys_on_cadence(self):
        self._register_option(49081)
        self.store.record_market_data_refresh = MagicMock(
            return_value=MagicMock(reasons=[])
        )
        self.fetcher._record_health_if_due()
        self.fetcher._record_health_if_due()  # Inside the cadence window: skipped.
        self.assertEqual(self.store.record_market_data_refresh.call_count, 1)
        kwargs = self.store.record_market_data_refresh.call_args[1]
        self.assertEqual(
            kwargs["required_ltp_keys"], {self.index_key, ("NSE_FNO", 49081)}
        )

    def test_warmup_retries_until_success(self):
        good = pd.DataFrame(
            {"timestamp": [pd.Timestamp("2026-05-15 10:16:00")],
             "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]}
        )
        self.broker.fetch_index_1m_ohlc.side_effect = [RuntimeError("boom"), good]
        self.fetcher.WARMUP_RETRY_SECONDS = 0.01
        self.assertTrue(self.fetcher._warmup_official_history())
        self.assertEqual(len(self.fetcher.official_frame), 1)
        self.assertIsNotNone(self.store.get("1"))

    def test_pump_rebuilds_fresh_feed_with_full_desired_set(self):
        self._register_option(49081)
        feed_one = MagicMock()
        feed_one.get_data.side_effect = RuntimeError("socket died")
        feed_two = MagicMock()

        def _stop_then_raise():
            self.stop_event.set()
            raise RuntimeError("shutdown")

        feed_two.get_data.side_effect = _stop_then_raise
        self.broker.make_market_feed.side_effect = [feed_one, feed_two]
        self.fetcher.RECONNECT_BACKOFF_INITIAL_SECONDS = 0.01
        self.fetcher._pump_main()

        self.assertEqual(self.broker.make_market_feed.call_count, 2)
        for call in self.broker.make_market_feed.call_args_list:
            instruments = call[0][0]
            ids = {entry[1] for entry in instruments}
            self.assertIn(str(master_file.NIFTY_INDEX_SECURITY_ID), ids)
            self.assertIn("49081", ids)
        # A (re)connect requests an immediate true-up (the gap backfill).
        self.assertIsNotNone(self.fetcher._trueup_reason)

    def test_supervisor_cycle_never_calls_rest(self):
        """
        The supervisor publishes frames, syncs subscriptions and records health.
        It must NEVER make a REST call: dhanhq's HTTP default is 60s, so one slow
        true-up used to freeze the whole tick->store path (observed 2026-07-22:
        13 of 16 stalls began at a true-up and lasted 59-73s).
        """
        self.fetcher._supervisor_cycle()
        self.broker.fetch_index_1m_ohlc.assert_not_called()

    def test_true_up_loop_runs_off_the_supervisor_thread(self):
        """A slow true-up blocks only its own thread, never publishing."""
        started = threading.Event()
        release = threading.Event()

        def _slow_fetch(*args, **kwargs):
            started.set()
            release.wait(5)
            return pd.DataFrame(
                {"timestamp": [pd.Timestamp("2026-05-15 10:16:00")],
                 "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5]}
            )

        self.broker.fetch_index_1m_ohlc.side_effect = _slow_fetch
        self.fetcher._trueup_reason = "test"
        worker = threading.Thread(target=self.fetcher._run_true_up, args=("test",), daemon=True)
        worker.start()
        self.assertTrue(started.wait(2), "true-up did not start")

        # While that REST call is in flight the supervisor must still publish.
        self.fetcher._handle_packet(self._index_tick("24238.50", "10:17:33"), now_ist=self.NOW)
        self.fetcher._publish_frame_if_changed()
        self.assertIsNotNone(self.store.get("1"))
        release.set()
        worker.join(5)

    def test_reconnect_closes_the_dead_feed(self):
        """
        Every reconnect builds a FRESH MarketFeed, and each one binds its own
        asyncio event loop. Dropping the reference without closing leaks that
        loop and its socket -- orphaned sockets accumulating in the kernel is
        exactly what a flaky WiFi driver handles worst.
        """
        feed_one = MagicMock()
        feed_one.get_data.side_effect = RuntimeError("socket died")
        feed_two = MagicMock()

        def _stop_then_raise():
            self.stop_event.set()
            raise RuntimeError("shutdown")

        feed_two.get_data.side_effect = _stop_then_raise
        self.broker.make_market_feed.side_effect = [feed_one, feed_two]
        self.fetcher.RECONNECT_BACKOFF_INITIAL_SECONDS = 0.01
        self.fetcher._pump_main()

        feed_one.close_connection.assert_called_once()

    def test_reconnect_close_failure_does_not_stop_reconnecting(self):
        """A dead socket often refuses to close; that must not end the pump."""
        feed_one = MagicMock()
        feed_one.get_data.side_effect = RuntimeError("socket died")
        feed_one.close_connection.side_effect = RuntimeError("already gone")
        feed_two = MagicMock()

        def _stop_then_raise():
            self.stop_event.set()
            raise RuntimeError("shutdown")

        feed_two.get_data.side_effect = _stop_then_raise
        self.broker.make_market_feed.side_effect = [feed_one, feed_two]
        self.fetcher.RECONNECT_BACKOFF_INITIAL_SECONDS = 0.01
        self.fetcher._pump_main()

        self.assertEqual(self.broker.make_market_feed.call_count, 2)

    def test_close_feed_swallows_sdk_errors(self):
        feed = MagicMock()
        feed.close_connection.side_effect = RuntimeError("loop not running")
        self.fetcher._feed = feed
        try:
            self.fetcher._close_feed()
        except RuntimeError:
            self.fail("_close_feed must swallow SDK shutdown errors")


# =============================================================================
# TEST SUITE: ADDITIONAL DATACLASS COVERAGE
# =============================================================================
class TestAdditionalDataclasses(unittest.TestCase):
    """Constructs the dataclasses that weren't tested by `TestDataclasses`."""

    def test_market_snapshot(self):
        """MarketSnapshot holds timeframe, frame, candle ts, signature, and fetched_at."""
        df = pd.DataFrame({
            "timestamp": pd.date_range("2026-05-15 09:15", periods=1, freq="1min"),
            "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5],
        })
        snap = master_file.MarketSnapshot(
            timeframe="1",
            frame=df,
            source_candle_ts=df["timestamp"].iloc[-1],
            candle_signature=master_file.build_last_row_signature(df),
            fetched_at=datetime.now(),
        )
        self.assertEqual(snap.timeframe, "1")
        self.assertEqual(snap.frame.iloc[-1]["close"], 100.5)
        self.assertIsNotNone(snap.candle_signature)

    def test_shared_store_snapshot_carries_an_optional_official_candle_watermark(self):
        """Consumers can distinguish official REST history from provisional ticks."""

        frame = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-08-12 09:29:00")],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
            }
        )
        store = master_file.SharedMarketDataStore()

        snapshot = store.update("1", frame)
        copied = store.get("1")

        self.assertTrue(hasattr(snapshot, "official_candle_ts"))
        self.assertIsNone(snapshot.official_candle_ts)
        self.assertIsNone(copied.official_candle_ts)

        watermark = pd.Timestamp("2026-08-12 09:29:00")
        self.assertIn(
            "official_candle_ts",
            inspect.signature(store.update).parameters,
        )
        store.update("1", frame, official_candle_ts=watermark)
        self.assertEqual(store.get("1").official_candle_ts, watermark)

    def test_shared_store_publishes_frame_exact_official_set_and_watermark_together(self):
        """Publish the immutable official-minute set and its watermark together.

        The immutable object is the exact minute-identity set. The DataFrame is
        still defensively copied for readers; this test does not claim that a
        pandas frame itself is immutable.
        """

        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-08-13 09:25", periods=5, freq="1min"),
                "open": [100.0] * 5,
                "high": [101.0] * 5,
                "low": [99.0] * 5,
                "close": [100.5] * 5,
            }
        )
        exact = frozenset(
            {
                pd.Timestamp("2026-08-13 09:25"),
                pd.Timestamp("2026-08-13 09:27"),
                pd.Timestamp("2026-08-13 09:29"),
            }
        )
        store = master_file.SharedMarketDataStore()

        snapshot = store.update("1", frame, official_completed_minutes=exact)
        copied = store.get("1")

        self.assertEqual(snapshot.official_completed_minutes, exact)
        self.assertEqual(copied.official_completed_minutes, exact)
        self.assertEqual(copied.official_candle_ts, pd.Timestamp("2026-08-13 09:29"))
        with self.assertRaises(AttributeError):
            copied.official_completed_minutes.add(pd.Timestamp("2026-08-13 09:26"))

    def test_ltp_snapshot(self):
        """LTPSnapshot identifies a leg and its latest price + fetched time."""
        snap = master_file.LTPSnapshot(
            segment="NSE_FNO",
            security_id=49081,
            ltp=150.5,
            fetched_at=datetime.now(),
        )
        self.assertEqual(snap.ltp, 150.5)
        self.assertEqual(snap.security_id, 49081)

    def test_option_subscription(self):
        """OptionSubscription carries everything needed to identify and refresh a leg."""
        sub = master_file.OptionSubscription(
            security_id=49081,
            exchange_segment="NSE_FNO",
            trading_symbol="NIFTY-22500-CE",
            right="CE",
            strike=22500.0,
            expiry=date(2026, 5, 22),
        )
        self.assertEqual(sub.security_id, 49081)
        self.assertEqual(sub.right, "CE")
        self.assertEqual(sub.strike, 22500.0)


class TestTimezoneAssumption(unittest.TestCase):
    """MAT-103: trading windows are pinned to Asia/Kolkata explicitly."""

    def test_ist_offset_produces_no_warning(self):
        offset = timedelta(hours=5, minutes=30)
        self.assertIsNone(master_file._timezone_assumption_warning(offset))

    def test_non_ist_host_offset_no_longer_needs_a_warning(self):
        for offset in (timedelta(0), timedelta(hours=-5), timedelta(hours=5, minutes=45)):
            self.assertIsNone(master_file._timezone_assumption_warning(offset), offset)

    def test_default_uses_system_offset(self):
        # Kept as a compatibility helper for callers from older scripts.
        system_offset = datetime.now().astimezone().utcoffset()
        self.assertIsNone(master_file._timezone_assumption_warning())
        self.assertIsNone(master_file._timezone_assumption_warning(system_offset))

    def test_ist_clock_is_timezone_aware(self):
        now = master_file._ist_now()
        self.assertIsNotNone(now.tzinfo)
        self.assertEqual(now.utcoffset(), timedelta(hours=5, minutes=30))


class TestOptionChainQuoteParsing(unittest.TestCase):
    """The pure half of the spread gate: getting a bid/ask out of the payload."""

    def test_reads_the_documented_dhan_fields(self):
        bid, ask = master_file._extract_quote_from_chain_node(
            {"top_bid_price": 100.0, "top_ask_price": 101.0}
        )
        self.assertEqual((bid, ask), (100.0, 101.0))

    def test_accepts_alternate_key_spellings(self):
        """The SDK has shifted key casing between minor releases before."""
        bid, ask = master_file._extract_quote_from_chain_node(
            {"best_bid": 10.0, "best_ask": 10.5}
        )
        self.assertEqual((bid, ask), (10.0, 10.5))

    def test_falls_back_to_the_depth_ladder(self):
        bid, ask = master_file._extract_quote_from_chain_node(
            {"depth": {"buy": [{"price": 20.0}], "sell": [{"price": 21.0}]}}
        )
        self.assertEqual((bid, ask), (20.0, 21.0))

    def test_malformed_nodes_are_no_quote_not_an_exception(self):
        for node in (None, "nonsense", {}, {"top_bid_price": "abc"}, {"depth": {"buy": []}}):
            self.assertEqual(master_file._extract_quote_from_chain_node(node), (0.0, 0.0))

    def test_finds_the_right_strike_and_side(self):
        resp = {
            "status": "success",
            "data": {"oc": {
                "22500.000000": {
                    "ce": {"top_bid_price": 100.0, "top_ask_price": 101.0},
                    "pe": {"top_bid_price": 50.0, "top_ask_price": 52.0},
                },
                "22600.000000": {"ce": {"top_bid_price": 1.0, "top_ask_price": 9.0}},
            }},
        }
        self.assertEqual(master_file._parse_option_chain_quote(resp, 22500.0, "CE"), (100.0, 101.0))
        self.assertEqual(master_file._parse_option_chain_quote(resp, 22500.0, "PE"), (50.0, 52.0))
        # Strike keys are stringified floats, so the match must be numeric.
        self.assertEqual(master_file._parse_option_chain_quote(resp, 22600, "CE"), (1.0, 9.0))

    def test_absent_strike_or_failed_status_is_no_quote(self):
        ok = {"status": "success", "data": {"oc": {"1.0": {"ce": {"top_bid_price": 1.0,
                                                                 "top_ask_price": 2.0}}}}}
        self.assertEqual(master_file._parse_option_chain_quote(ok, 99999.0, "CE"), (0.0, 0.0))
        failed = {"status": "failure", "data": {"oc": {"1.0": {"ce": {"top_bid_price": 1.0,
                                                                     "top_ask_price": 2.0}}}}}
        self.assertEqual(master_file._parse_option_chain_quote(failed, 1.0, "CE"), (0.0, 0.0))
        self.assertEqual(master_file._parse_option_chain_quote(None, 1.0, "CE"), (0.0, 0.0))


class TestRelativeSpreadPct(unittest.TestCase):
    """`_relative_spread_pct`: the bid/ask spread as a percentage of the mid price."""
    def test_spread_is_measured_against_the_mid(self):
        # bid 99 / ask 101 -> mid 100 -> 2 wide -> 2%.
        self.assertAlmostEqual(master_file._relative_spread_pct(99.0, 101.0), 2.0)

    def test_a_broken_book_is_unknown_never_tight(self):
        """None, not 0.0 -- a crossed or empty book must never read as a tight one."""
        for bid, ask in ((0.0, 10.0), (10.0, 0.0), (11.0, 10.0), (-1.0, 5.0)):
            self.assertIsNone(master_file._relative_spread_pct(bid, ask))


class TestChainLiquidityScore(unittest.TestCase):
    """Reproduces the upstream compute_chain_metrics arithmetic."""

    @staticmethod
    def _chain(nodes):
        return {"status": "success", "data": {"oc": nodes}}

    def test_matches_the_upstream_formula(self):
        # One strike, CE only: bid 99 / ask 101 -> spread 2%, oi 5000.
        # spread_score = 100 - 2*8 = 84 ; oi_score = 5000/100 = 50
        # liquidity = 84*0.6 + 50*0.4 = 50.4 + 20 = 70.4
        score, parts = master_file._chain_liquidity_score(self._chain({
            "22500.000000": {"ce": {"top_bid_price": 99.0, "top_ask_price": 101.0, "oi": 5000}},
        }))
        self.assertAlmostEqual(score, 70.4, places=6)
        self.assertAlmostEqual(parts["spread_score"], 84.0)
        self.assertAlmostEqual(parts["oi_score"], 50.0)

    def test_scores_are_clamped_at_both_ends(self):
        # Spread 20% -> 100-160 = -60, clamped to 0. OI 2,000,000 -> clamped to 100.
        score, parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"top_bid_price": 90.0, "top_ask_price": 110.0, "oi": 2000000}},
        }))
        self.assertEqual(parts["spread_score"], 0.0)
        self.assertEqual(parts["oi_score"], 100.0)
        self.assertAlmostEqual(score, 40.0)

    def test_uses_the_upper_median_like_upstream(self):
        """`sorted(x)[len(x)//2]`, NOT the mean of the two middle values."""
        # Four quoted legs with spreads 0%, 2%, 4%, 20%; upper median = 4%.
        _score, parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"top_bid_price": 100.0, "top_ask_price": 100.0, "oi": 100},
                    "pe": {"top_bid_price": 99.0, "top_ask_price": 101.0, "oi": 100}},
            "2.0": {"ce": {"top_bid_price": 98.0, "top_ask_price": 102.0, "oi": 100},
                    "pe": {"top_bid_price": 90.0, "top_ask_price": 110.0, "oi": 100}},
        }))
        self.assertAlmostEqual(parts["median_spread_pct"], 4.0)
        self.assertEqual(parts["strikes"], 4)

    def test_both_ce_and_pe_legs_count(self):
        _score, parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"top_bid_price": 1.0, "top_ask_price": 1.0, "oi": 10},
                    "pe": {"top_bid_price": 1.0, "top_ask_price": 1.0, "oi": 10}},
        }))
        self.assertEqual(parts["strikes"], 2)

    def test_missing_components_fall_back_to_fifty_like_upstream(self):
        """A chain with strikes but no usable quotes/OI scores 50, not 0."""
        score, _parts = master_file._chain_liquidity_score(self._chain({
            "1.0": {"ce": {"last_price": 5.0}},
        }))
        self.assertAlmostEqual(score, 50.0)

    def test_an_empty_or_broken_chain_is_unknown_not_liquid(self):
        """Deliberate deviation: upstream scores an EMPTY chain 50 and lets it
        through. Here it is None, so live fails closed."""
        for resp in (None, {}, {"status": "failure", "data": {"oc": {"1.0": {}}}},
                     self._chain({})):
            score, _ = master_file._chain_liquidity_score(resp)
            self.assertIsNone(score)


class TestPaperPositionEntryTimestamp(unittest.TestCase):
    """Entry time is reporting data, so it is recorded but never validated."""

    @staticmethod
    def _resumable_record():
        return {
            "direction": "LONG",
            "symbol": "NIFTY-24550-CE",
            "quantity": 75,
            "entry_trade_price": 112.35,
            "entry_underlying": 24561.2,
            "stop_underlying": 24510.0,
            "target_underlying": 24640.0,
            "option_security_id": 43210,
            "option_exchange_segment": "NSE_FNO",
            "option_right": "CE",
            "option_strike": 24550.0,
            "option_expiry": "2026-08-11",
            "option_lot_size": 75,
            "option_opening_side": "BUY",
        }

    def test_a_fresh_position_defaults_to_no_entry_time(self):
        self.assertIsNone(master_file.PaperPosition().entry_timestamp)

    def test_a_resumed_record_without_the_field_still_resumes(self):
        """Records written before this field existed must not be rejected."""
        record = self._resumable_record()
        record.pop("entry_timestamp", None)
        position = master_file._paper_position_from_record(record)
        self.assertTrue(position.active)
        self.assertIsNone(position.entry_timestamp)

    def test_a_resumed_record_carries_its_entry_time_back(self):
        record = dict(self._resumable_record(), entry_timestamp="2026-09-10T10:17:45")
        position = master_file._paper_position_from_record(record)
        self.assertEqual(position.entry_timestamp, datetime(2026, 9, 10, 10, 17, 45))

    def test_an_unreadable_entry_time_never_blocks_a_resume(self):
        record = dict(self._resumable_record(), entry_timestamp="not a timestamp")
        position = master_file._paper_position_from_record(record)
        self.assertTrue(position.active)
        self.assertIsNone(position.entry_timestamp)

    def test_the_parser_normalises_away_a_timezone(self):
        """Every other timestamp the runner stamps is naive local."""
        parsed = master_file._parse_naive_timestamp("2026-09-10T10:17:45+05:30")
        self.assertIsNone(parsed.tzinfo)
        self.assertEqual(parsed, datetime(2026, 9, 10, 10, 17, 45))
        self.assertIsNone(master_file._parse_naive_timestamp(None))
        self.assertIsNone(master_file._parse_naive_timestamp("  "))


class TestSecondaryInstrumentFeed(unittest.TestCase):
    """BankNIFTY on the chart, and how thoroughly it is kept off the trading path.

    The store gained an instrument dimension for one reason: so the monitoring
    chart can show a second index. Nothing trades off that index, and the tests
    that matter most here are the ones proving it can do no harm -- above all
    that it cannot reach the feed-health gate driving the 30-second liquidation
    clock.
    """

    def setUp(self):
        self.store = master_file.SharedMarketDataStore()
        self.broker = MagicMock()
        # A mock rather than a real logger: the publisher only ever calls
        # .info/.warning on it, and this keeps the suite's output clean.
        self.log = MagicMock()

    def _frame(self, rows=20, session="2026-09-11", base=24500.0):
        opening = pd.Timestamp(f"{session} 09:15")
        closes = [base + index for index in range(rows)]
        return pd.DataFrame(
            {
                "timestamp": [opening + pd.Timedelta(minutes=i) for i in range(rows)],
                "open": [round(c - 1.5, 2) for c in closes],
                "high": [round(c + 3.0, 2) for c in closes],
                "low": [round(c - 3.0, 2) for c in closes],
                "close": [round(c, 2) for c in closes],
            }
        )

    def _publisher(self, **overrides):
        settings = {"enabled": True, "refresh_seconds": 60.0}
        settings.update(overrides)
        return master_file.SecondaryIndexPublisher(
            self.store, self.broker, self.log, **settings
        )

    # -- the dimension itself ------------------------------------------------
    def test_the_two_instruments_frames_do_not_overwrite_each_other(self):
        """The whole point of the key: one index's bars are not the other's.

        A shared keyspace would have the chart draw BankNIFTY prices under the
        NIFTY candles the strategies are reading -- and worse, could hand a
        worker a frame from the wrong index.
        """

        self.store.update("1", self._frame(base=24500.0))
        self.store.update(
            "1", self._frame(base=55000.0), instrument=master_file.SECONDARY_INSTRUMENT
        )

        primary = self.store.get("1")
        secondary = self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT)
        self.assertAlmostEqual(primary.frame["close"].iloc[0], 24500.0, places=2)
        self.assertAlmostEqual(secondary.frame["close"].iloc[0], 55000.0, places=2)

    def test_a_worker_reading_the_store_still_gets_nifty_without_asking(self):
        """~29 workers call `store.get("1")` and none of them was changed.

        The instrument is keyword-only with a default for exactly that reason,
        so this pins the default rather than the plumbing.
        """

        self.store.update("1", self._frame(base=24500.0))
        self.store.update(
            "1", self._frame(base=55000.0), instrument=master_file.SECONDARY_INSTRUMENT
        )

        self.assertAlmostEqual(
            self.store.get("1").frame["close"].iloc[0], 24500.0, places=2
        )
        signature, _ts, _at = self.store.peek_snapshot_meta("1")
        self.assertEqual(signature, self.store.get("1").candle_signature)

    def test_an_unpublished_instrument_reads_as_absent_not_as_empty(self):
        self.store.update("1", self._frame())

        self.assertIsNone(self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT))
        self.assertIsNone(
            self.store.peek_snapshot_meta(
                "1", instrument=master_file.SECONDARY_INSTRUMENT
            )
        )

    # -- the gate that must never move ---------------------------------------
    def test_the_health_gate_reads_the_primary_frame_alone(self):
        """THE load-bearing test of this whole change.

        `record_market_data_refresh` feeds the 30-second liquidation clock. If
        it could see the secondary instrument then a BankNIFTY frame that is
        stale -- which it routinely will be, on a cadence 30x slower than the
        NIFTY feed's -- could mark the feed unhealthy and pull a real
        auto-square-off forward. So the comparison is against a run where no
        secondary frame exists at all: the two results must be identical.
        """

        keys = {
            (
                master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
                master_file.NIFTY_INDEX_SECURITY_ID,
            )
        }

        def refresh(with_secondary):
            """One store, one refresh, so the healthy streak is comparable.

            Two independent stores rather than two refreshes of one: the
            streak counts refreshes, so a second call on the same store
            would differ for a reason that has nothing to do with the
            secondary instrument and would mask the thing being measured.
            """

            store = master_file.SharedMarketDataStore()
            store.update("1", self._frame(session="2026-09-11"))
            if with_secondary:
                # A frame from two years ago, which fails every freshness
                # rule the gate has, published under its own key.
                store.update(
                    "1",
                    self._frame(session="2024-01-02", base=55000.0),
                    instrument=master_file.SECONDARY_INSTRUMENT,
                )
            store.begin_market_data_monitoring()
            return store.record_market_data_refresh(
                ohlc_ok=True, required_ltp_keys=keys
            )

        # Identical in FULL, not field by field: anything the secondary could
        # reach would show up here.
        self.assertEqual(refresh(False), refresh(True))

    # -- the publisher --------------------------------------------------------
    def test_it_publishes_banknifty_under_its_own_key(self):
        self.broker.fetch_index_1m_ohlc.return_value = self._frame(base=55000.0)

        self.assertTrue(self._publisher().publish_if_due())

        _args, kwargs = self.broker.fetch_index_1m_ohlc.call_args
        self.assertEqual(kwargs["security_id"], master_file.BANKNIFTY_INDEX_SECURITY_ID)
        self.assertIsNotNone(
            self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT)
        )
        self.assertIsNone(self.store.get("1"), "the primary key must stay untouched")

    def test_it_is_silent_and_makes_no_call_when_disabled(self):
        """The shipped default. Off, it costs one boolean read."""

        self.assertFalse(self._publisher(enabled=False).publish_if_due())
        self.broker.fetch_index_1m_ohlc.assert_not_called()

    def test_a_failing_fetch_is_swallowed_rather_than_raised_at_the_producer(self):
        """A cycle that cannot price BankNIFTY must still publish NIFTY.

        The call site sits in the producer's loop, so an exception escaping here
        would skip the rest of that cycle -- including, in the websocket
        producer, the subscription sync.
        """

        self.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("Dhan said no")

        self.assertFalse(self._publisher().publish_if_due())

    def test_a_frame_the_primary_feed_would_reject_is_rejected_here_too(self):
        """`validate_ohlc_frame` is not relaxed for a monitoring instrument."""

        self.broker.fetch_index_1m_ohlc.return_value = pd.DataFrame(
            {"timestamp": [pd.Timestamp("2026-09-11 09:15")], "close": [55000.0]}
        )

        self.assertFalse(self._publisher().publish_if_due())
        self.assertIsNone(
            self.store.get("1", instrument=master_file.SECONDARY_INSTRUMENT)
        )

    def test_it_honours_its_own_cadence_rather_than_the_poll_interval(self):
        """FETCH_POLL_SECONDS is 2 and the chart draws one bar a minute.

        At the poll rate this would add roughly 1,800 broker calls a session for
        nothing, so the interval is the publisher's own.
        """

        self.broker.fetch_index_1m_ohlc.return_value = self._frame(base=55000.0)
        publisher = self._publisher(refresh_seconds=60.0)

        self.assertTrue(publisher.publish_if_due())
        for _ in range(30):
            self.assertFalse(publisher.publish_if_due())

        self.assertEqual(self.broker.fetch_index_1m_ohlc.call_count, 1)

    def test_a_failed_fetch_waits_for_the_next_interval_rather_than_retrying(self):
        """The deadline is re-armed BEFORE the call, deliberately.

        Re-arming afterwards would turn a broker that is refusing into a fetch
        on every single cycle -- the opposite of what the cadence is for, and at
        the worst possible moment.
        """

        self.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("Dhan said no")
        publisher = self._publisher(refresh_seconds=60.0)

        for _ in range(10):
            publisher.publish_if_due()

        self.assertEqual(self.broker.fetch_index_1m_ohlc.call_count, 1)

    def test_both_producers_own_one(self):
        """Both feed modes serve the chart, and neither grows a second copy.

        The websocket producer deliberately does NOT build BankNIFTY bars from
        ticks: it has one aggregator gated on the NIFTY security id, and a
        minute-latency REST bar is the right answer for an index nothing trades
        off.
        """

        for producer in (
            master_file.CentralMarketDataFetcher,
            master_file.WebSocketMarketDataFetcher,
        ):
            with self.subTest(producer=producer.__name__):
                fetcher = producer(
                    store=self.store, stop_event=threading.Event(), broker=self.broker
                )
                self.assertIsInstance(
                    fetcher.secondary_index, master_file.SecondaryIndexPublisher
                )

    # -- the chart payload ----------------------------------------------------
    def test_each_instrument_gets_its_own_chart_payload(self):
        self.store.update("1", self._frame(rows=60, base=24500.0))
        self.store.update(
            "1",
            self._frame(rows=60, base=55000.0),
            instrument=master_file.SECONDARY_INSTRUMENT,
        )
        names = (master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT)
        caches = {name: master_file._DashboardChartCache(max_bars=120) for name in names}

        for name, cache in caches.items():
            master_file._dashboard_chart_payload(self.store, cache, instrument=name)

        series = {
            name: master_file._dashboard_chart_series(caches[name], instrument=name)
            for name in names
        }

        for name in names:
            self.assertEqual(series[name]["instrument"], name)
        self.assertAlmostEqual(
            series[master_file.PRIMARY_INSTRUMENT]["timeframes"]["1"]["bars"][0]["close"],
            24500.0,
            places=2,
        )
        self.assertAlmostEqual(
            series[master_file.SECONDARY_INSTRUMENT]["timeframes"]["1"]["bars"][0]["close"],
            55000.0,
            places=2,
        )

    def test_an_instrument_with_no_frame_reports_no_data_rather_than_raising(self):
        """The default config publishes NIFTY alone, and the page must cope."""

        self.store.update("1", self._frame(rows=60))
        cache = master_file._DashboardChartCache(max_bars=120)

        block = master_file._dashboard_chart_payload(
            self.store, cache, instrument=master_file.SECONDARY_INSTRUMENT
        )

        self.assertEqual(block["state"], "NO_DATA")

    def test_the_document_carries_one_chart_block_per_offered_instrument(self):
        self.store.update("1", self._frame(rows=60))
        caches = {
            name: master_file._DashboardChartCache(max_bars=120)
            for name in (
                master_file.PRIMARY_INSTRUMENT,
                master_file.SECONDARY_INSTRUMENT,
            )
        }

        document = master_file._dashboard_document([], self.store, None, caches)

        self.assertEqual(
            set(document["chart"]),
            {master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT},
        )
        self.assertEqual(
            document["chart"][master_file.SECONDARY_INSTRUMENT]["state"], "NO_DATA"
        )

    def test_the_offered_set_is_just_the_primary_until_the_knob_is_on(self):
        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", False):
            self.assertEqual(
                master_file._dashboard_chart_instruments(),
                (master_file.PRIMARY_INSTRUMENT,),
            )
        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", True):
            self.assertEqual(
                master_file._dashboard_chart_instruments(),
                (master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT),
            )

    def test_history_is_loaded_for_the_secondary_only_when_it_is_offered(self):
        """The second CSV costs ~29 seconds and ~63 MB; it is not loaded unasked."""

        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", False):
            self.assertEqual(
                list(master_file._dashboard_history_instruments()),
                [master_file.PRIMARY_INSTRUMENT],
            )
        with patch.object(master_file, "DASHBOARD_BANKNIFTY_ENABLED", True):
            wanted = master_file._dashboard_history_instruments()

        self.assertEqual(
            list(wanted),
            [master_file.PRIMARY_INSTRUMENT, master_file.SECONDARY_INSTRUMENT],
            "the primary must load FIRST, so its scroll-back is ready as early as before",
        )
        self.assertIn("banknifty", str(wanted[master_file.SECONDARY_INSTRUMENT]).lower())


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
