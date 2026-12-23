"""Tests for ``trading_runtime/config.py``: the broker execution adapters as config.py loads them
(Shoonya, Kotak, Flattrade).

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import hashlib
import json
import os
import sys
import unittest
from datetime import date
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs

import pandas as pd

import tests.trading_runtime.runtime_test_support as _support
from dependencies.broker_contract import OrderResult, OrderStatus
from tests.trading_runtime.runtime_test_support import (
    flattrade_diagnostic_module,
    flattrade_module,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestShoonyaOrderAck(unittest.TestCase):
    """
    NorenApi.place_order preserves both success and error dictionaries. The
    wrapper's `_is_order_ack` must tell a real acknowledgement apart from a
    rejection or indeterminate response.
    """

    def setUp(self):
        self.client = master_file.shoonya_execution_client
        if self.client is None:
            self.skipTest("Shoonya execution layer not importable in this environment.")

    def test_acknowledged_payloads(self):
        self.assertTrue(self.client._is_order_ack(
            {"stat": "Ok", "norenordno": "250612000123"}))
        self.assertTrue(self.client._is_order_ack(
            {"stat": "ok", "norenordno": "ABC123", "request_time": "..."}))

    def test_rejected_or_error_payloads(self):
        for bad in (
            {"stat": "Not_Ok", "emsg": "RMS rejected"},
            {"norenordno": "ABC123"},          # missing stat == Ok
            {"stat": "Ok"},                    # missing norenordno
            {},
            None,
            "oops",
        ):
            self.assertFalse(self.client._is_order_ack(bad), bad)

    def test_generate_totp_blank_secret_returns_empty(self):
        """No secret -> "" (caller then prompts / aborts), never a crash."""
        self.assertEqual(type(self.client)._generate_totp(""), "")
        self.assertEqual(type(self.client)._generate_totp("   "), "")


class _StubNoren:
    """Minimal stand-in for the NorenApi client exposing only single_order_history."""

    def __init__(self, history):
        self._history = history

    def single_order_history(self, orderno=None):
        return self._history


class TestShoonyaFillConfirmation(unittest.TestCase):
    """
    Shoonya's place_order only ACKNOWLEDGES an order; the wrapper must confirm a
    real fill via single_order_history before reporting success.
    """

    def setUp(self):
        # Same guard as TestShoonyaOrderAck: without the optional Shoonya deps
        # the master binds shoonya_execution_client to None, and type(None)()
        # below would blow up instead of skipping.
        if master_file.shoonya_execution_client is None:
            self.skipTest("Shoonya execution layer not importable in this environment.")

    def _client(self, history):
        c = type(master_file.shoonya_execution_client)()  # fresh instance, not the singleton
        c.client = _StubNoren(history)
        c.is_logged_in = True
        return c

    @staticmethod
    def _hist(state, fld=75, qty=75, rej="--", avgprc="0"):
        # single_order_history returns a LIST of rows (newest first).
        return [{
            "status": state,
            "fillshares": fld,
            "qty": qty,
            "rejreason": rej,
            "avgprc": avgprc,
        }]

    def test_order_status_parses_latest_row(self):
        c = self._client(self._hist("COMPLETE", fld=50, qty=75, avgprc="125.25"))
        state, filled, qty, _reason, average = c._order_status("ORD1")
        self.assertEqual((state, filled, qty), ("complete", 50, 75))
        self.assertEqual(average, 125.25)

    def test_get_order_status_exposes_documented_average_price(self):
        c = self._client(self._hist("COMPLETE", avgprc="125.25"))

        result = c.get_order_status("ORD1", requested_quantity=75)

        self.assertEqual(result.average_fill_price, 125.25)

    def test_confirm_fill_returns_on_complete(self):
        c = self._client(self._hist("COMPLETE", fld=75, qty=75))
        result = c._confirm_fill("ORD1", 75)
        self.assertEqual(result.status, OrderStatus.FILLED)
        self.assertEqual(result.filled_quantity, 75)

    def test_confirm_fill_returns_explicit_rejection(self):
        c = self._client(self._hist("REJECTED", fld=0, qty=75, rej="RMS: margin"))
        result = c._confirm_fill("ORD1", 75)
        self.assertEqual(result.status, OrderStatus.REJECTED)
        self.assertEqual(result.filled_quantity, 0)
        self.assertIn("margin", result.reason)

    def test_confirm_fill_timeout_is_unknown(self):
        c = self._client(self._hist("OPEN", fld=0, qty=75))
        mod = type(c).__module__
        smod = sys.modules[mod]
        with patch.object(smod, "_FILL_TIMEOUT_SECONDS", 0.05), \
             patch.object(smod, "_FILL_POLL_INTERVAL", 0.01):
            result = c._confirm_fill("ORD1", 75)
        self.assertEqual(result.status, OrderStatus.UNKNOWN)
        self.assertIn("indeterminate", result.reason.lower())

    def test_confirm_fill_timeout_preserves_last_known_average_price(self):
        c = self._client(
            self._hist("OPEN", fld=25, qty=75, avgprc="101.50")
        )
        mod = type(c).__module__
        smod = sys.modules[mod]
        with patch.object(smod, "_FILL_TIMEOUT_SECONDS", 0.05), \
             patch.object(smod, "_FILL_POLL_INTERVAL", 0.01):
            result = c._confirm_fill("ORD1", 75)

        self.assertEqual(result.filled_quantity, 25)
        self.assertEqual(result.average_fill_price, 101.50)


class _StubKotak:
    """Official v2 order-history row wrapper used without a broker session."""

    def __init__(self, row):
        self._row = row

    def order_history(self, order_id=None):
        return {"data": {"stat": "Ok", "data": [self._row]}}


class TestKotakFillPrice(unittest.TestCase):
    """Kotak v2 documents the traded average as ``avgPrc``."""

    def setUp(self):
        if master_file.kotak_execution_client is None:
            self.skipTest("Kotak execution layer not importable in this environment.")
        self.client = type(master_file.kotak_execution_client)()
        self.client.client = _StubKotak({
            "ordSt": "complete",
            "fldQty": "75",
            "qty": "75",
            "rejRsn": "--",
            "avgPrc": "125.25",
        })
        self.client.is_logged_in = True

    def test_order_status_exposes_documented_average_price(self):
        with patch.object(
            self.client,
            "_sdk_call",
            side_effect=lambda _name, call, **_kwargs: call(),
        ):
            result = self.client.get_order_status(
                "KOTAK-1",
                requested_quantity=75,
            )

        self.assertEqual(result.average_fill_price, 125.25)

    def test_confirm_fill_timeout_preserves_last_known_average_price(self):
        partial = OrderResult(
            order_id="KOTAK-1",
            requested_quantity=75,
            filled_quantity=25,
            remaining_quantity=50,
            status=OrderStatus.PARTIAL,
            broker_state="OPEN",
            reason="partial",
            average_fill_price=101.5,
        )
        module = sys.modules[type(self.client).__module__]
        with patch.object(
            self.client,
            "get_order_status",
            return_value=partial,
        ), patch.object(module, "_FILL_TIMEOUT_SECONDS", 0.05), patch.object(
            module,
            "_FILL_POLL_INTERVAL",
            0.01,
        ):
            result = self.client._confirm_fill("KOTAK-1", 75)

        self.assertEqual(result.filled_quantity, 25)
        self.assertEqual(result.average_fill_price, 101.5)


class TestShoonyaSymbolResolution(unittest.TestCase):
    """
    Shoonya's place_order needs a tsym shaped <UNDERLYING><DDMMMYY><C|P><STRIKE>.
    The resolver BUILDS that string and, when the NFO symbol master is loaded,
    validates membership (returning "" on a miss).
    """

    def _client(self):
        client = master_file.shoonya_execution_client
        if client is None:
            self.skipTest("Shoonya execution layer not importable in this environment.")
        return type(client)()  # fresh instance, not the singleton (clean cache)

    def test_builds_tsym_when_master_not_loaded(self):
        c = self._client()  # _symbol_set is None -> trust the construction
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "CE", 22500),
            "NIFTY25JUN26C22500",
        )
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "PE", 22500),
            "NIFTY25JUN26P22500",
        )

    def test_validates_against_loaded_master(self):
        c = self._client()
        c._symbol_set = {"NIFTY25JUN26C22500"}  # only this contract exists
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "CE", 22500),
            "NIFTY25JUN26C22500",
        )

    def test_resolution_miss_returns_empty(self):
        c = self._client()
        c._symbol_set = {"NIFTY25JUN26C23000"}  # wanted strike absent
        self.assertEqual(
            c.resolve_option_symbol("NIFTY", date(2026, 6, 25), "CE", 22500), ""
        )


class _FakeHttpResponse:
    """Small requests.Response stand-in used by the offline Flattrade tests."""

    def __init__(self, payload, text=""):
        self._payload = payload
        self.text = text

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeClock:
    """Controllable monotonic clock so rate-limit tests never really sleep."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class TestFlattradeAuthentication(unittest.TestCase):
    """Flattrade login must validate a token or perform the documented code exchange."""

    def setUp(self):
        self.assertIsNotNone(
            flattrade_module,
            "dependencies/flattrade_api/flattrade_execution.py has not been implemented",
        )
        self.client = flattrade_module.FlattradeExecutionClient()
        self.session = MagicMock()
        self.client.client = self.session

    def test_existing_access_token_is_validated_with_user_details(self):
        self.session.post.return_value = _FakeHttpResponse(
            {"stat": "Ok", "actid": "FT123", "exarr": ["NFO"]}
        )
        env = {
            "FLATTRADE_CLIENT_ID": "FT123",
            "FLATTRADE_ACCESS_TOKEN": "daily-token",
            "FLATTRADE_API_KEY": "",
            "FLATTRADE_API_SECRET": "",
        }
        with patch.dict(os.environ, env, clear=False):
            self.assertTrue(self.client.ensure_logged_in())

        self.assertTrue(self.client.is_logged_in)
        self.assertEqual(self.client._access_token, "daily-token")
        _, kwargs = self.session.post.call_args
        self.assertEqual(kwargs["timeout"], flattrade_module._API_TIMEOUT_SECONDS)
        posted = parse_qs(kwargs["data"])
        self.assertEqual(json.loads(posted["jData"][0]), {"uid": "FT123"})
        self.assertEqual(posted["jKey"], ["daily-token"])
        self.assertEqual(kwargs["headers"], {"Content-Type": "application/json"})

    def test_browser_request_code_is_hashed_exchanged_and_validated(self):
        self.session.post.side_effect = [
            _FakeHttpResponse({"status": "Ok", "token": "issued-token", "client": "FT123"}),
            _FakeHttpResponse({"stat": "Ok", "actid": "FT123", "exarr": ["NFO"]}),
        ]
        env = {
            "FLATTRADE_CLIENT_ID": "FT123",
            "FLATTRADE_ACCESS_TOKEN": "",
            "FLATTRADE_API_KEY": "public-key",
            "FLATTRADE_API_SECRET": "raw-secret",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.object(flattrade_module.webbrowser, "open", return_value=True) as open_browser, \
             patch.object(flattrade_module, "ask_hidden", return_value="request-code"):
            self.assertTrue(self.client.ensure_logged_in())

        expected_hash = hashlib.sha256(
            b"public-keyrequest-coderaw-secret"
        ).hexdigest()
        open_browser.assert_called_once_with(
            "https://auth.flattrade.in/?app_key=public-key"
        )
        token_call = self.session.post.call_args_list[0]
        self.assertEqual(token_call.args[0], flattrade_module._TOKEN_URL)
        self.assertEqual(
            token_call.kwargs["json"],
            {
                "api_key": "public-key",
                "request_code": "request-code",
                "api_secret": expected_hash,
            },
        )
        self.assertEqual(self.client._access_token, "issued-token")

    def test_missing_credentials_fail_closed_without_network(self):
        env = {
            "FLATTRADE_CLIENT_ID": "",
            "FLATTRADE_ACCESS_TOKEN": "",
            "FLATTRADE_API_KEY": "",
            "FLATTRADE_API_SECRET": "",
        }
        with patch.dict(os.environ, env, clear=False):
            self.assertFalse(self.client.ensure_logged_in())
        self.session.post.assert_not_called()

    def test_failed_exchange_logs_no_secret_or_request_code(self):
        self.session.post.return_value = _FakeHttpResponse(
            {"status": "Not_Ok", "emsg": "invalid input"}
        )
        env = {
            "FLATTRADE_CLIENT_ID": "FT123",
            "FLATTRADE_ACCESS_TOKEN": "",
            "FLATTRADE_API_KEY": "public-key",
            "FLATTRADE_API_SECRET": "raw-secret",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.object(flattrade_module.webbrowser, "open", return_value=True), \
             patch.object(flattrade_module, "ask_hidden", return_value="request-code"), \
             self.assertLogs(flattrade_module.log, level="ERROR") as captured:
            self.assertFalse(self.client.ensure_logged_in())
        joined = "\n".join(captured.output)
        self.assertNotIn("raw-secret", joined)
        self.assertNotIn("request-code", joined)


class TestFlattradeRateLimits(unittest.TestCase):
    """The client must wait for short bursts and fail before stale minute waits."""

    def setUp(self):
        self.assertIsNotNone(flattrade_module)

    def test_short_per_second_limit_waits_for_a_slot(self):
        clock = _FakeClock()
        limiter = flattrade_module._RollingWindowRateLimiter(
            per_second=2,
            per_minute=10,
            max_wait_seconds=2.0,
            clock=clock.monotonic,
            sleeper=clock.sleep,
            label="test",
        )
        limiter.acquire()
        limiter.acquire()
        limiter.acquire()
        self.assertTrue(clock.sleeps)
        self.assertGreaterEqual(clock.now, 1.0)

    def test_exhausted_minute_limit_raises_before_http_request(self):
        clock = _FakeClock()
        limiter = flattrade_module._RollingWindowRateLimiter(
            per_second=10,
            per_minute=2,
            max_wait_seconds=0.0,
            clock=clock.monotonic,
            sleeper=clock.sleep,
            label="test",
        )
        limiter.acquire()
        limiter.acquire()

        client = flattrade_module.FlattradeExecutionClient()
        client.client = MagicMock()
        client._access_token = "token"
        client._client_id = "FT123"
        client._api_limiter = limiter
        with self.assertRaises(RuntimeError):
            client._post_api("UserDetails", {"uid": "FT123"})
        client.client.post.assert_not_called()


class TestFlattradeSymbolResolution(unittest.TestCase):
    """Option resolution must use exact rows from Flattrade's official CSV schema."""

    def setUp(self):
        self.assertIsNotNone(flattrade_module)
        self.client = flattrade_module.FlattradeExecutionClient()
        raw = pd.DataFrame(
            [
                {
                    "Exchange": "NFO",
                    "Token": "51377",
                    "Lotsize": "65",
                    "Symbol": "NIFTY",
                    "Tradingsymbol": "NIFTY14JUL26C24150",
                    "Instrument": "OPTIDX",
                    "Expiry": "14-JUL-2026",
                    "Strike": "24150.00",
                    "Optiontype": "CE",
                }
            ]
        )
        self.client._scrip_df = self.client._prepare_scrip_master(raw)

    def test_exact_contract_resolves_and_is_cached(self):
        with patch.object(self.client, "ensure_logged_in", return_value=True):
            symbol = self.client.resolve_option_symbol(
                "NIFTY", date(2026, 7, 14), "CE", 24150
            )
            self.client._scrip_df = pd.DataFrame()
            cached = self.client.resolve_option_symbol(
                "NIFTY", date(2026, 7, 14), "CE", 24150
            )
        self.assertEqual(symbol, "NIFTY14JUL26C24150")
        self.assertEqual(cached, symbol)

    def test_nonexistent_contract_returns_empty(self):
        with patch.object(self.client, "ensure_logged_in", return_value=True):
            self.assertEqual(
                self.client.resolve_option_symbol(
                    "NIFTY", date(2026, 7, 14), "PE", 24150
                ),
                "",
            )

    def test_malformed_master_is_rejected(self):
        with self.assertRaises(ValueError):
            self.client._prepare_scrip_master(pd.DataFrame({"Symbol": ["NIFTY"]}))


class TestFlattradeOrders(unittest.TestCase):
    """Market orders must use Flattrade mappings and confirm the complete fill."""

    def setUp(self):
        self.assertIsNotNone(flattrade_module)
        self.client = flattrade_module.FlattradeExecutionClient()
        self.client._client_id = "FT123"
        self.client._account_id = "FT123"
        self.client._access_token = "token"
        self.client.is_logged_in = True

    def test_market_order_payload_uses_documented_codes(self):
        ack = {"stat": "Ok", "norenordno": "260703000001"}
        filled = OrderResult(
            order_id="260703000001",
            requested_quantity=65,
            filled_quantity=65,
            remaining_quantity=0,
            status=OrderStatus.FILLED,
            broker_state="COMPLETE",
            reason="simulated fill",
        )
        with patch.dict(os.environ, {"FLATTRADE_MARKET_PROTECTION": "5"}), \
             patch.object(self.client, "ensure_logged_in", return_value=True), \
             patch.object(self.client, "_post_api", return_value=ack) as post_api, \
             patch.object(self.client, "_confirm_fill", return_value=filled) as confirm:
            result = self.client.place_market_order(
                symbol="NIFTY14JUL26C24150",
                side="BUY",
                quantity=65,
                exchange_segment="NFO",
                product_type="INTRADAY",
            )

        self.assertEqual(result, filled)
        endpoint, payload = post_api.call_args.args
        self.assertEqual(endpoint, "PlaceOrder")
        self.assertEqual(
            payload,
            {
                "uid": "FT123",
                "actid": "FT123",
                "exch": "NFO",
                "tsym": "NIFTY14JUL26C24150",
                "qty": "65",
                "prc": "0",
                "dscqty": "0",
                "prd": "I",
                "trantype": "B",
                "prctyp": "MKT",
                "ret": "DAY",
                "ordersource": "API",
                "mkt_protection": "5",
            },
        )
        self.assertTrue(post_api.call_args.kwargs["is_order"])
        confirm.assert_called_once_with("260703000001", 65)

    def test_invalid_order_inputs_raise_before_submission(self):
        with patch.object(self.client, "_post_api") as post_api:
            for kwargs in (
                {"symbol": "X", "side": "HOLD", "quantity": 65},
                {"symbol": "X", "side": "BUY", "quantity": 0},
                {
                    "symbol": "X",
                    "side": "BUY",
                    "quantity": 65,
                    "exchange_segment": "NSE",
                },
                {
                    "symbol": "X",
                    "side": "BUY",
                    "quantity": 65,
                    "product_type": "DELIVERY",
                },
            ):
                with self.assertRaises(ValueError):
                    self.client.place_market_order(**kwargs)
        post_api.assert_not_called()

    def test_acknowledgement_requires_ok_and_order_id(self):
        self.assertTrue(
            self.client._is_order_ack({"stat": "Ok", "norenordno": "ORD1"})
        )
        for bad in (
            {"stat": "Not_Ok", "norenordno": "ORD1"},
            {"stat": "Ok"},
            {"norenordno": "ORD1"},
            None,
        ):
            self.assertFalse(self.client._is_order_ack(bad))

    def test_order_status_parses_single_order_history(self):
        history = [
            {
                "stat": "Ok",
                "status": "COMPLETE",
                "fillshares": "65",
                "qty": "65",
                "rejreason": "",
                "avgprc": "125.25",
            }
        ]
        with patch.object(self.client, "_post_api", return_value=history):
            self.assertEqual(
                self.client._order_status("ORD1"),
                ("complete", 65, 65, "", 125.25),
            )
            result = self.client.get_order_status("ORD1", requested_quantity=65)
        self.assertEqual(result.average_fill_price, 125.25)

    def test_fill_confirmation_handles_complete_rejected_and_timeout(self):
        with patch.object(
            self.client,
            "_order_status",
            return_value=("complete", 65, 65, "", 125.25),
        ):
            complete = self.client._confirm_fill("ORD1", 65)
        self.assertEqual(complete.status, OrderStatus.FILLED)
        self.assertEqual(complete.average_fill_price, 125.25)

        with patch.object(
            self.client,
            "_order_status",
            return_value=("rejected", 0, 65, "RMS: margin", 0.0),
        ):
            rejected = self.client._confirm_fill("ORD2", 65)
        self.assertEqual(rejected.status, OrderStatus.REJECTED)

        with patch.object(
            self.client,
            "_order_status",
            return_value=("open", 25, 65, "", 101.5),
        ), patch.object(flattrade_module, "_FILL_TIMEOUT_SECONDS", 0.02), \
             patch.object(flattrade_module, "_FILL_POLL_INTERVAL", 0.005):
            unknown = self.client._confirm_fill("ORD3", 65)
        self.assertEqual(unknown.status, OrderStatus.PARTIAL)
        self.assertEqual(unknown.filled_quantity, 25)
        self.assertEqual(unknown.average_fill_price, 101.5)
        self.assertIn("indeterminate", unknown.reason.lower())

    def test_recursive_order_id_extraction_and_local_logout(self):
        self.assertEqual(
            self.client.extract_order_id({"data": [{"norenordno": "ORD9"}]}),
            "ORD9",
        )
        self.client.client = MagicMock()
        response = self.client.logout()
        self.assertEqual(response["stat"], "Ok")
        self.assertFalse(self.client.is_logged_in)
        self.assertEqual(self.client._access_token, "")
        self.client.client.close.assert_called_once()


class TestFlattradeDiagnostic(unittest.TestCase):
    """The diagnostic is read-only unless the operator explicitly confirms."""

    def setUp(self):
        self.assertIsNotNone(
            flattrade_diagnostic_module,
            "diagnose_flattrade_symbol.py has not been implemented",
        )
        raw = pd.DataFrame(
            [
                {
                    "Exchange": "NFO",
                    "Token": "1",
                    "Lotsize": "65",
                    "Symbol": "NIFTY",
                    "Tradingsymbol": "NIFTY14JUL26C24150",
                    "Instrument": "OPTIDX",
                    "Expiry": "14-JUL-2026",
                    "Strike": "24150.00",
                    "Optiontype": "CE",
                },
                {
                    "Exchange": "NFO",
                    "Token": "2",
                    "Lotsize": "65",
                    "Symbol": "NIFTY",
                    "Tradingsymbol": "NIFTY21JUL26C24150",
                    "Instrument": "OPTIDX",
                    "Expiry": "21-JUL-2026",
                    "Strike": "24150.00",
                    "Optiontype": "CE",
                },
            ]
        )
        self.client = flattrade_module.FlattradeExecutionClient()
        self.client._scrip_df = self.client._prepare_scrip_master(raw)

    def test_nearest_matching_expiry_and_lot_size_are_selected(self):
        expiry, symbol, lot_size = flattrade_diagnostic_module.select_contract(
            self.client,
            underlying="NIFTY",
            option_type="CE",
            strike=24150,
            requested_expiry=None,
            today=date(2026, 7, 3),
        )
        self.assertEqual(expiry, date(2026, 7, 14))
        self.assertEqual(symbol, "NIFTY14JUL26C24150")
        self.assertEqual(lot_size, 65)

    def test_explicit_expiry_selects_exact_contract(self):
        expiry, symbol, lot_size = flattrade_diagnostic_module.select_contract(
            self.client,
            underlying="NIFTY",
            option_type="CE",
            strike=24150,
            requested_expiry=date(2026, 7, 21),
            today=date(2026, 7, 3),
        )
        self.assertEqual((expiry, symbol, lot_size), (
            date(2026, 7, 21), "NIFTY21JUL26C24150", 65
        ))

    def test_round_trip_aborts_without_exact_yes(self):
        fake_client = MagicMock()
        with patch("builtins.input", return_value="yes"):
            placed = flattrade_diagnostic_module.place_round_trip_test_order(
                fake_client, "NIFTY14JUL26C24150", 65
            )
        self.assertFalse(placed)
        fake_client.place_market_order.assert_not_called()

    def test_real_order_requires_explicit_quantity_before_login(self):
        """The diagnostic never guesses a live quantity from a changing lot size."""

        with patch.object(
            flattrade_diagnostic_module.fe,
            "flattrade_execution_client",
        ) as client:
            result = flattrade_diagnostic_module.main(
                ["CE", "24150", "--place-order"]
            )

        self.assertEqual(result, 2)
        client.preload_scrip_master.assert_not_called()

    def test_round_trip_buys_then_sells_after_confirmation(self):
        fake_client = MagicMock()
        fake_client.place_market_order.side_effect = [
            OrderResult(
                order_id="BUY1", requested_quantity=65, filled_quantity=65,
                remaining_quantity=0, status=OrderStatus.FILLED,
                broker_state="COMPLETE", reason="simulated entry fill",
            ),
            OrderResult(
                order_id="SELL1", requested_quantity=65, filled_quantity=65,
                remaining_quantity=0, status=OrderStatus.FILLED,
                broker_state="COMPLETE", reason="simulated exit fill",
            ),
        ]
        with patch("builtins.input", return_value="YES"):
            placed = flattrade_diagnostic_module.place_round_trip_test_order(
                fake_client, "NIFTY14JUL26C24150", 65
            )
        self.assertTrue(placed)
        self.assertEqual(
            [call.kwargs["side"] for call in fake_client.place_market_order.call_args_list],
            ["BUY", "SELL"],
        )

    def test_unconfirmed_entry_warns_that_a_live_position_may_exist(self):
        fake_client = MagicMock()
        fake_client.place_market_order.side_effect = TimeoutError("fill unknown")
        with patch("builtins.input", return_value="YES"), \
             patch("builtins.print") as printed:
            placed = flattrade_diagnostic_module.place_round_trip_test_order(
                fake_client, "NIFTY14JUL26C24150", 65
            )
        self.assertFalse(placed)
        output = "\n".join(" ".join(map(str, call.args)) for call in printed.call_args_list)
        self.assertIn("MAY BE OPEN", output)


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
