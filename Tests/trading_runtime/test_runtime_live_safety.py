"""Tests for ``trading_runtime/live_safety.py``: the flat-account audit and its declared-leg and
overnight-book excusals.

Split out of the former single master suite. The runner is loaded once, by
``Tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import importlib
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import Tests.trading_runtime.runtime_test_support as _support
from Dependencies.broker_contract import BrokerQueryResult
from Tests.trading_runtime.runtime_test_support import (
    _calls_by_function,
    _FixedBrokerBooks,
    _LiveGateClient,
    _LiveGateWorker,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestOvernightBookExcusal(unittest.TestCase):
    """The audit excuses EXACT legs the store names from the BTST overnight book."""

    SYMBOL = "NIFTY25N2724500CE"

    @staticmethod
    def _position(symbol=SYMBOL, quantity=75, product="NRML"):
        """A broker position row with the test symbol, quantity and product."""
        from Dependencies.broker_contract import OpenPosition

        return OpenPosition(symbol, quantity, product)

    @staticmethod
    def _store(legs):
        """A store whose overnight book already names ``legs`` as the excused positions."""
        store = master_file.SharedMarketDataStore()
        store.overnight_declared_legs = dict(legs)
        return store

    @contextmanager
    def _live(self, *, product="INTRADAY", switch=False):
        """Context manager that patches the live config (broker ZERODHA, chosen product, tolerate-switch) for
        one audit.
        """
        with ExitStack() as stack:
            for name, value in (
                ("LIVE_TOLERATE_DECLARED_CARRIED_LEGS", switch),
                ("LIVE_PRODUCT_TYPE", product),
                ("LIVE_BROKER", "ZERODHA"),
            ):
                stack.enter_context(patch.object(master_file, name, value))
            yield

    def test_book_leg_exact_match_is_excused(self):
        """A broker row that matches the book leg's symbol, product and quantity exactly is excused by the
        audit.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = _FixedBrokerBooks([self._position()])
        with self._live():
            audit = master_file._audit_live_account(client, store)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertIn("declared_carried_positions=1", audit.evidence)

    def test_audit_symbol_write_keeps_btst_legs_added_after_its_read(self):
        """A BTST leg added between the audit's read and its symbol write is not lost from the collision guard,
        and the write is lock-guarded.
        """
        # The audit reads the excusal, then (on another thread) BTST adds a
        # leg before the audit writes the collision-guard symbols. The write
        # happens under the store's lock and folds in BTST's CURRENT legs, so
        # neither the groups-file symbol nor BTST's new one is lost.
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = _FixedBrokerBooks([self._position()])
        safety = importlib.import_module("trading_runtime.live_safety")
        real = safety._declared_carried_legs

        def read_then_btst_adds(passed_store):
            """Run the real read, then simulate BTST adding another leg before the audit writes its symbols.
            """
            result = real(passed_store)
            passed_store.overnight_declared_legs = {
                **passed_store.overnight_declared_legs, ("NEWBTSTLEG", "NRML"): 65,
            }
            return result

        with self._live(), patch.object(safety, "_declared_carried_legs", read_then_btst_adds):
            master_file._audit_live_account(client, store)
        self.assertEqual(store.declared_carried_symbols, frozenset({self.SYMBOL, "NEWBTSTLEG"}))
        self.assertIsInstance(store.declared_symbols_lock, type(threading.Lock()))

    def test_book_leg_quantity_mismatch_is_not_excused(self):
        """A broker quantity different from the book's (75 vs 150) is NOT excused, so the audit fails closed.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = _FixedBrokerBooks([self._position(quantity=150)])
        with self._live():
            audit = master_file._audit_live_account(client, store)
        self.assertFalse(audit.safe_to_enable_live)

    def test_no_book_legs_and_switch_off_is_historical_call(self):
        """With no book legs and the switch off, the audit takes the historical single-argument path unchanged.
        """
        store = self._store({})
        client = _FixedBrokerBooks([])
        verdict = master_file.StartupExposureAudit(
            safe_to_enable_live=True, reasons=(), evidence=()
        )
        safety = importlib.import_module("trading_runtime.live_safety")
        with self._live(), patch.object(
            safety, "audit_startup_exposure", return_value=verdict
        ) as audit:
            self.assertEqual(master_file._declared_carried_legs(store), (None, ""))
            master_file._audit_live_account(client, store)
        audit.assert_called_once_with(client)

    def test_book_and_groups_conflict_tolerates_nothing(self):
        """If the book and the groups file disagree on one contract's quantity, nothing is tolerated
        (declared_legs=conflict).
        """
        helper = TestDeclaredCarriedLegs
        text = json.dumps({
            "schema_version": 1,
            "groups": [{
                "name": "g", "broker": "ZERODHA", "target": 1000,
                "legs": [helper._leg(self.SYMBOL, quantity=-75)],
            }],
            "unassigned": [],
        })
        store = self._store({(self.SYMBOL, "NRML"): 75})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "position_groups.json"
            path.write_text(text, encoding="utf-8")
            with self._live(switch=True), patch.object(master_file, "GROUP_MONITOR_FILE", str(path)):
                declared, note = master_file._declared_carried_legs(store)
                audit = master_file._audit_live_account(
                    helper._Books([self._position()]), store
                )
        self.assertEqual((declared, note), ({}, "declared_legs=conflict"))
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(audit.evidence[-1], "declared_legs=conflict")

    def test_book_and_groups_same_quantity_is_one_excusal(self):
        """If the book and the groups file agree on a contract's quantity it is a single excusal, not a
        conflict.
        """
        helper = TestDeclaredCarriedLegs
        text = json.dumps({
            "schema_version": 1,
            "groups": [{
                "name": "g", "broker": "ZERODHA", "target": 1000,
                "legs": [helper._leg(self.SYMBOL, quantity=75)],
            }],
            "unassigned": [],
        })
        store = self._store({(self.SYMBOL, "NRML"): 75})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "position_groups.json"
            path.write_text(text, encoding="utf-8")
            with self._live(switch=True), patch.object(master_file, "GROUP_MONITOR_FILE", str(path)):
                declared, note = master_file._declared_carried_legs(store)
        self.assertEqual((declared, note), ({(self.SYMBOL, "NRML"): 75}, ""))

    def test_book_legs_need_an_isolated_product(self):
        """Book legs are excused only when other strategies trade INTRADAY; with LIVE_PRODUCT_TYPE=NORMAL their
        orders could merge into BTST's legs.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = _FixedBrokerBooks([self._position()])
        with self._live(product="NORMAL"):
            audit = master_file._audit_live_account(client, store)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(audit.evidence[-1], "declared_legs=product_not_isolated")

    def test_book_symbols_feed_collision_guard(self):
        """Excused book symbols feed the order path's collision guard, so an ordinary entry cannot trade onto a
        carried contract.
        """
        store = self._store({(self.SYMBOL, "NRML"): 75})
        client = _FixedBrokerBooks([self._position()])
        with self._live():
            master_file._audit_live_account(client, store)
        self.assertEqual(store.declared_carried_symbols, frozenset({self.SYMBOL}))


class TestDeclaredCarriedLegs(unittest.TestCase):
    """ADR-0023: the account audit may excuse carried legs the operator declared.

    ``LIVE_TOLERATE_DECLARED_CARRIED_LEGS`` lets live trading arm while multi-week
    option positions sit in the SAME broker account, provided each one is listed
    inside a group of the position-groups file. These tests pin which legs count
    as declared, that every failure tolerates nothing, and that all four account
    checks (startup, dashboard promotion, resume after a freeze, the shutdown
    warning) go through one helper.
    """

    CARRIED = "NIFTY25N2724500CE"

    _Books = _FixedBrokerBooks

    @classmethod
    def _position(cls, symbol=None, quantity=-75, product="NRML"):
        from Dependencies.broker_contract import OpenPosition

        return OpenPosition(symbol or cls.CARRIED, quantity, product)

    @staticmethod
    def _leg(symbol, *, quantity=-75, product="NRML", **extra):
        return {
            "symbol": symbol, "exchange": "NFO", "product": product,
            "quantity": quantity, "entry_price": 120.5, "underlying": "NIFTY",
            "expiry": "2025-11-27", "strike": 24500, "right": "CE", **extra,
        }

    @classmethod
    def _document_text(cls):
        """A groups file with one leg of every kind the rule must tell apart."""
        return json.dumps({
            "schema_version": 1,
            "groups": [
                {
                    "name": "Zerodha condor", "broker": "ZERODHA", "target": 15000,
                    "legs": [
                        cls._leg(cls.CARRIED),                                     # declared
                        cls._leg("NIFTY25N2725000CE", quantity=75, product="MIS"),  # intraday
                    ],
                },
                {
                    "name": "mStock strangle", "broker": "MSTOCK", "target": 9000,
                    "legs": [cls._leg("NIFTY25N2723500PE")],                       # other broker
                },
            ],
            # `algo.py group-legs` parks whatever the broker holds here.
            "unassigned": [cls._leg("NIFTY25N2723000PE", broker="ZERODHA")],
        })

    _DEFAULT = object()

    @contextmanager
    def _switched_on(self, file_text=_DEFAULT, *, broker="ZERODHA", product="INTRADAY"):
        """Switch the tolerance on against a temporary groups file.

        ``file_text=None`` leaves the file missing.
        """
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            path = Path(folder) / "position_groups.json"
            if file_text is self._DEFAULT:
                file_text = self._document_text()
            if file_text is not None:
                path.write_text(file_text, encoding="utf-8")
            for name, value in (
                ("LIVE_TOLERATE_DECLARED_CARRIED_LEGS", True),
                ("GROUP_MONITOR_FILE", str(path)),
                ("LIVE_BROKER", broker),
                ("LIVE_PRODUCT_TYPE", product),
            ):
                stack.enter_context(patch.object(master_file, name, value))
            yield

    # ---- the switch -------------------------------------------------------

    def test_the_switch_ships_off(self):
        root = Path(master_file.ROOT_DIR)
        source = (root / "trading_runtime" / "config.py").read_text(encoding="utf-8")
        self.assertIn('_env_bool("LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False)', source)
        template = (root / "Dependencies" / "env.example").read_text(encoding="utf-8")
        self.assertEqual(
            [
                line
                for line in template.splitlines()
                if line.startswith("LIVE_TOLERATE_DECLARED_CARRIED_LEGS")
            ],
            ["LIVE_TOLERATE_DECLARED_CARRIED_LEGS=false"],
        )

    def test_switch_off_makes_the_historical_audit_call(self):
        """Off must mean UNCHANGED: the same call, argument for argument."""
        client = self._Books([self._position()])
        store = master_file.SharedMarketDataStore()
        store.declared_carried_symbols = frozenset({"LEFT-OVER"})
        verdict = master_file.StartupExposureAudit(
            safe_to_enable_live=True, reasons=(), evidence=("relevant_positions=0",)
        )
        with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False), \
                patch.object(master_file, "audit_startup_exposure", return_value=verdict) as audit:
            self.assertEqual(master_file._declared_carried_legs(), (None, ""))
            result = master_file._audit_live_account(client, store)
        audit.assert_called_once_with(client)
        self.assertIs(result, verdict)
        self.assertEqual(store.declared_carried_symbols, frozenset())

    # ---- which legs count as declared ------------------------------------

    def test_only_grouped_carry_legs_of_the_live_broker_are_declared(self):
        with self._switched_on():
            declared, note = master_file._declared_carried_legs()
        self.assertEqual(declared, {(self.CARRIED, "NRML"): -75})
        self.assertEqual(note, "")

    def test_groups_follow_the_live_broker(self):
        with self._switched_on(broker="MSTOCK"):
            declared, _note = master_file._declared_carried_legs()
        self.assertEqual(declared, {("NIFTY25N2723500PE", "NRML"): -75})
        with self._switched_on(broker="KOTAK"):
            self.assertEqual(master_file._declared_carried_legs(), ({}, ""))

    def test_strategies_trading_the_carry_product_tolerate_nothing(self):
        """A strategy order in NRML would MERGE into the operator's position."""
        with self._switched_on(product="NORMAL"):
            self.assertEqual(
                master_file._declared_carried_legs(),
                ({}, "declared_legs=product_not_isolated"),
            )

    def test_an_unreadable_groups_file_tolerates_nothing(self):
        broken = (
            "{not json",
            json.dumps([]),
            json.dumps({"schema_version": 99, "groups": [], "unassigned": []}),
        )
        for text in broken:
            with self.subTest(text=text), self._switched_on(text):
                self.assertEqual(
                    master_file._declared_carried_legs(),
                    ({}, "declared_legs=unreadable"),
                )

    def test_a_missing_groups_file_declares_nothing(self):
        with self._switched_on(None):
            self.assertEqual(master_file._declared_carried_legs(), ({}, ""))

    # ---- the one account check -------------------------------------------

    def test_a_declared_leg_passes_the_audit_and_is_remembered_for_the_order_path(self):
        store = master_file.SharedMarketDataStore()
        client = self._Books([self._position()])
        with self._switched_on():
            audit = master_file._audit_live_account(client, store)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertIn("declared_carried_positions=1", audit.evidence)
        self.assertEqual(store.declared_carried_symbols, frozenset({self.CARRIED}))

    def test_the_same_books_block_live_with_the_switch_off(self):
        client = self._Books([self._position()])
        with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False):
            audit = master_file._audit_live_account(client)
        self.assertFalse(audit.safe_to_enable_live)

    def test_an_undeclared_position_beside_a_declared_one_still_blocks_live(self):
        client = self._Books([self._position(), self._position("NIFTY25N2724000PE")])
        with self._switched_on():
            audit = master_file._audit_live_account(client)
        self.assertFalse(audit.safe_to_enable_live)

    def test_a_leg_that_is_only_unassigned_still_blocks_live(self):
        """One `group-legs` run must not let a stray position excuse itself."""
        client = self._Books([self._position("NIFTY25N2723000PE")])
        with self._switched_on():
            audit = master_file._audit_live_account(client)
        self.assertFalse(audit.safe_to_enable_live)

    def test_why_nothing_was_tolerated_reaches_the_evidence(self):
        store = master_file.SharedMarketDataStore()
        client = self._Books([self._position()])
        with self._switched_on(product="NORMAL"):
            audit = master_file._audit_live_account(client, store)
        self.assertFalse(audit.safe_to_enable_live)
        self.assertEqual(audit.evidence[-1], "declared_legs=product_not_isolated")
        self.assertEqual(store.declared_carried_symbols, frozenset())

    # ---- all four decisions use it ---------------------------------------

    _calls_by_function = staticmethod(_calls_by_function)

    def test_no_account_audit_in_the_runner_bypasses_the_helper(self):
        """A fifth call site that forgot the tolerance (or applied its own) fails here."""
        self.assertEqual(
            list(self._calls_by_function("audit_startup_exposure")), ["_audit_live_account"]
        )

    def test_all_four_decisions_reach_the_helper_and_hand_over_the_store(self):
        """Without the store the order path's collision guard would see no legs."""
        direct = self._calls_by_function("_audit_live_account")
        self.assertEqual(
            set(direct),
            {
                "_try_unfreeze_after_flat_reconciliation",   # resume after a freeze
                "_preload_and_audit_live_account",           # startup + promotion
                "_advisory_account_audit",                   # shutdown warning
            },
        )
        through_preload = self._calls_by_function("_preload_and_audit_live_account")
        self.assertEqual(
            set(through_preload), {"_configure_startup_live_trading", "_live_promotion_refusal"}
        )
        for calls in (*direct.values(), *through_preload.values()):
            for call in calls:
                self.assertEqual(len(call.args), 2, "client AND store must be passed")

    def test_startup_arms_live_beside_a_declared_leg(self):
        workers = [_LiveGateWorker("Renko")]
        store = master_file.SharedMarketDataStore()
        client = _LiveGateClient(
            workers,
            orders=BrokerQueryResult.success(()),
            positions=BrokerQueryResult.success((self._position(),)),
        )

        def live_env(name, default=False):
            del default
            return name == "RENKO_LIVE_TRADING"

        with self._switched_on(), patch.object(master_file, "_env_bool", side_effect=live_env):
            live_count, audit = master_file._configure_startup_live_trading(
                workers, store, master_live=True, client=client
            )
        self.assertEqual(live_count, 1)
        self.assertTrue(audit.safe_to_enable_live)
        self.assertTrue(workers[0].live_trading)
        self.assertFalse(store.execution_safety.entry_freeze_snapshot()[0])
        self.assertEqual(store.declared_carried_symbols, frozenset({self.CARRIED}))
        self.assertEqual(client.mutations, [])

    def test_resume_after_a_freeze_is_not_blocked_by_a_declared_leg(self):
        store = master_file.SharedMarketDataStore()
        worker = master_file.AtmSingleLegStrategyWorker(
            store=store, stop_event=threading.Event(), broker=MagicMock()
        )
        client = self._Books([self._position()])
        with patch.object(master_file, "execution_client", client):
            with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False):
                self.assertFalse(worker._try_unfreeze_after_flat_reconciliation())
            with self._switched_on():
                self.assertTrue(worker._try_unfreeze_after_flat_reconciliation())
        self.assertEqual(store.declared_carried_symbols, frozenset({self.CARRIED}))

    def test_the_shutdown_warning_ignores_a_declared_leg(self):
        store = master_file.SharedMarketDataStore()
        store.live_session_started = True
        client = self._Books([self._position()])
        with patch.object(master_file, "LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False):
            self.assertTrue(master_file._warn_if_account_not_flat(store, client, None))
        with self._switched_on():
            self.assertFalse(master_file._warn_if_account_not_flat(store, client, None))


if __name__ == "__main__":
    # `python -m Tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
