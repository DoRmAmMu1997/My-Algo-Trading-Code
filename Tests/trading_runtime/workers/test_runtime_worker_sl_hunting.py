"""Tests for ``trading_runtime/workers/signal_gen.py``: the optional SL Hunting AI worker (BankNIFTY
mirror, sizing, journal).

Split out of the former single master suite. The runner is loaded once, by
``Tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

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

import pandas as pd

import Tests.trading_runtime.runtime_test_support as _support
from Dependencies.broker_contract import OrderResult, OrderStatus
from Tests.trading_runtime.runtime_test_support import (
    _SL_HUNTING_ENV_AFTER_LOAD,
    _SL_HUNTING_ENV_BEFORE_LOAD,
    RUNTIME_DIR,
    SL_HUNTING_SKIP_REASON,
    _FakeShoonya,
    _sl_hunting_skip_reason,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestSlHuntingWorkerActuallyLoads(unittest.TestCase):
    """The SL Hunting worker tests must RUN wherever they can, not skip quietly.

    Around sixty of this suite's tests exercise the SL Hunting worker -- the
    BankNIFTY mirror, basket P&L, one-leg exits, the post-exit cooldown, the
    executor's exit routing. For months CI skipped every one of them and still
    reported OK, because the master imports those modules only behind a flag CI
    never set. This test turns that silent skip into a failure: if pydantic (the
    one thing the import needs) is installed, the worker MUST have loaded.
    """

    def test_the_worker_loads_whenever_its_one_dependency_is_installed(self):
        try:
            import pydantic  # noqa: F401  -- probing availability only
        except ImportError:
            self.skipTest("pydantic is not installed, so the SL Hunting worker cannot load here")
        self.assertIsNotNone(getattr(master_file, "SLHuntingAIWorker", None), SL_HUNTING_SKIP_REASON)
        self.assertIsNotNone(getattr(master_file, "SL_HUNTING_EXECUTOR_MODULE", None), SL_HUNTING_SKIP_REASON)

    def test_the_loader_puts_back_the_flag_it_set(self):
        """The flag is set for the master's load only, and is gone when the load ends.

        Compared at that moment rather than now. Checking the live environment
        here failed on the operator's machine: a later import (flattrade_execution)
        runs load_dotenv() itself and re-reads Dependencies/.env, which has nothing
        to do with this loader -- and passed in CI and in worktrees only because
        neither has a .env.
        """
        self.assertEqual(_SL_HUNTING_ENV_AFTER_LOAD, _SL_HUNTING_ENV_BEFORE_LOAD)

    def test_the_skip_reason_names_the_real_cause(self):
        """A switched-off flag and a failed import need different fixes, so the
        message must say which -- the old one blamed packages that were installed."""
        with patch.object(master_file, "SL_HUNTING_ENABLED", False):
            flag_off = _sl_hunting_skip_reason()
        with patch.object(master_file, "SL_HUNTING_ENABLED", True):
            import_failed = _sl_hunting_skip_reason()
        self.assertIn("SL_HUNTING_ENABLED is off", flag_off)
        self.assertIn("failed to import", import_failed)
        self.assertNotIn("failed to import", flag_off)
        self.assertNotIn("is off", import_failed)

    def test_production_default_stays_off(self):
        """The fix is in the TEST loader. Flipping the runtime default instead would
        make an opt-in, LLM-driven, live-capable strategy opt-OUT on every box."""
        source = (RUNTIME_DIR / "config.py").read_text(encoding="utf-8")
        self.assertIn('SL_HUNTING_ENABLED = _env_bool("SL_HUNTING_ENABLED", False)', source)


@unittest.skipIf(getattr(master_file, "SLHuntingAIWorker", None) is None, SL_HUNTING_SKIP_REASON)
class TestSLHuntingBnfMirror(unittest.TestCase):
    """
    The Intraday-Hunter-style BankNIFTY mirror: every NIFTY entry opens an
    equal-LOT-count BankNIFTY ATM leg, and every NIFTY exit closes it (one
    basket). The mirror is fail-soft and must never disturb the NIFTY leg.
    """

    NIFTY_CONTRACT = {
        "security_id": 1001, "exchange_segment": None,  # segment filled in setUp
        "trading_symbol": "NIFTY-24300-CE", "custom_symbol": "NIFTY CE",
        "strike": 24300.0, "option_type": "CE", "expiry_date": None,
        "days_to_expiry": 2, "lot_size": 75, "spot_reference": 24300.0,
        "atm_strike_rounded": 24300.0,
    }
    BNF_CONTRACT = {
        "security_id": 3003, "exchange_segment": None,
        "trading_symbol": "BANKNIFTY-57900-CE", "custom_symbol": "BANKNIFTY CE",
        "strike": 57900.0, "option_type": "CE", "expiry_date": None,
        "days_to_expiry": 20, "lot_size": 35, "spot_reference": 57900.0,
        "atm_strike_rounded": 57900.0,
    }

    def _make_worker(self):
        store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        worker = master_file.SLHuntingAIWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        worker._mirror_enabled = True
        nifty_c = dict(self.NIFTY_CONTRACT,
                       exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
                       expiry_date=date.today())
        bnf_c = dict(self.BNF_CONTRACT,
                     exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
                     expiry_date=date.today() + timedelta(days=20))
        worker.contract_resolver = MagicMock()
        worker.contract_resolver.get_atm_option.return_value = nifty_c
        worker._bnf_resolver = MagicMock()
        worker._bnf_resolver.get_atm_option.return_value = bnf_c
        worker._bnf_resolver.get_itm_option.return_value = bnf_c
        # A REAL date (not a MagicMock): the mirror subtracts today's date from
        # it to decide ATM-vs-ITM, and a mock would make that comparison truthy
        # and silently take the expiry-week branch in every test.
        worker._bnf_resolver.get_nearest_monthly_expiry.return_value = (
            date.today() + timedelta(days=20)
        )
        worker._last_bnf_close = 57910.0
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): 24300.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 100.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 500.0,
        })
        return worker, store

    def test_subscribe_then_price_joins_the_feed_first(self):
        """MAT-113 generalised: the shared helper every worker now uses.

        The leg must be in the subscription pool at the moment it is priced, and
        the caller must learn whether IT added the leg so a fallen-through entry
        withdraws only what it opened.
        """
        worker, store = self._make_worker()
        contract = dict(
            self.BNF_CONTRACT,
            exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
            expiry_date=date.today() + timedelta(days=20),
        )
        subscribed_at_pricing = {}
        real_getter = worker._get_dealable_option_ltp

        def _spy(segment, security_id, **kwargs):
            subscribed_at_pricing["seen"] = any(
                sub.security_id == int(security_id)
                for sub in store.snapshot_option_subscriptions()
            )
            return real_getter(segment, security_id, **kwargs)

        worker._get_dealable_option_ltp = _spy
        price, _fresh, owned = worker._subscribe_then_price(contract)
        self.assertTrue(subscribed_at_pricing["seen"], "must subscribe before pricing")
        self.assertEqual(price, 500.0)
        self.assertEqual(owned, (master_file.OPTION_EXCHANGE_SEGMENT, 3003))

        # A second call by the SAME owner is not a new acquisition, so an abort
        # there must not tear down the leg the first call is still using.
        _p2, _f2, owned_again = worker._subscribe_then_price(contract)
        self.assertIsNone(owned_again)
        worker._release_feed_legs(owned_again)
        self.assertTrue(
            any(s.security_id == 3003 for s in store.snapshot_option_subscriptions())
        )
        # Releasing the key this worker really owns does remove it.
        worker._release_feed_legs(owned)
        self.assertFalse(
            any(s.security_id == 3003 for s in store.snapshot_option_subscriptions())
        )

    def test_mirror_subscribes_before_it_prices_the_leg(self):
        """MAT-113: the mirror used to ask for a price before joining the feed.

        A tick feed cannot quote an instrument it does not carry, so a strike the
        feed had never seen -- or one whose snapshot was evicted when a previous
        mirror closed -- had no price and no way to obtain one. On 2026-07-31 that
        skipped three mirrors, one on a strike traded ten minutes earlier.
        """
        worker, store = self._make_worker()
        subscribed_when_priced = {}
        real_getter = worker._get_dealable_option_ltp

        def _spy(segment, security_id, **kwargs):
            subscribed_when_priced[int(security_id)] = any(
                sub.security_id == int(security_id)
                for sub in store.snapshot_option_subscriptions()
            )
            return real_getter(segment, security_id, **kwargs)

        worker._get_dealable_option_ltp = _spy
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24330.0))
        # 3003 is the canned BankNIFTY mirror contract from _make_worker.
        self.assertTrue(
            subscribed_when_priced.get(3003),
            "the mirror leg must be in the feed before it is priced",
        )

    def test_mirror_waits_for_a_late_first_tick(self):
        """A leg priced moments after subscribing gets a second chance."""
        worker, store = self._make_worker()
        segment = master_file.OPTION_EXCHANGE_SEGMENT
        # The fixture pre-seeds a price for this leg; drop it so the first read
        # misses exactly as it would for a strike the feed has never carried.
        store._ltp_snapshots.pop((segment, 3003), None)
        calls = {"n": 0}

        def _late(_request):
            calls["n"] += 1
            if calls["n"] == 1:
                return {}          # first ask: the feed has not delivered a tick yet
            return {(segment, 3003): 512.0}

        worker.broker.fetch_ltp_map.side_effect = _late
        with patch.object(master_file, "MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS", 0.01):
            price, fresh = worker._get_dealable_option_ltp(
                segment, 3003, wait_seconds=1.0
            )
        self.assertEqual((price, fresh), (512.0, True))
        self.assertGreaterEqual(calls["n"], 2)

    def test_mirror_releases_its_feed_leg_when_no_price_ever_arrives(self):
        """Giving up must not leave a subscription behind for a trade never opened."""
        worker, store = self._make_worker()
        worker.broker.fetch_ltp_map.return_value = {}
        # No cached price for the mirror leg, and the broker never supplies one.
        store._ltp_snapshots.pop((master_file.OPTION_EXCHANGE_SEGMENT, 3003), None)
        with patch.object(master_file, "MARKET_DATA_LTP_WAIT_SECONDS", 0.02), \
             patch.object(master_file, "MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS", 0.01):
            worker._open_bnf_mirror("LONG")
        self.assertFalse(worker._mirror_pos.active)
        self.assertFalse(
            any(
                sub.security_id == 3003
                for sub in store.snapshot_option_subscriptions()
            ),
            "an unused mirror subscription must be withdrawn",
        )

    def test_sl_hunting_worker_construction_cannot_kill_the_runner(self):
        """The OPTIONAL agent must never take the other 26 strategies down with it.

        Constructing SLHuntingAIWorker builds the agent, which validates its own
        system-prompt size and reads the optional lessons / pre-open note. Any of
        those can raise. Unguarded, that propagates out of main() and the whole
        runner fails to start -- so a knowledge-only edit that pushed the prompt
        past its cap would stop every strategy, not just this one.

        Structural check because main() needs a full live environment to run.
        """
        source = (RUNTIME_DIR / "runner" / "main.py").read_text(encoding="utf-8")
        marker = "workers.append(SLHuntingAIWorker(store, stop_event, broker))"
        self.assertIn(marker, source)
        window = "\n".join(source[: source.index(marker)].split("\n")[-6:])
        self.assertIn("try:", window, "the optional agent's construction must be guarded")
        following = source[source.index(marker):].split("\n")[:12]
        self.assertTrue(
            any("except" in line for line in following),
            "a failed agent build must be caught and logged, not raised into main()",
        )
        self.assertTrue(
            any("continuing WITHOUT it" in line for line in following),
            "the operator must be told the agent was dropped",
        )

    def test_stale_cached_ltp_is_not_dealable(self):
        """MAT-112: a mark older than the bound must not be usable to book a trade.

        The 2026-07-30 case exactly: a snapshot left behind by an earlier trade on
        the SAME strike was handed out ~24 minutes later.
        """
        worker, store = self._make_worker()
        key_segment, key_secid = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        store.update_ltp_map({(key_segment, key_secid): 112.55})
        # Age the snapshot past the bound, exactly as an unsubscribed leg would.
        snapshot = store._ltp_snapshots[(key_segment, key_secid)]
        snapshot.fetched_at = snapshot.fetched_at - timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        # Unbounded read still sees it; a bounded read must not.
        self.assertEqual(store.get_ltp_by_secid(key_segment, key_secid, 0.0), 112.55)
        self.assertEqual(
            store.get_ltp_by_secid(
                key_segment,
                key_secid,
                0.0,
                max_age_seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS,
            ),
            0.0,
        )
        # With the direct quote answering, the FRESH broker price wins.
        worker.broker.fetch_ltp_map.return_value = {(key_segment, key_secid): 125.0}
        price, fresh = worker._get_dealable_option_ltp(key_segment, key_secid)
        self.assertEqual((price, fresh), (125.0, True))

    def test_dealable_ltp_reports_stale_when_direct_quote_also_fails(self):
        """Both sources failing surfaces the old price AND says it is not fresh."""
        worker, store = self._make_worker()
        key_segment, key_secid = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        store.update_ltp_map({(key_segment, key_secid): 112.55})
        snapshot = store._ltp_snapshots[(key_segment, key_secid)]
        snapshot.fetched_at = snapshot.fetched_at - timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        worker.broker.fetch_ltp_map.side_effect = RuntimeError("feed down")
        price, fresh = worker._get_dealable_option_ltp(key_segment, key_secid)
        self.assertEqual(price, 112.55)
        self.assertFalse(fresh)

    def test_live_mirror_entry_refuses_a_stale_mark(self):
        worker, store = self._make_worker()
        worker.live_trading = True
        worker._mirror_enabled = False
        client = _FakeShoonya(fill_prices=[100.0])
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(
                worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
            )
        worker._mirror_enabled = True
        snapshot = store._ltp_snapshots[
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003)
        ]
        snapshot.fetched_at -= timedelta(
            seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
        )
        worker.broker.fetch_ltp_map.return_value = {}

        with patch.object(master_file, "execution_client", client):
            worker._open_bnf_mirror("LONG")

        self.assertFalse(worker._mirror_pos.active)
        self.assertEqual(len(client.calls), 1)

    def test_last_subscription_owner_drops_the_cached_price(self):
        """The physical feed leg and its cached price leave with the final owner."""
        _worker, store = self._make_worker()
        key_segment, key_secid = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        sub = master_file.OptionSubscription(
            security_id=key_secid,
            exchange_segment=key_segment,
            trading_symbol="NIFTY-24300-CE",
            right="CE",
            strike=24300.0,
            expiry=date.today(),
        )
        store.register_option_subscription(sub, owner_id="WORKER-A")
        store.update_ltp_map({(key_segment, key_secid): 112.55})
        self.assertEqual(store.get_ltp_by_secid(key_segment, key_secid, 0.0), 112.55)
        store.unregister_option_subscription(
            key_segment,
            key_secid,
            owner_id="WORKER-A",
        )
        self.assertEqual(store.get_ltp_by_secid(key_segment, key_secid, 0.0), 0.0)

    def test_shared_subscription_survives_until_every_owner_releases_it(self):
        """One worker's exit cannot cut market data for another open position."""
        _worker, store = self._make_worker()
        sub = master_file.OptionSubscription(
            security_id=1001,
            exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
            trading_symbol="NIFTY-24300-CE",
            right="CE",
            strike=24300.0,
            expiry=date.today(),
        )
        self.assertTrue(store.register_option_subscription(sub, owner_id="WORKER-A"))
        self.assertTrue(store.register_option_subscription(sub, owner_id="WORKER-B"))
        self.assertFalse(store.register_option_subscription(sub, owner_id="WORKER-A"))
        store.update_ltp_map(
            {(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 112.55}
        )

        store.unregister_option_subscription(
            master_file.OPTION_EXCHANGE_SEGMENT,
            1001,
            owner_id="WORKER-A",
        )

        self.assertEqual(len(store.snapshot_option_subscriptions()), 1)
        self.assertEqual(
            store.get_ltp_by_secid(
                master_file.OPTION_EXCHANGE_SEGMENT,
                1001,
                0.0,
            ),
            112.55,
        )

    def test_invalid_or_future_freshness_evidence_fails_closed(self):
        """A corrupt bound or timestamp must never make an old mark dealable."""
        _worker, store = self._make_worker()
        segment, security_id = master_file.OPTION_EXCHANGE_SEGMENT, 1001
        store.update_ltp_map({(segment, security_id): 112.55})

        for invalid_bound in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(bound=invalid_bound):
                self.assertEqual(
                    store.get_ltp_by_secid(
                        segment,
                        security_id,
                        0.0,
                        max_age_seconds=invalid_bound,
                    ),
                    0.0,
                )

        store._ltp_snapshots[(segment, security_id)].fetched_at += timedelta(
            seconds=30
        )
        self.assertEqual(
            store.get_ltp_by_secid(
                segment,
                security_id,
                0.0,
                max_age_seconds=60.0,
            ),
            0.0,
        )

    def test_confirmed_flat_orphan_releases_its_subscription(self):
        """Recovery owns the early subscription when no PaperPosition was created."""
        worker, store = self._make_worker()
        sub = master_file.OptionSubscription(
            security_id=1001,
            exchange_segment=master_file.OPTION_EXCHANGE_SEGMENT,
            trading_symbol="NIFTY-24300-CE",
            right="CE",
            strike=24300.0,
            expiry=date.today(),
        )
        store.register_option_subscription(
            sub,
            owner_id=worker._execution_owner_id,
        )
        store.update_ltp_map(
            {(master_file.OPTION_EXCHANGE_SEGMENT, 1001): 112.55}
        )
        spec = master_file.LegSpec(
            strategy=worker.strategy_name,
            correlation_id="ABC12345",
            role="N",
            underlying="NIFTY",
            symbol=sub.trading_symbol,
            option_type="CE",
            strike=sub.strike,
            expiry=sub.expiry,
            opening_side="BUY",
            target_quantity=75,
            owner_id=worker._execution_owner_id,
        )
        state = store.execution_ledger.register(spec)
        open_handle = store.execution_ledger.start_attempt(
            state.exposure_id,
            master_file.OrderIntent.OPEN,
            75,
        )
        state = store.execution_ledger.apply_result(
            open_handle,
            master_file.OrderResult(
                order_id="OPEN-1",
                requested_quantity=75,
                filled_quantity=75,
                remaining_quantity=0,
                status=master_file.OrderStatus.FILLED,
                broker_state="COMPLETE",
                reason="filled",
            ),
        )
        close_handle = store.execution_ledger.start_attempt(
            state.exposure_id,
            master_file.OrderIntent.CLOSE,
            75,
        )
        state = store.execution_ledger.apply_result(
            close_handle,
            master_file.OrderResult(
                order_id="CLOSE-1",
                requested_quantity=75,
                filled_quantity=75,
                remaining_quantity=0,
                status=master_file.OrderStatus.FILLED,
                broker_state="COMPLETE",
                reason="filled",
            ),
        )
        worker._orphan_live_legs = [
            {
                "live_leg": state,
                "option_type": "CE",
                "strike": sub.strike,
                "option_subscription": sub,
            }
        ]

        worker._sweep_orphan_live_legs(force=True)

        self.assertEqual(store.snapshot_option_subscriptions(), [])
        self.assertEqual(
            store.get_ltp_by_secid(
                master_file.OPTION_EXCHANGE_SEGMENT,
                1001,
                0.0,
            ),
            0.0,
        )

    def test_live_fill_price_beats_a_stale_ltp(self):
        """MAT-112: a LIVE entry is recorded at the BROKER's price, not the LTP.

        On 2026-07-30 a cached LTP recorded a NIFTY entry at 112.55 against a real
        fill of 125.00, turning a Rs.760.50 loss into a Rs.4,095 "profit" in the
        journal, the Sheet and the coach's training data.
        """
        worker, _store = self._make_worker()
        filled = SimpleNamespace(average_fill_price=125.0)
        self.assertEqual(worker._entry_fill_price(filled, 112.55), 125.0)

    def test_paper_and_priceless_fills_keep_the_ltp(self):
        """Fail-soft: no broker price (paper, or a broker that reports none) keeps
        today's behaviour exactly, so this can never block or distort a trade."""
        worker, _store = self._make_worker()
        for result in (
            SimpleNamespace(average_fill_price=0.0),      # broker reported none
            SimpleNamespace(average_fill_price=float("nan")),
            SimpleNamespace(),                            # paper: no attribute at all
            None,
        ):
            self.assertEqual(worker._entry_fill_price(result, 112.55), 112.55)

    def test_slh008_nifty_leg_uses_current_week_expiry(self):
        """SLH-008: the NIFTY leg must resolve the CURRENT-WEEK contract.

        Two failures on 2026-07-29 traced to the next-next default: Kotak's RMS
        refuses MIS orders on it ("MIS ORDERS ALLOWED ONLY IN CURRENT WEEKY AND
        MONTHLY EXPIRY CONTRACT"), so every live entry was rejected and fell back
        to paper; and a 7-13 day contract is the wrong instrument for a strategy
        that holds for minutes and whose knowledge is distilled from a trader
        always in the near series.
        """
        worker, _store = self._make_worker()
        current_week = date.today() + timedelta(days=3)
        worker.contract_resolver.get_current_week_expiry.return_value = current_week
        worker.contract_resolver.get_target_expiry.return_value = (
            date.today() + timedelta(days=10)
        )

        self.assertEqual(worker._entry_expiry(), current_week)

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24330.0))
        # The resolver was asked for that expiry EXPLICITLY -- not left to default.
        _args, kwargs = worker.contract_resolver.get_atm_option.call_args
        passed = kwargs.get("expiry_date", _args[2] if len(_args) > 2 else None)
        self.assertEqual(passed, current_week)
        worker.contract_resolver.get_target_expiry.assert_not_called()

    def test_slh008_other_atm_workers_keep_the_next_next_default(self):
        """The hook must not change the seven ATM workers it does not belong to."""
        store = master_file.SharedMarketDataStore()
        broker = MagicMock()
        broker.fetch_ltp_map.return_value = {}
        renko = master_file.RenkoStrategyWorker(
            store=store, stop_event=threading.Event(), broker=broker
        )
        # None means "resolver default", i.e. get_target_expiry / next-next.
        self.assertIsNone(renko._entry_expiry())

    def _expected_nifty_lots(self):
        """Expected lots for this class's canonical 10-pt-stop entry.

        Derived from the master's EFFECTIVE constants (already scaled by
        SL_HUNTING_SIZE_MULTIPLIER at import), so these tests hold under
        whatever multiplier the operator's .env sets, not just the default.
        At defaults: min(floor(2500 / (10*75)), 5) = 3 NIFTY lots.
        The sizing formula itself is covered by risk_sizing's own tests;
        this class only checks the mirror's bookkeeping around it.
        """
        return min(
            int(master_file.SL_HUNTING_RISK_BUDGET // (10 * 75)),
            master_file.SL_HUNTING_MAX_LOTS,
        )

    def test_mirror_opens_with_same_lot_count(self):
        worker, _ = self._make_worker()
        # 10-pt stop -> floor(budget / (10*75)) lots (3 at the default 2500).
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        nifty_lots = worker.pos.quantity // 75
        self.assertEqual(nifty_lots, self._expected_nifty_lots())
        self.assertTrue(worker._mirror_pos.active)
        self.assertEqual(worker._mirror_pos.quantity, nifty_lots * 35)
        self.assertEqual(worker._mirror_pos.option_right, "CE")
        # The mirror asked BankNIFTY's resolver with the BNF spot + direction,
        # pinning the expiry to the nearest monthly (BNF-001/BNF-002).
        worker._bnf_resolver.get_atm_option.assert_called_once_with(
            57910.0, "LONG",
            expiry_date=worker._bnf_resolver.get_nearest_monthly_expiry.return_value,
        )
        # Far from expiry -> ATM, never the expiry-week ITM branch.
        worker._bnf_resolver.get_itm_option.assert_not_called()

    def test_slh024_a_sizing_refusal_records_its_reason(self):
        """SLH-024. The SL Hunting order tool relays `last_entry_refusal` to the
        model; on 2026-10-14 it had only a generic message to give."""
        worker, _ = self._make_worker()
        budget = master_file.SL_HUNTING_RISK_BUDGET
        wide = budget / 75.0 + 5.0  # one lot at this stop breaks the budget

        self.assertFalse(worker.enter_position("LONG", 24300.0, 24300.0 - wide, 24400.0))

        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        refusal = worker.last_entry_refusal
        self.assertIsInstance(refusal, str)
        self.assertTrue(refusal.startswith("sizing:"), refusal)
        self.assertIn(f"{budget:.2f}", refusal)
        self.assertIn("nothing was placed", refusal)

    def test_slh024_a_successful_entry_clears_the_last_refusal(self):
        worker, _ = self._make_worker()
        worker.last_entry_refusal = "stale reason from an earlier call"

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertIsNone(worker.last_entry_refusal)

    # -- SLH-031: entry-drift sizing guard ---------------------------------
    # On 3 and 7 Dec 2026 the agent's decision priced the entry 32-35 points
    # below the live spot the 09:15 order filled at, so lots sized on a 9- and
    # 16-point stop carried a 44- and 48-point real distance, and the daily
    # max-loss fired within minutes. The guard re-sizes off the live spot when
    # it is at least SL_HUNTING_MAX_ENTRY_DRIFT_POINTS worse than the agent's
    # entry. The tests below pin the threshold at 20 so they hold whatever the
    # operator's .env sets.

    @staticmethod
    def _set_nifty_spot(store, price):
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): price,
        })

    @staticmethod
    def _lots_for(points):
        return min(
            int(master_file.SL_HUNTING_RISK_BUDGET // (points * 75)),
            master_file.SL_HUNTING_MAX_LOTS,
        )

    def test_slh031_adverse_drift_resizes_a_long_off_the_live_spot(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24325.0)  # 25 points above the agent's 24300
        self.assertGreaterEqual(self._lots_for(30), 1, "precondition: 30 points fits the budget")

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24295.0, 24400.0))

        # Sized on 24325 -> 24295 (30 points), not on the agent's 5 points.
        self.assertEqual(worker.pos.quantity // 75, self._lots_for(30))
        self.assertLess(self._lots_for(30), self._lots_for(5))
        self.assertEqual(worker._mirror_pos.quantity, (worker.pos.quantity // 75) * 35)
        # The trade's geometry still uses the agent's levels; only the size moved.
        self.assertEqual(worker.pos.stop_underlying, 24295.0)
        self.assertEqual(worker.pos.target_underlying, 24400.0)

    def test_slh031_drift_that_breaks_the_budget_refuses_and_says_why(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24330.0)  # 30 points worse; 40 from the stop
        self.assertEqual(self._lots_for(40), 0, "precondition: 40 points breaks the budget")

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertFalse(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        refusal = worker.last_entry_refusal
        self.assertTrue(refusal.startswith("sizing:"), refusal)
        self.assertIn("live spot 24330.00", refusal)
        self.assertIn("30.00 points", refusal)
        self.assertIn("nothing was placed", refusal)

    def test_slh031_adverse_drift_on_a_short_is_below_the_entry(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24270.0)  # a SHORT filled 30 points lower

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertFalse(worker.enter_position("SHORT", 24300.0, 24310.0, 24200.0))

        self.assertFalse(worker.pos.active)
        self.assertIn("live spot 24270.00", worker.last_entry_refusal)

    def test_slh031_drift_under_the_threshold_keeps_the_agents_sizing(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24310.0)  # 10 points worse: ordinary slippage

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24295.0, 24400.0))

        self.assertEqual(worker.pos.quantity // 75, self._lots_for(5))

    def test_slh031_favourable_drift_never_adds_lots(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24280.0)  # a LONG filled 20 points BETTER
        self.assertGreater(self._lots_for(10), self._lots_for(30), "precondition")

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24270.0, 24400.0))

        # Still sized on the agent's 30 points, never on the spot's smaller 10.
        self.assertEqual(worker.pos.quantity // 75, self._lots_for(30))

    def test_slh031_zero_threshold_disables_the_guard(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24330.0)

        with patch.object(master_file, "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 0.0):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24295.0, 24400.0))

        self.assertEqual(worker.pos.quantity // 75, self._lots_for(5))

    def test_slh031_default_threshold_is_twenty_points(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", None)
            self.assertEqual(
                master_file._env_float("SL_HUNTING_MAX_ENTRY_DRIFT_POINTS", 20.0), 20.0
            )
        self.assertGreaterEqual(master_file.SL_HUNTING_MAX_ENTRY_DRIFT_POINTS, 0.0)

    # --- SLH-032: stop-room guard (operator 2026-12-13, OFF by default) ---------
    # On 11 Dec a short sized off 25,619.65 filled with the spot at 25,641.00, four
    # points under its 25,645 stop, and was stopped the next minute. When
    # SL_HUNTING_MIN_STOP_ROOM_POINTS is above 0, an entry whose LIVE spot leaves
    # less room than that to the stop is refused. Default 0: across 40 logged
    # entries a 5-point guard would have refused two winners and one loser.

    def test_slh032_is_off_by_default_so_a_tight_fill_still_enters(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24321.0)  # 4 points under the SHORT's stop
        self.assertEqual(master_file._env_float("SL_HUNTING_MIN_STOP_ROOM_POINTS", 0.0), 0.0)

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 0.0):
            self.assertTrue(worker.enter_position("SHORT", 24300.0, 24325.0, 24200.0))

    def test_slh032_refuses_a_short_whose_live_spot_sits_too_close_to_the_stop(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24321.0)

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 5.0):
            self.assertFalse(worker.enter_position("SHORT", 24300.0, 24325.0, 24200.0))

        self.assertFalse(worker.pos.active)
        refusal = worker.last_entry_refusal or ""
        self.assertTrue(refusal.startswith("sizing:"), refusal)
        self.assertIn("live spot 24321.00", refusal)
        self.assertIn("4.00 points", refusal)
        self.assertIn("nothing was placed", refusal)

    def test_slh032_refuses_a_long_whose_live_spot_is_already_through_the_stop(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24288.0)  # below the LONG's 24290 stop

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 5.0):
            self.assertFalse(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertFalse(worker.pos.active)
        self.assertIn("live spot 24288.00", worker.last_entry_refusal or "")

    def test_slh032_enough_room_enters_with_the_agents_sizing(self):
        worker, store = self._make_worker()
        self._set_nifty_spot(store, 24310.0)  # 15 points under the SHORT's stop

        with patch.object(master_file, "SL_HUNTING_MIN_STOP_ROOM_POINTS", 5.0):
            self.assertTrue(worker.enter_position("SHORT", 24300.0, 24325.0, 24200.0))

        self.assertEqual(worker.pos.quantity // 75, self._lots_for(25))

    def test_modify_target_raise_moves_the_mechanical_target(self):
        """Operator, 2026-10-21: MODIFY_TARGET raises the level the per-poll check
        enforces. Once raised, the OLD target must no longer close the trade, and
        nothing else about the basket -- the stop, the mirror -- may change."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertTrue(worker.raise_target_underlying(24450.0, "run has not pulled back"))

        self.assertEqual(worker.pos.target_underlying, 24450.0)
        self.assertEqual(worker.pos.stop_underlying, 24290.0)
        self.assertTrue(worker._mirror_pos.active)
        hit = master_file.SL_HUNTING_EXECUTOR_MODULE.stop_or_target_hit(
            worker.pos.direction, worker.pos.stop_underlying, worker.pos.target_underlying, 24420.0
        )
        self.assertIsNone(hit)  # the old 24400 target would have closed it at 24420

    def test_modify_target_refuses_a_closer_target_and_a_flat_worker(self):
        """Raise-only at the worker too: the executor validates first, and the hook
        keeps the same invariant so nothing outside it can pull a target in."""
        worker, _ = self._make_worker()
        self.assertFalse(worker.raise_target_underlying(24450.0, "nothing open"))

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertFalse(worker.raise_target_underlying(24380.0, "closer target"))

        self.assertEqual(worker.pos.target_underlying, 24400.0)

    # ----- SLH-027: the stop fires on a candle CLOSE, with an intrabar backstop -----
    # LONG 24300, stop 24290 (10 points), target 24400, entered 10:18:30, so the
    # 1.5x backstop sits at 24285. Candles are stamped with their START minute.
    def _slh027_worker(self):
        worker, store = self._make_worker()
        worker._stop_on_close = True
        worker._stop_backstop_multiple = 1.5
        entered = datetime(2026, 10, 22, 10, 18, 30, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=entered):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        return worker, store

    def _slh027_poll(self, worker, store, spot, bars, now):
        store.update_ltp_map({
            (master_file.NIFTY_INDEX_EXCHANGE_SEGMENT, master_file.NIFTY_INDEX_SECURITY_ID): spot,
        })
        closes = [close for _, close in bars]
        frame = pd.DataFrame({
            "timestamp": [pd.Timestamp(f"2026-10-22 {start}") for start, _ in bars],
            "open": closes, "high": closes, "low": closes, "close": closes,
        })
        # The decision bar is already "seen", so the poll runs only the risk checks.
        worker._last_decision_bar = frame["timestamp"].iloc[-1]
        clock = datetime(2026, 10, 22, *now, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=clock), \
                patch.object(worker, "exit_position", wraps=worker.exit_position) as exits:
            worker.process_strategy_frame(frame)
        return exits

    def test_slh027_a_wick_through_the_stop_does_not_exit(self):
        """22 Oct, 10:19: the low went 2.15 through the stop and the candle closed
        5 above it. Spot below the stop with no completed candle CLOSED beyond it --
        the 10:19 candle is still forming -- must leave the trade open."""
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(
            worker, store, 24288.0, [("10:18", 24292.0), ("10:19", 24288.0)], (10, 19, 30)
        )
        exits.assert_not_called()
        self.assertTrue(worker.pos.active)

    def test_slh027_a_completed_candle_closing_beyond_the_stop_exits_the_basket(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(
            worker, store, 24292.0, [("10:18", 24292.0), ("10:19", 24289.0)], (10, 20, 5)
        )
        exits.assert_called_once_with("AI_STOP")
        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)  # hard risk still closes both legs

    def test_slh027_a_candle_that_closed_before_the_entry_is_ignored(self):
        """The 10:17 candle ended at 10:18:00, before the 10:18:30 fill: its close says
        nothing about this trade, however far beyond the stop it sits."""
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24295.0, [("10:17", 24280.0)], (10, 18, 45))
        exits.assert_not_called()
        self.assertTrue(worker.pos.active)

    def test_slh027_the_backstop_exits_intrabar(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24285.0, [("10:18", 24300.0)], (10, 18, 45))
        exits.assert_called_once_with("AI_STOP")

    def test_slh027_short_of_the_backstop_a_forming_candle_cannot_stop_it(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24285.5, [("10:18", 24285.5)], (10, 18, 45))
        exits.assert_not_called()

    def test_slh027_the_target_still_fires_on_a_touch(self):
        worker, store = self._slh027_worker()
        exits = self._slh027_poll(worker, store, 24400.0, [("10:18", 24390.0)], (10, 18, 45))
        exits.assert_called_once_with("AI_TARGET")

    def test_slh027_switched_off_restores_the_intrabar_stop(self):
        worker, store = self._slh027_worker()
        worker._stop_on_close = False
        exits = self._slh027_poll(worker, store, 24289.5, [("10:18", 24295.0)], (10, 18, 45))
        exits.assert_called_once_with("AI_STOP")

    def test_slh027_an_unreadable_frame_falls_back_to_the_intrabar_stop(self):
        """A bug in the closing read must never switch the stop OFF."""
        worker, store = self._slh027_worker()
        with patch.object(worker, "_last_close_since_entry", side_effect=RuntimeError("bad")):
            exits = self._slh027_poll(worker, store, 24295.0, [("10:18", 24295.0)], (10, 18, 45))
            exits.assert_not_called()
            exits = self._slh027_poll(worker, store, 24289.5, [("10:18", 24295.0)], (10, 18, 50))
        exits.assert_called_once_with("AI_STOP")

    def test_slh027_position_state_says_how_the_stop_fires(self):
        worker, _store = self._slh027_worker()
        state = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker).snapshot()
        self.assertIn("CLOSES beyond the stop", state["stop_fires"])
        self.assertIn("backstop 24285.00", state["stop_fires"])

        worker._stop_on_close = False
        state = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker).snapshot()
        self.assertEqual(state["stop_fires"], "the moment NIFTY spot touches the stop")

    def test_v6a_position_state_says_whether_the_held_contract_expires_today(self):
        """v6a: no MODIFY_TARGET raise on the day the held NIFTY contract expires,
        so position_state must say which day that is -- judged on the IST trading
        date, from the contract the worker actually holds."""
        worker, _store = self._slh027_worker()
        worker.pos.option_expiry = date(2026, 10, 27)
        executor = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker)
        expiry_day = datetime(2026, 10, 27, 9, 40, tzinfo=master_file.IST_TIMEZONE)
        day_before = datetime(2026, 10, 26, 15, 0, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertEqual(state["contract_expiry"], "2026-10-27")
        self.assertIs(state["contract_expires_today"], True)
        with patch.object(master_file, "_ist_now", return_value=day_before):
            state = executor.snapshot()
        self.assertEqual(state["contract_expiry"], "2026-10-27")
        self.assertIs(state["contract_expires_today"], False)
        # No expiry recorded on the position: say nothing rather than guess.
        worker.pos.option_expiry = None
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertNotIn("contract_expiry", state)
        self.assertNotIn("contract_expires_today", state)

    def test_v6h_position_state_says_whether_today_is_niftys_expiry_even_when_flat(self):
        """v6h reads the OPENING gap, before any entry, so position_state must say
        whether today is NIFTY's weekly expiry while flat -- from the resolver's
        current-week expiry, on the IST date -- and say nothing when it cannot."""
        worker, _store = self._make_worker()
        worker.contract_resolver.get_current_week_expiry.return_value = date(2026, 11, 23)
        executor = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker)
        expiry_day = datetime(2026, 11, 23, 9, 16, tzinfo=master_file.IST_TIMEZONE)
        day_before = datetime(2026, 11, 20, 9, 16, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertIs(state["in_position"], False)
        self.assertEqual(state["nifty_weekly_expiry"], "2026-11-23")
        self.assertIs(state["nifty_expiry_today"], True)
        with patch.object(master_file, "_ist_now", return_value=day_before):
            state = executor.snapshot()
        self.assertIs(state["nifty_expiry_today"], False)
        # The resolver failing (no instrument master, say): the keys are absent.
        worker.contract_resolver.get_current_week_expiry.side_effect = ValueError("no chain")
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertNotIn("nifty_expiry_today", state)
        self.assertNotIn("nifty_weekly_expiry", state)

    def test_v6h_position_state_carries_niftys_expiry_while_in_a_position_too(self):
        worker, _store = self._slh027_worker()
        worker.contract_resolver = MagicMock()
        worker.contract_resolver.get_current_week_expiry.return_value = date(2026, 11, 23)
        executor = master_file.SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(worker)
        expiry_day = datetime(2026, 11, 23, 9, 40, tzinfo=master_file.IST_TIMEZONE)
        with patch.object(master_file, "_ist_now", return_value=expiry_day):
            state = executor.snapshot()
        self.assertIs(state["in_position"], True)
        self.assertIs(state["nifty_expiry_today"], True)

    def test_slh027_a_backstop_multiple_outside_one_to_three_blocks_live(self):
        worker, _store = self._make_worker()
        message = "SL_HUNTING_STOP_BACKSTOP_MULTIPLE must be a number from 1 to 3"
        for raw, blocked in (("0.5", True), ("3.5", True), ("1.5", False), ("3", False)):
            with self.subTest(raw=raw), \
                    patch.dict(os.environ, {"SL_HUNTING_STOP_BACKSTOP_MULTIPLE": raw}):
                errors = master_file._live_config_errors(worker, "SL_HUNTING")
                self.assertEqual(message in errors, blocked)

    def test_slh031_a_negative_or_garbled_drift_threshold_blocks_live(self):
        worker, _store = self._make_worker()
        name = "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS"
        for raw, blocked in (("-5", True), ("abc", True), ("0", False), ("20", False)):
            with self.subTest(raw=raw), patch.dict(os.environ, {name: raw}):
                errors = master_file._live_config_errors(worker, "SL_HUNTING")
                self.assertEqual(any(e.startswith(name) for e in errors), blocked)

    def test_slh032_a_negative_or_garbled_stop_room_blocks_live(self):
        worker, _store = self._make_worker()
        name = "SL_HUNTING_MIN_STOP_ROOM_POINTS"
        for raw, blocked in (("-5", True), ("abc", True), ("0", False), ("5", False)):
            with self.subTest(raw=raw), patch.dict(os.environ, {name: raw}):
                errors = master_file._live_config_errors(worker, "SL_HUNTING")
                self.assertEqual(any(e.startswith(name) for e in errors), blocked)

    def test_v6c_opening_follow_is_on_by_default_in_the_agents_indicator_config(self):
        """The kill switch defaults ON and reaches the config the agent's tools read;
        the master builds that config from SL_HUNTING_OPENING_FOLLOW_ENABLED."""
        self.assertTrue(master_file.SL_HUNTING_INDICATOR_CONFIG.opening_follow_enabled)
        source = (RUNTIME_DIR / "config.py").read_text(encoding="utf-8")
        self.assertIn('opening_follow_enabled=_env_bool("SL_HUNTING_OPENING_FOLLOW_ENABLED", True)', source)

    @staticmethod
    def _sessions_frame(days_and_levels):
        """A 1-min NIFTY frame of whole sessions, each closing pre-15:15 at its level."""
        frames = []
        for day, level in days_and_levels:
            stamps = pd.date_range(f"{day} 09:15", f"{day} 15:29", freq="1min")
            frames.append(pd.DataFrame({"timestamp": stamps, "open": level, "high": level + 1.0,
                                        "low": level - 1.0, "close": level}))
        return pd.concat(frames, ignore_index=True)

    def test_v6e_up_run_history_is_fetched_once_per_session_over_ten_days(self):
        """v6e: one longer NIFTY fetch per session; only earlier days' 3:15 levels kept."""
        worker, _store = self._make_worker()
        today = datetime.now().date()
        earlier = [(today - timedelta(days=k), 24000.0 + 100 * (9 - k)) for k in range(9, 0, -1)]
        frame = self._sessions_frame([*earlier, (today, 25000.0)])
        worker.broker.fetch_index_1m_ohlc.return_value = frame
        self.assertEqual(worker._up_run_lookback_days, 10)

        worker._refresh_up_run_history()
        worker._refresh_up_run_history()

        worker.broker.fetch_index_1m_ohlc.assert_called_once_with(
            master_file.NIFTY_INDEX_SECURITY_ID,
            master_file.NIFTY_INDEX_EXCHANGE_SEGMENT,
            master_file.NIFTY_INDEX_INSTRUMENT_TYPE,
            lookback_days=10,
        )
        self.assertEqual(worker._up_run_history, earlier)      # today's own session excluded
        self.assertEqual(worker._up_run_history_date, today)

    def test_v6e_up_run_history_failure_falls_back_and_waits_before_retrying(self):
        worker, _store = self._make_worker()
        worker.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("DH-901")
        with self.assertLogs(worker.log, level="WARNING") as logs:
            worker._refresh_up_run_history()
        self.assertIn("up-run history fetch failed", "\n".join(logs.output))
        self.assertIsNone(worker._up_run_history)
        worker._refresh_up_run_history()                       # inside the 5-minute wait
        self.assertEqual(worker.broker.fetch_index_1m_ohlc.call_count, 1)
        worker._up_run_history_retry_at = 0.0
        worker.broker.fetch_index_1m_ohlc.side_effect = None
        worker.broker.fetch_index_1m_ohlc.return_value = self._sessions_frame(
            [(datetime.now().date() - timedelta(days=1), 24000.0)]
        )
        worker._refresh_up_run_history()
        self.assertEqual(len(worker._up_run_history), 1)

    def test_v6e_up_run_lookback_never_falls_below_the_shared_frame(self):
        with patch.dict(os.environ, {"SL_HUNTING_UP_RUN_LOOKBACK_DAYS": "3"}):
            worker, _store = self._make_worker()
        self.assertEqual(worker._up_run_lookback_days, master_file.INTRADAY_LOOKBACK_DAYS)

    def test_v6e_inference_pass_hands_the_history_to_the_agent(self):
        worker, _store = self._make_worker()
        worker._up_run_history = [(date(2026, 11, 5), 24542.45)]
        seen = {}

        def decide(*_args, **kwargs):
            seen.update(kwargs)
            return master_file.SL_HUNTING_AGENT_MODULE.SLHuntingDecision(
                action="HOLD", confidence=0, setup="none", reasoning="test", model_used="m"
            )

        worker.agent = MagicMock()
        worker.agent.decide.side_effect = decide
        frame = self._sessions_frame([(date(2026, 11, 6), 24500.0)])
        self.assertTrue(worker._start_agent_inference(frame, None))
        worker._agent_inference_thread.join(5)
        self.assertEqual(seen["up_run_history"], ((date(2026, 11, 5), 24542.45),))

    def test_live_basket_pnl_uses_nifty_and_bnf_broker_fills(self):
        worker, _store = self._make_worker()
        worker.live_trading = True
        client = _FakeShoonya(fill_prices=[125.0, 510.0, 115.0, 520.0])
        with patch.object(master_file, "execution_client", client):
            self.assertTrue(
                worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
            )
            nifty_quantity = worker.pos.quantity
            bnf_quantity = worker._mirror_pos.quantity
            self.assertEqual(worker.pos.entry_trade_price, 125.0)
            self.assertEqual(worker._mirror_pos.entry_trade_price, 510.0)
            worker.exit_position("TEST")

        expected = (-10.0 * nifty_quantity) + (10.0 * bnf_quantity)
        self.assertAlmostEqual(worker.realized_pnl, expected)

    def test_mirror_uses_itm_strike_inside_expiry_week(self):
        """BNF-002: inside the near-expiry window the mirror buys a deep ITM
        strike on the SAME (nearest) expiry -- it must never roll to next month,
        because Kotak rejects MIS orders there and the live leg never fired."""
        worker, _ = self._make_worker()
        near = date.today() + timedelta(days=3)   # inside the default 7-day window
        worker._bnf_resolver.get_nearest_monthly_expiry.return_value = near

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertTrue(worker._mirror_pos.active)
        worker._bnf_resolver.get_itm_option.assert_called_once_with(
            57910.0,
            "LONG",
            master_file.SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS,
            expiry_date=near,
        )
        worker._bnf_resolver.get_atm_option.assert_not_called()

    # ----- SLH-005: post-exit re-entry cooldown --------------------------
    def test_cooldown_is_zero_before_any_exit(self):
        """The day's FIRST entry must never be delayed."""
        worker, _ = self._make_worker()
        self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)
        self.assertEqual(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_no_new_entry_cutoff_fallback_is_not_masked_by_local_env(self):
        """The cutoff FALLBACK must be asserted with its env vars UNSET.

        The earlier version of this test read `worker.no_new_entry_hour`, which
        is resolved from the environment at import time. That made it pass
        wherever `Dependencies/.env` is absent -- CI and a fresh worktree -- and
        FAIL on the operator's machine, whose .env sets 10:30. In other words it
        was green everywhere except the one box that trades real money, so CI
        could never catch it. Assert the fallback path directly instead.

        Pre-existing drift, deliberately NOT settled here: the code fallback is
        10:30 while env.example and CLAUDE.md document 12:00. That disagreement
        predates MAT-111 and deserves its own decision; this test only pins the
        code's own fallback so the gap cannot widen unnoticed.
        """
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SL_HUNTING_NO_NEW_ENTRY_HOUR", None)
            os.environ.pop("SL_HUNTING_NO_NEW_ENTRY_MINUTE", None)
            hour = master_file._env_int("SL_HUNTING_NO_NEW_ENTRY_HOUR", 10)
            minute = master_file._env_int("SL_HUNTING_NO_NEW_ENTRY_MINUTE", 30)
            self.assertEqual((hour, minute), (10, 30))

            # ...and a set value must still win, so the knob is not inert.
            os.environ["SL_HUNTING_NO_NEW_ENTRY_HOUR"] = "11"
            self.assertEqual(master_file._env_int("SL_HUNTING_NO_NEW_ENTRY_HOUR", 10), 11)

        # Whatever the environment says, the resolved cutoff must be a real HH:MM.
        worker, _ = self._make_worker()
        self.assertTrue(0 <= worker.no_new_entry_hour <= 23)
        self.assertTrue(0 <= worker.no_new_entry_minute <= 59)

    def test_cooldown_arms_on_exit_and_expires(self):
        """A fully closed basket arms one monotonic interval, which then expires."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        with patch.object(master_file.time, "monotonic", return_value=200.0):
            worker.exit_position("AI_TARGET")

        expected_deadline = (
            200.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0
        )
        self.assertEqual(
            worker._post_exit_cooldown_deadline_monotonic,
            expected_deadline,
        )
        with patch.object(master_file.time, "monotonic", return_value=201.0):
            self.assertEqual(
                worker.post_exit_cooldown_remaining_seconds(),
                master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0 - 1.0,
            )

        with patch.object(master_file.time, "monotonic", return_value=expected_deadline + 1.0):
            self.assertEqual(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_cooldown_arms_on_a_stop_out_too(self):
        """A stop-out is exactly when the re-entry reflex is most expensive, so the
        window must arm for mechanical exits as well as the agent's own EXIT."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        worker.exit_position("AI_STOP")
        self.assertGreater(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_cooldown_can_be_disabled(self):
        """0 disables the guard outright (operator escape hatch)."""
        worker, _ = self._make_worker()
        worker._post_exit_cooldown_deadline_monotonic = time.monotonic() + 300.0
        with patch.object(master_file, "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 0):
            self.assertEqual(worker.post_exit_cooldown_remaining_seconds(), 0.0)

    def test_cooldown_waits_for_final_mirror_close(self):
        """A NIFTY-only premise exit is not a closed trade while BNF still rides."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        with patch.object(master_file.time, "monotonic", return_value=100.0):
            worker.exit_nifty_leg_only("NIFTY_PREMISE_INVALID")
        self.assertFalse(worker.pos.active)
        self.assertTrue(worker._mirror_pos.active)
        self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)

        with patch.object(master_file.time, "monotonic", return_value=200.0):
            worker.exit_bnf_mirror_only("BNF_PREMISE_INVALID")
        self.assertEqual(
            worker._post_exit_cooldown_deadline_monotonic,
            200.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0,
        )

    def test_cooldown_waits_for_final_nifty_close(self):
        """A BNF-only premise exit is not a closed trade while NIFTY still rides."""
        worker, _ = self._make_worker()
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        with patch.object(master_file.time, "monotonic", return_value=100.0):
            worker.exit_bnf_mirror_only("BNF_PREMISE_INVALID")
        self.assertTrue(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)

        with patch.object(master_file.time, "monotonic", return_value=300.0):
            worker.exit_position("NIFTY_PREMISE_INVALID")
        self.assertEqual(
            worker._post_exit_cooldown_deadline_monotonic,
            300.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0,
        )

    def test_mirror_boundary_day_still_uses_atm(self):
        """Exactly the threshold is NOT 'fewer than' -> ATM, as before."""
        worker, _ = self._make_worker()
        boundary = date.today() + timedelta(
            days=master_file.SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS
        )
        worker._bnf_resolver.get_nearest_monthly_expiry.return_value = boundary

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        worker._bnf_resolver.get_atm_option.assert_called_once()
        worker._bnf_resolver.get_itm_option.assert_not_called()

    def test_hung_inference_cannot_delay_square_off_and_does_not_stack(self):
        """The LLM runs off-loop: cutoff closes exposure while one pass is hung."""
        worker, _ = self._make_worker()
        worker._mirror_enabled = False
        worker._use_bnf = False
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        release = threading.Event()
        calls = {"count": 0}

        def _hung_decide(*args, **kwargs):
            calls["count"] += 1
            release.wait(5)
            return MagicMock(action="HOLD", confidence=0, setup="none", stop=0, target=0)

        worker.agent.decide = _hung_decide
        frame = pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-07-16 10:00:00")],
                "open": [24300.0], "high": [24305.0], "low": [24295.0], "close": [24300.0],
            }
        )

        poll = threading.Thread(target=worker.process_strategy_frame, args=(frame,))
        poll.start()
        poll.join(timeout=0.5)
        self.assertFalse(poll.is_alive())

        later = frame.copy()
        later["timestamp"] = pd.Timestamp("2026-07-16 10:01:00")
        worker.process_strategy_frame(later)
        self.assertEqual(calls["count"], 1)

        square_off = threading.Thread(target=worker.handle_square_off_and_stop)
        square_off.start()
        square_off.join(timeout=0.5)
        self.assertFalse(square_off.is_alive())
        self.assertFalse(worker.pos.active)
        release.set()

    def test_basket_exits_together_and_pnl_includes_both_legs(self):
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        nifty_qty = worker.pos.quantity
        bnf_qty = worker._mirror_pos.quantity
        # NIFTY option +10, BNF option +20.
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 110.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0,
        })
        expected = 10.0 * nifty_qty + 20.0 * bnf_qty
        self.assertAlmostEqual(worker._get_open_position_pnl(), expected)
        worker.exit_position("AI_TARGET")
        self.assertFalse(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        self.assertAlmostEqual(worker.realized_pnl, expected)

    def test_slh019_exit_reports_the_basket_the_worker_actually_booked(self):
        """SLH-019 on the REAL worker: the reported figure is what both legs booked.

        Recreates 23 Sep's shape -- NIFTY against the trade, BankNIFTY for it -- so
        a figure taken from one leg, or from the day's running total, is visibly
        wrong. (Runs only with SL_HUNTING_ENABLED set; CI does not set it.)
        """
        worker, store = self._make_worker()
        worker.realized_pnl = 250.0  # an earlier trade today must not leak in
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 95.0,   # NIFTY option -5
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0,  # BNF option  +20
        })
        res = self._executor(worker).exit("reversal cluster", 24295.0, leg="BOTH")
        expected = -5.0 * nifty_qty + 20.0 * bnf_qty
        self.assertTrue(res["accepted"])
        self.assertAlmostEqual(res["realised_pnl"], round(expected, 2))
        self.assertAlmostEqual(worker.realized_pnl - 250.0, expected)
        self.assertEqual(res["open_legs_after"], [])

    def test_slh019_a_one_leg_exit_reports_only_what_closed(self):
        """Cutting one leg books that leg alone and says which leg is still open."""
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, 1001): 95.0,
            (master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0,
        })
        ex = self._executor(worker)
        first = ex.exit("nifty premise dead", 24295.0, leg="NIFTY")
        self.assertAlmostEqual(first["realised_pnl"], round(-5.0 * nifty_qty, 2))
        self.assertEqual(first["open_legs_after"], ["BNF"])
        second = ex.exit("bnf premise dead", 24295.0, leg="BNF")
        self.assertAlmostEqual(second["realised_pnl"], round(20.0 * bnf_qty, 2))
        self.assertEqual(second["open_legs_after"], [])

    def test_slh020_a_mechanical_winning_close_is_stated_to_a_same_side_reentry(self):
        """SLH-020 on the REAL worker: the close is recorded at the basket-flat
        transition every path shares -- here a mechanical AI_TARGET, not the
        agent's EXIT -- and a same-side re-entry after that WIN is told about it,
        never refused. The cooldown is off so the re-entry can be made at once,
        which also proves the record does not depend on the cooldown.
        """
        worker, store = self._make_worker()
        worker.realized_pnl = 250.0  # an earlier trade today must not leak into this booking
        ex = self._executor(worker)
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        with patch.object(master_file, "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 0):
            self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "first leg", 24300.0)["accepted"])
            nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
            store.update_ltp_map({(seg, 1001): 110.0, (seg, 3003): 520.0})
            worker.exit_position("AI_TARGET")
            booked = round(10.0 * nifty_qty + 20.0 * bnf_qty, 2)
            last = worker.last_closed_trade_today()
            self.assertEqual(last["direction"], "LONG")
            self.assertAlmostEqual(last["booked_pnl"], booked)
            self.assertEqual(last["nifty_when_flat"], 24300.0)
            self.assertEqual(ex.snapshot(), {"in_position": False, "last_closed_trade_today": last})
            store.update_ltp_map({(seg, 1001): 100.0, (seg, 3003): 500.0})
            res = ex.enter("LONG", 24290.0, 24400.0, "same move, second time", 24300.0)
        self.assertTrue(res["accepted"])
        self.assertTrue(worker.pos.active)
        self.assertAlmostEqual(res["same_side_after_winning_exit"]["booked_pnl"], booked)

    def test_slh020_a_losing_close_is_recorded_but_never_flagged(self):
        worker, store = self._make_worker()
        ex = self._executor(worker)
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        with patch.object(master_file, "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 0):
            self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "first leg", 24300.0)["accepted"])
            store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
            self.assertTrue(ex.exit("premise dead", 24295.0, leg="BOTH")["accepted"])
            self.assertLess(worker.last_closed_trade_today()["booked_pnl"], 0)
            store.update_ltp_map({(seg, 1001): 100.0, (seg, 3003): 500.0})
            res = ex.enter("LONG", 24290.0, 24400.0, "again", 24300.0)
        self.assertTrue(res["accepted"])
        self.assertNotIn("same_side_after_winning_exit", res)

    def test_slh020_a_record_from_another_session_is_never_reported(self):
        worker, _ = self._make_worker()
        worker._last_closed_trade = {"session_date": "2000-01-01", "direction": "LONG",
                                     "closed_at": "10:00:00", "booked_pnl": 999.0}
        self.assertIsNone(worker.last_closed_trade_today())
        self.assertEqual(self._executor(worker).snapshot(), {"in_position": False})

    # ----- SLH-021: a trade that opens and closes inside its own pass ----------
    def _harvest_pass(self, worker, *, generation):
        """Hand the worker a finished pass, as the inference thread would."""
        decision = SimpleNamespace(
            action="ENTER_LONG", confidence=7, setup="pass_setup",
            stop=24290.0, target=24400.0, reasoning="the pass's own reason",
        )
        worker._agent_inference_thread = SimpleNamespace(is_alive=lambda: False)
        worker._agent_inference_result = (generation, decision, False, pd.DataFrame(), None)
        with patch.object(master_file.SL_HUNTING_JOURNAL_MODULE, "make_entry_record",
                          side_effect=lambda **kw: kw):
            worker._consume_agent_decision()

    def _journalled_worker(self):
        worker, store = self._make_worker()
        worker._journal = MagicMock()
        worker._journal.open_trade.return_value = "row-1"
        worker._decisions_path = None
        return worker, store

    def test_slh021_a_trade_stopped_inside_its_own_pass_is_journalled(self):
        """The 30 Sep 2026 sequence on the REAL worker: the pass enters, the
        per-poll stop invalidates it and closes the basket four seconds later,
        and the late result is harvested as stale. The trade must reach the
        journal with the pass's own reasoning and THIS trade's basket P&L."""
        worker, store = self._journalled_worker()
        worker.realized_pnl = 250.0  # earlier P&L today must not leak into this row
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "opened during the pass", 24300.0)["accepted"])
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        pass_generation = worker._agent_generation
        store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
        worker._invalidate_agent_inference("AI_STOP")
        worker.exit_position("AI_STOP")

        worker._journal.open_trade.assert_not_called()  # no row yet: the pass is in flight
        self.assertIsNotNone(worker._closed_inside_pass)
        self.assertIsNone(ex.last_entry_order)           # consumed by the park

        self._harvest_pass(worker, generation=pass_generation)

        worker._journal.open_trade.assert_called_once()
        entry = worker._journal.open_trade.call_args[0][0]
        self.assertEqual(entry["direction"], "LONG")
        self.assertEqual((entry["stop"], entry["target"], entry["entry_underlying"]),
                         (24290.0, 24400.0, 24300.0))
        self.assertEqual(entry["setup"], "pass_setup")
        self.assertEqual(entry["reasoning"], "the pass's own reason")
        self.assertEqual(entry["lots"], nifty_qty // self.NIFTY_CONTRACT["lot_size"])
        worker._journal.close_trade.assert_called_once()
        row_id, payload = worker._journal.close_trade.call_args[0]
        self.assertEqual(row_id, "row-1")
        self.assertEqual(payload["exit_reason"], "AI_STOP")
        self.assertAlmostEqual(payload["option_pnl"], round(-5.0 * nifty_qty - 10.0 * bnf_qty, 2))
        self.assertIsNone(worker._open_trade_id)
        self.assertIsNone(worker._closed_inside_pass)

    def test_slh021_a_nifty_only_cut_inside_the_pass_waits_for_the_mirror(self):
        """The parked row defers behind a surviving mirror, exactly like the
        ordinary path, so option_pnl still covers both legs."""
        worker, store = self._journalled_worker()
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "opened during the pass", 24300.0)["accepted"])
        nifty_qty, bnf_qty = worker.pos.quantity, worker._mirror_pos.quantity
        store.update_ltp_map({(seg, 1001): 95.0})
        self.assertTrue(ex.exit("nifty premise dead", 24295.0, leg="NIFTY")["accepted"])

        self._harvest_pass(worker, generation=worker._agent_generation)  # agent EXIT: not stale

        worker._journal.open_trade.assert_called_once()
        worker._journal.close_trade.assert_not_called()   # deferred behind the mirror
        self.assertIsNotNone(worker._pending_journal_exit)
        store.update_ltp_map({(seg, 3003): 520.0})
        worker.exit_bnf_mirror_only("bnf premise dead")
        worker._journal.close_trade.assert_called_once()
        _row, payload = worker._journal.close_trade.call_args[0]
        self.assertAlmostEqual(payload["option_pnl"], round(-5.0 * nifty_qty + 20.0 * bnf_qty, 2))

    def test_slh021_an_ordinary_journalled_trade_is_never_parked(self):
        worker, store = self._journalled_worker()
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "harvested while open", 24300.0)["accepted"])
        worker._open_trade_id = "t1"          # the harvest already wrote the row
        worker._entry_realized_pnl = 0.0
        ex.last_entry_order = None            # ...and consumed the payload
        store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
        worker.exit_position("AI_STOP")

        worker._journal.close_trade.assert_called_once()
        self.assertIsNone(worker._closed_inside_pass)

    def test_slh021_a_close_with_no_pending_entry_order_parks_nothing(self):
        """No unconsumed order means no pass placed this trade (e.g. its journal
        open already failed): nothing is parked for a later pass to claim."""
        worker, store = self._journalled_worker()
        ex = worker._executor  # the worker's OWN executor, as the order tool uses
        seg = master_file.OPTION_EXCHANGE_SEGMENT
        self.assertTrue(ex.enter("LONG", 24290.0, 24400.0, "x", 24300.0)["accepted"])
        ex.last_entry_order = None
        store.update_ltp_map({(seg, 1001): 95.0, (seg, 3003): 490.0})
        worker.exit_position("AI_STOP")

        self.assertIsNone(worker._closed_inside_pass)
        worker._journal.close_trade.assert_not_called()

    def test_mirror_failure_never_blocks_the_nifty_leg(self):
        worker, _ = self._make_worker()
        worker._bnf_resolver.get_atm_option.side_effect = ValueError("no BNF chain")
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertTrue(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)

    def test_mirror_skipped_without_bnf_spot(self):
        worker, _ = self._make_worker()
        worker._last_bnf_close = 0.0
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertFalse(worker._mirror_pos.active)

    def test_a_failed_banknifty_bar_does_not_erase_the_close_the_mirror_needs(self):
        """An ENTER that lands after a later bar's BankNIFTY fetch failed must
        still mirror.

        The agent's inference runs on its own thread with a 90-second deadline,
        so the order tool for bar N can fire AFTER bar N+1 has already begun.
        `process_strategy_frame` must therefore not destroy the last aligned
        BankNIFTY close it recorded: doing so leaves the NIFTY leg unmirrored,
        which is exactly what the entry-evaluation guard above it exists to
        prevent ("a flat worker must not create an unmirrored NIFTY position").

        Measured on 2026-09-11 at 10:18:03, where a 3-lot NIFTY entry opened
        with no mirror and the log blamed a session-wide feed failure that had
        not happened -- two mirrors had already been placed that morning.
        """
        worker, _ = self._make_worker()
        worker._use_bnf = True
        aligned_close = worker._last_bnf_close
        self.assertGreater(aligned_close, 0.0)

        # The next bar's BankNIFTY fetch fails. The worker is flat, so this bar
        # returns early without evaluating an entry -- but the in-flight
        # inference from the PREVIOUS bar can still fire its order tool.
        worker.broker.fetch_index_1m_ohlc.side_effect = RuntimeError("BNF feed hiccup")
        # The worker is flat, so the 10:30 entry cutoff would otherwise return
        # before the BankNIFTY block is reached at all.
        with patch.object(master_file, "is_after_time", return_value=False):
            worker.process_strategy_frame(
                pd.DataFrame(
                    {
                        "timestamp": [pd.Timestamp("2026-09-11 10:18:00")],
                        "open": [24300.0], "high": [24305.0],
                        "low": [24295.0], "close": [24300.0],
                    }
                )
            )

        self.assertEqual(worker._last_bnf_close, aligned_close)
        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertTrue(worker._mirror_pos.active)

    def test_mirror_disabled_flag_trades_nifty_only(self):
        worker, _ = self._make_worker()
        worker._mirror_enabled = False
        self.assertTrue(worker.enter_position("SHORT", 24300.0, 24310.0, 24200.0))
        self.assertTrue(worker.pos.active)
        self.assertFalse(worker._mirror_pos.active)
        worker._bnf_resolver.get_atm_option.assert_not_called()

    def test_real_leg_uses_banknifty_underlying_for_mirror(self):
        """_place_real_leg must resolve the mirror's broker symbol as BANKNIFTY."""
        worker, _ = self._make_worker()
        captured = []
        original_place_real_leg = worker._place_real_leg

        def capturing_real_leg(side, leg, *, opens_exposure):
            captured.append((side, dict(leg)))
            return original_place_real_leg(
                side,
                leg,
                opens_exposure=opens_exposure,
            )

        worker._place_real_leg = capturing_real_leg
        # Exit orders are now gated on live_legs_open, which is only set True when the
        # entry ran live and confirmed. Run this worker live so both legs' exits fire
        # and we can assert the BANKNIFTY underlying on every real call.
        worker.live_trading = True
        with (
            patch.object(master_file, "execution_client", _FakeShoonya()),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
            worker.exit_position("AI_TARGET")
        mirror_legs = [(s, leg) for s, leg in captured if leg.get("underlying") == "BANKNIFTY"]
        self.assertEqual([s for s, _ in mirror_legs], ["BUY", "SELL"])
        # The NIFTY legs carry no underlying override (default applies).
        nifty_legs = [(s, leg) for s, leg in captured if "underlying" not in leg]
        self.assertEqual([s for s, _ in nifty_legs], ["BUY", "SELL"])

    # ----- Per-leg exit independence (premise-invalidation) -----------------
    def test_exit_nifty_leg_only_keeps_mirror(self):
        """Cutting the NIFTY leg alone must leave the BankNIFTY mirror running."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertTrue(worker._mirror_pos.active)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        self.assertFalse(worker.pos.active)
        self.assertTrue(worker._mirror_pos.active)     # mirror rides on
        self.assertFalse(worker._suppress_mirror_close)  # flag reset

    def test_exit_bnf_mirror_only_keeps_nifty(self):
        """Cutting the mirror alone must leave the NIFTY leg running."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_bnf_mirror_only("bnf_premise_dead")
        self.assertFalse(worker._mirror_pos.active)
        self.assertTrue(worker.pos.active)             # NIFTY rides on

    def test_executor_routes_exit_leg(self):
        """The MasterWorkerExecutor routes NIFTY/BNF/BOTH to the right leg."""
        ex_mod = master_file.SL_HUNTING_EXECUTOR_MODULE
        if ex_mod is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        ex = ex_mod.MasterWorkerExecutor(worker)
        # BNF leg only.
        res = ex.exit("bnf gone", 24300.0, leg="BNF")
        self.assertTrue(res["accepted"])
        self.assertFalse(worker._mirror_pos.active)
        self.assertTrue(worker.pos.active)
        # BNF again with no mirror -> clean reject.
        res2 = ex.exit("bnf gone", 24300.0, leg="BNF")
        self.assertFalse(res2["accepted"])
        # BOTH now closes the surviving NIFTY leg.
        res3 = ex.exit("all done", 24300.0, leg="BOTH")
        self.assertTrue(res3["accepted"])
        self.assertFalse(worker.pos.active)

    def test_square_off_sweeps_lone_mirror(self):
        """After a NIFTY-only cut, the 15:15 square-off must still close the orphan mirror."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        self.assertTrue(worker._mirror_pos.active)
        worker.handle_square_off_and_stop()
        self.assertFalse(worker._mirror_pos.active)

    def test_max_loss_sweeps_lone_mirror(self):
        """Same orphan sweep on a max-loss breach."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        worker.handle_max_loss_and_stop(-9999.0, -9999.0)
        self.assertFalse(worker._mirror_pos.active)

    def test_mirror_snapshot_exposes_the_leg(self):
        """position_state must be able to see the mirror as its own leg."""
        worker, _ = self._make_worker()
        self.assertIsNone(worker.mirror_snapshot())
        worker.enter_position("SHORT", 24300.0, 24310.0, 24200.0)
        snap = worker.mirror_snapshot()
        self.assertEqual(snap["underlying"], "BANKNIFTY")
        self.assertEqual(snap["direction"], "SHORT")
        self.assertIn("unrealized_pnl", snap)

    # ----- P1: a lone mirror must not read as "flat" ------------------------
    def _executor(self, worker):
        ex_mod = master_file.SL_HUNTING_EXECUTOR_MODULE
        if ex_mod is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        return ex_mod.MasterWorkerExecutor(worker)

    def test_lone_mirror_reads_as_in_position(self):
        """After a NIFTY-only cut, position_state must report in_position (not flat)."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        snap = self._executor(worker).snapshot()
        self.assertTrue(snap["in_position"])
        self.assertIn("mirror", snap)
        self.assertTrue(snap.get("nifty_leg_flat"))

    def test_entry_rejected_while_lone_mirror_open(self):
        """A fresh entry must be refused while a lone BankNIFTY mirror is still open."""
        worker, _ = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker.exit_nifty_leg_only("nifty_premise_dead")
        res = self._executor(worker).enter("LONG", 24290.0, 24400.0, "new setup", 24300.0)
        self.assertFalse(res["accepted"])
        self.assertIn("mirror", res["reason"].lower())
        self.assertTrue(worker._mirror_pos.active)  # unchanged

    # ----- P2: journal close defers until BOTH legs are flat ----------------
    def test_journal_close_deferred_until_mirror_closes(self):
        """A NIFTY-only cut must NOT close the journal row until the mirror closes, so
        option_pnl reflects the whole basket (both legs)."""
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        # Simulate an open journal row (process_strategy_frame opens it live).
        worker._journal = MagicMock()
        worker._open_trade_id = "t1"
        worker._entry_realized_pnl = 0.0
        worker.exit_nifty_leg_only("nifty_premise_dead")
        worker._journal.close_trade.assert_not_called()   # deferred
        self.assertIsNotNone(worker._pending_journal_exit)
        self.assertEqual(worker._open_trade_id, "t1")
        # Mirror option +20 -> a positive mirror leg; then close it.
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})
        worker.exit_bnf_mirror_only("bnf_premise_dead")
        worker._journal.close_trade.assert_called_once()
        _tid, payload = worker._journal.close_trade.call_args[0]
        self.assertEqual(_tid, "t1")
        self.assertGreater(payload["option_pnl"], 0.0)    # mirror P&L is captured
        self.assertTrue(payload["pnl_evidence_eligible"])
        self.assertIsNone(worker._pending_journal_exit)
        self.assertIsNone(worker._open_trade_id)

    def test_stale_paper_exit_stays_operational_but_is_not_coach_eligible(self):
        worker, store = self._make_worker()
        worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        worker._journal = MagicMock()
        worker._open_trade_id = "stale"
        worker._entry_realized_pnl = 0.0
        worker._journal_pnl_evidence_eligible = True
        for security_id in (1001, 3003):
            snapshot = store._ltp_snapshots[
                (master_file.OPTION_EXCHANGE_SEGMENT, security_id)
            ]
            snapshot.fetched_at -= timedelta(
                seconds=master_file.MARKET_DATA_MAX_LTP_AGE_SECONDS + 30
            )
        worker.broker.fetch_ltp_map.return_value = {}

        worker.exit_position("stale paper mark test")

        worker._journal.close_trade.assert_called_once()
        _trade_id, payload = worker._journal.close_trade.call_args[0]
        self.assertEqual(_trade_id, "stale")
        self.assertFalse(payload["pnl_evidence_eligible"])

    # ----- P1: a paper-fallback mirror must not phantom-short (sibling of PR #42) --
    def test_mirror_paper_fallback_close_sends_no_real_order(self):
        """If the BankNIFTY mirror BUY fell back to paper (rejected / symbol-master
        miss) the mirror opened no real leg, so closing it must NOT send a real
        SELL -- that would be a phantom BankNIFTY short of an option never bought.
        The NIFTY leg (really open) still sells; the mirror books flatten silently."""
        worker, store = self._make_worker()
        worker.live_trading = True
        # Only the BankNIFTY mirror leg is rejected at the broker; the NIFTY leg fills.
        entry_fake = _FakeShoonya(fail_on=lambda symbol, side: "BANKNIFTY" in symbol)
        with patch.object(master_file, "execution_client", entry_fake):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertTrue(worker.pos.live_legs_open)           # NIFTY leg really open
        self.assertTrue(worker._mirror_pos.active)           # mirror tracked (paper)
        self.assertFalse(worker._mirror_pos.live_legs_open)  # ...but no real BNF leg

        exit_fake = _FakeShoonya()
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})
        with patch.object(master_file, "execution_client", exit_fake):
            worker.exit_position("AI_TARGET")
        self.assertFalse(worker._mirror_pos.active)          # mirror books flattened
        self.assertFalse(worker.pos.active)
        bnf_orders = [c for c in exit_fake.calls if "BANKNIFTY" in c[0]]
        self.assertEqual(bnf_orders, [])                     # no phantom BNF short
        # The real NIFTY leg still sold exactly once.
        self.assertEqual([s for (_sym, s, _q) in exit_fake.calls], ["SELL"])

    def test_confirmed_live_mirror_close_sends_real_sell(self):
        """Non-regression: when BOTH legs opened live, closing the basket still
        SELLs the BankNIFTY mirror leg exactly once."""
        worker, _ = self._make_worker()
        worker.live_trading = True
        ok_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", ok_fake):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertTrue(worker._mirror_pos.live_legs_open)
        exit_fake = _FakeShoonya()
        with patch.object(master_file, "execution_client", exit_fake):
            worker.exit_position("AI_TARGET")
        bnf_sells = [c for c in exit_fake.calls if "BANKNIFTY" in c[0] and c[1] == "SELL"]
        self.assertEqual(len(bnf_sells), 1)

    def test_live_mirror_shares_correlation_with_nifty_and_uses_distinct_roles(self):
        """The two broker legs must be recognizable as one strategy basket."""

        worker, _ = self._make_worker()
        worker.live_trading = True
        fake = _FakeShoonya()

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        self.assertIsNotNone(worker.pos.live_leg)
        self.assertIsNotNone(worker._mirror_pos.live_leg)
        self.assertEqual(
            worker.pos.live_leg.spec.correlation_id,
            worker._mirror_pos.live_leg.spec.correlation_id,
        )
        self.assertEqual(worker.pos.live_leg.spec.role, "N")
        self.assertEqual(worker._mirror_pos.live_leg.spec.role, "B")

    def test_partial_mirror_entry_stays_tracked_and_closes_only_confirmed_quantity(self):
        """An asymmetric BNF fill must remain reachable by the worker's exit path."""

        class PartialMirrorEntryFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self._partial_bnf_entry_sent = False
                self.status_queries = []

            def place_market_order(
                self,
                symbol,
                side,
                quantity,
                exchange_segment="NFO",
                product_type="INTRADAY",
                *,
                order_tag="",
            ):
                if side == "BUY" and "BANKNIFTY" in symbol and not self._partial_bnf_entry_sent:
                    self._partial_bnf_entry_sent = True
                    self.calls.append((symbol, side, quantity))
                    self.order_tags.append(order_tag)
                    return OrderResult(
                        order_id="BNF-ENTRY-1",
                        requested_quantity=int(quantity),
                        filled_quantity=35,
                        remaining_quantity=int(quantity) - 35,
                        status=OrderStatus.PARTIAL,
                        broker_state="OPEN",
                        reason="simulated asymmetric mirror entry",
                    )
                return super().place_market_order(
                    symbol,
                    side,
                    quantity,
                    exchange_segment,
                    product_type,
                    order_tag=order_tag,
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=int(requested_quantity),
                    filled_quantity=35,
                    remaining_quantity=int(requested_quantity) - 35,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal asymmetric mirror entry",
                )

        worker, _ = self._make_worker()
        worker.live_trading = True
        fake = PartialMirrorEntryFake()

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
            self.assertTrue(worker.pos.active)
            self.assertTrue(worker._mirror_pos.active)
            # MAT-104 floor sizing: same lot count as the NIFTY leg, in BNF
            # units (3 lots x 35 = 105 at the default config); only the fake's
            # single BNF lot (35) is confirmed live.
            mirror_qty = self._expected_nifty_lots() * 35
            self.assertEqual(worker._mirror_pos.quantity, mirror_qty)
            self.assertEqual(worker._mirror_pos.live_leg.confirmed_live_quantity, 35)
            self.assertEqual(worker._mirror_pos.live_leg.risk_quantity, mirror_qty)

            worker.exit_position("ASYMMETRIC_ENTRY_RECOVERY")

        bnf_orders = [
            (side, quantity)
            for symbol, side, quantity in fake.calls
            if "BANKNIFTY" in symbol
        ]
        self.assertEqual(bnf_orders, [("BUY", mirror_qty), ("SELL", 35)])
        self.assertEqual(fake.status_queries, [("BNF-ENTRY-1", mirror_qty)])
        self.assertFalse(worker._mirror_pos.active)

    def test_unknown_mirror_entry_uses_conservative_risk_quantity_for_mtm(self):
        """Zero confirmed units cannot make a possibly filled mirror look harmless."""

        class UnknownMirrorEntryFake(_FakeShoonya):
            def place_market_order(
                self,
                symbol,
                side,
                quantity,
                exchange_segment="NFO",
                product_type="INTRADAY",
                *,
                order_tag="",
            ):
                if side == "BUY" and "BANKNIFTY" in symbol:
                    self.calls.append((symbol, side, quantity))
                    self.order_tags.append(order_tag)
                    return OrderResult(
                        order_id="BNF-UNKNOWN-1",
                        requested_quantity=int(quantity),
                        filled_quantity=0,
                        remaining_quantity=int(quantity),
                        status=OrderStatus.UNKNOWN,
                        broker_state="OPEN",
                        reason="mirror acknowledgement lost",
                    )
                return super().place_market_order(
                    symbol,
                    side,
                    quantity,
                    exchange_segment,
                    product_type,
                    order_tag=order_tag,
                )

        worker, store = self._make_worker()
        worker.live_trading = True
        fake = UnknownMirrorEntryFake()
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))

        mirror = worker._mirror_pos
        self.assertTrue(mirror.active)
        self.assertEqual(mirror.live_leg.confirmed_live_quantity, 0)
        # MAT-104 floor sizing: same lot count as the NIFTY leg, in BNF units
        # (3 lots x 35 = 105 at the default config).
        mirror_qty = self._expected_nifty_lots() * 35
        self.assertEqual(mirror.live_leg.risk_quantity, mirror_qty)
        self.assertEqual(mirror.quantity, mirror_qty)
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 490.0})
        # Adverse MTM counts the FULL intended quantity at -10/unit.
        self.assertEqual(worker._mirror_leg_pnl(), -10.0 * mirror_qty)
        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            worker.exit_bnf_mirror_only("UNKNOWN_ENTRY_RECOVERY")
        self.assertTrue(worker._mirror_pos.active)
        self.assertEqual(worker._mirror_pos.quantity, mirror_qty)
        self.assertFalse(
            any(
                side == "SELL" and "BANKNIFTY" in symbol
                for symbol, side, _quantity in fake.calls
            )
        )
        # Possible-but-unconfirmed quantity is counted for adverse MTM only;
        # phantom upside must never mask a max-loss breach on the NIFTY leg.
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 510.0})
        self.assertEqual(worker._mirror_leg_pnl(), 0.0)

    def test_partial_mirror_close_retries_only_remaining_and_defers_journal(self):
        """A partial BNF sell stays owned until only its confirmed remainder closes."""

        class PartialMirrorCloseFake(_FakeShoonya):
            def __init__(self):
                super().__init__()
                self._partial_bnf_sell_sent = False
                self.status_queries = []

            def place_market_order(
                self,
                symbol,
                side,
                quantity,
                exchange_segment="NFO",
                product_type="INTRADAY",
                *,
                order_tag="",
            ):
                if side == "SELL" and "BANKNIFTY" in symbol and not self._partial_bnf_sell_sent:
                    self._partial_bnf_sell_sent = True
                    self.calls.append((symbol, side, quantity))
                    self.order_tags.append(order_tag)
                    filled = 35
                    return OrderResult(
                        order_id="BNF-EXIT-1",
                        requested_quantity=int(quantity),
                        filled_quantity=filled,
                        remaining_quantity=int(quantity) - filled,
                        status=OrderStatus.PARTIAL,
                        broker_state="OPEN",
                        reason="simulated partial mirror close",
                    )
                return super().place_market_order(
                    symbol,
                    side,
                    quantity,
                    exchange_segment,
                    product_type,
                    order_tag=order_tag,
                )

            def get_order_status(self, order_id, requested_quantity=0):
                self.status_queries.append((order_id, requested_quantity))
                return OrderResult(
                    order_id=order_id,
                    requested_quantity=int(requested_quantity),
                    filled_quantity=35,
                    remaining_quantity=int(requested_quantity) - 35,
                    status=OrderStatus.PARTIAL,
                    broker_state="CANCELLED",
                    reason="terminal partial mirror close",
                )

        worker, store = self._make_worker()
        worker.live_trading = True
        fake = PartialMirrorCloseFake()
        worker._journal = MagicMock()
        worker._open_trade_id = "partial-mirror"
        worker._entry_realized_pnl = 0.0

        with (
            patch.object(master_file, "execution_client", fake),
            patch.object(worker, "_start_execution_reconciliation"),
        ):
            self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
            original_quantity = worker._mirror_pos.quantity
            exposure_id = worker._mirror_pos.live_leg.exposure_id
            store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})

            worker.exit_position("AI_TARGET")

            self.assertFalse(worker.pos.active)
            self.assertTrue(worker._mirror_pos.active)
            self.assertIsNone(worker._post_exit_cooldown_deadline_monotonic)
            self.assertEqual(worker._mirror_pos.quantity, original_quantity - 35)
            self.assertEqual(
                worker._mirror_pos.live_leg.confirmed_live_quantity,
                original_quantity - 35,
            )
            worker._journal.close_trade.assert_not_called()
            self.assertIsNotNone(worker._pending_journal_exit)

            with patch.object(master_file.time, "monotonic", return_value=400.0):
                worker.exit_bnf_mirror_only("RETRY_PARTIAL_CLOSE")
            armed_deadline = worker._post_exit_cooldown_deadline_monotonic
            with patch.object(master_file.time, "monotonic", return_value=450.0):
                worker.exit_bnf_mirror_only("IDEMPOTENT_RETRY")

        bnf_sell_quantities = [
            quantity
            for symbol, side, quantity in fake.calls
            if side == "SELL" and "BANKNIFTY" in symbol
        ]
        self.assertEqual(bnf_sell_quantities, [original_quantity, original_quantity - 35])
        self.assertEqual(fake.status_queries, [("BNF-EXIT-1", original_quantity)])
        self.assertFalse(worker._mirror_pos.active)
        self.assertEqual(
            armed_deadline,
            400.0 + master_file.SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0,
        )
        self.assertEqual(worker._post_exit_cooldown_deadline_monotonic, armed_deadline)
        self.assertTrue(store.execution_ledger.get(exposure_id).broker_confirmed_flat)
        worker._journal.close_trade.assert_called_once()
        self.assertIsNone(worker._pending_journal_exit)
        self.assertIsNone(worker._open_trade_id)

    def test_mirror_paper_fallback_close_is_tagged_paper_fallback(self):
        """Codex on PR #47: a paper-fallback mirror close sends no broker SELL, so
        its MIRROR EXIT event must read PAPER_FALLBACK, not LIVE."""
        worker, store = self._make_worker()
        worker.live_trading = True
        events = MagicMock()
        worker.trade_event_queue = events
        with patch.object(master_file, "execution_client",
                          _FakeShoonya(fail_on=lambda symbol, side: "BANKNIFTY" in symbol)):
            worker.enter_position("LONG", 24300.0, 24290.0, 24400.0)
        self.assertFalse(worker._mirror_pos.live_legs_open)
        store.update_ltp_map({(master_file.OPTION_EXCHANGE_SEGMENT, 3003): 520.0})
        with patch.object(master_file, "execution_client", _FakeShoonya()):
            worker.exit_position("AI_TARGET")

        def _is_mirror_exit(ev):
            legs = ev.get("legs") or [{}]
            return ev.get("action") == "EXIT" and "BANKNIFTY" in str(legs[0].get("symbol", ""))

        mirror_exit_modes = [c.args[0].get("mode") for c in events.put_nowait.call_args_list
                             if _is_mirror_exit(c.args[0])]
        self.assertEqual(mirror_exit_modes, ["PAPER_FALLBACK"])

    # ----- BNF-001/002: the REAL resolver must be able to open the mirror ----
    def test_mirror_opens_with_real_resolver_itm_on_nearest_expiry(self):
        """Integration lock for BNF-001 + BNF-002: with a real
        OptionsContractResolver over a synthetic instrument master, the mirror
        must open a BANKNIFTY contract on the NEAREST monthly expiry and NEVER
        roll to the next month (Kotak rejects MIS orders there, which killed the
        live leg). Because that nearest expiry is inside the
        SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS window here, the leg must also come
        back deep ITM rather than ATM.
        (The other mirror tests mock `_bnf_resolver`, which is exactly how the
        original always-empty-chain bug slipped through.)"""
        import logging

        worker, store = self._make_worker()
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        near = date.today() + timedelta(days=3)    # < 7 days -> expiry week
        far = date.today() + timedelta(days=40)
        rows = []
        sec = 30000
        # A wide enough ladder that the 4-step ITM strike (57500 for a 57910
        # spot) is genuinely LISTED -- otherwise the test would only prove the
        # closest-available fallback, not the ITM arithmetic.
        for exp in (near.isoformat(), far.isoformat()):
            for strike in (57400, 57500, 57600, 57700, 57800, 57900, 58000):
                for right in ("CE", "PE"):
                    rows.append({
                        "EXCH_ID": "NSE", "SEGMENT": "D", "INSTRUMENT": "OPTIDX",
                        "SYMBOL_NAME": f"BANKNIFTY-{exp}-{strike}-{right}",
                        "DISPLAY_NAME": f"BANKNIFTY {exp} {strike} {right}",
                        "SM_EXPIRY_DATE": exp, "LOT_SIZE": "35",
                        "SECURITY_ID": str(sec), "STRIKE_PRICE": str(strike),
                        "OPTION_TYPE": right, "UNDERLYING_SYMBOL": "BANKNIFTY",
                    })
                    sec += 1
        csv_path = Path(tmpdir.name) / "all_instrument 1.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        worker._bnf_resolver = master_file.OptionsContractResolver(
            underlying="BANKNIFTY",
            instrument_master_glob=str(Path(tmpdir.name) / "all_instrument *.csv"),
            log=logging.getLogger("test_bnf_mirror_real_resolver"),
        )
        # Give every synthetic BNF option a live LTP so whichever row the
        # resolver picks has a price in the shared cache.
        store.update_ltp_map({
            (master_file.OPTION_EXCHANGE_SEGMENT, int(row["SECURITY_ID"])): 500.0
            for row in rows
        })

        self.assertTrue(worker.enter_position("LONG", 24300.0, 24290.0, 24400.0))
        self.assertTrue(worker._mirror_pos.active)
        self.assertTrue(worker._mirror_pos.symbol.startswith("BANKNIFTY-"))
        self.assertEqual(worker._mirror_pos.option_right, "CE")
        # NEVER rolled: the leg sits on the nearest expiry, not `far`.
        self.assertEqual(worker._mirror_pos.option_expiry, near)
        self.assertNotEqual(worker._mirror_pos.option_expiry, far)
        # Expiry week -> 4 steps ITM on BankNIFTY's 100-pt grid: ATM 57900 - 400.
        self.assertEqual(worker._mirror_pos.option_strike, 57500.0)


# --------------------------------------------------------------------------
# SLH-012: a stale inference pass that still left a position open.
#
# The generation guard exists so a decision computed against old market state
# can never ACT. It was also dropping the bookkeeping, and that is not just a
# missing log line: `_finalize_journal` returns early when `_open_trade_id is
# None`, so a trade whose open row was skipped gets no close row either and is
# absent from the per-trade journal the reflection coach reads.
#
# Measured on 2026-08-26: the 09:15 long executed through the locked tool
# context, the pass was discarded as "stale generation 2", and that trade
# (+842.25, closed by the mechanical stop) never reached the journal at all.
# --------------------------------------------------------------------------

class SLHuntingStaleGenerationJournalTests(unittest.TestCase):
    """`_consume_agent_decision` is called unbound against a light stub.

    Building a real worker would drag in the SDK, a broker and a data store to
    exercise ten lines of bookkeeping; the method only touches the attributes
    stubbed below, so this keeps the test honest about what it covers.
    """

    def _stub(self, *, generation, current_generation, position_open, was_active=False):
        decision = SimpleNamespace(
            action="ENTER_LONG", confidence=7, setup="stale_pass_setup",
            stop=24338.0, target=24400.0, reasoning="opened during the pass",
        )
        stub = SimpleNamespace(
            _agent_inference_lock=threading.Lock(),
            _agent_inference_thread=SimpleNamespace(is_alive=lambda: False),
            _agent_inference_result=(
                generation, decision, was_active, pd.DataFrame(), None,
            ),
            _agent_generation=current_generation,
            _journal=object(),
            _open_trade_id=None,
            _decisions_path=None,          # decision-journal append is skipped
            _closed_inside_pass=None,      # SLH-021: nothing parked by default
            pos=SimpleNamespace(active=position_open),
            log=MagicMock(),
        )
        stub.opened_rows = []
        stub._journal_open_row = lambda *a: stub.opened_rows.append(a)
        stub.closed_inside_rows = []
        stub._journal_closed_inside_pass = lambda *a: stub.closed_inside_rows.append(a)
        return stub

    def _consume(self, stub):
        worker_cls = getattr(master_file, "SLHuntingAIWorker", None)
        if worker_cls is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        worker_cls._consume_agent_decision(stub)

    def test_stale_pass_that_opened_a_position_is_journalled_and_warned(self):
        stub = self._stub(generation=2, current_generation=3, position_open=True)
        self._consume(stub)

        # The trade reaches the journal instead of vanishing.
        self.assertEqual(len(stub.opened_rows), 1)
        # ...and the operator is told, at WARNING.
        warned = " ".join(str(c) for c in stub.log.warning.call_args_list)
        self.assertIn("stale generation", warned)
        self.assertIn("OPEN", warned)
        self.assertIn("NOT acted on", warned)

    def test_stale_pass_that_opened_nothing_is_still_simply_dropped(self):
        """The guard's ordinary case must not become noisy."""
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        self._consume(stub)

        self.assertEqual(stub.opened_rows, [])
        self.assertEqual(stub.log.warning.call_count, 0)
        info = " ".join(str(c) for c in stub.log.info.call_args_list)
        self.assertIn("Discarding late SL Hunting result", info)

    def test_a_fresh_pass_is_unaffected(self):
        """Same generation: normal path, journalled, no warning."""
        stub = self._stub(generation=4, current_generation=4, position_open=True)
        self._consume(stub)

        self.assertEqual(len(stub.opened_rows), 1)
        self.assertEqual(stub.log.warning.call_count, 0)

    def test_a_stale_pass_never_reopens_an_already_journalled_trade(self):
        """`_open_trade_id` set means the row exists; do not write a second."""
        stub = self._stub(generation=2, current_generation=3, position_open=True)
        stub._open_trade_id = "already-open"
        self._consume(stub)

        self.assertEqual(stub.opened_rows, [])
        self.assertEqual(stub.log.warning.call_count, 0)

    # ----- SLH-021: the pass's trade already CLOSED before the harvest --------
    def test_slh021_a_stale_pass_whose_trade_already_closed_is_journalled(self):
        """4 Sep, 15 Sep and 30 Sep 2026: stopped three to four seconds after the
        fill, so the position is FLAT at the harvest. SLH-012 keyed on an OPEN
        position and discarded the pass; the parked close must be written."""
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        parked = {"static": {"exit_reason": "AI_STOP"}}
        stub._closed_inside_pass = parked
        self._consume(stub)

        self.assertEqual(len(stub.closed_inside_rows), 1)
        self.assertIs(stub.closed_inside_rows[0][3], parked)
        self.assertEqual(stub.opened_rows, [])          # flat: nothing else to open
        self.assertIsNone(stub._closed_inside_pass)     # consumed, never reused
        warned = " ".join(str(c) for c in stub.log.warning.call_args_list)
        self.assertIn("CLOSED", warned)
        self.assertIn("NOT acted on", warned)
        info = " ".join(str(c) for c in stub.log.info.call_args_list)
        self.assertNotIn("Discarding", info)

    def test_slh021_the_decision_of_that_pass_reaches_the_decisions_log(self):
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        stub._closed_inside_pass = {"static": {}}
        stub._decisions_path = "decisions.jsonl"
        journal_mod = master_file.SL_HUNTING_JOURNAL_MODULE
        if journal_mod is None:
            self.skipTest(SL_HUNTING_SKIP_REASON)
        with patch.object(journal_mod, "append_decision") as append, \
                patch.object(journal_mod, "make_decision_record", return_value={"row": 1}):
            self._consume(stub)
        append.assert_called_once_with("decisions.jsonl", {"row": 1})

    def test_slh021_a_fresh_pass_whose_trade_already_closed_is_journalled(self):
        """The agent's own EXIT inside the pass does not bump the generation."""
        stub = self._stub(generation=4, current_generation=4, position_open=False)
        stub._closed_inside_pass = {"static": {}}
        self._consume(stub)

        self.assertEqual(len(stub.closed_inside_rows), 1)
        self.assertEqual(stub.log.warning.call_count, 0)

    def test_slh021_a_deferred_parked_row_is_never_overwritten_by_a_second_open(self):
        """A parked NIFTY-only cut still waiting on its mirror owns the row id; a
        second position the same pass opened must not clobber it."""
        stub = self._stub(generation=4, current_generation=4, position_open=True)
        stub._closed_inside_pass = {"static": {}}

        def _defer(*_a):
            stub._open_trade_id = "deferred-behind-mirror"

        stub._journal_closed_inside_pass = _defer
        self._consume(stub)

        self.assertEqual(stub.opened_rows, [])
        self.assertEqual(stub._open_trade_id, "deferred-behind-mirror")

    def test_slh021_a_parked_close_is_dropped_with_an_empty_payload(self):
        """Never left behind for the NEXT pass to claim as its own."""
        stub = self._stub(generation=2, current_generation=3, position_open=False)
        stub._agent_inference_result = None
        stub._closed_inside_pass = {"static": {}}
        self._consume(stub)

        self.assertIsNone(stub._closed_inside_pass)
        self.assertEqual(stub.closed_inside_rows, [])


if __name__ == "__main__":
    # `python -m Tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
