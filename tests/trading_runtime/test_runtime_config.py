"""Tests for ``trading_runtime/config.py``: env helpers, the size multiplier, execution-client
selection and the optional agents' import boundary.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import importlib
import importlib.util
import os
import re
import sys
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import tests.trading_runtime.runtime_test_support as _support
from tests.trading_runtime.runtime_test_support import (
    REPO_ROOT,
    RUNTIME_DIR,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestEnvBool(unittest.TestCase):
    """`_env_bool` parses .env booleans forgivingly."""

    def test_truthy_values(self):
        for raw in ("1", "true", "TRUE", "Yes", "on", '"true"'):
            with patch.dict(os.environ, {"X_FLAG": raw}):
                self.assertTrue(master_file._env_bool("X_FLAG", False), raw)

    def test_falsy_and_default(self):
        for raw in ("0", "false", "no", "off", "garbage"):
            with patch.dict(os.environ, {"X_FLAG": raw}):
                self.assertFalse(master_file._env_bool("X_FLAG", True), raw)
        # Blank / unset falls back to the supplied default.
        with patch.dict(os.environ, {"X_FLAG": ""}):
            self.assertTrue(master_file._env_bool("X_FLAG", True))
        os.environ.pop("X_FLAG", None)
        self.assertFalse(master_file._env_bool("X_FLAG", False))


class TestSelectExecutionClient(unittest.TestCase):
    """`_select_execution_client` routes brokers and fails closed on a typo.

    Its own docstring calls this out as the reason the decision lives in one
    small function: a typo must never route real-money orders to another
    broker, and an unrecognised name must disable live trading entirely.
    """

    def _select(self, broker, **clients):
        """Run the selector with every broker client patched to a sentinel."""
        defaults = {
            "kotak_execution_client": "KOTAK-CLIENT",
            "shoonya_execution_client": "SHOONYA-CLIENT",
            "flattrade_execution_client": "FLATTRADE-CLIENT",
            "dhan_execution_client": "DHAN-CLIENT",
            "zerodha_execution_client": "ZERODHA-CLIENT",
            "mstock_execution_client": "MSTOCK-CLIENT",
        }
        defaults.update(clients)
        with ExitStack() as stack:
            for name, value in defaults.items():
                stack.enter_context(patch.object(master_file, name, value))
            return master_file._select_execution_client(broker)

    def test_each_broker_routes_to_its_own_client_and_segment(self):
        # The exchange-segment string is broker-specific and is passed straight
        # through to the order call, so a wrong value would reject every order.
        expected = {
            "KOTAK": ("KOTAK-CLIENT", "nse_fo"),
            "SHOONYA": ("SHOONYA-CLIENT", "NFO"),
            "FLATTRADE": ("FLATTRADE-CLIENT", "NFO"),
            "DHAN": ("DHAN-CLIENT", "NSE_FNO"),
            "ZERODHA": ("ZERODHA-CLIENT", "NFO"),
            "MSTOCK": ("MSTOCK-CLIENT", "NFO"),
        }
        for broker, (client, segment) in expected.items():
            with self.subTest(broker=broker), patch.dict(os.environ, {}, clear=False):
                got_client, got_segment, got_product = self._select(broker)
                self.assertEqual(got_client, client)
                self.assertEqual(got_segment, segment)
                self.assertEqual(got_product, "INTRADAY")

    def test_broker_name_is_case_and_whitespace_insensitive(self):
        client, segment, _product = self._select("  dhan  ")
        self.assertEqual(client, "DHAN-CLIENT")
        self.assertEqual(segment, "NSE_FNO")

    def test_product_type_comes_from_the_brokers_own_env_key(self):
        with patch.dict(os.environ, {"DHAN_PRODUCT_TYPE": "normal"}):
            _client, _segment, product = self._select("DHAN")
        self.assertEqual(product, "NORMAL")

    def test_unknown_broker_fails_closed(self):
        # "ZERODHAA" and "M-STOCK" are near-misses of real choices: a typo must
        # disable live trading, never fall through to a similarly named broker.
        for broker in ("UPSTOX", "ZERODHAA", "M-STOCK", "", "dhann", None):
            with self.subTest(broker=broker):
                self.assertEqual(
                    self._select(broker),
                    (None, "", "INTRADAY"),
                )

    def test_missing_client_yields_none_so_startup_forces_paper(self):
        # A broker whose SDK failed to import is None; the selector still
        # returns it so `_configure_startup_live_trading` disables live mode.
        client, segment, _product = self._select("DHAN", dhan_execution_client=None)
        self.assertIsNone(client)
        self.assertEqual(segment, "NSE_FNO")


class TestFlattradeMasterIntegration(unittest.TestCase):
    """The master and friendly CLI must expose Flattrade without network access."""

    def test_master_guarded_loads_flattrade_singleton(self):
        self.assertIsNotNone(
            getattr(master_file, "flattrade_execution_client", None)
        )

    def test_master_selector_uses_flattrade_nfo_product_settings(self):
        self.assertTrue(hasattr(master_file, "_select_execution_client"))
        with patch.dict(
            os.environ, {"FLATTRADE_PRODUCT_TYPE": "NORMAL"}, clear=False
        ):
            client, exchange, product = master_file._select_execution_client(
                "FLATTRADE"
            )
        self.assertIs(client, master_file.flattrade_execution_client)
        self.assertEqual((exchange, product), ("NFO", "NORMAL"))

    def test_master_selector_routes_zerodha_and_mstock(self):
        for broker, attribute, env_key in (
            ("ZERODHA", "zerodha_execution_client", "ZERODHA_PRODUCT_TYPE"),
            ("MSTOCK", "mstock_execution_client", "MSTOCK_PRODUCT_TYPE"),
        ):
            with self.subTest(broker=broker), patch.dict(os.environ, {env_key: "NORMAL"}, clear=False):
                client, exchange, product = master_file._select_execution_client(broker.lower())
                self.assertIs(client, getattr(master_file, attribute))
                self.assertIsNotNone(client)
                self.assertEqual((exchange, product), ("NFO", "NORMAL"))
                # Selectable as LIVE_BROKER means the whole shared contract.
                self.assertIsInstance(client, master_file.ExecutionClient)

    def test_master_selector_fails_closed_for_unknown_broker(self):
        self.assertTrue(hasattr(master_file, "_select_execution_client"))
        with self.assertLogs(master_file.logging.getLogger(master_file.LOGGER_NAME), level="ERROR"):
            selected = master_file._select_execution_client("FLAT-TYPO")
        self.assertEqual(selected, (None, "", "INTRADAY"))

    def test_algo_cli_maps_flattrade_diagnostic(self):
        import algo

        self.assertEqual(
            algo.BROKER_DIAGNOSTICS.get("flattrade"),
            "dependencies/flattrade_api/diagnose_flattrade_symbol.py",
        )


class TestStrategySizeMultiplier(unittest.TestCase):
    """`<PREFIX>_SIZE_MULTIPLIER` scales one strategy's whole size/risk set.

    The multiplier exists so position size can grow with the account by editing
    ONE number per strategy. Because it moves real-money size in both
    directions, the tests below pin three separate properties: the default is a
    no-op, a valid multiplier scales every size-bearing knob exactly once, and
    a malformed one can never quietly resize a live strategy.
    """

    @staticmethod
    def _without(*names):
        """Patch os.environ with the given keys guaranteed ABSENT."""
        patcher = patch.dict(os.environ)
        patcher.start()
        for name in names:
            os.environ.pop(name, None)
        return patcher

    def test_absent_multiplier_is_a_no_op(self):
        """The safety-critical case: an unset multiplier must leave every knob
        byte-identical to the pre-feature behaviour."""
        patcher = self._without("RENKO_SIZE_MULTIPLIER", "GOLDMINE_SIZE_MULTIPLIER")
        self.addCleanup(patcher.stop)

        self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 1)
        self.assertEqual(
            master_file._scaled_int("RENKO", "RENKO_LOTS", 1),
            master_file._env_int("RENKO_LOTS", 1),
        )
        self.assertEqual(
            master_file._scaled_float("GOLDMINE", "GOLDMINE_RISK_BUDGET", 2500.0),
            master_file._env_float("GOLDMINE_RISK_BUDGET", 2500.0),
        )

    def test_whole_number_multiplier_scales_lots_budget_cap_and_max_loss(self):
        """The operator's own figures: 5 lots -> 10, Rs.5,500 -> Rs.11,000."""
        with patch.dict(
            os.environ,
            {
                "GOLDMINE_SIZE_MULTIPLIER": "2",
                "RENKO_SIZE_MULTIPLIER": "2",
            },
        ):
            self.assertEqual(master_file._strategy_size_multiplier("GOLDMINE"), 2)
            # Lot cap 5 -> 10.
            self.assertEqual(
                master_file._scaled_int("GOLDMINE", "GOLDMINE_MAX_LOTS", 5), 10
            )
            # Per-trade budget 2500 -> 5000.
            self.assertEqual(
                master_file._scaled_float("GOLDMINE", "GOLDMINE_RISK_BUDGET", 2500.0),
                5000.0,
            )
            # Daily kill-switch 5500 -> 11000.
            self.assertEqual(
                master_file._scaled_float("RENKO", "RENKO_MAX_LOSS", 5500.0),
                11000.0,
            )

    def test_multiplier_is_scoped_to_its_own_strategy(self):
        """Per-strategy only: scaling one worker must not touch any other."""
        with patch.dict(os.environ, {"RENKO_SIZE_MULTIPLIER": "3"}):
            self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 3)
            self.assertEqual(master_file._strategy_size_multiplier("EMA"), 1)

    def test_signal_gen_ops_scales_lots_and_daily_max_loss(self):
        """One helper feeds 14 workers (13 ported + SL Hunting), so its two
        size-bearing values must both scale -- and the max-loss must scale
        exactly ONCE despite being a capital x percentage product."""
        env = {
            "SMA_CROSSOVER_LOTS": "2",
            "SMA_CROSSOVER_STARTING_CAPITAL": "600000",
            "SMA_CROSSOVER_DAILY_MAX_LOSS_PCT": "0.03",
        }
        with patch.dict(os.environ, {**env, "SMA_CROSSOVER_SIZE_MULTIPLIER": "1"}):
            base = master_file._signal_gen_ops("SMA_CROSSOVER")
        with patch.dict(os.environ, {**env, "SMA_CROSSOVER_SIZE_MULTIPLIER": "3"}):
            scaled = master_file._signal_gen_ops("SMA_CROSSOVER")

        self.assertEqual(base["lots"], 2)
        self.assertEqual(scaled["lots"], 6)
        self.assertAlmostEqual(base["max_loss"], 18000.0)
        self.assertAlmostEqual(scaled["max_loss"], 54000.0)
        # Non-size knobs are untouched.
        self.assertEqual(base["poll_seconds"], scaled["poll_seconds"])
        self.assertEqual(base["square_off_hour"], scaled["square_off_hour"])

    def test_malformed_values_fall_back_to_one_for_paper(self):
        """Forgiving like _env_int/_env_float: a typo must not crash a paper
        run, and must never resolve to a SMALLER-or-larger surprise size."""
        for raw in ("0", "-1", "2.5", "30", "two", "", "  "):
            with self.subTest(raw=raw), patch.dict(
                os.environ, {"RENKO_SIZE_MULTIPLIER": raw}
            ):
                self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 1)

    def test_ceiling_is_twenty_five_inclusive(self):
        """25 is accepted; 26 falls back to 1 rather than sizing at 26x."""
        with patch.dict(os.environ, {"RENKO_SIZE_MULTIPLIER": "25"}):
            self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 25)
        with patch.dict(os.environ, {"RENKO_SIZE_MULTIPLIER": "26"}):
            self.assertEqual(master_file._strategy_size_multiplier("RENKO"), 1)
        self.assertEqual(master_file.MAX_SIZE_MULTIPLIER, 25)

    def test_delta20_absolute_cap_is_never_double_scaled(self):
        """DELTA20_MAX_LOSS is PER_LOT x LOTS, so it inherits the multiplier
        through LOTS. Scaling PER_LOT as well would square it (M^2)."""
        self.assertAlmostEqual(
            master_file.DELTA20_MAX_LOSS,
            master_file.DELTA20_MAX_LOSS_PER_LOT * master_file.DELTA20_LOTS,
        )

    def test_every_size_knob_is_wired_through_the_scaled_helpers(self):
        """Drift guard: a strategy added later must not read a size knob with
        the raw _env_* helpers, or its multiplier would silently do nothing.

        Deliberately excluded: *_MAX_LOSS_PER_LOT (a per-lot figure whose
        absolute cap already scales via LOTS) and *_STARTING_CAPITAL /
        *_DAILY_MAX_LOSS_PCT (their PRODUCT carries the multiplier instead).
        """
        source_paths = [RUNTIME_DIR / "config.py", *sorted((RUNTIME_DIR / "workers").glob("*.py"))]
        source = "\n".join(path.read_text(encoding="utf-8") for path in source_paths)
        unscaled = re.findall(
            r"^[A-Z][A-Z0-9_]*_(?:LOTS|MAX_LOTS|RISK_BUDGET|MAX_LOSS) = _env_(?:int|float)\(.*$",
            source,
            flags=re.MULTILINE,
        )
        self.assertEqual(
            unscaled,
            [],
            "these size knobs bypass the size multiplier: " + "; ".join(unscaled),
        )

    def test_risk_budget_sizing_doubles_the_accepted_lots(self):
        """End-to-end through the real sizing authority: a setup that takes 3
        lots unscaled takes 6 at 2x, and still respects the scaled budget."""
        entry, stop, lot_size = 24300.0, 24290.0, 75  # one lot risks Rs.750

        base = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=2500.0, max_lots=5
        )
        scaled = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=5000.0, max_lots=10
        )

        self.assertEqual(base.lots, 3)
        self.assertEqual(scaled.lots, 6)
        self.assertEqual(scaled.quantity, 2 * base.quantity)
        self.assertLessEqual(scaled.total_risk, 5000.0)

    def test_scaled_budget_may_exceed_a_pure_multiple_but_stays_inside_it(self):
        """Documented consequence: floor(M*b/r) >= M*floor(b/r). A 2x of a
        Rs.2,500 budget against a Rs.1,500 one-lot risk gives 3 lots, not 2 --
        more than a pure doubling, yet still strictly within the scaled budget."""
        entry, stop, lot_size = 24300.0, 24280.0, 75  # one lot risks Rs.1500

        base = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=2500.0, max_lots=5
        )
        scaled = master_file.SizingDecision.from_risk_budget(
            entry=entry, stop=stop, lot_size=lot_size, budget=5000.0, max_lots=10
        )

        self.assertEqual(base.lots, 1)
        self.assertEqual(scaled.lots, 3)
        self.assertGreater(scaled.lots, 2 * base.lots)
        self.assertLessEqual(scaled.total_risk, 5000.0)


class TestCPRAIMasterImportBoundary(unittest.TestCase):
    """Exercise lazy CPR imports exactly as the master exposes them at runtime.

    The focused CPR tests permanently add the agent's source directory to
    ``sys.path`` through their local ``conftest.py``.  Production does not run
    that test hook, so these checks belong in the master suite and deliberately
    use the module objects created while the master itself was imported.
    """

    def test_master_loaded_agent_can_resolve_lazy_prompt_and_schema(self):
        """A completed-bar turn must reach an injected runner after startup."""

        sentinel = object()
        captured: dict[str, object] = {}

        def fake_runner(**kwargs):
            """Capture advisory inputs without starting Codex or an MCP server."""

            captured.update(kwargs)
            return sentinel

        agent = master_file.CPR_AI_AGENT_LOGIC.CPRAgent(runner=fake_runner)

        result = agent._run_turn({}, "production-loader-regression")

        self.assertIs(result, sentinel)
        self.assertIn("prompt", captured)
        self.assertIn("output_schema", captured)

    def test_lazy_codex_runner_reuses_the_master_agent_result_types(self):
        """Delayed runner imports must not create a second agent module copy."""
        # Other CPR tests import this module during pytest collection, before
        # the master installs its production ``cpr_ai_agent`` alias. Exercise
        # the delayed import with a fresh runner module so the test checks the
        # production boundary instead of whichever collection order ran first.
        cached_runner = sys.modules.pop("cpr_ai_codex_runner", None)
        try:
            runner_module = importlib.import_module("cpr_ai_codex_runner")
            self.assertIs(
                runner_module.CPRAgentRunResult,
                master_file.CPR_AI_AGENT_LOGIC.CPRAgentRunResult,
            )
            self.assertIs(
                runner_module.CPRToolCallRecord,
                master_file.CPR_AI_AGENT_LOGIC.CPRToolCallRecord,
            )
        finally:
            if cached_runner is None:
                sys.modules.pop("cpr_ai_codex_runner", None)
            else:
                sys.modules["cpr_ai_codex_runner"] = cached_runner


class TestDashboardConfiguration(unittest.TestCase):
    """Config lives in the master, and every knob is clamped rather than trusted."""

    def test_the_dashboard_is_off_by_default(self):
        """The DEFAULT must be asserted with the env var UNSET.

        The earlier version read `master_file.DASHBOARD_ENABLED`, which is
        resolved from the environment at import time. That made it pass in CI
        and in a fresh worktree, where `dependencies/.env` is absent, and FAIL
        on the operator's own box the moment the dashboard was switched on --
        green everywhere except the machine that actually runs it. Identical
        failure mode to
        `test_no_new_entry_cutoff_fallback_is_not_masked_by_local_env`.

        Two halves, because either alone is insufficient: the helper must fall
        back to OFF with the knob unset, AND the master must be the thing
        passing that default -- otherwise flipping the source to `True` would
        still leave this test green.
        """
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DASHBOARD_ENABLED", None)
            self.assertFalse(master_file._env_bool("DASHBOARD_ENABLED", False))

            # ...and a set value must still win, so the knob is not inert.
            os.environ["DASHBOARD_ENABLED"] = "true"
            self.assertTrue(master_file._env_bool("DASHBOARD_ENABLED", False))

        # Read as source for the same reason as the shutdown-order test below:
        # this machine's .env has already bound the module constant, so the
        # call site is the only place the code's OWN default can be pinned.
        # Whitespace is stripped so reformatting cannot silently void it.
        source = (RUNTIME_DIR / "config.py").read_text(encoding="utf-8")
        self.assertIn(
            'DASHBOARD_ENABLED=_env_bool("DASHBOARD_ENABLED",False)',
            "".join(source.split()),
        )

    def test_the_clamped_knobs_stay_inside_their_documented_ranges(self):
        self.assertGreaterEqual(master_file.DASHBOARD_REFRESH_SECONDS, 0.25)
        self.assertLessEqual(master_file.DASHBOARD_REFRESH_SECONDS, 30.0)
        self.assertGreaterEqual(master_file.DASHBOARD_CHART_BARS, 60)
        self.assertLessEqual(master_file.DASHBOARD_CHART_BARS, 2200)
        self.assertGreaterEqual(master_file.DASHBOARD_MAX_TRADE_EVENTS, 100)
        self.assertLessEqual(master_file.DASHBOARD_MAX_TRADE_EVENTS, 20000)
        self.assertGreaterEqual(master_file.DASHBOARD_STALE_MARK_SECONDS, 1.0)
        self.assertLessEqual(master_file.DASHBOARD_STALE_MARK_SECONDS, 300.0)

    def test_there_is_no_bind_host_setting_anywhere(self):
        """Making the dashboard reachable off-box must stay a reviewed code
        change plus a token, not a line in `.env`."""
        template = (REPO_ROOT / "dependencies" / "env.example").read_text(encoding="utf-8")
        for forbidden in ("DASHBOARD_HOST", "DASHBOARD_BIND", "DASHBOARD_PUBLIC"):
            self.assertNotIn(forbidden, template)

    def test_main_stops_the_dashboard_only_after_the_session_is_finalized(self):
        """Read as source, because reaching this line in a test would mean
        running a whole session. The ORDER is the safety property: flatten,
        confirm flat, finalize, publish results, mark clean -- and only then
        stop the monitor, so it can never delay any of them."""
        source = (RUNTIME_DIR / "runner" / "main.py").read_text(encoding="utf-8")
        stop_at = source.index("dashboard.stop(timeout=DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS)")
        self.assertLess(source.index("mark_clean_shutdown("), stop_at)
        self.assertLess(stop_at, source.index("# Only a fully finalized flat session"))


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
