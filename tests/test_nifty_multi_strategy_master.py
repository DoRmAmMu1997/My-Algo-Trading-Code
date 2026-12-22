"""Tests for ``nifty_multi_strategy_master.py``: the runner's entry point and compatibility facade.

The runner's code lives in ``trading_runtime/``; its tests sit at the mirrored
paths under ``tests/trading_runtime/``. This file keeps the tests about the
facade itself and about the shared test loader in
``tests/trading_runtime/runtime_test_support.py``.
"""

import importlib
import importlib.util
import os
import subprocess  # nosec B404 - runs this repo's own facade import in a fresh interpreter
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tests.trading_runtime.runtime_test_support as _support
from tests.trading_runtime.runtime_test_support import (
    _DOTENV_ISOLATED_LOADS,
    _ENV_AFTER_REPO_IMPORTS,
    _ENV_BEFORE_REPO_IMPORTS,
    _isolated_from_dotenv,
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestSuiteImportsLeaveTheEnvironmentAlone(unittest.TestCase):
    """The suite must run the same with or without a dependencies/.env.

    See _isolated_from_dotenv for what went wrong without this. Failures here name
    environment variables ONLY, never their values: on the trading machine a value
    can be a live broker credential.
    """

    def test_the_suites_imports_changed_no_environment_variable(self):
        """Behavioural: catches ANY repository import that alters the environment,
        wherever a .env exists. (Blind in CI, which has none -- hence the two below.)"""
        before, after = _ENV_BEFORE_REPO_IMPORTS, _ENV_AFTER_REPO_IMPORTS
        added = sorted(after.keys() - before.keys())
        removed = sorted(before.keys() - after.keys())
        changed = sorted(key for key in before.keys() & after.keys() if before[key] != after[key])
        self.assertEqual(
            (added, removed, changed),
            ([], [], []),
            "this module's imports altered os.environ (variable names only): "
            f"added={added} removed={removed} changed={changed}",
        )

    def test_an_isolated_load_reads_nothing_from_a_real_dotenv(self):
        """Provable anywhere, with no real .env: a throwaway module and .env in a temp
        dir, loaded with the REAL load_dotenv. The bare load is the control -- it must
        pick the value up, or this test would prove nothing."""
        canary = "MAT_HERMETIC_IMPORT_CANARY"
        self.assertNotIn(canary, os.environ)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(f"{canary}=leaked\n", encoding="utf-8")
            (root / "dotenv_probe.py").write_text(
                "import os\n"
                "from pathlib import Path\n"
                "from dotenv import load_dotenv\n"
                "load_dotenv(dotenv_path=Path(__file__).with_name('.env'), override=False)\n"
                f"CAPTURED = os.environ.get({canary!r})\n",
                encoding="utf-8",
            )

            def load(isolated: bool):
                spec = importlib.util.spec_from_file_location("dotenv_probe", root / "dotenv_probe.py")
                module = importlib.util.module_from_spec(spec)
                if isolated:
                    with _isolated_from_dotenv("dotenv_probe"):
                        spec.loader.exec_module(module)
                else:
                    spec.loader.exec_module(module)
                return module

            try:
                bare = load(isolated=False)
                bare_leaked = canary in os.environ
                os.environ.pop(canary, None)
                isolated = load(isolated=True)
                isolated_leaked = canary in os.environ
            finally:
                os.environ.pop(canary, None)

        self.assertEqual(bare.CAPTURED, "leaked", "control failed: the probe never read its .env")
        self.assertTrue(bare_leaked, "control failed: the bare load left nothing behind")
        self.assertIsNone(isolated.CAPTURED, "an isolated load baked a .env value into a constant")
        self.assertFalse(isolated_leaked, "an isolated load left a .env value in os.environ")

    def test_every_dotenv_loading_import_goes_through_the_isolation(self):
        """Structural, and the one that holds in CI: a bare exec_module for any of
        these would pass there and misbehave only on the trading machine -- exactly
        the green-in-CI, red-on-the-box failure this class exists for."""
        for name in ("master_file", "flattrade_execution_under_test", "diagnose_flattrade_symbol_under_test"):
            self.assertIn(name, _DOTENV_ISOLATED_LOADS)


class TestCompatibilityFacade(unittest.TestCase):
    """The root file is now a thin entry point that must still LOOK like the old module."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_legacy_symbols_are_reexported(self):
        """Old names still resolve through the root module, to the objects that now live in the package."""
        master = importlib.import_module("nifty_multi_strategy_master")
        self.assertEqual(master.SharedMarketDataStore.__module__, "trading_runtime.market_data")
        self.assertEqual(master.BasePaperStrategyWorker.__module__, "trading_runtime.workers.base")
        self.assertEqual(master.BTSTWorker.__module__, "trading_runtime.workers.btst")
        self.assertEqual(master.main.__module__, "trading_runtime.runner.main")

    def test_master_is_a_small_compatibility_entrypoint(self):
        """The root file stays a thin entry point: it imports `main` from the package and runs it
        only under `__main__`, and it never grows back into a monolith (500-line cap).
        """
        master = self.ROOT / "nifty_multi_strategy_master.py"
        self.assertLessEqual(len(master.read_text(encoding="utf-8").splitlines()), 500)
        source = master.read_text(encoding="utf-8")
        self.assertIn("from trading_runtime.runner.main import main", source)
        self.assertIn('if __name__ == "__main__":', source)

    def test_a_write_through_the_facade_reaches_every_module_that_reads_it(self):
        """`patch.object(master, X, v)` must change what the CODE sees.

        `LIVE_BROKER` is imported by value into several runtime modules. A patch
        that only rebound the facade's own copy -- or only config's -- would leave
        a worker reading the old broker, so every holder must see the new value
        while the patch is active and the original after it ends.
        """
        holders = [
            module
            for name, module in sorted(sys.modules.items())
            if name.startswith("trading_runtime.") and "LIVE_BROKER" in vars(module)
        ]
        self.assertGreater(len(holders), 1, "LIVE_BROKER should be imported by several modules")
        original = master_file.LIVE_BROKER
        sentinel = "FACADE-FORWARDING-SENTINEL"
        with patch.object(master_file, "LIVE_BROKER", sentinel):
            self.assertEqual(master_file.LIVE_BROKER, sentinel)
            for module in holders:
                self.assertEqual(module.LIVE_BROKER, sentinel, module.__name__)
        for module in holders:
            self.assertEqual(module.LIVE_BROKER, original, module.__name__)

    def test_the_facade_imports_with_production_defaults(self):
        """Import the runner the way production does, in a fresh interpreter.

        The suite loads the runner with SL Hunting switched ON (see the support
        module), so a module-level name that only exists when an optional agent
        is enabled -- or an annotation that only breaks on Python 3.12/3.13 --
        could slip past every other test. This runs on every CI interpreter with
        the optional agent at its default (off) and dependencies/.env not read.
        """
        code = (
            "import dotenv\n"
            "dotenv.load_dotenv = lambda *args, **kwargs: False\n"
            "import nifty_multi_strategy_master as master\n"
            "assert callable(master.main)\n"
            "assert master.SLHuntingAIWorker is None\n"
            "print('facade-import-ok')\n"
        )
        env = {key: value for key, value in os.environ.items() if not key.startswith("SL_HUNTING_")}
        env.update({"DHAN_CLIENT_CODE": "test", "DHAN_TOKEN_ID": "test"})
        result = subprocess.run(  # nosec B603 - fixed interpreter and code, no shell
            [sys.executable, "-c", code],
            cwd=self.ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn("facade-import-ok", result.stdout)


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
