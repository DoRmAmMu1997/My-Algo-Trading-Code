"""Architecture checks for the split runtime package and root compatibility API."""

from __future__ import annotations

import ast
import importlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "trading_runtime"


class TestTradingRuntimePackage(unittest.TestCase):
    def test_master_is_a_small_compatibility_entrypoint(self):
        master = ROOT / "nifty_multi_strategy_master.py"
        self.assertLessEqual(len(master.read_text(encoding="utf-8").splitlines()), 500)
        source = master.read_text(encoding="utf-8")
        self.assertIn("from trading_runtime.runner.main import main", source)
        self.assertIn('if __name__ == "__main__":', source)

    def test_runtime_modules_do_not_import_the_facade(self):
        offenders = []
        for path in RUNTIME.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any("nifty_multi_strategy_master" in name for name in names):
                    offenders.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(offenders, [])

    def test_workers_do_not_import_runner_modules(self):
        offenders = []
        for path in (RUNTIME / "workers").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imported_module = node.module or ""
                    if imported_module.startswith("runner.") or imported_module == "runner":
                        offenders.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(offenders, [])

    def test_configuration_loading_has_one_owner(self):
        config = (RUNTIME / "config.py").read_text(encoding="utf-8")
        calls = sum(
            1
            for node in ast.walk(ast.parse(config))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "load_dotenv"
        )
        self.assertEqual(calls, 1)
        for path in RUNTIME.rglob("*.py"):
            if path.name != "config.py":
                self.assertNotIn("load_dotenv()", path.read_text(encoding="utf-8"))

    def test_legacy_symbols_and_runtime_services_are_reexported(self):
        master = importlib.import_module("nifty_multi_strategy_master")
        self.assertEqual(master.SharedMarketDataStore.__module__, "trading_runtime.market_data")
        self.assertEqual(master.BasePaperStrategyWorker.__module__, "trading_runtime.workers.base")
        self.assertEqual(master.BTSTWorker.__module__, "trading_runtime.workers.btst")
        self.assertEqual(master.main.__module__, "trading_runtime.runner.main")
        self.assertTrue(hasattr(master, "RuntimeServices"))


if __name__ == "__main__":
    unittest.main()
