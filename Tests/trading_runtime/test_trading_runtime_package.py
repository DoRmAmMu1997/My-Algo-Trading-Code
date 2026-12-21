"""Architecture checks for the ``trading_runtime`` package.

These read the package's SOURCE (no import needed), so they pin the layering
rules a newcomer could break without any behaviour test noticing: postponed
annotations everywhere, no runtime module importing the facade, workers never
importing the runner, and ``.env`` loaded by ``config.py`` alone.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "trading_runtime"


class TestTradingRuntimePackage(unittest.TestCase):
    """Layering rules for `trading_runtime/`, checked by reading the source (no import)."""
    def test_every_runtime_module_postpones_annotation_evaluation(self):
        """Python 3.12/3.13 evaluate annotations at definition time.

        The monolithic runner had ``from __future__ import annotations`` at the
        top, so every annotation was a plain string. A module split out of it
        without that line breaks only on 3.12/3.13 (``pd.Series[...]`` raises
        ``TypeError`` at import), while 3.14's lazy annotations hide it locally.
        """
        missing = []
        for path in sorted(RUNTIME.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            code = [node for node in tree.body if not isinstance(node, ast.Expr)]
            if not code:
                continue  # docstring-only package marker
            has_future = any(
                isinstance(node, ast.ImportFrom)
                and node.module == "__future__"
                and any(alias.name == "annotations" for alias in node.names)
                for node in tree.body
            )
            if not has_future:
                missing.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(missing, [])

    def test_runtime_modules_do_not_import_the_facade(self):
        """No runtime module may import `nifty_multi_strategy_master`.

        The facade imports the package. A runtime module importing the facade back would create an
        import cycle, so the package could never be imported without its own entry point.
        """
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
        """Workers sit BELOW the runner: `workers/` must never import from `runner/`.

        The runner builds and drives the workers; a worker reaching back up would tangle the layers
        and risk an import cycle. Both `from ..runner...` and `trading_runtime.runner...` count.
        """
        offenders = []
        for path in (RUNTIME / "workers").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    # `from ..runner.x import y` (relative) and
                    # `import trading_runtime.runner.x` (absolute) alike.
                    if name == "runner" or name.startswith("runner.") or name.startswith("trading_runtime.runner"):
                        offenders.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(offenders, [])

    def test_configuration_loading_has_one_owner(self):
        """`Dependencies/.env` is loaded exactly once, by `config.py`.

        A second `load_dotenv()` elsewhere could re-read the file after constants were resolved, so
        two modules could disagree about a setting.
        """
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


if __name__ == "__main__":
    unittest.main()
