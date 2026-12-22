"""Architecture checks for the ``trading_runtime`` package.

These read the package's SOURCE (no import needed), so they pin the layering
rules a newcomer could break without any behaviour test noticing: postponed
annotations everywhere, no runtime module importing the facade, workers never
importing the runner, standard-library names imported from the standard library
itself, and ``.env`` loaded by ``config.py`` alone.
"""

from __future__ import annotations

import ast
import sys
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

    def test_standard_library_names_are_imported_directly(self):
        """Each module imports `os`, `datetime`, `Any`, ... itself, never through a sibling.

        `config.py` imports `os` for its own use, so `from .config import os` would also work: it
        hands over the very same module. That is why no behaviour test, Ruff or mypy can notice it.
        It hides what a module really depends on, though, and it breaks as soon as `config.py` stops
        needing that import. So this test looks up where the sibling got each name from.
        """

        def standard_library_names(path):
            """Return the names `path` itself imports from the standard library."""
            names = set()
            for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_level = alias.name.split(".")[0]
                        if top_level in sys.stdlib_module_names:
                            names.add(alias.asname or top_level)
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0  # no leading dots: not one of our own modules
                    and (node.module or "").split(".")[0] in sys.stdlib_module_names
                ):
                    names.update(alias.asname or alias.name for alias in node.names)
            return names

        offenders = []
        for path in sorted(RUNTIME.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                if node.level:
                    # `from ..config import x`: one dot is this file's own folder,
                    # and every further dot is one folder higher.
                    source = path.parents[node.level - 1].joinpath(*node.module.split("."))
                elif node.module.startswith("trading_runtime."):
                    source = ROOT.joinpath(*node.module.split("."))
                else:
                    continue  # not one of our own runtime modules
                source = source.with_suffix(".py")
                if not source.is_file():
                    continue  # `from ..workers import base`: a whole module out of a folder
                borrowed = standard_library_names(source)
                for alias in node.names:
                    if alias.name in borrowed:
                        offenders.append(f"{path.relative_to(ROOT).as_posix()}: {alias.name}")
        self.assertEqual(offenders, [], "import these from the standard library directly")

    def test_configuration_loading_has_one_owner(self):
        """`dependencies/.env` is loaded exactly once, by `config.py`.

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
