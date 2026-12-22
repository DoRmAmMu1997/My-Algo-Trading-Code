"""Tests for the one-time folder migration (`scripts/migrate_folder_names.py`).

It lives here, next to the repository-policy tests, because those already cover
the other file in ``scripts/``. Every test builds a small fake checkout in a
temporary folder, so the real ``.env`` and trading data are never touched.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative: str):
    """Load a script by file path, the way Python runs it from the command line."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


migrate = _load("migrate_folder_names_under_test", "scripts/migrate_folder_names.py")
algo = _load("algo_under_test", "algo.py")


def _write(path: Path, text: str = "x") -> None:
    """Create a file together with its parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def pulled_checkout(tmp_path: Path) -> Path:
    """A checkout just after ``git pull``: new tracked files, old untracked leftovers."""
    # What git ignores, so it is still under the old names. These come first
    # because on Windows the first spelling created is the one that stays on disk.
    _write(tmp_path / "Dependencies/btst_overnight_book.json", '{"legs": ["carried"]}')
    _write(tmp_path / "Dependencies/Kotak API/__pycache__/kotak_execution.pyc")
    _write(tmp_path / "Dependencies/.env", "")
    _write(tmp_path / "Backtest Outputs/sl_hunting_journal.jsonl", "journal")
    _write(tmp_path / "Backtest Outputs/Tests/my_own_run.csv", "operator data")
    _write(tmp_path / "Signal Generators/SL Hunting AI Agent/__pycache__/a.pyc")
    _write(tmp_path / "Signal Generators/SL Hunting AI Agent/my_scratch.txt", "scratch")
    # What the pull created.
    _write(tmp_path / "dependencies/kotak_api/kotak_execution.py")
    _write(tmp_path / "signal_generators/sl_hunting_ai_agent/lessons.json", "[]")
    return tmp_path


def _names(folder: Path) -> set[str]:
    """Exact on-disk names; ``exists()`` would ignore capitals on Windows."""
    return {path.name for path in folder.iterdir()}


def test_local_files_reach_the_new_folders_with_their_contents(pulled_checkout: Path) -> None:
    """Nothing the runner needs may be left behind or altered."""
    run = migrate.Migration(pulled_checkout, dry_run=False)
    run.run()

    assert run.conflicts == []
    assert _names(pulled_checkout) == {"backtest_outputs", "dependencies", "signal_generators"}
    book = pulled_checkout / "dependencies/btst_overnight_book.json"
    assert book.read_text(encoding="utf-8") == '{"legs": ["carried"]}'
    assert _names(pulled_checkout / "dependencies") == {".env", "btst_overnight_book.json", "kotak_api"}
    assert (pulled_checkout / "backtest_outputs/sl_hunting_journal.jsonl").read_text(encoding="utf-8") == "journal"
    assert _names(pulled_checkout / "signal_generators/sl_hunting_ai_agent") == {"lessons.json", "my_scratch.txt"}
    # The operator's own subfolder inside the data folder keeps its name.
    assert "Tests" in _names(pulled_checkout / "backtest_outputs")


def test_a_second_run_finds_nothing_to_do(pulled_checkout: Path) -> None:
    """Running it twice is harmless, so an unsure operator can just run it again."""
    migrate.Migration(pulled_checkout, dry_run=False).run()
    again = migrate.Migration(pulled_checkout, dry_run=False)
    again.run()
    assert again.actions == [] and again.conflicts == []


def test_dry_run_reports_but_changes_nothing(pulled_checkout: Path) -> None:
    """``--dry-run`` must be safe to try while deciding."""
    before = {p.relative_to(pulled_checkout).as_posix() for p in pulled_checkout.rglob("*")}
    run = migrate.Migration(pulled_checkout, dry_run=True)
    run.run()
    assert run.actions
    assert {p.relative_to(pulled_checkout).as_posix() for p in pulled_checkout.rglob("*")} == before


def test_an_existing_file_is_never_overwritten(pulled_checkout: Path) -> None:
    """When both paths hold a file, both survive and the clash is reported."""
    old = pulled_checkout / "Signal Generators/SL Hunting AI Agent/lessons.json"
    _write(old, "older copy")
    run = migrate.Migration(pulled_checkout, dry_run=False)
    run.run()
    assert len(run.conflicts) == 1 and "lessons.json" in run.conflicts[0]
    assert old.read_text(encoding="utf-8") == "older copy"
    assert (pulled_checkout / "signal_generators/sl_hunting_ai_agent/lessons.json").read_text(encoding="utf-8") == "[]"


def test_env_paths_are_updated_and_everything_else_is_kept(pulled_checkout: Path, tmp_path_factory) -> None:
    """Only path settings inside the checkout change; secrets, comments and CRLFs do not."""
    outside = (tmp_path_factory.mktemp("other_drive") / "Backtest Outputs" / "x.jsonl").as_posix()
    inside = (pulled_checkout / "Dependencies" / "position_groups.json").as_posix()
    original = (
        "# Backtest Outputs/ is described here\r\n"
        "BROKER_SECRET=Tests-Dependencies=abc\r\n"
        "SL_HUNTING_JOURNAL_PATH=Backtest Outputs/sl_hunting_journal.jsonl\r\n"
        'SL_HUNTING_LESSONS_PATH="Signal Generators/SL Hunting AI Agent/lessons.json"\r\n'
        f"GROUP_MONITOR_FILE={inside}\r\n"
        f"CPR_AI_DECISION_LOG_PATH={outside}\r\n"
        "SHEET_ROW=CPR Strategy\r\n"
    ).encode()
    (pulled_checkout / "Dependencies/.env").write_bytes(original)

    run = migrate.Migration(pulled_checkout, dry_run=False)
    run.run()

    env_file = pulled_checkout / "dependencies/.env"
    expected = (
        original.replace(b"=Backtest Outputs/", b"=backtest_outputs/")
        .replace(b"Signal Generators/SL Hunting AI Agent/", b"signal_generators/sl_hunting_ai_agent/")
        .replace(b"/Dependencies/position_groups", b"/dependencies/position_groups")
    )
    assert env_file.read_bytes() == expected
    assert (pulled_checkout / "dependencies/.env.before_rename").read_bytes() == original
    # Setting names may be printed; their values may not.
    assert not any("abc" in action or "jsonl" in action for action in run.actions)


def test_every_new_name_is_a_folder_of_this_repository() -> None:
    """A typo in the tables would move files to a folder nothing reads."""
    folders = {path.name for path in ROOT.rglob("*") if path.is_dir() and ".venv" not in path.parts}
    # backtest_outputs/ is git-ignored, so a clean checkout does not have it.
    assert set(migrate.ALL_FOLDERS.values()) - folders <= {"backtest_outputs"}


def test_algo_refuses_to_start_until_the_migration_has_run(
    pulled_checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The operator gets the exact fix, not a ``No module named 'dependencies'`` traceback."""
    launched: list[str] = []
    monkeypatch.setattr(algo, "REPO_ROOT", pulled_checkout)
    monkeypatch.setattr(algo, "_run", lambda script, _args: launched.append(script) or 0)

    assert algo.main(["run"]) == 2
    assert launched == []
    assert "scripts/migrate_folder_names.py" in capsys.readouterr().err

    migrate.Migration(pulled_checkout, dry_run=False).run()
    assert algo.main(["run"]) == 0
    assert launched == [algo.MASTER_SCRIPT]
