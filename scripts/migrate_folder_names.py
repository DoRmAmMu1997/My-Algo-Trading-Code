"""Move a checkout's LOCAL files into the snake_case folders (run once).

Why this script exists
----------------------
ADR-0025 renamed every folder to ``snake_case``: ``Signal Generators/`` became
``signal_generators/``, ``Dependencies/`` became ``dependencies/``, and so on.
``git pull`` applies that rename only to files git tracks. Everything git is told
to ignore stays behind in the old folder, and that includes files the runner
cannot work without:

- ``Dependencies/.env`` (all settings and broker credentials),
- ``Dependencies/btst_overnight_book.json`` (positions carried overnight),
- ``Backtest Outputs/`` (downloaded price data and the trade journals).

There is a second trap on Windows and macOS. Their disks treat ``Dependencies``
and ``dependencies`` as the same folder, so git leaves the old spelling on disk.
Python does care about the spelling, so ``import dependencies`` then fails.

This script finishes the job. It moves what git left behind, corrects the
spelling, and updates folder names inside ``.env``. Running it again is harmless.

Safety rules
------------
- It never overwrites a file. If both the old and the new path hold one, the old
  one stays where it is and is listed so you can compare the two.
- The only things it deletes are ``__pycache__`` folders (Python rebuilds them)
  and old folders that are already empty.
- ``.env`` is copied to ``.env.before_rename`` before it is edited, and only
  setting NAMES are printed, never their values.

Usage (stop the runner first)::

    python scripts/migrate_folder_names.py --dry-run    # show the plan only
    python scripts/migrate_folder_names.py
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Old top-level folder -> new name. Only these folders are ever looked into.
TOP_LEVEL_FOLDERS = {
    "Backtest Outputs": "backtest_outputs",
    "Data Extractors": "data_extractors",
    "Dependencies": "dependencies",
    "My Backtest Files (For Reference)": "backtest_files",
    "Signal Generators": "signal_generators",
    "Tests": "tests",
}
# Old folder -> new name for the folders INSIDE those.
NESTED_FOLDERS = {
    "BTST Option Buying": "btst_option_buying",
    "CPR AI Agent": "cpr_ai_agent",
    "CPR Strategy": "cpr_strategy",
    "Dhan API": "dhan_api",
    "Flattrade API": "flattrade_api",
    "Kotak API": "kotak_api",
    "Mstock API": "mstock_api",
    "Regime Adaptive Strategy": "regime_adaptive_strategy",
    "SL Hunting AI Agent": "sl_hunting_ai_agent",
    "Shoonya API": "shoonya_api",
    "Subhamoy Strategies": "subhamoy_strategies",
    "Zerodha API": "zerodha_api",
}
ALL_FOLDERS = {**TOP_LEVEL_FOLDERS, **NESTED_FOLDERS}

# An old folder name counts only where it is clearly part of a PATH. The name on its
# own is not enough, because "CPR Strategy" is also a Google Sheet row label.
_ANY_OLD_NAME = "|".join(re.escape(name) for name in ALL_FOLDERS)
# ".../<name>/..." or a path that ends in "/<name>".
_NAME_AFTER_SLASH = re.compile(rf"(?<=[/\\])({_ANY_OLD_NAME})(?=[/\\\"']|\s*$)")
# "<name>/..." at the very start of the value, with or without an opening quote.
_NAME_AT_START = re.compile(rf"^({_ANY_OLD_NAME})(?=[/\\])")


def _with_new_folder_names(value: str) -> str:
    """Return one ``.env`` value with every old folder name in its path replaced."""
    path_text = value.lstrip(" \t\"'")
    lead = value[: len(value) - len(path_text)]  # Keep the opening quote or spaces as they were.
    for pattern in (_NAME_AT_START, _NAME_AFTER_SLASH):
        path_text = pattern.sub(lambda match: ALL_FOLDERS[match.group(1)], path_text)
    return lead + path_text


class Migration:
    """One run of the migration: what it did (or would do) and what it left alone."""

    def __init__(self, root: Path, *, dry_run: bool) -> None:
        """Remember the checkout to work on; ``dry_run`` reports without changing anything."""
        self.root = root
        self.dry_run = dry_run
        self.actions: list[str] = []
        self.conflicts: list[str] = []

    def _show(self, path: Path) -> str:
        """Return ``path`` relative to the checkout, with forward slashes, for messages."""
        return path.relative_to(self.root).as_posix()

    def run(self) -> None:
        """Move the folders first, then fix ``.env``, which may itself have just moved."""
        # List the names BEFORE changing anything: `iterdir` reports the exact
        # spelling on disk, while `exists()` on Windows would accept either one.
        for name in sorted(path.name for path in self.root.iterdir() if path.is_dir()):
            if name in TOP_LEVEL_FOLDERS:
                self._move_folder(self.root / name, self.root / TOP_LEVEL_FOLDERS[name])
        # A folder may already have its new name but still hold old subfolders.
        for new_name in TOP_LEVEL_FOLDERS.values():
            folder = self.root / new_name
            # Downloaded data is the operator's own: never rename anything in it.
            if folder.is_dir() and new_name != "backtest_outputs":
                self._rename_nested(folder)
        self._update_env_file()

    def _rename_nested(self, folder: Path) -> None:
        """Apply the new names to old-named subfolders, at any depth below ``folder``."""
        for child in sorted(path for path in folder.iterdir() if path.is_dir() and not path.is_symlink()):
            # `ALL_FOLDERS`, not just the nested names, because tests/ mirrors the
            # whole tree and so holds copies of the top-level names too.
            new_name = ALL_FOLDERS.get(child.name)
            if new_name is not None:
                self._move_folder(child, folder / new_name)
                child = child if self.dry_run else folder / new_name
            if child.is_dir() and child.name != "__pycache__":
                self._rename_nested(child)

    def _move_folder(self, old: Path, new: Path) -> None:
        """Rename ``old`` to ``new``, or merge into ``new`` when git already created it."""
        # `samefile` is true when only the capitals differ on a Windows/macOS disk:
        # there is one folder, and renaming it corrects the spelling.
        if not new.exists() or old.samefile(new):
            self.actions.append(f"rename {self._show(old)}/ -> {new.name}/")
            if not self.dry_run:
                old.rename(new)
            return
        self._merge_folder(old, new)

    def _merge_folder(self, old: Path, new: Path) -> None:
        """Move each item of ``old`` into the existing ``new``, without overwriting."""
        for item in sorted(old.iterdir()):
            if item.name == "__pycache__":
                if not self.dry_run:
                    shutil.rmtree(item)
                continue
            target = new / (ALL_FOLDERS.get(item.name, item.name) if item.is_dir() else item.name)
            if not target.exists():
                self.actions.append(f"move   {self._show(item)} -> {self._show(target)}")
                if not self.dry_run:
                    item.rename(target)
            elif item.is_dir() and target.is_dir():
                self._merge_folder(item, target)
            else:
                self.conflicts.append(f"{self._show(item)} (already exists: {self._show(target)})")
        # Only an EMPTY folder goes. Anything left inside is a reported conflict.
        if not self.dry_run and not any(old.iterdir()):
            old.rmdir()

    def _update_env_file(self) -> None:
        """Replace old folder names in the paths that ``.env`` points at."""
        env_file = self.root / "dependencies" / ".env"
        if not env_file.is_file():
            # In a dry run on a case-sensitive disk the file has not moved yet.
            env_file = self.root / "Dependencies" / ".env"
        if not env_file.is_file():
            return
        # Bytes in, bytes out: line endings and every untouched line stay as is.
        original = env_file.read_bytes().decode("utf-8")
        lines = original.splitlines(keepends=True)
        for index, line in enumerate(lines):
            key, separator, value = line.partition("=")
            if not separator or line.lstrip().startswith("#") or not self._is_inside_checkout(value):
                continue
            updated = _with_new_folder_names(value)
            if updated != value:
                self.actions.append(f"update {key.strip()} in .env")
                lines[index] = key + separator + updated
        updated_text = "".join(lines)
        if self.dry_run or updated_text == original:
            return
        backup = env_file.with_name(".env.before_rename")
        if not backup.exists():  # Keep the first, truly original copy.
            shutil.copy2(env_file, backup)
        # Write beside the file, then swap it in, so a crash cannot leave half a file.
        temporary = env_file.with_name(".env.migrating")
        temporary.write_bytes(updated_text.encode("utf-8"))
        os.replace(temporary, env_file)

    def _is_inside_checkout(self, value: str) -> bool:
        """Tell whether a setting's path belongs to this checkout.

        A relative path always does, because the runner starts in the repository
        root. An absolute path counts only if it lies under that root, so a data
        folder the operator keeps on another drive is never touched.
        """
        path = Path(value.strip().strip("\"'"))
        return not path.is_absolute() or path.is_relative_to(self.root)


def main(argv: list[str] | None = None) -> int:
    """Run the migration and print a summary. Returns 0 when nothing needs attention."""
    parser = argparse.ArgumentParser(
        description="Move untracked local files into the snake_case folders. Stop the runner first."
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what would change, and change nothing.")
    args = parser.parse_args(argv)

    migration = Migration(REPO_ROOT, dry_run=args.dry_run)
    try:
        migration.run()
    except OSError as exc:
        # Windows refuses to rename a folder while a program has a file open in it.
        print(f"[migrate] STOPPED: {exc}", file=sys.stderr)
        print("[migrate] Close the runner and any terminal or editor using the folder, then run this again.",
              file=sys.stderr)
        return 1

    for action in migration.actions:
        print(f"[migrate] {'would ' if args.dry_run else ''}{action}")
    for conflict in migration.conflicts:
        print(f"[migrate] LEFT IN PLACE: {conflict}", file=sys.stderr)
    if not migration.actions and not migration.conflicts:
        print("[migrate] nothing to do: this checkout already uses the new folder names.")
    return 1 if migration.conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
