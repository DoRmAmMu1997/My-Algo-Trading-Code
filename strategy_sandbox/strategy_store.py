"""Saved strategies: one JSON file each, in `backtest_outputs/sandbox/strategies/`.

A strategy's name is what identifies it, so saving under the same name replaces the old
one. File names are made here from the name; nothing the browser sends is ever used as a
path.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from dependencies.atomic_json import write_json_atomic
from strategy_sandbox.candle_store import OUTPUT_DIR
from strategy_sandbox.strategy_spec import SpecError, parse_strategy

STRATEGY_DIR = OUTPUT_DIR / "sandbox" / "strategies"
_ID = re.compile(r"[a-z0-9_]{1,70}")


class StrategyStore:
    """The saved strategies of one folder."""

    def __init__(self, folder: Path = STRATEGY_DIR) -> None:
        """The folder is created on the first save."""

        self._folder = folder

    def _documents(self) -> dict[str, dict[str, Any]]:
        """Every readable file, by id. A damaged one is left alone and not listed."""

        documents = {}
        for path in sorted(self._folder.glob("*.json")):
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(document, dict) and isinstance(document.get("name"), str) and _ID.fullmatch(path.stem):
                documents[path.stem] = document
        return documents

    def names(self) -> list[dict[str, str]]:
        """``[{"id": ..., "name": ...}]``, by name."""

        found = [{"id": key, "name": document["name"]} for key, document in self._documents().items()]
        return sorted(found, key=lambda item: item["name"].lower())

    def load(self, strategy_id: str) -> dict[str, Any] | None:
        """One saved strategy, or None when there is none by that id."""

        return self._documents().get(strategy_id)

    def save(self, document: dict[str, Any]) -> str:
        """Store a strategy and return its id. Raises `SpecError` when it is not valid."""

        name = parse_strategy(document).name
        taken = {key: saved["name"].strip().lower() for key, saved in self._documents().items()}
        strategy_id = next((key for key, saved in taken.items() if saved == name.lower()), None)
        if strategy_id is None:
            base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "strategy"
            strategy_id, number = base, 2
            while strategy_id in taken or (self._folder / f"{strategy_id}.json").exists():
                strategy_id, number = f"{base}_{number}", number + 1
        write_json_atomic(self._folder / f"{strategy_id}.json", {**document, "name": name}, durable=True)
        return strategy_id

    def delete(self, strategy_id: str) -> bool:
        """Remove one saved strategy. False when there is none by that id."""

        if strategy_id not in self._documents():
            return False
        (self._folder / f"{strategy_id}.json").unlink()
        return True


__all__ = ["STRATEGY_DIR", "SpecError", "StrategyStore"]
