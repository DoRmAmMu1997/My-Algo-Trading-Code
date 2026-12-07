"""Shared atomic JSON file writer.

Several crash-durable files (the session state, the BTST overnight book) must
never be seen half-written.  This module holds the one routine they share so
the "write a sibling, then rename" recipe lives in exactly one place.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def write_json_atomic(target: Path, document: Mapping[str, Any], *, durable: bool) -> float:
    """Atomically publish one document. Returns the elapsed seconds.

    Writes a sibling ``.tmp`` then :func:`os.replace`s it over the target,
    so a reader can only ever see a complete file under normal operation.

    ``durable`` adds ``flush`` + ``fsync`` before the replace. Without it the
    rename can reach the disk before the data does, so a hard kill can publish
    a present-but-garbage file. Pass ``durable=True`` for anything that must
    survive a crash; ``False`` is for cheap, frequently re-derived files.
    """
    started_at = time.monotonic()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=False)
        if durable:
            handle.flush()
            os.fsync(handle.fileno())
    os.replace(tmp_path, target)
    return time.monotonic() - started_at
