"""The file that remembers swing positions for days or weeks (pure, no broker).

The EMA Swing strategy stays in a trade until its rules say otherwise, which can take
many nights. The runner, however, is stopped every evening and started again every
morning. Everything a trade needs to continue is therefore kept in one small JSON
file: what is open, at which price it was entered, and its fixed stop and target.

How this differs from BTST's ``overnight_book.py``
--------------------------------------------------
BTST sells everything the next morning, so its file holds option legs, and it throws
paper legs away once they are more than a day old. A swing trade is a FUTURE, it is
long or short, and it must never be forgotten because of its age. Mixing the two
would also mean changing a file that guards real money, so they stay separate.

What is the same, on purpose
----------------------------
- Writing is crash-safe (``atomic_json.py``): a power cut leaves the old file or the
  new one, never half of one.
- Reading is all or nothing. If the file is damaged, or one position has a missing or
  impossible value, nothing is loaded, the file is left alone for a human to look at,
  and the caller must not overwrite it. Loading "the good half" could silently lose a
  position.

This version is for PAPER positions only. A file that claims anything else is refused,
because nothing here compares positions with a broker account.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Sibling modules are imported by bare name, so this file works the same when the
# runner imports it as ``dependencies.swing_book`` and when a test imports it directly.
_DEPENDENCIES_DIR = Path(__file__).resolve().parent
if str(_DEPENDENCIES_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPENDENCIES_DIR))

from atomic_json import write_json_atomic  # noqa: E402

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MODE = "PAPER"
_IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class SwingPosition:
    """One open future and everything needed to manage it after a restart.

    Two prices are saved for the entry because they do different jobs. The stop and
    target were worked out on the index or share (``entry_underlying``), while profit
    and loss comes from the future we actually hold (``entry_fill``).
    """

    instrument: str  # "NIFTY", "RELIANCE", ...; one position each, so also the key
    direction: str  # "LONG" or "SHORT"
    contract_symbol: str
    contract_security_id: int
    contract_segment: str
    contract_expiry: date
    lot_size: int
    quantity: int  # always positive; ``direction`` says which way
    entry_fill: float
    entry_underlying: float
    stop: float
    target: float
    entry_time: datetime


@dataclass(frozen=True)
class SwingBookLoad:
    """What the file said. ``readable=False`` means: trust nothing and do not overwrite."""

    positions: tuple[SwingPosition, ...] = ()
    # instrument -> START of the newest 15-minute candle already decided on. Without it
    # a restart would judge the same candle twice, and could reopen a trade that the
    # stop closed minutes before.
    decided: Mapping[str, datetime] = field(default_factory=dict)
    readable: bool = True


class _BadBook(ValueError):
    """Internal: the content is not a valid swing book. The text names the field."""


def _decode(kind: str, name: str, value: Any) -> Any:
    """Turn one JSON value back into its real type, or raise `_BadBook`.

    ``bool`` is refused for numbers because Python counts True as 1, and a quantity of
    "true" is certainly damage, not a quantity.
    """

    try:
        if kind == "str" and isinstance(value, str) and value:
            return value
        if kind == "int" and isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        if kind == "float" and isinstance(value, int | float) and not isinstance(value, bool):
            number = float(value)
            # No price in this file can be zero, negative, NaN or infinite.
            if math.isfinite(number) and number > 0:
                return number
        if kind == "datetime" and isinstance(value, str):
            return datetime.fromisoformat(value)
        if kind == "date" and isinstance(value, str):
            return date.fromisoformat(value)
    except ValueError:
        pass
    raise _BadBook(name)


def _decode_position(raw: Any) -> SwingPosition:
    """Build one position, checking every field and how the prices relate."""

    if not isinstance(raw, dict):
        raise _BadBook("position")
    # With ``from __future__ import annotations`` a field's type is its plain text,
    # for example "float", which is exactly what `_decode` needs.
    position = SwingPosition(**{f.name: _decode(str(f.type), f.name, raw.get(f.name)) for f in fields(SwingPosition)})
    if position.direction not in ("LONG", "SHORT"):
        raise _BadBook("direction")
    # A long risks the price falling to its stop and hopes for the target above it;
    # a short the reverse. Any other order would close the trade at once or never.
    levels = (position.stop, position.entry_underlying, position.target)
    if list(levels) != sorted(levels, reverse=position.direction == "SHORT") or len(set(levels)) != 3:
        raise _BadBook("stop/target")
    return position


def load_swing_book(path: Path) -> SwingBookLoad:
    """Read the book. A missing file is an empty book; a damaged one is unreadable."""

    if not path.exists():
        return SwingBookLoad()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
            raise _BadBook("schema_version")
        if document.get("mode") != MODE:
            raise _BadBook("mode")
        raw_positions, raw_decided = document.get("positions"), document.get("decided")
        if not isinstance(raw_positions, list) or not isinstance(raw_decided, dict):
            raise _BadBook("positions/decided")
        positions = tuple(_decode_position(raw) for raw in raw_positions)
        if len({position.instrument for position in positions}) != len(positions):
            raise _BadBook("instrument")  # two positions in one instrument
        decided = {str(name): _decode("datetime", "decided", value) for name, value in raw_decided.items()}
    except (OSError, ValueError, RecursionError) as exc:  # ValueError covers bad JSON and _BadBook
        log.error("Swing book %s is unreadable (%s: %s); left untouched.", path, type(exc).__name__, exc)
        return SwingBookLoad(readable=False)
    return SwingBookLoad(positions, decided)


def save_swing_book(path: Path, positions: Sequence[SwingPosition], decided: Mapping[str, datetime]) -> None:
    """Replace the book with exactly these positions. Returns only once it is on disk.

    The previous version is kept beside it as ``<name>.previous.json``, so a mistake in
    the newest write can still be looked up. Raises OSError when the disk refuses; the
    caller decides what an unsaved position means.
    """

    document = {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "saved_at": datetime.now(_IST).isoformat(),
        "positions": [_encode(asdict(position)) for position in positions],
        "decided": _encode(dict(decided)),
    }
    if path.exists():
        # A copy, never a move: the real file must exist at every moment, because a
        # missing book reads as "nothing is open".
        shutil.copyfile(path, path.with_name(f"{path.stem}.previous{path.suffix}"))
    write_json_atomic(path, document, durable=True)


def _encode(values: Mapping[str, Any]) -> dict[str, Any]:
    """JSON has no dates, so write them as text (``datetime`` is a kind of ``date``)."""

    return {name: value.isoformat() if isinstance(value, date) else value for name, value in values.items()}
