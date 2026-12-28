"""Reads a strategy document (plain JSON from the page) into checked, frozen objects.

The page sends a strategy as data, never as code, so this file is the whole border: a
document either becomes a `StrategySpec` whose every number is known to be sensible, or
is refused with one plain sentence that says what to change. Nothing after it has to
check anything again.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from strategy_sandbox.candle_store import CANDLE_FILES, MARKET_CLOSE, MARKET_OPEN, TIMEFRAMES
from strategy_sandbox.indicator_catalog import CATALOG

VERSION = 1
#: The only index whose option history can be downloaded (docs/adr/0015).
OPTION_INSTRUMENT = "NIFTY"
#: The download holds this many strikes on each side of the money.
STRIKE_BAND = 10
PRICE_FIELDS = ("open", "high", "low", "close")
OPERATORS = ("above", "below", "crosses_above", "crosses_below", "rising", "falling")
#: These look at one value alone.
SINGLE_OPERATORS = ("rising", "falling")
UNITS = ("points", "percent", "atr", "premium_percent")
MAX_RULES = 8
MAX_AGO = 50
MAX_NAME = 60

_EXAMPLE_DIR = Path(__file__).resolve().parent / "examples"
#: Starter strategies, in the order the page lists them.
EXAMPLES = ("ema_cross", "supertrend_flip", "rsi_reversal", "opening_range_breakout")


class SpecError(ValueError):
    """The document cannot be tested. The message is one sentence for the user."""


@dataclass(frozen=True)
class Operand:
    """One side of a comparison: a price, an indicator line or a fixed number."""

    kind: str  # "price", "indicator" or "number"
    value: float = 0.0  # the number
    field: str = ""  # the price: open, high, low or close
    id: str = ""  # the indicator
    params: Mapping[str, float] | None = None
    line: str = ""
    ago: int = 0  # how many candles back


@dataclass(frozen=True)
class Condition:
    """``left op right``. ``right`` is None for rising and falling."""

    left: Operand
    op: str
    right: Operand | None


@dataclass(frozen=True)
class Block:
    """Several conditions, of which all or any must hold."""

    match: str  # "all" or "any"
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class Side:
    """When to open and close trades in one direction."""

    entry: Block
    exit: Block


@dataclass(frozen=True)
class Distance:
    """How far away a stop or target is."""

    unit: str
    value: float


@dataclass(frozen=True)
class OptionLeg:
    """Which weekly option stands in for the index."""

    action: str  # BUY or SELL
    pick: str  # "strike" or "premium"
    steps: int  # strikes out of the money (negative: in the money)
    premium: float  # rupees to aim for
    expiry_day: str  # "same" or "next": which contract to use on an expiry day


@dataclass(frozen=True)
class Hours:
    """When trades may open, and whether they stay open overnight. In minutes after midnight."""

    hold: str  # "intraday" or "overnight"
    first_entry: int
    last_entry: int
    square_off: int


@dataclass(frozen=True)
class Scaling:
    """Add a lot for every ``step`` rupees of booked profit."""

    step: float
    cut: bool  # also drop a lot for every step lost
    max_lots: int  # 0 means no limit


@dataclass(frozen=True)
class StrategySpec:
    """One checked strategy, ready to test."""

    name: str
    instrument: str
    timeframe: int
    start: date | None
    end: date | None
    option: OptionLeg | None
    long: Side | None
    short: Side | None
    stop: Distance | None
    target: Distance | None
    trail: Distance | None
    hours: Hours
    lot_size: int
    lots: int
    capital: float
    scaling: Scaling | None
    slippage_pct: float
    slippage_points: float
    brokerage: float


# ---------------------------------------------------------------------------
# Reading single values
# ---------------------------------------------------------------------------
def _section(value: Any, where: str, fields: Sequence[str]) -> Mapping[str, Any]:
    """A JSON object with exactly these fields allowed. ``where`` names it in a refusal."""

    if not isinstance(value, Mapping):
        raise SpecError(f"{where} is not readable.")
    unknown = sorted(set(map(str, value)) - set(fields))
    if unknown:
        raise SpecError(f"{where} has an unknown field: {', '.join(unknown)}.")
    return value


def _number(value: Any, label: str, low: float, high: float, *, whole: bool = False) -> float:
    """A number between ``low`` and ``high``. ``whole`` also refuses 10.5. ``label`` starts the
    refusal, so it should read like the field's name on the page.
    """

    try:
        usable = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # a whole number with hundreds of digits
        usable = False
    if not usable:
        raise SpecError(f"{label} must be a number.")
    if whole and value != int(value):
        raise SpecError(f"{label} must be a whole number.")
    if not low <= value <= high:
        raise SpecError(f"{label} must be between {low:,} and {high:,}.")
    return float(value)


def _choice(value: Any, label: str, options: Sequence[Any]) -> Any:
    """One of a few fixed values."""

    # `True` equals 1 in Python, so a boolean would pass for the 1-minute timeframe.
    if isinstance(value, bool) or value not in options:
        raise SpecError(f"{label} must be one of: {', '.join(map(str, options))}.")
    return value


def _date(value: Any, label: str) -> date | None:
    """A day written as 2026-01-05. Empty means no limit, so it gives None."""

    if value in ("", None):
        return None
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        raise SpecError(f"{label} is not a date (use YYYY-MM-DD).") from None


def _minute(value: Any, label: str) -> int:
    """A time of day as minutes after midnight, inside market hours. ``09:20`` gives 560."""

    match = re.fullmatch(r"(\d{2}):(\d{2})", value) if isinstance(value, str) else None
    if match is None or int(match[1]) > 23 or int(match[2]) > 59:
        raise SpecError(f"{label} must look like 09:20.")
    minute = int(match[1]) * 60 + int(match[2])
    if not MARKET_OPEN <= minute <= MARKET_CLOSE:
        raise SpecError(f"{label} must be between 09:15 and 15:30.")
    return minute


# ---------------------------------------------------------------------------
# Reading the parts
# ---------------------------------------------------------------------------
def _operand(value: Any, where: str) -> Operand:
    """One side of a comparison. ``where`` says which rule it belongs to, so that a refusal can be
    found on the page.
    """

    kind = value.get("kind") if isinstance(value, Mapping) else None
    if kind == "number":
        _section(value, where, ("kind", "value"))
        return Operand("number", value=_number(value.get("value"), f"{where}: the number", -10_000_000, 10_000_000))
    if kind not in ("price", "indicator"):
        raise SpecError(f"{where}: choose what to compare with.")
    ago = int(_number(value.get("ago", 0), f"{where}: candles ago", 0, MAX_AGO, whole=True))
    if kind == "price":
        _section(value, where, ("kind", "field", "ago"))
        return Operand("price", field=_choice(value.get("field"), f"{where}: price", PRICE_FIELDS), ago=ago)

    _section(value, where, ("kind", "id", "params", "line", "ago"))
    indicator = CATALOG.get(str(value.get("id")))
    if indicator is None:
        raise SpecError(f"{where}: unknown indicator {value.get('id')}.")
    names = [param.name for param in indicator.params]
    given = _section(value.get("params", {}), f"{where}: {indicator.label}", names)
    params = {
        param.name: _number(
            given.get(param.name),
            f"{where}: {indicator.label} {param.label}",
            param.minimum,
            param.maximum,
            whole=param.step == 1,
        )
        for param in indicator.params
    }
    line = value.get("line")
    if line not in dict(indicator.lines):
        raise SpecError(f"{where}: {indicator.label} has no line called {line}.")
    return Operand("indicator", id=indicator.id, params=params, line=str(line), ago=ago)


def _condition(value: Any, where: str) -> Condition:
    """One rule: two sides and how to compare them. Rising and falling have only a left side."""

    if not isinstance(value, Mapping):
        raise SpecError(f"{where} is not readable.")
    _section(value, where, ("left", "op", "right"))
    op = _choice(value.get("op"), f"{where}: comparison", OPERATORS)
    left = _operand(value.get("left"), where)
    right = None if op in SINGLE_OPERATORS else _operand(value.get("right"), where)
    if left.kind == "number" and (right is None or right.kind == "number"):
        raise SpecError(f"{where}: compares two fixed numbers.")
    return Condition(left, op, right)


def _block(value: Any, where: str) -> Block:
    """The entry or the exit rules of one side."""

    section = _section(value, where, ("match", "conditions"))
    conditions = section.get("conditions")
    if not isinstance(conditions, list) or len(conditions) > MAX_RULES:
        raise SpecError(f"{where} can have at most {MAX_RULES} rules.")
    return Block(
        match=_choice(section.get("match"), f"{where} match", ("all", "any")),
        conditions=tuple(_condition(item, f"{where} rule {n}") for n, item in enumerate(conditions, start=1)),
    )


def _side(value: Any, name: str) -> Side | None:
    """Long or short, or None when that side is switched off."""

    if value is None:
        return None
    section = _section(value, f"The {name} side", ("entry", "exit"))
    title = name.capitalize()
    return Side(entry=_block(section.get("entry"), f"{title} entry"), exit=_block(section.get("exit"), f"{title} exit"))


def _distance(value: Any, name: str, *, has_option: bool) -> Distance | None:
    """A stop, target or trailing stop, or None when it is switched off. A share of the premium
    needs a premium, so that unit is refused on index trades.
    """

    if value is None:
        return None
    section = _section(value, f"The {name}", ("unit", "value"))
    unit = _choice(section.get("unit"), f"The {name} unit", UNITS)
    if unit == "premium_percent" and not has_option:
        raise SpecError(f"A {name} in % of premium needs an option trade.")
    return Distance(unit, _number(section.get("value"), f"The {name}", 0.05, 10_000))


def _option(value: Any, instrument: str) -> OptionLeg | None:
    """Which option to trade, or None for the index itself."""

    section = _section(value, "The trade", ("kind", "action", "pick", "steps", "premium", "expiry_day"))
    if _choice(section.get("kind"), "The trade", ("index", "option")) == "index":
        return None
    if instrument != OPTION_INSTRUMENT:
        raise SpecError(f"There is no {instrument} option history, so {instrument} can only be tested on index points.")
    return OptionLeg(
        action=_choice(section.get("action"), "Option action", ("BUY", "SELL")),
        pick=_choice(section.get("pick"), "How to pick the option", ("strike", "premium")),
        steps=int(_number(section.get("steps"), "Strike distance", -STRIKE_BAND, STRIKE_BAND, whole=True)),
        premium=_number(section.get("premium"), "The premium to aim for", 1, 5_000),
        expiry_day=_choice(section.get("expiry_day"), "The contract on expiry day", ("same", "next")),
    )


def _hours(value: Any) -> Hours:
    """The trading hours. The two checks at the end refuse hours in which nothing could ever open
    or stay open.
    """

    section = _section(value, "The trading hours", ("hold", "first_entry", "last_entry", "square_off"))
    hours = Hours(
        hold=_choice(section.get("hold"), "Holding", ("intraday", "overnight")),
        first_entry=_minute(section.get("first_entry"), "The first entry time"),
        last_entry=_minute(section.get("last_entry"), "The last entry time"),
        square_off=_minute(section.get("square_off"), "The square-off time"),
    )
    if hours.first_entry > hours.last_entry:
        raise SpecError("The first entry time is after the last entry time.")
    if hours.hold == "intraday" and hours.last_entry >= hours.square_off:
        raise SpecError("The last entry time must be before the square-off time.")
    return hours


def _scaling(value: Any) -> Scaling | None:
    """How lots grow with profit, or None when they stay the same."""

    if value is None:
        return None
    section = _section(value, "Lot scaling", ("step", "cut", "max_lots"))
    return Scaling(
        step=_number(section.get("step"), "Profit per extra lot", 1_000, 1e8),
        cut=_choice_flag(section.get("cut")),
        max_lots=int(_number(section.get("max_lots"), "The most lots", 0, 1_000, whole=True)),
    )


def _choice_flag(value: Any) -> bool:
    """On or off. Anything else is refused, so that a text like "false" cannot count as on."""

    if not isinstance(value, bool):
        raise SpecError("Dropping lots after a loss must be on or off.")
    return value


_FIELDS = (
    "version",
    "name",
    "instrument",
    "timeframe",
    "start",
    "end",
    "trade",
    "long",
    "short",
    "stop",
    "target",
    "trail",
    "hours",
    "size",
    "costs",
)


def parse_strategy(document: Any) -> StrategySpec:
    """Check a strategy document and return it as a `StrategySpec`.

    Raises `SpecError`, whose message can be shown to the user as it is. The document
    itself is never changed.
    """

    top = _section(document, "The strategy", _FIELDS)
    if top.get("version") != VERSION:
        raise SpecError("This strategy was saved by a different version of the sandbox.")
    name = top.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SpecError("Give the strategy a name.")
    if len(name) > MAX_NAME:
        raise SpecError(f"The name can have at most {MAX_NAME} characters.")
    instrument = _choice(top.get("instrument"), "Index", tuple(CANDLE_FILES))
    start, end = _date(top.get("start"), "The start date"), _date(top.get("end"), "The end date")
    if start and end and start > end:
        raise SpecError("The start date is after the end date.")
    option = _option(top.get("trade"), instrument)
    long, short = _side(top.get("long"), "long"), _side(top.get("short"), "short")
    if not any(side and side.entry.conditions for side in (long, short)):
        raise SpecError("Add at least one entry rule.")
    size = _section(top.get("size"), "The size", ("lot_size", "lots", "capital", "scaling"))
    costs = _section(top.get("costs"), "The costs", ("slippage_pct", "slippage_points", "brokerage"))
    return StrategySpec(
        name=name.strip(),
        instrument=instrument,
        timeframe=_choice(top.get("timeframe"), "Candle size", TIMEFRAMES),
        start=start,
        end=end,
        option=option,
        long=long,
        short=short,
        stop=_distance(top.get("stop"), "stop", has_option=option is not None),
        target=_distance(top.get("target"), "target", has_option=option is not None),
        trail=_distance(top.get("trail"), "trailing stop", has_option=option is not None),
        hours=_hours(top.get("hours")),
        lot_size=int(_number(size.get("lot_size"), "Lot size", 1, 10_000, whole=True)),
        lots=int(_number(size.get("lots"), "Lots", 1, 1_000, whole=True)),
        capital=_number(size.get("capital"), "Capital", 1_000, 1e10),
        scaling=_scaling(size.get("scaling")),
        slippage_pct=_number(costs.get("slippage_pct"), "Slippage %", 0, 20),
        slippage_points=_number(costs.get("slippage_points"), "Slippage in points", 0, 100),
        brokerage=_number(costs.get("brokerage"), "Brokerage", 0, 1_000),
    )


def load_examples() -> list[dict[str, Any]]:
    """The starter strategies, as documents."""

    return [json.loads((_EXAMPLE_DIR / f"{name}.json").read_text(encoding="utf-8")) for name in EXAMPLES]
