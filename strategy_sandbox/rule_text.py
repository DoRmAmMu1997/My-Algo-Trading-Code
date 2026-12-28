"""Says in plain English what a strategy will do, so the user can see what was tested."""

from __future__ import annotations

from datetime import date

from strategy_sandbox.indicator_catalog import CATALOG
from strategy_sandbox.strategy_spec import Block, Condition, Distance, Operand, OptionLeg, StrategySpec

_VERBS = {
    "above": "is above",
    "below": "is below",
    "crosses_above": "crosses above",
    "crosses_below": "crosses below",
    "rising": "is rising",
    "falling": "is falling",
}


def rupees(value: float) -> str:
    """₹1,00,000: whole rupees with Indian digit grouping."""

    digits = f"{abs(round(value)):d}"
    head, tail = digits[:-3], digits[-3:]
    while head:
        head, tail = head[:-2], f"{head[-2:]},{tail}"
    return f"{'-' if value < 0 else ''}₹{tail}"


def plain(value: float) -> str:
    """2.0 -> 2, 2.50 -> 2.5"""

    return f"{value:,.10g}"


def operand_text(operand: Operand) -> str:
    """``EMA(20) 2 candles ago``, ``Close`` or ``70``."""

    if operand.kind == "number":
        return plain(operand.value)
    if operand.kind == "price":
        text = operand.field.capitalize()
    else:
        indicator = CATALOG[operand.id]
        settings = ", ".join(plain(value) for value in (operand.params or {}).values())
        text = f"{indicator.label}({settings})" if settings else indicator.label
        if len(indicator.lines) > 1:
            text = f"{text} {dict(indicator.lines)[operand.line]}"
    if operand.ago:
        text += f" {operand.ago} candle{'s' if operand.ago > 1 else ''} ago"
    return text


def _condition_text(condition: Condition) -> str:
    """``EMA(10) crosses above EMA(25)``"""

    words = [operand_text(condition.left), _VERBS[condition.op]]
    if condition.right is not None:
        words.append(operand_text(condition.right))
    return " ".join(words)


def _block_text(block: Block) -> str:
    """All rules of a block joined by "and" or "or"."""

    joiner = " and " if block.match == "all" else " or "
    return joiner.join(_condition_text(condition) for condition in block.conditions)


def _date_text(value: date) -> str:
    """``5 Jan 2026``, without the leading zero."""

    return f"{value.day} {value:%b %Y}"


def _option_text(leg: OptionLeg, direction: str) -> str:
    """Which contract a trade uses, for example ``buy the weekly CE priced nearest ₹100``.

    A long trade gains when the index rises, which is a bought call or a sold put. A short trade
    is the reverse.
    """

    bullish = direction == "long"
    right = "CE" if bullish == (leg.action == "BUY") else "PE"
    if leg.pick == "premium":
        which = f"priced nearest {rupees(leg.premium)}"
    elif leg.steps == 0:
        which = "at the money"
    else:
        count = abs(leg.steps)
        which = f"{count} strike{'s' if count > 1 else ''} {'out of' if leg.steps > 0 else 'in'} the money"
    return f"{leg.action.lower()} the weekly {right} {which}"


def _distance_text(name: str, distance: Distance) -> str:
    """``Stop: 50 index points.``"""

    value = plain(distance.value)
    return (
        name
        + ": "
        + {
            "points": f"{value} index points",
            "percent": f"{value}% of the index",
            "atr": f"{value} x ATR(14)",
            "premium_percent": f"{value}% of the option premium",
        }[distance.unit]
        + "."
    )


def _clock(minute: int) -> str:
    """Minutes after midnight as ``09:20``."""

    return f"{minute // 60:02d}:{minute % 60:02d}"


def _hours_text(spec: StrategySpec) -> str:
    """When trades open, and when they have to close at the latest."""

    hours = spec.hours
    window = f"Enter from {_clock(hours.first_entry)} to {_clock(hours.last_entry)}"
    if hours.hold == "intraday":
        text = f"{window}. Close everything at {_clock(hours.square_off)}."
    else:
        text = f"{window} and hold overnight."
        if spec.option:
            text += " Options close by 15:15 on expiry day"
            text += "." if spec.option.expiry_day == "same" else "; on that day, new trades use next week's contract."
            return text
    if spec.option and spec.option.expiry_day == "next":
        text += " On expiry day, new trades use next week's contract."
    return text


def _size_text(spec: StrategySpec) -> str:
    """How many lots, and how the number changes with profit."""

    text = f"{spec.lots} lot{'s' if spec.lots > 1 else ''} of {spec.lot_size}."
    if spec.scaling:
        step = rupees(spec.scaling.step)
        text += f" Add a lot for every {step} of booked profit"
        text += f", and drop one for every {step} lost." if spec.scaling.cut else "."
        if spec.scaling.max_lots:
            text += f" At most {spec.scaling.max_lots} lots."
    return text


def _cost_text(spec: StrategySpec) -> str:
    """What every trade pays. For the index it also says what is left out, because no future is
    simulated.
    """

    brokerage = f"{rupees(spec.brokerage)} per order"
    if spec.option:
        return f"Costs: {plain(spec.slippage_pct)}% slippage each side, {brokerage}, exchange charges and taxes."
    points = f"{plain(spec.slippage_points)} point{'' if spec.slippage_points == 1 else 's'}"
    return f"Costs: {points} slippage each side, {brokerage}. Futures taxes and rollover are not included."


def describe(spec: StrategySpec) -> list[str]:
    """The whole strategy, one sentence or two per line."""

    first = _date_text(spec.start) if spec.start else "the first candle"
    last = _date_text(spec.end) if spec.end else "the last candle"
    period = f"{first} to {last}" if spec.start or spec.end else "all available dates"
    lines = [f"{spec.instrument}, {spec.timeframe}-minute candles, {period}."]
    for direction, side in (("long", spec.long), ("short", spec.short)):
        if side and side.entry.conditions:
            trade = _option_text(spec.option, direction) if spec.option else "trade the index itself"
            lines.append(f"Go {direction} when {_block_text(side.entry)}: {trade}.")
            if side.exit.conditions:
                lines.append(f"Leave a {direction} when {_block_text(side.exit)}.")
    distances = (("Stop", spec.stop), ("Target", spec.target), ("Trailing stop", spec.trail))
    if any(distance for _name, distance in distances):
        lines.append(" ".join(_distance_text(name, distance) for name, distance in distances if distance))
    lines += [_hours_text(spec), _size_text(spec), _cost_text(spec)]
    return lines
