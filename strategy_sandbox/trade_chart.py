"""One trade's chart: the candles around it, the strategy's own indicators, and the option.

The indicator values are the very numbers the backtest decided on, not a redrawing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from backtest_files.expired_option_book import EPOCH
from strategy_sandbox.candle_store import MARKET_OPEN
from strategy_sandbox.indicator_catalog import CATALOG, compute
from strategy_sandbox.premium_store import PremiumStore
from strategy_sandbox.rule_text import operand_text
from strategy_sandbox.strategy_spec import Operand
from strategy_sandbox.trade_simulator import LONG, Simulation

BARS_BEFORE, BARS_AFTER = 60, 30
#: A trade held for months would otherwise send a chart nobody can read.
MAX_BARS = 1_500
_UNIX_EPOCH = 719_163  # date(1970, 1, 1).toordinal()


def _seconds(session: np.ndarray, minute: np.ndarray) -> list[int]:
    """Chart time. Market time is labelled UTC, because the chart library shows UTC."""

    return ((session + EPOCH - _UNIX_EPOCH) * 86_400 + minute * 60).astype(int).tolist()


def _values(values: np.ndarray) -> list[float | None]:
    """One number per candle, with None where the indicator is still warming up. The page leaves a
    gap there.
    """

    return [round(float(value), 4) if np.isfinite(value) else None for value in values]


def _candles(times: list[int], *prices: np.ndarray) -> list[dict[str, float]]:
    """Candles in the form the chart library takes. ``prices`` are four arrays: open, high, low and
    close.
    """

    names = ("open", "high", "low", "close")
    return [
        dict(zip(("time", *names), (time, *map(float, row)), strict=True))
        for time, row in zip(times, np.column_stack(prices).round(2), strict=True)
    ]


@dataclass
class _Line:
    """One indicator line from the rules, and the fixed numbers it is compared with."""

    operand: Operand
    levels: list[float] = field(default_factory=list)


def _lines_used(simulation: Simulation) -> list[_Line]:
    """Each different indicator line in the rules, once."""

    used: dict[tuple, _Line] = {}
    for side in (simulation.spec.long, simulation.spec.short):
        for block in (side.entry, side.exit) if side else ():
            for condition in block.conditions:
                for operand, other in ((condition.left, condition.right), (condition.right, condition.left)):
                    if operand is None or operand.kind != "indicator":
                        continue
                    settings = tuple(sorted((operand.params or {}).items()))
                    line = used.setdefault((operand.id, settings, operand.line), _Line(replace(operand, ago=0)))
                    if other and other.kind == "number" and other.value not in line.levels:
                        line.levels.append(other.value)
    return list(used.values())


def trade_chart(simulation: Simulation, number: int, premiums: PremiumStore | None) -> dict[str, Any] | None:
    """Everything the page needs to draw trade ``number`` (counted from 1), or None."""

    if not 1 <= number <= len(simulation.trades):
        return None
    trade = simulation.trades[number - 1]
    tape, bars = simulation.candles.tape, simulation.candles.bars(simulation.spec.timeframe)
    # The bar that CONTAINS a minute is the last one starting at or before it.
    starts = bars.session * 2048 + (bars.frame["timestamp"].dt.hour * 60 + bars.frame["timestamp"].dt.minute).to_numpy()
    entry_bar, exit_bar = (
        max(0, int(np.searchsorted(starts, tape.key[at], side="right")) - 1) for at in (trade.entry, trade.exit)
    )
    first = max(0, entry_bar - BARS_BEFORE)
    last = min(len(starts), exit_bar + BARS_AFTER + 1, first + MAX_BARS)
    window = slice(first, last)
    times = _seconds(bars.session[window], starts[window] % 2048)
    frame = bars.frame.iloc[window]

    lines = []
    for line in _lines_used(simulation):
        operand = line.operand
        values = compute(bars, operand.id, operand.params or {})[operand.line][window]
        # Lines of one indicator share a pane (%K and %D). None means the candles' own pane.
        settings = ",".join(map(str, (operand.params or {}).values()))
        pane = f"{operand.id}({settings})" if CATALOG[operand.id].own_pane else None
        lines.append({"label": operand_text(operand), "pane": pane, "levels": line.levels, "values": _values(values)})

    chart: dict[str, Any] = {
        "number": number,
        "timeframe": simulation.spec.timeframe,
        "candles": _candles(times, *(frame[name].to_numpy() for name in ("open", "high", "low", "close"))),
        "lines": lines,
        "entry": {"time": times[entry_bar - first], "price": round(trade.entry_price, 2), "long": trade.side == LONG},
        "exit": None if exit_bar >= last else {"time": times[exit_bar - first], "price": round(trade.exit_price, 2)},
        "option": None,
    }
    if trade.contract and premiums:
        chart["option"] = _option_chart(simulation, number, premiums)
    return chart


def _option_chart(simulation: Simulation, number: int, premiums: PremiumStore) -> dict[str, Any] | None:
    """The option's own candles from the entry day's open to the exit, in the same bar size."""

    trade, tape, size = simulation.trades[number - 1], simulation.candles.tape, simulation.spec.timeframe
    assert trade.contract is not None
    span = premiums.span(
        trade.contract,
        (int(tape.session[trade.entry]), 0),
        (int(tape.session[trade.exit]), int(tape.minute[trade.exit]) + 1),
    )
    if not len(span.minute):
        return None
    slot = (span.minute - MARKET_OPEN) // size
    starts = np.flatnonzero(np.r_[True, (np.diff(span.session) != 0) | (np.diff(slot) != 0)])[-MAX_BARS:]
    ends = np.r_[starts[1:], len(slot)] - 1
    times = _seconds(span.session[starts], MARKET_OPEN + slot[starts] * size)
    return {
        "action": simulation.spec.option.action if simulation.spec.option else "",
        "candles": _candles(
            times,
            span.open[starts],
            np.maximum.reduceat(span.high, starts),
            np.minimum.reduceat(span.low, starts),
            span.close[ends],
        ),
        "entry": {"price": trade.entry_premium},
        "exit": {"price": trade.exit_premium, "estimated": trade.estimated},
    }
