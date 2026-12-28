"""The overfitting check: is the result real, or one lucky setting?

A strategy tuned on past prices can look good only because its numbers happened to fit
them. Two simple tests show it, and both come from the same small grid of runs:

- NEIGHBOURS. The strategy is run again with nearby settings. A real idea also works at
  EMA 8/20 and 12/30, not only at 10/25.
- TWO HALVES. Each setting also runs on the first and on the second half of the period
  alone. If the best setting of the first half is an ordinary one in the second, picking
  the best was luck.

The result is counts and ranks, never a verdict: no backtest can prove a strategy safe.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import product
from typing import Any

from backtest_files.expired_option_book import day_offset
from strategy_sandbox.candle_store import session_date
from strategy_sandbox.indicator_catalog import CATALOG
from strategy_sandbox.results_report import headline
from strategy_sandbox.rule_text import operand_text, plain
from strategy_sandbox.strategy_spec import STRIKE_BAND, SpecError, _operand, parse_strategy
from strategy_sandbox.trade_simulator import Simulation

#: Values tried per setting: two below, the current one, two above.
STEPS = (-2, -1, 0, 1, 2)
MAX_SETTINGS = 2
_UNIT_NAMES = {"points": "points", "percent": "%", "atr": "x ATR", "premium_percent": "% of premium"}

Path = tuple[str | int, ...]


@dataclass(frozen=True)
class Setting:
    """One number of a strategy that can be varied, wherever it appears."""

    key: str
    label: str
    value: float
    minimum: float
    maximum: float
    step: float
    #: Every place in the document that holds this number. EMA 10 usually appears in both
    #: the entry and the exit rule, and must change in both.
    paths: tuple[Path, ...]

    def neighbours(self) -> list[float]:
        """The values to try, about 20% apart, inside the allowed range and in order."""

        gap = max(self.step, round(abs(self.value) * 0.2 / self.step) * self.step)
        values = {round(self.value + n * gap, 6) for n in STEPS}
        return sorted(value for value in values if self.minimum <= value <= self.maximum)


def settings_of(document: dict[str, Any]) -> list[Setting]:
    """Every number worth varying in a valid strategy document, in reading order."""

    found: dict[str, Setting] = {}

    def add(key: str, label: str, value: float, limits: tuple[float, float, float], path: Path) -> None:
        """Note one number of the document. A number seen before under the same key gets one more
        place where it has to change.
        """

        known = found.get(key)
        paths = (*known.paths, path) if known else (path,)
        found[key] = Setting(key, label, value, *limits, paths)

    for side in ("long", "short"):
        for part in ("entry", "exit"):
            conditions = ((document.get(side) or {}).get(part) or {}).get("conditions", [])
            for number, condition in enumerate(conditions):
                for name, other in (("left", "right"), ("right", "left")):
                    operand = condition.get(name)
                    path: Path = (side, part, "conditions", number, name)
                    if not operand:
                        continue
                    if operand["kind"] == "indicator":
                        indicator = CATALOG[operand["id"]]
                        for param in indicator.params:
                            value = operand["params"][param.name]
                            add(
                                f"{indicator.id}.{param.name}={plain(value)}",
                                f"{indicator.label} {param.label.lower()} ({plain(value)})",
                                value,
                                (param.minimum, param.maximum, param.step),
                                (*path, "params", param.name),
                            )
                    elif operand["kind"] == "number" and operand["value"]:
                        beside = operand_text(_operand(condition[other], ""))
                        value = operand["value"]
                        add(
                            f"level:{beside}={plain(value)}",
                            f"Level for {beside} ({plain(value)})",
                            value,
                            (-1e7, 1e7, 1 if abs(value) >= 5 else 0.1),
                            (*path, "value"),
                        )
    for name, title in (("stop", "Stop"), ("target", "Target"), ("trail", "Trailing stop")):
        distance = document.get(name)
        if distance:
            add(
                name,
                f"{title} ({plain(distance['value'])} {_UNIT_NAMES[distance['unit']]})",
                distance["value"],
                (0.05, 10_000, 0.05),
                (name, "value"),
            )
    trade = document["trade"]
    if trade["kind"] == "option" and trade["pick"] == "premium":
        add(
            "premium",
            f"Option premium (₹{plain(trade['premium'])})",
            trade["premium"],
            (1, 5_000, 1),
            ("trade", "premium"),
        )
    elif trade["kind"] == "option":
        add(
            "steps",
            f"Strike distance ({trade['steps']})",
            trade["steps"],
            (-STRIKE_BAND, STRIKE_BAND, 1),
            ("trade", "steps"),
        )
    return list(found.values())


def _with(document: dict[str, Any], changes: Sequence[tuple[Setting, float]]) -> dict[str, Any]:
    """A copy of the document with some settings changed everywhere they appear."""

    changed = copy.deepcopy(document)
    for setting, value in changes:
        for path in setting.paths:
            place: Any = changed
            for step in path[:-1]:
                place = place[step]
            place[path[-1]] = value
    return changed


def _rank(values: Sequence[float | None], at: int) -> int | None:
    """1 for the highest value; equal values share a rank."""

    mine = values[at]
    return None if mine is None else 1 + sum(value is not None and value > mine for value in values)


def _halves(
    document: dict[str, Any], whole: Simulation, run: Callable[[dict[str, Any]], Simulation]
) -> tuple[date, dict[str, dict[str, Any]]]:
    """The strategy on each half of the period, as two runs that know nothing of each other.

    Sorting the trades of the whole run by their entry day would not do. A trade held
    overnight across the middle would give the first half a profit made with later prices,
    and lots grown in the first half would enlarge the second. So the first run closes what
    is open on its last day, and the second starts with nothing open and the first lot size.
    Indicators still see all earlier candles in both.
    """

    tape = whole.candles.tape
    first = tape.at_or_after(day_offset(whole.first_day), 0)
    last = tape.last_of_session(day_offset(whole.last_day))
    middle = int(tape.session[(first + last + 1) // 2])
    if middle == tape.session[first]:
        raise SpecError("This period is too short to split in two. Choose a longer one.")
    split = session_date(middle)
    return split, {
        "first": headline(run({**document, "end": str(session_date(middle - 1))})),
        "second": headline(run({**document, "start": str(split)})),
    }


def check(
    document: dict[str, Any],
    keys: Sequence[str],
    run: Callable[[dict[str, Any]], Simulation],
    progress: Callable[[int, int], None],
) -> dict[str, Any]:
    """Run the grid around one or two settings and describe what it shows.

    ``run`` simulates one strategy document. ``keys`` names the settings to vary.
    """

    known = {setting.key: setting for setting in settings_of(document)}
    chosen = [known[key] for key in keys if key in known]
    if not 1 <= len(chosen) <= MAX_SETTINGS or len(chosen) != len(keys):
        raise SpecError(f"Choose one or {MAX_SETTINGS} settings to vary.")
    axes = [setting.neighbours() for setting in chosen]
    grid = list(product(*axes))
    current = grid.index(tuple(round(setting.value, 6) for setting in chosen))

    cells: list[dict[str, Any]] = []
    split: date | None = None
    for done, values in enumerate(grid):
        progress(done, len(grid))
        try:
            changed = _with(document, list(zip(chosen, values, strict=True)))
            parse_strategy(changed)
        except SpecError as refused:
            cells.append({"values": values, "error": str(refused), "net": None, "first": None, "second": None})
            continue
        simulation = run(changed)
        split, halves = _halves(changed, simulation, run)
        whole = headline(simulation)
        cells.append(
            {
                "values": values,
                "error": None,
                **{name: whole[name] for name in ("net", "trades", "profit_factor", "max_drawdown")},
                **{
                    half: {
                        name: figures[name]
                        for name in ("net", "trades", "win_rate", "profit_factor", "max_drawdown", "points")
                    }
                    for half, figures in halves.items()
                },
            }
        )
    progress(len(grid), len(grid))

    def nets(half: str | None = None) -> list[float | None]:
        """Every cell's net profit, for the whole period or for one half. None where a setting was
        not allowed or nothing had a price.
        """

        return [(cell["net"] if half is None else (cell[half] or {}).get("net")) for cell in cells]

    first_nets, second_nets = nets("first"), nets("second")
    judged = [n for n, value in enumerate(first_nets) if value is not None]
    best_first = max(judged, key=lambda n: first_nets[n] or 0.0) if judged else None
    return {
        "settings": [
            {"key": s.key, "label": s.label, "value": s.value, "values": axis}
            for s, axis in zip(chosen, axes, strict=True)
        ],
        "cells": cells,
        "current": current,
        "tried": sum(value is not None for value in nets()),
        "profitable": sum(value is not None and value > 0 for value in nets()),
        "rank": _rank(nets(), current),
        "split": split and str(split),
        "best_first_half": None
        if best_first is None
        else {
            "values": cells[best_first]["values"],
            "net_first": first_nets[best_first],
            "net_second": second_nets[best_first],
            "rank_second": _rank(second_nets, best_first),
        },
    }
