"""Turns a finished run into the numbers and tables the page shows.

Everything here is plain arithmetic on the list of trades, returned as a JSON-ready
dictionary. A value that cannot be worked out (a profit factor without a losing trade, say)
is None, which the page shows as a dash. It is never replaced by 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from datetime import date
from typing import Any

import numpy as np

from strategy_sandbox.candle_store import session_date
from strategy_sandbox.rule_text import describe
from strategy_sandbox.trade_simulator import END, EXPIRY, LONG, RULE, SQUARE_OFF, STOP, TARGET, TRAIL, Simulation, Trade

REASONS = {
    RULE: "Exit rule",
    STOP: "Stop",
    TRAIL: "Trailing stop",
    TARGET: "Target",
    SQUARE_OFF: "Square-off",
    EXPIRY: "Option expiry",
    END: "End of test",
}
#: Fewer trades than this say very little about a strategy.
FEW_TRADES = 30
#: Fewer months than this make a yearly Sharpe ratio meaningless.
FEW_MONTHS = 6
#: The trade list sends at most this many rows to the page; every figure uses all of them.
MAX_ROWS = 20_000

TRADE_COLUMNS = (
    "n",
    "side",
    "lots",
    "entry_time",
    "exit_time",
    "entry_price",
    "exit_price",
    "points",
    "reason",
    "option",
    "entry_premium",
    "exit_premium",
    "costs",
    "net",
    "mark",
)


def _round(value: float | None, digits: int = 2) -> float | None:
    """Rounded for the page. A value that is missing or not a real number stays None."""

    return None if value is None or not math.isfinite(value) else round(float(value), digits)


def _ratio(top: float, bottom: float) -> float | None:
    """``top / bottom``, or None instead of dividing by zero."""

    return top / bottom if bottom else None


def _clock(simulation: Simulation, at: int) -> str:
    """A tape position as the day and time a person reads: ``2026-01-05 09:30``."""

    tape = simulation.candles.tape
    minute = int(tape.minute[at])
    return f"{session_date(tape.session[at])} {minute // 60:02d}:{minute % 60:02d}"


def _exit_day(simulation: Simulation, trade: Trade) -> date:
    """Profit is booked on the day a trade closes."""

    return session_date(simulation.candles.tape.session[trade.exit])


def profit_factor(values: np.ndarray) -> float | None:
    """Money won divided by money lost. None without a losing trade."""

    return _round(_ratio(float(values[values > 0].sum()), float(-values[values < 0].sum())))


def max_drawdown(values: np.ndarray) -> float:
    """The deepest fall of the running total from its best, starting from zero."""

    total = np.cumsum(values)
    return float((np.maximum.accumulate(np.maximum(total, 0.0)) - total).max()) if len(values) else 0.0


def _longest_run(flags: Iterable[bool]) -> int:
    """The most True values in a row, for winning and losing streaks."""

    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def _months_between(first: date, last: date) -> list[tuple[int, int]]:
    """Every (year, month) from the first day's to the last day's."""

    count = (last.year - first.year) * 12 + last.month - first.month + 1
    start = first.year * 12 + first.month - 1
    return [divmod(start + n, 12) for n in range(count)]


# ---------------------------------------------------------------------------
# The parts of the report
# ---------------------------------------------------------------------------
def headline(simulation: Simulation, trades: Sequence[Trade] | None = None) -> dict[str, Any]:
    """The figures that sum a run up. ``trades`` limits them to a part of the run."""

    trades = simulation.trades if trades is None else trades
    priced = [trade for trade in trades if trade.money]
    net = np.array([trade.money.net for trade in priced if trade.money])
    points = np.array([trade.points for trade in trades])
    wins, losses = net[net > 0], net[net < 0]
    drawdown = max_drawdown(net)
    total = float(net.sum())
    figures: dict[str, Any] = {
        "trades": len(trades),
        "priced": len(priced),
        "net": _round(total) if priced else None,
        "return_pct": _round(100 * total / simulation.spec.capital) if priced else None,
        "win_rate": _round(100 * len(wins) / len(net)) if priced else None,
        "profit_factor": profit_factor(net),
        "max_drawdown": _round(drawdown) if priced else None,
        "net_per_drawdown": _round(_ratio(total, drawdown)),
        "avg_trade": _round(float(net.mean())) if priced else None,
        "avg_win": _round(float(wins.mean())) if len(wins) else None,
        "avg_loss": _round(float(losses.mean())) if len(losses) else None,
        "best_trade": _round(float(net.max())) if priced else None,
        "worst_trade": _round(float(net.min())) if priced else None,
        "win_streak": _longest_run(net > 0),
        "loss_streak": _longest_run(net < 0),
        "points": _round(float(points.sum())) if len(points) else None,
        "points_factor": profit_factor(points),
        "avg_minutes": _round(float(np.mean([trade.exit - trade.entry for trade in trades])), 0)
        if len(trades)
        else None,
        "most_lots": max((trade.lots for trade in trades), default=0),
    }
    return figures


def _charges(simulation: Simulation) -> dict[str, float]:
    """What all priced trades earned before costs, each kind of cost, and what was left."""

    money = [trade.money for trade in simulation.trades if trade.money]
    parts = {
        name: float(sum(getattr(item, name) for item in money))
        for name in ("gross", "slippage", "brokerage", "taxes", "net")
    }
    return {name: round(value, 2) for name, value in parts.items()}


def _curve(simulation: Simulation) -> list[dict[str, Any]]:
    """The account day by day: total profit, how far below its best, and index points."""

    by_day: dict[date, list[float]] = {}
    for trade in simulation.trades:
        day = by_day.setdefault(_exit_day(simulation, trade), [0.0, 0.0])
        day[0] += trade.money.net if trade.money else 0.0
        day[1] += trade.points
    total = points = best = 0.0
    curve = [{"time": str(simulation.first_day), "net": 0.0, "drawdown": 0.0, "points": 0.0}]
    for when in sorted(by_day):
        total += by_day[when][0]
        points += by_day[when][1]
        best = max(best, total)
        row = {
            "time": str(when),
            "net": round(total, 2),
            "drawdown": round(total - best, 2),
            "points": round(points, 2),
        }
        if row["time"] == curve[-1]["time"]:
            curve[-1] = row
        else:
            curve.append(row)
    return curve


def _drawdown_spell(curve: Sequence[dict[str, Any]], last_day: date) -> dict[str, Any] | None:
    """The longest time the account spent below its best, and whether it got back."""

    longest: dict[str, Any] | None = None
    peak = curve[0]["time"]
    for row in [*curve, {"time": str(last_day), "drawdown": None}]:
        if row["drawdown"] is not None and row["drawdown"] < 0:
            continue
        days = (date.fromisoformat(row["time"]) - date.fromisoformat(peak)).days
        below = any(point["drawdown"] < 0 for point in curve if peak <= point["time"] < row["time"])
        if below and (longest is None or days > longest["days"]):
            longest = {"days": days, "from": peak, "to": row["time"], "recovered": row["drawdown"] is not None}
        peak = row["time"]
    return longest


def _monthly(simulation: Simulation) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The year-by-month table, and two figures that come from whole months."""

    booked: dict[tuple[int, int], float] = {}
    yearly: dict[int, list[float]] = {}
    for trade in sorted((t for t in simulation.trades if t.money), key=lambda t: t.exit):
        assert trade.money is not None
        day = _exit_day(simulation, trade)
        key = (day.year, day.month - 1)
        booked[key] = booked.get(key, 0.0) + trade.money.net
        yearly.setdefault(day.year, []).append(trade.money.net)
    months = _months_between(simulation.first_day, simulation.last_day)
    table = [
        {
            "year": year,
            # None marks a month without a closed trade, which is not the same as a zero.
            "months": [_round(booked.get((year, month))) for month in range(12)],
            "total": _round(sum(yearly.get(year, []))),
            "max_drawdown": _round(max_drawdown(np.array(yearly.get(year, [])))),
        }
        for year in sorted({year for year, _month in months})
    ]
    values = np.array([booked.get(month, 0.0) for month in months])
    spread = float(values.std(ddof=1)) if len(values) >= FEW_MONTHS else 0.0
    figures = {
        "avg_month": _round(float(values.mean())) if booked else None,
        # Steady profit scores high, the same profit in jumps scores low. Months without a
        # trade count as zero, because the money was waiting then too.
        "sharpe": _round(float(values.mean()) / spread * math.sqrt(12)) if spread > 0 else None,
        "losing_months": int((values < 0).sum()),
        "months": len(months),
    }
    return table, figures


def _group(
    simulation: Simulation, key: Callable[[Trade], Hashable], label: Callable[[Any], str]
) -> list[dict[str, Any]]:
    """The same few figures for each group of trades: per year, per direction, per way of closing.

    ``key`` puts a trade into its group and ``label`` turns that key into the text of the row.
    """

    groups: dict[Hashable, list[Trade]] = {}
    for trade in simulation.trades:
        groups.setdefault(key(trade), []).append(trade)
    wanted = ("trades", "net", "win_rate", "profit_factor", "points")
    rows = []
    for value in sorted(groups, key=str):
        figures = headline(simulation, groups[value])
        rows.append({"label": label(value), **{name: figures[name] for name in wanted}})
    return rows


def _option_name(trade: Trade) -> str | None:
    """``25250 CE 24 Dec 2026``, or None for a trade on the index itself."""

    if trade.contract is None:
        return None
    return f"{trade.contract.strike} {trade.contract.right} {trade.contract.expiry:%d %b %Y}"


def _trade_rows(simulation: Simulation) -> list[list[Any]]:
    """The newest trades, one list per row in the order of `TRADE_COLUMNS`."""

    rows = []
    trades = simulation.trades
    for n, trade in enumerate(trades[-MAX_ROWS:], start=max(1, len(trades) - MAX_ROWS + 1)):
        money = trade.money
        mark = "unpriced" if money is None else "estimated" if trade.estimated else "stale" if trade.stale else ""
        rows.append(
            [
                n,
                "Long" if trade.side == LONG else "Short",
                trade.lots,
                _clock(simulation, trade.entry),
                _clock(simulation, trade.exit),
                _round(trade.entry_price),
                _round(trade.exit_price),
                _round(trade.points),
                REASONS[trade.reason],
                _option_name(trade),
                _round(trade.entry_premium),
                _round(trade.exit_premium),
                _round(money.slippage + money.brokerage + money.taxes) if money else None,
                _round(money.net) if money else None,
                mark,
            ]
        )
    return rows


def _plural(count: int, one: str, many: str) -> str:
    """``1 trade`` or ``1,234 trades``."""

    return f"{count:,} {one if count == 1 else many}"


def notes(simulation: Simulation) -> list[str]:
    """What the user should know before believing the numbers."""

    spec, counts, trades = simulation.spec, simulation.notes, len(simulation.trades)
    found = []
    if trades == 0:
        found.append("No trades: the entry rules never held inside the dates and trading hours.")
    elif trades < FEW_TRADES:
        found.append(f"Only {_plural(trades, 'trade', 'trades')}. That is too few to judge a strategy by.")
    if spec.start and spec.start < simulation.first_day:
        found.append(f"The candles start on {simulation.first_day:%d %b %Y}, so the test does too.")
    if spec.end and spec.end > simulation.last_day:
        found.append(f"The candles end on {simulation.last_day:%d %b %Y}, so the test does too.")
    if counts.get("unpriced"):
        found.append(
            f"{_plural(counts['unpriced'], 'trade', 'trades')} had no option price: counted in index points, "
            "not in rupees."
        )
    if counts.get("estimated"):
        found.append(
            f"{_plural(counts['estimated'], 'option exit is an estimate', 'option exits are estimates')}: the index "
            "had moved more than 500 points, and the history holds no price for that strike."
        )
    if counts.get("stale"):
        found.append(f"{_plural(counts['stale'], 'trade', 'trades')} used an option price from an earlier minute.")
    if counts.get("both_sides"):
        found.append(
            f"On {_plural(counts['both_sides'], 'candle', 'candles')} both sides wanted to open, so neither did."
        )
    special = [day for day in simulation.candles.short_sessions if simulation.first_day <= day <= simulation.last_day]
    if special:
        found.append("Short special sessions were not traded: " + ", ".join(f"{day:%d %b %Y}" for day in special) + ".")
    if spec.option and spec.option.action == "SELL":
        found.append("Selling options needs margin, which is not modelled here.")
    if trades > MAX_ROWS:
        found.append(f"The trade list shows the newest {MAX_ROWS:,} trades. Every other figure uses all of them.")
    return found


def build_report(simulation: Simulation) -> dict[str, Any]:
    """The whole report for one run."""

    table, monthly_figures = _monthly(simulation)
    curve = _curve(simulation)
    side_names = {LONG: "Long", -LONG: "Short"}
    return {
        "name": simulation.spec.name,
        "rules": describe(simulation.spec),
        "period": {"first": str(simulation.first_day), "last": str(simulation.last_day)},
        "unit": "option" if simulation.spec.option else "index",
        "capital": simulation.spec.capital,
        "headline": {
            **headline(simulation),
            **monthly_figures,
            "drawdown_spell": _drawdown_spell(curve, simulation.last_day),
        },
        "charges": _charges(simulation),
        "curve": curve,
        "monthly": table,
        "groups": {
            "year": _group(simulation, lambda trade: _exit_day(simulation, trade).year, str),
            "side": _group(simulation, lambda trade: trade.side, lambda side: side_names[side]),
            "reason": _group(simulation, lambda trade: trade.reason, lambda reason: REASONS[reason]),
        },
        "trades": {"columns": list(TRADE_COLUMNS), "rows": _trade_rows(simulation)},
        "notes": notes(simulation),
    }
