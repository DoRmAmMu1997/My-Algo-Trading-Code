"""Tests for the figures and tables of a finished run, against sums done by hand."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from strategy_sandbox.candle_store import IndexCandles
from strategy_sandbox.results_report import TRADE_COLUMNS, build_report
from strategy_sandbox.strategy_spec import parse_strategy
from strategy_sandbox.trade_simulator import LONG, SHORT, Money, Simulation, Trade
from tests.strategy_sandbox.sandbox_support import OPTION, cross_strategy

DAYS = pd.date_range("2025-11-03", "2026-02-27", freq="B")


@pytest.fixture(scope="module")
def candles():
    """Four months of sessions with one price, so only the trades below matter."""

    stamps = [stamp for day in DAYS for stamp in pd.date_range(f"{day.date()} 09:15", periods=375, freq="min")]
    return IndexCandles(pd.DataFrame({"timestamp": stamps, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}))


def trade_on(day, net, *, points=1.0, side=LONG, reason="EXIT_RULE", lots=1, **changes):
    """A finished trade on a day, with exactly this net result."""

    entry = list(DAYS.strftime("%Y-%m-%d")).index(day) * 375 + 10
    money = None if net is None else Money(net + 100, 60, 30, 10)
    trade = Trade(side, lots, entry, entry + 20, 100.0, 100.0 + points * side, reason, money=money)
    for name, value in changes.items():
        setattr(trade, name, value)
    return trade


def report(candles, trades, notes=None, **changes):
    """The whole report for a list of made-up trades."""

    spec = parse_strategy(cross_strategy(**changes))
    return build_report(Simulation(spec, trades, candles, candles.first_day, candles.last_day, notes or {}))


@pytest.fixture(scope="module")
def sample(candles):
    """A few trades with results that can be added up by hand."""

    return report(
        candles,
        [
            trade_on("2025-11-04", 1_000, points=20),
            trade_on("2025-11-20", -400, points=-5, side=SHORT, reason="STOP"),
            trade_on("2025-12-15", -300, points=-3),
            trade_on("2026-01-05", 200, points=8, lots=2),
            trade_on("2026-02-10", None, points=2),
        ],
    )


def test_the_headline_figures(sample):
    """Every figure at the top of the page, against numbers worked out by hand."""

    head = sample["headline"]
    assert (head["trades"], head["priced"], head["net"], head["points"]) == (5, 4, 500, 22)
    assert (head["win_rate"], head["profit_factor"]) == (50, round(1200 / 700, 2))
    assert (head["avg_trade"], head["avg_win"], head["avg_loss"]) == (125, 600, -350)
    assert (head["best_trade"], head["worst_trade"], head["return_pct"]) == (1000, -400, 0.5)
    assert (head["win_streak"], head["loss_streak"], head["most_lots"], head["avg_minutes"]) == (1, 2, 2, 20)
    assert head["max_drawdown"] == 700
    assert head["net_per_drawdown"] == round(500 / 700, 2)


def test_the_longest_spell_below_the_best_so_far(sample):
    """The best came on 4 November and was never reached again."""

    assert sample["headline"]["drawdown_spell"] == {
        "days": 115,
        "from": "2025-11-04",
        "to": "2026-02-27",
        "recovered": False,
    }


def test_losing_from_the_first_trade_counts_as_drawdown(candles):
    """The account starts at zero, so the fall is measured from there and not from the first loss."""

    head = report(candles, [trade_on("2025-11-04", -100), trade_on("2025-11-10", -50)])["headline"]
    assert head["max_drawdown"] == 150


def test_a_recovered_spell_ends_on_the_day_of_the_new_best(candles):
    """Being below the best ends when a new best is made, not when the loss is half made up."""

    head = report(candles, [trade_on("2025-11-04", 100), trade_on("2025-11-10", -50), trade_on("2025-11-14", 80)])[
        "headline"
    ]
    assert head["drawdown_spell"] == {"days": 10, "from": "2025-11-04", "to": "2025-11-14", "recovered": True}


def test_the_month_table_separates_no_trades_from_zero(sample):
    """"Nothing happened" and "it came out even" are different things."""

    first, second = sample["monthly"]
    assert (first["year"], first["months"][10], first["months"][11], first["months"][0]) == (2025, 600, -300, None)
    assert (first["total"], first["max_drawdown"]) == (300, 700)
    assert (second["year"], second["months"][:3], second["total"]) == (2026, [200, None, None], 200)
    # November to February is 4 months; the unpriced February trade books no rupees.
    assert (sample["headline"]["months"], sample["headline"]["avg_month"]) == (4, 125)
    assert sample["headline"]["sharpe"] is None, "four months are too few for a yearly figure"


def test_the_curve_starts_flat_and_adds_up(sample):
    """The last point of the curve must be the net profit in the headline."""

    assert sample["curve"][0] == {"time": "2025-11-03", "net": 0, "drawdown": 0, "points": 0}
    assert [(row["net"], row["drawdown"]) for row in sample["curve"][1:]] == [
        (1000, 0),
        (600, -400),
        (300, -700),
        (500, -500),
        (500, -500),
    ]


def test_the_charges_explain_the_difference_between_gross_and_net(sample):
    """Gross minus every cost is net, with nothing left over."""

    charges = sample["charges"]
    assert charges == {"gross": 900, "slippage": 240, "brokerage": 120, "taxes": 40, "net": 500}


def test_the_groups_add_up_to_the_whole(sample):
    """No trade may be lost or counted twice between the groups."""

    for rows in sample["groups"].values():
        assert sum(row["trades"] for row in rows) == 5
        assert sum(row["net"] or 0 for row in rows) == 500
    assert [row["label"] for row in sample["groups"]["side"]] == ["Short", "Long"]
    assert {row["label"] for row in sample["groups"]["reason"]} == {"Exit rule", "Stop"}


def test_each_trade_becomes_one_row(sample):
    """In the order of the column names, which is how the page reads them."""

    rows = [dict(zip(TRADE_COLUMNS, row, strict=True)) for row in sample["trades"]["rows"]]
    assert rows[1] == {
        "n": 2,
        "side": "Short",
        "lots": 1,
        "entry_time": "2025-11-20 09:25",
        "exit_time": "2025-11-20 09:45",
        "entry_price": 100,
        "exit_price": 105,
        "points": -5,
        "reason": "Stop",
        "option": None,
        "entry_premium": None,
        "exit_premium": None,
        "costs": 100,
        "net": -400,
        "mark": "",
    }
    assert (rows[4]["net"], rows[4]["mark"]) == (None, "unpriced")


def test_a_strategy_that_never_trades_gives_dashes_not_zeros(candles):
    """A win rate of 0% would be a statement. There is none to make."""

    empty = report(candles, [])
    assert empty["headline"]["net"] is None
    assert empty["headline"]["profit_factor"] is None
    assert empty["headline"]["trades"] == 0
    assert empty["notes"][0] == "No trades: the entry rules never held inside the dates and trading hours."
    json.dumps(empty, allow_nan=False)


def test_a_run_without_a_loss_has_no_profit_factor(candles):
    """Dividing by a loss of zero would give infinity."""

    assert report(candles, [trade_on("2025-11-04", 100)])["headline"]["profit_factor"] is None


def test_the_notes_say_what_weakens_the_result(candles):
    """Each reason to doubt the figures has its own sentence."""

    found = report(
        candles,
        [trade_on("2025-11-04", 100)],
        notes={"unpriced": 1, "estimated": 2, "stale": 3, "both_sides": 4},
        start="2020-01-01",
        end="2030-01-01",
        trade={**OPTION, "action": "SELL"},
    )["notes"]
    assert found == [
        "Only 1 trade. That is too few to judge a strategy by.",
        "The candles start on 03 Nov 2025, so the test does too.",
        "The candles end on 27 Feb 2026, so the test does too.",
        "1 trade had no option price: counted in index points, not in rupees.",
        "2 option exits are estimates: the index had moved more than 500 points, and the history holds no price for "
        "that strike.",
        "3 trades used an option price from an earlier minute.",
        "On 4 candles both sides wanted to open, so neither did.",
        "Selling options needs margin, which is not modelled here.",
    ]


def test_the_period_is_the_one_that_was_tested(sample):
    """Asking for more history than there is must not claim more than was tested."""

    assert sample["period"] == {"first": "2025-11-03", "last": "2026-02-27"}
    assert date.fromisoformat(sample["period"]["first"]) == DAYS[0].date()
