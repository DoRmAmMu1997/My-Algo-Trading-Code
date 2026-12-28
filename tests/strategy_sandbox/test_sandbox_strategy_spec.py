"""Tests for reading a strategy document, and for describing it in words."""

from __future__ import annotations

import copy
import json

import pytest

from strategy_sandbox.rule_text import describe
from strategy_sandbox.strategy_spec import EXAMPLES, SpecError, load_examples, parse_strategy
from tests.strategy_sandbox.sandbox_support import OPTION, block, cross_strategy, ema, number


def test_a_complete_document_is_read():
    """Every part arrives as a checked value of the right kind."""

    spec = parse_strategy(cross_strategy())
    assert (spec.instrument, spec.timeframe, spec.start, spec.option, spec.short) == ("NIFTY", 15, None, None, None)
    assert spec.hours.first_entry == 9 * 60 + 15
    condition = spec.long.entry.conditions[0]
    assert (condition.left.id, condition.left.params, condition.op) == ("ema", {"period": 10.0}, "crosses_above")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "  "}, "Give the strategy a name."),
        ({"name": "x" * 61}, "The name can have at most 60 characters."),
        ({"instrument": "SENSEX"}, "Index must be one of: NIFTY, BANKNIFTY."),
        ({"timeframe": 7}, "Candle size must be one of: 1, 3, 5, 10, 15, 30, 60."),
        ({"start": "2026-13-01"}, "The start date is not a date (use YYYY-MM-DD)."),
        ({"start": "2026-02-01", "end": "2026-01-01"}, "The start date is after the end date."),
        ({"surprise": 1}, "The strategy has an unknown field: surprise."),
        ({"version": 2}, "This strategy was saved by a different version of the sandbox."),
        ({"long": None}, "Add at least one entry rule."),
        ({"long": {"entry": block(), "exit": block()}}, "Add at least one entry rule."),
        (
            {"instrument": "BANKNIFTY", "trade": OPTION},
            "There is no BANKNIFTY option history, so BANKNIFTY can only be tested on index points.",
        ),
        ({"trade": {**OPTION, "action": "HOLD"}}, "Option action must be one of: BUY, SELL."),
        ({"trade": {**OPTION, "pick": "strike", "steps": 11}}, "Strike distance must be between -10 and 10."),
        ({"stop": {"unit": "premium_percent", "value": 30}}, "A stop in % of premium needs an option trade."),
        ({"stop": {"unit": "points", "value": 0}}, "The stop must be between 0.05 and 10,000."),
        ({"target": {"unit": "points", "value": "nan"}}, "The target must be a number."),
        ({"target": {"unit": "points", "value": True}}, "The target must be a number."),
        (
            {"hours": {"hold": "overnight", "first_entry": "11:00", "last_entry": "10:00", "square_off": "15:15"}},
            "The first entry time is after the last entry time.",
        ),
        (
            {"hours": {"hold": "intraday", "first_entry": "9am", "last_entry": "10:00", "square_off": "15:15"}},
            "The first entry time must look like 09:20.",
        ),
        (
            {"hours": {"hold": "intraday", "first_entry": "09:20", "last_entry": "15:20", "square_off": "15:15"}},
            "The last entry time must be before the square-off time.",
        ),
        ({"size": {"lot_size": 65, "lots": 1.5, "capital": 100000, "scaling": None}}, "Lots must be a whole number."),
        (
            {"costs": {"slippage_pct": float("inf"), "slippage_points": 1, "brokerage": 20}},
            "Slippage % must be a number.",
        ),
    ],
)
def test_a_bad_document_is_refused_in_one_plain_sentence(changes, message):
    """One broken value at a time, each with the words the user will read."""

    with pytest.raises(SpecError) as refused:
        parse_strategy(cross_strategy(**changes))
    assert str(refused.value) == message


@pytest.mark.parametrize(
    ("condition", "message"),
    [
        (
            {"left": {**ema(10), "id": "magic"}, "op": "above", "right": number(1)},
            "Long entry rule 1: unknown indicator magic.",
        ),
        (
            {"left": {**ema(10), "line": "k"}, "op": "above", "right": number(1)},
            "Long entry rule 1: EMA has no line called k.",
        ),
        (
            {"left": ema(1), "op": "above", "right": number(1)},
            "Long entry rule 1: EMA Period must be between 2 and 400.",
        ),
        (
            {"left": ema(2.5), "op": "above", "right": number(1)},
            "Long entry rule 1: EMA Period must be a whole number.",
        ),
        (
            {"left": {**ema(10), "params": {}}, "op": "above", "right": number(1)},
            "Long entry rule 1: EMA Period must be a number.",
        ),
        (
            {"left": ema(10, ago=51), "op": "above", "right": number(1)},
            "Long entry rule 1: candles ago must be between 0 and 50.",
        ),
        ({"left": number(1), "op": "above", "right": number(2)}, "Long entry rule 1: compares two fixed numbers."),
        ({"left": ema(10), "op": "above", "right": None}, "Long entry rule 1: choose what to compare with."),
        (
            {"left": {"kind": "price", "field": "volume", "ago": 0}, "op": "rising", "right": None},
            "Long entry rule 1: price must be one of: open, high, low, close.",
        ),
        (
            {"left": ema(10), "op": "near", "right": number(1)},
            "Long entry rule 1: comparison must be one of: above, below, crosses_above, crosses_below, rising, "
            "falling.",
        ),
        ("text", "Long entry rule 1 is not readable."),
    ],
)
def test_a_bad_rule_is_named_so_it_can_be_found(condition, message):
    """"Long entry rule 2", not just "a number is wrong"."""

    document = cross_strategy()
    document["long"]["entry"] = block(condition)
    with pytest.raises(SpecError) as refused:
        parse_strategy(document)
    assert str(refused.value) == message


def test_anything_that_is_not_a_document_is_refused():
    """Lists, texts and nothing at all."""

    for junk in (None, [], "x", 3):
        with pytest.raises(SpecError):
            parse_strategy(junk)


def test_reading_never_changes_the_document():
    """The same document is saved afterwards."""

    document = cross_strategy()
    before = copy.deepcopy(document)
    parse_strategy(document)
    assert document == before


def test_the_description_says_what_will_be_tested():
    """The sentences the user checks a strategy by, word for word."""

    text = describe(
        parse_strategy(
            cross_strategy(
                trade=OPTION,
                start="2025-01-01",
                end="2025-12-31",
                stop={"unit": "premium_percent", "value": 30},
                trail={"unit": "atr", "value": 2},
                size={
                    "lot_size": 65,
                    "lots": 1,
                    "capital": 100000,
                    "scaling": {"step": 100000, "cut": True, "max_lots": 0},
                },
            )
        )
    )
    assert text == [
        "NIFTY, 15-minute candles, 1 Jan 2025 to 31 Dec 2025.",
        "Go long when EMA(10) crosses above EMA(25): buy the weekly CE priced nearest ₹100.",
        "Leave a long when EMA(10) crosses below EMA(25).",
        "Stop: 30% of the option premium. Trailing stop: 2 x ATR(14).",
        "Enter from 09:15 to 15:30 and hold overnight. Options close by 15:15 on expiry day; on that day, new trades "
        "use "
        "next week's contract.",
        "1 lot of 65. Add a lot for every ₹1,00,000 of booked profit, and drop one for every ₹1,00,000 lost.",
        "Costs: 0.5% slippage each side, ₹20 per order, exchange charges and taxes.",
    ]


def test_the_description_covers_selling_index_trades_and_joined_rules():
    """The cases where the direction or the instrument turns around."""

    side = {
        "entry": block(
            {"left": {"kind": "price", "field": "close", "ago": 0}, "op": "above", "right": ema(20, ago=2)},
            {"left": ema(20), "op": "rising", "right": None},
        ),
        "exit": block(match="any"),
    }
    sold = describe(
        parse_strategy(
            cross_strategy(
                long=side,
                short=side,
                trade={**OPTION, "action": "SELL", "pick": "strike", "steps": 2},
                hours={"hold": "intraday", "first_entry": "09:20", "last_entry": "15:00", "square_off": "15:15"},
            )
        )
    )
    assert sold[0] == "NIFTY, 15-minute candles, all available dates."
    assert sold[1] == (
        "Go long when Close is above EMA(20) 2 candles ago and EMA(20) is rising: sell the weekly PE "
        "2 strikes out of the money."
    )
    assert "Go short when" in sold[2] and "sell the weekly CE 2 strikes out of the money." in sold[2]
    assert "Enter from 09:20 to 15:00. Close everything at 15:15." in sold[3]
    index = describe(parse_strategy(cross_strategy()))
    assert index[1] == "Go long when EMA(10) crosses above EMA(25): trade the index itself."
    assert index[-1] == "Costs: 1 point slippage each side, ₹20 per order. Futures taxes and rollover are not included."


def test_every_starter_strategy_is_valid_and_different():
    """They are the first thing a new user sees."""

    examples = load_examples()
    assert len(examples) == len(EXAMPLES) == 4
    for document in examples:
        parse_strategy(json.loads(json.dumps(document)))
    assert len({document["name"] for document in examples}) == 4
