"""Tests for the replay: when trades open and close, at what price, and for how much."""

from __future__ import annotations

import random
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtest_files.expired_option_book import Contract, _key, day_offset, round_trip_costs
from strategy_sandbox.candle_store import IndexCandles, session_date
from strategy_sandbox.premium_store import PremiumStore
from strategy_sandbox.strategy_spec import Scaling, parse_strategy
from strategy_sandbox.trade_simulator import LONG, SHORT, Cancelled, first_touch, lots_for, simulate
from tests.strategy_sandbox.option_files import premium, write_option_folder
from tests.strategy_sandbox.sandbox_support import (
    INTRADAY,
    OPTION,
    OVERNIGHT,
    block,
    business_days,
    cross_strategy,
    ema,
    minute_frame,
    number,
)
from tests.strategy_sandbox.slow_simulator import slow_trades

CLOSE = {"kind": "price", "field": "close", "ago": 0}
ALWAYS = {"left": CLOSE, "op": "above", "right": number(1)}


def flat_days(days, price=24_000.0):
    """Sessions in which nothing moves, to put a single event into by hand."""

    stamps = [stamp for day in days for stamp in pd.date_range(f"{day} 09:15", periods=375, freq="min")]
    return pd.DataFrame({"timestamp": stamps, "open": price, "high": price, "low": price, "close": price})


def run(frame, premiums=None, **changes):
    """Replay one strategy over ``frame`` and return the simulation."""

    return simulate(parse_strategy(cross_strategy(**changes)), IndexCandles(frame), premiums)


def at(simulation, index):
    """A tape position as a readable day and time."""

    tape = simulation.candles.tape
    return f"{session_date(tape.session[index])} {tape.minute[index] // 60:02d}:{tape.minute[index] % 60:02d}"


def long_only(*entry, exit_=()):
    """A long side with these entry rules, and no exit rule unless one is given."""

    return {"entry": block(*entry), "exit": block(*exit_)}


# ---------------------------------------------------------------------------
# Against the slow simulator
# ---------------------------------------------------------------------------
def _random_strategy(random_):
    """Any mix of sides, rules, stops and hours."""

    def rule():
        """One random comparison."""

        left = random_.choice([CLOSE, ema(random_.choice([3, 8, 20]))])
        return {
            "left": left,
            "op": random_.choice(["above", "below", "crosses_above", "crosses_below"]),
            "right": ema(random_.choice([5, 13, 30])),
        }

    def side():
        """One random side."""

        return {
            "entry": block(*[rule() for _ in range(random_.choice([1, 1, 2]))]),
            "exit": block(*[rule() for _ in range(random_.choice([0, 1, 1]))], match="any"),
        }

    def distance():
        """A random stop or target, often none."""

        unit = random_.choice([None, None, "points", "percent", "atr"])
        return unit and {
            "unit": unit,
            "value": {"points": random_.choice([8, 25, 60]), "percent": 0.1, "atr": 1.5}[unit],
        }

    sides = random_.choice([("long",), ("short",), ("long", "short")])
    return {
        "timeframe": random_.choice([1, 3, 5, 15, 60]),
        "long": side() if "long" in sides else None,
        "short": side() if "short" in sides else None,
        "stop": distance(),
        "target": distance(),
        "trail": distance(),
        "hours": random_.choice([INTRADAY, OVERNIGHT, {**INTRADAY, "square_off": "15:29", "last_entry": "15:28"}]),
    }


def test_the_fast_replay_makes_exactly_the_trades_of_the_slow_one():
    """The proof that jumping from signal to signal loses nothing: 150 random strategies, trade for
    trade.
    """

    frame = minute_frame(business_days("2026-01-05", 8), seed=3)
    # Missing minutes, and a one-hour special session, as in the real files.
    evening = minute_frame(["2026-01-15"], base=24_050).iloc[270:330]
    frame = pd.concat([frame.drop(index=[40, 41, 700, 1499, 1500]), evening], ignore_index=True)
    candles = IndexCandles(frame)
    random_ = random.Random(11)  # nosec B311 - picks test strategies, guards nothing
    reasons = Counter()
    for attempt in range(150):
        changes = _random_strategy(random_)
        spec = parse_strategy(cross_strategy(**changes))
        fast = [(t.side, t.entry, t.exit, t.exit_price, t.reason) for t in simulate(spec, candles).trades]
        assert fast == slow_trades(spec, candles), f"strategy {attempt}: {changes}"
        reasons.update(trade[-1] for trade in fast)
    # Every way of closing a trade must have happened, or this compared less than it seems.
    assert set(reasons) == {"STOP", "TRAILING_STOP", "TARGET", "EXIT_RULE", "SQUARE_OFF", "END_OF_TEST"}
    assert min(count for reason, count in reasons.items() if reason != "END_OF_TEST") > 100, reasons


# ---------------------------------------------------------------------------
# One rule at a time, by hand
# ---------------------------------------------------------------------------
def test_an_entry_fills_at_the_next_minutes_open():
    """The close that gave the signal is already history when the order goes out."""

    frame = flat_days(["2026-01-05"])
    frame.loc[14, "close"] = 24_010  # the 09:25 bar closes above 24,005 at 09:30
    frame.loc[15, "open"] = 24_020
    trades = run(
        frame, timeframe=5, hours=INTRADAY, long=long_only({"left": CLOSE, "op": "above", "right": number(24_005)})
    )
    assert at(trades, trades.trades[0].entry) == "2026-01-05 09:30"
    assert trades.trades[0].entry_price == 24_020


def test_a_touched_stop_closes_at_the_following_minute_even_through_a_gap():
    """The live bot polls prices and sends a market order, so it does not get the stop's own price."""

    frame = flat_days(["2026-01-05"])
    frame.loc[30, "low"] = 23_969  # 09:45 touches the 30-point stop
    frame.loc[31, "open"] = 23_900  # and the next minute opens far below it
    result = run(frame, timeframe=5, hours=INTRADAY, long=long_only(ALWAYS), stop={"unit": "points", "value": 30})
    first = result.trades[0]
    assert (at(result, first.exit), first.exit_price, first.reason) == ("2026-01-05 09:46", 23_900, "STOP")
    assert first.points == -100


def test_a_stop_and_target_in_one_minute_count_as_the_stop():
    """Nobody knows which came first, so the worse one counts."""

    frame = flat_days(["2026-01-05"])
    frame.loc[30, ["low", "high"]] = [23_960, 24_060]
    both = {"stop": {"unit": "points", "value": 30}, "target": {"unit": "points", "value": 30}}
    assert run(frame, timeframe=5, hours=INTRADAY, long=long_only(ALWAYS), **both).trades[0].reason == "STOP"


def test_a_trailing_stop_follows_only_earlier_minutes():
    """Inside one minute the high may have come after the low."""

    high = np.array([105.0, 120.0, 119.0, 112.0])
    low = np.array([99.0, 104.0, 111.0, 109.0])
    # Minute 1 ranges 104-120. Its own high must not be held against its own low.
    assert first_touch(high, low, 100.0, True, stop=None, trail=10, target=None) == (3, "TRAILING_STOP")
    # The mirror image for a short.
    assert first_touch(200 - low, 200 - high, 100.0, False, stop=None, trail=10, target=None) == (3, "TRAILING_STOP")
    assert first_touch(high[:0], low[:0], 100.0, True, stop=1, trail=1, target=1) is None


def test_intraday_trades_never_survive_the_day():
    """Closed at 15:15, as the setting says."""

    result = run(minute_frame(business_days("2026-01-05", 4)), timeframe=5, hours=INTRADAY, long=long_only(ALWAYS))
    assert [at(result, trade.exit)[-5:] for trade in result.trades] == ["15:15"] * 4
    assert {trade.reason for trade in result.trades} == {"SQUARE_OFF"}


def test_an_overnight_trade_runs_to_the_end_of_the_period():
    """It is closed there, or its open profit would be missing from the result."""

    frame = minute_frame(business_days("2026-01-05", 6))
    result = run(frame, start="2026-01-06", end="2026-01-08", hours=OVERNIGHT, long=long_only(ALWAYS))
    (trade,) = result.trades
    assert at(result, trade.entry) == "2026-01-06 09:30"
    assert at(result, trade.exit) == "2026-01-08 15:29"
    assert trade.exit_price == frame["close"].iloc[375 * 4 - 1]
    assert (trade.reason, result.first_day, result.last_day) == ("END_OF_TEST", date(2026, 1, 6), date(2026, 1, 8))


def test_a_signal_on_the_very_last_candle_opens_nothing():
    """There is no next minute to fill at."""

    frame = flat_days(["2026-01-05"])
    frame.loc[374, "close"] = 24_050
    result = run(frame, hours=OVERNIGHT, long=long_only({"left": CLOSE, "op": "above", "right": number(24_005)}))
    assert result.trades == []


def test_a_reversal_closes_one_side_and_opens_the_other_at_the_same_price():
    """One order closes and one opens, both in the same minute."""

    cross = {"left": ema(3), "op": "crosses_above", "right": ema(8)}
    under = {"left": ema(3), "op": "crosses_below", "right": ema(8)}
    result = run(
        minute_frame(business_days("2026-01-05", 5)),
        timeframe=5,
        hours=OVERNIGHT,
        long=long_only(cross, exit_=[under]),
        short=long_only(under, exit_=[cross]),
    )
    sides = [trade.side for trade in result.trades]
    assert sides == [sides[0] * (-1) ** n for n in range(len(sides))]
    assert all(before.exit == after.entry for before, after in zip(result.trades, result.trades[1:], strict=False))


def test_two_sides_asking_at_once_open_neither():
    """Choosing one would be a guess. The page says how often it happened."""

    result = run(minute_frame(["2026-01-05"]), hours=INTRADAY, long=long_only(ALWAYS), short=long_only(ALWAYS))
    assert result.trades == []
    assert result.notes["both_sides"] > 10


def test_nothing_opens_on_a_short_special_session():
    """It has no 15:15 to close at."""

    frame = pd.concat([minute_frame(["2026-01-05"]), minute_frame(["2026-01-06"]).iloc[200:260]], ignore_index=True)
    result = run(frame, timeframe=5, hours=INTRADAY, long=long_only(ALWAYS))
    assert [at(result, trade.entry)[:10] for trade in result.trades] == ["2026-01-05"]


def test_an_overnight_signal_does_not_open_on_a_short_special_session_either():
    """The day's last candle fills on the next session, and that one may be the special one."""

    days = [minute_frame(["2026-01-05"]), minute_frame(["2026-01-06"]).iloc[200:260], minute_frame(["2026-01-07"])]
    last_bar_only = {"hold": "overnight", "first_entry": "15:30", "last_entry": "15:30", "square_off": "15:15"}
    result = run(pd.concat(days, ignore_index=True), timeframe=5, hours=last_bar_only, long=long_only(ALWAYS))
    assert result.trades == []


def test_an_atr_stop_waits_until_the_atr_is_known():
    """Otherwise the first trades would run without the stop the user asked for."""

    result = run(
        minute_frame(["2026-01-05"]),
        timeframe=15,
        hours=INTRADAY,
        long=long_only(ALWAYS),
        stop={"unit": "atr", "value": 50},
    )
    assert at(result, result.trades[0].entry)[-5:] == "13:00"  # the 15th bar of 15 minutes is the first with an ATR


def test_a_period_without_any_candle_gives_no_trades():
    """And no error."""

    result = run(minute_frame(["2026-01-05"]), start="2020-01-01", end="2020-12-31", long=long_only(ALWAYS))
    assert result.trades == []


def test_a_run_can_be_cancelled():
    """By raising `Cancelled`, which the job turns into its own state."""

    spec = parse_strategy(cross_strategy(long=long_only(ALWAYS)))
    with pytest.raises(Cancelled):
        simulate(spec, IndexCandles(minute_frame(["2026-01-05"])), should_stop=lambda: True)


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------
def test_index_money_takes_off_slippage_and_brokerage():
    """A trade is two orders, so both are paid twice."""

    frame = flat_days(["2026-01-05"])
    frame.loc[300:, ["open", "high", "low", "close"]] = 24_010.0
    result = run(frame, timeframe=5, hours=INTRADAY, long=long_only(ALWAYS))
    money = result.trades[0].money
    assert (money.gross, money.slippage, money.brokerage, money.taxes) == (10 * 65, 2 * 1 * 65, 40, 0)
    assert money.net == 650 - 130 - 40


def test_lots_follow_booked_profit():
    """With and without giving lots back after a loss."""

    cut, keep = Scaling(100_000, True, 0), Scaling(100_000, False, 0)
    assert lots_for(1, None, 9e9, 9e9) == 1
    assert [lots_for(1, cut, booked, 0) for booked in (0, 99_999, 100_000, 350_000, -250_000)] == [1, 1, 2, 4, 1]
    assert lots_for(1, keep, 120_000, 350_000) == 4, "without cutting, the size follows the best profit so far"
    assert lots_for(2, Scaling(100_000, True, 3), 900_000, 0) == 3


def test_a_growing_account_trades_bigger_after_the_profit_is_booked():
    """The trade that makes the profit still has the old size."""

    frame = flat_days(business_days("2026-01-05", 3))
    for day in range(3):
        frame.loc[day * 375 + 200 : day * 375 + 374, ["open", "high", "low", "close"]] = 24_020.0
    size = {"lot_size": 65, "lots": 1, "capital": 100_000, "scaling": {"step": 1_000, "cut": True, "max_lots": 0}}
    result = run(frame, timeframe=5, hours={**INTRADAY, "last_entry": "10:00"}, long=long_only(ALWAYS), size=size)
    # Day one books 20 x 65 - 170 = 1,130. Two lots then book 2,390 more: 3,520 in all.
    assert [trade.lots for trade in result.trades] == [1, 2, 4]


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
WEEK = ["2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]  # Tuesday to Friday; Thursday expires


@pytest.fixture(scope="module")
def option_minutes():
    """The index on those four days."""

    return minute_frame(WEEK, seed=5)


@pytest.fixture(scope="module")
def premiums(option_minutes, tmp_path_factory):
    """Prices for every tenth minute, plus the minutes around it that fills land on."""

    root, sparse = tmp_path_factory.mktemp("options"), option_minutes[option_minutes["timestamp"].dt.minute % 5 == 0]
    write_option_folder(root / "nifty", sparse)
    write_option_folder(root / "next", sparse, weeks_ahead=1, only_expiry_days=True)
    return PremiumStore.open([root / "nifty", root / "next"], root / "cache")


def option_trade(**changes):
    """The trade part of a strategy: this week's option at the money, unless ``changes`` say otherwise."""

    return {**OPTION, "pick": "strike", "steps": 0, "expiry_day": "same", **changes}


@pytest.mark.parametrize(
    ("side", "action", "steps", "right", "shift"),
    [
        ("long", "BUY", 0, "CE", 0),
        ("short", "BUY", 2, "PE", -100),
        ("long", "SELL", 2, "PE", -100),
        ("short", "SELL", -1, "CE", -50),
    ],
)
def test_the_option_follows_the_view_of_the_market(option_minutes, premiums, side, action, steps, right, shift):
    """Positive steps are out of the money: above the index for a call, below it for a put."""

    sides = {"long": None, "short": None, side: long_only(ALWAYS)}
    result = run(
        option_minutes, premiums, timeframe=5, hours=INTRADAY, trade=option_trade(action=action, steps=steps), **sides
    )
    trade = result.trades[0]
    spot = trade.entry_price
    assert trade.contract == Contract(right, date(2026, 1, 8), int(round(spot / 50) * 50) + shift)
    assert trade.entry_premium == pytest.approx(premium(right, trade.contract.strike, spot, 2), abs=0.01)
    assert trade.side == (LONG if side == "long" else SHORT)


@pytest.mark.parametrize("action", ["BUY", "SELL"])
def test_option_money_is_worked_out_from_the_two_premiums(option_minutes, premiums, action):
    """Slippage, brokerage and charges, worked out again here."""

    result = run(
        option_minutes, premiums, timeframe=5, hours=INTRADAY, long=long_only(ALWAYS), trade=option_trade(action=action)
    )
    for trade in result.trades:
        bought, sold = (
            (trade.entry_premium, trade.exit_premium) if action == "BUY" else (trade.exit_premium, trade.entry_premium)
        )
        paid, got = bought * 1.005, sold * 0.995
        assert trade.money.gross == pytest.approx((sold - bought) * 65)
        assert trade.money.net == pytest.approx((got - paid) * 65 - round_trip_costs(paid, got, 65, 20))
        assert min(trade.money.slippage, trade.money.brokerage, trade.money.taxes) > 0


def test_an_overnight_option_is_closed_on_its_expiry_day(option_minutes, premiums):
    """There is nothing left to hold afterwards."""

    result = run(option_minutes, premiums, timeframe=5, hours=OVERNIGHT, long=long_only(ALWAYS), trade=option_trade())
    first, second = result.trades[:2]
    assert (at(result, first.exit), first.reason) == ("2026-01-08 15:15", "EXPIRY")
    # After 15:15 on expiry day that contract is finished, so nothing opens until the next
    # morning. Buying it again would only sell it in the same instant and pay the costs.
    assert at(result, second.entry) == "2026-01-09 09:15"
    assert second.contract.expiry == date(2026, 1, 15)


def test_next_weeks_contract_is_used_on_expiry_day_when_asked(option_minutes, premiums):
    """The usual choice, because an expiring option loses value by the minute."""

    result = run(
        option_minutes,
        premiums,
        timeframe=5,
        start="2026-01-08",
        hours=OVERNIGHT,
        long=long_only(ALWAYS),
        trade=option_trade(expiry_day="next"),
    )
    (trade,) = result.trades
    assert trade.contract.expiry == date(2026, 1, 15)
    assert at(result, trade.exit) == "2026-01-09 15:29"
    assert trade.money is not None, "bought from one folder on Thursday, sold from the other on Friday"


def test_a_stop_on_the_premium_watches_the_premium(option_minutes, premiums):
    """Not the index, which can stand still while an option loses."""

    result = run(
        option_minutes,
        premiums,
        timeframe=5,
        hours=INTRADAY,
        long=long_only(ALWAYS),
        trade=option_trade(),
        stop={"unit": "premium_percent", "value": 10},
    )
    stopped = [trade for trade in result.trades if trade.reason == "STOP"]
    assert stopped
    for trade in stopped:
        session, minute = result.candles.tape.session[trade.exit], result.candles.tape.minute[trade.exit]
        # The touch was in the minute before the exit, and none came earlier.
        span = premiums.span(trade.contract, (session, result.candles.tape.minute[trade.entry]), (session, minute))
        assert span.low[-1] <= trade.entry_premium * 0.9
        assert (span.low[:-1] > trade.entry_premium * 0.9).all()


def test_a_stop_on_the_option_beats_a_target_on_the_index_in_the_same_minute():
    """The same rule as on the index alone: the worse one counts."""

    frame = flat_days(["2026-01-06"])
    frame.loc[30, "high"] = 24_040  # 09:45: the index touches its target ...
    contract, session = Contract("CE", date(2026, 1, 8), 24_000), day_offset(date(2026, 1, 6))
    minutes = np.arange(555, 930)
    prices = np.full((375, 4), 100.0, dtype=np.float32)
    prices[30, 2] = 40.0  # ... and the option's low goes through its stop
    keys = _key(np.zeros(375, dtype=int), day_offset(contract.expiry), contract.strike // 50, session, minutes)
    store = PremiumStore(keys, prices, {session: [day_offset(contract.expiry)]})
    result = run(
        frame,
        store,
        timeframe=5,
        hours=INTRADAY,
        long=long_only(ALWAYS),
        trade=option_trade(),
        stop={"unit": "premium_percent", "value": 50},
        target={"unit": "points", "value": 30},
    )
    first = result.trades[0]
    assert (first.reason, at(result, first.exit)) == ("STOP", "2026-01-06 09:46")


def test_a_sold_options_stop_is_a_rising_premium():
    """Selling loses when the price goes up."""

    assert first_touch(
        np.array([101.0, 131.0]), np.array([99.0, 100.0]), 100.0, False, stop=30, trail=None, target=None
    ) == (1, "STOP")


def test_a_trade_without_an_option_price_keeps_its_points_and_has_no_rupees(option_minutes, tmp_path):
    """Counting it as zero would make the result look better or worse than it is."""

    late = option_minutes[option_minutes["timestamp"] >= "2026-01-07"]
    write_option_folder(tmp_path / "nifty", late[late["timestamp"].dt.minute % 5 == 0])
    store = PremiumStore.open([tmp_path / "nifty"], tmp_path / "cache")
    result = run(option_minutes, store, timeframe=5, hours=INTRADAY, long=long_only(ALWAYS), trade=option_trade())
    assert result.trades[0].money is None
    assert result.trades[0].points == result.trades[0].exit_price - result.trades[0].entry_price
    assert result.notes["unpriced"] == 1
    assert all(trade.money for trade in result.trades[1:])


@pytest.mark.parametrize(("jump", "expected"), [(900.0, "intrinsic"), (-900.0, "last seen")])
def test_a_strike_that_left_the_recorded_range_is_estimated_and_marked(jump, expected, tmp_path):
    """The page then says that this exit is an estimate."""

    frame = flat_days(["2026-01-06", "2026-01-07"])
    frame.loc[375:, ["open", "high", "low", "close"]] += jump
    write_option_folder(tmp_path / "nifty", frame[frame["timestamp"].dt.minute % 15 == 0])
    store = PremiumStore.open([tmp_path / "nifty"], tmp_path / "cache")
    result = run(frame, store, hours=OVERNIGHT, long=long_only(ALWAYS), trade=option_trade())
    (trade,) = result.trades
    assert trade.estimated and result.notes["estimated"] == 1
    if expected == "intrinsic":
        assert trade.exit_premium == trade.exit_price - trade.contract.strike == 900
    else:
        assert trade.exit_premium == pytest.approx(premium("CE", 24_000, 24_000, 2), abs=0.01)
