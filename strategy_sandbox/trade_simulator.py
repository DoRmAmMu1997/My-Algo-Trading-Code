"""Replays one strategy over the candles and returns every trade it would have made.

How a trade is filled
---------------------
- The strategy decides when a candle is COMPLETE. The order is filled at the open of the
  next 1-minute candle, for the index and for the option.
- A stop, trailing stop or target is watched on 1-minute candles. When one is touched
  inside a minute, the trade closes at the open of the FOLLOWING minute, because the live
  bot also watches prices and then sends a market order. A gap through a stop therefore
  costs the gap. If one minute touches a stop and a target, the stop counts.
- After a trade closes, the next one can open at that same moment, but a side that was
  just closed by its own exit rule does not reopen on the same candle.
- If both sides ask to open on one candle, neither does.

Why it is fast
--------------
Indicators and rules are computed for all candles at once. The loop below then jumps from
one entry to its exit and on to the next entry, so its cost depends on the number of
trades, not on the number of candles.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from backtest_files.expired_option_book import STRIKE_STEP, Contract, day_offset, round_trip_costs
from strategy_sandbox.candle_store import Bars, IndexCandles, Tape, session_date, time_key
from strategy_sandbox.indicator_catalog import compute
from strategy_sandbox.premium_store import PremiumStore
from strategy_sandbox.rule_evaluator import block_mask
from strategy_sandbox.strategy_spec import Block, Distance, OptionLeg, Scaling, StrategySpec

LONG, SHORT = 1, -1
#: An option position is closed by this minute on its expiry day.
EXPIRY_SQUARE_OFF = 15 * 60 + 15
#: The ATR used for stops and targets.
ATR_PERIOD = 14

# Why a trade closed.
STOP, TRAIL, TARGET = "STOP", "TRAILING_STOP", "TARGET"
RULE, SQUARE_OFF, EXPIRY, END = "EXIT_RULE", "SQUARE_OFF", "EXPIRY", "END_OF_TEST"


@dataclass(frozen=True)
class Money:
    """One trade's rupees. ``net`` is what is left after everything."""

    gross: float  # before any cost
    slippage: float
    brokerage: float
    taxes: float  # exchange charges, STT, stamp duty and GST

    @property
    def net(self) -> float:
        """Gross profit minus every cost."""

        return self.gross - self.slippage - self.brokerage - self.taxes


@dataclass
class Trade:
    """One finished trade. The option fields stay empty for an index trade."""

    side: int  # LONG or SHORT
    lots: int
    entry: int  # tape index of the fill
    exit: int
    entry_price: float  # the index
    exit_price: float
    reason: str
    contract: Contract | None = None
    entry_premium: float | None = None
    exit_premium: float | None = None
    #: An option price came from an earlier minute of the same day.
    stale: bool = False
    #: The strike had left the recorded range, so its exit price is a careful estimate.
    estimated: bool = False
    money: Money | None = None  # None when the option could not be priced

    @property
    def points(self) -> float:
        """Index points in the trade's favour."""

        return (self.exit_price - self.entry_price) * self.side


@dataclass
class Simulation:
    """Everything one run produced."""

    spec: StrategySpec
    trades: list[Trade]
    candles: IndexCandles
    first_day: date
    last_day: date
    #: Things worth telling the user, by name. See `results_report`.
    notes: dict[str, int] = field(default_factory=dict)


class Cancelled(Exception):
    """The user stopped the run."""


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------
def lots_for(spec_lots: int, scaling: Scaling | None, booked: float, best: float) -> int:
    """Lots for the next trade: one more for every whole step of booked profit.

    ``best`` is the most profit ever booked. Without ``cut`` the size follows that, so it
    never shrinks. The size never goes below the starting lots.
    """

    if scaling is None:
        return spec_lots
    profit = booked if scaling.cut else best
    lots = spec_lots + max(0, int(profit // scaling.step))
    return min(lots, scaling.max_lots) if scaling.max_lots else lots


def index_money(spec: StrategySpec, points: float, lots: int) -> Money:
    """An index trade, as if a future moved exactly like the index."""

    quantity = lots * spec.lot_size
    return Money(points * quantity, 2 * spec.slippage_points * quantity, 2 * spec.brokerage, 0.0)


def option_money(spec: StrategySpec, leg: OptionLeg, entry: float, exit_: float, lots: int) -> Money:
    """An option trade, bought first or sold first, after slippage and statutory charges."""

    quantity = lots * spec.lot_size
    slip = spec.slippage_pct / 100
    bought, sold = (entry, exit_) if leg.action == "BUY" else (exit_, entry)
    paid, received = bought * (1 + slip), sold * (1 - slip)
    brokerage = 2 * spec.brokerage
    return Money(
        gross=(sold - bought) * quantity,
        slippage=((paid - bought) + (sold - received)) * quantity,
        brokerage=brokerage,
        taxes=round_trip_costs(paid, received, quantity, spec.brokerage) - brokerage,
    )


# ---------------------------------------------------------------------------
# Watching stops and targets
# ---------------------------------------------------------------------------
def _first(hit: np.ndarray) -> int | None:
    """Position of the first True, or None."""

    at = int(np.argmax(hit)) if len(hit) else 0
    return at if len(hit) and hit[at] else None


def first_touch(
    high: np.ndarray,
    low: np.ndarray,
    entry: float,
    favours_up: bool,
    *,
    stop: float | None,
    trail: float | None,
    target: float | None,
) -> tuple[int, str] | None:
    """The first minute that touches a stop, trailing stop or target, and which one.

    The three are distances from ``entry``. ``favours_up`` is True when a rising price is
    good for the trade. The trailing stop follows the best price of EARLIER minutes: inside
    one minute there is no telling whether the high or the low came first.
    """

    if not favours_up:
        # Turn the picture upside down, so the rest needs only one direction.
        high, low, entry = -low, -high, -entry
    touches = []
    if stop is not None:
        touches.append((_first(low <= entry - stop), STOP))
    if trail is not None and len(high):
        best = np.maximum.accumulate(np.concatenate([[entry], high[:-1]]))
        touches.append((_first(low <= best - trail), TRAIL))
    if target is not None:
        touches.append((_first(high >= entry + target), TARGET))
    found = [(at, reason) for at, reason in touches if at is not None]
    # `min` keeps the first of equals, and the stop was added first.
    return min(found, key=lambda touch: touch[0]) if found else None


# ---------------------------------------------------------------------------
# The replay
# ---------------------------------------------------------------------------
class _Replay:
    """One run in progress: the prepared signals, and the rules for closing a trade."""

    def __init__(self, spec: StrategySpec, candles: IndexCandles, premiums: PremiumStore | None) -> None:
        """Work out everything that does not depend on an open trade: which bars open a trade, and
        which close one. The loop in `run` then only has to walk from one to the next.
        """

        self.spec = spec
        self.tape: Tape = candles.tape
        self.bars: Bars = candles.bars(spec.timeframe)
        self.premiums = premiums
        self.notes = {"both_sides": 0, "unpriced": 0, "stale": 0, "estimated": 0}

        sessions = self.tape.session
        first = day_offset(spec.start) if spec.start else int(sessions[0])
        last = day_offset(spec.end) if spec.end else int(sessions[-1])
        #: The last candle inside the period. An open trade is closed at its close.
        self.end = self.tape.last_of_session(last)

        self.atr = compute(self.bars, "atr", {"period": ATR_PERIOD})["atr"]
        may_enter = self._entry_window(first, candles.short_session_numbers)
        long_entry = self._mask(spec.long.entry if spec.long else None) & may_enter
        short_entry = self._mask(spec.short.entry if spec.short else None) & may_enter
        self.notes["both_sides"] = int((long_entry & short_entry).sum())
        #: +1, -1 or 0 per bar: which side opens there.
        self.signal = long_entry.astype(int) - short_entry.astype(int)
        self.entries = np.flatnonzero(self.signal)
        self.exits = {
            LONG: np.flatnonzero(self._mask(spec.long.exit if spec.long else None)),
            SHORT: np.flatnonzero(self._mask(spec.short.exit if spec.short else None)),
        }

    def _mask(self, block: Block | None) -> np.ndarray:
        """Where a block of rules holds, for every bar. A side that is switched off holds nowhere."""

        if block is None:
            return np.zeros(len(self.bars.frame), dtype=bool)
        return block_mask(self.bars, block)

    def _entry_window(self, first_session: int, short_sessions: np.ndarray) -> np.ndarray:
        """Bars on which the clock and the dates allow a new trade."""

        bars, hours = self.bars, self.spec.hours
        allowed = (bars.fill <= self.end) & (bars.session >= first_session)
        # Neither decided on a short session nor filled on one: the day's last candle fills on
        # the next session. A fill past the last candle is already ruled out by `self.end`.
        filled_on = self.tape.session[np.minimum(bars.fill, len(self.tape.session) - 1)]
        allowed &= ~np.isin(bars.session, short_sessions) & ~np.isin(filled_on, short_sessions)
        allowed &= (bars.decision_minute >= hours.first_entry) & (bars.decision_minute <= hours.last_entry)
        distances = (self.spec.stop, self.spec.target, self.spec.trail)
        if any(distance and distance.unit == "atr" for distance in distances):
            # Without an ATR yet there would be no stop, which is not what was asked for.
            allowed &= np.isfinite(self.atr)
        return allowed & ~self._too_late_for_the_option()

    def _too_late_for_the_option(self) -> np.ndarray:
        """Bars whose order would buy a contract that is being closed for its expiry already."""

        late = np.zeros(len(self.bars.fill), dtype=bool)
        if self.spec.option is None or self.premiums is None:
            return late
        reachable = self.bars.fill < len(self.tape.session)
        fill = self.bars.fill[reachable]
        after_close = np.flatnonzero(self.tape.minute[fill] >= EXPIRY_SQUARE_OFF)
        sessions = self.tape.session[fill[after_close]]
        expiring = [
            session
            for session in np.unique(sessions)
            if self.premiums.expiry_for(int(session), self.spec.option.expiry_day) == session_date(session)
        ]
        late[np.flatnonzero(reachable)[after_close]] = np.isin(sessions, expiring)
        return late

    # -- the loop ----------------------------------------------------------
    def run(self, should_stop: Callable[[], bool]) -> list[Trade]:
        """Open the first signal, find its exit, and go on with the first signal after that.

        Only one trade is open at a time. ``booked`` is the profit so far and ``best`` its
        highest value; both decide how many lots the next trade gets.
        """

        fills = self.bars.fill[self.entries]
        trades: list[Trade] = []
        booked = best = 0.0
        at = 0
        while at < len(self.entries):
            if len(trades) % 256 == 0 and should_stop():
                raise Cancelled
            bar = int(self.entries[at])
            side = int(self.signal[bar])
            trade, exit_bar = self._trade(bar, side, lots_for(self.spec.lots, self.spec.scaling, booked, best))
            trades.append(trade)
            if trade.money:
                booked += trade.money.net
                best = max(best, booked)

            # On to the first signal whose order would reach the market once this is closed.
            at = max(at + 1, int(np.searchsorted(fills, trade.exit)))
            if exit_bar is not None:
                at = max(at, int(np.searchsorted(self.entries, exit_bar)))
                if at < len(self.entries) and self.entries[at] == exit_bar and self.signal[exit_bar] == side:
                    at += 1
        return trades

    def _trade(self, bar: int, side: int, lots: int) -> tuple[Trade, int | None]:
        """Open at ``bar`` and find the exit. Also returns the bar whose rule closed it, if one did."""

        tape = self.tape
        entry = int(self.bars.fill[bar])
        entry_price = float(tape.open[entry])
        contract, entry_premium, stale = self._open_option(entry, entry_price, side)

        limit, reason, at_close = self._latest_exit(entry, contract)
        exit_bar = None
        later = self.exits[side][np.searchsorted(self.exits[side], bar, side="right") :]
        if len(later) and self.bars.fill[later[0]] < limit:
            exit_bar = int(later[0])
            limit, reason, at_close = int(self.bars.fill[exit_bar]), RULE, False
        touch = self._touch(entry, limit, entry_price, side, self.atr[bar], contract, entry_premium)
        if touch:
            # The touch is inside a minute; the order goes out at the start of the next one.
            limit, reason, at_close = touch[0] + 1, touch[1], False
            exit_bar = None

        exit_price = float(tape.close[limit] if at_close else tape.open[limit])
        trade = Trade(side, lots, entry, limit, entry_price, exit_price, reason, contract, entry_premium, stale=stale)
        self._settle(trade, at_close)
        return trade, exit_bar

    def _latest_exit(self, entry: int, contract: Contract | None) -> tuple[int, str, bool]:
        """When the clock closes the trade: ``(tape index, reason, at that candle's close)``."""

        tape = self.tape
        limits = [(self.end, END, True)]
        if self.spec.hours.hold == "intraday":
            limits.append(self._clock_exit(int(tape.session[entry]), self.spec.hours.square_off, SQUARE_OFF))
        if contract:
            limits.append(self._clock_exit(day_offset(contract.expiry), EXPIRY_SQUARE_OFF, EXPIRY))
        # At the same candle an open comes before a close.
        limit = min(limits, key=lambda item: (item[0], item[2]))
        return limit if limit[0] >= entry else (entry, limit[1], True)

    def _clock_exit(self, session: int, minute: int, reason: str) -> tuple[int, str, bool]:
        """The candle at that time of day, or the session's last one when it ends earlier."""

        at = self.tape.at_or_after(session, minute)
        if at < len(self.tape.session) and self.tape.session[at] == session:
            return at, reason, False
        return self.tape.last_of_session(session), reason, True

    # -- stops -------------------------------------------------------------
    def _touch(
        self,
        entry: int,
        limit: int,
        entry_price: float,
        side: int,
        atr: float,
        contract: Contract | None,
        entry_premium: float | None,
    ) -> tuple[int, str] | None:
        """The first minute before ``limit`` that touches a stop or target, as a tape index."""

        spec, tape = self.spec, self.tape
        points = {"points": 1.0, "percent": entry_price / 100, "atr": float(atr)}

        def on_index(distance: Distance | None) -> float | None:
            """A distance as index points, or None when it is off or measured on the premium."""

            return distance.value * points[distance.unit] if distance and distance.unit in points else None

        window = slice(entry, limit)
        found = first_touch(
            tape.high[window],
            tape.low[window],
            entry_price,
            side == LONG,
            stop=on_index(spec.stop),
            trail=on_index(spec.trail),
            target=on_index(spec.target),
        )
        touches = [(entry + found[0], found[1])] if found else []

        if contract and entry_premium and spec.option and self.premiums:

            def on_premium(distance: Distance | None) -> float | None:
                """A distance as rupees of the premium paid, or None when it is off or measured on
                the index.
                """

                if distance is None or distance.unit != "premium_percent":
                    return None
                return distance.value / 100 * entry_premium

            distances = {
                "stop": on_premium(spec.stop),
                "trail": on_premium(spec.trail),
                "target": on_premium(spec.target),
            }
            if any(value is not None for value in distances.values()):
                span = self.premiums.span(contract, self._moment(entry), self._moment(limit))
                found = first_touch(span.high, span.low, entry_premium, spec.option.action == "BUY", **distances)
                if found:
                    moment = time_key(int(span.session[found[0]]), int(span.minute[found[0]]))
                    # The last index candle at or before that option minute.
                    touches.append((int(np.searchsorted(tape.key, moment, side="right")) - 1, found[1]))
        order = {STOP: 0, TRAIL: 1, TARGET: 2}
        return min(touches, key=lambda touch: (touch[0], order[touch[1]])) if touches else None

    def _moment(self, at: int) -> tuple[int, int]:
        """A tape position as (session, minute), the form the option prices are looked up by."""

        return int(self.tape.session[at]), int(self.tape.minute[at])

    # -- options -----------------------------------------------------------
    def _open_option(self, entry: int, spot: float, side: int) -> tuple[Contract | None, float | None, bool]:
        """The option to trade and its price, or nothing when it cannot be priced."""

        leg = self.spec.option
        if leg is None or self.premiums is None:
            return None, None, False
        session, minute = self._moment(entry)
        expiry = self.premiums.expiry_for(session, leg.expiry_day)
        if expiry is None:
            return None, None, False
        # Buying a call and selling a put both gain when the index rises.
        right = "CE" if (side == LONG) == (leg.action == "BUY") else "PE"
        contract: Contract | None
        if leg.pick == "premium":
            contract = self.premiums.nearest_premium(right, expiry, session, minute, spot, leg.premium)
        else:
            atm = round(spot / STRIKE_STEP) * STRIKE_STEP
            out_of_the_money = leg.steps * STRIKE_STEP * (1 if right == "CE" else -1)
            contract = Contract(right, expiry, atm + out_of_the_money)
        found = self.premiums.price_at(contract, session, minute) if contract else None
        return (contract, found[0], not found[1]) if found else (None, None, False)

    def _exit_premium(self, trade: Trade, at_close: bool) -> tuple[float, bool, bool] | None:
        """``(price, stale, estimated)`` for closing the option."""

        assert trade.contract is not None and self.premiums is not None
        session, minute = self._moment(trade.exit)
        moment = minute + 1 if at_close else minute
        found = self.premiums.price_at(trade.contract, session, moment)
        if found:
            return found[0], not found[1] and not at_close, False
        # The index moved so far that this strike is outside the recorded range all day.
        # Deep in the money an option is worth its intrinsic value, near enough. Far out of
        # the money its last known price is the best evidence there is.
        gap = trade.exit_price - trade.contract.strike
        intrinsic = gap if trade.contract.right == "CE" else -gap
        if intrinsic > 0:
            return round(intrinsic, 2), False, True
        last = self.premiums.last_seen(trade.contract, session, moment)
        return (last, False, True) if last is not None else None

    def _settle(self, trade: Trade, at_close: bool) -> None:
        """Work out the trade's rupees and count anything unusual about its prices."""

        spec = self.spec
        if spec.option is None:
            trade.money = index_money(spec, trade.points, trade.lots)
            return
        found = self._exit_premium(trade, at_close) if trade.contract else None
        if found is None or trade.entry_premium is None:
            self.notes["unpriced"] += 1
            return
        trade.exit_premium, stale, trade.estimated = found
        trade.stale = trade.stale or stale
        self.notes["stale"] += trade.stale
        self.notes["estimated"] += trade.estimated
        trade.money = option_money(spec, spec.option, trade.entry_premium, trade.exit_premium, trade.lots)


def simulate(
    spec: StrategySpec,
    candles: IndexCandles,
    premiums: PremiumStore | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> Simulation:
    """Run one strategy. ``premiums`` is needed for option trades.

    ``should_stop`` is asked now and then; when it says yes, `Cancelled` is raised.
    """

    replay = _Replay(spec, candles, premiums)
    trades = replay.run(should_stop) if replay.end >= 0 else []
    tape = candles.tape
    first = max(spec.start, candles.first_day) if spec.start else candles.first_day
    last = session_date(tape.session[replay.end]) if replay.end >= 0 else candles.first_day
    return Simulation(spec, trades, candles, first, last, replay.notes)
