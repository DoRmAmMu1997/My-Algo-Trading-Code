"""
BTST (buy today, sell tomorrow) momentum option-buying signal generator.

Where the idea comes from
-------------------------
A podcast on the SAHI YouTube channel ("The Option Buying Strategy that
actually Works", 5 Dec 2026) argued that, from 2016 onwards, nearly all of
NIFTY's rise happened OVERNIGHT (about +39k points) while the intraday part
LOST about 19k points. An intraday option buyer therefore fights the index's
drift as well as theta. The system described there holds a cheap weekly
option overnight instead, entering only after the option has already shown
momentum.

The rules, exactly as stated in the video
-----------------------------------------
1. At 09:20, for calls and for puts separately, find the weekly option whose
   premium is CLOSEST to Rs 62.5, and accept it only if that premium sits in
   Rs 50-75. No acceptable option means that side does not trade today.
2. Place a buy-stop at 1.5x that 09:20 premium (60 -> 90). It may trigger at
   any time during the day.
3. Once bought, the stop-loss is 50% under the fill price (90 -> 45). There
   is NO target.
4. Whatever happens, sell at 09:25 on the NEXT trading day.
5. Calls and puts are independent and may both trade on the same day, but
   each side trades at most ONCE per day: after a stop, no re-entry.
6. On an expiry day use NEXT week's expiry, so nothing is force-closed at
   expiry. (Choosing that chain is the caller's job; this module only sees
   the chain it is given.)

What this module is (and is not)
--------------------------------
It is a PURE engine: no broker, no files, no clock. The caller feeds it a
chain of 09:20 premiums once per session and then 1-minute option bars, and
reads back finished trades. The backtest
(``backtest_files/btst_option_buying_backtest.py``) drives
it from expired-option history; a future live worker could drive the same
object from the live feed, so the rules can never fork between the two.

Fill conventions (1-minute bars cannot show the order of moves inside a bar)
---------------------------------------------------------------------------
- Bars are stamped with their START minute, like the Dhan CSVs. The scan
  premium is the close of the 09:20 bar, so the first bar that may trigger an
  entry is 09:21.
- Entry: the bar's high reaches the trigger. The fill is the trigger, or the
  bar's open if the bar opened above it (a gap fills worse, never better).
- Stop: the bar's low reaches the stop. The fill is the stop, or the bar's
  open if the bar opened below it.
- If the stop is touched on the very bar that filled the entry, the trade is
  counted as stopped. We cannot know the order, so we assume the worse one.
- The stop stays live overnight and during the next morning until the 09:25
  exit, so an overnight gap down is stopped at the 09:15 open.
- The time exit fills at the OPEN of the first bar at or after 09:25 on any
  later session.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from datetime import date

logger = logging.getLogger(__name__)

SIDES = ("CE", "PE")

# Leg states. A leg is born WATCHING (a pending buy-stop) and ends in exactly
# one of EXPIRED (never triggered on its own session) or CLOSED (traded).
WATCHING = "WATCHING"
OPEN = "OPEN"
CLOSED = "CLOSED"
EXPIRED = "EXPIRED"

# Exit reasons written onto every finished trade.
EXIT_STOP = "STOP"
EXIT_NEXT_DAY = "NEXT_DAY_0925"


def minute_of_day(hhmm: str) -> int:
    """Turn ``"09:20"`` into 560 (minutes after midnight)."""

    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


@dataclass(frozen=True)
class BTSTConfig:
    """Every number the strategy uses, with the video's values as defaults."""

    target_premium: float = 62.5  # pick the option whose premium is nearest this
    min_premium: float = 50.0  # ...but only if it is inside [min, max]
    max_premium: float = 75.0
    trigger_pct: float = 0.50  # buy once premium is up 50% from the 09:20 value
    stop_pct: float = 0.50  # stop 50% under the actual fill
    scan_minute: int = minute_of_day("09:20")  # close of this bar = scan premium
    exit_minute: int = minute_of_day("09:25")  # next session's exit bar
    last_entry_minute: int = minute_of_day("15:29")  # last bar a buy-stop may fill on


@dataclass(frozen=True)
class OptionBar:
    """One 1-minute OHLC bar of one option contract (minute = bar START)."""

    minute: int
    open: float
    high: float
    low: float
    close: float


@dataclass
class BTSTLeg:
    """One side's pending order and, once filled, its position.

    ``contract`` is whatever key the caller uses for a contract (the backtest
    uses ``(expiry, strike, right)``); the engine only passes it back.
    """

    side: str
    contract: Hashable
    session: date
    ref_price: float
    trigger_price: float
    state: str = WATCHING
    entry_minute: int | None = None
    entry_price: float | None = None
    stop_price: float | None = None
    exit_session: date | None = None
    exit_minute: int | None = None
    exit_price: float | None = None
    exit_reason: str | None = None

    @property
    def points(self) -> float:
        """Premium points made (exit minus entry), 0 until closed."""

        if self.entry_price is None or self.exit_price is None:
            return 0.0
        return self.exit_price - self.entry_price


def _usable(price: float) -> bool:
    """Tell whether a premium is a real, positive number (a missing quote may be 0 or NaN)."""
    return isinstance(price, (int, float)) and math.isfinite(price) and price > 0


def select_contract(
    chain: Mapping[Hashable, float], config: BTSTConfig
) -> tuple[Hashable, float] | None:
    """Pick the contract nearest ``target_premium``, or None if it is out of band.

    The nearest premium is chosen FIRST and only then checked against the band,
    as the video states: if the closest options are 77 and 49, the day is
    skipped rather than settling for something further away. A tie in distance
    goes to the lower premium so the choice never depends on dict order.
    """

    candidates = [(key, float(price)) for key, price in chain.items() if _usable(price)]
    if not candidates:
        return None
    key, price = min(
        candidates,
        key=lambda item: (abs(item[1] - config.target_premium), item[1]),
    )
    if config.min_premium <= price <= config.max_premium:
        return key, price
    return None


@dataclass
class BTSTEngine:
    """Runs the BTST rules over a stream of sessions and 1-minute bars.

    Usage, once per session:
        engine.start_session(day, {"CE": {contract: premium, ...}, "PE": {...}})
        for each minute: engine.on_minute(day, minute, {contract: OptionBar, ...})

    ``start_session`` must be called before that session's bars. Yesterday's
    open positions keep running while today's legs watch, so up to four legs
    may be live at once (two exiting at 09:25, two new ones watching).
    """

    config: BTSTConfig = field(default_factory=BTSTConfig)
    legs: list[BTSTLeg] = field(default_factory=list)

    def start_session(
        self, session: date, chains: Mapping[str, Mapping[Hashable, float]]
    ) -> dict[str, tuple[Hashable, float] | None]:
        """Run the 09:20 scan and arm one buy-stop per side that has a pick.

        Returns the pick per side (None where nothing was in band), which the
        backtest logs so a "no trade" day can be told apart from a missed one.
        """

        picks: dict[str, tuple[Hashable, float] | None] = {}
        for side in SIDES:
            pick = select_contract(chains.get(side, {}), self.config)
            picks[side] = pick
            if pick is None:
                continue
            contract, ref_price = pick
            self.legs.append(
                BTSTLeg(
                    side=side,
                    contract=contract,
                    session=session,
                    ref_price=ref_price,
                    trigger_price=ref_price * (1.0 + self.config.trigger_pct),
                )
            )
        return picks

    def active_legs(self) -> list[BTSTLeg]:
        """Legs still WATCHING or OPEN, i.e. the ones that need bars."""

        return [leg for leg in self.legs if leg.state in (WATCHING, OPEN)]

    def on_minute(self, session: date, minute: int, bars: Mapping[Hashable, OptionBar]) -> None:
        """Advance every live leg by one minute. A leg with no bar just waits."""

        for leg in self.active_legs():
            if leg.state == WATCHING and session > leg.session:
                # A buy-stop is a day order: it dies with its own session.
                leg.state = EXPIRED
                continue
            bar = bars.get(leg.contract)
            if bar is None:
                continue
            if leg.state == WATCHING:
                self._maybe_enter(leg, session, bar)
            elif leg.state == OPEN:
                self._maybe_exit(leg, session, bar)

    def force_exit(self, leg: BTSTLeg, session: date, minute: int, price: float, reason: str) -> None:
        """Close an OPEN leg at a price the caller chose (e.g. a data gap)."""

        if leg.state != OPEN:
            raise ValueError(f"force_exit needs an OPEN leg, got {leg.state}")
        self._close(leg, session, minute, price, reason)

    def closed_trades(self) -> list[BTSTLeg]:
        """Every finished trade, in the order the legs were armed."""

        return [leg for leg in self.legs if leg.state == CLOSED]

    # -- internals ---------------------------------------------------------

    def _maybe_enter(self, leg: BTSTLeg, session: date, bar: OptionBar) -> None:
        """Fill a waiting leg if this bar's high reached its buy-stop.

        The fill is the trigger price, or the bar's open when the bar already opened above it: a gap
        makes the fill worse, never better. The stop is then set below the actual fill.
        """
        cfg = self.config
        if not (cfg.scan_minute < bar.minute <= cfg.last_entry_minute):
            return
        if bar.high < leg.trigger_price:
            return
        fill = max(leg.trigger_price, bar.open)
        leg.state = OPEN
        leg.entry_minute = bar.minute
        leg.entry_price = fill
        leg.stop_price = fill * (1.0 - cfg.stop_pct)
        logger.debug("BTST %s entry %s @ %.2f (stop %.2f)", leg.side, leg.contract, fill, leg.stop_price)
        # The same bar may also have traded down through the stop; assume it did.
        if bar.low <= leg.stop_price:
            self._close(leg, session, bar.minute, leg.stop_price, EXIT_STOP)

    def _maybe_exit(self, leg: BTSTLeg, session: date, bar: OptionBar) -> None:
        """Close an open leg if it is time to sell or its stop was touched.

        The timed exit comes first: from 09:25 on any later session the leg is sold at the bar's
        open, before anything else in that bar can matter. A stop fills at the stop price, or at the
        bar's open when the bar already opened below it.
        """
        if leg.stop_price is None:  # cannot happen for an OPEN leg; stay safe
            return
        if session > leg.session and bar.minute >= self.config.exit_minute:
            self._close(leg, session, bar.minute, bar.open, EXIT_NEXT_DAY)
            return
        if bar.low <= leg.stop_price:
            self._close(leg, session, bar.minute, min(leg.stop_price, bar.open), EXIT_STOP)

    @staticmethod
    def _close(leg: BTSTLeg, session: date, minute: int, price: float, reason: str) -> None:
        """Mark a leg finished and write down when, at what price and why it was sold."""
        leg.state = CLOSED
        leg.exit_session = session
        leg.exit_minute = minute
        leg.exit_price = float(price)
        leg.exit_reason = reason
