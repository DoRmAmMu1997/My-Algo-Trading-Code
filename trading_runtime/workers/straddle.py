"""The Short Straddle VWAP worker.

`ShortStraddleVWAPWorker` SELLS the at-the-money weekly CE and PE together when
their combined price closes a 5-minute candle below its own VWAP, and buys both
back when it closes above. The rule itself lives in
`signal_generators/short_straddle_vwap_signal_generator.py`; this file only
fetches candles, picks the strike, trades and keeps the books.

It owns its two legs itself, outside `worker.pos`, so it reports them to the
session state and the dashboard through `_owned_open_positions()`. Both legs are
sold WITHOUT a protective hedge; `docs/adr/0026` records what that means for live
trading.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from ..config import (
    OPTION_INSTRUMENT_TYPE,
    SHORT_STRADDLE_CANDLE_RETRY_SECONDS,
    SHORT_STRADDLE_ENTRY_MAX_AGE_SECONDS,
    SHORT_STRADDLE_EXIT_ALERT_SECONDS,
    SHORT_STRADDLE_EXIT_RETRY_MAX_SECONDS,
    SHORT_STRADDLE_LOGIC,
    SHORT_STRADDLE_LOTS,
    SHORT_STRADDLE_MAX_LOSS,
    SHORT_STRADDLE_POLL_SECONDS,
    SHORT_STRADDLE_SQUARE_OFF_HOUR,
    SHORT_STRADDLE_SQUARE_OFF_MINUTE,
    SHORT_STRADDLE_TRADING_START_HOUR,
    SHORT_STRADDLE_TRADING_START_MINUTE,
    UNDERLYING,
    WS_TRUEUP_DELAY_SECONDS,
    LifecycleState,
    LiveLegState,
    OrderStatus,
    execution_client,
)
from ..market_data import (
    DhanBrokerClient,
    OptionSubscription,
    PaperPosition,
    SharedMarketDataStore,
    _ist_now,
    _to_int_safe,
    is_after_time,
    is_before_time,
)
from .base import (
    BasePaperStrategyWorker,
    _combined_execution_mode,
)

# The four possible answers after trying to sell one leg. They exist because "did
# the order work?" is not a yes/no question: each answer needs a different next step.
_SOLD = "SOLD"  # the full quantity is open (or paper mode filled it)
_REFUSED = "REFUSED"  # the broker said no and NOTHING was sold: safe to simulate
_PARTIAL = "PARTIAL"  # the order is finished, but only a KNOWN part of it was sold
_UNCLEAR = "UNCLEAR"  # we do not know what was sold, so nothing may be assumed


@dataclass
class _StraddleLeg:
    """One leg on its way into a trade: the contract, its price and its live order.

    It lives only for the duration of one entry. Once the leg is sold, a
    `PaperPosition` in the worker's books takes over.
    """

    side: str  # "CE" or "PE"
    contract: dict  # what OptionsContractResolver returned (strike, expiry, ids, lot size)
    price: float  # the option's price just before we sell
    price_is_fresh: bool  # False means "old price": fine on paper, refused live
    # The price subscription this entry opened, so it can be cancelled if no trade
    # follows. None when we were already subscribed (nothing of ours to cancel).
    feed_key: tuple[str, int] | None
    # The order form handed to `_place_real_leg`. That method also WRITES to it:
    # "live_leg" becomes the broker-side record of what was really sold.
    order: dict = field(default_factory=dict)
    mode: str = "PAPER"  # PAPER, LIVE or PAPER_FALLBACK, for logs and Telegram


@dataclass(frozen=True)
class _LegExit:
    """How one leg was bought back, remembered until the other leg is flat too.

    Usually both legs close together and this lives for a moment. It matters when
    one buy-back fails: the finished leg must not be bought twice, and its result
    must not be lost while the other leg is retried.
    """

    price: float  # the broker's fill price, or the market price on paper
    quality: str  # how good that price is as evidence (a PRICE_QUALITY_* label)
    mode: str  # PAPER, LIVE or PAPER_FALLBACK


class ShortStraddleVWAPWorker(BasePaperStrategyWorker):
    """
    Intraday short straddle on NIFTY weekly options, driven by its own VWAP.

    BEGINNER-FRIENDLY OVERVIEW
    --------------------------
    Selling a straddle means collecting the premium of one call AND one put at
    the same strike. We keep the money if NIFTY stays quiet and the pair gets
    cheaper; we lose if NIFTY moves hard either way, and that loss has no
    built-in ceiling. SHORT_STRADDLE_MAX_LOSS (checked on every poll) is the
    only brake between two candle closes.

    Example: sell the 25,000 CE at 100 and the 25,000 PE at 90, so we received 190
    points. If the pair later costs 170 to buy back, we keep 20 points x 65 units =
    Rs 1,300. If it costs 230, we lose 40 points x 65 = Rs 2,600.

    THE RULE, once per completed 5-minute candle (09:20 is the first decision)
    -------------------------------------------------------------------------
    - Flat, and CE close + PE close is BELOW the pair's VWAP -> SELL both.
    - In a trade, and it is ABOVE the VWAP -> BUY both back.
    - Unlimited re-entries, but at most ONE action per candle.
    - 15:15: close whatever is open and stop for the day.

    WHICH STRIKE
    ------------
    While flat, every candle looks at the strike nearest NIFTY right now, with
    that strike's own VWAP rebuilt from 09:15. While in a trade, the strike stays
    locked until the exit. Expiry is always the current week's.

    WHY OVERRIDE run() INSTEAD OF USING THE BASE LOOP
    -------------------------------------------------
    The base loop reacts to NIFTY candles. This strategy needs two OPTION candle
    series instead, fetched once per 5-minute close, so `run()` keeps the shared
    risk / cutoff / feed-health steps and replaces only the signal step (the same
    reasoning as the Long Strangle and Delta-0.2 workers).

    LIVE SAFETY (docs/adr/0026)
    ---------------------------
    - Nothing is sold until both legs are known to be tradable at the broker.
    - Never hold one leg on purpose: if the CE sold and the PE did not, the CE is
      bought back at once and that real round trip is booked like any trade.
    - A leg whose broker answer is unclear is never adopted as a position; the
      shared orphan sweep closes it and the shared freeze blocks new entries. It
      still counts towards the loss limit, at its worst, and is booked like any
      trade once the broker has said what happened.
    - An exit tries BOTH legs even when one fails, never buys back a leg that is
      already flat, and is retried until both are flat (with growing pauses).
    """

    strategy_name = "ShortStraddleVWAP"
    timeframe = "1"
    poll_seconds = SHORT_STRADDLE_POLL_SECONDS
    lots = SHORT_STRADDLE_LOTS
    max_loss = SHORT_STRADDLE_MAX_LOSS
    trading_start_hour = SHORT_STRADDLE_TRADING_START_HOUR
    trading_start_minute = SHORT_STRADDLE_TRADING_START_MINUTE
    square_off_hour = SHORT_STRADDLE_SQUARE_OFF_HOUR
    square_off_minute = SHORT_STRADDLE_SQUARE_OFF_MINUTE
    # A leftover leg here is an unprotected SHORT option, so retry its close
    # sooner than the shared 60 seconds, which was chosen for bought hedges.
    ORPHAN_UNWIND_RETRY_SECONDS = 10.0

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Start flat: two empty legs, no exit in progress and no candle decided yet."""
        super().__init__(store, stop_event, broker)
        # The base class's single `self.pos` stays flat and unused.
        self.ce_pos = PaperPosition()
        self.pe_pos = PaperPosition()
        # Legs already bought back while the OTHER leg is still open.
        self._leg_exits: dict[str, _LegExit] = {}
        # Legs whose SELL never got a clear answer, by ledger exposure id. The
        # shared orphan sweep closes them; this remembers what WE need to value
        # and book them (contract, price at entry). One leaves this dictionary
        # exactly once, when the broker has proven it flat, and only then can it
        # be booked. That is what rules out booking it twice.
        self._unclear_legs: dict[str, _StraddleLeg] = {}
        # Set when an exit begins, cleared when both legs are flat. While it is
        # set, the exit is retried and no new decision is made.
        self._pending_exit_reason: str | None = None
        # Failed tries of the exit in progress, and the earliest time of the next
        # one. All `_ts` values here are `time.monotonic()` seconds: a clock that
        # only moves forward, so a corrected system time cannot stretch a wait.
        self._exit_tries = 0
        self._next_exit_try_ts = 0.0
        self._next_exit_alert_ts = 0.0
        # START time of the newest 5-minute candle already decided on.
        # Remembering it is what limits us to one action per candle.
        self._decided_bar: pd.Timestamp | None = None
        # Earliest time to ask Dhan again for a candle that had not arrived.
        self._next_candle_fetch_ts = 0.0
        # Candle we already warned about, so one problem is logged once.
        self._warned_bar: pd.Timestamp | None = None
        # Telemetry for the end-of-day summary line.
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    # ------------------------------------------------------------------
    # Books and risk (two legs, not self.pos)
    # ------------------------------------------------------------------
    def _open_legs(self) -> tuple[tuple[str, PaperPosition], ...]:
        """The legs currently in the books, as (side, position) pairs."""

        return tuple((side, pos) for side, pos in (("CE", self.ce_pos), ("PE", self.pe_pos)) if pos.active)

    def _paper_positions_active(self) -> bool:
        """Return whether either straddle leg is still in the books."""

        return bool(self._open_legs())

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Legs that are really still open; one already bought back is left out."""

        return tuple((f"{side.lower()}_pos", pos) for side, pos in self._open_legs() if side not in self._leg_exits)

    def _get_open_position_pnl(self) -> float:
        """Live profit or loss of the open straddle.

        Both legs were SOLD, so each earns (entry - current price) x quantity. A
        leg that was already bought back uses its real buy-back price instead of
        the market price, which no longer matters for it.
        """
        total = 0.0
        for side, pos in self._open_legs():
            closed = self._leg_exits.get(side)
            price = (
                closed.price
                if closed is not None
                else self._get_option_ltp(
                    pos.option_exchange_segment, pos.option_security_id, fallback=pos.entry_trade_price
                )
            )
            total += (pos.entry_trade_price - price) * pos.quantity
        return float(total + self._unclear_legs_pnl())

    def _unclear_legs_pnl(self) -> float:
        """Loss the still-unanswered orders may already have caused; never a profit
        that is not certain.

        Example: we tried to sell 65 PE at 90 and got no answer. If the PE now costs
        100, we may be losing 10 x 65 = Rs 650, so -650 counts. If it costs 80, we
        may be up 650 or may hold nothing at all, so 0 counts.
        """
        total = 0.0
        for exposure_id, leg in self._unclear_legs.items():
            state = self.store.execution_ledger.get(exposure_id)
            sold_at = state.entry_average_fill_price or leg.price
            now_at = self._get_option_ltp(
                str(leg.contract["exchange_segment"]), int(leg.contract["security_id"]), fallback=sold_at
            )
            # Between what is confirmed sold and what might have been sold, take
            # whichever gives the worse result.
            certain = state.filled_quantity
            possible = max(certain, state.risk_quantity)
            total += min((sold_at - now_at) * certain, (sold_at - now_at) * possible)
        return total

    def summary_text(self) -> str:
        """One-line end-of-day summary (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | Exits={self.exit_count} | "
            f"Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Main worker loop, every SHORT_STRADDLE_POLL_SECONDS until shutdown.

        Per poll, in order: shutdown requests, max loss, 15:15 cutoff, feed
        health, pre-open wait, then either finish an exit already in progress or
        decide on a newly completed candle. One bad poll (for example a network
        error) is logged and never ends the worker's day.
        """
        self.log.info("Starting %s strategy worker.", self.strategy_name)
        while self.lifecycle.snapshot().state is not LifecycleState.STOPPED:
            try:
                if self._run_shutdown_cycle_if_requested():
                    self._wait_for_shutdown_retry()
                    continue

                breached, total_pnl, open_pnl = self.is_max_loss_breached()
                if breached:
                    self.handle_max_loss_and_stop(total_pnl, open_pnl)
                    continue

                if is_after_time(self.square_off_hour, self.square_off_minute):
                    self.handle_square_off_and_stop()
                    continue

                if self._handle_market_data_health():
                    self.wait_for_next_poll()
                    continue

                if is_before_time(self.trading_start_hour, self.trading_start_minute):
                    if not self.preopen_wait_logged:
                        self.log.info(
                            "Before start time (%02d:%02d). Waiting for the first 5-minute candle.",
                            self.trading_start_hour,
                            self.trading_start_minute,
                        )
                        self.preopen_wait_logged = True
                    self.wait_for_next_poll()
                    continue
                self.preopen_wait_logged = False

                self._trade_step()
            except Exception as exc:
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)

    def _trade_step(self) -> None:
        """Finish an unfinished exit first; only then look at a new candle.

        The order matters: while an exit is unfinished we are holding something we
        already decided to get rid of, so no signal may distract from closing it.
        """

        if self._pending_exit_reason is not None:
            # The pause between tries grows (see `_schedule_exit_retry`), so most
            # polls of a long broker refusal simply pass through here.
            if time.monotonic() >= self._next_exit_try_ts:
                self.exit_position(self._pending_exit_reason)
            return
        if len(self._open_legs()) == 1:
            # A straddle has two legs or none. One leg with no exit in progress
            # means an entry was interrupted, so it is a naked option nobody
            # chose to hold. Close it instead of waiting for a signal that cannot
            # be computed from a single leg.
            self.exit_position("ONE_LEG_ONLY")
            return
        self._decide_on_completed_candle()

    # ------------------------------------------------------------------
    # Signal: one decision per completed 5-minute candle
    # ------------------------------------------------------------------
    def _decide_on_completed_candle(self) -> None:
        """Fetch the two option series for the newest finished candle and act on it.

        A candle that has not arrived yet is asked for again every few seconds.
        While flat we give up after SHORT_STRADDLE_ENTRY_MAX_AGE_SECONDS, because
        a price that old is no longer the signal; an EXIT is honoured however
        late it comes.

        Timeline of one candle (the 09:20 one):

            09:20:00-09:24:59  the candle is being printed; nothing to do
            09:25:00           it closes
            09:25:05           Dhan's last minute counts as final: fetch and decide
            09:25:10, :15 ...  asked again if a minute was still missing
            09:26:00           too old to open a trade on; an exit keeps trying
        """
        # Candle times are plain IST times without a timezone label, so drop the
        # label from the clock too; pandas refuses to compare the two kinds.
        now = pd.Timestamp(_ist_now()).tz_localize(None)
        bar_close = now.floor(f"{SHORT_STRADDLE_LOGIC.BAR_MINUTES}min")
        bar_start = bar_close - pd.Timedelta(minutes=SHORT_STRADDLE_LOGIC.BAR_MINUTES)
        if bar_start == self._decided_bar or bar_start.time() < SHORT_STRADDLE_LOGIC.SESSION_OPEN:
            return
        # Dhan can still revise a minute just after it ends; wait the same few
        # seconds the central fetcher does before calling a candle official.
        if now < bar_close + pd.Timedelta(seconds=WS_TRUEUP_DELAY_SECONDS):
            return
        in_position = self._paper_positions_active()
        if not in_position and self._entry_is_stale(bar_close):
            # For example after a restart at 11:03: skip the 10:55 candle quietly
            # and wait for the one that closes at 11:05.
            self._decided_bar = bar_start
            return
        if time.monotonic() < self._next_candle_fetch_ts:
            return
        self._next_candle_fetch_ts = time.monotonic() + SHORT_STRADDLE_CANDLE_RETRY_SECONDS

        pair = self._held_pair() if in_position else self._pick_atm_pair()
        if pair is None:
            return
        ce, pe = pair
        try:
            ce_candles = self._fetch_option_candles(ce)
            if in_position:
                # This request ran on our own thread and may have taken up to its
                # 10-second timeout. Look at the loss limit before starting the
                # second one, because nothing else protects an open straddle.
                breached, total_pnl, open_pnl = self.is_max_loss_breached()
                if breached:
                    self.handle_max_loss_and_stop(total_pnl, open_pnl)
                    return
            frame = SHORT_STRADDLE_LOGIC.build_straddle_frame(
                ce_candles, self._fetch_option_candles(pe), as_of=bar_close
            )
        except Exception as exc:  # noqa: BLE001 - retried; the max-loss check keeps running
            self._warn_once_per_candle(bar_start, in_position, f"candle fetch failed: {exc}")
            return
        signal = SHORT_STRADDLE_LOGIC.get_straddle_signal(frame, bar_start, in_position=in_position)
        if not signal.ready:
            self._warn_once_per_candle(bar_start, in_position, signal.reason)
            return

        self._decided_bar = bar_start
        self.log.info(
            "CANDLE %s | Action=%s | Combined=%.2f | VWAP=%.2f | InTrade=%s",
            f"{bar_start:%H:%M}",
            signal.action,
            signal.comb_close,
            signal.vwap,
            in_position,
        )
        if signal.action == SHORT_STRADDLE_LOGIC.EXIT:
            self.signal_count += 1
            self.exit_position(signal.reason)
        elif signal.action == SHORT_STRADDLE_LOGIC.ENTER:
            self.signal_count += 1
            if self._entry_is_stale(bar_close):
                self.log.warning("Entry skipped: the candle data arrived too late to act on.")
                return
            self._enter_straddle(ce, pe)

    def _entry_is_stale(self, bar_close: pd.Timestamp) -> bool:
        """True once a candle closed too long ago to open a new trade on it."""

        age = pd.Timestamp(_ist_now()).tz_localize(None) - bar_close
        return age > pd.Timedelta(seconds=SHORT_STRADDLE_ENTRY_MAX_AGE_SECONDS)

    def _warn_once_per_candle(self, bar_start: pd.Timestamp, in_position: bool, why: str) -> None:
        """Say once per candle that its data is not usable yet (it is retried quietly)."""

        if self._warned_bar == bar_start:
            return
        self._warned_bar = bar_start
        self.log.warning(
            "Candle %s is not usable yet (%s); retrying. %s",
            f"{bar_start:%H:%M}",
            why,
            "The open straddle is HELD; only the max-loss limit protects it meanwhile." if in_position else "Flat.",
        )

    def _pick_atm_pair(self) -> tuple[dict, dict] | None:
        """The current-week CE and PE at the strike nearest NIFTY right now."""

        spot = self._get_underlying_spot(fallback=0.0)
        if spot <= 0:
            self.log.warning("Straddle strike not picked: NIFTY spot price unavailable.")
            return None
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
            ce = self.contract_resolver.get_atm_option(spot, "LONG", expiry_date=expiry)
            pe = self.contract_resolver.get_atm_option(spot, "SHORT", expiry_date=expiry)
        except Exception as exc:  # noqa: BLE001 - a listing gap must not end the day
            self.log.warning("Straddle strike not picked: %s", exc)
            return None
        # The resolver falls back to the nearest LISTED strike separately for
        # each side. Two different strikes would be a strangle, not a straddle.
        if ce["strike"] != pe["strike"]:
            self.log.warning("Straddle skipped: CE %.0f and PE %.0f differ.", ce["strike"], pe["strike"])
            return None
        return ce, pe

    def _held_pair(self) -> tuple[dict, dict]:
        """The two contracts we are short, which stay locked until the exit."""

        ce, pe = (
            {"security_id": pos.option_security_id, "exchange_segment": pos.option_exchange_segment}
            for pos in (self.ce_pos, self.pe_pos)
        )
        return ce, pe

    def _fetch_option_candles(self, contract: dict) -> pd.DataFrame:
        """Official 1-minute candles WITH volume for one option."""

        return self.broker.fetch_index_1m_ohlc(
            security_id=int(contract["security_id"]),
            exchange_segment=str(contract["exchange_segment"]),
            instrument_type=OPTION_INSTRUMENT_TYPE,
            # The answer covers several days; one odd candle last week must not
            # block today. A dropped minute of today simply counts as missing.
            drop_impossible=True,
            include_volume=True,
        )

    # ------------------------------------------------------------------
    # Entry: both legs or neither
    # ------------------------------------------------------------------
    def _enter_straddle(self, ce: dict, pe: dict) -> bool:
        """SELL the CE, then the PE. Returns True when a straddle was opened.

        Every way this can go, in live mode:

            a leg is not tradable for us  -> send nothing; simulate on paper
            CE refused, nothing sold      -> simulate the whole straddle on paper
            CE partly sold                -> buy that part back; the PE is not sent
            CE unclear (no reply)         -> no trade; close what may be open
            CE sold, PE sold              -> live straddle
            CE sold, PE refused           -> buy the CE back, then simulate on paper
            CE sold, PE partly sold       -> buy both back
            CE sold, PE unclear           -> buy the CE back; close what may be open

        "Simulate on paper" is the runner's normal fallback: the strategy's record
        continues, but it is marked PAPER_FALLBACK and no order is ever sent for it.
        """
        if not self._market_data_entries_allowed():
            return False
        if self._orphan_live_legs:
            self.log.error("Straddle entry skipped: an earlier live leg is still being closed.")
            return False
        legs = self._price_legs(ce, pe)
        if legs is None:
            return False
        ce_leg, pe_leg = legs
        obstacle = self._live_obstacle(legs)
        if obstacle:
            self.log.warning("No live order sent (%s); simulating this straddle on paper.", obstacle)
            self._open_position([ce_leg, pe_leg], mode="PAPER_FALLBACK", live=False)
            return True

        ce_outcome = self._sell_leg(ce_leg)
        if ce_outcome == _UNCLEAR:
            self._release_unused_feeds(ce_leg, pe_leg)
            return False
        if ce_outcome == _REFUSED:
            # Nothing was sold, so the whole pair is simulated. The PE is not
            # sent: one real leg and one paper leg would be a naked short.
            self._open_position([ce_leg, pe_leg], mode=ce_leg.mode, live=False)
            return True

        # With only part of the CE sold there is no straddle to complete, so the
        # PE is not even tried.
        pe_outcome = self._sell_leg(pe_leg) if ce_outcome == _SOLD else ""
        if pe_outcome == _SOLD:
            self._open_position([ce_leg, pe_leg], mode=pe_leg.mode, live=True)
            return True

        # We hold something, but not a straddle. Book exactly what was sold as a
        # real position and leave through the normal exit, so its P&L, retries,
        # alerts and shutdown handling are the same tested path as every other
        # close, and its loss counts towards the daily limit.
        sold = [ce_leg, pe_leg] if pe_outcome == _PARTIAL else [ce_leg]
        self.log.error("Straddle incomplete (CE %s, PE %s); buying back.", ce_outcome, pe_outcome or "not sent")
        self._open_position(sold, mode=ce_leg.mode, live=True)
        self.exit_position("PE_LEG_FAILED" if pe_outcome else "CE_PARTIAL_FILL")
        if pe_outcome == _REFUSED and not self._paper_positions_active() and not self._orphan_live_legs:
            self._open_position([ce_leg, pe_leg], mode=pe_leg.mode, live=False)
            return True
        self._release_unused_feeds(ce_leg, pe_leg)
        return False

    def _release_unused_feeds(self, *legs: _StraddleLeg) -> None:
        """Cancel the price feeds of a failed entry, except where a leg may be open.

        A leg that is still in the books (its buy-back failed) or still waiting for
        the broker's answer keeps its feed. The loss limit reads that price; without
        updates it would go on judging a naked short by a frozen one.
        """

        in_books = {side for side, _pos in self._open_legs()}
        waiting = {leg.side for leg in self._unclear_legs.values()}
        for leg in legs:
            if leg.side not in in_books | waiting:
                self._release_feed_legs(leg.feed_key)

    def _live_obstacle(self, legs: tuple[_StraddleLeg, ...]) -> str:
        """Why this pair cannot be sold live, or "" when nothing stands in the way.

        `_place_real_leg` makes the same two checks for each leg, but one leg at a
        time: a PE it refuses would only be discovered AFTER the CE was sold, and
        every such signal would pay for a pointless round trip. So look at both
        legs first. Paper mode sends no orders and has no obstacles.
        """

        if not self.live_trading:
            return ""
        if execution_client is None:
            return "the broker client is unavailable"
        for leg in legs:
            try:
                symbol = execution_client.resolve_option_symbol(
                    underlying=UNDERLYING,
                    expiry=leg.order["expiry"],
                    option_type=leg.side,
                    strike=leg.order["strike"],
                )
            except Exception as exc:  # noqa: BLE001 - an unreadable symbol list is an obstacle too
                return f"{leg.side} symbol lookup failed: {exc}"
            if not symbol:
                return f"the broker does not list the {leg.side}"
            # ADR-0023: a contract the operator already holds by hand in this
            # account is never traded by the runner.
            if symbol in self.store.declared_carried_symbols:
                return f"the {leg.side} is one of the operator's own carried legs"
        return ""

    def _price_legs(self, ce: dict, pe: dict) -> tuple[_StraddleLeg, _StraddleLeg] | None:
        """Subscribe and price both legs BEFORE either is sold, or give up cleanly.

        Returns None, with every subscription this call opened cancelled again,
        when a price or lot size is unusable. Finding that out after the first
        order would be too late.
        """

        correlation_id = uuid.uuid4().hex[:8].upper()
        legs: list[_StraddleLeg] = []
        for side, contract in (("CE", ce), ("PE", pe)):
            price, is_fresh, feed_key = self._subscribe_then_price(contract)
            leg = _StraddleLeg(side, contract, float(price), is_fresh, feed_key)
            leg.order = {
                "option_type": side,
                "strike": float(contract["strike"]),
                "expiry": contract["expiry_date"],
                "quantity": _to_int_safe(contract["lot_size"], 0) * self.lots,
                "dhan_symbol": str(contract["trading_symbol"]),
                # One basket id for the audit trail, separate roles per leg.
                "role": "C" if side == "CE" else "P",
                "correlation_id": correlation_id,
            }
            legs.append(leg)

        problem = ""
        if any(leg.price <= 0 for leg in legs):
            problem = "an option price is unavailable"
        elif any(leg.order["quantity"] <= 0 for leg in legs):
            problem = "a lot size is invalid"
        elif self.live_trading and not all(leg.price_is_fresh for leg in legs):
            problem = "an option price is stale (live only)"
        if problem:
            self.log.warning("Straddle entry skipped: %s.", problem)
            self._release_feed_legs(*(leg.feed_key for leg in legs))
            return None
        return legs[0], legs[1]

    def _sell_leg(self, leg: _StraddleLeg) -> str:
        """Send one opening SELL and sort the broker's answer into the four cases.

        This never raises. When it runs for the PE, a real CE is already sold but
        not yet in the books; an exception escaping here would skip the lines that
        buy it back.
        """

        try:
            result = self._place_real_leg("SELL", leg.order, opens_exposure=True)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            self.log.exception("Selling the %s raised; treating the outcome as unclear: %s", leg.side, exc)
            self._await_broker_answer(leg)
            return _UNCLEAR
        leg.mode = self._exec_mode_tag(result)
        state = leg.order.get("live_leg")
        if not isinstance(state, LiveLegState):
            # Paper mode, or a live order stopped before it reached the broker.
            if self._is_confirmed_fill(result):
                return _SOLD
            return _REFUSED if self._is_explicit_zero_fill_rejection(result) else _UNCLEAR
        if state.entry_complete:
            return _SOLD
        if state.broker_confirmed_flat:
            return _REFUSED if self._is_explicit_zero_fill_rejection(result) else _UNCLEAR
        if not state.exposure_indeterminate:
            # The order is finished and we know exactly how much was sold. From
            # here on that part is what this leg IS, so P&L and buy-back use it.
            leg.order["quantity"] = state.confirmed_live_quantity
            return _PARTIAL
        # The order may still fill, so its size is unknown. Hand it to the shared
        # orphan sweep, which waits for the broker's final word before closing,
        # and let it look right now instead of on the next retry slot.
        self._await_broker_answer(leg)
        self._sweep_orphan_live_legs(force=True)
        return _UNCLEAR

    # ------------------------------------------------------------------
    # Orders the broker has not answered clearly
    # ------------------------------------------------------------------
    def _await_broker_answer(self, leg: _StraddleLeg) -> None:
        """Give an unclear leg to the shared sweep and keep our own note of it.

        Does nothing when no live record exists or it is already proven flat: then
        no order of ours can be open.
        """

        state = leg.order.get("live_leg")
        if isinstance(state, LiveLegState) and not state.broker_confirmed_flat:
            self._unclear_legs[state.exposure_id] = leg
            self._track_orphan_live_leg(leg.order)

    def _sweep_orphan_live_legs(self, *, force: bool = False) -> None:
        """Run the shared sweep, then book every unclear leg it has proven flat.

        The shared sweep asks the broker again and buys back whatever was sold, but
        it knows nothing about P&L. Without this step a real loss would be missing
        from the reports AND from the daily limit, and trading would go on.

        Every path that closes such a leg (the run loop, shutdown, a feed outage)
        goes through this method, so this is the one place that has to book it.
        """

        super()._sweep_orphan_live_legs(force=force)
        for exposure_id, leg in tuple(self._unclear_legs.items()):
            state = self.store.execution_ledger.get(exposure_id)
            if not state.broker_confirmed_flat:
                continue
            # Forget it first: whatever happens below, it cannot be booked again.
            del self._unclear_legs[exposure_id]
            try:
                self._book_answered_leg(leg, state)
            except Exception as exc:  # noqa: BLE001 - called outside the run loop's safety net
                self.log.exception("Booking the reconciled %s leg failed: %s", leg.side, exc)

    def _book_answered_leg(self, leg: _StraddleLeg, state: LiveLegState) -> None:
        """Record the round trip of a leg that is now proven flat, if there was one."""

        if state.filled_quantity <= 0:
            self.log.info("The unclear %s order turned out unfilled; nothing to book.", leg.side)
            self.store.unregister_option_subscription(
                str(leg.contract["exchange_segment"]),
                int(leg.contract["security_id"]),
                owner_id=self._execution_owner_id,
            )
            return
        # Write it into the books as the position it really was, then leave through
        # the normal exit. That sees the leg is already flat, sends no order, and
        # books it at the broker's own prices. If the other leg of this entry is
        # still being bought back, both are booked together when that one is flat.
        leg.order["quantity"] = state.filled_quantity
        leg.order["live_leg"] = state
        self._open_position([leg], mode="LIVE", live=True)
        self.exit_position("LATE_BROKER_ANSWER")

    def _open_position(self, legs: list[_StraddleLeg], *, mode: str, live: bool) -> None:
        """Write the sold legs into the books and announce the entry once.

        ``live=False`` books a simulated position: any broker record on the leg is
        ignored, so the later exit sends no order. ``legs`` normally holds both
        legs; a single one is only booked to be bought back straight away.
        """

        event_legs: list[dict[str, Any]] = []
        spot = self._get_underlying_spot(fallback=0.0)
        for leg in legs:
            contract = leg.contract
            segment, security_id = str(contract["exchange_segment"]), int(contract["security_id"])
            state = leg.order.get("live_leg") if live else None
            live_leg = state if isinstance(state, LiveLegState) else None
            price, quality = self._accounting_price(
                live_leg, leg.price, mark_is_fresh=leg.price_is_fresh, phase="ENTRY"
            )
            # Keep this option's price refreshing for as long as we are short.
            self.store.register_option_subscription(
                OptionSubscription(
                    security_id=security_id,
                    exchange_segment=segment,
                    trading_symbol=str(contract["trading_symbol"]),
                    right=leg.side,
                    strike=float(contract["strike"]),
                    expiry=contract["expiry_date"],
                ),
                owner_id=self._execution_owner_id,
            )
            position = PaperPosition(
                active=True,
                direction="STRADDLE",
                symbol=str(contract["trading_symbol"]),
                quantity=int(leg.order["quantity"]),
                entry_order_id=self._next_paper_order_id("SELL"),
                entry_underlying=float(spot),
                entry_trade_price=float(price),
                entry_price_quality=quality,
                entry_timestamp=datetime.now(),
                option_security_id=security_id,
                option_exchange_segment=segment,
                option_right=leg.side,
                option_strike=float(contract["strike"]),
                option_expiry=contract["expiry_date"],
                option_lot_size=_to_int_safe(contract["lot_size"], 0),
                option_opening_side="SELL",
                live_leg=live_leg,
            )
            if leg.side == "CE":
                self.ce_pos = position
            else:
                self.pe_pos = position
            event_legs.append(
                {
                    "symbol": position.symbol,
                    "side": "SELL",
                    "right": leg.side,
                    "strike": position.option_strike,
                    "entry_price": position.entry_trade_price,
                    "entry_price_quality": quality,
                }
            )

        self.entry_submit_count += 1
        first = legs[0].contract
        quantity = int(legs[0].order["quantity"])
        expiry_txt = first["expiry_date"].isoformat()
        self.log.info(
            "ENTRY SHORT STRADDLE | Mode=%s | Strike=%.0f | Expiry=%s | Qty=%s | Spot=%.2f | %s | Credit=%.2f",
            mode,
            first["strike"],
            expiry_txt,
            quantity,
            spot,
            " + ".join(f"{leg['right']} {leg['entry_price']:.2f}" for leg in event_legs),
            sum(leg["entry_price"] for leg in event_legs),
        )
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": mode,
                "direction": "STRADDLE",
                "lots": self.lots,
                "lot_size": _to_int_safe(first["lot_size"], 0),
                "quantity": quantity,
                "spot": spot,
                "expiry": expiry_txt,
                "legs": event_legs,
            }
        )

    # ------------------------------------------------------------------
    # Exit: keep going until both legs are flat, then book once
    # ------------------------------------------------------------------
    def exit_position(self, reason: str) -> None:
        """Buy back every open leg. Used by the signal, max loss, 15:15 and shutdown.

        The profit or loss is booked only when all legs are flat. Until then the
        position stays in the books and `run()` (or the shutdown cycle) calls
        this again; the FIRST reason is kept, since that is why we are leaving.

        Example of a difficult exit: the CE buy-back is rejected, the PE fills.

            try 1  CE rejected, PE bought back  -> PE remembered in `_leg_exits`
            try 2  only the CE is sent; it fills -> both flat, one trade booked
        """
        if not self._paper_positions_active():
            return
        if self._pending_exit_reason is None:
            self._pending_exit_reason = reason
        for side, pos in self._open_legs():
            if side in self._leg_exits:
                continue  # already flat: buying again would open a long
            try:
                self._close_leg(side, pos)
            except Exception as exc:  # noqa: BLE001 - the other leg must still be closed
                self.log.exception("Closing the %s leg raised; it will be retried: %s", side, exc)
        still_open = [(side, pos) for side, pos in self._open_legs() if side not in self._leg_exits]
        if still_open:
            self._schedule_exit_retry()
            self._report_unfinished_exit(still_open)
            return
        self._book_closed_straddle(self._pending_exit_reason)

    def _schedule_exit_retry(self) -> None:
        """Wait longer after every failed try: one poll, then double, up to 30 seconds.

        A refusal often clears within seconds, so the first retry is quick. One that
        lasts (no margin, a price limit) would otherwise mean two orders every two
        seconds, and brokers limit orders per minute and per day. Using that up here
        could stop every OTHER strategy from closing its trades.

        Only the retries of `_trade_step` wait for this. Max loss, the 15:15
        square-off and shutdown call `exit_position` themselves on the shared
        shutdown schedule.
        """

        self._exit_tries += 1
        # The exponent is capped so a very long outage cannot build a huge number.
        pause = self.poll_seconds * 2 ** min(self._exit_tries - 1, 10)
        self._next_exit_try_ts = time.monotonic() + min(pause, SHORT_STRADDLE_EXIT_RETRY_MAX_SECONDS)

    def _close_leg(self, side: str, pos: PaperPosition) -> None:
        """Buy one leg back and remember the fill, but only once it is proven flat.

        "Proven" means the broker confirmed the whole quantity. An accepted order is
        not a fill (ADR-0003), so without that proof this returns with nothing
        recorded and the leg counts as open.
        """

        had_live_leg = pos.live_leg is not None
        if had_live_leg:
            order = {
                "option_type": pos.option_right,
                "strike": pos.option_strike,
                "expiry": pos.option_expiry,
                "quantity": pos.quantity,
                "dhan_symbol": pos.symbol,
                "live_leg": pos.live_leg,
            }
            # Order first, price afterwards: a slow price lookup must never delay
            # closing a real short.
            result = self._place_real_leg("BUY", order, opens_exposure=False)
            refreshed = order["live_leg"]
            if isinstance(refreshed, LiveLegState):
                pos.live_leg = refreshed
            if pos.live_leg is None or not pos.live_leg.broker_confirmed_flat:
                return
        else:
            # A paper leg (or a live entry the broker refused) has nothing to buy
            # back. Sending a real BUY here would open a brand-new long.
            result = self._synthetic_order_result(
                pos.quantity, OrderStatus.FILLED, "No live leg was open.", broker_state="PAPER"
            )
        mark, is_fresh = self._get_dealable_option_ltp(pos.option_exchange_segment, pos.option_security_id)
        if mark <= 0:
            mark, is_fresh = pos.entry_trade_price, False
        price, quality = self._accounting_price(pos.live_leg, mark, mark_is_fresh=is_fresh, phase="EXIT")
        pos.exit_price_quality = quality
        self._leg_exits[side] = _LegExit(
            price=float(price),
            quality=quality,
            mode=self._exec_mode_tag(result, live_legs_open=had_live_leg, is_exit=True),
        )

    def _report_unfinished_exit(self, still_open: list[tuple[str, PaperPosition]]) -> None:
        """Log and alert that a live exit is incomplete (at most every 30 seconds)."""

        if time.monotonic() < self._next_exit_alert_ts:
            return
        self._next_exit_alert_ts = time.monotonic() + SHORT_STRADDLE_EXIT_ALERT_SECONDS
        self.log.error(
            "LIVE EXIT NOT FLAT | %s | Reason=%s | still open: %s | retrying.",
            self.strategy_name,
            self._pending_exit_reason,
            ", ".join(pos.symbol for _side, pos in still_open),
        )
        self.publish_trade_event(
            {
                "action": "EXIT_FAILED",
                "mode": "LIVE_INDETERMINATE",
                "direction": "STRADDLE",
                "reason": self._pending_exit_reason,
                "legs": [
                    {"symbol": pos.symbol, "side": "BUY", "right": side, "strike": pos.option_strike}
                    for side, pos in still_open
                ],
            }
        )

    def _book_closed_straddle(self, reason: str) -> None:
        """Both legs are flat: record the profit or loss once and reset to flat.

        The whole straddle counts as ONE trade, with one P&L figure for both legs.
        """

        closed = self._open_legs()
        # Sold first, bought later: a leg earns when its price FELL, hence
        # entry minus exit. Each leg uses its own quantity.
        pnl = sum((pos.entry_trade_price - self._leg_exits[side].price) * pos.quantity for side, pos in closed)
        # Real if any leg was; "PAPER" and "PAPER_FALLBACK" pass through as they are.
        modes = [self._leg_exits[side].mode for side, _pos in closed]
        mode = modes[0] if len(set(modes)) == 1 else _combined_execution_mode(modes)
        self.realized_pnl += pnl
        self.completed_trades += 1
        self.exit_count += 1

        first = closed[0][1]
        expiry_txt = first.option_expiry.isoformat() if first.option_expiry is not None else "NA"
        self.log.info(
            "EXIT SHORT STRADDLE | Mode=%s | Strike=%.0f | Qty=%s | Reason=%s | %s | P&L=%.2f | CumPnL=%.2f",
            mode,
            first.option_strike,
            first.quantity,
            reason,
            " + ".join(
                f"{side} {pos.entry_trade_price:.2f}->{self._leg_exits[side].price:.2f}" for side, pos in closed
            ),
            pnl,
            self.realized_pnl,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT | Strike={first.option_strike:.0f} | "
            f"Qty={first.quantity} | Reason={reason} | P&L={self._color_pnl_text(pnl)}"
        )
        event = {
            "action": "EXIT",
            "mode": mode,
            "exit_order_failed": False,
            "direction": "STRADDLE",
            "reason": reason,
            "lots": self.lots,
            "lot_size": first.option_lot_size,
            "quantity": first.quantity,
            "pnl": pnl,
            "expiry": expiry_txt,
            "legs": [
                {
                    "symbol": pos.symbol,
                    "side": "BUY",
                    "right": side,
                    "strike": pos.option_strike,
                    "entry_price": pos.entry_trade_price,
                    "entry_price_quality": pos.entry_price_quality,
                    "exit_price": self._leg_exits[side].price,
                    "exit_price_quality": self._leg_exits[side].quality,
                }
                for side, pos in closed
            ],
        }
        for _side, pos in closed:
            self.store.unregister_option_subscription(
                pos.option_exchange_segment, pos.option_security_id, owner_id=self._execution_owner_id
            )
        self.ce_pos, self.pe_pos = PaperPosition(), PaperPosition()
        self._leg_exits = {}
        self._pending_exit_reason = None
        self._exit_tries = 0
        self._next_exit_try_ts = 0.0
        self._next_exit_alert_ts = 0.0
        # Announced last, when the books already show "flat".
        self.publish_trade_event(event)


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
