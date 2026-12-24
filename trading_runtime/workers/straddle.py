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
    SHORT_STRADDLE_LOGIC,
    SHORT_STRADDLE_LOTS,
    SHORT_STRADDLE_MAX_LOSS,
    SHORT_STRADDLE_POLL_SECONDS,
    SHORT_STRADDLE_SQUARE_OFF_HOUR,
    SHORT_STRADDLE_SQUARE_OFF_MINUTE,
    SHORT_STRADDLE_TRADING_START_HOUR,
    SHORT_STRADDLE_TRADING_START_MINUTE,
    WS_TRUEUP_DELAY_SECONDS,
    LifecycleState,
    LiveLegState,
    OrderStatus,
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

# The three possible answers after trying to sell one leg.
_SOLD = "SOLD"  # the full quantity is open (or paper mode filled it)
_REFUSED = "REFUSED"  # the broker said no and NOTHING was sold: safe to simulate
_UNCLEAR = "UNCLEAR"  # anything else: something may be open at the broker


@dataclass
class _StraddleLeg:
    """One leg on its way into a trade: the contract, its price and its live order."""

    side: str  # "CE" or "PE"
    contract: dict
    price: float
    price_is_fresh: bool
    feed_key: tuple[str, int] | None
    # The dictionary `_place_real_leg` reads and writes ("live_leg", "quantity").
    order: dict = field(default_factory=dict)
    mode: str = "PAPER"


@dataclass(frozen=True)
class _LegExit:
    """How one leg was bought back, remembered until the other leg is flat too."""

    price: float
    quality: str
    mode: str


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
    - Never hold one leg on purpose: if the CE sold and the PE did not, the CE is
      bought back at once and that real round trip is booked like any trade.
    - A leg whose broker answer is unclear is never adopted as a position; the
      shared orphan sweep closes it and the shared freeze blocks new entries.
    - An exit tries BOTH legs even when one fails, never buys back a leg that is
      already flat, and is retried on every poll until both are flat.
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
        # Set when an exit begins, cleared when both legs are flat. While it is
        # set, every poll retries the exit and no new decision is made.
        self._pending_exit_reason: str | None = None
        self._next_exit_alert_ts = 0.0
        # START time of the newest 5-minute candle already decided on.
        self._decided_bar: pd.Timestamp | None = None
        self._next_candle_fetch_ts = 0.0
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
        return float(total)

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
        """Finish an unfinished exit first; only then look at a new candle."""

        if self._pending_exit_reason is not None:
            self.exit_position(self._pending_exit_reason)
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
        """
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
            frame = SHORT_STRADDLE_LOGIC.build_straddle_frame(
                self._fetch_option_candles(ce), self._fetch_option_candles(pe), as_of=bar_close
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

            CE refused, nothing sold      -> simulate the whole straddle on paper
            CE unclear (partial, no reply)-> no trade; close what may be open
            CE sold, PE sold              -> live straddle
            CE sold, PE refused           -> buy the CE back, then simulate on paper
            CE sold, PE unclear           -> buy the CE back; close what may be open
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

        ce_outcome = self._sell_leg(ce_leg)
        if ce_outcome == _UNCLEAR:
            self._release_feed_legs(ce_leg.feed_key, pe_leg.feed_key)
            return False
        if ce_outcome == _REFUSED:
            # Nothing was sold, so the whole pair is simulated. The PE is not
            # sent: one real leg and one paper leg would be a naked short.
            self._open_position([ce_leg, pe_leg], mode=ce_leg.mode, live=False)
            return True

        pe_outcome = self._sell_leg(pe_leg)
        if pe_outcome == _SOLD:
            self._open_position([ce_leg, pe_leg], mode=pe_leg.mode, live=True)
            return True

        # One leg only. Book the CE as a real position and leave through the
        # normal exit, so its P&L, retries, alerts and shutdown handling are the
        # same tested path as every other close.
        self.log.error("PE leg did not fill (%s); buying the CE back at once.", pe_outcome)
        self._open_position([ce_leg], mode=ce_leg.mode, live=True)
        self.exit_position("PE_LEG_FAILED")
        if pe_outcome == _REFUSED and not self._paper_positions_active() and not self._orphan_live_legs:
            self._open_position([ce_leg, pe_leg], mode=pe_leg.mode, live=False)
            return True
        self._release_feed_legs(pe_leg.feed_key)
        return False

    def _price_legs(self, ce: dict, pe: dict) -> tuple[_StraddleLeg, _StraddleLeg] | None:
        """Subscribe and price both legs BEFORE either is sold, or give up cleanly."""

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
        """Send one opening SELL and sort the broker's answer into three cases."""

        result = self._place_real_leg("SELL", leg.order, opens_exposure=True)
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
        # Part of this short may exist. Hand it to the shared orphan sweep and
        # try to close it right now instead of on the next retry slot.
        self._track_orphan_live_leg(leg.order)
        self._sweep_orphan_live_legs(force=True)
        return _UNCLEAR

    def _open_position(self, legs: list[_StraddleLeg], *, mode: str, live: bool) -> None:
        """Write the sold legs into the books and announce the entry once."""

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
            self._report_unfinished_exit(still_open)
            return
        self._book_closed_straddle(self._pending_exit_reason)

    def _close_leg(self, side: str, pos: PaperPosition) -> None:
        """Buy one leg back and remember the fill, but only once it is proven flat."""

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
            "LIVE EXIT NOT FLAT | %s | Reason=%s | still open: %s | retrying every poll.",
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
        """Both legs are flat: record the profit or loss once and reset to flat."""

        closed = self._open_legs()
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
        self._next_exit_alert_ts = 0.0
        self.publish_trade_event(event)


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
