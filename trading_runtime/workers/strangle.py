"""The Long Strangle worker.

`LongStrangleWorker` BUYS the OTM1 weekly CE and PE together at a fixed time.
Each leg has its own trailing stop, and the strangle can re-enter on momentum.
It owns its two legs itself, outside `worker.pos`, so it reports them to the
session state through `_owned_open_positions()`.
"""

from __future__ import annotations

import math
import threading
import uuid
from datetime import datetime
from typing import Any

from ..config import (
    STRANGLE_ENTRY_HOUR,
    STRANGLE_ENTRY_MINUTE,
    STRANGLE_LOTS,
    STRANGLE_MAX_LOSS,
    STRANGLE_MAX_REENTRIES,
    STRANGLE_OTM_STEPS,
    STRANGLE_POLL_SECONDS,
    STRANGLE_REENTRY_ENABLED,
    STRANGLE_REENTRY_MOMENTUM_PCT,
    STRANGLE_SL_PCT,
    STRANGLE_SQUARE_OFF_HOUR,
    STRANGLE_SQUARE_OFF_MINUTE,
    STRANGLE_TRAIL_STEP_PCT,
    STRANGLE_TRAIL_TRIGGER_PCT,
    LifecycleState,
    LiveLegState,
    OrderStatus,
)
from ..market_data import (
    DhanBrokerClient,
    OptionSubscription,
    PaperPosition,
    SharedMarketDataStore,
    _to_int_safe,
    is_after_time,
    is_before_time,
)
from .base import (
    BasePaperStrategyWorker,
)


class LongStrangleWorker(BasePaperStrategyWorker):
    """
    Intraday long OTM strangle on NIFTY weekly options (ported from AlgoTest).

    BEGINNER-FRIENDLY OVERVIEW
    --------------------------
    A "long strangle" is two BOUGHT options held at once:
        * BUY one OTM call (CE) - profits if NIFTY rallies hard.
        * BUY one OTM put  (PE) - profits if NIFTY falls hard.
    Net, it is a bet that the index makes a BIG intraday move in EITHER
    direction; it bleeds slowly (premium decay) on a quiet, range-bound day.

    Like Delta20HedgedSpreadWorker, the two legs are TWO INDEPENDENT trades
    sharing one worker thread: each has its own stop-loss and its own
    active/flat state, and one leg's exit does not touch the other
    (AlgoTest's "Square Off: Partial").

    SPEC RECAP (the AlgoTest config, in code terms)
    -----------------------------------------------
    - ENTRY (once per day, time-based): at STRANGLE_ENTRY_*:* (default 09:30)
      BUY 1 lot of the OTM1 weekly CE and 1 lot of the OTM1 weekly PE. "OTM1" =
      one strike out of the money (CE = ATM+1 step, PE = ATM-1 step; one step =
      ATM_STRIKE_STEP). There is NO indicator and NO signal generator - the only
      entry trigger is the wall-clock.
    - PER-LEG STOP-LOSS: a leg exits when its premium falls to
      <= entry * (1 - STRANGLE_SL_PCT) (default 5% below entry)...
    - PER-LEG TRAILING STOP ("1:1"): ...but the stop trails UP as the premium
      rises. For every STRANGLE_TRAIL_TRIGGER_PCT (%) the premium gains over
      entry, the stop is lifted by STRANGLE_TRAIL_STEP_PCT (%) of the entry
      premium. With both at 1.0 the stop sits a constant 5% below the
      high-water premium once the trade is in profit. The high-water mark only
      ratchets up, so a spike-then-pullback still locks in the gain. (See
      `_compute_trailing_sl` for the exact ladder + a worked example.)
    - EXIT (force): at STRANGLE_SQUARE_OFF_*:* (default 15:15) close whatever is
      still open and stop for the day.
    - MOMENTUM RE-ENTRY (AlgoTest "RE MOMENTUM"): a stopped-out leg is NOT
      re-bought immediately. We keep watching the SAME strike and re-enter only
      once its premium rebounds STRANGLE_REENTRY_MOMENTUM_PCT (default +5%) above
      the stop-out price - confirmation the move resumed in the buyer's favour.
      Repeats up to STRANGLE_MAX_REENTRIES (default 10) times per leg per day.
      Toggle with STRANGLE_REENTRY_ENABLED. (See `_exit_leg` for arming and
      `_manage_reentry` for the trigger.)
    - SAFETY: STRANGLE_MAX_LOSS is a strategy-wide INR backstop across both legs
      (the AlgoTest overall-SL was off, but the live runner always keeps a hard
      cap).

    EXPIRY RULE: current-week weekly (OptionsContractResolver.get_otm_option
    defaults to get_current_week_expiry), matching the AlgoTest "Weekly" setting.

    WHY OVERRIDE run() INSTEAD OF USING THE BASE LOOP
    -------------------------------------------------
    This strategy never consumes OHLC. The base loop's candle-signature gate
    would needlessly hold back our purely time-and-LTP-driven logic, so we
    override run() to keep the shared risk / cutoff / pre-open scaffolding but
    skip the OHLC plumbing entirely (same rationale as Delta20).

    NON-OBVIOUS DESIGN POINTS
    -------------------------
    - self.pos (the base single-position handle) is intentionally left flat and
      unused. We carry two real positions in self.ce_pos and self.pe_pos and
      override the base risk / exit handlers to operate on both.
    - Each leg's stop-loss is independent, but STRANGLE_MAX_LOSS is a single
      shared pool: if the COMBINED PnL breaches it, both legs close and the
      worker stops for the day.
    """

    strategy_name = "LongStrangle"
    timeframe = "1"
    poll_seconds = STRANGLE_POLL_SECONDS
    lots = STRANGLE_LOTS
    max_loss = STRANGLE_MAX_LOSS
    # The base pre-open wait uses trading_start_*; for us that IS the entry time.
    trading_start_hour = STRANGLE_ENTRY_HOUR
    trading_start_minute = STRANGLE_ENTRY_MINUTE
    square_off_hour = STRANGLE_SQUARE_OFF_HOUR
    square_off_minute = STRANGLE_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Set up the two independent legs (CE and PE), their trailing-stop high-water marks, the
        one-time initial-entry guards and the momentum re-entry watch. The base class's single
        ``self.pos`` stays flat and unused.
        """
        super().__init__(store, stop_event, broker)
        # Two independent single-leg BUY positions. The base self.pos stays
        # flat and unused (see class docstring).
        self.ce_pos = PaperPosition()
        self.pe_pos = PaperPosition()
        # High-water premium per leg, seeded at entry and ratcheted up only.
        # Drives the 1:1 trailing-stop ladder in _compute_trailing_sl.
        self.ce_high_water_premium = 0.0
        self.pe_high_water_premium = 0.0
        # Single-shot INITIAL entry guards. Each leg opens its FIRST position
        # once (the first poll past the entry time it can resolve + fill);
        # `entered_today` is the convenience "both initial legs are on" gate the
        # run loop checks. Crucially, once a leg's initial entry is done it is
        # NEVER fresh-entered again - any later re-fill comes ONLY from the
        # momentum re-entry path (_manage_reentry). This keeps the partial-entry
        # retry (one leg failed to fill at open) from accidentally re-opening a
        # leg that has since been stopped out.
        self.ce_initial_done = False
        self.pe_initial_done = False
        self.entered_today = False
        # The opening CE and PE belong to one auditable basket.  Their distinct
        # C/P roles keep the quantity ledgers independent even though the
        # correlation id is shared.  Re-entry correlations are created only
        # after the prior leg has been broker-confirmed flat.
        self._initial_correlation_id = uuid.uuid4().hex[:8].upper()

        # ----- Momentum re-entry state (per leg) ------------------------
        # When a leg is stopped out we (optionally) arm it: keep its LTP
        # subscription alive and watch the SAME strike for a +momentum rebound
        # above the stop-out price. These hold that watch.
        self.ce_awaiting_reentry = False
        self.pe_awaiting_reentry = False
        # Premium at which the leg was last stopped out - the reference the
        # rebound is measured against.
        self.ce_stop_out_price = 0.0
        self.pe_stop_out_price = 0.0
        # How many times each leg has already re-entered today (capped by
        # STRANGLE_MAX_REENTRIES).
        self.ce_reentry_count = 0
        self.pe_reentry_count = 0
        # The exact contract last held on each leg (normalized 7-key dict), so a
        # re-entry re-buys the SAME strike rather than re-deriving OTM1 from a
        # since-moved spot.
        self.ce_last_contract: dict | None = None
        self.pe_last_contract: dict | None = None

        # Telemetry for the end-of-day summary line.
        self.entry_submit_count = 0
        self.exit_count = 0
        self.reentry_count = 0

    # ------------------------------------------------------------------
    # Per-side state accessor (keeps the per-leg helpers readable)
    # ------------------------------------------------------------------
    def _leg_pos(self, side: str) -> PaperPosition:
        """Return the position for ``side`` ("CE" or "PE"). Any other value is a programming error."""
        if side == "CE":
            return self.ce_pos
        if side == "PE":
            return self.pe_pos
        raise ValueError(f"Unsupported side: {side!r}")

    def _reentry_state(self, side: str):
        """
        Bundled read of one leg's momentum-re-entry state, returned in a fixed
        order: (awaiting, stop_out_price, last_contract, reentry_count). Keeps
        the re-entry helpers readable without a six-line if/else at each call.
        """
        if side == "CE":
            return (self.ce_awaiting_reentry, self.ce_stop_out_price, self.ce_last_contract, self.ce_reentry_count)
        if side == "PE":
            return (self.pe_awaiting_reentry, self.pe_stop_out_price, self.pe_last_contract, self.pe_reentry_count)
        raise ValueError(f"Unsupported side: {side!r}")

    # ------------------------------------------------------------------
    # Risk / lifecycle overrides (we use ce_pos + pe_pos, not self.pos)
    # ------------------------------------------------------------------
    def _paper_positions_active(self) -> bool:
        """Return whether either long-strangle leg remains open."""

        return self.ce_pos.active or self.pe_pos.active

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Both strangle legs; `self.pos` is never used by this worker."""

        return tuple(
            (slot, position) for slot, position in (("ce_pos", self.ce_pos), ("pe_pos", self.pe_pos)) if position.active
        )

    def _flatten_additional_positions(self, reason: str) -> None:
        """Drop momentum-watch subscriptions after shutdown is requested."""

        self._unsubscribe_armed_legs()

    def _get_open_position_pnl(self) -> float:
        """
        Live mark-to-market PnL summed across both legs.

        Both legs are BUY options, so each leg's PnL is simply
        (live - entry) * qty. Inactive legs contribute zero. The base class's
        is_max_loss_breached() calls this to enforce STRANGLE_MAX_LOSS.
        """
        total = 0.0
        for leg_pos in (self.ce_pos, self.pe_pos):
            if not leg_pos.active:
                continue
            live = self._get_option_ltp(
                leg_pos.option_exchange_segment,
                leg_pos.option_security_id,
                fallback=leg_pos.entry_trade_price,
            )
            total += (live - leg_pos.entry_trade_price) * leg_pos.quantity
        return float(total)

    def exit_position(self, reason: str) -> None:
        """
        Close BOTH legs at once. This is the single entry point the base risk /
        time-cutoff handlers call for strategy-wide events (max-loss breach,
        15:15 cutoff). Per-leg stop-losses call _exit_leg directly so only the
        stopped leg closes.
        """
        if self.ce_pos.active:
            self._exit_leg("CE", reason)
        if self.pe_pos.active:
            self._exit_leg("PE", reason)

    def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
        """Use the shared retrying lifecycle for the basket loss limit."""

        super().handle_max_loss_and_stop(total_pnl, open_pnl)

    def handle_square_off_and_stop(self) -> None:
        """Use the shared retrying lifecycle at the daily cutoff."""

        super().handle_square_off_and_stop()

    def summary_text(self) -> str:
        """One-line end-of-day summary: entry, re-entry and exit counts plus realized P&L
        (base-class hook).
        """
        return (
            f"Entries={self.entry_submit_count} | Re-entries={self.reentry_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Run loop (no OHLC dependency)
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Main worker loop, every STRANGLE_POLL_SECONDS until stop / shutdown.

        Per iteration, in order:
            1. Risk check    -> max-loss breach -> close everything, exit.
            2. Time cutoff   -> 15:15 reached   -> close everything, exit.
            3. Pre-open wait -> before entry time -> sleep and retry.
            4. Entry         -> at/after entry time, open BOTH legs once.
            5. Manage stops  -> run each open leg's stop-loss / trailing stop.
            6. Manage re-entry -> for each stopped-out, armed leg, re-buy the
               same strike once its premium rebounds past the momentum trigger.

        Wrapped in try/except so one bad poll (e.g. a transient network error)
        cannot kill the worker for the whole day.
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
                            "Before entry time (%02d:%02d). Waiting to open the strangle.",
                            self.trading_start_hour,
                            self.trading_start_minute,
                        )
                        self.preopen_wait_logged = True
                    self.wait_for_next_poll()
                    continue
                self.preopen_wait_logged = False

                # 4. Open both legs once, the first poll at/after entry time.
                if not self.entered_today:
                    self._enter_both_legs()

                # 5. Manage each open leg's stop independently (also harmless
                #    immediately after entry: premium ~= entry, no exit fires).
                self._manage_leg("CE")
                self._manage_leg("PE")

                # 6. Re-buy a stopped-out leg once its premium rebounds past the
                #    momentum trigger (no-op for legs that are flat-and-done or
                #    still in a trade).
                self._manage_reentry("CE")
                self._manage_reentry("PE")
            except Exception as exc:
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------
    def _enter_both_legs(self) -> None:
        """
        Open each leg's INITIAL position once. If only one resolves this poll
        (e.g. a transient LTP gap on the other), its `*_initial_done` flag flips
        and the next poll retries ONLY the still-pending leg. A leg whose initial
        entry is already done is never fresh-entered here again, so a leg that
        has since been stopped out is left to the momentum re-entry path rather
        than re-opened by this retry. `entered_today` (= both initial done)
        closes the gate for good.
        """
        spot = self._get_underlying_spot(fallback=0.0)
        if spot <= 0:
            self.log.warning("Strangle entry deferred: NIFTY spot LTP unavailable.")
            return
        if not self.ce_initial_done:
            self.ce_initial_done = self._enter_leg("CE", spot)
        if not self.pe_initial_done:
            self.pe_initial_done = self._enter_leg("PE", spot)
        self.entered_today = self.ce_initial_done and self.pe_initial_done

    def _enter_leg(self, side: str, spot: float) -> bool:
        """
        Resolve the OTM1 strike for `side` from the live spot and BUY it (the
        INITIAL entry). No-op (returns True) if the leg is already open. The
        order placement / bookkeeping is shared with the re-entry path through
        `_buy_leg`.
        """
        if not self._market_data_entries_allowed():
            return False
        leg_pos = self._leg_pos(side)
        if leg_pos.active:
            return True

        try:
            contract = self.contract_resolver.get_otm_option(spot, side, otm_steps=STRANGLE_OTM_STEPS)
        except Exception as exc:
            self.log.warning("Strangle %s entry skipped: OTM option resolution failed: %s", side, exc)
            return False

        return self._buy_leg(side, contract, spot=spot, is_reentry=False)

    def _buy_leg(self, side: str, contract: dict, spot: float, is_reentry: bool) -> bool:
        """
        BUY one option leg from a resolved `contract` dict and record it as a
        paper position. Shared by the initial entry (`_enter_leg`) and the
        momentum re-entry (`_manage_reentry`). Mirrors
        AtmSingleLegStrategyWorker.enter_position for a single BUY leg but writes
        into ce_pos / pe_pos.

        `contract` must carry: security_id, exchange_segment, trading_symbol,
        option_type, strike, expiry_date, lot_size (both `get_otm_option` and the
        stashed `_last_contract` provide these). `is_reentry` only changes the
        log/telemetry wording and bumps the per-leg re-entry counter.
        """
        if not self._market_data_entries_allowed():
            return False
        option_sec_id = int(contract["security_id"])
        option_segment = str(contract["exchange_segment"])
        trading_symbol = str(contract["trading_symbol"])
        option_right = str(contract["option_type"])
        option_strike = float(contract["strike"])
        expiry_date = contract["expiry_date"]
        lot_size = _to_int_safe(contract["lot_size"], 0)

        if not trading_symbol or option_sec_id <= 0:
            self.log.warning("Strangle %s entry skipped: option identifiers missing.", side)
            return False
        if lot_size <= 0:
            self.log.warning(
                "Strangle %s entry skipped: invalid lot size %s for %s.",
                side,
                lot_size,
                trading_symbol,
            )
            return False

        # MAT-113: join the feed before pricing, then enter as soon as it quotes.
        option_ltp, mark_is_fresh, feed_key = self._subscribe_then_price(contract)
        if option_ltp <= 0:
            self.log.warning(
                "Strangle %s entry skipped: option LTP unavailable for %s (security_id=%s).",
                side,
                trading_symbol,
                option_sec_id,
            )
            self._release_feed_legs(feed_key)
            return False
        if self.live_trading and not mark_is_fresh:
            self.log.error(
                "REFUSING LIVE strangle %s entry because the option mark is stale.",
                side,
            )
            self._release_feed_legs(feed_key)
            return False

        quantity = lot_size * self.lots
        order_id = self._next_paper_order_id("BUY")

        correlation_id = uuid.uuid4().hex[:8].upper() if is_reentry else self._initial_correlation_id
        entry_leg = {
            "option_type": option_right,
            "strike": option_strike,
            "expiry": expiry_date,
            "quantity": quantity,
            "dhan_symbol": trading_symbol,
            "role": "C" if side == "CE" else "P",
            "correlation_id": correlation_id,
        }
        order_result = self._place_real_leg("BUY", entry_leg, opens_exposure=True)
        live_leg = entry_leg.get("live_leg")
        if not isinstance(live_leg, LiveLegState):
            live_leg = None
        if not self._entry_outcome_allows_position(order_result, live_leg):
            if live_leg is not None and live_leg.exposure_possible:
                self._track_orphan_live_leg(entry_leg)
            return False
        self._untrack_orphan_live_leg(entry_leg)
        quantity = int(entry_leg["quantity"])
        exec_mode = self._exec_mode_tag(order_result)

        # A confirmed zero-fill rejection is the one outcome allowed to become
        # a paper fallback.  Its ledger snapshot is broker-confirmed flat, so it
        # must not make a later paper exit submit a naked SELL.
        position_live_leg = live_leg if live_leg is not None and live_leg.entry_complete else None
        option_ltp, entry_price_quality = self._accounting_price(
            position_live_leg,
            option_ltp,
            mark_is_fresh=mark_is_fresh,
            phase="ENTRY",
        )

        # Keep the fetcher refreshing this leg's LTP for its whole lifetime. On a
        # re-entry the subscription is already live (kept since the stop-out);
        # re-registering is harmless/idempotent.
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=option_sec_id,
                exchange_segment=option_segment,
                trading_symbol=trading_symbol,
                right=option_right,
                strike=option_strike,
                expiry=expiry_date,
            ),
            owner_id=self._execution_owner_id,
        )

        new_pos = PaperPosition(
            active=True,
            direction=side,
            live_leg=position_live_leg,
            symbol=trading_symbol,
            quantity=quantity,
            entry_order_id=str(order_id),
            entry_trade_price=float(option_ltp),
            entry_price_quality=entry_price_quality,
            entry_timestamp=datetime.now(),
            option_security_id=option_sec_id,
            option_exchange_segment=option_segment,
            option_right=option_right,
            option_strike=option_strike,
            option_expiry=expiry_date,
            option_lot_size=lot_size,
        )
        # Normalized contract snapshot, reused verbatim if this leg is stopped
        # out and later re-entered on the SAME strike.
        normalized = {
            "security_id": option_sec_id,
            "exchange_segment": option_segment,
            "trading_symbol": trading_symbol,
            "option_type": option_right,
            "strike": option_strike,
            "expiry_date": expiry_date,
            "lot_size": lot_size,
        }
        if side == "CE":
            self.ce_pos = new_pos
            self.ce_high_water_premium = float(option_ltp)
            self.ce_last_contract = normalized
            self.ce_awaiting_reentry = False
            if is_reentry:
                self.ce_reentry_count += 1
        else:
            self.pe_pos = new_pos
            self.pe_high_water_premium = float(option_ltp)
            self.pe_last_contract = normalized
            self.pe_awaiting_reentry = False
            if is_reentry:
                self.pe_reentry_count += 1

        self.entry_submit_count += 1
        if is_reentry:
            self.reentry_count += 1
        entry_kind = "RE-ENTRY" if is_reentry else "ENTRY"
        expiry_txt = expiry_date.isoformat() if expiry_date else "NA"
        self.log.info(
            "%s %s | Side=BUY | OptionSymbol=%s | Right=%s | Strike=%.2f | Expiry=%s | "
            "Qty=%s | Spot=%.2f | EntryOptPx=%.2f | PaperRef=%s",
            entry_kind,
            side,
            trading_symbol,
            option_right,
            option_strike,
            expiry_txt,
            quantity,
            spot,
            option_ltp,
            order_id,
        )
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "reentry": is_reentry,
                "direction": side,
                "lots": self.lots,
                "lot_size": lot_size,
                "quantity": quantity,
                "spot": spot,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": trading_symbol,
                        "side": "BUY",
                        "right": option_right,
                        "strike": option_strike,
                        "entry_price": option_ltp,
                        "entry_price_quality": entry_price_quality,
                    }
                ],
            }
        )
        return True

    # ------------------------------------------------------------------
    # Momentum re-entry (AlgoTest "RE MOMENTUM")
    # ------------------------------------------------------------------
    def _manage_reentry(self, side: str) -> None:
        """
        Re-buy a stopped-out leg once its premium rebounds past the momentum
        trigger. No-op unless the leg is flat, armed (`_awaiting_reentry`), and
        under the re-entry cap.

        Trigger: re-enter when the SAME strike's live premium rises to
        >= stop_out_price * (1 + STRANGLE_REENTRY_MOMENTUM_PCT). The strike is
        re-bought from the stashed `_last_contract`, not re-derived from a
        since-moved spot.
        """
        if not STRANGLE_REENTRY_ENABLED:
            return
        leg_pos = self._leg_pos(side)
        if leg_pos.active:
            return  # Already back in a trade.

        awaiting, stop_out_price, contract, reentry_count = self._reentry_state(side)
        if not awaiting or contract is None or stop_out_price <= 0:
            return
        if reentry_count >= STRANGLE_MAX_REENTRIES:
            return  # Cap reached (defensive; arming already enforces this).

        current = self._get_option_ltp(str(contract["exchange_segment"]), int(contract["security_id"]), fallback=0.0)
        if current <= 0:
            return  # Bad tick; try again next poll.

        trigger = stop_out_price * (1.0 + STRANGLE_REENTRY_MOMENTUM_PCT)
        if current >= trigger:
            self.log.info(
                "%s momentum re-entry | Current=%.2f >= %.2f (stop=%.2f +%.1f%%) | re-entry %d/%d",
                side,
                current,
                trigger,
                stop_out_price,
                STRANGLE_REENTRY_MOMENTUM_PCT * 100.0,
                reentry_count + 1,
                STRANGLE_MAX_REENTRIES,
            )
            # Spot is only for the entry log line; the strike comes from contract.
            spot = self._get_underlying_spot(fallback=0.0)
            self._buy_leg(side, contract, spot=spot, is_reentry=True)

    def _unsubscribe_armed_legs(self) -> None:
        """
        Drop LTP subscriptions for legs that are flat but still ARMED for
        momentum re-entry (kept subscribed during the session so we could watch
        for the rebound). Called once during end-of-day shutdown. Active legs
        are unsubscribed by `_exit_leg`; legs that never entered were never
        subscribed.
        """
        for side in ("CE", "PE"):
            leg_pos = self._leg_pos(side)
            awaiting, _, contract, _ = self._reentry_state(side)
            if not leg_pos.active and awaiting and contract is not None:
                self.store.unregister_option_subscription(
                    str(contract["exchange_segment"]),
                    int(contract["security_id"]),
                    owner_id=self._execution_owner_id,
                )

    # ------------------------------------------------------------------
    # Per-leg stop-loss / trailing-stop management
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_trailing_sl(
        entry_premium: float,
        high_water_premium: float,
        sl_pct: float,
        trail_trigger_pct: float,
        trail_step_pct: float,
    ) -> float:
        """
        Effective stop-loss premium for one leg, given its entry price and the
        high-water premium seen so far. Pure function (no I/O) so it is unit
        tested directly.

        The ladder, with entry E, SL% (e.g. 0.05), trigger X% and step Y%:
            gain%  = max(0, (high_water - E) / E * 100)
            steps  = floor(gain% / X)
            SL     = E * (1 - SL%) + steps * (Y/100) * E

        Worked example (E=100, SL%=5%, X=1, Y=1):
            high_water=100 -> steps 0  -> SL 95   (initial 5% stop)
            high_water=105 -> steps 5  -> SL 100  (breakeven)
            high_water=110 -> steps 10 -> SL 105  (locks +5)
        i.e. once in profit the stop trails a constant 5% under the high-water
        mark, stepped in 1% increments.
        """
        if entry_premium <= 0:
            return 0.0
        gain_pct = max(0.0, (high_water_premium - entry_premium) / entry_premium * 100.0)
        steps = math.floor(gain_pct / trail_trigger_pct) if trail_trigger_pct > 0 else 0
        return entry_premium * (1.0 - sl_pct) + steps * (trail_step_pct / 100.0) * entry_premium

    def _manage_leg(self, side: str) -> None:
        """
        Run the stop-loss / trailing-stop check once for one leg. Called every
        poll while the leg is open; exits the leg if its premium has fallen to
        or below the effective (trailed) stop.
        """
        leg_pos = self._leg_pos(side)
        if not leg_pos.active:
            return

        current = self._get_option_ltp(
            leg_pos.option_exchange_segment,
            leg_pos.option_security_id,
            fallback=leg_pos.entry_trade_price,
        )
        if current <= 0:
            return  # Bad tick; try again next poll.

        # Ratchet the per-leg high-water mark upward only.
        if side == "CE":
            self.ce_high_water_premium = max(self.ce_high_water_premium, current)
            high_water = self.ce_high_water_premium
        else:
            self.pe_high_water_premium = max(self.pe_high_water_premium, current)
            high_water = self.pe_high_water_premium

        effective_sl = self._compute_trailing_sl(
            leg_pos.entry_trade_price,
            high_water,
            STRANGLE_SL_PCT,
            STRANGLE_TRAIL_TRIGGER_PCT,
            STRANGLE_TRAIL_STEP_PCT,
        )
        if current <= effective_sl:
            # Label distinguishes the initial stop from a trailed one in logs.
            label = "TRAILING_SL" if high_water > leg_pos.entry_trade_price else "STOP_LOSS"
            self.log.info(
                "%s %s | CurrentPremium=%.2f <= SL=%.2f | Entry=%.2f | HighWater=%.2f",
                side,
                label,
                current,
                effective_sl,
                leg_pos.entry_trade_price,
                high_water,
            )
            # Per-leg stop-outs may arm a momentum re-entry; strategy-wide exits
            # (cutoff / max-loss) go through exit_position and never arm.
            self._exit_leg(side, label, allow_reentry=True)

    # ------------------------------------------------------------------
    # Per-leg exit
    # ------------------------------------------------------------------
    def _exit_leg(self, side: str, reason: str, allow_reentry: bool = False) -> None:
        """
        SELL-to-close one leg and book its PnL. Mirrors
        AtmSingleLegStrategyWorker.exit_position for a single BUY leg, but
        operates on ce_pos / pe_pos.

        `allow_reentry` (True only for per-leg stop-outs) decides whether the
        leg is ARMED for a momentum re-entry: if armed (and under the re-entry
        cap), the LTP subscription is KEPT alive and the stop-out price recorded
        so `_manage_reentry` can watch for the rebound; otherwise the leg is
        unsubscribed and left flat for the day.
        """
        leg_pos = self._leg_pos(side)
        if not leg_pos.active:
            return

        closed = leg_pos
        order_id = self._next_paper_order_id("SELL")
        exit_price, exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.option_exchange_segment,
            closed.option_security_id,
        )
        if exit_price <= 0:
            exit_price = closed.entry_trade_price
            exit_mark_is_fresh = False

        # Real execution -- but ONLY when this leg actually opened a real leg at the
        # broker. A live entry that fell back to paper (rejected order or symbol-master
        # miss) recorded no live leg, so a SELL now would be a naked short of an OTM
        # option we never bought. In that case there is nothing to close at the broker:
        # skip the order and treat the exit as paper so the books flatten normally,
        # exactly like paper mode. Mirrors the single-leg ATM worker's
        # quantity-bearing ``live_leg`` guard.
        had_live_leg = closed.live_leg is not None
        if had_live_leg:
            exit_leg = {
                "option_type": closed.option_right,
                "strike": closed.option_strike,
                "expiry": closed.option_expiry,
                "quantity": closed.quantity,
                "dhan_symbol": closed.symbol,
                "live_leg": closed.live_leg,
            }
            order_result = self._place_real_leg(
                "SELL",
                exit_leg,
                opens_exposure=False,
            )
            refreshed_live_leg = exit_leg.get("live_leg")
            if isinstance(refreshed_live_leg, LiveLegState):
                # Keep the newest immutable snapshot on the active position.
                # A later retry therefore uses the ledger's exact remaining
                # quantity rather than the original full contract quantity.
                closed.live_leg = refreshed_live_leg
        else:
            order_result = self._synthetic_order_result(
                closed.quantity,
                OrderStatus.FILLED,
                "No live leg was open, so no broker exit was submitted.",
                broker_state="PAPER",
            )
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_leg,
            is_exit=True,
        )

        # A live leg is flat only when the quantity ledger says so.  This covers
        # terminal partials, rejects, response loss, and a later remaining-qty
        # retry; a successful retry may legitimately request less than the
        # position's original quantity.
        broker_confirmed_flat = closed.live_leg is not None and closed.live_leg.broker_confirmed_flat
        if had_live_leg and not broker_confirmed_flat:
            self.log.error(
                "LIVE EXIT NOT FLAT | %s %s | OptionSymbol=%s | RequestedQty=%s | "
                "ConfirmedLiveQty=%s | Indeterminate=%s | Reason=%s | leg kept OPEN "
                "for quantity-safe retry/reconciliation.",
                self.strategy_name,
                side,
                closed.symbol,
                closed.quantity,
                closed.live_leg.confirmed_live_quantity if closed.live_leg else "UNKNOWN",
                closed.live_leg.exposure_indeterminate if closed.live_leg else True,
                reason,
            )
            self.publish_trade_event(
                {
                    "action": "EXIT_FAILED",
                    "mode": exec_mode,
                    "direction": side,
                    "reason": reason,
                    "quantity": closed.quantity,
                    "confirmed_live_quantity": (closed.live_leg.confirmed_live_quantity if closed.live_leg else None),
                    "legs": [
                        {
                            "symbol": closed.symbol,
                            "side": "SELL",
                            "right": closed.option_right,
                            "strike": closed.option_strike,
                        }
                    ],
                }
            )
            return

        exit_price, exit_price_quality = self._accounting_price(
            closed.live_leg if had_live_leg else None,
            exit_price,
            mark_is_fresh=exit_mark_is_fresh,
            phase="EXIT",
        )
        closed.exit_price_quality = exit_price_quality
        pnl = (exit_price - closed.entry_trade_price) * closed.quantity
        self.completed_trades += 1
        self.exit_count += 1
        self.realized_pnl += pnl

        pnl_colored = self._color_pnl_text(pnl)
        expiry_txt = closed.option_expiry.isoformat() if closed.option_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | OptionSymbol=%s | Right=%s | Strike=%.2f | Expiry=%s | Qty=%s | "
            "Reason=%s | EntryOptPx=%.2f | ExitOptPx=%.2f | P&L=%.2f | CumPnL=%.2f | PaperRef=%s",
            side,
            closed.symbol,
            closed.option_right,
            closed.option_strike,
            expiry_txt,
            closed.quantity,
            reason,
            closed.entry_trade_price,
            exit_price,
            pnl,
            self.realized_pnl,
            order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {side} | "
            f"OptionSymbol={closed.symbol} | Qty={closed.quantity} | Reason={reason} | "
            f"P&L={pnl_colored} | PaperRef={order_id}"
        )

        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": False,
                "direction": side,
                "reason": reason,
                "lot_size": closed.option_lot_size,
                "quantity": closed.quantity,
                "pnl": pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed.symbol,
                        "side": "SELL",
                        "right": closed.option_right,
                        "strike": closed.option_strike,
                        "entry_price": closed.entry_trade_price,
                        "entry_price_quality": closed.entry_price_quality,
                        "exit_price": exit_price,
                        "exit_price_quality": exit_price_quality,
                    }
                ],
            }
        )

        # Decide whether to ARM this leg for a momentum re-entry. Only per-leg
        # stop-outs (allow_reentry=True) arm; strategy-wide exits (cutoff /
        # max-loss) never do. Arming keeps the LTP subscription alive so
        # _manage_reentry can watch the same strike for the rebound.
        _, _, _, prior_reentries = self._reentry_state(side)
        reentry_armed = allow_reentry and STRANGLE_REENTRY_ENABLED and prior_reentries < STRANGLE_MAX_REENTRIES
        if reentry_armed:
            self.log.info(
                "%s armed for momentum re-entry | stop=%.2f | re-buy when premium >= %.2f "
                "(+%.1f%%) | re-entries so far %d/%d",
                side,
                exit_price,
                exit_price * (1.0 + STRANGLE_REENTRY_MOMENTUM_PCT),
                STRANGLE_REENTRY_MOMENTUM_PCT * 100.0,
                prior_reentries,
                STRANGLE_MAX_REENTRIES,
            )
        else:
            # No re-entry: stop watching this strike.
            self.store.unregister_option_subscription(
                closed.option_exchange_segment,
                closed.option_security_id,
                owner_id=self._execution_owner_id,
            )

        if side == "CE":
            self.ce_pos = PaperPosition()
            self.ce_high_water_premium = 0.0
            self.ce_awaiting_reentry = reentry_armed
            self.ce_stop_out_price = exit_price if reentry_armed else 0.0
        else:
            self.pe_pos = PaperPosition()
            self.pe_high_water_premium = 0.0
            self.pe_awaiting_reentry = reentry_armed
            self.pe_stop_out_price = exit_price if reentry_armed else 0.0


# =============================================================================
# SIGNAL GENERATOR PORT WORKERS (ATM single-leg; ports from public repos)
# =============================================================================
# The fourteen ported strategies share one identical worker lifecycle: resample
# the shared 1-min OHLC to the strategy's derived timeframe, build the strategy
# frame, evaluate the latest candle, and translate ENTER_LONG / ENTER_SHORT /
# EXIT into ATM CE/PE paper trades. Because they differ only by which logic module
# + config + env prefix they use, we build them from a single factory + table
# instead of fourteen copy-pasted classes. Each is fully namespaced by its own env
# prefix (like Goldmine), so every operational knob is independently tunable.

# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
