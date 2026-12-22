"""The hedged option-selling workers.

* `SupertrendBullishWorker` -- SELL a ~Rs 160 PE and BUY a ~Rs 10 PE hedge.
* `DonchianBearishWorker` -- the CE mirror image.
* `Delta20HedgedSpreadWorker` -- two independent hedged spreads at once (one
  CE side, one PE side), picked by option delta (~0.20) at 09:20 and
  triggered by option-leg LTPs, not OHLC.

Each implements its own enter/exit because a two-leg position's shape and P&L
differ from the ATM family's: the sold leg earns `entry - exit`, the hedge
earns `exit - entry`.
"""

from __future__ import annotations

import threading
from datetime import date, datetime, timedelta
from typing import Any

from ..config import (
    ATM_STRIKE_STEP,
    BEARISH_ENTRY_CUTOFF_HOUR,
    BEARISH_ENTRY_CUTOFF_MINUTE,
    BEARISH_LOTS,
    BEARISH_MAX_LOSS,
    BEARISH_POLL_SECONDS,
    BEARISH_SL_UP_PCT,
    BEARISH_TARGET_DOWN_PCT,
    BEARISH_TIMEFRAME_MINUTES,
    BEARISH_TRADING_START_HOUR,
    BEARISH_TRADING_START_MINUTE,
    BULLISH_LOTS,
    BULLISH_MAX_LOSS,
    DELTA20_CAPTURE_RETRY_SECONDS,
    DELTA20_ENTRY_DROP_PCT,
    DELTA20_EXIT_MULTIPLIER,
    DELTA20_HEDGE_STRIKES_OTM,
    DELTA20_LOTS,
    DELTA20_MAX_LOSS,
    DELTA20_POLL_SECONDS,
    DELTA20_SQUARE_OFF_HOUR,
    DELTA20_SQUARE_OFF_MINUTE,
    DELTA20_TARGET_DELTA,
    DELTA20_TRADING_START_HOUR,
    DELTA20_TRADING_START_MINUTE,
    DONCHIAN_BEARISH_LOGIC,
    DONCHIAN_BEARISH_SETTINGS,
    DONCHIAN_LENGTH,
    HEDGE_CALL_TARGET_PREMIUM,
    HEDGE_PUT_TARGET_PREMIUM,
    MAIN_CALL_TARGET_PREMIUM,
    MAIN_PUT_TARGET_PREMIUM,
    MIN_BARS,
    NIFTY_INDEX_EXCHANGE_SEGMENT,
    NIFTY_INDEX_SECURITY_ID,
    OPTION_EXCHANGE_SEGMENT,
    POST_EXIT_COOLDOWN_MINUTES,
    SUPERTREND_ATR_LENGTH,
    SUPERTREND_LOGIC,
    SUPERTREND_POLL_SECONDS,
    SUPERTREND_SETTINGS,
    SUPERTREND_SQUARE_OFF_HOUR,
    SUPERTREND_SQUARE_OFF_MINUTE,
    SUPERTREND_TIMEFRAME_MINUTES,
    SUPERTREND_TRADING_START_HOUR,
    SUPERTREND_TRADING_START_MINUTE,
    LifecycleState,
    LiveLegState,
    pd,
)
from ..market_data import (
    DhanBrokerClient,
    HedgedPaperPosition,
    OptionSubscription,
    SharedMarketDataStore,
    _ist_now,
    _safe_float,
    _to_int_safe,
    build_last_row_signature,
    is_after_time,
    is_before_time,
    resample_ohlc_from_1m,
)
from .base import (
    BasePaperStrategyWorker,
)


class SupertrendBullishWorker(BasePaperStrategyWorker):
    """
    Hedged-PE bullish strategy.

    SPEC RECAP
    ----------
    - ENTRY: 3-minute Supertrend flips RED -> GREEN on a closed candle.
        * MAIN  (SELL) : current-week PE with live LTP closest to Rs.160.
        * HEDGE (BUY)  : current-week PE with live LTP closest to Rs.10.
    - EXIT : 3-minute Supertrend flips GREEN -> RED on a closed candle.
              Both legs close simultaneously.
    - COOL-OFF: 5 minutes after every exit, no entry is even evaluated.
    - WINDOW : entries 09:18 -> 15:14, force close at 15:14.

    EXPIRY RULE: this is the Hedged Puts family, so we use
    `OptionsContractResolver.get_current_week_expiry()`, NOT the next-next
    expiry rule used by the eight ATM workers.

    STRIKE RULE: the strike-picking pipeline lives in this worker
    (`_pick_hedged_puts`), per the user's design hint. The resolver only
    supplies the primitives.
    """

    # Both hedged workers REPLACE the base class's single-leg PaperPosition
    # with a two-leg HedgedPaperPosition in their own __init__. Declaring that
    # here is a pure annotation -- it creates no class attribute and changes no
    # runtime behaviour -- but it is what lets the type checker see the main_*
    # and hedge_* fields this class actually uses.
    pos: HedgedPaperPosition

    strategy_name = "SupertrendBullish"
    timeframe = "1"
    poll_seconds = SUPERTREND_POLL_SECONDS
    lots = BULLISH_LOTS
    max_loss = BULLISH_MAX_LOSS
    trading_start_hour = SUPERTREND_TRADING_START_HOUR
    trading_start_minute = SUPERTREND_TRADING_START_MINUTE
    square_off_hour = SUPERTREND_SQUARE_OFF_HOUR
    square_off_minute = SUPERTREND_SQUARE_OFF_MINUTE

    derived_timeframe_minutes = SUPERTREND_TIMEFRAME_MINUTES
    # ATR + a small buffer so the flip detection has at least a couple of
    # bars of warm-up beyond the indicator's own minimum.
    min_strategy_rows = SUPERTREND_ATR_LENGTH + 5

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Supertrend Bullish worker: a two-leg (sold + hedge) position, the post-exit
        cool-off timer, and the summary counters.
        """
        super().__init__(store, stop_event, broker)
        # Two-leg position shape replaces the default single-leg PaperPosition.
        self.pos = HedgedPaperPosition()
        # Wall-clock time of the most recent paper-trade exit. The cool-off
        # gate compares (now - last_exit) against POST_EXIT_COOLDOWN_MINUTES.
        self.last_exit_datetime: datetime | None = None
        self.post_exit_cooldown = timedelta(minutes=POST_EXIT_COOLDOWN_MINUTES)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0
        # Prevents the cool-off "skip" log line from spamming every poll.
        self._cooldown_log_bar_signature: tuple[Any, ...] | None = None

    def minimum_strategy_rows(self) -> int:
        """Resampled rows needed before a signal is evaluated (``min_strategy_rows``)."""
        return int(self.min_strategy_rows)

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Strategy-frame plumbing
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Resample to the strategy timeframe and add the Supertrend signals (base-class hook).

        With too few rows it returns the bare resampled frame, so the change-signature still
        moves forward as bars complete.
        """
        ohlc_3m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        if ohlc_3m is None or ohlc_3m.empty:
            return pd.DataFrame()
        if len(ohlc_3m) < self.minimum_strategy_rows():
            # Return the resampled frame unchanged so the base-class signature
            # gate still ticks forward as new 3-minute bars complete.
            return ohlc_3m
        return SUPERTREND_LOGIC.generate_supertrend_signals(ohlc_3m, SUPERTREND_SETTINGS)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Decision tree:
        1. In a position -> exit only on GREEN -> RED flip.
        2. Flat and inside cool-off -> ignore signals (log once per candle).
        3. Flat and outside cool-off -> enter on RED -> GREEN flip.
        """
        if strategy_frame is None or strategy_frame.empty:
            return
        if "startLongTrade" not in strategy_frame.columns or "endLongTrade" not in strategy_frame.columns:
            return

        last_row = strategy_frame.iloc[-1]
        start_long = bool(last_row.get("startLongTrade", False))
        end_long = bool(last_row.get("endLongTrade", False))
        close_price = _safe_float(last_row.get("close", 0.0), 0.0)
        # Read into an explicitly-Any local first: `errors="coerce"` is
        # precisely how a missing timestamp becomes NaT here, but the stubs
        # reject an Optional first argument outright.
        raw_candle_ts: Any = last_row.get("timestamp")
        latest_candle_ts = pd.to_datetime(raw_candle_ts, errors="coerce")

        if self.pos.active:
            if end_long:
                self.exit_position("SUPERTREND_FLIP_TO_RED")
            return

        if self._is_in_post_exit_cooldown():
            if start_long:
                candle_key = (latest_candle_ts, start_long)
                if self._cooldown_log_bar_signature != candle_key:
                    self._cooldown_log_bar_signature = candle_key
                    elapsed = datetime.now() - (self.last_exit_datetime or datetime.now())
                    self.log.info(
                        "Post-exit cool-off active (elapsed=%.1fs). Skipping bullish entry at candle %s.",
                        elapsed.total_seconds(),
                        latest_candle_ts,
                    )
            return

        if start_long:
            self.signal_count += 1
            if close_price <= 0:
                self.log.warning(
                    "Bullish flip detected but candle close looks invalid (%.4f). Skipping.",
                    close_price,
                )
                return
            self._enter_hedged_bullish_position(close_price, latest_candle_ts)

    def _is_in_post_exit_cooldown(self) -> bool:
        """True while less than the post-exit cool-off has passed since the last paper exit."""
        if self.last_exit_datetime is None:
            return False
        return (datetime.now() - self.last_exit_datetime) < self.post_exit_cooldown

    # ------------------------------------------------------------------
    # Hedged entry (PE legs - strike selection lives HERE per the user's hint)
    # ------------------------------------------------------------------
    def _pick_hedged_puts(self, spot_price: float) -> tuple[dict, dict, date] | None:
        """
        Pick the main (SELL ~Rs.160) and hedge (BUY ~Rs.10) PE legs for the
        CURRENT-WEEK expiry.

        Per-step:
        1. Resolve the current-week expiry (Hedged Puts rule).
        2. List every PE row for that expiry.
        3. Batch-fetch LTPs for all candidate security_ids.
        4. Cache the LTPs in the shared store so any later read benefits.
        5. Pick main by closest LTP to ~160, then hedge by closest LTP to ~10
           (excluding the main leg's security_id so a tie cannot pick the
           same strike twice).
        """
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
        except Exception as exc:
            self.log.warning("Cannot resolve current-week expiry: %s", exc)
            return None

        try:
            puts = self.contract_resolver.list_puts_for_expiry(expiry)
        except Exception as exc:
            self.log.warning("Cannot list PE rows for expiry %s: %s", expiry, exc)
            return None
        if puts.empty:
            self.log.warning("No PE options available for expiry %s.", expiry)
            return None

        sec_ids = [int(sid) for sid in puts["security_id"].tolist() if int(sid) > 0]
        if not sec_ids:
            self.log.warning("PE list for expiry %s has no valid security_ids.", expiry)
            return None

        try:
            ltp_map = self.broker.fetch_ltp_map({OPTION_EXCHANGE_SEGMENT: sec_ids})
        except Exception as exc:
            self.log.warning("PE LTP batch fetch failed for expiry %s: %s", expiry, exc)
            return None

        if not ltp_map:
            self.log.warning(
                "PE LTP batch fetch returned no prices for expiry %s (spot=%.2f).",
                expiry,
                spot_price,
            )
            return None

        self.store.update_ltp_map(ltp_map)

        try:
            main = self.contract_resolver.pick_put_by_target_premium(puts, ltp_map, MAIN_PUT_TARGET_PREMIUM)
        except Exception as exc:
            self.log.warning(
                "Cannot pick main put near %.2f for expiry %s: %s",
                MAIN_PUT_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        try:
            hedge = self.contract_resolver.pick_put_by_target_premium(
                puts,
                ltp_map,
                HEDGE_PUT_TARGET_PREMIUM,
                exclude_security_ids={int(main["security_id"])},
            )
        except Exception as exc:
            self.log.warning(
                "Cannot pick hedge put near %.2f for expiry %s: %s",
                HEDGE_PUT_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        return main, hedge, expiry

    def _enter_hedged_bullish_position(self, entry_underlying: float, latest_candle_ts) -> bool:
        """Open a new hedged bullish paper position (SELL Rs.160 PE + BUY Rs.10 PE)."""
        if not self._market_data_entries_allowed():
            return False
        spot = self._get_underlying_spot(fallback=entry_underlying)
        if spot <= 0:
            self.log.warning("Skipping bullish entry because NIFTY spot LTP was unavailable.")
            return False

        picked = self._pick_hedged_puts(spot)
        if picked is None:
            return False
        main, hedge, expiry = picked

        main_lot_size = _to_int_safe(main.get("lot_size"), 0)
        hedge_lot_size = _to_int_safe(hedge.get("lot_size"), 0)
        if main_lot_size <= 0 or hedge_lot_size <= 0:
            self.log.warning(
                "Skipping bullish entry: invalid lot size (main=%s hedge=%s).",
                main_lot_size,
                hedge_lot_size,
            )
            return False

        main_qty = main_lot_size * self.lots
        hedge_qty = hedge_lot_size * self.lots
        main_entry_price = _safe_float(main.get("entry_ltp"), 0.0)
        hedge_entry_price = _safe_float(hedge.get("entry_ltp"), 0.0)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning(
                "Skipping bullish entry: invalid entry premium(s) main=%.2f hedge=%.2f.",
                main_entry_price,
                hedge_entry_price,
            )
            return False
        # MAT-113: subscribe both legs before pricing them, then take the entry as
        # soon as the feed quotes them rather than after a fixed delay.
        main_entry_price, main_mark_is_fresh, main_feed_key = self._subscribe_then_price(main)
        hedge_entry_price, hedge_mark_is_fresh, hedge_feed_key = self._subscribe_then_price(hedge)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning("Skipping bullish entry because a dealable leg price is unavailable.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False
        if self.live_trading and not (main_mark_is_fresh and hedge_mark_is_fresh):
            self.log.error("REFUSING LIVE bullish spread entry because a leg price is stale.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False

        main_live_order = {
            "option_type": str(main["option_type"]),
            "strike": float(main["strike"]),
            "expiry": main["expiry_date"],
            "quantity": main_qty,
            "dhan_symbol": str(main["trading_symbol"]),
        }
        hedge_live_order = {
            "option_type": str(hedge["option_type"]),
            "strike": float(hedge["strike"]),
            "expiry": hedge["expiry_date"],
            "quantity": hedge_qty,
            "dhan_symbol": str(hedge["trading_symbol"]),
        }
        order_result = self._place_real_hedged_entry(
            main_live_order,
            hedge_live_order,
        )
        if not self._entry_outcome_allows_position(order_result):
            return False
        main_qty = int(main_live_order["quantity"])
        hedge_qty = int(hedge_live_order["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        main_live_leg = (
            main_live_order.get("live_leg")
            if isinstance(main_live_order.get("live_leg"), LiveLegState) and main_live_order["live_leg"].entry_complete
            else None
        )
        hedge_live_leg = (
            hedge_live_order.get("live_leg")
            if isinstance(hedge_live_order.get("live_leg"), LiveLegState)
            and hedge_live_order["live_leg"].entry_complete
            else None
        )
        main_entry_price, main_entry_price_quality = self._accounting_price(
            main_live_leg,
            main_entry_price,
            mark_is_fresh=main_mark_is_fresh,
            phase="ENTRY",
        )
        hedge_entry_price, hedge_entry_price_quality = self._accounting_price(
            hedge_live_leg,
            hedge_entry_price,
            mark_is_fresh=hedge_mark_is_fresh,
            phase="ENTRY",
        )

        # Subscribe both legs so the fetcher keeps refreshing their LTPs.
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(main["security_id"]),
                exchange_segment=str(main["exchange_segment"]),
                trading_symbol=str(main["trading_symbol"]),
                right=str(main["option_type"]),
                strike=float(main["strike"]),
                expiry=main["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(hedge["security_id"]),
                exchange_segment=str(hedge["exchange_segment"]),
                trading_symbol=str(hedge["trading_symbol"]),
                right=str(hedge["option_type"]),
                strike=float(hedge["strike"]),
                expiry=hedge["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )

        main_order_id = self._next_paper_order_id("SELL")
        hedge_order_id = self._next_paper_order_id("BUY")

        self.pos = HedgedPaperPosition(
            active=True,
            direction="LONG",
            main_live_leg=main_live_leg,
            hedge_live_leg=hedge_live_leg,
            entry_underlying=float(entry_underlying),
            entry_timestamp=datetime.now(),
            main_symbol=str(main["trading_symbol"]),
            main_side="SELL",
            main_security_id=int(main["security_id"]),
            main_exchange_segment=str(main["exchange_segment"]),
            main_right=str(main["option_type"]),
            main_strike=float(main["strike"]),
            main_expiry=main["expiry_date"],
            main_lot_size=main_lot_size,
            main_quantity=main_qty,
            main_entry_price=main_entry_price,
            main_entry_price_quality=main_entry_price_quality,
            main_entry_order_id=main_order_id,
            hedge_symbol=str(hedge["trading_symbol"]),
            hedge_side="BUY",
            hedge_security_id=int(hedge["security_id"]),
            hedge_exchange_segment=str(hedge["exchange_segment"]),
            hedge_right=str(hedge["option_type"]),
            hedge_strike=float(hedge["strike"]),
            hedge_expiry=hedge["expiry_date"],
            hedge_lot_size=hedge_lot_size,
            hedge_quantity=hedge_qty,
            hedge_entry_price=hedge_entry_price,
            hedge_entry_price_quality=hedge_entry_price_quality,
            hedge_entry_order_id=hedge_order_id,
        )

        self.entry_submit_count += 1
        net_credit = (main_entry_price * main_qty) - (hedge_entry_price * hedge_qty)
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": self.pos.direction,
                "lots": self.lots,
                "lot_size": self.pos.main_lot_size,
                "quantity": self.pos.main_quantity,
                "expiry": (self.pos.main_expiry.isoformat() if self.pos.main_expiry is not None else "NA"),
                "legs": [
                    {
                        "symbol": self.pos.main_symbol,
                        "side": self.pos.main_side,
                        "right": self.pos.main_right,
                        "strike": self.pos.main_strike,
                        "entry_price": self.pos.main_entry_price,
                        "entry_price_quality": self.pos.main_entry_price_quality,
                    },
                    {
                        "symbol": self.pos.hedge_symbol,
                        "side": self.pos.hedge_side,
                        "right": self.pos.hedge_right,
                        "strike": self.pos.hedge_strike,
                        "entry_price": self.pos.hedge_entry_price,
                        "entry_price_quality": self.pos.hedge_entry_price_quality,
                    },
                ],
            }
        )
        expiry_txt = expiry.isoformat() if expiry is not None else "NA"
        self.log.info(
            "ENTRY LONG (bullish) | Candle=%s | Expiry=%s | "
            "MainSELL %s Strike=%.2f Qty=%s @ %.2f | "
            "HedgeBUY %s Strike=%.2f Qty=%s @ %.2f | "
            "Spot=%.2f | EntryUnderlying=%.2f | NetCredit=%.2f | "
            "MainPaperRef=%s | HedgePaperRef=%s",
            latest_candle_ts,
            expiry_txt,
            self.pos.main_symbol,
            self.pos.main_strike,
            main_qty,
            main_entry_price,
            self.pos.hedge_symbol,
            self.pos.hedge_strike,
            hedge_qty,
            hedge_entry_price,
            spot,
            entry_underlying,
            net_credit,
            main_order_id,
            hedge_order_id,
        )
        return True

    # ------------------------------------------------------------------
    # Exit and PnL
    # ------------------------------------------------------------------
    def _get_open_position_pnl(self) -> float:
        """
        Live MTM on the open hedged position.

        Main leg (SOLD PE)   -> (entry - live) * qty.
        Hedge leg (BOUGHT PE) -> (live - entry) * qty.
        """
        if not self.pos.active:
            return 0.0
        main_live = self._get_option_ltp(
            self.pos.main_exchange_segment,
            self.pos.main_security_id,
            fallback=self.pos.main_entry_price,
        )
        hedge_live = self._get_option_ltp(
            self.pos.hedge_exchange_segment,
            self.pos.hedge_security_id,
            fallback=self.pos.hedge_entry_price,
        )
        main_pnl = (self.pos.main_entry_price - main_live) * self.pos.main_quantity
        hedge_pnl = (hedge_live - self.pos.hedge_entry_price) * self.pos.hedge_quantity
        return float(main_pnl + hedge_pnl)

    def exit_position(self, reason: str) -> None:
        """Close both PE legs of the bullish hedged trade and start cool-off."""
        if not self.pos.active:
            return

        closed = self.pos
        main_exit_price, main_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.main_exchange_segment,
            closed.main_security_id,
        )
        hedge_exit_price, hedge_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
        )
        if main_exit_price <= 0:
            main_exit_price = closed.main_entry_price
            main_exit_mark_is_fresh = False
        if hedge_exit_price <= 0:
            hedge_exit_price = closed.hedge_entry_price
            hedge_exit_mark_is_fresh = False

        had_live_exposure = closed.live_legs_open
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        main_live_order: dict[str, Any] = {
            "option_type": closed.main_right,
            "strike": closed.main_strike,
            "expiry": closed.main_expiry,
            "quantity": closed.main_quantity,
            "dhan_symbol": closed.main_symbol,
            "live_leg": closed.main_live_leg,
        }
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        hedge_live_order: dict[str, Any] = {
            "option_type": closed.hedge_right,
            "strike": closed.hedge_strike,
            "expiry": closed.hedge_expiry,
            "quantity": closed.hedge_quantity,
            "dhan_symbol": closed.hedge_symbol,
            "live_leg": closed.hedge_live_leg,
        }
        order_result = self._place_real_hedged_exit(
            main_live_order,
            hedge_live_order,
        )
        closed.main_live_leg = main_live_order.get("live_leg")
        closed.hedge_live_leg = hedge_live_order.get("live_leg")
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_exposure,
            is_exit=True,
        )

        # If a LIVE hedged exit did not confirm fills on BOTH legs, real exposure
        # is still open. Do NOT flatten the books; keep the position for broker
        # reconciliation or manual square-off.
        if had_live_exposure and closed.live_legs_open:
            self.log.error(
                "LIVE HEDGED EXIT NOT CONFIRMED | %s %s | Reason=%s | position kept OPEN "
                "for reconciliation/manual square-off (main=%s, hedge=%s).",
                self.strategy_name,
                closed.direction,
                reason,
                closed.main_symbol,
                closed.hedge_symbol,
            )
            self.publish_trade_event(
                {
                    "action": "EXIT_FAILED",
                    "mode": exec_mode,
                    "direction": closed.direction,
                    "reason": reason,
                    "legs": [
                        {
                            "symbol": closed.main_symbol,
                            "side": "BUY",
                            "right": closed.main_right,
                            "strike": closed.main_strike,
                        },
                        {
                            "symbol": closed.hedge_symbol,
                            "side": "SELL",
                            "right": closed.hedge_right,
                            "strike": closed.hedge_strike,
                        },
                    ],
                }
            )
            return

        main_exit_price, main_exit_price_quality = self._accounting_price(
            closed.main_live_leg if had_live_exposure else None,
            main_exit_price,
            mark_is_fresh=main_exit_mark_is_fresh,
            phase="EXIT",
        )
        hedge_exit_price, hedge_exit_price_quality = self._accounting_price(
            closed.hedge_live_leg if had_live_exposure else None,
            hedge_exit_price,
            mark_is_fresh=hedge_exit_mark_is_fresh,
            phase="EXIT",
        )

        main_pnl = (closed.main_entry_price - main_exit_price) * closed.main_quantity
        hedge_pnl = (hedge_exit_price - closed.hedge_entry_price) * closed.hedge_quantity
        total_pnl = main_pnl + hedge_pnl

        self.completed_trades += 1
        self.exit_count += 1
        self.realized_pnl += total_pnl
        # Stamp the cool-off clock the moment the exit lands.
        self.last_exit_datetime = datetime.now()

        total_pnl_colored = self._color_pnl_text(total_pnl)
        main_order_id = self._next_paper_order_id("BUY")  # Buy-to-close main.
        hedge_order_id = self._next_paper_order_id("SELL")  # Sell-to-close hedge.

        expiry_txt = closed.main_expiry.isoformat() if closed.main_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | Reason=%s | Expiry=%s | "
            "MainBUY-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "HedgeSELL-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "TotalPnL=%.2f | CumPnL=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            closed.direction,
            reason,
            expiry_txt,
            closed.main_symbol,
            closed.main_strike,
            closed.main_quantity,
            closed.main_entry_price,
            main_exit_price,
            main_pnl,
            closed.hedge_symbol,
            closed.hedge_strike,
            closed.hedge_quantity,
            closed.hedge_entry_price,
            hedge_exit_price,
            hedge_pnl,
            total_pnl,
            self.realized_pnl,
            main_order_id,
            hedge_order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {closed.direction} | "
            f"Reason={reason} | TotalP&L={total_pnl_colored} | "
            f"Main={closed.main_symbol}@{closed.main_entry_price:.2f}->{main_exit_price:.2f} | "
            f"Hedge={closed.hedge_symbol}@{closed.hedge_entry_price:.2f}->{hedge_exit_price:.2f}"
        )

        self.store.unregister_option_subscription(
            closed.main_exchange_segment,
            closed.main_security_id,
            owner_id=self._execution_owner_id,
        )
        self.store.unregister_option_subscription(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
            owner_id=self._execution_owner_id,
        )

        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": bool(had_live_exposure and closed.live_legs_open),
                "direction": closed.direction,
                "reason": reason,
                "lots": self.lots,
                "lot_size": closed.main_lot_size,
                "quantity": closed.main_quantity,
                "pnl": total_pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed.main_symbol,
                        "side": closed.main_side,
                        "right": closed.main_right,
                        "strike": closed.main_strike,
                        "entry_price": closed.main_entry_price,
                        "entry_price_quality": closed.main_entry_price_quality,
                        "exit_price": main_exit_price,
                        "exit_price_quality": main_exit_price_quality,
                    },
                    {
                        "symbol": closed.hedge_symbol,
                        "side": closed.hedge_side,
                        "right": closed.hedge_right,
                        "strike": closed.hedge_strike,
                        "entry_price": closed.hedge_entry_price,
                        "entry_price_quality": closed.hedge_entry_price_quality,
                        "exit_price": hedge_exit_price,
                        "exit_price_quality": hedge_exit_price_quality,
                    },
                ],
            }
        )
        self.after_exit(closed, reason)
        self.pos = HedgedPaperPosition()


# =============================================================================
# DONCHIAN BEARISH WORKER (5-min, hedged CE spread)
# =============================================================================
class DonchianBearishWorker(BasePaperStrategyWorker):
    """
    Hedged-CE bearish strategy.

    SPEC RECAP
    ----------
    - ENTRY: on a CLOSED 5-minute candle where the Donchian Bearish signal
      generator emits `startShortTrade == True` AND the wall-clock is inside
      the bearish entry window (09:25 - 10:59).
        * MAIN  (SELL): current-week CE with live LTP closest to Rs.160.
        * HEDGE (BUY) : current-week CE with live LTP closest to Rs.10.
    - EXIT : the signal generator does NOT emit exit signals. Exits come
      from three sources, ALL checked on every poll (not only on new
      5-min candle closes):
        * SL     : NIFTY spot >= entry_spot * (1 + 0.0020) -> EXIT_SL
        * TARGET : NIFTY spot <= entry_spot * (1 - 0.0040) -> EXIT_TARGET
        * 15:14  : universal time cutoff -> TIME_CUTOFF_1514
    - WINDOW : NO new entries after 10:59. Positions opened during the
      entry window keep running until SL/target/15:14 fires.

    EXPIRY RULE: this is the Hedged Puts family, so we use
    `OptionsContractResolver.get_current_week_expiry()`.

    STRIKE RULE: lives in this worker (`_pick_hedged_calls`).

    RUN-LOOP OVERRIDE: the base loop only dispatches when the candle
    signature changes, which is correct for ENTRIES (closed-candle
    semantics) but wrong for EXITS (must respond to live spot moves).
    We override `run` to run SL/target every poll and dispatch entries
    on the signature gate.
    """

    # Both hedged workers REPLACE the base class's single-leg PaperPosition
    # with a two-leg HedgedPaperPosition in their own __init__. Declaring that
    # here is a pure annotation -- it creates no class attribute and changes no
    # runtime behaviour -- but it is what lets the type checker see the main_*
    # and hedge_* fields this class actually uses.
    pos: HedgedPaperPosition

    strategy_name = "DonchianBearish"
    timeframe = "1"
    poll_seconds = BEARISH_POLL_SECONDS
    lots = BEARISH_LOTS
    max_loss = BEARISH_MAX_LOSS
    trading_start_hour = BEARISH_TRADING_START_HOUR
    trading_start_minute = BEARISH_TRADING_START_MINUTE
    # Universal square-off so this worker aligns with Supertrend at 15:14.
    square_off_hour = SUPERTREND_SQUARE_OFF_HOUR
    square_off_minute = SUPERTREND_SQUARE_OFF_MINUTE

    derived_timeframe_minutes = BEARISH_TIMEFRAME_MINUTES
    # Donchian needs `length + a few` rows for a meaningful latest signal.
    min_strategy_rows = DONCHIAN_LENGTH + 5

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Donchian Bearish worker: a two-leg (sold + hedge) position and the summary
        counters.
        """
        super().__init__(store, stop_event, broker)
        # Two-leg shape replaces the default single-leg PaperPosition.
        self.pos = HedgedPaperPosition()
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0
        # Used to log the "outside entry window" message at most once
        # per 5-minute candle.
        self._cutoff_log_candle = None

    def minimum_strategy_rows(self) -> int:
        """Resampled rows needed before a signal is evaluated (``min_strategy_rows``)."""
        return int(self.min_strategy_rows)

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Strategy-frame plumbing
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Resample to the strategy timeframe and add the Donchian signals (base-class hook).

        With too few rows it returns the bare resampled frame, so the change-signature still
        moves forward as bars complete.
        """
        ohlc_5m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        if ohlc_5m is None or ohlc_5m.empty:
            return pd.DataFrame()
        if len(ohlc_5m) < self.minimum_strategy_rows():
            return ohlc_5m
        return DONCHIAN_BEARISH_LOGIC.generate_donchian_bearish_signals(ohlc_5m, DONCHIAN_BEARISH_SETTINGS)

    # ------------------------------------------------------------------
    # Entry window
    # ------------------------------------------------------------------
    def _is_inside_entry_window(self) -> bool:
        """True between BEARISH_TRADING_START_*:* and BEARISH_ENTRY_CUTOFF_*:*."""
        if is_before_time(self.trading_start_hour, self.trading_start_minute):
            return False
        return not is_after_time(BEARISH_ENTRY_CUTOFF_HOUR, BEARISH_ENTRY_CUTOFF_MINUTE)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        ENTRY-only logic. Exits for SL/target are handled in `run()` so they
        fire on every poll regardless of new candle closes.
        """
        if strategy_frame is None or strategy_frame.empty:
            return
        if "startShortTrade" not in strategy_frame.columns:
            return

        last_row = strategy_frame.iloc[-1]
        start_short = bool(last_row.get("startShortTrade", False))
        close_price = _safe_float(last_row.get("close", 0.0), 0.0)
        # Read into an explicitly-Any local first: `errors="coerce"` is
        # precisely how a missing timestamp becomes NaT here, but the stubs
        # reject an Optional first argument outright.
        raw_candle_ts: Any = last_row.get("timestamp")
        latest_candle_ts = pd.to_datetime(raw_candle_ts, errors="coerce")

        if self.pos.active:
            return  # Existing position -> no entry path on the candle close.

        if not start_short:
            return

        self.signal_count += 1

        if not self._is_inside_entry_window():
            if self._cutoff_log_candle != latest_candle_ts:
                self._cutoff_log_candle = latest_candle_ts
                self.log.info(
                    "Bearish signal at candle %s ignored: outside entry window (%02d:%02d -> %02d:%02d).",
                    latest_candle_ts,
                    self.trading_start_hour,
                    self.trading_start_minute,
                    BEARISH_ENTRY_CUTOFF_HOUR,
                    BEARISH_ENTRY_CUTOFF_MINUTE,
                )
            return

        if close_price <= 0:
            self.log.warning(
                "Bearish signal fired but candle close looks invalid (%.4f). Skipping.",
                close_price,
            )
            return

        self._enter_hedged_bearish_position(close_price, latest_candle_ts)

    # ------------------------------------------------------------------
    # Hedged entry (CE legs - strike selection lives HERE per the user's hint)
    # ------------------------------------------------------------------
    def _pick_hedged_calls(self, spot_price: float) -> tuple[dict, dict, date] | None:
        """
        Pick the main (SELL ~Rs.160) and hedge (BUY ~Rs.10) CE legs for the
        CURRENT-WEEK expiry. Mirror of `_pick_hedged_puts` with PE swapped
        for CE.
        """
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
        except Exception as exc:
            self.log.warning("Cannot resolve current-week expiry: %s", exc)
            return None

        try:
            calls = self.contract_resolver.list_calls_for_expiry(expiry)
        except Exception as exc:
            self.log.warning("Cannot list CE rows for expiry %s: %s", expiry, exc)
            return None
        if calls.empty:
            self.log.warning("No CE options available for expiry %s.", expiry)
            return None

        sec_ids = [int(sid) for sid in calls["security_id"].tolist() if int(sid) > 0]
        if not sec_ids:
            self.log.warning("CE list for expiry %s has no valid security_ids.", expiry)
            return None

        try:
            ltp_map = self.broker.fetch_ltp_map({OPTION_EXCHANGE_SEGMENT: sec_ids})
        except Exception as exc:
            self.log.warning("CE LTP batch fetch failed for expiry %s: %s", expiry, exc)
            return None
        if not ltp_map:
            self.log.warning(
                "CE LTP batch fetch returned no prices for expiry %s (spot=%.2f).",
                expiry,
                spot_price,
            )
            return None

        self.store.update_ltp_map(ltp_map)

        try:
            main = self.contract_resolver.pick_call_by_target_premium(calls, ltp_map, MAIN_CALL_TARGET_PREMIUM)
        except Exception as exc:
            self.log.warning(
                "Cannot pick main call near %.2f for expiry %s: %s",
                MAIN_CALL_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        try:
            hedge = self.contract_resolver.pick_call_by_target_premium(
                calls,
                ltp_map,
                HEDGE_CALL_TARGET_PREMIUM,
                exclude_security_ids={int(main["security_id"])},
            )
        except Exception as exc:
            self.log.warning(
                "Cannot pick hedge call near %.2f for expiry %s: %s",
                HEDGE_CALL_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        return main, hedge, expiry

    def _enter_hedged_bearish_position(self, entry_underlying: float, latest_candle_ts) -> bool:
        """Open a new hedged bearish paper position (SELL Rs.160 CE + BUY Rs.10 CE)."""
        if not self._market_data_entries_allowed():
            return False
        spot = self._get_underlying_spot(fallback=entry_underlying)
        if spot <= 0:
            self.log.warning("Skipping bearish entry because NIFTY spot LTP was unavailable.")
            return False

        picked = self._pick_hedged_calls(spot)
        if picked is None:
            return False
        main, hedge, expiry = picked

        main_lot_size = _to_int_safe(main.get("lot_size"), 0)
        hedge_lot_size = _to_int_safe(hedge.get("lot_size"), 0)
        if main_lot_size <= 0 or hedge_lot_size <= 0:
            self.log.warning(
                "Skipping bearish entry: invalid lot size (main=%s hedge=%s).",
                main_lot_size,
                hedge_lot_size,
            )
            return False

        main_qty = main_lot_size * self.lots
        hedge_qty = hedge_lot_size * self.lots
        main_entry_price = _safe_float(main.get("entry_ltp"), 0.0)
        hedge_entry_price = _safe_float(hedge.get("entry_ltp"), 0.0)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning(
                "Skipping bearish entry: invalid entry premium(s) main=%.2f hedge=%.2f.",
                main_entry_price,
                hedge_entry_price,
            )
            return False
        # MAT-113: subscribe both legs before pricing them, then take the entry as
        # soon as the feed quotes them rather than after a fixed delay.
        main_entry_price, main_mark_is_fresh, main_feed_key = self._subscribe_then_price(main)
        hedge_entry_price, hedge_mark_is_fresh, hedge_feed_key = self._subscribe_then_price(hedge)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning("Skipping bearish entry because a dealable leg price is unavailable.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False
        if self.live_trading and not (main_mark_is_fresh and hedge_mark_is_fresh):
            self.log.error("REFUSING LIVE bearish spread entry because a leg price is stale.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False

        main_live_order = {
            "option_type": str(main["option_type"]),
            "strike": float(main["strike"]),
            "expiry": main["expiry_date"],
            "quantity": main_qty,
            "dhan_symbol": str(main["trading_symbol"]),
        }
        hedge_live_order = {
            "option_type": str(hedge["option_type"]),
            "strike": float(hedge["strike"]),
            "expiry": hedge["expiry_date"],
            "quantity": hedge_qty,
            "dhan_symbol": str(hedge["trading_symbol"]),
        }
        order_result = self._place_real_hedged_entry(
            main_live_order,
            hedge_live_order,
        )
        if not self._entry_outcome_allows_position(order_result):
            return False
        main_qty = int(main_live_order["quantity"])
        hedge_qty = int(hedge_live_order["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        main_live_leg = (
            main_live_order.get("live_leg")
            if isinstance(main_live_order.get("live_leg"), LiveLegState) and main_live_order["live_leg"].entry_complete
            else None
        )
        hedge_live_leg = (
            hedge_live_order.get("live_leg")
            if isinstance(hedge_live_order.get("live_leg"), LiveLegState)
            and hedge_live_order["live_leg"].entry_complete
            else None
        )
        main_entry_price, main_entry_price_quality = self._accounting_price(
            main_live_leg,
            main_entry_price,
            mark_is_fresh=main_mark_is_fresh,
            phase="ENTRY",
        )
        hedge_entry_price, hedge_entry_price_quality = self._accounting_price(
            hedge_live_leg,
            hedge_entry_price,
            mark_is_fresh=hedge_mark_is_fresh,
            phase="ENTRY",
        )

        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(main["security_id"]),
                exchange_segment=str(main["exchange_segment"]),
                trading_symbol=str(main["trading_symbol"]),
                right=str(main["option_type"]),
                strike=float(main["strike"]),
                expiry=main["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(hedge["security_id"]),
                exchange_segment=str(hedge["exchange_segment"]),
                trading_symbol=str(hedge["trading_symbol"]),
                right=str(hedge["option_type"]),
                strike=float(hedge["strike"]),
                expiry=hedge["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )

        main_order_id = self._next_paper_order_id("SELL")
        hedge_order_id = self._next_paper_order_id("BUY")

        # `entry_underlying` = spot at entry (anchor for SL/target).
        self.pos = HedgedPaperPosition(
            active=True,
            direction="SHORT",
            main_live_leg=main_live_leg,
            hedge_live_leg=hedge_live_leg,
            entry_underlying=float(spot),
            entry_timestamp=datetime.now(),
            main_symbol=str(main["trading_symbol"]),
            main_side="SELL",
            main_security_id=int(main["security_id"]),
            main_exchange_segment=str(main["exchange_segment"]),
            main_right=str(main["option_type"]),
            main_strike=float(main["strike"]),
            main_expiry=main["expiry_date"],
            main_lot_size=main_lot_size,
            main_quantity=main_qty,
            main_entry_price=main_entry_price,
            main_entry_price_quality=main_entry_price_quality,
            main_entry_order_id=main_order_id,
            hedge_symbol=str(hedge["trading_symbol"]),
            hedge_side="BUY",
            hedge_security_id=int(hedge["security_id"]),
            hedge_exchange_segment=str(hedge["exchange_segment"]),
            hedge_right=str(hedge["option_type"]),
            hedge_strike=float(hedge["strike"]),
            hedge_expiry=hedge["expiry_date"],
            hedge_lot_size=hedge_lot_size,
            hedge_quantity=hedge_qty,
            hedge_entry_price=hedge_entry_price,
            hedge_entry_price_quality=hedge_entry_price_quality,
            hedge_entry_order_id=hedge_order_id,
        )

        self.entry_submit_count += 1
        net_credit = (main_entry_price * main_qty) - (hedge_entry_price * hedge_qty)
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": self.pos.direction,
                "lots": self.lots,
                "lot_size": self.pos.main_lot_size,
                "quantity": self.pos.main_quantity,
                "expiry": (self.pos.main_expiry.isoformat() if self.pos.main_expiry is not None else "NA"),
                "legs": [
                    {
                        "symbol": self.pos.main_symbol,
                        "side": self.pos.main_side,
                        "right": self.pos.main_right,
                        "strike": self.pos.main_strike,
                        "entry_price": self.pos.main_entry_price,
                        "entry_price_quality": self.pos.main_entry_price_quality,
                    },
                    {
                        "symbol": self.pos.hedge_symbol,
                        "side": self.pos.hedge_side,
                        "right": self.pos.hedge_right,
                        "strike": self.pos.hedge_strike,
                        "entry_price": self.pos.hedge_entry_price,
                        "entry_price_quality": self.pos.hedge_entry_price_quality,
                    },
                ],
            }
        )
        sl_level = spot * (1.0 + BEARISH_SL_UP_PCT)
        tp_level = spot * (1.0 - BEARISH_TARGET_DOWN_PCT)
        expiry_txt = expiry.isoformat() if expiry is not None else "NA"
        self.log.info(
            "ENTRY SHORT (bearish) | Candle=%s | Expiry=%s | "
            "MainSELL %s Strike=%.2f Qty=%s @ %.2f | "
            "HedgeBUY %s Strike=%.2f Qty=%s @ %.2f | "
            "Spot=%.2f | SL(spot>=)=%.2f | Target(spot<=)=%.2f | "
            "NetCredit=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            latest_candle_ts,
            expiry_txt,
            self.pos.main_symbol,
            self.pos.main_strike,
            main_qty,
            main_entry_price,
            self.pos.hedge_symbol,
            self.pos.hedge_strike,
            hedge_qty,
            hedge_entry_price,
            spot,
            sl_level,
            tp_level,
            net_credit,
            main_order_id,
            hedge_order_id,
        )
        return True

    # ------------------------------------------------------------------
    # SL / target intra-poll exit check
    # ------------------------------------------------------------------
    def _check_sl_target_and_exit(self) -> bool:
        """
        Compare live spot against SL / target levels anchored at entry_spot.
        Returns True if an exit fired so the caller can skip the entry path
        for this poll cycle.
        """
        if not self.pos.active:
            return False
        entry_spot = float(self.pos.entry_underlying)
        if entry_spot <= 0:
            # Defensive: should never happen if entry populated the field.
            return False

        spot = self._get_underlying_spot(fallback=0.0)
        if spot <= 0:
            return False  # No live spot this poll - try again next time.

        sl_level = entry_spot * (1.0 + BEARISH_SL_UP_PCT)
        tp_level = entry_spot * (1.0 - BEARISH_TARGET_DOWN_PCT)

        if spot >= sl_level:
            self.log.info(
                "Bearish SL hit | EntrySpot=%.2f | LiveSpot=%.2f | SL=%.2f",
                entry_spot,
                spot,
                sl_level,
            )
            self.exit_position("EXIT_SL")
            return True
        if spot <= tp_level:
            self.log.info(
                "Bearish target hit | EntrySpot=%.2f | LiveSpot=%.2f | Target=%.2f",
                entry_spot,
                spot,
                tp_level,
            )
            self.exit_position("EXIT_TARGET")
            return True
        return False

    # ------------------------------------------------------------------
    # Main loop override: SL/target every poll, entries on signature change
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Same shape as `BasePaperStrategyWorker.run` but with an extra step:
        `_check_sl_target_and_exit()` runs every poll while a position is
        open. If an exit fires, we skip the entry path for that poll.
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
                            "Before strategy start (%02d:%02d). Waiting to begin processing.",
                            self.trading_start_hour,
                            self.trading_start_minute,
                        )
                        self.preopen_wait_logged = True
                    self.wait_for_next_poll()
                    continue
                self.preopen_wait_logged = False

                # SL / target check runs every poll while a position is open.
                if self._check_sl_target_and_exit():
                    self.wait_for_next_poll()
                    continue

                snapshot = self.store.get(self.timeframe)
                if snapshot is None or snapshot.frame.empty:
                    self.wait_for_next_poll()
                    continue
                if len(snapshot.frame) < MIN_BARS:
                    self.wait_for_next_poll()
                    continue

                strategy_frame = self.build_strategy_frame(snapshot.frame)
                if strategy_frame is None or strategy_frame.empty:
                    self.wait_for_next_poll()
                    continue
                if len(strategy_frame) < self.minimum_strategy_rows():
                    self.wait_for_next_poll()
                    continue

                frame_signature = build_last_row_signature(strategy_frame)
                if frame_signature is None:
                    self.wait_for_next_poll()
                    continue
                if self.last_processed_frame_signature == frame_signature:
                    self.wait_for_next_poll()
                    continue

                self.last_processed_frame_signature = frame_signature
                self.process_strategy_frame(strategy_frame)
            except Exception as exc:
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)

    # ------------------------------------------------------------------
    # Exit and PnL (CE legs - same math as bullish, opposite right)
    # ------------------------------------------------------------------
    def _get_open_position_pnl(self) -> float:
        """
        Live MTM on the open bearish hedged position.

        Main leg (SOLD CE)    -> (entry - live) * qty.
        Hedge leg (BOUGHT CE) -> (live - entry) * qty.
        Identical math to the bullish version; only the option right (CE
        vs PE) differs because the legs being valued are different.
        """
        if not self.pos.active:
            return 0.0
        main_live = self._get_option_ltp(
            self.pos.main_exchange_segment,
            self.pos.main_security_id,
            fallback=self.pos.main_entry_price,
        )
        hedge_live = self._get_option_ltp(
            self.pos.hedge_exchange_segment,
            self.pos.hedge_security_id,
            fallback=self.pos.hedge_entry_price,
        )
        main_pnl = (self.pos.main_entry_price - main_live) * self.pos.main_quantity
        hedge_pnl = (hedge_live - self.pos.hedge_entry_price) * self.pos.hedge_quantity
        return float(main_pnl + hedge_pnl)

    def exit_position(self, reason: str) -> None:
        """Close both CE legs of the bearish hedged trade. No cool-off here."""
        if not self.pos.active:
            return

        closed = self.pos
        main_exit_price, main_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.main_exchange_segment,
            closed.main_security_id,
        )
        hedge_exit_price, hedge_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
        )
        if main_exit_price <= 0:
            main_exit_price = closed.main_entry_price
            main_exit_mark_is_fresh = False
        if hedge_exit_price <= 0:
            hedge_exit_price = closed.hedge_entry_price
            hedge_exit_mark_is_fresh = False

        had_live_exposure = closed.live_legs_open
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        main_live_order: dict[str, Any] = {
            "option_type": closed.main_right,
            "strike": closed.main_strike,
            "expiry": closed.main_expiry,
            "quantity": closed.main_quantity,
            "dhan_symbol": closed.main_symbol,
            "live_leg": closed.main_live_leg,
        }
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        hedge_live_order: dict[str, Any] = {
            "option_type": closed.hedge_right,
            "strike": closed.hedge_strike,
            "expiry": closed.hedge_expiry,
            "quantity": closed.hedge_quantity,
            "dhan_symbol": closed.hedge_symbol,
            "live_leg": closed.hedge_live_leg,
        }
        order_result = self._place_real_hedged_exit(
            main_live_order,
            hedge_live_order,
        )
        closed.main_live_leg = main_live_order.get("live_leg")
        closed.hedge_live_leg = hedge_live_order.get("live_leg")
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_exposure,
            is_exit=True,
        )

        # If a LIVE hedged exit did not confirm fills on BOTH legs, real exposure
        # is still open. Do NOT flatten the books; keep the position for broker
        # reconciliation or manual square-off.
        if had_live_exposure and closed.live_legs_open:
            self.log.error(
                "LIVE HEDGED EXIT NOT CONFIRMED | %s %s | Reason=%s | position kept OPEN "
                "for reconciliation/manual square-off (main=%s, hedge=%s).",
                self.strategy_name,
                closed.direction,
                reason,
                closed.main_symbol,
                closed.hedge_symbol,
            )
            self.publish_trade_event(
                {
                    "action": "EXIT_FAILED",
                    "mode": exec_mode,
                    "direction": closed.direction,
                    "reason": reason,
                    "legs": [
                        {
                            "symbol": closed.main_symbol,
                            "side": "BUY",
                            "right": closed.main_right,
                            "strike": closed.main_strike,
                        },
                        {
                            "symbol": closed.hedge_symbol,
                            "side": "SELL",
                            "right": closed.hedge_right,
                            "strike": closed.hedge_strike,
                        },
                    ],
                }
            )
            return

        main_exit_price, main_exit_price_quality = self._accounting_price(
            closed.main_live_leg if had_live_exposure else None,
            main_exit_price,
            mark_is_fresh=main_exit_mark_is_fresh,
            phase="EXIT",
        )
        hedge_exit_price, hedge_exit_price_quality = self._accounting_price(
            closed.hedge_live_leg if had_live_exposure else None,
            hedge_exit_price,
            mark_is_fresh=hedge_exit_mark_is_fresh,
            phase="EXIT",
        )

        main_pnl = (closed.main_entry_price - main_exit_price) * closed.main_quantity
        hedge_pnl = (hedge_exit_price - closed.hedge_entry_price) * closed.hedge_quantity
        total_pnl = main_pnl + hedge_pnl

        self.completed_trades += 1
        self.exit_count += 1
        self.realized_pnl += total_pnl

        total_pnl_colored = self._color_pnl_text(total_pnl)
        main_order_id = self._next_paper_order_id("BUY")  # Buy-to-close main.
        hedge_order_id = self._next_paper_order_id("SELL")  # Sell-to-close hedge.

        expiry_txt = closed.main_expiry.isoformat() if closed.main_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | Reason=%s | Expiry=%s | "
            "MainBUY-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "HedgeSELL-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "TotalPnL=%.2f | CumPnL=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            closed.direction,
            reason,
            expiry_txt,
            closed.main_symbol,
            closed.main_strike,
            closed.main_quantity,
            closed.main_entry_price,
            main_exit_price,
            main_pnl,
            closed.hedge_symbol,
            closed.hedge_strike,
            closed.hedge_quantity,
            closed.hedge_entry_price,
            hedge_exit_price,
            hedge_pnl,
            total_pnl,
            self.realized_pnl,
            main_order_id,
            hedge_order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {closed.direction} | "
            f"Reason={reason} | TotalP&L={total_pnl_colored} | "
            f"Main={closed.main_symbol}@{closed.main_entry_price:.2f}->{main_exit_price:.2f} | "
            f"Hedge={closed.hedge_symbol}@{closed.hedge_entry_price:.2f}->{hedge_exit_price:.2f}"
        )

        self.store.unregister_option_subscription(
            closed.main_exchange_segment,
            closed.main_security_id,
            owner_id=self._execution_owner_id,
        )
        self.store.unregister_option_subscription(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
            owner_id=self._execution_owner_id,
        )

        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": bool(had_live_exposure and closed.live_legs_open),
                "direction": closed.direction,
                "reason": reason,
                "lots": self.lots,
                "lot_size": closed.main_lot_size,
                "quantity": closed.main_quantity,
                "pnl": total_pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed.main_symbol,
                        "side": closed.main_side,
                        "right": closed.main_right,
                        "strike": closed.main_strike,
                        "entry_price": closed.main_entry_price,
                        "entry_price_quality": closed.main_entry_price_quality,
                        "exit_price": main_exit_price,
                        "exit_price_quality": main_exit_price_quality,
                    },
                    {
                        "symbol": closed.hedge_symbol,
                        "side": closed.hedge_side,
                        "right": closed.hedge_right,
                        "strike": closed.hedge_strike,
                        "entry_price": closed.hedge_entry_price,
                        "entry_price_quality": closed.hedge_entry_price_quality,
                        "exit_price": hedge_exit_price,
                        "exit_price_quality": hedge_exit_price_quality,
                    },
                ],
            }
        )
        self.after_exit(closed, reason)
        self.pos = HedgedPaperPosition()


# =============================================================================
# DELTA-0.2 HEDGED SPREAD WORKER (option-chain Greeks driven, dual-side)
# =============================================================================
class Delta20HedgedSpreadWorker(BasePaperStrategyWorker):
    """
    Hedged spread driven by option-chain Greeks, with two INDEPENDENT sides.

    BEGINNER-FRIENDLY OVERVIEW
    --------------------------
    Think of this strategy as TWO completely separate trades that just
    happen to share the same worker thread:
        * "CE side" : a CALL credit spread anchored at a 20-delta strike.
        * "PE side" : a PUT  credit spread anchored at a 20-delta strike.
    Each side has its own entry trigger, its own exit target, and its
    own active/flat state. They do not block or wait on each other.

    The "20-delta" anchor:
        At 09:20, we ask the broker for the live option chain (which
        includes Greeks). The CE we monitor is the call whose delta is
        closest to +0.20; the PE we monitor is the put whose delta is
        closest to -0.20. The premium of each at 09:20 is the "reference"
        we'll compare against for the rest of the session.

    Why these specific entry / exit triggers?
        * Entry on a 5% drop in the monitored premium = "the option is
          getting cheaper, the market is moving away from this strike,
          good time to be a seller". Selling the monitored strike +
          buying a further-OTM hedge gives us a defined-risk credit
          spread.
        * Exit on a 3x rise of the monitored premium = "the option got
          much more expensive, the market is rushing toward our short
          strike, time to close before assignment risk".
        * Strategy-wide max-loss (Rs.5000/lot) is a hard backstop in case
          the spread goes against us before the 3x trigger fires.
        * 15:20 force-close avoids carrying intraday positions overnight.

    SPEC RECAP (the user's brief, in code terms)
    --------------------------------------------
    - At 09:20 IST: pull the live option chain for the current-week
      expiry, pick:
        * the CE strike whose delta is closest to +DELTA20_TARGET_DELTA
        * the PE strike whose delta is closest to -DELTA20_TARGET_DELTA
      Snapshot each leg's premium at that moment as the reference.
    - ENTRY trigger (independent per side): when the monitored CE/PE LTP
      falls to <= ref * (1 - DELTA20_ENTRY_DROP_PCT) (default 5% drop):
        * SELL the monitored strike (main leg)
        * BUY the strike DELTA20_HEDGE_STRIKES_OTM further OTM (hedge leg)
      The CE and PE entries are NOT mutually exclusive - either side can
      enter while the other is still flat or already running.
    - EXIT conditions (per side):
        1. Per-side target: monitored strike's LTP >= ref *
           DELTA20_EXIT_MULTIPLIER (default 3x). Closes only that side.
        2. Strategy-wide max-loss: total realized + open PnL <=
           -(DELTA20_MAX_LOSS_PER_LOT * lots). Closes BOTH sides AND ends
           the worker for the day.
        3. Time cutoff at DELTA20_SQUARE_OFF_*:* (default 15:20). Closes
           anything still open and ends the worker for the day.
      Once a side has exited, it is NOT re-entered the same day. The
      monitor + hedge LTP subscriptions for that side are released.

    EXPIRY RULE
    -----------
    Current-week expiry (`OptionsContractResolver.get_current_week_expiry`),
    consistent with the other hedged-spread strategies in this runner.
    Short-dated weeklies decay fast, which is the seller's friend.

    WHY OVERRIDE `run()` INSTEAD OF USING THE BASE LOOP
    ---------------------------------------------------
    This strategy does not consume OHLC at all. The base loop's "candle
    signature" gate (which only dispatches when the latest 1-min candle
    changes) would gate our triggers as well, even though our triggers
    are driven purely by option-leg LTPs that the central fetcher
    refreshes every poll. Overriding `run` keeps the same risk / cutoff /
    pre-open scaffolding but skips the OHLC plumbing entirely.

    NON-OBVIOUS DESIGN POINTS
    -------------------------
    - `self.pos` (the base-class single-position handle) is intentionally
      left as a flat default. We carry two real positions in `self.ce_pos`
      and `self.pe_pos`. The base risk handlers are overridden to operate
      on both rather than on the unused `self.pos`.
    - Reference capture uses an absolute backoff timer instead of relying
      on the poll cadence, because DhanHQ's `/optionchain` endpoint has
      a tighter rate-limit than the LTP batch and we should not hammer
      it on every 2-second poll.
    - Each side's max_loss is shared, not per-side. The user said
      "5000 per lot for the strategy", so we treat both sides as a
      single risk pool: if the COMBINED PnL breaches the limit, we shut
      down everything.
    """

    strategy_name = "Delta20Hedged"
    timeframe = "1"
    poll_seconds = DELTA20_POLL_SECONDS
    lots = DELTA20_LOTS
    max_loss = DELTA20_MAX_LOSS
    trading_start_hour = DELTA20_TRADING_START_HOUR
    trading_start_minute = DELTA20_TRADING_START_MINUTE
    square_off_hour = DELTA20_SQUARE_OFF_HOUR
    square_off_minute = DELTA20_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Set up two independent hedged positions (the CE side and the PE side) and the 09:20
        reference-capture state. The base class's single ``self.pos`` stays flat and unused.
        """
        super().__init__(store, stop_event, broker)

        # ----- Position state (per side) --------------------------------
        # Two independent hedged positions. The base-class `self.pos`
        # (single-position) stays at a flat default and is unused; we
        # override the risk handlers below to consult ce_pos and pe_pos
        # directly so both sides flow through the shared risk plumbing.
        self.ce_pos = HedgedPaperPosition()
        self.pe_pos = HedgedPaperPosition()

        # ----- 09:20 reference-capture state ----------------------------
        # `reference_captured` is the master gate. Until it flips True,
        # no entries are evaluated and no LTP subscriptions exist for the
        # monitored legs. Once True, the rest of the day is pure
        # premium-based monitoring.
        self.reference_captured = False
        # Counter for how many times we tried (and failed) to capture the
        # reference. Used by `_log_capture_failure` to throttle log spam.
        self.reference_capture_failed_count = 0
        # Wall-clock time of the most recent capture attempt. We use this
        # to enforce a backoff between retries so we do not spam DhanHQ's
        # `/optionchain` endpoint when something is wrong.
        self.last_capture_attempt_at: datetime | None = None
        self.capture_backoff = timedelta(seconds=DELTA20_CAPTURE_RETRY_SECONDS)
        # The expiry we captured against. Stored only for log clarity.
        self.reference_expiry: date | None = None

        # ----- Per-side metadata snapshot at 09:20 ----------------------
        # Each *_meta is a dict with keys:
        #   security_id, exchange_segment, trading_symbol, custom_symbol,
        #   strike, option_type, expiry_date, lot_size
        # The "_monitor" leg is the strike we will SELL (chosen by delta).
        # The "_hedge"   leg is the strike we will BUY  (4 strikes
        # further OTM than the monitor leg).
        # All four are subscribed with the central fetcher at capture
        # time, so their LTPs stay fresh in the shared store throughout
        # the session without us needing to make extra broker calls.
        self.ce_monitor_meta: dict | None = None
        self.ce_hedge_meta: dict | None = None
        self.pe_monitor_meta: dict | None = None
        self.pe_hedge_meta: dict | None = None
        # The "reference" premium = the monitor leg's LTP at 09:20. This
        # is the yardstick: entries fire on a 5% drop below it; exits
        # fire on a 3x rise above it. The deltas are stored only for
        # logging clarity - they do not affect the trigger math.
        self.ce_ref_premium = 0.0
        self.pe_ref_premium = 0.0
        self.ce_ref_delta = 0.0
        self.pe_ref_delta = 0.0

        # ----- Per-side "already exited today" flags --------------------
        # Per the user's spec a side trades AT MOST ONCE per day. After
        # an exit (or if max-loss / time cutoff fires while the side was
        # open), we set the corresponding *_done flag so the entry
        # checker cannot re-fire that side later in the same session.
        self.ce_side_done = False
        self.pe_side_done = False

        # ----- Telemetry counters ---------------------------------------
        # `signal_count` increments every time an ENTRY trigger fires
        # (whether or not the entry actually went through; both fires
        # count as "the strategy saw a setup"). `entry_submit_count` and
        # `exit_count` track successful state transitions.
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    # ------------------------------------------------------------------
    # Lifecycle / risk overrides (we use ce_pos+pe_pos, not self.pos)
    # ------------------------------------------------------------------
    def _paper_positions_active(self) -> bool:
        """Return whether either independently managed spread is open."""

        return self.ce_pos.active or self.pe_pos.active

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Both independently managed spreads; `self.pos` is never used here."""

        return tuple(
            (slot, position) for slot, position in (("ce_pos", self.ce_pos), ("pe_pos", self.pe_pos)) if position.active
        )

    def _flatten_additional_positions(self, reason: str) -> None:
        """Drop reference-only subscriptions once shutdown has started."""

        self._unsubscribe_unentered_legs()

    def _get_open_position_pnl(self) -> float:
        """
        Live mark-to-market PnL summed across BOTH sides.

        Used by the base class's `is_max_loss_breached` to decide
        whether the strategy-wide stoploss has been hit. The base class
        only knows about a single `self.pos`, so we override this to
        reach into our two real positions.

        Per side (CE or PE):
            main was SOLD  -> profit when live < entry
                              -> (entry - live) * qty
            hedge was BOUGHT -> profit when live > entry
                              -> (live - entry) * qty
        Total PnL = sum across both sides for legs currently active.
        Inactive sides contribute zero.
        """
        total = 0.0
        for side_pos in (self.ce_pos, self.pe_pos):
            if not side_pos.active:
                continue
            main_live = self._get_option_ltp(
                side_pos.main_exchange_segment,
                side_pos.main_security_id,
                fallback=side_pos.main_entry_price,
            )
            hedge_live = self._get_option_ltp(
                side_pos.hedge_exchange_segment,
                side_pos.hedge_security_id,
                fallback=side_pos.hedge_entry_price,
            )
            main_pnl = (side_pos.main_entry_price - main_live) * side_pos.main_quantity
            hedge_pnl = (hedge_live - side_pos.hedge_entry_price) * side_pos.hedge_quantity
            total += main_pnl + hedge_pnl
        return float(total)

    def exit_position(self, reason: str) -> None:
        """
        Close every open side at once.

        This is the single entry point the base-class risk and
        time-cutoff handlers expect. By overriding it we ensure both
        sides flow through the same exit pathway when the day ends,
        with the same `reason` string surfaced in both EXIT log lines.

        Note: this method is also reachable from `_check_exit` -> ...
        actually NO. The per-side 3x target uses `_exit_side` directly
        (so only that one side closes). This override is only used for
        STRATEGY-wide events (max-loss breach, time cutoff).
        """
        if self.ce_pos.active:
            self._exit_side("CE", reason)
        if self.pe_pos.active:
            self._exit_side("PE", reason)

    def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
        """Use the shared retrying lifecycle for the combined loss limit."""

        super().handle_max_loss_and_stop(total_pnl, open_pnl)

    def handle_square_off_and_stop(self) -> None:
        """Use the shared retrying lifecycle at the daily cutoff."""

        super().handle_square_off_and_stop()

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Run loop (no OHLC dependency)
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Main worker loop. Runs every DELTA20_POLL_SECONDS (default 2s)
        until either a stop_event arrives or one of the strategy-ending
        events fires (max-loss breach or 15:20 time cutoff).

        Per iteration, in order:
            1. Risk check    -> max-loss breach -> close everything, exit.
            2. Time cutoff   -> 15:20 reached -> close everything, exit.
            3. Pre-open wait -> before 09:20 -> sleep and retry.
            4. Reference capture -> at/after 09:20, fetch the option chain
               ONCE and pick the monitored CE/PE strikes. With backoff on
               failure (rate-limit / pre-market). Once captured, this step
               is a no-op for the rest of the session.
            5. Per-side EXIT checks (independent: CE first, then PE).
               Done before entries so a side that just hit 3x closes
               cleanly without confusing the entry path.
            6. Per-side ENTRY checks (independent: CE first, then PE).
               Each side's entry only fires if it is currently flat AND
               has not already exited once today.

        The loop is wrapped in a try/except so a single bad iteration
        (e.g. a transient network error) cannot kill the worker for the
        whole day - we log the trace and continue on the next poll.
        """
        self.log.info("Starting %s strategy worker.", self.strategy_name)
        while self.lifecycle.snapshot().state is not LifecycleState.STOPPED:
            try:
                if self._run_shutdown_cycle_if_requested():
                    self._wait_for_shutdown_retry()
                    continue

                # 1. Risk check first. If the combined PnL across both
                #    sides has dipped below -(per_lot * lots), we shut
                #    every side down through the retrying lifecycle.
                breached, total_pnl, open_pnl = self.is_max_loss_breached()
                if breached:
                    self.handle_max_loss_and_stop(total_pnl, open_pnl)
                    continue

                # 2. Daily time cutoff (15:20 by default). Close anything
                #    still open and stop the worker for the day.
                if is_after_time(self.square_off_hour, self.square_off_minute):
                    self.handle_square_off_and_stop()
                    continue

                if self._handle_market_data_health():
                    self.wait_for_next_poll()
                    continue

                # 3. Pre-open wait. We do nothing before 09:20 - that's
                #    when the reference snapshot is taken. The
                #    `preopen_wait_logged` flag prevents the "waiting"
                #    log line from spamming every poll.
                if is_before_time(self.trading_start_hour, self.trading_start_minute):
                    if not self.preopen_wait_logged:
                        self.log.info(
                            "Before strategy start (%02d:%02d). Waiting to capture delta-%.2f reference strikes.",
                            self.trading_start_hour,
                            self.trading_start_minute,
                            DELTA20_TARGET_DELTA,
                        )
                        self.preopen_wait_logged = True
                    self.wait_for_next_poll()
                    continue
                self.preopen_wait_logged = False

                # 4. Reference capture. The first time we run this branch
                #    we may need a few attempts (backoff-throttled) before
                #    DhanHQ returns a usable option chain. On success the
                #    flag flips True and this branch is skipped forever.
                if not self.reference_captured:
                    self._maybe_capture_reference()
                    if not self.reference_captured:
                        # Capture didn't succeed this poll. Try again
                        # after the next backoff window. Without this
                        # `continue`, we'd evaluate entry/exit using
                        # uninitialized reference data.
                        self.wait_for_next_poll()
                        continue

                # 5. Exits checked first: if a per-side 3x target is
                #    already met, taking it before evaluating new entries
                #    avoids any ambiguity about which leg is being touched
                #    this poll. (Defensive ordering; the two branches
                #    operate on different legs anyway, so they cannot
                #    interfere - but explicit is better than implicit.)
                self._check_exit("CE")
                self._check_exit("PE")

                # 6. Entries are independent per side and may both fire
                #    in the same poll if both monitored premiums dropped
                #    enough.
                self._check_entry("CE")
                self._check_entry("PE")
            except Exception as exc:
                # Never let one bad iteration kill the worker. Log the
                # full traceback (so the issue is visible in the log
                # file) and continue on the next poll.
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)

    # ------------------------------------------------------------------
    # 09:20 reference capture (delta-0.2 monitored strikes + their hedges)
    # ------------------------------------------------------------------
    def _maybe_capture_reference(self) -> None:
        """
        Backoff-throttled wrapper around `_capture_reference`.

        Why throttle? DhanHQ's `/optionchain` endpoint has a tighter
        rate-limit than the LTP batch endpoint. The worker poll cadence
        (~2 seconds) would exceed that limit if we called option_chain
        on every poll. By keeping a `last_capture_attempt_at` timestamp
        and a `capture_backoff` (default 5s), we ensure at most one
        attempt per backoff window.

        On success this branch is never reached again because `run`
        gates it with `self.reference_captured`.
        """
        now = _ist_now()
        if self.last_capture_attempt_at is not None and (now - self.last_capture_attempt_at) < self.capture_backoff:
            # Still inside the backoff window after a recent attempt.
            # Skip silently - we'll retry on the next eligible poll.
            return
        self.last_capture_attempt_at = now
        self._capture_reference()

    def _capture_reference(self) -> None:
        """
        Build the day's CE/PE monitor + hedge metadata and store the
        reference premiums. Idempotent on success: once captured, this
        method is no-op'd by the `reference_captured` flag in `run`.

        Step-by-step (each step gates the next):
            1. Resolve the current-week expiry (Friday-of-this-week
               typically; the helper picks the FIRST listed expiry on
               or after today).
            2. Call DhanHQ `/optionchain` for that expiry.
            3. Flatten the response into {strike: {ce/pe: {delta, ltp}}}.
            4. Pick the CE strike with delta closest to +0.20 and the
               PE strike with delta closest to -0.20.
            5. Map both strikes (and their hedges 4 strikes further OTM)
               back to instrument-master rows so we have security_ids
               and lot sizes for trade execution / LTP subscription.
            6. Validate that both reference premiums look real (>0).
            7. Persist all of the above as instance state, subscribe the
               4 legs with the central fetcher, and flip the
               `reference_captured` flag.

        Any failure short-circuits the function (the flag stays False)
        so the run loop will retry after the backoff window.
        """
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
        except Exception as exc:
            self._log_capture_failure(f"current-week expiry resolution failed: {exc}")
            return

        try:
            resp = self.broker.fetch_option_chain(
                NIFTY_INDEX_SECURITY_ID,
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                expiry,
            )
        except Exception as exc:
            self._log_capture_failure(f"option_chain fetch raised: {exc}")
            return

        parsed = self._parse_option_chain_for_deltas(resp)
        if not parsed:
            self._log_capture_failure("option_chain returned no usable strikes (rate-limited or pre-market?)")
            return

        ce_pick = self._pick_strike_by_delta(parsed, +float(DELTA20_TARGET_DELTA), "ce")
        pe_pick = self._pick_strike_by_delta(parsed, -float(DELTA20_TARGET_DELTA), "pe")
        if ce_pick is None or pe_pick is None:
            self._log_capture_failure(
                f"could not find CE near +{DELTA20_TARGET_DELTA:.2f} and PE near -{DELTA20_TARGET_DELTA:.2f}"
            )
            return

        ce_strike, ce_leg = ce_pick
        pe_strike, pe_leg = pe_pick

        try:
            ce_monitor = self.contract_resolver.get_option_for_strike(expiry, ce_strike, "CE")
            pe_monitor = self.contract_resolver.get_option_for_strike(expiry, pe_strike, "PE")
            ce_hedge_strike = float(ce_strike) + DELTA20_HEDGE_STRIKES_OTM * ATM_STRIKE_STEP
            pe_hedge_strike = float(pe_strike) - DELTA20_HEDGE_STRIKES_OTM * ATM_STRIKE_STEP
            ce_hedge = self.contract_resolver.get_option_for_strike(expiry, ce_hedge_strike, "CE")
            pe_hedge = self.contract_resolver.get_option_for_strike(expiry, pe_hedge_strike, "PE")
        except Exception as exc:
            self._log_capture_failure(f"contract resolution raised: {exc}")
            return

        # The `missing` list below reports WHICH legs failed, but a type checker
        # cannot learn "all four are non-None" from a comprehension, so the
        # guard itself tests them directly. `missing` is non-empty on exactly
        # the same inputs, so the message and the early return are unchanged --
        # this only moves the list inside the branch that uses it.
        if ce_monitor is None or ce_hedge is None or pe_monitor is None or pe_hedge is None:
            missing = [
                label
                for label, meta in (
                    ("ce_monitor", ce_monitor),
                    ("ce_hedge", ce_hedge),
                    ("pe_monitor", pe_monitor),
                    ("pe_hedge", pe_hedge),
                )
                if meta is None
            ]
            self._log_capture_failure(
                f"could not resolve contract metadata for {missing} "
                f"(monitor CE={ce_strike} hedge={ce_hedge_strike}; "
                f"monitor PE={pe_strike} hedge={pe_hedge_strike})"
            )
            return

        ce_ref = float(ce_leg.get("ltp", 0.0))
        pe_ref = float(pe_leg.get("ltp", 0.0))
        if ce_ref <= 0 or pe_ref <= 0:
            self._log_capture_failure(f"reference premium invalid (CE={ce_ref:.2f}, PE={pe_ref:.2f})")
            return

        self.reference_expiry = expiry
        self.ce_monitor_meta = ce_monitor
        self.ce_hedge_meta = ce_hedge
        self.pe_monitor_meta = pe_monitor
        self.pe_hedge_meta = pe_hedge
        self.ce_ref_premium = ce_ref
        self.pe_ref_premium = pe_ref
        self.ce_ref_delta = float(ce_leg.get("delta", 0.0))
        self.pe_ref_delta = float(pe_leg.get("delta", 0.0))

        # Subscribe all four legs so the central fetcher keeps refreshing
        # their LTPs from now on. Without this, monitoring (and entry
        # detection) would have to do its own per-poll LTP fetches.
        for meta in (ce_monitor, ce_hedge, pe_monitor, pe_hedge):
            self.store.register_option_subscription(
                OptionSubscription(
                    security_id=int(meta["security_id"]),
                    exchange_segment=str(meta["exchange_segment"]),
                    trading_symbol=str(meta["trading_symbol"]),
                    right=str(meta["option_type"]),
                    strike=float(meta["strike"]),
                    expiry=meta["expiry_date"],
                ),
                owner_id=self._execution_owner_id,
            )

        self.reference_captured = True
        self.log.info(
            "Reference captured | Time=%s | Expiry=%s | "
            "CE Monitor=%s Strike=%.2f Delta=%.4f Premium=%.2f / Hedge=%s Strike=%.2f | "
            "PE Monitor=%s Strike=%.2f Delta=%.4f Premium=%.2f / Hedge=%s Strike=%.2f | "
            "EntryTriggerDrop=%.2f%% ExitMultiplier=%.2fx",
            datetime.now().strftime("%H:%M:%S"),
            expiry.isoformat(),
            ce_monitor["trading_symbol"],
            ce_monitor["strike"],
            self.ce_ref_delta,
            self.ce_ref_premium,
            ce_hedge["trading_symbol"],
            ce_hedge["strike"],
            pe_monitor["trading_symbol"],
            pe_monitor["strike"],
            self.pe_ref_delta,
            self.pe_ref_premium,
            pe_hedge["trading_symbol"],
            pe_hedge["strike"],
            DELTA20_ENTRY_DROP_PCT * 100.0,
            DELTA20_EXIT_MULTIPLIER,
        )

    def _log_capture_failure(self, reason: str) -> None:
        """
        Log capture failures with rate-limited verbosity.

        The first 3 attempts are noisy (so an early misconfiguration is
        immediately visible in the log), then it backs off to once every
        30 attempts (~ every 2.5 minutes at the default 5-second backoff).
        """
        self.reference_capture_failed_count += 1
        n = self.reference_capture_failed_count
        if n <= 3 or (n % 30) == 0:
            self.log.warning(
                "Reference capture failed (attempt %d): %s. Will retry after backoff.",
                n,
                reason,
            )

    @staticmethod
    def _parse_option_chain_for_deltas(resp) -> dict:
        """
        Flatten DhanHQ's `/optionchain` payload to a simple dict shape.

        Output shape:
            {
              22000.0: {"ce": {"delta": 0.74, "ltp": 481.7},
                        "pe": {"delta": -0.10, "ltp": 22.1}},
              22050.0: {...},
              ...
            }

        Wire shape (abridged) we are simplifying:
            {
              "status": "success",
              "data": {
                "last_price": <spot>,
                "oc": {
                  "22000.000000": {
                    "ce": {"last_price": 481.7, "greeks": {"delta": 0.74, ...}, ...},
                    "pe": {"last_price": 22.1,  "greeks": {"delta": -0.21, ...}, ...}
                  },
                  ...
                }
              }
            }

        Defensive parsing because the DhanHQ wire format is occasionally
        loose (mixed case keys, nested data wrappers, missing greeks
        sub-dict, illiquid strikes with zero LTP, etc.). Strikes whose
        CE or PE is missing entirely (or has zero LTP) are dropped on
        the corresponding side, so the caller only sees liquid
        candidates and never picks a "20-delta" strike that has no
        actual market depth.
        """
        # Top-level guards: anything that is not a dict-shaped payload
        # gets normalized to an empty result so callers can simply check
        # `if not parsed:` rather than wrapping every read in try/except.
        if not isinstance(resp, dict):
            return {}
        status = str(resp.get("status", "")).strip().lower()
        if status and status != "success":
            return {}
        payload = resp.get("data")
        if not isinstance(payload, dict):
            return {}
        # The strike map is keyed under "oc" (DhanHQ shorthand for
        # "option chain"). We accept the all-caps form too just in case.
        oc = payload.get("oc") or payload.get("OC") or {}
        if not isinstance(oc, dict):
            return {}

        out: dict[float, dict] = {}
        for strike_str, leg_map in oc.items():
            if not isinstance(leg_map, dict):
                continue
            # DhanHQ keys strikes as strings like "22000.000000". Convert
            # to float so the picker can do numeric comparisons.
            try:
                strike = float(strike_str)
            except (TypeError, ValueError):
                continue

            # Process CE and PE legs separately. We accept the most
            # likely casing variants for robustness against minor wire
            # changes between DhanHQ versions.
            record: dict = {}
            for right_label, leg_keys in (
                ("ce", ("ce", "CE", "Ce")),
                ("pe", ("pe", "PE", "Pe")),
            ):
                leg = None
                for key in leg_keys:
                    candidate = leg_map.get(key)
                    if isinstance(candidate, dict):
                        leg = candidate
                        break
                if leg is None:
                    continue
                greeks = leg.get("greeks")
                if not isinstance(greeks, dict):
                    greeks = {}
                # DhanHQ sometimes uses "last_price" and sometimes "ltp".
                # We prefer the former and fall back to the latter.
                ltp = _safe_float(
                    leg.get("last_price") if leg.get("last_price") is not None else leg.get("ltp"),
                    0.0,
                )
                if ltp <= 0:
                    # Skip illiquid / non-quoted strikes entirely. We
                    # never want to pick a "20-delta" strike whose
                    # premium is zero - the entry math relies on a
                    # positive reference.
                    continue
                record[right_label] = {
                    "delta": _safe_float(greeks.get("delta"), 0.0),
                    "ltp": ltp,
                }
            if record:
                out[strike] = record
        return out

    @staticmethod
    def _pick_strike_by_delta(
        parsed_chain: dict,
        target_delta: float,
        right: str,
    ) -> tuple[float, dict] | None:
        """
        Return (strike, leg_dict) whose delta is closest to `target_delta`.

        For the CE side we pass `target_delta=+DELTA20_TARGET_DELTA`
        (e.g. +0.20). For the PE side we pass the SIGNED target,
        i.e. `-DELTA20_TARGET_DELTA` (e.g. -0.20), because put deltas
        are negative. The picker compares signed deltas with `abs(diff)`,
        so the closest absolute distance wins.

        Strikes that lack a record on the given side or have an invalid
        (zero) LTP are skipped automatically by
        `_parse_option_chain_for_deltas`. Returns `None` if no candidate
        survives - callers treat this as "could not capture reference,
        try again on the next eligible poll".

        Args:
            parsed_chain: Output of `_parse_option_chain_for_deltas`.
            target_delta: Signed target (e.g. +0.20 for CE, -0.20 for PE).
            right: "ce" or "pe" (case-insensitive).

        Returns:
            (best_strike, leg_dict_with_delta_and_ltp) or None.
        """
        right_key = str(right).strip().lower()
        if right_key not in ("ce", "pe"):
            return None
        best_strike = None
        best_record = None
        # Track the smallest absolute distance seen so far. We start
        # with infinity so the first candidate always wins.
        best_diff = float("inf")
        for strike, leg_map in parsed_chain.items():
            leg = leg_map.get(right_key)
            if not leg:
                continue
            diff = abs(float(leg.get("delta", 0.0)) - float(target_delta))
            if diff < best_diff:
                best_diff = diff
                best_strike = float(strike)
                best_record = leg
        if best_strike is None or best_record is None:
            return None
        return (best_strike, best_record)

    # ------------------------------------------------------------------
    # Entry / exit (per-side, using captured monitor + hedge metadata)
    # ------------------------------------------------------------------
    def _check_entry(self, side: str) -> None:
        """
        Evaluate the entry trigger for one side ("CE" or "PE").

        Trigger: monitored leg's live LTP <= ref * (1 - DELTA20_ENTRY_DROP_PCT).
        In words: "the option that we plan to SELL has dropped at least
        5% in price since 09:20". A premium drop without spot moving
        through the strike usually means time-decay or a small move
        AWAY from the strike - both favorable for a credit seller.

        Sides that already have an open position, that already exited
        once today, or that lack reference metadata are skipped silently
        (these are normal mid-session states, not error conditions).
        """
        # Unpack just the fields we need for this side. The trailing
        # underscores are unused fields we deliberately ignore to keep
        # the call site short.
        side_pos, _, monitor_meta, hedge_meta, ref_premium, side_done = self._side_state(side)
        # Already trading or already done for the day - nothing to do.
        if side_pos.active or side_done:
            return
        # Reference data missing means capture failed and we shouldn't
        # be evaluating entries yet. Defensive guard - run() should
        # already gate on this.
        if monitor_meta is None or hedge_meta is None or ref_premium <= 0:
            return

        # Read the monitored leg's latest LTP from the central cache
        # (the fetcher subscribes it for us at capture time, so this is
        # essentially free). `fallback=0.0` lets us detect "LTP not
        # available yet" cleanly.
        monitor_live = self._get_option_ltp(
            str(monitor_meta["exchange_segment"]),
            int(monitor_meta["security_id"]),
            fallback=0.0,
        )
        if monitor_live <= 0:
            # No fresh LTP this poll. Try again on the next iteration.
            return

        # Compute the price at which we would enter. e.g. if ref=100
        # and drop=0.05, we enter when the live LTP touches 95.
        trigger_price = ref_premium * (1.0 - DELTA20_ENTRY_DROP_PCT)
        if monitor_live > trigger_price:
            # Premium hasn't dropped enough yet. Keep monitoring.
            return

        # Trigger fired - go open the spread.
        self._enter_side(side, ref_premium, monitor_live)

    def _check_exit(self, side: str) -> None:
        """
        Evaluate the per-side 3x target.

        Trigger: monitored leg's live LTP >= ref * DELTA20_EXIT_MULTIPLIER.
        In words: "the option we are short has tripled in price". That
        usually means the underlying is rushing toward our short strike
        (or implied volatility just spiked) - either way it's a clear
        signal to close before assignment risk grows further.

        Note: the OTHER two exit conditions in the user's spec
        (strategy-wide max-loss and 15:20 time-cutoff) are NOT handled
        here. Those flow through the base risk handlers and our
        `exit_position` override, which closes BOTH sides at once and
        also halts the worker for the day. This method only handles
        the per-side soft target.
        """
        side_pos, _, _, _, ref_premium, _ = self._side_state(side)
        if not side_pos.active or ref_premium <= 0:
            return

        # `fallback=side_pos.main_entry_price` keeps the math sane even
        # if the cache is briefly empty (e.g. first poll after entry):
        # we'd compare entry to entry, which fails the >= 3x test
        # cleanly without crashing.
        monitor_live = self._get_option_ltp(
            side_pos.main_exchange_segment,
            side_pos.main_security_id,
            fallback=side_pos.main_entry_price,
        )
        if monitor_live <= 0:
            return

        target_price = ref_premium * DELTA20_EXIT_MULTIPLIER
        if monitor_live >= target_price:
            self.log.info(
                "%s side 3x target hit | RefPremium=%.2f | LiveMonitorPx=%.2f | TargetPx=%.2f",
                side,
                ref_premium,
                monitor_live,
                target_price,
            )
            self._exit_side(side, "TARGET_3X")

    def _enter_side(self, side: str, ref_premium: float, monitor_live: float) -> bool:
        """
        Open a new hedged position on the given side at the current LTP.

        Spread shape (the same for both CE and PE sides):
            Main leg  : SELL the monitored strike at `monitor_live`.
            Hedge leg : BUY  the strike 4 steps further OTM at `hedge_live`.

        Net effect: we collect `monitor_live - hedge_live` per share as
        a credit upfront. Maximum loss is capped at the strike width
        (200 points by default = 4 strikes * 50 pts per strike) minus
        the credit collected. If both legs expire OTM (the typical
        outcome for sellers when the market doesn't move much), we keep
        the full credit.

        Args:
            side: "CE" or "PE".
            ref_premium: The 09:20 reference premium for this side.
                Used here only for log clarity / drop-pct calculation.
            monitor_live: The current LTP that triggered the entry. We
                use this as the paper-fill price for the main (sold) leg.

        Returns:
            True on a successful entry, False on any guard failure
            (missing hedge LTP, invalid lot size, etc.).
        """
        if not self._market_data_entries_allowed():
            return False
        # Pull this side's metadata. We deliberately ignore the position
        # / done flags here - they were already checked by `_check_entry`.
        _, _, monitor_meta, hedge_meta, _, _ = self._side_state(side)
        if monitor_meta is None or hedge_meta is None:
            return False

        monitor_live, monitor_mark_is_fresh = self._get_dealable_option_ltp(
            str(monitor_meta["exchange_segment"]),
            int(monitor_meta["security_id"]),
        )
        hedge_live, hedge_mark_is_fresh = self._get_dealable_option_ltp(
            str(hedge_meta["exchange_segment"]),
            int(hedge_meta["security_id"]),
        )
        if monitor_live <= 0 or hedge_live <= 0:
            self.log.warning(
                "Skipping %s entry: a dealable leg LTP is unavailable (hedge=%s sec=%s).",
                side,
                hedge_meta.get("trading_symbol"),
                hedge_meta.get("security_id"),
            )
            return False
        if self.live_trading and not (monitor_mark_is_fresh and hedge_mark_is_fresh):
            self.log.error(
                "REFUSING LIVE %s spread entry because a leg price is stale.",
                side,
            )
            return False

        # Lot sizes come from the instrument-master CSV. NIFTY weekly
        # options usually report 75 here (one contract = 75 quantity).
        # Real-world trade quantity = lot_size * lots-multiplier.
        monitor_lot_size = _to_int_safe(monitor_meta.get("lot_size"), 0)
        hedge_lot_size = _to_int_safe(hedge_meta.get("lot_size"), 0)
        if monitor_lot_size <= 0 or hedge_lot_size <= 0:
            self.log.warning(
                "Skipping %s entry: invalid lot size (monitor=%s hedge=%s).",
                side,
                monitor_lot_size,
                hedge_lot_size,
            )
            return False

        monitor_qty = monitor_lot_size * self.lots
        hedge_qty = hedge_lot_size * self.lots

        main_live_order = {
            "option_type": str(monitor_meta["option_type"]),
            "strike": float(monitor_meta["strike"]),
            "expiry": monitor_meta["expiry_date"],
            "quantity": monitor_qty,
            "dhan_symbol": str(monitor_meta["trading_symbol"]),
        }
        hedge_live_order = {
            "option_type": str(hedge_meta["option_type"]),
            "strike": float(hedge_meta["strike"]),
            "expiry": hedge_meta["expiry_date"],
            "quantity": hedge_qty,
            "dhan_symbol": str(hedge_meta["trading_symbol"]),
        }
        order_result = self._place_real_hedged_entry(
            main_live_order,
            hedge_live_order,
        )
        if not self._entry_outcome_allows_position(order_result):
            return False
        monitor_qty = int(main_live_order["quantity"])
        hedge_qty = int(hedge_live_order["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        main_live_leg = (
            main_live_order.get("live_leg")
            if isinstance(main_live_order.get("live_leg"), LiveLegState) and main_live_order["live_leg"].entry_complete
            else None
        )
        hedge_live_leg = (
            hedge_live_order.get("live_leg")
            if isinstance(hedge_live_order.get("live_leg"), LiveLegState)
            and hedge_live_order["live_leg"].entry_complete
            else None
        )
        monitor_live, main_entry_price_quality = self._accounting_price(
            main_live_leg,
            monitor_live,
            mark_is_fresh=monitor_mark_is_fresh,
            phase="ENTRY",
        )
        hedge_live, hedge_entry_price_quality = self._accounting_price(
            hedge_live_leg,
            hedge_live,
            mark_is_fresh=hedge_mark_is_fresh,
            phase="ENTRY",
        )
        # Synthetic order ids for paper-trade audit trail. These are
        # unique within the worker and timestamp-encoded so a human
        # scanning the log can correlate ENTRY and EXIT lines easily.
        main_order_id = self._next_paper_order_id("SELL")
        hedge_order_id = self._next_paper_order_id("BUY")
        # Snapshot the underlying spot at entry. Used purely for log
        # clarity (it lets us verify post-mortem that the spread was
        # opened sensibly relative to where NIFTY actually was).
        spot = self._get_underlying_spot(fallback=0.0)

        new_pos = HedgedPaperPosition(
            active=True,
            direction=side,  # "CE" or "PE" (used purely for log labelling)
            main_live_leg=main_live_leg,
            hedge_live_leg=hedge_live_leg,
            entry_underlying=float(spot),
            entry_timestamp=datetime.now(),
            main_symbol=str(monitor_meta["trading_symbol"]),
            main_side="SELL",
            main_security_id=int(monitor_meta["security_id"]),
            main_exchange_segment=str(monitor_meta["exchange_segment"]),
            main_right=str(monitor_meta["option_type"]),
            main_strike=float(monitor_meta["strike"]),
            main_expiry=monitor_meta["expiry_date"],
            main_lot_size=monitor_lot_size,
            main_quantity=monitor_qty,
            main_entry_price=float(monitor_live),
            main_entry_price_quality=main_entry_price_quality,
            main_entry_order_id=main_order_id,
            hedge_symbol=str(hedge_meta["trading_symbol"]),
            hedge_side="BUY",
            hedge_security_id=int(hedge_meta["security_id"]),
            hedge_exchange_segment=str(hedge_meta["exchange_segment"]),
            hedge_right=str(hedge_meta["option_type"]),
            hedge_strike=float(hedge_meta["strike"]),
            hedge_expiry=hedge_meta["expiry_date"],
            hedge_lot_size=hedge_lot_size,
            hedge_quantity=hedge_qty,
            hedge_entry_price=float(hedge_live),
            hedge_entry_price_quality=hedge_entry_price_quality,
            hedge_entry_order_id=hedge_order_id,
        )
        if side == "CE":
            self.ce_pos = new_pos
        else:
            self.pe_pos = new_pos

        self.signal_count += 1
        self.entry_submit_count += 1
        net_credit = (monitor_live * monitor_qty) - (hedge_live * hedge_qty)
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": side,
                "lots": self.lots,
                "lot_size": new_pos.main_lot_size,
                "quantity": new_pos.main_quantity,
                "expiry": (new_pos.main_expiry.isoformat() if new_pos.main_expiry is not None else "NA"),
                "legs": [
                    {
                        "symbol": new_pos.main_symbol,
                        "side": new_pos.main_side,
                        "right": new_pos.main_right,
                        "strike": new_pos.main_strike,
                        "entry_price": new_pos.main_entry_price,
                        "entry_price_quality": new_pos.main_entry_price_quality,
                    },
                    {
                        "symbol": new_pos.hedge_symbol,
                        "side": new_pos.hedge_side,
                        "right": new_pos.hedge_right,
                        "strike": new_pos.hedge_strike,
                        "entry_price": new_pos.hedge_entry_price,
                        "entry_price_quality": new_pos.hedge_entry_price_quality,
                    },
                ],
            }
        )
        expiry_txt = new_pos.main_expiry.isoformat() if new_pos.main_expiry is not None else "NA"
        self.log.info(
            "ENTRY %s | RefPremium=%.2f | TriggerLTP=%.2f (drop=%.2f%% from ref) | "
            "Expiry=%s | MainSELL %s Strike=%.2f Qty=%s @ %.2f | "
            "HedgeBUY %s Strike=%.2f Qty=%s @ %.2f | Spot=%.2f | "
            "NetCredit=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            side,
            ref_premium,
            monitor_live,
            (1.0 - monitor_live / ref_premium) * 100.0 if ref_premium > 0 else 0.0,
            expiry_txt,
            new_pos.main_symbol,
            new_pos.main_strike,
            monitor_qty,
            monitor_live,
            new_pos.hedge_symbol,
            new_pos.hedge_strike,
            hedge_qty,
            hedge_live,
            spot,
            net_credit,
            main_order_id,
            hedge_order_id,
        )
        return True

    def _exit_side(self, side: str, reason: str) -> None:
        """
        Close the hedged position on the given side and book PnL.

        PnL math (paper):
            Main leg was SOLD at entry, so we BUY-TO-CLOSE on exit.
                main_pnl  = (entry - exit) * qty
                Positive when the option got cheaper (good for sellers).
            Hedge leg was BOUGHT at entry, so we SELL-TO-CLOSE on exit.
                hedge_pnl = (exit - entry) * qty
                Positive when the option got more expensive.
            Total side PnL = main_pnl + hedge_pnl.

        After the exit:
        - Both legs are unsubscribed from the central LTP fetcher (we
          stop wasting API budget watching legs we no longer hold).
        - The side's `*_done` flag flips True so the entry trigger
          cannot re-fire today.

        `reason` is a free-form short string ("TARGET_3X", "MAX_LOSS_BREACH",
        "TIME_CUTOFF") used in the EXIT log line for post-mortem analysis.
        """
        side_pos = self.ce_pos if side == "CE" else self.pe_pos
        if not side_pos.active:
            return

        # Snapshot the position so we can reset `self.ce_pos` /
        # `self.pe_pos` to a flat default at the end without losing the
        # data we need for logging and PnL math.
        closed = side_pos
        # Read the latest LTPs for both legs. The fallback to entry
        # price keeps the math defined even on the rare poll where the
        # LTP cache is briefly empty - a no-op PnL for that leg, which
        # an operator can easily spot in the log.
        main_exit_price, main_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.main_exchange_segment,
            closed.main_security_id,
        )
        hedge_exit_price, hedge_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
        )
        if main_exit_price <= 0:
            main_exit_price = closed.main_entry_price
            main_exit_mark_is_fresh = False
        if hedge_exit_price <= 0:
            hedge_exit_price = closed.hedge_entry_price
            hedge_exit_mark_is_fresh = False

        had_live_exposure = closed.live_legs_open
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        main_live_order: dict[str, Any] = {
            "option_type": closed.main_right,
            "strike": closed.main_strike,
            "expiry": closed.main_expiry,
            "quantity": closed.main_quantity,
            "dhan_symbol": closed.main_symbol,
            "live_leg": closed.main_live_leg,
        }
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        hedge_live_order: dict[str, Any] = {
            "option_type": closed.hedge_right,
            "strike": closed.hedge_strike,
            "expiry": closed.hedge_expiry,
            "quantity": closed.hedge_quantity,
            "dhan_symbol": closed.hedge_symbol,
            "live_leg": closed.hedge_live_leg,
        }
        order_result = self._place_real_hedged_exit(
            main_live_order,
            hedge_live_order,
        )
        closed.main_live_leg = main_live_order.get("live_leg")
        closed.hedge_live_leg = hedge_live_order.get("live_leg")
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_exposure,
            is_exit=True,
        )

        # If a LIVE hedged exit did not confirm fills on BOTH legs, real exposure
        # is still open. Do NOT flatten the books; keep the position for broker
        # reconciliation or manual square-off.
        if had_live_exposure and closed.live_legs_open:
            self.log.error(
                "LIVE HEDGED EXIT NOT CONFIRMED | %s %s | Reason=%s | position kept OPEN "
                "for reconciliation/manual square-off (main=%s, hedge=%s).",
                self.strategy_name,
                closed.direction,
                reason,
                closed.main_symbol,
                closed.hedge_symbol,
            )
            self.publish_trade_event(
                {
                    "action": "EXIT_FAILED",
                    "mode": exec_mode,
                    "direction": closed.direction,
                    "reason": reason,
                    "legs": [
                        {
                            "symbol": closed.main_symbol,
                            "side": "BUY",
                            "right": closed.main_right,
                            "strike": closed.main_strike,
                        },
                        {
                            "symbol": closed.hedge_symbol,
                            "side": "SELL",
                            "right": closed.hedge_right,
                            "strike": closed.hedge_strike,
                        },
                    ],
                }
            )
            return
        main_exit_price, main_exit_price_quality = self._accounting_price(
            closed.main_live_leg if had_live_exposure else None,
            main_exit_price,
            mark_is_fresh=main_exit_mark_is_fresh,
            phase="EXIT",
        )
        hedge_exit_price, hedge_exit_price_quality = self._accounting_price(
            closed.hedge_live_leg if had_live_exposure else None,
            hedge_exit_price,
            mark_is_fresh=hedge_exit_mark_is_fresh,
            phase="EXIT",
        )
        # Main was SOLD -> profit if exit < entry  ->  (entry - exit) * qty
        # Hedge was BOUGHT -> profit if exit > entry -> (exit - entry) * qty
        main_pnl = (closed.main_entry_price - main_exit_price) * closed.main_quantity
        hedge_pnl = (hedge_exit_price - closed.hedge_entry_price) * closed.hedge_quantity
        total_pnl = main_pnl + hedge_pnl

        self.completed_trades += 1
        self.exit_count += 1
        self.realized_pnl += total_pnl

        total_pnl_colored = self._color_pnl_text(total_pnl)
        main_order_id = self._next_paper_order_id("BUY")  # Buy-to-close main.
        hedge_order_id = self._next_paper_order_id("SELL")  # Sell-to-close hedge.
        expiry_txt = closed.main_expiry.isoformat() if closed.main_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | Reason=%s | Expiry=%s | "
            "MainBUY-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "HedgeSELL-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "TotalPnL=%.2f | CumPnL=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            side,
            reason,
            expiry_txt,
            closed.main_symbol,
            closed.main_strike,
            closed.main_quantity,
            closed.main_entry_price,
            main_exit_price,
            main_pnl,
            closed.hedge_symbol,
            closed.hedge_strike,
            closed.hedge_quantity,
            closed.hedge_entry_price,
            hedge_exit_price,
            hedge_pnl,
            total_pnl,
            self.realized_pnl,
            main_order_id,
            hedge_order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {side} | "
            f"Reason={reason} | TotalP&L={total_pnl_colored} | "
            f"Main={closed.main_symbol}@{closed.main_entry_price:.2f}->{main_exit_price:.2f} | "
            f"Hedge={closed.hedge_symbol}@{closed.hedge_entry_price:.2f}->{hedge_exit_price:.2f}"
        )

        # Once a side closes, drop its leg subscriptions and lock the side
        # so the entry trigger does not re-fire later in the day.
        self.store.unregister_option_subscription(
            closed.main_exchange_segment,
            closed.main_security_id,
            owner_id=self._execution_owner_id,
        )
        self.store.unregister_option_subscription(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
            owner_id=self._execution_owner_id,
        )
        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": bool(had_live_exposure and closed.live_legs_open),
                "direction": side,
                "reason": reason,
                "lots": self.lots,
                "lot_size": closed.main_lot_size,
                "quantity": closed.main_quantity,
                "pnl": total_pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed.main_symbol,
                        "side": closed.main_side,
                        "right": closed.main_right,
                        "strike": closed.main_strike,
                        "entry_price": closed.main_entry_price,
                        "entry_price_quality": closed.main_entry_price_quality,
                        "exit_price": main_exit_price,
                        "exit_price_quality": main_exit_price_quality,
                    },
                    {
                        "symbol": closed.hedge_symbol,
                        "side": closed.hedge_side,
                        "right": closed.hedge_right,
                        "strike": closed.hedge_strike,
                        "entry_price": closed.hedge_entry_price,
                        "entry_price_quality": closed.hedge_entry_price_quality,
                        "exit_price": hedge_exit_price,
                        "exit_price_quality": hedge_exit_price_quality,
                    },
                ],
            }
        )
        if side == "CE":
            self.ce_pos = HedgedPaperPosition()
            self.ce_side_done = True
        else:
            self.pe_pos = HedgedPaperPosition()
            self.pe_side_done = True

    def _side_state(self, side: str):
        """
        Bundled accessor for one side's runtime state.

        Why bundle: every per-side helper (`_check_entry`, `_check_exit`,
        `_enter_side`) needs the SAME six fields, and writing the
        `if side == "CE": ... else: ...` ladder six times would hide
        the actual logic behind boilerplate. This helper centralizes
        the dispatch so the call sites read like normal local variables.

        Returns a 6-tuple in a fixed order:
            (position, ref_delta, monitor_meta, hedge_meta,
             ref_premium, side_done)

        Callers typically destructure with `_` placeholders for the
        fields they don't need (e.g. ref_delta is only useful for
        log lines, not trigger math).
        """
        if side == "CE":
            return (
                self.ce_pos,
                self.ce_ref_delta,
                self.ce_monitor_meta,
                self.ce_hedge_meta,
                self.ce_ref_premium,
                self.ce_side_done,
            )
        if side == "PE":
            return (
                self.pe_pos,
                self.pe_ref_delta,
                self.pe_monitor_meta,
                self.pe_hedge_meta,
                self.pe_ref_premium,
                self.pe_side_done,
            )
        raise ValueError(f"Unsupported side: {side!r}")

    def _unsubscribe_unentered_legs(self) -> None:
        """
        Drop any monitor/hedge LTP subscriptions for sides that never
        opened a position today.

        Why this matters: on a normal day the captured legs stay
        subscribed all session so the entry trigger can read fresh LTPs.
        When the day ends (max-loss or 15:20 cutoff) and a side never
        traded, the four legs would otherwise leak as orphan
        subscriptions, making the central fetcher poll LTPs we no
        longer care about. This cleanup runs once during the
        end-of-day shutdown handlers and removes those orphan
        subscriptions.

        Note: legs that DID open a position are unsubscribed inside
        `_exit_side` at the moment of exit, not here.
        """
        if not self.reference_captured:
            # Reference capture never succeeded - there is nothing to
            # clean up.
            return
        # Only unsubscribe a side's legs if that side never traded
        # today (active==False AND done==False). If the side did trade
        # and is now flat (active==False AND done==True), `_exit_side`
        # already unsubscribed them.
        if not self.ce_pos.active and not self.ce_side_done:
            for meta in (self.ce_monitor_meta, self.ce_hedge_meta):
                if meta is not None:
                    self.store.unregister_option_subscription(
                        str(meta["exchange_segment"]),
                        int(meta["security_id"]),
                        owner_id=self._execution_owner_id,
                    )
        if not self.pe_pos.active and not self.pe_side_done:
            for meta in (self.pe_monitor_meta, self.pe_hedge_meta):
                if meta is not None:
                    self.store.unregister_option_subscription(
                        str(meta["exchange_segment"]),
                        int(meta["security_id"]),
                        owner_id=self._execution_owner_id,
                    )


# =============================================================================
# LONG STRANGLE WORKER (AlgoTest port; time-based, dual-leg, BUY-only)
# =============================================================================

# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
