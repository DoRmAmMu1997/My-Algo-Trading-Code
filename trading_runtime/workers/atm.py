"""The ATM single-leg strategy family.

`AtmSingleLegStrategyWorker` owns the shared `enter_position` /
`exit_position` flow: a LONG signal BUYS the ATM CE, a SHORT signal BUYS the
ATM PE, and P&L is always `(exit - entry) * qty`. Most subclasses here only
turn their signal module's output into those two calls: Renko, EMA Trend,
Heikin-Ashi, Profit Shooter, Goldmine, Money Machine, Opening Strike, CPR,
CPR Algo 3 (spot + ITM CE + ITM PE) and CPR Algo 4 (Intraday SRSI VWAP).

It also holds the optional, opt-in `CPRAIWorker` (the CPR Codex AI Trend-Day
Rider, ADR-0019). Unlike its siblings it SELLS the opposite current-week ATM
option. The TradingBot ports and SL Hunting reuse this family from
`workers/signal_gen.py`.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from datetime import time as dt_time  # a time of day such as 09:15, not the `time` module
from typing import Any

from ..config import (
    ATM_STRIKE_STEP,
    CPR_AI_AGENT_LOGIC,
    CPR_AI_AVAILABLE,
    CPR_AI_CONTEXT_LOGIC,
    CPR_AI_DECISION_LOG_PATH,
    CPR_AI_DECISION_LOGGING_ENABLED,
    CPR_AI_DECISION_LOGIC,
    CPR_AI_ENTRY_CUTOFF_HOUR,
    CPR_AI_ENTRY_CUTOFF_MINUTE,
    CPR_AI_LOTS,
    CPR_AI_MAX_LOSS,
    CPR_AI_MODEL,
    CPR_AI_POLL_SECONDS,
    CPR_AI_REASONING_EFFORT,
    CPR_AI_SDK_TIMEOUT_SECONDS,
    CPR_AI_SIGNALS_LOGIC,
    CPR_AI_SQUARE_OFF_HOUR,
    CPR_AI_SQUARE_OFF_MINUTE,
    CPR_AI_TRADING_START_HOUR,
    CPR_AI_TRADING_START_MINUTE,
    CPR_ALGO3_CONFIG,
    CPR_ALGO3_ITM_OFFSET,
    CPR_ALGO3_LOGIC,
    CPR_ALGO3_LOTS,
    CPR_ALGO3_MAX_LOSS,
    CPR_ALGO3_POLL_SECONDS,
    CPR_ALGO3_SQUARE_OFF_HOUR,
    CPR_ALGO3_SQUARE_OFF_MINUTE,
    CPR_ALGO3_TRADING_START_HOUR,
    CPR_ALGO3_TRADING_START_MINUTE,
    CPR_ALGO4_CONFIG,
    CPR_ALGO4_CONFIG_ERROR,
    CPR_ALGO4_LOGIC,
    CPR_ALGO4_LOTS,
    CPR_ALGO4_MAX_LOSS,
    CPR_ALGO4_MAX_SPREAD_PCT,
    CPR_ALGO4_MIN_LIQUIDITY_SCORE,
    CPR_ALGO4_POLL_SECONDS,
    CPR_ALGO4_SQUARE_OFF_HOUR,
    CPR_ALGO4_SQUARE_OFF_MINUTE,
    CPR_ALGO4_TRADING_START_HOUR,
    CPR_ALGO4_TRADING_START_MINUTE,
    CPR_LOGIC,
    CPR_LOTS,
    CPR_MAX_LOSS,
    CPR_POLL_SECONDS,
    CPR_SQUARE_OFF_HOUR,
    CPR_SQUARE_OFF_MINUTE,
    CPR_STRATEGY_CONFIG,
    CPR_TRADING_START_HOUR,
    CPR_TRADING_START_MINUTE,
    EMA_DERIVED_TIMEFRAME_MINUTES,
    EMA_LOGIC,
    EMA_LOTS,
    EMA_MAX_LOSS,
    EMA_POLL_SECONDS,
    EMA_SQUARE_OFF_HOUR,
    EMA_SQUARE_OFF_MINUTE,
    EMA_STRATEGY_CONFIG,
    EMA_TRADING_START_HOUR,
    EMA_TRADING_START_MINUTE,
    GOLDMINE_DERIVED_TIMEFRAME_MINUTES,
    GOLDMINE_LOGIC,
    GOLDMINE_LOTS,
    GOLDMINE_MAX_LOSS,
    GOLDMINE_MAX_LOTS,
    GOLDMINE_POLL_SECONDS,
    GOLDMINE_RISK_BUDGET,
    GOLDMINE_SQUARE_OFF_HOUR,
    GOLDMINE_SQUARE_OFF_MINUTE,
    GOLDMINE_STRATEGY_CONFIG,
    GOLDMINE_TRADING_START_HOUR,
    GOLDMINE_TRADING_START_MINUTE,
    HEIKIN_BOLL_PERIOD,
    HEIKIN_BOLL_STD,
    HEIKIN_LOGIC,
    HEIKIN_LOTS,
    HEIKIN_MAX_LOSS,
    HEIKIN_POLL_SECONDS,
    HEIKIN_SQUARE_OFF_HOUR,
    HEIKIN_SQUARE_OFF_MINUTE,
    HEIKIN_TRADING_START_HOUR,
    HEIKIN_TRADING_START_MINUTE,
    MARKET_DATA_MAX_LTP_AGE_SECONDS,
    MIN_BARS,
    MONEY_MACHINE_DERIVED_TIMEFRAME_MINUTES,
    MONEY_MACHINE_LOGIC,
    MONEY_MACHINE_LOTS,
    MONEY_MACHINE_MAX_LOSS,
    MONEY_MACHINE_MAX_LOTS,
    MONEY_MACHINE_POLL_SECONDS,
    MONEY_MACHINE_RISK_BUDGET,
    MONEY_MACHINE_SQUARE_OFF_HOUR,
    MONEY_MACHINE_SQUARE_OFF_MINUTE,
    MONEY_MACHINE_STRATEGY_CONFIG,
    MONEY_MACHINE_TRADING_START_HOUR,
    MONEY_MACHINE_TRADING_START_MINUTE,
    NIFTY_INDEX_EXCHANGE_SEGMENT,
    NIFTY_INDEX_INSTRUMENT_TYPE,
    NIFTY_INDEX_SECURITY_ID,
    OPENING_STRIKE_DERIVED_TIMEFRAME_MINUTES,
    OPENING_STRIKE_LAST_SETUP_HOUR,
    OPENING_STRIKE_LAST_SETUP_MINUTE,
    OPENING_STRIKE_LOGIC,
    OPENING_STRIKE_LOTS,
    OPENING_STRIKE_MAX_LOSS,
    OPENING_STRIKE_MIN_BARS,
    OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS,
    OPENING_STRIKE_POLL_SECONDS,
    OPENING_STRIKE_SQUARE_OFF_HOUR,
    OPENING_STRIKE_SQUARE_OFF_MINUTE,
    OPENING_STRIKE_STRATEGY_CONFIG,
    OPENING_STRIKE_TRADING_START_HOUR,
    OPENING_STRIKE_TRADING_START_MINUTE,
    OPTION_INSTRUMENT_TYPE,
    PROFIT_SHOOTER_DERIVED_TIMEFRAME_MINUTES,
    PROFIT_SHOOTER_LAST_SETUP_HOUR,
    PROFIT_SHOOTER_LAST_SETUP_MINUTE,
    PROFIT_SHOOTER_LOGIC,
    PROFIT_SHOOTER_LOTS,
    PROFIT_SHOOTER_MAX_LOSS,
    PROFIT_SHOOTER_MAX_LOTS,
    PROFIT_SHOOTER_MIN_BARS,
    PROFIT_SHOOTER_POLL_SECONDS,
    PROFIT_SHOOTER_RISK_BUDGET,
    PROFIT_SHOOTER_SQUARE_OFF_HOUR,
    PROFIT_SHOOTER_SQUARE_OFF_MINUTE,
    PROFIT_SHOOTER_STRATEGY_CONFIG,
    PROFIT_SHOOTER_TRADING_START_HOUR,
    PROFIT_SHOOTER_TRADING_START_MINUTE,
    RENKO_HISTORY_DAYS,
    RENKO_LOGIC,
    RENKO_LOTS,
    RENKO_MAX_LOSS,
    RENKO_NO_TRADE_END_HOUR,
    RENKO_NO_TRADE_END_MINUTE,
    RENKO_NO_TRADE_START_HOUR,
    RENKO_NO_TRADE_START_MINUTE,
    RENKO_ORB_MINUTES,
    RENKO_POLL_SECONDS,
    RENKO_SQUARE_OFF_HOUR,
    RENKO_SQUARE_OFF_MINUTE,
    RENKO_TRADING_START_HOUR,
    RENKO_TRADING_START_MINUTE,
    RENKO_USE_ORB_FILTER,
    LifecycleState,
    LiveLegState,
    OrderStatus,
    PendingNextOpenEntry,
    SizingDecision,
    newest_completed_minute_timestamp,
    pd,
)
from ..market_data import (
    IST_TIMEZONE,
    PRICE_QUALITY_MARK_FALLBACK,
    PRICE_QUALITY_PAPER_FRESH_MARK,
    PRICE_QUALITY_STALE_MARK,
    PRICE_QUALITY_UNKNOWN,
    DhanBrokerClient,
    MarketSnapshot,
    OptionSubscription,
    PaperPosition,
    SharedMarketDataStore,
    _chain_liquidity_score,
    _fetch_option_chain_cached,
    _ist_now,
    _parse_option_chain_quote,
    _relative_spread_pct,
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


class AtmSingleLegStrategyWorker(BasePaperStrategyWorker):
    """
    Concrete intermediate base for the eight ATM strategies.

    What this layer adds on top of `BasePaperStrategyWorker`:
    - `enter_position(direction, ...)` that normally resolves the ATM CE/PE of
      the next-next expiry and BUYS one paper leg. Explicit keyword-only hooks
      let the CPR AI worker choose a SELL leg without changing existing callers.
    - `exit_position(reason)` that submits the opposite side and realizes PnL.
    - `_get_open_position_pnl()` that applies BUY- or SELL-side premium math.

    Why this lives here and not on the base:
    - The two hedged workers below need a different position shape and
      different math, so single-leg ATM behaviour is shared only among
      strategies that actually use it.
    """

    # The single-leg counterpart of the hedged workers' narrowing below: the
    # base keeps `pos` loose so each family can be precise. Pure annotation --
    # no class attribute is created and the base's assignment still wins.
    pos: PaperPosition

    #: SLH-024: the reason the most recent `enter_position` declined, or None.
    #: Read by the SL Hunting order tool so the model hears the real refusal.
    last_entry_refusal: str | None = None

    #: Reject an entry whose option is quoted wider than this percentage of mid.
    #: 0 disables the check, which is the default for every worker that predates
    #: it -- see `_spread_gate_allows_entry` and `_DEFAULT_MAX_SPREAD_PCT`.
    max_spread_pct: float = 0.0

    #: Reject an entry when the whole chain scores below this on 0-100.
    #: 0 disables it; see `_liquidity_gate_allows_entry`.
    min_liquidity_score: float = 0.0

    @staticmethod
    def _option_close_side(opening_side: str) -> str:
        """Return the order that reduces, rather than reverses, one option leg.

        A bought option is closed by SELL; a sold option is covered by BUY.
        Economic direction cannot answer this question: both a bullish short PE
        and a bearish short CE must BUY to close.
        """

        return "BUY" if str(opening_side).upper() == "SELL" else "SELL"

    @staticmethod
    def _option_leg_pnl(
        opening_side: str,
        entry_price: float,
        current_price: float,
        quantity: int,
    ) -> float:
        """Calculate premium P&L from the position's actual opening side.

        BUY leg: ``(current - entry) * quantity``.
        SELL leg: ``(entry - current) * quantity``.

        Keeping this formula in one helper prevents max-loss MTM and realized
        exit P&L from accidentally assigning opposite signs to the same trade.
        """

        change = float(current_price) - float(entry_price)
        signed_change = -change if str(opening_side).upper() == "SELL" else change
        return signed_change * int(quantity)

    def _get_open_position_pnl(self) -> float:
        """
        MTM PnL for the open BUY or SELL option leg.

        Strategy direction remains an underlying-price idea. The separately
        persisted opening side decides whether rising option premium is profit
        (BUY) or loss (SELL).
        """
        if not self.pos.active:
            return 0.0
        live_price = self._get_option_ltp(
            self.pos.option_exchange_segment,
            self.pos.option_security_id,
            fallback=self.pos.entry_trade_price,
        )
        return self._option_leg_pnl(
            self.pos.option_opening_side,
            self.pos.entry_trade_price,
            live_price,
            self.pos.quantity,
        )

    def _compute_entry_sizing(
        self,
        entry_underlying: float,
        stop_underlying: float,
        lot_size: int,
    ) -> SizingDecision:
        """
        Return the complete, auditable sizing decision for this entry.

        Default strategies use their static class-level ``self.lots``. The
        four risk-budget strategies override this and may reject the setup.
        """
        del entry_underlying, stop_underlying
        return SizingDecision.fixed(lots=self.lots, lot_size=lot_size)

    def _compute_entry_lots(
        self,
        entry_underlying: float,
        stop_underlying: float,
        lot_size: int,
    ) -> int:
        """Compatibility read for callers that only need the accepted lot count."""

        return self._compute_entry_sizing(
            entry_underlying,
            stop_underlying,
            lot_size,
        ).lots

    def _spread_gate_allows_entry(
        self,
        direction: str,
        trading_symbol: str,
        option_strike: float,
        option_right: str,
        expiry_date,
    ) -> bool:
        """Veto an entry whose option is quoted too wide. True = proceed.

        Off unless `<PREFIX>_MAX_SPREAD_PCT` > 0, and off for every strategy that
        does not opt in, so this is a no-op for the workers that predate it.

        The paper/live split mirrors `_get_dealable_option_ltp`, deliberately:

        - Spread KNOWN and too wide -> refuse in BOTH paper and live. It is a
          deterministic property of the market, so refusing in paper too keeps
          the Sheet's paper rows predictive of live behaviour.
        - Spread UNKNOWN (chain call failed, or the payload carried no quote for
          this strike) -> LIVE refuses, PAPER proceeds with a warning. Real money
          does not get spent on a check we could not run; paper keeps the
          observation rather than losing a data point to a transient API error.
        """
        max_spread = _safe_float(getattr(self, "max_spread_pct", 0.0), 0.0)
        if max_spread <= 0:
            return True

        try:
            resp = _fetch_option_chain_cached(
                self.broker,
                NIFTY_INDEX_SECURITY_ID,
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                expiry_date,
            )
            bid, ask = _parse_option_chain_quote(resp, option_strike, option_right)
        except Exception as exc:
            self.log.warning(
                "Spread gate could not fetch the option chain for %s: %s",
                trading_symbol,
                exc,
            )
            bid, ask = 0.0, 0.0

        spread_pct = _relative_spread_pct(bid, ask)
        if spread_pct is None:
            if self.live_trading:
                self.log.error(
                    "REFUSING LIVE %s ENTRY on %s: no usable bid/ask from the option "
                    "chain, so the %.2f%% spread cap could not be checked.",
                    direction,
                    trading_symbol,
                    max_spread,
                )
                return False
            self.log.warning(
                "PAPER %s entry on %s proceeding UNGATED: no usable bid/ask from the "
                "option chain (cap %.2f%% not checked).",
                direction,
                trading_symbol,
                max_spread,
            )
            return True

        if spread_pct > max_spread:
            self.log.warning(
                "ENTRY SKIPPED BY SPREAD GATE | %s %s | %s | bid=%.2f ask=%.2f spread=%.2f%% of mid > cap %.2f%%",
                self.strategy_name,
                direction,
                trading_symbol,
                bid,
                ask,
                spread_pct,
                max_spread,
            )
            return False

        self.log.info(
            "Spread gate OK | %s | bid=%.2f ask=%.2f spread=%.2f%% (cap %.2f%%)",
            trading_symbol,
            bid,
            ask,
            spread_pct,
            max_spread,
        )
        return True

    def _liquidity_gate_allows_entry(self, direction: str, trading_symbol: str, expiry_date) -> bool:
        """Veto an entry when the whole option chain is too illiquid. True = proceed.

        Distinct from the spread gate: that one asks "is the contract I am buying
        quoted tightly", this asks "is this chain tradeable at all right now". The
        upstream router applies the second as a hard `liquidity_score < 30` veto.

        Costs NO extra API call -- it reads the same cached `/optionchain`
        response the spread gate just fetched for this expiry.

        Same paper/live split as everywhere else in this entry path: a score below
        the floor refuses in both modes (a market fact), an unknowable score
        refuses live only (an infrastructure failure).
        """
        floor = _safe_float(getattr(self, "min_liquidity_score", 0.0), 0.0)
        if floor <= 0:
            return True

        try:
            resp = _fetch_option_chain_cached(
                self.broker,
                NIFTY_INDEX_SECURITY_ID,
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                expiry_date,
            )
        except Exception as exc:
            self.log.warning("Liquidity gate could not fetch the option chain for %s: %s", trading_symbol, exc)
            resp = None

        score, parts = _chain_liquidity_score(resp)
        if score is None:
            if self.live_trading:
                self.log.error(
                    "REFUSING LIVE %s ENTRY on %s: the option chain gave no usable "
                    "strikes, so liquidity (floor %.1f) could not be scored.",
                    direction,
                    trading_symbol,
                    floor,
                )
                return False
            self.log.warning(
                "PAPER %s entry on %s proceeding UNGATED: chain liquidity could not "
                "be scored (floor %.1f not checked).",
                direction,
                trading_symbol,
                floor,
            )
            return True

        if score < floor:
            # WARNING, with every component, because the most likely way this gate
            # misbehaves is vetoing a perfectly tradeable session -- the median runs
            # over EVERY listed strike, and a chain padded with dead far-OTM strikes
            # drags it down regardless of how liquid the ATM contracts are. One
            # session's logs should be enough to tell those two cases apart.
            self.log.warning(
                "ENTRY SKIPPED BY LIQUIDITY GATE | %s %s | %s | score=%.1f < floor %.1f "
                "| strikes=%s quoted=%s median_spread=%s%% median_oi=%s "
                "(spread_score=%.1f oi_score=%.1f)",
                self.strategy_name,
                direction,
                trading_symbol,
                score,
                floor,
                parts.get("strikes"),
                parts.get("quoted"),
                parts.get("median_spread_pct"),
                parts.get("median_oi"),
                parts.get("spread_score", 0.0),
                parts.get("oi_score", 0.0),
            )
            return False

        self.log.info(
            "Liquidity gate OK | %s | score=%.1f (floor %.1f, strikes=%s)",
            trading_symbol,
            score,
            floor,
            parts.get("strikes"),
        )
        return True

    def _entry_expiry(self) -> date | None:
        """Which expiry this worker's ATM entry uses. None = the resolver default.

        None means `get_target_expiry()` — the SECOND expiry on or after today
        ("next-next"), the rule the ATM family was built and tuned on. Kept as the
        default so this hook changes nothing for the seven workers that do not
        override it.

        SL Hunting overrides it (SLH-008): it holds positions for minutes, so a
        next-next contract is the wrong instrument, and Kotak's RMS refuses MIS
        orders on it outright. CPR AI never reaches this default: every
        Trend-Day Rider entry passes the explicit current-expiry keyword.
        """
        return None

    def enter_position(
        self,
        direction: str,
        entry_underlying: float,
        stop_underlying: float = 0.0,
        target_underlying: float = 0.0,
        trailing_active: bool = False,
        pending_trailing_exit: bool = False,
        *,
        option_opening_side: str = "BUY",
        option_contract_direction: str | None = None,
        use_current_expiry: bool = False,
    ) -> bool:
        """
        Open a new paper position on an ATM option selected by explicit terms.

        Existing callers omit the keyword-only terms and retain the historical
        BUY, economic-direction option right, and worker expiry. CPR AI (every
        Trend-Day Rider entry) supplies SELL, the opposite option-contract
        direction, and current expiry while keeping its LONG/SHORT spot direction
        unchanged.

        ``option_contract_direction`` is used only by the resolver's established
        LONG->CE / SHORT->PE mapping. ``use_current_expiry`` selects the first
        listed expiry on or after today. Neither value changes stop, target,
        sizing, lifecycle, or the economic direction stored in the position.

        Steps:
        1. Read the latest NIFTY spot from the central LTP cache.
        2. Resolve the ATM CE/PE for the target expiry.
        3. Use the option's LTP as the realistic paper entry fill.
        4. Subscribe the leg with the fetcher so its LTP keeps refreshing.
        5. Persist all entry fields (including any strategy-specific flags
           like target/trailing for Profit Shooter) in `self.pos`.
        """
        # SLH-024: why THIS call declined, for a caller that has to explain the
        # refusal -- the SL Hunting order tool relays it to the model, which on
        # 2026-10-14 was told only "worker rejected the entry" and reported a
        # risk-budget refusal as a non-risk one. Every refusal below sets it; a
        # successful entry leaves it None.
        self.last_entry_refusal = None
        # Validate before resolving, subscribing, or routing. Guessing a side at
        # this boundary could turn an intended close into new naked exposure.
        opening_side = str(option_opening_side).upper().strip()
        if opening_side not in {"BUY", "SELL"}:
            self.log.error(
                "Skipping %s entry because option opening side %r is invalid.",
                direction,
                option_opening_side,
            )
            self.last_entry_refusal = "internal error: invalid option opening side"
            return False
        # Contract direction chooses CE versus PE only. The original direction
        # continues to own every spot-based risk comparison and audit field.
        contract_direction = str(option_contract_direction or direction).upper().strip()
        if not self._market_data_entries_allowed():
            self.last_entry_refusal = "market data is unhealthy; live entries wait for three healthy refreshes"
            return False
        spot = self._get_underlying_spot(fallback=_safe_float(entry_underlying, 0.0))
        if spot <= 0:
            self.log.warning("Skipping %s entry because NIFTY spot LTP was unavailable.", direction)
            self.last_entry_refusal = "NIFTY spot price unavailable"
            return False

        try:
            expiry = self.contract_resolver.get_current_week_expiry() if use_current_expiry else self._entry_expiry()
            contract = self.contract_resolver.get_atm_option(
                spot,
                contract_direction,
                expiry,
            )
        except Exception as exc:
            self.log.warning("Skipping %s entry because ATM option resolution failed: %s", direction, exc)
            self.last_entry_refusal = "the ATM option could not be resolved"
            return False

        option_sec_id = int(contract["security_id"])
        option_segment = str(contract["exchange_segment"])
        trading_symbol = str(contract["trading_symbol"])
        option_right = str(contract["option_type"])
        option_strike = float(contract["strike"])
        expiry_date = contract["expiry_date"]
        days_to_expiry = contract["days_to_expiry"]
        lot_size = _to_int_safe(contract["lot_size"], 0)

        if not trading_symbol or option_sec_id <= 0:
            self.log.warning("Skipping %s entry because ATM option identifiers were missing.", direction)
            self.last_entry_refusal = "the ATM option's identifiers were missing"
            return False
        if lot_size <= 0:
            self.log.warning(
                "Skipping %s entry because invalid lot size %s for %s.",
                direction,
                lot_size,
                trading_symbol,
            )
            self.last_entry_refusal = "the ATM option's lot size was invalid"
            return False

        # Subscribe BEFORE pricing, so the leg is in the feed from the moment we
        # commit to it rather than only after the order goes out. `owns_feed_leg`
        # is True only when THIS entry added it -- a strike shared with another
        # worker must never be unsubscribed by our abort path.
        option_subscription = OptionSubscription(
            security_id=option_sec_id,
            exchange_segment=option_segment,
            trading_symbol=trading_symbol,
            right=option_right,
            strike=option_strike,
            expiry=expiry_date,
        )
        owns_feed_leg = self.store.register_option_subscription(
            option_subscription,
            owner_id=self._execution_owner_id,
        )

        def _abort_entry() -> bool:
            """Withdraw a subscription this entry opened, then decline the trade."""
            if owns_feed_leg:
                self.store.unregister_option_subscription(
                    option_segment,
                    option_sec_id,
                    owner_id=self._execution_owner_id,
                )
            return False

        option_ltp, mark_is_fresh = self._get_dealable_option_ltp(option_segment, option_sec_id)
        if option_ltp <= 0:
            self.log.warning(
                "Skipping %s entry because option LTP was not available for %s (security_id=%s).",
                direction,
                trading_symbol,
                option_sec_id,
            )
            self.last_entry_refusal = "no option price was available"
            return _abort_entry()
        if not mark_is_fresh:
            if self.live_trading:
                # Real money: a trade we cannot price is a trade we cannot risk
                # manage, so decline it rather than book it at a guess.
                self.log.error(
                    "REFUSING LIVE %s ENTRY on %s: no mark newer than %.0fs and the "
                    "direct quote failed; the only price available is stale.",
                    direction,
                    trading_symbol,
                    MARKET_DATA_MAX_LTP_AGE_SECONDS,
                )
                self.last_entry_refusal = "no fresh option price; a live entry cannot be priced"
                return _abort_entry()
            # Paper: keep the data point rather than losing the observation, but
            # make the record say the mark was stale.
            self.log.warning(
                "PAPER %s entry on %s is marked at a STALE price %.2f (no tick "
                "within %.0fs and the direct quote failed); P&L for this trade is "
                "approximate.",
                direction,
                trading_symbol,
                option_ltp,
                MARKET_DATA_MAX_LTP_AGE_SECONDS,
            )

        sizing = self._compute_entry_sizing(float(entry_underlying), float(stop_underlying), lot_size)
        if not sizing.accepted:
            self.log.warning(
                "ENTRY SKIPPED BY SIZING | %s %s | entry=%.2f stop=%.2f lot_size=%s budget=%.2f one_lot_risk=%.2f | %s",
                self.strategy_name,
                direction,
                entry_underlying,
                stop_underlying,
                lot_size,
                sizing.budget,
                sizing.one_lot_risk,
                sizing.reason,
            )
            self.last_entry_refusal = (
                f"sizing: {sizing.reason} One lot at this stop risks "
                f"{sizing.one_lot_risk:.2f} against a budget of {sizing.budget:.2f}; "
                "nothing was placed."
            )
            return _abort_entry()
        # Last gate before the order. Deliberately AFTER sizing: sizing is local
        # and free, the chain call is rate-limited, so a trade sizing would have
        # rejected never spends one.
        if not self._spread_gate_allows_entry(direction, trading_symbol, option_strike, option_right, expiry_date):
            self.last_entry_refusal = "the bid/ask spread gate refused the entry"
            return _abort_entry()
        if not self._liquidity_gate_allows_entry(direction, trading_symbol, expiry_date):
            self.last_entry_refusal = "the liquidity gate refused the entry"
            return _abort_entry()

        lots_for_entry = sizing.lots
        quantity = sizing.quantity
        entry_side = opening_side
        order_id = self._next_paper_order_id(entry_side)

        # Only an explicit zero-fill rejection is safe to mirror in paper.  A
        # partial or unknown broker outcome may already be live exposure, so it
        # freezes new entries and returns before any paper position is created.
        entry_leg = {
            "option_type": option_right,
            "strike": option_strike,
            "expiry": expiry_date,
            "quantity": quantity,
            "dhan_symbol": trading_symbol,
            "role": "N",
            "option_subscription": option_subscription,
        }
        order_result = self._place_real_leg(
            entry_side,
            entry_leg,
            opens_exposure=True,
        )
        live_leg = entry_leg.get("live_leg")
        if not self._entry_outcome_allows_position(order_result, live_leg):
            if isinstance(live_leg, LiveLegState) and live_leg.exposure_possible:
                # No PaperPosition will be created for an incomplete live entry,
                # so the generic recovery sweep owns it until a later signal
                # completes and adopts the same ledger state. KEEP the feed leg
                # subscribed: unresolved exposure still has to be marked.
                self._track_orphan_live_leg(entry_leg)
                self.last_entry_refusal = (
                    "the broker outcome is uncertain; possible exposure, so new "
                    "entries are frozen until it is reconciled"
                )
                return False
            self.last_entry_refusal = "the broker did not fill the entry"
            return _abort_entry()
        self._untrack_orphan_live_leg(entry_leg)
        quantity = int(entry_leg["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        position_live_leg = live_leg if isinstance(live_leg, LiveLegState) and live_leg.entry_complete else None
        option_ltp, entry_price_quality = self._accounting_price(
            position_live_leg,
            option_ltp,
            mark_is_fresh=mark_is_fresh,
            phase="ENTRY",
        )

        # The leg was subscribed before it was priced (above); the fetcher has been
        # refreshing it since, and keeps doing so until exit_position drops it.

        self.pos = PaperPosition(
            active=True,
            direction=direction,
            live_leg=position_live_leg,
            symbol=trading_symbol,
            quantity=quantity,
            entry_order_id=str(order_id),
            entry_underlying=float(entry_underlying),
            stop_underlying=float(stop_underlying),
            target_underlying=float(target_underlying),
            rr_armed=False,
            trailing_active=bool(trailing_active),
            pending_trailing_exit=bool(pending_trailing_exit),
            entry_trade_price=float(option_ltp),
            entry_price_quality=entry_price_quality,
            entry_timestamp=datetime.now(),
            option_security_id=option_sec_id,
            option_exchange_segment=option_segment,
            option_right=option_right,
            option_strike=option_strike,
            option_expiry=expiry_date,
            option_lot_size=lot_size,
            option_opening_side=entry_side,
        )

        expiry_txt = expiry_date.isoformat() if expiry_date else "NA"
        dte_txt = str(days_to_expiry) if days_to_expiry is not None else "NA"
        self.log.info(
            "ENTRY %s | Side=%s | OptionSymbol=%s | Right=%s | Strike=%.2f | ExpiryDate=%s | "
            "DaysToExpiry=%s | Qty=%s | Spot=%.2f | EntryUnderlying=%.2f | StopUnderlying=%.2f | "
            "EntryOptPx=%.2f | PaperRef=%s",
            direction,
            entry_side,
            trading_symbol,
            option_right,
            option_strike,
            expiry_txt,
            dte_txt,
            quantity,
            spot,
            entry_underlying,
            stop_underlying,
            option_ltp,
            order_id,
        )
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": direction,
                "lots": lots_for_entry,
                "lot_size": lot_size,
                "quantity": quantity,
                "spot": spot,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": trading_symbol,
                        "side": entry_side,
                        "right": option_right,
                        "strike": option_strike,
                        "entry_price": option_ltp,
                        "entry_price_quality": entry_price_quality,
                    }
                ],
            }
        )
        return True

    def exit_position(self, reason: str) -> None:
        """
        Close the current paper position and realize PnL.

        Steps:
        1. Read the latest cached option LTP (fallback to direct fetch).
        2. Apply BUY or SELL premium PnL from the persisted opening side.
        3. Update realized PnL.
        4. Log the exit and unsubscribe the leg from the fetcher.
        5. Run any strategy-specific post-exit hook.
        6. Reset `self.pos` to a flat default.
        """
        if not self.pos.active:
            return

        closed_position = self.pos
        exit_side = self._option_close_side(closed_position.option_opening_side)
        order_id = self._next_paper_order_id(exit_side)
        exit_trade_price, exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed_position.option_exchange_segment,
            closed_position.option_security_id,
        )
        if exit_trade_price <= 0:
            exit_trade_price = closed_position.entry_trade_price
            exit_mark_is_fresh = False

        # Real execution -- but ONLY when this position actually opened a real leg
        # at the broker. A live entry that fell back to paper recorded no live leg,
        # so submitting either nominal close side could create fresh broker exposure.
        # In that case there is nothing to close: flatten only the paper books. Mirrors
        # the HedgedPaperPosition.live_legs_open guard (PR #42 / HEDGE-001).
        had_live_leg = closed_position.live_leg is not None
        exit_leg = {
            "option_type": closed_position.option_right,
            "strike": closed_position.option_strike,
            "expiry": closed_position.option_expiry,
            "quantity": closed_position.quantity,
            "dhan_symbol": closed_position.symbol,
            "role": "N",
            "live_leg": closed_position.live_leg,
        }
        if had_live_leg:
            order_result = self._place_real_leg(
                exit_side,
                exit_leg,
                opens_exposure=False,
            )
            refreshed_live_leg = exit_leg.get("live_leg")
            if isinstance(refreshed_live_leg, LiveLegState):
                closed_position.live_leg = refreshed_live_leg
        else:
            order_result = self._synthetic_order_result(
                closed_position.quantity,
                OrderStatus.FILLED,
                "No live leg was open, so no broker exit was submitted.",
                broker_state="PAPER",
            )
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_leg,
            is_exit=True,
        )

        # If a LIVE exit did not confirm a fill, the real broker position is still
        # open. Do NOT flatten the books; keep the position active for broker
        # reconciliation or manual square-off.
        if had_live_leg and closed_position.live_leg is not None and not closed_position.live_leg.broker_confirmed_flat:
            self.log.error(
                "LIVE EXIT NOT CONFIRMED | %s %s | OptionSymbol=%s | Qty=%s | Reason=%s "
                "| position kept OPEN for reconciliation/manual square-off.",
                self.strategy_name,
                closed_position.direction,
                closed_position.symbol,
                closed_position.quantity,
                reason,
            )
            self.publish_trade_event(
                {
                    "action": "EXIT_FAILED",
                    "mode": exec_mode,
                    "direction": closed_position.direction,
                    "reason": reason,
                    "quantity": closed_position.quantity,
                    "legs": [
                        {
                            "symbol": closed_position.symbol,
                            "side": exit_side,
                            "right": closed_position.option_right,
                            "strike": closed_position.option_strike,
                        }
                    ],
                }
            )
            return

        exit_trade_price, exit_price_quality = self._accounting_price(
            closed_position.live_leg if had_live_leg else None,
            exit_trade_price,
            mark_is_fresh=exit_mark_is_fresh,
            phase="EXIT",
        )
        closed_position.exit_price_quality = exit_price_quality

        pnl = self._option_leg_pnl(
            closed_position.option_opening_side,
            closed_position.entry_trade_price,
            exit_trade_price,
            closed_position.quantity,
        )

        pnl_colored = self._color_pnl_text(pnl)
        self.completed_trades += 1
        self.realized_pnl += pnl

        expiry_txt = closed_position.option_expiry.isoformat() if closed_position.option_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | OptionSymbol=%s | Right=%s | Strike=%.2f | ExpiryDate=%s | Qty=%s | "
            "Reason=%s | ExitSide=%s | EntryOptPx=%.2f | ExitOptPx=%.2f | P&L=%.2f | "
            "CumPnL=%.2f | PaperRef=%s",
            closed_position.direction,
            closed_position.symbol,
            closed_position.option_right,
            closed_position.option_strike,
            expiry_txt,
            closed_position.quantity,
            reason,
            exit_side,
            closed_position.entry_trade_price,
            exit_trade_price,
            pnl,
            self.realized_pnl,
            order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {closed_position.direction} | "
            f"OptionSymbol={closed_position.symbol} | Qty={closed_position.quantity} | Reason={reason} | "
            f"P&L={pnl_colored} | PaperRef={order_id}"
        )

        self.store.unregister_option_subscription(
            closed_position.option_exchange_segment,
            closed_position.option_security_id,
            owner_id=self._execution_owner_id,
        )

        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": bool(
                    self.live_trading
                    and had_live_leg
                    and closed_position.live_leg is not None
                    and not closed_position.live_leg.broker_confirmed_flat
                ),
                "direction": closed_position.direction,
                "reason": reason,
                "lot_size": closed_position.option_lot_size,
                "quantity": closed_position.quantity,
                "pnl": pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed_position.symbol,
                        "side": exit_side,
                        "right": closed_position.option_right,
                        "strike": closed_position.option_strike,
                        "entry_price": closed_position.entry_trade_price,
                        "entry_price_quality": closed_position.entry_price_quality,
                        "exit_price": exit_trade_price,
                        "exit_price_quality": exit_price_quality,
                    }
                ],
            }
        )

        self.after_exit(closed_position, reason)
        self.pos = PaperPosition()


# =============================================================================
# RENKO STRATEGY WORKER (1-min source, ATM single-leg)
# =============================================================================
class RenkoStrategyWorker(AtmSingleLegStrategyWorker):
    """
    Renko strategy on the 1-minute centralized OHLC.

    Specifics:
    - Builds Renko bricks via the shared Renko logic module.
    - Loads its own longer candle history. A 30-point brick is rare: the shared
      7 days hold about 40 of them, and this worker needs 60 before it trades.
    - Uses finished minutes only. The price of a running minute moves back and
      forth across a brick level, which made bricks appear and vanish again and
      the worker buy and sell the same signal several times a minute.
    - Waits a few seconds for a finished minute's official candle, for the same
      reason: it can differ slightly from the one built from ticks.
    - Can ask for a breakout of the opening range before it enters
      (`RENKO_USE_ORB_FILTER`, off by default).
    - Uses Renko-specific state (`rr_armed`, previous-trade direction memory).
    - Can refuse fresh entries in a midday window (`RENKO_NO_TRADE_*`). By default
      the window starts and ends at 12:30, so it is empty and blocks nothing.

    One look at the market, from candles to order:
    1. `build_strategy_frame` joins the candles of earlier days with today's
       finished ones and turns them into bricks.
    2. The base run loop compares the newest brick with the one it saw last and
       stops here when nothing changed. One brick is therefore one decision.
    3. `process_strategy_frame` asks the signal engine and applies the filters.

    `backtest_files/renko_live_replay_backtest.py` repeats these steps on old data.
    Change both together.
    """

    strategy_name = "Renko"
    timeframe = "1"
    # All per-strategy knobs come from `.env` via the module-level
    # constants above. Setting them as class attributes (not instance)
    # keeps the existing base-class lookup pattern unchanged.
    poll_seconds = RENKO_POLL_SECONDS
    lots = RENKO_LOTS
    max_loss = RENKO_MAX_LOSS
    trading_start_hour = RENKO_TRADING_START_HOUR
    trading_start_minute = RENKO_TRADING_START_MINUTE
    square_off_hour = RENKO_SQUARE_OFF_HOUR
    square_off_minute = RENKO_SQUARE_OFF_MINUTE
    # How long a minute that has just ended may wait for its official candle. In the
    # log up to 2026-12-24 that candle was in after 8 seconds on average and within
    # 15 seconds in 98% of the minutes. A stop must not wait longer than this.
    official_candle_wait_seconds = 15

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Renko worker and its stateful signal engine. The engine remembers the last
        trade's direction, which its re-entry rule needs, so each worker owns exactly one.
        """
        super().__init__(store, stop_event, broker)
        self.signal_engine = RENKO_LOGIC.RenkoSignalEngine()
        # Candles of earlier days, fetched once per session, and the finished
        # candles (history plus today) that the newest bricks were built from.
        self._history = pd.DataFrame()
        self._history_date: date | None = None  # The day the history was loaded for.
        self._history_retry_at = 0.0  # Earliest next try after a failure (`time.monotonic()` seconds).
        self._finished_ohlc = pd.DataFrame()
        self._too_few_bricks_logged_on: date | None = None

    def minimum_strategy_rows(self) -> int:
        """Renko rows needed before a signal is evaluated (base-class hook)."""
        # Need enough Renko history for stable indicator behaviour.
        return 60

    def is_in_midday_no_trade_window(self) -> bool:
        """True during the Renko midday no-new-entry window."""
        now = _ist_now()
        no_trade_start = now.replace(
            hour=RENKO_NO_TRADE_START_HOUR,
            minute=RENKO_NO_TRADE_START_MINUTE,
            second=0,
            microsecond=0,
        )
        no_trade_end = now.replace(
            hour=RENKO_NO_TRADE_END_HOUR,
            minute=RENKO_NO_TRADE_END_MINUTE,
            second=0,
            microsecond=0,
        )
        return no_trade_start <= now < no_trade_end

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Tell the signal engine the direction of the trade that just closed (base-class hook)."""
        # Renko's re-entry rules depend on the most recent closed trade
        # direction, so we keep that memory in the signal engine.
        self.signal_engine.update_previous_trade_direction(closed_position.direction)

    def _orb_allows_entry(self, direction: str) -> bool:
        """Optional opening-range filter: may a new trade open in ``direction``?

        With the filter on, a LONG needs the last finished minute to close above
        the highest price of the first ``RENKO_ORB_MINUTES`` minutes, and a SHORT
        below their lowest price. It blocks the trade whenever it cannot be sure:
        the range is not over, a minute of it is missing, or its length makes no
        sense.

        Example with 15 minutes: from 09:15 to 09:29 the index moved between 25,000 and
        25,100. A buy signal at 10:05 passes when the 10:04 candle closed at 25,112 and
        is refused at 25,090. A refused signal is gone: the next chance is a new brick.
        """
        if not RENKO_USE_ORB_FILTER:
            return True
        if RENKO_ORB_MINUTES <= 0:
            self.log.warning(
                "ORB filter blocked %s entry: RENKO_ORB_MINUTES=%s is not a valid length.",
                direction,
                RENKO_ORB_MINUTES,
            )
            return False

        now = _ist_now()
        start = now.replace(hour=9, minute=15, second=0, microsecond=0)
        end = start + timedelta(minutes=RENKO_ORB_MINUTES)
        if now < end:
            self.log.info("ORB filter: no %s entry before the opening range ends at %s.", direction, f"{end:%H:%M}")
            return False

        candles = self._finished_ohlc
        stamps = candles["timestamp"]
        # Candle times carry no time zone (they are Indian time), so drop it from the limits too.
        # A 15-minute range is the candles 09:15 to 09:29; the one stamped 09:30 is outside.
        in_range = (stamps >= start.replace(tzinfo=None)) & (stamps < end.replace(tzinfo=None))
        if int(in_range.sum()) != RENKO_ORB_MINUTES:
            self.log.warning(
                "ORB filter blocked %s entry: only %d of the %d opening-range minutes are available.",
                direction,
                int(in_range.sum()),
                RENKO_ORB_MINUTES,
            )
            return False

        range_high = float(candles.loc[in_range, "high"].max())
        range_low = float(candles.loc[in_range, "low"].min())
        close = float(candles["close"].iloc[-1])
        allowed = close > range_high if direction == "LONG" else close < range_low
        if not allowed:
            self.log.info(
                "ORB filter blocked %s entry | Close=%.2f | Range=[%.2f, %.2f] (%dm).",
                direction,
                close,
                range_low,
                range_high,
                RENKO_ORB_MINUTES,
            )
        return allowed

    def _load_history(self, today: date) -> bool:
        """Fetch the candles of earlier days, once per session. True when they are there.

        On a failure the worker waits and tries again 30 seconds later. It does not
        fall back to the shared 7 days: every brick depends on the ones before it, so
        the later switch to the long history would redraw them all in mid-session.
        The daily loss limit and the 15:15 square-off do not depend on this.
        """
        if self._history_date == today:
            return True
        if time.monotonic() < self._history_retry_at:
            return False
        try:
            frame = self.broker.fetch_index_1m_ohlc(
                NIFTY_INDEX_SECURITY_ID,
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                NIFTY_INDEX_INSTRUMENT_TYPE,
                lookback_days=RENKO_HISTORY_DAYS,
                drop_impossible=True,  # One faulty candle in 40 days must not cost the whole day.
            )
            # Today's candles come from the shared store, which stays up to date; keep only older ones.
            earlier = frame.loc[frame["timestamp"].dt.date < today, ["timestamp", "open", "high", "low", "close"]]
            if earlier.empty:
                raise ValueError("no candles before today")
        except Exception as exc:
            self._history_retry_at = time.monotonic() + 30.0
            self.log.warning("Renko cannot trade yet: its candle history did not load (%s). Trying again in 30s.", exc)
            return False
        self._history = earlier
        self._history_date = today
        days = earlier["timestamp"].dt.date.nunique()
        self.log.info("Renko history loaded: %d candles from %d earlier days.", len(earlier), days)
        return True

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Turn finished 1-minute candles into Renko bricks with the strategy's indicators (base-class hook).

        ``ohlc`` is the shared 7-day frame; only its candles of today are used, because the
        earlier days come from this worker's own history. An empty result means "nothing to
        decide yet": no history, or no finished minute today.
        """
        now = _ist_now()
        if not self._load_history(now.date()):
            return pd.DataFrame()
        # A candle carries its START minute: at 10:21:07 the row stamped 10:21 is still running and
        # the one stamped 10:20 has just ended. Only rows before ``cutoff`` are used.
        cutoff = pd.Timestamp(now.replace(tzinfo=None)).floor("min")
        # The feed builds a minute from ticks first and replaces it with Dhan's official candle a
        # few seconds later. Deciding in between could buy on a brick that the official price
        # then removes, so the minute that has just ended waits for its official candle.
        snapshot = self.store.get(self.timeframe)
        official = snapshot.official_completed_minutes if snapshot is not None else frozenset()
        just_ended = cutoff - pd.Timedelta(minutes=1)
        if just_ended not in official and now.second < self.official_candle_wait_seconds:
            cutoff = just_ended
        stamps = ohlc["timestamp"]
        is_today = (stamps >= cutoff.normalize()) & (stamps < cutoff)
        todays = ohlc.loc[is_today, list(self._history.columns)]
        if todays.empty:
            # Until 09:16 the newest brick is yesterday's, and after an overnight gap it
            # points the wrong way. Trades taken on it at the open lost money.
            return pd.DataFrame()
        self._finished_ohlc = pd.concat([self._history, todays], ignore_index=True)
        bricks = RENKO_LOGIC.build_renko_with_indicators(self._finished_ohlc)
        if len(bricks) < self.minimum_strategy_rows() and self._too_few_bricks_logged_on != now.date():
            self._too_few_bricks_logged_on = now.date()
            self.log.warning(
                "Renko is not trading yet: it has %d bricks and needs %d. "
                "Raise RENKO_HISTORY_DAYS if this keeps happening.",
                len(bricks),
                self.minimum_strategy_rows(),
            )
        return bricks

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Interpret the latest Renko brick and decide enter / exit / hold.

        Flow:
        1. If currently in a trade, build a Renko position context.
        2. Ask the engine for one decision.
        3. In trade -> only honor exits.
        4. Flat -> apply the midday window and the opening-range filter, then enter.
        """
        if len(strategy_frame) < 3:
            return

        position_ctx = None
        if self.pos.active:
            position_ctx = RENKO_LOGIC.RenkoPositionContext(
                direction=self.pos.direction,
                entry_underlying=self.pos.entry_underlying,
                stop_underlying=self.pos.stop_underlying,
                rr_armed=self.pos.rr_armed,
            )

        decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

        if self.pos.active:
            # "Armed" means the trade was once 1.5 times its risk in profit; from then on
            # the first brick against it closes it. The position has to remember that.
            self.pos.rr_armed = bool(decision.rr_armed)
            if decision.action == "EXIT":
                self.exit_position(decision.exit_reason)
            return

        # Both filters below only refuse NEW trades. The exits above never wait for them.
        if self.is_in_midday_no_trade_window():
            if decision.action in ("ENTER_LONG", "ENTER_SHORT"):
                self.log.info(
                    "Midday no-trade window active (12:00-13:00). Skipping fresh %s entry.",
                    "LONG" if decision.action == "ENTER_LONG" else "SHORT",
                )
            return

        if decision.action == "ENTER_LONG":
            if not self._orb_allows_entry("LONG"):
                return
            self.enter_position("LONG", decision.entry_underlying, decision.stop_underlying)
            return
        if decision.action == "ENTER_SHORT":
            if not self._orb_allows_entry("SHORT"):
                return
            self.enter_position("SHORT", decision.entry_underlying, decision.stop_underlying)
            return


# =============================================================================
# EMA TREND STRATEGY WORKER (1-min source, locally resampled to 5-min)
# =============================================================================
class EMATrendStrategyWorker(AtmSingleLegStrategyWorker):
    """
    EMA Trend strategy. Reads 1-minute data from the shared store, locally
    resamples it into complete 5-minute candles, then runs the EMA / ATR /
    ADX indicator pipeline.
    """

    strategy_name = "EMA"
    timeframe = "1"
    poll_seconds = EMA_POLL_SECONDS
    lots = EMA_LOTS
    max_loss = EMA_MAX_LOSS
    trading_start_hour = EMA_TRADING_START_HOUR
    trading_start_minute = EMA_TRADING_START_MINUTE
    square_off_hour = EMA_SQUARE_OFF_HOUR
    square_off_minute = EMA_SQUARE_OFF_MINUTE
    derived_timeframe_minutes = EMA_DERIVED_TIMEFRAME_MINUTES

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the EMA Trend worker: its stateful signal engine plus the signal, entry and
        exit counters that the end-of-day summary line reports.
        """
        super().__init__(store, stop_event, broker)
        self.signal_engine = EMA_LOGIC.EMATrendSignalEngine(EMA_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Count the exit for the end-of-day summary line (base-class hook)."""
        self.exit_count += 1

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """
        Resample shared 1-minute OHLC into complete 5-minute candles, then
        attach EMA / ATR / ADX columns from the EMA Trend logic module.
        """
        ohlc_5m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        return EMA_LOGIC.build_ema_trend_with_indicators(ohlc_5m, EMA_STRATEGY_CONFIG)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Interpret the latest EMA Trend 5-minute candle.

        Flow:
        1. If currently in a trade, build a position context for the engine.
        2. Ask the engine for one decision on the latest candle.
        3. In trade -> only honor exits on this candle.
        4. Flat -> count signal triggers and submit fresh entries.
        """
        position_ctx = None
        if self.pos.active:
            position_ctx = EMA_LOGIC.EMATrendPositionContext(
                direction=self.pos.direction,
                entry_underlying=self.pos.entry_underlying,
                stop_underlying=self.pos.stop_underlying,
            )

        decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

        if self.pos.active:
            if decision.action == "EXIT":
                self.exit_position(decision.exit_reason)
            return

        if decision.signal_triggered:
            self.signal_count += 1

        if decision.action == "ENTER_LONG":
            if self.enter_position("LONG", decision.entry_underlying, decision.stop_underlying):
                self.entry_submit_count += 1
            return
        if decision.action == "ENTER_SHORT":
            if self.enter_position("SHORT", decision.entry_underlying, decision.stop_underlying):
                self.entry_submit_count += 1
            return


# =============================================================================
# HEIKIN ASHI STRATEGY WORKER (1-min source, ATM single-leg)
# =============================================================================
class HeikinAshiStrategyWorker(AtmSingleLegStrategyWorker):
    """
    Heikin Ashi strategy. Builds HA candles plus Bollinger Bands and uses
    the shared Heikin Ashi signal engine (which has latch state for
    band-touch + confirmation logic).
    """

    strategy_name = "HeikinAshi"
    timeframe = "1"
    poll_seconds = HEIKIN_POLL_SECONDS
    lots = HEIKIN_LOTS
    max_loss = HEIKIN_MAX_LOSS
    trading_start_hour = HEIKIN_TRADING_START_HOUR
    trading_start_minute = HEIKIN_TRADING_START_MINUTE
    square_off_hour = HEIKIN_SQUARE_OFF_HOUR
    square_off_minute = HEIKIN_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Heikin-Ashi worker and its signal engine."""
        super().__init__(store, stop_event, broker)
        self.signal_engine = HEIKIN_LOGIC.HeikinAshiSignalEngine()

    def minimum_strategy_rows(self) -> int:
        """Rows needed before a signal is evaluated: the Bollinger period plus two, at least 30."""
        return max(HEIKIN_BOLL_PERIOD + 2, 30)

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Turn the 1-minute candles into Heikin-Ashi candles with Bollinger Bands (base-class hook)."""
        return HEIKIN_LOGIC.build_heikin_ashi_with_bollinger(
            ohlc,
            boll_period=HEIKIN_BOLL_PERIOD,
            boll_std=HEIKIN_BOLL_STD,
        )

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Heikin Ashi can also REVERSE: exit current side and enter the
        opposite side on the same signal. After a successful entry we
        consume the engine's latch state so the same setup is not reused.
        """
        position_ctx = None
        if self.pos.active:
            position_ctx = HEIKIN_LOGIC.HeikinAshiPositionContext(direction=self.pos.direction)

        decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

        if decision.action == "ENTER_LONG":
            if self.enter_position("LONG", decision.entry_underlying):
                self.signal_engine.consume_long_setup()
            return
        if decision.action == "ENTER_SHORT":
            if self.enter_position("SHORT", decision.entry_underlying):
                self.signal_engine.consume_short_setup()
            return
        if decision.action == "REVERSE_TO_LONG":
            self.exit_position(decision.exit_reason or "REVERSAL_TO_LONG")
            # A live rejection/partial/unknown exit deliberately keeps ``pos``
            # active. Never layer the opposite entry onto that unresolved leg.
            if self.pos.active:
                return
            if self.enter_position("LONG", decision.entry_underlying):
                self.signal_engine.consume_long_setup()
            return
        if decision.action == "REVERSE_TO_SHORT":
            self.exit_position(decision.exit_reason or "REVERSAL_TO_SHORT")
            if self.pos.active:
                return
            if self.enter_position("SHORT", decision.entry_underlying):
                self.signal_engine.consume_short_setup()
            return


# =============================================================================
# PROFIT SHOOTER STRATEGY WORKER (1-min source, ATM single-leg)
# =============================================================================
class ProfitShooterStrategyWorker(AtmSingleLegStrategyWorker):
    """
    Profit Shooter pin-bar strategy. Reads 1-minute data from the shared
    store, locally resamples it into complete 5-minute candles (the method's
    native timeframe), then runs the SMA/ATR/pin-bar pipeline.

    What is unusual here:
    - The strategy is multi-stage. Once 1.5R is hit, the trade switches to
      EMA9 trailing mode. After that, a completed close beyond EMA9 only
      ARMS the exit; the actual exit happens at the next candle open.
    - That means we must persist trailing flags between loop cycles, and
      also remember the original target.
    """

    strategy_name = "ProfitShooter"
    timeframe = "1"
    poll_seconds = PROFIT_SHOOTER_POLL_SECONDS
    derived_timeframe_minutes = PROFIT_SHOOTER_DERIVED_TIMEFRAME_MINUTES
    lots = PROFIT_SHOOTER_LOTS
    max_loss = PROFIT_SHOOTER_MAX_LOSS
    trading_start_hour = PROFIT_SHOOTER_TRADING_START_HOUR
    trading_start_minute = PROFIT_SHOOTER_TRADING_START_MINUTE
    square_off_hour = PROFIT_SHOOTER_SQUARE_OFF_HOUR
    square_off_minute = PROFIT_SHOOTER_SQUARE_OFF_MINUTE
    # Profit Shooter refuses to open a new trade from a setup printed at
    # or after this time, because the daily square-off would close it
    # almost immediately. Built from env-driven hour/minute constants.
    last_setup_cutoff = dt_time(
        PROFIT_SHOOTER_LAST_SETUP_HOUR,
        PROFIT_SHOOTER_LAST_SETUP_MINUTE,
    )

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Profit Shooter worker: its stateful signal engine plus the signal, entry and
        exit counters that the end-of-day summary line reports.
        """
        super().__init__(store, stop_event, broker)
        self.signal_engine = PROFIT_SHOOTER_LOGIC.ProfitShooterSignalEngine(PROFIT_SHOOTER_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Count the exit for the end-of-day summary line (base-class hook)."""
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
        """Rows needed before a candle is evaluated. With a trade open one candle is enough to
        manage the hard stop; while flat the full warm-up (``PROFIT_SHOOTER_MIN_BARS``) is required.
        """
        # A restored/open trade needs only the latest candle for hard-stop
        # handling.  The full warm-up remains mandatory while flat.
        return 1 if self.pos.active else PROFIT_SHOOTER_MIN_BARS

    def minimum_source_rows(self) -> int:
        """Do not let source-history warm-up suppress an existing hard stop."""

        return 1 if self.pos.active else MIN_BARS

    def _compute_entry_sizing(
        self,
        entry_underlying: float,
        stop_underlying: float,
        lot_size: int,
    ) -> SizingDecision:
        """Return Profit Shooter's hard-budget sizing decision."""

        decision = SizingDecision.from_risk_budget(
            entry=entry_underlying,
            stop=stop_underlying,
            lot_size=lot_size,
            budget=PROFIT_SHOOTER_RISK_BUDGET,
            max_lots=PROFIT_SHOOTER_MAX_LOTS,
        )
        self.log.info(
            "Profit Shooter dynamic sizing: risk_points=%.2f | lot_size=%s | "
            "risk_budget=%.2f max_lots=%s -> accepted=%s lots=%s qty=%s.",
            decision.risk_points,
            lot_size,
            PROFIT_SHOOTER_RISK_BUDGET,
            PROFIT_SHOOTER_MAX_LOTS,
            decision.accepted,
            decision.lots,
            decision.quantity,
        )
        return decision

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """
        Resample shared 1-minute OHLC into complete 5-minute candles, then
        attach the Profit Shooter indicator columns.
        """
        ohlc_5m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        return PROFIT_SHOOTER_LOGIC.build_profit_shooter_with_indicators(ohlc_5m, PROFIT_SHOOTER_STRATEGY_CONFIG)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """Act on the newest candle (base-class hook).

        With a trade open, the engine's decision first updates the target and trailing-stop
        state (even a HOLD can change them) and may then exit. While flat, a LONG or SHORT setup
        is entered only up to the last-setup cutoff; later setups are logged and skipped.
        """
        latest_candle_time = pd.to_datetime(strategy_frame.iloc[-1]["timestamp"]).time()

        position_ctx = None
        if self.pos.active:
            position_ctx = PROFIT_SHOOTER_LOGIC.ProfitShooterPositionContext(
                direction=self.pos.direction,
                entry_underlying=self.pos.entry_underlying,
                stop_underlying=self.pos.stop_underlying,
                target_underlying=self.pos.target_underlying,
                trailing_active=self.pos.trailing_active,
                pending_trailing_exit=self.pos.pending_trailing_exit,
            )

        decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

        if self.pos.active:
            # Even a HOLD decision can change trailing-mode state, so we
            # always persist the returned flags before checking exits.
            if float(decision.target_underlying) > 0:
                self.pos.target_underlying = float(decision.target_underlying)
            self.pos.trailing_active = bool(decision.trailing_active)
            self.pos.pending_trailing_exit = bool(decision.pending_trailing_exit)

            if decision.action == "EXIT":
                self.exit_position(decision.exit_reason or "SIGNAL_EXIT")
            return

        if decision.signal_triggered:
            self.signal_count += 1

        if latest_candle_time > self.last_setup_cutoff:
            if decision.action in ("ENTER_LONG", "ENTER_SHORT"):
                self.log.info(
                    "Last setup cutoff passed (%s). Skipping fresh %s entry on candle %s.",
                    self.last_setup_cutoff.strftime("%H:%M"),
                    "LONG" if decision.action == "ENTER_LONG" else "SHORT",
                    latest_candle_time.strftime("%H:%M"),
                )
            return

        if decision.action == "ENTER_LONG":
            if self.enter_position(
                "LONG",
                decision.entry_underlying,
                decision.stop_underlying,
                target_underlying=decision.target_underlying,
                trailing_active=decision.trailing_active,
                pending_trailing_exit=decision.pending_trailing_exit,
            ):
                self.entry_submit_count += 1
            return
        if decision.action == "ENTER_SHORT":
            if self.enter_position(
                "SHORT",
                decision.entry_underlying,
                decision.stop_underlying,
                target_underlying=decision.target_underlying,
                trailing_active=decision.trailing_active,
                pending_trailing_exit=decision.pending_trailing_exit,
            ):
                self.entry_submit_count += 1
            return


# =============================================================================
# NEXT-OPEN ATM STRATEGY BASE
# =============================================================================
class NextOpenAtmStrategyWorker(AtmSingleLegStrategyWorker):
    """Queue completed-bar setups for the immediately following bar open."""

    derived_timeframe_minutes = 5

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ) -> None:
        """Start with no queued setup. A setup found on a completed candle is held here and
        entered at the NEXT candle's open.
        """
        super().__init__(store, stop_event, broker)
        self._pending_next_open: PendingNextOpenEntry | None = None

    @staticmethod
    def _market_datetime(value) -> datetime | None:
        """Normalize a pandas/native timestamp without inventing a timezone."""

        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            return None
        if isinstance(parsed, pd.Timestamp):
            return parsed.to_pydatetime()
        return parsed if isinstance(parsed, datetime) else None

    def _queue_next_open_decision(self, direction: str, decision) -> bool:
        """Store a validated one-bar intent when the engine says NEXT_OPEN."""

        debug = decision.debug if isinstance(decision.debug, dict) else {}
        if str(debug.get("entry_timing", "")).upper().strip() != "NEXT_OPEN":
            return False
        signal_at = self._market_datetime(debug.get("timestamp"))
        if signal_at is None:
            self.log.error(
                "%s NEXT_OPEN setup rejected: signal timestamp was invalid.",
                self.strategy_name,
            )
            return True
        try:
            pending = PendingNextOpenEntry.from_setup(
                direction=direction,
                signal_at=signal_at,
                entry=decision.entry_underlying,
                stop=decision.stop_underlying,
                target=decision.target_underlying,
                timeframe_minutes=self.derived_timeframe_minutes,
            )
        except ValueError as exc:
            self.log.error(
                "%s NEXT_OPEN setup rejected before queueing: %s",
                self.strategy_name,
                exc,
            )
            return True
        self._pending_next_open = pending
        self.log.info(
            "%s NEXT_OPEN queued | direction=%s signal=%s expected=%s expires=%s.",
            self.strategy_name,
            pending.direction,
            pending.signal_at,
            pending.expected_open_at,
            pending.expires_at,
        )
        return True

    def process_pending_entry(self, ohlc: pd.DataFrame) -> bool:
        """Execute a queued setup from the exact observed next-bar open."""

        pending = self._pending_next_open
        if pending is None:
            return False
        if self.pos.active:
            self._pending_next_open = None
            return False
        if ohlc is None or ohlc.empty or not {"timestamp", "open"}.issubset(ohlc.columns):
            return False

        frame = ohlc[["timestamp", "open"]].copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.dropna(subset=["timestamp"])
        if frame.empty:
            return False
        latest_at = self._market_datetime(frame["timestamp"].max())
        if latest_at is None:
            return False
        if pending.expired_as_of(latest_at):
            self.log.warning(
                "%s NEXT_OPEN expired without entry | expected=%s latest=%s.",
                self.strategy_name,
                pending.expected_open_at,
                latest_at,
            )
            self._pending_next_open = None
            return True

        expected = pd.Timestamp(pending.expected_open_at)
        observed_rows = frame[frame["timestamp"] == expected]
        if observed_rows.empty:
            return False
        observed_at = self._market_datetime(observed_rows.iloc[-1]["timestamp"])
        if observed_at is None:
            return True
        rebased = pending.rebase_at_open(
            observed_at=observed_at,
            observed_entry=observed_rows.iloc[-1]["open"],
        )
        if rebased is None:
            self.log.error(
                "%s NEXT_OPEN observed row was invalid; intent remains queued until %s.",
                self.strategy_name,
                pending.expires_at,
            )
            return True

        entered = self.enter_position(
            rebased.direction,
            rebased.entry,
            rebased.stop,
            target_underlying=rebased.target,
        )
        if entered:
            self.entry_submit_count += 1
            self._pending_next_open = None
        return True


# =============================================================================
# GOLDMINE STRATEGY WORKER (1-min source, locally resampled to 5-min)
# =============================================================================
class GoldmineStrategyWorker(NextOpenAtmStrategyWorker):
    """
    Goldmine strategy. Reads 1-minute data from the shared store, locally
    resamples it into complete 5-minute candles, then runs the SMA20/SMA200
    trend + pullback + engulfing pipeline.

    Specifics:
    - Profit-Shooter-style dynamic sizing: each entry is sized so the
      worst-case underlying-points loss fits GOLDMINE_RISK_BUDGET.
    - Goldmine has a TIME exit. `GoldminePositionContext.bars_in_trade` is
      incremented once per completed 5-min candle so the engine can emit a
      TIME_EXIT after `max_bars_in_trade` bars. The resampler drops partial
      bars, so each `process_strategy_frame` call is exactly one new candle.
    """

    strategy_name = "Goldmine"
    timeframe = "1"
    poll_seconds = GOLDMINE_POLL_SECONDS
    lots = GOLDMINE_LOTS
    max_loss = GOLDMINE_MAX_LOSS
    trading_start_hour = GOLDMINE_TRADING_START_HOUR
    trading_start_minute = GOLDMINE_TRADING_START_MINUTE
    square_off_hour = GOLDMINE_SQUARE_OFF_HOUR
    square_off_minute = GOLDMINE_SQUARE_OFF_MINUTE
    derived_timeframe_minutes = GOLDMINE_DERIVED_TIMEFRAME_MINUTES

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Goldmine worker: its stateful signal engine plus the signal, entry and
        exit counters that the end-of-day summary line reports.
        """
        super().__init__(store, stop_event, broker)
        self.signal_engine = GOLDMINE_LOGIC.GoldmineSignalEngine(GOLDMINE_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Count the exit for the end-of-day summary line (base-class hook)."""
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
        """Rows needed before a signal is evaluated; the engine reports its own SMA200 warm-up."""
        # Goldmine needs SMA200 warm-up; the engine reports its own minimum.
        return self.signal_engine.minimum_history_bars()

    def _compute_entry_sizing(
        self,
        entry_underlying: float,
        stop_underlying: float,
        lot_size: int,
    ) -> SizingDecision:
        """Return Goldmine's hard-budget sizing decision."""

        decision = SizingDecision.from_risk_budget(
            entry=entry_underlying,
            stop=stop_underlying,
            lot_size=lot_size,
            budget=GOLDMINE_RISK_BUDGET,
            max_lots=GOLDMINE_MAX_LOTS,
        )
        self.log.info(
            "Goldmine dynamic sizing: risk_points=%.2f | lot_size=%s | "
            "risk_budget=%.2f max_lots=%s -> accepted=%s lots=%s qty=%s.",
            decision.risk_points,
            lot_size,
            GOLDMINE_RISK_BUDGET,
            GOLDMINE_MAX_LOTS,
            decision.accepted,
            decision.lots,
            decision.quantity,
        )
        return decision

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Resample 1-min OHLC into complete 5-min candles, then attach Goldmine indicators."""
        ohlc_5m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        return GOLDMINE_LOGIC.build_goldmine_with_indicators(ohlc_5m, GOLDMINE_STRATEGY_CONFIG)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Interpret the latest completed 5-min candle.

        Flow:
        1. In a trade -> bump the bars-in-trade counter (one new closed candle
           per call), build a position context, and honor only exits.
        2. Flat -> count signal triggers and submit fresh entries.
        """
        position_ctx = None
        if self.pos.active:
            # One process call == one new closed 5-min candle (partial bars are
            # dropped by the resampler), so a single increment mirrors the
            # backtest generator's per-candle bars_in_trade bump.
            self.pos.bars_in_trade += 1
            position_ctx = GOLDMINE_LOGIC.GoldminePositionContext(
                direction=self.pos.direction,
                entry_underlying=self.pos.entry_underlying,
                stop_underlying=self.pos.stop_underlying,
                target_underlying=self.pos.target_underlying,
                bars_in_trade=self.pos.bars_in_trade,
            )

        decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

        if self.pos.active:
            if decision.action == "EXIT":
                self.exit_position(decision.exit_reason or "SIGNAL_EXIT")
            return

        if decision.signal_triggered:
            self.signal_count += 1

        if decision.action == "ENTER_LONG":
            if self._queue_next_open_decision("LONG", decision):
                return
            if self.enter_position(
                "LONG",
                decision.entry_underlying,
                decision.stop_underlying,
                target_underlying=decision.target_underlying,
            ):
                self.entry_submit_count += 1
            return
        if decision.action == "ENTER_SHORT":
            if self._queue_next_open_decision("SHORT", decision):
                return
            if self.enter_position(
                "SHORT",
                decision.entry_underlying,
                decision.stop_underlying,
                target_underlying=decision.target_underlying,
            ):
                self.entry_submit_count += 1
            return


# =============================================================================
# MONEY MACHINE STRATEGY WORKER (1-min source, locally resampled to 5-min)
# =============================================================================
class MoneyMachineStrategyWorker(NextOpenAtmStrategyWorker):
    """
    Money Machine strategy. Reads 1-minute data from the shared store, locally
    resamples it into complete 5-minute candles, then runs the SMA20/SMA200
    trend + compression + Marubozu-breakout pipeline.

    Specifics:
    - Profit-Shooter-style dynamic sizing off MONEY_MACHINE_RISK_BUDGET.
    - No time exit: the engine manages stop/target only, so the position
      context is just direction + entry/stop/target.
    """

    strategy_name = "MoneyMachine"
    timeframe = "1"
    poll_seconds = MONEY_MACHINE_POLL_SECONDS
    lots = MONEY_MACHINE_LOTS
    max_loss = MONEY_MACHINE_MAX_LOSS
    trading_start_hour = MONEY_MACHINE_TRADING_START_HOUR
    trading_start_minute = MONEY_MACHINE_TRADING_START_MINUTE
    square_off_hour = MONEY_MACHINE_SQUARE_OFF_HOUR
    square_off_minute = MONEY_MACHINE_SQUARE_OFF_MINUTE
    derived_timeframe_minutes = MONEY_MACHINE_DERIVED_TIMEFRAME_MINUTES

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Money Machine worker: its stateful signal engine plus the signal, entry and
        exit counters that the end-of-day summary line reports.
        """
        super().__init__(store, stop_event, broker)
        self.signal_engine = MONEY_MACHINE_LOGIC.MoneyMachineSignalEngine(MONEY_MACHINE_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Count the exit for the end-of-day summary line (base-class hook)."""
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
        """Rows needed before a signal is evaluated; the engine reports its own SMA200 warm-up."""
        # Money Machine needs SMA200 warm-up; the engine reports its own minimum.
        return self.signal_engine.minimum_history_bars()

    def _compute_entry_sizing(
        self,
        entry_underlying: float,
        stop_underlying: float,
        lot_size: int,
    ) -> SizingDecision:
        """Return Money Machine's hard-budget sizing decision."""

        decision = SizingDecision.from_risk_budget(
            entry=entry_underlying,
            stop=stop_underlying,
            lot_size=lot_size,
            budget=MONEY_MACHINE_RISK_BUDGET,
            max_lots=MONEY_MACHINE_MAX_LOTS,
        )
        self.log.info(
            "Money Machine dynamic sizing: risk_points=%.2f | lot_size=%s | "
            "risk_budget=%.2f max_lots=%s -> accepted=%s lots=%s qty=%s.",
            decision.risk_points,
            lot_size,
            MONEY_MACHINE_RISK_BUDGET,
            MONEY_MACHINE_MAX_LOTS,
            decision.accepted,
            decision.lots,
            decision.quantity,
        )
        return decision

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Resample 1-min OHLC into complete 5-min candles, then attach Money Machine indicators."""
        ohlc_5m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        return MONEY_MACHINE_LOGIC.build_money_machine_with_indicators(ohlc_5m, MONEY_MACHINE_STRATEGY_CONFIG)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Interpret the latest completed 5-min candle.

        Flow:
        1. In a trade -> build a position context and honor only stop/target exits.
        2. Flat -> count signal triggers and submit fresh entries.
        """
        position_ctx = None
        if self.pos.active:
            position_ctx = MONEY_MACHINE_LOGIC.MoneyMachinePositionContext(
                direction=self.pos.direction,
                entry_underlying=self.pos.entry_underlying,
                stop_underlying=self.pos.stop_underlying,
                target_underlying=self.pos.target_underlying,
            )

        decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

        if self.pos.active:
            if decision.action == "EXIT":
                self.exit_position(decision.exit_reason or "SIGNAL_EXIT")
            return

        if decision.signal_triggered:
            self.signal_count += 1

        if decision.action == "ENTER_LONG":
            if self._queue_next_open_decision("LONG", decision):
                return
            if self.enter_position(
                "LONG",
                decision.entry_underlying,
                decision.stop_underlying,
                target_underlying=decision.target_underlying,
            ):
                self.entry_submit_count += 1
            return
        if decision.action == "ENTER_SHORT":
            if self._queue_next_open_decision("SHORT", decision):
                return
            if self.enter_position(
                "SHORT",
                decision.entry_underlying,
                decision.stop_underlying,
                target_underlying=decision.target_underlying,
            ):
                self.entry_submit_count += 1
            return


# =============================================================================
# OPENING STRIKE PCR VWAP ATR WORKER (5-min, ATM single-leg)
# =============================================================================
class OpeningStrikePCRVWAPATRWorker(AtmSingleLegStrategyWorker):
    """
    Opening Strike PCR / VWAP / ATR strategy on a 5-minute derived series.

    PLAIN-ENGLISH WALKTHROUGH (for first-time readers)
    ---------------------------------------------------
    What this strategy is trying to do, conceptually:

    1. Right after the market opens, this worker remembers ONE special
       strike: the NIFTY ATM strike based on the day's opening price. That
       single strike is called the "opening strike" and is FIXED for the
       rest of the day. Every PCR (Put/Call ratio) calculation downstream
       uses a small window of strikes centred on this anchor.

    2. The worker watches the option-chain OPEN-INTEREST (OI) "change"
       around that opening strike. OI change is just "how much new OI got
       added today" -- put OI growing fast means option WRITERS believe
       NIFTY won't fall (bullish), call OI growing fast means writers
       believe NIFTY won't rise (bearish).

    3. On every closed 5-minute candle, ask the signal engine: "Given the
       current OI flow + this candle's VWAP/ATR/price action, do we want
       to BUY_CALL, BUY_PUT, or do nothing?". The engine combines PCR,
       candle colour, VWAP position, and (optionally) RSI to answer.

    4. On a BUY_CALL signal: buy the ATM Call option. On BUY_PUT: buy the
       ATM Put. We always BUY (never sell) options here, so the worst-case
       loss per trade is bounded at the premium paid.

    5. Manage the trade with a "ratcheting" stop loss applied on the
       OPTION'S PREMIUM (NOT on NIFTY spot):
         * initial SL = entry_premium - 20 points
         * once the option moves +2R in our favour (where 1R = 20 pts),
           ratchet SL up to entry + 1R (locks in 1R profit).
         * at +3R reward, ratchet to entry + 2R, and so on.
       The "high-water" rule means SL only moves UP, never back down.

    6. At 15:15 IST sharp the worker force-closes any running trade and
       stops for the day. This happens whether or not a signal ever fired
       -- the daily session cutoff is unconditional. See "SQUARE-OFF
       SAFETY NET" below for details.

    WHY THIS WORKER IS A LITTLE DIFFERENT FROM THE OTHER ATM WORKERS
    ----------------------------------------------------------------
    Renko / EMA / HeikinAshi / ProfitShooter look at NIFTY OHLC only.
    THIS worker ALSO needs live option-chain data, because the PCR signal
    is what the engine actually keys off. So we:

    - Call `broker.fetch_option_chain` every ~30 seconds (rate-limited so
      we never exceed DhanHQ's per-second budget for that endpoint).
    - Snapshot OI per strike on the FIRST successful fetch of the session
      and treat that as our "baseline". Every later fetch computes the
      OI CHANGE as `current_oi - baseline_oi`. This is the intraday
      definition of OI change (today's flow only), which is the same view
      that opening-range / PCR traders watch in Sensibull, Opstra, etc.
    - The exit rule is on OPTION premium, not on NIFTY spot. We pass
      `stop_underlying=0.0` to the parent's `enter_position` (the parent
      records this for audit only; it does not enforce it) and run our
      own premium-based ratchet inside `_check_premium_trailing_sl_and_exit`.

    SQUARE-OFF SAFETY NET (READ THIS IF YOU ARE WORRIED ABOUT 15:15)
    ----------------------------------------------------------------
    Three different time-based guards work together to make sure we are
    flat by the end of the session no matter what state the worker is in:

    1. `square_off_hour` / `square_off_minute` (= 15:15 by default).
       The BasePaperStrategyWorker's main `run()` loop checks
       `is_after_time(self.square_off_hour, self.square_off_minute)` on
       EVERY single poll iteration against an explicit Asia/Kolkata clock.
       The moment we cross the cutoff, `handle_square_off_and_stop()`
       blocks new entries and repeatedly calls `exit_position("TIME_CUTOFF")`
       on a 1/2/5-second capped retry cadence. The thread reaches STOPPED
       only after its local position and every quantity-bearing ledger leg
       are broker-confirmed flat; the summary is logged after that proof.
       Every scenario is covered:
         - In a trade at 15:15 -> the trade is exited at TIME_CUTOFF.
         - Flat at 15:15 with no signal having fired all day -> the worker
           still reaches FLAT/STOPPED without unnecessary broker orders.
         - Flat at 15:15 but holding a "we already entered once" flag on
           the signal engine -> same as above, the thread exits.

    2. `last_setup_cutoff` (= 15:00 by default). This is SOFTER than the
       hard 15:15 stop. After this time we refuse to OPEN a fresh trade,
       because a 5-min strategy with only 15 minutes of runway is very
       unlikely to make a clean R move before the hard cutoff kicks in.
       Trades already open keep running and follow the trailing SL.

    3. `max_loss` (=Rs.5500 by default). Independent of clock time. If
       realized + open PnL ever dips below `-max_loss` the base loop
       enters the same retrying flatten lifecycle. A non-positive max loss
       may still disable paper-mode risk checks, but fail-closed startup keeps
       that strategy out of LIVE mode.

    EDITABLE KNOBS (all live in `.env` under "OPENING_STRIKE_*")
    -----------------------------------------------------------
    Every numeric / boolean parameter the strategy uses -- sizing, the
    trading window, PCR thresholds, ATR/RSI periods, the SL points, the
    derived timeframe, the option-chain refresh budget -- is loaded via
    `_env_*` calls in `trading_runtime/config.py`. So you never need to edit
    this class to tune behaviour; just change the corresponding key in
    `Multithreading/dependencies/.env` and restart the runner.
    """

    # --- Class-level attributes -------------------------------------------
    # These are read by the BasePaperStrategyWorker run loop. They have to
    # be class attributes (not instance attributes) because the base class
    # accesses them via `self.poll_seconds` etc. before any instance
    # initialization can race with the supervisor thread.

    # Short label used in log lines like "OpeningStrike ENTRY LONG | ..."
    # and in the thread name. Keep it short and unique across all workers.
    strategy_name = "OpeningStrike"

    # The shared central fetcher publishes only one timeframe ("1" min).
    # Workers that need a higher timeframe (this one needs 5-min) resample
    # locally in `build_strategy_frame`. So this stays "1" for ALL workers.
    timeframe = "1"

    # How often the run loop wakes up to check things. The strategy fires
    # only on closed 5-min candles, so 10 seconds is plenty -- it lets us
    # react to a fresh candle within 10s of its close without burning the
    # broker's API rate-limit on the option-chain endpoint.
    poll_seconds = OPENING_STRIKE_POLL_SECONDS

    # Number of NIFTY option lots to BUY per entry. 1 lot = 75 units of
    # NIFTY today (per the NSE schedule). The instrument master CSV is the
    # source of truth for the current lot size.
    lots = OPENING_STRIKE_LOTS

    # Daily INR drawdown cap. Once realized+open PnL <= -max_loss, the run
    # loop closes the trade and stops the worker for the day. Set to 0 in
    # .env to disable this safety net entirely (not recommended live).
    max_loss = OPENING_STRIKE_MAX_LOSS

    # Trading WINDOW. The base class refuses to even evaluate signals
    # before `(trading_start_hour, trading_start_minute)`. 09:25 gives the
    # opening 10 minutes of volatility time to settle AND ensures at least
    # one full 5-min candle has closed before we look at anything.
    trading_start_hour = OPENING_STRIKE_TRADING_START_HOUR
    trading_start_minute = OPENING_STRIKE_TRADING_START_MINUTE

    # Hard cutoff. At THIS wall-clock time the base class force-closes any
    # open option leg and stops the worker (see "SQUARE-OFF SAFETY NET"
    # in the class docstring). 15:15 matches every other option-buying
    # worker in this runner (Renko, EMA, HeikinAshi, ProfitShooter).
    square_off_hour = OPENING_STRIKE_SQUARE_OFF_HOUR
    square_off_minute = OPENING_STRIKE_SQUARE_OFF_MINUTE

    # Minutes per derived candle. 1-min source bars get resampled into
    # 5-min bars in `build_strategy_frame`. Change in .env if you want a
    # 1-min or 3-min variant.
    derived_timeframe_minutes = OPENING_STRIKE_DERIVED_TIMEFRAME_MINUTES

    # Soft cutoff: after this time we don't OPEN a new trade because the
    # 15:15 hard stop would close it almost immediately. Existing trades
    # keep running. `dt_time(h, m)` is Python's built-in time-of-day type;
    # comparing it to `candle.time()` does the right thing.
    last_setup_cutoff = dt_time(
        OPENING_STRIKE_LAST_SETUP_HOUR,
        OPENING_STRIKE_LAST_SETUP_MINUTE,
    )

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the Opening Strike worker: its stateful signal engine, the summary counters, and
        the option-chain state (the session's open-interest baseline and refresh bookkeeping).
        """
        # Standard worker plumbing: shared data store, the supervisor's
        # stop-event for Ctrl+C handling, and the authenticated broker
        # client. The parent class hooks these into the run loop.
        super().__init__(store, stop_event, broker)

        # The signal engine is the brain that decides BUY_CALL/BUY_PUT/
        # NO_SIGNAL on each candle. It is STATEFUL -- it remembers the
        # opening strike from its first call and tracks whether it has
        # already fired today. We keep exactly ONE engine per worker.
        self.signal_engine = OPENING_STRIKE_LOGIC.NiftyOpeningStrikePCRVWAPATRSignalGenerator(
            OPENING_STRIKE_STRATEGY_CONFIG
        )

        # Three simple counters for the end-of-day summary line.
        # `signal_count` increments each time the engine returns a
        # genuine BUY signal (NO_SIGNAL responses don't count).
        # `entry_submit_count` only counts signals that we actually
        # managed to TURN INTO a paper entry (some signals fail at the
        # entry stage, e.g. if the ATM contract cannot be resolved).
        # `exit_count` increments whenever any exit fires (SL, trailing
        # SL, time cutoff, or max-loss).
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

        # --- Option-chain state ----------------------------------------
        # `self._oi_baseline` holds the OPEN-INTEREST value we saw on the
        # FIRST successful option-chain fetch of the session. Every later
        # fetch computes "today's OI change" as `current_oi - baseline`.
        # It stays empty until the first fetch lands, then is never
        # overwritten (so changes always reflect THIS session, not some
        # mid-session reset).
        # Shape: {strike_float: {"ce": ce_oi_float, "pe": pe_oi_float}}.
        self._oi_baseline: dict[float, dict[str, float]] = {}
        self._oi_baseline_captured_at: datetime | None = None

        # `self._last_option_chain_fetch_at` is a simple "remember the
        # last time we called the option_chain API" timestamp. Combined
        # with `_last_oi_change_frame` (the cached result), it lets us
        # avoid hammering the rate-limited endpoint when the run loop
        # ticks faster than OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS.
        self._last_option_chain_fetch_at: datetime | None = None
        self._last_oi_change_frame: pd.DataFrame | None = None

        # `self._high_water_R` tracks the BEST reward this trade has
        # touched so far, measured in "R units" (1R = OPENING_STRIKE_
        # INITIAL_SL_POINTS rupees of OPTION premium). The trailing-SL
        # ratchet uses this number, NOT the current live reward, so a
        # quick spike up to +2.4R locks in the 1R-locked-in tier even if
        # the price immediately pulls back. Reset to 0 in `after_exit`.
        self._high_water_R: float = 0.0

    # ------------------------------------------------------------------
    # Status / lifecycle
    # ------------------------------------------------------------------
    def summary_text(self) -> str:
        """
        One-line end-of-day report. Logged once at 15:15 (or whenever a
        max-loss / Ctrl+C cutoff fires). Format is identical to the other
        ATM workers so the log file is easy to grep across strategies.
        """
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """
        Hook called by the parent's `exit_position` AFTER PnL is realized
        and the option subscription is unregistered. Two jobs here:

        - Bump the exit counter (for the end-of-day summary).
        - Reset the trailing high-water mark so that IF the operator has
          turned on `OPENING_STRIKE_ALLOW_MULTIPLE_ENTRIES=1`, the NEXT
          trade starts with a fresh ratchet (otherwise it would carry
          over a stale "max reward seen" from the previous trade).
        """
        self.exit_count += 1
        self._high_water_R = 0.0

    def minimum_strategy_rows(self) -> int:
        """
        How many derived (5-min) candles must exist before the engine is
        allowed to evaluate. ATR-14 needs 14 candles, so we add a small
        buffer to avoid a "borderline NaN" first call. See the
        OPENING_STRIKE_MIN_BARS computation near the config block.
        """
        return OPENING_STRIKE_MIN_BARS

    # ------------------------------------------------------------------
    # Frame building (1m source -> 5m derived + session VWAP)
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """
        Turn the shared 1-min NIFTY snapshot into a 5-min DataFrame with
        a session VWAP column attached. The signal engine consumes the
        result on each `process_strategy_frame` call.

        WHY WE COMPUTE VWAP HERE INSTEAD OF READING IT FROM THE FETCHER:
        The central fetcher only publishes O/H/L/C (no volume column),
        because the NIFTY *index* itself reports zero volume on most
        data sources -- it is a synthetic level computed from constituent
        stocks, not a tradable instrument with order flow. The signal
        generator's VWAP check, however, only needs a "fair value" line
        to compare candle closes against, so we use the equal-weight
        proxy `cumulative mean of (H+L+C)/3 since session open`. When
        every bar carries equal volume this proxy IS mathematically the
        true VWAP, and it is the same fallback Indian-market index
        traders use when a real volume series isn't available.
        """
        # Step 1: resample 1-min source into derived (5-min) bars. The
        # helper keeps only COMPLETE bars -- i.e. a 5-min bar made of
        # exactly 5 underlying 1-min rows -- so we never evaluate on a
        # half-formed candle.
        ohlc_n = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        if ohlc_n.empty:
            return ohlc_n

        # Step 2: filter to today's session only. The central snapshot
        # spans the last several days (the lookback default is 7) so we
        # must drop yesterday's tail before we compute "since-open VWAP"
        # or read "today's opening price". Without this filter, the
        # opening strike would still anchor on the FIRST bar we ever
        # received, which could be from a previous day.
        today = datetime.now().date()
        ohlc_n = ohlc_n[pd.to_datetime(ohlc_n["timestamp"]).dt.date == today].reset_index(drop=True)
        if ohlc_n.empty:
            # Today's first 5-min bar has not closed yet -- the engine
            # will see an empty frame and skip; the run loop will retry.
            return ohlc_n

        # Step 3: compute the equal-weight session VWAP proxy. `expanding`
        # gives a running window that starts at row 0 and grows by one
        # row each step, so `expanding().mean()` is a cumulative average
        # from session open to "now".
        typical_price = (ohlc_n["high"] + ohlc_n["low"] + ohlc_n["close"]) / 3.0
        ohlc_n["vwap"] = typical_price.expanding().mean()
        return ohlc_n

    # ------------------------------------------------------------------
    # Option-chain OI capture
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_option_chain_for_oi(resp) -> dict:
        """
        Flatten DhanHQ's `/optionchain` response into one tidy dict keyed
        by strike. Output shape:

            {22000.0: {"ce_oi": 12345.0, "pe_oi": 67890.0}, ...}

        The DhanHQ wire format is verbose (`{"status": ..., "data":
        {"oc": {"22000.000000": {"ce": {...}, "pe": {...}}}}}`) and the
        SDK has historically shifted casing between minor releases. This
        parser is intentionally defensive: anything that doesn't look
        like a `dict` at each nesting level is skipped silently rather
        than raising, so a single malformed strike never poisons the
        whole evaluation.

        We DROP strikes where:
            - either CE or PE leg is missing entirely (a half-strike
              would skew the PCR sum), OR
            - both CE_OI and PE_OI are zero (typical of far-OTM strikes
              that have never traded -- they would carry pure noise).
        """
        # Guard against entirely malformed responses (network error,
        # empty body, non-dict payload). Returning `{}` lets callers
        # check truthiness instead of try/except'ing every call.
        if not isinstance(resp, dict):
            return {}

        # DhanHQ sets `status="success"` on a good response. Anything
        # else (e.g. "failure" / "error") means the API rejected us;
        # treat it like an empty payload.
        status = str(resp.get("status", "")).strip().lower()
        if status and status != "success":
            return {}

        payload = resp.get("data")
        if not isinstance(payload, dict):
            return {}

        # The strike map lives under the `oc` key (DhanHQ's shorthand
        # for "option chain"). We accept the all-caps variant too just
        # in case a future SDK update changes the casing.
        oc = payload.get("oc") or payload.get("OC") or {}
        if not isinstance(oc, dict):
            return {}

        out: dict[float, dict[str, float]] = {}
        for strike_str, leg_map in oc.items():
            # Each value in `oc` should itself be a dict {"ce": {...},
            # "pe": {...}}. Skip anything that isn't.
            if not isinstance(leg_map, dict):
                continue

            # Strikes are keyed as strings like "22000.000000". Convert
            # to float so we can do numeric comparisons elsewhere.
            try:
                strike = float(strike_str)
            except (TypeError, ValueError):
                continue

            # Pull CE OI then PE OI. We try a couple of casing variants
            # for each side -- some DhanHQ versions return "ce"/"pe",
            # some return "CE"/"PE", and occasionally "Ce"/"Pe".
            record: dict[str, float] = {}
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
                    # Side missing entirely -- can't compute PCR for this
                    # strike, so skip the side. The strike will be
                    # dropped by the "both sides required" check below.
                    continue
                # `_safe_float` returns a float on any input, defaulting
                # to 0.0 for None / empty / non-numeric values.
                record[f"{right_label}_oi"] = _safe_float(leg.get("oi"), 0.0)

            # Only keep strikes that have BOTH CE and PE OI reported,
            # and where at least one side has non-zero OI.
            if "ce_oi" in record and "pe_oi" in record and (record["ce_oi"] > 0 or record["pe_oi"] > 0):
                out[strike] = record
        return out

    def _build_option_chain_oi_change(self) -> pd.DataFrame | None:
        """
        Produce the per-strike OI-change DataFrame the signal engine
        expects. Columns:

            strike (int) | call_oi_change (float) | put_oi_change (float)

        The returned DataFrame is the engine's "OI flow snapshot": each
        row says "at this strike, today's call OI is up by X and put OI
        is up by Y since the session-open baseline". The engine sums
        these around the opening strike to get its PCR number.

        CACHING / RATE LIMITING:
        DhanHQ's option_chain endpoint is one of the tighter rate-limited
        APIs (~1 request/sec budget). We hold a cached copy and only
        re-fetch when more than OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS
        have elapsed since the last successful fetch. That way the run
        loop can poll quickly without blowing through the API budget.

        ERROR HANDLING:
        If the fetch fails (network error, rate limit, empty response),
        we return the LAST cached frame (which may be `None` if no fetch
        has ever succeeded). The caller treats `None`/empty as "skip
        this evaluation" and tries again on the next poll.
        """
        now = _ist_now()

        # If a cached frame is fresh enough, use it as-is to avoid
        # spending an API call.
        if (
            self._last_option_chain_fetch_at is not None
            and self._last_oi_change_frame is not None
            and (now - self._last_option_chain_fetch_at).total_seconds() < OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS
        ):
            return self._last_oi_change_frame

        # Step 1: resolve which expiry's chain to query. Same "next-next
        # weekly" rule as the other ATM workers -- this keeps the OI
        # flow we monitor aligned with the option we will eventually
        # BUY when a signal triggers.
        try:
            expiry = self.contract_resolver.get_target_expiry()
        except Exception as exc:
            self.log.warning("Option-chain fetch skipped: expiry resolution failed: %s", exc)
            return self._last_oi_change_frame

        # Step 2: call the broker for the option chain. Wrapped in
        # try/except so a transient network error never crashes the
        # worker -- we just log and let the next poll retry.
        try:
            resp = self.broker.fetch_option_chain(
                NIFTY_INDEX_SECURITY_ID,
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                expiry,
            )
        except Exception as exc:
            self.log.warning("Option-chain fetch raised: %s", exc)
            return self._last_oi_change_frame

        # Step 3: flatten the response into our tidy strike->OI map. If
        # the parser couldn't extract anything (pre-market, rate-limit
        # response, etc.), bail out and let the next poll retry.
        current_oi = self._parse_option_chain_for_oi(resp)
        if not current_oi:
            self.log.warning("Option-chain returned no usable strikes (rate-limited or pre-market?)")
            return self._last_oi_change_frame

        # Step 4: if this is the FIRST successful fetch of the day,
        # capture an OI baseline. This is the snapshot we will subtract
        # from every future fetch to get "today's OI change".
        if not self._oi_baseline:
            self._oi_baseline = {
                strike: {"ce": meta.get("ce_oi", 0.0), "pe": meta.get("pe_oi", 0.0)}
                for strike, meta in current_oi.items()
            }
            self._oi_baseline_captured_at = now
            self.log.info(
                "Captured intraday OI baseline for %d strikes at %s (expiry=%s).",
                len(self._oi_baseline),
                now.strftime("%H:%M:%S"),
                expiry.isoformat(),
            )

        # Step 5: walk every strike in the current snapshot and compute
        # "current OI minus baseline OI" for each side.
        rows = []
        for strike, meta in current_oi.items():
            baseline = self._oi_baseline.get(strike)
            if baseline is None:
                # This strike wasn't in the baseline (e.g. NSE listed a
                # new far-OTM strike mid-session). Treat its baseline as
                # equal to the current value so its first reported
                # "change" is zero rather than a huge spike that would
                # skew our PCR average.
                self._oi_baseline[strike] = {
                    "ce": meta.get("ce_oi", 0.0),
                    "pe": meta.get("pe_oi", 0.0),
                }
                baseline = self._oi_baseline[strike]
            rows.append(
                {
                    "strike": round(float(strike)),
                    "call_oi_change": float(meta.get("ce_oi", 0.0) - baseline.get("ce", 0.0)),
                    "put_oi_change": float(meta.get("pe_oi", 0.0) - baseline.get("pe", 0.0)),
                }
            )

        df = pd.DataFrame(rows)

        # Cache the result + fetch timestamp so the next call within
        # OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS uses this instead
        # of hitting the API again.
        self._last_option_chain_fetch_at = now
        self._last_oi_change_frame = df
        return df

    # ------------------------------------------------------------------
    # Trade management
    # ------------------------------------------------------------------
    def _check_premium_trailing_sl_and_exit(self) -> None:
        """
        Run the premium-based trailing-SL check ONCE. Called on every
        run-loop iteration while we hold an open option leg.

        THE LADDER (also published as `risk_metadata.rr_trailing_rule`
        by the signal generator, so the worker and the engine agree):

            "R" = OPENING_STRIKE_INITIAL_SL_POINTS rupees of option
                  PREMIUM. With the default 20, 1R = 20 INR.

            Reward state                 SL location
            ------------                 -----------
            best reward seen <  2R   ->  entry - 1R (initial loss tol)
            best reward seen >= 2R   ->  entry + 1R (locks in +1R)
            best reward seen >= 3R   ->  entry + 2R (locks in +2R)
            best reward seen >= 4R   ->  entry + 3R (locks in +3R)
            ...and so on for higher tiers.

        The "best reward seen" is `self._high_water_R`, a high-water
        mark that only ratchets UP. A quick spike up to +2.4R locks in
        the +1R tier even if the trade immediately pulls back to +0.5R
        -- the SL never relaxes back to the initial level.
        """
        # 1R in option-premium points. Pulled from the strategy config so
        # tuning it in .env (OPENING_STRIKE_INITIAL_SL_POINTS) is enough.
        R = float(OPENING_STRIKE_STRATEGY_CONFIG.initial_sl_points)
        if R <= 0:
            # Operator set the SL to 0 -- effectively disables the
            # premium-based stop. The time cutoff and max_loss are still
            # in play, so the trade is not unbounded.
            return

        # Look up the current option LTP. We pass `entry_trade_price` as
        # the fallback so a momentarily missing tick doesn't accidentally
        # trigger a "current_premium=0 looks like a crash" exit.
        current_premium = self._get_option_ltp(
            self.pos.option_exchange_segment,
            self.pos.option_security_id,
            fallback=self.pos.entry_trade_price,
        )
        if current_premium <= 0:
            # Truly bad tick (cache empty, direct fetch failed, fallback
            # was zero). Skip this poll; the next poll will likely have
            # a fresh tick.
            return

        # Express the current reward as a multiple of R. Positive means
        # we are in profit, negative means we are in drawdown.
        reward_R = (current_premium - self.pos.entry_trade_price) / R

        # Ratchet the high-water mark: it only goes UP, never down.
        if reward_R > self._high_water_R:
            self._high_water_R = reward_R

        # Decide which SL tier we are on based on the high-water mark.
        if self._high_water_R >= 2.0:
            # Trailing tier active. math.floor(2.4) = 2 -> SL at +1R.
            # math.floor(3.1) = 3 -> SL at +2R. And so on.
            tier_R = math.floor(self._high_water_R) - 1
            effective_sl = self.pos.entry_trade_price + tier_R * R
            sl_label = f"TRAILING_SL_{int(tier_R)}R"
        else:
            # Still in the initial-loss zone. SL stays at entry minus 1R.
            effective_sl = self.pos.entry_trade_price - R
            sl_label = "INITIAL_SL"

        # If the current premium has dropped to (or below) the SL, exit.
        # `exit_position` handles the SELL leg, PnL accounting, and the
        # post-exit hook (which resets `_high_water_R` to 0).
        if current_premium <= effective_sl:
            self.log.info(
                "%s hit | CurrentPremium=%.2f <= SL=%.2f | EntryPremium=%.2f | HighWaterR=%.2f",
                sl_label,
                current_premium,
                effective_sl,
                self.pos.entry_trade_price,
                self._high_water_R,
            )
            self.exit_position(sl_label)

    # ------------------------------------------------------------------
    # Strategy loop body
    # ------------------------------------------------------------------
    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Body of the main poll-iteration. Called by the BasePaperStrategy
        Worker.run() loop AFTER every per-iteration check has passed:
        max-loss not breached, BEFORE the 15:15 cutoff, AFTER the 09:25
        start, source data is fresh, derived frame is large enough, AND
        the latest derived candle changed since last time.

        Flow:
        - If we are already in a trade -> just check the premium
          trailing SL. The signal engine is single-shot per day, so we
          never re-enter on top of an existing position.
        - If we are flat and the engine has already fired today AND the
          operator has not enabled multi-entry mode -> bail before even
          touching the rate-limited option_chain endpoint.
        - If we are flat and past the 15:00 "last setup" cutoff -> bail
          (the 15:15 hard stop would close the trade almost immediately).
        - Otherwise: fetch the latest OI-change snapshot, hand it +
          today's candles + the day's opening price to the signal engine,
          and submit a CE/PE BUY paper order on BUY_CALL / BUY_PUT.
        """
        # ---- In a trade: only manage the trailing SL --------------------
        # While we hold an open option leg the entire job here is risk
        # management. The 15:15 force-close is handled OUTSIDE this
        # method by the base class's run() loop, so we don't have to
        # check the clock here.
        if self.pos.active:
            self._check_premium_trailing_sl_and_exit()
            return

        # ---- Fast-bail: engine already fired today ----------------------
        # The signal engine is stateful: once it returns BUY_CALL or
        # BUY_PUT, it stores that fact and returns NO_SIGNAL on every
        # subsequent call (unless `allow_multiple_entries=True`). We
        # mirror that check here so we don't waste a rate-limited
        # option_chain fetch on a request the engine would reject anyway.
        if not OPENING_STRIKE_STRATEGY_CONFIG.allow_multiple_entries and getattr(
            self.signal_engine, "_entry_signal_sent", False
        ):
            return

        # ---- Soft cutoff: no fresh entries after 15:00 ------------------
        # `latest_candle_time` is a Python `time` object (just HH:MM:SS,
        # no date). Comparing it against `dt_time(15, 0)` does the right
        # thing for the "is the latest candle from after 15:00?" check.
        latest_candle_time = pd.to_datetime(strategy_frame.iloc[-1]["timestamp"]).time()
        if latest_candle_time > self.last_setup_cutoff:
            return

        # ---- Build OI-change snapshot ---------------------------------
        # This is the rate-limited call (~ once every 30s). If it fails
        # or comes back empty we skip this iteration; the next poll will
        # try again.
        oi_change_df = self._build_option_chain_oi_change()
        if oi_change_df is None or oi_change_df.empty:
            return

        # ---- Tell the engine today's opening price --------------------
        # The first row of `strategy_frame` is today's first 5-min bar
        # (we filtered to today's session in `build_strategy_frame`), so
        # its `open` IS the day's opening price. The engine uses this to
        # fix the opening strike on its very first call of the day.
        opening_price = float(strategy_frame.iloc[0]["open"]) if not strategy_frame.empty else None

        # ---- Ask the engine for a decision ----------------------------
        decision = self.signal_engine.evaluate(
            strategy_frame,
            oi_change_df,
            opening_price=opening_price,
        )

        # Count signal-quality events for the end-of-day summary.
        if decision.signal_triggered:
            self.signal_count += 1

        # ---- Act on the decision --------------------------------------
        # The signal generator emits at most one of BUY_CALL / BUY_PUT /
        # NO_SIGNAL. For BUY_CALL we go LONG (buy ATM CE); for BUY_PUT
        # we go SHORT directionally (buy ATM PE). We never SELL options
        # in this worker, so the worst-case loss per trade is bounded
        # by the premium we paid -- the parent's `enter_position`
        # records `stop_underlying=0.0` because our SL is on premium,
        # not on NIFTY spot.
        if decision.action == "BUY_CALL":
            if self.enter_position("LONG", decision.entry_underlying):
                self.entry_submit_count += 1
                self.signal_engine.acknowledge_entry()
            return
        if decision.action == "BUY_PUT":
            if self.enter_position("SHORT", decision.entry_underlying):
                self.entry_submit_count += 1
                self.signal_engine.acknowledge_entry()
            return


# =============================================================================
# CPR STRATEGY WORKER (1-min source, resampled to 5-min, ATM single-leg)
# =============================================================================
class CPRStrategyWorker(AtmSingleLegStrategyWorker):
    """
    CPR (Central Pivot Range) strategy. Reads 1-minute data from the shared
    store and hands it straight to the CPR logic module, which internally
    resamples to complete 5-minute candles and attaches previous-day CPR
    levels plus EMA / VWAP / RSI / swing / zone / divergence columns.

    CPR runs three sub-algos (neutral-zone breakout + EMA20 retrace, sideways
    support/resistance zones, RSI divergence reversals) behind one
    `evaluate_candle` decision. Each LONG/SHORT signal is expressed as a BUY
    of the ATM CE/PE on the next-next expiry, exactly like the other directional
    ATM workers. Exits are driven by the engine when the latest 5-minute candle
    crosses the trade's stop or target, so the stop AND target are persisted on
    the position and fed back into the engine via the position context.
    """

    strategy_name = "CPR"
    timeframe = "1"
    poll_seconds = CPR_POLL_SECONDS
    lots = CPR_LOTS
    max_loss = CPR_MAX_LOSS
    trading_start_hour = CPR_TRADING_START_HOUR
    trading_start_minute = CPR_TRADING_START_MINUTE
    square_off_hour = CPR_SQUARE_OFF_HOUR
    square_off_minute = CPR_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the CPR worker: its stateful signal engine plus the signal, entry and
        exit counters that the end-of-day summary line reports.
        """
        super().__init__(store, stop_event, broker)
        self.signal_engine = CPR_LOGIC.CPRSignalEngine(CPR_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Count the exit for the end-of-day summary line (base-class hook)."""
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
        """Rows needed before a signal is evaluated: the engine's own warm-up, but never fewer
        than 40, so a single sparse session is never used.
        """
        # The engine needs indicator + swing warm-up AND a prior session for
        # the previous-day CPR levels. Its own minimum covers the indicators;
        # we floor it so we never run on a single sparse session.
        return max(self.signal_engine.minimum_history_bars(), 40)

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """
        Hand the shared 1-minute OHLC straight to the CPR builder. CPR's
        `prepare_cpr_ohlc_input` resamples 1-minute data into complete
        5-minute candles internally, so no local resample is needed here.
        """
        return CPR_LOGIC.build_cpr_with_indicators(ohlc, CPR_STRATEGY_CONFIG)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Interpret the latest CPR 5-minute candle.

        Flow:
        1. If currently in a trade, build a position context (with target) for
           the engine so it can detect stop/target hits on this candle.
        2. Ask the engine for one decision on the latest candle.
        3. In trade -> only honor exits on this candle.
        4. Flat -> count signal triggers and submit fresh entries, passing the
           stop AND target so the position carries them for later exit checks.
        """
        position_ctx = None
        if self.pos.active:
            position_ctx = CPR_LOGIC.CPRPositionContext(
                direction=self.pos.direction,
                entry_underlying=self.pos.entry_underlying,
                stop_underlying=self.pos.stop_underlying,
                target_underlying=self.pos.target_underlying,
            )

        decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

        if self.pos.active:
            if decision.action == "EXIT":
                self.exit_position(decision.exit_reason)
            return

        if decision.signal_triggered:
            self.signal_count += 1

        if decision.action == "ENTER_LONG":
            if self.enter_position(
                "LONG",
                decision.entry_underlying,
                decision.stop_underlying,
                decision.target_underlying,
            ):
                self.entry_submit_count += 1
            return
        if decision.action == "ENTER_SHORT":
            if self.enter_position(
                "SHORT",
                decision.entry_underlying,
                decision.stop_underlying,
                decision.target_underlying,
            ):
                self.entry_submit_count += 1
            return


# =============================================================================
# CPR ALGO 3 WORKER (multi-instrument: spot + ITM CE + ITM PE observation)
# =============================================================================
class CPRAlgo3StrategyWorker(AtmSingleLegStrategyWorker):
    """
    CPR Algo 3 ("CPR basic setup") — the multi-instrument CPR strategy.

    Unlike the single-chart CPR worker above, Algo 3 watches THREE charts at once:
    the NIFTY spot plus a ~ITM CE and a ~ITM PE of the CURRENT-week expiry. It only
    fires when VWAP and the CPR band line up across all three (with RSI/ARSI and the
    target read off the spot). See `cpr_algo3_signal_generator.py`.

    The two ITM options are OBSERVATION ONLY: a signal still BUYS the ATM CE/PE of
    the next-next expiry through the shared, battle-tested `enter_position` path, so
    Algo 3 trades exactly like the other directional ATM workers. The observation
    strikes are picked ONCE per session (fixed) so each option's VWAP/CPR/RSI stay
    continuous, and their 1-minute OHLC is fetched on demand from the broker.

    Exits: the generator is entry-only, so this worker drives its own exit by
    watching the spot close cross the stored target / stop (plus the base loop's
    max-loss and daily square-off).
    """

    strategy_name = "CPRAlgo3"
    timeframe = "1"
    poll_seconds = CPR_ALGO3_POLL_SECONDS
    lots = CPR_ALGO3_LOTS
    max_loss = CPR_ALGO3_MAX_LOSS
    trading_start_hour = CPR_ALGO3_TRADING_START_HOUR
    trading_start_minute = CPR_ALGO3_TRADING_START_MINUTE
    square_off_hour = CPR_ALGO3_SQUARE_OFF_HOUR
    square_off_minute = CPR_ALGO3_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the CPR Algo 3 worker. Its ITM CE / ITM PE observation legs (and their expiry)
        are picked once per session by ``_ensure_observation_strikes``; they are watched,
        never traded.
        """
        super().__init__(store, stop_event, broker)
        self.config = CPR_ALGO3_CONFIG
        # Observation legs, chosen once per session by `_ensure_observation_strikes`.
        self.itm_ce: dict | None = None
        self.itm_pe: dict | None = None
        self.observation_expiry: date | None = None
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        """One-line end-of-day summary: signal, entry and exit counts plus realized P&L (base-class hook)."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Count the exit for the end-of-day summary line (base-class hook)."""
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
        """5-minute rows needed before a signal is evaluated: enough for the indicator warm-up
        plus the previous session's CPR levels.
        """
        # 5-minute rows after the internal resample: enough for the indicator
        # warm-up AND a prior session for the previous-day CPR levels.
        return 40

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """
        Enrich the SPOT 1-minute frame with CPR levels / VWAP / RSI / ARSI.

        This drives the base loop's 5-minute signature gate (so we only act on a new
        spot candle) and gives the latest spot close for exit checks. The generator
        re-derives indicators on the raw frames itself, so `process_strategy_frame`
        passes RAW OHLC to it, not this enriched frame.
        """
        return CPR_LOGIC.build_cpr_with_indicators(ohlc, self.config.indicator_config)

    def _ensure_observation_strikes(self) -> bool:
        """Pick the ~ITM CE/PE of the current-week expiry once per session."""
        if self.itm_ce is not None and self.itm_pe is not None:
            return True
        spot = self._get_underlying_spot(fallback=0.0)
        if spot <= 0:
            return False
        atm = round(spot / ATM_STRIKE_STEP) * ATM_STRIKE_STEP
        ce_strike = atm - CPR_ALGO3_ITM_OFFSET  # CE is ITM at lower strikes
        pe_strike = atm + CPR_ALGO3_ITM_OFFSET  # PE is ITM at higher strikes
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
            ce = self.contract_resolver.get_option_for_strike(expiry, ce_strike, "CE")
            pe = self.contract_resolver.get_option_for_strike(expiry, pe_strike, "PE")
        except Exception as exc:
            self.log.warning("Algo3 observation-strike resolution failed: %s", exc)
            return False
        if not ce or not pe:
            self.log.warning(
                "Algo3 could not resolve observation legs (atm=%.0f, ce=%.0f, pe=%.0f); will retry.",
                atm,
                ce_strike,
                pe_strike,
            )
            return False
        self.itm_ce, self.itm_pe, self.observation_expiry = ce, pe, expiry
        self.log.info(
            "Algo3 observation legs fixed | Expiry=%s | CE=%s (%.0f) | PE=%s (%.0f)",
            expiry.isoformat(),
            ce["trading_symbol"],
            ce_strike,
            pe["trading_symbol"],
            pe_strike,
        )
        return True

    def _fetch_option_1m(self, contract: dict) -> pd.DataFrame:
        """1-minute OHLC for one option strike (same intraday API as the index)."""
        return self.broker.fetch_index_1m_ohlc(
            security_id=int(contract["security_id"]),
            exchange_segment=str(contract["exchange_segment"]),
            instrument_type=OPTION_INSTRUMENT_TYPE,
        )

    def _check_spot_target_stop_and_exit(self, spot_close: float) -> None:
        """Exit the open trade when the spot close crosses the stored target/stop."""
        stop = self.pos.stop_underlying
        target = self.pos.target_underlying
        stop_ok = pd.notna(stop) and stop > 0
        target_ok = pd.notna(target) and target > 0
        reason = None
        if self.pos.direction == "LONG":
            if stop_ok and spot_close <= stop:
                reason = "ALGO3_STOP"
            elif target_ok and spot_close >= target:
                reason = "ALGO3_TARGET"
        else:  # SHORT
            if stop_ok and spot_close >= stop:
                reason = "ALGO3_STOP"
            elif target_ok and spot_close <= target:
                reason = "ALGO3_TARGET"
        if reason:
            self.exit_position(reason)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Once per new 5-minute spot candle:
        - ensure the observation legs are chosen (retry until resolvable),
        - if in a trade, only check the spot target/stop exit,
        - if flat, fetch the two option OHLC series, ask Algo 3 for a decision on the
          latest aligned candle, and BUY the ATM CE/PE (next-next expiry) on a signal.
        """
        if not self._ensure_observation_strikes():
            return

        if self.pos.active:
            self._check_spot_target_stop_and_exit(float(strategy_frame.iloc[-1]["close"]))
            return

        # _ensure_observation_strikes() above returns False unless BOTH legs
        # resolved, so this cannot fire; restating it lets the fetches below be
        # checked, and it skips the poll exactly as the other "not ready" paths
        # do rather than raising inside the fetch.
        ce_meta, pe_meta = self.itm_ce, self.itm_pe
        if ce_meta is None or pe_meta is None:
            return
        try:
            ce_ohlc = self._fetch_option_1m(ce_meta)
            pe_ohlc = self._fetch_option_1m(pe_meta)
        except Exception as exc:
            self.log.warning("Algo3 observation OHLC fetch failed: %s", exc)
            return
        if ce_ohlc is None or ce_ohlc.empty or pe_ohlc is None or pe_ohlc.empty:
            return

        spot_snapshot = self.store.get(self.timeframe)
        if spot_snapshot is None or spot_snapshot.frame.empty:
            return

        decision = CPR_ALGO3_LOGIC.get_latest_nifty_cpr_algo3_signal(
            spot_snapshot.frame, ce_ohlc, pe_ohlc, config=self.config
        )
        if decision.signal_triggered:
            self.signal_count += 1
        if decision.action in ("ENTER_LONG", "ENTER_SHORT"):
            direction = "LONG" if decision.action == "ENTER_LONG" else "SHORT"
            if self.enter_position(
                direction, decision.entry_underlying, decision.stop_underlying, decision.target_underlying
            ):
                self.entry_submit_count += 1


# =============================================================================
# CPR ALGO 4 WORKER (deterministic "Intraday SRSI VWAP" playbook)
# =============================================================================
@dataclass
class CPRAlgo4TradeState:
    """Algo 4's memory for one open trade, kept beside the generic position.

    :class:`PaperPosition` stays authoritative for the locked option contract,
    the primary quantity, the primary fill and the broker ledger. This sidecar
    holds the engine's spot-price ``plan`` (stop, milestones, targets, trail
    stage) plus the optional one-time R1 add. A live add keeps its own
    :class:`LiveLegState` so partial or unknown exposure is reconciled rather
    than invented as a paper fill -- the same model as the CPR AI worker, copied
    here so the two strategies can evolve independently.
    """

    # CPR_ALGO4_LOGIC.CPRAlgo4TradePlan (the module is loaded dynamically).
    plan: Any
    initial_filled_quantity: int
    primary_entry_trade_price: float = 0.0
    add_quantity: int = 0
    add_entry_trade_price: float = 0.0
    add_entry_price_quality: str = PRICE_QUALITY_UNKNOWN
    add_live_leg: LiveLegState | None = None

    @property
    def has_add(self) -> bool:
        """True once an add was booked OR a live add submission may have exposure."""

        return self.add_quantity > 0 or self.add_live_leg is not None


class CPRAlgo4StrategyWorker(AtmSingleLegStrategyWorker):
    """
    CPR Algo 4 -- the operator's "Intraday SRSI VWAP" playbook, fully mechanical.

    The 09:25 close against [MIN(S1, PDL), MAX(R1, PDH)] fixes the day type:
    SIDEWAYS days trade Stochastic RSI reversals with a confirmed-swing stop,
    TRENDING days trade VWAP pullbacks and flip direction on swing structure.
    All of that logic lives in the broker-free `CPRAlgo4Engine`
    (`cpr_algo4_signal_generator.py`), which the backtest drives identically.

    This worker only EXECUTES the engine's answers:
    - it feeds the engine EVERY completed 5-minute bar of today's session in
      order (replaying any it missed after a gap or a restart) but opens or adds
      exposure only on the NEWEST bar -- exits are honoured on any bar;
    - it checks the spot stop / target / R2-S2 level on EVERY poll, so a stop
      does not wait for the 5-minute close;
    - each signal BUYS the ATM CE (LONG) / PE (SHORT) of the next-next expiry
      through the shared `enter_position` path, like the rest of the ATM family;
    - the one R1 add and the two-leg exit started as a copy of the former CPR
      AI worker's mechanics (separate ledger leg, never retried on
      PARTIAL/UNKNOWN, local state kept until both legs are broker-confirmed
      flat). CPR AI's Trend-Day Rider has no add, so this is now the only copy.

    CPR Algo 4 coexists with CPR, CPR Algo 3 and CPR AI: separate position,
    separate live gate (`CPR_ALGO4_LIVE_TRADING`) and a separate Sheet row.
    """

    strategy_name = "CPRAlgo4"
    timeframe = "1"
    poll_seconds = CPR_ALGO4_POLL_SECONDS
    lots = CPR_ALGO4_LOTS
    max_loss = CPR_ALGO4_MAX_LOSS
    trading_start_hour = CPR_ALGO4_TRADING_START_HOUR
    trading_start_minute = CPR_ALGO4_TRADING_START_MINUTE
    square_off_hour = CPR_ALGO4_SQUARE_OFF_HOUR
    square_off_minute = CPR_ALGO4_SQUARE_OFF_MINUTE
    max_spread_pct = CPR_ALGO4_MAX_SPREAD_PCT
    min_liquidity_score = CPR_ALGO4_MIN_LIQUIDITY_SCORE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
        *,
        config: Any = None,
    ) -> None:
        """Create the CPR Algo 4 worker around its broker-free engine.

        ``config`` lets a test inject settings; production uses ``CPR_ALGO4_CONFIG``. A rejected
        ``.env`` configuration is logged here: paper falls back to the defaults and
        ``_live_config_errors`` refuses live.
        """
        super().__init__(store, stop_event, broker)
        self.config = config if config is not None else CPR_ALGO4_CONFIG
        self.engine = CPR_ALGO4_LOGIC.CPRAlgo4Engine(self.config)
        self._algo4_state: CPRAlgo4TradeState | None = None
        # Newest bar already fed to the engine, and the bar being fed right now.
        self._last_fed_ts: pd.Timestamp | None = None
        self._processing_bar_ts: pd.Timestamp | None = None
        # A one-shot exit (SRSI / structure / trail) whose live close did not
        # confirm flat is retried on every poll until the books are flat.
        self._pending_exit_reason: str | None = None
        self._logged_regime_session: date | None = None
        self._logged_trend_dir: str | None = None
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0
        self.scale_in_count = 0
        # The built 5-minute frame, reused until the completed minutes change
        # (see build_strategy_frame).
        self._frame_cache_key: tuple[int, pd.Timestamp] | None = None
        self._frame_cache: pd.DataFrame | None = None
        if CPR_ALGO4_CONFIG_ERROR:
            self.log.warning(
                "CPR Algo 4 .env configuration was rejected (%s); paper runs on "
                "the default settings and live trading is refused.",
                CPR_ALGO4_CONFIG_ERROR,
            )

    def summary_text(self) -> str:
        """One-line counters for the end-of-day summary."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Adds={self.scale_in_count} | Exits={self.exit_count} | "
            f"Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def minimum_strategy_rows(self) -> int:
        """Any non-empty frame may be inspected, because the engine fails closed by itself (no
        previous session, or no warmed Stochastic RSI, means no entry).
        """
        # The engine fails closed on its own (no previous session -> NO_TRADE,
        # no warmed Stochastic RSI -> no sideways entry), so any non-empty
        # frame may be inspected.
        return 1

    # ------------------------------------------------------------------
    # Completed 5-minute bars
    # ------------------------------------------------------------------
    @staticmethod
    def _completed_minutes_only(ohlc: pd.DataFrame, now: datetime) -> pd.DataFrame:
        """Drop the still-forming minute (stamped with the CURRENT minute).

        Candles carry their START minute, so at 09:59:30 the 09:59 row is still
        printing. Without this, the complete-bucket resampler would accept the
        09:55 bucket as finished during its fifth minute. The boundary is the
        shared `newest_completed_minute_timestamp` (the same rule the feed-health
        gate uses), so the two can never disagree about which minute is done.
        """

        if ohlc is None or ohlc.empty or "timestamp" not in ohlc.columns:
            return ohlc
        newest = newest_completed_minute_timestamp(ohlc, now=now)
        if newest is None:
            return ohlc.iloc[0:0]
        cutoff = pd.Timestamp(newest)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert(IST_TIMEZONE).tz_localize(None)
        stamps = pd.to_datetime(ohlc["timestamp"])
        if stamps.dt.tz is not None:
            stamps = stamps.dt.tz_convert(IST_TIMEZONE).dt.tz_localize(None)
        return ohlc.loc[(stamps <= cutoff).to_numpy()]

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """The completed 5-minute Algo 4 frame, rebuilt only when completed minutes change.

        The shared CPR builder takes ~0.7 s on a 7-day snapshot (it also runs
        Algo 1/2's zone, swing and divergence loops) and the run loop calls this
        on every 5-second poll. A new complete 5-minute bucket can only appear
        when a completed minute is added or a REST hole is filled, so the frame
        is cached on (row count, newest completed minute): at most one rebuild
        a minute instead of twelve.
        """

        completed = self._completed_minutes_only(ohlc, _ist_now())
        key: tuple[int, pd.Timestamp] | None = None
        if completed is not None and not completed.empty and "timestamp" in completed.columns:
            key = (len(completed), pd.Timestamp(pd.to_datetime(completed["timestamp"]).max()))
        if key is not None and key == self._frame_cache_key and self._frame_cache is not None:
            return self._frame_cache
        frame = CPR_ALGO4_LOGIC.build_cpr_algo4_frame(completed, self.config)
        self._frame_cache_key, self._frame_cache = key, frame
        return frame

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """Feed every not-yet-seen completed bar of today's session to the engine."""

        if strategy_frame is None or strategy_frame.empty:
            return
        stamps = pd.to_datetime(strategy_frame["timestamp"])
        session = stamps.iloc[-1].date()
        if self.engine.session_date != session:
            # First call, or a new trading day: replay today from its first bar.
            self._last_fed_ts = None
        keep = stamps.dt.date == session
        if self._last_fed_ts is not None:
            keep &= stamps > self._last_fed_ts
        rows = strategy_frame.loc[keep.to_numpy()].to_dict("records")
        for index, row in enumerate(rows):
            self._feed_bar(row, is_newest=index == len(rows) - 1)

    def _feed_bar(self, row: dict[Any, Any], *, is_newest: bool) -> None:
        """Hand one completed bar (and the open plan, if any) to the engine and act on it.

        `is_newest` is False for bars replayed after a gap or a restart; those
        may still close a position but never open or add one.
        """

        bar_ts = pd.Timestamp(row["timestamp"])
        state = self._algo4_state
        plan = state.plan if state is not None and self.pos.active else None
        self._processing_bar_ts = bar_ts
        try:
            decision = self.engine.on_bar(row, plan)
            self._last_fed_ts = bar_ts
            self._log_session_state()
            if plan is not None:
                # The engine ratchets trailing stops inside the plan; mirror the
                # authoritative stop onto the position for reporting surfaces.
                self.pos.stop_underlying = float(plan.current_stop)
            self._act_on_decision(decision, is_newest=is_newest)
        finally:
            self._processing_bar_ts = None

    def _log_session_state(self) -> None:
        """Log the day type once per session, and every later trend flip.

        Before the 09:25 bar decides the day type the engine has no regime and
        no trend yet (it resets at the first bar of a session), so nothing is
        logged then -- otherwise yesterday's direction would look like a flip.
        """

        engine = self.engine
        if engine.regime is not None and self._logged_regime_session != engine.session_date:
            self._logged_regime_session = engine.session_date
            self._logged_trend_dir = engine.trend_dir
            self.log.info(
                "CPR Algo 4 day type %s: %s (trend=%s)",
                engine.session_date,
                engine.regime,
                engine.trend_dir or "-",
            )
        elif engine.regime is not None and engine.trend_dir != self._logged_trend_dir:
            self.log.info(
                "CPR Algo 4 trend flipped %s -> %s (reversal sequence armed)",
                self._logged_trend_dir,
                engine.trend_dir,
            )
            self._logged_trend_dir = engine.trend_dir

    def _act_on_decision(self, decision: Any, *, is_newest: bool) -> None:
        """Execute one engine decision: exits always, entries and adds only on the newest bar."""

        action = decision.action
        if action == "EXIT":
            # Risk-reducing, so honoured even for a replayed (catch-up) bar.
            if self.pos.active:
                self._exit_algo4(decision.reason)
            return
        if not is_newest:
            # Never open or add exposure off a bar that is no longer current.
            return
        if action == "SCALE_IN":
            if self.pos.active and self._execute_scale_in():
                self.scale_in_count += 1
            return
        if action in ("ENTER_LONG", "ENTER_SHORT") and not self.pos.active:
            self._enter_algo4(decision.plan)

    def _enter_algo4(self, plan: Any) -> None:
        """Open the plan through the shared ATM entry path; on a fill, keep its sidecar.

        The spot stop and booking level go onto the PaperPosition for reporting;
        the engine is told about the fill so a reversal trade re-enables the
        continuation setups.
        """

        self.signal_count += 1
        if self._at_or_after_entry_cutoff():
            return
        # PaperPosition carries one target for reporting: the fixed TARGET-mode
        # level, or the always-on R2/S2 booking level in TRAIL mode.
        booking_target = plan.target if math.isfinite(plan.target) else plan.final_target
        if not self.enter_position(plan.direction, plan.entry, plan.current_stop, booking_target):
            return
        self.entry_submit_count += 1
        self._algo4_state = CPRAlgo4TradeState(
            plan=plan,
            initial_filled_quantity=int(self.pos.quantity),
            primary_entry_trade_price=float(self.pos.entry_trade_price),
        )
        self.engine.on_entry_filled(plan)
        self.log.info(
            "CPR Algo 4 ENTRY %s | premise=%s | entry=%.2f stop=%.2f target=%.2f final=%.2f | mode=%s",
            plan.direction,
            plan.premise,
            plan.entry,
            plan.current_stop,
            booking_target,
            plan.final_target,
            plan.exit_mode,
        )

    def _at_or_after_entry_cutoff(self) -> bool:
        """No new entry or add at/after the configured cutoff (default 15:00).

        Read from the validated config rather than the raw env integers, so a
        malformed cutoff (paper falls back to 15:00) can never raise here.
        """

        cutoff = self.config.entry_cutoff
        return is_after_time(cutoff.hour, cutoff.minute)

    # ------------------------------------------------------------------
    # Exits
    # ------------------------------------------------------------------
    def _exit_algo4(self, reason: str) -> None:
        """Close the trade, remembering the reason if a live close is still unconfirmed."""

        self.exit_position(reason)
        # A live close that is not broker-confirmed keeps the position open;
        # remember why so the next poll retries instead of forgetting a
        # one-shot premise exit.
        self._pending_exit_reason = reason if self.pos.active else None

    def poll_safety_checks(self) -> bool:
        """The shared run loop's every-poll hook: the spot stop/target check below."""

        return self._check_spot_boundaries()

    def _check_spot_boundaries(self) -> bool:
        """Every poll: retry a pending exit, then the spot stop/target/final level.

        Returns True when an exit was attempted, so the caller skips the rest of
        that poll.
        """

        state = self._algo4_state
        if not self.pos.active or state is None:
            return False
        if self._pending_exit_reason is not None:
            self._exit_algo4(self._pending_exit_reason)
            return True
        spot = self._get_underlying_spot(fallback=0.0)
        if spot <= 0:
            return False
        hit = CPR_ALGO4_LOGIC.check_intrabar_exit(state.plan, high=spot, low=spot)
        if hit is None:
            return False
        self._exit_algo4(hit[0])
        return True

    def _exit_bar_ts(self) -> pd.Timestamp | None:
        """The 5-minute bar during which an exit happened (for the no-re-entry rule)."""

        if self._processing_bar_ts is not None:
            return self._processing_bar_ts
        if self._last_fed_ts is not None:
            # An intra-bar exit happens while the NEXT bar is still forming.
            return self._last_fed_ts + pd.Timedelta(minutes=self.config.bar_minutes)
        return None

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Clear the sidecar only after the (possibly two-leg) exit is confirmed flat."""

        del closed_position, reason
        self.exit_count += 1
        self._algo4_state = None
        self._pending_exit_reason = None
        exit_bar = self._exit_bar_ts()
        if exit_bar is not None:
            self.engine.on_exit(exit_bar)

    # ------------------------------------------------------------------
    # The one R1 add (copied from CPR AI's former mechanics; now the only copy)
    # ------------------------------------------------------------------
    def _get_open_position_pnl(self) -> float:
        """Primary MTM plus a conservative MTM for any paper/live add.

        For partial or unknown broker results, ``risk_quantity`` assumes the
        ambiguous remainder may be live -- omitting it could hide losses from
        the aggregate max-loss kill switch.
        """

        primary = super()._get_open_position_pnl()
        state = self._algo4_state
        if not self.pos.active or state is None:
            return primary
        if isinstance(state.add_live_leg, LiveLegState):
            add_quantity = int(state.add_live_leg.risk_quantity)
        else:
            add_quantity = int(state.add_quantity)
        if add_quantity <= 0:
            return primary
        live = self._get_option_ltp(
            self.pos.option_exchange_segment,
            self.pos.option_security_id,
            fallback=self.pos.entry_trade_price,
        )
        return primary + self._option_leg_pnl(
            self.pos.option_opening_side,
            self._add_entry_accounting_price(state),
            live,
            add_quantity,
        )

    def _paper_positions_active(self) -> bool:
        """The add only exists while the primary is open, so the primary's flag covers both."""

        return super()._paper_positions_active()

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """The primary leg from the base class, plus the R1 add as its own slot.

        The add lives in the sidecar, not in `self.pos`, so without this the
        dashboard's open MTM and the crash-durable snapshot would show only the
        primary quantity after an add. The add is reported as a copy of the
        primary position carrying the add's own quantity (the ledger's
        conservative risk quantity for a live add), entry basis and ledger leg.
        Pure attribute reads, as the reporting contract requires.
        """

        positions = super()._owned_open_positions()
        state = self._algo4_state
        if not positions or state is None:
            return positions
        if isinstance(state.add_live_leg, LiveLegState):
            add_quantity = int(state.add_live_leg.risk_quantity)
        else:
            add_quantity = int(state.add_quantity)
        if add_quantity <= 0:
            return positions
        primary = positions[0][1]
        add_view = replace(
            primary,
            quantity=add_quantity,
            entry_trade_price=self._add_entry_accounting_price(state),
            entry_price_quality=state.add_entry_price_quality,
            live_leg=state.add_live_leg,
        )
        return (*positions, ("add_pos", add_view))

    def _add_entry_accounting_price(self, state: CPRAlgo4TradeState) -> float:
        """A conservative non-zero add basis: broker fill, then saved mark, then primary fill.

        A zero basis would turn an ambiguous add into artificial profit.
        """

        if isinstance(state.add_live_leg, LiveLegState):
            ledger_price = float(state.add_live_leg.entry_average_fill_price)
            if ledger_price > 0:
                return ledger_price
        if state.add_entry_trade_price > 0:
            return float(state.add_entry_trade_price)
        return float(self.pos.entry_trade_price)

    def _execute_scale_in(self) -> bool:
        """Attempt the one equal-size R1 add in the locked primary contract.

        Quantity is the ORIGINAL filled quantity (not the configured lots) and
        the symbol/strike/expiry come from the open position. The add must pass
        the same spread/liquidity gates as an entry. Paper consumes the add only
        once it is booked; live consumes it immediately before submission,
        because a PARTIAL or UNKNOWN response may already be real exposure and
        must never be retried or turned into an invented paper fill.
        """

        state = self._algo4_state
        if (
            state is None
            or not self.pos.active
            or not self.config.scale_in_enabled
            or state.plan.scale_in_used
            or state.plan.direction != "LONG"
            or state.plan.premise not in (CPR_ALGO4_LOGIC.PREMISE_CONTINUATION, CPR_ALGO4_LOGIC.PREMISE_REVERSAL)
            or self.pos.option_opening_side != "BUY"
            or self._at_or_after_entry_cutoff()
        ):
            return False
        quantity = int(state.initial_filled_quantity)
        if quantity <= 0:
            return False
        mark, mark_is_fresh = self._get_dealable_option_ltp(
            self.pos.option_exchange_segment,
            self.pos.option_security_id,
        )
        primary_is_live = isinstance(self.pos.live_leg, LiveLegState)
        if mark <= 0 or (primary_is_live and not mark_is_fresh):
            return False
        # Same market-quality checks as the original entry. A rejection keeps
        # the add unused, so a later bar may reconsider it.
        if not self._spread_gate_allows_entry(
            self.pos.direction,
            self.pos.symbol,
            self.pos.option_strike,
            self.pos.option_right,
            self.pos.option_expiry,
        ):
            return False
        if not self._liquidity_gate_allows_entry(
            self.pos.direction,
            self.pos.symbol,
            self.pos.option_expiry,
        ):
            return False
        if not primary_is_live:
            # Paper (including a live-enabled worker whose primary explicitly
            # rejected with zero fill and fell back to paper).
            state.plan.scale_in_used = True
            state.primary_entry_trade_price = float(self.pos.entry_trade_price)
            state.add_quantity = quantity
            state.add_entry_trade_price = float(mark)
            state.add_entry_price_quality = (
                PRICE_QUALITY_PAPER_FRESH_MARK if mark_is_fresh else PRICE_QUALITY_STALE_MARK
            )
            return True

        leg = {
            "option_type": self.pos.option_right,
            "strike": self.pos.option_strike,
            "expiry": self.pos.option_expiry,
            "quantity": quantity,
            "dhan_symbol": self.pos.symbol,
            "role": "A",
        }
        state.plan.scale_in_used = True
        # A non-zero accounting fallback until the broker reports a priced fill.
        state.add_entry_trade_price = float(mark)
        state.add_entry_price_quality = PRICE_QUALITY_MARK_FALLBACK
        result = self._place_real_leg("BUY", leg, opens_exposure=True)
        live_state = leg.get("live_leg")
        if isinstance(live_state, LiveLegState):
            state.add_live_leg = live_state
        if (
            result.status is not OrderStatus.FILLED
            or not isinstance(live_state, LiveLegState)
            or not live_state.entry_complete
        ):
            return False
        add_price, quality = self._accounting_price(
            live_state,
            mark,
            mark_is_fresh=mark_is_fresh,
            phase="ENTRY",
        )
        state.add_quantity = int(live_state.filled_quantity)
        state.add_entry_trade_price = float(add_price)
        state.add_entry_price_quality = quality
        return state.add_quantity > 0

    def exit_position(self, reason: str) -> None:
        """Close the trade; with an add, close BOTH legs and keep state until both are flat.

        Without an add this is exactly the shared single-leg exit. With one,
        every live ledger leg is closed through the shared execution path using
        its conservative risk quantity; local position/state and realized P&L
        are cleared only after BOTH ledgers report broker-confirmed flat.
        """

        state = self._algo4_state
        if not self.pos.active or state is None or not state.has_add:
            super().exit_position(reason)
            return
        closed = self.pos
        mark, mark_is_fresh = self._get_dealable_option_ltp(
            closed.option_exchange_segment,
            closed.option_security_id,
        )
        if mark <= 0:
            mark, mark_is_fresh = closed.entry_trade_price, False

        primary_leg = {
            "option_type": closed.option_right,
            "strike": closed.option_strike,
            "expiry": closed.option_expiry,
            "quantity": closed.quantity,
            "dhan_symbol": closed.symbol,
            "role": "N",
            "live_leg": closed.live_leg,
        }
        add_close_quantity = state.initial_filled_quantity
        if isinstance(state.add_live_leg, LiveLegState):
            add_close_quantity = max(1, int(state.add_live_leg.risk_quantity))
        elif state.add_quantity > 0:
            add_close_quantity = int(state.add_quantity)
        add_leg = {
            "option_type": closed.option_right,
            "strike": closed.option_strike,
            "expiry": closed.option_expiry,
            "quantity": add_close_quantity,
            "dhan_symbol": closed.symbol,
            "role": "A",
            "live_leg": state.add_live_leg,
        }
        # Role N is the entry and role A the add: one contract, two ledgers,
        # because either close can be partial, rejected or unknown.
        for leg, is_live in (
            (primary_leg, closed.live_leg is not None),
            (add_leg, state.add_live_leg is not None),
        ):
            if not is_live:
                continue
            self._place_real_leg(
                self._option_close_side(closed.option_opening_side),
                leg,
                opens_exposure=False,
            )

        primary_state = primary_leg.get("live_leg")
        add_state = add_leg.get("live_leg")
        if isinstance(primary_state, LiveLegState):
            closed.live_leg = primary_state
        if isinstance(add_state, LiveLegState):
            state.add_live_leg = add_state
        live_states = tuple(
            leg_state for leg_state in (closed.live_leg, state.add_live_leg) if isinstance(leg_state, LiveLegState)
        )
        # Never erase a ledger merely because a SELL was submitted.
        if any(not leg_state.broker_confirmed_flat for leg_state in live_states):
            self.log.error(
                "CPR Algo 4 exit retained local state: both execution-ledger legs are not yet broker-confirmed flat."
            )
            return

        primary_exit, primary_quality = self._accounting_price(
            closed.live_leg,
            mark,
            mark_is_fresh=mark_is_fresh,
            phase="EXIT",
        )
        primary_pnl = self._option_leg_pnl(
            closed.option_opening_side,
            closed.entry_trade_price,
            primary_exit,
            state.initial_filled_quantity,
        )
        add_quantity = state.add_quantity
        if isinstance(state.add_live_leg, LiveLegState):
            add_quantity = int(state.add_live_leg.filled_quantity)
        add_pnl = 0.0
        add_exit = primary_exit
        add_quality = primary_quality
        add_entry = self._add_entry_accounting_price(state)
        if add_quantity > 0:
            add_exit, add_quality = self._accounting_price(
                state.add_live_leg,
                mark,
                mark_is_fresh=mark_is_fresh,
                phase="EXIT",
            )
            add_pnl = self._option_leg_pnl(
                closed.option_opening_side,
                add_entry,
                add_exit,
                add_quantity,
            )
        pnl = primary_pnl + add_pnl
        self.realized_pnl += pnl
        self.completed_trades += 1
        self.log.info(
            "CPR Algo 4 EXIT %s | reason=%s primary_qty=%s add_qty=%s pnl=%.2f",
            closed.direction,
            reason,
            state.initial_filled_quantity,
            add_quantity,
            pnl,
        )
        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": "LIVE" if live_states else "PAPER",
                "direction": closed.direction,
                "reason": reason,
                "quantity": state.initial_filled_quantity + add_quantity,
                "pnl": pnl,
                "legs": [
                    {
                        "symbol": closed.symbol,
                        "side": self._option_close_side(closed.option_opening_side),
                        "right": closed.option_right,
                        "strike": closed.option_strike,
                        "entry_price": closed.entry_trade_price,
                        "exit_price": primary_exit,
                        "exit_price_quality": primary_quality,
                    },
                    {
                        "symbol": closed.symbol,
                        "side": self._option_close_side(closed.option_opening_side),
                        "right": closed.option_right,
                        "strike": closed.option_strike,
                        "entry_price": add_entry,
                        "exit_price": add_exit,
                        "exit_price_quality": add_quality,
                        "quantity": add_quantity,
                    },
                ],
            }
        )
        self.store.unregister_option_subscription(
            closed.option_exchange_segment,
            closed.option_security_id,
            owner_id=self._execution_owner_id,
        )
        self.after_exit(closed, reason)
        self.pos = PaperPosition()


# =============================================================================
# CPR CODEX AI WORKER (optional Trend-Day Rider; Codex vetoes host candidates)
# =============================================================================
@dataclass
class CPRAITradeState:
    """Keep the Trend-Day Rider's spot geometry beside, not inside, the position.

    :class:`PaperPosition` remains authoritative for the locked option contract,
    quantity, fill, and broker ledger. This sidecar remembers only the accepted
    spot entry, the VWAP stop, the premise, the model's regime, and the frozen
    candidate the entry was taken on (kept for the audit trail). The stop never
    moves: the backtest showed every trailing or breakeven rule reduced returns,
    so the trade is held to the stop, the 15:15 square-off, or a premise exit.
    """

    original_entry_price: float
    original_risk_points: float
    original_protective_stop: float
    premise: str
    accepted_regime: str | None
    candidate: dict[str, Any]


class CPRAIWorker(AtmSingleLegStrategyWorker):
    """Run the Trend-Day Rider: host candidates, Codex veto, sold ATM options.

    The worker deliberately starts from the generic ATM execution base rather
    than an older CPR worker. On each completed five-minute bar the independent
    context package decides whether the bar is a trend-day candidate
    (``cpr_ai_trend_day``, the same gate the backtest replays). Codex is
    consulted only on a candidate while flat -- to accept or veto it -- and on
    every bar while a position is open, to hold or make a premise exit. This
    host owns completed-bar cadence, lifecycle/market-health checks,
    authoritative prices, the pre-entry audit hook, contract resolution,
    paper/live execution, and broker reconciliation.

    Every accepted entry SELLS the opposite ATM option on the current weekly
    expiry (bullish -> PE, bearish -> CE) with a fixed VWAP spot stop checked
    every poll. One entry per session, no target, no trailing, no add. New
    exposure stops at 15:00, exits continue through the 15:15 square-off, and
    the standard double gate controls whether confirmed orders are paper or
    live.
    """

    strategy_name = "CPR AI"
    timeframe = "1"
    poll_seconds = CPR_AI_POLL_SECONDS
    lots = CPR_AI_LOTS
    max_loss = CPR_AI_MAX_LOSS
    trading_start_hour = CPR_AI_TRADING_START_HOUR
    trading_start_minute = CPR_AI_TRADING_START_MINUTE
    square_off_hour = CPR_AI_SQUARE_OFF_HOUR
    square_off_minute = CPR_AI_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
        *,
        agent=None,
        decision_logger=None,
    ) -> None:
        """Create the worker without authenticating Codex during construction.

        Tests inject a fake agent/logger. Production constructs the lightweight
        host objects here, but subscription authentication remains lazy inside
        the first isolated turn. ``_prior_accepted_regime`` is advisory memory;
        ``_cpr_state`` exists only while a position is open.
        """

        super().__init__(store, stop_event, broker)
        if agent is None:
            if not CPR_AI_AVAILABLE:
                raise RuntimeError("The optional CPR AI runtime is unavailable.")
            agent = CPR_AI_AGENT_LOGIC.CPRAgent(
                model=CPR_AI_MODEL,
                reasoning_effort=CPR_AI_REASONING_EFFORT,
                timeout_seconds=CPR_AI_SDK_TIMEOUT_SECONDS,
            )
        if decision_logger is None:
            if not CPR_AI_AVAILABLE:
                raise RuntimeError("The optional CPR AI audit logger is unavailable.")
            decision_logger = CPR_AI_DECISION_LOGIC.CPRDecisionLogger(
                CPR_AI_DECISION_LOG_PATH,
                enabled=CPR_AI_DECISION_LOGGING_ENABLED,
            )
        self.agent = agent
        self.decision_logger = decision_logger
        self._latest_one_minute_frame = pd.DataFrame()
        self._latest_context_as_of: datetime | None = None
        self._last_agent_bar_identity: str | None = None
        self._waiting_for_official_bar_identity: str | None = None
        self._prior_accepted_regime: str | None = None
        self._cpr_state: CPRAITradeState | None = None
        # One entry per session: the session of the bar being decided, and
        # the session in which this worker last took (or may have taken) an
        # entry. Session dates come from bar data, never the wall clock.
        self._decision_session_date: date | None = None
        self._entry_session_date: date | None = None

    def minimum_source_rows(self) -> int:
        """Delegate history sufficiency to the independent context builder.

        Returning one prevents the generic base from applying another
        strategy's warm-up rule. The context refuses missing session/bar history;
        indicators that are not warmed up remain explicit ``None`` facts, so the
        host rejects any entry that requires them.
        """

        return 1

    def minimum_strategy_rows(self) -> int:
        """Allow the cadence layer to inspect any non-empty completed-bar frame."""

        return 1

    def build_strategy_frame(
        self,
        ohlc: pd.DataFrame,
        *,
        as_of: datetime | None = None,
    ) -> pd.DataFrame:
        """Cache raw minutes and return only clock-complete five-minute bars.

        The raw copy is later frozen into the four-tool context. ``as_of`` pins
        both resampling and freezing to one clock boundary so a forming websocket
        minute cannot enter one path but not the other.
        """

        self._latest_one_minute_frame = ohlc.copy(deep=True)
        self._latest_context_as_of = as_of or _ist_now()
        return CPR_AI_CONTEXT_LOGIC.build_completed_five_minute_bars(
            ohlc,
            as_of=self._latest_context_as_of,
        )

    @staticmethod
    def _completed_bar_signature(strategy_frame: pd.DataFrame) -> str:
        """Hash the newest bar's timestamp and content for freshness checks.

        Unlike bucket identity, this signature changes when an official REST
        true-up revises OHLC. A slow Codex result is therefore rejected if its
        frozen content is no longer the current completed-bar content.
        """

        signature = build_last_row_signature(strategy_frame)
        return "" if signature is None else repr(signature)

    def _completed_bar_identity(self, strategy_frame: pd.DataFrame) -> str:
        """Identify the session/bucket independently of later OHLC revisions.

        The identity is consumed before inference and remains stable across a
        REST true-up. This guarantees one turn per nominal five-minute bucket,
        while the separate content signature still detects a stale response.
        """

        if strategy_frame.empty or "timestamp" not in strategy_frame.columns:
            # Production context bars always have a timestamp.  This fallback
            # keeps synthetic host tests and defensive callers fail-closed on
            # their existing content signature rather than inventing a bucket.
            return self._completed_bar_signature(strategy_frame)
        timestamp = pd.Timestamp(strategy_frame.iloc[-1]["timestamp"])
        if pd.isna(timestamp):
            return ""
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert(IST_TIMEZONE).tz_localize(None)
        return f"{timestamp.date()}|{timestamp.isoformat()}"

    @staticmethod
    def _naive_ist_timestamp(value: Any) -> pd.Timestamp | None:
        """Normalize a timestamp before comparing producer and strategy clocks.

        Dhan history normally uses naive IST timestamps, while tests or future
        adapters may provide timezone-aware values.  Converting both shapes to
        naive IST prevents a harmless representation difference from either
        raising or incorrectly bypassing the official-data gate.
        """

        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            return None
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert(IST_TIMEZONE).tz_localize(None)
        return timestamp

    def _official_snapshot_covers_completed_bar(
        self,
        snapshot: MarketSnapshot,
        strategy_frame: pd.DataFrame,
    ) -> bool:
        """Return true only when REST covers every exact source minute.

        Five-minute candles are start-stamped.  A 09:55 candle therefore needs
        every official one-minute source from 09:55 through 09:59 before Codex
        may freeze it. A maximum timestamp alone is unsafe because a REST hole
        (for example missing 09:57) would otherwise authorize invented OHLC.
        This exact-set gate naturally tolerates a slow Dhan response: the normal
        worker poll simply checks the next atomic snapshot instead of guessing
        how many seconds the REST true-up will take.
        """

        if strategy_frame.empty or "timestamp" not in strategy_frame.columns:
            return False
        bucket_start = self._naive_ist_timestamp(strategy_frame.iloc[-1]["timestamp"])
        if bucket_start is None:
            return False
        required_minutes = frozenset(bucket_start + pd.Timedelta(minutes=offset) for offset in range(5))
        official_minutes = frozenset(
            timestamp
            for value in snapshot.official_completed_minutes
            if (timestamp := self._naive_ist_timestamp(value)) is not None
        )
        return required_minutes.issubset(official_minutes)

    def _completed_bar_audit_metadata(
        self,
        snapshot: MarketSnapshot | None,
        strategy_frame: pd.DataFrame,
        frozen_signature: str,
    ) -> dict[str, object]:
        """Capture exact official-minute coverage once for both audit records.

        The worker already proved this coverage before inference in ``run``.
        Keeping the same small, JSON-ready mapping through pre- and post-action
        logging makes the two rows comparable without re-reading a market store
        that may have advanced while Codex or execution was running.  Direct
        unit/diagnostic callers may not have a snapshot; they receive an empty,
        explicitly false coverage record rather than invented evidence.

        ``required_official_minutes`` lists the five one-minute source rows
        needed to build this bucket. ``present_official_minutes`` is only the
        intersection of those five rows with the frozen official set -- not all
        REST history in the store. ``official_coverage`` is true only when that
        intersection contains all five required rows.
        """

        bucket_start = (
            None
            if strategy_frame.empty or "timestamp" not in strategy_frame.columns
            else self._naive_ist_timestamp(strategy_frame.iloc[-1]["timestamp"])
        )
        required_minutes = (
            frozenset(bucket_start + pd.Timedelta(minutes=offset) for offset in range(5))
            if bucket_start is not None
            else frozenset()
        )
        official_minutes = frozenset(
            timestamp
            for value in (() if snapshot is None else snapshot.official_completed_minutes)
            if (timestamp := self._naive_ist_timestamp(value)) is not None
        )

        def ist_iso(timestamp: pd.Timestamp) -> str:
            """Represent internal naive-IST timestamps unambiguously in JSONL."""

            return timestamp.tz_localize(IST_TIMEZONE).isoformat()

        return {
            "bar_timestamp": None if bucket_start is None else ist_iso(bucket_start),
            "frozen_signature": frozen_signature,
            "required_official_minutes": [ist_iso(timestamp) for timestamp in sorted(required_minutes)],
            "present_official_minutes": [
                ist_iso(timestamp) for timestamp in sorted(required_minutes & official_minutes)
            ],
            "official_coverage": bool(required_minutes) and required_minutes.issubset(official_minutes),
        }

    @classmethod
    def _bar_session_date(cls, strategy_frame: pd.DataFrame) -> date | None:
        """Return the newest bar's IST session date, or None when it has no timestamp."""

        if strategy_frame.empty or "timestamp" not in strategy_frame.columns:
            return None
        timestamp = cls._naive_ist_timestamp(strategy_frame.iloc[-1]["timestamp"])
        return None if timestamp is None else timestamp.date()

    def _entries_today(self) -> int:
        """Return 1 once this session has used its single entry, else 0."""

        return int(self._entry_session_date is not None and self._entry_session_date == self._decision_session_date)

    def _position_state_payload(self) -> dict[str, object]:
        """Expose allowlisted premise/risk facts, never execution capabilities.

        Codex can see direction, original risk, the fixed protective stop, the
        premise, and whether today's single entry is used. It cannot see
        symbol, quantity, broker, venue, order IDs, or a mutable position handle.
        """

        entries_today = self._entries_today()
        if not self.pos.active:
            return {"is_flat": True, "entries_today": entries_today}
        state = self._cpr_state
        if state is None:
            return {"is_flat": False, "direction": self.pos.direction, "entries_today": entries_today}
        return {
            "is_flat": False,
            "direction": self.pos.direction,
            "original_entry_price": state.original_entry_price,
            "original_risk_points": state.original_risk_points,
            "original_protective_stop": state.original_protective_stop,
            "current_protective_stop": state.original_protective_stop,
            "premise": state.premise,
            "setup": state.premise,
            "entries_today": entries_today,
        }

    def _latest_frozen_context(self) -> dict[str, dict[str, Any]]:
        """Freeze one four-tool snapshot with advisory prior-regime memory.

        The returned deep copy is the single source shared by the host audit,
        policy validator, and MCP tools for this turn.
        """

        registry = CPR_AI_SIGNALS_LOGIC.freeze_cpr_context(
            self._latest_one_minute_frame,
            position_state=self._position_state_payload(),
            prior_accepted_regime=self._prior_accepted_regime,
            as_of=self._latest_context_as_of,
        )
        return registry.snapshot_payload()

    def _current_completed_spot_signature(self) -> str:
        """Rebuild and sign fresh shared data when the agent finishes thinking."""

        snapshot = self.store.get(self.timeframe)
        if snapshot is None or snapshot.frame.empty:
            return ""
        completed = CPR_AI_CONTEXT_LOGIC.build_completed_five_minute_bars(
            snapshot.frame,
            as_of=self._latest_context_as_of,
        )
        return self._completed_bar_signature(completed)

    @staticmethod
    def _tool_log_payload(tool_evidence) -> list[dict[str, object]]:
        """Convert read-only tool-call records into JSON-friendly audit data."""

        return [dict(vars(record)) if hasattr(record, "__dict__") else dict(record) for record in tool_evidence]

    def _check_cpr_spot_boundaries(self, spot: float) -> bool:
        """Apply the fixed VWAP spot stop on every poll.

        This is an intrabar mechanical boundary. It runs independently of
        completed-bar cadence and Codex availability, and returns ``True`` when
        an exit was attempted so the caller stops further work that poll. There
        is no target: the trade is held to this stop or the 15:15 square-off.
        """

        state = self._cpr_state
        if not self.pos.active or state is None or spot <= 0:
            return False
        stopped = (
            spot <= state.original_protective_stop
            if self.pos.direction == "LONG"
            else spot >= state.original_protective_stop
        )
        if stopped:
            self.exit_position("CPR_AI_VWAP_STOP")
            return True
        return False

    def _run_prebar_safety(self) -> bool:
        """Run load-bearing risk checks before any bar or model work.

        Ordering is intentionally risk-first: requested shutdown, aggregate
        max-loss, 15:15 square-off, stale/unhealthy feed handling, then the
        fresh VWAP spot stop. For an already-open position, the same sequence is
        repeated after a slow inference before HOLD is honored. A flat entry
        instead uses the narrower post-inference exposure gate for
        stop/lifecycle/feed/time changes before ``enter_position`` runs.
        """

        if self._run_shutdown_cycle_if_requested():
            return True
        breached, total_pnl, open_pnl = self.is_max_loss_breached()
        if breached:
            self.handle_max_loss_and_stop(total_pnl, open_pnl)
            return True
        if is_after_time(self.square_off_hour, self.square_off_minute):
            self.handle_square_off_and_stop()
            return True
        if self._handle_market_data_health():
            return True
        spot = self._get_underlying_spot(fallback=0.0)
        return self._check_cpr_spot_boundaries(spot)

    def _at_or_after_entry_cutoff(self) -> bool:
        """Return whether new entries/adds are barred at 15:00 IST.

        This is not a square-off: open positions still receive mechanical and
        premise-exit handling until the independent 15:15 cutoff.
        """

        return is_after_time(CPR_AI_ENTRY_CUTOFF_HOUR, CPR_AI_ENTRY_CUTOFF_MINUTE)

    def _position_execution_mode(self) -> str:
        """Classify the position from actual ledger state, not requested mode.

        ``PAPER_FALLBACK`` means live was enabled but an explicit zero-fill
        rejection left only a paper position. ``LIVE_INDETERMINATE`` means
        partial/unknown exposure may still exist and must not be reported as a
        clean live fill.
        """

        leg_state = self.pos.live_leg
        if isinstance(leg_state, LiveLegState):
            if leg_state.exposure_indeterminate or (leg_state.exposure_possible and not leg_state.entry_complete):
                return "LIVE_INDETERMINATE"
            if leg_state.exposure_possible:
                return "LIVE"
        return "PAPER_FALLBACK" if self.live_trading else "PAPER"

    def _entry_execution_mode(self, submitted: bool) -> str:
        """Classify entry provenance from the adopted or orphan live ledger.

        A failed local adoption can still leave broker exposure in the orphan
        reconciliation list, so ``submitted=False`` is not automatically paper
        or harmless.
        """

        # The value KEPT and the value TESTED must be the same expression, or
        # the isinstance narrowing cannot reach the result.
        orphan_states = tuple(
            state for leg in self._orphan_live_legs if isinstance((state := leg.get("live_leg")), LiveLegState)
        )
        if any(state.exposure_possible for state in orphan_states):
            return "LIVE_INDETERMINATE"
        if submitted and self.pos.active:
            return self._position_execution_mode()
        return "NOT_SUBMITTED"

    @staticmethod
    def _exit_execution_mode(before_exit: str, *, position_still_active: bool) -> str:
        """Preserve pre-exit provenance after successful state cleanup.

        The live ledger is intentionally cleared after confirmed flat, so audit
        classification must be captured before calling ``exit_position``.
        """

        if position_still_active and before_exit == "LIVE":
            # The final status separately says EXIT_UNCONFIRMED.  Conservatively
            # retain possible live exposure rather than claiming a live close.
            return "LIVE_INDETERMINATE"
        return before_exit

    def _initialize_trade_state(self, outcome, frozen_context: dict[str, dict[str, Any]]) -> None:
        """Freeze host-derived spot geometry immediately after an adopted entry.

        Entry, stop, and risk come from the validated outcome, which the host
        policy derived from the frozen candidate -- never from Codex. The
        candidate itself is copied for the audit trail.
        """

        self._cpr_state = CPRAITradeState(
            original_entry_price=float(outcome.entry_price),
            original_risk_points=float(outcome.risk_points),
            original_protective_stop=float(outcome.stop_price),
            premise=str(outcome.proposal.setup),
            accepted_regime=outcome.accepted_regime,
            candidate=dict(frozen_context["market_structure"]["trend_day_candidate"]),
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        """Clear the sidecar; the base exit calls this only once flat is confirmed."""

        del closed_position, reason
        self._cpr_state = None

    def _write_final_execution(
        self,
        frozen_context: dict[str, dict[str, Any]],
        outcome,
        execution: dict[str, object],
        bar_metadata: dict[str, object],
    ) -> None:
        """Best-effort append actual post-action provenance to the decision log.

        The pre-action audit hook is attempted before increasing exposure. When
        decision logging is enabled, a raised write failure blocks entry/add;
        when explicitly disabled, the logger is a configured no-op. This second
        row enriches the attempt with what execution really did: PAPER, LIVE,
        PAPER_FALLBACK, LIVE_INDETERMINATE, or NOT_SUBMITTED. A logging failure
        here cannot undo an exit or interrupt mechanical risk handling.
        """

        try:
            self.decision_logger.write(
                frozen_context=frozen_context,
                proposal=outcome.proposal,
                outcome=outcome,
                latency_ms=outcome.latency_ms,
                token_usage=outcome.token_usage,
                tool_evidence=self._tool_log_payload(outcome.tool_evidence),
                execution=execution,
                audit_stage="POST_ACTION",
                bar_metadata=bar_metadata,
            )
        except Exception as exc:  # noqa: BLE001 - the pre-action audit still exists
            self.log.error("CPR AI final execution audit failed (%s).", type(exc).__name__)

    def _post_inference_exposure_block_reason(
        self,
        *,
        direction: str | None = None,
        stop: float | None = None,
    ) -> str:
        """Recheck mutable host gates after a potentially slow model turn.

        Stop requests, lifecycle state, feed health, 15:15 square-off, and the
        15:00 entry cutoff can all change during inference. When an entry's
        direction and VWAP stop are supplied, the fresh spot must still be on
        the protective side of that stop; otherwise the entry would be stopped
        out on its first poll. Entries fail closed when any gate changed;
        risk-reducing EXIT is intentionally handled before this check.
        """

        if self.stop_event.is_set():
            return "stop_event"
        lifecycle = self.lifecycle.snapshot()
        if lifecycle.state is not LifecycleState.RUNNING or not lifecycle.entry_allowed:
            return "worker_not_running"
        if not self._market_data_entries_allowed():
            return "market_data_unhealthy"
        if is_after_time(self.square_off_hour, self.square_off_minute):
            return "square_off_cutoff"
        if self._at_or_after_entry_cutoff():
            return "entry_cutoff"
        if direction is not None and stop is not None:
            spot = self._get_underlying_spot(fallback=0.0)
            if spot <= 0:
                return "spot_unavailable"
            if (direction == "LONG" and spot <= stop) or (direction == "SHORT" and spot >= stop):
                return "stop_already_breached"
        return ""

    def process_strategy_frame(
        self,
        strategy_frame: pd.DataFrame,
        *,
        audit_metadata: dict[str, object] | None = None,
    ) -> None:
        """Evaluate one completed bucket through the host gate, Codex, and safety.

        Flat workers skip new turns after 15:00 and after the session's single
        entry; open workers continue for premise exits. Bucket identity is
        consumed before inference, while the content signature protects against
        true-ups. A flat worker consults Codex only when the frozen context holds
        an eligible trend-day candidate -- otherwise there is nothing to decide.
        After the turn, position identity and the audit hook are checked first.
        An entry then rechecks stop requests, lifecycle, feed health, time
        cutoffs, and that the fresh spot has not already crossed the VWAP stop.
        """

        if not self.pos.active and self._at_or_after_entry_cutoff():
            return
        bar_identity = self._completed_bar_identity(strategy_frame)
        if not bar_identity or bar_identity == self._last_agent_bar_identity:
            return
        # Consume immutable bucket identity before the optional call.  A timeout,
        # malformed response, or later REST true-up cannot repeat this inference.
        self._last_agent_bar_identity = bar_identity
        # Content remains separate: a true-up while inference is running must
        # still make the eventual output stale at the agent boundary.
        bar_signature = self._completed_bar_signature(strategy_frame)
        if not bar_signature:
            return
        self._decision_session_date = self._bar_session_date(strategy_frame)
        if not self.pos.active and self._entries_today():
            # One entry per session, and no re-entry or flip after an exit.
            return
        if audit_metadata is None:
            # Tests and direct diagnostics can invoke this method outside the
            # normal ``run`` loop. Capture a conservative local snapshot once
            # so every row still has explicit, non-invented coverage facts.
            audit_metadata = self._completed_bar_audit_metadata(
                self.store.get(self.timeframe), strategy_frame, bar_signature
            )
        frozen_context = self._latest_frozen_context()
        if not self.pos.active:
            candidate = frozen_context["market_structure"].get("trend_day_candidate")
            if not isinstance(candidate, dict) or candidate.get("eligible") is not True:
                # No host candidate: nothing for Codex to accept or veto.
                return
            self.log.info(
                "Trend-day candidate %s at bar %s (entry %.2f, VWAP stop %.2f, confluence %s); consulting Codex.",
                candidate.get("direction"),
                candidate.get("bar_start"),
                float(candidate.get("entry") or 0.0),
                float(candidate.get("stop") or 0.0),
                candidate.get("confluence_score"),
            )
        # Keep the exact position objects that the frozen context described.
        # Reconciliation may complete on another thread while inference waits;
        # in that case its eventual response belongs to an obsolete position.
        inference_position = self.pos if self.pos.active else None
        inference_trade_state = self._cpr_state if self.pos.active else None
        outcome = self.agent.decide(
            frozen_context,
            bar_signature=bar_signature,
            current_signature=self._current_completed_spot_signature,
        )
        # Another thread may reconcile/replace the position during inference.
        # In that case the response is audited as stale but cannot mutate regime
        # memory, exit the replacement, or add to it.
        stale_position_response = inference_position is not None and (
            self.pos is not inference_position or not self.pos.active or self._cpr_state is not inference_trade_state
        )
        if not stale_position_response and outcome.accepted_regime is not None:
            # A response belongs to the exact open position that was frozen.
            # Closing or replacing that position makes every part stale,
            # including accepted-regime memory used by the next model turn.
            self._prior_accepted_regime = outcome.accepted_regime
        # Invoke the configured audit hook before increasing exposure. When
        # logging is enabled, a raised disk/logger failure blocks an entry; an
        # explicitly disabled logger is a deliberate no-op. An already-open EXIT
        # remains a risk-reducing decision and is still honored below.
        audit_ok = True
        try:
            self.decision_logger.write(
                frozen_context=frozen_context,
                proposal=outcome.proposal,
                outcome=outcome,
                latency_ms=outcome.latency_ms,
                token_usage=outcome.token_usage,
                tool_evidence=self._tool_log_payload(outcome.tool_evidence),
                execution={
                    "mode": "LIVE" if self.live_trading else "PAPER",
                    "submitted": False,
                    "status": ("STALE_POSITION_RESPONSE" if stale_position_response else "AUDITED_BEFORE_EXECUTION"),
                },
                audit_stage="PRE_ACTION",
                bar_metadata=audit_metadata,
            )
        except Exception as exc:  # noqa: BLE001 - entries fail closed; exits continue
            audit_ok = False
            self.log.error("CPR AI decision audit failed (%s).", type(exc).__name__)

        if stale_position_response:
            return
        if not outcome.accepted:
            if inference_position is not None:
                if (
                    self.pos is not inference_position
                    or not self.pos.active
                    or self._cpr_state is not inference_trade_state
                ):
                    return
                # Even a rejected/failed model turn took wall-clock time. Reuse
                # the normal safety path so shutdown, max-loss, square-off,
                # stale-feed liquidation, and fresh spot boundaries run now.
                self._run_prebar_safety()
            return
        if self.pos.active:
            if inference_position is None or (
                self.pos is not inference_position or self._cpr_state is not inference_trade_state
            ):
                return
            # EXIT is evaluated before exposure-only gates. If the position is
            # still the one Codex saw, reducing risk remains available even when
            # audit or entry health has deteriorated during the turn.
            if outcome.action == "EXIT":
                before_exit_mode = self._position_execution_mode()
                self.exit_position("CPR_AI_PREMISE_EXIT")
                self._write_final_execution(
                    frozen_context,
                    outcome,
                    {
                        "mode": self._exit_execution_mode(
                            before_exit_mode,
                            position_still_active=self.pos.active,
                        ),
                        "submitted": True,
                        "status": "EXIT_CONFIRMED" if not self.pos.active else "EXIT_UNCONFIRMED",
                    },
                    audit_metadata,
                )
                return
            # Inference may take up to the configured timeout. Run the normal
            # mechanical safety sequence again with fresh shared-market facts
            # before honoring HOLD.
            self._run_prebar_safety()
            return
        if not audit_ok or outcome.action not in {"ENTER_LONG", "ENTER_SHORT"}:
            return
        # A flat entry reaches this boundary only after the configured audit
        # hook returned without error. Re-read all mutable gates now; the
        # pre-inference checks may be up to the configured SDK timeout old.
        direction = "LONG" if outcome.action == "ENTER_LONG" else "SHORT"
        blocked_reason = self._post_inference_exposure_block_reason(
            direction=direction,
            stop=float(outcome.stop_price),
        )
        if blocked_reason:
            self._write_final_execution(
                frozen_context,
                outcome,
                {
                    "mode": "NOT_SUBMITTED",
                    "submitted": False,
                    "status": "ENTRY_BLOCKED",
                    "blocked_reason": blocked_reason,
                },
                audit_metadata,
            )
            return
        # Economic direction stays LONG/SHORT for the spot stop and premise
        # checks. The host-owned option expression is always a SOLD ATM option
        # on the current weekly expiry: bullish sells the PE, bearish sells the
        # CE. There is no target -- the trade is held to the stop or 15:15.
        submitted = self.enter_position(
            direction,
            float(outcome.entry_price),
            float(outcome.stop_price),
            0.0,
            option_opening_side="SELL",
            option_contract_direction="SHORT" if direction == "LONG" else "LONG",
            use_current_expiry=True,
        )
        if submitted:
            self._initialize_trade_state(outcome, frozen_context)
        entry_mode = self._entry_execution_mode(bool(submitted))
        if submitted or entry_mode == "LIVE_INDETERMINATE":
            # Real or possible exposure uses up the session's single entry. A
            # clean refusal (spread gate, contract lookup) leaves it available.
            self._entry_session_date = self._decision_session_date
        self._write_final_execution(
            frozen_context,
            outcome,
            {
                "mode": entry_mode,
                "submitted": bool(submitted),
                "status": (
                    "ENTRY_SUBMITTED"
                    if submitted
                    else "ENTRY_UNCONFIRMED"
                    if entry_mode == "LIVE_INDETERMINATE"
                    else "ENTRY_BLOCKED"
                ),
            },
            audit_metadata,
        )

    def run(self) -> None:
        """Poll mechanical safety at the configured interval and infer per bucket.

        The worker starts decisions at 09:30 but safety runs even before then.
        Shared one-minute data is resampled with the current IST clock so forming
        websocket minutes are excluded. A clock-complete bucket then waits for
        all five exact official REST source minutes; an intermediate REST hole
        keeps the bucket blocked. Any single poll failure is logged and retried;
        it does not terminate future hard-stop or square-off handling.
        """

        self.log.info("Starting %s strategy worker.", self.strategy_name)
        while self.lifecycle.snapshot().state is not LifecycleState.STOPPED:
            try:
                if self._run_prebar_safety():
                    self.wait_for_next_poll()
                    continue
                if is_before_time(self.trading_start_hour, self.trading_start_minute):
                    if not self.preopen_wait_logged:
                        self.log.info("Before CPR AI 09:30 start; waiting.")
                        self.preopen_wait_logged = True
                    self.wait_for_next_poll()
                    continue
                self.preopen_wait_logged = False
                snapshot = self.store.get(self.timeframe)
                if snapshot is None or snapshot.frame.empty:
                    self.wait_for_next_poll()
                    continue
                completed = self.build_strategy_frame(
                    snapshot.frame,
                    as_of=_ist_now(),
                )
                if completed.empty:
                    self.wait_for_next_poll()
                    continue
                if not self._official_snapshot_covers_completed_bar(
                    snapshot,
                    completed,
                ):
                    waiting_identity = self._completed_bar_identity(completed)
                    if waiting_identity != self._waiting_for_official_bar_identity:
                        self._waiting_for_official_bar_identity = waiting_identity
                        self.log.info(
                            "Completed CPR bucket %s is waiting for all five "
                            "official source minutes (including any REST hole).",
                            waiting_identity,
                        )
                    self.wait_for_next_poll()
                    continue
                self._waiting_for_official_bar_identity = None
                audit_metadata = self._completed_bar_audit_metadata(
                    snapshot,
                    completed,
                    self._completed_bar_signature(completed),
                )
                self.process_strategy_frame(completed, audit_metadata=audit_metadata)
            except Exception as exc:  # noqa: BLE001 - one turn must not kill safety
                self.log.exception("CPR AI worker poll failed: %s", exc)
            self.wait_for_next_poll()
        self.log.info("%s strategy worker exited.", self.strategy_name)


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
