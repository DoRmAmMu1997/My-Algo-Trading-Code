"""`BasePaperStrategyWorker`: the run loop and machinery every strategy shares.

Each strategy is one thread built on this class. The base class gives it:

* the poll loop, trading-window checks and the 15:15 square-off;
* reading OHLC and LTPs from `SharedMarketDataStore` (never the broker for
  OHLC), with the feed-health gate that forces a flatten when data stops;
* the ONE live order path through the shared `execution_client`, the double
  gate (`LIVE_TRADING_ENABLED` + `<PREFIX>_LIVE_TRADING`) and fill
  confirmation (`REJECTED` falls back to paper; `PARTIAL`/`UNKNOWN` freezes
  new live entries);
* `publish_trade_event`, the single choke point that feeds Telegram, the
  dashboard and the crash-durable session state;
* the daily max-loss kill switch and the session bookkeeping.

Subclasses (in the other `workers/` modules) decide WHAT to trade; this class
decides HOW an order is placed and accounted for.
"""

from __future__ import annotations

import contextlib
import logging
import math
import queue
import re
import threading
import time
import uuid
from datetime import date, datetime
from typing import Any

from ..alerts import (
    _enqueue_live_mode_alert,
)
from ..config import (
    ANSI_GREEN,
    ANSI_RED,
    ANSI_RESET,
    INSTRUMENT_MASTER_GLOB,
    LIVE_BROKER,
    LIVE_EXCHANGE_SEGMENT,
    LIVE_PRODUCT_TYPE,
    LOGGER_NAME,
    MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS,
    MARKET_DATA_LTP_WAIT_SECONDS,
    MARKET_DATA_MAX_LTP_AGE_SECONDS,
    MIN_BARS,
    NIFTY_INDEX_EXCHANGE_SEGMENT,
    NIFTY_INDEX_SECURITY_ID,
    STATUS_APPLIED,
    STATUS_REFUSED,
    UNDERLYING,
    LegSpec,
    LifecycleState,
    LiveLegState,
    LiveModeSlot,
    OrderAttemptHandle,
    OrderIntent,
    OrderResult,
    OrderStatus,
    SessionStateStore,
    TradingLifecycle,
    execution_client,
    pd,
)
from ..live_safety import (
    _audit_live_account,
)
from ..market_data import (
    PRICE_QUALITY_BROKER_FILL,
    PRICE_QUALITY_MARK_FALLBACK,
    PRICE_QUALITY_PAPER_FRESH_MARK,
    PRICE_QUALITY_STALE_MARK,
    PRICE_QUALITY_UNKNOWN,
    DhanBrokerClient,
    OptionsContractResolver,
    OptionSubscription,
    PaperPosition,
    SharedMarketDataStore,
    _ist_now,
    _safe_float,
    _to_int_safe,
    build_last_row_signature,
    is_after_time,
    is_before_time,
)


def _execution_mode_parts(mode) -> set[str]:
    """Normalize detailed order tags into daily PAPER/LIVE provenance parts."""
    normalized = str(mode or "").strip().upper()
    if normalized == "MIXED":
        return {"PAPER", "LIVE"}
    if normalized in {"LIVE", "LIVE_REJECTED", "LIVE_INDETERMINATE"}:
        return {"LIVE"}
    # PAPER_FALLBACK is deliberately paper provenance: the broker explicitly
    # rejected the entry with zero fill and the simulated trade was opened.
    return {"PAPER"}


def _combined_execution_mode(modes) -> str:
    """Combine worker/session modes into one PAPER, LIVE, or MIXED label."""
    parts: set[str] = set()
    for mode in modes:
        parts.update(_execution_mode_parts(mode))
    if len(parts) > 1:
        return "MIXED"
    return next(iter(parts), "PAPER")


class BasePaperStrategyWorker(threading.Thread):
    """
    Abstract base class for every strategy worker thread.

    What the base does for everyone:
    - Owns the main `run()` loop (risk -> time cutoff -> pre-open wait ->
      snapshot read -> signature gate -> dispatch).
    - Provides `_get_option_ltp` and `_get_underlying_spot` helpers that
      read the shared cache first and only fall back to a direct broker
      call if the cache is empty.
    - Supplies max-loss and time-cutoff shutdown wrappers that close any
      open paper trade and halt the worker for the day.
    - Defines the synthetic paper-order-id generator.

    What the base does NOT do:
    - It does not know how a specific strategy converts OHLC into signals.
    - It does not know whether the worker uses single-leg or hedged
      execution.
    Both of those are the subclass's job.

    Subclass contract:
    - `build_strategy_frame(ohlc) -> pd.DataFrame`
        Transform 1-minute OHLC into the strategy's working DataFrame
        (resample if needed, attach indicator columns).
    - `process_strategy_frame(strategy_frame) -> None`
        Inspect the latest row and decide whether to enter / exit.
    - `exit_position(reason)` and `_get_open_position_pnl()`
        Close the current paper position and report MTM PnL. Default stubs
        do nothing so the cutoff handlers never crash on flat workers.
    """

    strategy_name = "Base"
    timeframe = "1"
    poll_seconds = 2
    lots = 1
    max_loss = 0.0
    trading_start_hour = 9
    trading_start_minute = 15
    square_off_hour = 15
    square_off_minute = 15
    # True for a strategy that has no live order path at all (EMA Swing trades futures,
    # the order path knows only options). The live gate then leaves it on paper whatever
    # its settings say. It must NOT be reported as an invalid configuration instead:
    # one invalid strategy switches live off for every other one.
    paper_only = False
    # How often to retry closing a live leg whose entry never acquired a normal
    # strategy-position owner. Slow on purpose -- the broker just returned an
    # incomplete outcome, so hammering it seconds later only burns rate limit.
    ORPHAN_UNWIND_RETRY_SECONDS = 60.0

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Set up the state every strategy thread shares. Subclasses call this first.

        That state is: the thread name, the shared store, stop event and market-data client;
        a per-strategy logger; a flat default paper position; the live-order product type; the
        frame-change signature that skips unchanged candles; P&L counters; a contract resolver;
        the optional Telegram / session-state / dashboard sinks that ``main()`` injects later;
        and the live-mode flag (paper until ``main()`` arms it) with its dashboard toggle mailbox.
        """
        super().__init__(name=f"{self.strategy_name}Thread", daemon=True)
        self.store = store
        self.stop_event = stop_event
        self.broker = broker
        self.log = logging.getLogger(f"{LOGGER_NAME}.{self.strategy_name.lower().replace(' ', '_')}")

        # The active paper position. Subclasses replace this default with a
        # PaperPosition (single-leg) or HedgedPaperPosition (two-leg) as
        # appropriate. The base only checks `self.pos.active` so either type
        # works without further coordination.
        #
        # Typed `Any` HERE and narrowed in each subclass family, because a
        # mutable attribute is invariant: a subclass cannot legally re-declare
        # it as a subtype. Keeping the base loose and the leaves precise gives
        # single-leg workers PaperPosition checking and hedged workers
        # HedgedPaperPosition checking, which is what the comment above always
        # meant. The base itself only ever reads `.active`.
        self.pos: Any = PaperPosition()

        # Every concrete worker family initialises this in its own __init__;
        # intermediate classes such as NextOpenAtmStrategyWorker only ever
        # increment it. Declared here so that shared contract is stated once
        # rather than assumed at each use site.
        self.entry_submit_count: int = 0

        # Broker product code this worker's LIVE orders are sent with. Every
        # worker defaults to the module-wide LIVE_PRODUCT_TYPE (normally
        # "INTRADAY"), so nothing changes for existing strategies. A worker
        # that carries positions overnight (BTST) overrides it with "NORMAL";
        # entry AND exit read this same attribute, because a NORMAL position
        # closed with an INTRADAY order would not net off at the broker.
        self.order_product_type: str = LIVE_PRODUCT_TYPE

        # Latest strategy-frame fingerprint. Workers only re-run when the
        # latest strategy candle changed. Without this gate the fetcher's
        # 2-second polling would force every signal to recompute every poll.
        self.last_processed_frame_signature: tuple[Any, ...] | None = None

        # Synthetic order-id counter (paper-only). Used purely for log audit.
        self.paper_order_counter = 0
        self.completed_trades = 0
        self.realized_pnl = 0.0

        # Each worker gets its own resolver instance. The CSV cache is
        # per-instance because we never share it across threads.
        self.contract_resolver = OptionsContractResolver(
            underlying=UNDERLYING,
            instrument_master_glob=INSTRUMENT_MASTER_GLOB,
            log=self.log,
        )

        # Guards so we never run the same shutdown / pre-open log twice.
        self.cutoff_handled = False
        self.preopen_wait_logged = False
        self._market_data_unhealthy_logged = False
        self._market_data_liquidation_logged = False

        # Optional trade-event sink (a queue.Queue) consumed by the Telegram
        # notifier. main() injects it after construction; it stays None when
        # notifications are disabled, in which case publish_trade_event no-ops.
        self.trade_event_queue: queue.Queue | None = None

        # Optional crash-durable state store (dependencies/session_state.py).
        # main() injects one shared instance after construction; it stays None
        # when SESSION_STATE_ENABLED is false. Every trade event this worker
        # publishes is mirrored into it so a mid-session crash cannot lose the
        # day's realized P&L. Never on a hot path: entries and exits only.
        self.session_state: SessionStateStore | None = None
        # Optional read-only monitoring mirror (dependencies/dashboard_server.py).
        # `main()` injects one shared sink when DASHBOARD_ENABLED and leaves it
        # None otherwise, so with the dashboard off the choke point below costs
        # exactly one attribute read.
        self.dashboard_event_sink: Any | None = None

        # Per-strategy execution mode. Defaults to paper; main() flips this to
        # True after construction when LIVE_TRADING_ENABLED and this strategy's
        # <PREFIX>_LIVE_TRADING are both on. When True, the take-trade logic places
        # real orders on the active broker (see `_place_real_leg`) in addition to
        # the usual paper bookkeeping.
        self.live_trading = False
        # Dashboard live/paper toggle mailbox (ADR-0021). The controller thread
        # only ever writes a REQUEST here; `_apply_pending_live_mode_if_safe`,
        # running on THIS worker's own thread while it is flat, is the only
        # runtime writer of `live_trading` above.
        self.live_mode_slot = LiveModeSlot()
        # Actual session provenance is derived from order outcomes, not merely
        # from the live configuration flag. A live-enabled worker can execute a
        # confirmed broker fill and later take an explicit zero-fill paper
        # fallback, which makes that strategy's daily result MIXED.
        self._execution_modes_seen: set[str] = set()
        self._execution_mode_lock = threading.Lock()
        # Distinguish otherwise-identical legs owned by different worker
        # instances.  A frozen worker may finish its own partial order, but a
        # second worker must never adopt that continuation merely because its
        # strategy name and contract happen to match.
        self._execution_owner_id = uuid.uuid4().hex[:8].upper()

        # MAT-101: an ambiguous broker reply can mean real exposure exists even
        # though the process did not receive a final fill state.  Freeze NEW live
        # entries for this worker until MAT-102 reconciliation (or an operator)
        # proves the account state.  Exit/recovery orders remain available so an
        # already-known position can still be reduced.
        self._live_execution_frozen = False
        self._live_execution_freeze_reason = ""
        # A PARTIAL/UNKNOWN exit must not be retried at the original full
        # quantity: the first request may already have reduced the position.
        # Keep only a path marker here; MAT-102 will replace it with reconciled
        # per-leg remaining quantities.
        self._indeterminate_exit_paths: set[tuple[str, str, str]] = set()

        # Quantity-bearing live legs whose entry never acquired a normal
        # PaperPosition/HedgedPaperPosition owner. Each entry retains the
        # original leg dict and immutable ledger state. The worker closes these
        # with the opposite side on a slow cadence and at shutdown, so recovery
        # does not depend on a repeated signal or a human spotting an alert.
        self._orphan_live_legs: list[dict] = []
        self._next_orphan_retry_ts = 0.0

        # Stopping a thread is not proof that its broker exposure is flat.  The
        # lifecycle therefore survives a set ``stop_event`` and keeps this
        # worker alive through close/reconcile retries before it may report
        # STOPPED.  Each worker owns one lifecycle so a strategy-specific
        # max-loss does not silently stop the other strategies.
        self.lifecycle = TradingLifecycle()
        self._shutdown_summary_logged = False

    @staticmethod
    def _synthetic_order_result(
        quantity: int,
        status: OrderStatus,
        reason: str,
        *,
        order_id: str = "",
        broker_state: str = "LOCAL",
        filled_quantity: int | None = None,
    ) -> OrderResult:
        """Build a quantity-safe local result for a path with no broker payload."""

        requested = max(0, int(quantity))
        if filled_quantity is None:
            filled = requested if status is OrderStatus.FILLED else 0
        else:
            filled = min(requested, max(0, int(filled_quantity)))
        return OrderResult(
            order_id=str(order_id),
            requested_quantity=requested,
            filled_quantity=filled,
            remaining_quantity=requested - filled,
            status=status,
            broker_state=broker_state,
            reason=reason,
        )

    @staticmethod
    def _is_confirmed_fill(result: OrderResult) -> bool:
        """Return True only when the entire requested quantity is confirmed filled."""

        return (
            result.status is OrderStatus.FILLED
            and result.requested_quantity > 0
            and result.filled_quantity == result.requested_quantity
            and result.remaining_quantity == 0
        )

    @staticmethod
    def _is_explicit_zero_fill_rejection(result: OrderResult) -> bool:
        """Return True only for the one live-entry outcome safe for paper fallback."""

        return (
            result.status is OrderStatus.REJECTED
            and result.requested_quantity > 0
            and result.filled_quantity == 0
            and result.remaining_quantity == result.requested_quantity
        )

    @staticmethod
    def _live_order_path_key(side: str, leg: dict) -> tuple[str, str, str]:
        """Identify one leg/side path without requiring a broker symbol lookup."""

        contract = str(leg.get("dhan_symbol") or "").strip()
        if not contract:
            contract = "|".join(str(leg.get(name, "")) for name in ("expiry", "option_type", "strike"))
        return (
            str(side).upper().strip(),
            str(leg.get("underlying", UNDERLYING)).upper().strip(),
            contract,
        )

    def _mark_indeterminate_exit_path(self, side: str, leg: dict) -> None:
        """Block duplicate full-size exits until reconciliation supplies quantity."""

        self._indeterminate_exit_paths.add(self._live_order_path_key(side, leg))

    def _entry_outcome_allows_position(
        self,
        result: OrderResult,
        live_leg: LiveLegState | None = None,
    ) -> bool:
        """Say whether strategy bookkeeping may create a position after an entry."""

        if live_leg is not None:
            return live_leg.entry_complete or (
                live_leg.broker_confirmed_flat and self._is_explicit_zero_fill_rejection(result)
            )
        return self._is_confirmed_fill(result) or self._is_explicit_zero_fill_rejection(result)

    def _frozen_companion_entry_is_authorized(
        self,
        leg: dict,
        *,
        broker_symbol: str,
        opening_side: str,
    ) -> bool:
        """Allow only a broker-confirmed anchor's planned basket companion.

        A partial first leg freezes all unrelated entries.  Once that exact leg
        finishes, however, the correlated hedge/main, NIFTY/BNF mirror, or
        CE/PE strangle companion still has to be submitted for the basket to
        reach its intended state.  This narrow exception requires the same
        worker owner, strategy and correlation, a known role transition, and no
        unresolved order from a different basket.
        """

        correlation_id = str(leg.get("correlation_id") or "").upper().strip()
        role = str(leg.get("role") or "").upper().strip()[:1]
        opening_side = str(opening_side).upper().strip()
        if not re.fullmatch(r"[A-Z0-9]{8}", correlation_id):
            return False
        # Each tuple is (completed anchor's role, companion's role, anchor's
        # opening side, companion's opening side) -- the ONLY basket shapes
        # this runner ever builds:
        #   H -> M : protective hedge BUY confirmed, now the main short SELL
        #            (the hedged-puts / Delta-0.2 spread order of operations);
        #   N -> B : NIFTY leg BUY confirmed, now the equal-lot BankNIFTY
        #            mirror BUY (SL Hunting basket);
        #   C -> P : strangle CE BUY confirmed, now its PE BUY twin.
        # Anything not in this table is a brand-new exposure, which a frozen
        # account must never accept.
        allowed_transitions = {
            ("H", "M", "BUY", "SELL"),
            ("N", "B", "BUY", "BUY"),
            ("C", "P", "BUY", "BUY"),
        }
        active_states = self.store.execution_ledger.active_states()
        freeze_ids, freeze_unattributed = self.store.execution_safety.freeze_attribution_snapshot()
        if freeze_unattributed or not freeze_ids:
            return False
        for exposure_id in freeze_ids:
            try:
                freeze_state = self.store.execution_ledger.get(exposure_id)
            except KeyError:
                return False
            if not (
                freeze_state.spec.strategy == self.strategy_name
                and freeze_state.spec.owner_id == self._execution_owner_id
                and freeze_state.spec.correlation_id == correlation_id
            ):
                return False
        return any(
            state.entry_complete
            and state.spec.symbol != broker_symbol
            and (
                state.spec.role,
                role,
                state.spec.opening_side,
                opening_side,
            )
            in allowed_transitions
            and state.spec.strategy == self.strategy_name
            and state.spec.owner_id == self._execution_owner_id
            and state.spec.correlation_id == correlation_id
            for state in active_states
        )

    def _register_live_leg(
        self,
        leg: dict,
        *,
        broker_symbol: str,
        opening_side: str,
        allow_new: bool = True,
    ) -> LiveLegState | None:
        """Register one quantity-bearing live leg before its first submission.

        The same unfinished state is reused when a strategy emits the same signal
        again after a terminal partial fill.  A new eight-character correlation
        id is generated only for a genuinely new basket.
        """

        existing = leg.get("live_leg")
        if isinstance(existing, LiveLegState):
            refreshed = self.store.execution_ledger.get(existing.exposure_id)
            leg["live_leg"] = refreshed
            leg["quantity"] = refreshed.spec.target_quantity
            return refreshed
        correlation_id = str(leg.get("correlation_id") or "").upper().strip()
        if not re.fullmatch(r"[A-Z0-9]{8}", correlation_id):
            correlation_id = uuid.uuid4().hex[:8].upper()
            leg["correlation_id"] = correlation_id
        role = str(leg.get("role") or "N").upper().strip()[:1] or "N"
        expiry = leg.get("expiry")
        if expiry is not None and not isinstance(expiry, date):
            raise ValueError("live leg expiry must be a date or None")
        spec = LegSpec(
            strategy=self.strategy_name,
            correlation_id=correlation_id,
            role=role,
            underlying=str(leg.get("underlying") or UNDERLYING),
            symbol=broker_symbol,
            option_type=str(leg.get("option_type") or ""),
            strike=float(leg.get("strike", 0.0)),
            expiry=expiry,
            opening_side=opening_side,
            target_quantity=int(leg["quantity"]),
            owner_id=self._execution_owner_id,
        )
        state = self.store.execution_ledger.find_unfinished(spec)
        if state is None:
            if not allow_new:
                return None
            state = self.store.execution_ledger.register(spec)
        leg["live_leg"] = state
        # A rebuilt strategy dictionary may carry a newly calculated lot count,
        # but an unfinished broker exposure keeps its original target.  Make the
        # ledger target authoritative for all later position/PnL bookkeeping.
        leg["quantity"] = state.spec.target_quantity
        # Preserve the authoritative correlation when register() found an older
        # unfinished state created by a previous signal invocation.
        leg["correlation_id"] = state.spec.correlation_id
        return state

    def _current_attempt_result(self, state: LiveLegState, reason: str) -> OrderResult:
        """Return the latest cumulative evidence without inventing a new order."""

        attempt = state.latest_attempt
        if attempt is None:
            return self._synthetic_order_result(
                state.spec.target_quantity,
                OrderStatus.UNKNOWN,
                reason,
                broker_state="NO_ORDER_ATTEMPT",
            )
        return OrderResult(
            order_id=attempt.order_id,
            requested_quantity=attempt.requested_quantity,
            filled_quantity=attempt.filled_quantity,
            remaining_quantity=attempt.remaining_quantity,
            status=attempt.status,
            broker_state=attempt.broker_state,
            reason=reason,
            average_fill_price=attempt.average_fill_price,
        )

    def _refresh_live_leg_attempt(self, leg: dict) -> OrderResult | None:
        """Poll a non-terminal broker order once and apply cumulative fill deltas."""

        state = leg.get("live_leg")
        if not isinstance(state, LiveLegState):
            raise ValueError("live leg state is required for broker reconciliation")
        state = self.store.execution_ledger.get(state.exposure_id)
        leg["live_leg"] = state
        attempt = state.latest_attempt
        if attempt is None or attempt.terminal:
            return None
        if execution_client is None or not attempt.order_id:
            return self._current_attempt_result(
                state,
                "The previous broker order remains indeterminate and cannot be retried safely.",
            )
        try:
            result = execution_client.get_order_status(
                attempt.order_id,
                requested_quantity=attempt.requested_quantity,
            )
            if not isinstance(result, OrderResult):
                return self._current_attempt_result(
                    state,
                    "Broker status query returned an untyped result; quantity remains indeterminate.",
                )
            handle = state.latest_attempt_handle
            if handle is None:  # pragma: no cover - guarded by ``attempt`` above.
                raise RuntimeError("live leg lost its current attempt identity")
            refreshed = self.store.execution_ledger.apply_result(handle, result)
            leg["live_leg"] = refreshed
            return result
        except Exception as exc:  # noqa: BLE001 - fail closed around broker state
            return self._current_attempt_result(
                state,
                f"Broker status refresh failed; quantity remains indeterminate: {exc}",
            )

    def _try_unfreeze_after_flat_reconciliation(self) -> bool:
        """Resume entries only when every tracked leg and both broker books are flat."""

        # A leg a strategy deliberately carries overnight (BTST) stays active in
        # the ledger until its next-morning exit. It must not pin a freeze for
        # the whole session, so a carried id whose entry is cleanly complete
        # (fully open, nothing pending, no exit started) is left out here; the
        # account audit below still has to excuse it at its exact quantity.
        carried_ids = self.store.carried_exposure_ids
        blocking = [
            state
            for state in self.store.execution_ledger.active_states()
            if not (state.exposure_id in carried_ids and state.entry_complete)
        ]
        if blocking:
            return False
        client = execution_client
        if client is None:
            return False
        audit = _audit_live_account(client, self.store)
        if not audit.safe_to_enable_live:
            return False
        recover = getattr(client, "recover_after_reconciliation", None)
        if callable(recover):
            try:
                if recover() is not True:
                    return False
            except Exception:  # noqa: BLE001 - broker recovery must fail closed.
                return False
        self.store.execution_safety.unfreeze_entries_after_reconciliation()
        self._live_execution_frozen = False
        self._live_execution_freeze_reason = ""
        self.log.warning(
            "BROKER RECONCILIATION COMPLETE | all tracked legs and broker books are flat; new live entries may resume."
        )
        return True

    def _start_execution_reconciliation(
        self,
        result: OrderResult,
        attempt_handle: OrderAttemptHandle | None = None,
    ) -> None:
        """Probe broker order/position books once after ambiguous exposure.

        This pass records evidence but intentionally cannot unfreeze entries or
        infer remaining quantities.  Those state-changing decisions require the
        per-leg reconciliation model introduced by MAT-102.
        """

        coordinator = self.store.execution_safety
        if not coordinator.try_start_reconciliation():
            return

        # Capture the client now.  Tests and diagnostics may patch the module
        # global only for the duration of the order call, while this probe runs
        # on a daemon thread immediately afterwards.
        client = execution_client

        def probe() -> None:
            status_summary = "not queried (no order id)"
            orders_summary = "not queried"
            positions_summary = "not queried"
            try:
                if client is None:
                    self.log.error(
                        "BROKER RECONCILIATION BLOCKED | execution client is unavailable; live entries remain frozen."
                    )
                    return

                if result.order_id:
                    try:
                        status = client.get_order_status(
                            result.order_id,
                            requested_quantity=result.requested_quantity,
                        )
                        if attempt_handle is not None and isinstance(status, OrderResult):
                            # A synchronous retry may already own a newer
                            # attempt. The ledger rejects this late result; the
                            # probe still reports its evidence below.
                            with contextlib.suppress(KeyError, RuntimeError, ValueError):
                                self.store.execution_ledger.apply_result(
                                    attempt_handle,
                                    status,
                                )
                        status_summary = (
                            f"{status.status.value} filled={status.filled_quantity} "
                            f"remaining={status.remaining_quantity} state={status.broker_state}"
                        )
                    except Exception as exc:  # noqa: BLE001 - evidence probe must continue
                        status_summary = f"indeterminate ({exc})"

                try:
                    open_orders = client.list_open_orders()
                    orders_summary = (
                        f"indeterminate ({open_orders.reason})"
                        if open_orders.is_indeterminate
                        else f"{len(open_orders.items)} open"
                    )
                except Exception as exc:  # noqa: BLE001 - still query positions
                    orders_summary = f"indeterminate ({exc})"

                try:
                    open_positions = client.list_open_positions()
                    positions_summary = (
                        f"indeterminate ({open_positions.reason})"
                        if open_positions.is_indeterminate
                        else f"{len(open_positions.items)} open"
                    )
                except Exception as exc:  # noqa: BLE001 - report all collected evidence
                    positions_summary = f"indeterminate ({exc})"

                self.log.error(
                    "BROKER RECONCILIATION SNAPSHOT | order_id=%s status=%s | "
                    "orders=%s | positions=%s | live entries remain FROZEN pending "
                    "quantity-aware reconciliation.",
                    result.order_id or "UNKNOWN",
                    status_summary,
                    orders_summary,
                    positions_summary,
                )
            finally:
                coordinator.finish_reconciliation_pass()

        threading.Thread(
            target=probe,
            name="BrokerReconciliationProbe",
            daemon=True,
        ).start()

    def _freeze_live_entries(self, result: OrderResult, *, side: str, leg: dict) -> None:
        """Stop new live entries and publish the broker evidence for reconciliation."""

        self._live_execution_frozen = True
        if not self._live_execution_freeze_reason:
            self._live_execution_freeze_reason = result.reason
        live_state = leg.get("live_leg")
        exposure_id = live_state.exposure_id if isinstance(live_state, LiveLegState) else ""
        self.store.execution_safety.freeze_entries(result.reason, exposure_id)
        self.log.error(
            "INDETERMINATE LIVE EXPOSURE | %s %s | status=%s order_id=%s "
            "requested=%s filled=%s remaining=%s | %s | NEW live entries FROZEN.",
            self.strategy_name,
            side,
            result.status.value,
            result.order_id or "UNKNOWN",
            result.requested_quantity,
            result.filled_quantity,
            result.remaining_quantity,
            result.reason,
        )
        self.publish_trade_event(
            {
                "action": "INDETERMINATE_EXPOSURE",
                "mode": "LIVE_INDETERMINATE",
                "side": side,
                "symbol": leg.get("dhan_symbol", ""),
                "option_type": leg.get("option_type", ""),
                "strike": leg.get("strike"),
                "order_id": result.order_id,
                "requested_quantity": result.requested_quantity,
                "filled_quantity": result.filled_quantity,
                "remaining_quantity": result.remaining_quantity,
                "status": result.status.value,
                "broker_state": result.broker_state,
                "reason": result.reason,
            }
        )
        attempt_handle = live_state.latest_attempt_handle if isinstance(live_state, LiveLegState) else None
        self._start_execution_reconciliation(result, attempt_handle)

    def _place_real_leg(self, side: str, leg: dict, *, opens_exposure: bool) -> OrderResult:
        """Route one leg, serializing only orders that can increase exposure.

        The shared lease closes the check-then-submit race across strategy
        workers.  It is held until an ambiguous result freezes the coordinator,
        so a queued worker must observe the freeze before it can reach a broker.
        Reducing exits deliberately bypass this lease.
        """

        if opens_exposure and self.live_trading and not self.lifecycle.snapshot().entry_allowed:
            try:
                quantity = int(leg["quantity"])
            except (KeyError, TypeError, ValueError):
                quantity = 0
            return self._synthetic_order_result(
                quantity,
                OrderStatus.UNKNOWN,
                "New live entry was not submitted because this worker is in flatten-then-stop shutdown.",
                broker_state="ENTRY_BLOCKED",
            )

        if not opens_exposure or not self.live_trading:
            return self._place_real_leg_with_entry_lease(
                side,
                leg,
                opens_exposure=opens_exposure,
            )

        try:
            quantity = int(leg["quantity"])
        except (KeyError, TypeError, ValueError):
            quantity = 0
        coordinator = self.store.execution_safety
        if not coordinator.acquire_entry_submission_lease(timeout=10.0):
            return self._synthetic_order_result(
                quantity,
                OrderStatus.UNKNOWN,
                "New live entry was not submitted because the shared execution "
                "lease did not become available within 10 seconds.",
                broker_state="ENTRY_LEASE_TIMEOUT",
            )
        try:
            return self._place_real_leg_with_entry_lease(
                side,
                leg,
                opens_exposure=opens_exposure,
            )
        finally:
            coordinator.release_entry_submission_lease()

    def _place_real_leg_with_entry_lease(
        self,
        side: str,
        leg: dict,
        *,
        opens_exposure: bool,
    ) -> OrderResult:
        """
        Send ONE real buy/sell order to the active broker for a single option ("leg").

        This is the bridge between "paper" and "real".  It always returns the
        shared :class:`OrderResult`; a broker acknowledgement, dictionary, or
        truthy value is never treated as proof of a fill.

        `leg` is a dict describing the option:
            {"option_type": "CE"/"PE", "strike": float, "expiry": date,
             "quantity": int, "dhan_symbol": str}
        The broker order symbol is built/resolved by the client's
        `resolve_option_symbol` from the contract details.

        ``opens_exposure`` distinguishes entries from exits/recovery.  Once a
        PARTIAL or UNKNOWN outcome freezes this worker, new live entries are
        blocked while risk-reducing exit attempts remain possible.
        """
        try:
            quantity = int(leg["quantity"])
        except (KeyError, TypeError, ValueError):
            quantity = 0

        if not self.live_trading and opens_exposure:
            return self._synthetic_order_result(
                quantity,
                OrderStatus.FILLED,
                "Paper mode: no broker order was submitted.",
                broker_state="PAPER",
            )

        if quantity <= 0:
            return self._synthetic_order_result(
                quantity,
                OrderStatus.REJECTED,
                "Order was not submitted because quantity was not positive.",
                broker_state="LOCAL_VALIDATION_REJECTED",
            )

        dhan_symbol = leg.get("dhan_symbol", "")
        if execution_client is None:
            self.log.warning(
                "REAL ORDER SKIPPED (no %s client) | %s %s qty=%s dhan=%s | falling back to paper.",
                LIVE_BROKER,
                self.strategy_name,
                side,
                quantity,
                dhan_symbol,
            )
            return self._synthetic_order_result(
                quantity,
                OrderStatus.REJECTED,
                f"Order was not submitted because the {LIVE_BROKER} client is unavailable.",
                broker_state="LOCAL_NOT_SUBMITTED",
            )
        # Resolve the broker's order symbol for this contract before ordering.
        # A leg may name its own underlying (the SL Hunting BankNIFTY mirror);
        # everything else defaults to the NIFTY constant as before.
        try:
            broker_symbol = execution_client.resolve_option_symbol(
                underlying=leg.get("underlying", UNDERLYING),
                expiry=leg.get("expiry"),
                option_type=leg.get("option_type", ""),
                strike=leg.get("strike", 0.0),
            )
        except Exception as exc:
            self.log.warning(
                "REAL ORDER SKIPPED (%s symbol resolution raised) | %s %s dhan=%s | %s",
                LIVE_BROKER,
                self.strategy_name,
                side,
                dhan_symbol,
                exc,
            )
            return self._synthetic_order_result(
                quantity,
                OrderStatus.REJECTED,
                f"Order was not submitted because {LIVE_BROKER} symbol resolution raised: {exc}",
                broker_state="LOCAL_NOT_SUBMITTED",
            )
        if not broker_symbol:
            self.log.warning(
                "REAL ORDER SKIPPED (%s symbol not found) | %s %s strike=%s %s dhan=%s | falling back to paper.",
                LIVE_BROKER,
                self.strategy_name,
                side,
                leg.get("strike"),
                leg.get("option_type"),
                dhan_symbol,
            )
            return self._synthetic_order_result(
                quantity,
                OrderStatus.REJECTED,
                f"Order was not submitted because {LIVE_BROKER} symbol resolution failed.",
                broker_state="LOCAL_NOT_SUBMITTED",
            )
        # ADR-0023: never open exposure on the very contract of a carried leg the
        # account audit excused. The broker would keep the two apart by product,
        # but then one contract would carry both the operator's position and the
        # runner's. Refused exactly like an unresolvable symbol: nothing is sent,
        # and this one trade falls back to paper. Exits are never refused.
        if opens_exposure and broker_symbol in getattr(self.store, "declared_carried_symbols", frozenset()):
            self.log.warning(
                "REAL ORDER SKIPPED (declared carried leg) | %s %s sym=%s dhan=%s | this "
                "contract is one of the operator's carried legs in the same account; "
                "falling back to paper.",
                self.strategy_name,
                side,
                broker_symbol,
                dhan_symbol,
            )
            return self._synthetic_order_result(
                quantity,
                OrderStatus.REJECTED,
                "Order was not submitted because this contract is a declared carried leg in the same broker account.",
                broker_state="LOCAL_NOT_SUBMITTED",
            )

        shared_frozen, shared_reason = self.store.execution_safety.entry_freeze_snapshot()
        if opens_exposure:
            # A frozen account may reconcile/finish an already-registered leg,
            # but it must never register a different exposure.  find_unfinished
            # uses the resolved broker symbol, role and opening side, so another
            # worker cannot masquerade as the continuation.
            companion_authorized = shared_frozen and self._frozen_companion_entry_is_authorized(
                leg,
                broker_symbol=broker_symbol,
                opening_side=str(side).upper().strip(),
            )
            state = self._register_live_leg(
                leg,
                broker_symbol=broker_symbol,
                opening_side=str(side).upper().strip(),
                allow_new=not shared_frozen or companion_authorized,
            )
            if state is None:
                self._live_execution_frozen = True
                if not self._live_execution_freeze_reason:
                    self._live_execution_freeze_reason = shared_reason
                return self._synthetic_order_result(
                    quantity,
                    OrderStatus.UNKNOWN,
                    "New live entry blocked: the shared broker session has unresolved "
                    "exposure. Original reason: "
                    f"{shared_reason or self._live_execution_freeze_reason}",
                    broker_state="ENTRY_FROZEN",
                )
        else:
            state = leg.get("live_leg")
            if not isinstance(state, LiveLegState):
                return self._synthetic_order_result(
                    quantity,
                    OrderStatus.REJECTED,
                    "Reducing order was not submitted because the position has no quantity-bearing live leg state.",
                    broker_state="LOCAL_LIVE_STATE_MISSING",
                )
            state = self.store.execution_ledger.get(state.exposure_id)
            leg["live_leg"] = state

        refreshed_result = self._refresh_live_leg_attempt(leg)
        state = leg["live_leg"]
        if state.latest_attempt is not None and not state.latest_attempt.terminal:
            result = refreshed_result or self._current_attempt_result(
                state,
                "The previous broker order remains non-terminal; duplicate submission blocked.",
            )
            self._freeze_live_entries(result, side=side, leg=leg)
            return result

        # Idempotent callers may revisit a leg after a status refresh completed
        # it. Return a local success and do not submit duplicate quantity.
        if opens_exposure and state.entry_complete:
            return self._synthetic_order_result(
                state.spec.target_quantity,
                OrderStatus.FILLED,
                "Tracked live entry is already broker-confirmed complete.",
                order_id=(state.latest_attempt.order_id if state.latest_attempt else ""),
                broker_state="ALREADY_OPEN",
            )
        if not opens_exposure and state.broker_confirmed_flat:
            self._try_unfreeze_after_flat_reconciliation()
            return self._synthetic_order_result(
                state.spec.target_quantity,
                OrderStatus.FILLED,
                "Tracked live leg is already broker-confirmed flat.",
                order_id=(state.latest_attempt.order_id if state.latest_attempt else ""),
                broker_state="ALREADY_FLAT",
            )

        submit_quantity = state.safe_open_retry_quantity if opens_exposure else state.safe_close_retry_quantity
        if submit_quantity <= 0:
            result = self._current_attempt_result(
                state,
                "No broker-safe retry quantity is currently available.",
            )
            self._freeze_live_entries(result, side=side, leg=leg)
            return result

        intent = OrderIntent.OPEN if opens_exposure else OrderIntent.CLOSE
        try:
            attempt_handle = self.store.execution_ledger.start_attempt(
                state.exposure_id,
                intent,
                submit_quantity,
            )
            state = self.store.execution_ledger.get(state.exposure_id)
            leg["live_leg"] = state
        except (KeyError, RuntimeError, ValueError) as exc:
            result = self._current_attempt_result(
                state,
                f"Execution ledger refused an unsafe broker submission: {exc}",
            )
            self._freeze_live_entries(result, side=side, leg=leg)
            return result

        if opens_exposure:
            # Shutdown or broker-wide reconciliation may begin after the leg
            # and attempt were staged but before the adapter call.  Recheck at
            # the final broker boundary so that race cannot leak a new BUY.
            shared_frozen, shared_reason = self.store.execution_safety.entry_freeze_snapshot()
            companion_authorized = shared_frozen and self._frozen_companion_entry_is_authorized(
                leg,
                broker_symbol=broker_symbol,
                opening_side=str(side).upper().strip(),
            )
            freeze_ids, _freeze_unattributed = self.store.execution_safety.freeze_attribution_snapshot()
            continuation_authorized = state.exposure_id in freeze_ids
            lifecycle_allows_entry = self.lifecycle.snapshot().entry_allowed
            if not lifecycle_allows_entry or (
                shared_frozen and not continuation_authorized and not companion_authorized
            ):
                # Close the locally staged attempt with zero-fill terminal
                # evidence.  The returned UNKNOWN deliberately prevents the
                # caller from converting this shutdown race into paper entry.
                local_rejection = self._synthetic_order_result(
                    submit_quantity,
                    OrderStatus.REJECTED,
                    "The staged entry was cancelled locally before broker submission.",
                    broker_state="LOCAL_ENTRY_ABORTED",
                )
                state = self.store.execution_ledger.apply_result(
                    attempt_handle,
                    local_rejection,
                )
                leg["live_leg"] = state
                return self._synthetic_order_result(
                    submit_quantity,
                    OrderStatus.UNKNOWN,
                    "New live entry was not submitted because shutdown or "
                    "broker reconciliation blocked the final submission boundary. "
                    f"{shared_reason}",
                    broker_state="ENTRY_BLOCKED",
                )

        try:
            raw_result = execution_client.place_market_order(
                symbol=broker_symbol,
                side=side,
                quantity=submit_quantity,
                exchange_segment=LIVE_EXCHANGE_SEGMENT,
                product_type=self.order_product_type,
                order_tag=attempt_handle.order_tag,
            )
            if isinstance(raw_result, OrderResult):
                result = raw_result
            else:
                # MAT-101 deliberately drops compatibility with raw dictionaries
                # and order IDs.  Preserve an ID when the legacy client can expose
                # one, but the terminal state remains UNKNOWN.
                try:
                    legacy_order_id = execution_client.extract_order_id(raw_result)
                except Exception:  # noqa: BLE001 - compatibility evidence is best-effort
                    legacy_order_id = ""
                result = self._synthetic_order_result(
                    submit_quantity,
                    OrderStatus.UNKNOWN,
                    "Execution client returned a legacy/untyped result; fill state is unknown.",
                    order_id=legacy_order_id,
                    broker_state="UNTYPED_RESULT",
                )

            # An adapter returning a different requested quantity is not safe to
            # reinterpret.  Preserve usable fill evidence and fail closed.
            if result.requested_quantity != submit_quantity:
                usable_filled = result.filled_quantity if 0 <= result.filled_quantity <= submit_quantity else 0
                result = self._synthetic_order_result(
                    submit_quantity,
                    OrderStatus.UNKNOWN,
                    "Broker result quantity did not match the submitted quantity. "
                    f"Adapter reported requested={result.requested_quantity}. {result.reason}",
                    order_id=result.order_id,
                    broker_state=result.broker_state or "QUANTITY_MISMATCH",
                    filled_quantity=usable_filled,
                )

            # The ledger validates the attempt identity and applies only the
            # cumulative fill delta.  Its returned immutable snapshot is the
            # sole authority for all subsequent strategy decisions.
            state = self.store.execution_ledger.apply_result(
                attempt_handle,
                result,
            )
            leg["live_leg"] = state

            completed = state.entry_complete if opens_exposure else state.broker_confirmed_flat
            if completed:
                self.log.info(
                    "REAL ORDER FILLED | %s %s %s qty=%s sym=%s (dhan=%s) | OrderId=%s",
                    LIVE_BROKER,
                    self.strategy_name,
                    side,
                    submit_quantity,
                    broker_symbol,
                    dhan_symbol,
                    result.order_id or "UNKNOWN",
                )
                if not opens_exposure:
                    self._try_unfreeze_after_flat_reconciliation()
            elif opens_exposure and state.broker_confirmed_flat and self._is_explicit_zero_fill_rejection(result):
                self.log.warning(
                    "REAL ORDER REJECTED WITH ZERO FILL | %s %s %s qty=%s sym=%s | %s",
                    LIVE_BROKER,
                    self.strategy_name,
                    side,
                    submit_quantity,
                    broker_symbol,
                    result.reason,
                )
            else:
                # Invalid status/quantity combinations are just as unsafe as an
                # explicit UNKNOWN response.  Convert them before alerting.
                self._freeze_live_entries(result, side=side, leg=leg)
            return result
        except Exception as exc:
            result = self._synthetic_order_result(
                submit_quantity,
                OrderStatus.UNKNOWN,
                f"Execution client raised after order submission may have started: {exc}",
                broker_state="CLIENT_EXCEPTION",
            )
            try:
                state = self.store.execution_ledger.apply_result(
                    attempt_handle,
                    result,
                )
                leg["live_leg"] = state
            except (KeyError, RuntimeError, ValueError):
                # The attempt was already registered before the adapter call, so
                # exposure remains indeterminate even if malformed evidence could
                # not be attached. Never attempt an automatic duplicate here.
                pass
            self._freeze_live_entries(result, side=side, leg=leg)
            return result

    def _exec_mode_tag(
        self,
        result: OrderResult,
        *,
        live_legs_open: bool = True,
        is_exit: bool = False,
    ) -> str:
        """
        Return a short label describing how a trade was actually executed, used in
        logs and Telegram messages so you can tell real fills from paper ones:
        - "PAPER"          : strategy is in paper mode.
        - "LIVE"           : live mode and the requested quantity filled.
        - "PAPER_FALLBACK" : a live entry was explicitly rejected with zero
                             fill, or the position being closed never had live legs.
        - "LIVE_REJECTED"  : a live exit was explicitly rejected with zero fill;
                             the broker position remains open.
        - "LIVE_INDETERMINATE": partial or unknown broker exposure.

        `live_legs_open` matters for EXITS: a live worker closing a position whose
        entry fell back to paper sends NO broker order (there is nothing to close).
        Passing `live_legs_open=False` labels that as PAPER_FALLBACK instead of
        LIVE, so an operator is never told a broker leg was closed when it was
        deliberately skipped. Exit callers also pass ``is_exit=True`` so an
        explicit rejection cannot be mistaken for a paper fallback.
        """
        if not self.live_trading and not (is_exit and live_legs_open):
            return "PAPER"
        if not live_legs_open:
            return "PAPER_FALLBACK"
        if self._is_confirmed_fill(result):
            return "LIVE"
        if self._is_explicit_zero_fill_rejection(result):
            return "LIVE_REJECTED" if is_exit else "PAPER_FALLBACK"
        return "LIVE_INDETERMINATE"

    def _prepare_hedged_live_legs(self, main_leg: dict, hedge_leg: dict) -> None:
        """Give both spread legs one correlation id and distinct broker roles."""

        correlation_id = ""
        for leg in (main_leg, hedge_leg):
            state = leg.get("live_leg")
            candidate = (
                state.spec.correlation_id
                if isinstance(state, LiveLegState)
                else str(leg.get("correlation_id") or "").upper().strip()
            )
            if re.fullmatch(r"[A-Z0-9]{8}", candidate):
                correlation_id = candidate
                break
        if not correlation_id:
            correlation_id = uuid.uuid4().hex[:8].upper()
        main_leg["correlation_id"] = correlation_id
        main_leg["role"] = "M"
        hedge_leg["correlation_id"] = correlation_id
        hedge_leg["role"] = "H"

    def _track_orphan_live_leg(self, leg: dict) -> None:
        """Retain one quantity-bearing leg that has no strategy-position owner."""

        state = leg.get("live_leg")
        if not isinstance(state, LiveLegState) or state.broker_confirmed_flat:
            return
        record = dict(leg)
        for index, existing in enumerate(self._orphan_live_legs):
            existing_state = existing.get("live_leg")
            if isinstance(existing_state, LiveLegState) and existing_state.exposure_id == state.exposure_id:
                self._orphan_live_legs[index] = record
                break
        else:
            self._orphan_live_legs.append(record)
        self._next_orphan_retry_ts = time.monotonic() + self.ORPHAN_UNWIND_RETRY_SECONDS

    def _untrack_orphan_live_leg(self, leg: dict) -> None:
        """Remove a leg once a normal strategy position has adopted its state."""

        state = leg.get("live_leg")
        if not isinstance(state, LiveLegState):
            return
        self._orphan_live_legs = [
            existing
            for existing in self._orphan_live_legs
            if not (
                isinstance(existing.get("live_leg"), LiveLegState)
                and existing["live_leg"].exposure_id == state.exposure_id
            )
        ]

    def _place_real_hedged_entry(self, main_leg: dict, hedge_leg: dict) -> OrderResult:
        """
        Open a real two-leg "hedged" position (sell one option, buy a cheaper one
        for protection). Each leg is a dict like in `_place_real_leg`.

        We BUY the protective hedge FIRST, then SELL the main leg. Why that order?
        If only one leg fills, being left holding a bought option (defined, small
        risk) is far safer than being left with a naked short (unlimited risk).
        Returns the decisive typed result.  Paper fallback is possible only when
        no exposure remains after an explicit zero-fill rejection.
        """
        if not self.live_trading:
            return self._synthetic_order_result(
                int(main_leg.get("quantity", 0)),
                OrderStatus.FILLED,
                "Paper mode: no hedged broker entry was submitted.",
                broker_state="PAPER",
            )
        self._prepare_hedged_live_legs(main_leg, hedge_leg)
        hedge_result = self._place_real_leg("BUY", hedge_leg, opens_exposure=True)
        hedge_state = hedge_leg.get("live_leg")
        if not (isinstance(hedge_state, LiveLegState) and hedge_state.entry_complete):
            if isinstance(hedge_state, LiveLegState) and hedge_state.exposure_possible:
                self._track_orphan_live_leg(hedge_leg)
            if (
                isinstance(hedge_state, LiveLegState)
                and hedge_state.confirmed_live_quantity > 0
                and self._is_explicit_zero_fill_rejection(hedge_result)
            ):
                return self._synthetic_order_result(
                    hedge_state.spec.target_quantity,
                    OrderStatus.PARTIAL,
                    "The unfinished hedge retry was rejected, but confirmed long "
                    "exposure from an earlier partial fill remains open.",
                    order_id=hedge_result.order_id,
                    broker_state="HEDGED_ENTRY_PARTIAL",
                    filled_quantity=hedge_state.confirmed_live_quantity,
                )
            return hedge_result

        # A retry may have found an older unfinished hedge.  Its ledger
        # correlation is authoritative for the short leg in the same basket.
        main_leg["correlation_id"] = hedge_state.spec.correlation_id

        main_result = self._place_real_leg("SELL", main_leg, opens_exposure=True)
        main_state = main_leg.get("live_leg")
        if not (isinstance(main_state, LiveLegState) and main_state.entry_complete):
            main_known_flat = main_state is None or (
                isinstance(main_state, LiveLegState) and main_state.broker_confirmed_flat
            )
            if not (main_known_flat and self._is_explicit_zero_fill_rejection(main_result)):
                # A partial/unknown short may exist.  Keep the confirmed hedge in
                # place rather than risking a naked short by unwinding it.
                if isinstance(main_state, LiveLegState) and main_state.exposure_possible:
                    # Track the short first so a forced sweep buys it back before
                    # selling the protective long hedge.
                    self._untrack_orphan_live_leg(hedge_leg)
                    self._track_orphan_live_leg(main_leg)
                self._track_orphan_live_leg(hedge_leg)
                if (
                    isinstance(main_state, LiveLegState)
                    and main_state.confirmed_live_quantity > 0
                    and self._is_explicit_zero_fill_rejection(main_result)
                ):
                    # The *retry* was rejected, not the quantity filled by an
                    # earlier attempt.  Returning REJECTED here would let generic
                    # entry code misclassify the basket as a paper fallback.
                    return self._synthetic_order_result(
                        main_state.spec.target_quantity,
                        OrderStatus.PARTIAL,
                        "The unfinished main-leg retry was rejected, but confirmed "
                        "short exposure from an earlier partial fill remains open.",
                        order_id=main_result.order_id,
                        broker_state="HEDGED_ENTRY_PARTIAL",
                        filled_quantity=main_state.confirmed_live_quantity,
                    )
                return main_result

            # Main leg failed after the hedge filled -> unwind the hedge so we
            # are not left holding a stray live leg.  This SELL reduces exposure,
            # so it remains allowed even though an earlier ambiguity may freeze
            # new entries.
            hedge_leg["live_leg"] = hedge_state
            unwind_result = self._place_real_leg("SELL", hedge_leg, opens_exposure=False)
            hedge_state = hedge_leg.get("live_leg")
            if isinstance(hedge_state, LiveLegState) and hedge_state.broker_confirmed_flat:
                self.log.warning(
                    "Hedged entry aborted (hedge filled, main rejected) for %s; "
                    "hedge unwind filled, so paper fallback is safe.",
                    self.strategy_name,
                )
                return main_result

            # Double failure: the hedge BUY filled but neither the main SELL nor
            # the unwind completed.  Keep its exact ledger state; a PARTIAL
            # unwind may have already reduced the quantity.
            self.log.error(
                "MANUAL ACTION NEEDED | %s hedged entry: hedge filled but main "
                "and unwind did not flatten -> a LIVE BUY %s strike=%s risk_qty=%s "
                "may remain. The worker will keep retrying the broker-safe "
                "remainder (every ~%.0fs and at shutdown).",
                self.strategy_name,
                hedge_leg.get("option_type"),
                hedge_leg.get("strike"),
                hedge_state.risk_quantity if isinstance(hedge_state, LiveLegState) else "UNKNOWN",
                self.ORPHAN_UNWIND_RETRY_SECONDS,
            )
            self.publish_trade_event(
                {
                    "action": "UNHEDGED_LEG_OPEN",
                    "mode": "LIVE_INDETERMINATE",
                    "leg": "hedge",
                    "option_type": hedge_leg.get("option_type"),
                    "strike": hedge_leg.get("strike"),
                    "quantity": (
                        hedge_state.risk_quantity
                        if isinstance(hedge_state, LiveLegState)
                        else int(hedge_leg.get("quantity", 0))
                    ),
                }
            )
            self._track_orphan_live_leg(hedge_leg)
            if self._is_explicit_zero_fill_rejection(unwind_result):
                unresolved = self._synthetic_order_result(
                    (
                        hedge_state.risk_quantity
                        if isinstance(hedge_state, LiveLegState)
                        else int(hedge_leg.get("quantity", 0))
                    ),
                    OrderStatus.UNKNOWN,
                    "Protective hedge filled, main entry was rejected, and hedge unwind was rejected; "
                    "a known live long hedge remains open.",
                    # This synthetic result describes the rejected SELL attempt,
                    # never the earlier filled BUY.  Reusing the entry ID here
                    # would let reconciliation apply a BUY fill to the CLOSE
                    # attempt and falsely erase the orphaned live quantity.
                    order_id=unwind_result.order_id,
                    broker_state="ORPHAN_HEDGE_OPEN",
                    filled_quantity=int(hedge_leg.get("quantity", 0)),
                )
                self._freeze_live_entries(unresolved, side="HEDGE_ORPHAN", leg=hedge_leg)
                return unresolved
            return unwind_result
        self._untrack_orphan_live_leg(main_leg)
        self._untrack_orphan_live_leg(hedge_leg)
        return main_result

    def _place_real_hedged_exit(
        self,
        main_leg: dict,
        hedge_leg: dict,
    ) -> OrderResult:
        """
        Close a real two-leg hedged position: BUY back the main leg we sold, and
        SELL the hedge leg we bought ("BUY-to-close" / "SELL-to-close").

        Close the short main leg first.  Only a confirmed full main fill permits
        selling the protective long hedge; otherwise protection stays in place.
        The caller flattens its books only after both typed fills are confirmed.

        The per-leg ledger snapshots decide which orders exist.  A main leg that
        is already flat is never bought again while the hedge finishes closing.
        """
        main_state = main_leg.get("live_leg")
        hedge_state = hedge_leg.get("live_leg")
        if not isinstance(main_state, LiveLegState) and not isinstance(hedge_state, LiveLegState):
            return self._synthetic_order_result(
                int(main_leg.get("quantity", 0)),
                OrderStatus.FILLED,
                "No live hedged legs were open, so no broker exit was submitted.",
                broker_state="PAPER",
            )

        main_result: OrderResult | None = None
        if isinstance(main_state, LiveLegState):
            main_state = self.store.execution_ledger.get(main_state.exposure_id)
            main_leg["live_leg"] = main_state
            if not main_state.broker_confirmed_flat:
                main_result = self._place_real_leg("BUY", main_leg, opens_exposure=False)
                main_state = main_leg.get("live_leg")
                if not (isinstance(main_state, LiveLegState) and main_state.broker_confirmed_flat):
                    # Keep the protective long hedge while any short quantity is
                    # known or possible.
                    return main_result

        if isinstance(hedge_state, LiveLegState):
            hedge_state = self.store.execution_ledger.get(hedge_state.exposure_id)
            hedge_leg["live_leg"] = hedge_state
            if not hedge_state.broker_confirmed_flat:
                hedge_result = self._place_real_leg("SELL", hedge_leg, opens_exposure=False)
                hedge_state = hedge_leg.get("live_leg")
                if not (isinstance(hedge_state, LiveLegState) and hedge_state.broker_confirmed_flat):
                    self._track_orphan_live_leg(hedge_leg)
                return hedge_result

        return main_result or self._synthetic_order_result(
            int(main_leg.get("quantity", 0)),
            OrderStatus.FILLED,
            "All tracked live hedged legs were already broker-confirmed flat.",
            broker_state="ALREADY_FLAT",
        )

    def _sweep_orphan_live_legs(self, *, force: bool = False) -> None:
        """Retry the opposite-side close for every unowned live entry leg.

        HEDGE-001. Rate-limited to one attempt per ORPHAN_UNWIND_RETRY_SECONDS
        (a rejected order rarely succeeds seconds later, and retries must never
        spam the broker); `force=True` -- used by the shutdown handlers -- takes
        an immediate final attempt regardless of the cadence. Best-effort and
        exception-proof: a failing sweep only logs and keeps the leg tracked
        for the next pass. No-op in paper mode and when nothing is orphaned,
        which is every poll in a normal session.
        """
        if not self._orphan_live_legs:
            return
        now = time.monotonic()
        if not force and now < self._next_orphan_retry_ts:
            return
        self._next_orphan_retry_ts = now + self.ORPHAN_UNWIND_RETRY_SECONDS
        still_open: list[dict] = []
        for leg in self._orphan_live_legs:
            state = leg.get("live_leg")
            if not isinstance(state, LiveLegState):
                still_open.append(leg)
                self.log.error(
                    "Orphaned live leg requires RECONCILIATION | %s strike=%s | "
                    "quantity-bearing ledger state is missing.",
                    leg.get("option_type"),
                    leg.get("strike"),
                )
                continue
            state = self.store.execution_ledger.get(state.exposure_id)
            leg["live_leg"] = state
            if state.broker_confirmed_flat:
                subscription = leg.get("option_subscription")
                if isinstance(subscription, OptionSubscription):
                    self.store.unregister_option_subscription(
                        subscription.exchange_segment,
                        subscription.security_id,
                        owner_id=self._execution_owner_id,
                    )
                continue
            if state.spec.role == "H":
                # A protective long hedge is the last leg of a short-option
                # basket that may be sold.  Refresh the ledger after any earlier
                # main-leg attempt in this same sweep and retain protection while
                # correlated role M exposure is still known or possible.
                correlated_main_open = any(
                    candidate.spec.role == "M"
                    and candidate.spec.strategy == state.spec.strategy
                    and candidate.spec.owner_id == state.spec.owner_id
                    and candidate.spec.correlation_id == state.spec.correlation_id
                    for candidate in self.store.execution_ledger.active_states()
                )
                if correlated_main_open:
                    still_open.append(leg)
                    self.log.error(
                        "Protective hedge retained | %s strike=%s risk_qty=%s | "
                        "correlated short main leg is not broker-confirmed flat.",
                        leg.get("option_type"),
                        leg.get("strike"),
                        state.risk_quantity,
                    )
                    continue
            try:
                close_side = "BUY" if state.spec.opening_side == "SELL" else "SELL"
                self._place_real_leg(close_side, leg, opens_exposure=False)
            except Exception as exc:  # noqa: BLE001 - never kill the worker loop
                self.log.error("Orphan unwind retry raised unexpectedly: %s", exc)
            state = leg.get("live_leg")
            if isinstance(state, LiveLegState) and state.broker_confirmed_flat:
                subscription = leg.get("option_subscription")
                if isinstance(subscription, OptionSubscription):
                    self.store.unregister_option_subscription(
                        subscription.exchange_segment,
                        subscription.security_id,
                        owner_id=self._execution_owner_id,
                    )
                self.log.warning(
                    "Orphaned live leg RECOVERED (%s to close) | %s strike=%s qty=%s",
                    close_side,
                    leg.get("option_type"),
                    leg.get("strike"),
                    state.spec.target_quantity,
                )
                self.publish_trade_event(
                    {
                        "action": "UNHEDGED_LEG_CLOSED",
                        "mode": "LIVE",
                        "leg": "hedge",
                        "option_type": leg.get("option_type"),
                        "strike": leg.get("strike"),
                        "quantity": state.spec.target_quantity,
                    }
                )
            else:
                still_open.append(leg)
                risk_quantity = state.risk_quantity if isinstance(state, LiveLegState) else "UNKNOWN"
                self.log.error(
                    "Orphaned live leg STILL OPEN | %s strike=%s risk_qty=%s | "
                    "will reconcile and retry only the broker-safe remainder.",
                    leg.get("option_type"),
                    leg.get("strike"),
                    risk_quantity,
                )
        self._orphan_live_legs = still_open

    def publish_trade_event(self, event: dict) -> None:
        """
        Best-effort hand-off of a trade event to the Telegram notifier queue.

        Used by every worker (single-leg and hedged) on each entry/exit. It
        never raises, and the Telegram hand-off never blocks: trading must
        continue even if the queue is absent (notifications off), full, or
        otherwise unhappy.  Crash-state persistence is the deliberate
        exception to the non-blocking rule: its small local-file write waits for
        ``fsync`` so an event reported as durable really survives a hard kill.
        The state store warns when that local write is unexpectedly slow.
        """
        try:
            event.setdefault("strategy", self.strategy_name)
            event.setdefault("ts", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            event.setdefault("mode", "LIVE" if self.live_trading else "PAPER")
            mode_parts = _execution_mode_parts(event["mode"])
            with self._execution_mode_lock:
                self._execution_modes_seen.update(mode_parts)

            # Mirror into the crash-durable state file BEFORE the Telegram
            # hand-off, and independently of it: notifications are optional,
            # but losing a session's books to a hung machine is not acceptable
            # either way. The store swallows its own errors, so a failing disk
            # cannot stop the event reaching Telegram.
            state_store = getattr(self, "session_state", None)
            if state_store is not None:
                state_store.record_trade_event(event)

            # Read-only monitoring mirror: one shallow copy appended to an
            # in-memory deque under a lock nothing else contends for. No disk,
            # no network. It sits BETWEEN the two hand-offs deliberately -- its
            # own try/except means a sink bug can never displace the durable
            # write above, and being before the `event_queue is None` early
            # return means notifications being off cannot skip it.
            sink = getattr(self, "dashboard_event_sink", None)
            if sink is not None:
                # A monitor must never disturb trading, so this swallows
                # everything -- including a sink that has somehow been replaced
                # by an object that does not implement `record`.
                with contextlib.suppress(Exception):
                    sink.record(event)

            event_queue = getattr(self, "trade_event_queue", None)
            if event_queue is None:
                return
            event_queue.put_nowait(event)
        except Exception:
            # A failed enqueue must never disturb the trading loop.
            pass

    def session_execution_mode(self) -> str:
        """Return PAPER, LIVE, or MIXED from this worker's actual outcomes."""
        with self._execution_mode_lock:
            observed = set(self._execution_modes_seen)
        if len(observed) > 1:
            return "MIXED"
        if observed:
            return next(iter(observed))
        # A no-trade day has no order outcome. Report the mode in which the
        # strategy was armed rather than falsely claiming a paper execution.
        return "LIVE" if self.live_trading else "PAPER"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _color_pnl_text(pnl_value: float) -> str:
        """Color a PnL number green / red for console readability."""
        text = f"{pnl_value:.2f}"
        if pnl_value > 0:
            return f"{ANSI_GREEN}{text}{ANSI_RESET}"
        if pnl_value < 0:
            return f"{ANSI_RED}{text}{ANSI_RESET}"
        return text

    def _next_paper_order_id(self, side: str) -> str:
        """
        Build a unique synthetic order id for a paper trade leg.

        Format: `PAPER-<SIDE>-<YYYYMMDDhhmmss>-<NNNN>`. The timestamp gives
        chronological ordering when scanning logs by eye; the trailing
        counter guarantees uniqueness when two legs are placed inside the
        same wall-clock second (which happens with hedged spreads).
        """
        self.paper_order_counter += 1
        return f"PAPER-{side}-{datetime.now():%Y%m%d%H%M%S}-{self.paper_order_counter:04d}"

    def _subscribe_then_price(self, contract: dict) -> tuple[float, bool, tuple[str, int] | None]:
        """Join the feed FIRST, then price the leg. Returns (price, fresh, owned_key).

        MAT-113, generalised to every worker. A tick feed cannot quote an instrument
        it does not carry, so asking for a price before subscribing can only ever
        succeed by accident -- via a REST fallback that has been observed returning a
        map without the requested contract, or via a cached price left behind by an
        earlier trade. Subscribing first makes the feed start work immediately; the
        bounded wait then returns the moment the first tick lands, so an entry is
        taken as soon as a price exists rather than after a fixed delay.

        `owned_key` is the (segment, security_id) this call ADDED to the pool, or
        None when the leg was already subscribed by someone else. Callers pass it to
        `_release_feed_legs` so a fallen-through entry withdraws only what it opened
        and never a leg shared with another worker.
        """
        segment = str(contract["exchange_segment"])
        security_id = int(contract["security_id"])
        owned = self.store.register_option_subscription(
            OptionSubscription(
                security_id=security_id,
                exchange_segment=segment,
                trading_symbol=str(contract["trading_symbol"]),
                right=str(contract["option_type"]),
                strike=float(contract["strike"]),
                expiry=contract["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )
        price, is_fresh = self._get_dealable_option_ltp(segment, security_id, wait_seconds=MARKET_DATA_LTP_WAIT_SECONDS)
        return price, is_fresh, ((segment, security_id) if owned else None)

    def _release_feed_legs(self, *owned_keys: tuple[str, int] | None) -> None:
        """Withdraw feed legs this entry opened but never used."""
        for key in owned_keys:
            if key is None:
                continue
            segment, security_id = key
            self.store.unregister_option_subscription(segment, security_id, owner_id=self._execution_owner_id)

    def _get_dealable_option_ltp(
        self, segment: str, security_id: int, *, wait_seconds: float = 0.0
    ) -> tuple[float, bool]:
        """Return ``(price, is_fresh)`` for a mark we are about to TRADE on.

        Unlike `_get_option_ltp`, a cached price is only accepted while it is
        within `MARKET_DATA_MAX_LTP_AGE_SECONDS`. Anything older is treated as no
        price at all and the broker is asked directly -- that answer is current by
        construction. Only if BOTH fail does this fall back to the stale cached
        value, and it says so via ``is_fresh=False`` rather than passing an old
        number off as a mark. The caller decides what that means: paper can live
        with it, real money cannot.

        `wait_seconds` handles a leg that was JUST subscribed. A tick feed cannot
        quote an instrument until it delivers that instrument's first tick, and the
        REST fallback has been observed returning a map that simply omits a
        freshly-requested contract (2026-07-31: three BankNIFTY mirror legs skipped
        with "no LTP", zero fetch errors). Waiting briefly turns "no price yet"
        into "no price", which are not the same thing. Pass 0.0 -- the default --
        wherever the caller cannot afford to block.
        """
        deadline = time.monotonic() + max(float(wait_seconds or 0.0), 0.0)
        attempt = 0
        while True:
            attempt += 1
            fresh = self.store.get_ltp_by_secid(
                segment,
                security_id,
                fallback=0.0,
                max_age_seconds=MARKET_DATA_MAX_LTP_AGE_SECONDS,
            )
            if fresh > 0:
                return fresh, True

            try:
                ltp_map = self.broker.fetch_ltp_map({segment: [security_id]})
            except Exception as exc:
                self.log.warning(
                    "Direct LTP fetch failed for segment=%s security_id=%s: %s",
                    segment,
                    security_id,
                    exc,
                )
                ltp_map = {}
            try:
                price = _safe_float(ltp_map.get((str(segment), int(security_id)), 0.0), 0.0)
            except (AttributeError, TypeError):
                price = 0.0
            if price > 0:
                self.store.update_ltp_map({(str(segment), int(security_id)): price})
                if attempt > 1:
                    self.log.info(
                        "Option LTP for security_id=%s arrived on attempt %s.",
                        security_id,
                        attempt,
                    )
                return price, True

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # Give the feed a moment to deliver this leg's first tick, then re-ask.
            time.sleep(min(MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS, remaining))

        # Neither a recent tick nor a live quote. Surface whatever is cached so
        # the caller can decide, but never call it fresh.
        return self.store.get_ltp_by_secid(segment, security_id, fallback=0.0), False

    def _accounting_price(
        self,
        live_leg: LiveLegState | None,
        mark_price: float,
        *,
        mark_is_fresh: bool,
        phase: str,
    ) -> tuple[float, str]:
        """Choose a P&L price and expose the quality of its evidence.

        Weighted broker fills are authoritative for live entry and close
        accounting. If a broker omits the price, the best available mark keeps
        risk-reducing exits operational but is explicitly approximate. Paper
        trades retain fresh marks as coach-eligible evidence; stale paper marks
        remain visible operationally but are excluded from learning.
        """
        mark = _safe_float(mark_price, 0.0)
        if mark <= 0 or not math.isfinite(mark):
            mark = 0.0

        broker_price = 0.0
        if isinstance(live_leg, LiveLegState):
            if str(phase).upper() == "ENTRY":
                broker_price = live_leg.entry_average_fill_price
            elif str(phase).upper() == "EXIT":
                broker_price = live_leg.close_average_fill_price
            else:
                raise ValueError("phase must be ENTRY or EXIT")
        if broker_price > 0 and math.isfinite(broker_price):
            if mark > 0 and abs(broker_price - mark) / mark > 0.02:
                # Not an error -- just the divergence that makes the broker
                # evidence necessary.
                self.log.warning(
                    "Live fill price %.2f differs from the local mark %.2f by %.1f%%; recording the BROKER price.",
                    broker_price,
                    mark,
                    abs(broker_price - mark) / mark * 100.0,
                )
            return float(broker_price), PRICE_QUALITY_BROKER_FILL

        if isinstance(live_leg, LiveLegState):
            return mark, (PRICE_QUALITY_MARK_FALLBACK if mark > 0 else PRICE_QUALITY_UNKNOWN)
        if mark <= 0:
            return 0.0, PRICE_QUALITY_UNKNOWN
        if mark_is_fresh:
            return mark, PRICE_QUALITY_PAPER_FRESH_MARK
        return mark, PRICE_QUALITY_STALE_MARK

    def _entry_fill_price(self, order_result: object, ltp_price: float) -> float:
        """Compatibility helper for older callers; prefer ledger evidence."""

        broker_price = float(getattr(order_result, "average_fill_price", 0.0) or 0.0)
        if broker_price <= 0 or not math.isfinite(broker_price):
            return float(ltp_price)
        if ltp_price > 0 and abs(broker_price - ltp_price) / ltp_price > 0.02:
            # Not an error -- just the divergence that makes this fix necessary.
            self.log.warning(
                "Live fill price %.2f differs from the local LTP %.2f by %.1f%%; recording the BROKER price.",
                broker_price,
                ltp_price,
                abs(broker_price - ltp_price) / ltp_price * 100.0,
            )
        return broker_price

    def _get_option_ltp(self, segment: str, security_id: int, fallback: float) -> float:
        """
        Latest option LTP, with a 3-step preference:
        1. Centrally cached value (the fetcher refreshes it every cycle).
        2. One-shot direct broker fetch if the cache is cold.
        3. Caller-supplied fallback if both above fail.
        """
        cached = self.store.get_ltp_by_secid(segment, security_id, fallback=0.0)
        if cached > 0:
            return cached

        try:
            ltp_map = self.broker.fetch_ltp_map({segment: [security_id]})
        except Exception as exc:
            self.log.warning(
                "Direct LTP fetch failed for segment=%s security_id=%s: %s",
                segment,
                security_id,
                exc,
            )
            return float(fallback)

        price = ltp_map.get((str(segment), int(security_id)), 0.0)
        if price > 0:
            self.store.update_ltp_map({(str(segment), int(security_id)): price})
            return float(price)
        return float(fallback)

    def _get_underlying_spot(self, fallback: float) -> float:
        """Latest NIFTY spot LTP, with the same cache -> direct -> fallback chain."""
        spot = self.store.get_ltp_by_secid(
            NIFTY_INDEX_EXCHANGE_SEGMENT,
            NIFTY_INDEX_SECURITY_ID,
            fallback=0.0,
        )
        if spot > 0:
            return spot
        try:
            ltp_map = self.broker.fetch_ltp_map({NIFTY_INDEX_EXCHANGE_SEGMENT: [NIFTY_INDEX_SECURITY_ID]})
        except Exception as exc:
            self.log.warning("Direct NIFTY spot LTP fetch failed: %s", exc)
            return float(fallback)
        price = ltp_map.get((NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID), 0.0)
        if price > 0:
            self.store.update_ltp_map({(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID): price})
            return float(price)
        return float(fallback)

    # ------------------------------------------------------------------
    # Risk / lifecycle (shared)
    # ------------------------------------------------------------------
    def _get_open_position_pnl(self) -> float:
        """
        Default: return zero. Subclasses override with their leg-specific
        MTM math (single-leg ATM or hedged-pair).
        """
        return 0.0

    def is_max_loss_breached(self):
        """
        Check session risk and report whether the daily loss limit was hit.

        Sign convention:
        - `realized_pnl` and `open_pnl` are signed (negative = losing).
        - `self.max_loss` is stored as a POSITIVE number representing the
          maximum tolerable drawdown for the day.
        - The breach condition is therefore `total_pnl <= -max_loss`
          (i.e. the loss has dipped to or below the negative limit).

        Returns a 3-tuple `(breached, total_pnl, open_pnl)` so the caller
        can log both totals at once when the breach handler fires.

        If `max_loss` is zero or negative, risk shutdown is disabled.
        """
        open_pnl = self._get_open_position_pnl()
        total_pnl = self.realized_pnl + open_pnl
        if self.max_loss <= 0:
            return False, total_pnl, open_pnl
        return total_pnl <= (-1.0 * float(self.max_loss)), total_pnl, open_pnl

    def summary_text(self) -> str:
        """
        One-line end-of-day session summary string.

        Strategies that track extra counters (signals, entries, exits)
        override this to extend the line. The base provides the minimum:
        completed trades and realized PnL.
        """
        return f"Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"

    def minimum_strategy_rows(self) -> int:
        """
        Minimum size of the strategy frame before signal logic should run.

        Defaults to `MIN_BARS` (the 1-min source minimum). Strategies that
        need more warm-up override this (e.g. Profit Shooter needs SMA200
        history; Heikin Ashi needs Bollinger warm-up).
        """
        return MIN_BARS

    def minimum_source_rows(self) -> int:
        """Minimum raw snapshot rows required before building strategy data."""

        return MIN_BARS

    def poll_safety_checks(self) -> bool:
        """Optional every-poll risk hook, run right after the pre-open gate.

        Most strategies only act when a new bar arrives. A worker whose stop or
        target must be checked on EVERY poll overrides this and returns
        ``True`` when it attempted an exit, so the rest of that poll is skipped.
        Keeping it a hook (rather than copying the whole run loop) means every
        future change to the shared loop still reaches that worker.
        """

        return False

    def process_pending_entry(self, ohlc: pd.DataFrame) -> bool:
        """Optional pre-signal hook for entries tied to an observed future slot.

        Returning ``True`` means the hook consumed this poll, so the worker
        skips evaluating the older completed signal candle again.
        """

        del ohlc
        return False

    def wait_for_next_poll(self) -> None:
        """
        Sleep until the next strategy tick, returning early on shutdown.

        Using `stop_event.wait(seconds)` instead of `time.sleep(seconds)`
        means the worker wakes up immediately when the supervisor sets the
        stop event during Ctrl+C, keeping `join` timeouts meaningful.
        """
        # HEDGE-001: every worker loop (base and the overriding workers alike)
        # passes through here each poll, so this is the one shared spot to keep
        # retrying an orphaned live leg. Rate-limited inside the sweep; a no-op
        # on the overwhelming majority of polls.
        self._sweep_orphan_live_legs()
        if self.lifecycle.snapshot().state is LifecycleState.RUNNING:
            self.stop_event.wait(self.poll_seconds)
        else:
            self._wait_for_shutdown_retry()

    def _market_data_entries_allowed(self) -> bool:
        """Fail closed for every REAL entry path while the shared feed is unhealthy.

        Scope (operator decision, 2026-07-17): this gate protects MONEY, so it
        applies only to live-trading workers. A paper worker keeps entering on
        the last-good snapshot -- a virtual trade on slightly stale data is a
        data-quality footnote, whereas blocking it costs the paper track record
        its opening window (on 17 Jul the gate blocked every paper strategy
        until ~09:24 while the feed warmed up, so no strategy could trade the
        open at all).
        """

        if not self.live_trading:
            return True
        health = self.store.market_data_health.snapshot(now=_ist_now())
        if not health.monitoring:
            return True
        if health.entry_allowed:
            if self._market_data_unhealthy_logged:
                self.log.info(
                    "Market data recovered after %d consecutive healthy refreshes; entries resumed.",
                    health.healthy_streak,
                )
            self._market_data_unhealthy_logged = False
            self._market_data_liquidation_logged = False
            return True
        if not self._market_data_unhealthy_logged:
            self._market_data_unhealthy_logged = True
            self.log.warning(
                "Blocking new entries because market data is unhealthy | %s",
                "; ".join(health.reasons) or "awaiting three healthy refreshes",
            )
        return False

    def _handle_market_data_health(self) -> bool:
        """Flatten tracked LIVE exposure after a feed has been unhealthy for 30s.

        This is deliberately separate from terminal daily shutdown. A feed can
        recover, but only three consecutive healthy producer cycles reopen the
        entry gate. Returning ``True`` tells the caller to consume this poll so
        no strategy logic runs alongside a safety-driven liquidation attempt.

        Scope (operator decision, 2026-07-17): like the entry gate above, the
        forced square-off exists to protect real money, so it applies only to
        live-trading workers. A paper worker keeps its virtual position and its
        strategy logic keeps running on the last-good snapshot. A LIVE worker
        still flattens EVERYTHING it owns -- including a rare paper-fallback
        position -- because its books mirror a real trading stream and
        splitting real-vs-paper mid-liquidation would complicate
        reconciliation.
        """

        health = self.store.market_data_health.snapshot(now=_ist_now())
        if not health.monitoring:
            return False
        if not self.live_trading:
            # Paper worker: never force-close, never consume the poll. Log the
            # 30s+ condition once per unhealthy episode so the operator can
            # still see the feed outage in this worker's stream.
            if health.liquidation_required and not self._market_data_liquidation_logged:
                self._market_data_liquidation_logged = True
                self.log.info(
                    "Market data unhealthy for %.1fs; PAPER worker continues "
                    "(square-off skipped -- no real exposure) | %s",
                    health.unhealthy_seconds,
                    "; ".join(health.reasons),
                )
            if health.entry_allowed:
                # Reset the once-per-episode latch after recovery.
                self._market_data_liquidation_logged = False
            return False
        if not health.entry_allowed:
            self._market_data_entries_allowed()
        if not health.liquidation_required:
            return False

        reason = "MARKET_DATA_UNHEALTHY"
        try:
            carries = bool(self._carries_on_shutdown(reason))
        except Exception as exc:  # noqa: BLE001 - a broken hook means "not a carrier"
            self.log.exception("carry hook failed during feed loss; treating as non-carrier: %s", exc)
            carries = False
        if not self._market_data_liquidation_logged:
            self._market_data_liquidation_logged = True
            event: dict[str, Any] = {
                "action": ("MARKET_DATA_HOLD_CARRIED" if carries else "MARKET_DATA_AUTO_SQUARE_OFF"),
                "mode": "LIVE" if self.live_trading else "PAPER",
                "reason": "; ".join(health.reasons),
                "unhealthy_seconds": health.unhealthy_seconds,
            }
            if carries:
                # A held leg has NO working stop while the feed is down (a stop
                # needs a fresh price), so the alert names every one of them.
                held = [
                    {
                        "symbol": str(getattr(position, "symbol", "")),
                        "side": "HELD",
                        "quantity": _to_int_safe(getattr(position, "quantity", 0), 0),
                    }
                    for _slot, position in self._owned_open_positions()
                ]
                event["legs"] = held
                self.log.error(
                    "Market data unhealthy for %.1fs; entries blocked, carried legs HELD "
                    "(no square-off, NO STOP until the feed recovers) | legs=%s | %s",
                    health.unhealthy_seconds,
                    ", ".join(f"{leg['symbol']} x{leg['quantity']}" for leg in held) or "none",
                    "; ".join(health.reasons),
                )
            else:
                self.log.error(
                    "Market data remained unhealthy for %.1fs; flattening every tracked leg | %s",
                    health.unhealthy_seconds,
                    "; ".join(health.reasons),
                )
            self.publish_trade_event(event)
        if carries:
            # Selling blind on a dead feed is what an overnight worker must not
            # do for a PRICE decision. Entries are already blocked above. Its
            # clock-driven exits still run (ruling R7): a carried leg's 09:25
            # and expiry exits need no price for a live market sell, and
            # skipping them could carry a leg a second night or past expiry.
            try:
                self._feed_hold_timed_exits()
            except Exception as exc:  # noqa: BLE001 - the hold must still consume the poll
                self.log.exception("Timed exits during the feed hold failed; retrying next poll: %s", exc)
            return True
        try:
            if self._paper_positions_active():
                self.exit_position(reason)
        except Exception as exc:  # noqa: BLE001 - keep flattening every other leg
            self.log.exception("Market-data primary close failed; retrying next poll: %s", exc)
        try:
            self._flatten_additional_positions(reason)
        except Exception as exc:  # noqa: BLE001 - orphan sweep must still run
            self.log.exception("Market-data additional close failed; retrying next poll: %s", exc)
        try:
            self._sweep_orphan_live_legs(force=True)
        except Exception as exc:  # noqa: BLE001 - health loop must stay alive
            self.log.exception("Market-data orphan close failed; retrying next poll: %s", exc)
        return True

    def _paper_positions_active(self) -> bool:
        """Return whether this worker still owns local position bookkeeping."""

        return bool(getattr(self.pos, "active", False))

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Every ACTIVE local position this worker owns, each with a slot label.

        The sibling `_paper_positions_active` answers "is anything open?"; this
        answers "what, exactly?".  Reporting surfaces -- the crash-durable
        session snapshot and the read-only monitoring dashboard -- need the
        second question, and until this hook existed they only ever saw
        `self.pos`.  That made the Delta-0.2 CE/PE spreads, the long-strangle
        legs and the SL-Hunting BankNIFTY mirror invisible to both, so a
        mid-session crash lost those open positions entirely.

        Override this in ANY worker that also overrides
        `_paper_positions_active`; a policy test fails the build when a class
        overrides one without the other.

        Pure attribute reads by contract.  This is called from reporting
        threads, so a broker round-trip or a lock acquisition here would put a
        monitoring surface on the trading path.
        """

        position = getattr(self, "pos", None)
        if position is not None and getattr(position, "active", False):
            return (("pos", position),)
        return ()

    def _owned_live_states(self) -> tuple[LiveLegState, ...]:
        """Return active ledger legs owned by this exact worker instance."""

        return tuple(
            state
            for state in self.store.execution_ledger.active_states()
            if state.spec.owner_id == self._execution_owner_id
        )

    def _flatten_additional_positions(self, reason: str) -> None:
        """Subclass hook for exposure not represented by ``self.pos``."""

        return

    def _carries_on_shutdown(self, reason: str) -> bool:
        """Opt-in hook: should this worker CARRY its legs instead of selling them?

        Every ordinary worker flattens on shutdown (15:15 cutoff, Ctrl+C,
        supervisor crash, stop event) and on 30s of unhealthy market data, so
        the default is ``False`` and nothing changes for them. An overnight
        (buy-today-sell-tomorrow) worker overrides this to return ``True`` for
        the reasons it wants to survive; it must then also override
        `_prepare_carry` so the legs are recorded durably first.
        """

        return False

    def _feed_hold_timed_exits(self) -> None:
        """Opt-in hook: exits that need no price, run while a carrier holds on a dead feed.

        Called once per poll by `_handle_market_data_health` while a worker
        that CARRIES (see `_carries_on_shutdown`) is holding its legs through a
        feed outage. Every ordinary worker flattens instead, so the default
        does nothing. An overnight worker overrides it to run its time-driven
        exits (e.g. BTST's 09:25 and expiry exits); price-driven stops must
        still wait for the feed.
        """

        return

    def _prepare_carry(self, reason: str) -> bool:
        """Persist this worker's open legs before they are carried overnight.

        Returns ``True`` ONLY when the legs are safely recorded, so a restart
        can find them again. Returning ``False`` (the default) makes the
        shutdown lifecycle fall back to flattening: the safe choice is to sell
        a leg rather than hold one that nothing remembers. Must be safe to
        call again on a retry.
        """

        return False

    def _shutdown_exposure_is_flat(self) -> bool:
        """Prove this worker has no local or quantity-bearing live exposure."""

        return not self._paper_positions_active() and not self._orphan_live_legs and not self._owned_live_states()

    def request_worker_shutdown(self, reason: str) -> None:
        """Block THIS worker's entries immediately and start its safe shutdown.

        The block is deliberately scoped to this one worker: its own lifecycle
        gate refuses new opening orders both at the top of `_place_real_leg`
        and again at the final broker-submission boundary, so a max-loss stop
        or an early square-off here never freezes the shared account-wide
        entry gate that the OTHER strategies are still trading through.  The
        shared gate stays reserved for conditions that genuinely make the
        whole account unsafe: indeterminate broker exposure, a failed startup
        audit, and the stale-market-data guard.
        """

        before = self.lifecycle.snapshot()
        snapshot = self.lifecycle.request_shutdown(reason)
        if before.state is LifecycleState.RUNNING:
            self.log.warning(
                "LIFECYCLE %s -> %s | reason=%s | new entries blocked for this worker.",
                before.state.value,
                snapshot.state.value,
                snapshot.shutdown_reason,
            )

    def _finish_worker_shutdown(self, carried: bool = False) -> None:
        """Move FLAT to STOPPED and emit the summary exactly once.

        ``carried`` is True on the carry-on-shutdown path, where legs are held
        overnight rather than broker-confirmed flat, so the closing line says so.
        """

        snapshot = self.lifecycle.snapshot()
        if snapshot.state is LifecycleState.FLAT:
            snapshot = self.lifecycle.mark_stopped()
        if snapshot.state is not LifecycleState.STOPPED:
            return
        if not self._shutdown_summary_logged:
            self._shutdown_summary_logged = True
            self.log.info(
                "Result summary | Mode=%s | %s",
                self.session_execution_mode(),
                self.summary_text(),
            )
            if carried:
                self.log.info("Strategy stopped carrying its legs (not flattened).")
            else:
                self.log.info("Strategy stopped only after broker-confirmed flat lifecycle completion.")

    def _advance_shutdown_lifecycle(self) -> None:
        """Take one due close/reconciliation step without ever giving up."""

        snapshot = self.lifecycle.snapshot()
        if snapshot.state is LifecycleState.RUNNING:
            return
        if snapshot.state in {LifecycleState.FLAT, LifecycleState.STOPPED}:
            self._finish_worker_shutdown()
            return
        if snapshot.state is LifecycleState.RECONCILING:
            if not self.lifecycle.retry_due():
                return
        elif snapshot.state is not LifecycleState.ENTRY_BLOCKED:
            # FLATTENING is owned by the current caller. Another thread can
            # safely observe it, but must not start a duplicate close pass.
            return

        flattening = self.lifecycle.start_flattening()
        reason = flattening.shutdown_reason
        try:
            # `and` short-circuits: `_prepare_carry` (which writes the book) runs
            # only for a worker that wants to carry for THIS reason. Any False
            # or exception falls through to the normal flatten below.
            carry = bool(self._carries_on_shutdown(reason) and self._prepare_carry(reason))
        except Exception as exc:  # noqa: BLE001 - failed persist must fall back to flattening
            self.log.exception("Carry preparation raised; flattening instead: %s", exc)
            carry = False
        if carry:
            # Overnight worker whose legs are now durably recorded: walk the
            # normal state machine (FLATTENING -> RECONCILING -> FLAT) without
            # sending a single sell order, then stop. If the persist failed we
            # fall through and flatten instead -- never hold an unrecorded leg.
            self.log.info("CARRY | reason=%s | legs persisted; not flattening.", reason)
            self.lifecycle.start_reconciling()
            # "broker_flat=True" only moves the state machine on: the carried
            # legs are deliberately still open, and the book (not this flag)
            # is what remembers them.
            self.lifecycle.record_reconciliation(broker_flat=True)
            self._finish_worker_shutdown(carried=True)
            return
        try:
            if self._paper_positions_active():
                self.exit_position(reason)
        except Exception as exc:  # noqa: BLE001 - retry loop must survive
            self.log.exception(
                "Flatten attempt %d raised while closing the primary position: %s",
                flattening.flatten_attempts,
                exc,
            )
        try:
            self._flatten_additional_positions(reason)
        except Exception as exc:  # noqa: BLE001 - retry loop must survive
            self.log.exception(
                "Flatten attempt %d raised while closing additional exposure: %s",
                flattening.flatten_attempts,
                exc,
            )
        try:
            self._sweep_orphan_live_legs(force=True)
        except Exception as exc:  # noqa: BLE001 - lifecycle must still reconcile
            self.log.exception(
                "Flatten attempt %d raised while sweeping orphan exposure: %s",
                flattening.flatten_attempts,
                exc,
            )

        self.lifecycle.start_reconciling()
        reconciled = self.lifecycle.record_reconciliation(broker_flat=self._shutdown_exposure_is_flat())
        if reconciled.state is LifecycleState.FLAT:
            self._finish_worker_shutdown()
            return

        retry_in = max(
            0.0,
            float(reconciled.next_retry_at or time.monotonic()) - time.monotonic(),
        )
        risk_quantity = sum(state.risk_quantity for state in self._owned_live_states())
        self.log.error(
            "DEGRADED SHUTDOWN | attempt=%d reason=%s risk_qty=%s | "
            "exposure is not broker-confirmed flat; retrying in %.1fs.",
            reconciled.flatten_attempts,
            reconciled.shutdown_reason,
            risk_quantity,
            retry_in,
        )
        self.publish_trade_event(
            {
                "action": "SHUTDOWN_DEGRADED",
                "mode": "LIVE_INDETERMINATE" if self.live_trading else "PAPER",
                "reason": reconciled.shutdown_reason,
                "attempt": reconciled.flatten_attempts,
                "risk_quantity": risk_quantity,
                "retry_seconds": retry_in,
            }
        )

    def _wait_for_shutdown_retry(self) -> None:
        """Wait without spinning even when the legacy stop event is already set.

        The run loop cannot use ``stop_event.wait`` here: during shutdown the
        event is typically already set, so waiting on it would return
        immediately and turn the flatten/reconcile loop into a busy spin.  A
        plain sleep, capped at the poll cadence and floored at 50ms, keeps the
        worker responsive to its 1/2/5-second retry schedule without burning a
        CPU core while it waits to become broker-confirmed flat.
        """

        snapshot = self.lifecycle.snapshot()
        if snapshot.state in {LifecycleState.FLAT, LifecycleState.STOPPED}:
            return
        if snapshot.next_retry_at is None:
            delay = min(max(float(self.poll_seconds), 0.05), 0.25)
        else:
            delay = min(
                max(snapshot.next_retry_at - time.monotonic(), 0.05),
                max(float(self.poll_seconds), 0.05),
            )
        time.sleep(delay)

    def _run_shutdown_cycle_if_requested(self) -> bool:
        """Translate stop signals and drive shutdown instead of exiting early.

        Also the per-poll safe point for a dashboard live/paper toggle: while
        RUNNING it calls `_apply_pending_live_mode_if_safe` (ADR-0021). Every
        worker loop calls this once per poll on its own thread, so a new loop
        must call it too, or toggles for that worker stay PENDING forever.
        """

        if self.stop_event.is_set() and self.lifecycle.snapshot().state is LifecycleState.RUNNING:
            self.request_worker_shutdown("STOP_EVENT")
        if self.lifecycle.snapshot().state is LifecycleState.RUNNING:
            # Every worker loop calls this once per poll, on the worker's own
            # thread and never mid-order -- the one place a dashboard toggle
            # may safely change `live_trading` (ADR-0021).
            self._apply_pending_live_mode_if_safe()
            return False
        self._advance_shutdown_lifecycle()
        return True

    def _live_mode_change_deferred(self) -> bool:
        """True while another thread of THIS worker may be placing an order.

        The base worker places every order on its own loop thread, so nothing
        else can be mid-order when the loop runs the apply step. A worker that
        places orders from a helper thread (the SL Hunting agent's inference
        pass) must override this, or a flip could land between the order
        path's two reads of `live_trading`.
        """

        return False

    def _apply_pending_live_mode_if_safe(self) -> None:
        """Apply a dashboard LIVE/PAPER request, but only while this worker is flat.

        Runs on the worker's own thread, so no order of this worker can be in
        flight. A request made while a position is open simply stays PENDING
        and takes effect before the next entry -- in BOTH directions, because:

        * live -> paper with a live leg open would switch off the live-only
          protections (the stale-feed liquidation clock) for real exposure, and
          a later add-on would be paper on top of a live position;
        * paper -> live with a paper position open would make a live add-on to a
          paper trade.

        A promotion is re-checked against the entry freezes here, because one
        may have appeared after the controller's broker gate passed.
        """

        seen = self.live_mode_slot.pending()
        if seen is None:
            return
        if seen == self.live_trading:
            self.live_mode_slot.resolve(seen, STATUS_APPLIED, "Already in that mode.")
            return
        if (
            self._paper_positions_active()
            or self._owned_open_positions()
            or self._orphan_live_legs
            or self._indeterminate_exit_paths
            or self._live_mode_change_deferred()
        ):
            return  # stays PENDING until flat and idle
        if seen:
            store_frozen, _ = self.store.execution_safety.entry_freeze_snapshot()
            if store_frozen or self._live_execution_frozen:
                reason = "Live entries are frozen pending reconciliation."
                if self.live_mode_slot.resolve(seen, STATUS_REFUSED, reason):
                    self.log.error("LIVE MODE TOGGLE REFUSED at apply | %s", reason)
                    _enqueue_live_mode_alert(
                        self.trade_event_queue,
                        "LIVE_MODE_REFUSED",
                        self.strategy_name,
                        f"PAPER -> LIVE refused: {reason}",
                        "PAPER",
                    )
                return
        if not self.live_mode_slot.resolve(seen, STATUS_APPLIED):
            return  # a newer request replaced this one; the next poll handles it
        self.live_trading = seen
        mode = "LIVE" if seen else "PAPER"
        self.log.warning(
            "LIVE MODE TOGGLE APPLIED | %s is now %s from its next entry%s.",
            self.strategy_name,
            mode,
            f" (real {LIVE_BROKER} orders)" if seen else "",
        )
        _enqueue_live_mode_alert(
            self.trade_event_queue,
            "LIVE_MODE_APPLIED",
            self.strategy_name,
            f"Now {mode} from the next entry (dashboard toggle).",
            mode,
        )

    def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
        """Request a retrying shutdown after a risk breach."""

        if not self.cutoff_handled:
            self.cutoff_handled = True
            self.log.error(
                "MAX_LOSS breached | Limit=%.2f | SessionPnL=%.2f | OpenPnL=%.2f. "
                "Blocking entries and flattening until broker-confirmed flat.",
                self.max_loss,
                total_pnl,
                open_pnl,
            )
        self.request_worker_shutdown("MAX_LOSS_BREACH")
        self._advance_shutdown_lifecycle()

    def handle_square_off_and_stop(self) -> None:
        """Request a retrying shutdown at the daily time cutoff."""

        if not self.cutoff_handled:
            self.cutoff_handled = True
            self.log.info(
                "%02d:%02d IST cutoff reached. Blocking entries and flattening until broker-confirmed flat.",
                self.square_off_hour,
                self.square_off_minute,
            )
        self.request_worker_shutdown("TIME_CUTOFF")
        self._advance_shutdown_lifecycle()

    # ------------------------------------------------------------------
    # Subclass contract (must be implemented by every concrete worker)
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Turn the shared 1-minute candles into this strategy's frame. Every concrete worker
        overrides this.
        """
        raise NotImplementedError

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """Decide and act on the newest strategy frame. Every concrete worker overrides this."""
        raise NotImplementedError

    def exit_position(self, reason: str) -> None:
        """Subclasses override. Default is a safe no-op for stubs."""
        return

    def after_exit(self, closed_position, reason: str) -> None:
        """Optional hook invoked at the end of `exit_position`."""
        return

    # ------------------------------------------------------------------
    # Main loop (shared by every concrete worker, except the bearish
    # Donchian worker which overrides `run` to also poll SL/target)
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Standard main loop, used by 5 of the 6 workers as-is.

        Loop flow per iteration:
        1. Risk check first  -> max-loss breach stops trading immediately.
        2. Time cutoff second -> daily square-off stops trading even if
           there is still strategy activity to process.
        3. Pre-open wait third -> no analysis before the strategy start
           time so we never enter off a half-formed morning bar.
        3a. `poll_safety_checks()` -> an optional every-poll exit hook
           (default no-op) for workers whose stop must not wait for a bar.
        4. Read the latest 1-min snapshot from the shared store. Bail out
           politely if the fetcher has not published enough bars yet.
        5. Build the strategy-specific frame (resampled + indicators) and
           bail out if it is too small.
        6. Signature-gate it: if the latest row is byte-identical to the
           last one we processed, skip — there is nothing new.
        7. Dispatch to the subclass's `process_strategy_frame`.

        The bearish Donchian worker overrides this loop to also run
        `_check_sl_target_and_exit()` on every poll. See its docstring
        for the rationale.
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

                # Optional every-poll risk hook (default no-op). A worker whose
                # spot stop/target must not wait for its next bar overrides it
                # and returns True when it attempted an exit.
                if self.poll_safety_checks():
                    self.wait_for_next_poll()
                    continue

                snapshot = self.store.get(self.timeframe)
                if snapshot is None or snapshot.frame.empty:
                    # Fetcher has not published anything yet (typical at
                    # process start). Wait politely instead of crashing.
                    self.wait_for_next_poll()
                    continue
                if len(snapshot.frame) < self.minimum_source_rows():
                    # Have data, but not enough warm-up history yet.
                    self.wait_for_next_poll()
                    continue

                if self.process_pending_entry(snapshot.frame):
                    self.wait_for_next_poll()
                    continue

                strategy_frame = self.build_strategy_frame(snapshot.frame)
                if strategy_frame is None or strategy_frame.empty:
                    self.wait_for_next_poll()
                    continue
                if len(strategy_frame) < self.minimum_strategy_rows():
                    # Strategy-specific extra warm-up requirement not met.
                    self.wait_for_next_poll()
                    continue

                frame_signature = build_last_row_signature(strategy_frame)
                if frame_signature is None:
                    self.wait_for_next_poll()
                    continue
                if self.last_processed_frame_signature == frame_signature:
                    # Nothing changed since the last poll — skip the work.
                    self.wait_for_next_poll()
                    continue

                self.last_processed_frame_signature = frame_signature
                self.process_strategy_frame(strategy_frame)
            except Exception as exc:
                # We never want one bad iteration to kill the whole worker
                # for the day. Log the trace and continue on the next poll.
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
