"""Market data: the shared store, position records, contracts and the fetchers.

Everything a worker READS about the market lives here:

* `SharedMarketDataStore` -- the one lock-guarded store that the single
  fetcher thread writes and every worker reads (1-min OHLC keyed by
  `(instrument, timeframe)`, LTPs, and the feed-health gate).
* `PaperPosition` / `HedgedPaperPosition` / `OptionSubscription` -- the small
  records workers use to describe what they hold and which LTPs they need.
* `DhanBrokerClient` -- the Dhan MARKET-DATA session (it never places orders;
  orders go through the separate `execution_client`).
* `OptionsContractResolver` -- the explicit expiry and strike rules.
* `CentralMarketDataFetcher` (REST) and `WebSocketMarketDataFetcher` (ticks),
  chosen by `_select_market_data_fetcher_class`, plus the BankNIFTY
  `SecondaryIndexPublisher` used only by the dashboard chart.
* Option-chain quote helpers behind the opt-in bid/ask spread gate.

Safety note: `SharedMarketDataStore.record_market_data_refresh` reads the
PRIMARY (NIFTY) frame on purpose. It drives the 30-second liquidation clock,
so nothing may make it depend on the secondary instrument.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from dependencies.tick_bar_builder import (
    SEGMENT_NAME_TO_FEED_CODE,
    SESSION_END,
    SESSION_FIRST_MINUTE,
    TickBarAggregator,
    divergence_stats,
    merge_official_and_tick_frames,
    packet_confirms_subscription,
    parse_marketfeed_packet,
    resolve_tick_minute,
)

from .config import (
    ATM_STRIKE_STEP,
    BANKNIFTY_INDEX_EXCHANGE_SEGMENT,
    BANKNIFTY_INDEX_INSTRUMENT_TYPE,
    BANKNIFTY_INDEX_SECURITY_ID,
    BANKNIFTY_STRIKE_STEP,
    DASHBOARD_BANKNIFTY_ENABLED,
    DASHBOARD_BANKNIFTY_REFRESH_SECONDS,
    FETCH_POLL_SECONDS,
    INTRADAY_LOOKBACK_DAYS,
    LOGGER_NAME,
    MARKET_DATA_HTTP_TIMEOUT_SECONDS,
    MARKET_DATA_SOURCE,
    MIN_BARS,
    NIFTY_INDEX_EXCHANGE_SEGMENT,
    NIFTY_INDEX_INSTRUMENT_TYPE,
    NIFTY_INDEX_SECURITY_ID,
    OPTION_EXCHANGE_SEGMENT,
    PRIMARY_INSTRUMENT,
    REQUIRED_TIMEFRAMES,
    SECONDARY_INSTRUMENT,
    WS_CONN_LIVENESS_SECONDS,
    WS_TRUEUP_DELAY_SECONDS,
    DhanContext,
    ExecutionLedger,
    LiveLegState,
    MarketDataHealth,
    MarketDataValidationError,
    MarketFeed,
    StartupExposureAudit,
    _env_float,
    complete_minute_bucket_mask,
    dhanhq,
    newest_completed_minute_timestamp,
    pd,
    stable_official_minutes,
    undo_price_rounding,
    validate_ohlc_frame,
)


@dataclass
class MarketSnapshot:
    """
    One snapshot of a centrally fetched timeframe.

    Fields:
    - `timeframe`        : source timeframe string ("1" for the 1-minute pool).
    - `frame`            : normalized OHLC DataFrame.
    - `source_candle_ts` : timestamp of the latest candle in `frame`.
    - `candle_signature` : lightweight fingerprint of the latest row's state.
    - `fetched_at`       : wall-clock time when the fetch completed.
    - `official_completed_minutes`: exact immutable REST minute stamps proven
      final for this generation.
    - `official_candle_ts`: compatibility maximum derived from that exact set,
      or ``None`` when the publisher has not proved any official coverage.

    Why we keep both `source_candle_ts` and `candle_signature`:
    - During a live 1-minute candle, the timestamp does not change but the
      high / low / close keep updating second by second.
    - `source_candle_ts` is enough to detect a NEW candle.
    - `candle_signature` is needed to detect content changes WITHIN the
      currently-forming candle. Workers use it to decide whether the strategy
      logic actually needs to re-run.
    """

    timeframe: str
    frame: pd.DataFrame
    source_candle_ts: pd.Timestamp | None
    candle_signature: tuple | None
    fetched_at: datetime
    # Websocket frames can contain a mix of official REST history and newer
    # tick-built rows.  CPR needs the exact REST minute identities, not merely a
    # maximum: a missing 09:57 must block the 09:55 five-minute bucket even when
    # official data already reaches 09:59.
    official_completed_minutes: frozenset[pd.Timestamp] = frozenset()
    # Compatibility view for existing non-CPR consumers. This is always derived
    # from ``official_completed_minutes`` by SharedMarketDataStore.update().
    official_candle_ts: pd.Timestamp | None = None


PRICE_QUALITY_BROKER_FILL = "BROKER_FILL"
PRICE_QUALITY_PAPER_FRESH_MARK = "PAPER_FRESH_MARK"
PRICE_QUALITY_MARK_FALLBACK = "MARK_FALLBACK"
PRICE_QUALITY_STALE_MARK = "STALE_MARK"
PRICE_QUALITY_UNKNOWN = "UNKNOWN"
COACH_ELIGIBLE_PRICE_QUALITIES = frozenset({PRICE_QUALITY_BROKER_FILL, PRICE_QUALITY_PAPER_FRESH_MARK})


@dataclass
class PaperPosition:
    """
    Runtime state for ONE single-leg paper trade (used by the eight ATM
    workers).

    Each ATM strategy worker owns exactly one of these. When the strategy is
    flat, the object's `active` flag is False. When in a trade, the object
    holds the option leg's identifiers, the entry fill, and any extra
    strategy-specific bookkeeping (e.g. trailing flags for Profit Shooter).

    ``direction`` describes the strategy's view of NIFTY spot; it is not an
    order side. Most workers express LONG/SHORT by buying CE/PE, but CPR AI may
    express a sideways LONG by selling PE or a sideways SHORT by selling CE.
    ``option_opening_side`` records that separate execution fact so exit and
    P&L code never has to infer it from direction or option right.
    """

    active: bool = False
    direction: str = ""
    symbol: str = ""
    quantity: int = 0
    entry_order_id: str = ""
    exit_order_id: str = ""
    # Strategy-side prices (NIFTY spot levels), used for stop/target rules.
    entry_underlying: float = 0.0
    stop_underlying: float = 0.0
    # Profit Shooter keeps its original 1.5R target around because trailing
    # mode arms only after that target is touched.
    target_underlying: float = 0.0
    # Renko-only flag.
    rr_armed: bool = False
    # Profit Shooter trailing-mode flags. Other strategies leave these False.
    trailing_active: bool = False
    pending_trailing_exit: bool = False
    # Goldmine-only: completed-candle counter that drives its time exit. Other
    # strategies leave this at 0.
    bars_in_trade: int = 0
    # Actual paper-fill price on the option leg (used for PnL).
    entry_trade_price: float = 0.0
    entry_price_quality: str = "UNKNOWN"
    exit_price_quality: str = "UNKNOWN"
    # Wall-clock entry time, naive local, matching `HedgedPaperPosition`'s
    # field of the same name and the `ts` stamp `publish_trade_event` puts on
    # every event. Optional so a session-state record written before this
    # field existed still resumes. REPORTING ONLY: no risk, sizing or
    # execution decision reads it.
    entry_timestamp: datetime | None = None
    # Option-leg metadata, locked at entry and reused on exit.
    option_security_id: int = 0
    option_exchange_segment: str = ""
    option_right: str = ""
    option_strike: float = 0.0
    option_expiry: date | None = None
    option_lot_size: int = 0
    # BUY is the historical ATM-family default. CPR AI (Trend-Day Rider) trades
    # use SELL, which makes both premium P&L and the eventual close side invert.
    option_opening_side: str = "BUY"
    # Immutable quantity snapshot for the real broker leg. ``None`` means this
    # is paper (including an explicit zero-fill fallback). Exit attempts replace
    # this snapshot with the ledger's newest value; the ledger itself remains the
    # only mutable authority.
    live_leg: LiveLegState | None = None

    @property
    def live_legs_open(self) -> bool:
        """Compatibility read: whether broker exposure is known or possible."""

        return self.live_leg is not None and self.live_leg.exposure_possible


@dataclass
class HedgedPaperPosition:
    """
    Runtime state for a TWO-leg hedged paper trade (used by the two Hedged
    Puts workers).

    Holds the main (sold) leg and the hedge (bought) leg side-by-side. A flat
    worker holds a default-constructed instance with `active=False`.

    Why a separate dataclass instead of overloading PaperPosition:
    - The single-leg flow has a different set of fields (rr_armed, trailing
      flags) that simply do not apply to a hedged position.
    - The hedged flow has TWO of every leg field; folding both into
      PaperPosition would force every read site to know which leg is which.
    - Keeping the shapes separate makes each worker's state machine
      type-checkable and unambiguous.
    """

    active: bool = False
    direction: str = ""

    # Snapshot at entry, used for logging / audit / SL-target anchoring.
    entry_underlying: float = 0.0
    entry_timestamp: datetime | None = None

    # -- Main leg (SELL PE for bullish, SELL CE for bearish) ----------------
    main_symbol: str = ""
    main_side: str = ""
    main_security_id: int = 0
    main_exchange_segment: str = ""
    main_right: str = ""
    main_strike: float = 0.0
    main_expiry: date | None = None
    main_lot_size: int = 0
    main_quantity: int = 0
    main_entry_price: float = 0.0
    main_entry_price_quality: str = "UNKNOWN"
    main_entry_order_id: str = ""

    # -- Hedge leg (BUY PE for bullish, BUY CE for bearish) -----------------
    hedge_symbol: str = ""
    hedge_side: str = ""
    hedge_security_id: int = 0
    hedge_exchange_segment: str = ""
    hedge_right: str = ""
    hedge_strike: float = 0.0
    hedge_expiry: date | None = None
    hedge_lot_size: int = 0
    hedge_quantity: int = 0
    hedge_entry_price: float = 0.0
    hedge_entry_price_quality: str = "UNKNOWN"
    hedge_entry_order_id: str = ""

    # Per-leg immutable snapshots.  One leg may be flat while the other still
    # carries quantity; no basket-wide boolean is allowed to erase that asymmetry.
    main_live_leg: LiveLegState | None = None
    hedge_live_leg: LiveLegState | None = None

    @property
    def live_legs_open(self) -> bool:
        """Compatibility read: whether either broker leg may still be exposed."""

        return any(state is not None and state.exposure_possible for state in (self.main_live_leg, self.hedge_live_leg))


@dataclass
class LTPSnapshot:
    """
    Cached last-traded-price snapshot for one (segment, security_id) pair.

    The fetcher batches LTP requests and writes results into the shared store
    using one of these per (segment, sec_id). Workers read from the cache;
    they do not call the broker each time they need a price.
    """

    segment: str
    security_id: int
    ltp: float
    fetched_at: datetime


@dataclass
class OptionSubscription:
    """
    Metadata for one option leg the fetcher should keep polling LTPs for.

    Workers register a leg right after entering a paper trade and unregister
    it on exit. The fetcher reads the subscription set every poll and includes
    those security_ids in its batched ticker_data call so all live MTM/exit
    pricing stays current.
    """

    security_id: int
    exchange_segment: str
    trading_symbol: str
    right: str
    strike: float
    expiry: date | None
    # False for a leg that is only WATCHED, never traded, by this runner (the
    # position-group monitor's carried legs). It is still fetched and kept
    # fresh, but a missing or stale price on it must never trip the feed-health
    # gate -- that gate drives the 30-second liquidation of every live strategy.
    affects_feed_health: bool = True


# =============================================================================
# SHARED THREAD-SAFE DATA STORE
# =============================================================================
class ExecutionSafetyCoordinator:
    """Broker-wide entry gate and one-at-a-time reconciliation trigger.

    Every strategy worker shares one :class:`SharedMarketDataStore`, so keeping
    this coordinator on the store makes an ambiguous order visible to every
    worker immediately.  MAT-101 deliberately keeps the gate frozen after the
    evidence probe: only MAT-102's quantity-aware reconciliation may prove the
    account safe and resume live entries.
    """

    def __init__(self) -> None:
        """Start with live entries allowed, no freeze reason and no reconciliation running."""
        self._lock = threading.Lock()
        # One live entry owns this lease from the shared-freeze check through
        # broker outcome classification.  An RLock lets a future multi-leg
        # entry hold an outer basket lease while individual legs reuse the same
        # boundary on the same thread.
        self._entry_submission_lock = threading.RLock()
        self._entries_frozen = False
        self._freeze_reason = ""
        self._freeze_exposure_ids: set[str] = set()
        self._freeze_unattributed = False
        self._reconciliation_running = False

    def freeze_entries(self, reason: str, exposure_id: str = "") -> bool:
        """Freeze new live entries, preserving the first broker evidence."""

        with self._lock:
            newly_frozen = not self._entries_frozen
            if newly_frozen:
                self._entries_frozen = True
                self._freeze_reason = str(reason).strip()
            normalized_id = str(exposure_id).strip()
            if normalized_id:
                self._freeze_exposure_ids.add(normalized_id)
            else:
                self._freeze_unattributed = True
            return newly_frozen

    def entry_freeze_snapshot(self) -> tuple[bool, str]:
        """Return an atomic copy of the shared entry-gate state."""

        with self._lock:
            return self._entries_frozen, self._freeze_reason

    def freeze_attribution_snapshot(self) -> tuple[frozenset[str], bool]:
        """Return exposure IDs that contributed to the current entry freeze."""

        with self._lock:
            return frozenset(self._freeze_exposure_ids), self._freeze_unattributed

    def acquire_entry_submission_lease(self, timeout: float = 10.0) -> bool:
        """Serialize a live entry through final broker classification."""

        return self._entry_submission_lock.acquire(timeout=max(0.0, float(timeout)))

    def release_entry_submission_lease(self) -> None:
        """Release a lease acquired by :meth:`acquire_entry_submission_lease`."""

        self._entry_submission_lock.release()

    def try_start_reconciliation(self) -> bool:
        """Claim the single background reconciliation slot, if it is idle."""

        with self._lock:
            if self._reconciliation_running:
                return False
            self._reconciliation_running = True
            return True

    def finish_reconciliation_pass(self) -> None:
        """Release the probe slot without unfreezing live entries."""

        with self._lock:
            self._reconciliation_running = False

    def unfreeze_entries_after_reconciliation(self) -> None:
        """Reopen the shared gate after a read-only audit proves the account flat."""

        with self._lock:
            self._entries_frozen = False
            self._freeze_reason = ""
            self._freeze_exposure_ids.clear()
            self._freeze_unattributed = False


class SharedMarketDataStore:
    """
    Thread-safe storage for centrally fetched OHLC and LTP values.

    This is the single rendezvous between the producer thread (the fetcher)
    and the consumer threads (the eleven workers). One `threading.Lock` guards
    every mutation, so a reader can never see a half-written snapshot.

    Three independent pools live inside:
    1. `_snapshots`          - source-timeframe OHLC, keyed
                               (instrument, timeframe). Only the source
                               timeframe "1" is ever published; higher
                               timeframes stay derived per worker.
    2. `_ltp_snapshots`      - latest LTPs keyed by (segment, security_id).
    3. `_option_subscriptions` - option legs the fetcher should poll.

    `instrument` defaults to `PRIMARY_INSTRUMENT` on every accessor, so the
    ~29 workers' `store.get("1")` reads the NIFTY frame exactly as they always
    have. The dimension exists for the monitoring chart's second index, which
    nothing trades off; the feed-health gate below stays pinned to the primary.
    """

    def __init__(self) -> None:
        """Create the one store every thread shares, empty until the fetcher publishes.

        It holds the candles and LTPs, the option-quote subscriptions (with their owners), the
        feed-health gate, the execution-safety coordinator and order ledger, and the sets of
        carried legs the account audit may excuse. The comment on each field says which lock
        guards it.
        """
        self._lock = threading.Lock()
        self._snapshots: dict[tuple[str, str], MarketSnapshot] = {}
        self._ltp_snapshots: dict[tuple[str, int], LTPSnapshot] = {}
        self._option_subscriptions: dict[tuple[str, int], OptionSubscription] = {}
        # A physical quote is shared by every worker holding the same contract.
        # Track logical owners separately so one worker's exit cannot tear down
        # another worker's still-open market-data leg.
        self._option_subscription_owners: dict[tuple[str, int], set[str]] = {}
        # The subset of each key's owners that need it health-gated. A contract
        # the group monitor shares with a trading worker stays gated for exactly
        # as long as that worker holds it.
        self._option_subscription_health_owners: dict[tuple[str, int], set[str]] = {}
        self.market_data_health = MarketDataHealth()
        self.execution_safety = ExecutionSafetyCoordinator()
        # The execution ledger is separate from market-data snapshots because it
        # has its own lock and must survive strategy-frame refreshes.  Every live
        # order leg is registered here before the broker submission starts.
        self.execution_ledger = ExecutionLedger()
        self.startup_exposure_audit: StartupExposureAudit | None = None
        # ADR-0023: broker symbols of the operator's declared carried legs, as of
        # the latest account audit. A live entry on one of these contracts is
        # refused, so the runner's exposure and the operator's never share a
        # contract. Empty unless LIVE_TOLERATE_DECLARED_CARRIED_LEGS is on.
        self.declared_carried_symbols: frozenset[str] = frozenset()
        # Guards every write of `declared_carried_symbols` together with
        # `overnight_declared_legs`. The account audit (supervisor / dashboard
        # threads) and the BTST worker both rebuild the symbol set; without one
        # lock a read-then-write on one thread could silently drop a symbol the
        # other had just added. Readers need no lock (whole-object replace).
        self.declared_symbols_lock = threading.Lock()
        # Legs the BTST worker carried overnight, as {(broker symbol, "NRML"):
        # signed quantity} (long = positive). Empty unless this session armed
        # BTST live and its own book named them. The account audit excuses
        # EXACTLY these legs (same symbol, product and quantity) and nothing else.
        # Always REPLACED with a new dict, never mutated in place: other threads
        # read it through the account audit.
        self.overnight_declared_legs: dict[tuple[str, str], int] = {}
        # Ledger exposure ids of legs a strategy (BTST) deliberately carries
        # overnight. The end-of-day runner-flat check ignores exactly these.
        # Only that worker writes it, and only AFTER its book was saved with the
        # leg, so a carried leg is never excused without a durable record.
        self.carried_exposure_ids: set[str] = set()
        # Remains true after the first worker is enabled live, even if a broker
        # timeout later poisons/logs out the session. Shutdown then knows that a
        # missing session is indeterminate rather than proof of no exposure.
        self.live_session_started = False

    # ------------------------------------------------------------------
    # OHLC pool
    # ------------------------------------------------------------------
    def update(
        self,
        timeframe: str,
        frame: pd.DataFrame,
        *,
        instrument: str = PRIMARY_INSTRUMENT,
        official_completed_minutes: Iterable[pd.Timestamp | datetime] | None = None,
        official_candle_ts: pd.Timestamp | datetime | None = None,
    ) -> MarketSnapshot:
        """
        Atomically replace the stored snapshot for `(instrument, timeframe)`.

        The new snapshot is built BEFORE the lock is taken; only the swap
        happens under lock so the critical section stays small.

        ``official_completed_minutes`` is optional because a pure tick publisher
        has no official coverage to claim. REST-backed publishers pass every
        proven-final minute in the same update as the matching frame. The legacy
        ``official_candle_ts`` argument remains a compatibility input for older
        callers; it is converted to a one-element exact collection.
        """
        validated = validate_ohlc_frame(frame)
        source_candle_ts = pd.to_datetime(validated.iloc[-1]["timestamp"])
        candle_signature = build_last_row_signature(validated)
        # Either a zero/one element tuple built here or the caller's own
        # iterable; declared up front so the second branch is not measured
        # against the shape of the first.
        raw_official_minutes: Iterable[Any]
        if official_completed_minutes is None:
            raw_official_minutes = () if official_candle_ts is None else (official_candle_ts,)
        else:
            raw_official_minutes = official_completed_minutes
        normalized_official_values: set[pd.Timestamp] = set()
        for value in raw_official_minutes:
            timestamp = pd.Timestamp(value)
            if pd.isna(timestamp):
                continue
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_convert(ZoneInfo("Asia/Kolkata")).tz_localize(None)
            normalized_official_values.add(timestamp)
        normalized_official_minutes = frozenset(normalized_official_values)
        derived_official_candle_ts = max(normalized_official_minutes, default=None)

        snapshot = MarketSnapshot(
            timeframe=str(timeframe),
            frame=validated,
            source_candle_ts=source_candle_ts,
            candle_signature=candle_signature,
            fetched_at=datetime.now(ZoneInfo("Asia/Kolkata")),
            official_completed_minutes=normalized_official_minutes,
            official_candle_ts=derived_official_candle_ts,
        )
        with self._lock:
            self._snapshots[(str(instrument), str(timeframe))] = snapshot
        return snapshot

    def get(self, timeframe: str, *, instrument: str = PRIMARY_INSTRUMENT) -> MarketSnapshot | None:
        """
        Return a fresh `MarketSnapshot` whose `frame` is a pandas copy.

        Workers can mutate their local copy freely without affecting the
        shared store.
        """
        with self._lock:
            snapshot = self._snapshots.get((str(instrument), str(timeframe)))
        if snapshot is None:
            return None

        return MarketSnapshot(
            timeframe=snapshot.timeframe,
            frame=snapshot.frame.copy(),
            source_candle_ts=snapshot.source_candle_ts,
            candle_signature=snapshot.candle_signature,
            fetched_at=snapshot.fetched_at,
            official_completed_minutes=snapshot.official_completed_minutes,
            official_candle_ts=snapshot.official_candle_ts,
        )

    def peek_snapshot_meta(
        self, timeframe: str, *, instrument: str = PRIMARY_INSTRUMENT
    ) -> tuple[tuple | None, pd.Timestamp | None, datetime] | None:
        """Metadata for one stored snapshot WITHOUT copying its frame.

        `get()` copies roughly 2,200 rows every call, which is the wrong price
        to pay for the once-a-second question "has anything changed?". This
        reads three already-materialized attributes under the same lock,
        mutates nothing, and is safe from any thread.

        Returns `(candle_signature, source_candle_ts, fetched_at)`, or None
        when that instrument/timeframe pair has never been published.
        """
        with self._lock:
            snapshot = self._snapshots.get((str(instrument), str(timeframe)))
            if snapshot is None:
                return None
            return (
                snapshot.candle_signature,
                snapshot.source_candle_ts,
                snapshot.fetched_at,
            )

    # ------------------------------------------------------------------
    # LTP pool
    # ------------------------------------------------------------------
    def update_ltp_map(self, ltp_map: dict[tuple[str, int], float]) -> None:
        """
        Bulk update the LTP cache from a dict of {(segment, sec_id): price}.

        Non-positive prices are ignored. Each call is one atomic block under
        the lock so concurrent readers always see a coherent set.
        """
        if not ltp_map:
            return
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        with self._lock:
            for (segment, sec_id), price in ltp_map.items():
                try:
                    numeric_price = float(price)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(numeric_price) or numeric_price <= 0:
                    continue
                key = (str(segment), int(sec_id))
                self._ltp_snapshots[key] = LTPSnapshot(
                    segment=str(segment),
                    security_id=int(sec_id),
                    ltp=numeric_price,
                    fetched_at=now,
                )

    def touch_ltp_freshness(self, keys: set[tuple[str, int]]) -> None:
        """
        Re-stamp already-cached LTPs as fresh (websocket health support).

        A tick feed only delivers a price when an instrument TRADES, so a
        quiet option leg would look "stale" to the health gate even though
        the feed is fine. While the websocket connection is alive, the
        producer touches every confirmed-subscribed key so its last trade
        price keeps counting as current. Only keys that already hold a
        positive price are touched -- this can never invent a price.
        """
        if not keys:
            return
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        with self._lock:
            for key in keys:
                snapshot = self._ltp_snapshots.get(key)
                if snapshot is not None and snapshot.ltp > 0:
                    snapshot.fetched_at = now

    def get_ltp_by_secid(
        self,
        segment: str,
        security_id: int,
        fallback: float = 0.0,
        *,
        max_age_seconds: float | None = None,
    ) -> float:
        """
        Read the newest cached LTP for one (segment, security_id) pair.

        This method NEVER calls the broker; it just returns whatever the
        fetcher has already cached, falling back to `fallback` when nothing
        positive is available yet.

        `max_age_seconds` bounds how old that cached price may be. The default
        (None) keeps the historical behaviour -- any positive price, at any age.
        Callers that are about to BOOK a trade at this price pass a bound,
        because a mark is only worth what its age allows: on 2026-07-30 a
        snapshot left behind by an earlier trade on the SAME strike was returned
        ~24 minutes later and recorded a NIFTY entry at 112.55 against a real
        fill of 125.00. A leg that is no longer subscribed stops being
        re-stamped by `touch_ltp_freshness`, so age is a true signal here.
        """
        key = (str(segment), int(security_id))
        if max_age_seconds is not None:
            try:
                maximum_age = float(max_age_seconds)
            except (TypeError, ValueError):
                return float(fallback)
            if not math.isfinite(maximum_age) or maximum_age <= 0:
                return float(fallback)
        else:
            maximum_age = None
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        with self._lock:
            snapshot = self._ltp_snapshots.get(key)
            if snapshot is not None and snapshot.ltp > 0:
                if maximum_age is None:
                    return snapshot.ltp
                age_seconds = (now - snapshot.fetched_at).total_seconds()
                if 0 <= age_seconds <= maximum_age:
                    return snapshot.ltp
        return float(fallback)

    # ------------------------------------------------------------------
    # Option-leg subscription pool
    # ------------------------------------------------------------------
    def register_option_subscription(
        self,
        subscription: OptionSubscription,
        *,
        owner_id: str,
    ) -> bool:
        """Tell the fetcher to keep polling LTP for this option leg.

        Returns True when this owner acquired the leg, False when the same owner
        already held it. Different workers may share one physical subscription;
        releasing one owner never removes the feed or snapshot for the others.
        """
        normalized_owner = str(owner_id).strip()
        if not normalized_owner:
            raise ValueError("option subscription owner_id must not be blank")
        key = (str(subscription.exchange_segment), int(subscription.security_id))
        with self._lock:
            owners = self._option_subscription_owners.setdefault(key, set())
            newly_owned = normalized_owner not in owners
            owners.add(normalized_owner)
            health_owners = self._option_subscription_health_owners.setdefault(key, set())
            if subscription.affects_feed_health:
                health_owners.add(normalized_owner)
            else:
                health_owners.discard(normalized_owner)
            self._option_subscriptions[key] = subscription
            return newly_owned

    def unregister_option_subscription(
        self,
        segment: str,
        security_id: int,
        *,
        owner_id: str,
    ) -> None:
        """Release one owner's leg and evict it after the final owner leaves.

        The cached LTP goes with it. Leaving the snapshot behind is what made a
        closed leg's last price look usable to the next trade on the same strike
        (2026-07-30): the subscription stopped, so nothing refreshed it, but
        `get_ltp_by_secid` still handed it out. Every caller already treats a
        missing price as "fetch it directly", which is the correct behaviour.
        """
        normalized_owner = str(owner_id).strip()
        if not normalized_owner:
            raise ValueError("option subscription owner_id must not be blank")
        key = (str(segment), int(security_id))
        with self._lock:
            owners = self._option_subscription_owners.get(key)
            if owners is None:
                return
            owners.discard(normalized_owner)
            self._option_subscription_health_owners.get(key, set()).discard(normalized_owner)
            if owners:
                return
            self._option_subscription_owners.pop(key, None)
            self._option_subscription_health_owners.pop(key, None)
            self._option_subscriptions.pop(key, None)
            self._ltp_snapshots.pop(key, None)

    def snapshot_option_subscriptions(self) -> list[OptionSubscription]:
        """Return a list copy of all currently subscribed option legs.

        Each copy's ``affects_feed_health`` is true when ANY current owner needs
        the leg health-gated, whatever the last registrant asked for.
        """
        with self._lock:
            return [
                replace(
                    subscription,
                    affects_feed_health=bool(self._option_subscription_health_owners.get(key)),
                )
                for key, subscription in self._option_subscriptions.items()
            ]

    # ------------------------------------------------------------------
    # Whole-feed health
    # ------------------------------------------------------------------
    def begin_market_data_monitoring(self) -> None:
        """Enable live freshness enforcement when the producer thread starts."""

        self.market_data_health.begin_monitoring(now=datetime.now(ZoneInfo("Asia/Kolkata")))

    def record_market_data_refresh(
        self,
        *,
        ohlc_ok: bool,
        required_ltp_keys: set[tuple[str, int]],
    ):
        """Publish one combined OHLC/LTP refresh result to the health gate."""

        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        with self._lock:
            # PINNED to the primary instrument, and it must stay pinned. This
            # feed-health result drives the 30-second liquidation clock, so a
            # secondary index published for the monitoring chart -- stale,
            # empty, or failing outright -- must be incapable of reaching it.
            source = self._snapshots.get((PRIMARY_INSTRUMENT, "1"))
            frame = source.frame.copy() if source is not None else pd.DataFrame()
            ltp_times = {
                key: snapshot.fetched_at for key, snapshot in self._ltp_snapshots.items() if key in required_ltp_keys
            }
        return self.market_data_health.record_refresh(
            ohlc_ok=ohlc_ok,
            newest_completed_bar=newest_completed_minute_timestamp(frame, now=now),
            ltp_fetched_at=ltp_times,
            required_ltp_keys=required_ltp_keys,
            now=now,
        )


# =============================================================================
# SMALL UTILITY HELPERS
# =============================================================================
def _safe_float(value, default=0.0) -> float:
    """Convert anything to float without crashing; fall back to `default`."""
    try:
        return float(value)
    except Exception:
        return default


def _to_int_safe(value, default=0) -> int:
    """Convert anything to int without crashing; fall back to `default`."""
    try:
        return int(float(value))
    except Exception:
        return default


def _first_existing_col(df: pd.DataFrame, names) -> str | None:
    """
    Case-insensitively look up the first column from `names` that exists in
    `df`. Used for instrument-master parsing where column names can vary
    slightly between CSV snapshots.
    """
    col_map = {str(column).strip().lower(): column for column in df.columns}
    for name in names:
        key = str(name).strip().lower()
        if key in col_map:
            return col_map[key]
    return None


def _infer_epoch_unit(values: pd.Series) -> Literal["s", "ms", "us", "ns"]:
    """
    Guess whether a numeric timestamp series is in seconds, milliseconds,
    or microseconds based on the magnitude of its largest value.

    DhanHQ historical responses can return any of the three units depending
    on endpoint version; we infer per-call rather than hard-code one unit.
    """
    nums = pd.to_numeric(values, errors="coerce").dropna()
    if nums.empty:
        return "ms"

    max_value = float(nums.max())
    if max_value > 1e14:
        return "us"
    if max_value > 1e11:
        return "ms"
    return "s"


def _validate_single_epoch_unit(values: pd.Series) -> None:
    """Reject a payload that mixes seconds, milliseconds, or microseconds."""

    nums = pd.to_numeric(values, errors="coerce").dropna().abs()
    if nums.empty:
        return
    units = {"us" if value > 1e14 else "ms" if value > 1e11 else "s" for value in nums}
    if len(units) != 1:
        raise MarketDataValidationError(f"Dhan timestamp payload mixes epoch units: {', '.join(sorted(units))}")


def _drop_rare_impossible_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the odd candle that cannot be real; refuse the data when there are many.

    Dhan's history rarely holds one, such as a high below its own close, or a price of
    zero. Both kinds must be caught HERE: `validate_ohlc_frame`, which runs next,
    refuses the whole answer for a single candle like that. The history
    downloader (`drop_impossible_candles` in `data_extractors/`) tolerates the same
    share: up to one in a thousand is noise, more means that the answer is wrong.
    """
    body = frame[["open", "close"]]
    prices = frame[["open", "high", "low", "close"]]
    # A missing price (NaN) fails `> 0` and an infinite one fails `< inf`, so
    # only candles with four real, positive prices count as possible.
    real = ((prices > 0) & (prices < math.inf)).all(axis=1)
    possible = real & (frame["high"] >= body.max(axis=1)) & (frame["low"] <= body.min(axis=1))
    dropped = int((~possible).sum())
    if dropped > len(frame) / 1000:
        raise MarketDataValidationError(f"{dropped} of {len(frame)} candles are impossible")
    return frame.loc[possible].reset_index(drop=True)


def normalize_dhan_intraday_response(
    resp, *, drop_impossible: bool = False, include_volume: bool = False
) -> pd.DataFrame:
    """
    Normalize a `dhanhq.intraday_minute_data` response into a standard
    OHLC DataFrame with columns: timestamp, open, high, low, close.

    The DhanHQ wire shape is:
        {
            "status": "success",
            "data":   {"timestamp": [...], "open": [...], "high": [...],
                       "low": [...], "close": [...], "volume": [...]},
            "remarks": ...
        }

    All quirks (UTC vs IST, second/ms/us epoch, etc.) are flattened here so
    the rest of the pipeline can assume one consistent schema.

    One impossible candle normally rejects the whole answer, because the live feed
    asks again two seconds later. ``drop_impossible`` is for a long history that is
    requested once per session: there, a rare one is dropped instead.

    ``include_volume`` adds a ``volume`` column, for OPTION candles only (the index
    itself has no traded volume). A response without volume is refused rather than
    filled with zeros. One impossible value (Dhan very rarely sends a negative one)
    becomes NaN, meaning "unknown", for the strategy to leave out.
    """
    if not isinstance(resp, dict):
        raise ValueError(f"Unexpected dhanhq response type: {type(resp).__name__}")

    status = str(resp.get("status", "")).strip().lower()
    if status and status != "success":
        remarks = resp.get("remarks") or resp.get("data") or resp.get("message")
        raise ValueError(f"dhanhq API failed: status={status}, remarks={remarks}")

    data = resp.get("data")
    if data is None:
        raise ValueError("dhanhq response has no 'data' key")

    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError("dhanhq response data is empty")

    col_map = {str(column).lower(): column for column in df.columns}

    ts_col = None
    for candidate in ["timestamp", "start_time", "starttime", "datetime", "date", "time"]:
        if candidate in col_map:
            ts_col = col_map[candidate]
            break
    if ts_col is None:
        raise ValueError(f"No timestamp column found in {list(df.columns)}")

    o_col = col_map.get("open")
    h_col = col_map.get("high")
    l_col = col_map.get("low")
    c_col = col_map.get("close")
    if not all([o_col, h_col, l_col, c_col]):
        raise ValueError(f"OHLC columns missing in {list(df.columns)}")

    ts_numeric = pd.to_numeric(df[ts_col], errors="coerce")
    if ts_numeric.notna().sum() >= max(1, len(df) // 2):
        _validate_single_epoch_unit(ts_numeric)
        unit = _infer_epoch_unit(ts_numeric)
        ts = pd.to_datetime(ts_numeric, unit=unit, errors="coerce", utc=True)
    else:
        ts = pd.to_datetime(df[ts_col], errors="coerce", utc=True)

    # Convert UTC timestamps into Indian market time. Every strategy in the
    # project reasons in Asia/Kolkata local time.
    ts_local = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    out = pd.DataFrame(
        {
            "timestamp": ts_local,
            "open": pd.to_numeric(df[o_col], errors="coerce"),
            "high": pd.to_numeric(df[h_col], errors="coerce"),
            "low": pd.to_numeric(df[l_col], errors="coerce"),
            "close": pd.to_numeric(df[c_col], errors="coerce"),
        }
    )

    if include_volume:
        # Added after the price columns, and only on request, so that callers which
        # never asked for volume keep receiving exactly the table they always had.
        v_col = col_map.get("volume")
        if v_col is None:
            raise ValueError(f"Volume column missing in {list(df.columns)}")
        volume = pd.to_numeric(df[v_col], errors="coerce")
        out["volume"] = volume.where((volume >= 0) & (volume < math.inf))

    if drop_impossible:
        out = _drop_rare_impossible_candles(undo_price_rounding(out))
    out = validate_ohlc_frame(out)
    if len(out) < MIN_BARS:
        raise ValueError(f"Need >= {MIN_BARS} bars, got {len(out)}")
    return out


def build_last_row_signature(frame: pd.DataFrame) -> tuple | None:
    """
    Fingerprint the latest row of an OHLC table.

    Workers use this fingerprint to decide whether the latest candle changed
    enough to warrant re-running the strategy. Without this guard, the
    fetcher's continuous polling would force the strategy logic to repeat
    every 2 seconds even when nothing changed.

    Composition: (row_count, latest_ts, last_open, last_high, last_low,
    last_close). Simple but strong enough to detect intra-minute high/low
    updates as well as new candle arrivals.
    """
    if frame is None or frame.empty:
        return None

    last_row = frame.iloc[-1]
    last_ts = None
    if "timestamp" in frame.columns:
        try:
            last_ts = pd.to_datetime(last_row["timestamp"], errors="coerce")
        except Exception:
            last_ts = last_row["timestamp"]

    values = [len(frame), last_ts]
    for column in ("open", "high", "low", "close"):
        if column in frame.columns:
            values.append(round(_safe_float(last_row[column], 0.0), 8))
        else:
            values.append(None)
    return tuple(values)


def resample_ohlc_from_1m(ohlc: pd.DataFrame, timeframe_minutes: int) -> pd.DataFrame:
    """
    Resample 1-minute OHLC into a higher timeframe, KEEPING ONLY COMPLETE BARS.

    Worked example: with `timeframe_minutes=5`, a 5-minute bar is kept only
    if all 5 underlying 1-minute candles exist. That prevents any worker
    from ever evaluating a partially formed bar, which is the whole point
    of the strategies' "evaluate on closed candles only" rule.

    Steps:
    1. Sort by timestamp.
    2. Resample with first/max/min/last aggregation.
    3. Count how many 1-min rows fed each resampled bucket.
    4. Drop buckets that did not get the full count.
    """
    if int(timeframe_minutes) <= 1:
        return ohlc.copy()

    required_columns = ["timestamp", "open", "high", "low", "close"]
    missing = [column for column in required_columns if column not in ohlc.columns]
    if missing:
        raise ValueError(f"Missing required columns for resampling: {', '.join(missing)}")

    frame = ohlc.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        return frame

    # Count-only completeness can accept a duplicate minute while another
    # minute is missing. Keep a bucket only when every exact minute slot occurs
    # once and in order.
    complete_mask = complete_minute_bucket_mask(
        pd.DatetimeIndex(frame["timestamp"]),
        int(timeframe_minutes),
    )
    frame = frame.loc[complete_mask.to_numpy()].reset_index(drop=True)
    if frame.empty:
        return pd.DataFrame(columns=required_columns)

    rule = f"{int(timeframe_minutes)}min"
    indexed = frame.set_index("timestamp")

    resampled = indexed.resample(rule, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
        }
    )
    resampled["source_bar_count"] = indexed["close"].resample(rule, label="left", closed="left").count()

    # Only fully formed bars are safe for strategy logic.
    resampled = resampled.dropna(subset=["open", "high", "low", "close"])
    resampled = resampled[resampled["source_bar_count"] == int(timeframe_minutes)]

    if resampled.empty:
        return pd.DataFrame(columns=required_columns)

    resampled = resampled.drop(columns=["source_bar_count"]).reset_index()
    return resampled


# =============================================================================
# DHAN BROKER CLIENT WRAPPER
# =============================================================================
class DhanBrokerClient:
    """
    Thin wrapper around the DhanHQ Python SDK.

    Responsibilities:
    - Hold one authenticated `dhanhq` client.
    - Expose only the two calls this runner needs:
        1. Fetch 1-minute intraday OHLC for the NIFTY spot index.
        2. Fetch a batch of LTPs for a (segment -> [security_id]) dict.

    Funnelling everything through this wrapper means future SDK changes
    require edits in just one place.
    """

    def __init__(self, client_code: str, access_token: str):
        """Open the Dhan MARKET-DATA session and cap its HTTP timeout.

        This session only reads candles, LTPs and option chains. Live orders go through the
        separate ``execution_client`` chosen in ``trading_runtime/config.py``.
        """
        # In dhanhq >= 2.1, the SDK constructor takes a `DhanContext` object
        # instead of raw (client_id, access_token) positional arguments.
        # Building the context up front lets us reuse the same authenticated
        # session for every call (intraday OHLC, ticker LTPs, etc.).
        self._dhan_context = DhanContext(client_code, access_token)
        self.dhan = dhanhq(self._dhan_context)
        # The SDK's native HTTP deadline is 60s. That is far too long for a
        # producer thread: a single slow Dhan response parks the caller for a
        # whole minute (seen 2026-07-22). DhanContext swallows its own errors
        # and can hand back a half-built object, so verify rather than assume.
        try:
            http = self._dhan_context.get_dhan_http()
            if http is not None:
                http.timeout = MARKET_DATA_HTTP_TIMEOUT_SECONDS
            else:
                logging.getLogger(f"{LOGGER_NAME}.broker").warning(
                    "DhanContext produced no HTTP layer; market-data calls keep the SDK's 60s default timeout."
                )
        except Exception as exc:  # pragma: no cover - defensive
            logging.getLogger(f"{LOGGER_NAME}.broker").warning("Could not bound the market-data HTTP timeout: %s", exc)

    def fetch_index_1m_ohlc(
        self,
        security_id: int,
        exchange_segment: str,
        instrument_type: str,
        lookback_days: int = INTRADAY_LOOKBACK_DAYS,
        *,
        drop_impossible: bool = False,
        include_volume: bool = False,
    ) -> pd.DataFrame:
        """Pull a rolling window of 1-minute OHLC candles for the given index or option.

        ``drop_impossible`` and ``include_volume``: see `normalize_dhan_intraday_response`.
        """
        today = datetime.now().date()
        from_date = (today - timedelta(days=max(1, int(lookback_days)))).strftime("%Y-%m-%d")
        to_date = today.strftime("%Y-%m-%d")

        resp = self.dhan.intraday_minute_data(
            security_id=str(security_id),
            exchange_segment=str(exchange_segment),
            instrument_type=str(instrument_type),
            from_date=from_date,
            to_date=to_date,
            interval=1,
        )
        return normalize_dhan_intraday_response(
            resp, drop_impossible=drop_impossible, include_volume=include_volume
        )

    def fetch_ltp_map(
        self,
        securities_by_segment: dict[str, list[int]],
    ) -> dict[tuple[str, int], float]:
        """
        Fetch LTPs for a batch of (segment -> [security_id,...]) entries.

        Expected request shape:
            {"IDX_I": [13], "NSE_FNO": [49081, 49082, ...]}

        Expected response shape (abridged):
            {"status": "success",
             "data": {"IDX_I": {"13": {"last_price": 22450.1}}, ...}}

        DhanHQ sometimes nests the segment map one level deeper under an
        inner `"data"` key; we unwrap that defensively.

        Returns a flat dict {(segment, security_id): price} with non-positive
        entries dropped silently.
        """
        result: dict[tuple[str, int], float] = {}
        cleaned: dict[str, list[int]] = {}
        for segment, ids in (securities_by_segment or {}).items():
            if not ids:
                continue
            filtered = [int(sid) for sid in ids if int(sid) > 0]
            if filtered:
                cleaned[str(segment)] = sorted(set(filtered))
        if not cleaned:
            return result

        resp = self.dhan.ticker_data(cleaned)
        if not isinstance(resp, dict):
            return result

        status = str(resp.get("status", "")).strip().lower()
        if status and status != "success":
            return result

        payload = resp.get("data")
        if (
            isinstance(payload, dict)
            and "data" in payload
            and isinstance(payload["data"], dict)
            and all(isinstance(v, dict) for v in payload["data"].values())
        ):
            payload = payload["data"]
        if not isinstance(payload, dict):
            return result

        for segment, sec_map in payload.items():
            if not isinstance(sec_map, dict):
                continue
            for sec_id_str, entry in sec_map.items():
                try:
                    sec_id = int(sec_id_str)
                except (TypeError, ValueError):
                    continue
                price = 0.0
                if isinstance(entry, dict):
                    for key in ("last_price", "ltp", "LTP", "close", "price"):
                        if key in entry:
                            price = _safe_float(entry[key], 0.0)
                            if price > 0:
                                break
                elif isinstance(entry, (int, float)):
                    price = float(entry)
                elif isinstance(entry, str):
                    price = _safe_float(entry, 0.0)
                if price > 0:
                    result[(str(segment), int(sec_id))] = float(price)
        return result

    def make_market_feed(self, instruments: list[tuple[int, str, int]]) -> MarketFeed:
        """
        Construct a FRESH marketfeed websocket client for the given
        instruments (tuples of ``(segment_code, "security_id", request_code)``).

        Must be called from the thread that will drive the feed: the SDK binds
        a brand-new asyncio event loop to the CONSTRUCTING thread, so building
        it elsewhere leaves `run_forever`/`get_data` pointed at the wrong loop.
        A fresh instance per connection attempt also means a reconnect never
        depends on SDK-internal state from the dead connection.
        """
        return MarketFeed(self._dhan_context, instruments, version="v2")

    def fetch_option_chain(
        self,
        under_security_id: int,
        under_exchange_segment: str,
        expiry: date,
    ) -> dict:
        """
        Fetch the live option chain (with Greeks) for one underlying expiry.

        DhanHQ's `/optionchain` endpoint returns LTP, IV, OI, and per-leg
        Greeks (delta, gamma, theta, vega) for every listed strike. The
        Delta-0.2 Hedged Spread strategy uses this ONCE at 09:20 to pick
        its monitored CE/PE strikes; thereafter it relies on the cheaper
        `ticker_data` LTP batch (much higher rate-limit) for ongoing
        premium tracking. So even though this endpoint is "expensive"
        on the rate-limit budget, we only call it about once per session.

        Args:
            under_security_id: The DhanHQ security_id of the underlying.
                For NIFTY index this is 13 (see NIFTY_INDEX_SECURITY_ID).
            under_exchange_segment: Segment string for the underlying.
                For NIFTY index this is "IDX_I".
            expiry: A `date` instance for the target expiry. We format it
                as "YYYY-MM-DD" before sending so the wire format matches
                DhanHQ's documented schema.

        Returns:
            The raw response dict. Typical shape (abridged):
                {
                  "status": "success",
                  "data": {
                    "last_price": 22411.85,
                    "oc": {
                      "22000.000000": {
                        "ce": {
                          "last_price": 481.7,
                          "implied_volatility": 12.5,
                          "greeks": {
                            "delta": 0.74,
                            "gamma": 0.001,
                            "theta": -8.5,
                            "vega":  6.8
                          }
                        },
                        "pe": {...}
                      },
                      ...
                    }
                  }
                }

        Note: this endpoint has its own (tighter) rate-limit budget
        separate from the LTP batch endpoint. Callers should retry with
        backoff on failure rather than polling tightly. The Delta-0.2
        worker uses DELTA20_CAPTURE_RETRY_SECONDS (default 5s) for that.
        """
        # The dhanhq SDK accepts the expiry as a string. We normalize it
        # here so callers don't have to think about it.
        expiry_str = expiry.strftime("%Y-%m-%d") if isinstance(expiry, date) else str(expiry)
        resp = self.dhan.option_chain(
            under_security_id=int(under_security_id),
            under_exchange_segment=str(under_exchange_segment),
            expiry=expiry_str,
        )
        # The SDK wraps every API response in an outer envelope of the form
        # {"status", "remarks", "data": <api_response>}. Unwrap it so callers
        # see the /optionchain shape documented above (status + data.oc)
        # rather than a doubly-nested dict where data.oc lives at data.data.
        # On SDK-level failure (network error etc.) `data` is "" not a dict,
        # so the original envelope falls through and the parser will see the
        # "failure" status and short-circuit cleanly.
        if isinstance(resp, dict) and isinstance(resp.get("data"), dict):
            return resp["data"]
        return resp


# =============================================================================
# OPTIONS CONTRACT RESOLVER (unified - serves both ATM and Hedged families)
# =============================================================================
class OptionsContractResolver:
    """
    One resolver that knows how to look up NIFTY option contracts under
    BOTH expiry rules and BOTH strike rules used in this file.

    EXPIRY RULES (the if-else the user asked for, exposed as two methods):
    - `get_target_expiry()`        -> "next-next" expiry (used by ATM family).
    - `get_current_week_expiry()`  -> "current-week" expiry, i.e. the FIRST
                                       expiry on or after today (used by the
                                       Hedged Puts family).

    STRIKE RULES:
    - `get_atm_option(spot, dir)`  -> ATM strike rounded to nearest 50, paired
                                       with CE for LONG / PE for SHORT. Used
                                       by the eight ATM workers.
    - `list_puts_for_expiry(exp)` + `pick_put_by_target_premium(...)`
                                    -> primitives the BULLISH hedged worker
                                       uses to pick a PE leg whose live LTP
                                       is closest to a target premium.
    - `list_calls_for_expiry(exp)` + `pick_call_by_target_premium(...)`
                                    -> mirror primitives for the BEARISH
                                       hedged worker (CE legs).

    Caching:
    - The full option chain is cached per trading day so we do not re-read
      the instrument master CSV on every entry decision.
    """

    def __init__(self, underlying: str, instrument_master_glob: str, log: logging.Logger):
        """Prepare a resolver for one underlying (NIFTY or BANKNIFTY).

        The instrument-master CSV matching ``instrument_master_glob`` is read on first use and
        cached for the day, so a resolver never re-reads the file on every lookup.
        """
        self.underlying = str(underlying).upper().strip()
        self.instrument_master_glob = instrument_master_glob
        self.log = log
        # ATM-seed step for THIS underlying: BankNIFTY lists 100-point strikes,
        # NIFTY (and anything else) 50. Using the right step keeps the rounded
        # seed on a real listed strike so the nearest-strike pick is exact.
        self.strike_step = BANKNIFTY_STRIKE_STEP if self.underlying == "BANKNIFTY" else ATM_STRIKE_STEP
        self._option_chain_cache: pd.DataFrame | None = None
        self._cache_date: date | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_latest_instrument_master_path(self) -> str:
        """Pick the newest file matching the instrument-master glob."""
        matches = glob.glob(self.instrument_master_glob)
        if not matches:
            return ""
        matches.sort(key=lambda path: os.path.getmtime(path), reverse=True)
        return matches[0]

    def _load_option_chain(self) -> pd.DataFrame:
        """
        Load, normalize, and cache the NIFTY options slice of the master CSV.

        Resulting columns:
            security_id, trading_symbol, custom_symbol, strike, option_type,
            expiry, lot_size

        The result keeps both PE and CE rows for every weekly expiry on or
        after today. The two strike-picking flows on this resolver each
        slice the cached DataFrame as needed.
        """
        today = datetime.now().date()
        if self._option_chain_cache is not None and self._cache_date == today:
            return self._option_chain_cache

        instrument_path = self._get_latest_instrument_master_path()
        if not instrument_path:
            raise ValueError(
                f"Instrument master not found for pattern '{self.instrument_master_glob}'. "
                "Cannot resolve option contracts."
            )

        df = pd.read_csv(instrument_path, dtype=str, low_memory=False)
        if df.empty:
            raise ValueError(f"Instrument master file is empty: {instrument_path}")

        exch_col = _first_existing_col(df, ["EXCH_ID"])
        seg_col = _first_existing_col(df, ["SEGMENT"])
        ins_col = _first_existing_col(df, ["INSTRUMENT"])
        ts_col = _first_existing_col(df, ["SYMBOL_NAME"])
        cs_col = _first_existing_col(df, ["DISPLAY_NAME"])
        exp_col = _first_existing_col(df, ["SM_EXPIRY_DATE"])
        lot_col = _first_existing_col(df, ["LOT_SIZE"])
        # NSE's per-order freeze quantity for THIS contract. Optional in the
        # same way LOT_SIZE is: an older CSV snapshot without the column leaves
        # it blank, and the order path falls back to ORDER_FREEZE_QTY_FALLBACK
        # rather than treating "unknown" as "unlimited".
        freeze_col = _first_existing_col(df, ["SM_FREEZE_QTY"])
        sec_col = _first_existing_col(df, ["SECURITY_ID"])
        strike_col = _first_existing_col(df, ["STRIKE_PRICE"])
        opt_type_col = _first_existing_col(df, ["OPTION_TYPE"])
        sm_col = _first_existing_col(df, ["UNDERLYING_SYMBOL"])

        required = [exch_col, seg_col, ins_col, ts_col, exp_col, sec_col, strike_col, opt_type_col]
        if any(column is None for column in required):
            raise ValueError(f"Instrument file missing required columns for option resolution: {instrument_path}")

        work = pd.DataFrame(
            {
                "exchange": df[exch_col].fillna("").astype(str).str.upper().str.strip(),
                "segment": df[seg_col].fillna("").astype(str).str.upper().str.strip(),
                "instrument": df[ins_col].fillna("").astype(str).str.upper().str.strip(),
                "trading_symbol": df[ts_col].fillna("").astype(str).str.strip(),
                "custom_symbol": (df[cs_col].fillna("").astype(str).str.strip() if cs_col else ""),
                "security_id_raw": df[sec_col].fillna("").astype(str).str.strip(),
                "strike_raw": df[strike_col].fillna("").astype(str).str.strip(),
                "option_type": df[opt_type_col].fillna("").astype(str).str.upper().str.strip(),
                "expiry_raw": df[exp_col].fillna("").astype(str).str.strip(),
                "lot_raw": (df[lot_col].fillna("").astype(str).str.strip() if lot_col else ""),
                "freeze_raw": (df[freeze_col].fillna("").astype(str).str.strip() if freeze_col else ""),
                "sm_symbol": (df[sm_col].fillna("").astype(str).str.upper().str.strip() if sm_col else ""),
            }
        )
        work["expiry"] = pd.to_datetime(work["expiry_raw"], errors="coerce").dt.date
        work["strike"] = pd.to_numeric(work["strike_raw"], errors="coerce")
        work["security_id"] = pd.to_numeric(work["security_id_raw"], errors="coerce")
        work["lot_size"] = pd.to_numeric(work["lot_raw"], errors="coerce")
        work["freeze_qty"] = pd.to_numeric(work["freeze_raw"], errors="coerce")

        # Keep only NSE index-option rows for our underlying that expire today
        # or later. The extra string filters reject BANKNIFTY/FINNIFTY/etc.
        # rows that share prefix patterns in some master CSV layouts.
        underlying_prefix = f"{self.underlying}-"
        opt_mask = (
            (work["exchange"] == "NSE")
            & (work["segment"] == "D")
            & (work["instrument"] == "OPTIDX")
            & work["option_type"].isin(["CE", "PE"])
            & (
                (work["sm_symbol"] == self.underlying)
                | work["trading_symbol"].str.upper().str.startswith(underlying_prefix)
            )
            & work["expiry"].notna()
            & work["strike"].notna()
            & work["security_id"].notna()
            & (work["expiry"] >= today)
        )
        opt_mask &= work["trading_symbol"].str.upper().str.startswith(underlying_prefix)
        # Belt-and-braces: explicitly reject the OTHER index families, but never
        # the resolver's OWN underlying (BNF-001). The old unconditional list
        # excluded "BANKNIFTY-" even when self.underlying == "BANKNIFTY", which
        # made a BankNIFTY resolver's chain provably empty ("No valid BANKNIFTY
        # option rows found" despite the CSV having them) -- the SL Hunting
        # mirror could never open. Subtracting our own prefix keeps the guard
        # for cousins while letting each underlying see its own rows.
        sibling_prefixes = {"BANKNIFTY-", "FINNIFTY-", "MIDCPNIFTY-", "NIFTYNXT50-"}
        for sibling_prefix in sorted(sibling_prefixes - {underlying_prefix}):
            opt_mask &= ~work["trading_symbol"].str.upper().str.startswith(sibling_prefix)

        options = work.loc[
            opt_mask,
            [
                "security_id",
                "trading_symbol",
                "custom_symbol",
                "strike",
                "option_type",
                "expiry",
                "lot_size",
                "freeze_qty",
            ],
        ].copy()

        if options.empty:
            raise ValueError(f"No valid {self.underlying} option rows found in {instrument_path}")

        options["security_id"] = options["security_id"].astype(int)
        options = options.sort_values(["expiry", "strike", "option_type"]).reset_index(drop=True)

        self._option_chain_cache = options
        self._cache_date = today
        self.log.info(
            "Loaded %s option chain | File=%s | Rows=%s | Expiries=%s",
            self.underlying,
            os.path.basename(instrument_path),
            len(options),
            sorted(options["expiry"].unique().tolist())[:5],
        )
        return options

    # ------------------------------------------------------------------
    # Expiry rules (the explicit if-else)
    # ------------------------------------------------------------------
    def get_target_expiry(self) -> date:
        """
        Return the "next-next" expiry: the SECOND expiry on or after today.

        Used by the eight ATM workers (Renko, EMA, Heikin Ashi, Profit Shooter,
        Goldmine, Money Machine, Opening Strike, CPR).

        Steps:
        1. Load the option chain (cached per day).
        2. Collect unique expiries >= today.
        3. Sort ascending.
        4. Return the second entry.
        """
        options = self._load_option_chain()
        today = datetime.now().date()
        expiries = sorted({exp for exp in options["expiry"].tolist() if exp is not None and exp >= today})
        if len(expiries) < 2:
            raise ValueError(
                f"Need at least two future {self.underlying} expiries to pick the next-next expiry, "
                f"found {len(expiries)}."
            )
        return expiries[1]

    def get_current_week_expiry(self) -> date:
        """
        Return the "current-week" expiry: the FIRST expiry on or after today.

        Used by the two Hedged Puts workers (Supertrend Bullish + Donchian
        Bearish). For NIFTY weekly options this is typically the upcoming
        Thursday. If today is itself the Thursday expiry, this returns
        today's expiry.
        """
        options = self._load_option_chain()
        today = datetime.now().date()
        expiries = sorted({exp for exp in options["expiry"].tolist() if exp is not None and exp >= today})
        if not expiries:
            raise ValueError(f"No future {self.underlying} expiry found in instrument master.")
        return expiries[0]

    def get_nearest_monthly_expiry(self) -> date:
        """
        Return the FIRST (nearest) expiry on or after today. It NEVER rolls to
        a later month.

        Used by the SL Hunting BankNIFTY mirror leg (BNF-001). BankNIFTY lists
        only MONTHLY series, so the ATM family's "next-next" rule would park an
        intraday mirror in the SECOND month out -- low gamma, wide spreads.

        Why never roll (BNF-002, operator finding 2026-07-23): an earlier rule
        rolled to the NEXT month inside the current contract's final week. In
        live trading Kotak REJECTED those orders outright -- it does not accept
        MIS (intraday) orders on a next-month expiry -- so the mirror leg failed
        to fire again and again. The near-expiry problem the roll was meant to
        solve (an ATM contract decaying fast in its last days) is now handled by
        moving the STRIKE deep in-the-money instead of moving the EXPIRY out;
        see `get_itm_option` and the mirror's call site.
        """
        options = self._load_option_chain()
        today = datetime.now().date()
        expiries = sorted({exp for exp in options["expiry"].tolist() if exp is not None and exp >= today})
        if not expiries:
            raise ValueError(f"No future {self.underlying} expiry found in instrument master.")
        return expiries[0]

    # ------------------------------------------------------------------
    # ATM strike rule (used by the 8 ATM workers)
    # ------------------------------------------------------------------
    def get_atm_option(self, spot_price: float, direction: str, expiry_date: date | None = None) -> dict:
        """
        Resolve the ATM option row for the given direction and the
        next-next expiry (or an explicitly supplied expiry).

        Direction mapping:
        - "LONG"  -> CE
        - "SHORT" -> PE

        ATM rule:
        - Round spot to the nearest 50.
        - If that exact strike is not listed, pick the closest available
          strike (smallest absolute difference, with the lower strike
          breaking ties).

        Expiry rule:
        - Default (expiry_date=None): `get_target_expiry()` -- the ATM
          family's "next-next" rule, unchanged for every existing caller.
        - Explicit `expiry_date`: used as-is. The SL Hunting BankNIFTY
          mirror passes `get_monthly_rollover_expiry(...)` here (BNF-001),
          keeping the expiry choice visible at the call site like the rest
          of this file's explicit if-else expiry rules.
        """
        direction_upper = str(direction).strip().upper()
        if direction_upper == "LONG":
            right = "CE"
        elif direction_upper == "SHORT":
            right = "PE"
        else:
            raise ValueError(f"Unsupported direction for option resolution: {direction!r}")

        spot = _safe_float(spot_price, 0.0)
        if spot <= 0:
            raise ValueError(f"Invalid spot price for ATM resolution: {spot_price!r}")

        options = self._load_option_chain()
        target_expiry = expiry_date if expiry_date is not None else self.get_target_expiry()

        atm_strike = round(spot / self.strike_step) * self.strike_step

        subset = options[(options["expiry"] == target_expiry) & (options["option_type"] == right)].copy()
        if subset.empty:
            raise ValueError(f"No {right} rows found for {self.underlying} expiry {target_expiry}.")

        subset["strike_diff"] = (subset["strike"] - atm_strike).abs()
        subset = subset.sort_values(["strike_diff", "strike"])
        row = subset.iloc[0]

        today = datetime.now().date()
        expiry_date = row["expiry"]
        days_to_expiry = (expiry_date - today).days if expiry_date is not None else None

        return {
            "security_id": int(row["security_id"]),
            "exchange_segment": OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": str(row["trading_symbol"]).strip(),
            "custom_symbol": str(row["custom_symbol"]).strip(),
            "strike": float(row["strike"]),
            "option_type": right,
            "expiry_date": expiry_date,
            "days_to_expiry": days_to_expiry,
            "lot_size": _to_int_safe(row["lot_size"], 0),
            "freeze_qty": _to_int_safe(row["freeze_qty"], 0),
            "spot_reference": float(spot),
            "atm_strike_rounded": float(atm_strike),
        }

    def get_itm_option(
        self,
        spot_price: float,
        direction: str,
        itm_steps: int,
        expiry_date: date | None = None,
    ) -> dict:
        """
        Resolve an IN-THE-MONEY option row, `itm_steps` strikes inside the money.

        Used by the SL Hunting BankNIFTY mirror in its expiry week (BNF-002).
        A deep-ITM contract carries mostly INTRINSIC value, so it tracks the
        underlying far more closely than a near-expiry ATM contract, whose
        remaining premium is almost pure time value and bleeds fastest exactly
        in those final days. Moving the strike is how the mirror survives expiry
        week now that moving the EXPIRY (rolling to next month) is forbidden --
        Kotak rejects MIS orders on next-month contracts.

        Direction / ITM side (same mapping as `get_atm_option`, and the same
        sign convention CPR Algo 3 uses for its ITM legs):
        - "LONG"  -> CE, in the money BELOW spot: target = ATM - steps * step
        - "SHORT" -> PE, in the money ABOVE spot: target = ATM + steps * step
        `itm_steps=0` degenerates to the ATM strike for that right.

        `step` is this resolver's own `self.strike_step` (100 for BankNIFTY,
        50 for NIFTY) -- NOT the global NIFTY constant, so the BankNIFTY grid
        is respected.

        Expiry: defaults to `get_target_expiry()`; the mirror passes the nearest
        monthly explicitly, keeping the expiry choice visible at the call site
        like every other expiry rule in this file.

        Strike pick: exact target if listed, else the closest available strike
        (smallest absolute difference, lower strike breaking ties) -- identical
        to `get_atm_option`.
        """
        direction_upper = str(direction).strip().upper()
        if direction_upper == "LONG":
            right = "CE"
        elif direction_upper == "SHORT":
            right = "PE"
        else:
            raise ValueError(f"Unsupported direction for ITM resolution: {direction!r}")

        spot = _safe_float(spot_price, 0.0)
        if spot <= 0:
            raise ValueError(f"Invalid spot price for ITM resolution: {spot_price!r}")

        steps = int(itm_steps)
        if steps < 0:
            raise ValueError(f"itm_steps must be >= 0, got {itm_steps!r}")

        options = self._load_option_chain()
        target_expiry = expiry_date if expiry_date is not None else self.get_target_expiry()

        atm_strike = round(spot / self.strike_step) * self.strike_step
        if right == "CE":
            target_strike = atm_strike - steps * self.strike_step
        else:
            target_strike = atm_strike + steps * self.strike_step

        subset = options[(options["expiry"] == target_expiry) & (options["option_type"] == right)].copy()
        if subset.empty:
            raise ValueError(f"No {right} rows found for {self.underlying} expiry {target_expiry}.")

        subset["strike_diff"] = (subset["strike"] - target_strike).abs()
        subset = subset.sort_values(["strike_diff", "strike"])
        row = subset.iloc[0]

        today = datetime.now().date()
        resolved_expiry = row["expiry"]
        days_to_expiry = (resolved_expiry - today).days if resolved_expiry is not None else None

        return {
            "security_id": int(row["security_id"]),
            "exchange_segment": OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": str(row["trading_symbol"]).strip(),
            "custom_symbol": str(row["custom_symbol"]).strip(),
            "strike": float(row["strike"]),
            "option_type": right,
            "expiry_date": resolved_expiry,
            "days_to_expiry": days_to_expiry,
            "lot_size": _to_int_safe(row["lot_size"], 0),
            "freeze_qty": _to_int_safe(row["freeze_qty"], 0),
            "spot_reference": float(spot),
            "atm_strike_rounded": float(atm_strike),
            "itm_steps": steps,
            "target_strike": float(target_strike),
        }

    def get_otm_option(
        self,
        spot_price: float,
        right: str,
        otm_steps: int = 1,
        expiry: date | None = None,
    ) -> dict:
        """
        Resolve an OUT-OF-THE-MONEY option row, `otm_steps` strikes from ATM.

        Used by the Long Strangle worker, which buys the OTM1 CE and OTM1 PE.

        Right + OTM direction:
        - "CE" -> a call ABOVE the money: target = ATM + otm_steps * step
        - "PE" -> a put  BELOW the money: target = ATM - otm_steps * step
          where `step` is ATM_STRIKE_STEP (50 for NIFTY) and ATM is the spot
          rounded to the nearest step (same rounding as `get_atm_option`).
        `otm_steps=0` degenerates to the ATM strike for that right.

        Expiry:
        - Defaults to the CURRENT-WEEK expiry (the strangle trades weeklies),
          matching the hedged-puts family. Pass `expiry` to override.

        Strike pick:
        - If the exact target strike is listed we take it; otherwise the
          closest available strike (smallest absolute difference, lower strike
          breaking ties) - identical to `get_atm_option`.
        """
        right_upper = str(right).strip().upper()
        if right_upper not in ("CE", "PE"):
            raise ValueError(f"Unsupported option right for OTM resolution: {right!r}")

        spot = _safe_float(spot_price, 0.0)
        if spot <= 0:
            raise ValueError(f"Invalid spot price for OTM resolution: {spot_price!r}")

        steps = int(otm_steps)
        if steps < 0:
            raise ValueError(f"otm_steps must be >= 0, got {otm_steps!r}")

        options = self._load_option_chain()
        target_expiry = expiry if expiry is not None else self.get_current_week_expiry()

        atm_strike = round(spot / ATM_STRIKE_STEP) * ATM_STRIKE_STEP
        if right_upper == "CE":
            target_strike = atm_strike + steps * ATM_STRIKE_STEP
        else:
            target_strike = atm_strike - steps * ATM_STRIKE_STEP

        subset = options[(options["expiry"] == target_expiry) & (options["option_type"] == right_upper)].copy()
        if subset.empty:
            raise ValueError(f"No {right_upper} rows found for {self.underlying} expiry {target_expiry}.")

        subset["strike_diff"] = (subset["strike"] - target_strike).abs()
        subset = subset.sort_values(["strike_diff", "strike"])
        row = subset.iloc[0]

        today = datetime.now().date()
        expiry_date = row["expiry"]
        days_to_expiry = (expiry_date - today).days if expiry_date is not None else None

        return {
            "security_id": int(row["security_id"]),
            "exchange_segment": OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": str(row["trading_symbol"]).strip(),
            "custom_symbol": str(row["custom_symbol"]).strip(),
            "strike": float(row["strike"]),
            "option_type": right_upper,
            "expiry_date": expiry_date,
            "days_to_expiry": days_to_expiry,
            "lot_size": _to_int_safe(row["lot_size"], 0),
            "freeze_qty": _to_int_safe(row["freeze_qty"], 0),
            "spot_reference": float(spot),
            "atm_strike_rounded": float(atm_strike),
            "target_strike": float(target_strike),
        }

    # ------------------------------------------------------------------
    # PE primitives (used by the BULLISH hedged worker)
    # ------------------------------------------------------------------
    def list_puts_for_expiry(self, expiry: date) -> pd.DataFrame:
        """
        Return every PE row for `expiry`, sorted by strike ascending.

        The BULLISH hedged worker batch-fetches LTPs for these security_ids
        and feeds the result to `pick_put_by_target_premium`.
        """
        options = self._load_option_chain()
        subset = options[(options["expiry"] == expiry) & (options["option_type"] == "PE")].copy()
        subset = subset.sort_values("strike").reset_index(drop=True)
        return subset

    def pick_put_by_target_premium(
        self,
        puts: pd.DataFrame,
        ltp_map: dict[tuple[str, int], float],
        target_premium: float,
        exclude_security_ids: set[int] | None = None,
    ) -> dict:
        """
        From a PE-rows DataFrame and a (segment, sec_id) -> LTP map, return
        the row whose LTP is closest to `target_premium`.

        - `exclude_security_ids` lets callers skip strikes already chosen
          for another leg (e.g. so the hedge leg never accidentally lands
          on the same strike as the main leg in a tie).
        - Ties prefer the lower strike because the input is sorted ascending.
        """
        if puts is None or puts.empty:
            raise ValueError("No candidate PE rows supplied.")
        if target_premium <= 0:
            raise ValueError(f"Invalid target premium: {target_premium!r}")
        exclude = exclude_security_ids or set()

        best_row = None
        best_ltp = 0.0
        best_diff = float("inf")

        for _, row in puts.iterrows():
            sec_id = int(row["security_id"])
            if sec_id in exclude:
                continue
            key = (OPTION_EXCHANGE_SEGMENT, sec_id)
            ltp = _safe_float(ltp_map.get(key, 0.0), 0.0)
            if ltp <= 0:
                continue
            diff = abs(ltp - float(target_premium))
            if diff < best_diff:
                best_diff = diff
                best_row = row
                best_ltp = ltp

        if best_row is None:
            raise ValueError(f"No PE with a valid live LTP found near target premium {target_premium:.2f}.")

        return {
            "security_id": int(best_row["security_id"]),
            "exchange_segment": OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": str(best_row["trading_symbol"]).strip(),
            "custom_symbol": str(best_row["custom_symbol"]).strip(),
            "strike": float(best_row["strike"]),
            "option_type": "PE",
            "expiry_date": best_row["expiry"],
            "lot_size": _to_int_safe(best_row["lot_size"], 0),
            "freeze_qty": _to_int_safe(best_row["freeze_qty"], 0),
            "entry_ltp": float(best_ltp),
        }

    # ------------------------------------------------------------------
    # CE primitives (used by the BEARISH hedged worker)
    # ------------------------------------------------------------------
    # These mirror the PE methods exactly. The bodies are duplicated rather
    # than refactored into a shared helper so that an edit to PE behaviour
    # cannot accidentally change CE behaviour, and vice versa.
    def list_calls_for_expiry(self, expiry: date) -> pd.DataFrame:
        """Return every CE row for `expiry`, sorted by strike ascending."""
        options = self._load_option_chain()
        subset = options[(options["expiry"] == expiry) & (options["option_type"] == "CE")].copy()
        subset = subset.sort_values("strike").reset_index(drop=True)
        return subset

    def pick_call_by_target_premium(
        self,
        calls: pd.DataFrame,
        ltp_map: dict[tuple[str, int], float],
        target_premium: float,
        exclude_security_ids: set[int] | None = None,
    ) -> dict:
        """
        Mirror of `pick_put_by_target_premium` for CE rows.
        See that method for the full contract.
        """
        if calls is None or calls.empty:
            raise ValueError("No candidate CE rows supplied.")
        if target_premium <= 0:
            raise ValueError(f"Invalid target premium: {target_premium!r}")
        exclude = exclude_security_ids or set()

        best_row = None
        best_ltp = 0.0
        best_diff = float("inf")

        for _, row in calls.iterrows():
            sec_id = int(row["security_id"])
            if sec_id in exclude:
                continue
            key = (OPTION_EXCHANGE_SEGMENT, sec_id)
            ltp = _safe_float(ltp_map.get(key, 0.0), 0.0)
            if ltp <= 0:
                continue
            diff = abs(ltp - float(target_premium))
            if diff < best_diff:
                best_diff = diff
                best_row = row
                best_ltp = ltp

        if best_row is None:
            raise ValueError(f"No CE with a valid live LTP found near target premium {target_premium:.2f}.")

        return {
            "security_id": int(best_row["security_id"]),
            "exchange_segment": OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": str(best_row["trading_symbol"]).strip(),
            "custom_symbol": str(best_row["custom_symbol"]).strip(),
            "strike": float(best_row["strike"]),
            "option_type": "CE",
            "expiry_date": best_row["expiry"],
            "lot_size": _to_int_safe(best_row["lot_size"], 0),
            "freeze_qty": _to_int_safe(best_row["freeze_qty"], 0),
            "entry_ltp": float(best_ltp),
        }

    # ------------------------------------------------------------------
    # Exact-strike lookup (used by the Delta-0.2 hedged spread worker)
    # ------------------------------------------------------------------
    def get_option_for_strike(
        self,
        expiry: date,
        strike: float,
        right: str,
    ) -> dict | None:
        """
        Return the option-chain row for an exact (expiry, strike, right) tuple.

        Why this helper exists:
        - DhanHQ's live option_chain endpoint reports per-strike Greeks
          but does NOT include our broker-side `security_id`.
        - To place a paper trade (or subscribe to LTP updates) we need
          the security_id from the instrument-master CSV.
        - This helper bridges the two: given an (expiry, strike, right),
          it returns the matching CSV row's identifiers.

        Used by `Delta20HedgedSpreadWorker` to:
          1. Map a strike chosen via the live option_chain Greeks back
             into our instrument-master row (which has security_id and
             lot_size).
          2. Resolve the hedge leg (4 strikes further OTM) once the
             monitor leg's strike is known.

        Args:
            expiry: A `date` matching one of the listed weekly expiries.
            strike: The requested strike level (e.g. 22500.0). We tolerate
                tiny float drift (e.g. 22500.000001 vs 22500.0) by
                rejecting matches whose absolute strike-diff exceeds 0.5.
            right: "CE" or "PE" (case-insensitive).

        Returns:
            A dict with the same shape that `get_atm_option` produces,
            minus the spot/diff fields. Returns `None` if the strike is
            not listed for the given expiry/right.
        """
        right_upper = str(right).strip().upper()
        if right_upper not in ("CE", "PE"):
            raise ValueError(f"Unsupported option right: {right!r}")

        # Pull the cached option chain (already filtered to NIFTY rows
        # for expiries today-or-later) and slice down to the right side.
        options = self._load_option_chain()
        subset = options[(options["expiry"] == expiry) & (options["option_type"] == right_upper)].copy()
        if subset.empty:
            return None

        # Find the row whose strike is closest to the requested value.
        # Sort by strike_diff first (best match), strike second (stable
        # tie-breaking when two equally-distant strikes exist - very rare).
        subset["strike_diff"] = (subset["strike"] - float(strike)).abs()
        subset = subset.sort_values(["strike_diff", "strike"])
        best = subset.iloc[0]
        if float(best["strike_diff"]) > 0.5:
            # No listed strike close enough to the requested level. This
            # typically means the request is out of the listed range
            # (e.g. asking for a hedge 200 points beyond the deepest OTM
            # listed strike). Caller treats `None` as "skip this side".
            return None

        return {
            "security_id": int(best["security_id"]),
            "exchange_segment": OPTION_EXCHANGE_SEGMENT,
            "trading_symbol": str(best["trading_symbol"]).strip(),
            "custom_symbol": str(best["custom_symbol"]).strip(),
            "strike": float(best["strike"]),
            "option_type": right_upper,
            "expiry_date": best["expiry"],
            "lot_size": _to_int_safe(best["lot_size"], 0),
            "freeze_qty": _to_int_safe(best["freeze_qty"], 0),
        }


# =============================================================================
# TIME HELPERS
# =============================================================================
# Every trading-time gate is explicitly pinned to the exchange timezone.  The
# host can run in UTC (or any other timezone) without shifting a market cutoff.
IST_UTC_OFFSET = timedelta(hours=5, minutes=30)
IST_TIMEZONE = ZoneInfo("Asia/Kolkata")


def _ist_now() -> datetime:
    """Return the current timezone-aware exchange clock in Asia/Kolkata."""

    now = datetime.now(IST_TIMEZONE)
    # Test doubles and a few embedding callers may return a naive value even
    # when a timezone argument was supplied. Treat such a value as already IST;
    # real ``datetime.now(IST_TIMEZONE)`` always takes the aware branch.
    if now.tzinfo is None:
        return now.replace(tzinfo=IST_TIMEZONE)
    return now.astimezone(IST_TIMEZONE)


def _timezone_assumption_warning(offset: timedelta | None = None) -> str | None:
    """Backward-compatible diagnostic: host offset no longer affects gates."""

    del offset
    return None


def is_before_time(hour: int, minute: int) -> bool:
    """Return True when the exchange clock is before HH:MM IST."""
    now = _ist_now()
    threshold = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return now < threshold


def is_after_time(hour: int, minute: int) -> bool:
    """Return True when the exchange clock is at or after HH:MM IST."""
    now = _ist_now()
    threshold = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return now >= threshold


def _should_open_bnf_mirror(
    live_trading: bool,
    main_leg_confirmed_live: bool,
) -> bool:
    """Return whether the SL Hunting mirror may use the worker's execution mode.

    Paper mode mirrors both legs in paper. In live mode, a NIFTY entry can be
    retained as a paper fallback after an explicit zero-fill rejection. A real
    BankNIFTY BUY beside that paper NIFTY leg would create unintended standalone
    exposure, so the mirror is allowed only after the NIFTY BUY is confirmed live.
    """

    return not live_trading or main_leg_confirmed_live


# =============================================================================
# SECONDARY INDEX PUBLISHER (monitoring chart only)
# =============================================================================
class SecondaryIndexPublisher:
    """Publishes BankNIFTY 1-minute bars into the store for the CHART alone.

    Both market-data producers own one of these and call `publish_if_due()`
    once per cycle. It exists as its own object, rather than a method on each
    fetcher, so the two producers cannot drift apart on the one thing that
    matters here: how thoroughly this is isolated from the NIFTY feed.

    Four properties, each of which a test asserts:

    1. **It never touches feed health.** `store.record_market_data_refresh` is
       pinned to `PRIMARY_INSTRUMENT`, and this class does not call it. The
       30-second liquidation clock cannot be moved by a BankNIFTY REST failure,
       a stale BankNIFTY frame, or a BankNIFTY bar that never arrives.
    2. **It never raises into the caller.** Every failure is logged and
       swallowed, so a cycle that cannot price BankNIFTY still publishes NIFTY.
    3. **It has its own cadence.** `FETCH_POLL_SECONDS` is 2, and the chart can
       draw one BankNIFTY bar a minute, so polling it per cycle would buy
       nothing for ~1,800 extra broker calls a session.
    4. **It is off unless asked for.** Disabled, `publish_if_due` is one
       boolean read and no call is made at all.

    It is deliberately NOT wired into the tick path. The websocket producer has
    one `TickBarAggregator` gated on the NIFTY security id; a second aggregator,
    rollover clock and true-up loop is a large change to the live bar producer,
    and a minute-latency REST bar is the right answer for an instrument nothing
    trades off. So BankNIFTY comes from REST in BOTH feed modes.
    """

    def __init__(
        self,
        store: SharedMarketDataStore,
        broker: DhanBrokerClient,
        log: logging.Logger,
        *,
        enabled: bool = DASHBOARD_BANKNIFTY_ENABLED,
        refresh_seconds: float = DASHBOARD_BANKNIFTY_REFRESH_SECONDS,
    ) -> None:
        """Configure the BankNIFTY feed for the dashboard chart.

        ``enabled`` and ``refresh_seconds`` default to the dashboard settings; when disabled
        the publisher does nothing at all.
        """
        self.store = store
        self.broker = broker
        self.log = log
        self.enabled = bool(enabled)
        self.refresh_seconds = float(refresh_seconds)
        # `monotonic` rather than wall clock: this is a plain interval and must
        # not jump if the system clock is corrected mid-session.
        self._next_due = 0.0
        self._last_logged_candle_ts: pd.Timestamp | None = None

    def publish_if_due(self) -> bool:
        """Fetch and publish BankNIFTY when its interval has elapsed.

        Returns True when a frame was published, so a caller can be tested on
        the cadence. Never raises.
        """

        if not self.enabled:
            return False
        now = time.monotonic()
        if now < self._next_due:
            return False
        # Re-armed BEFORE the call, so a slow or failing fetch cannot turn into
        # a retry every cycle.
        self._next_due = now + self.refresh_seconds
        try:
            frame = self.broker.fetch_index_1m_ohlc(
                security_id=BANKNIFTY_INDEX_SECURITY_ID,
                exchange_segment=BANKNIFTY_INDEX_EXCHANGE_SEGMENT,
                instrument_type=BANKNIFTY_INDEX_INSTRUMENT_TYPE,
            )
            # The SAME validator the NIFTY feed uses. A monitoring instrument is
            # not a reason to accept a frame the primary one would reject.
            snapshot = self.store.update(
                "1",
                validate_ohlc_frame(frame),
                instrument=SECONDARY_INSTRUMENT,
            )
        except Exception as exc:
            self.log.warning(
                "%s chart feed unavailable this cycle (%s); the chart keeps its "
                "last bars and the NIFTY feed is unaffected.",
                SECONDARY_INSTRUMENT,
                exc,
            )
            return False
        if self._last_logged_candle_ts != snapshot.source_candle_ts:
            self._last_logged_candle_ts = snapshot.source_candle_ts
            self.log.info(
                "Fetched %s for the chart | Rows=%s | LastCandle=%s",
                SECONDARY_INSTRUMENT,
                len(snapshot.frame),
                snapshot.source_candle_ts,
            )
        return True


# =============================================================================
# CENTRAL MARKET-DATA FETCHER
# =============================================================================
class CentralMarketDataFetcher(threading.Thread):
    """
    Producer thread: pulls OHLC and LTPs and publishes them into the shared
    store.

    Per poll cycle:
    1. Fetch 1-minute NIFTY spot OHLC and `store.update(...)` it.
    2. Build a batched LTP request that always includes the NIFTY spot, plus
       every option leg currently subscribed by ANY worker (PE legs from
       bullish, CE legs from bearish, ATM CE/PE from the eight ATM workers).
       Fetch and `store.update_ltp_map(...)` them.
    3. Sleep `FETCH_POLL_SECONDS` using `stop_event.wait(...)` so shutdown
       stays responsive.

    Logging is intentionally quiet: candle log fires only when the latest
    1-minute candle timestamp changes, and the index-LTP log fires only when
    the cached spot changes. The full per-poll detail still goes to the
    workers via the store.
    """

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the REST producer thread (a daemon named ``MarketDataFetcher``) and its BankNIFTY
        chart publisher.
        """
        super().__init__(name="MarketDataFetcher", daemon=True)
        self.store = store
        self.stop_event = stop_event
        self.broker = broker
        self.log = logging.getLogger(f"{LOGGER_NAME}.fetcher")
        self.last_logged_candle_ts: dict[str, pd.Timestamp | None] = {}
        self.last_logged_index_ltp: float | None = None
        # BankNIFTY for the monitoring chart only. Its own cadence, its own
        # try/except, and no path to the feed-health gate -- see the class.
        self.secondary_index = SecondaryIndexPublisher(store, broker, self.log)

    def fetch_ohlc(self, timeframe: str) -> pd.DataFrame:
        """Fetch 1-min NIFTY spot OHLC. Higher TFs are derived per-worker."""
        if str(timeframe) != "1":
            raise ValueError(f"Unsupported source timeframe for dhanhq fetcher: {timeframe}")
        return self.broker.fetch_index_1m_ohlc(
            security_id=NIFTY_INDEX_SECURITY_ID,
            exchange_segment=NIFTY_INDEX_EXCHANGE_SEGMENT,
            instrument_type=NIFTY_INDEX_INSTRUMENT_TYPE,
        )

    def refresh_index_and_option_ltps(self) -> set[tuple[str, int]]:
        """
        Refresh the NIFTY spot LTP plus every subscribed option LTP in a
        single batched ticker_data call.
        """
        subscriptions = self.store.snapshot_option_subscriptions()
        securities: dict[str, list[int]] = {
            NIFTY_INDEX_EXCHANGE_SEGMENT: [NIFTY_INDEX_SECURITY_ID],
        }
        for sub in subscriptions:
            segment = str(sub.exchange_segment)
            securities.setdefault(segment, [])
            if int(sub.security_id) not in securities[segment]:
                securities[segment].append(int(sub.security_id))

        # Every leg is fetched, but only health-gated legs (and the index) are
        # REQUIRED: a watched-only leg must not be able to trip liquidation.
        required_keys = {(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)}
        required_keys.update(
            (str(sub.exchange_segment), int(sub.security_id)) for sub in subscriptions if sub.affects_feed_health
        )

        try:
            ltp_map = self.broker.fetch_ltp_map(securities)
        except Exception as exc:
            self.log.exception("Error while refreshing LTP batch: %s", exc)
            return required_keys

        if ltp_map:
            self.store.update_ltp_map(ltp_map)

        index_ltp = ltp_map.get((NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID), 0.0)
        if index_ltp > 0 and self.last_logged_index_ltp != index_ltp:
            self.last_logged_index_ltp = index_ltp
            self.log.info(
                "Cached NIFTY index LTP | SecurityId=%s | LTP=%.2f | SubscribedOptions=%s",
                NIFTY_INDEX_SECURITY_ID,
                index_ltp,
                len(subscriptions),
            )
        return required_keys

    def run(self) -> None:
        """Thread body: the REST polling loop, until ``stop_event`` is set.

        Each cycle fetches and validates the 1-minute candles, refreshes the index and option
        LTPs, records feed health (which drives the liquidation clock), and only THEN publishes
        the secondary index, so that chart feed can never affect a trading decision.
        """
        self.log.info("Starting central market data fetcher (dhanhq backend).")
        self.store.begin_market_data_monitoring()
        while not self.stop_event.is_set():
            ohlc_ok = True
            for timeframe in REQUIRED_TIMEFRAMES:
                if self.stop_event.is_set():
                    break
                try:
                    # The request-start time, not the response arrival time,
                    # decides whether Dhan's final row was still forming.
                    request_started_at = _ist_now()
                    frame = self.fetch_ohlc(timeframe)
                    validated = validate_ohlc_frame(frame)
                    completed_minutes = stable_official_minutes(
                        validated,
                        request_started_at=request_started_at,
                        grace_seconds=WS_TRUEUP_DELAY_SECONDS,
                    )
                    snapshot = self.store.update(
                        timeframe,
                        validated,
                        official_completed_minutes=completed_minutes,
                    )
                    if self.last_logged_candle_ts.get(timeframe) != snapshot.source_candle_ts:
                        self.last_logged_candle_ts[timeframe] = snapshot.source_candle_ts
                        self.log.info(
                            "Fetched timeframe=%s | Rows=%s | LastCandle=%s",
                            timeframe,
                            len(frame),
                            snapshot.source_candle_ts,
                        )
                except Exception as exc:
                    ohlc_ok = False
                    self.log.exception("Fetch error for timeframe=%s: %s", timeframe, exc)
            try:
                required_ltp_keys = self.refresh_index_and_option_ltps()
            except Exception as exc:
                self.log.exception("Fetch error while refreshing LTPs: %s", exc)
                required_ltp_keys = {(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)}
            health = self.store.record_market_data_refresh(
                ohlc_ok=ohlc_ok,
                required_ltp_keys=required_ltp_keys,
            )
            if health.reasons:
                self.log.warning(
                    "Market data unhealthy | unhealthy_for=%.1fs | %s",
                    health.unhealthy_seconds,
                    "; ".join(health.reasons),
                )
            # AFTER the health gate has already been recorded and logged, so
            # the chart's second index sits strictly downstream of every
            # decision the NIFTY feed drives. Self-throttled and never raises.
            self.secondary_index.publish_if_due()
            self.stop_event.wait(FETCH_POLL_SECONDS)
        self.log.info("Central market data fetcher stopped.")


class WebSocketMarketDataFetcher(threading.Thread):
    """
    Producer thread: builds the same 1-minute frames and LTP cache as
    `CentralMarketDataFetcher`, but from Dhan marketfeed websocket ticks
    (MARKET_DATA_SOURCE=WEBSOCKET; needs the paid Data API subscription).

    Two threads cooperate inside this producer:

    * The SUPERVISOR is this thread's own `run()` loop (wakes twice a second,
      never blocks on the socket). It seeds warmup history from REST, keeps
      the feed's subscriptions in sync with the workers' option legs,
      publishes the merged frame into the store, trues-up completed candles
      from REST once per minute, and records market-data health on the same
      FETCH_POLL_SECONDS cadence as the REST producer.
    * The PUMP is an inner daemon thread that owns the websocket: it builds a
      FRESH `MarketFeed` per connection attempt (see `make_market_feed`),
      then loops `get_data()`, feeding every price tick into the LTP cache
      and every live NIFTY index tick into the `TickBarAggregator`. On any
      socket error it reconnects with exponential backoff, re-subscribing
      the full desired instrument set by construction.

    Bar semantics: the published frame is always
    ``merge_official_and_tick_frames(official REST history, tick bars)``.
    Official REST candles win only for minutes proved final at the REST
    request's start. The forming minute and a newly closed minute still inside
    the grace period remain tick-built until a later true-up proves them final.
    Every publish still goes through `store.update()` and its
    `validate_ohlc_frame` net. Consumers are untouched: same store, same
    snapshot shape, same health gates.
    """

    # Supervisor wake interval; also bounds shutdown latency.
    SUPERVISOR_CYCLE_SECONDS = 0.5
    # Throttle for intra-minute republishes (a rollover always publishes).
    # Each publish re-validates the whole ~2,200-row window and every worker
    # then copies it, so this is the producer's main CPU cost. 2s keeps the
    # forming candle responsive while halving that load.
    PUBLISH_MIN_INTERVAL_SECONDS = 2.0
    # Warmup REST retry cadence (startup cannot proceed without history:
    # MIN_BARS plus the prior-day candles the CPR strategies pivot on).
    WARMUP_RETRY_SECONDS = 30.0
    # Reconnect backoff bounds for the pump.
    RECONNECT_BACKOFF_INITIAL_SECONDS = 1.0
    RECONNECT_BACKOFF_MAX_SECONDS = 30.0
    # True-up divergence above this many index points logs a WARNING.
    TRUEUP_DIVERGENCE_WARN_POINTS = 1.0
    # At most one "tick built no bar" warning per this many seconds.
    REJECTED_TICK_WARN_INTERVAL_SECONDS = 60.0

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the websocket producer thread: the tick-bar aggregator, the REST history used
        for warm-up and the once-a-minute true-up, and the connection state its helper threads
        share.
        """
        # Same thread name as the REST producer so logs/joins stay uniform.
        super().__init__(name="MarketDataFetcher", daemon=True)
        self.store = store
        self.stop_event = stop_event
        self.broker = broker
        self.log = logging.getLogger(f"{LOGGER_NAME}.ws_fetcher")
        # BankNIFTY for the monitoring chart only. Its own cadence, its own
        # try/except, and no path to the feed-health gate -- see the class.
        self.secondary_index = SecondaryIndexPublisher(store, broker, self.log)

        # Tick-built bars (pump writes, supervisor reads; internally locked).
        self.aggregator = TickBarAggregator()
        # Latest REST history: warmup seed, then refreshed by every true-up.
        # Supervisor-owned; the pump never touches it.
        self.official_frame: pd.DataFrame = pd.DataFrame()
        # The frame may later be merged with newer tick-built rows. Keep the
        # exact REST minutes proved final for this generation so CPR can reject
        # a five-minute bucket with an intermediate official-data hole.
        self._official_completed_minutes: frozenset[pd.Timestamp] = frozenset()

        # Connection state shared between pump and supervisor.
        self._feed_lock = threading.Lock()
        self._feed: MarketFeed | None = None
        self._subscribed_keys: set[tuple[str, int]] = set()
        self._confirmed_keys: set[tuple[str, int]] = set()
        self._last_packet_monotonic: float | None = None

        # Publishing is reachable from BOTH the supervisor and the true-up
        # thread, so serialise it: two concurrent publishes could interleave
        # the throttle/signature bookkeeping and strand an update.
        self._publish_lock = threading.Lock()

        # Single-writer flags (GIL-atomic hand-offs between the two threads).
        self._rollover_pending = False
        self._trueup_reason: str | None = None

        # Supervisor-local cadence/bookkeeping state.
        self._ohlc_ok = True
        self._last_published_signature: int | None = None
        self._last_publish_monotonic = 0.0
        self._last_health_monotonic: float | None = None
        self._last_trueup_wall_minute: pd.Timestamp | None = None
        self._signature_at_last_trueup: int | None = None
        self._warned_unknown_segments: set[str] = set()
        self._last_rejected_tick_warn_monotonic: float | None = None
        self.last_logged_candle_ts: pd.Timestamp | None = None

    # ------------------------------------------------------------------
    # Supervisor side
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Thread body: warm up from REST history, start the tick pump and true-up threads, then
        supervise them until ``stop_event`` is set and close the feed.
        """
        self.log.info("Starting websocket market data fetcher (dhanhq marketfeed backend).")
        self.store.begin_market_data_monitoring()
        if not self._warmup_official_history():
            self.log.info("Websocket market data fetcher stopped before warmup completed.")
            return
        pump = threading.Thread(target=self._pump_main, name="MarketDataFeedPump", daemon=True)
        pump.start()
        # The true-up makes a BLOCKING REST call, so it gets its own thread.
        # Keeping it on the supervisor meant one slow Dhan response stalled
        # publishing, subscription syncing AND health recording together.
        trueup = threading.Thread(target=self._trueup_main, name="MarketDataTrueUp", daemon=True)
        trueup.start()
        while not self.stop_event.is_set():
            self._supervisor_cycle()
            self.stop_event.wait(self.SUPERVISOR_CYCLE_SECONDS)
        self._close_feed()
        self.log.info("Websocket market data fetcher stopped.")

    def _supervisor_cycle(self) -> None:
        """
        One supervisor pass: publish, sync subscriptions, record health.

        Deliberately free of network calls -- everything here reads in-memory
        state, so this loop keeps running at its normal cadence no matter how
        slow the broker's REST endpoint is.
        """
        try:
            self._sync_subscriptions()
            self._publish_frame_if_changed()
            self._record_health_if_due()
        except Exception as exc:
            # The supervisor must never die mid-session; log and continue.
            self.log.exception("Websocket supervisor cycle error: %s", exc)

    def _trueup_main(self) -> None:
        """Own the blocking per-minute REST true-up on a dedicated thread."""
        while not self.stop_event.is_set():
            try:
                self._maybe_run_true_up()
            except Exception as exc:
                self.log.exception("True-up cycle error: %s", exc)
            self.stop_event.wait(self.SUPERVISOR_CYCLE_SECONDS)
        self.log.info("True-up loop stopped.")

    def _warmup_official_history(self) -> bool:
        """
        Seed the store with REST history before any tick arrives.

        Strategies need MIN_BARS of 1-minute history plus the prior sessions
        (CPR pivots), which ticks alone can never provide. Retries until it
        succeeds; returns False only when shutdown interrupts the warmup.
        """
        index_key = (NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)
        while not self.stop_event.is_set():
            try:
                request_started_at = _ist_now()
                frame = self.broker.fetch_index_1m_ohlc(
                    security_id=NIFTY_INDEX_SECURITY_ID,
                    exchange_segment=NIFTY_INDEX_EXCHANGE_SEGMENT,
                    instrument_type=NIFTY_INDEX_INSTRUMENT_TYPE,
                )
                validated = validate_ohlc_frame(frame)
                completed_minutes = stable_official_minutes(
                    validated,
                    request_started_at=request_started_at,
                    grace_seconds=WS_TRUEUP_DELAY_SECONDS,
                )
                # REST may include the live or grace-period minute. Leave those
                # rows entirely tick-owned until a later request proves them final.
                self.official_frame = validated.loc[validated["timestamp"].isin(completed_minutes)].reset_index(
                    drop=True
                )
                self._official_completed_minutes = completed_minutes
                self.store.update(
                    "1",
                    self.official_frame,
                    official_completed_minutes=completed_minutes,
                )
                self.log.info("Warmup history loaded | Rows=%s", len(frame))
                return True
            except Exception as exc:
                self.log.warning(
                    "Warmup history fetch failed (retry in %.0fs): %s",
                    self.WARMUP_RETRY_SECONDS,
                    exc,
                )
                # Keep the health clock honest while we cannot serve data.
                self.store.record_market_data_refresh(ohlc_ok=False, required_ltp_keys={index_key})
                self.stop_event.wait(self.WARMUP_RETRY_SECONDS)
        return False

    def _desired_instruments(self) -> dict[tuple[str, int], tuple[int, str, int]]:
        """
        The full instrument set the feed should carry right now:
        the NIFTY spot index plus every worker-registered option leg, as
        ``{(segment, sec_id): (feed_code, "sec_id", Ticker)}``. Legs on a
        segment the marketfeed cannot carry are skipped (logged once); the
        worker-side one-shot REST fallback still prices them.
        """
        desired: dict[tuple[str, int], tuple[int, str, int]] = {}
        candidates: list[tuple[str, int]] = [(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)]
        candidates.extend(
            (str(sub.exchange_segment), int(sub.security_id)) for sub in self.store.snapshot_option_subscriptions()
        )
        for segment, security_id in candidates:
            feed_code = SEGMENT_NAME_TO_FEED_CODE.get(segment)
            if feed_code is None:
                if segment not in self._warned_unknown_segments:
                    self._warned_unknown_segments.add(segment)
                    self.log.warning(
                        "Segment %s has no marketfeed code; leg %s stays on the worker-side REST fallback.",
                        segment,
                        security_id,
                    )
                continue
            desired[(segment, security_id)] = (
                feed_code,
                str(security_id),
                MarketFeed.Ticker,
            )
        return desired

    def _sync_subscriptions(self) -> None:
        """Diff worker subscriptions against the live feed and add/remove legs."""
        desired = self._desired_instruments()
        with self._feed_lock:
            feed = self._feed
            subscribed = set(self._subscribed_keys)
        if feed is None:
            # Pump is (re)connecting; it will subscribe the full desired set.
            return
        index_key = (NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)
        to_add_keys = set(desired) - subscribed
        to_remove_keys = subscribed - set(desired) - {index_key}
        if not to_add_keys and not to_remove_keys:
            return
        try:
            if to_add_keys:
                feed.subscribe_symbols([desired[key] for key in sorted(to_add_keys)])
            if to_remove_keys:
                feed.unsubscribe_symbols(
                    [
                        (SEGMENT_NAME_TO_FEED_CODE[segment], str(sec_id), MarketFeed.Ticker)
                        for segment, sec_id in sorted(to_remove_keys)
                        if segment in SEGMENT_NAME_TO_FEED_CODE
                    ]
                )
        except Exception as exc:
            # A failed sync self-heals: the next reconnect rebuilds the feed
            # from the full desired set.
            self.log.warning("Subscription sync failed (reconnect will heal): %s", exc)
            return
        with self._feed_lock:
            if self._feed is feed:
                self._subscribed_keys = (subscribed - to_remove_keys) | to_add_keys
                self._confirmed_keys -= to_remove_keys
        self.log.info(
            "Feed subscriptions synced | added=%s | removed=%s | total=%s",
            len(to_add_keys),
            len(to_remove_keys),
            len((subscribed - to_remove_keys) | to_add_keys),
        )

    def _publish_frame_if_changed(self, force: bool = False) -> None:
        """
        Publish official+tick merged bars into the store when they changed.

        Intra-minute republishes are throttled to PUBLISH_MIN_INTERVAL_SECONDS
        so `validate_ohlc_frame` does not re-walk the whole window on every
        tick; a minute rollover always publishes immediately so workers see a
        completed candle as fast as possible.

        Reachable from the supervisor AND the true-up thread, so the whole body
        runs under `_publish_lock`.
        """
        with self._publish_lock:
            self._publish_frame_locked(force)

    def _publish_frame_locked(self, force: bool) -> None:
        """Publish body; caller must hold `_publish_lock`."""
        signature = self.aggregator.signature()
        rollover = self._rollover_pending
        if not force:
            if signature == self._last_published_signature:
                return
            if not rollover and time.monotonic() - self._last_publish_monotonic < self.PUBLISH_MIN_INTERVAL_SECONDS:
                return
        self._rollover_pending = False
        frame = merge_official_and_tick_frames(self.official_frame, self.aggregator.tick_bars_frame())
        if frame.empty:
            return
        try:
            snapshot = self.store.update(
                "1",
                frame,
                official_completed_minutes=self._official_completed_minutes,
            )
            self._ohlc_ok = True
            if self.last_logged_candle_ts != snapshot.source_candle_ts:
                self.last_logged_candle_ts = snapshot.source_candle_ts
                self.log.info(
                    "Published frame | Rows=%s | LastCandle=%s",
                    len(frame),
                    snapshot.source_candle_ts,
                )
        except Exception as exc:
            # Invalid merge result: the last-good snapshot stays served.
            self._ohlc_ok = False
            self.log.exception("Failed to publish websocket frame: %s", exc)
        self._last_published_signature = signature
        self._last_publish_monotonic = time.monotonic()

    def _request_true_up(self, reason: str) -> None:
        """Ask the supervisor for an immediate true-up (connect/reconnect)."""
        self._trueup_reason = reason

    def _maybe_run_true_up(self, now_ist: datetime | None = None) -> None:
        """
        Run the per-minute REST true-up when due.

        Scheduled once per wall minute, WS_TRUEUP_DELAY_SECONDS past the
        rollover (Dhan's official candle for the just-closed minute lags a
        few seconds), and only while ticks are actually arriving -- overnight
        the aggregator is idle, so no REST calls are wasted. A requested
        true-up (reconnect gap-backfill) bypasses the schedule.
        """
        if now_ist is None:
            now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        reason = self._trueup_reason
        signature = self.aggregator.signature()
        if reason is None:
            if signature == self._signature_at_last_trueup:
                return
            current_minute = pd.Timestamp(now_ist).floor("min")
            if self._last_trueup_wall_minute == current_minute:
                return
            if float(now_ist.second) < WS_TRUEUP_DELAY_SECONDS:
                return
            reason = "minute-close"
        self._trueup_reason = None
        self._last_trueup_wall_minute = pd.Timestamp(now_ist).floor("min")
        self._signature_at_last_trueup = signature
        self._run_true_up(reason, now_ist=now_ist)

    def _run_true_up(self, reason: str, now_ist: datetime | None = None) -> None:
        """
        Replace only REST minutes proved final at the request-start boundary.

        Tick bars remain in charge of the forming minute and any newer row that
        is still inside the grace period. An older hole in stable REST history
        stays fail-closed until a later REST response fills it; we do not keep a
        provisional tick candle as if it were official. After a REST failure,
        the next active minute with fresh ticks creates another true-up chance.
        """
        if now_ist is None:
            now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        # Record the actual request boundary before any blocking HTTP work.
        # Test callers pass ``now_ist`` as that deterministic request-start clock.
        request_started_at = (
            now_ist.replace(tzinfo=IST_TIMEZONE)
            if now_ist is not None and now_ist.tzinfo is None
            else now_ist or _ist_now()
        )
        try:
            official = self.broker.fetch_index_1m_ohlc(
                security_id=NIFTY_INDEX_SECURITY_ID,
                exchange_segment=NIFTY_INDEX_EXCHANGE_SEGMENT,
                instrument_type=NIFTY_INDEX_INSTRUMENT_TYPE,
            )
        except Exception as exc:
            self.log.warning("True-up REST fetch failed (%s); keeping tick bars: %s", reason, exc)
            return
        if official is None or official.empty:
            self.log.warning("True-up (%s) returned no official candles.", reason)
            return
        validated = validate_ohlc_frame(official)
        completed_minutes = stable_official_minutes(
            validated,
            request_started_at=request_started_at,
            grace_seconds=WS_TRUEUP_DELAY_SECONDS,
        )
        stable_official = validated.loc[validated["timestamp"].isin(completed_minutes)].reset_index(drop=True)
        stats = divergence_stats(
            stable_official,
            self.aggregator.tick_bars_frame(),
            forming_minute=pd.Timestamp(now_ist).floor("min"),
        )
        # Update the official frame, its watermark, and the published merged
        # snapshot under one lock.  Without this atomic boundary, the supervisor
        # could publish new official OHLC with an older watermark (or vice versa)
        # and make a waiting CPR worker observe a mixed generation.
        with self._publish_lock:
            self.official_frame = stable_official
            self._official_completed_minutes = completed_minutes
            self._publish_frame_locked(force=True)
        newest_official = max(completed_minutes, default=None)
        if newest_official is not None:
            # Prune only through the newest stable official minute. A REST row
            # still inside the grace period must remain tick-owned and available
            # for the later, final true-up.
            self.aggregator.prune_older_than(newest_official + pd.Timedelta(minutes=1))
        log_fn = (
            self.log.warning
            if stats.mismatched and stats.max_abs_delta > self.TRUEUP_DIVERGENCE_WARN_POINTS
            else self.log.info
        )
        log_fn(
            "True-up (%s) | OfficialRows=%s | Overlap=%s | Mismatched=%s | MaxAbsDelta=%.2f",
            reason,
            len(stable_official),
            stats.overlapping,
            stats.mismatched,
            stats.max_abs_delta,
        )

    def _record_health_if_due(self) -> None:
        """
        Publish producer health on the FETCH_POLL_SECONDS cadence.

        Payload semantics match the REST producer exactly, so every
        MarketDataHealth clock (10s LTP, 150s bar, 30s liquidation, 3-refresh
        recovery) behaves identically. The only websocket-specific twist:
        while the connection is ALIVE, confirmed-subscribed keys get their
        cached LTPs re-stamped first -- no trade does not mean no feed. A
        silent socket stops the touching, so everything still goes stale on
        the existing clocks (fail-closed).
        """
        now_monotonic = time.monotonic()
        if self._last_health_monotonic is not None and now_monotonic - self._last_health_monotonic < FETCH_POLL_SECONDS:
            return
        self._last_health_monotonic = now_monotonic
        subscriptions = self.store.snapshot_option_subscriptions()
        required_keys = {(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)}
        required_keys.update(
            (str(sub.exchange_segment), int(sub.security_id)) for sub in subscriptions if sub.affects_feed_health
        )
        # Watched-only legs are re-stamped too (a quiet strike is not a dead
        # feed) but stay out of required_keys, so they cannot trip liquidation.
        subscribed_keys = required_keys | {(str(sub.exchange_segment), int(sub.security_id)) for sub in subscriptions}
        with self._feed_lock:
            alive = (
                self._last_packet_monotonic is not None
                and now_monotonic - self._last_packet_monotonic <= WS_CONN_LIVENESS_SECONDS
            )
            confirmed = set(self._confirmed_keys)
        if alive:
            touchable = subscribed_keys & confirmed
            if touchable:
                self.store.touch_ltp_freshness(touchable)
        health = self.store.record_market_data_refresh(ohlc_ok=self._ohlc_ok, required_ltp_keys=required_keys)
        if health.reasons:
            self.log.warning(
                "Market data unhealthy | unhealthy_for=%.1fs | %s",
                health.unhealthy_seconds,
                "; ".join(health.reasons),
            )
        # The chart's second index, from REST in this mode too: the tick path
        # builds NIFTY bars only, deliberately. Strictly after the health gate.
        self.secondary_index.publish_if_due()

    def _close_feed(self) -> None:
        """Best-effort websocket shutdown; daemon threads are the backstop."""
        with self._feed_lock:
            feed = self._feed
        if feed is None:
            return
        try:
            feed.close_connection()
        except Exception as exc:
            # Cross-thread asyncio teardown can race inside the SDK; the pump
            # is a daemon thread and main() joins with a bounded timeout.
            self.log.debug("close_connection failed during shutdown: %s", exc)

    # ------------------------------------------------------------------
    # Pump side (runs in its own daemon thread)
    # ------------------------------------------------------------------
    def _pump_main(self) -> None:
        """Own the websocket: connect, receive, reconnect with backoff."""
        backoff = self.RECONNECT_BACKOFF_INITIAL_SECONDS
        while not self.stop_event.is_set():
            try:
                desired = self._desired_instruments()
                feed = self.broker.make_market_feed(list(desired.values()))
                with self._feed_lock:
                    self._feed = feed
                    self._subscribed_keys = set(desired)
                    self._confirmed_keys = set()
                feed.run_forever()
                self.log.info("Websocket feed connected | Instruments=%s", len(desired))
                backoff = self.RECONNECT_BACKOFF_INITIAL_SECONDS
                # A (re)connect immediately trues-up from REST: that single
                # full-window merge IS the gap backfill for missed ticks.
                self._request_true_up("reconnect")
                while not self.stop_event.is_set():
                    self._handle_packet(feed.get_data())
            except Exception as exc:
                if not self.stop_event.is_set():
                    self.log.warning("Websocket feed error (reconnect in %.0fs): %s", backoff, exc)
            finally:
                # Release the dead connection before building the next one.
                # Each MarketFeed binds its OWN asyncio event loop, so simply
                # dropping the reference orphans that loop and its socket; a
                # long session of reconnects would accumulate kernel handles.
                with self._feed_lock:
                    dead, self._feed = self._feed, None
                if dead is not None:
                    try:
                        dead.close_connection()
                    except Exception as exc:
                        # A socket that already died usually refuses to close.
                        self.log.debug("Closing dead feed failed: %s", exc)
                    loop = getattr(dead, "loop", None)
                    try:
                        if loop is not None and not loop.is_closed():
                            loop.close()
                    except Exception as exc:  # pragma: no cover - defensive
                        self.log.debug("Closing dead feed loop failed: %s", exc)
            if self.stop_event.is_set():
                break
            self.stop_event.wait(backoff)
            backoff = min(backoff * 2.0, self.RECONNECT_BACKOFF_MAX_SECONDS)
        self.log.info("Websocket pump stopped.")

    def _handle_packet(self, packet: object, now_ist: datetime | None = None) -> None:
        """
        Process one raw `get_data()` payload.

        Every price tick refreshes the LTP cache (index and option legs
        alike). Only live, in-session NIFTY index ticks become bars -- the
        stale snapshot Dhan replays on subscribe and after-hours index
        recomputations are cached as LTPs but never turned into candles.
        """
        now_monotonic = time.monotonic()
        if now_ist is None:
            now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
        with self._feed_lock:
            self._last_packet_monotonic = now_monotonic
            confirmed_key = packet_confirms_subscription(packet)
            if confirmed_key is not None:
                self._confirmed_keys.add(confirmed_key)
        event = parse_marketfeed_packet(packet, now_ist)
        if event is None:
            return
        self.store.update_ltp_map({(event.segment, event.security_id): event.ltp})
        if event.segment == NIFTY_INDEX_EXCHANGE_SEGMENT and event.security_id == NIFTY_INDEX_SECURITY_ID:
            minute_ts = resolve_tick_minute(event.ltt_raw, now_ist)
            if minute_ts is None:
                self._warn_rejected_index_tick(event.ltt_raw, now_ist)
            elif self.aggregator.add_tick(minute_ts, event.ltp):
                self._rollover_pending = True

    def _warn_rejected_index_tick(self, ltt_raw: str | None, now_ist: datetime) -> None:
        """
        Log, at most once a minute, an in-session NIFTY tick that built no bar.

        A rejection is normal after hours and for the snapshot Dhan replays on
        subscribe, but a stream of them in session means the LTT no longer
        matches the local clock. On 25 Nov 2026 that happened silently all day
        (Dhan's epoch had switched to true UTC), and the frame froze at 09:29.
        Diagnostic only: the tick still feeds the LTP cache, and no gate changes.
        """
        if not (SESSION_FIRST_MINUTE <= now_ist.time() < SESSION_END):
            return
        now_monotonic = time.monotonic()
        last = self._last_rejected_tick_warn_monotonic
        if last is not None and now_monotonic - last < self.REJECTED_TICK_WARN_INTERVAL_SECONDS:
            return
        self._last_rejected_tick_warn_monotonic = now_monotonic
        self.log.warning(
            "NIFTY index tick built no bar | LTT=%s | local IST clock=%s | its "
            "LTT is not within 90s of the clock in either the IST or the UTC "
            "reading; if this repeats, check the host clock and the feed's LTT.",
            ltt_raw,
            now_ist.strftime("%Y-%m-%d %H:%M:%S"),
        )


# The two market-data producers are siblings, not a hierarchy: both subclass
# threading.Thread directly. Naming their union keeps the selector and the
# supervisor honest about which types actually flow, where `type[Thread]` hid
# both the shared constructor signature and the fetcher-specific API.
MarketDataFetcher = CentralMarketDataFetcher | WebSocketMarketDataFetcher


def _select_market_data_fetcher_class() -> type[MarketDataFetcher]:
    """
    Pick the market data producer from MARKET_DATA_SOURCE.

    Only the exact value "WEBSOCKET" selects the tick-driven producer; every
    other value (including typos) FAILS CLOSED to the REST poller, mirroring
    how LIVE_BROKER treats unknown values.
    """
    if MARKET_DATA_SOURCE == "WEBSOCKET":
        return WebSocketMarketDataFetcher
    if MARKET_DATA_SOURCE != "REST":
        logging.getLogger(LOGGER_NAME).warning(
            "Unknown MARKET_DATA_SOURCE=%r -- failing closed to REST polling.",
            MARKET_DATA_SOURCE,
        )
    return CentralMarketDataFetcher


# =============================================================================
# BID/ASK SPREAD GATE (shared; opt-in per strategy)
# =============================================================================
# A wide or thin option is a trade you cannot get out of at the price your stop
# assumes. Every strategy here BUYS options, so a 2%-of-mid spread is a 2% loss
# taken at the moment of entry before the thesis has done anything.
#
# WHERE THE QUOTE COMES FROM. Not the tick feed -- we subscribe
# `MarketFeed.Ticker` only and `tick_bar_builder.py` drops depth packets, so
# there is no bid/ask in the tick path. It comes from the `/optionchain` REST
# response, which carries `top_bid_price` / `top_ask_price` (plus quantities)
# per CE/PE node. `DhanBrokerClient.fetch_option_chain` has always returned that
# payload; until now the runner parsed only OI and Greeks out of it and dropped
# the rest.
#
# Default OFF for every strategy (`<PREFIX>_MAX_SPREAD_PCT=0`), so adding this
# changes NO existing strategy's behaviour. Only prefixes listed below ship with
# it on.
_DEFAULT_MAX_SPREAD_PCT = {
    # Regime Adaptive is the first user: it is a new, unproven port and the
    # source project it came from gated on spread, so shipping it without one
    # would be strictly weaker than the strategy we copied.
    "REGIME_ADAPTIVE": 2.0,
}

# Same shape for the whole-chain liquidity floor (upstream vetoes below 30).
_DEFAULT_MIN_LIQUIDITY_SCORE = {
    "REGIME_ADAPTIVE": 30.0,
}

# Dhan allows one unique /optionchain request per 3 seconds per
# (underlying, expiry). Entries are rare, but two workers deciding in the same
# second on the same expiry would collide, so one short shared cache serves
# them all. This is a rate-limit guard, not a performance cache -- the TTL is
# deliberately the smallest value the API permits.
OPTION_CHAIN_QUOTE_CACHE_SECONDS = _env_float("OPTION_CHAIN_QUOTE_CACHE_SECONDS", 3.0)
_option_chain_quote_cache: dict[tuple[int, str], tuple[float, dict]] = {}
_option_chain_quote_lock = threading.Lock()


def _extract_quote_from_chain_node(node: object) -> tuple[float, float]:
    """Pull ``(bid, ask)`` out of ONE CE/PE node of a `/optionchain` response.

    Dhan documents `top_bid_price` / `top_ask_price`, but the SDK has shifted
    key casing between minor releases before (see `_parse_option_chain_for_oi`),
    so this accepts the same alternates the upstream project accepts and falls
    back to the first level of the depth ladder. Anything unusable returns
    ``(0.0, 0.0)`` rather than raising -- the caller treats that as "no quote",
    which is a different thing from "a bad quote".
    """
    if not isinstance(node, dict):
        return 0.0, 0.0

    def _first_present(names: tuple[str, ...]) -> float:
        for name in names:
            if name in node:
                value = _safe_float(node.get(name), 0.0)
                if value > 0:
                    return value
        return 0.0

    bid = _first_present(("top_bid_price", "best_bid", "bid", "buy_price"))
    ask = _first_present(("top_ask_price", "best_ask", "ask", "sell_price"))
    if bid > 0 and ask > 0:
        return bid, ask

    # Depth-ladder fallback: {"depth": {"buy": [{"price": ...}], "sell": [...]}}
    depth = node.get("depth")
    if isinstance(depth, dict):
        for side_keys, current in ((("buy", "bids"), "bid"), (("sell", "asks"), "ask")):
            if (bid if current == "bid" else ask) > 0:
                continue
            for key in side_keys:
                ladder = depth.get(key)
                if isinstance(ladder, list) and ladder and isinstance(ladder[0], dict):
                    price = _safe_float(ladder[0].get("price"), 0.0)
                    if price > 0:
                        if current == "bid":
                            bid = price
                        else:
                            ask = price
                        break
    return bid, ask


def _parse_option_chain_quote(resp: object, strike: float, right: str) -> tuple[float, float]:
    """Find ONE strike's CE or PE quote in a `/optionchain` response.

    Defensive in the same way as `_parse_option_chain_for_oi`: any level that is
    not the expected shape yields ``(0.0, 0.0)`` instead of raising, because a
    malformed payload must degrade to "no quote", never to an exception inside
    the entry path.

    Dhan keys the strike map by a stringified float ("22000.000000"), so the
    lookup compares numerically rather than by string equality.
    """
    if not isinstance(resp, dict):
        return 0.0, 0.0
    status = str(resp.get("status", "")).strip().lower()
    if status and status != "success":
        return 0.0, 0.0
    payload = resp.get("data")
    if not isinstance(payload, dict):
        return 0.0, 0.0
    oc = payload.get("oc") or payload.get("OC") or {}
    if not isinstance(oc, dict):
        return 0.0, 0.0

    side = "ce" if str(right).strip().upper() == "CE" else "pe"
    target = _safe_float(strike, 0.0)
    if target <= 0:
        return 0.0, 0.0

    for raw_strike, legs in oc.items():
        if abs(_safe_float(raw_strike, -1.0) - target) > 0.001:
            continue
        if not isinstance(legs, dict):
            return 0.0, 0.0
        node = legs.get(side) or legs.get(side.upper())
        return _extract_quote_from_chain_node(node)
    return 0.0, 0.0


def _relative_spread_pct(bid: float, ask: float) -> float | None:
    """Spread as a percentage OF THE MID, or None when the book is unusable.

    Mid is the reference (not the bid, not the ask) because it is the price a
    marketable order is measured against and it makes the number symmetric for
    buyers and sellers. Returns None -- explicitly "unknown", never 0.0 -- when
    either side is missing or the book is crossed (ask < bid), so a broken quote
    can never read as a tight one.
    """
    bid_value = _safe_float(bid, 0.0)
    ask_value = _safe_float(ask, 0.0)
    if bid_value <= 0 or ask_value <= 0 or ask_value < bid_value:
        return None
    mid = (bid_value + ask_value) / 2.0
    if mid <= 0:
        return None
    return (ask_value - bid_value) / mid * 100.0


def _chain_liquidity_score(resp: object) -> tuple[float | None, dict]:
    """Score the WHOLE chain's tradeability 0-100, or None when unknowable.

    Reproduces the upstream `compute_chain_metrics` exactly:

        spread_score = clamp(100 - median(spread_pct) * 8, 0, 100)
        oi_score     = clamp(median(oi) / 100,             0, 100)
        liquidity    = spread_score * 0.6 + oi_score * 0.4

    including its median convention (`sorted(x)[len(x)//2]` -- the UPPER middle
    for an even count, not the mean of the two) and its habit of substituting
    50.0 for a component whose input list is empty.

    ONE DELIBERATE DEVIATION. Upstream, a chain with no strikes at all scores
    50*0.6 + 50*0.4 = 50 and sails through the veto. Here that returns None
    instead: "we received no strikes" is not evidence of a liquid market, and this
    runner's convention is that an unanswerable safety question fails closed on
    live. The caller applies the usual paper/live split to None.

    Returns ``(score, components)``; the components are logged so a veto is
    diagnosable from the session log without a re-run.
    """
    empty: dict = {"strikes": 0}
    if not isinstance(resp, dict):
        return None, empty
    status = str(resp.get("status", "")).strip().lower()
    if status and status != "success":
        return None, empty
    payload = resp.get("data")
    if not isinstance(payload, dict):
        return None, empty
    oc = payload.get("oc") or payload.get("OC") or {}
    if not isinstance(oc, dict) or not oc:
        return None, empty

    spreads: list[float] = []
    ois: list[float] = []
    strikes = 0
    for legs in oc.values():
        if not isinstance(legs, dict):
            continue
        for side in ("ce", "pe"):
            node = legs.get(side) or legs.get(side.upper())
            if not isinstance(node, dict):
                continue
            strikes += 1
            bid, ask = _extract_quote_from_chain_node(node)
            spread = _relative_spread_pct(bid, ask)
            if spread is not None:
                spreads.append(spread)
            open_interest = _safe_float(node.get("oi"), 0.0)
            if open_interest > 0:  # upstream filters falsy OI out of the median
                ois.append(open_interest)

    if strikes == 0:
        return None, empty

    def _upper_median(values: list[float]) -> float:
        return sorted(values)[len(values) // 2]

    median_spread = _upper_median(spreads) if spreads else None
    median_oi = _upper_median(ois) if ois else None
    spread_score = 50.0 if median_spread is None else max(0.0, min(100.0, 100.0 - median_spread * 8))
    oi_score = 50.0 if median_oi is None else max(0.0, min(100.0, median_oi / 100.0))
    score = spread_score * 0.6 + oi_score * 0.4
    return score, {
        "strikes": strikes,
        "quoted": len(spreads),
        "median_spread_pct": median_spread,
        "median_oi": median_oi,
        "spread_score": spread_score,
        "oi_score": oi_score,
    }


def _fetch_option_chain_cached(broker, under_security_id: int, under_segment: str, expiry) -> dict:
    """`fetch_option_chain` behind a short shared TTL, keyed by (underlying, expiry).

    Raises whatever the broker raises -- the caller decides what a failed chain
    fetch means, and that decision differs for paper and live.
    """
    key = (int(under_security_id), str(expiry))
    now = time.monotonic()
    with _option_chain_quote_lock:
        cached = _option_chain_quote_cache.get(key)
        if cached is not None and (now - cached[0]) < max(OPTION_CHAIN_QUOTE_CACHE_SECONDS, 0.0):
            return cached[1]
    resp = broker.fetch_option_chain(int(under_security_id), str(under_segment), expiry)
    with _option_chain_quote_lock:
        _option_chain_quote_cache[key] = (time.monotonic(), resp)
    return resp


# =============================================================================
# ATM SINGLE-LEG STRATEGY WORKER (concrete intermediate class)
# =============================================================================


def _parse_naive_timestamp(value: object) -> datetime | None:
    """Best-effort read of a persisted entry timestamp; None when unreadable.

    Deliberately forgiving. The entry time is REPORTING data -- nothing about
    risk, sizing or execution depends on it -- so a record written before the
    field existed, or one whose value is malformed, must still resume rather
    than be rejected as unsafe. The value is normalised to naive local time to
    match every other timestamp the runner stamps.
    """

    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo is not None else value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed.replace(tzinfo=None) if parsed.tzinfo is not None else parsed


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
