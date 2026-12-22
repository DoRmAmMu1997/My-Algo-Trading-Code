"""The optional BTST (buy today, sell tomorrow) worker -- ADR-0024.

`BTSTWorker` is the ONLY worker that holds positions overnight. It buys the
weekly option nearest Rs 62.5 per side after a 1.5x buy-stop at 09:20, stops
45% under the fill and sells at 09:25 the next trading day. It carries its
legs through the 15:15 square-off, a Ctrl+C and a supervisor crash instead of
flattening them, and it records them in the crash-durable overnight book.
Live orders use the carry product (`NRML`). It is off unless `BTST_ENABLED`.
"""

from __future__ import annotations

import contextlib
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from ..alerts import (
    _put_runner_alert,
)
from ..config import (
    BTST_CARRY_REASONS,
    BTST_CONFIG,
    BTST_EXIT_EXPIRY_DAY,
    BTST_EXPIRY_EXIT_RETRY_SECONDS,
    BTST_LOGIC,
    BTST_LOTS,
    BTST_MAX_LOSS,
    BTST_SCAN_RETRY_SECONDS,
    BTST_SCAN_RETRY_WINDOW_MINUTES,
    LIVE_BROKER,
    MARKET_DATA_MAX_LTP_AGE_SECONDS,
    NIFTY_INDEX_EXCHANGE_SEGMENT,
    NIFTY_INDEX_SECURITY_ID,
    NOTE_STALE_PAPER_PREFIX,
    UNDERLYING,
    BookLoad,
    CarriedLeg,
    DayRecord,
    LegSpec,
    LiveLegState,
    OrderStatus,
    OvernightBook,
    _btst_book_path,
    _btst_previous_session,
    load_overnight_book,
    pd,
)
from ..market_data import (
    OPTION_CHAIN_QUOTE_CACHE_SECONDS,
    DhanBrokerClient,
    OptionSubscription,
    PaperPosition,
    SharedMarketDataStore,
    _fetch_option_chain_cached,
    _ist_now,
    _parse_naive_timestamp,
    _to_int_safe,
)
from .base import (
    BasePaperStrategyWorker,
)
from .hedged import (
    Delta20HedgedSpreadWorker,
)

# =============================================================================
# BTST WORKER (buy today, sell tomorrow; two independent option-buying sides)
# =============================================================================
# Per-side states. A side is born WATCHING (a pending buy-stop), becomes OPEN
# when the buy-stop fills, and ends DONE -- stopped out, skipped, or past the
# last entry time. DONE is final for the day: each side enters at most once.
BTST_WATCHING = "WATCHING"
BTST_OPEN = "OPEN"
BTST_DONE = "DONE"


@dataclass
class _BTSTSide:
    """One side (CE or PE) of the BTST worker: its armed contract and its trade.

    ``contract`` is the instrument-master row the 09:20 scan chose (security id,
    trading symbol, strike, expiry, lot size). ``trigger`` is the buy-stop price
    (1.5x the 09:20 premium by default); ``stop`` is set from the actual fill.
    ``position`` is an ordinary `PaperPosition`, so the session-state marks
    file and the dashboard read a BTST leg exactly like any other single leg.
    ``leg_id`` and ``correlation_id`` are unique per leg: the overnight book
    keys legs by them, and two equal ids would make the whole book unreadable.
    """

    side: str
    contract: dict
    trigger: float
    ref_price: float
    state: str = BTST_WATCHING
    entry_fill: float = 0.0
    stop: float = 0.0
    opened_session: date | None = None
    position: PaperPosition = field(default_factory=PaperPosition)
    leg_id: str = ""
    correlation_id: str = ""


class BTSTWorker(BasePaperStrategyWorker):
    """
    BTST momentum option BUYING on NIFTY weekly options (opt-in, BTST_ENABLED).

    BEGINNER-FRIENDLY OVERVIEW
    --------------------------
    The idea (from the SAHI podcast, backtested in PR #262): NIFTY has made
    most of its gains OVERNIGHT, so instead of fighting intraday decay, buy a
    cheap weekly option only after it has already shown momentum, and hold it
    into the next morning. Calls and puts are two independent "sides".

    THE RULES, AS THIS WORKER RUNS THEM (all times IST)
    ---------------------------------------------------
    1. 09:20 scan (`BTST_SCAN_TIME`): read the option chain for the weekly
       expiry -- NEXT week's on an expiry day, so nothing expires overnight --
       and, per side, pick the strike whose premium is nearest Rs 62.5. It is
       accepted only inside Rs 50-75; otherwise that side sits the day out.
    2. Arm a buy-stop at 1.5x that 09:20 premium (60 -> 90).
    3. Every poll strictly BEFORE the last entry time (`BTST_LAST_ENTRY_TIME`,
       15:15; a poll at 15:15 refuses): if the premium reaches the trigger,
       BUY at market.
    4. Once bought, the stop is 50% of the ACTUAL fill (90 -> 45). If the
       premium falls to it, SELL at market. There is no target, and a stopped
       side never re-enters the same day.
    5. At the 15:15 cutoff (and on Ctrl+C, a supervisor crash, the stop event
       or a feed outage) open sides are CARRIED, not sold: they are already in
       the overnight book, which is saved again, and the worker stops.
    6. NEXT MORNING (after `restore_carried_legs` reloads the book): from
       09:15 a carried leg is sold when its premium is at or below its stop;
       at 09:25 (`BTST_EXIT_TIME`) every carried leg still open is sold
       (one expiring today included -- it trades until 15:30); and a carried
       leg whose contract has already expired is sold at the very first poll
       from 09:15.

    THE OVERNIGHT BOOK (`BTST_BOOK_FILE`, `Dependencies/overnight_book.py`)
    ----------------------------------------------------------------------
    A durable JSON file holding every OPEN leg. It is rewritten after every
    entry fill, every confirmed exit, at restore and at the carry, so a crash
    at any moment leaves the last confirmed state on disk. Its optional "day"
    record also remembers which sides already traded today and today's two
    P&L buckets, so a restart can neither re-buy a side nor reset the budget.
    A LIVE leg's ledger exposure id joins `store.carried_exposure_ids` (which
    the end-of-day runner-flat check ignores) only after a save that holds it
    succeeded. A failed save is loud (ERROR log plus alert); at the carry it
    makes the shutdown sell the legs instead -- never hold an unrecorded leg.

    WHY THE SCAN USES THE OPTION CHAIN
    ----------------------------------
    "Nearest Rs 62.5" needs every strike's premium for one expiry at once.
    `/optionchain` returns exactly that in one rate-limited call, behind the
    shared `_fetch_option_chain_cached`; it is parsed by the Delta-0.2 worker's
    own parser so the two can never read the payload differently. A failed read
    is retried at most every `BTST_SCAN_RETRY_SECONDS`, until 5 minutes after the
    scan time; after that the day is skipped rather than arming a buy-stop off
    a late reference price.

    WHY NO OWN `run()`
    ------------------
    The base loop already does everything in the right order (shutdown cycle,
    max loss, cutoff, market-data health, pre-open wait). BTST never reads
    OHLC, so its whole per-poll cycle lives in `poll_safety_checks`, which
    always consumes the poll. Every future change to the shared loop therefore
    still reaches this worker.

    MAX LOSS (`BTST_MAX_LOSS`)
    --------------------------
    Counts only legs OPENED TODAY (their realised plus open P&L). A breach sells
    today's open sides, cancels today's buy-stops and stops new entries, but
    does NOT stop the thread: a leg carried in from yesterday still needs its
    own stop and its 09:25 exit. `realized_pnl` is the whole day's realised
    P&L (what the end-of-day summary and the Sheet read, on the EXIT day).
    Two buckets split it: `_today_legs_realized_pnl` (legs opened today) and
    `_carried_realized_pnl` (legs carried in). Both are saved in the book's
    day record. Today's budget (`_today_realized_pnl`) is the most cautious of
    several views of it, and a restored day record (a file a human can edit)
    can only TIGHTEN it, never widen it.

    ORDERS
    ------
    Every order goes through the base `_place_real_leg`, so paper vs live, the
    shared entry lease, the execution ledger and REJECTED/PARTIAL/UNKNOWN
    handling are the same as for every other worker. Live orders use the
    broker's carry product (`order_product_type = "NORMAL"`), for entry AND
    exit, because a NORMAL position closed with an INTRADAY order would not net
    off at the broker.
    """

    strategy_name = "BTST"
    timeframe = "1"
    # LTP-driven like the strangle: a 2-second poll is plenty for a buy-stop
    # and a 45% stop on a cheap option.
    poll_seconds = 2
    lots = BTST_LOTS
    max_loss = BTST_MAX_LOSS
    # From the open: legs carried in from yesterday are watched (stop, expiry
    # exit) from 09:15. The scan itself waits for its own time inside
    # `_run_scan_if_due`.
    trading_start_hour = 9
    trading_start_minute = 15
    # The roster's 15:15 cutoff, deliberately NOT derived from
    # BTST_LAST_ENTRY_TIME. Entries are accepted strictly BEFORE the last entry
    # time (15:15 itself refuses), so the default last entry never overlaps
    # this cutoff; `_live_config_errors` refuses a last entry set later than it.
    square_off_hour = 15
    square_off_minute = 15

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Create the BTST worker with an empty day.

        Its live orders use the overnight carry product (``NORMAL``, the broker's NRML) for the
        entry AND the exit. Legs carried from a previous session are added later by
        ``restore_carried_legs`` from the overnight book; today's sides appear at the 09:20 scan.
        """
        super().__init__(store, stop_event, broker)
        # Overnight carry product for this worker's live orders (entry and exit).
        self.order_product_type = "NORMAL"
        self.config = BTST_CONFIG
        # Today's sides, keyed "CE"/"PE", created by the 09:20 scan. A side the
        # scan skipped is simply absent.
        self._sides: dict[str, _BTSTSide] = {}
        # Legs carried in from a previous session, filled once at startup by
        # `restore_carried_legs` from the overnight book. Every helper below
        # includes them, so they keep their stop and their 09:25 exit.
        self._carried_sides: list[_BTSTSide] = []
        # Scan bookkeeping: done once a chain was read (or the window passed).
        self._scan_done = False
        self._scan_failures = 0
        self._last_scan_attempt: float | None = None
        # Non-empty once today's entries are blocked (max loss); the reason is
        # logged when a still-armed buy-stop is cancelled because of it.
        self._entries_blocked_reason = ""
        # The max-loss breach is handled ONCE and then latched, so the base
        # loop keeps reaching its cutoff and per-poll checks afterwards.
        self._max_loss_latched = False
        # Realised P&L from legs carried in from a previous session, and from
        # legs opened today. Both are saved in the book's day record so a
        # restart keeps them apart (see `_today_realized_pnl`).
        self._carried_realized_pnl = 0.0
        self._today_legs_realized_pnl = 0.0
        # The parts of the two buckets that came from the book's day record at
        # restore (a file a human can edit). Kept apart so a restored record
        # can only ever TIGHTEN today's budget (see `_today_realized_pnl`).
        self._restored_carried_pnl = 0.0
        self._restored_today_pnl = 0.0
        # Sides ("CE"/"PE") that already ENTERED today. Each side enters at
        # most once a day, and this set survives a restart through the book.
        # Always replaced, never mutated.
        self._sides_done_today: frozenset[str] = frozenset()
        # The crash-durable overnight book this worker writes.
        self._book = OvernightBook(_btst_book_path(), broker=str(LIVE_BROKER))
        # Book legs this session must NOT manage but must not forget either
        # (a LIVE leg the broker did not confirm, or another broker's leg).
        # They are written back on every save, untouched.
        self._preserved_legs: tuple[CarriedLeg, ...] = ()
        # The exposure ids this worker put into `store.carried_exposure_ids`.
        self._my_carried_ids: frozenset[str] = frozenset()
        # True once `restore_carried_legs` has run (or `_save_book` has taken
        # the safety net below), so the existing book is never silently lost.
        self._book_restore_ran = False
        # Set by the startup live gate (`_configure_startup_live_trading`): the
        # book it loaded and, once BTST is armed live and the broker confirmed
        # them, {broker symbol: signed NRML quantity}. Consumed once by
        # `_restore_btst_carried_legs_at_startup`.
        self._startup_book_load: BookLoad | None = None
        self._startup_live_confirmed: dict[str, int] | None = None
        # BTST notices waiting for the notifier queue / dashboard sink (a
        # restore runs at startup, before either is attached).
        self._pending_notices: list[dict] = []
        # leg_id -> earliest monotonic time the next EXPIRY_DAY sell may go.
        self._expiry_exit_next_try: dict[str, float] = {}
        # Telemetry for the end-of-day summary line.
        self.entry_submit_count = 0
        self.exit_count = 0

    @property
    def _today_realized_pnl(self) -> float:
        """Realised P&L charged to today's budget: everything but carried legs.

        The MOST cautious (lowest) of four views of the same number:

        * ``realized_pnl - carried`` and ``today bucket`` WITHOUT the values
          restored from the book's day record -- exactly what the budget
          would be if the book had no day record;
        * the same two WITH the restored values.

        Because the first pair is always in the minimum, a day record --
        a file a human can edit -- can only TIGHTEN the budget, never widen
        it. It tightens it after a restart where session state did not
        restore `realized_pnl`: the book's today-bucket still charges the
        losses already taken. After a restart where session state DID restore
        `realized_pnl`, a carried leg's realised loss stays charged (the
        cautious choice; the record cannot be trusted to excuse it).

        Without a restart the restored parts are zero and all views agree.
        """

        realized = float(self.realized_pnl)
        carried = float(self._carried_realized_pnl)
        bucket = float(self._today_legs_realized_pnl)
        return min(
            realized - (carried - self._restored_carried_pnl),
            bucket - self._restored_today_pnl,
            realized - carried,
            bucket,
        )

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _session_date() -> date:
        """Today's trading date on the exchange (IST) clock."""

        return _ist_now().date()

    @staticmethod
    def _now_minute() -> int:
        """Minutes after midnight on the IST clock (09:20 -> 560)."""

        now = _ist_now()
        return now.hour * 60 + now.minute

    def _all_sides(self) -> list[_BTSTSide]:
        """Carried legs first, then today's sides -- every side this worker owns."""

        sides = self._sides  # one reference: the dict is swapped, never mutated
        return [*self._carried_sides, *sides.values()]

    def _is_carried(self, side: _BTSTSide, today: date) -> bool:
        """True for a leg opened on an EARLIER session (it is carried in)."""

        return side.opened_session is not None and side.opened_session < today

    def _todays_open_sides(self) -> list[_BTSTSide]:
        """Today's sides that hold a position (the only ones max loss may sell)."""

        sides = self._sides
        return [side for side in sides.values() if side.state == BTST_OPEN]

    def _side_ltp(self, side: _BTSTSide) -> float:
        """A FRESH cached premium for a side's contract, or 0.0 if there is none.

        Both decisions -- the buy-stop trigger and the 45% stop -- read this, so
        neither ever fires on an old print. Every armed or open side is on the
        feed, so a fresh tick is the norm; no price simply means "decide on the
        next poll".
        """

        return self.store.get_ltp_by_secid(
            str(side.contract["exchange_segment"]),
            int(side.contract["security_id"]),
            fallback=0.0,
            max_age_seconds=MARKET_DATA_MAX_LTP_AGE_SECONDS,
        )

    def _release_side_feed(self, side: _BTSTSide) -> None:
        """Stop refreshing a side's LTP once nothing about it needs watching."""

        self.store.unregister_option_subscription(
            str(side.contract["exchange_segment"]),
            int(side.contract["security_id"]),
            owner_id=self._execution_owner_id,
        )

    def _retire_side(self, side: _BTSTSide, reason: str) -> None:
        """Cancel a still-armed buy-stop for the rest of the day."""

        if side.state != BTST_WATCHING:
            return
        side.state = BTST_DONE
        self._release_side_feed(side)
        self.log.info(
            "BTST %s buy-stop cancelled for today | %s | trigger=%.2f | reason=%s",
            side.side,
            side.contract.get("trading_symbol"),
            side.trigger,
            reason,
        )

    def _contract_is_held_open(self, contract: Mapping[str, Any]) -> bool:
        """True when BTST already holds an OPEN leg on this exact contract.

        The scan must never arm a side on a contract a carried leg already sits
        on: the two would merge into one broker position and one book entry.
        Compared by security id and by trading symbol, both from the instrument
        master, so the check works the same in paper (no broker symbol exists)
        and live. Kept in one place so the overnight carry plugs straight in.
        """

        security_id = _to_int_safe(contract.get("security_id"), 0)
        symbol = str(contract.get("trading_symbol") or "").strip()
        for held in self._all_sides():
            if held.state != BTST_OPEN:
                continue
            if security_id and _to_int_safe(held.contract.get("security_id"), 0) == security_id:
                return True
            if symbol and str(held.contract.get("trading_symbol") or "").strip() == symbol:
                return True
        return False

    # ------------------------------------------------------------------
    # Positions, P&L and max loss (two sides plus carried legs, not self.pos)
    # ------------------------------------------------------------------
    def _paper_positions_active(self) -> bool:
        """Return whether ANY side -- today's or carried -- holds a position."""

        return any(side.state == BTST_OPEN for side in self._all_sides())

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Every open side, today's and carried; `self.pos` is never used.

        Pure attribute reads, as the base contract requires: reporting threads
        call this, so nothing here may touch the broker or take a lock.
        """

        sides = self._sides  # one reference: the dict is swapped, never mutated
        owned: list[tuple[str, Any]] = [
            (f"{side.side.lower()}_pos", side.position) for side in sides.values() if side.state == BTST_OPEN
        ]
        owned.extend(
            (f"carried_{side.side.lower()}_pos_{index}", side.position)
            for index, side in enumerate(self._carried_sides)
            if side.state == BTST_OPEN
        )
        return tuple(owned)

    def _open_pnl(self, sides: Sequence[_BTSTSide]) -> float:
        """Mark-to-market of the given OPEN sides (all are bought options)."""

        total = 0.0
        for side in sides:
            if side.state != BTST_OPEN:
                continue
            position = side.position
            live = self._get_option_ltp(
                position.option_exchange_segment,
                position.option_security_id,
                fallback=position.entry_trade_price,
            )
            total += (live - position.entry_trade_price) * position.quantity
        return float(total)

    def _get_open_position_pnl(self) -> float:
        """Open P&L across EVERY open side, today's and carried."""

        return self._open_pnl(self._all_sides())

    def is_max_loss_breached(self):
        """Check BTST's daily budget against TODAY's legs only.

        Same sign convention and return shape as the base. The difference is
        the inputs: today's realised P&L plus today's open P&L. A carried leg
        is excluded on purpose (see the class docstring). Once a breach has
        been handled the answer is latched to False, so the base loop moves on
        to the cutoff and the per-poll checks that carried legs still need.
        """

        open_pnl = self._open_pnl(self._todays_open_sides())
        total_pnl = self._today_realized_pnl + open_pnl
        if self._max_loss_latched or self.max_loss <= 0:
            return False, total_pnl, open_pnl
        return total_pnl <= (-1.0 * float(self.max_loss)), total_pnl, open_pnl

    def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
        """Sell today's open sides and stop new entries; keep the thread running.

        Unlike the base (which shuts the whole worker down), BTST may still
        own legs carried in from yesterday that must keep their stop and their
        09:25 exit, so the lifecycle stays RUNNING. A sell that does not
        confirm is retried every poll by `poll_safety_checks`.
        """

        if not self._max_loss_latched:
            self._max_loss_latched = True
            self._entries_blocked_reason = "MAX_LOSS_BREACH"
            self.log.error(
                "MAX_LOSS breached on today's BTST legs | Limit=%.2f | TodayPnL=%.2f | "
                "OpenPnL=%.2f. Selling today's open sides and blocking new entries; "
                "carried legs keep their own stop and exit.",
                self.max_loss,
                total_pnl,
                open_pnl,
            )
        self._sell_todays_open_sides("MAX_LOSS_BREACH")
        for side in list(self._sides.values()):
            self._retire_side(side, "MAX_LOSS_BREACH")

    def _sell_todays_open_sides(self, reason: str) -> None:
        """Close every OPEN side opened today (carried legs are left alone)."""

        for side in self._todays_open_sides():
            self._exit_side(side, reason)

    def exit_position(self, reason: str) -> None:
        """Close EVERY open side, today's and carried.

        The base shutdown path calls this only when the legs are NOT being
        carried: a reason outside `BTST_CARRY_REASONS`, or a carry whose
        `_prepare_carry` failed (the book could not be saved).
        """

        for side in self._all_sides():
            if side.state == BTST_OPEN:
                self._exit_side(side, reason)

    def _flatten_additional_positions(self, reason: str) -> None:
        """Cancel today's still-armed buy-stops once a shutdown begins."""

        for side in list(self._sides.values()):
            self._retire_side(side, reason)

    def summary_text(self) -> str:
        """End-of-day line; ``RealizedPnL`` stays first for the Sheet parser."""

        return (
            f"Entries={self.entry_submit_count} | Exits={self.exit_count} | "
            f"Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f} | "
            f"TodayLegsPnL={self._today_realized_pnl:.2f} | "
            f"CarriedLegsPnL={self._carried_realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Base-loop contract: BTST reads no OHLC
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Unused: `poll_safety_checks` consumes every poll. Empty means "wait"."""

        del ohlc
        return pd.DataFrame()

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """Unused for the same reason; a safe no-op."""

        del strategy_frame

    def poll_safety_checks(self) -> bool:
        """BTST's whole per-poll cycle. Always returns True (poll consumed).

        Order matters: stops first (protect what is open), then retry any
        max-loss sell that did not confirm, then the once-a-day scan, then the
        buy-stop triggers. A side bought on this poll has its stop checked on
        the next one.
        """

        self._flush_btst_notices()
        # At most ONE exit attempt per side per poll: a side the stop already
        # tried to sell is not sold again by the rules below.
        attempted: set[int] = set()
        today = self._session_date()
        minute = self._now_minute()
        for side in self._all_sides():
            if side.state != BTST_OPEN:
                continue
            if self._check_stop(side):
                attempted.add(id(side))
                continue
            # A carried leg's timed exits (the stop above runs from 09:15 too).
            if self._run_carried_timed_exit(side, today, minute):
                attempted.add(id(side))
        if self._max_loss_latched:
            for side in self._todays_open_sides():
                if id(side) not in attempted:
                    self._exit_side(side, "MAX_LOSS_BREACH")
        self._run_scan_if_due()
        self._check_triggers()
        return True

    def _run_carried_timed_exit(self, side: _BTSTSide, today: date, minute: int) -> bool:
        """Sell a CARRIED leg whose 09:25 or expiry exit is due; True if it tried.

        Shared by the normal poll and the feed-hold path (ruling R7): neither
        exit needs a price to send a live market sell. A failed expiry-day
        sell is retried at most every `BTST_EXPIRY_EXIT_RETRY_SECONDS`.
        """

        reason = self._carried_exit_reason(side, today, minute)
        if not reason:
            return False
        if reason == BTST_EXIT_EXPIRY_DAY:
            now_mono = time.monotonic()
            if now_mono < self._expiry_exit_next_try.get(side.leg_id, 0.0):
                return False  # a recent sell did not confirm; wait out the window
            self._expiry_exit_next_try[side.leg_id] = now_mono + BTST_EXPIRY_EXIT_RETRY_SECONDS
        self.log.info(
            "BTST %s carried leg exit | %s | reason=%s | LegId=%s",
            side.side,
            side.position.symbol,
            reason,
            side.leg_id,
        )
        self._exit_side(side, reason)
        return True

    def _feed_hold_timed_exits(self) -> None:
        """While the feed is on hold, still run every carried leg's timed exit.

        Ruling R7: the 45% stop needs a fresh price, so it waits for the feed;
        the 09:25 and expiry exits do not (live: a market sell; paper: booked
        at the last known price, or the entry price with a warning). Without
        this a long outage could carry a leg a second night or past expiry.
        """

        self._flush_btst_notices()
        today = self._session_date()
        minute = self._now_minute()
        for side in self._all_sides():
            if side.state == BTST_OPEN:
                self._run_carried_timed_exit(side, today, minute)

    def _carried_exit_reason(self, side: _BTSTSide, today: date, minute: int) -> str:
        """Why a CARRIED leg must be sold on this poll, or "" to keep it.

        * Its contract has already expired (a missed day): sell at once, as
          it needs to leave the books.
        * It is 09:25 (`BTST_EXIT_TIME`) or later: the rule's next-day exit.
          A leg expiring TODAY waits for this too -- the contract trades until
          15:30, and the backtest exits it at 09:25, not at the open.
        Today's own legs are never sold here; they are carried tonight.
        """

        if not self._is_carried(side, today):
            return ""
        expiry = side.position.option_expiry
        if isinstance(expiry, datetime):
            expiry = expiry.date()
        if isinstance(expiry, date) and expiry < today:
            return BTST_EXIT_EXPIRY_DAY
        if minute >= self.config.exit_minute:
            return str(BTST_LOGIC.EXIT_NEXT_DAY)
        return ""

    # ------------------------------------------------------------------
    # 09:20 scan
    # ------------------------------------------------------------------
    def _scan_expiry(self, today: date) -> date:
        """The weekly expiry to scan: this week's, or NEXT week's on expiry day.

        Reuses the resolver's existing rules rather than any new calendar
        logic: `get_current_week_expiry` is the first listed expiry on or after
        today; when that IS today, `get_target_expiry` (the second listed
        expiry) is next week's, so nothing BTST buys expires overnight.
        """

        current = self.contract_resolver.get_current_week_expiry()
        if current <= today:
            return self.contract_resolver.get_target_expiry()
        return current

    def _run_scan_if_due(self) -> None:
        """Run the once-a-day scan at/after the scan time, retrying a failed read.

        A failed or empty chain read is retried, at most every
        `BTST_SCAN_RETRY_SECONDS`, until `BTST_SCAN_RETRY_WINDOW_MINUTES` after
        the scan time; then the whole day is skipped. A successful read ends
        the scan for the day, whatever each side found.
        """

        if self._scan_done:
            return
        minute = self._now_minute()
        if minute < self.config.scan_minute:
            return
        if self._entries_blocked_reason:
            self._scan_done = True
            return
        if minute >= self.config.scan_minute + BTST_SCAN_RETRY_WINDOW_MINUTES:
            self._scan_done = True
            self.log.warning(
                "BTST scan window closed without a usable option chain (%d failed read(s)); no BTST entries today.",
                self._scan_failures,
            )
            return
        now_mono = time.monotonic()
        # Never retry faster than the shared chain cache refreshes: a quicker
        # retry would just be served the same cached (possibly failed) answer.
        min_gap = max(float(BTST_SCAN_RETRY_SECONDS), float(OPTION_CHAIN_QUOTE_CACHE_SECONDS))
        if self._last_scan_attempt is not None and now_mono - self._last_scan_attempt < min_gap:
            return
        self._last_scan_attempt = now_mono

        today = self._session_date()
        try:
            expiry = self._scan_expiry(today)
            resp = _fetch_option_chain_cached(
                self.broker,
                NIFTY_INDEX_SECURITY_ID,
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                expiry,
            )
        except Exception as exc:  # noqa: BLE001 - a failed read is retried, not fatal
            self._scan_failures += 1
            self.log.warning("BTST scan: option chain read failed (will retry): %s", exc)
            return
        parsed = Delta20HedgedSpreadWorker._parse_option_chain_for_deltas(resp)
        if not parsed:
            self._scan_failures += 1
            self.log.warning("BTST scan: option chain had no usable strikes (will retry).")
            return

        self._scan_done = True
        for side_name in BTST_LOGIC.SIDES:
            self._arm_side(side_name, parsed, expiry, today)

    def _arm_side(self, side_name: str, parsed: dict, expiry: date, today: date) -> None:
        """Pick one side's contract from the parsed chain and arm its buy-stop."""

        if side_name in self._sides_done_today or side_name in self._sides:
            # Already traded today (possibly before a restart), or a restored
            # leg of today's sits in this slot: one entry per side per day.
            self.log.info("BTST scan %s: this side already traded today; not re-armed.", side_name)
            return
        key = side_name.lower()
        chain = {strike: legs[key]["ltp"] for strike, legs in parsed.items() if key in legs}
        pick = BTST_LOGIC.select_contract(chain, self.config)
        if pick is None:
            self.log.info(
                "BTST scan %s: no strike priced in %.2f-%.2f (nearest %.2f wins first); "
                "this side does not trade today.",
                side_name,
                self.config.min_premium,
                self.config.max_premium,
                self.config.target_premium,
            )
            return
        strike, ref_price = pick
        try:
            contract = self.contract_resolver.get_option_for_strike(expiry, float(strike), side_name)
        except Exception as exc:  # noqa: BLE001 - one side's lookup must not stop the other
            self.log.warning("BTST scan %s: contract lookup raised; side skipped: %s", side_name, exc)
            return
        if (
            not contract
            or _to_int_safe(contract.get("security_id"), 0) <= 0
            or not str(contract.get("trading_symbol") or "").strip()
            or _to_int_safe(contract.get("lot_size"), 0) <= 0
        ):
            self.log.warning(
                "BTST scan %s: strike %.2f (expiry %s) has no usable instrument row; side skipped.",
                side_name,
                float(strike),
                expiry,
            )
            return
        if self._contract_is_held_open(contract):
            self.log.warning(
                "BTST scan %s: %s is already held open by BTST; side skipped for today.",
                side_name,
                contract.get("trading_symbol"),
            )
            return

        trigger = float(ref_price) * (1.0 + float(self.config.trigger_pct))
        # Join the feed now, so the trigger check reads a live premium.
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(contract["security_id"]),
                exchange_segment=str(contract["exchange_segment"]),
                trading_symbol=str(contract["trading_symbol"]),
                right=side_name,
                strike=float(contract["strike"]),
                expiry=contract["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )
        new_side = _BTSTSide(
            side=side_name,
            contract=dict(contract),
            trigger=trigger,
            ref_price=float(ref_price),
        )
        # Swap in a whole new dict rather than inserting: reporting threads
        # iterate `_sides` without a lock, and a dict must never change size
        # under an iterator. Readers always take one local reference.
        self._sides = {**self._sides, side_name: new_side}
        self.log.info(
            "BTST scan %s ARMED | %s | strike=%.2f | expiry=%s | ref=%.2f | buy-stop=%.2f",
            side_name,
            contract["trading_symbol"],
            float(contract["strike"]),
            contract["expiry_date"],
            float(ref_price),
            trigger,
        )

    # ------------------------------------------------------------------
    # Buy-stop triggers and entries
    # ------------------------------------------------------------------
    def _check_triggers(self) -> None:
        """Buy any armed side whose live premium reached its trigger."""

        sides = self._sides
        watching = [side for side in sides.values() if side.state == BTST_WATCHING]
        if not watching:
            return
        if self._entries_blocked_reason:
            for side in watching:
                self._retire_side(side, self._entries_blocked_reason)
            return
        # Strictly BEFORE the last entry time: at 15:15 the buy-stop is dead.
        if self._now_minute() >= self.config.last_entry_minute:
            for side in watching:
                self._retire_side(side, "LAST_ENTRY_TIME")
            return
        if not self._market_data_entries_allowed():
            return
        for side in watching:
            # Fresh cached ticks only: the trigger must never fire on an old
            # print. The side is on the feed, so a fresh tick is the norm.
            ltp = self._side_ltp(side)
            if ltp > 0 and ltp >= side.trigger:
                self.log.info(
                    "BTST %s trigger hit | %s | ltp=%.2f >= buy-stop %.2f",
                    side.side,
                    side.contract["trading_symbol"],
                    ltp,
                    side.trigger,
                )
                self._buy_side(side)

    def _buy_side(self, side: _BTSTSide) -> bool:
        """BUY one side at market and set its stop from the real fill.

        Mirrors the long-strangle `_buy_leg`: price on a dealable mark, route
        through `_place_real_leg`, accept only what the entry gate accepts,
        and book the broker's average fill when there is one. A possibly-open
        indeterminate live entry is handed to the orphan sweep and the side is
        retired, so it can never be bought twice.
        """

        contract = side.contract
        security_id = int(contract["security_id"])
        segment = str(contract["exchange_segment"])
        symbol = str(contract["trading_symbol"])
        strike = float(contract["strike"])
        expiry = contract["expiry_date"]
        lot_size = _to_int_safe(contract["lot_size"], 0)

        mark, mark_is_fresh = self._get_dealable_option_ltp(segment, security_id)
        if mark <= 0:
            self.log.warning("BTST %s entry deferred: no option price for %s.", side.side, symbol)
            return False
        if self.live_trading and not mark_is_fresh:
            self.log.error(
                "REFUSING LIVE BTST %s entry on %s: the only option mark is stale.",
                side.side,
                symbol,
            )
            return False

        quantity = lot_size * int(self.lots)
        order_id = self._next_paper_order_id("BUY")
        # A fresh correlation id per leg: the ledger, the broker order tag and
        # the overnight book all key off it, so it must never repeat.
        correlation_id = uuid.uuid4().hex[:8].upper()
        entry_leg = {
            "option_type": side.side,
            "strike": strike,
            "expiry": expiry,
            "quantity": quantity,
            "dhan_symbol": symbol,
            "role": "C" if side.side == "CE" else "P",
            "correlation_id": correlation_id,
        }
        order_result = self._place_real_leg("BUY", entry_leg, opens_exposure=True)
        live_leg = entry_leg.get("live_leg")
        if not isinstance(live_leg, LiveLegState):
            live_leg = None
        if not self._entry_outcome_allows_position(order_result, live_leg):
            if live_leg is not None and live_leg.exposure_possible:
                self._track_orphan_live_leg(entry_leg)
                side.state = BTST_DONE
                # The side has used its one entry for today, even after a restart.
                self._sides_done_today = self._sides_done_today | {side.side}
                self._save_book("ENTRY_INDETERMINATE")
                # The feed leg is deliberately KEPT: possible exposure still has
                # to be marked while the orphan sweep closes it.
                self.log.error(
                    "BTST %s entry outcome indeterminate on %s; possible exposure handed "
                    "to the orphan sweep and the side retired for today.",
                    side.side,
                    symbol,
                )
            return False
        self._untrack_orphan_live_leg(entry_leg)
        # Re-read the quantity: `_place_real_leg` writes the ledger's target
        # quantity back into `entry_leg`, and the booked position must match it.
        quantity = int(entry_leg["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        # Only a broker-confirmed complete entry carries a live leg; an
        # explicit zero-fill rejection becomes a paper fallback with none.
        position_live_leg = live_leg if live_leg is not None and live_leg.entry_complete else None
        fill, entry_price_quality = self._accounting_price(
            position_live_leg,
            mark,
            mark_is_fresh=mark_is_fresh,
            phase="ENTRY",
        )

        today = self._session_date()
        # Prefer the id the order path wrote back from the ledger, so the book,
        # the ledger and the broker order tag all carry the very same id.
        correlation_id = str(entry_leg.get("correlation_id") or correlation_id)
        side.position = PaperPosition(
            active=True,
            direction=side.side,
            live_leg=position_live_leg,
            symbol=symbol,
            quantity=quantity,
            entry_order_id=str(order_id),
            entry_trade_price=float(fill),
            entry_price_quality=entry_price_quality,
            entry_timestamp=datetime.now(),
            option_security_id=security_id,
            option_exchange_segment=segment,
            option_right=side.side,
            option_strike=strike,
            option_expiry=expiry,
            option_lot_size=lot_size,
            option_opening_side="BUY",
        )
        side.state = BTST_OPEN
        side.entry_fill = float(fill)
        # Stop = a fixed fraction BELOW the real fill (not the 09:20 reference),
        # e.g. fill 90 with stop_pct 0.45 -> stop 49.50.
        side.stop = float(fill) * (1.0 - float(self.config.stop_pct))
        side.opened_session = today
        side.correlation_id = correlation_id
        side.leg_id = f"BTST-{today:%Y%m%d}-{side.side}-{correlation_id}"
        self.entry_submit_count += 1
        self._sides_done_today = self._sides_done_today | {side.side}
        # Durable BEFORE anything else: a crash from here on still finds the leg.
        self._save_book("ENTRY")

        expiry_txt = expiry.isoformat() if isinstance(expiry, date) else "NA"
        self.log.info(
            "ENTRY %s | Side=BUY | OptionSymbol=%s | Strike=%.2f | Expiry=%s | Qty=%s | "
            "Trigger=%.2f | EntryOptPx=%.2f | Stop=%.2f | LegId=%s | PaperRef=%s",
            side.side,
            symbol,
            strike,
            expiry_txt,
            quantity,
            side.trigger,
            fill,
            side.stop,
            side.leg_id,
            order_id,
        )
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": side.side,
                "lots": self.lots,
                "lot_size": lot_size,
                "quantity": quantity,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": symbol,
                        "side": "BUY",
                        "right": side.side,
                        "strike": strike,
                        "entry_price": fill,
                        "entry_price_quality": entry_price_quality,
                    }
                ],
            }
        )
        return True

    # ------------------------------------------------------------------
    # Stops and exits
    # ------------------------------------------------------------------
    def _check_stop(self, side: _BTSTSide) -> bool:
        """Sell an open side whose premium fell to its stop; True if it tried."""

        ltp = self._side_ltp(side)
        if ltp <= 0:
            return False  # no fresh price this poll; decide on the next one
        if ltp > side.stop:
            return False
        self.log.info(
            "BTST %s STOP | %s | ltp=%.2f <= stop %.2f (fill %.2f)",
            side.side,
            side.contract["trading_symbol"],
            ltp,
            side.stop,
            side.entry_fill,
        )
        self._exit_side(side, BTST_LOGIC.EXIT_STOP)
        return True

    def _exit_side(self, side: _BTSTSide, reason: str) -> None:
        """SELL-to-close one side and book its P&L in the right bucket.

        Mirrors the long-strangle `_exit_leg`: a broker order only when the
        side really opened a live leg, and the books stay OPEN when a live
        exit is not broker-confirmed flat, so the next poll retries it. The
        side ends DONE either way once closed: no re-entry the same day.
        """

        closed = side.position
        if side.state != BTST_OPEN or not closed.active:
            return  # already closed (a stop and a timed exit can race): never sell twice
        order_id = self._next_paper_order_id("SELL")
        exit_price, exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.option_exchange_segment,
            closed.option_security_id,
        )
        if exit_price <= 0:
            exit_price = closed.entry_trade_price
            exit_mark_is_fresh = False
            if closed.live_leg is None:
                self.log.warning(
                    "BTST %s exit on %s has NO option price (e.g. an expired contract); "
                    "the paper exit is booked at the ENTRY price %.2f | reason=%s",
                    side.side,
                    closed.symbol,
                    closed.entry_trade_price,
                    reason,
                )

        had_live_leg = closed.live_leg is not None
        if had_live_leg:
            exit_leg = {
                "option_type": closed.option_right,
                "strike": closed.option_strike,
                "expiry": closed.option_expiry,
                "quantity": closed.quantity,
                "dhan_symbol": closed.symbol,
                "role": "C" if side.side == "CE" else "P",
                "live_leg": closed.live_leg,
            }
            order_result = self._place_real_leg("SELL", exit_leg, opens_exposure=False)
            refreshed = exit_leg.get("live_leg")
            if isinstance(refreshed, LiveLegState):
                closed.live_leg = refreshed
        else:
            order_result = self._synthetic_order_result(
                closed.quantity,
                OrderStatus.FILLED,
                "No live leg was open, so no broker exit was submitted.",
                broker_state="PAPER",
            )
        exec_mode = self._exec_mode_tag(order_result, live_legs_open=had_live_leg, is_exit=True)

        if had_live_leg and not (closed.live_leg is not None and closed.live_leg.broker_confirmed_flat):
            self.log.error(
                "LIVE EXIT NOT FLAT | BTST %s | OptionSymbol=%s | Qty=%s | Reason=%s | "
                "side kept OPEN for a quantity-safe retry/reconciliation.",
                side.side,
                closed.symbol,
                closed.quantity,
                reason,
            )
            self.publish_trade_event(
                {
                    "action": "EXIT_FAILED",
                    "mode": exec_mode,
                    "direction": side.side,
                    "reason": reason,
                    "quantity": closed.quantity,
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
        # Today's budget only ever sees legs opened today. A carried leg's P&L
        # is still booked into `realized_pnl` (the Sheet books a trade on its
        # EXIT day) but goes to the carried bucket, which the budget excludes.
        if side.opened_session != self._session_date():
            self._carried_realized_pnl += pnl
        else:
            self._today_legs_realized_pnl += pnl

        expiry_txt = closed.option_expiry.isoformat() if closed.option_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | OptionSymbol=%s | Strike=%.2f | Expiry=%s | Qty=%s | Reason=%s | "
            "EntryOptPx=%.2f | ExitOptPx=%.2f | P&L=%.2f | CumPnL=%.2f | LegId=%s | PaperRef=%s",
            side.side,
            closed.symbol,
            closed.option_strike,
            expiry_txt,
            closed.quantity,
            reason,
            closed.entry_trade_price,
            exit_price,
            pnl,
            self.realized_pnl,
            side.leg_id,
            order_id,
        )
        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": False,
                "direction": side.side,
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
        self._release_side_feed(side)
        side.state = BTST_DONE
        side.position = PaperPosition()
        # The leg is gone: rewrite the book (and drop its carried exposure id).
        self._save_book("EXIT")

    # ------------------------------------------------------------------
    # Overnight carry: the shutdown hooks
    # ------------------------------------------------------------------
    def _carries_on_shutdown(self, reason: str) -> bool:
        """Carry (do not sell) on the reasons in `BTST_CARRY_REASONS` only.

        MAX_LOSS_BREACH and any reason not listed return False, so the base
        shutdown flattens: an unknown reason fails toward selling.
        """

        return str(reason) in BTST_CARRY_REASONS

    def _prepare_carry(self, reason: str) -> bool:
        """Make every open side safe to hold overnight; True only if it is.

        Called by the base shutdown lifecycle before it skips the sell orders.
        Returning False makes that lifecycle flatten instead, so each check
        below fails toward selling:

        1. today's still-armed buy-stops are cancelled (nobody watches them);
        2. an unresolved indeterminate entry (orphan) is swept first, and if
           one remains the legs are NOT carried -- it is not in the book;
        2a. a leg opened BEFORE today whose 09:25/expiry exit is already due
           is sold, never carried a second night (ruling R7); if that sale is
           not confirmed nothing is carried;
        3. a LIVE side must be cleanly, fully open in the ledger (no exit
           half-done), or the book's quantity would not match the broker's;
        4. the book save must succeed.

        Then one `BTST_CARRYING` notice lists the legs and their last marks.
        """

        for side in list(self._sides.values()):
            self._retire_side(side, reason)
        if self._orphan_live_legs:
            self._sweep_orphan_live_legs(force=True)
        if self._orphan_live_legs:
            self.log.error(
                "BTST cannot carry: an indeterminate live entry is still unresolved; flattening instead | reason=%s",
                reason,
            )
            return False
        # Ruling R7: a leg opened BEFORE today is never carried a second night.
        # Once its exit is DUE (09:25 or later, or its expiry reached) and it
        # is still open -- e.g. a feed outage skipped the exit -- it is sold
        # now; a sale that does not confirm refuses the whole carry, so the
        # lifecycle flattens and retries instead of re-carrying it. Before its
        # exit is due (a morning Ctrl+C or restart) it is carried as usual and
        # the next start exits it by the rules.
        today = self._session_date()
        minute = self._now_minute()
        for side in self._all_sides():
            if side.state != BTST_OPEN or not self._is_carried(side, today):
                continue
            exit_reason = self._carried_exit_reason(side, today, minute)
            if not exit_reason:
                continue
            self.log.error(
                "BTST %s leg %s was opened on %s and is still open at %s; selling it "
                "rather than carrying it a second night | reason=%s",
                side.side,
                side.position.symbol,
                side.opened_session,
                reason,
                exit_reason,
            )
            self._exit_side(side, exit_reason)
            if side.state == BTST_OPEN:
                self.log.error(
                    "BTST cannot carry: the sale of %s's older leg %s is not confirmed; flattening instead | reason=%s",
                    side.side,
                    side.position.symbol,
                    reason,
                )
                return False
        open_sides = [side for side in self._all_sides() if side.state == BTST_OPEN]
        for side in open_sides:
            live_leg = side.position.live_leg
            if live_leg is None:
                continue
            state = self.store.execution_ledger.get(live_leg.exposure_id)
            if not state.entry_complete:
                self.log.error(
                    "BTST cannot carry %s (%s): its live leg is not cleanly open "
                    "(an exit may be part-filled); flattening instead | reason=%s",
                    side.side,
                    side.position.symbol,
                    reason,
                )
                return False
        if not self._save_book(f"CARRY:{reason}"):
            return False

        legs = []
        for side in open_sides:
            position = side.position
            # A pure cached read for the alert: no broker call at shutdown.
            mark = self.store.get_ltp_by_secid(
                str(position.option_exchange_segment),
                int(position.option_security_id),
                fallback=0.0,
            )
            legs.append(
                {
                    "symbol": position.symbol,
                    "side": "BUY",
                    "right": side.side,
                    "quantity": position.quantity,
                    "entry_price": side.entry_fill,
                    "stop": side.stop,
                    "mark": mark,
                    "leg_id": side.leg_id,
                    "mode": "LIVE" if position.live_leg is not None else "PAPER",
                }
            )
        if not legs:
            self.log.info("BTST stopped with nothing open to carry | reason=%s", reason)
            return True
        self.log.warning(
            "BTST CARRYING %d leg(s) overnight | reason=%s | %s",
            len(legs),
            reason,
            "; ".join(
                f"{leg['symbol']} x{leg['quantity']} fill={leg['entry_price']:.2f} "
                f"stop={leg['stop']:.2f} mark={leg['mark']:.2f}"
                for leg in legs
            ),
        )
        self._publish_btst_notice(
            {
                "action": "BTST_CARRYING",
                "reason": reason,
                "leg_count": len(legs),
                "direction": f"Carrying {len(legs)} leg(s) overnight ({reason})",
                "legs": legs,
            }
        )
        return True

    # ------------------------------------------------------------------
    # Overnight book writes
    # ------------------------------------------------------------------
    def _carried_leg_record(self, side: _BTSTSide) -> CarriedLeg:
        """The overnight-book record of one OPEN side.

        A LIVE leg is written under the broker's own symbol (what the account
        audit and the reconciliation compare); a paper leg under the
        instrument master's trading symbol. Raises if a field is unusable,
        which the caller treats as a failed save.
        """

        position = side.position
        live_leg = position.live_leg
        expiry = position.option_expiry
        if isinstance(expiry, datetime):
            expiry = expiry.date()
        if not isinstance(expiry, date) or side.opened_session is None:
            raise ValueError(f"BTST {side.side} leg has no usable expiry/entry date")
        entry_time = position.entry_timestamp.isoformat() if position.entry_timestamp else ""
        return CarriedLeg(
            leg_id=side.leg_id,
            side=side.side,
            mode="LIVE" if live_leg is not None else "PAPER",
            broker=str(LIVE_BROKER),
            broker_symbol=str(live_leg.spec.symbol if live_leg is not None else position.symbol),
            security_id=int(position.option_security_id),
            exchange_segment=str(position.option_exchange_segment),
            expiry=expiry,
            strike=round(float(position.option_strike)),
            quantity=int(position.quantity),
            product="NRML",
            entry_fill=float(side.entry_fill),
            entry_session=side.opened_session,
            entry_time=entry_time,
            stop=float(side.stop),
            correlation_id=str(side.correlation_id),
            role="C" if side.side == "CE" else "P",
            owner_id=str(self._execution_owner_id),
        )

    def _save_book(self, reason: str) -> bool:
        """Durably rewrite the whole book; True when the save succeeded.

        Writes every OPEN side (today's and carried), the preserved legs this
        session does not manage, and the day record. Then it updates this
        worker's share of `store.carried_exposure_ids`:

        * on success: exactly the LIVE legs now in the book;
        * on failure: only ids that were ALREADY covered by an earlier
          successful save and are still open -- a new leg never joins the set
          until a save that holds it succeeds, and an exited leg always leaves.

        The set is replaced with a new object, never mutated, because other
        threads read it. A failure is loud: an ERROR log and an alert.
        """

        if not self._book_restore_ran:
            # Safety net: a save BEFORE any restore (startup never called
            # `restore_carried_legs`) must not drop yesterday's legs from the
            # active book. Keep every leg the file holds, untouched and
            # unmanaged; an unreadable file is archived by the save itself.
            self._book_restore_ran = True
            existing = load_overnight_book(self._book.path, previous_session=date.min)
            if existing.legs:
                self._preserved_legs = (*self._preserved_legs, *existing.legs)
                self.log.error(
                    "BTST overnight book was never restored this session; keeping its %d "
                    "leg(s) in the book UNMANAGED. Check them by hand: %s",
                    len(existing.legs),
                    ", ".join(f"{leg.leg_id} {leg.broker_symbol}" for leg in existing.legs),
                )
                self._publish_btst_notice(
                    {
                        "action": "BTST_LEGS_UNMANAGED",
                        "leg_count": len(existing.legs),
                        "direction": (
                            "Overnight book was never restored; these legs are kept in the "
                            "book but NOT managed (no stop, no 09:25 exit): "
                            + ", ".join(f"{leg.leg_id} {leg.broker_symbol}" for leg in existing.legs)
                        ),
                        "legs": [
                            {
                                "symbol": leg.broker_symbol,
                                "side": "BUY",
                                "right": leg.side,
                                "quantity": leg.quantity,
                                "leg_id": leg.leg_id,
                                "mode": leg.mode,
                            }
                            for leg in existing.legs
                        ],
                    }
                )
        open_sides = [side for side in self._all_sides() if side.state == BTST_OPEN]
        day = DayRecord(
            session=self._session_date(),
            sides_done=tuple(sorted(self._sides_done_today)),
            today_realized_pnl=float(self._today_legs_realized_pnl),
            carried_realized_pnl=float(self._carried_realized_pnl),
        )
        try:
            legs = [self._carried_leg_record(side) for side in open_sides]
            self._book.save([*legs, *self._preserved_legs], day=day)
            saved = True
        except Exception as exc:  # noqa: BLE001 - a failed save is reported, never fatal
            saved = False
            self.log.error(
                "BTST OVERNIGHT BOOK SAVE FAILED (%s) at %s: %s. Open legs are NOT "
                "safely recorded; a carry will sell them instead.",
                reason,
                self._book.path,
                exc,
            )
            self._publish_btst_notice(
                {
                    "action": "BTST_BOOK_SAVE_FAILED",
                    "reason": reason,
                    "direction": f"Overnight book save failed ({reason}); open legs not recorded.",
                }
            )
        live_ids = frozenset(
            side.position.live_leg.exposure_id for side in open_sides if side.position.live_leg is not None
        )
        # `&` on failure keeps only ids that are BOTH already covered by an
        # earlier good save AND still open: a failed save can shrink the set
        # but never add to it.
        mine = live_ids if saved else (self._my_carried_ids & live_ids)
        # The store's set is shared with other workers: take out only OUR old
        # share, then add our new one, so we never erase theirs.
        others = set(self.store.carried_exposure_ids) - set(self._my_carried_ids)
        self.store.carried_exposure_ids = others | set(mine)
        self._my_carried_ids = frozenset(mine)
        if self.live_trading:
            self._refresh_declared_legs(open_sides, saved)
        return saved

    def _refresh_declared_legs(self, open_sides: Sequence[_BTSTSide], saved: bool) -> None:
        """Keep the account audit's BTST excusal equal to what BTST holds NOW.

        `store.overnight_declared_legs` starts as yesterday's book (set by the
        startup gate). Without this refresh a leg BTST opened TODAY would look
        like unknown exposure to the nightly advisory and to a resume after a
        freeze, and a carried leg sold at 09:25 would stay excused all day.

        Same rules as `store.carried_exposure_ids`, so the two never disagree:

        * on a successful save: exactly the LIVE legs BTST manages and has
          just written to the book, as {(broker symbol, "NRML"): quantity};
        * on a failed save: only entries that were ALREADY excused and are
          still held at that exact quantity -- a new leg is never excused
          without a durable record, and a sold leg always leaves.

        Legs kept in the book but NOT managed (a failed adoption) are never
        excused here: they need a human, so the audit must keep seeing them.
        Two legs on one contract are not excused either (as at startup).
        The dict is always REPLACED, never mutated: other threads read it.

        `store.declared_carried_symbols` (the order path's collision guard)
        only ever GAINS these symbols here; the next account audit rebuilds
        it from the full excusal, groups-file legs included.
        """

        held: dict[tuple[str, str], int] = {}
        counts: dict[str, int] = {}
        for side in open_sides:
            live_leg = side.position.live_leg
            if live_leg is None:
                continue
            symbol = str(live_leg.spec.symbol)
            counts[symbol] = counts.get(symbol, 0) + 1
            held[(symbol, "NRML")] = int(side.position.quantity)
        # Drop any symbol held by two legs: one dict key would hide one of them,
        # and an excusal must match the broker's single netted row exactly.
        held = {key: quantity for key, quantity in held.items() if counts[key[0]] == 1}
        if saved:
            declared = held
        else:
            previous = dict(self.store.overnight_declared_legs)
            declared = {key: quantity for key, quantity in previous.items() if held.get(key) == quantity}
        # Under the store's lock: the account audit rebuilds the symbol set on
        # another thread, and an unlocked read-then-write here could overwrite
        # (and so lose) a groups-file symbol that audit had just added.
        with self.store.declared_symbols_lock:
            self.store.overnight_declared_legs = declared
            self.store.declared_carried_symbols = frozenset(
                {*self.store.declared_carried_symbols, *(symbol for symbol, _product in declared)}
            )

    # ------------------------------------------------------------------
    # Next-morning restore (called once at startup, before the thread runs)
    # ------------------------------------------------------------------
    def restore_carried_legs(
        self,
        load: BookLoad,
        *,
        live_confirmed: Mapping[str, int] | None,
    ) -> int:
        """Rebuild the book's legs as OPEN sides; returns how many were restored.

        PAPER legs are trusted from the file. A LIVE leg is restored only when
        ``live_confirmed`` -- the broker's own {broker symbol: signed quantity}
        for NRML positions -- holds its symbol at EXACTLY its quantity and it
        was written for this `LIVE_BROKER`; it is then adopted into the
        execution ledger so the normal exit path can close it. Otherwise:

        * ``live_confirmed is None`` (BTST is not live this session), another
          broker's leg, a quantity mismatch, or a failed adoption: the leg is
          NOT managed but is kept in the book untouched, with an ERROR log --
          it needs a human, and forgetting it would hide a real position;
        * the broker no longer holds the symbol at all: it was closed outside
          the runner; it is dropped from the book with an alert (its P&L is
          unknown here).

        A leg opened TODAY (a restart mid-session) goes back into today's
        slot, so the max loss still counts it; older legs are carried legs.
        The day record (if it is today's) restores the sides already traded
        and both P&L buckets. The book is then re-saved, which is also what
        lets an adopted LIVE leg join `store.carried_exposure_ids`. One
        `BTST_RESTORED` notice reports the outcome (none for an empty book).

        Startup must call this on EVERY run in which BTST runs -- with
        ``live_confirmed=None`` when BTST is paper -- before the thread starts.
        It runs ONCE per process: a second call (or one after `_save_book`'s
        safety net already kept the file's legs) changes nothing and returns 0,
        because restoring the same legs twice would manage one position twice.

        One leg that cannot be rebuilt, subscribed or adopted is kept in the
        book unmanaged (with an ERROR and a mention in the notice); the other
        legs are still restored.
        """

        if self._book_restore_ran:
            self.log.error(
                "BTST restore_carried_legs called again; ignored. The overnight book is restored once per process."
            )
            # Never silent: a premature first call (or the save safety net)
            # may have left book legs unmanaged, and this call changes nothing.
            self._publish_btst_notice(
                {
                    "action": "BTST_RESTORED",
                    "leg_count": 0,
                    "direction": (
                        "Overnight book restore requested a second time and ignored; check the carried legs by hand."
                    ),
                }
            )
            return 0
        today = self._session_date()
        self._book_restore_ran = True
        if not load.readable:
            self.log.error(
                "BTST overnight book is UNREADABLE; nothing restored. Any carried leg "
                "must be checked and closed by hand."
            )
            self._publish_btst_notice(
                {
                    "action": "BTST_RESTORED",
                    "leg_count": 0,
                    "direction": "Overnight book unreadable: nothing restored; check carried legs by hand.",
                }
            )
            return 0
        day = load.day
        if day is not None and day.session == today:
            # sides_done can only ADD sides (tighten). Deleting it, or the whole
            # "day" key, by hand re-arms a side that already traded: an operator
            # action the code cannot detect.
            self._sides_done_today = self._sides_done_today | frozenset(day.sides_done)
            # Recorded separately so they can only tighten the budget.
            self._restored_today_pnl = float(day.today_realized_pnl)
            self._restored_carried_pnl = float(day.carried_realized_pnl)
            self._today_legs_realized_pnl += self._restored_today_pnl
            self._carried_realized_pnl += self._restored_carried_pnl

        todays = dict(self._sides)
        carried = list(self._carried_sides)
        preserved: list[CarriedLeg] = []
        closed_outside: list[CarriedLeg] = []
        restored: list[_BTSTSide] = []
        for leg in load.legs:
            # ">=" (not "==") so a leg dated in the future by a clock skew is
            # still treated as today's: it must count against today's max loss.
            is_todays = leg.entry_session >= today
            if is_todays and leg.side in todays:
                # Two of today's legs on one side cannot both be managed (one
                # slot per side). Never turn it into a "carried" leg: it would
                # get no 09:25 exit and escape today's max loss.
                preserved.append(leg)
                self.log.error(
                    "BTST leg %s (%s) opened today but today's %s slot is already "
                    "taken; NOT restored, kept in the book for a manual check.",
                    leg.leg_id,
                    leg.broker_symbol,
                    leg.side,
                )
                continue
            if leg.mode == "LIVE":
                problem = ""
                if leg.broker != str(LIVE_BROKER):
                    problem = f"written for broker {leg.broker}, not {LIVE_BROKER}"
                elif live_confirmed is None:
                    problem = "BTST is not live this session, so the broker was not asked"
                elif leg.broker_symbol not in live_confirmed:
                    closed_outside.append(leg)
                    self.log.error(
                        "BTST carried LIVE leg %s (%s) is no longer held at the broker: "
                        "closed outside the runner; removed from the book (P&L unknown).",
                        leg.leg_id,
                        leg.broker_symbol,
                    )
                    continue
                elif int(live_confirmed[leg.broker_symbol]) != leg.quantity:
                    problem = f"broker holds {live_confirmed[leg.broker_symbol]}, the book says {leg.quantity}"
                if problem:
                    preserved.append(leg)
                    self.log.error(
                        "BTST carried LIVE leg %s (%s x%s) NOT restored (%s); kept in the book for a manual check.",
                        leg.leg_id,
                        leg.broker_symbol,
                        leg.quantity,
                        problem,
                    )
                    continue
            side = self._restore_one_leg(leg)
            if side is None:
                preserved.append(leg)  # `_restore_one_leg` already logged why
                continue
            if is_todays:
                todays[leg.side] = side
                self._sides_done_today = self._sides_done_today | {leg.side}
            else:
                carried.append(side)
            restored.append(side)
            self.log.warning(
                "BTST RESTORED %s leg %s | %s x%s | fill=%.2f stop=%.2f | entered %s",
                leg.mode,
                leg.leg_id,
                leg.broker_symbol,
                leg.quantity,
                leg.entry_fill,
                leg.stop,
                leg.entry_session,
            )
        # Whole new objects: reporting threads may already be reading these.
        self._sides = todays
        self._carried_sides = carried
        self._preserved_legs = tuple(preserved)
        self._save_book("RESTORE")

        # PAPER legs the loader dropped as stale (older than the previous
        # weekday -- there is no holiday calendar, so this can be one day early).
        stale_dropped = sum(
            int(note[len(NOTE_STALE_PAPER_PREFIX) :])
            for note in load.notes
            if note.startswith(NOTE_STALE_PAPER_PREFIX) and note[len(NOTE_STALE_PAPER_PREFIX) :].isdigit()
        )
        if not (restored or closed_outside or preserved or stale_dropped):
            return 0  # an empty book: nothing to tell the operator
        detail = f"Restored {len(restored)} carried leg(s)"
        if stale_dropped:
            detail += f"; {stale_dropped} stale PAPER leg(s) dropped"
        if closed_outside:
            detail += "; closed outside the runner (removed): " + ", ".join(
                f"{leg.leg_id} {leg.broker_symbol}" for leg in closed_outside
            )
        if preserved:
            detail += "; NOT restored, check by hand: " + ", ".join(
                f"{leg.leg_id} {leg.broker_symbol}" for leg in preserved
            )
        self._publish_btst_notice(
            {
                "action": "BTST_RESTORED",
                "leg_count": len(restored),
                "direction": detail,
                "legs": [
                    {
                        "symbol": side.position.symbol,
                        "side": "BUY",
                        "right": side.side,
                        "quantity": side.position.quantity,
                        "entry_price": side.entry_fill,
                        "stop": side.stop,
                        "leg_id": side.leg_id,
                    }
                    for side in restored
                ],
            }
        )
        return len(restored)

    def unmanaged_live_legs(self) -> tuple[CarriedLeg, ...]:
        """Book LIVE legs for this `LIVE_BROKER` that this session does NOT manage.

        They are real broker positions with no stop and no 09:25 exit here.
        """

        return tuple(leg for leg in self._preserved_legs if leg.mode == "LIVE" and leg.broker == str(LIVE_BROKER))

    def load_startup_book(self) -> BookLoad:
        """Read this worker's overnight book for today's startup.

        Stale PAPER legs (older than the previous weekday) are dropped by the
        loader; LIVE legs never are. An unreadable file comes back with
        ``readable=False`` and is left on disk for a human.
        """

        load = load_overnight_book(self._book.path, previous_session=_btst_previous_session(self._session_date()))
        if load.notes:
            self.log.warning("BTST overnight book loaded with notes: %s", ", ".join(load.notes))
        return load

    def _restore_one_leg(self, leg: CarriedLeg) -> _BTSTSide | None:
        """Rebuild, subscribe and (LIVE) adopt one checked book leg.

        Returns the OPEN side, or None after an ERROR log when any step
        raised: the caller then keeps the leg in the book unmanaged. The
        ledger adoption runs LAST, so a failure can never leave an adopted
        ledger leg that no side manages; a feed subscription taken before a
        failed adoption is released again.
        """

        subscribed = False
        try:
            side = self._side_from_carried_leg(leg, None)
            self.store.register_option_subscription(
                OptionSubscription(
                    security_id=int(leg.security_id),
                    exchange_segment=str(leg.exchange_segment),
                    trading_symbol=str(leg.broker_symbol),
                    right=leg.side,
                    strike=float(leg.strike),
                    expiry=leg.expiry,
                ),
                owner_id=self._execution_owner_id,
            )
            subscribed = True
            if leg.mode == "LIVE":
                side.position.live_leg = self.store.execution_ledger.adopt_carried(
                    LegSpec(
                        strategy=self.strategy_name,
                        correlation_id=leg.correlation_id,
                        role=leg.role,
                        underlying=UNDERLYING,
                        symbol=leg.broker_symbol,
                        option_type=leg.side,
                        strike=float(leg.strike),
                        expiry=leg.expiry,
                        opening_side="BUY",
                        target_quantity=leg.quantity,
                        owner_id=self._execution_owner_id,
                    ),
                    leg.quantity,
                )
        except Exception as exc:  # noqa: BLE001 - one bad leg must not stop the rest
            if subscribed:
                try:
                    self.store.unregister_option_subscription(
                        str(leg.exchange_segment),
                        int(leg.security_id),
                        owner_id=self._execution_owner_id,
                    )
                except Exception:  # noqa: BLE001 - best effort; the leg is kept anyway
                    self.log.debug("BTST could not release the feed for %s.", leg.leg_id)
            self.log.error(
                "BTST %s leg %s (%s x%s) NOT restored (%s: %s); kept in the book for a manual check.",
                leg.mode,
                leg.leg_id,
                leg.broker_symbol,
                leg.quantity,
                type(exc).__name__,
                exc,
            )
            return None
        return side

    def _side_from_carried_leg(self, leg: CarriedLeg, live_state: LiveLegState | None) -> _BTSTSide:
        """An OPEN side rebuilt from one book record.

        The entry price is the BOOK's `entry_fill`: an adopted ledger leg knows
        no entry price (it was filled in an earlier process), so P&L must come
        from the book.
        """

        contract = {
            "security_id": int(leg.security_id),
            "exchange_segment": str(leg.exchange_segment),
            "trading_symbol": str(leg.broker_symbol),
            "strike": float(leg.strike),
            "expiry_date": leg.expiry,
            "lot_size": 0,  # not in the book; the quantity below is authoritative
        }
        position = PaperPosition(
            active=True,
            direction=leg.side,
            live_leg=live_state,
            symbol=str(leg.broker_symbol),
            quantity=abs(int(leg.quantity)),
            entry_order_id=leg.leg_id,
            entry_trade_price=float(leg.entry_fill),
            entry_price_quality="OVERNIGHT_BOOK",
            entry_timestamp=_parse_naive_timestamp(leg.entry_time),
            option_security_id=int(leg.security_id),
            option_exchange_segment=str(leg.exchange_segment),
            option_right=leg.side,
            option_strike=float(leg.strike),
            option_expiry=leg.expiry,
            option_lot_size=0,
            option_opening_side="BUY",
        )
        return _BTSTSide(
            side=leg.side,
            contract=contract,
            trigger=0.0,
            ref_price=0.0,
            state=BTST_OPEN,
            entry_fill=float(leg.entry_fill),
            stop=float(leg.stop),
            opened_session=leg.entry_session,
            position=position,
            leg_id=leg.leg_id,
            correlation_id=leg.correlation_id,
        )

    # ------------------------------------------------------------------
    # BTST notices (off the trade books)
    # ------------------------------------------------------------------
    def _publish_btst_notice(self, event: dict) -> None:
        """Alert the operator WITHOUT touching the trade books.

        Like the ADR-0021 live-toggle alerts, a notice skips
        `publish_trade_event`: it must not enter the session-state trade list
        or this worker's PAPER/LIVE/MIXED provenance. It does reach the
        Telegram queue and the dashboard sink (where it is a NOTICE_ACTION).
        A notice raised before either is attached (a restore at startup) waits
        and is sent at the first poll.
        """

        event.setdefault("strategy", self.strategy_name)
        event.setdefault("mode", "LIVE" if self.live_trading else "PAPER")
        event.setdefault("ts", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self._pending_notices.append(event)
        self._flush_btst_notices()

    def wait_for_next_poll(self) -> None:
        """Send any buffered notices, then wait for the next poll as usual.

        Every pass of the base loop -- including the pre-open wait before
        09:15 -- goes through here, so an alert raised by the startup restore
        (e.g. "legs NOT restored, check by hand") reaches the operator as soon
        as the notifier is attached, not only once trading starts at 09:15.
        """

        self._flush_btst_notices()
        super().wait_for_next_poll()

    def _flush_btst_notices(self) -> None:
        """Hand any waiting notices to the notifier queue and dashboard sink."""

        if not self._pending_notices:
            return
        event_queue = getattr(self, "trade_event_queue", None)
        sink = getattr(self, "dashboard_event_sink", None)
        if event_queue is None and sink is None:
            return
        # Swap in a fresh list first so a notice published while we are
        # sending below is queued for the next flush, not lost or sent twice.
        pending, self._pending_notices = self._pending_notices, []
        for event in pending:
            if sink is not None:
                with contextlib.suppress(Exception):
                    sink.record(event)
            if event_queue is not None:
                _put_runner_alert(event_queue, event, f"the {event.get('action')} notice")


# =============================================================================
# SUPERTREND BULLISH WORKER (3-min, hedged PE spread)
# =============================================================================

# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
