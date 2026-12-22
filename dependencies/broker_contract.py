"""Broker-neutral execution results shared by every live-order adapter.

An acknowledgement is not a fill.  The small types in this module make that
distinction explicit so callers cannot accidentally treat a truthy broker reply
as proof that the requested quantity traded.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# Broker helpers can run both as repo modules (``dependencies.broker_contract``)
# and as standalone scripts that import ``broker_contract`` after adding the
# dependencies directory to ``sys.path``.  Point both names at this one module so
# ``isinstance(OrderResult)`` remains reliable at the live-order boundary.
sys.modules.setdefault("broker_contract", sys.modules[__name__])
sys.modules.setdefault("dependencies.broker_contract", sys.modules[__name__])

try:
    from dependencies.secret_redaction import redact_text
except ModuleNotFoundError as exc:
    if exc.name != "dependencies":
        raise
    # A standalone script may have only THIS folder on its import path. The name
    # ``dependencies.<module>`` needs the folder above it, the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dependencies.secret_redaction import redact_text


class OrderStatus(Enum):
    """The only four normalized outcomes exposed to trading code."""

    REJECTED = "REJECTED"
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class OrderResult:
    """Immutable normalized result for one broker order.

    Quantity fields are deliberately redundant.  Verifying the relationship at
    construction time catches malformed broker payloads before they can reach a
    live-money decision boundary.
    """

    order_id: str
    requested_quantity: int
    filled_quantity: int
    remaining_quantity: int
    status: OrderStatus
    broker_state: str
    reason: str
    # Volume-weighted price the broker actually traded at, or 0.0 when the broker
    # did not report one.  0.0 means UNKNOWN, never "free": callers must treat it
    # as absent and fall back to their own mark.  It exists because a live fill's
    # true cost is the broker's price, not whatever the local LTP cache happened
    # to hold -- on 2026-07-30 a stale cached LTP recorded an entry at 112.55
    # against a real fill of 125.00, turning a Rs.760 loss into a Rs.4,095
    # "profit" in the journal.
    average_fill_price: float = 0.0

    def __post_init__(self) -> None:
        """Reject impossible or internally inconsistent quantity snapshots, and clean the reason.

        ``reason`` often quotes a broker's error text, and it travels far: to the
        log, a Telegram alert, the dashboard and the saved session state.  Cleaning
        it here covers all of them, for every broker, including one added later.
        """

        # The class is frozen, so a normal assignment is refused; this is the
        # documented way to adjust a field while the object is being built.
        object.__setattr__(self, "reason", redact_text(self.reason))
        if isinstance(self.average_fill_price, bool) or not isinstance(
            self.average_fill_price, (int, float)
        ):
            raise ValueError("average_fill_price must be a number")
        if not math.isfinite(self.average_fill_price) or self.average_fill_price < 0:
            raise ValueError("average_fill_price must be finite and non-negative")

        quantities = {
            "requested_quantity": self.requested_quantity,
            "filled_quantity": self.filled_quantity,
            "remaining_quantity": self.remaining_quantity,
        }
        for name, value in quantities.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.filled_quantity > self.requested_quantity:
            raise ValueError("filled_quantity cannot exceed requested_quantity")
        expected_remaining = self.requested_quantity - self.filled_quantity
        if self.remaining_quantity != expected_remaining:
            raise ValueError(
                "remaining_quantity must equal requested_quantity - filled_quantity"
            )
        if not isinstance(self.status, OrderStatus):
            raise ValueError("status must be an OrderStatus value")
        if self.status is OrderStatus.FILLED and (
            self.requested_quantity <= 0
            or self.filled_quantity != self.requested_quantity
        ):
            raise ValueError("FILLED status requires the complete requested quantity")
        if self.status is OrderStatus.REJECTED and self.filled_quantity != 0:
            raise ValueError("REJECTED status requires a zero filled quantity")
        if self.status is OrderStatus.PARTIAL and not (
            0 < self.filled_quantity < self.requested_quantity
        ):
            raise ValueError("PARTIAL status requires a non-zero incomplete fill")


_FILLED_STATES = frozenset({"COMPLETE", "COMPLETED", "FILLED", "TRADED", "EXECUTED"})
_REJECTED_STATES = frozenset(
    {"REJECTED", "CANCELLED", "CANCELED", "CANCEL", "LAPSED"}
)
_PARTIAL_STATES = frozenset(
    {"PARTIAL", "PARTIALLY FILLED", "PARTIALLY_FILLED", "PARTIALLY-FILLED"}
)

# Every broker label that means "this order can never fill any further".  The
# adapters' fill-confirmation loops poll until they see one of these (or their
# timeout expires): anything else -- "OPEN", "PENDING", Kotak's "VALIDATION
# PENDING" / "PUT ORDER REQ RECEIVED", or an unrecognized label -- is a
# TRANSIENT state that a healthy order passes through on its way to COMPLETE,
# so returning early on it would report a half-finished snapshot as the final
# outcome.  This is deliberately the same terminality rule the execution
# ledger applies when it decides whether a PARTIAL fill is final.
TERMINAL_BROKER_STATES = _FILLED_STATES | _REJECTED_STATES


def exact_int(value: Any) -> int | None:
    """Parse a broker quantity only when it is a finite whole number.

    Deliberately SIGNED, unlike ``_non_negative_int`` below: a position's net
    quantity is legitimately negative when the account is short, so rejecting
    negatives here would read a real short position as unparseable. Keep the
    two separate -- the non-negative variant guards order quantities, where a
    negative genuinely is nonsense.

    Hoisted from the four broker adapters on 2026-09-02, where it was
    byte-identical in all four (verified by digest before the move).
    """

    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _non_negative_int(value: Any) -> int | None:
    """Return an exact non-negative integer, never a rounded quantity."""

    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        return None
    return int(numeric)


def _non_negative_price(value: Any) -> float:
    """Return a usable traded price, or 0.0 meaning "the broker reported none".

    Deliberately lenient: an unparsable or absent price is not an error, it just
    means the caller must fall back to its own mark.  Only a finite, strictly
    positive number counts as a real price.
    """

    if isinstance(value, bool):
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric) or numeric <= 0:
        return 0.0
    return numeric


def normalize_order_result(
    *,
    order_id: object,
    requested_quantity: object,
    filled_quantity: object,
    broker_state: object,
    reason: object = "",
    average_fill_price: object = 0.0,
) -> OrderResult:
    """Normalize broker evidence without guessing that ambiguity is rejection.

    A positive filled quantity always wins over a broker's rejection label because
    it proves exposure exists.  Conversely, a full requested quantity is called
    ``FILLED`` only when the broker also reports a recognized terminal fill state.

    Decision table (checked top to bottom; first match wins):

    ======================================  =========  ==========================
    evidence                                status     why
    ======================================  =========  ==========================
    malformed/negative/fractional counts    UNKNOWN    numbers cannot be trusted,
                                                       so neither can "zero fill"
    0 < filled < requested                  PARTIAL    real exposure exists, and
                                                       the count proves how much
    partial label, no usable fill count     UNKNOWN    "partial" admits exposure
                                                       but not its size
    filled == requested AND terminal fill   FILLED     count and label agree the
    label (COMPLETE/TRADED/...)                        whole order traded
    filled == 0 AND terminal reject label   REJECTED   the only combination that
    (REJECTED/CANCELLED/...)                           PROVES nothing traded
    anything else                           UNKNOWN    e.g. full count while the
                                                       order still shows OPEN
    ======================================  =========  ==========================

    The asymmetry is deliberate: a fill count beats a rejection label (a
    cancelled order can still have partially filled first), but a fill count
    alone never earns ``FILLED`` without a terminal label to confirm it.
    """

    requested = _non_negative_int(requested_quantity)
    filled = _non_negative_int(filled_quantity)
    malformed_parts: list[str] = []
    if requested is None:
        malformed_parts.append("requested quantity is malformed")
        requested = 0
    if filled is None or filled > requested:
        malformed_parts.append("filled quantity is malformed or exceeds requested quantity")
        filled = 0

    state = str(broker_state or "").strip().upper()
    reason_text = str(reason or "").strip()
    if malformed_parts:
        status = OrderStatus.UNKNOWN
        detail = "; ".join(malformed_parts)
        reason_text = f"Malformed broker quantity: {detail}. {reason_text}".strip()
    elif 0 < filled < requested:
        status = OrderStatus.PARTIAL
    elif state in _PARTIAL_STATES:
        # A partial label with no usable fill count still proves the state is
        # ambiguous, not that zero units traded.
        status = OrderStatus.PARTIAL if filled > 0 else OrderStatus.UNKNOWN
    elif requested > 0 and filled == requested and state in _FILLED_STATES:
        status = OrderStatus.FILLED
    elif filled == 0 and state in _REJECTED_STATES:
        status = OrderStatus.REJECTED
    else:
        status = OrderStatus.UNKNOWN

    if not reason_text:
        reason_text = {
            OrderStatus.FILLED: "Broker confirmed the requested quantity filled.",
            OrderStatus.PARTIAL: "Broker reported a non-zero partial fill.",
            OrderStatus.REJECTED: "Broker confirmed zero fill and a terminal rejection.",
            OrderStatus.UNKNOWN: "Broker response did not prove a terminal order outcome.",
        }[status]

    return OrderResult(
        order_id=str(order_id or "").strip(),
        requested_quantity=requested,
        filled_quantity=filled,
        remaining_quantity=requested - filled,
        status=status,
        broker_state=state,
        reason=reason_text,
        # A price only means something alongside a fill; a rejected order that
        # somehow carries one must not hand callers a price to trade off.
        average_fill_price=(
            _non_negative_price(average_fill_price) if filled > 0 else 0.0
        ),
    )


@dataclass(frozen=True, slots=True)
class OpenOrder:
    """One broker order that may still change the account's exposure."""

    order_id: str
    symbol: str
    side: str
    requested_quantity: int
    filled_quantity: int
    remaining_quantity: int
    broker_state: str

    def __post_init__(self) -> None:
        """Apply the same quantity invariants used by :class:`OrderResult`."""

        OrderResult(
            order_id=self.order_id,
            requested_quantity=self.requested_quantity,
            filled_quantity=self.filled_quantity,
            remaining_quantity=self.remaining_quantity,
            status=OrderStatus.UNKNOWN,
            broker_state=self.broker_state,
            reason="Open-order snapshot",
        )


@dataclass(frozen=True, slots=True)
class OpenPosition:
    """One non-flat broker position returned by a reconciliation query."""

    symbol: str
    quantity: int
    product_type: str
    broker_state: str = "OPEN"

    def __post_init__(self) -> None:
        """Refuse a quantity that is not a whole number (True/False would otherwise pass as 1/0)."""
        if isinstance(self.quantity, bool) or not isinstance(self.quantity, int):
            raise ValueError("quantity must be an integer")


@dataclass(frozen=True, slots=True)
class PositionDetail:
    """One non-flat position with the detail a P&L monitor needs.

    ``OpenPosition`` above answers only "is the account flat?", so it carries no
    price or contract identity.  The position-group monitor needs both: an
    average price to pre-fill a leg's entry price, and the option's
    (underlying, expiry, strike, right) to find the same contract in Dhan's feed.
    The identity fields are empty when the broker's instrument master did not
    list the symbol -- the monitor then refuses to watch that leg rather than
    guess.  ``average_price`` 0.0 means "the broker reported none", exactly like
    ``OrderResult.average_fill_price``; Zerodha reports 0 for some carried-forward
    rows, which is why the operator, not the broker, owns a leg's entry price.
    """

    symbol: str
    exchange: str
    product_type: str
    quantity: int
    average_price: float = 0.0
    underlying: str = ""
    expiry: date | None = None
    strike: float | None = None
    right: str = ""

    def __post_init__(self) -> None:
        """Refuse a row that could mislead the P&L monitor.

        The quantity must be a non-zero whole number, the average price a real number that is not
        negative (0.0 means "not reported"), and ``right`` CE, PE or empty.
        """
        if isinstance(self.quantity, bool) or not isinstance(self.quantity, int):
            raise ValueError("quantity must be an integer")
        if self.quantity == 0:
            raise ValueError("a PositionDetail is never flat; skip zero-quantity rows")
        if (
            isinstance(self.average_price, bool)
            or not isinstance(self.average_price, (int, float))
            or not math.isfinite(self.average_price)
            or self.average_price < 0
        ):
            raise ValueError("average_price must be finite and non-negative")
        if self.right not in {"", "CE", "PE"}:
            raise ValueError("right must be CE, PE or empty")


@dataclass(frozen=True, slots=True)
class BrokerQueryResult[QueryItem]:
    """Typed list-query result that distinguishes empty from indeterminate."""

    items: tuple[QueryItem, ...]
    is_indeterminate: bool
    reason: str = ""
    broker_state: str = ""

    def __post_init__(self) -> None:
        """Clean ``reason``, for the same purpose as in :class:`OrderResult`."""

        object.__setattr__(self, "reason", redact_text(self.reason))

    @classmethod
    def success(cls, items: Iterable[QueryItem]) -> BrokerQueryResult[QueryItem]:
        """Build a successful result; an empty tuple now genuinely means flat."""

        return cls(items=tuple(items), is_indeterminate=False)

    @classmethod
    def indeterminate(
        cls,
        reason: str,
        *,
        broker_state: str = "UNKNOWN",
    ) -> BrokerQueryResult[QueryItem]:
        """Build a failed/ambiguous result that cannot look like an empty book."""

        return cls(
            items=(),
            is_indeterminate=True,
            reason=str(reason).strip() or "Broker query outcome is indeterminate.",
            broker_state=str(broker_state).strip(),
        )


@runtime_checkable
class ExecutionClient(Protocol):
    """Common broker surface used by the runner and future reconciliation."""

    is_logged_in: bool

    def ensure_logged_in(self) -> bool:
        """Log in if needed; return True only when a usable session exists."""
        ...

    def preload_scrip_master(self) -> bool:
        """Log in and load the broker's contract list before trading starts.

        The first real order then does not have to wait for a large download. Returns False if
        either step failed.
        """
        ...

    def resolve_option_symbol(
        self,
        underlying: str,
        expiry: Any,
        option_type: str,
        strike: float,
    ) -> str:
        """Return the broker's own name for one option contract, or "" if it is not found.

        Every broker spells the same contract differently, so a symbol from one broker must never be
        sent to another.
        """
        ...

    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        exchange_segment: str,
        product_type: str,
        *,
        order_tag: str = "",
    ) -> OrderResult:
        """Send one market order, wait for its outcome and return the typed result.

        Read ``status`` and the filled quantity, never "a reply came back": an acknowledged order
        may still be rejected or only partly filled. ``order_tag`` is our own label, used to find
        the order again if the broker's reply is lost.
        """
        ...

    def get_order_status(
        self,
        order_id: str,
        requested_quantity: int = 0,
    ) -> OrderResult:
        """Ask the broker how one order stands now.

        ``requested_quantity`` is the size that was ordered (0 = not known here), used to check the
        quantities in the reply. A failed query comes back as UNKNOWN, never as "nothing filled".
        """
        ...

    def cancel_order(
        self,
        order_id: str,
        requested_quantity: int = 0,
    ) -> OrderResult:
        """Ask the broker to cancel one order and return its state afterwards.

        The order may have filled, fully or partly, before the cancel arrived, so the result must be
        read like any other.
        """
        ...

    def list_open_orders(self) -> BrokerQueryResult[OpenOrder]:
        """List the orders that can still fill, or say that the list could not be read."""
        ...

    def list_open_positions(self) -> BrokerQueryResult[OpenPosition]:
        """List the positions that are not flat, or say that the list could not be read.

        An unreadable account is reported as indeterminate. It must never look like an empty one,
        because "empty" means it is safe to go live.
        """
        ...

    def recover_after_reconciliation(self) -> bool:
        """Accept new orders again after a timed-out call, once the account is reconciled.

        Returns False while the abandoned call is still running, because it could still act.
        """
        ...

    def extract_order_id(self, order_response: Any) -> str:
        """Dig the broker's order number out of its reply, or return "" if there is none."""
        ...

    def logout(self) -> dict[str, Any]:
        """End the broker session and return the broker's reply, for the log."""
        ...


@runtime_checkable
class PositionDetailClient(ExecutionClient, Protocol):
    """An :class:`ExecutionClient` that can also describe its positions in detail.

    The position-group monitor (``docs/adr/0022``) needs each carried leg's
    average price and option identity, which ``list_open_positions`` does not
    carry.  The Zerodha and mStock adapters add exactly this one method to the
    shared surface; everything else they expose is the ordinary contract, so
    they are also selectable as ``LIVE_BROKER``.
    """

    def list_position_details(self) -> BrokerQueryResult[PositionDetail]:
        """List open positions with average price and contract identity, or say it failed."""
        ...
