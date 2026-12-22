"""Snapshots for the crash-durable session state (ADR-0012).

Every 30 seconds the supervisor records each worker's OPEN positions (entry
fill, stop, target, quantity, contract ids, last cached LTP) so a crash does
not lose the day's books. Workers report positions through
`_owned_open_positions()`, which also covers exposure that never lived in
`worker.pos` (Delta-0.2 CE/PE, the strangle legs, the SL Hunting BankNIFTY
mirror). The helpers here only READ cached values; they never call a broker.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..config import (
    logger,
    serialize_position,
)
from ..market_data import (
    HedgedPaperPosition,
    PaperPosition,
    SharedMarketDataStore,
)
from ..workers.atm import (
    AtmSingleLegStrategyWorker,
)
from ..workers.base import (
    BasePaperStrategyWorker,
)


def _position_leg_marks(position: object, store: SharedMarketDataStore) -> dict[str, float]:
    """Cache-only last price for every option leg a position names.

    Reads the shared LTP cache and NOTHING else. This runs on the supervisor
    thread, so a broker round-trip here would stall shutdown supervision for
    every worker; `store.get_ltp_by_secid` is a pure in-memory read.

    Legs are discovered by naming convention rather than by knowing each
    position shape: every `<prefix>security_id` field is paired with its
    `<prefix>exchange_segment` sibling. That covers `option_*` (the ATM
    single-leg family), `main_*`/`hedge_*` (hedged pairs), and any future
    family that follows the same convention, without this helper having to be
    updated for each one.
    """
    marks: dict[str, float] = {}
    attributes = getattr(position, "__dict__", {}) or {}
    for name, security_id in attributes.items():
        if not name.endswith("security_id") or not isinstance(security_id, int) or security_id <= 0:
            continue
        prefix = name[: -len("security_id")]
        segment = attributes.get(f"{prefix}exchange_segment", "")
        if not segment:
            continue
        try:
            ltp = store.get_ltp_by_secid(str(segment), int(security_id), fallback=0.0)
        except Exception as exc:  # noqa: BLE001 - one bad mark must not hide peers
            # Reporting can continue without one cached mark, but retain a
            # DEBUG breadcrumb instead of silently swallowing the exception.
            # The log level keeps a transient cache race out of normal output.
            logger.debug(
                "Could not read cached session-state mark for %s/%s: %s",
                segment,
                security_id,
                exc,
            )
            continue
        if ltp > 0:
            marks[prefix.rstrip("_") or "leg"] = float(ltp)
    return marks


def _position_unrealized_pnl(position: object, marks: Mapping[str, float]) -> float | None:
    """Signed mark-to-market for one position, or None when it cannot be honest.

    Returns None -- never a guess -- when a leg has no cached mark, when live
    exposure makes the quantity itself indeterminate, or when the position
    shape is one this function has not been taught. A reporting surface that
    invents a number is worse than one that shows a dash.

    The signs come from `AtmSingleLegStrategyWorker._option_leg_pnl`, the same
    static helper the exit path and the max-loss kill-switch use, so a report
    can never disagree with the books about direction. That matters concretely:
    the arithmetic this replaces assumed every leg was BOUGHT, which wrote a
    confidently wrong number for a CPR-AI position that SOLD premium.

    `marks` comes from `_position_leg_marks`, which only records a leg whose
    cached LTP is positive -- so "no key" already means "no price".
    """

    # An order whose fill is unresolved has an unknown quantity. There is no
    # honest mark-to-market for exposure whose SIZE is in question, so this
    # refuses to produce one rather than pricing a guess.
    for attribute in ("live_leg", "main_live_leg", "hedge_live_leg"):
        leg_state = getattr(position, attribute, None)
        if leg_state is not None and getattr(leg_state, "exposure_indeterminate", False):
            return None

    leg_pnl = AtmSingleLegStrategyWorker._option_leg_pnl

    if isinstance(position, PaperPosition):
        mark = marks.get("option")
        if mark is None:
            return None
        return leg_pnl(
            position.option_opening_side,
            position.entry_trade_price,
            mark,
            position.quantity,
        )

    if isinstance(position, HedgedPaperPosition):
        main_mark = marks.get("main")
        hedge_mark = marks.get("hedge")
        # Half a hedged pair is not a partial answer, it is a wrong one: the
        # unpriced leg is exactly the one that offsets the other.
        if main_mark is None or hedge_mark is None:
            return None
        # Each leg carries its OWN quantity. A partial hedge is simply a
        # smaller second term; there is no basket quantity to get wrong.
        return leg_pnl(
            position.main_side,
            position.main_entry_price,
            main_mark,
            position.main_quantity,
        ) + leg_pnl(
            position.hedge_side,
            position.hedge_entry_price,
            hedge_mark,
            position.hedge_quantity,
        )

    return None


def _worker_owned_positions(worker: object) -> tuple[tuple[str, Any], ...]:
    """Enumerate a worker's open positions without ever raising.

    Thin defensive wrapper around `BasePaperStrategyWorker._owned_open_positions`
    so a half-constructed worker -- or a test double that does not implement
    the hook -- degrades to "nothing to report" instead of interrupting the
    supervision loop that persists everyone else's crash-recovery state.
    """

    getter = getattr(worker, "_owned_open_positions", None)
    if not callable(getter):
        return ()
    try:
        return tuple(getter())
    except Exception:  # noqa: BLE001 - reporting only
        logger.debug(
            "Could not enumerate owned positions for %s.",
            getattr(worker, "strategy_name", type(worker).__name__),
            exc_info=True,
        )
        return ()


def _worker_session_state_snapshot(worker: BasePaperStrategyWorker) -> dict:
    """Build one worker's crash-durable snapshot (counters + open position).

    Deliberately read-only and exception-free: this is reporting, so a worker
    in an odd intermediate state must produce a partial record rather than
    interrupt the supervision loop.
    """
    snapshot: dict = {
        "strategy": worker.strategy_name,
        "snapshot_valid": True,
        "completed_trades": int(getattr(worker, "completed_trades", 0) or 0),
        "realized_pnl": round(float(getattr(worker, "realized_pnl", 0.0) or 0.0), 2),
        "live_trading": bool(getattr(worker, "live_trading", False)),
    }
    try:
        snapshot["execution_mode"] = worker.session_execution_mode()
    except Exception:  # noqa: BLE001 - reporting only
        snapshot["execution_mode"] = "PAPER"

    # `open_position` keeps its exact historical contract: ONE record, built
    # from `worker.pos`. It is the only key `resumable_open_positions` and
    # `_resume_open_positions` will ever read, and resume accepts only a
    # single-leg PaperPosition, so widening this key would widen resume too.
    primary = getattr(worker, "pos", None)
    if primary is not None and getattr(primary, "active", False):
        primary_marks = _position_leg_marks(primary, worker.store)
        snapshot["open_position"] = serialize_position(
            primary,
            leg_marks=primary_marks,
            unrealized_pnl=_position_unrealized_pnl(primary, primary_marks),
        )

    # `owned_positions` is the COMPLETE local book, including the positions
    # that never lived in `worker.pos` -- the Delta-0.2 CE/PE spreads, the
    # long-strangle legs, the SL-Hunting BankNIFTY mirror. Those used to be
    # absent from the marks file entirely, so a mid-session crash lost them.
    # The `pos` slot is deliberately included as well, so a reader that wants
    # everything reads one key rather than unioning two. Resume ignores it.
    owned: list[dict] = []
    for slot, position in _worker_owned_positions(worker):
        marks = _position_leg_marks(position, worker.store)
        record = serialize_position(
            position,
            leg_marks=marks,
            unrealized_pnl=_position_unrealized_pnl(position, marks),
        )
        if record is not None:
            record["position_slot"] = str(slot)
            owned.append(record)
    if owned:
        snapshot["owned_positions"] = owned
    return snapshot


def _session_state_snapshots(workers: Sequence[BasePaperStrategyWorker]) -> list[dict]:
    """Snapshot every worker and mark failures explicitly as unsafe.

    Omitting a broken worker used to leave its previous ``open_position`` in
    the incremental JSON document.  A later restart could then resume that
    stale record as a ghost paper trade.  The failure marker preserves the old
    record for forensics while making it ineligible for automatic resume.
    """
    snapshots = []
    for worker in workers:
        try:
            snapshots.append(_worker_session_state_snapshot(worker))
        except Exception:  # noqa: BLE001 - one worker must not blind the rest
            strategy = str(getattr(worker, "strategy_name", type(worker).__name__))
            logger.exception(
                "Could not snapshot session state for %s; other strategies unaffected.",
                strategy,
            )
            snapshots.append({"strategy": strategy, "snapshot_valid": False})
    return snapshots


# =============================================================================
# READ-ONLY MONITORING DASHBOARD -- COLLECTOR
# =============================================================================
# Everything below reads live runner state for the dashboard. It lives here,
# beside `_worker_session_state_snapshot`, rather than in `dependencies/`,
# because it reaches into `BasePaperStrategyWorker`, `PaperPosition` and
# `SharedMarketDataStore`; a `dependencies` module doing that would have to
# import the master back.
#
# THE RULE FOR EVERY FUNCTION HERE: cache-only, allocation-light, and never a
# call that can reach the broker or mutate shared state. Specifically NEVER:
#
#   * `store.market_data_health.snapshot()` -- it MUTATES the healthy-streak
#     and unhealthy-since fields that drive the 30s liquidation clock, so
#     polling it from a monitor would move a live risk decision.
#   * `worker._get_open_position_pnl()` / `_get_option_ltp()` /
#     `_get_underlying_spot()` -- all three fall back to `broker.fetch_ltp_map`
#     when the cache is cold.
#   * `SessionStateStore.snapshot()` -- it serializes the whole document under
#     the lock `record_trade_event` needs.
#
# A test asserts all of those stay uncalled.
# =============================================================================


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
