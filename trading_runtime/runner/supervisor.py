"""Thread supervision, coordinated shutdown and the position-group monitor.

`_start_and_supervise_runtime_threads` starts the fetcher, the workers and the
notifier, watches them, and writes the periodic session-state snapshot. At the
end of the session `_wait_for_shutdown_account_flat` and `_finalize_flat_session`
make sure the account is broker-confirmed flat before results are published,
and `_remove_published_session_state` deletes the state files only after a
natural end of day whose Sheet write succeeded. The optional position-group
target monitor (ADR-0022) is built and waited for here too.
"""

from __future__ import annotations

import contextlib
import glob
import importlib
import os
import queue
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..alerts import (
    _put_runner_alert,
)
from ..config import (
    GROUP_MONITOR_CONFIRM_TICKS,
    GROUP_MONITOR_FILE,
    GROUP_MONITOR_MAX_LTP_AGE_SECONDS,
    GROUP_MONITOR_POLL_SECONDS,
    GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS,
    GROUP_MONITOR_STATE_FILE,
    GROUP_MONITOR_STOP_TIME,
    INSTRUMENT_MASTER_GLOB,
    LIVE_BROKER,
    SESSION_STATE_HEARTBEAT_SECONDS,
    ExecutionClient,
    SessionStateStore,
    StartupExposureAudit,
    _env_str,
    logger,
    mstock_execution_client,
    zerodha_execution_client,
)
from ..live_safety import (
    _audit_live_account,
)
from ..market_data import (
    MarketDataFetcher,
    OptionSubscription,
    SharedMarketDataStore,
    _fetch_option_chain_cached,
    _ist_now,
    _parse_option_chain_quote,
)
from ..workers.base import (
    BasePaperStrategyWorker,
)
from .live import (
    _SHUTDOWN_RETRY_DELAYS_SECONDS,
    _request_worker_shutdown,
)
from .reporting import (
    TelegramMessageWorker,
    _publish_eod_summary,
    _refresh_instrument_master_for_next_day,
    _update_pnl_google_sheet,
)
from .session import (
    _session_state_snapshots,
)


def _emit_supervisor_heartbeat(
    session_state: SessionStateStore,
    started_workers: Sequence[BasePaperStrategyWorker],
    last_heartbeat_at: float | None,
) -> float:
    """Log one supervisor liveness line per interval; return the new stamp.

    Why this exists: on 2026-08-12 the snapshot loop stopped writing marks at
    12:30 while workers traded on until 15:10. There was no exception, no
    partial file and no log line, so the only evidence was a file mtime found
    hours later -- and it was impossible to tell afterwards whether MainThread
    had blocked, the loop had exited, or writes were failing silently.

    MainThread otherwise logs nothing during a healthy session, so its silence
    carried no information. A periodic line fixes that in both directions: its
    presence shows the loop is turning, and the gap between the last heartbeat
    and the crash localises where it stopped.

    ``last_heartbeat_at`` is ``None`` until the first line is emitted, and that
    sentinel matters: `time.monotonic()` has an arbitrary origin, so a plain 0.0
    means "long ago" on a Windows box whose counter is machine uptime and "just
    now" in a freshly booted Linux container. CI caught exactly that -- the first
    heartbeat fired locally and was suppressed for five minutes on the runner.

    Never raises: a diagnostic that can take the supervisor down is worse than
    no diagnostic at all.
    """
    now = time.monotonic()
    if last_heartbeat_at is not None and (now - last_heartbeat_at) < SESSION_STATE_HEARTBEAT_SECONDS:
        return last_heartbeat_at
    try:
        report = session_state.health()
        # An actual stall is an ERROR in its own right, logged once per episode
        # by the store rather than repeated on every heartbeat.
        session_state.warn_if_marks_stalled()
        logger.info(
            "Supervisor heartbeat | workers_alive=%d/%d | marks_writes=%d | "
            "marks_age=%.0fs | open_positions=%d | trades_recorded=%d%s",
            sum(1 for worker in started_workers if worker.is_alive()),
            len(started_workers),
            report["marks_writes"],
            report["marks_age_seconds"],
            report["open_positions"],
            report["trades_recorded"],
            " | PERSISTENCE DEGRADED" if report["write_failures_logged"] else "",
        )
    except Exception:  # noqa: BLE001 - a heartbeat must never stop supervision
        logger.exception("Supervisor heartbeat failed; supervision continues.")
    return now


def _latest_dhan_instrument_master() -> Path | None:
    """Newest ``all_instrument <date>.csv`` by modification time, or None."""

    matches = glob.glob(INSTRUMENT_MASTER_GLOB)
    return Path(max(matches, key=os.path.getmtime)) if matches else None


def _position_group_broker_clients() -> dict[str, Any]:
    """Broker name, as written in the groups file -> that broker's adapter client.

    These are the SAME singletons ``LIVE_BROKER`` selects from, so when the
    monitor's broker is also the live broker they share one session, one
    order gate and one poison flag -- there is only one account behind them.
    """

    return {"ZERODHA": zerodha_execution_client, "MSTOCK": mstock_execution_client}


def _build_position_group_monitor(
    store: SharedMarketDataStore,
    event_queue: queue.Queue | None,
    *,
    quote_broker: Any = None,
    broker_clients: Mapping[str, Any] | None = None,
) -> Any:
    """Construct the optional position-group monitor.

    Imported lazily so a disabled monitor costs nothing and a missing
    dependency only disables the monitor. Each broker whose API key is in
    ``.env`` is logged in NOW, on the main thread and in the open: an expired
    token is reported at startup with an alert, not discovered at the moment
    a target is hit (the monitor's own thread is never allowed to prompt). A
    group on a broker that did not log in is then reported unmonitorable.

    ``quote_broker`` is the Dhan market-data client; its option chain supplies
    the bid/ask the monitor re-prices a group at before any order.
    """

    # importlib rather than `from Dependencies... import`: these modules import
    # their siblings by BARE name (as the broker adapters do), and a static
    # import here would make mypy see broker_contract under two module names --
    # the clash the CI workflow's separate master mypy run exists to avoid.
    monitor_module = importlib.import_module("Dependencies.position_group_monitor")
    PositionGroupMonitor = monitor_module.PositionGroupMonitor
    build_dhan_contract_index = monitor_module.build_dhan_contract_index

    def alert(event: dict) -> None:
        # Straight onto the notifier queue, like every runner (non-trade) alert:
        # a monitor event is not a strategy trade and must not reach the books.
        if event_queue is not None:
            _put_runner_alert(event_queue, event, "a position-group alert")

    clients: dict[str, Any] = {}
    available = _position_group_broker_clients() if broker_clients is None else broker_clients
    for name, client in available.items():
        # A broker is "configured" when its API key is set; an unconfigured one
        # is simply not this operator's broker and is skipped without noise.
        if client is None or not _env_str(f"{name}_API_KEY", ""):
            continue
        try:
            logged_in = client.ensure_logged_in() is True
        except Exception:  # noqa: BLE001 - a login failure must only disable this broker
            logged_in = False
        if logged_in:
            clients[name] = client
            # Fetch the broker's contract list NOW. Nothing may start a
            # multi-megabyte download at the moment a target is hit.
            try:
                preloaded = client.preload_scrip_master() is True
            except Exception:  # noqa: BLE001 - the exit path does not depend on it
                preloaded = False
            if not preloaded:
                logger.warning(
                    "Position-group monitor: %s contract list did not load; groups are "
                    "still watched (closing a leg does not need it).",
                    name,
                )
            continue
        logger.error(
            "Position-group monitor: %s login failed; its groups are NOT watched this "
            "session. Run 'python algo.py setup-broker-token --broker %s' and restart.",
            name,
            name.lower(),
        )
        alert(
            {
                "action": "GROUP_BROKER_LOGIN_FAILED",
                "strategy": "Position Groups",
                "direction": name,
                "mode": "LIVE",
                "ts": _ist_now().isoformat(timespec="seconds"),
                "reason": f"{name} login failed; groups on it are NOT watched. Refresh the token and restart.",
            }
        )

    def load_contract_index(underlyings):
        path = _latest_dhan_instrument_master()
        if path is None:
            logger.error("Position-group monitor: no Dhan instrument master found; nothing can be priced.")
            return {}
        return build_dhan_contract_index(path, underlyings)

    def subscribe(leg, contract) -> None:
        store.register_option_subscription(
            OptionSubscription(
                security_id=contract.security_id,
                exchange_segment=contract.segment,
                trading_symbol=leg.symbol,
                right=leg.right,
                strike=leg.strike,
                expiry=leg.expiry,
                affects_feed_health=False,
            ),
            owner_id="position_group_monitor",
        )

    def unsubscribe(contract) -> None:
        store.unregister_option_subscription(contract.segment, contract.security_id, owner_id="position_group_monitor")

    def read_ltp(contract) -> float:
        return store.get_ltp_by_secid(
            contract.segment,
            contract.security_id,
            0.0,
            max_age_seconds=GROUP_MONITOR_MAX_LTP_AGE_SECONDS,
        )

    def read_quote(leg, contract) -> tuple[float, float]:
        # The same /optionchain quote the spread gate reads (the tick feed
        # carries no bid/ask). (0.0, 0.0) means "no quote", which the monitor
        # treats as a reason NOT to send orders.
        if quote_broker is None or not contract.underlying_security_id:
            return (0.0, 0.0)
        response = _fetch_option_chain_cached(
            quote_broker,
            contract.underlying_security_id,
            contract.underlying_segment,
            leg.expiry,
        )
        return _parse_option_chain_quote(response, leg.strike, leg.right)

    return PositionGroupMonitor(
        config_path=Path(GROUP_MONITOR_FILE),
        state_path=Path(GROUP_MONITOR_STATE_FILE),
        clients=clients,
        contract_index_loader=load_contract_index,
        subscribe=subscribe,
        unsubscribe=unsubscribe,
        read_ltp=read_ltp,
        read_quote=read_quote,
        alert=alert,
        now=lambda: _ist_now().replace(tzinfo=None),
        poll_seconds=GROUP_MONITOR_POLL_SECONDS,
        confirm_ticks=GROUP_MONITOR_CONFIRM_TICKS,
    )


def _wait_for_position_group_monitor(monitor: Any, *, natural_eod: bool) -> None:
    """Let the monitor watch until GROUP_MONITOR_STOP_TIME, then stop it.

    Called after the strategies have finished (their 15:15 square-off), while
    the market-data fetcher is still running. An interrupted session stops the
    monitor at once. A square-off already in progress is allowed to finish.
    """

    if monitor is None:
        return
    if natural_eod:
        logger.info(
            "Strategies are done; the position-group monitor keeps watching until %s.",
            GROUP_MONITOR_STOP_TIME.strftime("%H:%M"),
        )
        try:
            while monitor.is_alive() and _ist_now().time() < GROUP_MONITOR_STOP_TIME:
                monitor.join(timeout=1.0)
        except KeyboardInterrupt:
            logger.warning("Interrupt received: stopping the position-group monitor.")
    monitor.request_stop()
    # A square-off may be mid-way through its orders, so a further Ctrl+C is
    # ignored here (as the worker shutdown does) instead of abandoning it.
    deadline = time.monotonic() + GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS
    while monitor.is_alive() and time.monotonic() < deadline:
        try:
            monitor.join(timeout=max(0.0, min(1.0, deadline - time.monotonic())))
        except KeyboardInterrupt:
            logger.error(
                "Interrupt ignored: the position-group monitor may be mid-square-off; "
                "waiting up to %.0fs for it to finish.",
                GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS,
            )
    if monitor.is_alive():
        logger.error(
            "Position-group monitor did not stop within %.0fs; check %s for a group "
            "left EXITING and the broker book by hand.",
            GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS,
            GROUP_MONITOR_STATE_FILE,
        )
        return
    # Only now that nothing can still be mid-order: close the broker sessions
    # the monitor held (the end-of-day logout deliberately left them open).
    for name, client in dict(getattr(monitor, "clients", {})).items():
        if getattr(client, "is_logged_in", False) is not True:
            continue
        try:
            client.logout()
            logger.info("%s session logged out after the position-group monitor stopped.", name)
        except Exception as exc:  # noqa: BLE001 - shutdown must not hinge on a logout
            logger.warning("%s logout failed after the position-group monitor stopped: %s", name, exc)


def _start_and_supervise_runtime_threads(
    fetcher: MarketDataFetcher,
    telegram_worker: TelegramMessageWorker | None,
    workers: Sequence[BasePaperStrategyWorker],
    session_state: SessionStateStore | None = None,
) -> bool:
    """Start workers inside the same interrupt-safe boundary that stops them.

    Returning ``False`` means startup or supervision was interrupted/failed,
    so end-of-day result publication must be skipped. A worker is recorded
    before ``start()`` is called: even an interrupt at that exact boundary can
    therefore request its idempotent shutdown without setting the terminal
    event that the fetcher and notifier share.
    """

    started_workers: list[BasePaperStrategyWorker] = []
    shutdown_reason = ""
    # Monotonic so an NTP step cannot silence or spam the heartbeat. None means
    # "never emitted", so the first supervised tick always logs one and proves
    # the loop was entered at all -- the 2026-08-12 freeze left no such evidence.
    # It must NOT be 0.0: monotonic()'s origin is arbitrary, so 0.0 reads as
    # "long ago" on Windows and "just now" in a fresh Linux container.
    last_heartbeat_at: float | None = None
    try:
        fetcher.start()
        if telegram_worker is not None:
            telegram_worker.start()
        for worker in workers:
            started_workers.append(worker)
            worker.start()

        while any(worker.is_alive() for worker in started_workers):
            for worker in started_workers:
                if worker.is_alive():
                    worker.join(timeout=1.0)
            # Refresh open-position marks from the supervisor thread, which is
            # already awake once a second and never trades. The store throttles
            # this to SESSION_STATE_SNAPSHOT_SECONDS internally, so calling it
            # every tick is cheap; trade events are written separately and
            # immediately by publish_trade_event.
            if session_state is not None:
                session_state.update_worker_snapshot(_session_state_snapshots(started_workers))
                last_heartbeat_at = _emit_supervisor_heartbeat(session_state, started_workers, last_heartbeat_at)
        return True
    except KeyboardInterrupt:
        shutdown_reason = "KEYBOARD_INTERRUPT"
        logger.warning(
            "Keyboard interrupt received during startup/supervision. Blocking "
            "entries and flattening every worker that may have started."
        )
    except Exception:  # noqa: BLE001 - partial startup must still flatten
        shutdown_reason = "SUPERVISOR_EXCEPTION"
        logger.exception(
            "Runtime startup/supervision failed. Blocking entries and flattening every worker that may have started."
        )

    # Repeated Ctrl+C is deliberately ignored throughout both the shutdown
    # request and join phases. The process-wide broker audit runs afterwards.
    while True:
        try:
            _request_worker_shutdown(started_workers, shutdown_reason)
            break
        except KeyboardInterrupt:
            logger.error("Shutdown requests are still being delivered; interrupt ignored until broker-confirmed flat.")

    while any(worker.is_alive() for worker in started_workers):
        try:
            for worker in started_workers:
                if worker.is_alive():
                    worker.join(timeout=1.0)
        except KeyboardInterrupt:
            logger.error(
                "Shutdown is still reconciling live exposure; additional interrupt ignored until broker-confirmed flat."
            )
            while True:
                try:
                    _request_worker_shutdown(started_workers, shutdown_reason)
                    break
                except KeyboardInterrupt:
                    logger.error("Shutdown requests remain in progress; interrupt ignored.")
    return False


def _runner_exposure_audit(store: SharedMarketDataStore) -> StartupExposureAudit:
    """Hard finalization gate: is the RUNNER's own tracked exposure flat?

    The execution ledger registers every live order attempt BEFORE it is
    submitted and keeps the leg active while any quantity is confirmed open or
    still indeterminate, so an empty ledger means every order this process
    placed is broker-confirmed flat.  Exposure the runner did not create --
    the operator's own manual trades in the same account -- is deliberately
    NOT part of this gate: it is reported loudly by the advisory account
    audit below instead of blocking results/logout forever.
    """

    # Legs a strategy deliberately carries overnight (identified by ledger
    # exposure id, never by order tag) are excused; everything else still blocks.
    all_states = store.execution_ledger.active_states()
    carried_ids = store.carried_exposure_ids
    active_states = tuple(state for state in all_states if state.exposure_id not in carried_ids)
    carried_count = len(all_states) - len(active_states)
    # Reported only when non-zero so the evidence is unchanged for every run
    # that carries nothing.
    carried_evidence = (f"carried_legs={carried_count}",) if carried_count else ()
    if active_states:
        return StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("The local execution ledger still tracks live exposure.",),
            evidence=(
                f"tracked_legs={len(active_states)}",
                f"risk_quantity={sum(state.risk_quantity for state in active_states)}",
                *carried_evidence,
            ),
        )
    return StartupExposureAudit(
        safe_to_enable_live=True,
        reasons=(),
        evidence=("tracked_legs=0", *carried_evidence),
    )


def _advisory_account_audit(
    store: SharedMarketDataStore,
    client: ExecutionClient | None,
) -> StartupExposureAudit:
    """Best-effort ACCOUNT-level book check, reported but never blocking.

    The operator may hold manual positions or working orders in the same
    account, so a non-flat account combined with a flat runner ledger is a
    WARNING (log + Telegram alert), not a reason to withhold the day's
    results or the logout forever.  Fixed vocabulary only: raw broker
    payloads, symbols and order ids never reach the alert text.
    """

    if client is None:
        if store.live_session_started:
            return StartupExposureAudit(
                safe_to_enable_live=False,
                reasons=("The live broker client was unavailable at shutdown.",),
                evidence=("execution_client=unavailable",),
            )
        return StartupExposureAudit(
            safe_to_enable_live=True,
            reasons=(),
            evidence=("execution_client=unavailable",),
        )

    login_state = getattr(client, "is_logged_in", None)
    if login_state is False:
        if store.live_session_started:
            # One best-effort re-login so the books can actually be read for
            # the warning; a failure downgrades to "session unavailable".
            try:
                recovered = client.ensure_logged_in()
            except Exception:  # noqa: BLE001 - never log broker auth payloads
                recovered = False
            if recovered is not True or getattr(client, "is_logged_in", None) is not True:
                return StartupExposureAudit(
                    safe_to_enable_live=False,
                    reasons=("The live broker session was unavailable at shutdown.",),
                    evidence=("broker_session=recovery_failed",),
                )
            login_state = True
        else:
            return StartupExposureAudit(
                safe_to_enable_live=True,
                reasons=(),
                evidence=("broker_session=not_logged_in",),
            )
    if login_state is not True:
        return StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("Broker session state was indeterminate at shutdown.",),
            evidence=("broker_session=indeterminate",),
        )

    try:
        return _audit_live_account(client, store)
    except Exception:  # noqa: BLE001 - raw SDK text may contain credentials
        return StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("The shutdown broker audit failed internally.",),
            evidence=("shutdown_audit=indeterminate",),
        )


def _warn_if_account_not_flat(
    store: SharedMarketDataStore,
    client: ExecutionClient | None,
    event_queue: queue.Queue | None,
) -> bool:
    """Alert (never block) when the ACCOUNT shows exposure after the runner is flat.

    Returns True when a warning was raised, so tests can assert the alert path.
    """

    try:
        advisory = _advisory_account_audit(store, client)
    except KeyboardInterrupt:
        logger.error("Advisory account check interrupted; finalizing on the flat runner ledger.")
        return False
    if advisory.safe_to_enable_live:
        return False
    safe_detail = " ".join((*advisory.reasons, *advisory.evidence))
    logger.error(
        "SHUTDOWN ACCOUNT WARNING | the runner's own exposure is flat, but the "
        "account books are not proven flat (manual positions/orders, or an "
        "unreadable book) | %s",
        safe_detail,
    )
    if event_queue is not None:
        with contextlib.suppress(Exception):
            event_queue.put_nowait(
                {
                    "action": "SHUTDOWN_ACCOUNT_WARNING",
                    "strategy": "Process Supervisor",
                    # The generic Telegram format renders `direction` as the
                    # detail line, exactly like the startup-exposure alert.
                    "direction": safe_detail,
                    "reason": safe_detail,
                    "mode": "LIVE" if store.live_session_started else "PAPER",
                }
            )
    return True


def _wait_for_shutdown_account_flat(
    store: SharedMarketDataStore,
    client: ExecutionClient | None,
    *,
    event_queue: queue.Queue | None = None,
    sleep=time.sleep,
    max_attempts: int | None = None,
) -> bool:
    """Retry until the RUNNER's tracked exposure is broker-confirmed flat.

    ``max_attempts`` exists only for deterministic tests and diagnostics.  The
    production caller leaves it as ``None`` so unresolved runner exposure keeps
    the process alive and alerting instead of allowing logout or clean results.
    Account-level books are deliberately not part of this gate: the operator
    may hold manual positions in the same account, and those are reported as
    a warning by `_finalize_flat_session` rather than blocking here forever.
    """

    if max_attempts is not None and max_attempts <= 0:
        raise ValueError("max_attempts must be positive or None")
    attempt = 0
    while True:
        attempt += 1
        try:
            audit = _runner_exposure_audit(store)
        except KeyboardInterrupt:
            logger.error("Shutdown reconciliation is still proving runner exposure flat; interrupt ignored.")
            continue
        if audit.safe_to_enable_live:
            logger.info(
                "SHUTDOWN RUNNER FLAT | the execution ledger confirmed flat after %d attempt(s).",
                attempt,
            )
            return True

        safe_detail = " ".join((*audit.reasons, *audit.evidence))
        logger.error(
            "DEGRADED PROCESS SHUTDOWN | runner exposure is not broker-confirmed flat | attempt=%d | %s",
            attempt,
            safe_detail,
        )
        if event_queue is not None:
            with contextlib.suppress(Exception):
                event_queue.put_nowait(
                    {
                        "action": "SHUTDOWN_DEGRADED",
                        "strategy": "Process Supervisor",
                        "mode": "LIVE_INDETERMINATE",
                        "reason": safe_detail,
                        "attempt": attempt,
                    }
                )

        if max_attempts is not None and attempt >= max_attempts:
            return False
        delay = _SHUTDOWN_RETRY_DELAYS_SECONDS[min(attempt - 1, len(_SHUTDOWN_RETRY_DELAYS_SECONDS) - 1)]
        try:
            sleep(delay)
        except KeyboardInterrupt:
            logger.error("Shutdown reconciliation is still proving runner exposure flat; interrupt ignored.")


@dataclass(frozen=True)
class SessionFinalizationOutcome:
    """Two independent facts produced by end-of-session finalization.

    ``finalized`` means this runner proved its exposure flat and completed the
    local shutdown sequence.  ``results_published`` means an actual Google
    Sheet cell batch succeeded.  Keeping them separate prevents a Ctrl+C or a
    non-fatal Sheet outage from being mislabeled as already exported.
    """

    finalized: bool
    results_published: bool = False

    def __bool__(self) -> bool:
        """Preserve the existing ``if finalized`` call sites and tests."""

        return self.finalized


def _finalize_flat_session(
    workers: Sequence[BasePaperStrategyWorker],
    store: SharedMarketDataStore,
    client: ExecutionClient | None,
    *,
    trade_event_queue: queue.Queue | None,
    natural_eod: bool,
    group_monitor: Any = None,
) -> SessionFinalizationOutcome:
    """Write results, logout, and refresh once the RUNNER's exposure is flat.

    The hard gate is the execution ledger (this process's own tracked
    exposure).  The account-level books are then checked once, as an advisory
    warning: the operator's manual positions must not strand the day's
    results, the logout, or the next-day instrument refresh forever.
    """

    try:
        audit = _runner_exposure_audit(store)
    except KeyboardInterrupt:
        logger.error(
            "Final runner-flat proof is still in progress; interrupt ignored and session finalization remains blocked."
        )
        return SessionFinalizationOutcome(finalized=False)
    if not audit.safe_to_enable_live:
        logger.error(
            "SESSION FINALIZATION BLOCKED | the runner's tracked exposure is not confirmed flat | %s",
            " ".join((*audit.reasons, *audit.evidence)),
        )
        return SessionFinalizationOutcome(finalized=False)

    _warn_if_account_not_flat(store, client, trade_event_queue)

    results_published = False
    if natural_eod:
        _publish_eod_summary(workers, trade_event_queue)
        results_published = _update_pnl_google_sheet()

    # The position-group monitor keeps watching until GROUP_MONITOR_STOP_TIME,
    # after the strategies are done. If it closes positions through this very
    # broker session, logging out here would cut it off; it logs the session
    # out itself once it has stopped (_wait_for_position_group_monitor).
    monitor_shares_session = (
        group_monitor is not None
        and group_monitor.is_alive()
        and any(held is client for held in dict(getattr(group_monitor, "clients", {})).values())
    )
    if monitor_shares_session:
        logger.info(
            "%s execution session kept open: the position-group monitor is still using it.",
            LIVE_BROKER,
        )
    elif client is not None and getattr(client, "is_logged_in", False) is True:
        try:
            client.logout()
            logger.info("%s execution session logged out after flat audit.", LIVE_BROKER)
        except Exception as exc:  # noqa: BLE001 - final refresh can still proceed
            logger.warning("%s logout failed after flat audit: %s", LIVE_BROKER, exc)

    _refresh_instrument_master_for_next_day()
    logger.info("Flat session finalization completed.")
    return SessionFinalizationOutcome(
        finalized=True,
        results_published=results_published,
    )


def _remove_published_session_state(
    session_state: SessionStateStore | None,
    finalization: SessionFinalizationOutcome,
    *,
    natural_eod: bool,
) -> None:
    """Delete the session state files once the day's books are in the Sheet.

    The files exist to rebuild a day that ended badly. After a NATURAL end of
    day whose Google Sheet write succeeded, the session is flat and its P&L is
    published, so the current file, its marks and every old recovery archive
    are just clutter for the next run to archive again.

    Anything short of that keeps them: a Ctrl+C mid-day, or a Sheet outage,
    leaves these files as the only durable trade record (ADR-0012).
    """

    if session_state is None:
        return
    if not (natural_eod and finalization.results_published):
        logger.info("Keeping session state files: the end-of-day results were not published to the Google Sheet.")
        return
    session_state.remove_session_files()


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
