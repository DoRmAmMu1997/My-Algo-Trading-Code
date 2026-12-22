"""Broker login and the flat-account audit that gate live trading.

Before ANY strategy may place a real order, the runner logs in to the selected
broker and checks the account is flat: no open orders, and no NIFTY/BANKNIFTY
positions except legs the operator explicitly declared (the position-groups
file, ADR-0023) or that the BTST overnight book manages (ADR-0024).

Safety rule: `_audit_live_account` is the ONLY caller of
`dependencies.startup_exposure.audit_startup_exposure`. Startup, dashboard
promotion, resume-after-freeze and the shutdown warning all go through it, and
a repository test enforces that, so every path applies the same excusals.
"""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

from .config import (
    GROUP_MONITOR_FILE,
    LIVE_BROKER,
    LIVE_PRODUCT_TYPE,
    LIVE_TOLERATE_DECLARED_CARRIED_LEGS,
    ExecutionClient,
    StartupExposureAudit,
    audit_startup_exposure,
    logger,
)
from .market_data import (
    SharedMarketDataStore,
)


def _live_broker_login_ok(client: ExecutionClient, *, purpose: str) -> bool:
    """Log in to the live broker; True only on an explicit ``True``.

    Shared by the startup gate and a dashboard paper-to-live promotion
    (ADR-0021). ``purpose`` only labels the log lines.
    """

    logger.warning("Logging in to %s for LIVE trading now (%s).", LIVE_BROKER, purpose)
    try:
        login_ok = client.ensure_logged_in() is True
    except Exception:  # noqa: BLE001 - a broker SDK failure must fail closed.
        login_ok = False
    if not login_ok:
        logger.error("%s login failed (%s); live trading stays off.", LIVE_BROKER, purpose)
    return login_ok


def _declared_carried_legs(
    store: SharedMarketDataStore | None = None,
) -> tuple[dict[tuple[str, str], int] | None, str]:
    """The carried legs the account audit may excuse, plus an evidence note.

    Returns ``(None, "")`` when ``LIVE_TOLERATE_DECLARED_CARRIED_LEGS`` is off
    AND the store names no overnight-book legs: the audit then runs exactly as
    it always has.

    Two sources can excuse legs: the operator's groups file (only while the
    switch is on) and ``store.overnight_declared_legs`` (the BTST worker's own
    book, set only when BTST is armed live this session). The result is their
    union. If both name the same (symbol, product) with DIFFERENT quantities the
    books disagree, so nothing is tolerated (``declared_legs=conflict``); the
    same key with the same quantity is a single excusal. Both sources need the
    strategies to trade INTRADAY, otherwise nothing is tolerated.

    The groups-file part returns ``{(symbol, "NRML"): signed quantity}`` for every leg
    that sits INSIDE A GROUP of the groups file, belongs to ``LIVE_BROKER`` and
    is carried (NRML). Three things are deliberately left out:

    * legs under ``unassigned`` -- ``algo.py group-legs`` puts whatever the
      broker holds there automatically, so counting them would let a stray
      position from a crashed session excuse itself after one command;
    * MIS legs -- an intraday position is never a carried leg;
    * everything, when the strategies themselves trade the carry product
      (``<BROKER>_PRODUCT_TYPE=NORMAL``): a strategy order on the same strike
      would then merge into the operator's position.

    An empty mapping tolerates nothing, so every failure here fails closed.
    The note ("" when there is nothing to say) says why the mapping is empty
    and is fixed vocabulary, safe for a log line and a Telegram alert.
    """

    book_legs = dict(getattr(store, "overnight_declared_legs", None) or {})
    if not LIVE_TOLERATE_DECLARED_CARRIED_LEGS and not book_legs:
        return None, ""
    if LIVE_PRODUCT_TYPE != "INTRADAY":
        return {}, "declared_legs=product_not_isolated"
    declared: dict[tuple[str, str], int] = {}
    if LIVE_TOLERATE_DECLARED_CARRIED_LEGS:
        try:
            groups_module = importlib.import_module("dependencies.position_groups")
            config = groups_module.load_config(Path(GROUP_MONITOR_FILE))
        except Exception:  # noqa: BLE001 - an unreadable file must tolerate nothing
            logger.error(
                "Declared carried legs could not be read from %s; none are tolerated.",
                GROUP_MONITOR_FILE,
            )
            return {}, "declared_legs=unreadable"
        for group in config.groups:
            if group.broker != LIVE_BROKER:
                continue
            for leg in group.legs:
                if leg.product == "NRML":
                    declared[(leg.symbol, "NRML")] = leg.quantity
    for key, quantity in book_legs.items():
        if key in declared and declared[key] != quantity:
            # Two sources disagree about one contract: trust neither.
            return {}, "declared_legs=conflict"
        declared[key] = quantity
    return declared, ""


def _audit_live_account(client: ExecutionClient, store: SharedMarketDataStore | None = None) -> StartupExposureAudit:
    """The ONE read-only check of the live broker account.

    Four decisions rest on "is this account free of exposure the runner could
    collide with?": arming live at startup, a dashboard paper-to-live
    promotion, resuming entries after an ambiguous order, and the shutdown
    warning. They all call this, so the rule for declared carried legs
    (ADR-0023) cannot drift between them. A test asserts nothing else in this
    file calls ``audit_startup_exposure``.

    With a ``store``, the symbols of the declared legs are recorded on it for
    the order path's collision guard.
    """

    declared, note = _declared_carried_legs(store)
    if declared is None:
        # Switch off: the historical call, argument for argument.
        audit = audit_startup_exposure(client)
    else:
        audit = audit_startup_exposure(client, tolerated_positions=declared)
    if note:
        audit = replace(audit, evidence=(*audit.evidence, note))
    if store is not None:
        with store.declared_symbols_lock:
            symbols = {symbol for symbol, _product in declared or {}}
            if declared and not note:
                # BTST may have refreshed its legs since `declared` was read
                # above; include its CURRENT ones so this write cannot drop
                # a symbol the BTST worker just added to the collision guard.
                symbols.update(symbol for symbol, _product in store.overnight_declared_legs)
            store.declared_carried_symbols = frozenset(symbols)
    return audit


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
