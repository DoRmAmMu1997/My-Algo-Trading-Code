"""The live-trading gates: who may place REAL orders, and when.

A strategy trades live only when `LIVE_TRADING_ENABLED` AND its own
`<PREFIX>_LIVE_TRADING` are true, its configuration passes
`_live_config_errors`, the broker logs in, and the account audit in
`live_safety` finds it flat. This module holds:

* `_strategy_virtual_trading_enabled` -- the per-strategy on/off gate;
* `_live_config_errors` -- refuses live for any malformed or out-of-range
  setting that paper would quietly replace with a default;
* `_configure_startup_live_trading` -- arms live at startup, all-or-nothing;
* `_live_promotion_refusal` / `_handle_live_mode_request` -- the runtime twin of
  that gate, used by the dashboard's optional LIVE/PAPER toggle;
* the BTST overnight-book reconciliation run at startup.

Every check fails CLOSED: anything unreadable or missing keeps the strategy
on paper.
"""

from __future__ import annotations

import importlib.util  # the full name: a plain `import importlib` need not load `util`
import logging
import math
import os
import queue
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from .. import config as config_module  # the module itself, so `_runtime_setting` can look names up
from ..alerts import (
    _enqueue_live_mode_alert,
    _put_runner_alert,
)
from ..config import (
    BTST_LIVE_BROKERS,
    CPR_AI_AVAILABLE,
    CPR_AI_IMPORT_ERROR,
    CPR_ALGO4_LOGIC,
    LIVE_BROKER,
    LIVE_PRODUCT_TYPE,
    MAX_SIZE_MULTIPLIER,
    TARGET_LIVE,
    BookLoad,
    CarriedLeg,
    ExecutionClient,
    LiveModeRequest,
    StartupExposureAudit,
    _btst_book_directory_writable,
    _btst_book_path,
    _btst_config_range_errors,
    _btst_previous_session,
    _env_bool,
    load_overnight_book,
    logger,
)
from ..live_safety import (
    _audit_live_account,
    _live_broker_login_ok,
)
from ..market_data import (
    DhanBrokerClient,
    SharedMarketDataStore,
    _ist_now,
)
from ..workers import signal_gen as signal_gen_module
from ..workers.base import (
    BasePaperStrategyWorker,
)
from ..workers.btst import (
    BTSTWorker,
)
from ..workers.ema_swing import (
    EMASwingWorker,
)
from ..workers.signal_gen import (
    STRATEGY_ENV_PREFIX,
)


def _strategy_virtual_trading_enabled(strategy_name: str) -> bool:
    """Per-strategy virtual (paper) trading gate.

    A strategy's worker thread STARTS unless its `<PREFIX>_VIRTUAL_TRADING` is
    explicitly false. Default: everything runs. Deliberately has NO global master
    switch (unlike `LIVE_TRADING_ENABLED`) -- turning virtual trading off is a
    per-strategy decision only. A strategy with no known env prefix always runs
    (fail-open, so a mapping gap can never silently disable a strategy).

    Note: because a disabled strategy's thread never starts, this also stops it
    trading LIVE regardless of its `<PREFIX>_LIVE_TRADING` flag -- a thread that
    does not run trades nothing.
    """
    prefix = STRATEGY_ENV_PREFIX.get(strategy_name)
    if not prefix:
        return True
    return _env_bool(f"{prefix}_VIRTUAL_TRADING", True)


def _optional_btst_workers(
    store: SharedMarketDataStore,
    stop_event: threading.Event,
    broker: DhanBrokerClient,
) -> list[BasePaperStrategyWorker]:
    """Build the optional BTST worker, or nothing, without ever failing startup.

    BTST is the one strategy meant to hold positions overnight, so it is opt-in
    (`BTST_ENABLED`, default false) on top of the usual `BTST_VIRTUAL_TRADING`
    and live double gate. A construction failure disables only BTST: every
    other strategy and its mechanical exits must still start.
    """

    if not _env_bool("BTST_ENABLED", False):
        return []
    try:
        return [BTSTWorker(store, stop_event, broker)]
    except Exception as exc:  # noqa: BLE001 - optional strategy, never fatal
        logging.getLogger(__name__).error(
            "BTST worker could not be created (%s); continuing without it.",
            type(exc).__name__,
            exc_info=True,
        )
        return []


def _optional_ema_swing_workers(
    store: SharedMarketDataStore,
    stop_event: threading.Event,
    broker: DhanBrokerClient,
) -> list[BasePaperStrategyWorker]:
    """Build the optional EMA Swing worker, or nothing, without ever failing startup.

    Opt-in like BTST, for the same reason: it keeps trades overnight. Building it reads
    the instrument list and the swing book; if either step fails, only this strategy is
    missing today and its book stays as it was.
    """

    if not _env_bool("EMA_SWING_ENABLED", False):
        return []
    try:
        return [EMASwingWorker(store, stop_event, broker)]
    except Exception as exc:  # noqa: BLE001 - optional strategy, never fatal
        logging.getLogger(__name__).error(
            "EMA Swing worker could not be created (%s); continuing without it. Its open trades stay in its book.",
            type(exc).__name__,
            exc_info=True,
        )
        return []


def _cpr_ai_startup_errors() -> tuple[str, ...]:
    """Return every reason the optional CPR AI worker must be omitted at startup.

    The function collects all problems in one pass so the operator can fix the
    complete configuration instead of discovering one error per restart. An
    empty tuple means construction is allowed; the normal startup exposure
    audit and per-strategy double gate separately decide live mode. Existing
    CPR workers are intentionally not conflicts because this strategy has its
    own inputs, calculations, position, and P&L.
    """

    if not _env_bool("CPR_AI_ENABLED", False):
        return ()
    errors: list[str] = []
    if not CPR_AI_AVAILABLE:
        detail = f" ({CPR_AI_IMPORT_ERROR})" if CPR_AI_IMPORT_ERROR else ""
        errors.append(f"CPR AI optional dependencies are unavailable{detail}.")
    else:
        # Keep the SDK import lazy, but preflight its module spec at startup so a
        # missing optional stack omits this worker instead of logging one HOLD
        # on every five-minute bar all day.
        missing = [
            package for package in ("openai_codex", "mcp", "pydantic") if importlib.util.find_spec(package) is None
        ]
        if missing:
            errors.append("CPR AI optional runtime is incomplete; missing: " + ", ".join(missing) + ".")
    return tuple(errors)


_RISK_BUDGET_PREFIXES = frozenset({"PROFIT_SHOOTER", "GOLDMINE", "MONEY_MACHINE", "SL_HUNTING"})


def _runtime_setting(name: str) -> Any:
    """Return the resolved module-level setting called ``name``, or ``None``.

    Why this helper exists (beginner note): ``_live_config_errors`` below looks
    some settings up by a NAME it builds at run time, e.g.
    ``f"{prefix}_RISK_BUDGET"``. In the old single-file runner that lookup was
    ``globals().get(name)``, which worked because every setting lived in that
    one file. After the split, ``globals()`` here is only THIS module, so a
    name defined elsewhere silently came back ``None`` and the live gate
    refused the strategy.

    The settings live in exactly two places, so look there explicitly:

    * ``trading_runtime.config`` -- every ``.env``-resolved knob
      (``PROFIT_SHOOTER_RISK_BUDGET``, ``CPR_ALGO4_*``, ``BTST_CONFIG``, ...);
    * ``trading_runtime.workers.signal_gen`` -- the SL Hunting knobs, which
      only exist when ``SL_HUNTING_ENABLED`` loaded that worker.

    ``vars(module)`` reads the module's current binding, so a test that patches
    ``nifty_multi_strategy_master.X`` (the facade forwards the write to the
    owning module) is seen here too. A missing name returns ``None``, which the
    callers treat as invalid -- live stays refused (fails closed).
    """

    for module in (config_module, signal_gen_module):
        namespace = vars(module)
        if name in namespace:
            return namespace[name]
    return None


def _live_config_errors(
    worker: BasePaperStrategyWorker,
    prefix: str,
) -> tuple[str, ...]:
    """Return fail-closed errors for settings that bound live-money risk.

    The forgiving ``_env_int``/``_env_float`` helpers remain useful for paper
    experiments.  Live trading needs the stricter path below so malformed raw
    text cannot silently turn into a plausible default.
    """

    errors: list[str] = []
    normalized_prefix = str(prefix).upper().strip()

    # The two legacy hedged workers share Supertrend's session cutoff.  Their
    # live-gate prefixes still own lots/max-loss, so validate the env names the
    # worker actually resolved rather than plausible-but-unused aliases.
    start_clock_prefix = (
        "SUPERTREND" if normalized_prefix == "BULLISH" else normalized_prefix
    )
    cutoff_clock_prefix = (
        "SUPERTREND"
        if normalized_prefix in {"BULLISH", "BEARISH"}
        else normalized_prefix
    )

    raw_rules = {
        "MARKET_DATA_MAX_LTP_AGE_SECONDS": ("positive", None),
        f"{normalized_prefix}_LOTS": ("positive_integer", None),
        f"{start_clock_prefix}_TRADING_START_HOUR": (
            "integer_range",
            (0, 23),
        ),
        f"{start_clock_prefix}_TRADING_START_MINUTE": (
            "integer_range",
            (0, 59),
        ),
        f"{cutoff_clock_prefix}_SQUARE_OFF_HOUR": (
            "integer_range",
            (0, 23),
        ),
        f"{cutoff_clock_prefix}_SQUARE_OFF_MINUTE": (
            "integer_range",
            (0, 59),
        ),
        f"{normalized_prefix}_MAX_LOSS": ("positive", None),
        f"{normalized_prefix}_MAX_LOSS_PER_LOT": ("positive", None),
        f"{normalized_prefix}_DAILY_MAX_LOSS_PCT": ("positive", None),
        f"{normalized_prefix}_STARTING_CAPITAL": ("positive", None),
        # The size multiplier scales lots, budget, lot cap AND the daily
        # max-loss together, so a malformed one mis-sizes real money in both
        # directions. `_strategy_size_multiplier` deliberately falls back to 1
        # for paper; live must instead REFUSE to start rather than trade a
        # size the operator did not actually configure.
        f"{normalized_prefix}_SIZE_MULTIPLIER": (
            "integer_range",
            (1, MAX_SIZE_MULTIPLIER),
        ),
    }
    if normalized_prefix in _RISK_BUDGET_PREFIXES:
        raw_rules[f"{normalized_prefix}_RISK_BUDGET"] = ("positive", None)
        raw_rules[f"{normalized_prefix}_MAX_LOTS"] = (
            "positive_integer",
            None,
        )
    if normalized_prefix == "SL_HUNTING":
        raw_rules.update({
            "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES": (
                "nonnegative_integer",
                None,
            ),
            "SL_HUNTING_NO_NEW_ENTRY_HOUR": (
                "integer_range",
                (0, 23),
            ),
            "SL_HUNTING_NO_NEW_ENTRY_MINUTE": (
                "integer_range",
                (0, 59),
            ),
            # SLH-027: the backstop bounds how far one candle can run past
            # the stop, so live refuses a value the paper path had to replace.
            "SL_HUNTING_STOP_BACKSTOP_MULTIPLE": (
                "float_range",
                (1, 3),
            ),
            # SLH-031: a typo (negative or non-numeric) would quietly switch
            # the entry-drift guard off, so live refuses it; 0 is the
            # explicit off switch.
            "SL_HUNTING_MAX_ENTRY_DRIFT_POINTS": (
                "float_range",
                (0, 100),
            ),
            # SLH-032: same reasoning; 0 is the explicit off switch.
            "SL_HUNTING_MIN_STOP_ROOM_POINTS": (
                "float_range",
                (0, 100),
            ),
        })

    if normalized_prefix == "RENKO":
        raw_rules.update({
            # A bad length blocks every entry while the opening-range filter is on.
            "RENKO_ORB_MINUTES": ("positive_integer", None),
            "RENKO_HISTORY_DAYS": ("integer_range", (1, 90)),
        })

    if normalized_prefix == "CPR_ALGO4":
        raw_rules.update({
            "CPR_ALGO4_ENTRY_CUTOFF_HOUR": ("integer_range", (0, 23)),
            "CPR_ALGO4_ENTRY_CUTOFF_MINUTE": ("integer_range", (0, 59)),
        })

    for name, (rule, bounds) in raw_rules.items():
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            continue
        try:
            value = float(raw.strip().strip('"').strip("'"))
        except (TypeError, ValueError):
            errors.append(f"{name} is not numeric")
            continue
        if not math.isfinite(value):
            errors.append(f"{name} must be finite")
            continue
        if rule == "positive" and value <= 0:
            errors.append(f"{name} must be positive")
        elif rule == "positive_integer" and (
            value <= 0 or not value.is_integer()
        ):
            errors.append(f"{name} must be a positive integer")
        elif rule == "nonnegative_integer" and (
            value < 0 or not value.is_integer()
        ):
            errors.append(f"{name} must be a non-negative integer")
        elif rule == "integer_range":
            if bounds is None:  # pragma: no cover - every such rule ships bounds
                raise AssertionError(f"{name}: integer_range rule without bounds")
            low, high = bounds
            if not value.is_integer() or not low <= value <= high:
                errors.append(f"{name} must be an integer from {low} to {high}")
        elif rule == "float_range":
            if bounds is None:  # pragma: no cover - every such rule ships bounds
                raise AssertionError(f"{name}: float_range rule without bounds")
            low, high = bounds
            if not low <= value <= high:
                errors.append(f"{name} must be a number from {low:g} to {high:g}")

    lots = getattr(worker, "lots", None)
    if isinstance(lots, bool) or not isinstance(lots, int) or lots <= 0:
        errors.append("resolved lots must be a positive integer")

    max_loss = getattr(worker, "max_loss", None)
    if (
        isinstance(max_loss, bool)
        or not isinstance(max_loss, (int, float))
        or not math.isfinite(float(max_loss))
        or float(max_loss) <= 0
    ):
        errors.append("resolved max-loss must be finite and positive")

    ltp_age_bound = _runtime_setting("MARKET_DATA_MAX_LTP_AGE_SECONDS")
    if (
        isinstance(ltp_age_bound, bool)
        or not isinstance(ltp_age_bound, (int, float))
        or not math.isfinite(float(ltp_age_bound))
        or float(ltp_age_bound) <= 0
    ):
        errors.append(
            "resolved MARKET_DATA_MAX_LTP_AGE_SECONDS must be finite and positive"
        )

    start_hour = getattr(worker, "trading_start_hour", None)
    start_minute = getattr(worker, "trading_start_minute", None)
    cutoff_hour = getattr(worker, "square_off_hour", None)
    cutoff_minute = getattr(worker, "square_off_minute", None)
    # The isinstance checks sit in the SAME expression as the range checks
    # rather than behind an `all(...)` helper. A type checker cannot carry a
    # narrowing out of a generator, so the comparisons below were being read as
    # `int <= None`. Evaluation order is unchanged: every value is proved to be
    # a plain int (bool excluded) before any range is tested, and `and`
    # short-circuits exactly as `all()` did.
    if not (
        isinstance(start_hour, int)
        and not isinstance(start_hour, bool)
        and isinstance(start_minute, int)
        and not isinstance(start_minute, bool)
        and isinstance(cutoff_hour, int)
        and not isinstance(cutoff_hour, bool)
        and isinstance(cutoff_minute, int)
        and not isinstance(cutoff_minute, bool)
        and 0 <= start_hour <= 23
        and 0 <= cutoff_hour <= 23
        and 0 <= start_minute <= 59
        and 0 <= cutoff_minute <= 59
    ):
        errors.append("resolved trading start/cutoff must be valid HH:MM values")
    elif (cutoff_hour, cutoff_minute) <= (start_hour, start_minute):
        errors.append("resolved cutoff must be after the trading start")

    if normalized_prefix in _RISK_BUDGET_PREFIXES:
        budget_name = f"{normalized_prefix}_RISK_BUDGET"
        budget = _runtime_setting(budget_name)
        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or not math.isfinite(float(budget))
            or float(budget) <= 0
        ):
            errors.append(f"resolved {budget_name} must be finite and positive")
        max_lots_name = f"{normalized_prefix}_MAX_LOTS"
        max_lots = _runtime_setting(max_lots_name)
        if (
            isinstance(max_lots, bool)
            or not isinstance(max_lots, int)
            or max_lots <= 0
        ):
            errors.append(f"resolved {max_lots_name} must be a positive integer")

    if normalized_prefix == "SL_HUNTING":
        cooldown = _runtime_setting("SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES")
        if (
            isinstance(cooldown, bool)
            or not isinstance(cooldown, int)
            or cooldown < 0
        ):
            errors.append(
                "resolved SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES must be a "
                "non-negative integer"
            )

        no_new_entry_hour = getattr(worker, "no_new_entry_hour", None)
        no_new_entry_minute = getattr(worker, "no_new_entry_minute", None)
        # Same reasoning as the trading-clock check above.
        if not (
            isinstance(no_new_entry_hour, int)
            and not isinstance(no_new_entry_hour, bool)
            and isinstance(no_new_entry_minute, int)
            and not isinstance(no_new_entry_minute, bool)
            and 0 <= no_new_entry_hour <= 23
            and 0 <= no_new_entry_minute <= 59
        ):
            errors.append(
                "resolved SL Hunting no-new-entry cutoff must be a valid HH:MM value"
            )

    if normalized_prefix == "CPR_ALGO4":
        # Paper quietly falls back to TARGET / the 15:00 cutoff; live refuses.
        exit_mode_raw = _runtime_setting("CPR_ALGO4_EXIT_MODE_RAW")
        if exit_mode_raw not in CPR_ALGO4_LOGIC.EXIT_MODES:
            errors.append("CPR_ALGO4_EXIT_MODE must be TARGET or TRAIL")
        config_error = _runtime_setting("CPR_ALGO4_CONFIG_ERROR")
        if config_error:
            errors.append(f"CPR Algo 4 configuration was rejected: {config_error}")
        entry_cutoff = (
            _runtime_setting("CPR_ALGO4_ENTRY_CUTOFF_HOUR"),
            _runtime_setting("CPR_ALGO4_ENTRY_CUTOFF_MINUTE"),
        )
        start = (getattr(worker, "trading_start_hour", None), getattr(worker, "trading_start_minute", None))
        square_off = (getattr(worker, "square_off_hour", None), getattr(worker, "square_off_minute", None))
        clocks = (*entry_cutoff, *start, *square_off)
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in clocks):
            errors.append("resolved CPR Algo 4 entry cutoff must be a valid HH:MM value")
        elif not start < entry_cutoff <= square_off:
            errors.append(
                "CPR Algo 4 entry cutoff must be after the trading start and no later "
                "than the square-off"
            )

    if normalized_prefix == "BTST":
        # A malformed BTST_*_TIME runs PAPER on its default; live refuses.
        btst_config_error = _runtime_setting("BTST_CONFIG_ERROR")
        if btst_config_error:
            errors.append(f"BTST configuration was rejected: {btst_config_error}")
        # Range checks on the config the worker will actually trade with. Each
        # message is fixed vocabulary (no values), safe for logs and Telegram.
        btst_config = getattr(worker, "config", None) or _runtime_setting("BTST_CONFIG")
        errors.extend(_btst_config_range_errors(btst_config))
        last_entry = getattr(_runtime_setting("BTST_CONFIG"), "last_entry_minute", None)
        cutoff_h = getattr(worker, "square_off_hour", None)
        cutoff_m = getattr(worker, "square_off_minute", None)
        if (
            isinstance(last_entry, int)
            and isinstance(cutoff_h, int)
            and isinstance(cutoff_m, int)
            and last_entry > cutoff_h * 60 + cutoff_m
        ):
            errors.append(
                "BTST_LAST_ENTRY_TIME must not be later than BTST's "
                f"{cutoff_h:02d}:{cutoff_m:02d} square-off"
            )
        # The account audit matches a carried leg by the broker's product
        # label. Kotak, Zerodha and mStock report "NRML"; the other adapters
        # use other labels, so on them BTST's own legs could never be excused.
        if str(LIVE_BROKER) not in BTST_LIVE_BROKERS:
            errors.append("BTST live needs LIVE_BROKER KOTAK, ZERODHA or MSTOCK")
        # BTST trades the carry product while every other strategy must stay
        # on the intraday one; otherwise their orders could merge into its legs.
        if LIVE_PRODUCT_TYPE != "INTRADAY":
            errors.append("BTST live needs LIVE_PRODUCT_TYPE INTRADAY for the other strategies")
        if not _btst_book_directory_writable(_btst_book_path()):
            errors.append("BTST_BOOK_FILE directory is not writable")

    return tuple(dict.fromkeys(errors))


def _preload_and_audit_live_account(
    client: ExecutionClient, store: SharedMarketDataStore | None = None
) -> StartupExposureAudit:
    """After a successful login: preload symbols, then audit both broker books.

    Shared by the startup gate and a dashboard paper-to-live promotion so the
    two paths cannot drift apart. It never freezes entries and never arms a
    worker: callers decide what a failed audit means for them.
    """

    # Preload remains best effort, but the attempt must finish before the audit
    # so account reconciliation is always the final broker gate.
    logger.info(
        "%s login OK; downloading NSE F&O scrip master (one-time)...",
        LIVE_BROKER,
    )
    try:
        preload_ok = client.preload_scrip_master() is True
    except Exception:  # noqa: BLE001 - lazy symbol lookup remains available.
        preload_ok = False
    if not preload_ok:
        logger.warning("Scrip master preload failed; symbols will be resolved lazily on first order.")

    try:
        return _audit_live_account(client, store)
    except Exception:  # pragma: no cover - pure audit already catches broker failures.
        # This defensive boundary also uses fixed vocabulary: an SDK exception
        # can contain request headers or tokens and must never reach logs.
        return StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("Startup exposure audit failed internally.",),
            evidence=("startup_audit=indeterminate",),
        )


def _btst_live_book_legs(load: BookLoad | None) -> list[CarriedLeg]:
    """The book's LIVE legs written for this session's `LIVE_BROKER`.

    These are the only legs the account audit may ever excuse for BTST. An
    unreadable (or absent) book has none, so it excuses nothing.
    """

    if load is None or not load.readable:
        return []
    return [leg for leg in load.legs if leg.mode == "LIVE" and leg.broker == str(LIVE_BROKER)]


def _btst_declared_book_legs(load: BookLoad | None) -> dict[tuple[str, str], int]:
    """{(broker symbol, "NRML"): signed quantity} for the audit to excuse.

    Two book legs on ONE contract (possible only if a carried leg and today's
    leg picked the same strike) cannot be matched to the broker's single
    netted row leg by leg, so that contract is NOT excused: the audit then
    fails closed on it and the operator settles it by hand.
    """

    legs = _btst_live_book_legs(load)
    counts: dict[str, int] = {}
    for leg in legs:
        counts[leg.broker_symbol] = counts.get(leg.broker_symbol, 0) + 1
    declared: dict[tuple[str, str], int] = {}
    for leg in legs:
        if counts[leg.broker_symbol] > 1:
            logger.error(
                "BTST overnight book holds %d legs on %s; that contract is NOT excused "
                "from the account audit. Check it by hand.",
                counts[leg.broker_symbol],
                leg.broker_symbol,
            )
            continue
        declared[(leg.broker_symbol, "NRML")] = int(leg.quantity)
    return declared


def _btst_broker_confirmed_legs(client: ExecutionClient, load: BookLoad | None) -> dict[str, int] | None:
    """What the broker holds of the book's LIVE legs: {symbol: signed NRML qty}.

    Asked once, right after the account audit passed. Only NRML rows on a
    book symbol count; a symbol the broker does not list is simply absent
    (the restore then drops it as "closed outside the runner"). Returns None
    when the broker's answer cannot be trusted (an exception, an
    indeterminate result or a malformed row): the caller then fails closed.
    """

    symbols = {leg.broker_symbol for leg in _btst_live_book_legs(load)}
    if not symbols:
        return {}  # nothing to confirm, so do not even call the broker
    try:
        result = client.list_open_positions()
        # Default True: a result object that cannot say whether it is complete
        # is treated as NOT complete (fail closed).
        if getattr(result, "is_indeterminate", True):
            return None
        confirmed: dict[str, int] = {}
        for row in result.items:
            symbol = str(row.symbol).strip()
            quantity = row.quantity
            # A malformed quantity on ANY row (even another contract) makes the
            # whole answer indeterminate on purpose: fail closed.
            if isinstance(quantity, bool) or not isinstance(quantity, int):
                return None
            if symbol in symbols and str(row.product_type).strip().upper() == "NRML":
                confirmed[symbol] = confirmed.get(symbol, 0) + quantity
    except Exception:  # noqa: BLE001 - an SDK failure must fail closed, quietly
        return None
    # A net quantity of zero (a long and a short that cancelled) means the
    # broker holds nothing: leave the symbol out so the restore sees it as closed.
    return {symbol: quantity for symbol, quantity in confirmed.items() if quantity}


def _alert_btst_live_legs_not_excused(
    worker: BTSTWorker, load: BookLoad | None, why: str = "not a live candidate"
) -> None:
    """ERROR + alert: BTST is not armed live, yet its book holds real legs.

    Those legs are NOT excused, so the account audit (if any strategy asked
    for live) fails on them and keeps everyone on paper. Nobody manages them
    this session either, so the operator must exit them by hand. ``why`` is a
    fixed-vocabulary reason BTST is not armed (safe for logs and Telegram).
    """

    legs = _btst_live_book_legs(load)
    if not legs:
        return
    names = ", ".join(f"{leg.leg_id} {leg.broker_symbol} x{leg.quantity}" for leg in legs)
    logger.error(
        "BTST is NOT armed live this session (%s) but its overnight book holds %d LIVE "
        "leg(s) at %s: %s. They are not excused, so live trading stays off while they "
        "are open and nobody manages them. Exit them by hand.",
        why,
        len(legs),
        LIVE_BROKER,
        names,
    )
    worker._publish_btst_notice(
        {
            "action": "BTST_LEGS_UNMANAGED",
            "leg_count": len(legs),
            "direction": (
                f"BTST is not live this session ({why}); exit these carried LIVE legs by "
                "hand (live stays off while they are open): " + names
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
                for leg in legs
            ],
        }
    )


def _alert_btst_book_without_worker(
    workers: Sequence[BasePaperStrategyWorker],
    event_queue: queue.Queue | None,
) -> bool:
    """ERROR + alert when BTST is not running but its book may hold real legs.

    With `BTST_ENABLED=false` or `BTST_VIRTUAL_TRADING=false` no BTST worker
    is built, so nobody loads the overnight book: its LIVE legs would sit at
    the broker with no stop, no 09:25 exit and -- if no strategy asks for
    live, so no account audit runs -- no alert at all. This READ-ONLY check
    closes that gap: it never writes, archives or moves the book.

    Returns True when an alert was raised: the book holds LIVE legs for
    `LIVE_BROKER`, or it cannot be read (it may hold some). Does nothing
    when a BTST worker is in ``workers`` (its own startup handles the book).
    """

    if any(isinstance(worker, BTSTWorker) for worker in workers):
        return False
    try:
        load: BookLoad | None = load_overnight_book(
            _btst_book_path(), previous_session=_btst_previous_session(_ist_now().date())
        )
    except Exception:  # noqa: BLE001 - an unexpected read failure counts as unreadable
        load = None
    if load is not None and load.readable:
        legs = _btst_live_book_legs(load)
        if not legs:
            return False
        names = ", ".join(f"{leg.leg_id} {leg.broker_symbol} x{leg.quantity}" for leg in legs)
        detail = (
            f"BTST is not running this session (BTST_ENABLED or BTST_VIRTUAL_TRADING is "
            f"off) but its overnight book holds {len(legs)} LIVE leg(s) at {LIVE_BROKER}: "
            f"{names}. Nobody manages them (no stop, no 09:25 exit); exit them by hand."
        )
        leg_rows = [
            {
                "symbol": leg.broker_symbol,
                "side": "BUY",
                "right": leg.side,
                "quantity": leg.quantity,
                "leg_id": leg.leg_id,
                "mode": leg.mode,
            }
            for leg in legs
        ]
    else:
        detail = (
            "BTST is not running this session (BTST_ENABLED or BTST_VIRTUAL_TRADING is "
            "off) and its overnight book is unreadable; it may hold LIVE legs nobody "
            "manages. Check the book and the broker account by hand."
        )
        leg_rows = []
    logger.error("BTST LEGS UNMANAGED | %s", detail)
    if event_queue is not None:
        _put_runner_alert(
            event_queue,
            {
                "action": "BTST_LEGS_UNMANAGED",
                "strategy": BTSTWorker.strategy_name,
                "direction": detail,
                "reason": detail,
                "leg_count": len(leg_rows),
                "legs": leg_rows,
                "mode": "LIVE",
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "the BTST unmanaged-book alert",
        )
    return True


def _restore_btst_carried_legs_at_startup(
    workers: Sequence[BasePaperStrategyWorker],
) -> int:
    """Restore every BTST worker's overnight book; returns legs restored.

    Called by `main()` on EVERY start -- paper included -- after the live gate
    and the session bookkeeping, before any thread starts. The broker's
    confirmation from the live gate is used ONLY when the worker was armed
    live; otherwise ``live_confirmed=None``, so LIVE legs are kept in the book
    unmanaged (never paper-managed) and paper legs are restored as usual.
    """

    restored = 0
    for worker in workers:
        if not isinstance(worker, BTSTWorker):
            continue
        load = worker._startup_book_load
        if load is None:  # the live gate never looked (no live request)
            load = worker.load_startup_book()
        live_confirmed = worker._startup_live_confirmed if worker.live_trading else None
        restored += worker.restore_carried_legs(load, live_confirmed=live_confirmed)
        if live_confirmed is None:
            # BTST is not live: no leg was excused, so the account audit (not
            # this check) is what protects the operator from unmanaged legs.
            continue
        # The audit EXCUSED these legs (the broker confirmed them), yet the
        # restore could not manage them: a real position with no stop and no
        # 09:25 exit, and the excusal removed the audit's backstop. Freeze new
        # live entries for every strategy (exits stay open) and say so.
        stranded = [leg for leg in worker.unmanaged_live_legs() if leg.broker_symbol in live_confirmed]
        if stranded:
            names = ", ".join(f"{leg.leg_id} {leg.broker_symbol} x{leg.quantity}" for leg in stranded)
            reason = "BTST carried LIVE legs confirmed at the broker are unmanaged: " + names
            worker.store.execution_safety.freeze_entries(reason)
            logger.error(
                "LIVE ENTRIES FROZEN: %s. Exit them by hand; new live entries stay frozen.",
                reason,
            )
            worker._publish_btst_notice(
                {
                    "action": "BTST_LEGS_UNMANAGED",
                    "leg_count": len(stranded),
                    "direction": reason + ". New live entries are FROZEN; exit them by hand.",
                    "legs": [
                        {
                            "symbol": leg.broker_symbol,
                            "side": "BUY",
                            "right": leg.side,
                            "quantity": leg.quantity,
                            "leg_id": leg.leg_id,
                            "mode": leg.mode,
                        }
                        for leg in stranded
                    ],
                }
            )
    return restored


def _configure_startup_live_trading(
    workers: Sequence[BasePaperStrategyWorker],
    store: SharedMarketDataStore,
    *,
    master_live: bool,
    client: ExecutionClient | None,
) -> tuple[int, StartupExposureAudit | None]:
    """Enable selected live workers only after a read-only flat-account audit.

    Worker constructors default to paper, but this helper deliberately clears
    every flag again before it even reads the per-strategy switches.  Login,
    symbol-master preload and both broker-book queries therefore happen while
    no worker is capable of submitting a real entry.  The final assignments to
    ``live_trading=True`` occur only after the audit proves both books safe.
    """

    for worker in workers:
        worker.live_trading = False
    store.startup_exposure_audit = None
    store.live_session_started = False
    # BTST's book legs are excused only once BTST is proven a live candidate
    # below. Always a NEW dict (other threads read it), never mutated.
    store.overnight_declared_legs = {}

    candidate_live_workers: list[BasePaperStrategyWorker] = []
    invalid_live_evidence: list[str] = []
    for worker in workers:
        prefix = STRATEGY_ENV_PREFIX.get(worker.strategy_name)
        if prefix is None:
            logger.error(
                "No env prefix mapped for strategy %s; forcing PAPER.",
                worker.strategy_name,
            )
            continue
        if master_live and _env_bool(f"{prefix}_LIVE_TRADING", False):
            if worker.paper_only:
                # Not an error for the others: see `paper_only` in the base worker.
                logger.warning(
                    "%s cannot trade live (no order path for what it trades); it stays on PAPER. "
                    "Other strategies are not affected.",
                    worker.strategy_name,
                )
                continue
            config_errors = _live_config_errors(worker, prefix)
            if config_errors:
                logger.error(
                    "LIVE CONFIG INVALID for %s; forcing this strategy to PAPER | %s",
                    worker.strategy_name,
                    "; ".join(config_errors),
                )
                invalid_live_evidence.extend(f"{worker.strategy_name}: {error}" for error in config_errors)
                continue
            candidate_live_workers.append(worker)

    # BTST's overnight book is read ONCE here and handed to the restore later
    # (`_restore_btst_carried_legs_at_startup`). If BTST is not a live
    # candidate, none of its LIVE legs are excused: say so loudly now.
    btst_candidates: list[BTSTWorker] = []
    for worker in workers:
        if not isinstance(worker, BTSTWorker):
            continue
        worker._startup_book_load = worker.load_startup_book()
        worker._startup_live_confirmed = None
        if worker in candidate_live_workers:
            btst_candidates.append(worker)
        else:
            _alert_btst_live_legs_not_excused(worker, worker._startup_book_load)

    def _btst_candidates_not_armed(why: str) -> None:
        """Warn that each BTST live candidate's carried LIVE legs are NOT covered.

        Call this on every early-return path that leaves startup on paper.
        ``why`` is a short fixed-vocabulary reason shown in the alert.
        """
        # Startup is about to leave every strategy on paper: a BTST candidate's
        # LIVE book legs are then neither excused nor managed.
        for btst in btst_candidates:
            _alert_btst_live_legs_not_excused(btst, btst._startup_book_load, why)

    if invalid_live_evidence:
        # One malformed live-money limit invalidates the process-wide live
        # configuration.  Enabling the remaining candidates would make an
        # operator typo look only partially effective and is not fail-closed.
        audit = StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("Requested live strategy configuration was invalid.",),
            evidence=tuple(invalid_live_evidence),
        )
        store.startup_exposure_audit = audit
        store.execution_safety.freeze_entries("Requested live strategy configuration was invalid.")
        _btst_candidates_not_armed("live configuration invalid")
        return 0, audit

    if not candidate_live_workers:
        return 0, None

    if client is None:
        logger.error(
            "%d strateg(ies) requested LIVE trading but the %s execution "
            "layer is unavailable; forcing all strategies to PAPER.",
            len(candidate_live_workers),
            LIVE_BROKER,
        )
        audit = StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("Execution client was unavailable for the startup exposure audit.",),
            evidence=("execution_client=unavailable",),
        )
        store.startup_exposure_audit = audit
        store.execution_safety.freeze_entries("Startup exposure audit could not query the broker account.")
        _btst_candidates_not_armed("execution client unavailable")
        return 0, audit

    if not _live_broker_login_ok(client, purpose="startup"):
        audit = StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("Broker login failed before the startup exposure audit.",),
            evidence=("broker_login=failed",),
        )
        store.startup_exposure_audit = audit
        store.execution_safety.freeze_entries("Startup exposure audit could not query the broker account.")
        _btst_candidates_not_armed("broker login failed")
        return 0, audit

    # BTST is a clean live candidate: its own LIVE legs for this LIVE_BROKER
    # are excused by the audit below -- exactly those, at exactly their size.
    declared_book: dict[tuple[str, str], int] = {}
    for btst in btst_candidates:
        declared_book.update(_btst_declared_book_legs(btst._startup_book_load))
    store.overnight_declared_legs = declared_book

    audit = _preload_and_audit_live_account(client, store)
    store.startup_exposure_audit = audit
    if not audit.safe_to_enable_live:
        # Nothing is armed, so nothing may stay excused either.
        store.overnight_declared_legs = {}
        store.execution_safety.freeze_entries("Startup exposure audit did not prove the broker account flat.")
        _btst_candidates_not_armed("account audit failed")
        safe_reasons = " ".join(audit.reasons) or "Account state was not proven flat."
        safe_evidence = " ".join(audit.evidence) or "startup_audit=indeterminate"
        logger.error(
            "STARTUP LIVE BLOCKED by broker exposure audit | %s | %s",
            safe_reasons,
            safe_evidence,
        )
        return 0, audit

    # Reconcile BTST's book with the broker: which of its LIVE legs does the
    # broker still hold, at what size? The restore adopts exactly those and
    # drops the rest as "closed outside the runner". If the broker cannot
    # answer, nobody is armed: an excused leg must never sit unmanaged.
    confirmed_symbols: dict[str, int] = {}
    for btst in btst_candidates:
        confirmed = _btst_broker_confirmed_legs(client, btst._startup_book_load)
        if confirmed is None:
            store.overnight_declared_legs = {}
            audit = StartupExposureAudit(
                safe_to_enable_live=False,
                reasons=("BTST carried-leg reconciliation could not read the broker positions.",),
                evidence=(*audit.evidence, "btst_reconciliation=indeterminate"),
            )
            store.startup_exposure_audit = audit
            store.execution_safety.freeze_entries(
                "BTST carried-leg reconciliation could not read the broker positions."
            )
            logger.error(
                "STARTUP LIVE BLOCKED: BTST carried-leg reconciliation could not read the "
                "%s positions; every strategy stays PAPER.",
                LIVE_BROKER,
            )
            _btst_candidates_not_armed("broker positions unreadable")
            return 0, audit
        btst._startup_live_confirmed = confirmed
        confirmed_symbols.update(confirmed)
    if btst_candidates:
        # Keep excusing only legs the broker still holds at the booked size.
        store.overnight_declared_legs = {
            key: quantity
            for key, quantity in store.overnight_declared_legs.items()
            if confirmed_symbols.get(key[0]) == quantity
        }
        # store.declared_carried_symbols (set by the audit) deliberately still
        # holds the dropped contracts: the collision guard stays conservative.

    for worker in candidate_live_workers:
        worker.live_trading = True
        logger.warning(
            "LIVE TRADING ENABLED for %s -> real %s orders (product=%s).",
            worker.strategy_name,
            LIVE_BROKER,
            # The worker's own product: BTST trades the carry product.
            getattr(worker, "order_product_type", LIVE_PRODUCT_TYPE),
        )
    store.live_session_started = bool(candidate_live_workers)
    return len(candidate_live_workers), audit


def _enqueue_startup_exposure_alert(
    audit: StartupExposureAudit | None,
    event_queue: queue.Queue | None,
) -> bool:
    """Best-effort enqueue of the fixed-vocabulary startup-block alert."""

    if audit is None or audit.safe_to_enable_live or event_queue is None:
        return False
    safe_details = " ".join((*audit.reasons, *audit.evidence))
    event = {
        "action": "STARTUP_LIVE_BLOCKED",
        "strategy": "Startup Exposure Gate",
        "direction": safe_details,
        "reason": safe_details,
        "mode": "PAPER",
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return _put_runner_alert(event_queue, event, "the startup exposure alert")


def _live_promotion_refusal(
    worker: BasePaperStrategyWorker,
    store: SharedMarketDataStore,
    client: ExecutionClient | None,
    *,
    master_live: bool,
    stop_event: threading.Event,
    any_worker_live: bool,
) -> str:
    """Why ``worker`` may NOT be armed live right now, or "" when it may.

    The runtime twin of ``_configure_startup_live_trading``. It runs on the
    toggle controller's thread, never on an HTTP thread, because it may log in
    to the broker. Every answer is fixed vocabulary (plus the strategy's own
    config errors), safe for a log line, a Telegram message and the page.

    * The GLOBAL switch is the value read at startup. It stays `.env`-only:
      the dashboard can arm a strategy only inside a session that was started
      with live trading allowed.
    * The strategy's live-money limits must pass the same strict
      ``_live_config_errors`` check startup uses.
    * Any entry freeze refuses, because a freeze means unreconciled exposure.
    * Broker: if no strategy is ARMED live right now (``any_worker_live``),
      run the full startup sequence -- login, symbol preload and the
      flat-account audit. If one is, other strategies may legitimately hold
      positions, so the flat-account audit no longer applies; a fresh login
      check does. Armed workers, not ``store.live_session_started``, decide
      this: that flag also turns on for a promotion still PENDING, and an
      account that changed since that audit must be audited again.

    A refusal never freezes anything: with nothing armed there is nothing to
    protect, and the next request simply runs the whole gate again.
    """

    if not master_live:
        return "LIVE_TRADING_ENABLED was false at startup; restart with it on to allow live."
    if stop_event.is_set() or not worker.lifecycle.snapshot().entry_allowed:
        return "The strategy is shutting down."
    prefix = STRATEGY_ENV_PREFIX.get(worker.strategy_name)
    if prefix is None:
        return "No env prefix is mapped for this strategy."
    if worker.paper_only:
        return "This strategy is paper only: the runner has no live order path for what it trades."
    config_errors = _live_config_errors(worker, prefix)
    if config_errors:
        return "Live config invalid: " + "; ".join(config_errors)
    if isinstance(worker, BTSTWorker) and worker.unmanaged_live_legs():
        # Its own carried LIVE legs were never excused or managed this session
        # (BTST was not live at startup), so they would block the audit anyway.
        return (
            "BTST overnight book holds LIVE legs this session does not manage: "
            + ", ".join(f"{leg.leg_id} {leg.broker_symbol}" for leg in worker.unmanaged_live_legs())
            + ". Exit them by hand, then restart to trade BTST live."
        )
    store_frozen, _ = store.execution_safety.entry_freeze_snapshot()
    if store_frozen or worker._live_execution_frozen:
        return "Live entries are frozen pending reconciliation."
    if client is None:
        return "The live broker execution client is unavailable."

    if not _live_broker_login_ok(client, purpose=f"dashboard promotion of {worker.strategy_name}"):
        return "Broker login failed."
    if any_worker_live:
        return ""

    audit = _preload_and_audit_live_account(client, store)
    if not audit.safe_to_enable_live:
        return "Broker account not proven flat: " + (" ".join(audit.reasons) or "account state was indeterminate.")
    # From here shutdown treats the session as live: it re-logs in and checks
    # the account books, exactly as after a live startup.
    store.live_session_started = True
    return ""


def _handle_live_mode_request(
    request: LiveModeRequest,
    workers_by_name: Mapping[str, BasePaperStrategyWorker],
    store: SharedMarketDataStore,
    client: ExecutionClient | None,
    *,
    master_live: bool,
    stop_event: threading.Event,
    event_queue: queue.Queue | None,
) -> None:
    """Process one dashboard toggle on the controller thread (ADR-0021).

    It never writes ``worker.live_trading``. A request that passes the gate is
    left in the worker's slot, and the worker applies it on its own thread
    once it is flat.
    """

    worker = workers_by_name.get(request.strategy)
    if worker is None:  # the server validated the name; defensive only
        return
    live = request.target == TARGET_LIVE
    current = "LIVE" if worker.live_trading else "PAPER"
    logger.warning(
        "LIVE MODE TOGGLE requested from the dashboard | %s: %s -> %s",
        worker.strategy_name,
        current,
        request.target,
    )
    if live and not worker.live_trading:
        refusal = _live_promotion_refusal(
            worker,
            store,
            client,
            master_live=master_live,
            stop_event=stop_event,
            any_worker_live=any(w.live_trading for w in workers_by_name.values()),
        )
        if refusal:
            worker.live_mode_slot.refuse(live, refusal)
            logger.error("LIVE MODE TOGGLE REFUSED | %s | %s", worker.strategy_name, refusal)
            _enqueue_live_mode_alert(
                event_queue,
                "LIVE_MODE_REFUSED",
                worker.strategy_name,
                f"{current} -> LIVE refused: {refusal}",
                current,
            )
            return
    worker.live_mode_slot.request(live)
    _enqueue_live_mode_alert(
        event_queue,
        "LIVE_MODE_REQUESTED",
        worker.strategy_name,
        f"{current} -> {request.target} requested; applies once the strategy is flat.",
        current,
    )


_SHUTDOWN_RETRY_DELAYS_SECONDS = (1.0, 2.0, 5.0)


def _request_worker_shutdown(
    workers: Sequence[BasePaperStrategyWorker],
    reason: str,
) -> int:
    """Request flattening on every worker without setting the terminal event."""

    requested = 0
    for worker in workers:
        try:
            worker.request_worker_shutdown(reason)
            requested += 1
        except Exception as exc:  # noqa: BLE001 - one worker must not strand peers
            logger.exception(
                "Could not request coordinated shutdown for %s: %s",
                getattr(worker, "strategy_name", type(worker).__name__),
                exc,
            )
    return requested


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
