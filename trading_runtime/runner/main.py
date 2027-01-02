"""`main()`: build, run and cleanly finish one trading session.

`main()` creates the shared store and the single market-data fetcher, builds
every enabled worker, arms live trading only through the gates in
`runner/live.py`, starts the optional notifier, dashboard and position-group
monitor, then hands control to the supervisor until the session ends. Its
shutdown ORDER is a safety property that tests read from the source: flatten,
confirm flat, finalize, publish results, mark the session state clean, and
only then stop the dashboard.

Start it through `python algo.py run` or `python nifty_multi_strategy_master.py`.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from datetime import datetime

from ..config import (
    ACCESS_TOKEN,
    CLIENT_CODE,
    DASHBOARD_CHART_BARS,
    DASHBOARD_ENABLED,
    DASHBOARD_LIVE_TOGGLE_ENABLED,
    DASHBOARD_MAX_TRADE_EVENTS,
    DASHBOARD_PORT,
    DASHBOARD_REFRESH_SECONDS,
    DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS,
    GROUP_MONITOR_ENABLED,
    GROUP_MONITOR_FILE,
    LIVE_BROKER,
    MARKET_DATA_SOURCE,
    ROOT_DIR,
    SESSION_STATE_ASYNC_WRITES,
    SESSION_STATE_ENABLED,
    SESSION_STATE_FILE,
    SESSION_STATE_RESUME_ENABLED,
    SESSION_STATE_SNAPSHOT_SECONDS,
    SHUTDOWN_JOIN_SECONDS,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    TELEGRAM_ENABLED,
    DashboardEventSink,
    DashboardServer,
    DhanLogin,
    LiveModeController,
    LiveToggleRoute,
    SessionStateStore,
    _env_bool,
    dashboard_snapshot,
    execution_client,
    logger,
    parse_toggle_request,
    setup_logging,
    start_dashboard,
)
from ..market_data import (
    IST_TIMEZONE,
    DhanBrokerClient,
    SharedMarketDataStore,
    _select_market_data_fetcher_class,
)
from ..workers.atm import (
    CPRAIWorker,
    CPRAlgo3StrategyWorker,
    CPRAlgo4StrategyWorker,
    CPRStrategyWorker,
    EMATrendStrategyWorker,
    GoldmineStrategyWorker,
    HeikinAshiStrategyWorker,
    MoneyMachineStrategyWorker,
    OpeningStrikePCRVWAPATRWorker,
    ProfitShooterStrategyWorker,
    RenkoStrategyWorker,
)
from ..workers.base import (
    BasePaperStrategyWorker,
)
from ..workers.hedged import (
    Delta20HedgedSpreadWorker,
    DonchianBearishWorker,
    SupertrendBullishWorker,
)
from ..workers.signal_gen import (
    SIGNAL_GEN_WORKERS,
    STRATEGY_ENV_PREFIX,
    SLHuntingAIWorker,
)
from ..workers.straddle import (
    ShortStraddleVWAPWorker,
)
from ..workers.strangle import (
    LongStrangleWorker,
)
from .dashboard import (
    _dashboard_chart_instruments,
    _dashboard_chart_series,
    _dashboard_document,
    _dashboard_history_pages,
    _DashboardChartCache,
    _restore_session_bookkeeping,
    _resume_open_positions,
)
from .live import (
    _alert_btst_book_without_worker,
    _configure_startup_live_trading,
    _cpr_ai_startup_errors,
    _enqueue_startup_exposure_alert,
    _handle_live_mode_request,
    _optional_btst_workers,
    _optional_ema_swing_workers,
    _restore_btst_carried_legs_at_startup,
    _strategy_virtual_trading_enabled,
)
from .reporting import (
    TelegramMessageWorker,
)
from .session import (
    _session_state_snapshots,
)
from .supervisor import (
    _build_position_group_monitor,
    _finalize_flat_session,
    _remove_published_session_state,
    _start_and_supervise_runtime_threads,
    _wait_for_position_group_monitor,
    _wait_for_shutdown_account_flat,
)


def main() -> None:
    """
    Wire up the central fetcher plus all the strategy worker threads.

    Architecture summary:
    1. Configure logging (root logger so every thread benefits).
    2. Change working directory to the repo root so relative paths
       (instrument master, log files) stay valid no matter where the
       script is launched from.
    3. Build the shared store and shared stop signal.
    4. Build one fetcher and all the workers.
    5. Start the fetcher first so workers see fresh data on their first poll.
    6. Supervise: wait until workers flatten or Ctrl+C requests flattening.
    7. Prove broker books flat, then finalize and signal terminal shutdown.

    The MAIN thread does NOT trade. It is purely a supervisor.
    """
    setup_logging()
    logger.info(
        "Trading clock pinned to Asia/Kolkata; host timezone cannot shift market cutoffs."
    )
    os.chdir(ROOT_DIR)

    # Credentials must come from `.env` (or the shell env). We never carry
    # in-code defaults for these because they are secrets.
    if not ACCESS_TOKEN or not CLIENT_CODE:
        raise ValueError(
            "DHAN_ACCESS_TOKEN must be set in "
            "Multithreading/dependencies/.env. If you have an API Key + "
            "API Secret but no access token yet, run:\n"
            "    python Multithreading/dependencies/dhan_token_setup.py\n"
            "If the token is not a JWT with a dhanClientId claim, also set "
            "DHAN_CLIENT_CODE."
        )

    # Fail fast if the access token is invalid / expired. The user_profile
    # endpoint is cheap and gives us a clear early error instead of a
    # confusing failure inside an OHLC fetch later.
    try:
        DhanLogin(CLIENT_CODE).user_profile(ACCESS_TOKEN)
    except Exception as exc:
        raise ValueError(
            "DHAN_ACCESS_TOKEN failed validation against /v2/profile: "
            f"{exc}\nIf the token has expired, regenerate it with:\n"
            "    python Multithreading/dependencies/dhan_token_setup.py"
        ) from exc

    logger.info(
        "Starting NIFTY Multi Strategy MASTER paper runner (dhanhq) | "
        "ATM single-leg family (24): 10 core - Renko 1m, EMA 5m, HeikinAshi 1m, "
        "ProfitShooter 5m, Goldmine 5m, MoneyMachine 5m, OpeningStrike 5m "
        "PCR/VWAP/ATR, CPR 5m, CPR Algo 3 5m (multi-instrument), CPR Algo 4 5m (SRSI/VWAP); "
        "+ 13 TradingBot ports (%dm) - SMA Crossover, "
        "Bollinger Bands, Keltner Squeeze, Mean Reversion Z-Score, ML Ensemble, "
        "Multi-Timeframe, Opening Range Breakout, Parabolic SAR, RSI Divergence, "
        "RSI Reversal, Stochastic, Supertrend, Volatility Breakout; "
        "+ Regime Adaptive (ADX router: opening-range breakout / VWAP fade). "
        "Hedged Puts family (2): Supertrend 3m PE, Donchian 5m CE. "
        "Delta-0.2 family (1): Delta20 09:20 reference, dual-side. "
        "Long Strangle family (1): 09:30 OTM1 CE+PE, two independent legs. "
        "Short Straddle family (1): 5m ATM CE+PE sold below their own VWAP.",
        SIGNAL_GEN_WORKERS[0].derived_timeframe_minutes,
    )

    broker = DhanBrokerClient(CLIENT_CODE, ACCESS_TOKEN)
    store = SharedMarketDataStore()
    stop_event = threading.Event()

    # One producer (fetcher) serves the approximately 29 core consumers plus
    # independently opt-in SL Hunting and CPR Codex AI agents. Per-strategy
    # virtual gates determine the final consumer set. The producer class comes from
    # MARKET_DATA_SOURCE: REST polling (default) or the Dhan websocket feed;
    # unknown values fail closed to REST inside the selector.
    fetcher_cls = _select_market_data_fetcher_class()
    logger.info(
        "Market data source: %s -> %s", MARKET_DATA_SOURCE, fetcher_cls.__name__
    )
    fetcher = fetcher_cls(store, stop_event, broker)

    # ----- ATM single-leg family: each BUYS the ATM CE (LONG) / PE (SHORT) of the
    #       next-next expiry. All of these subclass AtmSingleLegStrategyWorker. -----
    # Annotated to the shared base: the list starts with ATM single-leg
    # workers but the hedged, Delta-0.2 and strangle families are appended
    # below, so inferring from the first element would fix it too narrowly.
    workers: list[BasePaperStrategyWorker] = [
        # 8 "core" ATM strategies authored directly in this repo.
        RenkoStrategyWorker(store, stop_event, broker),
        EMATrendStrategyWorker(store, stop_event, broker),
        HeikinAshiStrategyWorker(store, stop_event, broker),
        ProfitShooterStrategyWorker(store, stop_event, broker),
        # Goldmine & Money Machine: sibling Subhamoy 5-min strategies, both with
        # Profit-Shooter-style dynamic (risk-budget) position sizing.
        GoldmineStrategyWorker(store, stop_event, broker),
        MoneyMachineStrategyWorker(store, stop_event, broker),
        # Opening-Strike PCR/VWAP/ATR also runs ATM single-leg, but it is
        # additionally driven by intraday option-chain OI flow.
        OpeningStrikePCRVWAPATRWorker(store, stop_event, broker),
        # CPR (Central Pivot Range): directional ATM single-leg on 5-min candles.
        CPRStrategyWorker(store, stop_event, broker),
        # CPR Algo 3: multi-instrument (spot + ITM CE + ITM PE observation); trades
        # the ATM CE/PE next-next expiry like the rest of this family.
        CPRAlgo3StrategyWorker(store, stop_event, broker),
        # CPR Algo 4: the deterministic Intraday SRSI VWAP playbook (09:25 day
        # type -> Stochastic RSI reversals or VWAP pullbacks) on 5-min candles.
        CPRAlgo4StrategyWorker(store, stop_event, broker),
    ]
    # Same family, different sources: the 13 TradingBot ports and the Regime
    # Adaptive router are ALSO AtmSingleLegStrategyWorker subclasses (built from a
    # shared factory), so they belong here next to the core ATM strategies rather
    # than in a family of their own.
    workers.extend(worker_cls(store, stop_event, broker) for worker_cls in SIGNAL_GEN_WORKERS)

    workers += [
        # ----- Hedged Puts family: each picks current-week CE/PE by target premium. -----
        SupertrendBullishWorker(store, stop_event, broker),
        DonchianBearishWorker(store, stop_event, broker),
        # ----- Delta-0.2 family: dual-side hedged spread driven by option-chain Greeks. -----
        Delta20HedgedSpreadWorker(store, stop_event, broker),
        # ----- Long Strangle family: time-based, BUY OTM1 CE+PE, two independent legs. -----
        LongStrangleWorker(store, stop_event, broker),
        # ----- Short Straddle family: SELLS the ATM weekly CE+PE below their own VWAP. -----
        ShortStraddleVWAPWorker(store, stop_event, broker),
    ]

    # ----- SL Hunting AI agent (optional): LLM-driven ATM single-leg. Appended
    #       only when the agent module loaded AND SL_HUNTING_ENABLED is set. Stays
    #       paper unless SL_HUNTING_LIVE_TRADING + LIVE_TRADING_ENABLED are both on
    #       (the live-wiring below applies the same double-gate as every strategy).
    if SLHuntingAIWorker is not None:
        # Constructing this worker builds the agent, which validates its own
        # system prompt (size cap) and reads the optional lessons / pre-open note.
        # Any failure there must disable the OPTIONAL agent only -- never take the
        # other strategies down with it. Without this guard an over-long prompt
        # raises straight out of main() and the whole runner fails to start.
        try:
            workers.append(SLHuntingAIWorker(store, stop_event, broker))
        except Exception as exc:  # noqa: BLE001 - optional strategy, never fatal
            logging.getLogger(__name__).error(
                "SL Hunting AI worker could not be created (%s); continuing WITHOUT it. "
                "Every other strategy is unaffected.",
                exc,
                exc_info=True,
            )

    # ----- CPR Codex AI agent (optional): independent five-minute worker.
    # Ordinary CPR, CPR Algo 3, and Regime Adaptive remain independently
    # constructible and may run beside it; the shared startup audit and
    # per-strategy gates apply normally. Construction failures are isolated so
    # a missing SDK/auth prerequisite cannot stop deterministic workers or their
    # mechanical exits.
    if _env_bool("CPR_AI_ENABLED", False):
        cpr_ai_errors = _cpr_ai_startup_errors()
        if cpr_ai_errors:
            logger.error(
                "CPR AI worker omitted due to invalid configuration | %s",
                "; ".join(cpr_ai_errors),
            )
        else:
            try:
                workers.append(CPRAIWorker(store, stop_event, broker))
            except Exception as exc:  # noqa: BLE001 - optional strategy, never fatal
                logger.error(
                    "CPR AI worker could not be created (%s); continuing without it.",
                    type(exc).__name__,
                    exc_info=True,
                )

    # ----- BTST (optional): buy-today-sell-tomorrow option buying. Built only
    #       when BTST_ENABLED=true; isolated like the agents above.
    workers.extend(_optional_btst_workers(store, stop_event, broker))

    # ----- EMA Swing (optional, paper only): index and share futures held for days.
    #       Built only when EMA_SWING_ENABLED=true; it restores its own trades.
    workers.extend(_optional_ema_swing_workers(store, stop_event, broker))

    # -------------------------------------------------------------------------
    # Per-strategy virtual (paper) trading gate.
    # -------------------------------------------------------------------------
    # Drop any strategy whose <PREFIX>_VIRTUAL_TRADING is false so its thread is
    # never started (and thus never live-gated, wired to Telegram, joined, or in
    # the EOD summary -- filtering this one list handles all of that uniformly).
    # Default is true: everything runs. There is intentionally no master switch.
    enabled_workers: list[BasePaperStrategyWorker] = []
    disabled_workers: list[BasePaperStrategyWorker] = []
    for worker in workers:
        target = enabled_workers if _strategy_virtual_trading_enabled(worker.strategy_name) else disabled_workers
        target.append(worker)
    for worker in disabled_workers:
        logger.warning(
            "VIRTUAL TRADING DISABLED for %s (%s_VIRTUAL_TRADING=false); thread will NOT start.",
            worker.strategy_name, STRATEGY_ENV_PREFIX.get(worker.strategy_name, "?"),
        )
    workers = enabled_workers
    if not workers:
        logger.warning("No strategies enabled for virtual trading; nothing will run this session.")

    # -------------------------------------------------------------------------
    # Decide which strategies trade for real vs on paper.
    # -------------------------------------------------------------------------
    # A strategy trades LIVE only if TWO switches are both on:
    #   1) the global master switch LIVE_TRADING_ENABLED, and
    #   2) that strategy's own <PREFIX>_LIVE_TRADING flag.
    # This double-gate is a safety net: one switch can't accidentally send
    # everything live. We work out the candidates ONCE here (not inside the
    # threads), then enable them only after the broker books prove startup flat.
    # Default stays paper; an unmapped strategy is always left on paper.
    # Real orders go to whichever broker LIVE_BROKER selected (see execution_client).
    master_live = _env_bool("LIVE_TRADING_ENABLED", False)
    # Candidate selection, broker login, symbol preload and both account-book
    # reads all happen while every worker remains paper-only.  Only the final,
    # safe audit result enables the intended candidate workers.
    live_count, _startup_audit = _configure_startup_live_trading(
        workers,
        store,
        master_live=master_live,
        client=execution_client,
    )

    if master_live:
        logger.warning(
            "LIVE_TRADING_ENABLED=true (broker=%s): %d of %d strategies will place REAL orders.",
            LIVE_BROKER, live_count, len(workers),
        )
    else:
        logger.info(
            "Live trading master switch OFF (LIVE_TRADING_ENABLED=false); all strategies PAPER."
        )

    # Optional Telegram notifier: a queue-based consumer thread that posts a
    # message on every entry/exit from ANY worker. Wired only when the .env
    # flag is on AND credentials are present; otherwise workers keep their
    # default `trade_event_queue = None` and publish_trade_event() is a no-op.
    telegram_worker = None
    trade_event_queue: queue.Queue | None = None
    if TELEGRAM_ENABLED and TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        trade_event_queue = queue.Queue(maxsize=1000)
        for worker in workers:
            worker.trade_event_queue = trade_event_queue
        telegram_worker = TelegramMessageWorker(
            trade_event_queue, stop_event, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
        )
        logger.info("Telegram notifications ENABLED (chat id configured: %s).", bool(TELEGRAM_CHAT_ID))
    elif TELEGRAM_ENABLED:
        logger.warning(
            "TELEGRAM_ENABLED=true but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID is blank; "
            "running WITHOUT Telegram notifications."
        )
    else:
        logger.info("Telegram notifications disabled (TELEGRAM_ENABLED=false).")

    # The startup audit necessarily runs before notification wiring. Its
    # immutable result remains on the store and is emitted now, if a Telegram
    # queue exists, without exposing raw broker payloads or identifiers.
    _enqueue_startup_exposure_alert(_startup_audit, trade_event_queue)
    # BTST not built this session (disabled or virtual trading off): nobody
    # would ever read its overnight book, so say loudly if it holds real legs.
    _alert_btst_book_without_worker(workers, trade_event_queue)

    # -------------------------------------------------------------------------
    # Crash-durable session state.
    # -------------------------------------------------------------------------
    # Wired AFTER the live-trading decision so each worker's recorded mode is
    # the real one, and after the startup audit so a resumed position can never
    # precede the broker-flat proof.  Store construction first archives the
    # exact previous file and exposes its parsed document as ``previous_state``.
    # Same-day P&L bookkeeping is always restored; open paper exposure remains
    # opt-in and passes the narrower validation below.
    session_state: SessionStateStore | None = None
    if SESSION_STATE_ENABLED:
        try:
            session_state = SessionStateStore(
                SESSION_STATE_FILE,
                session_date=datetime.now(IST_TIMEZONE).date(),
                snapshot_interval_seconds=SESSION_STATE_SNAPSHOT_SECONDS,
                log=logger,
            )
            previous_state = session_state.previous_state
            carried = _restore_session_bookkeeping(workers, previous_state)
            if carried:
                logger.warning(
                    "SESSION BOOKKEEPING: carried same-day realized P&L into %d "
                    "worker(s) before entries were allowed.",
                    carried,
                )
            if SESSION_STATE_RESUME_ENABLED and previous_state is not None:
                resumed = _resume_open_positions(workers, previous_state)
                if resumed:
                    logger.warning(
                        "SESSION RESUME: restored %d open paper position(s) from %s. "
                        "Verify each against your own records before trusting the position.",
                        resumed,
                        session_state.archive_path or SESSION_STATE_FILE,
                    )
            for worker in workers:
                worker.session_state = session_state
            # One immediate write so the file exists (and is stamped with this
            # session's date) even if the process dies before the first trade.
            session_state.update_worker_snapshot(_session_state_snapshots(workers), force=True)
            if SESSION_STATE_ASYNC_WRITES:
                # Started AFTER the first snapshot so the file exists before any
                # background writing begins.
                session_state.start_durable_writer()
            logger.info(
                "Session state persistence ENABLED -> %s (snapshot every %.0fs, "
                "resume=%s, async_writes=%s).",
                SESSION_STATE_FILE, SESSION_STATE_SNAPSHOT_SECONDS,
                SESSION_STATE_RESUME_ENABLED, SESSION_STATE_ASYNC_WRITES,
            )
        except Exception:  # noqa: BLE001 - reporting must never stop a session
            session_state = None
            logger.exception(
                "Could not start session state persistence at %s; trading continues "
                "WITHOUT crash recovery for this session.", SESSION_STATE_FILE,
            )
    else:
        logger.info("Session state persistence disabled (SESSION_STATE_ENABLED=false).")

    # BTST's overnight book: restored on EVERY start (paper too), after the
    # live gate reconciled it with the broker and after the same-day P&L
    # bookkeeping above, and before any worker thread starts polling.
    btst_restored = _restore_btst_carried_legs_at_startup(workers)
    if btst_restored:
        logger.warning("BTST: restored %d carried leg(s) from the overnight book.", btst_restored)

    # -------------------------------------------------------------------------
    # Optional read-only monitoring dashboard (loopback only).
    # -------------------------------------------------------------------------
    # Started HERE because everything it needs is now settled -- the
    # virtual-trading filter has run, live modes are decided, session state is
    # wired -- and, critically, no worker thread has started yet, so its event
    # sink is attached before the first trade event can be published.
    #
    # It is structurally incapable of affecting trading: GET-only, bound to
    # 127.0.0.1, cache-only reads, on its own daemon threads. Any failure here
    # detaches it completely and the session continues without it.
    dashboard: DashboardServer | None = None
    dashboard_sink: DashboardEventSink | None = None
    live_mode_controller: LiveModeController | None = None
    if DASHBOARD_ENABLED and not (1024 <= DASHBOARD_PORT <= 65535):
        logger.warning(
            "DASHBOARD_PORT=%s is outside 1024-65535; the monitoring dashboard is "
            "disabled for this session.", DASHBOARD_PORT,
        )
    elif DASHBOARD_ENABLED:
        try:
            dashboard_sink = DashboardEventSink(maxlen=DASHBOARD_MAX_TRADE_EVENTS)
            if session_state is not None:
                # ONE snapshot read, at startup, so a same-day restart still
                # shows the trades carried forward from the earlier process.
                # Never on a tick: snapshot() serializes the whole document
                # under the lock record_trade_event needs, and that lock is
                # taken by trading threads on the exit path.
                dashboard_sink.seed(session_state.snapshot().get("trades") or [])
            for worker in workers:
                worker.dashboard_event_sink = dashboard_sink
            chart_caches = {
                instrument: _DashboardChartCache(max_bars=DASHBOARD_CHART_BARS)
                for instrument in _dashboard_chart_instruments()
            }
            live_toggle_route: LiveToggleRoute | None = None
            if DASHBOARD_LIVE_TOGGLE_ENABLED:
                workers_by_name = {worker.strategy_name: worker for worker in workers}
                live_mode_controller = LiveModeController(
                    lambda request: _handle_live_mode_request(
                        request,
                        workers_by_name,
                        store,
                        execution_client,
                        master_live=master_live,
                        stop_event=stop_event,
                        event_queue=trade_event_queue,
                    )
                )
                live_mode_controller.start()
                live_toggle_route = LiveToggleRoute(
                    parse=parse_toggle_request,
                    submit=live_mode_controller.submit,
                    strategies=frozenset(workers_by_name),
                )
            dashboard = start_dashboard(
                live_toggle=live_toggle_route,
                port=DASHBOARD_PORT,
                refresh_seconds=DASHBOARD_REFRESH_SECONDS,
                builder=lambda: _dashboard_document(
                    workers, store, dashboard_sink, chart_caches
                ),
                chart_builder=lambda instrument: _dashboard_chart_series(
                    chart_caches[instrument], instrument=instrument
                ),
                history_builder=_dashboard_history_pages,
                renderer=dashboard_snapshot.render_document_bytes,
                log=logger,
            )
            if dashboard is not None and live_toggle_route is not None:
                logger.warning(
                    "Monitoring dashboard at %s (refresh %.2fs) with the LIVE/PAPER "
                    "TOGGLE ON: one guarded POST can request a strategy mode change. "
                    "It cannot place, cancel or modify an order.",
                    dashboard.url, DASHBOARD_REFRESH_SECONDS,
                )
            elif dashboard is not None:
                logger.info(
                    "Monitoring dashboard READ-ONLY at %s (refresh %.2fs). It serves GET "
                    "only and cannot place, cancel or modify an order.",
                    dashboard.url, DASHBOARD_REFRESH_SECONDS,
                )
            else:
                for worker in workers:
                    worker.dashboard_event_sink = None
                dashboard_sink = None
                if live_mode_controller is not None:
                    live_mode_controller.stop()
        except Exception:  # noqa: BLE001 - a monitor must never stop a session
            dashboard = None
            dashboard_sink = None
            for worker in workers:
                worker.dashboard_event_sink = None
            if live_mode_controller is not None:
                live_mode_controller.stop()
            logger.exception(
                "Could not start the monitoring dashboard; trading continues without it."
            )
    else:
        logger.info("Monitoring dashboard disabled (DASHBOARD_ENABLED=false).")

    # -------------------------------------------------------------------------
    # Optional position-group target monitor (real orders on carried positions).
    # -------------------------------------------------------------------------
    # Built after Telegram so its alerts have a queue, and started just before
    # the fetcher: its first ticks simply see no fresh prices yet. A failure here
    # disables the monitor only -- never the strategies.
    group_monitor = None
    if GROUP_MONITOR_ENABLED:
        try:
            group_monitor = _build_position_group_monitor(
                store, trade_event_queue, quote_broker=broker
            )
            group_monitor.start()
            logger.warning(
                "Position-group monitor ENABLED (%s): groups reaching their target are "
                "squared off with REAL orders.", GROUP_MONITOR_FILE,
            )
        except Exception:  # noqa: BLE001 - an optional monitor must never stop a session
            group_monitor = None
            logger.exception("Could not start the position-group monitor; continuing without it.")
    else:
        logger.info("Position-group monitor disabled (GROUP_MONITOR_ENABLED=false).")

    natural_eod = _start_and_supervise_runtime_threads(
        fetcher,
        telegram_worker,
        workers,
        session_state=session_state,
    )
    # No more toggles once shutdown begins: a request queued now is dropped,
    # and a worker past RUNNING never applies one anyway.
    if live_mode_controller is not None:
        live_mode_controller.stop()

    # Even after every local owner reaches STOPPED, the execution ledger gets
    # one process-wide proof. Unresolved RUNNER exposure keeps this process
    # alive on 1/2/5-second capped retries; no logout, result write, or refresh
    # occurs. Account-level books (which may hold the operator's own manual
    # positions) are then checked once and reported as a warning, not a block.
    _wait_for_shutdown_account_flat(
        store,
        execution_client,
        event_queue=trade_event_queue,
    )
    finalization = _finalize_flat_session(
        workers,
        store,
        execution_client,
        trade_event_queue=trade_event_queue,
        natural_eod=natural_eod,
        group_monitor=group_monitor,
    )
    while not finalization:
        _wait_for_shutdown_account_flat(
            store,
            execution_client,
            event_queue=trade_event_queue,
        )
        finalization = _finalize_flat_session(
            workers,
            store,
            execution_client,
            trade_event_queue=trade_event_queue,
            natural_eod=natural_eod,
            group_monitor=group_monitor,
        )

    # Every runner-owned book is proven flat, so open positions must not resume.
    # Sheet publication is a separate flag: a Ctrl+C shutdown or Google outage
    # can be locally clean while its figures still need export/reconciliation.
    if session_state is not None:
        # Drain the background writer FIRST so an orderly end of day is exactly
        # as durable as the synchronous path: every recorded trade must be on
        # disk before the clean-shutdown flag claims the session finished well.
        if not session_state.stop_durable_writer():
            logger.error(
                "Session state writer did not drain cleanly; the durable file may be "
                "missing the last trade event(s). Their log lines remain, and the "
                "EOD Sheet parses those."
            )
        session_state.update_worker_snapshot(_session_state_snapshots(workers), force=True)
        session_state.mark_clean_shutdown(
            results_published=finalization.results_published,
        )
    _remove_published_session_state(
        session_state, finalization, natural_eod=natural_eod
    )

    # The position-group monitor outlives the strategies (it watches carried
    # positions until GROUP_MONITOR_STOP_TIME) but needs the fetcher and the
    # notifier, so it is waited for AFTER the unchanged end-of-day sequence above
    # and BEFORE they are released -- and before the dashboard, so the page stays
    # up for as long as anything in this process can still place an order.
    _wait_for_position_group_monitor(group_monitor, natural_eod=natural_eod)

    # Stopped only NOW: the flatten, the broker-confirmed-flat wait, the
    # finalization, the Google Sheet write and mark_clean_shutdown have all
    # already run, so the dashboard cannot have delayed any of them -- and the
    # operator could watch the whole reconciliation happen. Its threads are
    # daemons, so the timeout is a courtesy, not something exit depends on.
    if dashboard is not None:
        try:
            dashboard.stop(timeout=DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS)
            logger.info("Monitoring dashboard stopped.")
        except Exception:  # noqa: BLE001 - shutdown must not hinge on a monitor
            logger.exception(
                "Monitoring dashboard did not stop cleanly; the process still exits."
            )

    # Only a fully finalized flat session may release the fetcher/notifier.
    stop_event.set()
    for worker in workers:
        worker.join(timeout=SHUTDOWN_JOIN_SECONDS)
    fetcher.join(timeout=SHUTDOWN_JOIN_SECONDS)
    if telegram_worker is not None:
        telegram_worker.join(timeout=SHUTDOWN_JOIN_SECONDS)

    supervised_threads = [fetcher, telegram_worker, group_monitor, *workers]
    alive_threads = [
        thread.name for thread in supervised_threads if thread is not None and thread.is_alive()
    ]
    if alive_threads:
        logger.warning(
            "Session was broker-confirmed flat, but some threads did not exit "
            "within the terminal shutdown window: %s",
            alive_threads,
        )
    else:
        logger.info("All threads exited after broker-confirmed flat finalization.")


if __name__ == "__main__":
    main()

# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
