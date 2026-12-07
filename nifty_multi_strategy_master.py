"""
================================================================================
NIFTY Multi-Strategy Front Test - Master Runner
================================================================================

WHAT THIS FILE IS (read this first if you have never seen this code base)
------------------------------------------------------------------------
This is a single multi-threaded paper-trading runner that combines a core roster
plus independently opt-in NIFTY agents behind ONE shared market-data fetcher. It started as
the union of two earlier files plus one Greeks-driven addition:

  1. "Nifty Multi Strategy Front Test - DhanHQ ATM Options.py"
       - 4 strategies that trade single-leg ATM options of the
         next-next NIFTY expiry, BUY-only:
           * Renko          (1-min source)
           * EMA Trend      (1-min source, locally resampled to 5-min)
           * Heikin Ashi    (1-min source)
           * Profit Shooter (1-min source, locally resampled to 5-min)

  2. "Nifty Supertrend Front Test - DhanHQ Hedged Puts.py"
       - 2 strategies that trade two-leg HEDGED option spreads of the
         current-week NIFTY expiry. Strike selection here is by
         "live premium closest to a target":
           * Supertrend Bullish: SELL ~Rs.160 PE + BUY ~Rs.10 PE
                                 (locally resampled to 3-min)
           * Donchian   Bearish: SELL ~Rs.160 CE + BUY ~Rs.10 CE
                                 (locally resampled to 5-min)

  3. Delta-0.2 Hedged Spread (this file only)
       - 1 strategy that runs TWO independent hedged spreads at once
         (one CE side, one PE side) of the current-week expiry. Strike
         selection is by Greek (delta), not by premium:
           * At 09:20 IST it pulls the live option chain, picks the CE
             with delta closest to +0.20 and the PE with delta closest
             to -0.20, and stores their LTPs as reference premiums.
           * A side enters when its monitored leg's LTP drops 5% below
             the reference: SELL the monitored strike, BUY the strike
             4 strikes further OTM (CE: higher; PE: lower) as a hedge.
           * Per-side exit at 3x the reference; strategy-wide max-loss
             of Rs.5000/lot; force exit at 15:20.

Since that union, FOUR more single-leg ATM strategies were added directly to
this master file -- Goldmine, Money Machine (both 5-min, Subhamoy folder),
Opening Strike PCR/VWAP/ATR (5-min), and CPR (5-min) -- which brought the runner
to eleven strategies (8 ATM single-leg + 2 Hedged Puts + 1 Delta-0.2).

Most recently, THIRTEEN more single-leg ATM strategies were added -- ports of the
public TradingBot project (kept in the "Signal Generators" folder), built
from one shared factory: SMA Crossover, Bollinger Bands, Keltner Squeeze, Mean
Reversion Z-Score, ML Ensemble, Multi-Timeframe, Opening Range Breakout, Parabolic
SAR, RSI Divergence, RSI Reversal, Stochastic, Supertrend, and Volatility
Breakout. They are the SAME ATM single-leg family (a LONG buys the ATM CE, a SHORT
the ATM PE). (ML Ensemble needs scikit-learn.)

Two more were then added. CPR Algo 3 is a multi-instrument "CPR basic setup" ATM
worker: it watches the spot PLUS a ~ITM CE and a ~ITM PE of the current-week expiry
and only fires when VWAP and the CPR band align across all three, but it still
trades the ATM CE/PE of the next-next expiry like the rest of the ATM family. The
Long Strangle worker is a time-based two-leg BUY of the OTM1 weekly CE+PE, with
independent per-leg trailing stops and momentum re-entry.

Newest is Regime Adaptive, a port from a DIFFERENT public project
(workratananmol-hub/nifty-options-paper-trading-bot, MIT). It is one ATM
single-leg worker that switches RULE on ADX: an opening-range breakout when the
market trends, a fade back to VWAP when it ranges, and no trade at all when ADX
is missing. Everything for it lives in "Signal Generators/Regime Adaptive Strategy/";
its two candidate rules sit there in "regime_candidates.py"
as library code with no worker of their own, so the router can never double up on
a candidate's signal. Read that folder's REGIME_PORTING_NOTES.md before
enabling it live: this runner has no volume, so its VWAP is an equal-weight proxy.

CPR Algo 4 followed: the operator's "Intraday SRSI VWAP" playbook with every
decision made by fixed rules -- the same ideas the optional CPR Codex AI Agent
below judges with a model. The 09:25 close against [MIN(S1, PDL), MAX(R1, PDH)]
fixes the day type: SIDEWAYS days trade Stochastic RSI reversals, TRENDING days
trade VWAP pullbacks and flip direction on swing structure. It trades the ATM
CE/PE of the next-next expiry like the rest of the family; its broker-free
engine lives in "Signal Generators/CPR Strategy/cpr_algo4_signal_generator.py"
and the backtest drives exactly the same code.

Together they form an approximately TWENTY-EIGHT-strategy core roster: 24 ATM
single-leg + 2 Hedged Puts + 1 Delta-0.2 + 1 Long Strangle. Per-strategy virtual
gates decide which subset actually runs.

Two OPTIONAL agents can be independently opted in alongside that core roster.
One is the SL Hunting AI Agent
(under "Signal Generators/SL Hunting AI Agent/"). Unlike every other strategy it
is LLM-driven -- a Claude agent (claude-agent-sdk, on your Claude subscription)
decides once per completed 1-min bar (the method's native timeframe) via in-process
tools -- with optional BankNIFTY cross-confirmation fetched per bar (like CPR Algo 3)
and fail-closed hard-budget sizing -- then acts through this runner's own
enter_position/exit_position (so it is just another ATM single-leg member of the
family). It stops opening NEW positions after 10:30
(SL_HUNTING_NO_NEW_ENTRY_HOUR default 10 and SL_HUNTING_NO_NEW_ENTRY_MINUTE
default 30); that is NOT a square-off -- open positions, their stop/target, and the
15:15 square-off are all unaffected, and when flat past the cutoff it skips the LLM
call entirely. It is OFF by default; SL_HUNTING_ENABLED=true includes it, and its
optional deps (claude-agent-sdk, pydantic) are imported behind try/except so a missing
dep simply disables it without touching the rest of the runner. It can also learn from
its own trades (v3): a per-trade journal feeds an off-loop reflection coach that
proposes lessons, which the operator promotes into lessons.json and the agent injects
only when SL_HUNTING_LESSONS_ENABLED (human-gated, paper-first, off by default).
The other is the CPR Codex AI Agent, an independent five-minute Trend-Day Rider:
the host flags trend-day candidates, Codex may only accept or veto them (and judge
premise exits), and every entry sells the opposite current-week ATM option.
When both optional agents are enabled, the configured roster can reach approximately
30 workers; enable and virtual-trading gates keep the running total configuration-dependent.

EXPIRY RULES (the explicit if-else the user asked for)
------------------------------------------------------
Different strategies pick different expiries. Rather than burying this
in a single overloaded method, every worker is explicit about which
expiry rule it uses:

    if strategy belongs to the "Hedged Puts" family, is the Long Strangle,
    is SL Hunting's NIFTY leg (SLH-008), or is a CPR AI (Trend-Day Rider) entry
        -> use OptionsContractResolver.get_current_week_expiry()
           (the FIRST expiry on or after today)
    else
        -> use OptionsContractResolver.get_target_expiry()
           (the SECOND expiry on or after today, i.e. "next-next")

ATM workers select this via the `_entry_expiry()` hook, which returns None
(= the resolver's next-next default) unless a subclass overrides it.

(CPR Algo 3 is "else" -- it TRADES the next-next ATM -- even though its read-only
observation legs use the current-week expiry. CPR Algo 4 also remains "else".)

One deliberate exception (BNF-001): the SL Hunting BankNIFTY MIRROR leg uses
OptionsContractResolver.get_nearest_monthly_expiry() -- the NEAREST BankNIFTY
monthly expiry, which it NEVER rolls forward. BankNIFTY lists only monthly
series, so "next-next" would park an intraday mirror in the illiquid second
month out.

BNF-002 (2026-07-23): the mirror also never rolls to the NEXT month in expiry
week, because Kotak rejects MIS (intraday) orders on next-month contracts and
the live mirror leg kept failing to fire. Expiry week is handled on the STRIKE
axis instead -- inside SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS the mirror buys a
deep ITM strike (get_itm_option) whose value is mostly intrinsic, rather than a
near-expiry ATM contract that is almost pure decaying time premium.

SLH-008 (2026-07-29): the same Kotak RMS rule reached the NIFTY leg -- MIS is
allowed only on the current WEEKLY or the monthly contract, and "next-next"
is neither in roughly three weeks out of four, so live entries were rejected
and silently fell back to paper. The NIFTY leg therefore also trades the
current-week expiry now. Beyond the broker, it is the right instrument: this
strategy holds for minutes, and its whole knowledge base is distilled from a
trader who is always in the near/expiring series.

Both methods live on the same resolver so the choice is one line at
the call site. That keeps the rule visible in the code and easy to
audit later without chasing a hidden flag.

STRIKE RULES (also explicit per family)
---------------------------------------
- ATM family (the 24 core ATM workers plus any optional ATM agents) ->
  resolver.get_atm_option(spot, dir).
  Picks the strike whose round-50 value is nearest to live spot.
- Hedged family (Supertrend Bullish + Donchian Bearish) -> the strike
  selection lives INSIDE each dedicated worker
  (`_pick_hedged_puts` / `_pick_hedged_calls`). Those workers use
  resolver primitives (`list_puts_for_expiry`, `list_calls_for_expiry`,
  `pick_put_by_target_premium`, `pick_call_by_target_premium`) but the
  end-to-end "pick a hedged pair" recipe is per-strategy, because each
  hedged strategy could plausibly want different premium thresholds
  later (e.g. a different target premium for a different volatility
  regime).

EXECUTION MODEL CHEAT SHEET (paper)
-----------------------------------
Single-leg ATM trades (the core and optional ATM workers):
    PnL = (exit_option_price - entry_option_price) * qty
    Both LONG and SHORT signals open as BUY legs (CE for LONG, PE for
    SHORT). PnL is therefore always (live - entry) * qty.

Hedged spreads (the 2 Hedged workers):
    PnL_main  = (entry_premium - exit_premium) * qty   (we SOLD this leg)
    PnL_hedge = (exit_premium - entry_premium) * qty   (we BOUGHT this leg)
    Total     = PnL_main + PnL_hedge

THREAD ARCHITECTURE
-------------------
- One `CentralMarketDataFetcher` thread:
    * Pulls live 1-minute NIFTY OHLC every poll.
    * Pulls LTPs for NIFTY spot AND every option leg currently held by
      ANY worker (single batched ticker_data call).
    * Publishes everything into a thread-safe `SharedMarketDataStore`.

- Configured `*StrategyWorker` threads:
    * Read the 1-minute OHLC from the shared store.
    * Resample locally if their strategy timeframe is higher than 1m.
    * Run their own signal generator (the Delta-0.2 worker is the
      exception and reads option-chain Greeks instead of OHLC).
    * Manage their own paper position (single-leg OR hedged).
    * Never call the broker for OHLC directly. They only do tiny
      direct LTP fallback fetches when the cache is cold.

This central-fetcher design keeps API usage low and makes the data
deterministic across every enabled strategy.

WHY ONE FILE INSTEAD OF SEPARATE FILES
--------------------------------------
- Single fetch budget. One DhanHQ ticker_data call covers spot plus
  every active option leg from every worker simultaneously.
- One log destination. Every enabled strategy shares LOG_FILE so a single
  audit trail captures the day.
- One process to start, one Ctrl+C to stop everything cleanly.

CLASS HIERARCHY OVERVIEW
------------------------
    BasePaperStrategyWorker            (abstract - run loop + helpers)
        |
        +-- AtmSingleLegStrategyWorker (single-leg BUY-only ATM)
        |       |
        |       +-- RenkoStrategyWorker
        |       +-- EMATrendStrategyWorker
        |       +-- HeikinAshiStrategyWorker
        |       +-- ProfitShooterStrategyWorker
        |       +-- GoldmineStrategyWorker
        |       +-- MoneyMachineStrategyWorker
        |       +-- OpeningStrikePCRVWAPATRWorker
        |       +-- CPRStrategyWorker
        |       +-- CPRAlgo3StrategyWorker      (multi-instrument: spot + ITM CE + ITM PE)
        |       +-- CPRAlgo4StrategyWorker      (Intraday SRSI VWAP: day type -> SRSI or VWAP)
        |       +-- (+ 13 TradingBot ports, built via _build_signal_gen_worker_class:
        |             SMA Crossover, Bollinger Bands, Keltner Squeeze, Mean Reversion
        |             Z-Score, ML Ensemble, Multi-Timeframe, Opening Range Breakout,
        |             Parabolic SAR, RSI Divergence, RSI Reversal, Stochastic,
        |             Supertrend, Volatility Breakout)
        |       +-- (+ Regime Adaptive, same factory, different source project:
        |             an ADX router over an opening-range breakout and a VWAP fade)
        |       +-- SLHuntingAIWorker         (OPTIONAL opt-in: LLM/Claude-agent driven)
        |       +-- CPRAIWorker               (OPTIONAL opt-in: Codex Trend-Day Rider)
        |
        +-- SupertrendBullishWorker    (hedged PE spread)
        +-- DonchianBearishWorker      (hedged CE spread)
        +-- Delta20HedgedSpreadWorker  (dual-side hedged spread, Greeks-driven)
        +-- LongStrangleWorker         (time-based two-leg BUY OTM1 CE+PE, momentum re-entry)

The split is intentional: the core ATM workers, TradingBot ports, and optional
ATM agents share an `enter_position` / `exit_position` flow, so it is hosted on
`AtmSingleLegStrategyWorker`. The hedged workers each implement
their own enter / exit because the position shape, leg count, and
PnL math differ - and the Delta-0.2 worker further differs in that
it carries TWO simultaneous hedged positions (one CE, one PE) and
ignores OHLC entirely (its triggers are option-leg LTPs against a
09:20 reference).
"""

from __future__ import annotations

# --- Standard library imports ------------------------------------------------
import contextlib
import glob
import html
import importlib.util
import logging
import math
import os
import queue
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from types import ModuleType
from typing import Any, Literal
from zoneinfo import ZoneInfo

# --- Third-party imports -----------------------------------------------------
import pandas as pd

# `requests` is only used by the end-of-day instrument-master refresh helper at
# the bottom of this file. We keep it next to `pandas` rather than lazy-loading
# it inside the helper because the rest of the repo (e.g. the swing strategy
# data fetcher) already depends on `requests`, so it is guaranteed to be present.
import requests

# `DhanContext` wraps (client_id, access_token) so the rest of the SDK can
# share one authenticated session. `DhanLogin` is the auth helper class we
# use only for `user_profile(...)` startup validation -- the OAuth dance
# itself happens in `Dependencies/dhan_token_setup.py`, not here.
# `MarketFeed` is the SDK's websocket live-feed client; it is only exercised
# when MARKET_DATA_SOURCE=WEBSOCKET selects the tick-driven producer below.
from dhanhq import DhanContext, DhanLogin, MarketFeed, dhanhq

from Dependencies import dashboard_history, dashboard_indicators, dashboard_snapshot
from Dependencies.broker_contract import ExecutionClient, OrderResult, OrderStatus
from Dependencies.dashboard_server import (
    DashboardEventSink,
    DashboardServer,
    LiveToggleRoute,
    start_dashboard,
)
from Dependencies.execution_ledger import (
    ExecutionLedger,
    LegSpec,
    LiveLegState,
    OrderAttemptHandle,
    OrderIntent,
)
from Dependencies.live_mode_control import (
    STATUS_APPLIED,
    STATUS_REFUSED,
    TARGET_LIVE,
    LiveModeController,
    LiveModeRequest,
    LiveModeSlot,
    parse_toggle_request,
)
from Dependencies.market_data_health import (
    MarketDataHealth,
    MarketDataValidationError,
    complete_minute_bucket_mask,
    newest_completed_minute_timestamp,
    stable_official_minutes,
    validate_ohlc_frame,
)
from Dependencies.next_open_entry import PendingNextOpenEntry
from Dependencies.risk_sizing import SizingDecision
from Dependencies.secret_redaction import (
    environment_secrets,
    install_redaction_filter,
    redact_text,
)
from Dependencies.session_state import SCHEMA_VERSION as SESSION_STATE_SCHEMA_VERSION
from Dependencies.session_state import (
    SessionStateStore,
    load_session_state,
    resumable_open_positions,
    serialize_position,
)
from Dependencies.startup_exposure import (
    StartupExposureAudit,
    audit_startup_exposure,
)
from Dependencies.tick_bar_builder import (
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
from Dependencies.trading_lifecycle import LifecycleState, TradingLifecycle

try:
    # `python-dotenv` is optional. If installed, values such as the DhanHQ
    # credentials and the strategy tuning parameters can be auto-loaded from the
    # local `.env` file in the Dependencies/ folder.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    # Deliberately rebinding an imported name to None -- the module-level
    # guard below tests it before calling, which is the standard optional
    # dependency shape and the one thing a checker cannot express here.
    load_dotenv = None  # type: ignore[assignment]


# =============================================================================
# STATIC FILE-LEVEL CONFIGURATION
# =============================================================================
# Constants that never come from `.env` because they are tied to the project
# layout or are pure visual / architectural identifiers.
#
# This master file lives at the repo root and the strategy logic lives under
# `Signal Generators/`, so ROOT_DIR is simply the master file's own directory.
ROOT_DIR = Path(__file__).resolve().parent
LOG_FILE = ROOT_DIR / "Dependencies" / "log_files" / "nifty_multi_strategy_master_front_test_dhanhq.log"
LOGGER_NAME = "nifty_multi_strategy_master_front_test_dhanhq"

INSTRUMENT_MASTER_GLOB = str(ROOT_DIR / "Dependencies" / "all_instrument *.csv")

# Public DhanHQ scrip master used by the end-of-day refresh helper at the
# bottom of this file. The DETAILED variant is required because the option
# resolver (`_load_option_chain`) depends on the detailed option columns
# (`EXCH_ID`, `SEGMENT`, `INSTRUMENT`, `SYMBOL_NAME`, `DISPLAY_NAME`,
# `SM_EXPIRY_DATE`, `LOT_SIZE`, `SECURITY_ID`, `STRIKE_PRICE`, `OPTION_TYPE`,
# `UNDERLYING_SYMBOL`). The shorter `api-scrip-master.csv` does not carry the
# same complete option metadata and would break the resolver on the next run.
DHAN_SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master-detailed.csv"

# The fetcher publishes only one centralized stream: 1-minute OHLC.
# Higher timeframes (3-min for Supertrend, 5-min for EMA / Donchian) are
# derived inside the consuming workers. This keeps the fetch budget tiny.
REQUIRED_TIMEFRAMES = ("1",)

# ANSI color codes for PnL formatting in console output.
ANSI_GREEN = "\033[92m"
ANSI_RED = "\033[91m"
ANSI_RESET = "\033[0m"


# -----------------------------------------------------------------------------
# .env loading (must happen BEFORE any `_env_*` reads below)
# -----------------------------------------------------------------------------
# Single source of truth for all tunable knobs in this runner:
#   Multithreading/Dependencies/.env
#
# That file lives next to this trading script (one folder over). Existing
# shell variables win (`override=False`); the `.env` only fills the gap
# when nothing is set in the shell.
ENV_FILE = Path(__file__).resolve().parent / "Dependencies" / ".env"
if load_dotenv is not None and ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=False)


# -----------------------------------------------------------------------------
# Small env helpers (defined before the env-resolved config block so the
# Tier 2 constants below can call into them).
# -----------------------------------------------------------------------------
def _env_str(name: str, default: str) -> str:
    """
    Read a string from the environment, falling back to `default` if unset.

    Surrounding quotes are stripped because users sometimes habitually
    quote `.env` values; we treat `KEY="abc"` and `KEY=abc` as equivalent.
    """
    raw = os.getenv(name, "")
    if raw is None:
        return str(default)
    raw = raw.strip()
    if raw.startswith(('"', "'")) and raw.endswith(('"', "'")):
        raw = raw[1:-1]
    return raw if raw else str(default)


def _env_float(name: str, default: float) -> float:
    """
    Read a float from the environment without crashing on bad input.

    A typo in `.env` should not crash the runner; we silently fall back to
    the supplied default and continue.
    """
    raw = os.getenv(name, "")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(default)


def _env_int(name: str, default: int) -> int:
    """Read an int from the environment. Same forgiving pattern as `_env_float`."""
    raw = os.getenv(name, "")
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return int(default)


def _env_bool(name: str, default: bool = False) -> bool:
    """
    Read a yes/no setting from the .env file and return a real True/False.

    .env values are always text, so this turns words like "true"/"yes"/"on"/"1"
    into True (case doesn't matter, surrounding quotes are ignored). If the key is
    missing or blank it returns `default`; anything else counts as False.
    Example: LIVE_TRADING_ENABLED=true  ->  _env_bool("LIVE_TRADING_ENABLED")
    """
    raw = os.getenv(name, "")
    if raw is None:
        return bool(default)
    raw = raw.strip().strip('"').strip("'").lower()
    if raw == "":
        return bool(default)
    return raw in ("1", "true", "yes", "on")


# -----------------------------------------------------------------------------
# Per-strategy SIZE MULTIPLIER
# -----------------------------------------------------------------------------
# One knob per strategy, `<PREFIX>_SIZE_MULTIPLIER` (default 1), that scales that
# strategy's whole size/risk set together: its lot count, its risk budget, its
# lot cap, and its daily max-loss kill-switch. It exists so the operator can grow
# position size as the ACCOUNT grows without hand-editing (and keeping mutually
# consistent) four separate numbers per strategy.
#
#   RENKO_SIZE_MULTIPLIER=2  ->  1 lot becomes 2, Rs.5500 max loss becomes Rs.11000
#   GOLDMINE_SIZE_MULTIPLIER=2 -> 5-lot cap becomes 10, Rs.2500 budget becomes Rs.5000
#
# Deliberate design decisions (operator, 2026-07-21):
#   * WHOLE NUMBERS ONLY. Lots are integers; a fractional multiplier would floor
#     a 1-lot strategy straight back to 1 lot while still raising its max-loss,
#     which is a silent mismatch between size and risk.
#   * PER-STRATEGY ONLY -- there is deliberately NO global master multiplier
#     (same shape as `<PREFIX>_VIRTUAL_TRADING`). Scaling must be an explicit,
#     per-strategy opt-in so one mistyped global cannot enlarge every enabled strategy.
#   * APPLIES TO PAPER **AND** LIVE, so an enlarged size can be paper-validated
#     first and the Sheet's paper rows stay predictive of live behaviour.
#   * CEILING of 25 (`MAX_SIZE_MULTIPLIER`), so a fat-fingered "250" cannot size
#     a position at 250x. Out-of-range values fall back to 1 here (fail-soft, so
#     paper keeps running) and are BLOCKED from live by `_live_config_errors`.
MAX_SIZE_MULTIPLIER = 25


def _strategy_size_multiplier(prefix: str) -> int:
    """
    Return `<PREFIX>_SIZE_MULTIPLIER` as a whole number from 1 to 25.

    Forgiving in exactly the same way as `_env_int`/`_env_float`: anything
    unset, non-numeric, fractional, zero, negative or above the ceiling falls
    back to 1 (i.e. "size exactly as before") rather than crashing a paper run.
    Live trading does NOT rely on that leniency -- `_live_config_errors`
    re-reads the same raw text strictly and refuses to enable live for a
    malformed value, so a typo can never quietly halve or inflate real size.
    """
    raw = os.getenv(f"{str(prefix).upper().strip()}_SIZE_MULTIPLIER", "")
    try:
        value = float(str(raw).strip().strip('"').strip("'"))
    except (TypeError, ValueError):
        return 1
    if not math.isfinite(value) or not value.is_integer():
        return 1
    multiplier = int(value)
    if multiplier < 1 or multiplier > MAX_SIZE_MULTIPLIER:
        return 1
    return multiplier


def _scaled_int(prefix: str, name: str, default: int) -> int:
    """Read an int knob and scale it by its strategy's size multiplier."""
    return _env_int(name, default) * _strategy_size_multiplier(prefix)


def _scaled_float(prefix: str, name: str, default: float) -> float:
    """Read a float knob and scale it by its strategy's size multiplier."""
    return _env_float(name, default) * _strategy_size_multiplier(prefix)


# =============================================================================
# DHANHQ CREDENTIALS (read STRICTLY from .env; no in-code defaults)
# =============================================================================
# All four values are populated by the user / by `Dependencies/dhan_token_setup.py`.
# The runner refuses to start if `CLIENT_CODE` or `ACCESS_TOKEN` is missing -
# see `main()` for the validation message.
#
# DHAN_CLIENT_CODE  : 10-digit dhanClientId (e.g. "1100000000").
# DHAN_API_KEY      : long-lived "app_id" used by the OAuth setup script.
# DHAN_API_SECRET   : long-lived "app_secret" pair to DHAN_API_KEY.
# DHAN_ACCESS_TOKEN : token produced by the setup script. This is what the
#                     dhanhq SDK actually authenticates with. Its validity is
#                     stamped into the token by DhanHQ and is NOT 12 months --
#                     web.dhan.co currently issues 24-hour tokens, so refresh
#                     it outside market hours before each trading day.
CLIENT_CODE = _env_str("DHAN_CLIENT_CODE", "")
API_KEY = _env_str("DHAN_API_KEY", "")
API_SECRET = _env_str("DHAN_API_SECRET", "")
ACCESS_TOKEN = _env_str("DHAN_ACCESS_TOKEN", "")


# =============================================================================
# TIER 3 ENV-DRIVEN CONFIGURATION
# =============================================================================
# Every constant below is read from `.env` at module import time. The
# numeric / string literals in the second argument of each `_env_*(...)`
# call are ONLY in-code fallbacks for when the env var is absent (e.g.
# someone runs the script without `.env` to get a quick smoke test).
#
# To tune any of these, edit the corresponding key in
# `Multithreading/Dependencies/.env` -- changes propagate to all three
# trading scripts on the next run.

# -----------------------------------------------------------------------------
# Operational settings (apply to the runner as a whole)
# -----------------------------------------------------------------------------
UNDERLYING = _env_str("UNDERLYING", "NIFTY").upper().strip() or "NIFTY"

# Minimum number of 1-minute bars before any strategy is allowed to evaluate
# signals. 120 is enough warm-up for ATR/EMA/Donchian/Supertrend across all
# strategies even after the 5-min resamplers downsample 1m -> 5m
# (still ~24 bars).
MIN_BARS = _env_int("MIN_BARS", 120)

# How often the fetcher re-polls 1-minute OHLC and the LTP batch (seconds).
# In WEBSOCKET mode the same knob sets the health-publish cadence instead, so
# the MarketDataHealth clocks behave identically under either producer.
FETCH_POLL_SECONDS = _env_int("FETCH_POLL_SECONDS", 2)

# Which producer feeds the shared market data store.
#   REST      -> CentralMarketDataFetcher (poll intraday_minute_data + ticker_data).
#   WEBSOCKET -> WebSocketMarketDataFetcher (Dhan marketfeed ticks build the bars
#                and LTPs; REST is kept for warmup history and the per-minute
#                true-up against Dhan's official candles).
# Requires the paid Dhan Data API subscription in WEBSOCKET mode. Any value
# other than exactly "WEBSOCKET" FAILS CLOSED to the battle-tested REST poller.
MARKET_DATA_SOURCE = _env_str("MARKET_DATA_SOURCE", "REST").upper().strip() or "REST"

# Seconds past each minute rollover before the websocket producer trues-up the
# just-closed candle from REST (Dhan's official candle can lag a few seconds).
WS_TRUEUP_DELAY_SECONDS = _env_float("WS_TRUEUP_DELAY_SECONDS", 5.0)

# How recently (seconds) the websocket must have delivered ANY packet for the
# connection to count as alive. While alive, confirmed-subscribed instruments
# keep their cached LTPs fresh for the health gate even when they simply have
# not traded (a quiet far-OTM leg is not a broken feed); once the socket goes
# silent past this window the existing 10s/30s staleness policy takes over.
WS_CONN_LIVENESS_SECONDS = _env_float("WS_CONN_LIVENESS_SECONDS", 5.0)

# Native HTTP deadline for the MARKET DATA session. The dhanhq SDK ships a
# 60-second default (DhanHTTP.HTTP_DEFAULT_TIME_OUT); the execution adapter
# already overrides it and the producer must too. On 2026-07-22 a slow Dhan
# response parked the websocket producer for 59-73s at a time.
MARKET_DATA_HTTP_TIMEOUT_SECONDS = _env_float("MARKET_DATA_HTTP_TIMEOUT_SECONDS", 10.0)

# How old a cached option LTP may be and still be used to BOOK a trade at.
# Reads that only need a rough mark are unaffected; this bounds the price that
# becomes the recorded entry. One minute: a leg that has not printed for longer
# than that is not a price you can honestly enter on. (2026-07-30: a snapshot
# left behind by an earlier trade on the same strike was reused ~24 minutes
# later and recorded an entry at 112.55 against a real fill of 125.00.)
MARKET_DATA_MAX_LTP_AGE_SECONDS = _env_float("MARKET_DATA_MAX_LTP_AGE_SECONDS", 60.0)

# How long a caller may wait for a JUST-SUBSCRIBED leg's first tick before giving
# up on pricing it, and how often to re-ask while waiting. A tick feed cannot quote
# an instrument until that instrument trades, so a leg subscribed moments ago has
# no price through no fault of the feed. Only callers that can afford to block ask
# for this (the BankNIFTY mirror does; the NIFTY leg does not).
MARKET_DATA_LTP_WAIT_SECONDS = _env_float("MARKET_DATA_LTP_WAIT_SECONDS", 5.0)
MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS = _env_float(
    "MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS", 0.5
)

# Bounded join timeout for each thread on shutdown.
SHUTDOWN_JOIN_SECONDS = _env_float("SHUTDOWN_JOIN_SECONDS", 6.0)

# -----------------------------------------------------------------------------
# Crash-durable session state (see Dependencies/session_state.py).
# -----------------------------------------------------------------------------
# Per-strategy results only reach the Google Sheet at the END of a clean
# session. On 2026-08-10 the machine hung mid-session: the process died with
# thirteen open positions and never wrote a summary, so the morning's realized
# P&L had to be rebuilt by hand from the log. This state file is written DURING
# the session -- every trade event immediately, open positions on a slow
# cadence -- so a hard kill costs at most the last snapshot interval.
#
# On by default: it only ever writes one small JSON file, and the failure it
# guards against loses a whole session's books.
SESSION_STATE_ENABLED = _env_bool("SESSION_STATE_ENABLED", True)
SESSION_STATE_FILE = _env_str(
    "SESSION_STATE_FILE",
    str(ROOT_DIR / "Dependencies" / "session_state.json"),
).strip()
# Open-position marks are refreshed on this cadence. Trade events ignore it and
# write immediately -- they are the records a crash actually loses.
SESSION_STATE_SNAPSHOT_SECONDS = _env_float("SESSION_STATE_SNAPSHOT_SECONDS", 30.0)
# Resuming a position from the file is OPT-IN and PAPER-ONLY, and stays off by
# default. In live trading the broker account is the authority on what is open
# and the runner already reconciles against it; a JSON file that disagrees with
# the account is worse than no file at all. See `_resume_open_positions`.
SESSION_STATE_RESUME_ENABLED = _env_bool("SESSION_STATE_RESUME_ENABLED", False)
# How often the supervisor logs a liveness line. MainThread is otherwise silent
# through a healthy session, so when the snapshot loop stopped on 2026-08-12 its
# silence carried no information and the freeze was only found hours later from
# a file mtime. Five minutes is ~75 lines a session -- cheap enough to keep on
# always, frequent enough to localise a stall to a few minutes.
SESSION_STATE_HEARTBEAT_SECONDS = _env_float("SESSION_STATE_HEARTBEAT_SECONDS", 300.0)
# Persist trade events from a background writer instead of on the trading thread
# that published them. OFF by default because it trades a small amount of the
# durability ADR-0012 exists to provide: a hard kill can lose events queued in
# the last write cycle, where the synchronous path loses only the one in flight.
#
# Turn it ON if disk stalls are costing you the market feed. On this operator's
# hardware they are: on 2026-08-11, 86% of websocket disconnects (25 of 29)
# landed within 20 seconds of a session-state write stall, with `keepalive ping
# timeout` the dominant error -- a blocked event loop drops the feed. The data
# still reaches the platter at the same moment either way (the write takes the
# same time); what changes is that no trading thread waits for it. Lost queued
# events also still have their `EXIT` log line, which is what the EOD Sheet
# parses, so the fallback is the same one used before this module existed.
SESSION_STATE_ASYNC_WRITES = _env_bool("SESSION_STATE_ASYNC_WRITES", False)

# Names the shared store keys its OHLC pool by, alongside the timeframe. NIFTY is
# the PRIMARY instrument: it is the only one the strategies trade off, the only one
# the feed-health gate measures, and the only one the tick path builds bars for.
# BankNIFTY is published for the monitoring chart alone -- see
# `SecondaryIndexPublisher`. These are plain NAMES, not ids: the store does not
# care which security they map to, and the `*_INDEX_SECURITY_ID` constants that
# do map them sit further down with the rest of the instrument identities.
#
# Declared here because the dashboard's own configuration, immediately below, is
# their first consumer.
PRIMARY_INSTRUMENT = "NIFTY"
SECONDARY_INSTRUMENT = "BANKNIFTY"

# Read-only local monitoring dashboard. A browser page served by the runner
# itself, answering "where do I stand right now" -- the one question the log
# file, the Telegram feed and the end-of-day Google Sheet all fail to answer
# while a session is running.
#
# It is read-only by construction: GET is the only request method implemented,
# it never touches the broker, and it reads values already cached in memory
# from its own background thread. It binds 127.0.0.1 and there is deliberately
# NO host setting -- reaching it from another machine is a reviewed code change
# plus an access token, not a line in `.env`.
#
# OFF by default.
DASHBOARD_ENABLED = _env_bool("DASHBOARD_ENABLED", False)
DASHBOARD_PORT = _env_int("DASHBOARD_PORT", 8787)
# Everything below is clamped at read time rather than validated, because a
# typo in a monitoring knob must never stop a trading session from starting.
#
# Rebuild cadence, and the browser's poll interval -- one number drives both
# ends so they cannot drift apart.
DASHBOARD_REFRESH_SECONDS = min(max(_env_float("DASHBOARD_REFRESH_SECONDS", 1.0), 0.25), 30.0)
# Candles the chart shows. 375 is one full session.
DASHBOARD_CHART_BARS = min(max(_env_int("DASHBOARD_CHART_BARS", 375), 60), 2200)
# Offer BankNIFTY as a second instrument on the chart. OFF by default, because
# turning it on costs one extra broker REST call per refresh AND a second
# back-history load (~29s, ~63 MB) -- neither is worth paying for unasked.
#
# The BankNIFTY frame is published for the CHART only. It never reaches the
# feed-health gate, the tick path, or any strategy: nothing trades off it.
DASHBOARD_BANKNIFTY_ENABLED = _env_bool("DASHBOARD_BANKNIFTY_ENABLED", False)
# Its own cadence, deliberately much slower than FETCH_POLL_SECONDS (2s). At the
# poll rate this would add ~1,800 calls a session for a chart that can only draw
# one bar a minute; at 60s it adds ~375 and the chart loses nothing.
DASHBOARD_BANKNIFTY_REFRESH_SECONDS = min(
    max(_env_float("DASHBOARD_BANKNIFTY_REFRESH_SECONDS", 60.0), 15.0), 300.0
)

#: Where the chart's back-history comes from: the CSV `algo.py fetch-data`
#: writes. A module constant with deliberately NO `.env` knob, for the same
#: reason `DASHBOARD_BIND_HOST` has none -- there is one right answer and a
#: second place to configure it is a second place for it to be wrong. A missing
#: file is not an error: the chart simply shows the live session, exactly as it
#: did before history existed.
DASHBOARD_HISTORY_CSV = ROOT_DIR / "Backtest Outputs" / "nifty_renko_futures_5y_1min_data.csv"
#: The same, per instrument the chart can show. BankNIFTY's file is written by
#: `algo.py fetch-data --index banknifty` and has the identical column shape, so
#: `dashboard_history` reads it unchanged. Its entry is only ever loaded when
#: `DASHBOARD_BANKNIFTY_ENABLED` is on.
DASHBOARD_HISTORY_CSVS = {
    PRIMARY_INSTRUMENT: DASHBOARD_HISTORY_CSV,
    SECONDARY_INSTRUMENT: ROOT_DIR
    / "Backtest Outputs"
    / "banknifty_renko_futures_5y_1min_data.csv",
}
# Trade events the dashboard mirrors in memory for its closed-trade table. A
# normal day is around 170.
DASHBOARD_MAX_TRADE_EVENTS = min(max(_env_int("DASHBOARD_MAX_TRADE_EVENTS", 2000), 100), 20000)
# A cached option price older than this is shown dimmed rather than presented
# as a current mark.
DASHBOARD_STALE_MARK_SECONDS = min(
    max(_env_float("DASHBOARD_STALE_MARK_SECONDS", 15.0), 1.0), 300.0
)
# Per-strategy LIVE/PAPER toggle on the dashboard (ADR-0021). OFF by default:
# with it off the dashboard stays GET-only, exactly as before. With it on, the
# page gains one guarded POST that can only REQUEST a mode change. Paper -> live
# still needs LIVE_TRADING_ENABLED=true at startup, the strategy's strict
# live-config check and a broker gate; a change applies only once the strategy
# is flat, and lasts for this session only -- `.env` is never written.
DASHBOARD_LIVE_TOGGLE_ENABLED = _env_bool("DASHBOARD_LIVE_TOGGLE_ENABLED", False)
# How long shutdown waits for the dashboard to close. It is stopped LAST, after
# the session is broker-confirmed flat and the results are published, so this
# can never delay flattening.
DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS = min(
    max(_env_float("DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS", 2.0), 0.5), 15.0
)

# -----------------------------------------------------------------------------
# Optional position-group target monitor (Dependencies/position_group_monitor.py,
# docs/adr/0022). Watches the operator's CARRIED option-selling positions in a
# Zerodha / mStock account, groups them as
# Dependencies/position_groups.json says, prices them off this runner's Dhan
# feed, and SQUARES OFF A WHOLE GROUP WITH REAL ORDERS once its P&L reaches the
# group's target. Off by default. Deliberately independent of
# LIVE_TRADING_ENABLED: enabling the monitor IS the live switch for it, so the
# intraday strategies can stay on paper while it acts on real positions.
# -----------------------------------------------------------------------------
GROUP_MONITOR_ENABLED = _env_bool("GROUP_MONITOR_ENABLED", False)
GROUP_MONITOR_FILE = _env_str(
    "GROUP_MONITOR_FILE", str(ROOT_DIR / "Dependencies" / "position_groups.json")
).strip()
GROUP_MONITOR_STATE_FILE = _env_str(
    "GROUP_MONITOR_STATE_FILE", str(ROOT_DIR / "Dependencies" / "position_groups.state.json")
).strip()
GROUP_MONITOR_POLL_SECONDS = min(max(_env_float("GROUP_MONITOR_POLL_SECONDS", 1.0), 0.5), 30.0)
# Consecutive fresh ticks at/above target before a square-off is CONSIDERED.
# This only filters a momentary glitch: a last traded price persists until the
# next trade, so several ticks can all be the same single print. What actually
# stops one odd print on an illiquid strike from closing a three-month
# position is the bid/ask re-check the monitor runs before any order.
GROUP_MONITOR_CONFIRM_TICKS = min(max(_env_int("GROUP_MONITOR_CONFIRM_TICKS", 3), 1), 60)
# A leg priced older than this counts as unpriced, and its group is skipped.
GROUP_MONITOR_MAX_LTP_AGE_SECONDS = min(
    max(_env_float("GROUP_MONITOR_MAX_LTP_AGE_SECONDS", 10.0), 2.0), 120.0
)
# The monitor keeps watching after the strategies' 15:15 square-off, until here.
GROUP_MONITOR_STOP_TIME = dt_time(15, 30)
# A square-off in progress is allowed to finish at shutdown (each order is
# bounded by its broker's own deadlines); the monitor is a daemon after this.
GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS = 120.0


# Telegram trade-notification settings. See Dependencies/.env for the one-time
# bot/channel setup. When disabled (or token/chat blank) the notifier thread is
# never started and workers' publish_trade_event() calls are cheap no-ops.
TELEGRAM_ENABLED = _env_str("TELEGRAM_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
TELEGRAM_BOT_TOKEN = _env_str("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = _env_str("TELEGRAM_CHAT_ID", "").strip()

# How many calendar days of intraday history to request every fetch.
# DhanHQ supports up to 90 days; we use a small rolling window because all we
# need is enough bars to satisfy MIN_BARS plus margin for weekends/holidays.
INTRADAY_LOOKBACK_DAYS = _env_int("INTRADAY_LOOKBACK_DAYS", 7)


# -----------------------------------------------------------------------------
# DhanHQ wire identifiers (rarely tuned; exposed for completeness)
# -----------------------------------------------------------------------------
# Change these only if you swap underlying (e.g. BANKNIFTY) or DhanHQ
# changes its segment naming. Reference:
#   https://dhanhq.co/docs/v2/annexure/
NIFTY_INDEX_SECURITY_ID = _env_int("NIFTY_INDEX_SECURITY_ID", 13)
NIFTY_INDEX_EXCHANGE_SEGMENT = _env_str("NIFTY_INDEX_EXCHANGE_SEGMENT", "IDX_I")
NIFTY_INDEX_INSTRUMENT_TYPE = _env_str("NIFTY_INDEX_INSTRUMENT_TYPE", "INDEX")
# BankNIFTY index identity (DhanHQ security_id 25 on the IDX_I segment). Only the
# optional SL Hunting AI Agent uses these today, to fetch BankNIFTY 1-min OHLC for
# its NF/BNF cross-confirmation (the same fetch_index_1m_ohlc path the fetcher and
# CPR Algo 3 use). Env-overridable like the NIFTY constants above.
BANKNIFTY_INDEX_SECURITY_ID = _env_int("BANKNIFTY_INDEX_SECURITY_ID", 25)
BANKNIFTY_INDEX_EXCHANGE_SEGMENT = _env_str("BANKNIFTY_INDEX_EXCHANGE_SEGMENT", "IDX_I")
BANKNIFTY_INDEX_INSTRUMENT_TYPE = _env_str("BANKNIFTY_INDEX_INSTRUMENT_TYPE", "INDEX")
OPTION_EXCHANGE_SEGMENT = _env_str("OPTION_EXCHANGE_SEGMENT", "NSE_FNO")
# Instrument type for index OPTIONS in DhanHQ's intraday/historical APIs. Used to
# pull 1-minute OHLC for a specific option strike (e.g. CPR Algo 3's observation
# legs), exactly like the index fetch but on the NSE_FNO segment.
OPTION_INSTRUMENT_TYPE = _env_str("OPTION_INSTRUMENT_TYPE", "OPTIDX")

# NIFTY listed strikes step in 50-point increments. The ATM rule rounds the
# live spot to the nearest multiple of this step.
ATM_STRIKE_STEP = _env_float("ATM_STRIKE_STEP", 50.0)
# BankNIFTY monthly strikes step in 100-point increments (per NSE), so the ATM
# seed must use 100 for the BankNIFTY mirror -- rounding a BNF spot on the 50
# step lands between two listed strikes and the lower-strike tie-break then
# buys the wrong one. Keyed per underlying in OptionsContractResolver.
BANKNIFTY_STRIKE_STEP = _env_float("BANKNIFTY_STRIKE_STEP", 100.0)


# =============================================================================
# RENKO STRATEGY CONSTANTS (Tier 3)
# =============================================================================
RENKO_LOTS = _scaled_int("RENKO", "RENKO_LOTS", 1)
RENKO_MAX_LOSS = _scaled_float("RENKO", "RENKO_MAX_LOSS", 5500.0)
RENKO_POLL_SECONDS = _env_int("RENKO_POLL_SECONDS", 2)

# Trading window: entries before TRADING_START are ignored; positions are
# force-closed at SQUARE_OFF.
RENKO_TRADING_START_HOUR = _env_int("RENKO_TRADING_START_HOUR", 9)
RENKO_TRADING_START_MINUTE = _env_int("RENKO_TRADING_START_MINUTE", 15)
RENKO_SQUARE_OFF_HOUR = _env_int("RENKO_SQUARE_OFF_HOUR", 15)
RENKO_SQUARE_OFF_MINUTE = _env_int("RENKO_SQUARE_OFF_MINUTE", 15)

# Renko's midday "no new entries" window (e.g. lunchtime chop avoidance).
# Existing positions keep running through the window; only fresh entries
# are blocked. Default 12:00 - 13:00 IST.
RENKO_NO_TRADE_START_HOUR = _env_int("RENKO_NO_TRADE_START_HOUR", 12)
RENKO_NO_TRADE_START_MINUTE = _env_int("RENKO_NO_TRADE_START_MINUTE", 30)
RENKO_NO_TRADE_END_HOUR = _env_int("RENKO_NO_TRADE_END_HOUR", 12)
RENKO_NO_TRADE_END_MINUTE = _env_int("RENKO_NO_TRADE_END_MINUTE", 30)


# =============================================================================
# EMA TREND STRATEGY CONSTANTS (Tier 3)
# =============================================================================
# Sizing/risk + trading window. Indicator periods are tuned in
# `EMA_STRATEGY_CONFIG` further down (also env-driven).
EMA_LOTS = _scaled_int("EMA", "EMA_LOTS", 1)
EMA_MAX_LOSS = _scaled_float("EMA", "EMA_MAX_LOSS", 5500.0)
EMA_POLL_SECONDS = _env_int("EMA_POLL_SECONDS", 2)

EMA_TRADING_START_HOUR = _env_int("EMA_TRADING_START_HOUR", 9)
EMA_TRADING_START_MINUTE = _env_int("EMA_TRADING_START_MINUTE", 25)
EMA_SQUARE_OFF_HOUR = _env_int("EMA_SQUARE_OFF_HOUR", 15)
EMA_SQUARE_OFF_MINUTE = _env_int("EMA_SQUARE_OFF_MINUTE", 15)

# Number of minutes per derived EMA candle. The 1-min source data is
# resampled into N-minute candles before EMA evaluation.
EMA_DERIVED_TIMEFRAME_MINUTES = _env_int("EMA_DERIVED_TIMEFRAME_MINUTES", 5)


# =============================================================================
# HEIKIN ASHI STRATEGY CONSTANTS (Tier 3)
# =============================================================================
HEIKIN_LOTS = _scaled_int("HEIKIN", "HEIKIN_LOTS", 1)
HEIKIN_MAX_LOSS = _scaled_float("HEIKIN", "HEIKIN_MAX_LOSS", 5500.0)
HEIKIN_POLL_SECONDS = _env_int("HEIKIN_POLL_SECONDS", 5)

HEIKIN_TRADING_START_HOUR = _env_int("HEIKIN_TRADING_START_HOUR", 9)
HEIKIN_TRADING_START_MINUTE = _env_int("HEIKIN_TRADING_START_MINUTE", 15)
HEIKIN_SQUARE_OFF_HOUR = _env_int("HEIKIN_SQUARE_OFF_HOUR", 15)
HEIKIN_SQUARE_OFF_MINUTE = _env_int("HEIKIN_SQUARE_OFF_MINUTE", 15)

# Bollinger period and stddev used by the Heikin Ashi signal builder.
HEIKIN_BOLL_PERIOD = _env_int("HEIKIN_BOLL_PERIOD", 20)
HEIKIN_BOLL_STD = _env_float("HEIKIN_BOLL_STD", 2.0)


# =============================================================================
# CPR STRATEGY CONSTANTS (Central Pivot Range, 5-min via internal resample)
# =============================================================================
CPR_LOTS = _scaled_int("CPR", "CPR_LOTS", 1)
CPR_MAX_LOSS = _scaled_float("CPR", "CPR_MAX_LOSS", 5500.0)
CPR_POLL_SECONDS = _env_int("CPR_POLL_SECONDS", 5)

# CPR enters from 9:25 (after the opening range), squares off at 15:15.
CPR_TRADING_START_HOUR = _env_int("CPR_TRADING_START_HOUR", 9)
CPR_TRADING_START_MINUTE = _env_int("CPR_TRADING_START_MINUTE", 25)
CPR_SQUARE_OFF_HOUR = _env_int("CPR_SQUARE_OFF_HOUR", 15)
CPR_SQUARE_OFF_MINUTE = _env_int("CPR_SQUARE_OFF_MINUTE", 15)


# =============================================================================
# CPR ALGO 3 STRATEGY CONSTANTS (multi-instrument: spot + ITM CE + ITM PE)
# =============================================================================
# Algo 3 watches the spot AND a ~ITM CE + ~ITM PE of the CURRENT-week expiry
# (observation only). A signal still BUYS the ATM CE/PE of the next-next expiry,
# exactly like the other ATM workers, so it shares all of CPR's risk knobs.
CPR_ALGO3_LOTS = _scaled_int("CPR_ALGO3", "CPR_ALGO3_LOTS", 1)
CPR_ALGO3_MAX_LOSS = _scaled_float("CPR_ALGO3", "CPR_ALGO3_MAX_LOSS", 5500.0)
CPR_ALGO3_POLL_SECONDS = _env_int("CPR_ALGO3_POLL_SECONDS", 5)
CPR_ALGO3_TRADING_START_HOUR = _env_int("CPR_ALGO3_TRADING_START_HOUR", 9)
CPR_ALGO3_TRADING_START_MINUTE = _env_int("CPR_ALGO3_TRADING_START_MINUTE", 25)
CPR_ALGO3_SQUARE_OFF_HOUR = _env_int("CPR_ALGO3_SQUARE_OFF_HOUR", 15)
CPR_ALGO3_SQUARE_OFF_MINUTE = _env_int("CPR_ALGO3_SQUARE_OFF_MINUTE", 15)
# How deep ITM (in points) the two observation options sit. The PDF uses ~100
# points ITM (stepping past the 50-point strike), so CE strike = ATM - offset and
# PE strike = ATM + offset, rounded to the listed strike step.
CPR_ALGO3_ITM_OFFSET = _env_float("CPR_ALGO3_ITM_OFFSET", 100.0)


# =============================================================================
# CPR ALGO 4 STRATEGY CONSTANTS (deterministic "Intraday SRSI VWAP" playbook)
# =============================================================================
# Algo 4 is the rule-based version of the SRSI/VWAP playbook the optional CPR
# AI agent traded before its Trend-Day Rider replacement: the 09:25 close against [MIN(S1,PDL), MAX(R1,PDH)] decides a
# SIDEWAYS day (Stochastic RSI reversals) or a TRENDING day (VWAP pullbacks).
# Every signal BUYS the ATM CE/PE of the next-next expiry like the rest of the
# ATM family. See `Signal Generators/CPR Strategy/cpr_algo4_signal_generator.py`.
CPR_ALGO4_LOTS = _scaled_int("CPR_ALGO4", "CPR_ALGO4_LOTS", 1)
CPR_ALGO4_MAX_LOSS = _scaled_float("CPR_ALGO4", "CPR_ALGO4_MAX_LOSS", 5500.0)
CPR_ALGO4_POLL_SECONDS = _env_int("CPR_ALGO4_POLL_SECONDS", 5)
# Processing starts at 09:30, once the 09:25 candle that decides the day type
# has completed; the earlier bars are still replayed for swings and the regime.
CPR_ALGO4_TRADING_START_HOUR = _env_int("CPR_ALGO4_TRADING_START_HOUR", 9)
CPR_ALGO4_TRADING_START_MINUTE = _env_int("CPR_ALGO4_TRADING_START_MINUTE", 30)
# "Avoid trade after 3 PM": no new entry or add on a candle ending at/after this.
CPR_ALGO4_ENTRY_CUTOFF_HOUR = _env_int("CPR_ALGO4_ENTRY_CUTOFF_HOUR", 15)
CPR_ALGO4_ENTRY_CUTOFF_MINUTE = _env_int("CPR_ALGO4_ENTRY_CUTOFF_MINUTE", 0)
CPR_ALGO4_SQUARE_OFF_HOUR = _env_int("CPR_ALGO4_SQUARE_OFF_HOUR", 15)
CPR_ALGO4_SQUARE_OFF_MINUTE = _env_int("CPR_ALGO4_SQUARE_OFF_MINUTE", 15)
# TARGET books at the earlier of 1:1 and the next CPR level (less 2 points);
# TRAIL moves the stop to breakeven there and then trails candle by candle.
# An unknown value runs PAPER as TARGET and is refused for live by
# `_live_config_errors`.
CPR_ALGO4_EXIT_MODE_RAW = _env_str("CPR_ALGO4_EXIT_MODE", "TARGET").strip().upper()
CPR_ALGO4_EXIT_MODE = (
    CPR_ALGO4_EXIT_MODE_RAW if CPR_ALGO4_EXIT_MODE_RAW in ("TARGET", "TRAIL") else "TARGET"
)
# Opt-in: sideways trades may also book at the first-30-minute high/low.
CPR_ALGO4_FIRST30_TARGET = _env_bool("CPR_ALGO4_FIRST30_TARGET", False)
# The one equal-size add after a red-then-green pair at R1 (trending longs only).
CPR_ALGO4_SCALE_IN_ENABLED = _env_bool("CPR_ALGO4_SCALE_IN_ENABLED", True)
# Optional market-quality gates (0 = off), exactly as for the other ATM workers.
CPR_ALGO4_MAX_SPREAD_PCT = _env_float("CPR_ALGO4_MAX_SPREAD_PCT", 0.0)
CPR_ALGO4_MIN_LIQUIDITY_SCORE = _env_float("CPR_ALGO4_MIN_LIQUIDITY_SCORE", 0.0)


# =============================================================================
# CPR CODEX AI AGENT CONSTANTS (optional independent five-minute worker)
# =============================================================================
# This agent is opt-in and independent from CPR Algo 1/2/3. Configuration uses
# the same helpers as every other strategy: lot count and daily max loss pass
# through the per-strategy multiplier, while live execution still requires BOTH
# the global and CPR-AI-specific live flags. Indicator/risk constants below are
# intentionally fixed host rules; Codex cannot change them in its response.
CPR_AI_ENABLED = _env_bool("CPR_AI_ENABLED", False)
CPR_AI_MODEL = _env_str("CPR_AI_MODEL", "gpt-5.6-terra")
CPR_AI_REASONING_EFFORT = _env_str("CPR_AI_REASONING_EFFORT", "medium").lower()
CPR_AI_SDK_TIMEOUT_SECONDS = _env_int("CPR_AI_SDK_TIMEOUT_SECONDS", 90)
CPR_AI_LOTS = _scaled_int("CPR_AI", "CPR_AI_LOTS", 1)
CPR_AI_MAX_LOSS = _scaled_float("CPR_AI", "CPR_AI_MAX_LOSS", 5500.0)
CPR_AI_POLL_SECONDS = _env_int("CPR_AI_POLL_SECONDS", 5)
CPR_AI_TRADING_START_HOUR = _env_int("CPR_AI_TRADING_START_HOUR", 9)
CPR_AI_TRADING_START_MINUTE = _env_int("CPR_AI_TRADING_START_MINUTE", 30)
CPR_AI_ENTRY_CUTOFF_HOUR = _env_int("CPR_AI_ENTRY_CUTOFF_HOUR", 15)
CPR_AI_ENTRY_CUTOFF_MINUTE = _env_int("CPR_AI_ENTRY_CUTOFF_MINUTE", 0)
CPR_AI_SQUARE_OFF_HOUR = _env_int("CPR_AI_SQUARE_OFF_HOUR", 15)
CPR_AI_SQUARE_OFF_MINUTE = _env_int("CPR_AI_SQUARE_OFF_MINUTE", 15)
CPR_AI_BAR_MINUTES = 5
CPR_AI_DECISION_LOGGING_ENABLED = _env_bool(
    "CPR_AI_DECISION_LOGGING_ENABLED", True
)
CPR_AI_DECISION_LOG_PATH = _env_str(
    "CPR_AI_DECISION_LOG_PATH",
    str(ROOT_DIR / "Backtest Outputs" / "cpr_ai_decisions.jsonl"),
)


# =============================================================================
# PROFIT SHOOTER STRATEGY CONSTANTS (Tier 3)
# =============================================================================
# Sizing/risk + trading window. Indicator/pin-bar tuning lives further down
# inside `PROFIT_SHOOTER_STRATEGY_CONFIG` (also env-driven).
PROFIT_SHOOTER_POLL_SECONDS = _env_int("PROFIT_SHOOTER_POLL_SECONDS", 2)

# Strategy timeframe: Profit Shooter's pin-bar method is designed for 5-minute
# candles, so the shared 1-minute OHLC is locally resampled into N-minute
# candles before indicator evaluation (same pattern as EMA / Goldmine).
PROFIT_SHOOTER_DERIVED_TIMEFRAME_MINUTES = _env_int("PROFIT_SHOOTER_DERIVED_TIMEFRAME_MINUTES", 5)

PROFIT_SHOOTER_TRADING_START_HOUR = _env_int("PROFIT_SHOOTER_TRADING_START_HOUR", 9)
PROFIT_SHOOTER_TRADING_START_MINUTE = _env_int("PROFIT_SHOOTER_TRADING_START_MINUTE", 25)
PROFIT_SHOOTER_SQUARE_OFF_HOUR = _env_int("PROFIT_SHOOTER_SQUARE_OFF_HOUR", 15)
PROFIT_SHOOTER_SQUARE_OFF_MINUTE = _env_int("PROFIT_SHOOTER_SQUARE_OFF_MINUTE", 15)

# Profit Shooter never opens a new trade from a setup printed at or after
# this time, because the daily 15:15 cutoff would close it almost
# immediately. Keep this within ~1 minute of the square-off time.
PROFIT_SHOOTER_LAST_SETUP_HOUR = _env_int("PROFIT_SHOOTER_LAST_SETUP_HOUR", 15)
PROFIT_SHOOTER_LAST_SETUP_MINUTE = _env_int("PROFIT_SHOOTER_LAST_SETUP_MINUTE", 14)


# =============================================================================
# GOLDMINE STRATEGY CONSTANTS (Tier 3)
# =============================================================================
# Goldmine is a 5-minute SMA20/SMA200 trend + pullback + engulfing strategy.
# Timing/timeframe knobs live here; sizing/risk and the indicator config object
# live further down (also env-driven).
GOLDMINE_POLL_SECONDS = _env_int("GOLDMINE_POLL_SECONDS", 5)
# The shared 1-min OHLC is locally resampled into N-minute candles before the
# Goldmine indicator pipeline runs.
GOLDMINE_DERIVED_TIMEFRAME_MINUTES = _env_int("GOLDMINE_DERIVED_TIMEFRAME_MINUTES", 5)

GOLDMINE_TRADING_START_HOUR = _env_int("GOLDMINE_TRADING_START_HOUR", 9)
GOLDMINE_TRADING_START_MINUTE = _env_int("GOLDMINE_TRADING_START_MINUTE", 25)
GOLDMINE_SQUARE_OFF_HOUR = _env_int("GOLDMINE_SQUARE_OFF_HOUR", 15)
GOLDMINE_SQUARE_OFF_MINUTE = _env_int("GOLDMINE_SQUARE_OFF_MINUTE", 15)


# =============================================================================
# MONEY MACHINE STRATEGY CONSTANTS (Tier 3)
# =============================================================================
# Money Machine is a 5-minute SMA20/SMA200 trend + compression + Marubozu
# breakout strategy. Same knob layout as Goldmine.
MONEY_MACHINE_POLL_SECONDS = _env_int("MONEY_MACHINE_POLL_SECONDS", 5)
MONEY_MACHINE_DERIVED_TIMEFRAME_MINUTES = _env_int("MONEY_MACHINE_DERIVED_TIMEFRAME_MINUTES", 5)

MONEY_MACHINE_TRADING_START_HOUR = _env_int("MONEY_MACHINE_TRADING_START_HOUR", 9)
MONEY_MACHINE_TRADING_START_MINUTE = _env_int("MONEY_MACHINE_TRADING_START_MINUTE", 25)
MONEY_MACHINE_SQUARE_OFF_HOUR = _env_int("MONEY_MACHINE_SQUARE_OFF_HOUR", 15)
MONEY_MACHINE_SQUARE_OFF_MINUTE = _env_int("MONEY_MACHINE_SQUARE_OFF_MINUTE", 15)


# =============================================================================
# OPENING STRIKE PCR VWAP ATR STRATEGY CONSTANTS (Tier 3)
# =============================================================================
# Sizing/risk + trading window. Indicator periods and PCR thresholds are
# tuned in `OPENING_STRIKE_STRATEGY_CONFIG` further down (also env-driven).
OPENING_STRIKE_LOTS = _scaled_int("OPENING_STRIKE", "OPENING_STRIKE_LOTS", 1)
OPENING_STRIKE_MAX_LOSS = _scaled_float("OPENING_STRIKE", "OPENING_STRIKE_MAX_LOSS", 5500.0)
OPENING_STRIKE_POLL_SECONDS = _env_int("OPENING_STRIKE_POLL_SECONDS", 10)

# The strategy uses VWAP/ATR on the latest closed candle of the chosen
# derived timeframe. 5-min is the common default for opening-range / PCR
# style intraday setups in Indian markets, so the 1-min source data is
# resampled into 5-min candles before evaluation.
OPENING_STRIKE_DERIVED_TIMEFRAME_MINUTES = _env_int("OPENING_STRIKE_DERIVED_TIMEFRAME_MINUTES", 5)

# The strategy needs the opening strike fixed at session start; we wait
# until ~10 minutes after market open so the first 1-2 derived candles
# have closed before any signal fires.
OPENING_STRIKE_TRADING_START_HOUR = _env_int("OPENING_STRIKE_TRADING_START_HOUR", 9)
OPENING_STRIKE_TRADING_START_MINUTE = _env_int("OPENING_STRIKE_TRADING_START_MINUTE", 25)
OPENING_STRIKE_SQUARE_OFF_HOUR = _env_int("OPENING_STRIKE_SQUARE_OFF_HOUR", 15)
OPENING_STRIKE_SQUARE_OFF_MINUTE = _env_int("OPENING_STRIKE_SQUARE_OFF_MINUTE", 15)

# No new trades from a setup printed at or after this time. With a default
# 5-min timeframe, 15:00 still leaves three candles of runway before the
# 15:15 square-off, which is the bare minimum for a 1R move on the option.
OPENING_STRIKE_LAST_SETUP_HOUR = _env_int("OPENING_STRIKE_LAST_SETUP_HOUR", 15)
OPENING_STRIKE_LAST_SETUP_MINUTE = _env_int("OPENING_STRIKE_LAST_SETUP_MINUTE", 0)

# How often the worker is allowed to call the (rate-limited) option_chain
# endpoint when the strategy is flat. The standard run loop already
# signature-gates per derived candle (~once every 5 min) so 30s is a
# conservative floor that double-protects the API budget during fast
# intra-candle re-evaluations.
OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS = _env_int(
    "OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS", 30
)


# =============================================================================
# SUPERTREND BULLISH (HEDGED PE SPREAD) CONSTANTS (Tier 3)
# =============================================================================
# Strategy timeframe: the 1-minute source data is resampled locally into
# N-minute candles before Supertrend is evaluated.
SUPERTREND_TIMEFRAME_MINUTES = _env_int("SUPERTREND_TIMEFRAME_MINUTES", 3)

# Supertrend indicator parameters (ATR length and band factor).
SUPERTREND_ATR_LENGTH = _env_int("SUPERTREND_ATR_LENGTH", 14)
SUPERTREND_FACTOR = _env_float("SUPERTREND_FACTOR", 3.0)

# Target premiums (INR) for the bullish hedged setup.
MAIN_PUT_TARGET_PREMIUM = _env_float("MAIN_PUT_TARGET_PREMIUM", 160.0)
HEDGE_PUT_TARGET_PREMIUM = _env_float("HEDGE_PUT_TARGET_PREMIUM", 10.0)

# Trading window for the Supertrend bullish strategy.
SUPERTREND_TRADING_START_HOUR = _env_int("SUPERTREND_TRADING_START_HOUR", 9)
SUPERTREND_TRADING_START_MINUTE = _env_int("SUPERTREND_TRADING_START_MINUTE", 18)
SUPERTREND_SQUARE_OFF_HOUR = _env_int("SUPERTREND_SQUARE_OFF_HOUR", 15)
SUPERTREND_SQUARE_OFF_MINUTE = _env_int("SUPERTREND_SQUARE_OFF_MINUTE", 14)
SUPERTREND_POLL_SECONDS = _env_int("SUPERTREND_POLL_SECONDS", 2)

# After every exit, no new entry is even evaluated for this many minutes.
POST_EXIT_COOLDOWN_MINUTES = _env_int("POST_EXIT_COOLDOWN_MINUTES", 5)

# Sizing and risk for the bullish leg.
BULLISH_LOTS = _scaled_int("BULLISH", "BULLISH_LOTS", 1)
BULLISH_MAX_LOSS = _scaled_float("BULLISH", "BULLISH_MAX_LOSS", 5500.0)


# =============================================================================
# DONCHIAN BEARISH (HEDGED CE SPREAD) CONSTANTS (Tier 3)
# =============================================================================
# 5-minute Donchian. Same locally-resampled-from-1m pattern as Supertrend.
BEARISH_TIMEFRAME_MINUTES = _env_int("BEARISH_TIMEFRAME_MINUTES", 5)

# Donchian Channel length (in BEARISH_TIMEFRAME_MINUTES-minute bars).
DONCHIAN_LENGTH = _env_int("DONCHIAN_LENGTH", 20)

# Target premiums (INR) for the bearish hedged setup.
MAIN_CALL_TARGET_PREMIUM = _env_float("MAIN_CALL_TARGET_PREMIUM", 160.0)
HEDGE_CALL_TARGET_PREMIUM = _env_float("HEDGE_CALL_TARGET_PREMIUM", 10.0)

# Bearish entry window. (See note in the original Hedged Puts file: the
# spec said "10:59 PM" but Indian markets close at 15:30, so we read it
# as 10:59 AM.) After the cutoff no NEW entries are taken; positions
# already opened keep running until SL / target / 15:14 fires.
BEARISH_TRADING_START_HOUR = _env_int("BEARISH_TRADING_START_HOUR", 9)
BEARISH_TRADING_START_MINUTE = _env_int("BEARISH_TRADING_START_MINUTE", 25)
BEARISH_ENTRY_CUTOFF_HOUR = _env_int("BEARISH_ENTRY_CUTOFF_HOUR", 10)
BEARISH_ENTRY_CUTOFF_MINUTE = _env_int("BEARISH_ENTRY_CUTOFF_MINUTE", 59)
BEARISH_POLL_SECONDS = _env_int("BEARISH_POLL_SECONDS", 2)

# SL and target for the bearish leg are expressed as percentages of the
# NIFTY spot at entry, NOT as percentages of the option premium.
#   * SL fires when spot >= entry_spot * (1 + BEARISH_SL_UP_PCT)
#   * TP fires when spot <= entry_spot * (1 - BEARISH_TARGET_DOWN_PCT)
BEARISH_SL_UP_PCT = _env_float("BEARISH_SL_UP_PCT", 0.0020)
BEARISH_TARGET_DOWN_PCT = _env_float("BEARISH_TARGET_DOWN_PCT", 0.0040)

# Sizing and risk for the bearish leg.
BEARISH_LOTS = _scaled_int("BEARISH", "BEARISH_LOTS", 1)
BEARISH_MAX_LOSS = _scaled_float("BEARISH", "BEARISH_MAX_LOSS", 5500.0)


# =============================================================================
# DELTA-0.2 HEDGED SPREAD STRATEGY CONSTANTS (Tier 3)
# =============================================================================
# Background for readers new to options trading:
#
# - "Delta" is one of the option Greeks. For a CALL, delta ranges from 0
#   (deep OTM, market expects strike won't be reached) to ~1 (deep ITM).
#   For a PUT, delta is reported as a negative number from -1 (deep ITM)
#   to 0 (deep OTM). A common shorthand is "20-delta strike" meaning
#   |delta| ~= 0.20 - i.e. the option roughly has a 20% chance of
#   finishing in-the-money. These are typically a few strikes OTM.
#
# - "Premium" = the price of the option contract (its LTP).
#
# - "OTM" = Out-of-the-money. For CE it means strike > spot; for PE it
#   means strike < spot. Hedging here means BUYING a further-OTM option
#   so a runaway move against us has a hard cap on the loss.
#
# - This is a CREDIT spread: we SELL the monitored strike (collecting
#   premium) and BUY a cheaper further-OTM strike (paying a small
#   premium). Net = positive credit. We profit if both legs expire
#   worthless or if the monitored leg's price decays.
#
# Strategy spec (the user's brief; one CE side + one PE side, INDEPENDENT):
#
#   1. At DELTA20_TRADING_START_*:* (default 09:20), pull the live option
#      chain for the current-week expiry and pick:
#        * the CE strike with delta closest to +DELTA20_TARGET_DELTA
#        * the PE strike with delta closest to -DELTA20_TARGET_DELTA
#      Snapshot each leg's premium at that moment as the "reference".
#
#   2. ENTRY (per side, independent of the other side):
#      When the monitored CE/PE leg's LTP falls to <= ref * (1 - drop)
#      (default: 5% drop), open the spread:
#        * SELL the monitored strike (this is the "main" leg)
#        * BUY the strike DELTA20_HEDGE_STRIKES_OTM further OTM
#          (CE side: higher strike; PE side: lower strike) for cap-loss
#          protection.
#      A side may enter even if the other side is already running.
#
#   3. EXIT conditions (per side, independent):
#      a. The monitored strike's LTP reaches DELTA20_EXIT_MULTIPLIER x
#         the reference premium (default: 3x). Closes ONLY that side.
#         Reading: "the option got 3x more expensive => the market is
#         pushing toward our short strike => bail out before assignment."
#      b. STRATEGY-WIDE max-loss: realized + open PnL across BOTH sides
#         <= -(DELTA20_MAX_LOSS_PER_LOT * lots). Closes everything AND
#         stops the worker for the day.
#      c. Time cutoff at DELTA20_SQUARE_OFF_*:* (default 15:20). Closes
#         anything still open.
#
#   Once a side has exited it is NOT re-opened the same day. The
#   monitor + hedge LTP subscriptions for that side are released so we
#   stop spending API budget watching them.
DELTA20_LOTS = _scaled_int("DELTA20", "DELTA20_LOTS", 1)
# Per-lot stoploss as the user phrased it; the worker translates that into
# an absolute INR cap by multiplying with DELTA20_LOTS at risk-check time.
# NOTE: this one is deliberately NOT size-scaled. It is a PER-LOT figure, and
# the absolute cap below already scales because DELTA20_LOTS does -- scaling
# both would apply the multiplier twice (M^2) to this strategy's max loss.
DELTA20_MAX_LOSS_PER_LOT = _env_float("DELTA20_MAX_LOSS_PER_LOT", 5000.0)
DELTA20_MAX_LOSS = DELTA20_MAX_LOSS_PER_LOT * DELTA20_LOTS
DELTA20_POLL_SECONDS = _env_int("DELTA20_POLL_SECONDS", 2)

# Reference-capture time and force-exit cutoff.
DELTA20_TRADING_START_HOUR = _env_int("DELTA20_TRADING_START_HOUR", 9)
DELTA20_TRADING_START_MINUTE = _env_int("DELTA20_TRADING_START_MINUTE", 20)
DELTA20_SQUARE_OFF_HOUR = _env_int("DELTA20_SQUARE_OFF_HOUR", 15)
DELTA20_SQUARE_OFF_MINUTE = _env_int("DELTA20_SQUARE_OFF_MINUTE", 20)

# The "20-delta" target. Stored as an unsigned magnitude; the worker compares
# CE delta against +TARGET and PE delta against -TARGET when picking strikes.
DELTA20_TARGET_DELTA = _env_float("DELTA20_TARGET_DELTA", 0.20)

# Entry trigger: the monitored strike's LTP must drop to <= ref * (1 - drop).
DELTA20_ENTRY_DROP_PCT = _env_float("DELTA20_ENTRY_DROP_PCT", 0.05)

# Exit target: the monitored strike's LTP rising to >= ref * multiplier.
DELTA20_EXIT_MULTIPLIER = _env_float("DELTA20_EXIT_MULTIPLIER", 3.0)

# Hedge offset, expressed in number of strike steps (each step = ATM_STRIKE_STEP).
# 4 strikes on NIFTY = 200 points further OTM than the monitored strike.
DELTA20_HEDGE_STRIKES_OTM = _env_int("DELTA20_HEDGE_STRIKES_OTM", 4)

# Backoff between retries when the 09:20 reference capture fails (e.g. the
# DhanHQ option_chain endpoint is rate-limited or returns an empty payload).
DELTA20_CAPTURE_RETRY_SECONDS = _env_int("DELTA20_CAPTURE_RETRY_SECONDS", 5)


# =============================================================================
# LONG STRANGLE (AlgoTest port) - time-based, dual-leg, BUY-only
# =============================================================================
# Strategy in one paragraph (full notes live in Dependencies/env.example):
#   At STRANGLE_ENTRY_*:* (default 09:30) we BUY one lot of the OTM1 weekly CE
#   AND one lot of the OTM1 weekly PE - a "long strangle" that profits from a
#   big intraday move in EITHER direction and bleeds slowly on a quiet day.
#   The two legs are managed INDEPENDENTLY (AlgoTest "Square Off: Partial"):
#   each has its own 5% premium stop-loss with a "1:1" trailing stop (every +1%
#   the premium rises, the stop trails up by 1% of the entry premium). Anything
#   still open is force-closed at STRANGLE_SQUARE_OFF_*:* (default 15:15).
#   Entry is purely time-based (no indicator / signal generator), so the worker
#   holds the entire rule set itself - mirroring Delta20HedgedSpreadWorker.
#   Phase 2 (not yet implemented) will add momentum re-entry after a stop-out.
STRANGLE_LOTS = _scaled_int("STRANGLE", "STRANGLE_LOTS", 1)
# Strategy-wide safety backstop in INR across BOTH legs. The AlgoTest config
# had the overall stop-loss switched OFF, but the live runner always keeps a
# hard cap so a pathological day cannot run unbounded. Set 0 to disable (the
# per-leg stop and the time cutoff still apply).
STRANGLE_MAX_LOSS = _scaled_float("STRANGLE", "STRANGLE_MAX_LOSS", 10000.0)
STRANGLE_POLL_SECONDS = _env_int("STRANGLE_POLL_SECONDS", 2)

# Entry time (both legs open here, once) and the daily force-close cutoff.
STRANGLE_ENTRY_HOUR = _env_int("STRANGLE_ENTRY_HOUR", 9)
STRANGLE_ENTRY_MINUTE = _env_int("STRANGLE_ENTRY_MINUTE", 30)
STRANGLE_SQUARE_OFF_HOUR = _env_int("STRANGLE_SQUARE_OFF_HOUR", 15)
STRANGLE_SQUARE_OFF_MINUTE = _env_int("STRANGLE_SQUARE_OFF_MINUTE", 15)

# How many strikes out-of-the-money each leg is. 1 = OTM1 (CE = ATM+1 step,
# PE = ATM-1 step), where one step = ATM_STRIKE_STEP (50 for NIFTY).
STRANGLE_OTM_STEPS = _env_int("STRANGLE_OTM_STEPS", 1)

# Per-leg stop-loss as a fraction of the entry premium (0.05 = 5%). A leg
# exits when its premium drops to <= entry * (1 - STRANGLE_SL_PCT)...
STRANGLE_SL_PCT = _env_float("STRANGLE_SL_PCT", 0.05)
# ...but the stop TRAILS up as the premium rises. "1:1" = for every
# STRANGLE_TRAIL_TRIGGER_PCT (%) the premium gains over entry, lift the stop by
# STRANGLE_TRAIL_STEP_PCT (%) of the entry premium. With both at 1.0 the stop
# sits a constant 5% under the high-water premium once the trade is in profit.
STRANGLE_TRAIL_TRIGGER_PCT = _env_float("STRANGLE_TRAIL_TRIGGER_PCT", 1.0)
STRANGLE_TRAIL_STEP_PCT = _env_float("STRANGLE_TRAIL_STEP_PCT", 1.0)

# Momentum re-entry (AlgoTest "RE MOMENTUM"). After a leg is stopped out we do
# NOT re-buy immediately; we keep watching the SAME strike and re-enter only
# once its premium rebounds STRANGLE_REENTRY_MOMENTUM_PCT (default 5%) above the
# stop-out price - confirmation the move resumed in the buyer's favour. Repeats
# up to STRANGLE_MAX_REENTRIES (default 10) times per leg per day. Enabled by
# default because the source AlgoTest strategy had it on; set 0/false to make a
# stopped-out leg stay flat for the rest of the day.
STRANGLE_REENTRY_ENABLED = _env_bool("STRANGLE_REENTRY_ENABLED", True)
STRANGLE_REENTRY_MOMENTUM_PCT = _env_float("STRANGLE_REENTRY_MOMENTUM_PCT", 0.05)
STRANGLE_MAX_REENTRIES = _env_int("STRANGLE_MAX_REENTRIES", 10)


logger = logging.getLogger(LOGGER_NAME)


# =============================================================================
# LOGGING SETUP
# =============================================================================
def setup_logging() -> logging.Logger:
    """
    Configure the shared root logger for the whole runner.

    Why we configure the *root* logger (not just our named logger):
    - This file starts one fetcher thread plus the configured strategy workers.
    - Every thread creates a child logger like
      `nifty_multi_strategy_master_front_test_dhanhq.renko`.
    - Attaching handlers once at the root makes every child's output flow
      through the same file + console pipeline automatically.

    This function is idempotent: if handlers are already attached (for
    example, if it is called twice from a notebook), it returns early
    instead of stacking duplicate handlers.
    """
    configured_logger = logging.getLogger()
    if configured_logger.handlers:
        return logging.getLogger(LOGGER_NAME)

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    configured_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(threadName)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    configured_logger.addHandler(file_handler)
    configured_logger.addHandler(stream_handler)

    # Last-line credential guard, installed AFTER both handlers exist (the
    # filter is attached to the handlers as well, and handlers added later are
    # not covered). Every record -- including exception tracebacks, which
    # logging would otherwise append after all filters have run -- is scrubbed
    # on its way to the console and the append-mode log file.
    #
    # This is not belt-and-braces. dhanhq's marketfeed builds its websocket URL
    # as `wss://api-feed.dhan.co?version=2&token=<ACCESS_TOKEN>&clientId=...`,
    # so a connection exception can carry the LIVE trading token in its text,
    # and this file's log is routinely shared when diagnosing a session. Rather
    # than redact the handful of call sites that happen to log such an
    # exception today, the guard covers every call site that will ever exist.
    install_redaction_filter(configured_logger, environment_secrets(os.environ))
    return logging.getLogger(LOGGER_NAME)


# =============================================================================
# DYNAMIC MODULE IMPORT (for files whose paths contain spaces)
# =============================================================================
def load_module(module_name: str, file_path: Path):
    """
    Import a local Python file by its absolute path.

    Why this helper exists:
    - Several strategy folders contain spaces in their names, which break
      the standard `import package.module` syntax.
    - Some strategy logic files sit in folders that are not on Python's
      normal import path when this script starts.
    - We only want to import the reusable *signal/indicator logic* modules
      from those folders, not the bigger front-test controllers next to
      them.

    Steps:
    1. Temporarily add the file's directory to `sys.path`.
    2. Build an import spec from the file path.
    3. Execute the module once and cache it in `sys.modules`.
    4. Clean up the temporary `sys.path` entry.
    """
    inserted_path = False
    parent_dir = str(file_path.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
        inserted_path = True

    try:
        if module_name in sys.modules:
            return sys.modules[module_name]

        module_spec = importlib.util.spec_from_file_location(module_name, file_path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Could not build import spec for {file_path}")

        module = importlib.util.module_from_spec(module_spec)
        # Insert into `sys.modules` BEFORE exec so dataclass-with-slots and
        # other features that look up the module mid-execution work.
        sys.modules[module_name] = module
        try:
            module_spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        return module
    finally:
        if inserted_path and sys.path and sys.path[0] == parent_dir:
            sys.path.pop(0)


# Reusable signal/indicator logic modules.
# These are the ONLY external strategy code that the master file pulls in.
# All trade management lives in this file's worker classes.
RENKO_LOGIC = load_module(
    "master_renko_strategy_logic_9_21",
    ROOT_DIR / "Signal Generators" / "renko_strategy_logic_9_21.py",
)
EMA_LOGIC = load_module(
    "master_ema_trend_strategy_logic",
    ROOT_DIR / "Signal Generators" / "ema_trend_strategy_logic.py",
)
HEIKIN_LOGIC = load_module(
    "master_heikin_ashi_strategy_logic",
    ROOT_DIR / "Signal Generators" / "heikin_ashi_strategy_logic.py",
)
PROFIT_SHOOTER_LOGIC = load_module(
    "master_profit_shooter_strategy_logic",
    ROOT_DIR / "Signal Generators" / "Subhamoy Strategies" / "profit_shooter_strategy_logic.py",
)
GOLDMINE_LOGIC = load_module(
    "master_goldmine_strategy_logic",
    ROOT_DIR / "Signal Generators" / "Subhamoy Strategies" / "goldmine_strategy_logic.py",
)
MONEY_MACHINE_LOGIC = load_module(
    "master_money_machine_strategy_logic",
    ROOT_DIR / "Signal Generators" / "Subhamoy Strategies" / "money_machine_strategy_logic.py",
)
SUPERTREND_LOGIC = load_module(
    "master_supertrend_signal_generator_bullish",
    ROOT_DIR / "Signal Generators" / "supertrend_signal_generator_bullish.py",
)
DONCHIAN_BEARISH_LOGIC = load_module(
    "master_donchian_signal_generator_bearish",
    ROOT_DIR / "Signal Generators" / "donchian_signal_generator_bearish.py",
)
OPENING_STRIKE_LOGIC = load_module(
    "master_nifty_opening_strike_pcr_vwap_atr_signal_generator",
    ROOT_DIR / "Signal Generators" / "opening_strike_pcr_vwap_atr_signal_generator.py",
)
CPR_LOGIC = load_module(
    "master_cpr_strategy_logic",
    ROOT_DIR / "Signal Generators" / "CPR Strategy" / "cpr_strategy_logic.py",
)
# CPR Algo 3 (multi-instrument) reuses the engine above via `from cpr_strategy_logic
# import ...`. Alias the already-loaded engine under that bare name so loading the
# Algo 3 file binds to THIS instance instead of importing a second copy of it.
sys.modules.setdefault("cpr_strategy_logic", CPR_LOGIC)
CPR_ALGO3_LOGIC = load_module(
    "master_cpr_algo3_signal_generator",
    ROOT_DIR / "Signal Generators" / "CPR Strategy" / "cpr_algo3_signal_generator.py",
)
# CPR Algo 4 imports the same bare `cpr_strategy_logic` name aliased above, so
# it shares that already-loaded engine too.
CPR_ALGO4_LOGIC = load_module(
    "master_cpr_algo4_signal_generator",
    ROOT_DIR / "Signal Generators" / "CPR Strategy" / "cpr_algo4_signal_generator.py",
)

# CPR Codex AI modules are loaded from a directory whose name contains spaces,
# so their cross-file imports use bare ``cpr_ai_*`` sibling names. The collision
# guard below refuses to replace an unrelated module that already owns one of
# those names.
# SDK code remains lazy and runs in a sanitized subprocess; importing the master
# therefore does not authenticate Codex. Any failure restores the previous
# module table and disables only this optional worker.
CPR_AI_AVAILABLE = False
CPR_AI_IMPORT_ERROR = ""
_cpr_ai_sibling_names: tuple[str, ...] = ()
# Values are restored via sys.modules.update(), which needs real modules --
# `object` was too loose for that call.
_cpr_ai_previous_modules: dict[str, ModuleType] = {}
try:
    _cpr_ai_dir = ROOT_DIR / "Signal Generators" / "CPR AI Agent"
    _cpr_ai_sibling_names = tuple(
        path.stem for path in _cpr_ai_dir.glob("cpr_ai_*.py")
    )
    _cpr_ai_previous_modules = {}
    for _cpr_ai_name in _cpr_ai_sibling_names:
        _existing_cpr_ai_module = sys.modules.get(_cpr_ai_name)
        if _existing_cpr_ai_module is None:
            continue
        _existing_cpr_ai_file = getattr(_existing_cpr_ai_module, "__file__", "")
        try:
            _existing_is_ours = (
                Path(_existing_cpr_ai_file).resolve().parent
                == _cpr_ai_dir.resolve()
            )
        except (OSError, TypeError, ValueError):
            _existing_is_ours = False
        if not _existing_is_ours:
            _cpr_ai_previous_modules[_cpr_ai_name] = _existing_cpr_ai_module
    if _cpr_ai_previous_modules:
        # A bare sibling name already belongs to another importer. Loading our
        # space-containing directory would silently bind against or replace it.
        # Disable only this optional worker instead of shadowing that module.
        raise ImportError("CPR AI sibling module-name collision")
    CPR_AI_AGENT_LOGIC = load_module(
        "master_cpr_ai_agent", _cpr_ai_dir / "cpr_ai_agent.py"
    )
    CPR_AI_SIGNALS_LOGIC = load_module(
        "master_cpr_ai_signals", _cpr_ai_dir / "cpr_ai_signals.py"
    )
    CPR_AI_CONTEXT_LOGIC = load_module(
        "master_cpr_ai_context", _cpr_ai_dir / "cpr_ai_context.py"
    )
    CPR_AI_DECISION_LOGIC = load_module(
        "master_cpr_ai_decision_log", _cpr_ai_dir / "cpr_ai_decision_log.py"
    )
    # ``load_module`` exposes a spaced directory only while one file executes.
    # CPR AI intentionally delays importing its prompt, schema, and Codex runner
    # until the first completed bar, so removing that directory afterwards made
    # those production-only imports fail even though the standalone smoke test
    # could see its own script folder.  The collision guard above has already
    # proved that every ``cpr_ai_*`` bare name is either unused or belongs here,
    # so retaining this one narrow source directory is safe and intentional.
    if str(_cpr_ai_dir) not in sys.path:
        sys.path.insert(0, str(_cpr_ai_dir))

    # The delayed runner imports ``cpr_ai_agent`` by its sibling name.  Point
    # that name at the exact module the master already loaded; otherwise Python
    # would execute the agent file a second time and create incompatible copies
    # of its result dataclasses.
    sys.modules["cpr_ai_agent"] = CPR_AI_AGENT_LOGIC
    CPR_AI_AVAILABLE = True
except Exception as _cpr_ai_import_exc:  # optional strategy, never fatal
    for _cpr_ai_name in _cpr_ai_sibling_names:
        if _cpr_ai_name not in _cpr_ai_previous_modules:
            sys.modules.pop(_cpr_ai_name, None)
    sys.modules.update(_cpr_ai_previous_modules)
    CPR_AI_AGENT_LOGIC = None
    CPR_AI_SIGNALS_LOGIC = None
    CPR_AI_CONTEXT_LOGIC = None
    CPR_AI_DECISION_LOGIC = None
    CPR_AI_IMPORT_ERROR = type(_cpr_ai_import_exc).__name__
    logging.getLogger(LOGGER_NAME).warning(
        "CPR AI agent modules unavailable (%s); optional worker disabled.",
        CPR_AI_IMPORT_ERROR,
    )

# -----------------------------------------------------------------------------
# Live-execution layer (optional) - Kotak Neo, Shoonya, Flattrade, Dhan,
# Zerodha, or mStock.
# -----------------------------------------------------------------------------
# This is how real (non-paper) orders reach the broker. All six helpers expose
# the SAME contract: login/symbol resolution, typed place/status/cancel results,
# determinate-or-indeterminate open order/position queries, and logout. The runner
# uses whichever one LIVE_BROKER selects via a single generic `execution_client`.
# Each import is
# wrapped in try/except on purpose: if a broker's SDK/deps are missing, that
# client is set to None and the runner keeps working (the OTHER brokers, or
# paper-only). main() forces any "live" strategy back to paper when the selected
# client is None.
try:
    _kotak_execution_module = load_module(
        "master_kotak_execution",
        Path(__file__).resolve().parent / "Dependencies" / "Kotak API" / "kotak_execution.py",
    )
    kotak_execution_client = _kotak_execution_module.kotak_execution_client
except Exception as _kotak_import_exc:  # ImportError when SDK folder/deps missing
    kotak_execution_client = None
    logging.getLogger(LOGGER_NAME).warning(
        "Kotak execution layer unavailable (%s); Kotak live trading disabled.",
        _kotak_import_exc,
    )

try:
    _shoonya_execution_module = load_module(
        "master_shoonya_execution",
        Path(__file__).resolve().parent / "Dependencies" / "Shoonya API" / "shoonya_execution.py",
    )
    shoonya_execution_client = _shoonya_execution_module.shoonya_execution_client
except Exception as _shoonya_import_exc:  # ImportError when SDK folder/deps missing
    shoonya_execution_client = None
    logging.getLogger(LOGGER_NAME).warning(
        "Shoonya execution layer unavailable (%s); Shoonya live trading disabled.",
        _shoonya_import_exc,
    )

try:
    _flattrade_execution_module = load_module(
        "master_flattrade_execution",
        Path(__file__).resolve().parent / "Dependencies" / "Flattrade API" / "flattrade_execution.py",
    )
    flattrade_execution_client = _flattrade_execution_module.flattrade_execution_client
except Exception as _flattrade_import_exc:
    flattrade_execution_client = None
    logging.getLogger(LOGGER_NAME).warning(
        "Flattrade execution layer unavailable (%s); Flattrade live trading disabled.",
        _flattrade_import_exc,
    )

try:
    _dhan_execution_module = load_module(
        "master_dhan_execution",
        Path(__file__).resolve().parent / "Dependencies" / "Dhan API" / "dhan_execution.py",
    )
    dhan_execution_client = _dhan_execution_module.dhan_execution_client
except Exception as _dhan_import_exc:
    dhan_execution_client = None
    logging.getLogger(LOGGER_NAME).warning(
        "Dhan execution layer unavailable (%s); Dhan live trading disabled.",
        _dhan_import_exc,
    )

# Zerodha and mStock are requests-only adapters (no SDK). Besides being
# LIVE_BROKER choices, these same two singletons are what the optional
# position-group monitor closes carried positions through (docs/adr/0022).
try:
    _zerodha_execution_module = load_module(
        "master_zerodha_execution",
        Path(__file__).resolve().parent / "Dependencies" / "Zerodha API" / "zerodha_execution.py",
    )
    zerodha_execution_client = _zerodha_execution_module.zerodha_execution_client
except Exception as _zerodha_import_exc:
    zerodha_execution_client = None
    logging.getLogger(LOGGER_NAME).warning(
        "Zerodha execution layer unavailable (%s); Zerodha live trading disabled.",
        _zerodha_import_exc,
    )

try:
    _mstock_execution_module = load_module(
        "master_mstock_execution",
        Path(__file__).resolve().parent / "Dependencies" / "Mstock API" / "mstock_execution.py",
    )
    mstock_execution_client = _mstock_execution_module.mstock_execution_client
except Exception as _mstock_import_exc:
    mstock_execution_client = None
    logging.getLogger(LOGGER_NAME).warning(
        "mStock execution layer unavailable (%s); mStock live trading disabled.",
        _mstock_import_exc,
    )


def _select_execution_client(broker_name: str):
    """Return client, exchange, and product for one explicit broker selection.

    Keeping this decision in one small function makes the fail-closed behaviour
    easy to test.  A typo must never route real-money orders to another broker.

    Returns:
        ``(client, exchange_segment, product_type)``. Unknown names deliberately
        return ``(None, "", "INTRADAY")``; startup sees the missing client and
        forces every would-be live strategy back to paper mode.
    """
    broker = str(broker_name).upper().strip()
    if broker == "KOTAK":
        product = _env_str("KOTAK_PRODUCT_TYPE", "INTRADAY").upper().strip() or "INTRADAY"
        return kotak_execution_client, "nse_fo", product
    if broker == "SHOONYA":
        product = _env_str("SHOONYA_PRODUCT_TYPE", "INTRADAY").upper().strip() or "INTRADAY"
        return shoonya_execution_client, "NFO", product
    if broker == "FLATTRADE":
        product = _env_str("FLATTRADE_PRODUCT_TYPE", "INTRADAY").upper().strip() or "INTRADAY"
        return flattrade_execution_client, "NFO", product
    if broker == "DHAN":
        product = _env_str("DHAN_PRODUCT_TYPE", "INTRADAY").upper().strip() or "INTRADAY"
        return dhan_execution_client, "NSE_FNO", product
    if broker == "ZERODHA":
        product = _env_str("ZERODHA_PRODUCT_TYPE", "INTRADAY").upper().strip() or "INTRADAY"
        return zerodha_execution_client, "NFO", product
    if broker == "MSTOCK":
        product = _env_str("MSTOCK_PRODUCT_TYPE", "INTRADAY").upper().strip() or "INTRADAY"
        return mstock_execution_client, "NFO", product
    logging.getLogger(LOGGER_NAME).error(
        "Unknown LIVE_BROKER=%r (expected KOTAK, SHOONYA, FLATTRADE, DHAN, ZERODHA, "
        "or MSTOCK); "
        "live trading DISABLED (paper only).",
        broker_name,
    )
    return None, "", "INTRADAY"


# Pick the active broker from .env (default KOTAK). The rest of the runner only
# touches these three generic values. INTRADAY is same-day; NORMAL is carry-forward.
LIVE_BROKER = _env_str("LIVE_BROKER", "KOTAK").upper().strip() or "KOTAK"
execution_client, LIVE_EXCHANGE_SEGMENT, LIVE_PRODUCT_TYPE = _select_execution_client(
    LIVE_BROKER
)

# ADR-0023. Live trading normally arms only when the broker account holds no
# NIFTY/BANKNIFTY position at all. An operator who carries multi-week option
# positions in the SAME account can never pass that, so this opt-in switch lets
# the account audit excuse the carried legs they have DECLARED: legs inside a
# group of Dependencies/position_groups.json, for this broker, NRML, matching
# the broker row exactly. Off by default; with it off the audit is unchanged.
# Independent of GROUP_MONITOR_ENABLED: the groups file is only read here.
LIVE_TOLERATE_DECLARED_CARRIED_LEGS = _env_bool("LIVE_TOLERATE_DECLARED_CARRIED_LEGS", False)

# =============================================================================
# SIGNAL GENERATOR PORTS (ATM single-leg strategies ported from public repos)
# =============================================================================
# Fourteen extra ATM single-leg strategies re-implemented from public projects,
# kept alongside the other strategies under Signal Generators/: thirteen from the
# TradingBot project, plus the Regime Adaptive router from
# workratananmol-hub/nifty-options-paper-trading-bot (MIT).
# They are the SAME execution family as Renko/Goldmine/CPR (a LONG buys the ATM
# CE, a SHORT the ATM PE of the next-next expiry); each is namespaced by its own
# name so every knob is independently tunable from .env, exactly like the
# strategies above. (Pairs Trading is excluded - it needs two instruments;
# ML Ensemble requires scikit-learn.)
SIGNAL_GEN_DIR = ROOT_DIR / "Signal Generators"

SMA_CROSSOVER_LOGIC = load_module(
    "master_sma_crossover", SIGNAL_GEN_DIR / "sma_crossover_signal_generator.py"
)
BOLLINGER_BANDS_LOGIC = load_module(
    "master_bollinger_bands", SIGNAL_GEN_DIR / "bollinger_bands_signal_generator.py"
)
KELTNER_SQUEEZE_LOGIC = load_module(
    "master_keltner_squeeze", SIGNAL_GEN_DIR / "keltner_squeeze_signal_generator.py"
)
MEAN_REVERSION_ZSCORE_LOGIC = load_module(
    "master_mean_reversion_zscore", SIGNAL_GEN_DIR / "mean_reversion_zscore_signal_generator.py"
)
ML_ENSEMBLE_LOGIC = load_module(
    "master_ml_ensemble", SIGNAL_GEN_DIR / "ml_ensemble_signal_generator.py"
)
MULTI_TIMEFRAME_LOGIC = load_module(
    "master_multi_timeframe", SIGNAL_GEN_DIR / "multi_timeframe_signal_generator.py"
)
OPENING_RANGE_BREAKOUT_LOGIC = load_module(
    "master_opening_range_breakout", SIGNAL_GEN_DIR / "opening_range_breakout_signal_generator.py"
)
PARABOLIC_SAR_LOGIC = load_module(
    "master_parabolic_sar", SIGNAL_GEN_DIR / "parabolic_sar_signal_generator.py"
)
RSI_DIVERGENCE_LOGIC = load_module(
    "master_rsi_divergence", SIGNAL_GEN_DIR / "rsi_divergence_signal_generator.py"
)
RSI_REVERSAL_LOGIC = load_module(
    "master_rsi_reversal", SIGNAL_GEN_DIR / "rsi_reversal_signal_generator.py"
)
STOCHASTIC_LOGIC = load_module(
    "master_stochastic_oscillator", SIGNAL_GEN_DIR / "stochastic_oscillator_signal_generator.py"
)
SUPERTREND_PORT_LOGIC = load_module(
    "master_supertrend_port", SIGNAL_GEN_DIR / "supertrend_signal_generator.py"
)
VOLATILITY_BREAKOUT_LOGIC = load_module(
    "master_volatility_breakout", SIGNAL_GEN_DIR / "volatility_breakout_signal_generator.py"
)
# Regime-adaptive router (ported from the MIT-licensed
# workratananmol-hub/nifty-options-paper-trading-bot). It dispatches between an
# opening-range breakout and a VWAP fade on ADX. It lives in its own subfolder
# with its two candidate rules, which are library code with NO worker of their
# own, so the router can never double up on a candidate's signal -- see
# Signal Generators/Regime Adaptive Strategy/REGIME_PORTING_NOTES.md.
REGIME_ADAPTIVE_LOGIC = load_module(
    "master_regime_adaptive",
    SIGNAL_GEN_DIR / "Regime Adaptive Strategy" / "regime_adaptive_signal_generator.py",
)

# =============================================================================
# SL HUNTING AI AGENT (optional, LLM-driven strategy)
# =============================================================================
# A Claude-Agent-SDK strategy that trades the discretionary "SL Hunting" price-
# action method on NIFTY ATM options. It is OPT-IN via SL_HUNTING_ENABLED and an
# OPTIONAL component: its extra deps (claude-agent-sdk, pydantic) are imported
# here behind try/except exactly like the broker layer above, so a missing dep
# just disables this one worker and never breaks the rest of the runner or the
# unittest suite. The heavy Claude Agent SDK is imported lazily at decision time
# (inside the agent), so only `pydantic` must be importable for the worker to load.
#
# The folder has cross-importing modules all prefixed `sl_hunting_*`, so we add it
# to sys.path once and import by name (cleaner than load_module for a multi-file
# folder; the unique prefix avoids any sys.modules collision).
SL_HUNTING_ENABLED = _env_bool("SL_HUNTING_ENABLED", False)
SL_HUNTING_DIR = SIGNAL_GEN_DIR / "SL Hunting AI Agent"
SL_HUNTING_AVAILABLE = False
# Annotated `Any` because that is what they genuinely are: handles to modules
# resolved by importlib at runtime, whose attributes cannot be known statically.
# It also makes them consistent with every OTHER dynamically loaded module in
# this file -- those come from load_module(), which has no return annotation and
# so already yields Any. These five differ only in being pre-initialised to None
# for the disabled case, which is what made the checker track a `Module | None`
# union and reject every attribute access behind the SL_HUNTING_AVAILABLE guard.
SL_HUNTING_AGENT_MODULE: Any = None
SL_HUNTING_EXECUTOR_MODULE: Any = None
SL_HUNTING_JOURNAL_MODULE: Any = None
SL_HUNTING_LESSONS_MODULE: Any = None
SL_HUNTING_INDICATORS_MODULE: Any = None
SL_HUNTING_INDICATOR_CONFIG: Any = None
if SL_HUNTING_ENABLED:
    try:
        if str(SL_HUNTING_DIR) not in sys.path:
            sys.path.insert(0, str(SL_HUNTING_DIR))
        SL_HUNTING_AGENT_MODULE = importlib.import_module("sl_hunting_agent")
        SL_HUNTING_EXECUTOR_MODULE = importlib.import_module("sl_hunting_executor")
        SL_HUNTING_JOURNAL_MODULE = importlib.import_module("sl_hunting_journal")
        SL_HUNTING_LESSONS_MODULE = importlib.import_module("sl_hunting_lessons")
        # v6c: the opening-follow window (first two decisions of a FLAT open after
        # a stalled prior session) has its own kill switch; off makes the
        # `levels` tool report it switched off, so the agent never sees it active.
        SL_HUNTING_INDICATORS_MODULE = importlib.import_module("sl_hunting_indicators")
        SL_HUNTING_INDICATOR_CONFIG = SL_HUNTING_INDICATORS_MODULE.SLHuntingIndicatorConfig(
            opening_follow_enabled=_env_bool("SL_HUNTING_OPENING_FOLLOW_ENABLED", True)
        )
        SL_HUNTING_AVAILABLE = True
        logging.getLogger(LOGGER_NAME).info(
            "SL Hunting AI Agent loaded (model=%s); add SL_HUNTING_LIVE_TRADING + "
            "LIVE_TRADING_ENABLED for real orders.",
            _env_str("SL_HUNTING_MODEL", "claude-opus-4-8"),
        )
    except Exception as _sl_hunting_import_exc:  # missing pydantic / SDK / import error
        logging.getLogger(LOGGER_NAME).warning(
            "SL Hunting AI Agent unavailable (%s); that strategy is disabled. "
            "Install its deps with `pip install claude-agent-sdk pydantic`.",
            _sl_hunting_import_exc,
        )

# Each port is fully namespaced by its own prefix (<STRATEGY>_<FIELD>), so every
# operational knob (poll/lots/timing/risk) and every indicator field is an
# independent .env override - the same pattern Goldmine/Money Machine use. The
# operational knobs are built per strategy by _signal_gen_ops() (defined next to
# the worker factory below); the indicator configs are built explicitly here so
# each field stays greppable.
SMA_CROSSOVER_CONFIG = SMA_CROSSOVER_LOGIC.SMACrossoverConfig(
    short_window=_env_int("SMA_CROSSOVER_SHORT_WINDOW", 9),
    long_window=_env_int("SMA_CROSSOVER_LONG_WINDOW", 21),
    stop_loss_pct=_env_float("SMA_CROSSOVER_STOP_LOSS_PCT", 0.015),
    target_pct=_env_float("SMA_CROSSOVER_TARGET_PCT", 0.03),
)
BOLLINGER_BANDS_CONFIG = BOLLINGER_BANDS_LOGIC.BollingerBandsConfig(
    bb_period=_env_int("BOLLINGER_BANDS_BB_PERIOD", 20),
    bb_std=_env_float("BOLLINGER_BANDS_BB_STD", 2.0),
    stop_loss_pct=_env_float("BOLLINGER_BANDS_STOP_LOSS_PCT", 0.02),
)
KELTNER_SQUEEZE_CONFIG = KELTNER_SQUEEZE_LOGIC.KeltnerSqueezeConfig(
    bb_period=_env_int("KELTNER_SQUEEZE_BB_PERIOD", 20),
    bb_std=_env_float("KELTNER_SQUEEZE_BB_STD", 2.0),
    kc_period=_env_int("KELTNER_SQUEEZE_KC_PERIOD", 20),
    kc_atr_period=_env_int("KELTNER_SQUEEZE_KC_ATR_PERIOD", 20),
    kc_multiplier=_env_float("KELTNER_SQUEEZE_KC_MULTIPLIER", 1.5),
    macd_fast=_env_int("KELTNER_SQUEEZE_MACD_FAST", 12),
    macd_slow=_env_int("KELTNER_SQUEEZE_MACD_SLOW", 26),
    macd_signal=_env_int("KELTNER_SQUEEZE_MACD_SIGNAL", 9),
    stop_loss_pct=_env_float("KELTNER_SQUEEZE_STOP_LOSS_PCT", 0.02),
    target_pct=_env_float("KELTNER_SQUEEZE_TARGET_PCT", 0.04),
)
MEAN_REVERSION_ZSCORE_CONFIG = MEAN_REVERSION_ZSCORE_LOGIC.MeanReversionZscoreConfig(
    lookback_period=_env_int("MEAN_REVERSION_ZSCORE_LOOKBACK_PERIOD", 20),
    entry_z=_env_float("MEAN_REVERSION_ZSCORE_ENTRY_Z", 2.0),
    exit_z=_env_float("MEAN_REVERSION_ZSCORE_EXIT_Z", 0.0),
    stop_loss_pct=_env_float("MEAN_REVERSION_ZSCORE_STOP_LOSS_PCT", 0.03),
)
ML_ENSEMBLE_CONFIG = ML_ENSEMBLE_LOGIC.MLEnsembleConfig(
    rsi_fast=_env_int("ML_ENSEMBLE_RSI_FAST", 7),
    rsi_slow=_env_int("ML_ENSEMBLE_RSI_SLOW", 14),
    macd_fast=_env_int("ML_ENSEMBLE_MACD_FAST", 12),
    macd_slow=_env_int("ML_ENSEMBLE_MACD_SLOW", 26),
    macd_signal=_env_int("ML_ENSEMBLE_MACD_SIGNAL", 9),
    bb_period=_env_int("ML_ENSEMBLE_BB_PERIOD", 20),
    bb_std=_env_float("ML_ENSEMBLE_BB_STD", 2.0),
    atr_period=_env_int("ML_ENSEMBLE_ATR_PERIOD", 14),
    vol_window=_env_int("ML_ENSEMBLE_VOL_WINDOW", 20),
    training_window=_env_int("ML_ENSEMBLE_TRAINING_WINDOW", 200),
    retrain_every=_env_int("ML_ENSEMBLE_RETRAIN_EVERY", 20),
    forward_bars=_env_int("ML_ENSEMBLE_FORWARD_BARS", 5),
    buy_threshold=_env_float("ML_ENSEMBLE_BUY_THRESHOLD", 0.6),
    sell_threshold=_env_float("ML_ENSEMBLE_SELL_THRESHOLD", 0.4),
    n_estimators=_env_int("ML_ENSEMBLE_N_ESTIMATORS", 100),
    max_depth=_env_int("ML_ENSEMBLE_MAX_DEPTH", 5),
    min_training_rows=_env_int("ML_ENSEMBLE_MIN_TRAINING_ROWS", 50),
    random_state=_env_int("ML_ENSEMBLE_RANDOM_STATE", 42),
    stop_loss_pct=_env_float("ML_ENSEMBLE_STOP_LOSS_PCT", 0.025),
    target_pct=_env_float("ML_ENSEMBLE_TARGET_PCT", 0.05),
)
MULTI_TIMEFRAME_CONFIG = MULTI_TIMEFRAME_LOGIC.MultiTimeframeConfig(
    trend_sma_period=_env_int("MULTI_TIMEFRAME_TREND_SMA_PERIOD", 50),
    ema_fast=_env_int("MULTI_TIMEFRAME_EMA_FAST", 9),
    ema_slow=_env_int("MULTI_TIMEFRAME_EMA_SLOW", 21),
    rsi_period=_env_int("MULTI_TIMEFRAME_RSI_PERIOD", 14),
    rsi_buy_min=_env_float("MULTI_TIMEFRAME_RSI_BUY_MIN", 40.0),
    rsi_buy_max=_env_float("MULTI_TIMEFRAME_RSI_BUY_MAX", 70.0),
    rsi_sell_min=_env_float("MULTI_TIMEFRAME_RSI_SELL_MIN", 30.0),
    rsi_sell_max=_env_float("MULTI_TIMEFRAME_RSI_SELL_MAX", 60.0),
    stop_loss_pct=_env_float("MULTI_TIMEFRAME_STOP_LOSS_PCT", 0.02),
    target_pct=_env_float("MULTI_TIMEFRAME_TARGET_PCT", 0.04),
)
OPENING_RANGE_BREAKOUT_CONFIG = OPENING_RANGE_BREAKOUT_LOGIC.OpeningRangeBreakoutConfig(
    atr_period=_env_int("OPENING_RANGE_BREAKOUT_ATR_PERIOD", 14),
    atr_multiplier=_env_float("OPENING_RANGE_BREAKOUT_ATR_MULTIPLIER", 0.3),
    stop_loss_pct=_env_float("OPENING_RANGE_BREAKOUT_STOP_LOSS_PCT", 0.015),
    target_pct=_env_float("OPENING_RANGE_BREAKOUT_TARGET_PCT", 0.03),
)
PARABOLIC_SAR_CONFIG = PARABOLIC_SAR_LOGIC.ParabolicSARConfig(
    af_start=_env_float("PARABOLIC_SAR_AF_START", 0.02),
    af_step=_env_float("PARABOLIC_SAR_AF_STEP", 0.02),
    af_max=_env_float("PARABOLIC_SAR_AF_MAX", 0.2),
    adx_period=_env_int("PARABOLIC_SAR_ADX_PERIOD", 14),
    adx_min=_env_float("PARABOLIC_SAR_ADX_MIN", 20.0),
    stop_loss_pct=_env_float("PARABOLIC_SAR_STOP_LOSS_PCT", 0.02),
    target_pct=_env_float("PARABOLIC_SAR_TARGET_PCT", 0.04),
)
RSI_DIVERGENCE_CONFIG = RSI_DIVERGENCE_LOGIC.RSIDivergenceConfig(
    rsi_period=_env_int("RSI_DIVERGENCE_RSI_PERIOD", 14),
    swing_window=_env_int("RSI_DIVERGENCE_SWING_WINDOW", 5),
    stop_loss_pct=_env_float("RSI_DIVERGENCE_STOP_LOSS_PCT", 0.02),
    target_pct=_env_float("RSI_DIVERGENCE_TARGET_PCT", 0.04),
)
RSI_REVERSAL_CONFIG = RSI_REVERSAL_LOGIC.RSIReversalConfig(
    rsi_period=_env_int("RSI_REVERSAL_RSI_PERIOD", 14),
    oversold=_env_float("RSI_REVERSAL_OVERSOLD", 30.0),
    overbought=_env_float("RSI_REVERSAL_OVERBOUGHT", 70.0),
    exit_at_mean=bool(_env_int("RSI_REVERSAL_EXIT_AT_MEAN", 1)),
    mean_level=_env_float("RSI_REVERSAL_MEAN_LEVEL", 50.0),
    stop_loss_pct=_env_float("RSI_REVERSAL_STOP_LOSS_PCT", 0.02),
    target_pct=_env_float("RSI_REVERSAL_TARGET_PCT", 0.04),
)
STOCHASTIC_CONFIG = STOCHASTIC_LOGIC.StochasticOscillatorConfig(
    k_period=_env_int("STOCHASTIC_K_PERIOD", 14),
    d_period=_env_int("STOCHASTIC_D_PERIOD", 3),
    smooth_k=_env_int("STOCHASTIC_SMOOTH_K", 3),
    oversold=_env_float("STOCHASTIC_OVERSOLD", 20.0),
    overbought=_env_float("STOCHASTIC_OVERBOUGHT", 80.0),
    zone_buffer=_env_float("STOCHASTIC_ZONE_BUFFER", 10.0),
    trend_filter_period=_env_int("STOCHASTIC_TREND_FILTER_PERIOD", 50),
    stop_loss_pct=_env_float("STOCHASTIC_STOP_LOSS_PCT", 0.015),
    target_pct=_env_float("STOCHASTIC_TARGET_PCT", 0.03),
)
SUPERTREND_PORT_CONFIG = SUPERTREND_PORT_LOGIC.SupertrendConfig(
    atr_period=_env_int("SUPERTREND_PORT_ATR_PERIOD", 10),
    multiplier=_env_float("SUPERTREND_PORT_MULTIPLIER", 3.0),
    target_pct=_env_float("SUPERTREND_PORT_TARGET_PCT", 0.0),
)
VOLATILITY_BREAKOUT_CONFIG = VOLATILITY_BREAKOUT_LOGIC.VolatilityBreakoutConfig(
    k_factor=_env_float("VOLATILITY_BREAKOUT_K_FACTOR", 0.5),
    stop_loss_pct=_env_float("VOLATILITY_BREAKOUT_STOP_LOSS_PCT", 0.02),
    target_pct=_env_float("VOLATILITY_BREAKOUT_TARGET_PCT", 0.04),
)
REGIME_ADAPTIVE_CONFIG = REGIME_ADAPTIVE_LOGIC.RegimeAdaptiveConfig(
    adx_period=_env_int("REGIME_ADAPTIVE_ADX_PERIOD", 14),
    atr_period=_env_int("REGIME_ADAPTIVE_ATR_PERIOD", 14),
    opening_range_minutes=_env_int("REGIME_ADAPTIVE_OPENING_RANGE_MINUTES", 15),
    adx_trend_threshold=_env_float("REGIME_ADAPTIVE_ADX_TREND_THRESHOLD", 20.0),
    adx_meanrev_ceiling=_env_float("REGIME_ADAPTIVE_ADX_MEANREV_CEILING", 25.0),
    breakout_buffer_atr_mult=_env_float("REGIME_ADAPTIVE_BREAKOUT_BUFFER_ATR_MULT", 0.05),
    breakout_buffer_min_points=_env_float("REGIME_ADAPTIVE_BREAKOUT_BUFFER_MIN_POINTS", 2.0),
    meanrev_atr_mult=_env_float("REGIME_ADAPTIVE_MEANREV_ATR_MULT", 0.6),
    meanrev_min_points=_env_float("REGIME_ADAPTIVE_MEANREV_MIN_POINTS", 15.0),
    stop_loss_pct=_env_float("REGIME_ADAPTIVE_STOP_LOSS_PCT", 0.015),
    target_pct=_env_float("REGIME_ADAPTIVE_TARGET_PCT", 0.03),
)


# =============================================================================
# STRATEGY CONFIG OBJECTS
# =============================================================================
# The EMA Trend logic uses a config dataclass for its tunable parameters.
# Building it here (with `_env_*` overrides) keeps every parameter visible in
# one block and lets ops tune behaviour without editing strategy code.
EMA_STRATEGY_CONFIG = EMA_LOGIC.EMATrendConfig(
    ema_fast_period=_env_int("EMA_TREND_FAST_PERIOD", 4),
    ema_mid_period=_env_int("EMA_TREND_MID_PERIOD", 11),
    ema_slow_period=_env_int("EMA_TREND_SLOW_PERIOD", 18),
    atr_period=_env_int("EMA_TREND_ATR_PERIOD", 14),
    adx_period=_env_int("EMA_TREND_ADX_PERIOD", 14),
    slope_lookback=_env_int("EMA_TREND_SLOPE_LOOKBACK", 3),
    adx_threshold=_env_float("EMA_TREND_ADX_THRESHOLD", 20.0),
    distance_atr_multiplier=_env_float("EMA_TREND_DISTANCE_ATR_MULT", 0.5),
    ema11_slope_atr_multiplier=_env_float("EMA_TREND_EMA11_SLOPE_ATR_MULT", 0.3),
    ema18_slope_atr_multiplier=_env_float("EMA_TREND_EMA18_SLOPE_ATR_MULT", 0.2),
)

# CPR uses its own config dataclass. The defaults already encode the PDF's
# indicator periods and entry filters, so we keep them as-is (all three
# sub-algos -- ALGO1, ALGO2 zone, RSI divergence -- stay enabled by default).
CPR_STRATEGY_CONFIG = CPR_LOGIC.CPRStrategyConfig()

# CPR Algo 3 wraps the same indicator config (so its CPR/VWAP/RSI/ARSI match the
# other CPR algos) plus the PDF's 45/60 RSI-vs-ARSI thresholds (its own defaults).
CPR_ALGO3_CONFIG = CPR_ALGO3_LOGIC.CPRAlgo3Config()


def _build_cpr_algo4_config() -> tuple[Any, str]:
    """Build CPR Algo 4's config from `.env` without ever crashing the runner.

    An impossible entry cutoff (hour 25, or one not after the 09:25 day-type
    bar) falls back to the default cutoff for PAPER. The rejection text is
    returned alongside, and `_live_config_errors` turns it into a refusal to
    trade Algo 4 live.
    """

    options = {
        "exit_mode": CPR_ALGO4_EXIT_MODE,
        "first30_target": CPR_ALGO4_FIRST30_TARGET,
        "scale_in_enabled": CPR_ALGO4_SCALE_IN_ENABLED,
    }
    try:
        cutoff = dt_time(CPR_ALGO4_ENTRY_CUTOFF_HOUR, CPR_ALGO4_ENTRY_CUTOFF_MINUTE)
        return CPR_ALGO4_LOGIC.CPRAlgo4Config(entry_cutoff=cutoff, **options), ""
    except ValueError as exc:
        return CPR_ALGO4_LOGIC.CPRAlgo4Config(**options), str(exc)


CPR_ALGO4_CONFIG, CPR_ALGO4_CONFIG_ERROR = _build_cpr_algo4_config()

# Profit Shooter also uses a config dataclass. Same idea: every tunable goes
# through `_env_*` so the env can override defaults without editing code.
PROFIT_SHOOTER_STRATEGY_CONFIG = PROFIT_SHOOTER_LOGIC.ProfitShooterConfig(
    sma_fast_period=_env_int("PROFIT_SHOOTER_SMA_FAST_PERIOD", 20),
    sma_slow_period=_env_int("PROFIT_SHOOTER_SMA_SLOW_PERIOD", 200),
    atr_period=_env_int("PROFIT_SHOOTER_ATR_PERIOD", 14),
    trailing_ema_period=_env_int("PROFIT_SHOOTER_TRAILING_EMA_PERIOD", 9),
    trend_lookback=_env_int("PROFIT_SHOOTER_TREND_LOOKBACK", 3),
    pullback_lookback=_env_int("PROFIT_SHOOTER_PULLBACK_LOOKBACK", 3),
    pullback_min_count=_env_int("PROFIT_SHOOTER_PULLBACK_MIN_COUNT", 2),
    proximity_atr_multiple=_env_float("PROFIT_SHOOTER_PROXIMITY_ATR_MULT", 0.5),
    tick_size=_env_float("PROFIT_SHOOTER_TICK_SIZE", 0.05),
    sl_atr_buffer=_env_float("PROFIT_SHOOTER_SL_ATR_BUFFER", 0.2),
    target_r_multiple=_env_float("PROFIT_SHOOTER_TARGET_R_MULT", 1.5),
    pin_bar_body_max_ratio=_env_float("PROFIT_SHOOTER_PIN_BAR_BODY_MAX_RATIO", 0.30),
    pin_bar_long_wick_min_ratio=_env_float("PROFIT_SHOOTER_PIN_BAR_LONG_WICK_MIN_RATIO", 0.60),
    pin_bar_wick_to_body_multiple=_env_float("PROFIT_SHOOTER_PIN_BAR_WICK_TO_BODY_MULT", 2.0),
    pin_bar_opposite_wick_max_ratio=_env_float("PROFIT_SHOOTER_PIN_BAR_OPPOSITE_WICK_MAX_RATIO", 0.15),
    pin_bar_end_zone_ratio=_env_float("PROFIT_SHOOTER_PIN_BAR_END_ZONE_RATIO", 0.40),
)
# Operational sizing/risk for Profit Shooter (separate from signal config).
PROFIT_SHOOTER_LOTS = _scaled_int("PROFIT_SHOOTER", "PROFIT_SHOOTER_LOTS", 1)
# Per-trade rupee risk budget used by Profit Shooter's dynamic position sizer.
# The worker floors affordable whole lots, rejects a setup when even one lot
# exceeds the budget, and never exceeds the namespaced maximum.
PROFIT_SHOOTER_RISK_BUDGET = _scaled_float("PROFIT_SHOOTER", "PROFIT_SHOOTER_RISK_BUDGET", 2500.0)
PROFIT_SHOOTER_MAX_LOTS = _scaled_int("PROFIT_SHOOTER", "PROFIT_SHOOTER_MAX_LOTS", 5)
# Capital and the loss PERCENTAGE stay unscaled; their PRODUCT (the absolute
# daily cap) carries the multiplier, so the cap grows with size exactly once.
PROFIT_SHOOTER_STARTING_CAPITAL = _env_float("PROFIT_SHOOTER_STARTING_CAPITAL", 600000.0)
PROFIT_SHOOTER_DAILY_MAX_LOSS_PCT = _env_float("PROFIT_SHOOTER_DAILY_MAX_LOSS_PCT", 0.03)
PROFIT_SHOOTER_MAX_LOSS = (
    PROFIT_SHOOTER_STARTING_CAPITAL
    * PROFIT_SHOOTER_DAILY_MAX_LOSS_PCT
    * _strategy_size_multiplier("PROFIT_SHOOTER")
)
PROFIT_SHOOTER_MIN_BARS = (
    max(
        PROFIT_SHOOTER_STRATEGY_CONFIG.sma_fast_period,
        PROFIT_SHOOTER_STRATEGY_CONFIG.sma_slow_period,
        PROFIT_SHOOTER_STRATEGY_CONFIG.atr_period,
        PROFIT_SHOOTER_STRATEGY_CONFIG.trailing_ema_period,
    )
    + max(
        PROFIT_SHOOTER_STRATEGY_CONFIG.trend_lookback,
        PROFIT_SHOOTER_STRATEGY_CONFIG.pullback_lookback,
    )
    + 2
)

# Goldmine uses a config dataclass for its indicator/pattern tunables. Every
# field is env-driven so ops can tune behaviour without editing strategy code.
GOLDMINE_STRATEGY_CONFIG = GOLDMINE_LOGIC.GoldmineStrategyConfig(
    sma_fast_period=_env_int("GOLDMINE_SMA_FAST_PERIOD", 20),
    sma_slow_period=_env_int("GOLDMINE_SMA_SLOW_PERIOD", 200),
    atr_period=_env_int("GOLDMINE_ATR_PERIOD", 14),
    slope_lookback=_env_int("GOLDMINE_SLOPE_LOOKBACK", 3),
    pullback_lookback=_env_int("GOLDMINE_PULLBACK_LOOKBACK", 3),
    pullback_min_count=_env_int("GOLDMINE_PULLBACK_MIN_COUNT", 2),
    near_sma_atr_multiple=_env_float("GOLDMINE_NEAR_SMA_ATR_MULT", 0.5),
    engulf_tolerance=_env_float("GOLDMINE_ENGULF_TOLERANCE", 0.05),
    target_atr_multiple=_env_float("GOLDMINE_TARGET_ATR_MULT", 2.0),
    max_bars_in_trade=_env_int("GOLDMINE_MAX_BARS_IN_TRADE", 6),
)
# Operational sizing/risk for Goldmine (Profit-Shooter-style dynamic sizing).
# GOLDMINE_LOTS is retained for compatibility and paper snapshots; normal
# entries use the fail-closed per-trade budget and maximum below.
GOLDMINE_LOTS = _scaled_int("GOLDMINE", "GOLDMINE_LOTS", 1)
GOLDMINE_RISK_BUDGET = _scaled_float("GOLDMINE", "GOLDMINE_RISK_BUDGET", 2500.0)
GOLDMINE_MAX_LOTS = _scaled_int("GOLDMINE", "GOLDMINE_MAX_LOTS", 5)
# Capital and the loss PERCENTAGE stay unscaled; their PRODUCT carries the
# multiplier (see the PROFIT_SHOOTER block above for the reasoning).
GOLDMINE_STARTING_CAPITAL = _env_float("GOLDMINE_STARTING_CAPITAL", 600000.0)
GOLDMINE_DAILY_MAX_LOSS_PCT = _env_float("GOLDMINE_DAILY_MAX_LOSS_PCT", 0.03)
GOLDMINE_MAX_LOSS = (
    GOLDMINE_STARTING_CAPITAL
    * GOLDMINE_DAILY_MAX_LOSS_PCT
    * _strategy_size_multiplier("GOLDMINE")
)

# Money Machine config dataclass. Same env-driven approach as Goldmine.
MONEY_MACHINE_STRATEGY_CONFIG = MONEY_MACHINE_LOGIC.MoneyMachineStrategyConfig(
    sma_fast_period=_env_int("MONEY_MACHINE_SMA_FAST_PERIOD", 20),
    sma_slow_period=_env_int("MONEY_MACHINE_SMA_SLOW_PERIOD", 200),
    atr_period=_env_int("MONEY_MACHINE_ATR_PERIOD", 14),
    slope_lookback=_env_int("MONEY_MACHINE_SLOPE_LOOKBACK", 3),
    near_sma_atr_multiple=_env_float("MONEY_MACHINE_NEAR_SMA_ATR_MULT", 0.5),
    compression_window=_env_int("MONEY_MACHINE_COMPRESSION_WINDOW", 3),
    compression_range_atr_multiple=_env_float("MONEY_MACHINE_COMPRESSION_RANGE_ATR_MULT", 0.75),
    marubozu_body_min_ratio=_env_float("MONEY_MACHINE_MARUBOZU_BODY_MIN_RATIO", 0.80),
    marubozu_wick_max_ratio=_env_float("MONEY_MACHINE_MARUBOZU_WICK_MAX_RATIO", 0.15),
    require_breakout_close=bool(_env_int("MONEY_MACHINE_REQUIRE_BREAKOUT_CLOSE", 1)),
    target_atr_multiple=_env_float("MONEY_MACHINE_TARGET_ATR_MULT", 2.0),
)
# Operational sizing/risk for Money Machine (same dynamic sizing as Goldmine).
MONEY_MACHINE_LOTS = _scaled_int("MONEY_MACHINE", "MONEY_MACHINE_LOTS", 1)
MONEY_MACHINE_RISK_BUDGET = _scaled_float("MONEY_MACHINE", "MONEY_MACHINE_RISK_BUDGET", 2500.0)
MONEY_MACHINE_MAX_LOTS = _scaled_int("MONEY_MACHINE", "MONEY_MACHINE_MAX_LOTS", 5)
# Capital and the loss PERCENTAGE stay unscaled; their PRODUCT carries the
# multiplier (see the PROFIT_SHOOTER block above for the reasoning).
MONEY_MACHINE_STARTING_CAPITAL = _env_float("MONEY_MACHINE_STARTING_CAPITAL", 600000.0)
MONEY_MACHINE_DAILY_MAX_LOSS_PCT = _env_float("MONEY_MACHINE_DAILY_MAX_LOSS_PCT", 0.03)
MONEY_MACHINE_MAX_LOSS = (
    MONEY_MACHINE_STARTING_CAPITAL
    * MONEY_MACHINE_DAILY_MAX_LOSS_PCT
    * _strategy_size_multiplier("MONEY_MACHINE")
)

# Settings objects for the two Hedged Puts strategies.
SUPERTREND_SETTINGS = SUPERTREND_LOGIC.SupertrendSettings(
    atr_length=SUPERTREND_ATR_LENGTH,
    factor=SUPERTREND_FACTOR,
)
DONCHIAN_BEARISH_SETTINGS = DONCHIAN_BEARISH_LOGIC.DonchianSettings(
    length=DONCHIAN_LENGTH,
)

# Opening Strike PCR/VWAP/ATR uses a frozen dataclass for its tunables.
# Same pattern as EMA / Profit Shooter -- every parameter is `_env_*`
# driven so ops can tune behaviour without editing strategy code.
OPENING_STRIKE_STRATEGY_CONFIG = OPENING_STRIKE_LOGIC.NiftyOpeningStrikePCRVWAPATRConfig(
    strike_step=int(ATM_STRIKE_STEP),
    strike_window_n=_env_int("OPENING_STRIKE_STRIKE_WINDOW_N", 3),
    pcr_bullish_threshold=_env_float("OPENING_STRIKE_PCR_BULLISH_THRESHOLD", 1.2),
    pcr_bearish_threshold=_env_float("OPENING_STRIKE_PCR_BEARISH_THRESHOLD", 0.8),
    option_moneyness="ATM",
    atr_period=_env_int("OPENING_STRIKE_ATR_PERIOD", 14),
    vwap_near_atr_multiplier=_env_float("OPENING_STRIKE_VWAP_NEAR_ATR_MULT", 0.5),
    enable_rsi_filter=bool(_env_int("OPENING_STRIKE_ENABLE_RSI_FILTER", 0)),
    rsi_period=_env_int("OPENING_STRIKE_RSI_PERIOD", 14),
    buy_rsi_min=_env_float("OPENING_STRIKE_BUY_RSI_MIN", 50.0),
    sell_rsi_max=_env_float("OPENING_STRIKE_SELL_RSI_MAX", 50.0),
    initial_sl_points=_env_float("OPENING_STRIKE_INITIAL_SL_POINTS", 20.0),
    expiry_selection=_env_str("OPENING_STRIKE_EXPIRY_SELECTION", "NEXT_WEEKLY"),
    # Single entry per day matches the signal-generator default and the
    # "fix the opening strike, fire once" intent of the strategy.
    allow_multiple_entries=bool(_env_int("OPENING_STRIKE_ALLOW_MULTIPLE_ENTRIES", 0)),
)

# Minimum number of derived (e.g. 5-min) candles before the engine can
# evaluate. `_calculate_atr` needs `atr_period` samples; we add 2 bars of
# slack so the first usable signal lands AFTER warmup, not on it.
OPENING_STRIKE_MIN_BARS = int(OPENING_STRIKE_STRATEGY_CONFIG.atr_period) + 2
if OPENING_STRIKE_STRATEGY_CONFIG.enable_rsi_filter:
    OPENING_STRIKE_MIN_BARS = max(
        OPENING_STRIKE_MIN_BARS,
        int(OPENING_STRIKE_STRATEGY_CONFIG.rsi_period) + 2,
    )


# =============================================================================
# DATA CLASSES
# =============================================================================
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
COACH_ELIGIBLE_PRICE_QUALITIES = frozenset(
    {PRICE_QUALITY_BROKER_FILL, PRICE_QUALITY_PAPER_FRESH_MARK}
)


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

        return any(
            state is not None and state.exposure_possible
            for state in (self.main_live_leg, self.hedge_live_leg)
        )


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

    def get(
        self, timeframe: str, *, instrument: str = PRIMARY_INSTRUMENT
    ) -> MarketSnapshot | None:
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
                key: snapshot.fetched_at
                for key, snapshot in self._ltp_snapshots.items()
                if key in required_ltp_keys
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
    units = {
        "us" if value > 1e14 else "ms" if value > 1e11 else "s"
        for value in nums
    }
    if len(units) != 1:
        raise MarketDataValidationError(
            f"Dhan timestamp payload mixes epoch units: {', '.join(sorted(units))}"
        )


def normalize_dhan_intraday_response(resp) -> pd.DataFrame:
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
    resampled["source_bar_count"] = (
        indexed["close"].resample(rule, label="left", closed="left").count()
    )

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
                    "DhanContext produced no HTTP layer; market-data calls keep "
                    "the SDK's 60s default timeout."
                )
        except Exception as exc:  # pragma: no cover - defensive
            logging.getLogger(f"{LOGGER_NAME}.broker").warning(
                "Could not bound the market-data HTTP timeout: %s", exc
            )

    def fetch_index_1m_ohlc(
        self,
        security_id: int,
        exchange_segment: str,
        instrument_type: str,
        lookback_days: int = INTRADAY_LOOKBACK_DAYS,
    ) -> pd.DataFrame:
        """Pull a rolling window of 1-minute OHLC candles for the given index."""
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
        return normalize_dhan_intraday_response(resp)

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
        expiry_str = (
            expiry.strftime("%Y-%m-%d")
            if isinstance(expiry, date)
            else str(expiry)
        )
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
            raise ValueError(
                f"Instrument file missing required columns for option resolution: {instrument_path}"
            )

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
            raise ValueError(
                f"No {right} rows found for {self.underlying} expiry {target_expiry}."
            )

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
            raise ValueError(
                f"No {right} rows found for {self.underlying} expiry {target_expiry}."
            )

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

        subset = options[
            (options["expiry"] == target_expiry) & (options["option_type"] == right_upper)
        ].copy()
        if subset.empty:
            raise ValueError(
                f"No {right_upper} rows found for {self.underlying} expiry {target_expiry}."
            )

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
        subset = options[
            (options["expiry"] == expiry) & (options["option_type"] == "PE")
        ].copy()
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
            raise ValueError(
                f"No PE with a valid live LTP found near target premium {target_premium:.2f}."
            )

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
        subset = options[
            (options["expiry"] == expiry) & (options["option_type"] == "CE")
        ].copy()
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
            raise ValueError(
                f"No CE with a valid live LTP found near target premium {target_premium:.2f}."
            )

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
        subset = options[
            (options["expiry"] == expiry) & (options["option_type"] == right_upper)
        ].copy()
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
            (str(sub.exchange_segment), int(sub.security_id))
            for sub in subscriptions
            if sub.affects_feed_health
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
                required_ltp_keys = {
                    (NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)
                }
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
        self.log.info("Starting websocket market data fetcher (dhanhq marketfeed backend).")
        self.store.begin_market_data_monitoring()
        if not self._warmup_official_history():
            self.log.info("Websocket market data fetcher stopped before warmup completed.")
            return
        pump = threading.Thread(
            target=self._pump_main, name="MarketDataFeedPump", daemon=True
        )
        pump.start()
        # The true-up makes a BLOCKING REST call, so it gets its own thread.
        # Keeping it on the supervisor meant one slow Dhan response stalled
        # publishing, subscription syncing AND health recording together.
        trueup = threading.Thread(
            target=self._trueup_main, name="MarketDataTrueUp", daemon=True
        )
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
                self.official_frame = validated.loc[
                    validated["timestamp"].isin(completed_minutes)
                ].reset_index(drop=True)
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
                self.store.record_market_data_refresh(
                    ohlc_ok=False, required_ltp_keys={index_key}
                )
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
        candidates: list[tuple[str, int]] = [
            (NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)
        ]
        candidates.extend(
            (str(sub.exchange_segment), int(sub.security_id))
            for sub in self.store.snapshot_option_subscriptions()
        )
        for segment, security_id in candidates:
            feed_code = SEGMENT_NAME_TO_FEED_CODE.get(segment)
            if feed_code is None:
                if segment not in self._warned_unknown_segments:
                    self._warned_unknown_segments.add(segment)
                    self.log.warning(
                        "Segment %s has no marketfeed code; leg %s stays on the "
                        "worker-side REST fallback.",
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
            if (
                not rollover
                and time.monotonic() - self._last_publish_monotonic
                < self.PUBLISH_MIN_INTERVAL_SECONDS
            ):
                return
        self._rollover_pending = False
        frame = merge_official_and_tick_frames(
            self.official_frame, self.aggregator.tick_bars_frame()
        )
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
            self.log.warning(
                "True-up REST fetch failed (%s); keeping tick bars: %s", reason, exc
            )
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
        stable_official = validated.loc[
            validated["timestamp"].isin(completed_minutes)
        ].reset_index(drop=True)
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
        if (
            self._last_health_monotonic is not None
            and now_monotonic - self._last_health_monotonic < FETCH_POLL_SECONDS
        ):
            return
        self._last_health_monotonic = now_monotonic
        subscriptions = self.store.snapshot_option_subscriptions()
        required_keys = {(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID)}
        required_keys.update(
            (str(sub.exchange_segment), int(sub.security_id))
            for sub in subscriptions
            if sub.affects_feed_health
        )
        # Watched-only legs are re-stamped too (a quiet strike is not a dead
        # feed) but stay out of required_keys, so they cannot trip liquidation.
        subscribed_keys = required_keys | {
            (str(sub.exchange_segment), int(sub.security_id)) for sub in subscriptions
        }
        with self._feed_lock:
            alive = (
                self._last_packet_monotonic is not None
                and now_monotonic - self._last_packet_monotonic
                <= WS_CONN_LIVENESS_SECONDS
            )
            confirmed = set(self._confirmed_keys)
        if alive:
            touchable = subscribed_keys & confirmed
            if touchable:
                self.store.touch_ltp_freshness(touchable)
        health = self.store.record_market_data_refresh(
            ohlc_ok=self._ohlc_ok, required_ltp_keys=required_keys
        )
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
                self.log.info(
                    "Websocket feed connected | Instruments=%s", len(desired)
                )
                backoff = self.RECONNECT_BACKOFF_INITIAL_SECONDS
                # A (re)connect immediately trues-up from REST: that single
                # full-window merge IS the gap backfill for missed ticks.
                self._request_true_up("reconnect")
                while not self.stop_event.is_set():
                    self._handle_packet(feed.get_data())
            except Exception as exc:
                if not self.stop_event.is_set():
                    self.log.warning(
                        "Websocket feed error (reconnect in %.0fs): %s", backoff, exc
                    )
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
        if (
            event.segment == NIFTY_INDEX_EXCHANGE_SEGMENT
            and event.security_id == NIFTY_INDEX_SECURITY_ID
        ):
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
# BASE PAPER STRATEGY WORKER (abstract)
# =============================================================================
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

        # Optional crash-durable state store (Dependencies/session_state.py).
        # main() injects one shared instance after construction; it stays None
        # when SESSION_STATE_ENABLED is false. Every trade event this worker
        # publishes is mirrored into it so a mid-session crash cannot lose the
        # day's realized P&L. Never on a hot path: entries and exits only.
        self.session_state: SessionStateStore | None = None
        # Optional read-only monitoring mirror (Dependencies/dashboard_server.py).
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
            contract = "|".join(
                str(leg.get(name, ""))
                for name in ("expiry", "option_type", "strike")
            )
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
                live_leg.broker_confirmed_flat
                and self._is_explicit_zero_fill_rejection(result)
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
        freeze_ids, freeze_unattributed = (
            self.store.execution_safety.freeze_attribution_snapshot()
        )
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

        if self.store.execution_ledger.active_states():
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
            "BROKER RECONCILIATION COMPLETE | all tracked legs and broker books "
            "are flat; new live entries may resume."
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
                        "BROKER RECONCILIATION BLOCKED | execution client is unavailable; "
                        "live entries remain frozen."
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
        exposure_id = (
            live_state.exposure_id if isinstance(live_state, LiveLegState) else ""
        )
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
        attempt_handle = (
            live_state.latest_attempt_handle
            if isinstance(live_state, LiveLegState)
            else None
        )
        self._start_execution_reconciliation(result, attempt_handle)

    def _place_real_leg(self, side: str, leg: dict, *, opens_exposure: bool) -> OrderResult:
        """Route one leg, serializing only orders that can increase exposure.

        The shared lease closes the check-then-submit race across strategy
        workers.  It is held until an ambiguous result freezes the coordinator,
        so a queued worker must observe the freeze before it can reach a broker.
        Reducing exits deliberately bypass this lease.
        """

        if (
            opens_exposure
            and self.live_trading
            and not self.lifecycle.snapshot().entry_allowed
        ):
            try:
                quantity = int(leg["quantity"])
            except (KeyError, TypeError, ValueError):
                quantity = 0
            return self._synthetic_order_result(
                quantity,
                OrderStatus.UNKNOWN,
                "New live entry was not submitted because this worker is in "
                "flatten-then-stop shutdown.",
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
                LIVE_BROKER, self.strategy_name, side, quantity, dhan_symbol,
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
                "REAL ORDER SKIPPED (%s symbol not found) | %s %s strike=%s %s dhan=%s | "
                "falling back to paper.",
                LIVE_BROKER, self.strategy_name, side, leg.get("strike"),
                leg.get("option_type"), dhan_symbol,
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
        if opens_exposure and broker_symbol in getattr(
            self.store, "declared_carried_symbols", frozenset()
        ):
            self.log.warning(
                "REAL ORDER SKIPPED (declared carried leg) | %s %s sym=%s dhan=%s | this "
                "contract is one of the operator's carried legs in the same account; "
                "falling back to paper.",
                self.strategy_name, side, broker_symbol, dhan_symbol,
            )
            return self._synthetic_order_result(
                quantity,
                OrderStatus.REJECTED,
                "Order was not submitted because this contract is a declared carried "
                "leg in the same broker account.",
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
                    "Reducing order was not submitted because the position has no "
                    "quantity-bearing live leg state.",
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

        submit_quantity = (
            state.safe_open_retry_quantity
            if opens_exposure
            else state.safe_close_retry_quantity
        )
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
            shared_frozen, shared_reason = (
                self.store.execution_safety.entry_freeze_snapshot()
            )
            companion_authorized = (
                shared_frozen
                and self._frozen_companion_entry_is_authorized(
                    leg,
                    broker_symbol=broker_symbol,
                    opening_side=str(side).upper().strip(),
                )
            )
            freeze_ids, _freeze_unattributed = (
                self.store.execution_safety.freeze_attribution_snapshot()
            )
            continuation_authorized = state.exposure_id in freeze_ids
            lifecycle_allows_entry = self.lifecycle.snapshot().entry_allowed
            if not lifecycle_allows_entry or (
                shared_frozen
                and not continuation_authorized
                and not companion_authorized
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
                usable_filled = (
                    result.filled_quantity
                    if 0 <= result.filled_quantity <= submit_quantity
                    else 0
                )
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
            elif (
                opens_exposure
                and state.broker_confirmed_flat
                and self._is_explicit_zero_fill_rejection(result)
            ):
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
            if (
                isinstance(existing_state, LiveLegState)
                and existing_state.exposure_id == state.exposure_id
            ):
                self._orphan_live_legs[index] = record
                break
        else:
            self._orphan_live_legs.append(record)
        self._next_orphan_retry_ts = (
            time.monotonic() + self.ORPHAN_UNWIND_RETRY_SECONDS
        )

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
        if not (
            isinstance(hedge_state, LiveLegState)
            and hedge_state.entry_complete
        ):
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
        if not (
            isinstance(main_state, LiveLegState)
            and main_state.entry_complete
        ):
            main_known_flat = main_state is None or (
                isinstance(main_state, LiveLegState)
                and main_state.broker_confirmed_flat
            )
            if not (
                main_known_flat
                and self._is_explicit_zero_fill_rejection(main_result)
            ):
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
            unwind_result = self._place_real_leg(
                "SELL", hedge_leg, opens_exposure=False
            )
            hedge_state = hedge_leg.get("live_leg")
            if (
                isinstance(hedge_state, LiveLegState)
                and hedge_state.broker_confirmed_flat
            ):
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
            self.publish_trade_event({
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
            })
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
        if not isinstance(main_state, LiveLegState) and not isinstance(
            hedge_state, LiveLegState
        ):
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
                main_result = self._place_real_leg(
                    "BUY", main_leg, opens_exposure=False
                )
                main_state = main_leg.get("live_leg")
                if not (
                    isinstance(main_state, LiveLegState)
                    and main_state.broker_confirmed_flat
                ):
                    # Keep the protective long hedge while any short quantity is
                    # known or possible.
                    return main_result

        if isinstance(hedge_state, LiveLegState):
            hedge_state = self.store.execution_ledger.get(hedge_state.exposure_id)
            hedge_leg["live_leg"] = hedge_state
            if not hedge_state.broker_confirmed_flat:
                hedge_result = self._place_real_leg(
                    "SELL", hedge_leg, opens_exposure=False
                )
                hedge_state = hedge_leg.get("live_leg")
                if not (
                    isinstance(hedge_state, LiveLegState)
                    and hedge_state.broker_confirmed_flat
                ):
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
                self.publish_trade_event({
                    "action": "UNHEDGED_LEG_CLOSED",
                    "mode": "LIVE",
                    "leg": "hedge",
                    "option_type": leg.get("option_type"),
                    "strike": leg.get("strike"),
                    "quantity": state.spec.target_quantity,
                })
            else:
                still_open.append(leg)
                risk_quantity = (
                    state.risk_quantity
                    if isinstance(state, LiveLegState)
                    else "UNKNOWN"
                )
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

    def _subscribe_then_price(
        self, contract: dict
    ) -> tuple[float, bool, tuple[str, int] | None]:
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
        price, is_fresh = self._get_dealable_option_ltp(
            segment, security_id, wait_seconds=MARKET_DATA_LTP_WAIT_SECONDS
        )
        return price, is_fresh, ((segment, security_id) if owned else None)

    def _release_feed_legs(self, *owned_keys: tuple[str, int] | None) -> None:
        """Withdraw feed legs this entry opened but never used."""
        for key in owned_keys:
            if key is None:
                continue
            segment, security_id = key
            self.store.unregister_option_subscription(
                segment, security_id, owner_id=self._execution_owner_id
            )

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
                    "Live fill price %.2f differs from the local mark %.2f by %.1f%%; "
                    "recording the BROKER price.",
                    broker_price,
                    mark,
                    abs(broker_price - mark) / mark * 100.0,
                )
            return float(broker_price), PRICE_QUALITY_BROKER_FILL

        if isinstance(live_leg, LiveLegState):
            return mark, (
                PRICE_QUALITY_MARK_FALLBACK if mark > 0 else PRICE_QUALITY_UNKNOWN
            )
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
                "Live fill price %.2f differs from the local LTP %.2f by %.1f%%; "
                "recording the BROKER price.",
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
            ltp_map = self.broker.fetch_ltp_map(
                {NIFTY_INDEX_EXCHANGE_SEGMENT: [NIFTY_INDEX_SECURITY_ID]}
            )
        except Exception as exc:
            self.log.warning("Direct NIFTY spot LTP fetch failed: %s", exc)
            return float(fallback)
        price = ltp_map.get((NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID), 0.0)
        if price > 0:
            self.store.update_ltp_map(
                {(NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID): price}
            )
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
            if carries:
                self.log.error(
                    "Market data unhealthy for %.1fs; entries blocked, carried legs HELD "
                    "(no square-off) | %s",
                    health.unhealthy_seconds,
                    "; ".join(health.reasons),
                )
            else:
                self.log.error(
                    "Market data remained unhealthy for %.1fs; flattening every tracked leg | %s",
                    health.unhealthy_seconds,
                    "; ".join(health.reasons),
                )
            self.publish_trade_event(
                {
                    "action": (
                        "MARKET_DATA_HOLD_CARRIED" if carries else "MARKET_DATA_AUTO_SQUARE_OFF"
                    ),
                    "mode": "LIVE" if self.live_trading else "PAPER",
                    "reason": "; ".join(health.reasons),
                    "unhealthy_seconds": health.unhealthy_seconds,
                }
            )
        if carries:
            # Selling blind on a dead feed is what an overnight worker must not
            # do. Entries are already blocked above; consume the poll only.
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

        return (
            not self._paper_positions_active()
            and not self._orphan_live_legs
            and not self._owned_live_states()
        )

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
                self.log.info(
                    "Strategy stopped only after broker-confirmed flat lifecycle completion."
                )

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
        reconciled = self.lifecycle.record_reconciliation(
            broker_flat=self._shutdown_exposure_is_flat()
        )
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

        if (
            self.stop_event.is_set()
            and self.lifecycle.snapshot().state is LifecycleState.RUNNING
        ):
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
                        self.trade_event_queue, "LIVE_MODE_REFUSED", self.strategy_name,
                        f"PAPER -> LIVE refused: {reason}", "PAPER",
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
            self.trade_event_queue, "LIVE_MODE_APPLIED", self.strategy_name,
            f"Now {mode} from the next entry (dashboard toggle).", mode,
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
                "%02d:%02d IST cutoff reached. Blocking entries and flattening "
                "until broker-confirmed flat.",
                self.square_off_hour,
                self.square_off_minute,
            )
        self.request_worker_shutdown("TIME_CUTOFF")
        self._advance_shutdown_lifecycle()

    # ------------------------------------------------------------------
    # Subclass contract (must be implemented by every concrete worker)
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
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
                "ENTRY SKIPPED BY SPREAD GATE | %s %s | %s | bid=%.2f ask=%.2f "
                "spread=%.2f%% of mid > cap %.2f%%",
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
            self.log.warning(
                "Liquidity gate could not fetch the option chain for %s: %s", trading_symbol, exc
            )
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
            self.last_entry_refusal = (
                "market data is unhealthy; live entries wait for three healthy refreshes"
            )
            return False
        spot = self._get_underlying_spot(fallback=_safe_float(entry_underlying, 0.0))
        if spot <= 0:
            self.log.warning("Skipping %s entry because NIFTY spot LTP was unavailable.", direction)
            self.last_entry_refusal = "NIFTY spot price unavailable"
            return False

        try:
            expiry = (
                self.contract_resolver.get_current_week_expiry()
                if use_current_expiry
                else self._entry_expiry()
            )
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

        option_ltp, mark_is_fresh = self._get_dealable_option_ltp(
            option_segment, option_sec_id
        )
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

        sizing = self._compute_entry_sizing(
            float(entry_underlying), float(stop_underlying), lot_size
        )
        if not sizing.accepted:
            self.log.warning(
                "ENTRY SKIPPED BY SIZING | %s %s | entry=%.2f stop=%.2f "
                "lot_size=%s budget=%.2f one_lot_risk=%.2f | %s",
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
        if not self._spread_gate_allows_entry(
            direction, trading_symbol, option_strike, option_right, expiry_date
        ):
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
            "option_type": option_right, "strike": option_strike,
            "expiry": expiry_date, "quantity": quantity, "dhan_symbol": trading_symbol,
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
        position_live_leg = (
            live_leg
            if isinstance(live_leg, LiveLegState) and live_leg.entry_complete
            else None
        )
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
                "option_type": closed_position.option_right, "strike": closed_position.option_strike,
                "expiry": closed_position.option_expiry, "quantity": closed_position.quantity,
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
        if (
            had_live_leg
            and closed_position.live_leg is not None
            and not closed_position.live_leg.broker_confirmed_flat
        ):
            self.log.error(
                "LIVE EXIT NOT CONFIRMED | %s %s | OptionSymbol=%s | Qty=%s | Reason=%s "
                "| position kept OPEN for reconciliation/manual square-off.",
                self.strategy_name, closed_position.direction, closed_position.symbol,
                closed_position.quantity, reason,
            )
            self.publish_trade_event({
                "action": "EXIT_FAILED",
                "mode": exec_mode,
                "direction": closed_position.direction,
                "reason": reason,
                "quantity": closed_position.quantity,
                "legs": [{
                    "symbol": closed_position.symbol, "side": exit_side,
                    "right": closed_position.option_right, "strike": closed_position.option_strike,
                }],
            })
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

        expiry_txt = (
            closed_position.option_expiry.isoformat()
            if closed_position.option_expiry is not None
            else "NA"
        )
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
    - Uses Renko-specific state (`rr_armed`, previous-trade direction memory).
    - Refuses fresh entries inside the midday no-trade window (12:00-13:00).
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

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        super().__init__(store, stop_event, broker)
        self.signal_engine = RENKO_LOGIC.RenkoSignalEngine()

    def minimum_strategy_rows(self) -> int:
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
        # Renko's re-entry rules depend on the most recent closed trade
        # direction, so we keep that memory in the signal engine.
        self.signal_engine.update_previous_trade_direction(closed_position.direction)

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        return RENKO_LOGIC.build_renko_with_indicators(ohlc)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Interpret the latest Renko brick and decide enter / exit / hold.

        Flow:
        1. If currently in a trade, build a Renko position context.
        2. Ask the engine for one decision.
        3. In trade -> only honor exits.
        4. Flat -> apply midday filter, then enter on signal.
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
            self.pos.rr_armed = bool(decision.rr_armed)
            if decision.action == "EXIT":
                self.exit_position(decision.exit_reason)
            return

        if self.is_in_midday_no_trade_window():
            if decision.action in ("ENTER_LONG", "ENTER_SHORT"):
                self.log.info(
                    "Midday no-trade window active (12:00-13:00). Skipping fresh %s entry.",
                    "LONG" if decision.action == "ENTER_LONG" else "SHORT",
                )
            return

        if decision.action == "ENTER_LONG":
            self.enter_position("LONG", decision.entry_underlying, decision.stop_underlying)
            return
        if decision.action == "ENTER_SHORT":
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
        super().__init__(store, stop_event, broker)
        self.signal_engine = EMA_LOGIC.EMATrendSignalEngine(EMA_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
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
        super().__init__(store, stop_event, broker)
        self.signal_engine = HEIKIN_LOGIC.HeikinAshiSignalEngine()

    def minimum_strategy_rows(self) -> int:
        return max(HEIKIN_BOLL_PERIOD + 2, 30)

    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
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
        super().__init__(store, stop_event, broker)
        self.signal_engine = PROFIT_SHOOTER_LOGIC.ProfitShooterSignalEngine(PROFIT_SHOOTER_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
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
        super().__init__(store, stop_event, broker)
        self.signal_engine = GOLDMINE_LOGIC.GoldmineSignalEngine(GOLDMINE_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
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
        super().__init__(store, stop_event, broker)
        self.signal_engine = MONEY_MACHINE_LOGIC.MoneyMachineSignalEngine(MONEY_MACHINE_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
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
    `_env_*` calls at the top of this file. So you never need to edit
    this class to tune behaviour; just change the corresponding key in
    `Multithreading/Dependencies/.env` and restart the runner.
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
            and (now - self._last_option_chain_fetch_at).total_seconds()
            < OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS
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
            self.log.warning(
                "Option-chain returned no usable strikes (rate-limited or pre-market?)"
            )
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
        if (
            not OPENING_STRIKE_STRATEGY_CONFIG.allow_multiple_entries
            and getattr(self.signal_engine, "_entry_signal_sent", False)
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
        super().__init__(store, stop_event, broker)
        self.signal_engine = CPR_LOGIC.CPRSignalEngine(CPR_STRATEGY_CONFIG)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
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
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    def after_exit(self, closed_position: PaperPosition, reason: str) -> None:
        self.exit_count += 1

    def minimum_strategy_rows(self) -> int:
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
                atm, ce_strike, pe_strike,
            )
            return False
        self.itm_ce, self.itm_pe, self.observation_expiry = ce, pe, expiry
        self.log.info(
            "Algo3 observation legs fixed | Expiry=%s | CE=%s (%.0f) | PE=%s (%.0f)",
            expiry.isoformat(), ce["trading_symbol"], ce_strike, pe["trading_symbol"], pe_strike,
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
                engine.session_date, engine.regime, engine.trend_dir or "-",
            )
        elif engine.regime is not None and engine.trend_dir != self._logged_trend_dir:
            self.log.info(
                "CPR Algo 4 trend flipped %s -> %s (reversal sequence armed)",
                self._logged_trend_dir, engine.trend_dir,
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
            plan.direction, plan.premise, plan.entry, plan.current_stop,
            booking_target, plan.final_target, plan.exit_mode,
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
            or state.plan.premise
            not in (CPR_ALGO4_LOGIC.PREMISE_CONTINUATION, CPR_ALGO4_LOGIC.PREMISE_REVERSAL)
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
            leg_state
            for leg_state in (closed.live_leg, state.add_live_leg)
            if isinstance(leg_state, LiveLegState)
        )
        # Never erase a ledger merely because a SELL was submitted.
        if any(not leg_state.broker_confirmed_flat for leg_state in live_states):
            self.log.error(
                "CPR Algo 4 exit retained local state: both execution-ledger legs "
                "are not yet broker-confirmed flat."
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
        bucket_start = self._naive_ist_timestamp(
            strategy_frame.iloc[-1]["timestamp"]
        )
        if bucket_start is None:
            return False
        required_minutes = frozenset(
            bucket_start + pd.Timedelta(minutes=offset) for offset in range(5)
        )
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
        required_minutes = frozenset(
            bucket_start + pd.Timedelta(minutes=offset)
            for offset in range(5)
        ) if bucket_start is not None else frozenset()
        official_minutes = frozenset(
            timestamp
            for value in (
                () if snapshot is None else snapshot.official_completed_minutes
            )
            if (timestamp := self._naive_ist_timestamp(value)) is not None
        )

        def ist_iso(timestamp: pd.Timestamp) -> str:
            """Represent internal naive-IST timestamps unambiguously in JSONL."""

            return timestamp.tz_localize(IST_TIMEZONE).isoformat()

        return {
            "bar_timestamp": None if bucket_start is None else ist_iso(bucket_start),
            "frozen_signature": frozen_signature,
            "required_official_minutes": [
                ist_iso(timestamp) for timestamp in sorted(required_minutes)
            ],
            "present_official_minutes": [
                ist_iso(timestamp)
                for timestamp in sorted(required_minutes & official_minutes)
            ],
            "official_coverage": bool(required_minutes) and required_minutes.issubset(
                official_minutes
            ),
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

        return int(
            self._entry_session_date is not None
            and self._entry_session_date == self._decision_session_date
        )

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

        return [
            dict(vars(record)) if hasattr(record, "__dict__") else dict(record)
            for record in tool_evidence
        ]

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
            state
            for leg in self._orphan_live_legs
            if isinstance((state := leg.get("live_leg")), LiveLegState)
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
            self.log.error(
                "CPR AI final execution audit failed (%s).", type(exc).__name__
            )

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
        if (
            lifecycle.state is not LifecycleState.RUNNING
            or not lifecycle.entry_allowed
        ):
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
            self.pos is not inference_position
            or not self.pos.active
            or self._cpr_state is not inference_trade_state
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
                    "status": (
                        "STALE_POSITION_RESPONSE"
                        if stale_position_response
                        else "AUDITED_BEFORE_EXECUTION"
                    ),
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
                self.pos is not inference_position
                or self._cpr_state is not inference_trade_state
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


# =============================================================================
# SUPERTREND BULLISH WORKER (3-min, hedged PE spread)
# =============================================================================
class SupertrendBullishWorker(BasePaperStrategyWorker):
    """
    Hedged-PE bullish strategy.

    SPEC RECAP
    ----------
    - ENTRY: 3-minute Supertrend flips RED -> GREEN on a closed candle.
        * MAIN  (SELL) : current-week PE with live LTP closest to Rs.160.
        * HEDGE (BUY)  : current-week PE with live LTP closest to Rs.10.
    - EXIT : 3-minute Supertrend flips GREEN -> RED on a closed candle.
              Both legs close simultaneously.
    - COOL-OFF: 5 minutes after every exit, no entry is even evaluated.
    - WINDOW : entries 09:18 -> 15:14, force close at 15:14.

    EXPIRY RULE: this is the Hedged Puts family, so we use
    `OptionsContractResolver.get_current_week_expiry()`, NOT the next-next
    expiry rule used by the eight ATM workers.

    STRIKE RULE: the strike-picking pipeline lives in this worker
    (`_pick_hedged_puts`), per the user's design hint. The resolver only
    supplies the primitives.
    """
    # Both hedged workers REPLACE the base class's single-leg PaperPosition
    # with a two-leg HedgedPaperPosition in their own __init__. Declaring that
    # here is a pure annotation -- it creates no class attribute and changes no
    # runtime behaviour -- but it is what lets the type checker see the main_*
    # and hedge_* fields this class actually uses.
    pos: HedgedPaperPosition


    strategy_name = "SupertrendBullish"
    timeframe = "1"
    poll_seconds = SUPERTREND_POLL_SECONDS
    lots = BULLISH_LOTS
    max_loss = BULLISH_MAX_LOSS
    trading_start_hour = SUPERTREND_TRADING_START_HOUR
    trading_start_minute = SUPERTREND_TRADING_START_MINUTE
    square_off_hour = SUPERTREND_SQUARE_OFF_HOUR
    square_off_minute = SUPERTREND_SQUARE_OFF_MINUTE

    derived_timeframe_minutes = SUPERTREND_TIMEFRAME_MINUTES
    # ATR + a small buffer so the flip detection has at least a couple of
    # bars of warm-up beyond the indicator's own minimum.
    min_strategy_rows = SUPERTREND_ATR_LENGTH + 5

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        super().__init__(store, stop_event, broker)
        # Two-leg position shape replaces the default single-leg PaperPosition.
        self.pos = HedgedPaperPosition()
        # Wall-clock time of the most recent paper-trade exit. The cool-off
        # gate compares (now - last_exit) against POST_EXIT_COOLDOWN_MINUTES.
        self.last_exit_datetime: datetime | None = None
        self.post_exit_cooldown = timedelta(minutes=POST_EXIT_COOLDOWN_MINUTES)
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0
        # Prevents the cool-off "skip" log line from spamming every poll.
        self._cooldown_log_bar_signature: tuple[Any, ...] | None = None

    def minimum_strategy_rows(self) -> int:
        return int(self.min_strategy_rows)

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Strategy-frame plumbing
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        ohlc_3m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        if ohlc_3m is None or ohlc_3m.empty:
            return pd.DataFrame()
        if len(ohlc_3m) < self.minimum_strategy_rows():
            # Return the resampled frame unchanged so the base-class signature
            # gate still ticks forward as new 3-minute bars complete.
            return ohlc_3m
        return SUPERTREND_LOGIC.generate_supertrend_signals(ohlc_3m, SUPERTREND_SETTINGS)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        Decision tree:
        1. In a position -> exit only on GREEN -> RED flip.
        2. Flat and inside cool-off -> ignore signals (log once per candle).
        3. Flat and outside cool-off -> enter on RED -> GREEN flip.
        """
        if strategy_frame is None or strategy_frame.empty:
            return
        if (
            "startLongTrade" not in strategy_frame.columns
            or "endLongTrade" not in strategy_frame.columns
        ):
            return

        last_row = strategy_frame.iloc[-1]
        start_long = bool(last_row.get("startLongTrade", False))
        end_long = bool(last_row.get("endLongTrade", False))
        close_price = _safe_float(last_row.get("close", 0.0), 0.0)
        # Read into an explicitly-Any local first: `errors="coerce"` is
        # precisely how a missing timestamp becomes NaT here, but the stubs
        # reject an Optional first argument outright.
        raw_candle_ts: Any = last_row.get("timestamp")
        latest_candle_ts = pd.to_datetime(raw_candle_ts, errors="coerce")

        if self.pos.active:
            if end_long:
                self.exit_position("SUPERTREND_FLIP_TO_RED")
            return

        if self._is_in_post_exit_cooldown():
            if start_long:
                candle_key = (latest_candle_ts, start_long)
                if self._cooldown_log_bar_signature != candle_key:
                    self._cooldown_log_bar_signature = candle_key
                    elapsed = datetime.now() - (self.last_exit_datetime or datetime.now())
                    self.log.info(
                        "Post-exit cool-off active (elapsed=%.1fs). Skipping bullish entry at candle %s.",
                        elapsed.total_seconds(),
                        latest_candle_ts,
                    )
            return

        if start_long:
            self.signal_count += 1
            if close_price <= 0:
                self.log.warning(
                    "Bullish flip detected but candle close looks invalid (%.4f). Skipping.",
                    close_price,
                )
                return
            self._enter_hedged_bullish_position(close_price, latest_candle_ts)

    def _is_in_post_exit_cooldown(self) -> bool:
        if self.last_exit_datetime is None:
            return False
        return (datetime.now() - self.last_exit_datetime) < self.post_exit_cooldown

    # ------------------------------------------------------------------
    # Hedged entry (PE legs - strike selection lives HERE per the user's hint)
    # ------------------------------------------------------------------
    def _pick_hedged_puts(self, spot_price: float) -> tuple[dict, dict, date] | None:
        """
        Pick the main (SELL ~Rs.160) and hedge (BUY ~Rs.10) PE legs for the
        CURRENT-WEEK expiry.

        Per-step:
        1. Resolve the current-week expiry (Hedged Puts rule).
        2. List every PE row for that expiry.
        3. Batch-fetch LTPs for all candidate security_ids.
        4. Cache the LTPs in the shared store so any later read benefits.
        5. Pick main by closest LTP to ~160, then hedge by closest LTP to ~10
           (excluding the main leg's security_id so a tie cannot pick the
           same strike twice).
        """
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
        except Exception as exc:
            self.log.warning("Cannot resolve current-week expiry: %s", exc)
            return None

        try:
            puts = self.contract_resolver.list_puts_for_expiry(expiry)
        except Exception as exc:
            self.log.warning("Cannot list PE rows for expiry %s: %s", expiry, exc)
            return None
        if puts.empty:
            self.log.warning("No PE options available for expiry %s.", expiry)
            return None

        sec_ids = [int(sid) for sid in puts["security_id"].tolist() if int(sid) > 0]
        if not sec_ids:
            self.log.warning("PE list for expiry %s has no valid security_ids.", expiry)
            return None

        try:
            ltp_map = self.broker.fetch_ltp_map({OPTION_EXCHANGE_SEGMENT: sec_ids})
        except Exception as exc:
            self.log.warning("PE LTP batch fetch failed for expiry %s: %s", expiry, exc)
            return None

        if not ltp_map:
            self.log.warning(
                "PE LTP batch fetch returned no prices for expiry %s (spot=%.2f).",
                expiry,
                spot_price,
            )
            return None

        self.store.update_ltp_map(ltp_map)

        try:
            main = self.contract_resolver.pick_put_by_target_premium(
                puts, ltp_map, MAIN_PUT_TARGET_PREMIUM
            )
        except Exception as exc:
            self.log.warning(
                "Cannot pick main put near %.2f for expiry %s: %s",
                MAIN_PUT_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        try:
            hedge = self.contract_resolver.pick_put_by_target_premium(
                puts,
                ltp_map,
                HEDGE_PUT_TARGET_PREMIUM,
                exclude_security_ids={int(main["security_id"])},
            )
        except Exception as exc:
            self.log.warning(
                "Cannot pick hedge put near %.2f for expiry %s: %s",
                HEDGE_PUT_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        return main, hedge, expiry

    def _enter_hedged_bullish_position(self, entry_underlying: float, latest_candle_ts) -> bool:
        """Open a new hedged bullish paper position (SELL Rs.160 PE + BUY Rs.10 PE)."""
        if not self._market_data_entries_allowed():
            return False
        spot = self._get_underlying_spot(fallback=entry_underlying)
        if spot <= 0:
            self.log.warning("Skipping bullish entry because NIFTY spot LTP was unavailable.")
            return False

        picked = self._pick_hedged_puts(spot)
        if picked is None:
            return False
        main, hedge, expiry = picked

        main_lot_size = _to_int_safe(main.get("lot_size"), 0)
        hedge_lot_size = _to_int_safe(hedge.get("lot_size"), 0)
        if main_lot_size <= 0 or hedge_lot_size <= 0:
            self.log.warning(
                "Skipping bullish entry: invalid lot size (main=%s hedge=%s).",
                main_lot_size,
                hedge_lot_size,
            )
            return False

        main_qty = main_lot_size * self.lots
        hedge_qty = hedge_lot_size * self.lots
        main_entry_price = _safe_float(main.get("entry_ltp"), 0.0)
        hedge_entry_price = _safe_float(hedge.get("entry_ltp"), 0.0)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning(
                "Skipping bullish entry: invalid entry premium(s) main=%.2f hedge=%.2f.",
                main_entry_price,
                hedge_entry_price,
            )
            return False
        # MAT-113: subscribe both legs before pricing them, then take the entry as
        # soon as the feed quotes them rather than after a fixed delay.
        main_entry_price, main_mark_is_fresh, main_feed_key = self._subscribe_then_price(main)
        hedge_entry_price, hedge_mark_is_fresh, hedge_feed_key = self._subscribe_then_price(hedge)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning("Skipping bullish entry because a dealable leg price is unavailable.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False
        if self.live_trading and not (main_mark_is_fresh and hedge_mark_is_fresh):
            self.log.error("REFUSING LIVE bullish spread entry because a leg price is stale.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False

        main_live_order = {
            "option_type": str(main["option_type"]),
            "strike": float(main["strike"]),
            "expiry": main["expiry_date"],
            "quantity": main_qty,
            "dhan_symbol": str(main["trading_symbol"]),
        }
        hedge_live_order = {
            "option_type": str(hedge["option_type"]),
            "strike": float(hedge["strike"]),
            "expiry": hedge["expiry_date"],
            "quantity": hedge_qty,
            "dhan_symbol": str(hedge["trading_symbol"]),
        }
        order_result = self._place_real_hedged_entry(
            main_live_order,
            hedge_live_order,
        )
        if not self._entry_outcome_allows_position(order_result):
            return False
        main_qty = int(main_live_order["quantity"])
        hedge_qty = int(hedge_live_order["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        main_live_leg = (
            main_live_order.get("live_leg")
            if isinstance(main_live_order.get("live_leg"), LiveLegState)
            and main_live_order["live_leg"].entry_complete
            else None
        )
        hedge_live_leg = (
            hedge_live_order.get("live_leg")
            if isinstance(hedge_live_order.get("live_leg"), LiveLegState)
            and hedge_live_order["live_leg"].entry_complete
            else None
        )
        main_entry_price, main_entry_price_quality = self._accounting_price(
            main_live_leg,
            main_entry_price,
            mark_is_fresh=main_mark_is_fresh,
            phase="ENTRY",
        )
        hedge_entry_price, hedge_entry_price_quality = self._accounting_price(
            hedge_live_leg,
            hedge_entry_price,
            mark_is_fresh=hedge_mark_is_fresh,
            phase="ENTRY",
        )

        # Subscribe both legs so the fetcher keeps refreshing their LTPs.
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(main["security_id"]),
                exchange_segment=str(main["exchange_segment"]),
                trading_symbol=str(main["trading_symbol"]),
                right=str(main["option_type"]),
                strike=float(main["strike"]),
                expiry=main["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(hedge["security_id"]),
                exchange_segment=str(hedge["exchange_segment"]),
                trading_symbol=str(hedge["trading_symbol"]),
                right=str(hedge["option_type"]),
                strike=float(hedge["strike"]),
                expiry=hedge["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )

        main_order_id = self._next_paper_order_id("SELL")
        hedge_order_id = self._next_paper_order_id("BUY")

        self.pos = HedgedPaperPosition(
            active=True,
            direction="LONG",
            main_live_leg=main_live_leg,
            hedge_live_leg=hedge_live_leg,
            entry_underlying=float(entry_underlying),
            entry_timestamp=datetime.now(),
            main_symbol=str(main["trading_symbol"]),
            main_side="SELL",
            main_security_id=int(main["security_id"]),
            main_exchange_segment=str(main["exchange_segment"]),
            main_right=str(main["option_type"]),
            main_strike=float(main["strike"]),
            main_expiry=main["expiry_date"],
            main_lot_size=main_lot_size,
            main_quantity=main_qty,
            main_entry_price=main_entry_price,
            main_entry_price_quality=main_entry_price_quality,
            main_entry_order_id=main_order_id,
            hedge_symbol=str(hedge["trading_symbol"]),
            hedge_side="BUY",
            hedge_security_id=int(hedge["security_id"]),
            hedge_exchange_segment=str(hedge["exchange_segment"]),
            hedge_right=str(hedge["option_type"]),
            hedge_strike=float(hedge["strike"]),
            hedge_expiry=hedge["expiry_date"],
            hedge_lot_size=hedge_lot_size,
            hedge_quantity=hedge_qty,
            hedge_entry_price=hedge_entry_price,
            hedge_entry_price_quality=hedge_entry_price_quality,
            hedge_entry_order_id=hedge_order_id,
        )

        self.entry_submit_count += 1
        net_credit = (main_entry_price * main_qty) - (hedge_entry_price * hedge_qty)
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": self.pos.direction,
                "lots": self.lots,
                "lot_size": self.pos.main_lot_size,
                "quantity": self.pos.main_quantity,
                "expiry": (
                    self.pos.main_expiry.isoformat() if self.pos.main_expiry is not None else "NA"
                ),
                "legs": [
                    {
                        "symbol": self.pos.main_symbol,
                        "side": self.pos.main_side,
                        "right": self.pos.main_right,
                        "strike": self.pos.main_strike,
                        "entry_price": self.pos.main_entry_price,
                        "entry_price_quality": self.pos.main_entry_price_quality,
                    },
                    {
                        "symbol": self.pos.hedge_symbol,
                        "side": self.pos.hedge_side,
                        "right": self.pos.hedge_right,
                        "strike": self.pos.hedge_strike,
                        "entry_price": self.pos.hedge_entry_price,
                        "entry_price_quality": self.pos.hedge_entry_price_quality,
                    },
                ],
            }
        )
        expiry_txt = expiry.isoformat() if expiry is not None else "NA"
        self.log.info(
            "ENTRY LONG (bullish) | Candle=%s | Expiry=%s | "
            "MainSELL %s Strike=%.2f Qty=%s @ %.2f | "
            "HedgeBUY %s Strike=%.2f Qty=%s @ %.2f | "
            "Spot=%.2f | EntryUnderlying=%.2f | NetCredit=%.2f | "
            "MainPaperRef=%s | HedgePaperRef=%s",
            latest_candle_ts,
            expiry_txt,
            self.pos.main_symbol,
            self.pos.main_strike,
            main_qty,
            main_entry_price,
            self.pos.hedge_symbol,
            self.pos.hedge_strike,
            hedge_qty,
            hedge_entry_price,
            spot,
            entry_underlying,
            net_credit,
            main_order_id,
            hedge_order_id,
        )
        return True

    # ------------------------------------------------------------------
    # Exit and PnL
    # ------------------------------------------------------------------
    def _get_open_position_pnl(self) -> float:
        """
        Live MTM on the open hedged position.

        Main leg (SOLD PE)   -> (entry - live) * qty.
        Hedge leg (BOUGHT PE) -> (live - entry) * qty.
        """
        if not self.pos.active:
            return 0.0
        main_live = self._get_option_ltp(
            self.pos.main_exchange_segment,
            self.pos.main_security_id,
            fallback=self.pos.main_entry_price,
        )
        hedge_live = self._get_option_ltp(
            self.pos.hedge_exchange_segment,
            self.pos.hedge_security_id,
            fallback=self.pos.hedge_entry_price,
        )
        main_pnl = (self.pos.main_entry_price - main_live) * self.pos.main_quantity
        hedge_pnl = (hedge_live - self.pos.hedge_entry_price) * self.pos.hedge_quantity
        return float(main_pnl + hedge_pnl)

    def exit_position(self, reason: str) -> None:
        """Close both PE legs of the bullish hedged trade and start cool-off."""
        if not self.pos.active:
            return

        closed = self.pos
        main_exit_price, main_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.main_exchange_segment,
            closed.main_security_id,
        )
        hedge_exit_price, hedge_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
        )
        if main_exit_price <= 0:
            main_exit_price = closed.main_entry_price
            main_exit_mark_is_fresh = False
        if hedge_exit_price <= 0:
            hedge_exit_price = closed.hedge_entry_price
            hedge_exit_mark_is_fresh = False

        had_live_exposure = closed.live_legs_open
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        main_live_order: dict[str, Any] = {
            "option_type": closed.main_right,
            "strike": closed.main_strike,
            "expiry": closed.main_expiry,
            "quantity": closed.main_quantity,
            "dhan_symbol": closed.main_symbol,
            "live_leg": closed.main_live_leg,
        }
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        hedge_live_order: dict[str, Any] = {
            "option_type": closed.hedge_right,
            "strike": closed.hedge_strike,
            "expiry": closed.hedge_expiry,
            "quantity": closed.hedge_quantity,
            "dhan_symbol": closed.hedge_symbol,
            "live_leg": closed.hedge_live_leg,
        }
        order_result = self._place_real_hedged_exit(
            main_live_order,
            hedge_live_order,
        )
        closed.main_live_leg = main_live_order.get("live_leg")
        closed.hedge_live_leg = hedge_live_order.get("live_leg")
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_exposure,
            is_exit=True,
        )

        # If a LIVE hedged exit did not confirm fills on BOTH legs, real exposure
        # is still open. Do NOT flatten the books; keep the position for broker
        # reconciliation or manual square-off.
        if (
            had_live_exposure
            and closed.live_legs_open
        ):
            self.log.error(
                "LIVE HEDGED EXIT NOT CONFIRMED | %s %s | Reason=%s | position kept OPEN "
                "for reconciliation/manual square-off (main=%s, hedge=%s).",
                self.strategy_name, closed.direction, reason, closed.main_symbol, closed.hedge_symbol,
            )
            self.publish_trade_event({
                "action": "EXIT_FAILED",
                "mode": exec_mode,
                "direction": closed.direction,
                "reason": reason,
                "legs": [
                    {"symbol": closed.main_symbol, "side": "BUY",
                     "right": closed.main_right, "strike": closed.main_strike},
                    {"symbol": closed.hedge_symbol, "side": "SELL",
                     "right": closed.hedge_right, "strike": closed.hedge_strike},
                ],
            })
            return

        main_exit_price, main_exit_price_quality = self._accounting_price(
            closed.main_live_leg if had_live_exposure else None,
            main_exit_price,
            mark_is_fresh=main_exit_mark_is_fresh,
            phase="EXIT",
        )
        hedge_exit_price, hedge_exit_price_quality = self._accounting_price(
            closed.hedge_live_leg if had_live_exposure else None,
            hedge_exit_price,
            mark_is_fresh=hedge_exit_mark_is_fresh,
            phase="EXIT",
        )

        main_pnl = (closed.main_entry_price - main_exit_price) * closed.main_quantity
        hedge_pnl = (hedge_exit_price - closed.hedge_entry_price) * closed.hedge_quantity
        total_pnl = main_pnl + hedge_pnl

        self.completed_trades += 1
        self.exit_count += 1
        self.realized_pnl += total_pnl
        # Stamp the cool-off clock the moment the exit lands.
        self.last_exit_datetime = datetime.now()

        total_pnl_colored = self._color_pnl_text(total_pnl)
        main_order_id = self._next_paper_order_id("BUY")   # Buy-to-close main.
        hedge_order_id = self._next_paper_order_id("SELL") # Sell-to-close hedge.

        expiry_txt = closed.main_expiry.isoformat() if closed.main_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | Reason=%s | Expiry=%s | "
            "MainBUY-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "HedgeSELL-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "TotalPnL=%.2f | CumPnL=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            closed.direction,
            reason,
            expiry_txt,
            closed.main_symbol,
            closed.main_strike,
            closed.main_quantity,
            closed.main_entry_price,
            main_exit_price,
            main_pnl,
            closed.hedge_symbol,
            closed.hedge_strike,
            closed.hedge_quantity,
            closed.hedge_entry_price,
            hedge_exit_price,
            hedge_pnl,
            total_pnl,
            self.realized_pnl,
            main_order_id,
            hedge_order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {closed.direction} | "
            f"Reason={reason} | TotalP&L={total_pnl_colored} | "
            f"Main={closed.main_symbol}@{closed.main_entry_price:.2f}->{main_exit_price:.2f} | "
            f"Hedge={closed.hedge_symbol}@{closed.hedge_entry_price:.2f}->{hedge_exit_price:.2f}"
        )

        self.store.unregister_option_subscription(
            closed.main_exchange_segment,
            closed.main_security_id,
            owner_id=self._execution_owner_id,
        )
        self.store.unregister_option_subscription(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
            owner_id=self._execution_owner_id,
        )

        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": bool(
                    had_live_exposure and closed.live_legs_open
                ),
                "direction": closed.direction,
                "reason": reason,
                "lots": self.lots,
                "lot_size": closed.main_lot_size,
                "quantity": closed.main_quantity,
                "pnl": total_pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed.main_symbol,
                        "side": closed.main_side,
                        "right": closed.main_right,
                        "strike": closed.main_strike,
                        "entry_price": closed.main_entry_price,
                        "entry_price_quality": closed.main_entry_price_quality,
                        "exit_price": main_exit_price,
                        "exit_price_quality": main_exit_price_quality,
                    },
                    {
                        "symbol": closed.hedge_symbol,
                        "side": closed.hedge_side,
                        "right": closed.hedge_right,
                        "strike": closed.hedge_strike,
                        "entry_price": closed.hedge_entry_price,
                        "entry_price_quality": closed.hedge_entry_price_quality,
                        "exit_price": hedge_exit_price,
                        "exit_price_quality": hedge_exit_price_quality,
                    },
                ],
            }
        )
        self.after_exit(closed, reason)
        self.pos = HedgedPaperPosition()


# =============================================================================
# DONCHIAN BEARISH WORKER (5-min, hedged CE spread)
# =============================================================================
class DonchianBearishWorker(BasePaperStrategyWorker):
    """
    Hedged-CE bearish strategy.

    SPEC RECAP
    ----------
    - ENTRY: on a CLOSED 5-minute candle where the Donchian Bearish signal
      generator emits `startShortTrade == True` AND the wall-clock is inside
      the bearish entry window (09:25 - 10:59).
        * MAIN  (SELL): current-week CE with live LTP closest to Rs.160.
        * HEDGE (BUY) : current-week CE with live LTP closest to Rs.10.
    - EXIT : the signal generator does NOT emit exit signals. Exits come
      from three sources, ALL checked on every poll (not only on new
      5-min candle closes):
        * SL     : NIFTY spot >= entry_spot * (1 + 0.0020) -> EXIT_SL
        * TARGET : NIFTY spot <= entry_spot * (1 - 0.0040) -> EXIT_TARGET
        * 15:14  : universal time cutoff -> TIME_CUTOFF_1514
    - WINDOW : NO new entries after 10:59. Positions opened during the
      entry window keep running until SL/target/15:14 fires.

    EXPIRY RULE: this is the Hedged Puts family, so we use
    `OptionsContractResolver.get_current_week_expiry()`.

    STRIKE RULE: lives in this worker (`_pick_hedged_calls`).

    RUN-LOOP OVERRIDE: the base loop only dispatches when the candle
    signature changes, which is correct for ENTRIES (closed-candle
    semantics) but wrong for EXITS (must respond to live spot moves).
    We override `run` to run SL/target every poll and dispatch entries
    on the signature gate.
    """
    # Both hedged workers REPLACE the base class's single-leg PaperPosition
    # with a two-leg HedgedPaperPosition in their own __init__. Declaring that
    # here is a pure annotation -- it creates no class attribute and changes no
    # runtime behaviour -- but it is what lets the type checker see the main_*
    # and hedge_* fields this class actually uses.
    pos: HedgedPaperPosition


    strategy_name = "DonchianBearish"
    timeframe = "1"
    poll_seconds = BEARISH_POLL_SECONDS
    lots = BEARISH_LOTS
    max_loss = BEARISH_MAX_LOSS
    trading_start_hour = BEARISH_TRADING_START_HOUR
    trading_start_minute = BEARISH_TRADING_START_MINUTE
    # Universal square-off so this worker aligns with Supertrend at 15:14.
    square_off_hour = SUPERTREND_SQUARE_OFF_HOUR
    square_off_minute = SUPERTREND_SQUARE_OFF_MINUTE

    derived_timeframe_minutes = BEARISH_TIMEFRAME_MINUTES
    # Donchian needs `length + a few` rows for a meaningful latest signal.
    min_strategy_rows = DONCHIAN_LENGTH + 5

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        super().__init__(store, stop_event, broker)
        # Two-leg shape replaces the default single-leg PaperPosition.
        self.pos = HedgedPaperPosition()
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0
        # Used to log the "outside entry window" message at most once
        # per 5-minute candle.
        self._cutoff_log_candle = None

    def minimum_strategy_rows(self) -> int:
        return int(self.min_strategy_rows)

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Strategy-frame plumbing
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        ohlc_5m = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
        if ohlc_5m is None or ohlc_5m.empty:
            return pd.DataFrame()
        if len(ohlc_5m) < self.minimum_strategy_rows():
            return ohlc_5m
        return DONCHIAN_BEARISH_LOGIC.generate_donchian_bearish_signals(
            ohlc_5m, DONCHIAN_BEARISH_SETTINGS
        )

    # ------------------------------------------------------------------
    # Entry window
    # ------------------------------------------------------------------
    def _is_inside_entry_window(self) -> bool:
        """True between BEARISH_TRADING_START_*:* and BEARISH_ENTRY_CUTOFF_*:*."""
        if is_before_time(self.trading_start_hour, self.trading_start_minute):
            return False
        return not is_after_time(BEARISH_ENTRY_CUTOFF_HOUR, BEARISH_ENTRY_CUTOFF_MINUTE)

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """
        ENTRY-only logic. Exits for SL/target are handled in `run()` so they
        fire on every poll regardless of new candle closes.
        """
        if strategy_frame is None or strategy_frame.empty:
            return
        if "startShortTrade" not in strategy_frame.columns:
            return

        last_row = strategy_frame.iloc[-1]
        start_short = bool(last_row.get("startShortTrade", False))
        close_price = _safe_float(last_row.get("close", 0.0), 0.0)
        # Read into an explicitly-Any local first: `errors="coerce"` is
        # precisely how a missing timestamp becomes NaT here, but the stubs
        # reject an Optional first argument outright.
        raw_candle_ts: Any = last_row.get("timestamp")
        latest_candle_ts = pd.to_datetime(raw_candle_ts, errors="coerce")

        if self.pos.active:
            return  # Existing position -> no entry path on the candle close.

        if not start_short:
            return

        self.signal_count += 1

        if not self._is_inside_entry_window():
            if self._cutoff_log_candle != latest_candle_ts:
                self._cutoff_log_candle = latest_candle_ts
                self.log.info(
                    "Bearish signal at candle %s ignored: outside entry window "
                    "(%02d:%02d -> %02d:%02d).",
                    latest_candle_ts,
                    self.trading_start_hour,
                    self.trading_start_minute,
                    BEARISH_ENTRY_CUTOFF_HOUR,
                    BEARISH_ENTRY_CUTOFF_MINUTE,
                )
            return

        if close_price <= 0:
            self.log.warning(
                "Bearish signal fired but candle close looks invalid (%.4f). Skipping.",
                close_price,
            )
            return

        self._enter_hedged_bearish_position(close_price, latest_candle_ts)

    # ------------------------------------------------------------------
    # Hedged entry (CE legs - strike selection lives HERE per the user's hint)
    # ------------------------------------------------------------------
    def _pick_hedged_calls(self, spot_price: float) -> tuple[dict, dict, date] | None:
        """
        Pick the main (SELL ~Rs.160) and hedge (BUY ~Rs.10) CE legs for the
        CURRENT-WEEK expiry. Mirror of `_pick_hedged_puts` with PE swapped
        for CE.
        """
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
        except Exception as exc:
            self.log.warning("Cannot resolve current-week expiry: %s", exc)
            return None

        try:
            calls = self.contract_resolver.list_calls_for_expiry(expiry)
        except Exception as exc:
            self.log.warning("Cannot list CE rows for expiry %s: %s", expiry, exc)
            return None
        if calls.empty:
            self.log.warning("No CE options available for expiry %s.", expiry)
            return None

        sec_ids = [int(sid) for sid in calls["security_id"].tolist() if int(sid) > 0]
        if not sec_ids:
            self.log.warning("CE list for expiry %s has no valid security_ids.", expiry)
            return None

        try:
            ltp_map = self.broker.fetch_ltp_map({OPTION_EXCHANGE_SEGMENT: sec_ids})
        except Exception as exc:
            self.log.warning("CE LTP batch fetch failed for expiry %s: %s", expiry, exc)
            return None
        if not ltp_map:
            self.log.warning(
                "CE LTP batch fetch returned no prices for expiry %s (spot=%.2f).",
                expiry,
                spot_price,
            )
            return None

        self.store.update_ltp_map(ltp_map)

        try:
            main = self.contract_resolver.pick_call_by_target_premium(
                calls, ltp_map, MAIN_CALL_TARGET_PREMIUM
            )
        except Exception as exc:
            self.log.warning(
                "Cannot pick main call near %.2f for expiry %s: %s",
                MAIN_CALL_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        try:
            hedge = self.contract_resolver.pick_call_by_target_premium(
                calls,
                ltp_map,
                HEDGE_CALL_TARGET_PREMIUM,
                exclude_security_ids={int(main["security_id"])},
            )
        except Exception as exc:
            self.log.warning(
                "Cannot pick hedge call near %.2f for expiry %s: %s",
                HEDGE_CALL_TARGET_PREMIUM,
                expiry,
                exc,
            )
            return None

        return main, hedge, expiry

    def _enter_hedged_bearish_position(self, entry_underlying: float, latest_candle_ts) -> bool:
        """Open a new hedged bearish paper position (SELL Rs.160 CE + BUY Rs.10 CE)."""
        if not self._market_data_entries_allowed():
            return False
        spot = self._get_underlying_spot(fallback=entry_underlying)
        if spot <= 0:
            self.log.warning("Skipping bearish entry because NIFTY spot LTP was unavailable.")
            return False

        picked = self._pick_hedged_calls(spot)
        if picked is None:
            return False
        main, hedge, expiry = picked

        main_lot_size = _to_int_safe(main.get("lot_size"), 0)
        hedge_lot_size = _to_int_safe(hedge.get("lot_size"), 0)
        if main_lot_size <= 0 or hedge_lot_size <= 0:
            self.log.warning(
                "Skipping bearish entry: invalid lot size (main=%s hedge=%s).",
                main_lot_size,
                hedge_lot_size,
            )
            return False

        main_qty = main_lot_size * self.lots
        hedge_qty = hedge_lot_size * self.lots
        main_entry_price = _safe_float(main.get("entry_ltp"), 0.0)
        hedge_entry_price = _safe_float(hedge.get("entry_ltp"), 0.0)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning(
                "Skipping bearish entry: invalid entry premium(s) main=%.2f hedge=%.2f.",
                main_entry_price,
                hedge_entry_price,
            )
            return False
        # MAT-113: subscribe both legs before pricing them, then take the entry as
        # soon as the feed quotes them rather than after a fixed delay.
        main_entry_price, main_mark_is_fresh, main_feed_key = self._subscribe_then_price(main)
        hedge_entry_price, hedge_mark_is_fresh, hedge_feed_key = self._subscribe_then_price(hedge)
        if main_entry_price <= 0 or hedge_entry_price <= 0:
            self.log.warning("Skipping bearish entry because a dealable leg price is unavailable.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False
        if self.live_trading and not (main_mark_is_fresh and hedge_mark_is_fresh):
            self.log.error("REFUSING LIVE bearish spread entry because a leg price is stale.")
            self._release_feed_legs(main_feed_key, hedge_feed_key)
            return False

        main_live_order = {
            "option_type": str(main["option_type"]),
            "strike": float(main["strike"]),
            "expiry": main["expiry_date"],
            "quantity": main_qty,
            "dhan_symbol": str(main["trading_symbol"]),
        }
        hedge_live_order = {
            "option_type": str(hedge["option_type"]),
            "strike": float(hedge["strike"]),
            "expiry": hedge["expiry_date"],
            "quantity": hedge_qty,
            "dhan_symbol": str(hedge["trading_symbol"]),
        }
        order_result = self._place_real_hedged_entry(
            main_live_order,
            hedge_live_order,
        )
        if not self._entry_outcome_allows_position(order_result):
            return False
        main_qty = int(main_live_order["quantity"])
        hedge_qty = int(hedge_live_order["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        main_live_leg = (
            main_live_order.get("live_leg")
            if isinstance(main_live_order.get("live_leg"), LiveLegState)
            and main_live_order["live_leg"].entry_complete
            else None
        )
        hedge_live_leg = (
            hedge_live_order.get("live_leg")
            if isinstance(hedge_live_order.get("live_leg"), LiveLegState)
            and hedge_live_order["live_leg"].entry_complete
            else None
        )
        main_entry_price, main_entry_price_quality = self._accounting_price(
            main_live_leg,
            main_entry_price,
            mark_is_fresh=main_mark_is_fresh,
            phase="ENTRY",
        )
        hedge_entry_price, hedge_entry_price_quality = self._accounting_price(
            hedge_live_leg,
            hedge_entry_price,
            mark_is_fresh=hedge_mark_is_fresh,
            phase="ENTRY",
        )

        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(main["security_id"]),
                exchange_segment=str(main["exchange_segment"]),
                trading_symbol=str(main["trading_symbol"]),
                right=str(main["option_type"]),
                strike=float(main["strike"]),
                expiry=main["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=int(hedge["security_id"]),
                exchange_segment=str(hedge["exchange_segment"]),
                trading_symbol=str(hedge["trading_symbol"]),
                right=str(hedge["option_type"]),
                strike=float(hedge["strike"]),
                expiry=hedge["expiry_date"],
            ),
            owner_id=self._execution_owner_id,
        )

        main_order_id = self._next_paper_order_id("SELL")
        hedge_order_id = self._next_paper_order_id("BUY")

        # `entry_underlying` = spot at entry (anchor for SL/target).
        self.pos = HedgedPaperPosition(
            active=True,
            direction="SHORT",
            main_live_leg=main_live_leg,
            hedge_live_leg=hedge_live_leg,
            entry_underlying=float(spot),
            entry_timestamp=datetime.now(),
            main_symbol=str(main["trading_symbol"]),
            main_side="SELL",
            main_security_id=int(main["security_id"]),
            main_exchange_segment=str(main["exchange_segment"]),
            main_right=str(main["option_type"]),
            main_strike=float(main["strike"]),
            main_expiry=main["expiry_date"],
            main_lot_size=main_lot_size,
            main_quantity=main_qty,
            main_entry_price=main_entry_price,
            main_entry_price_quality=main_entry_price_quality,
            main_entry_order_id=main_order_id,
            hedge_symbol=str(hedge["trading_symbol"]),
            hedge_side="BUY",
            hedge_security_id=int(hedge["security_id"]),
            hedge_exchange_segment=str(hedge["exchange_segment"]),
            hedge_right=str(hedge["option_type"]),
            hedge_strike=float(hedge["strike"]),
            hedge_expiry=hedge["expiry_date"],
            hedge_lot_size=hedge_lot_size,
            hedge_quantity=hedge_qty,
            hedge_entry_price=hedge_entry_price,
            hedge_entry_price_quality=hedge_entry_price_quality,
            hedge_entry_order_id=hedge_order_id,
        )

        self.entry_submit_count += 1
        net_credit = (main_entry_price * main_qty) - (hedge_entry_price * hedge_qty)
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": self.pos.direction,
                "lots": self.lots,
                "lot_size": self.pos.main_lot_size,
                "quantity": self.pos.main_quantity,
                "expiry": (
                    self.pos.main_expiry.isoformat() if self.pos.main_expiry is not None else "NA"
                ),
                "legs": [
                    {
                        "symbol": self.pos.main_symbol,
                        "side": self.pos.main_side,
                        "right": self.pos.main_right,
                        "strike": self.pos.main_strike,
                        "entry_price": self.pos.main_entry_price,
                        "entry_price_quality": self.pos.main_entry_price_quality,
                    },
                    {
                        "symbol": self.pos.hedge_symbol,
                        "side": self.pos.hedge_side,
                        "right": self.pos.hedge_right,
                        "strike": self.pos.hedge_strike,
                        "entry_price": self.pos.hedge_entry_price,
                        "entry_price_quality": self.pos.hedge_entry_price_quality,
                    },
                ],
            }
        )
        sl_level = spot * (1.0 + BEARISH_SL_UP_PCT)
        tp_level = spot * (1.0 - BEARISH_TARGET_DOWN_PCT)
        expiry_txt = expiry.isoformat() if expiry is not None else "NA"
        self.log.info(
            "ENTRY SHORT (bearish) | Candle=%s | Expiry=%s | "
            "MainSELL %s Strike=%.2f Qty=%s @ %.2f | "
            "HedgeBUY %s Strike=%.2f Qty=%s @ %.2f | "
            "Spot=%.2f | SL(spot>=)=%.2f | Target(spot<=)=%.2f | "
            "NetCredit=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            latest_candle_ts,
            expiry_txt,
            self.pos.main_symbol,
            self.pos.main_strike,
            main_qty,
            main_entry_price,
            self.pos.hedge_symbol,
            self.pos.hedge_strike,
            hedge_qty,
            hedge_entry_price,
            spot,
            sl_level,
            tp_level,
            net_credit,
            main_order_id,
            hedge_order_id,
        )
        return True

    # ------------------------------------------------------------------
    # SL / target intra-poll exit check
    # ------------------------------------------------------------------
    def _check_sl_target_and_exit(self) -> bool:
        """
        Compare live spot against SL / target levels anchored at entry_spot.
        Returns True if an exit fired so the caller can skip the entry path
        for this poll cycle.
        """
        if not self.pos.active:
            return False
        entry_spot = float(self.pos.entry_underlying)
        if entry_spot <= 0:
            # Defensive: should never happen if entry populated the field.
            return False

        spot = self._get_underlying_spot(fallback=0.0)
        if spot <= 0:
            return False  # No live spot this poll - try again next time.

        sl_level = entry_spot * (1.0 + BEARISH_SL_UP_PCT)
        tp_level = entry_spot * (1.0 - BEARISH_TARGET_DOWN_PCT)

        if spot >= sl_level:
            self.log.info(
                "Bearish SL hit | EntrySpot=%.2f | LiveSpot=%.2f | SL=%.2f",
                entry_spot,
                spot,
                sl_level,
            )
            self.exit_position("EXIT_SL")
            return True
        if spot <= tp_level:
            self.log.info(
                "Bearish target hit | EntrySpot=%.2f | LiveSpot=%.2f | Target=%.2f",
                entry_spot,
                spot,
                tp_level,
            )
            self.exit_position("EXIT_TARGET")
            return True
        return False

    # ------------------------------------------------------------------
    # Main loop override: SL/target every poll, entries on signature change
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Same shape as `BasePaperStrategyWorker.run` but with an extra step:
        `_check_sl_target_and_exit()` runs every poll while a position is
        open. If an exit fires, we skip the entry path for that poll.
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

                # SL / target check runs every poll while a position is open.
                if self._check_sl_target_and_exit():
                    self.wait_for_next_poll()
                    continue

                snapshot = self.store.get(self.timeframe)
                if snapshot is None or snapshot.frame.empty:
                    self.wait_for_next_poll()
                    continue
                if len(snapshot.frame) < MIN_BARS:
                    self.wait_for_next_poll()
                    continue

                strategy_frame = self.build_strategy_frame(snapshot.frame)
                if strategy_frame is None or strategy_frame.empty:
                    self.wait_for_next_poll()
                    continue
                if len(strategy_frame) < self.minimum_strategy_rows():
                    self.wait_for_next_poll()
                    continue

                frame_signature = build_last_row_signature(strategy_frame)
                if frame_signature is None:
                    self.wait_for_next_poll()
                    continue
                if self.last_processed_frame_signature == frame_signature:
                    self.wait_for_next_poll()
                    continue

                self.last_processed_frame_signature = frame_signature
                self.process_strategy_frame(strategy_frame)
            except Exception as exc:
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)

    # ------------------------------------------------------------------
    # Exit and PnL (CE legs - same math as bullish, opposite right)
    # ------------------------------------------------------------------
    def _get_open_position_pnl(self) -> float:
        """
        Live MTM on the open bearish hedged position.

        Main leg (SOLD CE)    -> (entry - live) * qty.
        Hedge leg (BOUGHT CE) -> (live - entry) * qty.
        Identical math to the bullish version; only the option right (CE
        vs PE) differs because the legs being valued are different.
        """
        if not self.pos.active:
            return 0.0
        main_live = self._get_option_ltp(
            self.pos.main_exchange_segment,
            self.pos.main_security_id,
            fallback=self.pos.main_entry_price,
        )
        hedge_live = self._get_option_ltp(
            self.pos.hedge_exchange_segment,
            self.pos.hedge_security_id,
            fallback=self.pos.hedge_entry_price,
        )
        main_pnl = (self.pos.main_entry_price - main_live) * self.pos.main_quantity
        hedge_pnl = (hedge_live - self.pos.hedge_entry_price) * self.pos.hedge_quantity
        return float(main_pnl + hedge_pnl)

    def exit_position(self, reason: str) -> None:
        """Close both CE legs of the bearish hedged trade. No cool-off here."""
        if not self.pos.active:
            return

        closed = self.pos
        main_exit_price, main_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.main_exchange_segment,
            closed.main_security_id,
        )
        hedge_exit_price, hedge_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
        )
        if main_exit_price <= 0:
            main_exit_price = closed.main_entry_price
            main_exit_mark_is_fresh = False
        if hedge_exit_price <= 0:
            hedge_exit_price = closed.hedge_entry_price
            hedge_exit_mark_is_fresh = False

        had_live_exposure = closed.live_legs_open
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        main_live_order: dict[str, Any] = {
            "option_type": closed.main_right,
            "strike": closed.main_strike,
            "expiry": closed.main_expiry,
            "quantity": closed.main_quantity,
            "dhan_symbol": closed.main_symbol,
            "live_leg": closed.main_live_leg,
        }
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        hedge_live_order: dict[str, Any] = {
            "option_type": closed.hedge_right,
            "strike": closed.hedge_strike,
            "expiry": closed.hedge_expiry,
            "quantity": closed.hedge_quantity,
            "dhan_symbol": closed.hedge_symbol,
            "live_leg": closed.hedge_live_leg,
        }
        order_result = self._place_real_hedged_exit(
            main_live_order,
            hedge_live_order,
        )
        closed.main_live_leg = main_live_order.get("live_leg")
        closed.hedge_live_leg = hedge_live_order.get("live_leg")
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_exposure,
            is_exit=True,
        )

        # If a LIVE hedged exit did not confirm fills on BOTH legs, real exposure
        # is still open. Do NOT flatten the books; keep the position for broker
        # reconciliation or manual square-off.
        if (
            had_live_exposure
            and closed.live_legs_open
        ):
            self.log.error(
                "LIVE HEDGED EXIT NOT CONFIRMED | %s %s | Reason=%s | position kept OPEN "
                "for reconciliation/manual square-off (main=%s, hedge=%s).",
                self.strategy_name, closed.direction, reason, closed.main_symbol, closed.hedge_symbol,
            )
            self.publish_trade_event({
                "action": "EXIT_FAILED",
                "mode": exec_mode,
                "direction": closed.direction,
                "reason": reason,
                "legs": [
                    {"symbol": closed.main_symbol, "side": "BUY",
                     "right": closed.main_right, "strike": closed.main_strike},
                    {"symbol": closed.hedge_symbol, "side": "SELL",
                     "right": closed.hedge_right, "strike": closed.hedge_strike},
                ],
            })
            return

        main_exit_price, main_exit_price_quality = self._accounting_price(
            closed.main_live_leg if had_live_exposure else None,
            main_exit_price,
            mark_is_fresh=main_exit_mark_is_fresh,
            phase="EXIT",
        )
        hedge_exit_price, hedge_exit_price_quality = self._accounting_price(
            closed.hedge_live_leg if had_live_exposure else None,
            hedge_exit_price,
            mark_is_fresh=hedge_exit_mark_is_fresh,
            phase="EXIT",
        )

        main_pnl = (closed.main_entry_price - main_exit_price) * closed.main_quantity
        hedge_pnl = (hedge_exit_price - closed.hedge_entry_price) * closed.hedge_quantity
        total_pnl = main_pnl + hedge_pnl

        self.completed_trades += 1
        self.exit_count += 1
        self.realized_pnl += total_pnl

        total_pnl_colored = self._color_pnl_text(total_pnl)
        main_order_id = self._next_paper_order_id("BUY")   # Buy-to-close main.
        hedge_order_id = self._next_paper_order_id("SELL") # Sell-to-close hedge.

        expiry_txt = closed.main_expiry.isoformat() if closed.main_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | Reason=%s | Expiry=%s | "
            "MainBUY-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "HedgeSELL-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "TotalPnL=%.2f | CumPnL=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            closed.direction,
            reason,
            expiry_txt,
            closed.main_symbol,
            closed.main_strike,
            closed.main_quantity,
            closed.main_entry_price,
            main_exit_price,
            main_pnl,
            closed.hedge_symbol,
            closed.hedge_strike,
            closed.hedge_quantity,
            closed.hedge_entry_price,
            hedge_exit_price,
            hedge_pnl,
            total_pnl,
            self.realized_pnl,
            main_order_id,
            hedge_order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {closed.direction} | "
            f"Reason={reason} | TotalP&L={total_pnl_colored} | "
            f"Main={closed.main_symbol}@{closed.main_entry_price:.2f}->{main_exit_price:.2f} | "
            f"Hedge={closed.hedge_symbol}@{closed.hedge_entry_price:.2f}->{hedge_exit_price:.2f}"
        )

        self.store.unregister_option_subscription(
            closed.main_exchange_segment,
            closed.main_security_id,
            owner_id=self._execution_owner_id,
        )
        self.store.unregister_option_subscription(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
            owner_id=self._execution_owner_id,
        )

        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": bool(
                    had_live_exposure and closed.live_legs_open
                ),
                "direction": closed.direction,
                "reason": reason,
                "lots": self.lots,
                "lot_size": closed.main_lot_size,
                "quantity": closed.main_quantity,
                "pnl": total_pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed.main_symbol,
                        "side": closed.main_side,
                        "right": closed.main_right,
                        "strike": closed.main_strike,
                        "entry_price": closed.main_entry_price,
                        "entry_price_quality": closed.main_entry_price_quality,
                        "exit_price": main_exit_price,
                        "exit_price_quality": main_exit_price_quality,
                    },
                    {
                        "symbol": closed.hedge_symbol,
                        "side": closed.hedge_side,
                        "right": closed.hedge_right,
                        "strike": closed.hedge_strike,
                        "entry_price": closed.hedge_entry_price,
                        "entry_price_quality": closed.hedge_entry_price_quality,
                        "exit_price": hedge_exit_price,
                        "exit_price_quality": hedge_exit_price_quality,
                    },
                ],
            }
        )
        self.after_exit(closed, reason)
        self.pos = HedgedPaperPosition()


# =============================================================================
# DELTA-0.2 HEDGED SPREAD WORKER (option-chain Greeks driven, dual-side)
# =============================================================================
class Delta20HedgedSpreadWorker(BasePaperStrategyWorker):
    """
    Hedged spread driven by option-chain Greeks, with two INDEPENDENT sides.

    BEGINNER-FRIENDLY OVERVIEW
    --------------------------
    Think of this strategy as TWO completely separate trades that just
    happen to share the same worker thread:
        * "CE side" : a CALL credit spread anchored at a 20-delta strike.
        * "PE side" : a PUT  credit spread anchored at a 20-delta strike.
    Each side has its own entry trigger, its own exit target, and its
    own active/flat state. They do not block or wait on each other.

    The "20-delta" anchor:
        At 09:20, we ask the broker for the live option chain (which
        includes Greeks). The CE we monitor is the call whose delta is
        closest to +0.20; the PE we monitor is the put whose delta is
        closest to -0.20. The premium of each at 09:20 is the "reference"
        we'll compare against for the rest of the session.

    Why these specific entry / exit triggers?
        * Entry on a 5% drop in the monitored premium = "the option is
          getting cheaper, the market is moving away from this strike,
          good time to be a seller". Selling the monitored strike +
          buying a further-OTM hedge gives us a defined-risk credit
          spread.
        * Exit on a 3x rise of the monitored premium = "the option got
          much more expensive, the market is rushing toward our short
          strike, time to close before assignment risk".
        * Strategy-wide max-loss (Rs.5000/lot) is a hard backstop in case
          the spread goes against us before the 3x trigger fires.
        * 15:20 force-close avoids carrying intraday positions overnight.

    SPEC RECAP (the user's brief, in code terms)
    --------------------------------------------
    - At 09:20 IST: pull the live option chain for the current-week
      expiry, pick:
        * the CE strike whose delta is closest to +DELTA20_TARGET_DELTA
        * the PE strike whose delta is closest to -DELTA20_TARGET_DELTA
      Snapshot each leg's premium at that moment as the reference.
    - ENTRY trigger (independent per side): when the monitored CE/PE LTP
      falls to <= ref * (1 - DELTA20_ENTRY_DROP_PCT) (default 5% drop):
        * SELL the monitored strike (main leg)
        * BUY the strike DELTA20_HEDGE_STRIKES_OTM further OTM (hedge leg)
      The CE and PE entries are NOT mutually exclusive - either side can
      enter while the other is still flat or already running.
    - EXIT conditions (per side):
        1. Per-side target: monitored strike's LTP >= ref *
           DELTA20_EXIT_MULTIPLIER (default 3x). Closes only that side.
        2. Strategy-wide max-loss: total realized + open PnL <=
           -(DELTA20_MAX_LOSS_PER_LOT * lots). Closes BOTH sides AND ends
           the worker for the day.
        3. Time cutoff at DELTA20_SQUARE_OFF_*:* (default 15:20). Closes
           anything still open and ends the worker for the day.
      Once a side has exited, it is NOT re-entered the same day. The
      monitor + hedge LTP subscriptions for that side are released.

    EXPIRY RULE
    -----------
    Current-week expiry (`OptionsContractResolver.get_current_week_expiry`),
    consistent with the other hedged-spread strategies in this runner.
    Short-dated weeklies decay fast, which is the seller's friend.

    WHY OVERRIDE `run()` INSTEAD OF USING THE BASE LOOP
    ---------------------------------------------------
    This strategy does not consume OHLC at all. The base loop's "candle
    signature" gate (which only dispatches when the latest 1-min candle
    changes) would gate our triggers as well, even though our triggers
    are driven purely by option-leg LTPs that the central fetcher
    refreshes every poll. Overriding `run` keeps the same risk / cutoff /
    pre-open scaffolding but skips the OHLC plumbing entirely.

    NON-OBVIOUS DESIGN POINTS
    -------------------------
    - `self.pos` (the base-class single-position handle) is intentionally
      left as a flat default. We carry two real positions in `self.ce_pos`
      and `self.pe_pos`. The base risk handlers are overridden to operate
      on both rather than on the unused `self.pos`.
    - Reference capture uses an absolute backoff timer instead of relying
      on the poll cadence, because DhanHQ's `/optionchain` endpoint has
      a tighter rate-limit than the LTP batch and we should not hammer
      it on every 2-second poll.
    - Each side's max_loss is shared, not per-side. The user said
      "5000 per lot for the strategy", so we treat both sides as a
      single risk pool: if the COMBINED PnL breaches the limit, we shut
      down everything.
    """

    strategy_name = "Delta20Hedged"
    timeframe = "1"
    poll_seconds = DELTA20_POLL_SECONDS
    lots = DELTA20_LOTS
    max_loss = DELTA20_MAX_LOSS
    trading_start_hour = DELTA20_TRADING_START_HOUR
    trading_start_minute = DELTA20_TRADING_START_MINUTE
    square_off_hour = DELTA20_SQUARE_OFF_HOUR
    square_off_minute = DELTA20_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        super().__init__(store, stop_event, broker)

        # ----- Position state (per side) --------------------------------
        # Two independent hedged positions. The base-class `self.pos`
        # (single-position) stays at a flat default and is unused; we
        # override the risk handlers below to consult ce_pos and pe_pos
        # directly so both sides flow through the shared risk plumbing.
        self.ce_pos = HedgedPaperPosition()
        self.pe_pos = HedgedPaperPosition()

        # ----- 09:20 reference-capture state ----------------------------
        # `reference_captured` is the master gate. Until it flips True,
        # no entries are evaluated and no LTP subscriptions exist for the
        # monitored legs. Once True, the rest of the day is pure
        # premium-based monitoring.
        self.reference_captured = False
        # Counter for how many times we tried (and failed) to capture the
        # reference. Used by `_log_capture_failure` to throttle log spam.
        self.reference_capture_failed_count = 0
        # Wall-clock time of the most recent capture attempt. We use this
        # to enforce a backoff between retries so we do not spam DhanHQ's
        # `/optionchain` endpoint when something is wrong.
        self.last_capture_attempt_at: datetime | None = None
        self.capture_backoff = timedelta(seconds=DELTA20_CAPTURE_RETRY_SECONDS)
        # The expiry we captured against. Stored only for log clarity.
        self.reference_expiry: date | None = None

        # ----- Per-side metadata snapshot at 09:20 ----------------------
        # Each *_meta is a dict with keys:
        #   security_id, exchange_segment, trading_symbol, custom_symbol,
        #   strike, option_type, expiry_date, lot_size
        # The "_monitor" leg is the strike we will SELL (chosen by delta).
        # The "_hedge"   leg is the strike we will BUY  (4 strikes
        # further OTM than the monitor leg).
        # All four are subscribed with the central fetcher at capture
        # time, so their LTPs stay fresh in the shared store throughout
        # the session without us needing to make extra broker calls.
        self.ce_monitor_meta: dict | None = None
        self.ce_hedge_meta: dict | None = None
        self.pe_monitor_meta: dict | None = None
        self.pe_hedge_meta: dict | None = None
        # The "reference" premium = the monitor leg's LTP at 09:20. This
        # is the yardstick: entries fire on a 5% drop below it; exits
        # fire on a 3x rise above it. The deltas are stored only for
        # logging clarity - they do not affect the trigger math.
        self.ce_ref_premium = 0.0
        self.pe_ref_premium = 0.0
        self.ce_ref_delta = 0.0
        self.pe_ref_delta = 0.0

        # ----- Per-side "already exited today" flags --------------------
        # Per the user's spec a side trades AT MOST ONCE per day. After
        # an exit (or if max-loss / time cutoff fires while the side was
        # open), we set the corresponding *_done flag so the entry
        # checker cannot re-fire that side later in the same session.
        self.ce_side_done = False
        self.pe_side_done = False

        # ----- Telemetry counters ---------------------------------------
        # `signal_count` increments every time an ENTRY trigger fires
        # (whether or not the entry actually went through; both fires
        # count as "the strategy saw a setup"). `entry_submit_count` and
        # `exit_count` track successful state transitions.
        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0

    # ------------------------------------------------------------------
    # Lifecycle / risk overrides (we use ce_pos+pe_pos, not self.pos)
    # ------------------------------------------------------------------
    def _paper_positions_active(self) -> bool:
        """Return whether either independently managed spread is open."""

        return self.ce_pos.active or self.pe_pos.active

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Both independently managed spreads; `self.pos` is never used here."""

        return tuple(
            (slot, position)
            for slot, position in (("ce_pos", self.ce_pos), ("pe_pos", self.pe_pos))
            if position.active
        )

    def _flatten_additional_positions(self, reason: str) -> None:
        """Drop reference-only subscriptions once shutdown has started."""

        self._unsubscribe_unentered_legs()

    def _get_open_position_pnl(self) -> float:
        """
        Live mark-to-market PnL summed across BOTH sides.

        Used by the base class's `is_max_loss_breached` to decide
        whether the strategy-wide stoploss has been hit. The base class
        only knows about a single `self.pos`, so we override this to
        reach into our two real positions.

        Per side (CE or PE):
            main was SOLD  -> profit when live < entry
                              -> (entry - live) * qty
            hedge was BOUGHT -> profit when live > entry
                              -> (live - entry) * qty
        Total PnL = sum across both sides for legs currently active.
        Inactive sides contribute zero.
        """
        total = 0.0
        for side_pos in (self.ce_pos, self.pe_pos):
            if not side_pos.active:
                continue
            main_live = self._get_option_ltp(
                side_pos.main_exchange_segment,
                side_pos.main_security_id,
                fallback=side_pos.main_entry_price,
            )
            hedge_live = self._get_option_ltp(
                side_pos.hedge_exchange_segment,
                side_pos.hedge_security_id,
                fallback=side_pos.hedge_entry_price,
            )
            main_pnl = (side_pos.main_entry_price - main_live) * side_pos.main_quantity
            hedge_pnl = (hedge_live - side_pos.hedge_entry_price) * side_pos.hedge_quantity
            total += main_pnl + hedge_pnl
        return float(total)

    def exit_position(self, reason: str) -> None:
        """
        Close every open side at once.

        This is the single entry point the base-class risk and
        time-cutoff handlers expect. By overriding it we ensure both
        sides flow through the same exit pathway when the day ends,
        with the same `reason` string surfaced in both EXIT log lines.

        Note: this method is also reachable from `_check_exit` -> ...
        actually NO. The per-side 3x target uses `_exit_side` directly
        (so only that one side closes). This override is only used for
        STRATEGY-wide events (max-loss breach, time cutoff).
        """
        if self.ce_pos.active:
            self._exit_side("CE", reason)
        if self.pe_pos.active:
            self._exit_side("PE", reason)

    def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
        """Use the shared retrying lifecycle for the combined loss limit."""

        super().handle_max_loss_and_stop(total_pnl, open_pnl)

    def handle_square_off_and_stop(self) -> None:
        """Use the shared retrying lifecycle at the daily cutoff."""

        super().handle_square_off_and_stop()

    def summary_text(self) -> str:
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Run loop (no OHLC dependency)
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Main worker loop. Runs every DELTA20_POLL_SECONDS (default 2s)
        until either a stop_event arrives or one of the strategy-ending
        events fires (max-loss breach or 15:20 time cutoff).

        Per iteration, in order:
            1. Risk check    -> max-loss breach -> close everything, exit.
            2. Time cutoff   -> 15:20 reached -> close everything, exit.
            3. Pre-open wait -> before 09:20 -> sleep and retry.
            4. Reference capture -> at/after 09:20, fetch the option chain
               ONCE and pick the monitored CE/PE strikes. With backoff on
               failure (rate-limit / pre-market). Once captured, this step
               is a no-op for the rest of the session.
            5. Per-side EXIT checks (independent: CE first, then PE).
               Done before entries so a side that just hit 3x closes
               cleanly without confusing the entry path.
            6. Per-side ENTRY checks (independent: CE first, then PE).
               Each side's entry only fires if it is currently flat AND
               has not already exited once today.

        The loop is wrapped in a try/except so a single bad iteration
        (e.g. a transient network error) cannot kill the worker for the
        whole day - we log the trace and continue on the next poll.
        """
        self.log.info("Starting %s strategy worker.", self.strategy_name)
        while self.lifecycle.snapshot().state is not LifecycleState.STOPPED:
            try:
                if self._run_shutdown_cycle_if_requested():
                    self._wait_for_shutdown_retry()
                    continue

                # 1. Risk check first. If the combined PnL across both
                #    sides has dipped below -(per_lot * lots), we shut
                #    every side down through the retrying lifecycle.
                breached, total_pnl, open_pnl = self.is_max_loss_breached()
                if breached:
                    self.handle_max_loss_and_stop(total_pnl, open_pnl)
                    continue

                # 2. Daily time cutoff (15:20 by default). Close anything
                #    still open and stop the worker for the day.
                if is_after_time(self.square_off_hour, self.square_off_minute):
                    self.handle_square_off_and_stop()
                    continue

                if self._handle_market_data_health():
                    self.wait_for_next_poll()
                    continue

                # 3. Pre-open wait. We do nothing before 09:20 - that's
                #    when the reference snapshot is taken. The
                #    `preopen_wait_logged` flag prevents the "waiting"
                #    log line from spamming every poll.
                if is_before_time(self.trading_start_hour, self.trading_start_minute):
                    if not self.preopen_wait_logged:
                        self.log.info(
                            "Before strategy start (%02d:%02d). Waiting to capture delta-%.2f reference strikes.",
                            self.trading_start_hour,
                            self.trading_start_minute,
                            DELTA20_TARGET_DELTA,
                        )
                        self.preopen_wait_logged = True
                    self.wait_for_next_poll()
                    continue
                self.preopen_wait_logged = False

                # 4. Reference capture. The first time we run this branch
                #    we may need a few attempts (backoff-throttled) before
                #    DhanHQ returns a usable option chain. On success the
                #    flag flips True and this branch is skipped forever.
                if not self.reference_captured:
                    self._maybe_capture_reference()
                    if not self.reference_captured:
                        # Capture didn't succeed this poll. Try again
                        # after the next backoff window. Without this
                        # `continue`, we'd evaluate entry/exit using
                        # uninitialized reference data.
                        self.wait_for_next_poll()
                        continue

                # 5. Exits checked first: if a per-side 3x target is
                #    already met, taking it before evaluating new entries
                #    avoids any ambiguity about which leg is being touched
                #    this poll. (Defensive ordering; the two branches
                #    operate on different legs anyway, so they cannot
                #    interfere - but explicit is better than implicit.)
                self._check_exit("CE")
                self._check_exit("PE")

                # 6. Entries are independent per side and may both fire
                #    in the same poll if both monitored premiums dropped
                #    enough.
                self._check_entry("CE")
                self._check_entry("PE")
            except Exception as exc:
                # Never let one bad iteration kill the worker. Log the
                # full traceback (so the issue is visible in the log
                # file) and continue on the next poll.
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)

    # ------------------------------------------------------------------
    # 09:20 reference capture (delta-0.2 monitored strikes + their hedges)
    # ------------------------------------------------------------------
    def _maybe_capture_reference(self) -> None:
        """
        Backoff-throttled wrapper around `_capture_reference`.

        Why throttle? DhanHQ's `/optionchain` endpoint has a tighter
        rate-limit than the LTP batch endpoint. The worker poll cadence
        (~2 seconds) would exceed that limit if we called option_chain
        on every poll. By keeping a `last_capture_attempt_at` timestamp
        and a `capture_backoff` (default 5s), we ensure at most one
        attempt per backoff window.

        On success this branch is never reached again because `run`
        gates it with `self.reference_captured`.
        """
        now = _ist_now()
        if (
            self.last_capture_attempt_at is not None
            and (now - self.last_capture_attempt_at) < self.capture_backoff
        ):
            # Still inside the backoff window after a recent attempt.
            # Skip silently - we'll retry on the next eligible poll.
            return
        self.last_capture_attempt_at = now
        self._capture_reference()

    def _capture_reference(self) -> None:
        """
        Build the day's CE/PE monitor + hedge metadata and store the
        reference premiums. Idempotent on success: once captured, this
        method is no-op'd by the `reference_captured` flag in `run`.

        Step-by-step (each step gates the next):
            1. Resolve the current-week expiry (Friday-of-this-week
               typically; the helper picks the FIRST listed expiry on
               or after today).
            2. Call DhanHQ `/optionchain` for that expiry.
            3. Flatten the response into {strike: {ce/pe: {delta, ltp}}}.
            4. Pick the CE strike with delta closest to +0.20 and the
               PE strike with delta closest to -0.20.
            5. Map both strikes (and their hedges 4 strikes further OTM)
               back to instrument-master rows so we have security_ids
               and lot sizes for trade execution / LTP subscription.
            6. Validate that both reference premiums look real (>0).
            7. Persist all of the above as instance state, subscribe the
               4 legs with the central fetcher, and flip the
               `reference_captured` flag.

        Any failure short-circuits the function (the flag stays False)
        so the run loop will retry after the backoff window.
        """
        try:
            expiry = self.contract_resolver.get_current_week_expiry()
        except Exception as exc:
            self._log_capture_failure(f"current-week expiry resolution failed: {exc}")
            return

        try:
            resp = self.broker.fetch_option_chain(
                NIFTY_INDEX_SECURITY_ID,
                NIFTY_INDEX_EXCHANGE_SEGMENT,
                expiry,
            )
        except Exception as exc:
            self._log_capture_failure(f"option_chain fetch raised: {exc}")
            return

        parsed = self._parse_option_chain_for_deltas(resp)
        if not parsed:
            self._log_capture_failure(
                "option_chain returned no usable strikes (rate-limited or pre-market?)"
            )
            return

        ce_pick = self._pick_strike_by_delta(parsed, +float(DELTA20_TARGET_DELTA), "ce")
        pe_pick = self._pick_strike_by_delta(parsed, -float(DELTA20_TARGET_DELTA), "pe")
        if ce_pick is None or pe_pick is None:
            self._log_capture_failure(
                f"could not find CE near +{DELTA20_TARGET_DELTA:.2f} "
                f"and PE near -{DELTA20_TARGET_DELTA:.2f}"
            )
            return

        ce_strike, ce_leg = ce_pick
        pe_strike, pe_leg = pe_pick

        try:
            ce_monitor = self.contract_resolver.get_option_for_strike(expiry, ce_strike, "CE")
            pe_monitor = self.contract_resolver.get_option_for_strike(expiry, pe_strike, "PE")
            ce_hedge_strike = float(ce_strike) + DELTA20_HEDGE_STRIKES_OTM * ATM_STRIKE_STEP
            pe_hedge_strike = float(pe_strike) - DELTA20_HEDGE_STRIKES_OTM * ATM_STRIKE_STEP
            ce_hedge = self.contract_resolver.get_option_for_strike(expiry, ce_hedge_strike, "CE")
            pe_hedge = self.contract_resolver.get_option_for_strike(expiry, pe_hedge_strike, "PE")
        except Exception as exc:
            self._log_capture_failure(f"contract resolution raised: {exc}")
            return

        # The `missing` list below reports WHICH legs failed, but a type checker
        # cannot learn "all four are non-None" from a comprehension, so the
        # guard itself tests them directly. `missing` is non-empty on exactly
        # the same inputs, so the message and the early return are unchanged --
        # this only moves the list inside the branch that uses it.
        if ce_monitor is None or ce_hedge is None or pe_monitor is None or pe_hedge is None:
            missing = [
                label
                for label, meta in (
                    ("ce_monitor", ce_monitor),
                    ("ce_hedge", ce_hedge),
                    ("pe_monitor", pe_monitor),
                    ("pe_hedge", pe_hedge),
                )
                if meta is None
            ]
            self._log_capture_failure(
                f"could not resolve contract metadata for {missing} "
                f"(monitor CE={ce_strike} hedge={ce_hedge_strike}; "
                f"monitor PE={pe_strike} hedge={pe_hedge_strike})"
            )
            return

        ce_ref = float(ce_leg.get("ltp", 0.0))
        pe_ref = float(pe_leg.get("ltp", 0.0))
        if ce_ref <= 0 or pe_ref <= 0:
            self._log_capture_failure(
                f"reference premium invalid (CE={ce_ref:.2f}, PE={pe_ref:.2f})"
            )
            return

        self.reference_expiry = expiry
        self.ce_monitor_meta = ce_monitor
        self.ce_hedge_meta = ce_hedge
        self.pe_monitor_meta = pe_monitor
        self.pe_hedge_meta = pe_hedge
        self.ce_ref_premium = ce_ref
        self.pe_ref_premium = pe_ref
        self.ce_ref_delta = float(ce_leg.get("delta", 0.0))
        self.pe_ref_delta = float(pe_leg.get("delta", 0.0))

        # Subscribe all four legs so the central fetcher keeps refreshing
        # their LTPs from now on. Without this, monitoring (and entry
        # detection) would have to do its own per-poll LTP fetches.
        for meta in (ce_monitor, ce_hedge, pe_monitor, pe_hedge):
            self.store.register_option_subscription(
                OptionSubscription(
                    security_id=int(meta["security_id"]),
                    exchange_segment=str(meta["exchange_segment"]),
                    trading_symbol=str(meta["trading_symbol"]),
                    right=str(meta["option_type"]),
                    strike=float(meta["strike"]),
                    expiry=meta["expiry_date"],
                ),
                owner_id=self._execution_owner_id,
            )

        self.reference_captured = True
        self.log.info(
            "Reference captured | Time=%s | Expiry=%s | "
            "CE Monitor=%s Strike=%.2f Delta=%.4f Premium=%.2f / Hedge=%s Strike=%.2f | "
            "PE Monitor=%s Strike=%.2f Delta=%.4f Premium=%.2f / Hedge=%s Strike=%.2f | "
            "EntryTriggerDrop=%.2f%% ExitMultiplier=%.2fx",
            datetime.now().strftime("%H:%M:%S"),
            expiry.isoformat(),
            ce_monitor["trading_symbol"],
            ce_monitor["strike"],
            self.ce_ref_delta,
            self.ce_ref_premium,
            ce_hedge["trading_symbol"],
            ce_hedge["strike"],
            pe_monitor["trading_symbol"],
            pe_monitor["strike"],
            self.pe_ref_delta,
            self.pe_ref_premium,
            pe_hedge["trading_symbol"],
            pe_hedge["strike"],
            DELTA20_ENTRY_DROP_PCT * 100.0,
            DELTA20_EXIT_MULTIPLIER,
        )

    def _log_capture_failure(self, reason: str) -> None:
        """
        Log capture failures with rate-limited verbosity.

        The first 3 attempts are noisy (so an early misconfiguration is
        immediately visible in the log), then it backs off to once every
        30 attempts (~ every 2.5 minutes at the default 5-second backoff).
        """
        self.reference_capture_failed_count += 1
        n = self.reference_capture_failed_count
        if n <= 3 or (n % 30) == 0:
            self.log.warning(
                "Reference capture failed (attempt %d): %s. Will retry after backoff.",
                n,
                reason,
            )

    @staticmethod
    def _parse_option_chain_for_deltas(resp) -> dict:
        """
        Flatten DhanHQ's `/optionchain` payload to a simple dict shape.

        Output shape:
            {
              22000.0: {"ce": {"delta": 0.74, "ltp": 481.7},
                        "pe": {"delta": -0.10, "ltp": 22.1}},
              22050.0: {...},
              ...
            }

        Wire shape (abridged) we are simplifying:
            {
              "status": "success",
              "data": {
                "last_price": <spot>,
                "oc": {
                  "22000.000000": {
                    "ce": {"last_price": 481.7, "greeks": {"delta": 0.74, ...}, ...},
                    "pe": {"last_price": 22.1,  "greeks": {"delta": -0.21, ...}, ...}
                  },
                  ...
                }
              }
            }

        Defensive parsing because the DhanHQ wire format is occasionally
        loose (mixed case keys, nested data wrappers, missing greeks
        sub-dict, illiquid strikes with zero LTP, etc.). Strikes whose
        CE or PE is missing entirely (or has zero LTP) are dropped on
        the corresponding side, so the caller only sees liquid
        candidates and never picks a "20-delta" strike that has no
        actual market depth.
        """
        # Top-level guards: anything that is not a dict-shaped payload
        # gets normalized to an empty result so callers can simply check
        # `if not parsed:` rather than wrapping every read in try/except.
        if not isinstance(resp, dict):
            return {}
        status = str(resp.get("status", "")).strip().lower()
        if status and status != "success":
            return {}
        payload = resp.get("data")
        if not isinstance(payload, dict):
            return {}
        # The strike map is keyed under "oc" (DhanHQ shorthand for
        # "option chain"). We accept the all-caps form too just in case.
        oc = payload.get("oc") or payload.get("OC") or {}
        if not isinstance(oc, dict):
            return {}

        out: dict[float, dict] = {}
        for strike_str, leg_map in oc.items():
            if not isinstance(leg_map, dict):
                continue
            # DhanHQ keys strikes as strings like "22000.000000". Convert
            # to float so the picker can do numeric comparisons.
            try:
                strike = float(strike_str)
            except (TypeError, ValueError):
                continue

            # Process CE and PE legs separately. We accept the most
            # likely casing variants for robustness against minor wire
            # changes between DhanHQ versions.
            record: dict = {}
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
                    continue
                greeks = leg.get("greeks")
                if not isinstance(greeks, dict):
                    greeks = {}
                # DhanHQ sometimes uses "last_price" and sometimes "ltp".
                # We prefer the former and fall back to the latter.
                ltp = _safe_float(
                    leg.get("last_price")
                    if leg.get("last_price") is not None
                    else leg.get("ltp"),
                    0.0,
                )
                if ltp <= 0:
                    # Skip illiquid / non-quoted strikes entirely. We
                    # never want to pick a "20-delta" strike whose
                    # premium is zero - the entry math relies on a
                    # positive reference.
                    continue
                record[right_label] = {
                    "delta": _safe_float(greeks.get("delta"), 0.0),
                    "ltp": ltp,
                }
            if record:
                out[strike] = record
        return out

    @staticmethod
    def _pick_strike_by_delta(
        parsed_chain: dict,
        target_delta: float,
        right: str,
    ) -> tuple[float, dict] | None:
        """
        Return (strike, leg_dict) whose delta is closest to `target_delta`.

        For the CE side we pass `target_delta=+DELTA20_TARGET_DELTA`
        (e.g. +0.20). For the PE side we pass the SIGNED target,
        i.e. `-DELTA20_TARGET_DELTA` (e.g. -0.20), because put deltas
        are negative. The picker compares signed deltas with `abs(diff)`,
        so the closest absolute distance wins.

        Strikes that lack a record on the given side or have an invalid
        (zero) LTP are skipped automatically by
        `_parse_option_chain_for_deltas`. Returns `None` if no candidate
        survives - callers treat this as "could not capture reference,
        try again on the next eligible poll".

        Args:
            parsed_chain: Output of `_parse_option_chain_for_deltas`.
            target_delta: Signed target (e.g. +0.20 for CE, -0.20 for PE).
            right: "ce" or "pe" (case-insensitive).

        Returns:
            (best_strike, leg_dict_with_delta_and_ltp) or None.
        """
        right_key = str(right).strip().lower()
        if right_key not in ("ce", "pe"):
            return None
        best_strike = None
        best_record = None
        # Track the smallest absolute distance seen so far. We start
        # with infinity so the first candidate always wins.
        best_diff = float("inf")
        for strike, leg_map in parsed_chain.items():
            leg = leg_map.get(right_key)
            if not leg:
                continue
            diff = abs(float(leg.get("delta", 0.0)) - float(target_delta))
            if diff < best_diff:
                best_diff = diff
                best_strike = float(strike)
                best_record = leg
        if best_strike is None or best_record is None:
            return None
        return (best_strike, best_record)

    # ------------------------------------------------------------------
    # Entry / exit (per-side, using captured monitor + hedge metadata)
    # ------------------------------------------------------------------
    def _check_entry(self, side: str) -> None:
        """
        Evaluate the entry trigger for one side ("CE" or "PE").

        Trigger: monitored leg's live LTP <= ref * (1 - DELTA20_ENTRY_DROP_PCT).
        In words: "the option that we plan to SELL has dropped at least
        5% in price since 09:20". A premium drop without spot moving
        through the strike usually means time-decay or a small move
        AWAY from the strike - both favorable for a credit seller.

        Sides that already have an open position, that already exited
        once today, or that lack reference metadata are skipped silently
        (these are normal mid-session states, not error conditions).
        """
        # Unpack just the fields we need for this side. The trailing
        # underscores are unused fields we deliberately ignore to keep
        # the call site short.
        side_pos, _, monitor_meta, hedge_meta, ref_premium, side_done = self._side_state(side)
        # Already trading or already done for the day - nothing to do.
        if side_pos.active or side_done:
            return
        # Reference data missing means capture failed and we shouldn't
        # be evaluating entries yet. Defensive guard - run() should
        # already gate on this.
        if monitor_meta is None or hedge_meta is None or ref_premium <= 0:
            return

        # Read the monitored leg's latest LTP from the central cache
        # (the fetcher subscribes it for us at capture time, so this is
        # essentially free). `fallback=0.0` lets us detect "LTP not
        # available yet" cleanly.
        monitor_live = self._get_option_ltp(
            str(monitor_meta["exchange_segment"]),
            int(monitor_meta["security_id"]),
            fallback=0.0,
        )
        if monitor_live <= 0:
            # No fresh LTP this poll. Try again on the next iteration.
            return

        # Compute the price at which we would enter. e.g. if ref=100
        # and drop=0.05, we enter when the live LTP touches 95.
        trigger_price = ref_premium * (1.0 - DELTA20_ENTRY_DROP_PCT)
        if monitor_live > trigger_price:
            # Premium hasn't dropped enough yet. Keep monitoring.
            return

        # Trigger fired - go open the spread.
        self._enter_side(side, ref_premium, monitor_live)

    def _check_exit(self, side: str) -> None:
        """
        Evaluate the per-side 3x target.

        Trigger: monitored leg's live LTP >= ref * DELTA20_EXIT_MULTIPLIER.
        In words: "the option we are short has tripled in price". That
        usually means the underlying is rushing toward our short strike
        (or implied volatility just spiked) - either way it's a clear
        signal to close before assignment risk grows further.

        Note: the OTHER two exit conditions in the user's spec
        (strategy-wide max-loss and 15:20 time-cutoff) are NOT handled
        here. Those flow through the base risk handlers and our
        `exit_position` override, which closes BOTH sides at once and
        also halts the worker for the day. This method only handles
        the per-side soft target.
        """
        side_pos, _, _, _, ref_premium, _ = self._side_state(side)
        if not side_pos.active or ref_premium <= 0:
            return

        # `fallback=side_pos.main_entry_price` keeps the math sane even
        # if the cache is briefly empty (e.g. first poll after entry):
        # we'd compare entry to entry, which fails the >= 3x test
        # cleanly without crashing.
        monitor_live = self._get_option_ltp(
            side_pos.main_exchange_segment,
            side_pos.main_security_id,
            fallback=side_pos.main_entry_price,
        )
        if monitor_live <= 0:
            return

        target_price = ref_premium * DELTA20_EXIT_MULTIPLIER
        if monitor_live >= target_price:
            self.log.info(
                "%s side 3x target hit | RefPremium=%.2f | LiveMonitorPx=%.2f | TargetPx=%.2f",
                side,
                ref_premium,
                monitor_live,
                target_price,
            )
            self._exit_side(side, "TARGET_3X")

    def _enter_side(self, side: str, ref_premium: float, monitor_live: float) -> bool:
        """
        Open a new hedged position on the given side at the current LTP.

        Spread shape (the same for both CE and PE sides):
            Main leg  : SELL the monitored strike at `monitor_live`.
            Hedge leg : BUY  the strike 4 steps further OTM at `hedge_live`.

        Net effect: we collect `monitor_live - hedge_live` per share as
        a credit upfront. Maximum loss is capped at the strike width
        (200 points by default = 4 strikes * 50 pts per strike) minus
        the credit collected. If both legs expire OTM (the typical
        outcome for sellers when the market doesn't move much), we keep
        the full credit.

        Args:
            side: "CE" or "PE".
            ref_premium: The 09:20 reference premium for this side.
                Used here only for log clarity / drop-pct calculation.
            monitor_live: The current LTP that triggered the entry. We
                use this as the paper-fill price for the main (sold) leg.

        Returns:
            True on a successful entry, False on any guard failure
            (missing hedge LTP, invalid lot size, etc.).
        """
        if not self._market_data_entries_allowed():
            return False
        # Pull this side's metadata. We deliberately ignore the position
        # / done flags here - they were already checked by `_check_entry`.
        _, _, monitor_meta, hedge_meta, _, _ = self._side_state(side)
        if monitor_meta is None or hedge_meta is None:
            return False

        monitor_live, monitor_mark_is_fresh = self._get_dealable_option_ltp(
            str(monitor_meta["exchange_segment"]),
            int(monitor_meta["security_id"]),
        )
        hedge_live, hedge_mark_is_fresh = self._get_dealable_option_ltp(
            str(hedge_meta["exchange_segment"]),
            int(hedge_meta["security_id"]),
        )
        if monitor_live <= 0 or hedge_live <= 0:
            self.log.warning(
                "Skipping %s entry: a dealable leg LTP is unavailable (hedge=%s sec=%s).",
                side,
                hedge_meta.get("trading_symbol"),
                hedge_meta.get("security_id"),
            )
            return False
        if self.live_trading and not (
            monitor_mark_is_fresh and hedge_mark_is_fresh
        ):
            self.log.error(
                "REFUSING LIVE %s spread entry because a leg price is stale.",
                side,
            )
            return False

        # Lot sizes come from the instrument-master CSV. NIFTY weekly
        # options usually report 75 here (one contract = 75 quantity).
        # Real-world trade quantity = lot_size * lots-multiplier.
        monitor_lot_size = _to_int_safe(monitor_meta.get("lot_size"), 0)
        hedge_lot_size = _to_int_safe(hedge_meta.get("lot_size"), 0)
        if monitor_lot_size <= 0 or hedge_lot_size <= 0:
            self.log.warning(
                "Skipping %s entry: invalid lot size (monitor=%s hedge=%s).",
                side,
                monitor_lot_size,
                hedge_lot_size,
            )
            return False

        monitor_qty = monitor_lot_size * self.lots
        hedge_qty = hedge_lot_size * self.lots

        main_live_order = {
            "option_type": str(monitor_meta["option_type"]),
            "strike": float(monitor_meta["strike"]),
            "expiry": monitor_meta["expiry_date"],
            "quantity": monitor_qty,
            "dhan_symbol": str(monitor_meta["trading_symbol"]),
        }
        hedge_live_order = {
            "option_type": str(hedge_meta["option_type"]),
            "strike": float(hedge_meta["strike"]),
            "expiry": hedge_meta["expiry_date"],
            "quantity": hedge_qty,
            "dhan_symbol": str(hedge_meta["trading_symbol"]),
        }
        order_result = self._place_real_hedged_entry(
            main_live_order,
            hedge_live_order,
        )
        if not self._entry_outcome_allows_position(order_result):
            return False
        monitor_qty = int(main_live_order["quantity"])
        hedge_qty = int(hedge_live_order["quantity"])
        exec_mode = self._exec_mode_tag(order_result)
        main_live_leg = (
            main_live_order.get("live_leg")
            if isinstance(main_live_order.get("live_leg"), LiveLegState)
            and main_live_order["live_leg"].entry_complete
            else None
        )
        hedge_live_leg = (
            hedge_live_order.get("live_leg")
            if isinstance(hedge_live_order.get("live_leg"), LiveLegState)
            and hedge_live_order["live_leg"].entry_complete
            else None
        )
        monitor_live, main_entry_price_quality = self._accounting_price(
            main_live_leg,
            monitor_live,
            mark_is_fresh=monitor_mark_is_fresh,
            phase="ENTRY",
        )
        hedge_live, hedge_entry_price_quality = self._accounting_price(
            hedge_live_leg,
            hedge_live,
            mark_is_fresh=hedge_mark_is_fresh,
            phase="ENTRY",
        )
        # Synthetic order ids for paper-trade audit trail. These are
        # unique within the worker and timestamp-encoded so a human
        # scanning the log can correlate ENTRY and EXIT lines easily.
        main_order_id = self._next_paper_order_id("SELL")
        hedge_order_id = self._next_paper_order_id("BUY")
        # Snapshot the underlying spot at entry. Used purely for log
        # clarity (it lets us verify post-mortem that the spread was
        # opened sensibly relative to where NIFTY actually was).
        spot = self._get_underlying_spot(fallback=0.0)

        new_pos = HedgedPaperPosition(
            active=True,
            direction=side,  # "CE" or "PE" (used purely for log labelling)
            main_live_leg=main_live_leg,
            hedge_live_leg=hedge_live_leg,
            entry_underlying=float(spot),
            entry_timestamp=datetime.now(),
            main_symbol=str(monitor_meta["trading_symbol"]),
            main_side="SELL",
            main_security_id=int(monitor_meta["security_id"]),
            main_exchange_segment=str(monitor_meta["exchange_segment"]),
            main_right=str(monitor_meta["option_type"]),
            main_strike=float(monitor_meta["strike"]),
            main_expiry=monitor_meta["expiry_date"],
            main_lot_size=monitor_lot_size,
            main_quantity=monitor_qty,
            main_entry_price=float(monitor_live),
            main_entry_price_quality=main_entry_price_quality,
            main_entry_order_id=main_order_id,
            hedge_symbol=str(hedge_meta["trading_symbol"]),
            hedge_side="BUY",
            hedge_security_id=int(hedge_meta["security_id"]),
            hedge_exchange_segment=str(hedge_meta["exchange_segment"]),
            hedge_right=str(hedge_meta["option_type"]),
            hedge_strike=float(hedge_meta["strike"]),
            hedge_expiry=hedge_meta["expiry_date"],
            hedge_lot_size=hedge_lot_size,
            hedge_quantity=hedge_qty,
            hedge_entry_price=float(hedge_live),
            hedge_entry_price_quality=hedge_entry_price_quality,
            hedge_entry_order_id=hedge_order_id,
        )
        if side == "CE":
            self.ce_pos = new_pos
        else:
            self.pe_pos = new_pos

        self.signal_count += 1
        self.entry_submit_count += 1
        net_credit = (monitor_live * monitor_qty) - (hedge_live * hedge_qty)
        self.publish_trade_event(
            {
                "action": "ENTRY",
                "mode": exec_mode,
                "direction": side,
                "lots": self.lots,
                "lot_size": new_pos.main_lot_size,
                "quantity": new_pos.main_quantity,
                "expiry": (
                    new_pos.main_expiry.isoformat() if new_pos.main_expiry is not None else "NA"
                ),
                "legs": [
                    {
                        "symbol": new_pos.main_symbol,
                        "side": new_pos.main_side,
                        "right": new_pos.main_right,
                        "strike": new_pos.main_strike,
                        "entry_price": new_pos.main_entry_price,
                        "entry_price_quality": new_pos.main_entry_price_quality,
                    },
                    {
                        "symbol": new_pos.hedge_symbol,
                        "side": new_pos.hedge_side,
                        "right": new_pos.hedge_right,
                        "strike": new_pos.hedge_strike,
                        "entry_price": new_pos.hedge_entry_price,
                        "entry_price_quality": new_pos.hedge_entry_price_quality,
                    },
                ],
            }
        )
        expiry_txt = (
            new_pos.main_expiry.isoformat() if new_pos.main_expiry is not None else "NA"
        )
        self.log.info(
            "ENTRY %s | RefPremium=%.2f | TriggerLTP=%.2f (drop=%.2f%% from ref) | "
            "Expiry=%s | MainSELL %s Strike=%.2f Qty=%s @ %.2f | "
            "HedgeBUY %s Strike=%.2f Qty=%s @ %.2f | Spot=%.2f | "
            "NetCredit=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            side,
            ref_premium,
            monitor_live,
            (1.0 - monitor_live / ref_premium) * 100.0 if ref_premium > 0 else 0.0,
            expiry_txt,
            new_pos.main_symbol,
            new_pos.main_strike,
            monitor_qty,
            monitor_live,
            new_pos.hedge_symbol,
            new_pos.hedge_strike,
            hedge_qty,
            hedge_live,
            spot,
            net_credit,
            main_order_id,
            hedge_order_id,
        )
        return True

    def _exit_side(self, side: str, reason: str) -> None:
        """
        Close the hedged position on the given side and book PnL.

        PnL math (paper):
            Main leg was SOLD at entry, so we BUY-TO-CLOSE on exit.
                main_pnl  = (entry - exit) * qty
                Positive when the option got cheaper (good for sellers).
            Hedge leg was BOUGHT at entry, so we SELL-TO-CLOSE on exit.
                hedge_pnl = (exit - entry) * qty
                Positive when the option got more expensive.
            Total side PnL = main_pnl + hedge_pnl.

        After the exit:
        - Both legs are unsubscribed from the central LTP fetcher (we
          stop wasting API budget watching legs we no longer hold).
        - The side's `*_done` flag flips True so the entry trigger
          cannot re-fire today.

        `reason` is a free-form short string ("TARGET_3X", "MAX_LOSS_BREACH",
        "TIME_CUTOFF") used in the EXIT log line for post-mortem analysis.
        """
        side_pos = self.ce_pos if side == "CE" else self.pe_pos
        if not side_pos.active:
            return

        # Snapshot the position so we can reset `self.ce_pos` /
        # `self.pe_pos` to a flat default at the end without losing the
        # data we need for logging and PnL math.
        closed = side_pos
        # Read the latest LTPs for both legs. The fallback to entry
        # price keeps the math defined even on the rare poll where the
        # LTP cache is briefly empty - a no-op PnL for that leg, which
        # an operator can easily spot in the log.
        main_exit_price, main_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.main_exchange_segment,
            closed.main_security_id,
        )
        hedge_exit_price, hedge_exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
        )
        if main_exit_price <= 0:
            main_exit_price = closed.main_entry_price
            main_exit_mark_is_fresh = False
        if hedge_exit_price <= 0:
            hedge_exit_price = closed.hedge_entry_price
            hedge_exit_mark_is_fresh = False

        had_live_exposure = closed.live_legs_open
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        main_live_order: dict[str, Any] = {
            "option_type": closed.main_right,
            "strike": closed.main_strike,
            "expiry": closed.main_expiry,
            "quantity": closed.main_quantity,
            "dhan_symbol": closed.main_symbol,
            "live_leg": closed.main_live_leg,
        }
        # Annotated because this payload is READ BACK -- `.get("live_leg")`
        # below feeds a LiveLegState field, and a bare heterogeneous literal
        # would collapse to `object` and lose that on the round trip.
        hedge_live_order: dict[str, Any] = {
            "option_type": closed.hedge_right,
            "strike": closed.hedge_strike,
            "expiry": closed.hedge_expiry,
            "quantity": closed.hedge_quantity,
            "dhan_symbol": closed.hedge_symbol,
            "live_leg": closed.hedge_live_leg,
        }
        order_result = self._place_real_hedged_exit(
            main_live_order,
            hedge_live_order,
        )
        closed.main_live_leg = main_live_order.get("live_leg")
        closed.hedge_live_leg = hedge_live_order.get("live_leg")
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_exposure,
            is_exit=True,
        )

        # If a LIVE hedged exit did not confirm fills on BOTH legs, real exposure
        # is still open. Do NOT flatten the books; keep the position for broker
        # reconciliation or manual square-off.
        if (
            had_live_exposure
            and closed.live_legs_open
        ):
            self.log.error(
                "LIVE HEDGED EXIT NOT CONFIRMED | %s %s | Reason=%s | position kept OPEN "
                "for reconciliation/manual square-off (main=%s, hedge=%s).",
                self.strategy_name, closed.direction, reason, closed.main_symbol, closed.hedge_symbol,
            )
            self.publish_trade_event({
                "action": "EXIT_FAILED",
                "mode": exec_mode,
                "direction": closed.direction,
                "reason": reason,
                "legs": [
                    {"symbol": closed.main_symbol, "side": "BUY",
                     "right": closed.main_right, "strike": closed.main_strike},
                    {"symbol": closed.hedge_symbol, "side": "SELL",
                     "right": closed.hedge_right, "strike": closed.hedge_strike},
                ],
            })
            return
        main_exit_price, main_exit_price_quality = self._accounting_price(
            closed.main_live_leg if had_live_exposure else None,
            main_exit_price,
            mark_is_fresh=main_exit_mark_is_fresh,
            phase="EXIT",
        )
        hedge_exit_price, hedge_exit_price_quality = self._accounting_price(
            closed.hedge_live_leg if had_live_exposure else None,
            hedge_exit_price,
            mark_is_fresh=hedge_exit_mark_is_fresh,
            phase="EXIT",
        )
        # Main was SOLD -> profit if exit < entry  ->  (entry - exit) * qty
        # Hedge was BOUGHT -> profit if exit > entry -> (exit - entry) * qty
        main_pnl = (closed.main_entry_price - main_exit_price) * closed.main_quantity
        hedge_pnl = (hedge_exit_price - closed.hedge_entry_price) * closed.hedge_quantity
        total_pnl = main_pnl + hedge_pnl

        self.completed_trades += 1
        self.exit_count += 1
        self.realized_pnl += total_pnl

        total_pnl_colored = self._color_pnl_text(total_pnl)
        main_order_id = self._next_paper_order_id("BUY")    # Buy-to-close main.
        hedge_order_id = self._next_paper_order_id("SELL")  # Sell-to-close hedge.
        expiry_txt = closed.main_expiry.isoformat() if closed.main_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | Reason=%s | Expiry=%s | "
            "MainBUY-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "HedgeSELL-TO-CLOSE %s Strike=%.2f Qty=%s | EntryPx=%.2f ExitPx=%.2f LegPnL=%.2f | "
            "TotalPnL=%.2f | CumPnL=%.2f | MainPaperRef=%s | HedgePaperRef=%s",
            side,
            reason,
            expiry_txt,
            closed.main_symbol,
            closed.main_strike,
            closed.main_quantity,
            closed.main_entry_price,
            main_exit_price,
            main_pnl,
            closed.hedge_symbol,
            closed.hedge_strike,
            closed.hedge_quantity,
            closed.hedge_entry_price,
            hedge_exit_price,
            hedge_pnl,
            total_pnl,
            self.realized_pnl,
            main_order_id,
            hedge_order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {side} | "
            f"Reason={reason} | TotalP&L={total_pnl_colored} | "
            f"Main={closed.main_symbol}@{closed.main_entry_price:.2f}->{main_exit_price:.2f} | "
            f"Hedge={closed.hedge_symbol}@{closed.hedge_entry_price:.2f}->{hedge_exit_price:.2f}"
        )

        # Once a side closes, drop its leg subscriptions and lock the side
        # so the entry trigger does not re-fire later in the day.
        self.store.unregister_option_subscription(
            closed.main_exchange_segment,
            closed.main_security_id,
            owner_id=self._execution_owner_id,
        )
        self.store.unregister_option_subscription(
            closed.hedge_exchange_segment,
            closed.hedge_security_id,
            owner_id=self._execution_owner_id,
        )
        self.publish_trade_event(
            {
                "action": "EXIT",
                "mode": exec_mode,
                "exit_order_failed": bool(
                    had_live_exposure and closed.live_legs_open
                ),
                "direction": side,
                "reason": reason,
                "lots": self.lots,
                "lot_size": closed.main_lot_size,
                "quantity": closed.main_quantity,
                "pnl": total_pnl,
                "expiry": expiry_txt,
                "legs": [
                    {
                        "symbol": closed.main_symbol,
                        "side": closed.main_side,
                        "right": closed.main_right,
                        "strike": closed.main_strike,
                        "entry_price": closed.main_entry_price,
                        "entry_price_quality": closed.main_entry_price_quality,
                        "exit_price": main_exit_price,
                        "exit_price_quality": main_exit_price_quality,
                    },
                    {
                        "symbol": closed.hedge_symbol,
                        "side": closed.hedge_side,
                        "right": closed.hedge_right,
                        "strike": closed.hedge_strike,
                        "entry_price": closed.hedge_entry_price,
                        "entry_price_quality": closed.hedge_entry_price_quality,
                        "exit_price": hedge_exit_price,
                        "exit_price_quality": hedge_exit_price_quality,
                    },
                ],
            }
        )
        if side == "CE":
            self.ce_pos = HedgedPaperPosition()
            self.ce_side_done = True
        else:
            self.pe_pos = HedgedPaperPosition()
            self.pe_side_done = True

    def _side_state(self, side: str):
        """
        Bundled accessor for one side's runtime state.

        Why bundle: every per-side helper (`_check_entry`, `_check_exit`,
        `_enter_side`) needs the SAME six fields, and writing the
        `if side == "CE": ... else: ...` ladder six times would hide
        the actual logic behind boilerplate. This helper centralizes
        the dispatch so the call sites read like normal local variables.

        Returns a 6-tuple in a fixed order:
            (position, ref_delta, monitor_meta, hedge_meta,
             ref_premium, side_done)

        Callers typically destructure with `_` placeholders for the
        fields they don't need (e.g. ref_delta is only useful for
        log lines, not trigger math).
        """
        if side == "CE":
            return (
                self.ce_pos,
                self.ce_ref_delta,
                self.ce_monitor_meta,
                self.ce_hedge_meta,
                self.ce_ref_premium,
                self.ce_side_done,
            )
        if side == "PE":
            return (
                self.pe_pos,
                self.pe_ref_delta,
                self.pe_monitor_meta,
                self.pe_hedge_meta,
                self.pe_ref_premium,
                self.pe_side_done,
            )
        raise ValueError(f"Unsupported side: {side!r}")

    def _unsubscribe_unentered_legs(self) -> None:
        """
        Drop any monitor/hedge LTP subscriptions for sides that never
        opened a position today.

        Why this matters: on a normal day the captured legs stay
        subscribed all session so the entry trigger can read fresh LTPs.
        When the day ends (max-loss or 15:20 cutoff) and a side never
        traded, the four legs would otherwise leak as orphan
        subscriptions, making the central fetcher poll LTPs we no
        longer care about. This cleanup runs once during the
        end-of-day shutdown handlers and removes those orphan
        subscriptions.

        Note: legs that DID open a position are unsubscribed inside
        `_exit_side` at the moment of exit, not here.
        """
        if not self.reference_captured:
            # Reference capture never succeeded - there is nothing to
            # clean up.
            return
        # Only unsubscribe a side's legs if that side never traded
        # today (active==False AND done==False). If the side did trade
        # and is now flat (active==False AND done==True), `_exit_side`
        # already unsubscribed them.
        if not self.ce_pos.active and not self.ce_side_done:
            for meta in (self.ce_monitor_meta, self.ce_hedge_meta):
                if meta is not None:
                    self.store.unregister_option_subscription(
                        str(meta["exchange_segment"]),
                        int(meta["security_id"]),
                        owner_id=self._execution_owner_id,
                    )
        if not self.pe_pos.active and not self.pe_side_done:
            for meta in (self.pe_monitor_meta, self.pe_hedge_meta):
                if meta is not None:
                    self.store.unregister_option_subscription(
                        str(meta["exchange_segment"]),
                        int(meta["security_id"]),
                        owner_id=self._execution_owner_id,
                    )


# =============================================================================
# LONG STRANGLE WORKER (AlgoTest port; time-based, dual-leg, BUY-only)
# =============================================================================
class LongStrangleWorker(BasePaperStrategyWorker):
    """
    Intraday long OTM strangle on NIFTY weekly options (ported from AlgoTest).

    BEGINNER-FRIENDLY OVERVIEW
    --------------------------
    A "long strangle" is two BOUGHT options held at once:
        * BUY one OTM call (CE) - profits if NIFTY rallies hard.
        * BUY one OTM put  (PE) - profits if NIFTY falls hard.
    Net, it is a bet that the index makes a BIG intraday move in EITHER
    direction; it bleeds slowly (premium decay) on a quiet, range-bound day.

    Like Delta20HedgedSpreadWorker, the two legs are TWO INDEPENDENT trades
    sharing one worker thread: each has its own stop-loss and its own
    active/flat state, and one leg's exit does not touch the other
    (AlgoTest's "Square Off: Partial").

    SPEC RECAP (the AlgoTest config, in code terms)
    -----------------------------------------------
    - ENTRY (once per day, time-based): at STRANGLE_ENTRY_*:* (default 09:30)
      BUY 1 lot of the OTM1 weekly CE and 1 lot of the OTM1 weekly PE. "OTM1" =
      one strike out of the money (CE = ATM+1 step, PE = ATM-1 step; one step =
      ATM_STRIKE_STEP). There is NO indicator and NO signal generator - the only
      entry trigger is the wall-clock.
    - PER-LEG STOP-LOSS: a leg exits when its premium falls to
      <= entry * (1 - STRANGLE_SL_PCT) (default 5% below entry)...
    - PER-LEG TRAILING STOP ("1:1"): ...but the stop trails UP as the premium
      rises. For every STRANGLE_TRAIL_TRIGGER_PCT (%) the premium gains over
      entry, the stop is lifted by STRANGLE_TRAIL_STEP_PCT (%) of the entry
      premium. With both at 1.0 the stop sits a constant 5% below the
      high-water premium once the trade is in profit. The high-water mark only
      ratchets up, so a spike-then-pullback still locks in the gain. (See
      `_compute_trailing_sl` for the exact ladder + a worked example.)
    - EXIT (force): at STRANGLE_SQUARE_OFF_*:* (default 15:15) close whatever is
      still open and stop for the day.
    - MOMENTUM RE-ENTRY (AlgoTest "RE MOMENTUM"): a stopped-out leg is NOT
      re-bought immediately. We keep watching the SAME strike and re-enter only
      once its premium rebounds STRANGLE_REENTRY_MOMENTUM_PCT (default +5%) above
      the stop-out price - confirmation the move resumed in the buyer's favour.
      Repeats up to STRANGLE_MAX_REENTRIES (default 10) times per leg per day.
      Toggle with STRANGLE_REENTRY_ENABLED. (See `_exit_leg` for arming and
      `_manage_reentry` for the trigger.)
    - SAFETY: STRANGLE_MAX_LOSS is a strategy-wide INR backstop across both legs
      (the AlgoTest overall-SL was off, but the live runner always keeps a hard
      cap).

    EXPIRY RULE: current-week weekly (OptionsContractResolver.get_otm_option
    defaults to get_current_week_expiry), matching the AlgoTest "Weekly" setting.

    WHY OVERRIDE run() INSTEAD OF USING THE BASE LOOP
    -------------------------------------------------
    This strategy never consumes OHLC. The base loop's candle-signature gate
    would needlessly hold back our purely time-and-LTP-driven logic, so we
    override run() to keep the shared risk / cutoff / pre-open scaffolding but
    skip the OHLC plumbing entirely (same rationale as Delta20).

    NON-OBVIOUS DESIGN POINTS
    -------------------------
    - self.pos (the base single-position handle) is intentionally left flat and
      unused. We carry two real positions in self.ce_pos and self.pe_pos and
      override the base risk / exit handlers to operate on both.
    - Each leg's stop-loss is independent, but STRANGLE_MAX_LOSS is a single
      shared pool: if the COMBINED PnL breaches it, both legs close and the
      worker stops for the day.
    """

    strategy_name = "LongStrangle"
    timeframe = "1"
    poll_seconds = STRANGLE_POLL_SECONDS
    lots = STRANGLE_LOTS
    max_loss = STRANGLE_MAX_LOSS
    # The base pre-open wait uses trading_start_*; for us that IS the entry time.
    trading_start_hour = STRANGLE_ENTRY_HOUR
    trading_start_minute = STRANGLE_ENTRY_MINUTE
    square_off_hour = STRANGLE_SQUARE_OFF_HOUR
    square_off_minute = STRANGLE_SQUARE_OFF_MINUTE

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        super().__init__(store, stop_event, broker)
        # Two independent single-leg BUY positions. The base self.pos stays
        # flat and unused (see class docstring).
        self.ce_pos = PaperPosition()
        self.pe_pos = PaperPosition()
        # High-water premium per leg, seeded at entry and ratcheted up only.
        # Drives the 1:1 trailing-stop ladder in _compute_trailing_sl.
        self.ce_high_water_premium = 0.0
        self.pe_high_water_premium = 0.0
        # Single-shot INITIAL entry guards. Each leg opens its FIRST position
        # once (the first poll past the entry time it can resolve + fill);
        # `entered_today` is the convenience "both initial legs are on" gate the
        # run loop checks. Crucially, once a leg's initial entry is done it is
        # NEVER fresh-entered again - any later re-fill comes ONLY from the
        # momentum re-entry path (_manage_reentry). This keeps the partial-entry
        # retry (one leg failed to fill at open) from accidentally re-opening a
        # leg that has since been stopped out.
        self.ce_initial_done = False
        self.pe_initial_done = False
        self.entered_today = False
        # The opening CE and PE belong to one auditable basket.  Their distinct
        # C/P roles keep the quantity ledgers independent even though the
        # correlation id is shared.  Re-entry correlations are created only
        # after the prior leg has been broker-confirmed flat.
        self._initial_correlation_id = uuid.uuid4().hex[:8].upper()

        # ----- Momentum re-entry state (per leg) ------------------------
        # When a leg is stopped out we (optionally) arm it: keep its LTP
        # subscription alive and watch the SAME strike for a +momentum rebound
        # above the stop-out price. These hold that watch.
        self.ce_awaiting_reentry = False
        self.pe_awaiting_reentry = False
        # Premium at which the leg was last stopped out - the reference the
        # rebound is measured against.
        self.ce_stop_out_price = 0.0
        self.pe_stop_out_price = 0.0
        # How many times each leg has already re-entered today (capped by
        # STRANGLE_MAX_REENTRIES).
        self.ce_reentry_count = 0
        self.pe_reentry_count = 0
        # The exact contract last held on each leg (normalized 7-key dict), so a
        # re-entry re-buys the SAME strike rather than re-deriving OTM1 from a
        # since-moved spot.
        self.ce_last_contract: dict | None = None
        self.pe_last_contract: dict | None = None

        # Telemetry for the end-of-day summary line.
        self.entry_submit_count = 0
        self.exit_count = 0
        self.reentry_count = 0

    # ------------------------------------------------------------------
    # Per-side state accessor (keeps the per-leg helpers readable)
    # ------------------------------------------------------------------
    def _leg_pos(self, side: str) -> PaperPosition:
        if side == "CE":
            return self.ce_pos
        if side == "PE":
            return self.pe_pos
        raise ValueError(f"Unsupported side: {side!r}")

    def _reentry_state(self, side: str):
        """
        Bundled read of one leg's momentum-re-entry state, returned in a fixed
        order: (awaiting, stop_out_price, last_contract, reentry_count). Keeps
        the re-entry helpers readable without a six-line if/else at each call.
        """
        if side == "CE":
            return (self.ce_awaiting_reentry, self.ce_stop_out_price,
                    self.ce_last_contract, self.ce_reentry_count)
        if side == "PE":
            return (self.pe_awaiting_reentry, self.pe_stop_out_price,
                    self.pe_last_contract, self.pe_reentry_count)
        raise ValueError(f"Unsupported side: {side!r}")

    # ------------------------------------------------------------------
    # Risk / lifecycle overrides (we use ce_pos + pe_pos, not self.pos)
    # ------------------------------------------------------------------
    def _paper_positions_active(self) -> bool:
        """Return whether either long-strangle leg remains open."""

        return self.ce_pos.active or self.pe_pos.active

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Both strangle legs; `self.pos` is never used by this worker."""

        return tuple(
            (slot, position)
            for slot, position in (("ce_pos", self.ce_pos), ("pe_pos", self.pe_pos))
            if position.active
        )

    def _flatten_additional_positions(self, reason: str) -> None:
        """Drop momentum-watch subscriptions after shutdown is requested."""

        self._unsubscribe_armed_legs()

    def _get_open_position_pnl(self) -> float:
        """
        Live mark-to-market PnL summed across both legs.

        Both legs are BUY options, so each leg's PnL is simply
        (live - entry) * qty. Inactive legs contribute zero. The base class's
        is_max_loss_breached() calls this to enforce STRANGLE_MAX_LOSS.
        """
        total = 0.0
        for leg_pos in (self.ce_pos, self.pe_pos):
            if not leg_pos.active:
                continue
            live = self._get_option_ltp(
                leg_pos.option_exchange_segment,
                leg_pos.option_security_id,
                fallback=leg_pos.entry_trade_price,
            )
            total += (live - leg_pos.entry_trade_price) * leg_pos.quantity
        return float(total)

    def exit_position(self, reason: str) -> None:
        """
        Close BOTH legs at once. This is the single entry point the base risk /
        time-cutoff handlers call for strategy-wide events (max-loss breach,
        15:15 cutoff). Per-leg stop-losses call _exit_leg directly so only the
        stopped leg closes.
        """
        if self.ce_pos.active:
            self._exit_leg("CE", reason)
        if self.pe_pos.active:
            self._exit_leg("PE", reason)

    def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
        """Use the shared retrying lifecycle for the basket loss limit."""

        super().handle_max_loss_and_stop(total_pnl, open_pnl)

    def handle_square_off_and_stop(self) -> None:
        """Use the shared retrying lifecycle at the daily cutoff."""

        super().handle_square_off_and_stop()

    def summary_text(self) -> str:
        return (
            f"Entries={self.entry_submit_count} | Re-entries={self.reentry_count} | "
            f"Exits={self.exit_count} | Trades={self.completed_trades} | "
            f"RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # Run loop (no OHLC dependency)
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Main worker loop, every STRANGLE_POLL_SECONDS until stop / shutdown.

        Per iteration, in order:
            1. Risk check    -> max-loss breach -> close everything, exit.
            2. Time cutoff   -> 15:15 reached   -> close everything, exit.
            3. Pre-open wait -> before entry time -> sleep and retry.
            4. Entry         -> at/after entry time, open BOTH legs once.
            5. Manage stops  -> run each open leg's stop-loss / trailing stop.
            6. Manage re-entry -> for each stopped-out, armed leg, re-buy the
               same strike once its premium rebounds past the momentum trigger.

        Wrapped in try/except so one bad poll (e.g. a transient network error)
        cannot kill the worker for the whole day.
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
                            "Before entry time (%02d:%02d). Waiting to open the strangle.",
                            self.trading_start_hour, self.trading_start_minute,
                        )
                        self.preopen_wait_logged = True
                    self.wait_for_next_poll()
                    continue
                self.preopen_wait_logged = False

                # 4. Open both legs once, the first poll at/after entry time.
                if not self.entered_today:
                    self._enter_both_legs()

                # 5. Manage each open leg's stop independently (also harmless
                #    immediately after entry: premium ~= entry, no exit fires).
                self._manage_leg("CE")
                self._manage_leg("PE")

                # 6. Re-buy a stopped-out leg once its premium rebounds past the
                #    momentum trigger (no-op for legs that are flat-and-done or
                #    still in a trade).
                self._manage_reentry("CE")
                self._manage_reentry("PE")
            except Exception as exc:
                self.log.exception("Main loop error: %s", exc)

            self.wait_for_next_poll()

        self.log.info("%s strategy worker exited.", self.strategy_name)

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------
    def _enter_both_legs(self) -> None:
        """
        Open each leg's INITIAL position once. If only one resolves this poll
        (e.g. a transient LTP gap on the other), its `*_initial_done` flag flips
        and the next poll retries ONLY the still-pending leg. A leg whose initial
        entry is already done is never fresh-entered here again, so a leg that
        has since been stopped out is left to the momentum re-entry path rather
        than re-opened by this retry. `entered_today` (= both initial done)
        closes the gate for good.
        """
        spot = self._get_underlying_spot(fallback=0.0)
        if spot <= 0:
            self.log.warning("Strangle entry deferred: NIFTY spot LTP unavailable.")
            return
        if not self.ce_initial_done:
            self.ce_initial_done = self._enter_leg("CE", spot)
        if not self.pe_initial_done:
            self.pe_initial_done = self._enter_leg("PE", spot)
        self.entered_today = self.ce_initial_done and self.pe_initial_done

    def _enter_leg(self, side: str, spot: float) -> bool:
        """
        Resolve the OTM1 strike for `side` from the live spot and BUY it (the
        INITIAL entry). No-op (returns True) if the leg is already open. The
        order placement / bookkeeping is shared with the re-entry path through
        `_buy_leg`.
        """
        if not self._market_data_entries_allowed():
            return False
        leg_pos = self._leg_pos(side)
        if leg_pos.active:
            return True

        try:
            contract = self.contract_resolver.get_otm_option(
                spot, side, otm_steps=STRANGLE_OTM_STEPS
            )
        except Exception as exc:
            self.log.warning(
                "Strangle %s entry skipped: OTM option resolution failed: %s", side, exc
            )
            return False

        return self._buy_leg(side, contract, spot=spot, is_reentry=False)

    def _buy_leg(self, side: str, contract: dict, spot: float, is_reentry: bool) -> bool:
        """
        BUY one option leg from a resolved `contract` dict and record it as a
        paper position. Shared by the initial entry (`_enter_leg`) and the
        momentum re-entry (`_manage_reentry`). Mirrors
        AtmSingleLegStrategyWorker.enter_position for a single BUY leg but writes
        into ce_pos / pe_pos.

        `contract` must carry: security_id, exchange_segment, trading_symbol,
        option_type, strike, expiry_date, lot_size (both `get_otm_option` and the
        stashed `_last_contract` provide these). `is_reentry` only changes the
        log/telemetry wording and bumps the per-leg re-entry counter.
        """
        if not self._market_data_entries_allowed():
            return False
        option_sec_id = int(contract["security_id"])
        option_segment = str(contract["exchange_segment"])
        trading_symbol = str(contract["trading_symbol"])
        option_right = str(contract["option_type"])
        option_strike = float(contract["strike"])
        expiry_date = contract["expiry_date"]
        lot_size = _to_int_safe(contract["lot_size"], 0)

        if not trading_symbol or option_sec_id <= 0:
            self.log.warning("Strangle %s entry skipped: option identifiers missing.", side)
            return False
        if lot_size <= 0:
            self.log.warning(
                "Strangle %s entry skipped: invalid lot size %s for %s.",
                side, lot_size, trading_symbol,
            )
            return False

        # MAT-113: join the feed before pricing, then enter as soon as it quotes.
        option_ltp, mark_is_fresh, feed_key = self._subscribe_then_price(contract)
        if option_ltp <= 0:
            self.log.warning(
                "Strangle %s entry skipped: option LTP unavailable for %s (security_id=%s).",
                side, trading_symbol, option_sec_id,
            )
            self._release_feed_legs(feed_key)
            return False
        if self.live_trading and not mark_is_fresh:
            self.log.error(
                "REFUSING LIVE strangle %s entry because the option mark is stale.",
                side,
            )
            self._release_feed_legs(feed_key)
            return False

        quantity = lot_size * self.lots
        order_id = self._next_paper_order_id("BUY")

        correlation_id = (
            uuid.uuid4().hex[:8].upper()
            if is_reentry
            else self._initial_correlation_id
        )
        entry_leg = {
            "option_type": option_right, "strike": option_strike,
            "expiry": expiry_date, "quantity": quantity, "dhan_symbol": trading_symbol,
            "role": "C" if side == "CE" else "P",
            "correlation_id": correlation_id,
        }
        order_result = self._place_real_leg("BUY", entry_leg, opens_exposure=True)
        live_leg = entry_leg.get("live_leg")
        if not isinstance(live_leg, LiveLegState):
            live_leg = None
        if not self._entry_outcome_allows_position(order_result, live_leg):
            if live_leg is not None and live_leg.exposure_possible:
                self._track_orphan_live_leg(entry_leg)
            return False
        self._untrack_orphan_live_leg(entry_leg)
        quantity = int(entry_leg["quantity"])
        exec_mode = self._exec_mode_tag(order_result)

        # A confirmed zero-fill rejection is the one outcome allowed to become
        # a paper fallback.  Its ledger snapshot is broker-confirmed flat, so it
        # must not make a later paper exit submit a naked SELL.
        position_live_leg = (
            live_leg
            if live_leg is not None and live_leg.entry_complete
            else None
        )
        option_ltp, entry_price_quality = self._accounting_price(
            position_live_leg,
            option_ltp,
            mark_is_fresh=mark_is_fresh,
            phase="ENTRY",
        )

        # Keep the fetcher refreshing this leg's LTP for its whole lifetime. On a
        # re-entry the subscription is already live (kept since the stop-out);
        # re-registering is harmless/idempotent.
        self.store.register_option_subscription(
            OptionSubscription(
                security_id=option_sec_id,
                exchange_segment=option_segment,
                trading_symbol=trading_symbol,
                right=option_right,
                strike=option_strike,
                expiry=expiry_date,
            ),
            owner_id=self._execution_owner_id,
        )

        new_pos = PaperPosition(
            active=True,
            direction=side,
            live_leg=position_live_leg,
            symbol=trading_symbol,
            quantity=quantity,
            entry_order_id=str(order_id),
            entry_trade_price=float(option_ltp),
            entry_price_quality=entry_price_quality,
            entry_timestamp=datetime.now(),
            option_security_id=option_sec_id,
            option_exchange_segment=option_segment,
            option_right=option_right,
            option_strike=option_strike,
            option_expiry=expiry_date,
            option_lot_size=lot_size,
        )
        # Normalized contract snapshot, reused verbatim if this leg is stopped
        # out and later re-entered on the SAME strike.
        normalized = {
            "security_id": option_sec_id,
            "exchange_segment": option_segment,
            "trading_symbol": trading_symbol,
            "option_type": option_right,
            "strike": option_strike,
            "expiry_date": expiry_date,
            "lot_size": lot_size,
        }
        if side == "CE":
            self.ce_pos = new_pos
            self.ce_high_water_premium = float(option_ltp)
            self.ce_last_contract = normalized
            self.ce_awaiting_reentry = False
            if is_reentry:
                self.ce_reentry_count += 1
        else:
            self.pe_pos = new_pos
            self.pe_high_water_premium = float(option_ltp)
            self.pe_last_contract = normalized
            self.pe_awaiting_reentry = False
            if is_reentry:
                self.pe_reentry_count += 1

        self.entry_submit_count += 1
        if is_reentry:
            self.reentry_count += 1
        entry_kind = "RE-ENTRY" if is_reentry else "ENTRY"
        expiry_txt = expiry_date.isoformat() if expiry_date else "NA"
        self.log.info(
            "%s %s | Side=BUY | OptionSymbol=%s | Right=%s | Strike=%.2f | Expiry=%s | "
            "Qty=%s | Spot=%.2f | EntryOptPx=%.2f | PaperRef=%s",
            entry_kind, side, trading_symbol, option_right, option_strike, expiry_txt,
            quantity, spot, option_ltp, order_id,
        )
        self.publish_trade_event({
            "action": "ENTRY",
            "mode": exec_mode,
            "reentry": is_reentry,
            "direction": side,
            "lots": self.lots,
            "lot_size": lot_size,
            "quantity": quantity,
            "spot": spot,
            "expiry": expiry_txt,
            "legs": [{
                "symbol": trading_symbol, "side": "BUY",
                "right": option_right, "strike": option_strike,
                "entry_price": option_ltp,
                "entry_price_quality": entry_price_quality,
            }],
        })
        return True

    # ------------------------------------------------------------------
    # Momentum re-entry (AlgoTest "RE MOMENTUM")
    # ------------------------------------------------------------------
    def _manage_reentry(self, side: str) -> None:
        """
        Re-buy a stopped-out leg once its premium rebounds past the momentum
        trigger. No-op unless the leg is flat, armed (`_awaiting_reentry`), and
        under the re-entry cap.

        Trigger: re-enter when the SAME strike's live premium rises to
        >= stop_out_price * (1 + STRANGLE_REENTRY_MOMENTUM_PCT). The strike is
        re-bought from the stashed `_last_contract`, not re-derived from a
        since-moved spot.
        """
        if not STRANGLE_REENTRY_ENABLED:
            return
        leg_pos = self._leg_pos(side)
        if leg_pos.active:
            return  # Already back in a trade.

        awaiting, stop_out_price, contract, reentry_count = self._reentry_state(side)
        if not awaiting or contract is None or stop_out_price <= 0:
            return
        if reentry_count >= STRANGLE_MAX_REENTRIES:
            return  # Cap reached (defensive; arming already enforces this).

        current = self._get_option_ltp(
            str(contract["exchange_segment"]), int(contract["security_id"]), fallback=0.0
        )
        if current <= 0:
            return  # Bad tick; try again next poll.

        trigger = stop_out_price * (1.0 + STRANGLE_REENTRY_MOMENTUM_PCT)
        if current >= trigger:
            self.log.info(
                "%s momentum re-entry | Current=%.2f >= %.2f (stop=%.2f +%.1f%%) | re-entry %d/%d",
                side, current, trigger, stop_out_price,
                STRANGLE_REENTRY_MOMENTUM_PCT * 100.0,
                reentry_count + 1, STRANGLE_MAX_REENTRIES,
            )
            # Spot is only for the entry log line; the strike comes from contract.
            spot = self._get_underlying_spot(fallback=0.0)
            self._buy_leg(side, contract, spot=spot, is_reentry=True)

    def _unsubscribe_armed_legs(self) -> None:
        """
        Drop LTP subscriptions for legs that are flat but still ARMED for
        momentum re-entry (kept subscribed during the session so we could watch
        for the rebound). Called once during end-of-day shutdown. Active legs
        are unsubscribed by `_exit_leg`; legs that never entered were never
        subscribed.
        """
        for side in ("CE", "PE"):
            leg_pos = self._leg_pos(side)
            awaiting, _, contract, _ = self._reentry_state(side)
            if not leg_pos.active and awaiting and contract is not None:
                self.store.unregister_option_subscription(
                    str(contract["exchange_segment"]),
                    int(contract["security_id"]),
                    owner_id=self._execution_owner_id,
                )

    # ------------------------------------------------------------------
    # Per-leg stop-loss / trailing-stop management
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_trailing_sl(
        entry_premium: float,
        high_water_premium: float,
        sl_pct: float,
        trail_trigger_pct: float,
        trail_step_pct: float,
    ) -> float:
        """
        Effective stop-loss premium for one leg, given its entry price and the
        high-water premium seen so far. Pure function (no I/O) so it is unit
        tested directly.

        The ladder, with entry E, SL% (e.g. 0.05), trigger X% and step Y%:
            gain%  = max(0, (high_water - E) / E * 100)
            steps  = floor(gain% / X)
            SL     = E * (1 - SL%) + steps * (Y/100) * E

        Worked example (E=100, SL%=5%, X=1, Y=1):
            high_water=100 -> steps 0  -> SL 95   (initial 5% stop)
            high_water=105 -> steps 5  -> SL 100  (breakeven)
            high_water=110 -> steps 10 -> SL 105  (locks +5)
        i.e. once in profit the stop trails a constant 5% under the high-water
        mark, stepped in 1% increments.
        """
        if entry_premium <= 0:
            return 0.0
        gain_pct = max(0.0, (high_water_premium - entry_premium) / entry_premium * 100.0)
        steps = math.floor(gain_pct / trail_trigger_pct) if trail_trigger_pct > 0 else 0
        return entry_premium * (1.0 - sl_pct) + steps * (trail_step_pct / 100.0) * entry_premium

    def _manage_leg(self, side: str) -> None:
        """
        Run the stop-loss / trailing-stop check once for one leg. Called every
        poll while the leg is open; exits the leg if its premium has fallen to
        or below the effective (trailed) stop.
        """
        leg_pos = self._leg_pos(side)
        if not leg_pos.active:
            return

        current = self._get_option_ltp(
            leg_pos.option_exchange_segment,
            leg_pos.option_security_id,
            fallback=leg_pos.entry_trade_price,
        )
        if current <= 0:
            return  # Bad tick; try again next poll.

        # Ratchet the per-leg high-water mark upward only.
        if side == "CE":
            self.ce_high_water_premium = max(self.ce_high_water_premium, current)
            high_water = self.ce_high_water_premium
        else:
            self.pe_high_water_premium = max(self.pe_high_water_premium, current)
            high_water = self.pe_high_water_premium

        effective_sl = self._compute_trailing_sl(
            leg_pos.entry_trade_price, high_water,
            STRANGLE_SL_PCT, STRANGLE_TRAIL_TRIGGER_PCT, STRANGLE_TRAIL_STEP_PCT,
        )
        if current <= effective_sl:
            # Label distinguishes the initial stop from a trailed one in logs.
            label = "TRAILING_SL" if high_water > leg_pos.entry_trade_price else "STOP_LOSS"
            self.log.info(
                "%s %s | CurrentPremium=%.2f <= SL=%.2f | Entry=%.2f | HighWater=%.2f",
                side, label, current, effective_sl, leg_pos.entry_trade_price, high_water,
            )
            # Per-leg stop-outs may arm a momentum re-entry; strategy-wide exits
            # (cutoff / max-loss) go through exit_position and never arm.
            self._exit_leg(side, label, allow_reentry=True)

    # ------------------------------------------------------------------
    # Per-leg exit
    # ------------------------------------------------------------------
    def _exit_leg(self, side: str, reason: str, allow_reentry: bool = False) -> None:
        """
        SELL-to-close one leg and book its PnL. Mirrors
        AtmSingleLegStrategyWorker.exit_position for a single BUY leg, but
        operates on ce_pos / pe_pos.

        `allow_reentry` (True only for per-leg stop-outs) decides whether the
        leg is ARMED for a momentum re-entry: if armed (and under the re-entry
        cap), the LTP subscription is KEPT alive and the stop-out price recorded
        so `_manage_reentry` can watch for the rebound; otherwise the leg is
        unsubscribed and left flat for the day.
        """
        leg_pos = self._leg_pos(side)
        if not leg_pos.active:
            return

        closed = leg_pos
        order_id = self._next_paper_order_id("SELL")
        exit_price, exit_mark_is_fresh = self._get_dealable_option_ltp(
            closed.option_exchange_segment,
            closed.option_security_id,
        )
        if exit_price <= 0:
            exit_price = closed.entry_trade_price
            exit_mark_is_fresh = False

        # Real execution -- but ONLY when this leg actually opened a real leg at the
        # broker. A live entry that fell back to paper (rejected order or symbol-master
        # miss) recorded no live leg, so a SELL now would be a naked short of an OTM
        # option we never bought. In that case there is nothing to close at the broker:
        # skip the order and treat the exit as paper so the books flatten normally,
        # exactly like paper mode. Mirrors the single-leg ATM worker's
        # quantity-bearing ``live_leg`` guard.
        had_live_leg = closed.live_leg is not None
        if had_live_leg:
            exit_leg = {
                "option_type": closed.option_right, "strike": closed.option_strike,
                "expiry": closed.option_expiry, "quantity": closed.quantity,
                "dhan_symbol": closed.symbol,
                "live_leg": closed.live_leg,
            }
            order_result = self._place_real_leg(
                "SELL",
                exit_leg,
                opens_exposure=False,
            )
            refreshed_live_leg = exit_leg.get("live_leg")
            if isinstance(refreshed_live_leg, LiveLegState):
                # Keep the newest immutable snapshot on the active position.
                # A later retry therefore uses the ledger's exact remaining
                # quantity rather than the original full contract quantity.
                closed.live_leg = refreshed_live_leg
        else:
            order_result = self._synthetic_order_result(
                closed.quantity,
                OrderStatus.FILLED,
                "No live leg was open, so no broker exit was submitted.",
                broker_state="PAPER",
            )
        exec_mode = self._exec_mode_tag(
            order_result,
            live_legs_open=had_live_leg,
            is_exit=True,
        )

        # A live leg is flat only when the quantity ledger says so.  This covers
        # terminal partials, rejects, response loss, and a later remaining-qty
        # retry; a successful retry may legitimately request less than the
        # position's original quantity.
        broker_confirmed_flat = (
            closed.live_leg is not None
            and closed.live_leg.broker_confirmed_flat
        )
        if had_live_leg and not broker_confirmed_flat:
            self.log.error(
                "LIVE EXIT NOT FLAT | %s %s | OptionSymbol=%s | RequestedQty=%s | "
                "ConfirmedLiveQty=%s | Indeterminate=%s | Reason=%s | leg kept OPEN "
                "for quantity-safe retry/reconciliation.",
                self.strategy_name,
                side,
                closed.symbol,
                closed.quantity,
                closed.live_leg.confirmed_live_quantity if closed.live_leg else "UNKNOWN",
                closed.live_leg.exposure_indeterminate if closed.live_leg else True,
                reason,
            )
            self.publish_trade_event({
                "action": "EXIT_FAILED", "mode": exec_mode, "direction": side, "reason": reason,
                "quantity": closed.quantity,
                "confirmed_live_quantity": (
                    closed.live_leg.confirmed_live_quantity if closed.live_leg else None
                ),
                "legs": [{"symbol": closed.symbol, "side": "SELL",
                          "right": closed.option_right, "strike": closed.option_strike}],
            })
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

        pnl_colored = self._color_pnl_text(pnl)
        expiry_txt = closed.option_expiry.isoformat() if closed.option_expiry is not None else "NA"
        self.log.info(
            "EXIT %s | OptionSymbol=%s | Right=%s | Strike=%.2f | Expiry=%s | Qty=%s | "
            "Reason=%s | EntryOptPx=%.2f | ExitOptPx=%.2f | P&L=%.2f | CumPnL=%.2f | PaperRef=%s",
            side, closed.symbol, closed.option_right, closed.option_strike, expiry_txt,
            closed.quantity, reason, closed.entry_trade_price, exit_price, pnl,
            self.realized_pnl, order_id,
        )
        print(
            f"{datetime.now():%Y-%m-%d %H:%M:%S} | {self.strategy_name} EXIT {side} | "
            f"OptionSymbol={closed.symbol} | Qty={closed.quantity} | Reason={reason} | "
            f"P&L={pnl_colored} | PaperRef={order_id}"
        )

        self.publish_trade_event({
            "action": "EXIT", "mode": exec_mode,
            "exit_order_failed": False,
            "direction": side, "reason": reason,
            "lot_size": closed.option_lot_size, "quantity": closed.quantity,
            "pnl": pnl, "expiry": expiry_txt,
            "legs": [{"symbol": closed.symbol, "side": "SELL",
                      "right": closed.option_right, "strike": closed.option_strike,
                      "entry_price": closed.entry_trade_price,
                      "entry_price_quality": closed.entry_price_quality,
                      "exit_price": exit_price,
                      "exit_price_quality": exit_price_quality}],
        })

        # Decide whether to ARM this leg for a momentum re-entry. Only per-leg
        # stop-outs (allow_reentry=True) arm; strategy-wide exits (cutoff /
        # max-loss) never do. Arming keeps the LTP subscription alive so
        # _manage_reentry can watch the same strike for the rebound.
        _, _, _, prior_reentries = self._reentry_state(side)
        reentry_armed = (
            allow_reentry
            and STRANGLE_REENTRY_ENABLED
            and prior_reentries < STRANGLE_MAX_REENTRIES
        )
        if reentry_armed:
            self.log.info(
                "%s armed for momentum re-entry | stop=%.2f | re-buy when premium >= %.2f "
                "(+%.1f%%) | re-entries so far %d/%d",
                side, exit_price, exit_price * (1.0 + STRANGLE_REENTRY_MOMENTUM_PCT),
                STRANGLE_REENTRY_MOMENTUM_PCT * 100.0, prior_reentries, STRANGLE_MAX_REENTRIES,
            )
        else:
            # No re-entry: stop watching this strike.
            self.store.unregister_option_subscription(
                closed.option_exchange_segment,
                closed.option_security_id,
                owner_id=self._execution_owner_id,
            )

        if side == "CE":
            self.ce_pos = PaperPosition()
            self.ce_high_water_premium = 0.0
            self.ce_awaiting_reentry = reentry_armed
            self.ce_stop_out_price = exit_price if reentry_armed else 0.0
        else:
            self.pe_pos = PaperPosition()
            self.pe_high_water_premium = 0.0
            self.pe_awaiting_reentry = reentry_armed
            self.pe_stop_out_price = exit_price if reentry_armed else 0.0


# =============================================================================
# SIGNAL GENERATOR PORT WORKERS (ATM single-leg; ports from public repos)
# =============================================================================
# The fourteen ported strategies share one identical worker lifecycle: resample
# the shared 1-min OHLC to the strategy's derived timeframe, build the strategy
# frame, evaluate the latest candle, and translate ENTER_LONG / ENTER_SHORT /
# EXIT into ATM CE/PE paper trades. Because they differ only by which logic module
# + config + env prefix they use, we build them from a single factory + table
# instead of fourteen copy-pasted classes. Each is fully namespaced by its own env
# prefix (like Goldmine), so every operational knob is independently tunable.
def _signal_gen_ops(prefix: str) -> dict:
    """
    Build one ported strategy's operational knobs from its env prefix.

    Returns the per-strategy poll cadence, resample timeframe, trading window,
    lot size, and daily max-loss cap. Every key is <PREFIX>_<NAME> in .env (e.g.
    SMA_CROSSOVER_POLL_SECONDS), so each strategy is tuned independently. The
    defaults are identical across all fourteen; only the prefix differs.

    `<PREFIX>_SIZE_MULTIPLIER` scales both size-bearing values here -- the lot
    count and the absolute daily max-loss cap. This single helper serves the 14
    ported strategies (the 13 TradingBot ports plus Regime Adaptive) AND the SL
    Hunting agent, so those 15 workers are scaled by these two lines. Capital
    and the loss PERCENTAGE stay unscaled; only their product carries the
    multiplier, so the cap grows exactly once.
    """
    starting_capital = _env_float(f"{prefix}_STARTING_CAPITAL", 600000.0)
    return {
        "poll_seconds": _env_int(f"{prefix}_POLL_SECONDS", 5),
        "derived_timeframe_minutes": _env_int(f"{prefix}_DERIVED_TIMEFRAME_MINUTES", 5),
        "trading_start_hour": _env_int(f"{prefix}_TRADING_START_HOUR", 9),
        "trading_start_minute": _env_int(f"{prefix}_TRADING_START_MINUTE", 25),
        "square_off_hour": _env_int(f"{prefix}_SQUARE_OFF_HOUR", 15),
        "square_off_minute": _env_int(f"{prefix}_SQUARE_OFF_MINUTE", 15),
        "lots": _scaled_int(prefix, f"{prefix}_LOTS", 1),
        "max_loss": (
            starting_capital
            * _env_float(f"{prefix}_DAILY_MAX_LOSS_PCT", 0.03)
            * _strategy_size_multiplier(prefix)
        ),
        # Bid/ask spread cap. NOT a size knob (it caps a market property, not our
        # exposure), so it reads through plain `_env_float` rather than
        # `_scaled_float`. The in-code default comes from `_DEFAULT_MAX_SPREAD_PCT`
        # so deleting the .env line cannot silently disarm the gate for a strategy
        # that ships with it on.
        "max_spread_pct": _env_float(
            f"{prefix}_MAX_SPREAD_PCT", _DEFAULT_MAX_SPREAD_PCT.get(prefix, 0.0)
        ),
        "min_liquidity_score": _env_float(
            f"{prefix}_MIN_LIQUIDITY_SCORE", _DEFAULT_MIN_LIQUIDITY_SCORE.get(prefix, 0.0)
        ),
    }


def _build_signal_gen_worker_class(
    class_name: str,
    display_name: str,
    logic_module,
    engine_attr: str,
    build_attr: str,
    position_attr: str,
    config,
    env_prefix: str,
):
    """
    Return a concrete AtmSingleLegStrategyWorker subclass for one ported strategy.

    A "worker" is one trading thread. Every poll it does the same four steps via
    the base class: read the shared 1-min candles, build this strategy's frame,
    ask the strategy engine for a decision, and act on it (buy/sell an ATM option).
    All fourteen do those steps identically and differ only by which logic
    module/config/env-prefix they plug in - which is what this factory captures,
    so we avoid fourteen near-identical copy-pasted classes.

    Parameters:
    - class_name / display_name: the worker's Python class name and its log/UI name
      (display_name is what shows on Telegram, e.g. "SMA Crossover").
    - logic_module: the loaded strategy module (e.g. SMA_CROSSOVER_LOGIC).
    - engine_attr / build_attr / position_attr: names of the engine class, the
      indicator-builder function, and the position-context class inside that module.
    - config: the strategy's frozen indicator config object.
    - env_prefix: the .env namespace for this strategy's operational knobs
      (e.g. "SMA_CROSSOVER").
    """
    ops = _signal_gen_ops(env_prefix)

    class _SignalGenWorker(AtmSingleLegStrategyWorker):
        strategy_name = display_name
        timeframe = "1"
        poll_seconds = ops["poll_seconds"]
        lots = ops["lots"]
        max_loss = ops["max_loss"]
        trading_start_hour = ops["trading_start_hour"]
        trading_start_minute = ops["trading_start_minute"]
        square_off_hour = ops["square_off_hour"]
        square_off_minute = ops["square_off_minute"]
        derived_timeframe_minutes = ops["derived_timeframe_minutes"]
        max_spread_pct = ops["max_spread_pct"]
        min_liquidity_score = ops["min_liquidity_score"]

        def __init__(self, store, stop_event, broker):
            super().__init__(store, stop_event, broker)
            self.signal_engine = getattr(logic_module, engine_attr)(config)

        def minimum_strategy_rows(self) -> int:
            # Each engine reports its own warm-up requirement.
            return self.signal_engine.minimum_history_bars()

        def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
            ohlc_n = resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)
            return getattr(logic_module, build_attr)(ohlc_n, config)

        def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
            # If we already hold a position, tell the engine about it so it only
            # checks EXIT rules (it will not open a second, overlapping trade).
            position_ctx = None
            if self.pos.active:
                position_ctx = getattr(logic_module, position_attr)(
                    direction=self.pos.direction,
                    entry_underlying=self.pos.entry_underlying,
                    stop_underlying=self.pos.stop_underlying,
                    target_underlying=self.pos.target_underlying,
                )

            # Ask the strategy engine what to do with the latest candle.
            decision = self.signal_engine.evaluate_candle(strategy_frame, position=position_ctx)

            # In a trade -> only honour an EXIT and then stop for this candle.
            if self.pos.active:
                if decision.action == "EXIT":
                    self.exit_position(decision.exit_reason or "SIGNAL_EXIT")
                return

            # Flat -> a LONG buys an ATM CE, a SHORT buys an ATM PE (see enter_position).
            if decision.action in ("ENTER_LONG", "ENTER_SHORT"):
                # Log WHY before acting. For most ports `reason` is a short rule
                # name, but for the Regime Adaptive router it also names the
                # branch that fired ("BREAKOUT_long" / "MEANREV_short"), which is
                # otherwise invisible: the entry line below records the option and
                # the levels, never which rule chose them. Without this you cannot
                # confirm from a session log that the router actually switched
                # branch as ADX crossed -- the one thing its porting notes ask you
                # to verify in paper.
                self.log.info(
                    "SIGNAL %s | %s | reason=%s | entry=%.2f stop=%.2f target=%.2f%s",
                    decision.action,
                    self.strategy_name,
                    getattr(decision, "reason", "") or "-",
                    _safe_float(decision.entry_underlying, 0.0),
                    _safe_float(decision.stop_underlying, 0.0),
                    _safe_float(getattr(decision, "target_underlying", 0.0), 0.0),
                    f" | {decision.debug}" if getattr(decision, "debug", None) else "",
                )
            if decision.action == "ENTER_LONG":
                self.enter_position(
                    "LONG",
                    decision.entry_underlying,
                    decision.stop_underlying,
                    target_underlying=decision.target_underlying,
                )
            elif decision.action == "ENTER_SHORT":
                self.enter_position(
                    "SHORT",
                    decision.entry_underlying,
                    decision.stop_underlying,
                    target_underlying=decision.target_underlying,
                )

    _SignalGenWorker.__name__ = class_name
    _SignalGenWorker.__qualname__ = class_name
    return _SignalGenWorker


# (class name, display/log name, logic module, engine attr, build attr,
#  position attr, config, env prefix)
_SIGNAL_GEN_WORKER_SPECS = [
    ("SMACrossoverWorker", "SMA Crossover", SMA_CROSSOVER_LOGIC,
     "SMACrossoverSignalEngine", "build_sma_crossover_with_indicators",
     "SMACrossoverPositionContext", SMA_CROSSOVER_CONFIG, "SMA_CROSSOVER"),
    ("BollingerBandsWorker", "Bollinger Bands", BOLLINGER_BANDS_LOGIC,
     "BollingerBandsSignalEngine", "build_bollinger_bands_with_indicators",
     "BollingerBandsPositionContext", BOLLINGER_BANDS_CONFIG, "BOLLINGER_BANDS"),
    ("KeltnerSqueezeWorker", "Keltner Squeeze", KELTNER_SQUEEZE_LOGIC,
     "KeltnerSqueezeSignalEngine", "build_keltner_squeeze_with_indicators",
     "KeltnerSqueezePositionContext", KELTNER_SQUEEZE_CONFIG, "KELTNER_SQUEEZE"),
    ("MeanReversionZscoreWorker", "Mean Reversion Zscore", MEAN_REVERSION_ZSCORE_LOGIC,
     "MeanReversionZscoreSignalEngine", "build_mean_reversion_zscore_with_indicators",
     "MeanReversionZscorePositionContext", MEAN_REVERSION_ZSCORE_CONFIG, "MEAN_REVERSION_ZSCORE"),
    ("MLEnsembleWorker", "ML Ensemble", ML_ENSEMBLE_LOGIC,
     "MLEnsembleSignalEngine", "build_ml_ensemble_with_indicators",
     "MLEnsemblePositionContext", ML_ENSEMBLE_CONFIG, "ML_ENSEMBLE"),
    ("MultiTimeframeWorker", "Multi Timeframe", MULTI_TIMEFRAME_LOGIC,
     "MultiTimeframeSignalEngine", "build_multi_timeframe_with_indicators",
     "MultiTimeframePositionContext", MULTI_TIMEFRAME_CONFIG, "MULTI_TIMEFRAME"),
    ("OpeningRangeBreakoutWorker", "Opening Range Breakout", OPENING_RANGE_BREAKOUT_LOGIC,
     "OpeningRangeBreakoutSignalEngine", "build_opening_range_breakout_with_indicators",
     "OpeningRangeBreakoutPositionContext", OPENING_RANGE_BREAKOUT_CONFIG, "OPENING_RANGE_BREAKOUT"),
    ("ParabolicSARWorker", "Parabolic SAR", PARABOLIC_SAR_LOGIC,
     "ParabolicSARSignalEngine", "build_parabolic_sar_with_indicators",
     "ParabolicSARPositionContext", PARABOLIC_SAR_CONFIG, "PARABOLIC_SAR"),
    ("RSIDivergenceWorker", "RSI Divergence", RSI_DIVERGENCE_LOGIC,
     "RSIDivergenceSignalEngine", "build_rsi_divergence_with_indicators",
     "RSIDivergencePositionContext", RSI_DIVERGENCE_CONFIG, "RSI_DIVERGENCE"),
    ("RSIReversalWorker", "RSI Reversal", RSI_REVERSAL_LOGIC,
     "RSIReversalSignalEngine", "build_rsi_reversal_with_indicators",
     "RSIReversalPositionContext", RSI_REVERSAL_CONFIG, "RSI_REVERSAL"),
    ("StochasticOscillatorWorker", "Stochastic Oscillator", STOCHASTIC_LOGIC,
     "StochasticOscillatorSignalEngine", "build_stochastic_oscillator_with_indicators",
     "StochasticOscillatorPositionContext", STOCHASTIC_CONFIG, "STOCHASTIC"),
    ("SupertrendPortWorker", "Supertrend", SUPERTREND_PORT_LOGIC,
     "SupertrendSignalEngine", "build_supertrend_with_indicators",
     "SupertrendPositionContext", SUPERTREND_PORT_CONFIG, "SUPERTREND_PORT"),
    ("VolatilityBreakoutWorker", "Volatility Breakout", VOLATILITY_BREAKOUT_LOGIC,
     "VolatilityBreakoutSignalEngine", "build_volatility_breakout_with_indicators",
     "VolatilityBreakoutPositionContext", VOLATILITY_BREAKOUT_CONFIG, "VOLATILITY_BREAKOUT"),
    ("RegimeAdaptiveWorker", "Regime Adaptive", REGIME_ADAPTIVE_LOGIC,
     "RegimeAdaptiveSignalEngine", "build_regime_adaptive_with_indicators",
     "RegimeAdaptivePositionContext", REGIME_ADAPTIVE_CONFIG, "REGIME_ADAPTIVE"),
]

# Concrete worker classes, ready to instantiate in main().
SIGNAL_GEN_WORKERS = [_build_signal_gen_worker_class(*spec) for spec in _SIGNAL_GEN_WORKER_SPECS]


# Links each strategy to the prefix used for ITS .env settings.
#
# Each strategy's knobs in .env share a prefix, e.g. Renko uses RENKO_LOTS,
# RENKO_MAX_LOSS, and (the one that matters here) RENKO_LIVE_TRADING. This dict
# answers "given a running worker, which prefix do I look up?" so we can find the
# right <PREFIX>_LIVE_TRADING flag for it. Key = the worker's strategy_name.
#
# The first 11 entries are typed out by hand (their strategy_name is set on the
# class); the 14 ported strategies are added automatically from their build
# specs (spec[1] is the name, spec[7] is the prefix) so the two lists can never
# drift out of sync.
STRATEGY_ENV_PREFIX = {
    "Renko": "RENKO",
    "EMA": "EMA",
    "HeikinAshi": "HEIKIN",
    "ProfitShooter": "PROFIT_SHOOTER",
    "Goldmine": "GOLDMINE",
    "MoneyMachine": "MONEY_MACHINE",
    "OpeningStrike": "OPENING_STRIKE",
    "CPR": "CPR",
    "CPRAlgo3": "CPR_ALGO3",
    "CPRAlgo4": "CPR_ALGO4",
    "CPR AI": "CPR_AI",
    "SupertrendBullish": "BULLISH",
    "DonchianBearish": "BEARISH",
    "Delta20Hedged": "DELTA20",
    "LongStrangle": "STRANGLE",
    **{spec[1]: spec[7] for spec in _SIGNAL_GEN_WORKER_SPECS},
}


# -----------------------------------------------------------------------------
# SL Hunting AI Agent worker (optional, LLM brain)
# -----------------------------------------------------------------------------
# Unlike the deterministic ATM workers above, this one asks a Claude agent for a
# decision once per completed N-min bar. The agent ACTS by calling its single
# env-selected order tool, which routes through a MasterWorkerExecutor back into
# this worker's own safe enter_position / exit_position -- so paper-vs-live, the
# broker choice (LIVE_BROKER), max-loss, square-off and Telegram all behave
# exactly like every other strategy. Defined only when the optional agent loaded;
# otherwise SLHuntingAIWorker stays None and main() simply skips it.
SLHuntingAIWorker: Any = None
if SL_HUNTING_AVAILABLE:
    _sl_hunting_ops = _signal_gen_ops("SL_HUNTING")
    # Dynamic position sizing: the NIFTY leg never exceeds the configured risk
    # budget. The agent does NOT choose lots; the runner floors affordable lots
    # from the agent's underlying stop distance and caps them at MAX_LOTS.
    # Both scale with SL_HUNTING_SIZE_MULTIPLIER. NOTE: the BankNIFTY mirror
    # below already roughly DOUBLES the basket's rupee risk beyond this budget,
    # so a multiplier of M leaves the basket at roughly 2*M times the single-leg
    # budget. The daily max-loss kill-switch (also scaled) still caps the day.
    SL_HUNTING_RISK_BUDGET = _scaled_float("SL_HUNTING", "SL_HUNTING_RISK_BUDGET", 2500.0)
    SL_HUNTING_MAX_LOTS = _scaled_int("SL_HUNTING", "SL_HUNTING_MAX_LOTS", 5)
    # BankNIFTY mirror (Intraday Hunter style): every NIFTY entry is mirrored
    # with the SAME lot count on the BankNIFTY ATM option of the CURRENT
    # BankNIFTY monthly expiry (rolling forward inside its final week -- see
    # the knob below), entered and exited together as ONE basket. The mirror is
    # mechanical -- the agent does not choose it -- and NOTE: it roughly doubles
    # the basket's rupee risk beyond SL_HUNTING_RISK_BUDGET (operator-accepted;
    # the daily max-loss kill-switch still caps the day). Fail-soft: any mirror
    # problem only skips the mirror, never the NIFTY leg.
    SL_HUNTING_BNF_MIRROR = _env_bool("SL_HUNTING_BNF_MIRROR", True)
    # Mirror expiry rule (BNF-001 + BNF-002): BankNIFTY lists only MONTHLY
    # series, so the ATM family's "next-next" rule would put an intraday mirror
    # in the SECOND month out. The mirror therefore ALWAYS trades the NEAREST
    # monthly expiry and NEVER rolls to the next month -- Kotak rejects MIS
    # (intraday) orders on next-month contracts, which silently killed the live
    # mirror leg over and over (operator finding, 2026-07-23).
    #
    # Expiry week is instead handled on the STRIKE axis: once fewer than
    # ..._ROLLOVER_DAYS remain to that nearest expiry, the mirror buys a
    # ..._NEAR_EXPIRY_ITM_STEPS-deep IN-THE-MONEY strike instead of the ATM one.
    # A deep-ITM contract is mostly intrinsic value, so it tracks BankNIFTY
    # closely instead of bleeding the near-expiry ATM time premium.
    #
    # NOTE the retained key name: "_ROLLOVER_DAYS" no longer rolls anything, it
    # is purely the days-to-expiry threshold at which the mirror switches to ITM
    # strikes. The name is kept so existing .env files keep working.
    SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS = _env_int("SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS", 7)
    SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS = _env_int(
        "SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS", 4
    )
    # Post-exit re-entry cooldown (SLH-005). Once a close leaves the WHOLE
    # NIFTY/BankNIFTY basket flat, the agent's order tool REFUSES a new entry
    # for this many minutes. A lone or partly closed leg does not start it.
    # The prompt already carries
    # a judgement-based POST-EXIT RE-ENTRY GATE, but the live journal showed the
    # agent talking past it twice (23 and 27 Jul 2026) by relabelling the same
    # price structure as a fresh setup -- so the time arm is enforced in code,
    # where it cannot be reasoned away.
    #
    # Why 5 and not the prompt's older "~15 bars": replaying both journals, a
    # 5-minute floor blocks exactly the losing snap-backs while a 15-minute one
    # would ALSO have blocked 27 Jul's +Rs.18,858 winner (entered 12.4 min after
    # the prior exit). 5 also matches POST_EXIT_COOLDOWN_MINUTES, the same guard
    # the hedged-puts worker has always used. Set 0 to disable.
    SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES = _env_int(
        "SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES", 5
    )
    # Closing-basis stop (SLH-027, operator 2026-10-22). The NIFTY stop exits only
    # when a COMPLETED strategy-timeframe candle (1-min by default) closes beyond
    # it, not when a wick pokes through -- whipsaw had been taking stops that the
    # candle then closed back above. An intrabar BACKSTOP at
    # SL_HUNTING_STOP_BACKSTOP_MULTIPLE x the stop's distance from the entry still
    # exits at once, so one fast candle costs at most about that multiple of the
    # risk the lots were sized on (1.5x by default; the daily max-loss and the
    # 15:15 square-off are unchanged). The target still fires on a touch.
    # Set SL_HUNTING_STOP_ON_CLOSE=false to restore the plain intrabar stop.
    # A backstop multiple outside 1-3 falls back to 1.5 here (paper) and blocks
    # live trading in `_live_config_errors`.
    SL_HUNTING_STOP_ON_CLOSE = _env_bool("SL_HUNTING_STOP_ON_CLOSE", True)
    SL_HUNTING_STOP_BACKSTOP_MULTIPLE = _env_float("SL_HUNTING_STOP_BACKSTOP_MULTIPLE", 1.5)
    if not (
        math.isfinite(SL_HUNTING_STOP_BACKSTOP_MULTIPLE)
        and 1.0 <= SL_HUNTING_STOP_BACKSTOP_MULTIPLE <= 3.0
    ):
        SL_HUNTING_STOP_BACKSTOP_MULTIPLE = 1.5
    # Trade journal (v3): record each trade's entry context + exit outcome to a
    # gitignored JSONL the reflection coach reads. Best-effort; never blocks trading.
    SL_HUNTING_JOURNAL_ENABLED = _env_bool("SL_HUNTING_JOURNAL_ENABLED", True)
    SL_HUNTING_JOURNAL_PATH = _env_str(
        "SL_HUNTING_JOURNAL_PATH", str(ROOT_DIR / "Backtest Outputs" / "sl_hunting_journal.jsonl")
    )
    # Decision log: record EVERY agent decision (HOLD included) to a SEPARATE gitignored
    # JSONL so the operator can review what the agent decided each bar. Kept apart from
    # the trade journal above so the coach's win/loss stats aren't diluted by no-trade
    # bars. Best-effort; never blocks trading.
    SL_HUNTING_DECISIONS_ENABLED = _env_bool("SL_HUNTING_DECISIONS_ENABLED", True)
    SL_HUNTING_DECISIONS_PATH = _env_str(
        "SL_HUNTING_DECISIONS_PATH", str(ROOT_DIR / "Backtest Outputs" / "sl_hunting_decisions.jsonl")
    )
    # Learned lessons (v3): inject APPROVED lessons into the agent's prompt ONLY when
    # explicitly enabled (default OFF) -- human-gated + paper-first. The live store
    # lives in the agent folder so it ships with the strategy.
    SL_HUNTING_LESSONS_ENABLED = _env_bool("SL_HUNTING_LESSONS_ENABLED", False)
    SL_HUNTING_LESSONS_PATH = _env_str("SL_HUNTING_LESSONS_PATH", str(SL_HUNTING_DIR / "lessons.json"))
    # Pre-open analyst note (SLH-006): a DATED, third-party read of today's session
    # that the operator writes before the open. ADVISORY ONLY -- it never satisfies
    # pattern+confirmation and never overrides a RISK rule (the injected block says
    # so in its own text). The note declares the trading day it is for and is
    # SILENTLY IGNORED unless that date is today, so a stale note can never steer a
    # later session. Off by default, like lessons.
    SL_HUNTING_PREMARKET_NOTE_ENABLED = _env_bool("SL_HUNTING_PREMARKET_NOTE_ENABLED", False)
    SL_HUNTING_PREMARKET_NOTE_PATH = _env_str(
        "SL_HUNTING_PREMARKET_NOTE_PATH", str(SL_HUNTING_DIR / "premarket_note.json")
    )
    SL_HUNTING_PREMARKET_MODULE = load_module(
        "sl_hunting_premarket", SL_HUNTING_DIR / "sl_hunting_premarket.py"
    )

    # Deliberate conditional definition: the sentinel above is the disabled
    # case and main() tests `is not None` before using it. Redefining a name
    # this way is the standard optional-feature shape and cannot be expressed
    # to the checker any other way without restructuring the whole block.
    class SLHuntingAIWorker(AtmSingleLegStrategyWorker):  # type: ignore[no-redef]
        """ATM single-leg worker whose entries/exits come from the SL Hunting agent."""

        strategy_name = "SL Hunting AI"
        timeframe = "1"
        poll_seconds = _sl_hunting_ops["poll_seconds"]
        lots = _sl_hunting_ops["lots"]
        max_loss = _sl_hunting_ops["max_loss"]
        trading_start_hour = _sl_hunting_ops["trading_start_hour"]
        trading_start_minute = _sl_hunting_ops["trading_start_minute"]
        square_off_hour = _sl_hunting_ops["square_off_hour"]
        square_off_minute = _sl_hunting_ops["square_off_minute"]
        # SL Hunting runs on the 1-MINUTE timeframe by design (the method's "daily trades"
        # are 1-min; 5-min is only the opening-setup nuance), so override the shared
        # 5-min default. NOTE: the agent makes one LLM/subscription call PER completed bar,
        # so 1-min is ~5x the calls/usage of 5-min — raise this if usage/cost is a concern.
        derived_timeframe_minutes = _env_int("SL_HUNTING_DERIVED_TIMEFRAME_MINUTES", 1)
        # Stop opening NEW positions at/after this time (default 10:30), mirroring the
        # manual no-fresh-entry cutoff. This does NOT square off open
        # positions -- only the existing square_off_* gate (15:15) force-closes; exits
        # (stop/target, AI exit, max-loss) keep working. See process_strategy_frame.
        no_new_entry_hour = _env_int("SL_HUNTING_NO_NEW_ENTRY_HOUR", 10)
        no_new_entry_minute = _env_int("SL_HUNTING_NO_NEW_ENTRY_MINUTE", 30)

        def __init__(self, store, stop_event, broker):
            super().__init__(store, stop_event, broker)
            # Agent actions and mechanical liquidation share this lock. The
            # tool context rechecks its generation/deadline while holding it,
            # so square-off cannot race a late agent entry.
            self._agent_action_lock = threading.RLock()
            # Optional learned-lessons block (loaded ONCE at construction so the prompt
            # prefix stays stable per session — preserves prompt caching). Gated + off
            # by default; only APPROVED lessons are in the live store.
            lessons_block = ""
            if SL_HUNTING_LESSONS_ENABLED:
                try:
                    lessons_block = SL_HUNTING_LESSONS_MODULE.format_lessons(
                        SL_HUNTING_LESSONS_MODULE.load_lessons(SL_HUNTING_LESSONS_PATH)
                    )
                    if lessons_block:
                        self.log.info("SL Hunting: injected %d learned lesson chars.", len(lessons_block))
                except Exception as exc:  # noqa: BLE001 - lessons are advisory, never fatal
                    self.log.warning("SL Hunting lessons load failed: %s", exc)
            # Optional PRE-OPEN ANALYST NOTE for TODAY (SLH-006). Loaded once here for
            # the same prompt-caching reason. The IST date is passed in explicitly so
            # the note's own `for_date` decides whether it applies -- a note left over
            # from a previous session renders to "" and is never injected.
            premarket_block = ""
            if SL_HUNTING_PREMARKET_NOTE_ENABLED:
                try:
                    premarket_block = SL_HUNTING_PREMARKET_MODULE.load_premarket_block(
                        SL_HUNTING_PREMARKET_NOTE_PATH, _ist_now().date()
                    )
                    if premarket_block:
                        self.log.info(
                            "SL Hunting: injected %d pre-open note chars for %s (ADVISORY).",
                            len(premarket_block),
                            _ist_now().date().isoformat(),
                        )
                    else:
                        self.log.info(
                            "SL Hunting: no pre-open note applies today (absent, malformed, "
                            "or dated for another session)."
                        )
                except Exception as exc:  # noqa: BLE001 - the note is advisory, never fatal
                    self.log.warning("SL Hunting pre-open note load failed: %s", exc)
            self.agent = SL_HUNTING_AGENT_MODULE.SLHuntingAgent(
                model=_env_str("SL_HUNTING_MODEL", "claude-opus-4-8"),
                fast_mode=_env_bool("SL_HUNTING_FAST_MODE", False),
                indicator_config=SL_HUNTING_INDICATOR_CONFIG,
                lessons_block=lessons_block,
                premarket_block=premarket_block,
                # Bound the off-loop SDK call to 5-120 seconds (default 90).
                # Mechanical stop/target, max-loss and square-off keep polling
                # independently while this inference is running.
                sdk_timeout_seconds=_env_float("SL_HUNTING_SDK_TIMEOUT_SECONDS", 90.0),
                # SLH-013: WARN when one decision takes this long. Latency is the
                # real ceiling on prompt growth -- past the deadline a bar is held
                # with no decision at all -- so creep needs to be visible daily.
                slow_decision_warn_seconds=_env_float(
                    "SL_HUNTING_SLOW_DECISION_WARN_SECONDS", 60.0
                ),
            )
            # The order tool routes through this executor into our own safe methods.
            self._executor = SL_HUNTING_EXECUTOR_MODULE.MasterWorkerExecutor(self)
            self._agent_inference_lock = threading.Lock()
            self._agent_inference_thread = None
            self._agent_inference_result = None
            self._agent_generation = 0
            # Throttle: consult the LLM only once per NEW completed bar (not per poll).
            self._last_decision_bar = None
            # Optional BankNIFTY cross-confirmation, fetched per bar via self.broker
            # exactly like CPR Algo 3 fetches its observation legs.
            self._use_bnf = _env_bool("SL_HUNTING_USE_BNF", True)
            # v6e: earlier sessions' NIFTY 3:15 levels for the up-run count, from ONE
            # longer fetch per session (the shared frame is only INTRADAY_LOOKBACK_DAYS
            # long, which hides the fourth rise in a holiday week). Only the levels
            # reach the agent, never the bars, so no other strategy or tool changes.
            self._up_run_lookback_days = max(
                INTRADAY_LOOKBACK_DAYS, _env_int("SL_HUNTING_UP_RUN_LOOKBACK_DAYS", 10)
            )
            self._up_run_history: list[tuple[Any, float]] | None = None
            self._up_run_history_date: Any = None
            self._up_run_history_retry_at = 0.0
            # Trade journal (v3): open a row on entry here, close it in after_exit
            # (the universal post-close hook, so EVERY exit path is captured).
            self._journal: Any = (
                SL_HUNTING_JOURNAL_MODULE.TradeJournal(SL_HUNTING_JOURNAL_PATH)
                if SL_HUNTING_JOURNAL_ENABLED else None
            )
            self._open_trade_id = None
            self._entry_realized_pnl = 0.0
            self._journal_pnl_evidence_eligible = True
            # When the NIFTY leg is cut alone (exit_leg=NIFTY) but the mirror survives,
            # we DEFER the journal close so option_pnl captures BOTH legs. This holds the
            # NIFTY-leg exit context until the mirror finally closes (BNF exit / square-off
            # / max-loss), at which point the row is finalized with basket P&L.
            self._pending_journal_exit = None
            # SLH-021: a trade the in-flight pass opened AND that already closed
            # (a stop hit seconds after the fill). after_exit has no row to close
            # yet, so it parks what the row needs here, and the harvest in
            # _consume_agent_decision writes it from the pass's own decision.
            self._closed_inside_pass: dict[str, Any] | None = None
            # Separate per-bar decision log (HOLD included); None disables it.
            self._decisions_path = (
                SL_HUNTING_DECISIONS_PATH if SL_HUNTING_DECISIONS_ENABLED else None
            )
            # BankNIFTY mirror leg (Intraday Hunter style). A second resolver
            # against the SAME instrument master, pointed at BANKNIFTY; the
            # mirror position uses the same PaperPosition bookkeeping as the
            # main leg but is owned entirely by this worker (the base class
            # never sees it).
            self._mirror_enabled = SL_HUNTING_BNF_MIRROR
            self._bnf_resolver = (
                OptionsContractResolver(
                    underlying="BANKNIFTY",
                    instrument_master_glob=INSTRUMENT_MASTER_GLOB,
                    log=self.log,
                )
                if self._mirror_enabled else None
            )
            self._mirror_pos = PaperPosition()
            # When True, the next after_exit() will NOT close the mirror -- set only by
            # exit_nifty_leg_only() so the agent can cut the NIFTY leg alone on
            # premise-invalidation while the BankNIFTY mirror keeps running. Every other
            # exit path (SL/target, max-loss, square-off, EXIT BOTH) leaves it False, so
            # the mirror stays tied for hard risk exactly as before.
            self._suppress_mirror_close = False
            # The cooldown belongs to a complete SL Hunting trade, not either
            # individual basket leg. A successful NIFTY entry opens this small
            # state machine; the final confirmed leg close consumes it once.
            self._cooldown_trade_open = False
            self._post_exit_cooldown_deadline_monotonic: float | None = None
            # SLH-027: the stop fires on a completed candle's close, so the worker
            # must know which candles closed AFTER the entry -- one that finished
            # before the fill says nothing about this trade. Stamped (naive IST,
            # like the candles) when an entry succeeds; None (e.g. a resumed
            # position) lets any completed candle count, the conservative side.
            self._stop_on_close = SL_HUNTING_STOP_ON_CLOSE
            self._stop_backstop_multiple = SL_HUNTING_STOP_BACKSTOP_MULTIPLE
            self._stop_clock_from: datetime | None = None
            # SLH-020: the last COMPLETE trade this session (whole basket flat),
            # stated to the model while it is flat and on a same-side re-entry
            # after a win. Informational only -- nothing reads it to refuse an
            # order. Filled at the one transition every close path goes through.
            self._trade_direction = ""
            self._trade_realized_before = 0.0
            self._last_closed_trade: dict[str, Any] | None = None
            # Latest BankNIFTY close seen this session (refreshed each decision
            # bar from the same fetch that feeds cross-confirmation); used to
            # pick the mirror's ATM strike.
            self._last_bnf_close = 0.0

        def _journal_open_row(
            self, decision, nifty_df, bnf_df, *, parked: dict[str, Any] | None = None
        ) -> None:
            """Open a journal row for a trade the agent just entered (best-effort).

            ``parked`` (SLH-021) is a trade that already CLOSED inside its own
            pass: its levels, entry order and P&L basis come from what after_exit
            parked, because the live position is flat by now.
            """
            pos = self.pos if parked is None else parked["position"]
            try:
                lot_size = max(int(getattr(pos, "option_lot_size", 0)), 1)
                # If the SDK call timed out (or its final JSON failed to parse) AFTER the
                # order tool already fired this ENTER, `decision` is the fail-soft
                # placeholder ("agent_error"/"Agent call timed out; holding."). Recover the
                # model's real rationale from the order tool payload the executor captured.
                order_payload = (
                    getattr(self._executor, "last_entry_order", None)
                    if parked is None else parked["entry_order"]
                )
                setup, confidence, reasoning = SL_HUNTING_JOURNAL_MODULE.resolve_entry_narrative(
                    decision, order_payload)
                entry = SL_HUNTING_JOURNAL_MODULE.make_entry_record(
                    direction=getattr(pos, "direction", ""),
                    setup=setup, confidence=confidence,
                    reasoning=reasoning,
                    stop=float(getattr(pos, "stop_underlying", 0.0)),
                    target=float(getattr(pos, "target_underlying", 0.0)),
                    entry_underlying=float(getattr(pos, "entry_underlying", 0.0)),
                    lots=int(getattr(pos, "quantity", 0)) // lot_size,
                    nifty_df=nifty_df, bnf_df=bnf_df,
                    entry_price_quality=str(
                        getattr(pos, "entry_price_quality", PRICE_QUALITY_UNKNOWN)
                    ),
                )
                entry_qualities = [pos.entry_price_quality]
                if parked is None:
                    if self._mirror_pos.active:
                        entry_qualities.append(self._mirror_pos.entry_price_quality)
                elif parked["mirror_entry_quality"] is not None:
                    entry_qualities.append(parked["mirror_entry_quality"])
                self._journal_pnl_evidence_eligible = all(
                    quality in COACH_ELIGIBLE_PRICE_QUALITIES
                    for quality in entry_qualities
                )
                self._open_trade_id = self._journal.open_trade(entry)
                self._entry_realized_pnl = (
                    self.realized_pnl if parked is None else parked["realized_before"]
                )
            except Exception as exc:  # noqa: BLE001 - journaling must never disturb trading
                self.log.warning("SL Hunting journal open failed: %s", exc)
            finally:
                # Consume the captured ENTER payload either way so it can never leak into
                # a later bar's journal row. A parked trade's payload was consumed when
                # it was parked.
                if parked is None and getattr(self, "_executor", None) is not None:
                    self._executor.last_entry_order = None

        def _journal_closed_inside_pass(self, decision, nifty_df, bnf_df, parked) -> None:
            """SLH-021: open AND close the row for a trade that closed inside its pass."""
            self._journal_open_row(decision, nifty_df, bnf_df, parked=parked)
            if self._open_trade_id is None:
                return  # the open failed, and has already been logged
            if parked["mirror_survived"] and self._mirror_pos.active:
                # The NIFTY leg was cut alone and its mirror is still running:
                # close the row when the mirror closes, as the ordinary
                # deferred path does, so option_pnl covers both legs.
                self._pending_journal_exit = parked["static"]
                return
            self._finalize_journal(parked["static"])

        def _entry_expiry(self):
            """SLH-008: trade the CURRENT-WEEK NIFTY contract, not the next-next one.

            Two independent reasons, found together on 2026-07-29:

            1. Instrument. This strategy holds for two to ten minutes. The next-next
               expiry is 7-13 days out — wide spreads, a thin book, and low gamma.
               The method it is distilled from (Intraday Hunter) always trades the
               near/expiring series; every expiry-aware rule in the knowledge base
               was written from that reality, so the agent was reasoning about one
               instrument while holding another.
            2. Live orders. Kotak's RMS allows MIS (intraday) orders ONLY on the
               current weekly or the monthly contract. `get_target_expiry()` lands on
               neither in roughly three weeks out of four, so live entries were
               rejected outright ("MIS ORDERS ALLOWED ONLY IN CURRENT WEEKY AND
               MONTHLY EXPIRY CONTRACT") and silently fell back to paper. This is the
               same failure BNF-002 fixed for the BankNIFTY mirror on 2026-07-23; the
               fix simply was never extended to the NIFTY leg.

            Deliberately NOT mirrored from BNF-002: the near-expiry deep-ITM strike
            shift. That exists because the mirror is mechanical and has no judgement.
            Here the agent decides, and PREMIUM ASYMMETRY in the knowledge base now
            tells it to tighten its booking threshold as ITS OWN contract nears
            expiry — so an expiry-day position is handled by the method, not by
            moving the strike.
            """
            return self.contract_resolver.get_current_week_expiry()

        # --------------------------------------------------------------
        # BankNIFTY mirror leg (Intraday Hunter style)
        # --------------------------------------------------------------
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
            """Open the NIFTY leg as usual, then mechanically mirror it on
            BankNIFTY with the SAME lot count (one basket). The mirror is
            best-effort: any failure logs and skips it, never the NIFTY leg."""
            ok = super().enter_position(
                direction, entry_underlying, stop_underlying, target_underlying,
                trailing_active, pending_trailing_exit,
                option_opening_side=option_opening_side,
                option_contract_direction=option_contract_direction,
                use_current_expiry=use_current_expiry,
            )
            if ok:
                self._cooldown_trade_open = True
                self._stop_clock_from = _ist_now().replace(tzinfo=None)
                # SLH-020: what this trade books is measured from here, on the
                # same realized_pnl basis SLH-019's realised_pnl uses.
                self._trade_direction = str(direction).strip().upper()
                self._trade_realized_before = float(self.realized_pnl)
            mirror_safe = _should_open_bnf_mirror(
                self.live_trading,
                bool(ok and self.pos.live_legs_open),
            )
            if ok and self._mirror_enabled and mirror_safe:
                try:
                    self._open_bnf_mirror(direction)
                except Exception as exc:  # noqa: BLE001 - mirror must never disturb the main leg
                    self.log.warning("BNF mirror entry failed (NIFTY leg unaffected): %s", exc)
            elif ok and self._mirror_enabled and self.live_trading:
                self.log.warning(
                    "BNF mirror skipped: NIFTY entry is paper fallback, not a "
                    "broker-confirmed live fill."
                )
            return ok

        def exit_position(self, reason: str) -> None:
            """Close NIFTY, then evaluate the basket after the base resets it.

            The base worker intentionally calls ``after_exit`` before replacing
            ``self.pos`` with its flat value. Waiting until the base method
            returns keeps the cooldown tied to the real basket-flat transition.
            """
            super().exit_position(reason)
            self._arm_post_exit_cooldown_if_flat()

        def _open_bnf_mirror(self, direction: str) -> None:
            """Buy the BankNIFTY CE/PE at the same lot COUNT as the just-opened
            NIFTY leg, ALWAYS on the NEAREST BankNIFTY monthly expiry.

            Strike rule (BNF-002): normally ATM, but once fewer than
            SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS remain to that expiry the leg
            switches to a deep IN-THE-MONEY strike. The mirror never rolls to
            the next month, because Kotak rejects MIS orders on next-month
            contracts and the live leg simply never fired.
            """
            if self._mirror_pos.active or self._bnf_resolver is None:
                return
            nifty_lot_size = max(int(self.pos.option_lot_size), 1)
            lots = max(int(self.pos.quantity) // nifty_lot_size, 1)

            bnf_spot = float(self._last_bnf_close)
            if bnf_spot <= 0:
                self.log.warning("BNF mirror skipped: no BankNIFTY close seen yet this session.")
                return
            # Explicit expiry at the call site, like every other expiry rule in
            # this file: the nearest monthly, never rolled forward.
            mirror_expiry = self._bnf_resolver.get_nearest_monthly_expiry()
            days_to_expiry = (mirror_expiry - datetime.now().date()).days
            near_expiry = days_to_expiry < SL_HUNTING_BNF_MIRROR_ROLLOVER_DAYS
            if near_expiry:
                # Expiry week: buy intrinsic value instead of decaying premium.
                contract = self._bnf_resolver.get_itm_option(
                    bnf_spot,
                    direction,
                    SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS,
                    expiry_date=mirror_expiry,
                )
                self.log.info(
                    "BNF mirror in expiry week (%s day(s) to %s): using %s-step ITM strike "
                    "instead of ATM (never rolls to next month -- Kotak rejects MIS there).",
                    days_to_expiry,
                    mirror_expiry.isoformat(),
                    SL_HUNTING_BNF_MIRROR_NEAR_EXPIRY_ITM_STEPS,
                )
            else:
                contract = self._bnf_resolver.get_atm_option(
                    bnf_spot, direction, expiry_date=mirror_expiry
                )
            sec_id = int(contract["security_id"])
            segment = str(contract["exchange_segment"])
            symbol = str(contract["trading_symbol"])
            lot_size = _to_int_safe(contract["lot_size"], 0)
            if not symbol or sec_id <= 0 or lot_size <= 0:
                self.log.warning("BNF mirror skipped: unusable contract %r.", symbol)
                return
            # Subscribe BEFORE pricing. The mirror used to ask for a price first and
            # only subscribe on success, so a strike the feed had never carried --
            # or one whose snapshot was evicted when a previous mirror closed -- had
            # no price and no way to get one. On 2026-07-31 that skipped three
            # mirrors, one of them on a strike traded ten minutes earlier.
            mirror_subscription = OptionSubscription(
                security_id=sec_id,
                exchange_segment=segment,
                trading_symbol=symbol,
                right=str(contract["option_type"]),
                strike=float(contract["strike"]),
                expiry=contract["expiry_date"],
            )
            owns_mirror_feed_leg = self.store.register_option_subscription(
                mirror_subscription, owner_id=self._execution_owner_id
            )

            def _release_mirror_feed_leg() -> None:
                """Withdraw a subscription this mirror opened and never used."""
                if owns_mirror_feed_leg:
                    self.store.unregister_option_subscription(
                        segment, sec_id, owner_id=self._execution_owner_id
                    )

            # The NIFTY leg is already open, so a couple of seconds spent waiting for
            # this leg's first tick costs far less than dropping the mirror entirely.
            option_ltp, mark_is_fresh = self._get_dealable_option_ltp(
                segment, sec_id, wait_seconds=MARKET_DATA_LTP_WAIT_SECONDS
            )
            if option_ltp <= 0:
                self.log.warning(
                    "BNF mirror skipped: no LTP for %s (security_id=%s) after waiting %.1fs.",
                    symbol,
                    sec_id,
                    MARKET_DATA_LTP_WAIT_SECONDS,
                )
                _release_mirror_feed_leg()
                return
            if self.live_trading and not mark_is_fresh:
                self.log.error(
                    "BNF mirror skipped: refusing a LIVE entry on a stale option mark."
                )
                _release_mirror_feed_leg()
                return

            quantity = lot_size * lots
            order_id = self._next_paper_order_id("BUY")
            mirror_leg = {
                "option_type": contract["option_type"], "strike": contract["strike"],
                "expiry": contract["expiry_date"], "quantity": quantity,
                "dhan_symbol": symbol, "underlying": "BANKNIFTY",
                "role": "B",
            }
            main_live_leg = self.pos.live_leg
            if main_live_leg is not None:
                # Both orders belong to one auditable basket while retaining a
                # distinct role in the execution ledger and broker order tag.
                mirror_leg["correlation_id"] = main_live_leg.spec.correlation_id
            order_result = self._place_real_leg(
                "BUY",
                mirror_leg,
                opens_exposure=True,
            )
            live_leg = mirror_leg.get("live_leg")
            entry_bookkeeping_allowed = self._entry_outcome_allows_position(
                order_result,
                live_leg,
            )
            recovery_live_leg = (
                live_leg
                if isinstance(live_leg, LiveLegState) and live_leg.exposure_possible
                else None
            )
            if not entry_bookkeeping_allowed and recovery_live_leg is None:
                return
            position_live_leg = (
                live_leg
                if isinstance(live_leg, LiveLegState) and live_leg.entry_complete
                else None
            )
            option_ltp, entry_price_quality = self._accounting_price(
                position_live_leg or recovery_live_leg,
                option_ltp,
                mark_is_fresh=mark_is_fresh,
                phase="ENTRY",
            )
            tracked_quantity = quantity
            if not entry_bookkeeping_allowed:
                # The guard above proves this is a quantity-bearing recovery
                # record, not a paper fallback.
                assert recovery_live_leg is not None
                # UNKNOWN can mean zero *confirmed* units while the whole order
                # may still fill.  MTM/max-loss must use the conservative risk
                # quantity so indeterminate BankNIFTY exposure never looks flat.
                tracked_quantity = recovery_live_leg.risk_quantity
            # Already subscribed above, before this leg was priced; re-registering
            # is a no-op that keeps ownership correct if the call site ever moves.
            self.store.register_option_subscription(
                mirror_subscription, owner_id=self._execution_owner_id
            )
            self._mirror_pos = PaperPosition(
                active=True,
                direction=direction,
                symbol=symbol,
                quantity=tracked_quantity,
                # A terminal zero-fill rejection remains a paper fallback. A
                # confirmed or unresolved live entry keeps the ledger snapshot
                # that every later close attempt must refresh and reassign.
                live_leg=(
                    live_leg
                    if isinstance(live_leg, LiveLegState)
                    and (live_leg.entry_complete or live_leg.exposure_possible)
                    else None
                ),
                entry_order_id=str(order_id), entry_underlying=bnf_spot,
                entry_trade_price=float(option_ltp),
                entry_price_quality=entry_price_quality,
                entry_timestamp=datetime.now(),
                option_security_id=sec_id,
                option_exchange_segment=segment, option_right=str(contract["option_type"]),
                option_strike=float(contract["strike"]), option_expiry=contract["expiry_date"],
                option_lot_size=lot_size,
            )
            if not entry_bookkeeping_allowed:
                # A partial/unknown mirror BUY is not a paper position, but its
                # confirmed quantity must remain reachable by square-off and
                # reconciliation paths. The ledger separately preserves any
                # still-indeterminate remainder.
                assert recovery_live_leg is not None
                self.log.error(
                    "MANUAL ACTION NEEDED | BNF mirror BUY not fully confirmed | "
                    "%s target=%s confirmed=%s risk=%s | mirror state retained for "
                    "broker reconciliation and risk-reducing exit.",
                    symbol,
                    quantity,
                    recovery_live_leg.confirmed_live_quantity,
                    recovery_live_leg.risk_quantity,
                )
                return
            self.log.info(
                "MIRROR ENTRY %s | OptionSymbol=%s | Strike=%.2f | Qty=%s (lots=%s x %s) | "
                "BNFSpot=%.2f | EntryOptPx=%.2f | PaperRef=%s",
                direction, symbol, float(contract["strike"]), quantity, lots, lot_size,
                bnf_spot, option_ltp, order_id,
            )
            self.publish_trade_event({
                "action": "ENTRY", "mode": self._exec_mode_tag(order_result),
                "direction": direction, "lots": lots, "lot_size": lot_size,
                "quantity": quantity, "spot": bnf_spot,
                "expiry": contract["expiry_date"].isoformat() if contract["expiry_date"] else "NA",
                "legs": [{
                    "symbol": symbol, "side": "BUY", "right": str(contract["option_type"]),
                    "strike": float(contract["strike"]), "entry_price": option_ltp,
                    "entry_price_quality": entry_price_quality,
                }],
            })

        def _close_bnf_mirror(self, reason: str) -> None:
            """Sell the mirror leg and fold its P&L into this worker's books.

            Called from `after_exit`, so EVERY main-leg exit path (AI exit,
            stop/target, max-loss, square-off) also closes the basket. For a LIVE
            leg, an unconfirmed sell keeps the mirror record open so neither logs
            nor paper bookkeeping can claim the BankNIFTY exposure is flat."""
            if not self._mirror_pos.active:
                return
            mirror = self._mirror_pos
            exit_ltp, exit_mark_is_fresh = self._get_dealable_option_ltp(
                mirror.option_exchange_segment, mirror.option_security_id
            )
            if exit_ltp <= 0:
                exit_ltp = mirror.entry_trade_price
                exit_mark_is_fresh = False
            # Only close a REAL mirror leg. A live mirror BUY that fell back to
            # paper (rejected / symbol-master miss) opened nothing at the broker,
            # so a SELL now would be a phantom BankNIFTY short. A live position,
            # however, must carry its exact immutable ledger snapshot across every
            # partial/unknown close attempt.
            live_state = mirror.live_leg
            had_live_leg = live_state is not None
            confirmed_before = (
                live_state.confirmed_live_quantity
                if live_state is not None
                else 0
            )
            closing_started_before = bool(live_state is not None and live_state.closing_started)
            if live_state is not None:
                exit_leg = {
                    "option_type": mirror.option_right, "strike": mirror.option_strike,
                    "expiry": mirror.option_expiry,
                    "quantity": live_state.spec.target_quantity,
                    "dhan_symbol": mirror.symbol, "underlying": "BANKNIFTY",
                    "role": "B",
                    "live_leg": live_state,
                }
                order_result = self._place_real_leg(
                    "SELL",
                    exit_leg,
                    opens_exposure=False,
                )
                refreshed_live_leg = exit_leg.get("live_leg")
                if isinstance(refreshed_live_leg, LiveLegState):
                    mirror.live_leg = refreshed_live_leg
                confirmed_after = (
                    mirror.live_leg.confirmed_live_quantity
                    if mirror.live_leg is not None
                    else confirmed_before
                )
                if closing_started_before:
                    closed_quantity = max(0, confirmed_before - confirmed_after)
                else:
                    # Reconciliation can discover additional entry fills just
                    # before the first reducing order is submitted. Compare the
                    # total confirmed entry quantity with what remains live so
                    # those same-call close fills are still booked exactly once.
                    confirmed_entry_quantity = (
                        mirror.live_leg.filled_quantity
                        if mirror.live_leg is not None
                        else confirmed_before
                    )
                    closed_quantity = max(
                        0,
                        confirmed_entry_quantity - confirmed_after,
                    )
                mirror.quantity = (
                    mirror.live_leg.risk_quantity
                    if mirror.live_leg is not None
                    and mirror.live_leg.exposure_possible
                    else confirmed_after
                )
            else:
                order_result = self._synthetic_order_result(
                    mirror.quantity,
                    OrderStatus.FILLED,
                    "No live mirror leg was open, so no broker exit was submitted.",
                    broker_state="PAPER",
                )
                closed_quantity = mirror.quantity

            if had_live_leg and (
                mirror.live_leg is None or not mirror.live_leg.broker_confirmed_flat
            ):
                self.log.error(
                    "MANUAL ACTION NEEDED | BNF mirror SELL not confirmed | %s qty=%s -> a LIVE "
                    "BankNIFTY long may be OPEN at the broker. Mirror record kept OPEN; "
                    "square it off manually if reconciliation cannot confirm it.",
                    mirror.symbol, mirror.quantity,
                )
                self.publish_trade_event({
                    "action": "EXIT_FAILED",
                    "mode": self._exec_mode_tag(order_result, is_exit=True),
                    "direction": mirror.direction,
                    "reason": reason,
                    "quantity": mirror.quantity,
                    "filled_quantity": closed_quantity,
                    "remaining_quantity": mirror.quantity,
                    "legs": [{"symbol": mirror.symbol, "side": "SELL"}],
                })
                return
            if had_live_leg and mirror.live_leg is not None:
                closed_quantity = mirror.live_leg.filled_quantity
                (
                    mirror.entry_trade_price,
                    mirror.entry_price_quality,
                ) = self._accounting_price(
                    mirror.live_leg,
                    mirror.entry_trade_price,
                    mark_is_fresh=(
                        mirror.entry_price_quality
                        == PRICE_QUALITY_PAPER_FRESH_MARK
                    ),
                    phase="ENTRY",
                )
            exit_ltp, exit_price_quality = self._accounting_price(
                mirror.live_leg if had_live_leg else None,
                exit_ltp,
                mark_is_fresh=exit_mark_is_fresh,
                phase="EXIT",
            )
            mirror.exit_price_quality = exit_price_quality
            self._journal_pnl_evidence_eligible = (
                self._journal_pnl_evidence_eligible
                and mirror.entry_price_quality in COACH_ELIGIBLE_PRICE_QUALITIES
                and exit_price_quality in COACH_ELIGIBLE_PRICE_QUALITIES
            )
            # Wait for broker-confirmed flat before booking the live leg. This
            # lets the ledger's cumulative weighted close price account for
            # every partial/retry exactly once.
            pnl = (exit_ltp - mirror.entry_trade_price) * closed_quantity
            self.realized_pnl += pnl
            self.store.unregister_option_subscription(
                mirror.option_exchange_segment,
                mirror.option_security_id,
                owner_id=self._execution_owner_id,
            )
            self.log.info(
                "MIRROR EXIT %s | OptionSymbol=%s | Qty=%s | Reason=%s | EntryOptPx=%.2f | "
                "ExitOptPx=%.2f | P&L=%.2f | CumPnL=%.2f",
                mirror.direction, mirror.symbol, closed_quantity, reason,
                mirror.entry_trade_price, exit_ltp, pnl, self.realized_pnl,
            )
            self.publish_trade_event({
                "action": "EXIT",
                "mode": self._exec_mode_tag(
                    order_result,
                    live_legs_open=had_live_leg,
                    is_exit=True,
                ),
                "direction": mirror.direction, "reason": reason, "pnl": pnl,
                "quantity": closed_quantity,
                "legs": [{
                    "symbol": mirror.symbol, "side": "SELL", "right": mirror.option_right,
                    "strike": mirror.option_strike,
                    "entry_price": mirror.entry_trade_price,
                    "entry_price_quality": mirror.entry_price_quality,
                    "exit_price": exit_ltp,
                    "exit_price_quality": exit_price_quality,
                }],
            })
            self._mirror_pos = PaperPosition()
            self._arm_post_exit_cooldown_if_flat()
            # If the NIFTY leg was cut alone earlier, its journal row was held open so
            # option_pnl would include this mirror leg. Now that the mirror is realized
            # (folded into realized_pnl above), finalize that row with the basket P&L.
            if self._pending_journal_exit is not None:
                self._finalize_journal(self._pending_journal_exit)

        def _get_open_position_pnl(self) -> float:
            """Basket MTM: the NIFTY leg plus the BankNIFTY mirror, so the daily
            max-loss kill-switch and the agent's position_state tool both see the
            whole basket."""
            pnl = super()._get_open_position_pnl()
            if self._mirror_pos.active:
                pnl += self._mirror_leg_pnl()
            return pnl

        def _mirror_leg_pnl(self) -> float:
            """Mark-to-market of the BankNIFTY mirror leg alone (0 when flat)."""
            if not self._mirror_pos.active:
                return 0.0
            live = self._get_option_ltp(
                self._mirror_pos.option_exchange_segment,
                self._mirror_pos.option_security_id,
                fallback=self._mirror_pos.entry_trade_price,
            )
            unit_pnl = live - self._mirror_pos.entry_trade_price
            quantity = self._mirror_pos.quantity
            state = self._mirror_pos.live_leg
            if state is not None and state.exposure_indeterminate and unit_pnl > 0:
                # Possible unconfirmed fills count against us when adverse, but
                # never as phantom profit that could hide a basket max-loss.
                quantity = state.confirmed_live_quantity
            return unit_pnl * quantity

        def nifty_leg_pnl(self) -> float:
            """MTM of the NIFTY leg ALONE (excludes the mirror) for the agent's per-leg read."""
            return super()._get_open_position_pnl()

        def mirror_snapshot(self):
            """The BankNIFTY mirror as its own position for the agent's `position_state`,
            or None when there is no open mirror. Lets the agent judge the mirror's
            premise independently of the NIFTY leg."""
            if not self._mirror_pos.active:
                return None
            return {
                "in_position": True,
                "underlying": "BANKNIFTY",
                "direction": self._mirror_pos.direction,
                "entry": round(float(self._mirror_pos.entry_underlying), 2),
                "strike": round(float(self._mirror_pos.option_strike), 2),
                "unrealized_pnl": round(self._mirror_leg_pnl(), 2),
            }

        def raise_target_underlying(self, new_target: float, reason: str) -> bool:
            """MODIFY_TARGET (operator, 2026-10-21): move the NIFTY leg's mechanical
            target further in the trade's favour. Returns True when it moved.

            The target is enforced by the per-poll `stop_or_target_hit` check in
            `process_strategy_frame` -- no broker order rests there -- so raising it
            is a state change, made under the action lock the mechanical exits also
            hold. The executor validates the new level against price before calling
            this; the hook keeps the raise-only invariant on its own so nothing
            outside it can pull a target in. The BankNIFTY mirror carries no target
            (hard risk closes it with this leg), and the 30-second session-state
            snapshot reads the new level straight from `self.pos`.
            """
            with self._agent_action_lock:
                if not self.pos.active:
                    return False
                old = float(self.pos.target_underlying or 0.0)
                new = float(new_target)
                if not math.isfinite(new) or new <= 0:
                    return False
                raises = new > old if self.pos.direction == "LONG" else (
                    self.pos.direction == "SHORT" and new < old
                )
                if not raises:
                    return False
                self.pos.target_underlying = new
                stop = float(self.pos.stop_underlying or 0.0)
            self.log.info(
                "SL Hunting: target raised %.2f -> %.2f (stop %.2f unchanged) :: %s",
                old, new, stop, reason,
            )
            return True

        def _last_close_since_entry(self, strategy_frame: pd.DataFrame) -> float | None:
            """SLH-027: the close of the newest candle that has FINISHED since the entry.

            A candle carries its START time, so it has finished once start + the
            strategy timeframe is at or before now; the shared one-minute frame can
            also hold the still-forming minute, and that one is skipped. A candle that
            finished before the entry is skipped too. None means no candle has closed
            on this trade yet, and then only the backstop can stop it.
            """
            if strategy_frame is None or strategy_frame.empty:
                return None
            if "timestamp" not in strategy_frame.columns or "close" not in strategy_frame.columns:
                return None
            stamps = pd.to_datetime(strategy_frame["timestamp"], errors="coerce")
            if stamps.dt.tz is not None:
                stamps = stamps.dt.tz_convert(IST_TIMEZONE).dt.tz_localize(None)
            ends = stamps + pd.Timedelta(minutes=max(1, int(self.derived_timeframe_minutes)))
            done = ends <= pd.Timestamp(_ist_now().replace(tzinfo=None))
            if self._stop_clock_from is not None:
                done = done & (ends > pd.Timestamp(self._stop_clock_from))
            closes = strategy_frame["close"].to_numpy()[done.to_numpy(dtype=bool)]
            if not len(closes):
                return None
            close = float(closes[-1])
            return close if math.isfinite(close) and close > 0 else None

        def stop_rule(self) -> str:
            """SLH-027: one line for `position_state` saying how THIS stop fires."""
            if not self._stop_on_close:
                return "the moment NIFTY spot touches the stop"
            backstop = SL_HUNTING_EXECUTOR_MODULE.backstop_level(
                self.pos.direction,
                self.pos.entry_underlying,
                self.pos.stop_underlying,
                self._stop_backstop_multiple,
            )
            return (
                f"when a completed {int(self.derived_timeframe_minutes)}-minute NIFTY candle "
                f"CLOSES beyond the stop (a wick does not count); intrabar at the backstop "
                f"{backstop:.2f} ({self._stop_backstop_multiple:g}x the stop distance)"
            )

        def contract_expiry_state(self) -> dict[str, Any]:
            """v6a: for `position_state`, when the held NIFTY option expires.

            Read from the contract this position actually holds (``option_expiry``,
            locked at entry) against the IST trading date, so the agent never has to
            work expiry out from the weekday or the pre-open note. Empty when no
            expiry was recorded: better to say nothing than to guess.
            """
            expiry = getattr(self.pos, "option_expiry", None)
            if not isinstance(expiry, date):
                return {}
            return {
                "contract_expiry": expiry.isoformat(),
                "contract_expires_today": expiry == _ist_now().date(),
            }

        def nifty_expiry_state(self) -> dict[str, Any]:
            """v6h: is today NIFTY's weekly expiry? Known before any position exists.

            `contract_expiry_state` only answers for an option already held, but v6h
            reads the OPENING gap, before an entry. This asks the resolver for the
            first NIFTY expiry on or after today -- the same cached option chain the
            entry path uses -- and compares it with the IST trading date. Any failure
            returns {} so the field is simply absent: better silent than wrong.
            """
            try:
                expiry = self.contract_resolver.get_current_week_expiry()
            except Exception:
                return {}
            if not isinstance(expiry, date):
                return {}
            return {
                "nifty_weekly_expiry": expiry.isoformat(),
                "nifty_expiry_today": expiry == _ist_now().date(),
            }

        def exit_nifty_leg_only(self, reason: str) -> None:
            """Close ONLY the NIFTY leg (premise-invalidation on NIFTY), leaving the
            BankNIFTY mirror running. Sets the suppress flag so after_exit does not
            drag the mirror; the flag is always reset, even on error."""
            self._suppress_mirror_close = True
            try:
                self.exit_position(reason)
            finally:
                self._suppress_mirror_close = False

        def exit_bnf_mirror_only(self, reason: str) -> None:
            """Close ONLY the BankNIFTY mirror (premise-invalidation on BankNIFTY),
            leaving the NIFTY leg running. Does not touch self.pos or the journal row."""
            self._close_bnf_mirror(reason)

        def _live_mode_change_deferred(self) -> bool:
            """Defer a dashboard live/paper flip while an inference pass exists.

            The agent places orders from its `sl-hunting-inference` thread, via
            the locked tool context, not from this loop thread. The pass also
            told the agent `live_active` when it began, so the mode must not
            change until that pass is harvested.
            """

            with self._agent_inference_lock:
                return self._agent_inference_thread is not None

        def _paper_positions_active(self) -> bool:
            """Treat either NIFTY or its BankNIFTY mirror as owned exposure."""

            return super()._paper_positions_active() or self._mirror_pos.active

        def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
            """The NIFTY leg from the base class, plus the BankNIFTY mirror."""

            positions = list(super()._owned_open_positions())
            if self._mirror_pos.active:
                positions.append(("mirror_pos", self._mirror_pos))
            return tuple(positions)

        def _flatten_additional_positions(self, reason: str) -> None:
            """Retry a lone BankNIFTY mirror on every due flatten pass."""
            self._invalidate_agent_inference(reason)
            with self._agent_action_lock:
                if self._mirror_pos.active:
                    self._close_bnf_mirror(reason)

        def request_worker_shutdown(self, reason: str) -> None:
            """Disarm any in-flight inference before the shared flatten lifecycle."""
            self._invalidate_agent_inference(reason)
            super().request_worker_shutdown(reason)

        def handle_max_loss_and_stop(self, total_pnl: float, open_pnl: float) -> None:
            """Basket-level max-loss uses the shared retrying lifecycle."""
            self._invalidate_agent_inference("MAX_LOSS")
            with self._agent_action_lock:
                super().handle_max_loss_and_stop(total_pnl, open_pnl)

        def handle_square_off_and_stop(self) -> None:
            """15:15 square-off uses the shared retrying lifecycle."""
            self._invalidate_agent_inference("TIME_CUTOFF")
            with self._agent_action_lock:
                super().handle_square_off_and_stop()

        def _journal_exit_static(self, closed_position, reason: str) -> dict:
            """The NIFTY-leg exit context for the journal row (everything EXCEPT the
            option_pnl, which is computed at finalize time so it reflects the whole
            basket once both legs are realized)."""
            entry_u = float(getattr(closed_position, "entry_underlying", 0.0))
            direction = getattr(closed_position, "direction", "")
            spot = self._get_underlying_spot(fallback=entry_u)
            points = (spot - entry_u) if direction == "LONG" else (entry_u - spot)
            lot_size = max(int(getattr(closed_position, "option_lot_size", 0)), 1)
            return {
                "exit_underlying": round(spot, 2),
                "exit_reason": reason,
                "points": round(points, 2),
                "lots": int(getattr(closed_position, "quantity", 0)) // lot_size,
                "entry_price_quality": str(
                    getattr(
                        closed_position,
                        "entry_price_quality",
                        PRICE_QUALITY_UNKNOWN,
                    )
                ),
                "exit_price_quality": str(
                    getattr(
                        closed_position,
                        "exit_price_quality",
                        PRICE_QUALITY_UNKNOWN,
                    )
                ),
            }

        def _finalize_journal(self, static: dict) -> None:
            """Close the open journal row: `static` (NIFTY-leg exit context) plus the
            LIVE basket option_pnl (realized delta since entry -- both legs by now)."""
            if self._journal is None or self._open_trade_id is None:
                self._pending_journal_exit = None
                return
            try:
                self._journal_pnl_evidence_eligible = (
                    self._journal_pnl_evidence_eligible
                    and static.get("entry_price_quality")
                    in COACH_ELIGIBLE_PRICE_QUALITIES
                    and static.get("exit_price_quality")
                    in COACH_ELIGIBLE_PRICE_QUALITIES
                )
                self._journal.close_trade(self._open_trade_id, {
                    **static,
                    "option_pnl": round(self.realized_pnl - self._entry_realized_pnl, 2),
                    "pnl_evidence_eligible": self._journal_pnl_evidence_eligible,
                })
            except Exception as exc:  # noqa: BLE001
                self.log.warning("SL Hunting journal close failed: %s", exc)
            finally:
                self._open_trade_id = None
                self._pending_journal_exit = None
                self._journal_pnl_evidence_eligible = True

        def after_exit(self, closed_position, reason: str) -> None:
            """Universal post-close hook for the NIFTY leg (fires for stop/target,
            max-loss, square-off, and the agent's EXIT). Normally closes the BankNIFTY
            mirror too (basket) then closes the journal row with basket P&L. When the
            agent cut the NIFTY leg ALONE (exit_leg=NIFTY) and the mirror survives, the
            mirror stays open AND the journal close is DEFERRED so option_pnl still
            captures both legs -- finalized when the mirror closes."""
            # SLH-021: read before the basket close below, which resets the mirror.
            mirror_entry_quality = (
                self._mirror_pos.entry_price_quality if self._mirror_pos.active else None
            )
            super().after_exit(closed_position, reason)
            if not self._suppress_mirror_close:
                try:
                    self._close_bnf_mirror(reason)
                except Exception as exc:  # noqa: BLE001 - mirror close must never block the journal
                    self.log.warning("BNF mirror close failed: %s", exc)
            if self._journal is None:
                return
            if self._open_trade_id is None:
                # SLH-021: no row is open because the pass that placed this entry
                # has not been harvested yet. Park what its row needs, or the
                # trade never reaches the journal at all.
                self._park_close_inside_pass(closed_position, reason, mirror_entry_quality)
                return
            try:
                static = self._journal_exit_static(closed_position, reason)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("SL Hunting journal close failed: %s", exc)
                self._open_trade_id = None
                return
            if self._mirror_pos.active:
                # Any surviving mirror exposure defers the basket journal. This
                # includes a normal BOTH exit whose broker SELL only partly filled,
                # not just an intentional NIFTY-only cut.
                self._pending_journal_exit = static
                return
            self._finalize_journal(static)

        def _park_close_inside_pass(self, closed_position, reason: str, mirror_entry_quality) -> None:
            """SLH-021: keep a trade that opened and closed inside one decision pass.

            A trade's journal row is opened when its pass is HARVESTED. A trade the
            pass entered and the mechanical stop closed before that reached
            after_exit with no row to close, and the harvest then saw a flat
            position and wrote nothing either -- so it was missing from the journal
            AND the decisions log. Measured on 10 Aug, 4 Sep, 15 Sep and 30 Sep
            2026, each an AI_STOP three to four seconds after the fill. SLH-012
            covered only the stale pass whose position was still OPEN.

            The executor's unconsumed entry order is the proof that the in-flight
            pass placed this trade; without one there is nothing to park.
            Best-effort: a failure here must never disturb the close.
            """
            executor = getattr(self, "_executor", None)
            entry_order = getattr(executor, "last_entry_order", None)
            if executor is None or entry_order is None:
                return
            try:
                self._closed_inside_pass = {
                    # The base exit hands over the old position object and starts a
                    # fresh one, so this reference is never mutated again.
                    "position": closed_position,
                    "entry_order": entry_order,
                    "static": self._journal_exit_static(closed_position, reason),
                    "realized_before": float(self._trade_realized_before),
                    "mirror_entry_quality": mirror_entry_quality,
                    "mirror_survived": bool(self._mirror_pos.active),
                }
            except Exception as exc:  # noqa: BLE001 - journaling must never disturb trading
                self.log.warning("SL Hunting journal could not park a close (SLH-021): %s", exc)
            finally:
                executor.last_entry_order = None

        def _arm_post_exit_cooldown_if_flat(self) -> None:
            """Start one full cooldown when this trade's final leg is flat.

            A premise exit may close NIFTY or BankNIFTY first. Partial and
            indeterminate broker exits deliberately retain an active position,
            so they cannot consume this transition early.
            """
            if not self._cooldown_trade_open:
                return
            if self.pos.active or self._mirror_pos.active:
                return
            self._cooldown_trade_open = False
            # Recorded before the cooldown's own early return, so a disabled
            # cooldown does not also switch SLH-020 off.
            self._record_closed_trade()
            if SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES <= 0:
                self._post_exit_cooldown_deadline_monotonic = None
                return
            self._post_exit_cooldown_deadline_monotonic = (
                time.monotonic()
                + SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES * 60.0
            )

        def _record_closed_trade(self) -> None:
            """SLH-020: remember the trade that just went flat, for the model to see.

            ``booked_pnl`` is the change in ``realized_pnl`` since the entry --
            both basket legs book there, the basis SLH-019's realised_pnl uses.
            ``nifty_when_flat`` comes from the shared store only (never a broker
            call on an exit path) and is omitted when the store holds none.
            Best-effort: the close has already happened, and a failure here
            must never disturb it.
            """
            try:
                now = _ist_now()
                record: dict[str, Any] = {
                    "session_date": now.date().isoformat(),
                    "direction": self._trade_direction,
                    "closed_at": now.strftime("%H:%M:%S"),
                    "booked_pnl": round(float(self.realized_pnl) - self._trade_realized_before, 2),
                }
                spot = float(self.store.get_ltp_by_secid(
                    NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID, fallback=0.0,
                ))
                if spot > 0:
                    record["nifty_when_flat"] = round(spot, 2)
                self._last_closed_trade = record
            except Exception as exc:  # noqa: BLE001 - informational; never disturbs a close
                self.log.warning("SL Hunting: could not record the closed trade (SLH-020): %s", exc)

        def last_closed_trade_today(self) -> dict[str, Any] | None:
            """The last complete trade closed THIS session, or None (SLH-020).

            Read by the agent's executor to put that close in front of the model:
            in position_state while flat, and on an accepted same-side ENTRY
            after a winning exit. Never used to refuse anything -- v5m and v5n
            measured a same-side re-entry after a win as the weak trade, but not
            robustly enough to block it.
            """
            record = self._last_closed_trade
            if not record or record.get("session_date") != _ist_now().date().isoformat():
                return None
            return {key: value for key, value in record.items() if key != "session_date"}

        def post_exit_cooldown_remaining_seconds(self) -> float:
            """Seconds still to run on the post-exit re-entry cooldown (SLH-005).

            0.0 means a new entry is allowed. Read by the agent's entry path
            (`MasterWorkerExecutor.enter`) so a fresh ENTER inside the window is
            REJECTED with a reason the model can see, rather than relying on the
            prompt's judgement-based POST-EXIT RE-ENTRY GATE -- which the live
            journal showed being talked past on 23 and 27 Jul 2026 by relabelling
            the same price structure as a new setup.

            Set `SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES=0` to disable entirely.
            EXITS are never affected: this is consulted on the entry path only.
            """
            deadline = self._post_exit_cooldown_deadline_monotonic
            if (
                SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES <= 0
                or deadline is None
            ):
                return 0.0
            return max(deadline - time.monotonic(), 0.0)

        def minimum_strategy_rows(self) -> int:
            # Enough derived bars for swings / fibo / structure, with a margin.
            return max(40, int(getattr(SL_HUNTING_INDICATOR_CONFIG, "swing_lookback", 120)) // 2)

        def _compute_entry_sizing(
            self,
            entry_underlying: float,
            stop_underlying: float,
            lot_size: int,
        ) -> SizingDecision:
            """Return the shared hard-budget decision for the NIFTY leg.

            The equal-lot BankNIFTY mirror remains operator-accepted and can
            roughly double total basket risk; this budget applies to NIFTY.
            """
            decision = SizingDecision.from_risk_budget(
                entry=entry_underlying,
                stop=stop_underlying,
                lot_size=lot_size,
                budget=SL_HUNTING_RISK_BUDGET,
                max_lots=SL_HUNTING_MAX_LOTS,
            )
            self.log.info(
                "SL Hunting dynamic sizing: entry=%.2f stop=%.2f lot_size=%s "
                "risk_budget=%.0f max_lots=%s -> accepted=%s lots=%s qty=%s.",
                entry_underlying,
                stop_underlying,
                lot_size,
                SL_HUNTING_RISK_BUDGET,
                SL_HUNTING_MAX_LOTS,
                decision.accepted,
                decision.lots,
                decision.quantity,
            )
            return decision

        def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
            return resample_ohlc_from_1m(ohlc, self.derived_timeframe_minutes)

        def _agent_generation_is_current(self, generation: int) -> bool:
            """Called inside the tool's final execution lock."""
            return generation == self._agent_generation and not self.stop_event.is_set()

        def _invalidate_agent_inference(self, reason: str) -> None:
            """Make every previously issued tool capability stale immediately."""
            with self._agent_action_lock:
                self._agent_generation += 1
            self.log.debug("SL Hunting inference invalidated: %s", reason)

        def _consume_agent_decision(self) -> None:
            """Collect a completed background pass without ever waiting for it.

            The harvest half of the inference cycle: `_start_agent_inference`
            launches a daemon thread and returns immediately; every later poll
            calls this first to pick up the finished decision (log + journal
            it) -- never `join()`ing, so a hung SDK call can never delay the
            stop/target, max-loss, or 15:15 square-off checks that run right
            after.  Any real order the agent placed already happened DURING
            the pass via the locked tool context; a stale generation here only
            skips the bookkeeping, never an order.
            """
            payload = None
            with self._agent_inference_lock:
                thread = self._agent_inference_thread
                if thread is None or thread.is_alive():
                    return
                payload = self._agent_inference_result
                self._agent_inference_thread = None
                self._agent_inference_result = None
            # SLH-021: a trade THIS pass opened that has already closed. Taken
            # before anything can return, so it can never attach to a later pass.
            parked, self._closed_inside_pass = self._closed_inside_pass, None
            if payload is None:
                return
            generation, decision, was_active, strategy_frame, bnf_candles = payload
            opened_a_position = (
                self._journal is not None
                and self._open_trade_id is None
                and not was_active
                and self.pos.active
            )
            closed_inside_pass = (
                parked is not None
                and self._journal is not None
                and self._open_trade_id is None
            )
            if generation != self._agent_generation:
                # SLH-012: the guard is about ACTING, not about record-keeping.
                # A stale pass may still have executed a real order through the
                # locked tool context before it went stale, and dropping the
                # whole payload then loses the only record of WHY.
                #
                # That is not merely a missing log line. `_finalize_journal`
                # returns early when `_open_trade_id is None`, so a trade whose
                # open row was skipped here gets no close row either -- it is
                # absent from the per-trade journal entirely, which is what the
                # reflection coach reads. Measured on 2026-08-26: the 09:15 long
                # executed, the pass was discarded as stale generation 2, and the
                # trade (+842.25, closed by the mechanical stop) never reached the
                # journal in any form.
                #
                # So when a stale pass left a position open, still record it --
                # the decision is stale as GUIDANCE but it is the accurate
                # account of an order that really happened, and
                # `_tool_authoritative` has already forced it to match what
                # executed. Nothing here acts: no order is placed, and a stale
                # pass that opened nothing is still simply dropped.
                if not opened_a_position and not closed_inside_pass:
                    self.log.info(
                        "Discarding late SL Hunting result for stale generation %s.", generation
                    )
                    return
                self.log.warning(
                    "Late SL Hunting result for stale generation %s %s; "
                    "recording its journal row and decision so the trade is not invisible to "
                    "the coach. The decision is stale as guidance and was NOT acted on.",
                    generation,
                    "left a position OPEN" if opened_a_position
                    else "opened a trade that has already CLOSED (SLH-021)",
                )
            if decision.action != "HOLD":
                self.log.info(
                    "SL Hunting AI: %s (conf=%d, setup=%s) stop=%s target=%s :: %s",
                    decision.action, decision.confidence, decision.setup,
                    decision.stop, decision.target, decision.reasoning,
                )
            if self._decisions_path is not None:
                try:
                    SL_HUNTING_JOURNAL_MODULE.append_decision(
                        self._decisions_path,
                        SL_HUNTING_JOURNAL_MODULE.make_decision_record(
                            decision, strategy_frame, bnf_candles
                        ),
                    )
                except Exception as exc:
                    self.log.warning("SL Hunting decision-log failed: %s", exc)
            if closed_inside_pass:
                self._journal_closed_inside_pass(decision, strategy_frame, bnf_candles, parked)
            # Re-checked: a parked row deferred behind a surviving mirror still owns
            # the open row id, and a second row must never overwrite it.
            if opened_a_position and self._open_trade_id is None:
                self._journal_open_row(decision, strategy_frame, bnf_candles)

        def _start_agent_inference(
            self, strategy_frame: pd.DataFrame, bnf_candles: pd.DataFrame | None
        ) -> bool:
            """Start one daemon inference pass; return immediately to the risk loop.

            At most one pass exists at a time (returns False while one is
            running).  Bumping the generation counter first makes every
            previously issued tool capability stale, and deep-copying both
            frames gives the pass an immutable market snapshot the fetcher
            thread cannot mutate mid-inference.
            """
            with self._agent_inference_lock:
                if self._agent_inference_thread is not None:
                    return False
                with self._agent_action_lock:
                    self._agent_generation += 1
                    generation = self._agent_generation
                    was_active = self.pos.active
                nifty_snapshot = strategy_frame.copy(deep=True)
                bnf_snapshot = bnf_candles.copy(deep=True) if bnf_candles is not None else None
                history_levels: list[tuple[Any, float]] | None = getattr(self, "_up_run_history", None)
                up_run_history = tuple(history_levels) if history_levels else None

                def _run_agent() -> None:
                    decision = self.agent.decide(
                        nifty_snapshot,
                        self._executor,
                        bnf_candles=bnf_snapshot,
                        live_active=bool(self.live_trading),
                        broker=LIVE_BROKER,
                        generation=generation,
                        generation_is_current=self._agent_generation_is_current,
                        execution_lock=self._agent_action_lock,
                        up_run_history=up_run_history,
                    )
                    with self._agent_inference_lock:
                        self._agent_inference_result = (
                            generation,
                            decision,
                            was_active,
                            nifty_snapshot,
                            bnf_snapshot,
                        )

                self._agent_inference_thread = threading.Thread(
                    target=_run_agent,
                    name="sl-hunting-inference",
                    daemon=True,
                )
                self._agent_inference_thread.start()
                return True

        def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
            if strategy_frame is None or strategy_frame.empty:
                return

            # Harvest only completed work. This never joins or waits, so the
            # mechanical stop/max-loss/square-off path remains responsive.
            self._consume_agent_decision()

            # Enforce the agent's UNDERLYING stop/target on EVERY poll (not just once
            # per bar), so the configured risk guard stays active between the agent's
            # bar-cadence decisions -- the agent only re-decides per completed bar, so
            # we cannot wait for it to call EXIT. Mirrors CPR Algo 3's spot stop/target
            # check; _get_underlying_spot reads the live LTP cache.
            # SLH-027: by default the STOP is judged on the last completed candle's
            # close (plus an intrabar backstop) instead of on the live price; the
            # target still fires on a touch.
            if self.pos.active:
                spot = self._get_underlying_spot(fallback=0.0)
                if spot > 0:
                    if self._stop_on_close:
                        try:
                            last_close = self._last_close_since_entry(strategy_frame)
                        except Exception as exc:  # noqa: BLE001 - never lose the stop
                            # A frame the helper cannot read must not switch the
                            # stop OFF: judge it on the live price this poll,
                            # exactly as the intrabar stop always did.
                            self.log.warning(
                                "SL Hunting closing-stop read failed (%s); using spot=%.2f "
                                "as the close this poll.", exc, spot,
                            )
                            last_close = spot
                        fired =SL_HUNTING_EXECUTOR_MODULE.closing_stop_or_target_hit(
                            self.pos.direction,
                            self.pos.entry_underlying,
                            self.pos.stop_underlying,
                            self.pos.target_underlying,
                            spot,
                            last_close,
                            self._stop_backstop_multiple,
                        )
                        hit = fired[0] if fired else None
                        if fired and fired[1] == "close":
                            self.log.info(
                                "SL Hunting %s: a completed candle closed at %.2f beyond the "
                                "stop %.2f (spot=%.2f); exiting.",
                                hit, last_close, self.pos.stop_underlying, spot,
                            )
                        elif fired and fired[1] == "backstop":
                            self.log.info(
                                "SL Hunting %s: spot=%.2f reached the intrabar backstop "
                                "(%gx the stop distance, stop %.2f); exiting.",
                                hit, spot, self._stop_backstop_multiple, self.pos.stop_underlying,
                            )
                        elif hit:
                            self.log.info("SL Hunting %s hit at spot=%.2f; exiting.", hit, spot)
                    else:
                        hit = SL_HUNTING_EXECUTOR_MODULE.stop_or_target_hit(
                            self.pos.direction, self.pos.stop_underlying, self.pos.target_underlying, spot
                        )
                        if hit:
                            self.log.info("SL Hunting %s hit at spot=%.2f; exiting.", hit, spot)
                    if hit:
                        self._invalidate_agent_inference(hit)
                        with self._agent_action_lock:
                            self.exit_position(hit)
                        return

            # No NEW positions at/after the entry cutoff (default 10:30). If we are FLAT
            # past the cutoff, don't consult the agent at all -- it could only ENTER, and
            # skipping it also saves the per-bar LLM call all afternoon. An OPEN position
            # is unaffected: the per-poll stop/target above, a discretionary AI exit
            # below, max-loss, and the 15:15 square-off all still run, so exits and the
            # force-square-off gate are NEVER blocked by this.
            if not self.pos.active and is_after_time(self.no_new_entry_hour, self.no_new_entry_minute):
                return

            # Only call the agent when a NEW bar has completed since last time.
            latest_bar = strategy_frame["timestamp"].iloc[-1]
            if latest_bar == self._last_decision_bar:
                return
            self._last_decision_bar = latest_bar

            # Optional BankNIFTY for the agent's NF/BNF cross-confirmation. Fetched
            # on-demand via the shared broker (same fetch_index_1m_ohlc path as the
            # central fetcher / CPR Algo 3). A flat worker skips the decision when
            # this stream is unavailable or timestamp-skewed; an open worker may
            # still use the NIFTY-only pass for a discretionary EXIT.
            bnf_candles = None
            bnf_ready = not self._use_bnf
            if self._use_bnf:
                # NOT reset per bar, deliberately. Inference runs on its own
                # thread with a 90s deadline, so the order tool for bar N can
                # fire AFTER bar N+1 has started; clearing the close here left
                # that entry unmirrored, which is the very thing the
                # entry-evaluation guard below exists to prevent. Staleness is
                # already bounded by that guard (a FLAT worker never evaluates
                # an entry without aligned BankNIFTY data) plus the deadline,
                # so the value can only ever be a bar or two old.
                try:
                    bnf_1m = self.broker.fetch_index_1m_ohlc(
                        BANKNIFTY_INDEX_SECURITY_ID,
                        BANKNIFTY_INDEX_EXCHANGE_SEGMENT,
                        BANKNIFTY_INDEX_INSTRUMENT_TYPE,
                    )
                    bnf_candles = resample_ohlc_from_1m(bnf_1m, self.derived_timeframe_minutes)
                    if bnf_candles is not None and not bnf_candles.empty:
                        bnf_latest_bar = bnf_candles["timestamp"].iloc[-1]
                        if bnf_latest_bar == latest_bar:
                            bnf_ready = True
                            # Remember only an aligned BankNIFTY close for the
                            # mirror's ATM pick (no stale cross-index mirror).
                            self._last_bnf_close = float(bnf_candles["close"].iloc[-1])
                        else:
                            self.log.warning(
                                "BankNIFTY latest bar %s is not aligned with NIFTY %s; "
                                "cross-index input is discarded.",
                                bnf_latest_bar,
                                latest_bar,
                            )
                            bnf_candles = None
                except Exception as exc:
                    self.log.warning(
                        "BankNIFTY fetch failed (%s); cross-index input is unavailable this bar.", exc
                    )

            # A flat worker must not create an unmirrored NIFTY position from a
            # stale/missing BankNIFTY confirmation. Open positions may still ask
            # the agent for a discretionary EXIT; their mechanical risk checks
            # already ran above and never depend on BankNIFTY availability.
            if self._use_bnf and not bnf_ready and not self.pos.active:
                self.log.warning(
                    "SL Hunting entry evaluation skipped: current/aligned BankNIFTY data is required."
                )
                return

            self._refresh_up_run_history()

            # Inference runs on its own daemon thread. At most one pass exists;
            # later polls keep enforcing hard risk and only harvest when complete.
            self._start_agent_inference(strategy_frame, bnf_candles)

        def _refresh_up_run_history(self) -> None:
            """v6e: fetch earlier sessions' NIFTY 3:15 levels once per session.

            One REST call of `SL_HUNTING_UP_RUN_LOOKBACK_DAYS` (default 10) calendar
            days, reduced to (date, 3:15 level) pairs for the days BEFORE today and
            cached for the rest of the session. A failure is never fatal: the agent
            then counts from the shared frame alone (as before), and the fetch is
            retried no sooner than five minutes later so a broken feed does not add a
            REST call to every bar.
            """
            today = datetime.now().date()
            if self._up_run_history_date == today:
                return
            if time.monotonic() < self._up_run_history_retry_at:
                return
            try:
                frame = self.broker.fetch_index_1m_ohlc(
                    NIFTY_INDEX_SECURITY_ID,
                    NIFTY_INDEX_EXCHANGE_SEGMENT,
                    NIFTY_INDEX_INSTRUMENT_TYPE,
                    lookback_days=self._up_run_lookback_days,
                )
                levels = SL_HUNTING_INDICATORS_MODULE.session_315_levels(frame)
            except Exception as exc:
                self._up_run_history_retry_at = time.monotonic() + 300.0
                self.log.warning(
                    "SL Hunting up-run history fetch failed (%s); v6e counts from the "
                    "shared %d-day frame until a retry succeeds.",
                    exc,
                    INTRADAY_LOOKBACK_DAYS,
                )
                return
            self._up_run_history = [(day, level) for day, level in levels if day < today]
            self._up_run_history_date = today
            self.log.info(
                "SL Hunting up-run history: %d earlier session(s) over %d days.",
                len(self._up_run_history),
                self._up_run_lookback_days,
            )

    SLHuntingAIWorker.__name__ = "SLHuntingAIWorker"
    SLHuntingAIWorker.__qualname__ = "SLHuntingAIWorker"
    # Wire the live-trading flag lookup (same pattern as every other strategy).
    STRATEGY_ENV_PREFIX["SL Hunting AI"] = "SL_HUNTING"


# =============================================================================
# END-OF-DAY HELPERS
# =============================================================================
def _refresh_instrument_master_for_next_day() -> None:
    """
    Pull a fresh DhanHQ scrip master and save it date-stamped for tomorrow.

    Lifecycle:
    1. Build the target path `Dependencies/all_instrument <tomorrow>.csv`.
       Tomorrow's date (calendar day, not next trading day) is used so the
       file is in place before the next scheduled run, whichever day of the
       week that turns out to be.
    2. Stream the download to a sibling `*.part` file. We never write
       directly to the final path because a half-finished download whose
       process died would otherwise look like a complete file to the next
       run's glob.
    3. `os.replace(tmp, final)` to publish atomically.
    4. Sweep every OTHER `all_instrument *.csv` in the same folder so the
       glob only sees one master going forward. The just-written file is
       excluded from the sweep by an explicit resolved-path comparison.

    Failure handling: any exception is swallowed and logged. We must NOT
    crash `main()` here -- the trading session has already finished by the
    time we run -- and we must NOT have already deleted the previous file,
    which is why deletion happens last, after the successful `os.replace`.
    """
    try:
        next_day = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        deps_dir = ROOT_DIR / "Dependencies"
        deps_dir.mkdir(parents=True, exist_ok=True)
        new_path = deps_dir / f"all_instrument {next_day}.csv"
        tmp_path = new_path.with_name(new_path.name + ".part")

        logger.info(
            "Refreshing instrument master from %s -> %s",
            DHAN_SCRIP_MASTER_URL,
            new_path.name,
        )

        # Stream so a ~30-50 MB CSV does not balloon memory. (15s connect,
        # 120s per-chunk read) covers a slow link without hanging forever.
        with requests.get(
            DHAN_SCRIP_MASTER_URL,
            timeout=(15.0, 120.0),
            stream=True,
        ) as response:
            response.raise_for_status()
            with open(tmp_path, "wb") as handle:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        handle.write(chunk)

        os.replace(tmp_path, new_path)

        # Sweep every other all_instrument *.csv. Compare resolved paths so
        # case differences and relative/absolute mixing cannot accidentally
        # delete the file we just wrote.
        new_resolved = new_path.resolve()
        for old in glob.glob(str(deps_dir / "all_instrument *.csv")):
            if Path(old).resolve() == new_resolved:
                continue
            try:
                os.remove(old)
                logger.info("Removed stale instrument master: %s", os.path.basename(old))
            except OSError as exc:
                logger.warning("Could not delete old instrument master %s: %s", old, exc)

        logger.info("Instrument master refresh complete: %s", new_path.name)
    except Exception as exc:
        logger.warning(
            "Instrument master refresh failed (existing file preserved): %s", exc
        )


# =============================================================================
# TELEGRAM TRADE NOTIFIER
# =============================================================================
def _format_inr(value) -> str:
    """Format a rupee amount with an explicit sign and thousands separators."""
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return str(value)
    sign = "+" if amount >= 0 else "-"
    return f"{sign}₹{abs(amount):,.2f}"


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


def _format_eod_summary(event: dict) -> str:
    """
    Build the end-of-day cumulative P&L message: one line per strategy worker
    (sorted best to worst) plus a grand total. Sent once, after every worker
    has exited cleanly for the day.
    """
    mode = html.escape(str(event.get("mode", "PAPER")))
    ts = html.escape(str(event.get("ts", "")))
    rows = event.get("rows") or []
    lines = [f"\U0001F4CA <b>End-of-Day P&amp;L</b> [{mode}]"]
    if ts:
        lines.append(f"<i>{ts}</i>")
    for row in sorted(rows, key=lambda r: _safe_float(r.get("pnl", 0.0), 0.0), reverse=True):
        strat = html.escape(str(row.get("strategy", "?")))
        row_mode = html.escape(str(row.get("mode", "PAPER")))
        trades = _to_int_safe(row.get("trades", 0), 0)
        lines.append(
            f"{strat} [{row_mode}]: <b>{_format_inr(row.get('pnl', 0.0))}</b> "
            f"({trades} trade(s))"
        )
    lines.append("──────────")
    lines.append(
        f"<b>Total: {_format_inr(event.get('total_pnl', 0.0))} "
        f"({_to_int_safe(event.get('total_trades', 0), 0)} trade(s))</b>"
    )
    return "\n".join(lines)


def format_trade_message(event: dict) -> str:
    """
    Build the Telegram message body for one trade event.

    Handles both single-leg (one element in `legs`) and hedged (two elements)
    trades from a single unified schema. Every message carries the fields asked
    for the group feed: the exact option instrument(s), the lot size / quantity,
    the exact entry price, the exact exit price (on exits), the realized P&L
    (on exits) and the strategy name.
    """
    action = str(event.get("action", "")).upper()
    if action == "EOD_SUMMARY":
        return _format_eod_summary(event)
    strategy = html.escape(str(event.get("strategy", "?")))
    direction = html.escape(str(event.get("direction", "")))
    mode = html.escape(str(event.get("mode", "PAPER")))
    legs = event.get("legs") or []

    if action == "ENTRY":
        # Rocket = entry-specific. The green/red circles are reserved for the
        # exit P&L sign (below), so entries never use a coloured dot.
        header = f"\U0001F680 <b>ENTRY</b> · {strategy}"
    elif action == "EXIT":
        # Chequered flag = exit-specific. Profit/loss is signalled separately by
        # the coloured dot on the P&L line.
        header = f"\U0001F3C1 <b>EXIT</b> · {strategy}"
        reason = html.escape(str(event.get("reason", "")))
        if reason:
            header += f" ({reason})"
    else:
        header = f"<b>{html.escape(action)}</b> · {strategy}"

    lines = [header]
    if direction:
        lines.append(f"Direction: <b>{direction}</b>")

    if action == "INDETERMINATE_EXPOSURE":
        side = html.escape(str(event.get("side", "")))
        symbol = html.escape(str(event.get("symbol", "?")))
        order_id = html.escape(str(event.get("order_id", "UNKNOWN")) or "UNKNOWN")
        status = html.escape(str(event.get("status", "UNKNOWN")))
        broker_state = html.escape(str(event.get("broker_state", "UNKNOWN")))
        requested = _to_int_safe(event.get("requested_quantity", 0), 0)
        filled = _to_int_safe(event.get("filled_quantity", 0), 0)
        remaining = _to_int_safe(event.get("remaining_quantity", 0), 0)
        reason = html.escape(str(event.get("reason", "")))
        side_prefix = f"{side} " if side else ""
        lines.extend(
            [
                f"Instrument: <b>{side_prefix}{symbol}</b>",
                f"Order ID: <b>{order_id}</b>",
                f"Outcome: <b>{status}</b> ({broker_state})",
                f"Fill: <b>{filled} / {requested}</b> (remaining {remaining})",
            ]
        )
        if reason:
            lines.append(f"Reason: {reason}")
    elif action == "EXIT_FAILED" or action.startswith("GROUP_"):
        # GROUP_* come from the position-group monitor: the reason IS the
        # message (what triggered, what filled, what is still open).
        reason = html.escape(str(event.get("reason", "")))
        if reason:
            lines.append(f"Reason: {reason}")
        if action.startswith("GROUP_") and event.get("pnl") is not None:
            lines.append(f"Group P&amp;L: <b>{_format_inr(event['pnl'])}</b>")

    for leg in legs:
        symbol = html.escape(str(leg.get("symbol", "?")))
        side = html.escape(str(leg.get("side", "")))
        prefix = f"{side} " if side else ""
        lines.append(f"Instrument: <b>{prefix}{symbol}</b>")
        entry_price = leg.get("entry_price")
        exit_price = leg.get("exit_price")
        if entry_price is not None and exit_price is not None:
            lines.append(
                f"  Entry: ₹{float(entry_price):.2f} → Exit: ₹{float(exit_price):.2f}"
            )
        elif entry_price is not None:
            lines.append(f"  Entry: ₹{float(entry_price):.2f}")

    quantity = event.get("quantity")
    lot_size = event.get("lot_size")
    lots = event.get("lots")
    if quantity is not None:
        size_line = f"Qty: <b>{quantity}</b>"
        if lots is not None and lot_size:
            size_line += f" ({lots} lot(s) x {lot_size})"
        elif lot_size:
            size_line += f" (lot size {lot_size})"
        lines.append(size_line)

    if action == "EXIT" and event.get("pnl") is not None:
        # Coloured dot reserved for the exit outcome: green = profit, red =
        # loss, white = breakeven. Entry/exit themselves use the rocket and
        # chequered-flag emojis in the header, never a coloured dot.
        pnl_value = _safe_float(event["pnl"], 0.0)
        if pnl_value > 0:
            pnl_dot = "\U0001F7E2"
        elif pnl_value < 0:
            pnl_dot = "\U0001F534"
        else:
            pnl_dot = "\U000026AA"
        lines.append(f"{pnl_dot} P&amp;L: <b>{_format_inr(event['pnl'])}</b>")

    ts = html.escape(str(event.get("ts", "")))
    lines.append(f"<i>[{mode}] {ts}</i>")
    return "\n".join(lines)


class TelegramMessageWorker(threading.Thread):
    """
    Posts trade events to a Telegram group/channel, one message per entry/exit.

    Design notes:
    - Runs on its own daemon thread so Telegram's network latency or downtime
      never touches the trading threads. Workers only enqueue plain dicts via
      `BasePaperStrategyWorker.publish_trade_event`.
    - Polls the queue with a short timeout so Ctrl+C is honoured promptly, then
      flushes whatever is still queued before exiting so the final exit
      messages of the day are not lost.
    - If the token / chat id is blank it logs once and drops messages instead
      of crashing, so the runner still works with notifications half-configured.
    """

    def __init__(
        self,
        event_queue: queue.Queue,
        stop_event: threading.Event,
        bot_token: str,
        chat_id: str,
    ):
        super().__init__(name="TelegramThread", daemon=True)
        self.event_queue = event_queue
        self.stop_event = stop_event
        self.bot_token = str(bot_token or "")
        self.chat_id = str(chat_id or "")
        self.log = logging.getLogger(f"{LOGGER_NAME}.telegram")
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        self.sent_count = 0
        self.failed_count = 0

    def run(self) -> None:
        if not self.bot_token or not self.chat_id:
            self.log.warning(
                "Telegram notifier started without a bot token / chat id; messages "
                "will be dropped. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in "
                "Dependencies/.env to enable."
            )
        self.log.info("Starting Telegram notifier worker (chat_id=%s).", self.chat_id or "UNSET")
        while not self.stop_event.is_set():
            try:
                event = self.event_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            self._handle_event(event)
        # Flush anything still queued so end-of-day exits are not lost.
        self._drain_remaining()
        self.log.info(
            "Telegram notifier exited. Sent=%d Failed=%d.", self.sent_count, self.failed_count
        )

    def _drain_remaining(self) -> None:
        while True:
            try:
                event = self.event_queue.get_nowait()
            except queue.Empty:
                return
            self._handle_event(event)

    def _handle_event(self, event: dict) -> None:
        try:
            text = format_trade_message(event)
        except Exception as exc:
            self.failed_count += 1
            self.log.warning("Could not format trade event %s: %s", event, exc)
            return
        self._send(text)

    def _send(self, text: str) -> None:
        if not self.bot_token or not self.chat_id:
            return
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        for attempt in range(1, 4):
            try:
                response = requests.post(self.api_url, json=payload, timeout=10)
                if response.status_code == 200:
                    self.sent_count += 1
                    return
                self.log.warning(
                    "Telegram API returned HTTP %s on attempt %d: %s",
                    response.status_code,
                    attempt,
                    redact_text(response.text[:300], (self.bot_token,)),
                )
            except Exception as exc:
                self.log.warning(
                    "Telegram send error on attempt %d: %s",
                    attempt,
                    redact_text(exc, (self.bot_token,)),
                )
            if attempt < 3:
                self.stop_event.wait(1.5 * attempt)
        self.failed_count += 1


def _publish_eod_summary(workers, event_queue) -> None:
    """
    Log the cumulative paper P&L per strategy worker and, when Telegram is
    enabled, enqueue an end-of-day summary for the notifier to post.

    Called once on a clean end of day (every worker has exited on its own via
    square-off / max-loss, so each `realized_pnl` is final). The Telegram
    worker is still alive at this point, so it consumes the event before the
    shutdown join flushes it. Delivery is a no-op when `event_queue` is None
    (notifications disabled); the local log line is still written.
    """
    rows = []
    total_pnl = 0.0
    total_trades = 0
    for worker in workers:
        pnl = _safe_float(getattr(worker, "realized_pnl", 0.0), 0.0)
        trades = _to_int_safe(getattr(worker, "completed_trades", 0), 0)
        mode_getter = getattr(worker, "session_execution_mode", None)
        if callable(mode_getter):
            worker_mode = mode_getter()
        else:
            worker_mode = "LIVE" if getattr(worker, "live_trading", False) else "PAPER"
        rows.append(
            {"strategy": worker.strategy_name, "pnl": pnl, "trades": trades, "mode": worker_mode}
        )
        total_pnl += pnl
        total_trades += trades

    overall_mode = _combined_execution_mode(row["mode"] for row in rows)
    logger.info(
        "END-OF-DAY cumulative %s P&L across %d workers = %.2f over %d trade(s).",
        overall_mode,
        len(workers),
        total_pnl,
        total_trades,
    )
    if event_queue is None:
        return
    try:
        event_queue.put_nowait(
            {
                "action": "EOD_SUMMARY",
                "rows": rows,
                "total_pnl": total_pnl,
                "total_trades": total_trades,
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "mode": overall_mode,
            }
        )
    except Exception:
        logger.warning("Could not enqueue the end-of-day Telegram summary (queue full?).")


# =============================================================================
# END-OF-DAY GOOGLE SHEET P&L (per-strategy, with month backfill)
# =============================================================================
# After every worker has exited on a clean end of day, parse the day's log for
# each strategy's realised P&L and write it into the tracker Google Sheet: rows
# are strategies (column A), columns are calendar days of the month. Today's cell
# is (over)written; earlier-this-month cells that are still blank are backfilled
# from the (append-mode) log, so a missed day fills itself in on a later run.
#
# Auth is OAuth "user token" via gspread: set GSHEET_ID and point
# GSHEET_OAUTH_CLIENT_FILE at a Desktop OAuth client JSON; the first run opens a
# browser for consent and caches the token at GSHEET_OAUTH_TOKEN_FILE. The whole
# step is a guarded no-op (logs a warning) if unconfigured or on any error, so it
# never disturbs shutdown.

# Worker strategy_name -> exact sheet row label (column A). A strategy whose row
# is absent is skipped with a warning (e.g. split the sheet's "Stochastic
# Supertrend" row into the two labels below so all strategies map 1:1).
_PNL_SHEET_ROW_LABELS = {
    "Renko": "Renko Strategy",
    "EMA": "EMA Strategy",
    "HeikinAshi": "Heikin Ashi Strategy",
    "ProfitShooter": "Profit Shooter Strategy",
    "Goldmine": "Goldmine Strategy",
    "MoneyMachine": "Money Machine Strategy",
    "OpeningStrike": "Opening Strike PCR VWAP ATR Strategy",
    "CPR": "CPR Strategy",
    "CPRAlgo3": "CPR Algo 3 Strategy",
    "CPRAlgo4": "CPR Algo 4 Strategy",
    # CPR AI uses three physical rows: this base label for PAPER plus the
    # automatically suffixed ``[LIVE]`` and ``[MIXED]`` rows. Keeping modes
    # separate prevents broker-backed results from contaminating paper history.
    "CPR AI": "CPR AI Agent Strategy",
    "SMA Crossover": "SMA Crossover Strategy",
    "Bollinger Bands": "Bollinger Bands Strategy",
    "Keltner Squeeze": "Keltner Squeeze Strategy",
    "Mean Reversion Zscore": "Mean Reversion Z-score Strategy",
    "ML Ensemble": "ML Ensemble Strategy",
    "Multi Timeframe": "Multi-Timeframe Strategy",
    "Opening Range Breakout": "Opening Range Breakout Strategy",
    "Parabolic SAR": "Parabolic SAR Strategy",
    "RSI Divergence": "RSI Divergence Strategy",
    "RSI Reversal": "RSI Reversal Strategy",
    "Stochastic Oscillator": "Stochastic Oscillator Strategy",
    "Supertrend": "Supertrend Strategy",
    "Volatility Breakout": "Volatility Breakout Strategy",
    "Regime Adaptive": "Regime Adaptive Strategy",
    "SupertrendBullish": "Supertrend Bullish Strategy",
    "DonchianBearish": "Donchian Bearish Strategy",
    "Delta20Hedged": "Delta 0.2 Hedged Spread Strategy",
    "LongStrangle": "Long Strangle Strategy",
    # Optional SL Hunting agent; this label is mapped only when the agent runs.
    "SL Hunting AI": "SL Hunting AI Agent Strategy",
}

_PNL_LOG_LINE_RE = re.compile(r"RealizedPnL=(-?\d+(?:\.\d+)?)")
_PNL_MODE_RE = re.compile(r"\bMode=(PAPER|LIVE|MIXED)\b")
# Trade count from the same summary line. Used to stop a RESTARTED runner erasing
# a finished session: on 2026-08-03 the process was restarted at ~15:29 and every
# worker immediately logged "Trades=0 | RealizedPnL=0.00" at square-off, seven
# minutes after the real figures. Under plain last-write-wins those zeros would
# overwrite a full trading day.
_PNL_TRADES_RE = re.compile(r"\bTrades=(\d+)\b")
# Only result-summary lines inside this window are used for the sheet. Covers
# max-loss during the session (from 9:15) through shutdown, while ignoring
# after-market test runs that log fresh summaries at 17:00+.
#
# The end is the market close. It was 15:21 until 2026-08-03, which left only
# ONE MINUTE of margin after the 15:20 the summaries normally land at -- and that
# day shutdown ran a little late, so 53 of the 54 summary lines fell outside the
# window and were silently discarded. Exactly one cell reached the Sheet (SL
# Hunting AI's, whose summary happened to be logged at 11:00). The guard itself
# is worth keeping: without it an evening test run would overwrite a real
# session's P&L. What was wrong was the margin, not the idea.
_PNL_LOG_WINDOW_START = (9, 15)
_PNL_LOG_WINDOW_END = (15, 30)


def _normalize_pnl_strategy_name(name: str) -> str:
    """Strip legacy 'Misc ' prefix from signal-generator thread names."""
    # Older runs logged the ported strategies as "Misc SMA Crossover", etc.;
    # newer runs drop that prefix. Removing it here means both old and new log
    # lines resolve to the same key in _PNL_SHEET_ROW_LABELS.
    return name[5:].strip() if name.startswith("Misc ") else name


def _asctime_in_pnl_window(asctime: str) -> bool:
    """True when the log timestamp falls in the trading-day P&L window (inclusive)."""
    try:
        # A log timestamp looks like "2026-06-09 15:18:07,420". Characters 11..15
        # are exactly the "HH:MM" portion, so slice those out and split on ":".
        time_part = asctime.strip()[11:16]
        hour, minute = (int(part) for part in time_part.split(":", 1))
    except (ValueError, IndexError):
        # If the timestamp is malformed we can't place it, so treat it as outside
        # the window (safer to skip a line than to mis-date a P&L figure).
        return False
    # Turn the window edges and the line's own time into "minutes since midnight"
    # so the in-window test is a single, easy integer range comparison.
    start_minutes = _PNL_LOG_WINDOW_START[0] * 60 + _PNL_LOG_WINDOW_START[1]
    end_minutes = _PNL_LOG_WINDOW_END[0] * 60 + _PNL_LOG_WINDOW_END[1]
    current_minutes = hour * 60 + minute
    return start_minutes <= current_minutes <= end_minutes


def _parse_eod_pnl_by_day(log_path, today_str: str | None = None) -> dict:
    """
    Parse the runner's log for each strategy's end-of-day realised P&L per day.

    Reads the per-strategy "Result summary | Mode=<mode> | ... RealizedPnL=<pnl>"
    lines that every worker logs at square-off / max-loss. Legacy "Paper summary"
    rows remain readable as PAPER. The log format is
    "<asctime> | <level> | <threadName> | <message>", and threadName is
    "<strategy_name>Thread", so we recover the date (from asctime), the strategy
    (from the thread name), and the figure. Returns {"YYYY-MM-DD":
    {strategy_name: pnl}} (last line wins per strategy/day). The log is opened in
    append mode, so it spans multiple days -- which is what enables month backfill.

    Only lines whose timestamp falls in 9:15-15:21 are considered, so after-market
    test runs do not overwrite real session P&L. Legacy thread names prefixed with
    "Misc " are normalized before lookup in _PNL_SHEET_ROW_LABELS.
    """
    # date -> strategy -> {"pnl", "mode", "trades"}. The previous annotation
    # said the innermost value was a float, which never matched what the rows
    # below actually store.
    result: dict[str, dict[str, dict[str, Any]]] = {}
    # Summary lines for TODAY that the window threw away. Counted so the drop can
    # announce itself: on 2026-08-03 a late shutdown put 53 of 54 summaries past
    # the cutoff and the only symptom was a Google Sheet that quietly stayed blank.
    skipped_today = 0
    if today_str is None:
        today_str = datetime.now().date().isoformat()
    try:
        # A missing log (e.g. a brand-new machine) just means "no figures yet".
        if not Path(log_path).exists():
            return result
        # errors="replace" stops one stray non-UTF-8 byte from aborting the parse.
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                # Cheap pre-filter: skip everything that isn't a P&L summary line
                # before doing the costlier split/regex work below.
                is_legacy_paper = "Paper summary" in line
                is_mode_result = "Result summary" in line
                if (not is_legacy_paper and not is_mode_result) or "RealizedPnL=" not in line:
                    continue
                # Break into the 4 log fields. maxsplit=3 keeps the message intact
                # even if the message itself contains " | ".
                parts = line.split(" | ", 3)
                if len(parts) < 4:
                    continue
                asctime, _level, thread_name, message = parts
                # Ignore lines logged outside trading hours (e.g. an after-market
                # test run) so they can't overwrite the real session's figures.
                if not _asctime_in_pnl_window(asctime):
                    if asctime.strip()[:10] == today_str:
                        skipped_today += 1
                    continue
                # The date is the first 10 chars of asctime: "YYYY-MM-DD".
                date_str = asctime.strip()[:10]
                if len(date_str) != 10 or date_str[4] != "-":
                    continue
                # threadName is "<strategy_name>Thread"; drop the suffix to get the
                # strategy, then strip any legacy "Misc " prefix so it matches a row.
                thread_name = thread_name.strip()
                if not thread_name.endswith("Thread"):
                    continue
                strategy = _normalize_pnl_strategy_name(
                    thread_name[: -len("Thread")].strip()
                )
                # Pull the number out of "...RealizedPnL=1234.5..." via the regex.
                match = _PNL_LOG_LINE_RE.search(message)
                if not match:
                    continue
                mode = "PAPER"
                if is_mode_result:
                    mode_match = _PNL_MODE_RE.search(message)
                    if not mode_match:
                        continue
                    mode = mode_match.group(1)
                trades_match = _PNL_TRADES_RE.search(message)
                trades = int(trades_match.group(1)) if trades_match else 0
                try:
                    # Last write wins: a later summary for the same strategy/day
                    # (e.g. a re-entry's final line) overwrites the earlier one --
                    # EXCEPT when the later line reports FEWER trades. A restarted
                    # runner logs "Trades=0" for every worker as soon as it reaches
                    # square-off, and those empty summaries must never erase the
                    # session that already happened. Equal counts still overwrite,
                    # so a genuine final line for the same run wins as before, and
                    # a strategy that really did nothing still records 0.00.
                    previous = result.setdefault(date_str, {}).get(strategy)
                    if previous is not None and trades < previous.get("trades", 0):
                        continue
                    result[date_str][strategy] = {
                        "pnl": float(match.group(1)),
                        "mode": mode,
                        "trades": trades,
                    }
                except ValueError:
                    continue
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not parse P&L from the log file: %s", exc)
    if skipped_today:
        # Loud on purpose. The failure mode this replaces was invisible: the run
        # looked clean and the Sheet simply did not fill in.
        logger.warning(
            "P&L SHEET: %d of today's result-summary lines fell OUTSIDE the "
            "%02d:%02d-%02d:%02d window and were IGNORED, so those strategies will "
            "not reach the Google Sheet. The figures are still in the log. This "
            "usually means shutdown ran late; re-running the summary writer inside "
            "the window will backfill them.",
            skipped_today,
            _PNL_LOG_WINDOW_START[0],
            _PNL_LOG_WINDOW_START[1],
            _PNL_LOG_WINDOW_END[0],
            _PNL_LOG_WINDOW_END[1],
        )
    return result


def _compute_pnl_sheet_updates(values, pnl_by_day, today_str):
    """
    Pure helper: decide which sheet cells to write (no I/O).

    INPUT:
      values     - the worksheet's current contents as a list of row-lists.
      pnl_by_day - {"YYYY-MM-DD": {strategy_name: pnl}} (from the log).
      today_str  - today's date "YYYY-MM-DD".

    Layout: row 0 holds the date column headers; column 0 holds strategy labels.
    Rule: only the current calendar month is touched; today's cell is always
    (over)written; an earlier day's cell is written only when it is currently
    blank (so manual edits and already-filled days are never clobbered).

    Returns (updates, unmatched): updates is a list of (row_idx, col_idx, value)
    with 0-based indices; unmatched is the sorted strategy names with no sheet row.
    """
    # An empty sheet (no header row) means there's nothing to line up against.
    if not values:
        return [], []
    # Build "date -> column index" from the header row, accepting only cells that
    # look exactly like YYYY-MM-DD so stray header text is ignored.
    header = values[0]
    date_to_col = {}
    for col_idx, cell in enumerate(header):
        text = str(cell).strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            date_to_col[text] = col_idx
    # Build "row label -> row index" from column A. First occurrence wins, so a
    # duplicate label further down can't hijack the row we write to.
    label_to_row = {}
    for row_idx, row in enumerate(values):
        if not row:
            continue
        label = str(row[0]).strip()
        if label and label not in label_to_row:
            label_to_row[label] = row_idx

    updates = []
    unmatched = set()
    # Restrict everything to the current month so backfill can't wander into a
    # previous month that happens to share day-of-month columns.
    current_month = today_str[:7]
    for date_str, per_strategy in pnl_by_day.items():
        # Skip days outside this month, or days the sheet has no column for.
        if date_str[:7] != current_month or date_str not in date_to_col:
            continue
        col_idx = date_to_col[date_str]
        for strategy, result_record in per_strategy.items():
            # Map the code's strategy name to the sheet's exact row label.
            base_label = _PNL_SHEET_ROW_LABELS.get(strategy)
            if isinstance(result_record, dict):
                pnl = result_record.get("pnl")
                mode = str(result_record.get("mode", "")).strip().upper()
                if mode not in {"PAPER", "LIVE", "MIXED"} or pnl is None:
                    # A record with no "pnl" is as malformed as one with no
                    # recognisable mode, and is reported the same way rather
                    # than raising later inside float().
                    unmatched.add(strategy)
                    continue
            else:
                # Backward-compatible input for older callers/tests: numeric
                # records came from the legacy Paper-summary parser.
                pnl = result_record
                mode = "PAPER"
            # Keep the existing paper rows intact. Live and mixed results require
            # distinct numeric rows so broker P&L can never contaminate the paper
            # tracker's historical series.
            if base_label is None:
                # No mapping, or the sheet is missing that row -> report it.
                unmatched.add(strategy)
                continue
            label = base_label if mode == "PAPER" else f"{base_label} [{mode}]"
            if label not in label_to_row:
                # Live and mixed modes use dedicated rows. If the operator has
                # not added that row yet, warn instead of overwriting paper P&L.
                unmatched.add(strategy)
                continue
            row_idx = label_to_row[label]
            # Read whatever is already in the target cell (a short row counts as
            # blank, since the cell hasn't been created yet).
            existing = ""
            if col_idx < len(values[row_idx]):
                existing = str(values[row_idx][col_idx]).strip()
            # Today's cell is always written; earlier days are only *backfilled*
            # when blank, so a value already on the sheet is never overwritten.
            if date_str == today_str or existing == "":
                updates.append((row_idx, col_idx, round(float(pnl), 2)))
    return updates, sorted(unmatched)


def _diagnose_empty_sheet_update(values, pnl_by_day, today_str, month_tab):
    """Explain WHY a sheet update produced no cells, or None if that is normal.

    OPS-002. An empty update used to log one bland INFO line, "nothing to write",
    which is indistinguishable from a genuinely quiet day. On 2026-09-01 that hid
    a real failure for a whole session: the new "September 2026" tab had been
    copied from August and still carried 2026-08-01..2026-08-30 as its date
    headers, so `_compute_pnl_sheet_updates` skipped every day at

        if date_str[:7] != current_month or date_str not in date_to_col: continue

    -- today for the missing column, August for the wrong month. Both `updates`
    and `unmatched` came back empty, because `unmatched` only tracks strategy ROW
    labels and the loop never reached the strategy inner loop. Nothing warned.

    This is the SAME failure mode `_parse_eod_pnl_by_day` already records for the
    time window ("the only symptom was a Google Sheet that quietly stayed blank"),
    and it is more likely, because it recurs at EVERY month boundary rather than
    on an unusual shutdown.

    Returns a warning string when the emptiness is a fault the operator must fix,
    and None when there was genuinely nothing to write.
    """
    if not values:
        return (
            f"Google Sheet P&L update wrote nothing: the {month_tab!r} tab is EMPTY "
            "(no header row), so there is nothing to line figures up against. Add "
            "the date header row and the strategy row labels."
        )
    header = values[0]
    date_columns = {
        str(cell).strip()
        for cell in header
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(cell).strip())
    }
    if today_str in pnl_by_day and today_str not in date_columns:
        sample = ", ".join(sorted(date_columns)[:3]) or "none"
        return (
            f"Google Sheet P&L update wrote nothing: today ({today_str}) has "
            f"{len(pnl_by_day[today_str])} strategy figures, but the {month_tab!r} "
            f"tab has NO column headed {today_str!r} (its date columns start: "
            f"{sample}). This is the month-boundary trap -- a new tab copied from "
            "the previous month keeps the old date headers. Relabel the header "
            "row, and the next run backfills today automatically."
        )
    return None


def _update_pnl_google_sheet() -> bool:
    """
    End-of-day: write each strategy's realised P&L into the current month's tab of
    the tracker Google Sheet (today's column, plus blank earlier-this-month cells
    backfilled from the log).

    Guarded no-op: if GSHEET_ID is unset, gspread is missing, the log has no
    figures, or anything goes wrong, it logs a warning and returns ``False``
    without disturbing shutdown.  ``True`` means a real batch of cells reached
    the configured Sheet; callers use that separate fact in session-state
    metadata rather than treating every orderly process exit as "published".
    """
    # Step 1: bail out early (and quietly) when the feature isn't configured.
    sheet_id = _env_str("GSHEET_ID", "")
    if not sheet_id:
        logger.info("Google Sheet P&L update skipped (GSHEET_ID not set in .env).")
        return False

    # Step 2: turn the log into {day: {strategy: pnl}}. No figures -> nothing to do.
    pnl_by_day = _parse_eod_pnl_by_day(LOG_FILE)
    if not pnl_by_day:
        logger.info("Google Sheet P&L update skipped (no per-strategy P&L found in the log).")
        return False

    # Step 3: gspread is an optional dependency, so import it lazily and treat a
    # missing install as a skip rather than a crash.
    try:
        import gspread
    except ImportError:
        logger.warning(
            "Google Sheet P&L update skipped: gspread not installed "
            "(pip install gspread). The figures are still in the log."
        )
        return False

    def _attempt() -> bool:
        # Step 4: authenticate with the cached OAuth user token. The very first
        # run opens a browser for consent and writes the token file; later runs
        # reuse (and silently refresh) it.
        client_file = _env_str(
            "GSHEET_OAUTH_CLIENT_FILE",
            str(ROOT_DIR / "Dependencies" / "gsheet_oauth_client.json"),
        )
        token_file = _env_str(
            "GSHEET_OAUTH_TOKEN_FILE",
            str(ROOT_DIR / "Dependencies" / "gsheet_oauth_token.json"),
        )
        gc = gspread.oauth(
            credentials_filename=client_file,
            authorized_user_filename=token_file,
            scopes=["https://www.googleapis.com/auth/spreadsheets"],
        )
        # Step 5: the tracker keeps one tab per month ("May 2026", "June 2026", ...),
        # so select the current month's tab by name (not just the first sheet) and
        # read it in full, letting the pure helper line figures up against its own
        # rows/columns. If this month's tab doesn't exist yet, skip with a clear note.
        spreadsheet = gc.open_by_key(sheet_id)
        month_tab = datetime.now().strftime("%B %Y")
        try:
            worksheet = spreadsheet.worksheet(month_tab)
        except gspread.WorksheetNotFound:
            logger.warning(
                "Google Sheet P&L update skipped: no '%s' tab in the spreadsheet "
                "(add a tab for the new month).",
                month_tab,
            )
            return False
        values = worksheet.get_all_values()
        today_str = datetime.now().strftime("%Y-%m-%d")
        # Step 6: work out the exact cells to write (no network I/O in here).
        updates, unmatched = _compute_pnl_sheet_updates(values, pnl_by_day, today_str)
        if unmatched:
            # A strategy with no row on the sheet is reported, never invented.
            logger.warning(
                "Google Sheet P&L: no matching row for %s -- add the corresponding "
                "strategy label in column A of the sheet (see _PNL_SHEET_ROW_LABELS).",
                ", ".join(unmatched),
            )
        if not updates:
            # OPS-002: distinguish a quiet day from a broken sheet. See
            # `_diagnose_empty_sheet_update` for the 2026-09-01 incident.
            problem = _diagnose_empty_sheet_update(
                values, pnl_by_day, today_str, month_tab
            )
            if problem:
                logger.warning("%s", problem)
            else:
                logger.info("Google Sheet P&L update: nothing to write.")
            return False
        # Step 7: gspread's Cell is 1-based, our tuples are 0-based, so add 1 to
        # each. One batched update_cells call is far fewer API hits than writing
        # cells one by one; USER_ENTERED makes Sheets store the value as a number.
        cells = [gspread.Cell(row + 1, col + 1, value) for (row, col, value) in updates]
        # Passed as the documented STRING, not gspread.utils.ValueInputOption:
        # reaching through `gspread.utils` raises AttributeError against the
        # suite's fake gspread module, and this writer treats that as a
        # transient failure and retries -- which is how the enum version got
        # caught. gspread accepts the plain string; only its stubs insist on
        # the enum, so the ignore is narrowed to exactly that argument.
        worksheet.update_cells(
            cells,
            value_input_option="USER_ENTERED",  # type: ignore[arg-type]
        )
        logger.info(
            "Google Sheet P&L updated: %d cell(s) written (today=%s).", len(cells), today_str
        )
        return True

    # OPS-001: one transient Google/network hiccup used to skip the day's write
    # entirely. Take a few slow attempts (this runs AFTER the session, so a
    # short sleep costs nothing) before the existing non-fatal give-up. The
    # skip paths inside _attempt (missing tab, nothing to write) return
    # normally and are never retried.
    attempts = 3
    retry_delay_seconds = 5.0
    for attempt in range(1, attempts + 1):
        try:
            return _attempt()
        except Exception as exc:
            if attempt < attempts:
                logger.warning(
                    "Google Sheet P&L update attempt %d/%d failed (%r); retrying in %.0fs.",
                    attempt, attempts, exc, retry_delay_seconds,
                )
                time.sleep(retry_delay_seconds)
                continue
            # gspread turns some API failures (e.g. a 403 when the Google Sheets API
            # is disabled for the project, or the account can't access the sheet)
            # into a *bare* exception whose str() is empty -- which would log a
            # blank reason. Use %r + exc_info so the type and the full chained
            # traceback (which carries Google's own message and fix URL) are shown.
            logger.warning(
                "Google Sheet P&L update failed (non-fatal): %r", exc, exc_info=True
            )
    return False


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
            package
            for package in ("openai_codex", "mcp", "pydantic")
            if importlib.util.find_spec(package) is None
        ]
        if missing:
            errors.append(
                "CPR AI optional runtime is incomplete; missing: "
                + ", ".join(missing)
                + "."
            )
    return tuple(errors)


_RISK_BUDGET_PREFIXES = frozenset(
    {"PROFIT_SHOOTER", "GOLDMINE", "MONEY_MACHINE", "SL_HUNTING"}
)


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

    ltp_age_bound = globals().get("MARKET_DATA_MAX_LTP_AGE_SECONDS")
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
        budget = globals().get(budget_name)
        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or not math.isfinite(float(budget))
            or float(budget) <= 0
        ):
            errors.append(f"resolved {budget_name} must be finite and positive")
        max_lots_name = f"{normalized_prefix}_MAX_LOTS"
        max_lots = globals().get(max_lots_name)
        if (
            isinstance(max_lots, bool)
            or not isinstance(max_lots, int)
            or max_lots <= 0
        ):
            errors.append(f"resolved {max_lots_name} must be a positive integer")

    if normalized_prefix == "SL_HUNTING":
        cooldown = globals().get("SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES")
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
        exit_mode_raw = globals().get("CPR_ALGO4_EXIT_MODE_RAW")
        if exit_mode_raw not in CPR_ALGO4_LOGIC.EXIT_MODES:
            errors.append("CPR_ALGO4_EXIT_MODE must be TARGET or TRAIL")
        config_error = globals().get("CPR_ALGO4_CONFIG_ERROR")
        if config_error:
            errors.append(f"CPR Algo 4 configuration was rejected: {config_error}")
        entry_cutoff = (
            globals().get("CPR_ALGO4_ENTRY_CUTOFF_HOUR"),
            globals().get("CPR_ALGO4_ENTRY_CUTOFF_MINUTE"),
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

    return tuple(dict.fromkeys(errors))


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


def _declared_carried_legs() -> tuple[dict[tuple[str, str], int] | None, str]:
    """The carried legs the account audit may excuse, plus an evidence note.

    Returns ``(None, "")`` when ``LIVE_TOLERATE_DECLARED_CARRIED_LEGS`` is off:
    the audit then runs exactly as it always has.

    Otherwise returns ``{(symbol, "NRML"): signed quantity}`` for every leg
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

    if not LIVE_TOLERATE_DECLARED_CARRIED_LEGS:
        return None, ""
    if LIVE_PRODUCT_TYPE != "INTRADAY":
        return {}, "declared_legs=product_not_isolated"
    try:
        groups_module = importlib.import_module("Dependencies.position_groups")
        config = groups_module.load_config(Path(GROUP_MONITOR_FILE))
    except Exception:  # noqa: BLE001 - an unreadable file must tolerate nothing
        logger.error(
            "Declared carried legs could not be read from %s; none are tolerated.",
            GROUP_MONITOR_FILE,
        )
        return {}, "declared_legs=unreadable"
    declared: dict[tuple[str, str], int] = {}
    for group in config.groups:
        if group.broker != LIVE_BROKER:
            continue
        for leg in group.legs:
            if leg.product == "NRML":
                declared[(leg.symbol, "NRML")] = leg.quantity
    return declared, ""


def _audit_live_account(
    client: ExecutionClient, store: SharedMarketDataStore | None = None
) -> StartupExposureAudit:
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

    declared, note = _declared_carried_legs()
    if declared is None:
        # Switch off: the historical call, argument for argument.
        audit = audit_startup_exposure(client)
    else:
        audit = audit_startup_exposure(client, tolerated_positions=declared)
    if note:
        audit = replace(audit, evidence=(*audit.evidence, note))
    if store is not None:
        store.declared_carried_symbols = frozenset(symbol for symbol, _product in declared or {})
    return audit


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
        logger.warning(
            "Scrip master preload failed; symbols will be resolved lazily on first order."
        )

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
            config_errors = _live_config_errors(worker, prefix)
            if config_errors:
                logger.error(
                    "LIVE CONFIG INVALID for %s; forcing this strategy to PAPER | %s",
                    worker.strategy_name,
                    "; ".join(config_errors),
                )
                invalid_live_evidence.extend(
                    f"{worker.strategy_name}: {error}" for error in config_errors
                )
                continue
            candidate_live_workers.append(worker)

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
        store.execution_safety.freeze_entries(
            "Requested live strategy configuration was invalid."
        )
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
        store.execution_safety.freeze_entries(
            "Startup exposure audit could not query the broker account."
        )
        return 0, audit

    if not _live_broker_login_ok(client, purpose="startup"):
        audit = StartupExposureAudit(
            safe_to_enable_live=False,
            reasons=("Broker login failed before the startup exposure audit.",),
            evidence=("broker_login=failed",),
        )
        store.startup_exposure_audit = audit
        store.execution_safety.freeze_entries(
            "Startup exposure audit could not query the broker account."
        )
        return 0, audit

    audit = _preload_and_audit_live_account(client, store)
    store.startup_exposure_audit = audit
    if not audit.safe_to_enable_live:
        store.execution_safety.freeze_entries(
            "Startup exposure audit did not prove the broker account flat."
        )
        safe_reasons = " ".join(audit.reasons) or "Account state was not proven flat."
        safe_evidence = " ".join(audit.evidence) or "startup_audit=indeterminate"
        logger.error(
            "STARTUP LIVE BLOCKED by broker exposure audit | %s | %s",
            safe_reasons,
            safe_evidence,
        )
        return 0, audit

    for worker in candidate_live_workers:
        worker.live_trading = True
        logger.warning(
            "LIVE TRADING ENABLED for %s -> real %s orders (product=%s).",
            worker.strategy_name,
            LIVE_BROKER,
            LIVE_PRODUCT_TYPE,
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


def _put_runner_alert(event_queue: queue.Queue, event: dict, what: str) -> bool:
    """Non-blocking hand-off of a runner (non-trade) alert to the notifier queue."""

    try:
        event_queue.put_nowait(event)
        return True
    except Exception:  # noqa: BLE001 - alerts must never block the runner.
        logger.warning("Could not enqueue %s.", what)
        return False


def _enqueue_live_mode_alert(
    event_queue: queue.Queue | None,
    action: str,
    strategy: str,
    detail: str,
    mode: str,
) -> None:
    """Best-effort Telegram alert for a dashboard live/paper toggle (ADR-0021).

    Goes straight onto the notifier queue, like the startup-block alert, and
    deliberately NOT through ``publish_trade_event``: a toggle is not a trade,
    so it must not reach the session-state trade list, the dashboard's
    closed-trade ledger, or the PAPER/LIVE/MIXED provenance a Sheet row uses.
    """

    if event_queue is None:
        return
    event = {
        "action": action,
        "strategy": strategy,
        "direction": detail,
        "mode": mode,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    _put_runner_alert(event_queue, event, f"the live toggle alert for {strategy}")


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
    config_errors = _live_config_errors(worker, prefix)
    if config_errors:
        return "Live config invalid: " + "; ".join(config_errors)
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
        return "Broker account not proven flat: " + (
            " ".join(audit.reasons) or "account state was indeterminate."
        )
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
                event_queue, "LIVE_MODE_REFUSED", worker.strategy_name,
                f"{current} -> LIVE refused: {refusal}", current,
            )
            return
    worker.live_mode_slot.request(live)
    _enqueue_live_mode_alert(
        event_queue, "LIVE_MODE_REQUESTED", worker.strategy_name,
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
# beside `_worker_session_state_snapshot`, rather than in `Dependencies/`,
# because it reaches into `BasePaperStrategyWorker`, `PaperPosition` and
# `SharedMarketDataStore`; a Dependencies module doing that would have to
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


@dataclass(frozen=True)
class _DashboardChartDeps:
    """Indicator callables and settings, resolved ONCE at import.

    Every callable here is the SAME object a live strategy uses, so a line on
    the chart cannot silently drift from the maths the runner trades on. They
    are injected rather than imported inside `Dependencies/dashboard_indicators.py`
    because that module is pure: it may not reach into the spaced
    `Signal Generators/` tree, and it may not read configuration.

    Frozen and allocation-free -- the builder thread only ever reads it.
    """

    stochastic_fn: Callable[..., tuple[pd.Series, pd.Series]]
    attach_session_date: Callable[[pd.DataFrame], pd.DataFrame]
    attach_session_vwap: Callable[[pd.DataFrame], pd.DataFrame]
    width_classifier: Callable[[float, float, float], str]
    resample: Callable[[pd.DataFrame, int], pd.DataFrame]
    k_period: int
    d_period: int
    smooth_k: int


def _build_dashboard_chart_deps() -> _DashboardChartDeps:
    """Resolve the strategies' own indicator helpers for the chart.

    `load_module` returns `sys.modules[name]` when a bare name is already
    loaded, and both of these are loaded by the ported signal generators, so
    this hands back the very same module objects -- NOT a second copy. Loading
    them under a prefixed alias instead would create a parallel instance and
    defeat the entire point.
    """

    misc = load_module("misc_strategy_common", SIGNAL_GEN_DIR / "misc_strategy_common.py")
    regime = load_module(
        "regime_common", SIGNAL_GEN_DIR / "Regime Adaptive Strategy" / "regime_common.py"
    )
    return _DashboardChartDeps(
        stochastic_fn=misc.stochastic,
        attach_session_date=regime.attach_session_date,
        attach_session_vwap=regime.attach_session_vwap,
        width_classifier=CPR_LOGIC.classify_daily_cpr_width,
        resample=resample_ohlc_from_1m,
        # The SAME periods the Stochastic Oscillator strategy trades on, so the
        # sub-pane shows that strategy's actual oscillator. Clamped anyway: a
        # typo in a strategy knob must not be able to break the monitor.
        k_period=min(max(int(STOCHASTIC_CONFIG.k_period), 2), 60),
        d_period=min(max(int(STOCHASTIC_CONFIG.d_period), 1), 20),
        smooth_k=min(max(int(STOCHASTIC_CONFIG.smooth_k), 1), 20),
    )


_DASHBOARD_CHART_DEPS = _build_dashboard_chart_deps()


#: Extra bars fed to the stochastic beyond what is displayed, so the first
#: visible bar is already warm instead of a run of nulls.
_DASHBOARD_INDICATOR_WARMUP_BARS = 40

#: Minutes per bar in the dashboard's higher timeframe. Several strategies
#: derive exactly this, which is why it is the one the toggle offers.
_DASHBOARD_HIGHER_TIMEFRAME_MINUTES = 5


class _DashboardChartCache:
    """Remembers the last chart series so a poll rarely copies the frame.

    `SharedMarketDataStore.get()` copies the whole ~2,200-row DataFrame, so
    calling it once a second purely to ask "is there a new candle?" would be
    the most expensive thing this dashboard does. `peek_snapshot_meta` answers
    that question for free, and the frame is copied only when the answer is
    yes.

    Four tiers, cheapest first:

    * nothing changed            -> no copy at all;
    * the forming candle moved   -> copy, refresh only the two forming bars;
    * a new minute closed        -> copy, re-serialize the 1-minute tail and
                                    its indicators, bump `series_version`;
    * a 5-minute bucket closed   -> additionally extend the 5-minute series,
                                    resampling ONLY the bucket that just
                                    closed (~9 ms) rather than the whole
                                    window (~54 ms).

    Single-threaded by contract: only the dashboard's builder thread touches
    it, which is why none of this needs a lock.
    """

    def __init__(self, max_bars: int) -> None:
        self.max_bars = max(1, int(max_bars))
        # Same span in both views, so switching timeframe does not change the
        # window the operator is looking at.
        self.max_bars_5m = max(24, math.ceil(self.max_bars / _DASHBOARD_HIGHER_TIMEFRAME_MINUTES))

        self.series: list[dict] = []
        self.series_version = 0
        self.last_bar: dict | None = None
        self.signature: tuple | None = None
        self.source_candle_ts: object = None

        # Indicator columns, aligned to `series`.
        self.vwap: list[float | None] = []
        self.stoch_k: list[float | None] = []
        self.stoch_d: list[float | None] = []
        self.vwap_is_proxy = True

        # The higher timeframe. `completed_5m` is grown a bucket at a time.
        self.completed_5m: pd.DataFrame | None = None
        self.bucket_anchor: pd.Timestamp | None = None
        self.series_5m: list[dict] = []
        self.vwap_5m: list[float | None] = []
        self.stoch_k_5m: list[float | None] = []
        self.stoch_d_5m: list[float | None] = []
        self.forming_5m: dict | None = None

        # CPR is a daily level: computed once per session, not per minute.
        self.cpr: dashboard_indicators.ChartCpr = dashboard_indicators.ChartCpr(False)
        self.cpr_key: tuple[date, int] | None = None

        # The COMPLETED sessions this store still holds, each with its own
        # band. Same cadence as `cpr`, and for the same reason.
        self.cpr_days: list[dict] = []
        self.cpr_days_key: tuple[date, date, int] | None = None


def _bar_record(row: pd.Series[Any]) -> dict:
    """One candle in the shape the charting library expects."""

    timestamp = row["timestamp"]
    return {
        # Seconds since the epoch, as lightweight-charts wants -- but the
        # library always renders a timestamp as UTC and offers no timezone
        # setting. The frame's timestamps are already naive IST wall-clock, so
        # they are labelled UTC here on purpose: the axis then reads 09:15,
        # 09:16 ... exactly as the exchange clock does. Localizing to IST
        # instead would draw the session starting at 03:45.
        "time": int(pd.Timestamp(timestamp).tz_localize("UTC").timestamp()),
        "open": round(float(row["open"]), 2),
        "high": round(float(row["high"]), 2),
        "low": round(float(row["low"]), 2),
        "close": round(float(row["close"]), 2),
    }


def _refresh_chart_indicators(
    frame: pd.DataFrame, cache: _DashboardChartCache, deps: _DashboardChartDeps
) -> None:
    """Recompute the 1-minute series and its indicator columns. Tier A.

    Runs once a minute, not once a poll. Indicators are computed over a window
    wider than the display so the leftmost visible bar is already warm, then
    `timeframe_block` right-aligns the columns to the bars.

    VWAP is computed over the DISPLAY window rather than the whole frame: it
    resets per session anyway, so the slice is equivalent and cheaper.
    """

    display = frame.tail(cache.max_bars)
    warm = frame.tail(cache.max_bars + _DASHBOARD_INDICATOR_WARMUP_BARS)

    cache.series = dashboard_indicators.bar_records(display)
    cache.series_version += 1

    # Each indicator is guarded on its own. A broken one must cost its own
    # line, not the candles: a chart with no VWAP is still worth looking at,
    # and an exception here would freeze the whole dashboard on its last good
    # document for the rest of the session.
    try:
        cache.vwap, cache.vwap_is_proxy = dashboard_indicators.session_vwap_values(
            display,
            attach_session_date=deps.attach_session_date,
            attach_session_vwap=deps.attach_session_vwap,
        )
    except Exception:  # noqa: BLE001 - reporting only
        cache.vwap, cache.vwap_is_proxy = [], True
        logger.debug("Dashboard VWAP unavailable this minute.", exc_info=True)

    try:
        cache.stoch_k, cache.stoch_d = dashboard_indicators.stochastic_values(
            warm,
            stochastic_fn=deps.stochastic_fn,
            k_period=deps.k_period,
            d_period=deps.d_period,
            smooth_k=deps.smooth_k,
        )
    except Exception:  # noqa: BLE001 - reporting only
        cache.stoch_k, cache.stoch_d = [], []
        logger.debug("Dashboard stochastic unavailable this minute.", exc_info=True)


def _refresh_chart_five_minute(
    frame: pd.DataFrame, cache: _DashboardChartCache, deps: _DashboardChartDeps
) -> None:
    """Extend the 5-minute series when a bucket closes. Tier A-prime.

    `resample_ohlc_from_1m` is used UNCHANGED -- its "completed buckets only"
    guarantee is what the 5-minute strategies stand on. It is simply fed the
    five rows of the bucket that just closed (~9 ms) instead of the whole
    window (~54 ms); the output is byte-identical either way.

    A bucket that the resampler rejects (a missing or duplicated minute) is
    absent here too, which is correct: the 5-minute strategies skipped that
    bucket as well.
    """

    minutes = _DASHBOARD_HIGHER_TIMEFRAME_MINUTES
    newest = pd.Timestamp(frame["timestamp"].iloc[-1])
    anchor = newest.floor(f"{minutes}min")
    previous = cache.bucket_anchor

    rebuild = cache.completed_5m is None or previous is None
    if previous is not None and not rebuild:
        # More than one bucket has gone by (a stall, or a restart): the
        # incremental path would silently skip the gap, so rebuild instead.
        elapsed = (anchor - previous) // pd.Timedelta(minutes=minutes)
        rebuild = not 0 <= elapsed <= 1

    if rebuild or previous is None:
        # A ROW tail, not a time window. A time window anchored to "now" reaches
        # back past midnight at the start of a session and so excludes the whole
        # previous day, leaving the 5-minute chart nearly empty every morning --
        # while the 1-minute chart beside it happily shows yesterday's close.
        # Counting rows keeps both views over the same bars. Any partial leading
        # bucket is dropped by the resampler, as it is for the strategies.
        span_rows = (cache.max_bars_5m + _DASHBOARD_INDICATOR_WARMUP_BARS) * minutes
        cache.completed_5m = deps.resample(frame.tail(span_rows), minutes)
    elif anchor != previous:
        closed = frame.loc[(frame["timestamp"] >= previous) & (frame["timestamp"] < anchor)]
        finished = deps.resample(closed, minutes)
        if not finished.empty:
            # De-duplicate on the way in. The bulk rebuild may already hold the
            # bucket this append re-derives -- when the newest minute happened
            # to complete it -- and lightweight-charts requires STRICTLY
            # ascending times: one repeat makes it silently drop bars, which
            # shows up as a chart that is mysteriously half empty.
            cache.completed_5m = (
                pd.concat([cache.completed_5m, finished], ignore_index=True)
                .drop_duplicates(subset="timestamp", keep="last")
                .sort_values("timestamp")
                .reset_index(drop=True)
                .tail(cache.max_bars_5m + _DASHBOARD_INDICATOR_WARMUP_BARS)
            )

    cache.bucket_anchor = anchor
    completed = cache.completed_5m
    if completed is None or completed.empty:
        cache.series_5m, cache.vwap_5m, cache.stoch_k_5m, cache.stoch_d_5m = [], [], [], []
        return

    display = completed.tail(cache.max_bars_5m)
    cache.series_5m = dashboard_indicators.bar_records(display)
    cache.vwap_5m, _ = dashboard_indicators.session_vwap_values(
        display,
        attach_session_date=deps.attach_session_date,
        attach_session_vwap=deps.attach_session_vwap,
    )
    cache.stoch_k_5m, cache.stoch_d_5m = dashboard_indicators.stochastic_values(
        completed,
        stochastic_fn=deps.stochastic_fn,
        k_period=deps.k_period,
        d_period=deps.d_period,
        smooth_k=deps.smooth_k,
    )


def _dashboard_chart_payload(
    store: SharedMarketDataStore,
    cache: _DashboardChartCache,
    deps: _DashboardChartDeps = _DASHBOARD_CHART_DEPS,
    instrument: str = PRIMARY_INSTRUMENT,
) -> dict:
    """The chart half of the `/api/state` document: a version and the forming bars.

    The heavy arrays live behind `/api/chart` and are refetched only when
    `series_version` moves. Everything here is deliberately small enough to
    ride along with every poll.

    One `cache` belongs to one `instrument`. Both store reads below are scoped
    to it, so all four cache tiers -- including Tier C's "signature unchanged,
    copy nothing" -- hold per instrument exactly as they did for the single one.
    A secondary instrument the feed has never published simply reports
    `NO_DATA`, which is what the page already draws before the first candle.
    """

    meta = store.peek_snapshot_meta("1", instrument=instrument)
    if meta is None:
        return {"state": "NO_DATA", "series_version": 0, "last_bar": None, "bars": 0}
    signature, source_candle_ts, _fetched_at = meta

    if signature == cache.signature:
        # TIER C. The store is never touched here, and a test pins that.
        return _chart_state_block(cache)

    snapshot = store.get("1", instrument=instrument)
    if snapshot is None or snapshot.frame.empty:
        return {"state": "NO_DATA", "series_version": cache.series_version,
                "last_bar": None, "bars": 0}

    frame = snapshot.frame
    if source_candle_ts != cache.source_candle_ts or not cache.series:
        # TIER A, once a minute.
        _refresh_chart_indicators(frame, cache, deps)
        # The higher timeframe and CPR are each expendable: losing one leaves
        # the other two panes intact rather than blanking the chart.
        try:
            _refresh_chart_five_minute(frame, cache, deps)
        except Exception:  # noqa: BLE001 - reporting only
            logger.debug("Dashboard 5-minute series unavailable this minute.", exc_info=True)
        try:
            _refresh_chart_cpr(frame, cache, deps)
        except Exception:  # noqa: BLE001 - reporting only
            logger.debug("Dashboard CPR unavailable this minute.", exc_info=True)
        # Its own guard: losing the back days must not cost today's band too.
        try:
            _refresh_chart_cpr_days(frame, cache)
        except Exception:  # noqa: BLE001 - reporting only
            logger.debug("Dashboard back-day CPR unavailable this minute.", exc_info=True)
        cache.source_candle_ts = source_candle_ts

    # TIER B, at most once a poll: only the two forming bars move.
    cache.last_bar = _bar_record(frame.iloc[-1])
    cache.forming_5m, _anchor = dashboard_indicators.forming_bucket(
        frame, timeframe_minutes=_DASHBOARD_HIGHER_TIMEFRAME_MINUTES
    )
    cache.signature = signature
    return _chart_state_block(cache)


def _refresh_chart_cpr(
    frame: pd.DataFrame, cache: _DashboardChartCache, deps: _DashboardChartDeps
) -> None:
    """Recompute CPR only when the session it is derived from changes.

    A daily level does not move intraday, so this runs about once per session
    rather than once per minute.
    """

    today = frame["timestamp"].iloc[-1].date()
    key = (today, len(frame))
    if cache.cpr_key is not None and cache.cpr_key[0] == today and cache.cpr.available:
        return
    cache.cpr = dashboard_indicators.chart_cpr(frame, width_classifier=deps.width_classifier)
    cache.cpr_key = key


def _live_day_ladder(frame: pd.DataFrame) -> list[dict]:
    """CPR bands for the completed sessions in the runner's own store.

    The chart's stored ladder is built once, from the history CSV, and that
    file is only as fresh as the last `algo.py fetch-data`. The store is seeded
    over REST with `INTRADAY_LOOKBACK_DAYS` of history, so by the end of a week
    the chart is drawing candles for days the ladder has never heard of. Those
    days are what this fills.

    Built by `dashboard_history.day_segments` -- the SAME shift-and-aggregate
    the CSV ladder uses, so the two can only ever differ in the frame they read.

    Two exclusions, both deliberate:

    * a leading PARTIAL session, whose high and low describe only the part of
      the day the store happens to reach back to. Nothing marks it as partial
      once it is a number, and the very next band would take its levels from
      it. The CSV path needs no such guard because a downloaded session is
      whole;
    * TODAY, whose band the page already draws from the live `cpr` block --
      the one its caption describes.
    """

    clipped = dashboard_history.clip_to_session(frame)
    if clipped.empty:
        return []

    dates = clipped["timestamp"].dt.date
    first = dates.iloc[0]
    if clipped.loc[dates == first, "timestamp"].iloc[0].time() > dashboard_indicators.CPR_SESSION_START:
        clipped = clipped.loc[dates != first].reset_index(drop=True)
        if clipped.empty:
            return []
        dates = clipped["timestamp"].dt.date

    today = str(dates.iloc[-1])
    return [band for band in dashboard_history.day_segments(clipped) if band["date"] != today]


def _refresh_chart_cpr_days(frame: pd.DataFrame, cache: _DashboardChartCache) -> None:
    """Recompute the store's own day ladder only when its sessions change.

    Keyed on the frame's first and last date and how many sessions lie between
    them, so it runs when a session opens or an old one rolls off the tail --
    about once a day -- rather than once a minute.
    """

    dates = frame["timestamp"].dt.date
    key = (dates.iloc[0], dates.iloc[-1], int(dates.nunique()))
    if cache.cpr_days_key == key:
        return
    cache.cpr_days = _live_day_ladder(frame)
    cache.cpr_days_key = key


def _chart_state_block(cache: _DashboardChartCache) -> dict:
    """The small per-poll block. No frame, no arrays -- just what moves."""

    return {
        "state": "OK" if cache.series else "NO_DATA",
        "series_version": cache.series_version,
        "last_bar": cache.last_bar,
        "last_bar_5m": cache.forming_5m,
        "bars": len(cache.series),
        "bars_5m": len(cache.series_5m),
    }


def _dashboard_chart_instruments() -> tuple[str, ...]:
    """Instruments the chart offers, primary first.

    The primary always. The secondary only when it is switched on, so with the
    knob off the document, the publisher and the page all look exactly as they
    did before a second instrument existed.
    """

    if DASHBOARD_BANKNIFTY_ENABLED:
        return (PRIMARY_INSTRUMENT, SECONDARY_INSTRUMENT)
    return (PRIMARY_INSTRUMENT,)


def _dashboard_history_instruments() -> dict[str, Path]:
    """Which instruments' back-history to load, and from where.

    The primary always; the secondary only when the chart is actually offering
    it, because the second file costs another ~29 seconds and ~63 MB of RSS and
    an operator who will not look at it should not pay for it.
    """

    wanted = [PRIMARY_INSTRUMENT]
    if DASHBOARD_BANKNIFTY_ENABLED:
        wanted.append(SECONDARY_INSTRUMENT)
    return {name: DASHBOARD_HISTORY_CSVS[name] for name in wanted}


def _dashboard_history_pages() -> dict[str, bytes]:
    """Read each history CSV and render its pages, ready for the transport.

    Runs ONCE, on the dashboard's own builder thread, after the first live
    payload is already on screen. Nothing here touches the market-data store, a
    worker, the broker or the session state -- it opens files -- so the
    dashboard's safety contract is untouched by it.

    The resampler is the strategies' OWN `resample_ohlc_from_1m`, the same
    object the live chart uses. Two resamplers would eventually disagree about a
    bucket boundary and the chart would show a seam exactly where history meets
    the live session.

    The PRIMARY instrument is loaded first, so its scroll-back is ready at the
    measured ~29.5 seconds exactly as it was before a second instrument existed;
    the secondary's pages land after. One instrument's missing or unreadable CSV
    costs only that instrument's scroll-back.
    """

    pages: dict[str, bytes] = {}
    for instrument, path in _dashboard_history_instruments().items():
        history = dashboard_history.build_history(
            path=path,
            renderer=dashboard_snapshot.render_document_bytes,
            resample=_DASHBOARD_CHART_DEPS.resample,
            higher_timeframe_minutes=_DASHBOARD_HIGHER_TIMEFRAME_MINUTES,
            stochastic_fn=_DASHBOARD_CHART_DEPS.stochastic_fn,
            stochastic_settings={
                "k_period": _DASHBOARD_CHART_DEPS.k_period,
                "d_period": _DASHBOARD_CHART_DEPS.d_period,
                "smooth_k": _DASHBOARD_CHART_DEPS.smooth_k,
            },
        )
        if not history.available:
            logger.info(
                "Monitoring dashboard %s chart history unavailable (%s); that "
                "instrument shows the live session only. Run `python algo.py "
                "fetch-data --index %s` to populate it.",
                instrument,
                history.unavailable_reason,
                instrument.lower(),
            )
            continue

        # What actually loaded, not just how many pages: the date range is the
        # part an operator can check against what they expected to download.
        logger.info(
            "Monitoring dashboard %s chart history ready: %s.",
            instrument,
            history.describe(),
        )
        pages.update(dashboard_history.page_map(history, instrument=instrument))
    return pages


def _dashboard_chart_series(
    cache: _DashboardChartCache,
    deps: _DashboardChartDeps = _DASHBOARD_CHART_DEPS,
    instrument: str = PRIMARY_INSTRUMENT,
) -> dict:
    """The full `/api/chart` payload: both timeframes, their indicators, and CPR.

    Read straight out of the cache the state document already filled, so this
    touches neither the store nor its lock. The builder thread calls it only
    when `series_version` has moved -- once a minute rather than once a poll.

    BOTH timeframes ride in one payload on purpose: the toggle then switches
    instantly from data the browser already holds, so it has no way to fail,
    and the transport keeps its single publisher slot and zero-argument
    builder.
    """

    timeframes = {
        "1": dashboard_indicators.timeframe_block(
            minutes=1,
            bars=cache.series,
            vwap=cache.vwap,
            stoch_k=cache.stoch_k,
            stoch_d=cache.stoch_d,
        ),
        str(_DASHBOARD_HIGHER_TIMEFRAME_MINUTES): dashboard_indicators.timeframe_block(
            minutes=_DASHBOARD_HIGHER_TIMEFRAME_MINUTES,
            bars=cache.series_5m,
            vwap=cache.vwap_5m,
            stoch_k=cache.stoch_k_5m,
            stoch_d=cache.stoch_d_5m,
            forming_from=(cache.forming_5m or {}).get("time"),
        ),
    }
    return dashboard_indicators.chart_document(
        series_version=cache.series_version,
        instrument=instrument,
        timeframes=timeframes,
        cpr=cache.cpr,
        cpr_days=cache.cpr_days,
        vwap_is_proxy=cache.vwap_is_proxy,
        stochastic_settings={
            "k_period": deps.k_period,
            "d_period": deps.d_period,
            "smooth_k": deps.smooth_k,
        },
    )


def _dashboard_feed_view(store: SharedMarketDataStore) -> dict:
    """Feed freshness, derived only from observation.

    Deliberately NOT `market_data_health.snapshot()`: that call mutates the
    healthy-streak and unhealthy-since fields feeding the liquidation clock,
    so a dashboard polling it could pull a real risk decision earlier. These
    numbers are read from the published snapshot's own timestamps instead, and
    influence nothing.
    """

    spot = store.get_ltp_by_secid(
        NIFTY_INDEX_EXCHANGE_SEGMENT, NIFTY_INDEX_SECURITY_ID, fallback=0.0
    )
    view: dict = {
        "source": MARKET_DATA_SOURCE,
        "spot": round(float(spot), 2) if spot > 0 else None,
        "newest_bar": None,
        "fetch_age_seconds": None,
    }
    meta = store.peek_snapshot_meta("1")
    if meta is not None:
        _signature, source_candle_ts, fetched_at = meta
        if source_candle_ts is not None:
            view["newest_bar"] = pd.Timestamp(source_candle_ts).strftime("%H:%M")
        # `fetched_at` is the timezone-aware exchange clock, so the
        # comparison is made aware too rather than assuming the host runs on
        # IST. Purely a display number; nothing gates on it.
        reference = _ist_now() if fetched_at.tzinfo is not None else datetime.now()
        view["fetch_age_seconds"] = round(
            max(0.0, (reference - fetched_at).total_seconds()), 1
        )
    return view


def _dashboard_leg_views(position: object, store: SharedMarketDataStore) -> list[dict]:
    """One row per option leg, with a cached mark and its staleness.

    Legs are discovered by the same `<prefix>security_id` naming convention
    `_position_leg_marks` uses, so this covers the single-leg family
    (`option_*`) and the hedged pairs (`main_*` / `hedge_*`) without knowing
    either shape.

    Staleness is measured with the store's existing public API rather than a
    new accessor: the same read with and without `max_age_seconds` differs
    exactly when a price is cached but old.
    """

    attributes = getattr(position, "__dict__", {}) or {}
    legs: list[dict] = []
    for name, security_id in attributes.items():
        if not name.endswith("security_id") or not isinstance(security_id, int):
            continue
        if security_id <= 0:
            continue
        prefix = name[: -len("security_id")]
        segment = str(attributes.get(f"{prefix}exchange_segment", "") or "")
        if not segment:
            continue
        label = prefix.rstrip("_") or "leg"
        ltp = store.get_ltp_by_secid(segment, int(security_id), fallback=0.0)
        fresh = store.get_ltp_by_secid(
            segment,
            int(security_id),
            fallback=0.0,
            max_age_seconds=DASHBOARD_STALE_MARK_SECONDS,
        )
        legs.append(
            {
                "label": label,
                # The hedged shapes name their legs `main_symbol`/`hedge_symbol`;
                # the single-leg family just has `symbol` beside `option_*`.
                "symbol": str(
                    attributes.get(f"{prefix}symbol", "")
                    or attributes.get("symbol", "")
                    or ""
                ),
                "side": str(
                    attributes.get(f"{prefix}side", "")
                    or attributes.get("option_opening_side", "")
                    or ""
                ),
                "right": str(attributes.get(f"{prefix}right", "") or ""),
                "strike": float(attributes.get(f"{prefix}strike", 0.0) or 0.0),
                "quantity": int(
                    attributes.get(f"{prefix}quantity", attributes.get("quantity", 0)) or 0
                ),
                "entry_price": float(
                    attributes.get(f"{prefix}entry_price", 0.0)
                    or attributes.get("entry_trade_price", 0.0)
                    or 0.0
                ),
                "entry_price_quality": str(
                    attributes.get(f"{prefix}entry_price_quality", "")
                    or attributes.get("entry_price_quality", "")
                    or ""
                ),
                "ltp": round(float(ltp), 2) if ltp > 0 else None,
                "stale_mark": bool(ltp > 0 and fresh <= 0),
            }
        )
    # The primary leg must lead, because the page shows `legs[0]` on the
    # parent row and indents the rest: a hedged pair headed by its HEDGE would
    # read as the wrong trade at a glance.
    order = {"option": 0, "main": 1, "hedge": 2}
    legs.sort(key=lambda leg: (order.get(str(leg["label"]), 9), str(leg["label"])))
    return legs


def _dashboard_position_view(
    strategy: str,
    slot: str,
    position: object,
    store: SharedMarketDataStore,
    ledger: dashboard_snapshot.TradeLedger,
) -> dict:
    """One open position, ready to render.

    Entry time is looked up in the trade ledger by symbol set -- the event
    stream is the only place a single-leg entry's clock time was ever recorded
    for positions opened before `PaperPosition.entry_timestamp` existed -- and
    falls back to the position's own field, then to nothing at all. It is
    never inferred from anything else.
    """

    legs = _dashboard_leg_views(position, store)
    marks = {leg["label"]: leg["ltp"] for leg in legs if leg["ltp"] is not None}
    unrealized = _position_unrealized_pnl(position, marks)

    symbols = frozenset(
        str(leg["symbol"]).strip().upper() for leg in legs if str(leg["symbol"]).strip()
    )
    entry_time, exit_failed = dashboard_snapshot.entry_time_for(ledger, strategy, symbols)
    if entry_time is None:
        # Fallback for a position the event stream cannot account for -- one
        # resumed from a previous process, most plausibly.
        own_stamp = getattr(position, "entry_timestamp", None)
        if isinstance(own_stamp, datetime):
            entry_time = own_stamp.strftime("%H:%M:%S")

    indeterminate = any(
        getattr(position, attribute, None) is not None
        and getattr(getattr(position, attribute), "exposure_indeterminate", False)
        for attribute in ("live_leg", "main_live_leg", "hedge_live_leg")
    )

    flags = []
    if indeterminate:
        flags.append("INDETERMINATE")
    if exit_failed:
        flags.append("EXIT FAILED - STILL OPEN")
    if any(leg["stale_mark"] for leg in legs):
        flags.append("STALE MARK")

    return {
        "slot": slot,
        "direction": str(getattr(position, "direction", "") or ""),
        "quantity": int(getattr(position, "quantity", 0) or 0)
        or sum(int(leg["quantity"]) for leg in legs),
        "entry_time": entry_time,
        "unrealized_pnl": unrealized,
        "legs": legs,
        "flags": flags,
    }


def _dashboard_worker_view(
    worker: BasePaperStrategyWorker,
    store: SharedMarketDataStore,
    ledger: dashboard_snapshot.TradeLedger,
) -> dict:
    """One strategy's counters plus every position it currently owns."""

    strategy = str(getattr(worker, "strategy_name", type(worker).__name__))
    view: dict = {
        "strategy": strategy,
        "snapshot_valid": True,
        "completed_trades": int(getattr(worker, "completed_trades", 0) or 0),
        "realized_pnl": round(float(getattr(worker, "realized_pnl", 0.0) or 0.0), 2),
        "live_trading": bool(getattr(worker, "live_trading", False)),
        "positions": [],
    }
    # The dashboard toggle's state (ADR-0021): a lock-guarded copy, no calls out.
    slot = getattr(worker, "live_mode_slot", None)
    if isinstance(slot, LiveModeSlot):
        view.update(slot.view())
    try:
        view["mode"] = worker.session_execution_mode()
    except Exception:  # noqa: BLE001 - reporting only
        view["mode"] = "PAPER"

    for slot, position in _worker_owned_positions(worker):
        try:
            view["positions"].append(
                _dashboard_position_view(strategy, str(slot), position, store, ledger)
            )
        except Exception:  # noqa: BLE001 - one odd position must not blind the rest
            view["snapshot_valid"] = False
            logger.debug(
                "Could not render %s position %s for the dashboard.",
                strategy,
                slot,
                exc_info=True,
            )
    return view


def _dashboard_session_view(workers: Sequence[BasePaperStrategyWorker]) -> dict:
    """Header facts that do not change during a session."""

    now = datetime.now()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "clock": now.strftime("%H:%M:%S"),
        "phase": _dashboard_session_phase(now),
        "workers": len(workers),
        "session_state_enabled": SESSION_STATE_ENABLED,
        "market_data_source": MARKET_DATA_SOURCE,
        # Read off the workers rather than the env switch, because a strategy
        # trades live only when the GLOBAL gate and its own gate are both on.
        # This badge must reflect what is actually armed, not what is allowed.
        "any_live": any(bool(getattr(worker, "live_trading", False)) for worker in workers),
        "live_broker": LIVE_BROKER,
    }


def _dashboard_session_phase(now: datetime) -> str:
    """PRE_OPEN / OPEN / CLOSED, so empty tables can explain themselves."""

    clock = now.time()
    if clock < dt_time(9, 15):
        return "PRE_OPEN"
    if clock <= dt_time(15, 30):
        return "OPEN"
    return "CLOSED"


def _dashboard_document(
    workers: Sequence[BasePaperStrategyWorker],
    store: SharedMarketDataStore,
    sink: Any,
    chart_caches: Mapping[str, _DashboardChartCache],
) -> dict:
    """Build the whole `/api/state` document. Runs on the builder thread only.

    `chart_caches` is one cache per instrument the chart offers. Each is
    refreshed here and contributes its own small state block, so the page can
    tell which instrument has a new minute without fetching either candle array.
    """

    ledger = dashboard_snapshot.pair_trade_events(sink.events() if sink is not None else [])
    worker_views = [_dashboard_worker_view(worker, store, ledger) for worker in workers]
    return dashboard_snapshot.build_dashboard_document(
        dashboard_snapshot.DocumentInputs(
            generated_at=datetime.now().strftime("%H:%M:%S"),
            version=0,  # the builder thread stamps the real one
            poll_seconds=DASHBOARD_REFRESH_SECONDS,
            session=_dashboard_session_view(workers),
            worker_views=worker_views,
            ledger=ledger,
            chart={
                instrument: _dashboard_chart_payload(
                    store, cache, instrument=instrument
                )
                for instrument, cache in chart_caches.items()
            },
            feed=_dashboard_feed_view(store),
        )
    )


def _restore_session_bookkeeping(
    workers: Sequence[BasePaperStrategyWorker],
    state: dict | None,
) -> int:
    """Restore today's realized P&L independently of position recovery.

    Exposure and bookkeeping answer different questions.  The broker remains
    authoritative for live exposure, and only explicitly eligible paper
    positions may resume, but every worker must inherit losses already realized
    today so a process restart cannot grant it a fresh max-loss budget.

    Event-derived ``recorded_pnl`` / ``recorded_trades`` values are preferred
    because they are flushed on every exit.  The slower worker snapshot is only
    a fallback for an older record that has no event roll-up.
    """

    if not isinstance(state, dict):
        return 0
    if int(state.get("schema_version", -1)) != SESSION_STATE_SCHEMA_VERSION:
        return 0
    if str(state.get("session_date", "")) != datetime.now(IST_TIMEZONE).date().isoformat():
        return 0
    strategies = state.get("strategies")
    if not isinstance(strategies, dict):
        return 0

    restored = 0
    for worker in workers:
        entry = strategies.get(worker.strategy_name)
        if not isinstance(entry, dict):
            continue
        pnl_raw = entry.get("recorded_pnl", entry.get("realized_pnl"))
        trades_raw = entry.get("recorded_trades", entry.get("completed_trades"))
        if not isinstance(pnl_raw, int | float) or not math.isfinite(float(pnl_raw)):
            continue
        if not isinstance(trades_raw, int | float) or int(trades_raw) < 0:
            continue
        worker.realized_pnl = float(pnl_raw)
        worker.completed_trades = int(trades_raw)
        restored += 1
        logger.warning(
            "RESTORED %s same-day bookkeeping | RealizedPnL=%.2f Trades=%d | "
            "position recovery remains a separate safety decision.",
            worker.strategy_name,
            worker.realized_pnl,
            worker.completed_trades,
        )
    return restored


def _resume_open_positions(
    workers: Sequence[BasePaperStrategyWorker],
    state_source: dict | str,
) -> int:
    """Restore yesterday's-crash state into today's flat workers. Opt-in.

    This is what makes a hung machine recoverable rather than merely auditable:
    the state file preserves each open position's ENTRY PRICE and its last
    known mark, so a restored worker can keep managing the same stop and target
    instead of starting flat and abandoning the trade.

    Every one of these must hold before anything is restored:

    * `SESSION_STATE_RESUME_ENABLED` is on (default off);
    * the file is from TODAY and its session did not end cleanly -- both
      enforced inside `resumable_open_positions`;
    * the strategy traded PAPER in the recorded session AND is not live-enabled
      in THIS one. In live trading the broker account is the authority on open
      exposure and the runner reconciles against it at startup; restoring a
      position from a file could contradict that reconciliation; and
    * the record is a single-leg `PaperPosition`. Hedged and agent-specific
      shapes carry per-leg broker state that this file deliberately does not
      persist, so they are reported and skipped rather than half-restored.

    Returns the number of positions actually restored.
    """
    state = state_source if isinstance(state_source, dict) else load_session_state(state_source)
    if state is None:
        return 0
    # Bookkeeping is always safe to recover and must not depend on whether any
    # exposure record below is eligible.  This is intentionally idempotent.
    _restore_session_bookkeeping(workers, state)
    candidates = resumable_open_positions(
        state,
        session_date=datetime.now(IST_TIMEZONE).date(),
        allow_live=False,
    )
    if not candidates:
        return 0

    restored = 0
    workers_by_name = {worker.strategy_name: worker for worker in workers}
    for strategy, record in candidates.items():
        worker = workers_by_name.get(strategy)
        if worker is None:
            logger.warning(
                "Session state holds an open %s position, but that strategy is not "
                "running this session; NOT restoring it.", strategy,
            )
            continue
        if worker.live_trading:
            logger.warning(
                "NOT restoring %s from session state: it is LIVE-enabled this session, "
                "so the broker account -- not this file -- decides what is open.", strategy,
            )
            continue
        position_type = str(record.get("position_type", ""))
        if position_type != "PaperPosition":
            logger.warning(
                "NOT restoring %s from session state: position shape %s is not supported "
                "by resume (single-leg PaperPosition only). Square it off manually.",
                strategy, position_type or "UNKNOWN",
            )
            continue
        try:
            worker.pos = _paper_position_from_record(record)
            worker.store.register_option_subscription(
                OptionSubscription(
                    security_id=worker.pos.option_security_id,
                    exchange_segment=worker.pos.option_exchange_segment,
                    trading_symbol=worker.pos.symbol,
                    right=worker.pos.option_right,
                    strike=worker.pos.option_strike,
                    expiry=worker.pos.option_expiry,
                ),
                owner_id=worker._execution_owner_id,
            )
            restored += 1
            logger.warning(
                "RESUMED %s from session state | %s %s | Qty=%s | EntryOptPx=%.2f | "
                "LastMark=%s | Stop=%.2f | Target=%.2f | carried RealizedPnL=%.2f over %d trades.",
                strategy, worker.pos.direction, worker.pos.symbol, worker.pos.quantity,
                worker.pos.entry_trade_price, record.get("last_mark_ltp", "NA"),
                worker.pos.stop_underlying, worker.pos.target_underlying,
                worker.realized_pnl, worker.completed_trades,
            )
        except Exception:  # noqa: BLE001 - a bad record must leave the worker flat
            worker.pos = PaperPosition()
            logger.exception(
                "Could not restore %s from session state; it starts FLAT. If a real "
                "position is open, square it off manually.", strategy,
            )
    return restored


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


def _paper_position_from_record(record: dict) -> PaperPosition:
    """Rebuild a single-leg PaperPosition from its persisted record.

    Raises if the record is missing anything the position cannot function
    without -- the caller treats that as "start flat" rather than resuming a
    half-populated trade whose stop or size would be wrong. Records created
    before side-aware execution did not contain ``option_opening_side`` and are
    therefore interpreted as BUY, the only single-leg behavior that existed at
    that time. Live exposure is still never restored from this file.
    """
    expiry_raw = record.get("option_expiry")
    expiry = date.fromisoformat(str(expiry_raw)) if expiry_raw else None
    direction = str(record.get("direction", "")).strip().upper()
    symbol = str(record.get("symbol", "")).strip()
    quantity = int(record.get("quantity", 0) or 0)
    entry_trade_price = float(record.get("entry_trade_price", 0.0) or 0.0)
    entry_underlying = float(record.get("entry_underlying", 0.0) or 0.0)
    stop_underlying = float(record.get("stop_underlying", 0.0) or 0.0)
    target_underlying = float(record.get("target_underlying", 0.0) or 0.0)
    security_id = int(record.get("option_security_id", 0) or 0)
    exchange_segment = str(record.get("option_exchange_segment", "")).strip()
    option_right = str(record.get("option_right", "")).strip().upper()
    option_strike = float(record.get("option_strike", 0.0) or 0.0)
    option_lot_size = int(record.get("option_lot_size", 0) or 0)
    option_opening_side = str(
        record.get("option_opening_side", "BUY") or "BUY"
    ).strip().upper()

    # Single-leg direction is LONG/SHORT: that is what every `enter_position`
    # caller writes (BULLISH/BEARISH belongs to the hedged-puts positions, which
    # resume refuses earlier). A stop or target of 0.0 means the worker does not
    # use one -- Renko and Heikin-Ashi enter with neither, Supertrend with no
    # target -- so 0.0 is restored as-is; only a negative or non-finite level is
    # corrupt. Until 25 Nov 2026 this demanded BULLISH/BEARISH and positive
    # levels, so no real single-leg position could ever be resumed.
    missing_or_invalid = (
        direction not in {"LONG", "SHORT"}
        or not symbol
        or quantity <= 0
        or entry_trade_price <= 0
        or entry_underlying <= 0
        or not math.isfinite(stop_underlying)
        or not math.isfinite(target_underlying)
        or stop_underlying < 0
        or target_underlying < 0
        or security_id <= 0
        or not exchange_segment
        or option_right not in {"CE", "PE"}
        or option_strike <= 0
        or expiry is None
        or option_lot_size <= 0
        or quantity % option_lot_size != 0
        or option_opening_side not in {"BUY", "SELL"}
    )
    # Direction and option right form a different valid pair for bought versus
    # sold premium. This matrix rejects a corrupted record instead of guessing
    # whether BULLISH+PE means a short put or a mismatched bought contract.
    direction_contract_mismatch = (
        (
            option_opening_side == "BUY"
            and (
                (direction == "LONG" and option_right != "CE")
                or (direction == "SHORT" and option_right != "PE")
            )
        )
        or (
            option_opening_side == "SELL"
            and (
                (direction == "LONG" and option_right != "PE")
                or (direction == "SHORT" and option_right != "CE")
            )
        )
    )
    # Each level that IS set must sit on its own side of the entry.
    stop_set = stop_underlying > 0
    target_set = target_underlying > 0
    invalid_geometry = (
        direction == "LONG"
        and (
            (stop_set and not stop_underlying < entry_underlying)
            or (target_set and not entry_underlying < target_underlying)
        )
    ) or (
        direction == "SHORT"
        and (
            (stop_set and not entry_underlying < stop_underlying)
            or (target_set and not target_underlying < entry_underlying)
        )
    )
    if missing_or_invalid or direction_contract_mismatch or invalid_geometry:
        raise ValueError(
            "incomplete or unsafe persisted position "
            f"(direction={direction!r}, symbol={symbol!r}, quantity={quantity}, "
            f"entry_trade_price={entry_trade_price}, entry_underlying={entry_underlying}, "
            f"stop={stop_underlying}, target={target_underlying}, "
            f"security_id={security_id}, segment={exchange_segment!r}, "
            f"right={option_right!r}, strike={option_strike}, expiry={expiry}, "
            f"lot_size={option_lot_size}, opening_side={option_opening_side!r})"
        )
    return PaperPosition(
        active=True,
        direction=direction,
        symbol=symbol,
        quantity=quantity,
        entry_order_id=str(record.get("entry_order_id", "")),
        entry_underlying=entry_underlying,
        stop_underlying=stop_underlying,
        target_underlying=target_underlying,
        rr_armed=bool(record.get("rr_armed", False)),
        trailing_active=bool(record.get("trailing_active", False)),
        pending_trailing_exit=bool(record.get("pending_trailing_exit", False)),
        bars_in_trade=int(record.get("bars_in_trade", 0) or 0),
        entry_trade_price=entry_trade_price,
        entry_price_quality=str(record.get("entry_price_quality", "UNKNOWN")),
        # Optional and non-validating on purpose: a record from before this
        # field existed resumes fine and simply reports no entry time.
        entry_timestamp=_parse_naive_timestamp(record.get("entry_timestamp")),
        option_security_id=security_id,
        option_exchange_segment=exchange_segment,
        option_right=option_right,
        option_strike=option_strike,
        option_expiry=expiry,
        option_lot_size=option_lot_size,
        option_opening_side=option_opening_side,
        # Never restored: broker exposure is not this file's to assert, and
        # resume is paper-only anyway (see the module docstring).
        live_leg=None,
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
    if (
        last_heartbeat_at is not None
        and (now - last_heartbeat_at) < SESSION_STATE_HEARTBEAT_SECONDS
    ):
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
                    "still watched (closing a leg does not need it).", name,
                )
            continue
        logger.error(
            "Position-group monitor: %s login failed; its groups are NOT watched this "
            "session. Run 'python algo.py setup-broker-token --broker %s' and restart.",
            name, name.lower(),
        )
        alert({
            "action": "GROUP_BROKER_LOGIN_FAILED", "strategy": "Position Groups",
            "direction": name, "mode": "LIVE", "ts": _ist_now().isoformat(timespec="seconds"),
            "reason": f"{name} login failed; groups on it are NOT watched. Refresh the token and restart.",
        })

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
        store.unregister_option_subscription(
            contract.segment, contract.security_id, owner_id="position_group_monitor"
        )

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
                "waiting up to %.0fs for it to finish.", GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS,
            )
    if monitor.is_alive():
        logger.error(
            "Position-group monitor did not stop within %.0fs; check %s for a group "
            "left EXITING and the broker book by hand.",
            GROUP_MONITOR_SHUTDOWN_JOIN_SECONDS, GROUP_MONITOR_STATE_FILE,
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
                last_heartbeat_at = _emit_supervisor_heartbeat(
                    session_state, started_workers, last_heartbeat_at
                )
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
            "Runtime startup/supervision failed. Blocking entries and "
            "flattening every worker that may have started."
        )

    # Repeated Ctrl+C is deliberately ignored throughout both the shutdown
    # request and join phases. The process-wide broker audit runs afterwards.
    while True:
        try:
            _request_worker_shutdown(started_workers, shutdown_reason)
            break
        except KeyboardInterrupt:
            logger.error(
                "Shutdown requests are still being delivered; interrupt ignored "
                "until broker-confirmed flat."
            )

    while any(worker.is_alive() for worker in started_workers):
        try:
            for worker in started_workers:
                if worker.is_alive():
                    worker.join(timeout=1.0)
        except KeyboardInterrupt:
            logger.error(
                "Shutdown is still reconciling live exposure; additional "
                "interrupt ignored until broker-confirmed flat."
            )
            while True:
                try:
                    _request_worker_shutdown(started_workers, shutdown_reason)
                    break
                except KeyboardInterrupt:
                    logger.error(
                        "Shutdown requests remain in progress; interrupt ignored."
                    )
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
        logger.error(
            "Advisory account check interrupted; finalizing on the flat runner ledger."
        )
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
            logger.error(
                "Shutdown reconciliation is still proving runner exposure flat; "
                "interrupt ignored."
            )
            continue
        if audit.safe_to_enable_live:
            logger.info(
                "SHUTDOWN RUNNER FLAT | the execution ledger confirmed flat "
                "after %d attempt(s).",
                attempt,
            )
            return True

        safe_detail = " ".join((*audit.reasons, *audit.evidence))
        logger.error(
            "DEGRADED PROCESS SHUTDOWN | runner exposure is not broker-confirmed "
            "flat | attempt=%d | %s",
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
        delay = _SHUTDOWN_RETRY_DELAYS_SECONDS[
            min(attempt - 1, len(_SHUTDOWN_RETRY_DELAYS_SECONDS) - 1)
        ]
        try:
            sleep(delay)
        except KeyboardInterrupt:
            logger.error(
                "Shutdown reconciliation is still proving runner exposure flat; "
                "interrupt ignored."
            )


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
            "Final runner-flat proof is still in progress; interrupt ignored and "
            "session finalization remains blocked."
        )
        return SessionFinalizationOutcome(finalized=False)
    if not audit.safe_to_enable_live:
        logger.error(
            "SESSION FINALIZATION BLOCKED | the runner's tracked exposure is not "
            "confirmed flat | %s",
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
        logger.info(
            "Keeping session state files: the end-of-day results were not "
            "published to the Google Sheet."
        )
        return
    session_state.remove_session_files()


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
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
    if not CLIENT_CODE or not ACCESS_TOKEN:
        raise ValueError(
            "DHAN_CLIENT_CODE and DHAN_ACCESS_TOKEN must be set in "
            "Multithreading/Dependencies/.env. If you have an API Key + "
            "API Secret but no access token yet, run:\n"
            "    python Multithreading/Dependencies/dhan_token_setup.py"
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
            "    python Multithreading/Dependencies/dhan_token_setup.py"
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
        "Long Strangle family (1): 09:30 OTM1 CE+PE, two independent legs.",
        SIGNAL_GEN_WORKERS[0].derived_timeframe_minutes,
    )

    broker = DhanBrokerClient(CLIENT_CODE, ACCESS_TOKEN)
    store = SharedMarketDataStore()
    stop_event = threading.Event()

    # One producer (fetcher) serves the approximately 28 core consumers plus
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
        logger.info("Telegram notifications ENABLED -> chat_id=%s", TELEGRAM_CHAT_ID)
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
