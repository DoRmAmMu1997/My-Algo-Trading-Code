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

# These imports are part of the legacy namespace re-exported by the façade.
# They also provide shared runtime types to extracted modules.
# ruff: noqa: F401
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
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from types import ModuleType
from typing import Any, Literal
from zoneinfo import ZoneInfo

# --- Third-party imports -----------------------------------------------------
import pandas as pd
import requests
from dhanhq import DhanContext, DhanLogin, MarketFeed, dhanhq

from Dependencies import dashboard_history, dashboard_indicators, dashboard_snapshot
from Dependencies.broker_contract import ExecutionClient, OrderResult, OrderStatus
from Dependencies.dashboard_server import DashboardEventSink, DashboardServer, LiveToggleRoute, start_dashboard
from Dependencies.execution_ledger import ExecutionLedger, LegSpec, LiveLegState, OrderAttemptHandle, OrderIntent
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
from Dependencies.overnight_book import (
    NOTE_STALE_PAPER_PREFIX,
    BookLoad,
    CarriedLeg,
    DayRecord,
    OvernightBook,
    load_overnight_book,
)
from Dependencies.risk_sizing import SizingDecision

# `requests` is only used by the end-of-day instrument-master refresh helper at
# the bottom of this file. We keep it next to `pandas` rather than lazy-loading
# it inside the helper because the rest of the repo (e.g. the swing strategy
# data fetcher) already depends on `requests`, so it is guaranteed to be present.
# `DhanContext` wraps (client_id, access_token) so the rest of the SDK can
# share one authenticated session. `DhanLogin` is the auth helper class we
# use only for `user_profile(...)` startup validation -- the OAuth dance
# itself happens in `Dependencies/dhan_token_setup.py`, not here.
# `MarketFeed` is the SDK's websocket live-feed client; it is only exercised
# when MARKET_DATA_SOURCE=WEBSOCKET selects the tick-driven producer below.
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
from Dependencies.startup_exposure import StartupExposureAudit, audit_startup_exposure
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
ROOT_DIR = Path(__file__).resolve().parent.parent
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
ENV_FILE = ROOT_DIR / "Dependencies" / ".env"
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
MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS = _env_float("MARKET_DATA_LTP_RETRY_INTERVAL_SECONDS", 0.5)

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
DASHBOARD_BANKNIFTY_REFRESH_SECONDS = min(max(_env_float("DASHBOARD_BANKNIFTY_REFRESH_SECONDS", 60.0), 15.0), 300.0)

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
    SECONDARY_INSTRUMENT: ROOT_DIR / "Backtest Outputs" / "banknifty_renko_futures_5y_1min_data.csv",
}
# Trade events the dashboard mirrors in memory for its closed-trade table. A
# normal day is around 170.
DASHBOARD_MAX_TRADE_EVENTS = min(max(_env_int("DASHBOARD_MAX_TRADE_EVENTS", 2000), 100), 20000)
# A cached option price older than this is shown dimmed rather than presented
# as a current mark.
DASHBOARD_STALE_MARK_SECONDS = min(max(_env_float("DASHBOARD_STALE_MARK_SECONDS", 15.0), 1.0), 300.0)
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
DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS = min(max(_env_float("DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS", 2.0), 0.5), 15.0)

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
GROUP_MONITOR_FILE = _env_str("GROUP_MONITOR_FILE", str(ROOT_DIR / "Dependencies" / "position_groups.json")).strip()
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
GROUP_MONITOR_MAX_LTP_AGE_SECONDS = min(max(_env_float("GROUP_MONITOR_MAX_LTP_AGE_SECONDS", 10.0), 2.0), 120.0)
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
CPR_ALGO4_EXIT_MODE = CPR_ALGO4_EXIT_MODE_RAW if CPR_ALGO4_EXIT_MODE_RAW in ("TARGET", "TRAIL") else "TARGET"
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
CPR_AI_DECISION_LOGGING_ENABLED = _env_bool("CPR_AI_DECISION_LOGGING_ENABLED", True)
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
OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS = _env_int("OPENING_STRIKE_OPTION_CHAIN_REFRESH_SECONDS", 30)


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
    _cpr_ai_sibling_names = tuple(path.stem for path in _cpr_ai_dir.glob("cpr_ai_*.py"))
    _cpr_ai_previous_modules = {}
    for _cpr_ai_name in _cpr_ai_sibling_names:
        _existing_cpr_ai_module = sys.modules.get(_cpr_ai_name)
        if _existing_cpr_ai_module is None:
            continue
        _existing_cpr_ai_file = getattr(_existing_cpr_ai_module, "__file__", "")
        try:
            _existing_is_ours = Path(_existing_cpr_ai_file).resolve().parent == _cpr_ai_dir.resolve()
        except (OSError, TypeError, ValueError):
            _existing_is_ours = False
        if not _existing_is_ours:
            _cpr_ai_previous_modules[_cpr_ai_name] = _existing_cpr_ai_module
    if _cpr_ai_previous_modules:
        # A bare sibling name already belongs to another importer. Loading our
        # space-containing directory would silently bind against or replace it.
        # Disable only this optional worker instead of shadowing that module.
        raise ImportError("CPR AI sibling module-name collision")
    CPR_AI_AGENT_LOGIC = load_module("master_cpr_ai_agent", _cpr_ai_dir / "cpr_ai_agent.py")
    CPR_AI_SIGNALS_LOGIC = load_module("master_cpr_ai_signals", _cpr_ai_dir / "cpr_ai_signals.py")
    CPR_AI_CONTEXT_LOGIC = load_module("master_cpr_ai_context", _cpr_ai_dir / "cpr_ai_context.py")
    CPR_AI_DECISION_LOGIC = load_module("master_cpr_ai_decision_log", _cpr_ai_dir / "cpr_ai_decision_log.py")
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
        ROOT_DIR / "Dependencies" / "Kotak API" / "kotak_execution.py",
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
        ROOT_DIR / "Dependencies" / "Shoonya API" / "shoonya_execution.py",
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
        ROOT_DIR / "Dependencies" / "Flattrade API" / "flattrade_execution.py",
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
        ROOT_DIR / "Dependencies" / "Dhan API" / "dhan_execution.py",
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
        ROOT_DIR / "Dependencies" / "Zerodha API" / "zerodha_execution.py",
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
        ROOT_DIR / "Dependencies" / "Mstock API" / "mstock_execution.py",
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
execution_client, LIVE_EXCHANGE_SEGMENT, LIVE_PRODUCT_TYPE = _select_execution_client(LIVE_BROKER)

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

SMA_CROSSOVER_LOGIC = load_module("master_sma_crossover", SIGNAL_GEN_DIR / "sma_crossover_signal_generator.py")
BOLLINGER_BANDS_LOGIC = load_module("master_bollinger_bands", SIGNAL_GEN_DIR / "bollinger_bands_signal_generator.py")
KELTNER_SQUEEZE_LOGIC = load_module("master_keltner_squeeze", SIGNAL_GEN_DIR / "keltner_squeeze_signal_generator.py")
MEAN_REVERSION_ZSCORE_LOGIC = load_module(
    "master_mean_reversion_zscore", SIGNAL_GEN_DIR / "mean_reversion_zscore_signal_generator.py"
)
ML_ENSEMBLE_LOGIC = load_module("master_ml_ensemble", SIGNAL_GEN_DIR / "ml_ensemble_signal_generator.py")
MULTI_TIMEFRAME_LOGIC = load_module("master_multi_timeframe", SIGNAL_GEN_DIR / "multi_timeframe_signal_generator.py")
OPENING_RANGE_BREAKOUT_LOGIC = load_module(
    "master_opening_range_breakout", SIGNAL_GEN_DIR / "opening_range_breakout_signal_generator.py"
)
PARABOLIC_SAR_LOGIC = load_module("master_parabolic_sar", SIGNAL_GEN_DIR / "parabolic_sar_signal_generator.py")
RSI_DIVERGENCE_LOGIC = load_module("master_rsi_divergence", SIGNAL_GEN_DIR / "rsi_divergence_signal_generator.py")
RSI_REVERSAL_LOGIC = load_module("master_rsi_reversal", SIGNAL_GEN_DIR / "rsi_reversal_signal_generator.py")
STOCHASTIC_LOGIC = load_module(
    "master_stochastic_oscillator", SIGNAL_GEN_DIR / "stochastic_oscillator_signal_generator.py"
)
SUPERTREND_PORT_LOGIC = load_module("master_supertrend_port", SIGNAL_GEN_DIR / "supertrend_signal_generator.py")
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
# BTST OPTION BUYING (optional, opt-in; holds positions OVERNIGHT)
# =============================================================================
# "Buy today, sell tomorrow": at 09:20 pick, per side, the weekly option whose
# premium is nearest Rs 62.5 (accepted only inside Rs 50-75), arm a buy-stop at
# 1.5x that premium, and once filled keep a stop 45% under the fill. The rules
# themselves live in the PURE generator below, which the backtest drives too, so
# the live worker and the backtest can never disagree about them. The folder
# name has spaces, hence `load_module`.
#
# The worker is constructed only when BTST_ENABLED=true (default false, like the
# AI agents), because it is the one strategy that is meant to carry exposure
# past the close. Everything else uses the normal <PREFIX>_* pattern.
BTST_LOGIC = load_module(
    "master_btst_option_buying_signal_generator",
    SIGNAL_GEN_DIR / "BTST Option Buying" / "btst_option_buying_signal_generator.py",
)
# Size knobs go through the multiplier helpers (one BTST_SIZE_MULTIPLIER scales
# both), exactly like every other strategy.
BTST_LOTS = _scaled_int("BTST", "BTST_LOTS", 1)
# Daily kill switch in INR. It counts ONLY legs opened today (their realised
# plus open P&L): a leg carried in from yesterday is governed by its own 50%
# stop and the 09:25 exit, so an overnight gap cannot cancel this morning's scan.
BTST_MAX_LOSS = _scaled_float("BTST", "BTST_MAX_LOSS", 6000.0)
# Where the overnight book (the file that remembers carried legs) is written.
# A relative path is taken from the repository root (see `_btst_book_path`).
BTST_BOOK_FILE = _env_str("BTST_BOOK_FILE", "Dependencies/btst_overnight_book.json")
# How long after the scan time a FAILED option-chain read may be retried. After
# this the day is skipped rather than arming a buy-stop off a late reference.
BTST_SCAN_RETRY_WINDOW_MINUTES = 5
# Minimum gap between two FAILED chain reads inside that window. The chain is
# a rate-limited call shared with other workers; a few retries are plenty.
BTST_SCAN_RETRY_SECONDS = 15.0
# Exit reason for a carried leg whose contract has ALREADY expired (a missed
# day): it is sold at the first poll from 09:15 rather than waiting for 09:25.
# A leg expiring TODAY still trades until 15:30, so it takes the normal 09:25
# exit like the backtest.
BTST_EXIT_EXPIRY_DAY = "EXPIRY_DAY"
# A carried leg on an expired/expiring contract whose sell did not confirm is
# retried at most this often (and so raises at most one EXIT_FAILED alert per
# window) instead of on every 2-second poll.
BTST_EXPIRY_EXIT_RETRY_SECONDS = 30.0
# Shutdown reasons on which BTST CARRIES its legs instead of selling them. The
# strings are the runner's real shutdown reasons. MAX_LOSS_BREACH is
# deliberately absent, and any reason not listed (a new one added later) also
# flattens: when in doubt, BTST sells rather than holds.
BTST_CARRY_REASONS = frozenset(
    {
        "TIME_CUTOFF",
        "STOP_EVENT",
        "KEYBOARD_INTERRUPT",
        "SUPERVISOR_EXCEPTION",
        "MARKET_DATA_UNHEALTHY",
    }
)


def _btst_book_path() -> Path:
    """The overnight book's file path; a relative `BTST_BOOK_FILE` is repo-rooted."""

    path = Path(BTST_BOOK_FILE)
    return path if path.is_absolute() else ROOT_DIR / path


# Brokers whose position rows label a carried option "NRML", which is what the
# startup audit matches BTST's own legs against (`_live_config_errors`).
BTST_LIVE_BROKERS = frozenset({"KOTAK", "ZERODHA", "MSTOCK"})


def _btst_book_directory_writable(book_path: Path) -> bool:
    """True when the overnight book's folder can take a new file.

    The save creates missing folders itself, so a folder that does not exist
    yet is judged by its nearest existing parent. The probe writes and removes
    one throw-away temp file: `os.access` is not trustworthy for folders on
    Windows. Any failure (a file in the way, no permission) returns False.
    """

    folder = book_path.parent
    while not folder.exists() and folder.parent != folder:
        folder = folder.parent
    if not folder.is_dir():
        return False
    try:
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError:
        return False
    return True


def _btst_previous_session(today: date) -> date:
    """The weekday before ``today``: the book loader's "previous session".

    PAPER legs entered before it are dropped as stale. Exchange holidays are
    not known here, so after a holiday a paper leg can look one session older
    than it is and be dropped -- paper only; LIVE legs are never dropped for age.
    """

    previous = today - timedelta(days=1)
    while previous.weekday() >= 5:  # Saturday or Sunday
        previous -= timedelta(days=1)
    return previous


def _btst_minute(key: str, default: str, errors: list[str]) -> int:
    """Read one ``HH:MM`` env value as minutes after midnight, never crashing.

    A malformed value (``9h20``, ``25:00``) falls back to the default so PAPER
    keeps running, and the problem is appended to ``errors`` so
    `_live_config_errors` can refuse to trade BTST live on a clock nobody chose.
    """

    raw = _env_str(key, default).strip()
    try:
        hours, minutes = (int(part) for part in raw.split(":"))
        if not (0 <= hours <= 23 and 0 <= minutes <= 59):
            raise ValueError("out of range")
        return int(BTST_LOGIC.minute_of_day(f"{hours:02d}:{minutes:02d}"))
    except ValueError:
        errors.append(f"{key}={raw!r} is not a valid HH:MM time; using {default}")
        return int(BTST_LOGIC.minute_of_day(default))


def _build_btst_config() -> tuple[Any, str]:
    """Build the generator's `BTSTConfig` from `.env`; return it with any error.

    Every default here equals the generator's own default EXCEPT two:

    * the last entry: the live worker stops arming at 15:15
      (`BTST_LAST_ENTRY_TIME`) so BTST stays inside the normal end of day,
      where the backtest allowed 15:29;
    * the stop: the live worker sells 45% under the fill (`BTST_STOP_PCT` 0.45)
      where the video's rule, and the generator's default, is 50%. A five-year
      sweep of stop levels (2026-12-11; 10% to 90% and none) found a flat
      plateau from 40% to 65%, with 45% at the top of it: Rs 3.30L net and
      profit factor 1.25 against Rs 2.77L and 1.20 at 50%, at a similar
      drawdown. Stops tighter than about 35% lost money.

    A test pins each value against both the code and `env.example`.
    """

    errors: list[str] = []
    config = BTST_LOGIC.BTSTConfig(
        target_premium=_env_float("BTST_TARGET_PREMIUM", 62.5),
        min_premium=_env_float("BTST_MIN_PREMIUM", 50.0),
        max_premium=_env_float("BTST_MAX_PREMIUM", 75.0),
        trigger_pct=_env_float("BTST_TRIGGER_PCT", 0.50),
        stop_pct=_env_float("BTST_STOP_PCT", 0.45),
        scan_minute=_btst_minute("BTST_SCAN_TIME", "09:20", errors),
        exit_minute=_btst_minute("BTST_EXIT_TIME", "09:25", errors),
        last_entry_minute=_btst_minute("BTST_LAST_ENTRY_TIME", "15:15", errors),
    )
    return config, "; ".join(errors)


BTST_CONFIG, BTST_CONFIG_ERROR = _build_btst_config()


def _btst_config_range_errors(config: Any) -> list[str]:
    """Fixed-vocabulary reasons a built BTST config is unsafe to trade live.

    PAPER still runs on whatever was configured; `_live_config_errors` turns
    any entry here into "this strategy stays paper". Each comparison is
    written so a NaN (or a missing field) fails it rather than slipping past.
    """

    def number(name: str) -> float:
        """Read one config field as a float, or NaN if it is missing/non-numeric.

        NaN is the "fail closed" answer: every comparison above is written as
        `not <check>` so a NaN makes the check fail and the error is reported.
        """
        try:
            return float(getattr(config, name))
        except (AttributeError, TypeError, ValueError):
            return math.nan

    errors: list[str] = []
    low, high = number("min_premium"), number("max_premium")
    if not low <= high:
        errors.append("BTST config out of range: BTST_MIN_PREMIUM must not exceed BTST_MAX_PREMIUM")
    elif not low <= number("target_premium") <= high:
        errors.append("BTST config out of range: BTST_TARGET_PREMIUM must lie between the min and max premium")
    if not number("trigger_pct") > 0:
        errors.append("BTST config out of range: BTST_TRIGGER_PCT must be above 0")
    if not 0 < number("stop_pct") < 1:
        errors.append("BTST config out of range: BTST_STOP_PCT must be above 0 and below 1")
    if not number("scan_minute") < number("last_entry_minute"):
        errors.append("BTST config out of range: BTST_SCAN_TIME must be earlier than BTST_LAST_ENTRY_TIME")
    return errors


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
    PROFIT_SHOOTER_STARTING_CAPITAL * PROFIT_SHOOTER_DAILY_MAX_LOSS_PCT * _strategy_size_multiplier("PROFIT_SHOOTER")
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
GOLDMINE_MAX_LOSS = GOLDMINE_STARTING_CAPITAL * GOLDMINE_DAILY_MAX_LOSS_PCT * _strategy_size_multiplier("GOLDMINE")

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
    MONEY_MACHINE_STARTING_CAPITAL * MONEY_MACHINE_DAILY_MAX_LOSS_PCT * _strategy_size_multiplier("MONEY_MACHINE")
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

__all__ = [name for name in globals() if not name.startswith("__")]
