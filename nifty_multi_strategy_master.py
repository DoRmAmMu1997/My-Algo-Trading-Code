"""
================================================================================
NIFTY Multi-Strategy Front Test - Master Runner
================================================================================

WHAT THIS FILE IS (read this first if you have never seen this code base)
------------------------------------------------------------------------
This file is the runner's ENTRY POINT: `python nifty_multi_strategy_master.py`
(or `python algo.py run`) starts it. The code itself lives in the
`trading_runtime/` package -- see "WHERE THE CODE LIVES" at the end of this
docstring -- and this file keeps the old single-module NAMES working.

The runner is a single multi-threaded paper-trading process that combines a core roster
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

  3. Delta-0.2 Hedged Spread (written for this runner)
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
the runner -- Goldmine, Money Machine (both 5-min, Subhamoy folder),
Opening Strike PCR/VWAP/ATR (5-min), and CPR (5-min) -- which brought the runner
to eleven strategies (8 ATM single-leg + 2 Hedged Puts + 1 Delta-0.2).

Most recently, THIRTEEN more single-leg ATM strategies were added -- ports of the
public TradingBot project (kept in the "signal_generators" folder), built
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
is missing. Everything for it lives in "signal_generators/regime_adaptive_strategy/";
its two candidate rules sit there in "regime_candidates.py"
as library code with no worker of their own, so the router can never double up on
a candidate's signal. Read that folder's regime_porting_notes.md before
enabling it live: this runner has no volume, so its VWAP is an equal-weight proxy.

CPR Algo 4 followed: the operator's "Intraday SRSI VWAP" playbook with every
decision made by fixed rules -- the same ideas the optional CPR Codex AI Agent
below judges with a model. The 09:25 close against [MIN(S1, PDL), MAX(R1, PDH)]
fixes the day type: SIDEWAYS days trade Stochastic RSI reversals, TRENDING days
trade VWAP pullbacks and flip direction on swing structure. It trades the ATM
CE/PE of the next-next expiry like the rest of the family; its broker-free
engine lives in "signal_generators/cpr_strategy/cpr_algo4_signal_generator.py"
and the backtest drives exactly the same code.

Short Straddle VWAP came next. After every 5-minute candle it compares the ATM
weekly CE + PE price with that pair's own volume-weighted average since 09:15:
below it, SELL both; above it, buy both back; repeat all day. It is the only
strategy that sells two legs with NO hedge, so its daily max loss is what limits
the risk between two candles (docs/adr/0026). The rule lives in
"signal_generators/short_straddle_vwap_signal_generator.py", which its backtest
drives too.

Together they form an approximately TWENTY-NINE-strategy core roster: 24 ATM
single-leg + 2 Hedged Puts + 1 Delta-0.2 + 1 Long Strangle + 1 Short Straddle.
Per-strategy virtual gates decide which subset actually runs.

Two OPTIONAL agents can be independently opted in alongside that core roster.
One is the SL Hunting AI Agent
(under "signal_generators/sl_hunting_ai_agent/"). Unlike every other strategy it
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
Two more OPTIONAL workers keep trades overnight. BTST buys a weekly option and sells it
the next morning. EMA Swing (docs/adr/0029) trades index and share FUTURES on 15-minute
candles, long or short, for as long as five moving averages stay in order. It is paper
only, and it is the one strategy that trades something other than options.
When both optional agents are enabled, the configured roster can reach approximately
31 workers; enable and virtual-trading gates keep the running total configuration-dependent.

EXPIRY RULES (the explicit if-else the user asked for)
------------------------------------------------------
Different strategies pick different expiries. Rather than burying this
in a single overloaded method, every worker is explicit about which
expiry rule it uses:

    if strategy belongs to the "Hedged Puts" family, is the Long Strangle,
    is the Short Straddle, is SL Hunting's NIFTY leg (SLH-008), or is a CPR AI (Trend-Day Rider) entry
        -> use OptionsContractResolver.get_current_week_expiry()
           (the FIRST expiry on or after today)
    else
        -> use OptionsContractResolver.get_target_expiry()
           (the SECOND expiry on or after today, i.e. "next-next")

    EMA Swing trades monthly futures instead and has its own rule
    (FuturesUnderlying.contract_for): the nearest expiry AFTER today.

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

WHY ONE PROCESS INSTEAD OF SEPARATE PROGRAMS
--------------------------------------------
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
        +-- ShortStraddleVWAPWorker    (two-leg SELL ATM CE+PE below their own VWAP, unhedged)
        +-- BTSTWorker                 (OPTIONAL opt-in: holds weekly options overnight)
        +-- EMASwingWorker             (OPTIONAL opt-in: holds futures for days, paper only)

The split is intentional: the core ATM workers, TradingBot ports, and optional
ATM agents share an `enter_position` / `exit_position` flow, so it is hosted on
`AtmSingleLegStrategyWorker`. The hedged workers each implement
their own enter / exit because the position shape, leg count, and
PnL math differ - and the Delta-0.2 worker further differs in that
it carries TWO simultaneous hedged positions (one CE, one PE) and
ignores OHLC entirely (its triggers are option-leg LTPs against a
09:20 reference).

WHERE THE CODE LIVES (since the runner was split into `trading_runtime/`)
------------------------------------------------------------------------
Until December 2026 everything below sat in this one 24,000-line file. It now
lives in a package whose modules only ever import "downwards", in this order
(a test enforces that workers never import the runner modules):

    trading_runtime/config.py         .env loading, the `_env_*` / `_scaled_*`
                                      helpers, every env-resolved constant,
                                      `load_module()`, the strategy-logic module
                                      loads and broker `execution_client` selection
    trading_runtime/market_data.py    SharedMarketDataStore, positions, the Dhan
                                      market-data client, OptionsContractResolver,
                                      the REST and websocket fetchers
    trading_runtime/live_safety.py    broker login + the flat-account startup
                                      audit (`_audit_live_account`)
    trading_runtime/alerts.py         non-blocking runner alerts for the notifier
    trading_runtime/workers/base.py   BasePaperStrategyWorker (run loop, live
                                      order path, session bookkeeping)
    trading_runtime/workers/atm.py    the ATM single-leg family + CPR / CPR Algo 3 /
                                      CPR Algo 4 / CPR AI workers
    trading_runtime/workers/signal_gen.py  the TradingBot / Regime Adaptive
                                      factory and the SL Hunting AI worker
    trading_runtime/workers/hedged.py      the two hedged-spread workers + Delta-0.2
    trading_runtime/workers/strangle.py    the Long Strangle worker
    trading_runtime/workers/straddle.py    the Short Straddle VWAP worker
    trading_runtime/workers/btst.py        the overnight BTST worker
    trading_runtime/workers/ema_swing.py   the multi-day EMA Swing futures worker
    trading_runtime/runner/live.py         the live-trading gates
                                      (`_live_config_errors`, startup arming,
                                      dashboard live/paper requests)
    trading_runtime/runner/session.py      crash-durable session-state snapshots
    trading_runtime/runner/dashboard.py    the read-only dashboard's collector/chart
    trading_runtime/runner/reporting.py    Telegram, the EOD summary, Google Sheet
    trading_runtime/runner/supervisor.py   thread supervision, shutdown, the
                                      position-group monitor wiring
    trading_runtime/runner/main.py         `main()`: builds and runs one session

HOW THE OLD NAMES KEEP WORKING (the "compatibility facade" below)
-----------------------------------------------------------------
Scripts, operators and ~860 tests still write `nifty_multi_strategy_master.X`.
This file therefore star-imports every runtime module (each one lists ALL its
names, underscored helpers included, in `__all__`), so every old name is still
here. Reading a name is the easy half. WRITING one is the subtle half: a test
doing `patch.object(master, "LIVE_BROKER", "ZERODHA")` must change the value
the CODE sees, and the code now reads its OWN module's globals (for example
`trading_runtime.workers.base.LIVE_BROKER`), not this file's. So the module's
class is swapped for `_CompatibilityFacade`, whose `__setattr__` copies the
write into every runtime module that holds that name, and whose
`__getattribute__` reads the live value back from them.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from trading_runtime.config import *  # noqa: F403
from trading_runtime.market_data import *  # noqa: F403
from trading_runtime.runner.dashboard import *  # noqa: F403
from trading_runtime.runner.live import *  # noqa: F403
from trading_runtime.runner.main import main
from trading_runtime.runner.reporting import *  # noqa: F403
from trading_runtime.runner.session import *  # noqa: F403
from trading_runtime.runner.supervisor import *  # noqa: F403
from trading_runtime.workers.atm import *  # noqa: F403
from trading_runtime.workers.base import *  # noqa: F403
from trading_runtime.workers.btst import *  # noqa: F403
from trading_runtime.workers.ema_swing import *  # noqa: F403
from trading_runtime.workers.hedged import *  # noqa: F403
from trading_runtime.workers.signal_gen import *  # noqa: F403
from trading_runtime.workers.straddle import *  # noqa: F403
from trading_runtime.workers.strangle import *  # noqa: F403

# Every runtime module that is loaded by now (the star imports above loaded
# them all), in import order. The facade forwards reads and writes to these.
_FACADE_MODULES = tuple(
    module
    for module_name, module in tuple(sys.modules.items())
    if module_name == "trading_runtime" or module_name.startswith("trading_runtime.")
    if isinstance(module, types.ModuleType)
)


class _CompatibilityFacade(types.ModuleType):
    """Keep legacy root-level reads and patches connected to their owners.

    Worker methods and runner functions now resolve globals in their extracted
    modules. Forwarding attribute writes lets existing integrations and tests
    that patch ``nifty_multi_strategy_master.SYMBOL`` continue to affect those
    globals while callers migrate to the owning modules.
    """

    def __getattribute__(self, name: str) -> Any:
        """Return ``name``'s CURRENT value from the runtime module that holds it.

        Dunder names and the module list itself are this file's own and are read normally.
        """
        # Dunder names (`__file__`, `__dict__`, ...) are this file's own. For
        # everything else, answer with the CURRENT value held by a runtime
        # module, so a value patched there is what a reader of this facade sees.
        if not name.startswith("__") and name not in {"_FACADE_MODULES"}:
            modules = types.ModuleType.__getattribute__(self, "_FACADE_MODULES")
            for owner in reversed(modules):
                if name in vars(owner):
                    return getattr(owner, name)
        return types.ModuleType.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Set ``name`` here AND in every runtime module that holds it, so the code sees the change."""
        # Copy the write into EVERY runtime module that holds the name. A
        # setting such as `LIVE_BROKER` is imported by value into several
        # modules, so changing only its defining module would leave the others
        # reading the old value.
        modules = types.ModuleType.__getattribute__(self, "_FACADE_MODULES")
        for owner in modules:
            if name in vars(owner):
                setattr(owner, name, value)
        types.ModuleType.__setattr__(self, name, value)


# Python lets a module object change its class to a ModuleType subclass. This
# one line is what makes `nifty_multi_strategy_master.X = value` (and
# `unittest.mock.patch.object(...)`) reach the runtime modules.
sys.modules[__name__].__class__ = _CompatibilityFacade

if __name__ == "__main__":
    main()
