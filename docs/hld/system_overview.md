# HLD — NIFTY multi-strategy trading system

**Status:** Current
**Scope:** the whole repository
**Audience:** anyone about to change the runtime, add a strategy, or add a broker

---

## 1. What the system is

A single-machine, single-process trading system for NIFTY index options. It runs
an approximately 29-strategy core roster plus two independently opt-in AI agents
concurrently against one shared market-data feed, decides entries and exits per
strategy, and executes those decisions either on paper (default) or through a
real broker (explicitly enabled, per strategy).

The two optional agents sit **outside** that core roster and are enabled
independently of each other, so neither the configured nor the running worker
total can be read off the core number:

| Optional agent | Provider | Default | Detail |
|---|---|---|---|
| **SL Hunting AI Agent** | Claude (`claude-agent-sdk`) | off (`SL_HUNTING_ENABLED`) | [`lld/sl_hunting_ai_agent.md`](../lld/sl_hunting_ai_agent.md) |
| **CPR Codex AI Agent** | Codex (subprocess + MCP) | off (`CPR_AI_ENABLED`) | [`lld/cpr_codex_ai_agent.md`](../lld/cpr_codex_ai_agent.md) |

With both enabled the configured roster reaches about 30 workers, while the
per-strategy enable and virtual-trading gates keep the *running* roster
configuration-dependent.

It has been running live since May 2026. Every design decision in this document
is weighted by that: **the system is allowed to miss a trade; it is not allowed
to lose track of a position.**

### The three phases

```
   fetch                        backtest                      run
   -----                        --------                      ---
 DhanHQ REST      ──►     backtesting.py over          multithreaded front test
 1-min OHLC CSV           the same 1-min CSV           (paper by default, live
 (data_extractors/)       (backtest_files/)              when explicitly enabled)
```

A separate program, [the strategy sandbox](../lld/strategy_sandbox.md), covers the step before
all this: trying out a rule in the browser, on the same candles, before anybody writes it as a
strategy.

Only the third phase touches money. The first two exist so that a strategy's
behaviour is known before it is given capital, and both consume the *same*
1-minute candles the live runner consumes — which is why the websocket producer
trues its bars up against official REST candles (see §5.2).

---

## 2. Requirements

### 2.1 Functional

| # | Requirement |
|---|---|
| F1 | Run many independent strategies concurrently against one market-data feed. |
| F2 | Each strategy independently decides entry/exit on NIFTY ATM options (some on multi-leg baskets). |
| F3 | Execute on paper by default; execute live only when explicitly enabled for both the process and the strategy. |
| F4 | Support more than one broker behind one interface, switchable by configuration. |
| F5 | Track live exposure conservatively within a running process, including partial fills and lost responses. After a restart, refuse live startup when the broker account is not clean and require operator reconciliation. |
| F6 | Report every entry/exit to Telegram, and per-strategy end-of-day P&L to a Google Sheet. |
| F7 | Be entirely configuration-driven from one file; nothing hard-coded per run. |

### 2.2 Non-functional

| Dimension | Target and why |
|---|---|
| **Latency** | Seconds, not milliseconds. Strategies act on *completed* 1-minute (or resampled 5-minute) candles, so a 2–5 second data lag is inside the decision granularity. This is the single most important non-functional fact about the system: **it is not a low-latency system**, and no design should be justified by latency. |
| **Throughput** | One index, ~30 workers, a handful of legs each. Trivial. Never the constraint. |
| **Availability** | One trading session per day, ~09:15–15:30 IST. A crash mid-session is a *safety* event (exposure may exist), not an availability event. |
| **Correctness** | Fail-closed everywhere. An unknown broker name disables live trading. An unreadable quote refuses a live entry. Ambiguous fill state freezes new live entries rather than guessing. |
| **Cost** | One DhanHQ subscription, one broker account, optionally one Claude and one Codex subscription. No cloud infrastructure. |
| **Operability** | One operator (the author). Everything must be diagnosable from one log file and one `.env` audit command. |

### 2.3 Constraints that shaped the design

- **One person maintains this.** Complexity that needs a team to keep alive is a
  liability, not a feature. This rules out an event-bus, a database, or a
  service mesh for a workload that fits in one process (see [ADR-0001](../adr/0001_single_process_thread_per_strategy.md)).
- **Broker APIs are the unreliable part.** Not the strategies, not the data
  volume. The safety machinery is concentrated at that boundary.
- **Strategy folders are not Python packages.** Their modules import each other by
  bare name (`import cpr_ai_schema`), which shapes module loading and test layout.
  The names themselves are ordinary `snake_case` since
  [ADR-0025](../adr/0025_snake_case_for_every_path.md); before
  [ADR-0014](../adr/0014_tiered_rename_of_spaced_filenames.md) they contained spaces.
- **The feed carries no volume.** Anything volume-derived (true VWAP, breadth)
  is either a documented proxy or deliberately unimplemented.

---

## 3. Context

```
                       ┌───────────────────────────────┐
   DhanHQ Data API ───►│                               │
   (REST + optional    │   Front-test master process   │──► Telegram (alerts)
    marketfeed WS)     │   (one Python process)        │
                       │                               │──► Google Sheets (EOD P&L)
   Broker API      ◄──►│                               │
   (Kotak | Shoonya |  │                               │──► rotating log file
    Flattrade | Dhan)  └───────────────────────────────┘
                                     ▲
   Claude / Codex  ◄─────────────────┘  (optional, only if the AI agents are enabled)
   subscriptions
```

Beside that process there may be two browser pages. The **dashboard** is served by the process
itself and only shows what it is doing. The **strategy sandbox** is a program of its own:

```
   browser ──► 127.0.0.1:8787  dashboard, inside the front-test process   (reads; one opt-in switch)
   browser ──► 127.0.0.1:8788  strategy sandbox, a separate process       (no broker, no .env)
                                     └─► candle and option CSVs in backtest_outputs/
```

Both answer only on this computer. They are two pages of one React app, and share nothing while
they run except a link.

Note that DhanHQ appears on both sides of the boundary: it is the market-data
provider for every run, and it is *also* one of the four selectable execution
brokers. The two sessions are deliberately kept separate (`DhanBrokerClient` for
data, `dhan_execution_client` for orders) so a data-side token problem cannot
silently affect order placement, or vice versa.

---

## 4. Component view

```
                       nifty_multi_strategy_master.py
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │                                                                              │
 │  main()                                                                      │
 │   ├─ config load + validation      (_env_* / _scaled_* / _live_config_errors)│
 │   ├─ startup exposure audit        (dependencies/startup_exposure.py)        │
 │   ├─ thread start + supervision    (_start_and_supervise_runtime_threads)    │
 │   └─ shutdown: flatten → confirm   (dependencies/trading_lifecycle.py)       │
 │                                                                              │
 │  ┌─────────────────────┐      writes      ┌──────────────────────────────┐   │
 │  │ Market data producer│ ───────────────► │   SharedMarketDataStore      │   │
 │  │ (exactly one of):   │                  │   ─ lock-guarded             │   │
 │  │  CentralMarketData  │                  │   ─ 1-min OHLC frames        │   │
 │  │  Fetcher   (REST)   │                  │   ─ LTP cache per leg        │   │
 │  │  WebSocketMarketData│                  │   ─ MarketDataHealth state   │   │
 │  │  Fetcher   (ticks)  │                  └──────────────┬───────────────┘   │
 │  └─────────────────────┘                        reads    │                   │
 │                                                          ▼                   │
 │  ┌────────────────────────────────────────────────────────────────────────┐  │
 │  │  Strategy worker threads (one per enabled strategy)                     │  │
 │  │                                                                        │  │
 │  │   BasePaperStrategyWorker                                              │  │
 │  │    └─ AtmSingleLegStrategyWorker ── Renko, EMA, HeikinAshi,            │  │
 │  │        │                            ProfitShooter, OpeningStrike,      │  │
 │  │        │                            CPR, CPRAlgo3, CPRAlgo4, CPR AI,   │  │
 │  │        │                            SL Hunting AI (optional),          │  │
 │  │        │                            + 14 factory-built ports           │  │
 │  │        └─ NextOpenAtmStrategyWorker ── Goldmine, MoneyMachine          │  │
 │  │    ├─ SupertrendBullishWorker    (sells puts, hedged)                  │  │
 │  │    ├─ DonchianBearishWorker      (sells calls, hedged)                 │  │
 │  │    ├─ Delta20HedgedSpreadWorker  (4-leg spread)                        │  │
 │  │    ├─ LongStrangleWorker         (dual-leg OTM basket)                 │  │
 │  │    ├─ ShortStraddleVWAPWorker    (sells ATM CE + PE, unhedged)         │  │
 │  │    ├─ BTSTWorker                 (optional, holds overnight)           │  │
 │  │    └─ EMASwingWorker             (optional, futures for days, paper)   │  │
 │  └───────────────┬─────────────────────────────────┬──────────────────────┘  │
 │                  │ enter_position/exit_position    │ event dicts             │
 │                  ▼                                 ▼                         │
 │  ┌────────────────────────────────┐   ┌────────────────────────────────┐     │
 │  │ ExecutionSafetyCoordinator     │   │ queue.Queue                    │     │
 │  │  ─ one shared broker lock      │   │   └─► TelegramMessageWorker    │     │
 │  │  ─ rate limiting               │   │        (best-effort, one thread)│     │
 │  │  ─ 10s deadline per call       │   └────────────────────────────────┘     │
 │  │  ─ execution_ledger (qty)      │                                          │
 │  └───────────────┬────────────────┘                                          │
 └──────────────────┼───────────────────────────────────────────────────────────┘
                    ▼
        execution_client  (broker-agnostic surface, ADR-0002)
        ├─ kotak_api/kotak_execution.py
        ├─ shoonya_api/shoonya_execution.py   (+ vendored NorenApi.py)
        ├─ flattrade_api/flattrade_execution.py
        ├─ dhan_api/dhan_execution.py
        ├─ zerodha_api/zerodha_execution.py
        └─ mstock_api/mstock_execution.py
```

Shared, broker-neutral primitives live in `dependencies/` and are deliberately
*small, pure and heavily tested* — they carry the highest coverage budgets in the
repository (90%; see [`../lld/testing_and_ci.md`](../lld/testing_and_ci.md)):

| Module | Responsibility |
|---|---|
| `broker_contract.py` | The four normalized order outcomes and the adapter Protocol |
| `execution_ledger.py` | Quantity-bearing state per live leg; cumulative fills as deltas |
| `startup_exposure.py` | Read-only pre-flight audit of broker orders and positions |
| `trading_lifecycle.py` | Flatten-then-stop shutdown state machine |
| `market_data_health.py` | Candle validation and feed-freshness state |
| `tick_bar_builder.py` | Pure tick→bar helpers for the websocket producer |
| `risk_sizing.py` | Fail-closed lot sizing against a rupee budget |
| `next_open_entry.py` | One-bar lifetime and price rebasing for `NEXT_OPEN` signals |
| `order_splitting.py` | Split oversized orders into exchange-legal chunks |
| `secret_redaction.py` | Scrub credentials from logs, crash reports, alerts and journals |
| `hidden_prompt.py` | Ask for a password or login code without showing it on the screen |
| `diagnostic_preflight.py` | Local checks shared by the six broker diagnostics |

---

## 5. Data flow

### 5.1 The decision loop (one strategy, one bar)

```
 producer thread                worker thread
 ───────────────                ─────────────
 poll/tick ─► validate ─► store
                            │
                            ├─► worker wakes on its poll interval
                            │     read 1-min frame + LTP snapshot
                            │     health gate: is the feed fresh?      ── stale ──► hold / liquidate
                            │     resample to the strategy's timeframe
                            │     signal logic (signal_generators/…)   ── none ───► sleep
                            │     resolve ATM strike + expiry
                            │     spread gate (<PREFIX>_MAX_SPREAD_PCT) ─ too wide ► skip
                            │     size: risk_sizing.SizingDecision      ─ over budget ► skip
                            │     double gate: LIVE_TRADING_ENABLED
                            │                  && <PREFIX>_LIVE_TRADING
                            ├─────► paper path: record fill at LTP
                            └─────► live path: ExecutionSafetyCoordinator
                                                 └─► execution_client.place_market_order
                                                       └─► poll status → typed OrderResult
                                                             └─► execution_ledger applies filled qty
```

A few workers also fetch candles of their own, because the shared 7-day NIFTY frame is
not enough for them: CPR Algo 3 (two option charts), SL Hunting (BankNIFTY) and Renko
(40 days of NIFTY, once per session; see
[`../lld/strategy_workers.md`](../lld/strategy_workers.md) §5.1). A request that fails
affects only the worker that made it.

The critical property of this loop is that **every gate fails closed**. A
missing quote, a malformed candle, a malformed size multiplier, an unknown
broker name — each one refuses the live action rather than proceeding on a
guess. Several of them (the spread gate, the size multiplier) deliberately
behave *differently* in paper and live: paper is allowed to proceed when the
failure is an API problem rather than a market fact, so an infrastructure blip
does not cost a paper data point.

### 5.2 Market data, two producers, one contract

Exactly one producer thread runs, selected by `MARKET_DATA_SOURCE` and failing
closed to REST on any unrecognised value.

```
 REST (default)                        WEBSOCKET (opt-in, paid Data API)
 ──────────────                        ─────────────────────────────────
 poll full window every 2-5s           ticks build the forming minute live
        │                              REST warmup at start
        │                              REST gap-backfill on reconnect
        │                              once per minute: true-up completed
        │                                candles against official REST candles
        ▼                                (official wins; divergence logged)
        └──────────────► SharedMarketDataStore ◄──────────────┘
```

Both write the *same* shape into the same store, so no strategy knows or cares
which producer is running. The true-up is what makes that claim safe: without
it, tick-built candles could drift from the candles the backtests used. See
[ADR-0005](../adr/0005_rest_vs_websocket_market_data.md).

### 5.3 Reporting

Trade events are published to a `queue.Queue` and drained by a single
`TelegramMessageWorker`. The queue exists so Telegram latency or downtime can
never block a trading decision — alerting is best-effort by design.

End-of-day P&L takes a deliberately indirect route: on a clean shutdown, the
runner **parses its own append-mode log** for each strategy's realised P&L and
writes it to the Google Sheet. Parsing a log rather than reading in-memory
totals means a partially crashed session still reports what it actually did, and
the month can be backfilled from the same log.

---

## 6. Concurrency model

| Thread | Count | Role |
|---|---|---|
| Market data producer | 1 | Poll or stream; write the shared store |
| Strategy workers | ~29 core + up to 2 optional agents, minus disabled ones | Read the store, decide, execute |
| Telegram worker | 1 (if enabled) | Drain the event queue |
| Main | 1 | Start, supervise, shut down |
| Dashboard | 1 builder, plus one short-lived thread per request (if enabled) | Copy the state for the page; never touches a worker or a broker |

The strategy sandbox has no thread here. It is a separate process that lowers its own priority,
so a five-year backtest cannot delay a live decision.

Shared state is kept behind a small, explicit set of synchronization boundaries:

1. `SharedMarketDataStore` owns the lock-guarded OHLC, LTP and option-subscription
   maps. It also aggregates the independently synchronized `MarketDataHealth`,
   `ExecutionSafetyCoordinator` and `ExecutionLedger` safety components.
2. Broker-session access is serialized so workers cannot submit through the
   shared client concurrently.
3. `TradingLifecycle` plus shutdown events coordinate process-wide and
   worker-local stopping without interrupting a thread during an order.
4. The optional Telegram `queue.Queue` is the thread-safe hand-off between
   strategy workers and the reporting worker.

Positions, realised P&L and strategy decisions remain worker-local. The design
is tractable because every cross-thread path has a named owner and synchronization
rule—not because the process literally contains only two mutable objects (see
[ADR-0001](../adr/0001_single_process_thread_per_strategy.md)).

The GIL is not a problem here because the workload is overwhelmingly I/O-bound
(HTTP calls and sleeps) and the CPU work per bar is small pandas operations on
frames of a few hundred rows.

---

## 7. Failure model

The system is designed around the failure modes that actually happen, in
descending order of how much they can cost:

| Failure | Detection | Response |
|---|---|---|
| **Order acknowledged but fill unknown** | `OrderStatus.UNKNOWN` / `PARTIAL` from the adapter | Exposure may exist. Freeze new live entries, keep exits available, reconcile. **Never** treat an ack or an order ID as proof of fill. ([ADR-0003](../adr/0003_acknowledgement_is_not_a_fill.md)) |
| **Live exit rejected** | typed `REJECTED` on an exit | The position stays open. The runner does not pretend it closed. |
| **Live entry rejected, zero fill** | typed `REJECTED` **and** zero filled quantity | Only then does the entry fall back to paper. |
| **Broker call hangs** | 10-second deadline that *includes* the shared-lock and rate-limit wait | Abort the call. One hung HTTP request must not stall the shared lock and with it every other worker. |
| **Feed goes stale** | `MarketDataHealth` (10s LTP / 150s bar / 30s liquidation thresholds) | Refuse new entries; liquidate open positions past the liquidation threshold. |
| **Malformed candle** | `validate_ohlc_frame` | Reject the snapshot; do not publish it. Strategies see the last good data, never a bad one. |
| **Exposure present at startup** | `startup_exposure` read-only audit of orders *and* positions | Do not start live workers into a book this process did not create. |
| **Credentials in a log, alert or crash report** | `protect_process_output()` on the root logger and Python's crash hooks; broker reasons clean themselves | Scrubbed before the text reaches the console, a file or Telegram, including exception tracebacks and lazy `%s` args. |
| **AI agent errors** | any SDK/agent exception | Becomes a safe HOLD. The separate mechanical risk loop keeps checking stop, target, max-loss, stale data and square-off regardless. |
| **Config typo** | `_live_config_errors` at startup, `algo.py check-env` on demand | Malformed size knobs block that strategy from live (paper falls back to 1). |

The recurring shape: **an ambiguous state is treated as the dangerous state.**

---

## 8. Key trade-offs

| Decision | What we gain | What we pay | ADR |
|---|---|---|---|
| One process, thread per strategy | A small set of explicit in-process synchronization boundaries; trivial deployment; one log | No horizontal scale; one crash stops everything; GIL caps CPU-bound work | [0001](../adr/0001_single_process_thread_per_strategy.md) |
| Broker-agnostic contract | Swap brokers by config; one execution path to test | Every adapter must contain its broker's quirks rather than leak them | [0002](../adr/0002_broker_agnostic_execution_contract.md) |
| Typed outcomes + quantity ledger | Cannot mistake an ack for a fill | More states for callers to handle; `UNKNOWN` needs an operator | [0003](../adr/0003_acknowledgement_is_not_a_fill.md) |
| Paper by default, two flags for live | A single flag can never be enough to risk money | Two places to change; easy to think you are live when you are not | [0004](../adr/0004_paper_by_default_double_gate.md) |
| REST default, websocket opt-in | Lower API load without betting the session on a socket | Two producers to keep behaviourally identical | [0005](../adr/0005_rest_vs_websocket_market_data.md) |
| Per-strategy size multiplier, no global | One typo cannot enlarge every strategy | Scaling the whole book means editing every strategy | [0006](../adr/0006_per_strategy_size_multiplier.md) |
| LLM agents opt-in, host owns gates | A model can be wrong without being dangerous | Two runtimes and two subscriptions to maintain | [0007](../adr/0007_llm_agents_as_opt_in_workers.md) |
| One `.env` | One place to look; one place to audit | A large flat file; discovery depends on `env.example` staying current | [0008](../adr/0008_single_env_as_config_source.md) |
| Dashboard page in React, build committed | Normal tooling and tests; the trading machine needs no Node | A generated file in git, kept honest by CI | [0027](../adr/0027_react_frontend_with_a_committed_build.md) |
| Strategy sandbox as its own program | Works in the evening; the trading process gains no code path | One more command; a second replay engine to keep correct | [0028](../adr/0028_strategy_sandbox_as_a_separate_program.md) |
| Strategy modules loaded by path (`load_module`) | One shared copy of each module; siblings keep their bare-name imports | Tests need explicit path bootstraps | [0009](../adr/0009_importlib_loading_for_spaced_filenames.md), [0025](../adr/0025_snake_case_for_every_path.md) |

---

## 9. Scale and what to revisit

The system is nowhere near a resource limit, so "scale" here means *scope*, not
load. The things that would actually force a redesign:

| If this changes | What breaks first | Likely response |
|---|---|---|
| **A second index traded as a first-class product** (not just BankNIFTY confirmation/mirror) | `SharedMarketDataStore` and the ATM resolution path both assume NIFTY is the primary underlying | Parameterize the underlying; one producer per index |
| **A strategy needs sub-second reaction** | The whole completed-candle model, and the 2–5s REST cadence | Not an increment — a different system. Do not stretch this one into it. |
| **More than ~50 workers** | Thread count is still fine; the shared broker lock becomes the queue | Per-broker connection pool, or batch order submission |
| **Multi-account or multi-operator** | `execution_ledger` and the startup audit assume one account, one process | Account-scoped ledger keys; a real store instead of in-process state |
| **The runner must survive a mid-session restart** | Ledger state is in-process; recovery today is operator-driven reconciliation | Persist the ledger (SQLite) and rebuild from the broker book on start |
| **Someone else joins the project** | Nothing technical — but the "small enough to hold in one head" premise behind ADR-0001 | Revisit ADR-0001 honestly rather than growing the master file |

The runner used to be a single 17,000-line file, the main reason a change here
was slow. PR #283 split it into the `trading_runtime/` package without changing
behaviour. `nifty_multi_strategy_master.py` remains as the entry point and keeps
the old names working.

---

## 10. Where to go next

- Component internals: [`../lld/`](../lld/)
- Why a decision was made: [`../adr/`](../adr/)
- How to run and configure it: root [`README.md`](../../README.md)
- Live-safety rules in condensed form: [`CLAUDE.md`](../../CLAUDE.md) / [`AGENTS.md`](../../AGENTS.md)
