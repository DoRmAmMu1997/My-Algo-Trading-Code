# Architecture documentation

This folder is the committed design record for the NIFTY multi-strategy trading
system. It answers "how is this thing built, and why is it built that way"
without requiring a reader to open the runner's source (`trading_runtime/`) first.

It is **not** operator documentation. For setup, credentials, `.env` keys and
day-to-day commands, read the root [`README.md`](../README.md) and each
component folder's own `README.md`.

## Layout

| Folder | What lives there | When to read it |
|---|---|---|
| [`hld/`](hld/) | One high-level design covering the whole repository | First. Start with [`hld/system_overview.md`](hld/system_overview.md). |
| [`lld/`](lld/) | One low-level design per component | When changing that component. |
| [`adr/`](adr/) | Architecture Decision Records — the *why* behind decisions already baked in | Before proposing to reverse one. |
| [`renko_box_size_study_2026_12_23.md`](renko_box_size_study_2026_12_23.md) | How Renko's 30-point bricks were chosen, and what the live worker earns with them | Before changing Renko's brick size, history or filters. |
| `superpowers/` | Per-session agent plans and specs. **Untracked** (`.gitignore`). | Never — it is a working scratchpad, not product documentation. |

## Reading order for a new contributor

1. [`hld/system_overview.md`](hld/system_overview.md) — the process, the threads, the data flow.
2. [`lld/risk_and_safety.md`](lld/risk_and_safety.md) — this is live-money code; read the safety model before anything else.
3. [`lld/master_runner.md`](lld/master_runner.md) — startup gates, supervision, shutdown.
4. Then the LLD for whichever component you are touching.

## Low-level designs

| Component | Document |
|---|---|
| Process lifecycle, thread supervision, startup/shutdown | [`lld/master_runner.md`](lld/master_runner.md) |
| Market data: REST poller, websocket producer, shared store, health gates | [`lld/market_data.md`](lld/market_data.md) |
| Strategy worker family and the signal-generator factory | [`lld/strategy_workers.md`](lld/strategy_workers.md) |
| Option contract resolution and order placement | [`lld/execution_and_brokers.md`](lld/execution_and_brokers.md) |
| Risk, sizing, and the live-trading safety model | [`lld/risk_and_safety.md`](lld/risk_and_safety.md) |
| SL Hunting AI Agent (optional, Claude) | [`lld/sl_hunting_ai_agent.md`](lld/sl_hunting_ai_agent.md) |
| CPR Codex AI Agent (optional, Codex) | [`lld/cpr_codex_ai_agent.md`](lld/cpr_codex_ai_agent.md) |
| Regime Adaptive router | [`lld/regime_adaptive.md`](lld/regime_adaptive.md) |
| CPR Algo 4 (deterministic Intraday SRSI VWAP) | [`lld/cpr_algo4.md`](lld/cpr_algo4.md) |
| Configuration and drift detection | [`lld/configuration.md`](lld/configuration.md) |
| Telegram alerts, EOD P&L sheet, logging | [`lld/reporting_and_observability.md`](lld/reporting_and_observability.md) |
| Read-only loopback monitoring dashboard (optional) | [`lld/monitoring_dashboard.md`](lld/monitoring_dashboard.md) |
| Data extraction and backtesting | [`lld/data_and_backtesting.md`](lld/data_and_backtesting.md) |
| Strategy sandbox: build and backtest strategies in the browser | [`lld/strategy_sandbox.md`](lld/strategy_sandbox.md) |
| Test architecture, coverage budgets, CI | [`lld/testing_and_ci.md`](lld/testing_and_ci.md) |

## Decision records

| ADR | Decision |
|---|---|
| [0001](adr/0001_single_process_thread_per_strategy.md) | One process, one thread per strategy |
| [0002](adr/0002_broker_agnostic_execution_contract.md) | Broker-agnostic execution contract, fail-closed broker selection |
| [0003](adr/0003_acknowledgement_is_not_a_fill.md) | Typed order outcomes and a quantity-bearing ledger |
| [0004](adr/0004_paper_by_default_double_gate.md) | Paper by default behind a two-flag live gate |
| [0005](adr/0005_rest_vs_websocket_market_data.md) | REST polling as default, websocket as opt-in producer |
| [0006](adr/0006_per_strategy_size_multiplier.md) | Per-strategy size multiplier, deliberately not global |
| [0007](adr/0007_llm_agents_as_opt_in_workers.md) | LLM agents as opt-in workers with host-owned gates |
| [0008](adr/0008_single_env_as_config_source.md) | A single `.env` as the only configuration source |
| [0009](adr/0009_importlib_loading_for_spaced_filenames.md) | `importlib` loading instead of renaming spaced files |
| [0010](adr/0010_tests_in_a_mirrored_tests_tree.md) | Tests consolidated into a mirrored top-level `tests/` tree |
| [0011](adr/0011_committed_docs_untracked_superpowers.md) | Committed `docs/` set; Superpowers workspace untracked |
| [0012](adr/0012_crash_durable_session_state.md) | Per-trade P&L and open positions persisted during the session |
| [0013](adr/0013_codeql_false_positive_triage.md) | Five CodeQL alerts dismissed as false positives, not patched (addendum: a sixth, Zerodha's mandated login checksum) |
| [0014](adr/0014_tiered_rename_of_spaced_filenames.md) | Spaced filenames renamed in reviewable tiers, master last (supersedes 0009) |
| [0015](adr/0015_rolling_relative_strike_expired_options.md) | Expired-options history kept in rolling relative-strike form, expiry date derived |
| [0016](adr/0016_read_only_loopback_monitoring_dashboard.md) | A read-only loopback dashboard, served by the runner itself |
| [0017](adr/0017_chart_only_cpr_on_a_truncated_prior_session.md) | The dashboard's CPR reads a truncated prior session; the strategies' does not |
| [0018](adr/0018_cpr_algo4_as_separate_worker.md) | CPR Algo 4 is its own worker, not a fourth algo inside the CPR worker |
| [0019](adr/0019_cpr_ai_trend_day_rider.md) | CPR AI trades the Trend-Day Rider: a backtested gate that Codex may only veto |
| [0020](adr/0020_a_second_index_on_the_monitoring_chart.md) | The chart gains a NIFTY/BankNIFTY switch, a chart-only indicator menu and hand-drawn S/R: an instrument dimension in the store, the feed-health gate pinned to the primary, browser-side indicator maths kept honest by a node drift test, and drawings in localStorage because the server is GET-only |
| [0021](adr/0021_dashboard_live_mode_toggle.md) | An opt-in per-strategy LIVE/PAPER toggle on the dashboard: one guarded POST that only queues a request, a runtime twin of the startup live gate, and only the worker's own thread changes its mode, only while flat |
| [0022](adr/0022_position_group_target_monitor.md) | An opt-in thread squares off groups of hand-carried Zerodha/mStock option-selling legs at a rupee target: an operator-owned groups file, prices from the Dhan feed exempt from the feed-health gate, a bid/ask re-check and a broker-book pre-check before any order, shorts closed first, no blind retries, its own single live switch -- and Zerodha/mStock as ordinary adapters that are also `LIVE_BROKER` choices |
| [0023](adr/0023_account_audit_tolerates_declared_carried_legs.md) | An opt-in switch lets the flat-account audit excuse carried legs the operator declared in a group of the groups file: exact symbol/NRML/quantity match only, strategies must trade INTRADAY, every failure tolerates nothing, one helper behind all four account checks, and no live entry on a declared contract |
| [0024](adr/0024_btst_overnight_book_and_audit_excusal.md) | BTST can hold live positions overnight, so it keeps its own crash-durable overnight book; the account audit excuses its LIVE legs only on an exact symbol/NRML/quantity match and only while BTST is armed live; BTST carries (not flattens) on square-off, Ctrl+C, crash and feed loss; live only on Kotak/Zerodha/mStock |
| [0025](adr/0025_snake_case_for_every_path.md) | Every folder and file is `snake_case` (supersedes 0014 on folder names), enforced by a test, with a one-time script for the files git does not track |
| [0026](adr/0026_unhedged_short_straddle.md) | The Short Straddle sells the ATM CE and PE with no hedge: both legs or neither, a daily loss limit as the only brake, and no exception to the entry freeze |
| [0027](adr/0027_react_frontend_with_a_committed_build.md) | The dashboard page is a React app in `frontend/`, built into the folder the runner serves and committed, so running the bot never needs Node |
| [0028](adr/0028_strategy_sandbox_as_a_separate_program.md) | The strategy sandbox runs as its own program with no path to a broker; a strategy is checked data, never code; indicators are computed once and proven not to look ahead |
| [0029](adr/0029_ema_swing_futures_on_paper.md) | EMA Swing holds index and share futures for days, on paper only: a swing book of its own, a `paper_only` flag that leaves other strategies' live trading alone, and the day's last two candles decided the next morning |

## Keeping these documents honest

Architecture documents that drift are worse than no documents. Two habits keep
this set usable:

- **Change the LLD in the same commit as the code.** If a pull request changes
  how a component behaves, its LLD is part of that pull request.
- **Never restate a number the code owns.** Prefer "the default is defined in
  `dependencies/env.example`" to copying the value here. Where a specific value
  genuinely matters to the design (the 10-second broker deadline, the 90%
  coverage budget), it is stated once with the file that owns it named next to it.

ADRs are append-only history. When a decision changes, add a new ADR that
supersedes the old one and mark the old one `Superseded`; do not edit the
original's decision.
