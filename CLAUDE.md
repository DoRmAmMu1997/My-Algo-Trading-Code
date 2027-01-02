# CLAUDE.md — My-Algo-Trading-Code

> **Before doing any work in this repo**, invoke the **`anthropic-skills:using-superpowers`** skill (it
> surfaces any other relevant skills) and the **`anthropic-skills:karpathy-guidelines`** skill, then
> follow them: simplicity first, surgical changes, surface tradeoffs, and verify before claiming done.
> This is live-money trading code — bias toward caution.

## What this project is
A NIFTY index-options, multi-strategy trading system. The flow is: **fetch** 1-minute OHLC history from
the DhanHQ API → **backtest** strategies on it → **run** a multithreaded "front test" whose approximately
29-strategy core roster and independently opt-in agents execute together — on paper by default, and live
through a real broker when explicitly enabled.
Running live since May 2026; daily per-strategy results are tracked in a Google Sheet.

## Architecture (runtime)
One process, cooperating threads:
- `CentralMarketDataFetcher` (one thread) polls DhanHQ and writes into a **lock-guarded
  `SharedMarketDataStore`** (1-min OHLC + LTPs). Setting `MARKET_DATA_SOURCE=WEBSOCKET`
  (fails closed to REST on any other value; needs the paid Dhan Data API subscription)
  swaps in `WebSocketMarketDataFetcher`: Dhan marketfeed ticks build the bars/LTPs
  (pure helpers in `dependencies/tick_bar_builder.py`), with REST kept for warmup and a
  once-per-minute true-up against official candles.
- **Approximately 29 core strategy worker threads** read that store and decide trades: the `AtmSingleLegStrategyWorker`
  family (Renko / EMA / Heikin-Ashi / Profit-Shooter / Goldmine / Money-Machine / CPR / CPR Algo 3
  (multi-instrument: spot + ITM CE + ITM PE) / CPR Algo 4 (deterministic Intraday SRSI VWAP) /
  Opening-Strike + 13 ported TradingBot strategies + the
  **Regime Adaptive** router), two **hedged option-selling** workers (Supertrend Bullish sells puts,
  Donchian Bearish sells calls), one **Delta-0.2** hedged-spread worker,
  one **long-strangle** worker (time-based dual-leg BUY of OTM1 CE+PE, with momentum re-entry),
  and one **short-straddle** worker.
  **Short Straddle VWAP** (`ShortStraddleVWAPWorker`, `SHORT_STRADDLE_*`, `docs/adr/0026`) SELLS the
  current-week ATM CE and PE when their summed 5-min close is below the pair's own VWAP since 09:15 and buys
  both back above it; unlimited re-entries, one action per candle, strike re-picked while flat and locked in a
  trade. It is the only worker with TWO UNHEDGED short legs, so its daily max loss (Rs 5,000 per lot) is the only
  brake between candles. Entry is both legs or neither: a lone CE is booked and bought back at once, and it is
  deliberately NOT in the frozen-account companion list. The rule is in
  `signal_generators/short_straddle_vwap_signal_generator.py`, which `short_straddle_vwap_backtest.py` drives
  too. It is the first user of option volume (`fetch_index_1m_ohlc(include_volume=True)`, opt-in).
  **Renko** is the one ATM worker with candles of its own: its 30-point bricks are rare, so it loads
  `RENKO_HISTORY_DAYS` (default 40) once per session. It decides on finished minutes only, and waits up to
  15 seconds for a minute's official candle, because bricks built from a provisional price appear and
  vanish again; see `docs/renko_box_size_study_2026_12_23.md`. `renko_live_replay_backtest.py` replays
  these rules, so change both together.
  **Regime Adaptive** (ported from the MIT-licensed
  `workratananmol-hub/nifty-options-paper-trading-bot`) is one worker that switches RULE on ADX:
  opening-range breakout when trending, VWAP fade when ranging, no trade when ADX is missing. Its two
  candidate rules live in `signal_generators/regime_adaptive_strategy/regime_candidates.py` as library
  code with NO worker of their own — deliberately, so the router and a candidate can never take the
  same signal twice. Read that folder's `regime_porting_notes.md` before enabling it live: the feed
  carries no volume so its VWAP is an equal-weight proxy. It is also the first user of the shared
  **bid/ask spread gate** (`<PREFIX>_MAX_SPREAD_PCT`, default 0 = off for every other strategy):
  `_spread_gate_allows_entry` reads `top_bid_price`/`top_ask_price` off the `/optionchain`
  response and refuses an entry wider than the cap in paper AND live, while an unreadable quote
  refuses LIVE only. The source's VIX and breadth vetoes remain unimplemented — absent by choice,
  not for want of data (the source runs on Dhan too).
  **CPR Algo 4** (`CPRAlgo4StrategyWorker`, `CPR_ALGO4_*`) is the deterministic version of the
  SRSI/VWAP playbook CPR AI traded before its Trend-Day Rider (below): the 09:25 5-min close against
  [MIN(S1,PDL), MAX(R1,PDH)] fixes a SIDEWAYS day (Stochastic RSI 20/80 reversals, swing stop) or a
  TRENDING day (VWAP pullbacks with RSI/EMA filters that flip on LH+LL / HH+HL structure and
  re-enter via a reversal sequence); every signal BUYS the ATM CE/PE. Its broker-free engine
  (`signal_generators/cpr_strategy/cpr_algo4_signal_generator.py`) is driven identically by the
  worker and `cpr_algo4_backtest.py`. It is its own worker, NOT a fourth algo inside
  `CPRStrategyWorker` (that worker has one position slot, one live gate and one Sheet row) -- see
  `docs/adr/0018`. Its R1 add and two-leg exit began as a copy of CPR AI's former mechanics; CPR AI
  no longer has an add, so Algo 4 now holds the only copy.
  An **optional, opt-in CPR Codex AI Agent** runs the **Trend-Day Rider** (`docs/adr/0019`, chosen
  from a five-year study on real weekly option premiums). On a completed 5-min bar starting
  11:00-13:30 the host flags a candidate when the session range exceeds ATR5 and the close sits in
  the outer 15% of that range on the trend side of VWAP (bullish also needs 2 of 3 confluence
  factors: beyond R1, a gap up, more than 0.35 x ATR5 from VWAP). That gate lives in
  `cpr_ai_trend_day.py` and is shared with `cpr_ai_trend_day_backtest.py`. Codex, behind four frozen
  no-argument MCP tools, is consulted only on a candidate (accept or veto -- never reverse
  it) and, while a position is open, for premise exits; the host owns every price, gate and order.
  Every entry SELLS the opposite current-week ATM option (bullish PE, bearish CE) with a fixed VWAP
  spot stop, no target, and one entry per session. It is disabled and live-disabled by default under
  the normal global-plus-strategy double gate. Spot stops trigger exits but cannot guarantee fills.
  Ordinary CPR, CPR Algo 3, CPR Algo 4, Regime Adaptive, and CPR AI may coexist with independent
  positions and P&L.
  Another **optional, opt-in** worker is LLM-driven: the **SL Hunting AI Agent** (a Claude agent via
  `claude-agent-sdk`) — off by default (`SL_HUNTING_ENABLED`), it decides once per completed 1-min bar
  (with BankNIFTY cross-confirmation, fetched per bar like CPR Algo 3, and dynamic ~₹2500 risk-based
  sizing) and acts through the same ATM `enter_position`/`exit_position`; its deps are lazily imported
  so a missing dep just disables it. Every NIFTY entry is mechanically MIRRORED with an equal-lot
  BankNIFTY ATM leg (`SL_HUNTING_BNF_MIRROR`, default true; nearest monthly expiry, never the next
  month, and 4 strikes in the money during expiry week) — NOTE: the mirror roughly DOUBLES the
  basket's rupee risk beyond `SL_HUNTING_RISK_BUDGET` (operator-accepted; the daily max-loss
  kill-switch still caps the day): the legs are TIED for hard risk
  (stop/target, max-loss, 15:15 square-off close both) but the agent evaluates each leg's
  premise INDEPENDENTLY and can cut one alone via the EXIT `exit_leg` selector (NIFTY|BNF|BOTH).
  The NIFTY stop fires on a completed 1-min candle's CLOSE beyond it, plus an intrabar backstop
  at 1.5x its distance (SLH-027, `SL_HUNTING_STOP_ON_CLOSE` / `_STOP_BACKSTOP_MULTIPLE`).
  When the live spot has drifted at least `SL_HUNTING_MAX_ENTRY_DRIFT_POINTS` (default 20)
  AGAINST the agent's entry, lots are sized from the live spot instead (SLH-031; it can
  refuse the entry, and favourable drift never adds lots).
  `SL_HUNTING_MIN_STOP_ROOM_POINTS` (SLH-032, default 0 = off) refuses an entry whose live
  spot sits closer than that to its stop.
  Entry stays NIFTY-only (the mirror copies it). It stops opening NEW positions after 10:30
  (`SL_HUNTING_NO_NEW_ENTRY_HOUR`/`_MINUTE`, default 10:30) — not a square-off (exits + the 15:15 square-off
  still run; when flat past the cutoff it skips the LLM call entirely). After a target, stop, or
  premise-invalidating exit, `SL_HUNTING_POST_EXIT_COOLDOWN_MINUTES` blocks re-entry from the
  moment the WHOLE NIFTY/BankNIFTY basket is confirmed flat; a lone or partly closed leg does not
  run the timer down, exits never wait for it, and corrupt guard state rejects new LIVE entries.
  It can also **learn from its own trades** (v3): a per-trade journal
  feeds an off-loop reflection coach (`sl_hunting_coach.py`) that proposes lessons; the operator promotes
  approved ones into `lessons.json`, injected into the prompt only when `SL_HUNTING_LESSONS_ENABLED`
  (human-gated, paper-first, off by default). Its knowledge also carries a curated BankNIFTY
  live-trading layer (v3a, knowledge-only): a `BNF_SPECIFIC` section (triple-index BNF+NIFTY+Sensex
  read, BankNIFTY as the "major index", expiry-day priority, round-number magnets) that is **advisory
  context for the cross-index read — execution stays NIFTY-only** — plus general lessons merged into
  the existing sections (distilled from Intraday Hunter videos; provenance in `sl_hunting_doc.md`).
  Later rules (v5 onward) come from comparing live days with Intraday Hunter's own trades; that same file
  records the evidence and which ones are the operator's call. An optional dated **pre-open note**
  (`SL_HUNTING_PREMARKET_NOTE_ENABLED`, default false; `sl_hunting_premarket.py` reads
  `premarket_note.json`) is advice only and is ignored on any date but its own.
  With both optional agents enabled, the configured roster can reach approximately 31 workers, but
  enable and virtual-trading gates keep the running roster configuration-dependent.
  A third **optional, opt-in** worker is **BTST** (`BTSTWorker`, `BTST_ENABLED`, default false; rules
  in `signal_generators/btst_option_buying/`): it buys the weekly option nearest Rs 62.5 per side
  after a 1.5x buy-stop at 09:20, stops 45% under the fill and sells at 09:25 the next trading day,
  so it is the **only worker that can hold LIVE positions overnight**. It carries instead of flattening
  (15:15 square-off, Ctrl+C, supervisor crash; a feed loss blocks entries and holds legs with a
  `MARKET_DATA_HOLD_CARRIED` alert) and sends live orders with the carry product (`NRML`). Its open
  legs live in the crash-durable **overnight book** (`dependencies/overnight_book.py`, file
  `BTST_BOOK_FILE`, never deleted by the end-of-day cleanup). Stops are emulated by LTP polling plus
  market orders, so a spike fills past the trigger. Live is limited to KOTAK / ZERODHA / MSTOCK; a
  failed restore of a confirmed live leg freezes new entries (`BTST_LEGS_UNMANAGED`, close it by
  hand). Its Sheet row is `BTST Strategy`. See `docs/adr/0024`.
  A fourth **optional, opt-in** worker is **EMA Swing** (`EMASwingWorker`, `EMA_SWING_ENABLED`, default false,
  `docs/adr/0029`): index and share FUTURES on 15-minute candles, long or short, held for DAYS. It is **paper
  only**: no futures order path exists, and `paper_only = True` makes startup and the dashboard toggle skip it. Do
  not turn that into a `_live_config_errors` entry, because one such error disarms live for EVERY strategy. One
  thread holds one slot per instrument (default NIFTY, BANKNIFTY, SENSEX and ten shares). Signal, stop and target
  use the index/share price; fills and P&L use the future. Trades live in the **swing book**
  (`dependencies/swing_book.py`, file `EMA_SWING_BOOK_FILE`, no age limit, separate from BTST's). The 15:00 and
  15:15 candles are decided at 09:15 next morning, contracts close at 15:10 on expiry day without a rollover, and
  its subscriptions use `affects_feed_health=False` so a quiet share can never start the 30-second liquidation.
  The rule is in `signal_generators/ema_swing_signal_generator.py`, which `ema_swing_futures_backtest.py` drives
  too; a test requires worker and backtest to make identical trades, so change both together. Its Sheet row is
  `EMA Swing Futures Strategy`.
- An **optional, opt-in read-only monitoring dashboard** (`DASHBOARD_ENABLED`, default
  false) serves a browser page on `127.0.0.1` answering "where do I stand right now":
  open trades with live marks and running P&L, today's closed trades grouped by strategy,
  per-strategy realized/open/total, and a live NIFTY candle chart. Read-only by
  construction — GET is the only method (anything else is 405), routes are a frozen
  whitelist, and nothing it calls can reach the broker. One daemon builder thread
  publishes an immutable JSON blob that HTTP threads hand out, so no browser tab ever
  touches a worker. It must never call `market_data_health.snapshot()` (which MUTATES
  the liquidation clock's state), `_get_open_position_pnl`/`_get_option_ltp`
  (broker fallback), or `SessionStateStore.snapshot()` on a tick; a test asserts all
  three. `DASHBOARD_BIND_HOST` is a module constant with deliberately NO `.env` knob.
  Stopped LAST, after the session is flat and results are published. Pure shaping in
  `dependencies/dashboard_snapshot.py`, chart indicators in `dashboard_indicators.py`,
  transport in `dashboard_server.py`, the collector in `trading_runtime/runner/dashboard.py` (its
  inputs come from `_worker_session_state_snapshot` in `runner/session.py`); see `docs/adr/0016`.
  **One opt-in exception to read-only:** `DASHBOARD_LIVE_TOGGLE_ENABLED` (default
  false) adds a per-strategy LIVE/PAPER button and exactly one POST,
  `/api/live-mode`. That POST is guarded by Origin, a per-process token and a
  typed strategy name, and it only QUEUES a request (`dependencies/live_mode_control.py`).
  A `LiveModeController` thread runs `_live_promotion_refusal`, the runtime twin of
  the startup gate. Paper -> live still needs `LIVE_TRADING_ENABLED` at startup,
  a clean `_live_config_errors` and a broker login, plus the flat-account audit
  (via the shared `_live_broker_login_ok` + `_preload_and_audit_live_account`) when nothing is live yet. The
  controller NEVER writes `live_trading`; the worker applies the request itself
  in `_apply_pending_live_mode_if_safe` (called from `_run_shutdown_cycle_if_requested`),
  and only when flat, because the order path reads that flag more than once per
  order. Session-only; `.env` is never written. Toggle alerts bypass
  `publish_trade_event` so they never touch the trade books. See `docs/adr/0021`.
  The chart carries CPR, a session VWAP and a stochastic %K/%D sub-pane, with a
  1m/5m/**D** toggle (the two minute timeframes ride in ONE `/api/chart` payload,
  so switching between them needs no fetch). It also switches INSTRUMENT between
  NIFTY and, when `DASHBOARD_BANKNIFTY_ENABLED` is on (default false), BankNIFTY.
  That is why `SharedMarketDataStore`'s OHLC pool is keyed
  `(instrument, timeframe)` -- `instrument` is keyword-only and defaults to
  `PRIMARY_INSTRUMENT`, so every worker's `store.get("1")` is unchanged.
  `SecondaryIndexPublisher` fetches BankNIFTY over REST in BOTH feed modes on its
  own slow cadence, strictly after the feed-health gate and in its own
  try/except; `record_market_data_refresh` reads the PRIMARY frame hard-coded and
  must stay that way, because it drives the 30-second liquidation clock. Nothing
  trades off the secondary frame and the tick path never builds bars for it.
  Each instrument has its own chart cache, publisher slot, CPR ladder and
  scroll-back. The chart also carries an **indicator menu** (EMA/SMA/Bollinger/
  Supertrend as overlays, RSI/MACD/ATR/ADX in their own panes, with editable
  periods, several instances allowed, persisted in `localStorage`). Those are
  computed in the BROWSER by `frontend/src/live/chart/chart_indicators.js`,
  because the history pages are immutable bytes rendered once at startup -- so a
  server-side indicator could not survive a scroll-back. They are CHART-ONLY and
  no strategy reads them; a two-part drift test (a Python-checked TA-Lib reference
  file, compared in Vitest) pins every one of them against
  `misc_strategy_common`'s TA-Lib helpers. The operator can also DRAW support
  and resistance on it -- horizontal lines and shaded zones, click to place,
  drag to move, editable to an exact price -- kept in `localStorage` under their
  own key, per instrument and shared across timeframes. They persist in the
  browser because the server implements GET and nothing but GET; that is a
  safety property, so there is no endpoint to save them to. See `docs/adr/0020`. It also scrolls back through years
  of history: `dependencies/dashboard_history.py` reads the CSV
  `algo.py fetch-data` writes and serves it from `/api/history` in pages of 2,000
  bars, loaded once on a thread of its own (~29.5s, ~63 MB for five years) and
  never on the trading path. A missing CSV is not an error -- the chart shows the
  live session alone. CPR is drawn as one band **per day**, spanning that day
  only, from that day's predecessor; the Daily timeframe takes a **monthly**
  ladder instead, and hides VWAP, which means nothing on a daily candle. VWAP and the stochastic are the strategies' OWN objects, reached through
  `load_module` under BARE names so `sys.modules` returns the already-loaded instance
  rather than a second copy. CPR is the one deliberate divergence and is labelled
  CHART-ONLY everywhere: it reads the prior session 09:15-15:15 inclusive (high, low
  AND close) while CPR / CPR Algo 3 / CPR Algo 4 / CPR AI keep using the full session and its last
  intraday close -- those strategies are untouched, only the input WINDOW differs, and
  a test feeds an untruncated session through both to prove the algebra has not forked.
  See `docs/adr/0017`.
  The chart fills the window, so the header carries what must not need a scroll: the totals, how many
  strategies are live (red edge while any is) and a strip with every open trade (`open_strip.jsx`). The browser
  tab shows the day's total (`tab_title.js`), marked when trades are unpriced and "Not updating" when frozen.
- An **optional, opt-in position-group target monitor** (`GROUP_MONITOR_ENABLED`, default
  false; `docs/adr/0022`) watches the operator's CARRIED, hand-placed option-selling
  positions in a Zerodha/mStock account and **squares off a whole group with real
  orders** once `booked_pnl + Σ(ltp − entry) × qty` holds at/above its target for
  `GROUP_MONITOR_CONFIRM_TICKS` fresh ticks **and** the group, re-priced at the live
  bid/ask from Dhan's option chain (shorts at the ask, longs at the bid), is still at
  target. The ticks all re-read one cached last-traded print, so only that re-check
  guards against an off-market print; an unreadable quote sends NO orders. Deliberate
  deviation: that one switch is its
  ONLY live gate (it ignores `LIVE_TRADING_ENABLED`). The operator owns
  `dependencies/position_groups.json` (gitignored; `algo.py group-legs` appends broker legs
  to `unassigned`, the runner only reads it); the runner owns `position_groups.state.json`,
  where `SQUARED_OFF`/`EXIT_FAILED` are terminal and `EXITING` reloads as `EXIT_FAILED`
  (no order is sent unless `EXITING` reached the disk); a state file that exists but cannot
  be read is left in place and blocks EVERY exit for the session (delete it to reset).
  Before any order the broker book must still hold every leg (else NO orders), shorts are
  bought back before longs are sold, an exit may START only 09:15-15:25, and any order not
  proven FILLED stops the group with no retry. Its brokers are the ordinary Zerodha and
  mStock adapters (see Broker layer) -- the SAME singletons `LIVE_BROKER` selects, so a
  shared broker means one session, one order gate and one poison flag; the end-of-day
  logout spares a session the monitor still uses. Its thread never prompts for a login, so
  run `algo.py setup-broker-token` each morning. Legs are priced off
  the Dhan feed through `OptionSubscription(affects_feed_health=False)`: a watched leg must
  never trip the feed-health gate that drives the 30-second liquidation, and health
  ownership is per owner so a contract shared with a trading worker stays gated. It is
  waited for (until 15:30) only after the unchanged end-of-day sequence, and before the
  dashboard stops.
- The **strategy sandbox** (`python algo.py sandbox`, `strategy_sandbox/`, `docs/adr/0028`) is NOT part of the
  runner: a separate process on `127.0.0.1:8788` where the operator builds strategies from indicators and
  backtests them. It imports no broker, worker, `trading_runtime` module or `.env` setting, and a test pins the
  exact import list. A strategy is checked JSON, never code (`strategy_spec.py`). Speed comes from computing every
  indicator ONCE over the whole history, which is honest only because a test proves that no value changes when
  later candles are removed: a new indicator goes in `indicator_catalog.py` and must pass it. The fast
  replay (`trade_simulator.py`) must match the slow twin in `tests/strategy_sandbox/slow_simulator.py` trade for
  trade, so change both together. Its indicators and option costs are the repository's own helpers. Results differ
  slightly from the replay backtests (full history instead of the workers' seven days); those stay the reference
  for a strategy that may go live. Three rules reviews found broken once: a level must be known one candle BEFORE
  it can be crossed, a range of minutes is measured on 1-minute candles, and the overfitting check runs each half
  of the period by itself. Read `docs/lld/strategy_sandbox.md` first.
- Each entry/exit is published to a `queue.Queue` consumed by a single `TelegramMessageWorker`
  (best-effort alerts; never blocks trading). That same `publish_trade_event` choke point also
  mirrors every event into the **crash-durable session state** (`dependencies/session_state.py`,
  `SESSION_STATE_*`, on by default): an atomically-written JSON file holding each closed trade's
  P&L immediately, plus every OPEN position — entry fill price, stop, target, quantity, contract
  ids and last cached LTP — snapshotted every 30s from the supervisor thread. Before a replacement
  run writes anything, it archives the exact prior file and carries same-day realized P&L into every
  matching worker so a restart cannot reset a daily max-loss budget. It exists because the Sheet is
  written ONCE at a clean end-of-day, so a mid-session crash (2026-08-10's machine hang) otherwise
  loses the whole day's books. Every worker enumerates its open positions through
  `_owned_open_positions()`, so the marks file's `owned_positions` key covers the three
  families whose exposure never lived in `worker.pos` (Delta-0.2 CE/PE, the strangle legs,
  the SL-Hunting BankNIFTY mirror) — a class overriding `_paper_positions_active` without
  that hook fails a policy test. `open_position` keeps its exact prior shape because it is
  the only key resume reads, and NOTE `update_worker_snapshot` copies a FIXED key list: a
  new snapshot key not named there is silently dropped.
  Resuming OPEN exposure remains opt-in (`SESSION_STATE_RESUME_ENABLED`,
  default false) and deliberately narrow — today's date, an unclean shutdown, PAPER, single-leg
  only; live positions are never restored because the broker account is the authority there.
  After a natural end of day whose Sheet write SUCCEEDED, shutdown deletes the state file, its
  marks and every recovery archive (`_remove_published_session_state`); a Ctrl+C or a Sheet
  outage keeps them as the only durable record. See `docs/adr/0012`.
- Real orders go through ONE shared, lock-guarded broker session via a broker-agnostic
  **`execution_client`** (see Broker layer). On a clean end-of-day, per-strategy P&L is written to a
  Google Sheet with separate PAPER/LIVE/MIXED row labels. All behaviour is driven by a single `.env`
  — nothing is hard-coded per run.

## Repository layout
```
nifty_multi_strategy_master.py                     # runner ENTRY POINT (`algo.py run` starts it) + compatibility
                                                   #   façade: re-exports trading_runtime under the old names and
                                                   #   forwards writes/patches to the owning module; holds the
                                                   #   runner's architecture overview docstring
trading_runtime/                                   # the runner itself, one module per job; imports only point
                                                   #   "down" this list (a test keeps workers off runner/):
  config.py                                        #   .env load, `_env_*`/`_scaled_*` helpers, every env constant,
                                                   #   load_module() + strategy-logic loads, broker execution_client
  market_data.py                                   #   SharedMarketDataStore, positions, DhanBrokerClient (data),
                                                   #   OptionsContractResolver, REST + websocket fetchers, quotes
  live_safety.py / alerts.py                       #   broker login + flat-account audit; non-blocking runner alerts
  workers/base.py                                  #   BasePaperStrategyWorker: run loop, ONE live order path
  workers/atm.py                                   #   ATM single-leg family, CPR / CPR Algo 3 / Algo 4, CPR AI
  workers/signal_gen.py                            #   TradingBot/Regime factory, STRATEGY_ENV_PREFIX, SL Hunting
  workers/hedged.py / strangle.py / btst.py        #   hedged spreads + Delta-0.2; Long Strangle; overnight BTST
  workers/straddle.py                              #   Short Straddle VWAP (two unhedged short legs)
  workers/ema_swing.py                             #   EMA Swing: futures held for days, paper only
  runner/live.py                                   #   live gates: _live_config_errors, startup arming, toggle
  runner/session.py / dashboard.py                 #   session-state snapshots; dashboard collector, chart, resume
  runner/reporting.py / supervisor.py / main.py    #   Telegram/Sheet/EOD; supervision + shutdown; main()
algo.py                                             # unified CLI: fetch-data / fetch-expired-options / backtest / sandbox / run / setup-token / setup-broker-token / group-legs / diagnose / check-env
frontend/                                          # React source and Vitest tests of the two pages, live
                                                   #   dashboard and sandbox; `npm run build` writes the
                                                   #   finished pages into frontend/dist/, which is
                                                   #   committed (never edit it; docs/adr/0027)
strategy_sandbox/                                  # `algo.py sandbox`: backtest engine + local server of the
                                                   #   sandbox page; no broker, no runner (docs/adr/0028)
tests/                                             # EVERY Python test, mirroring the source tree (docs/adr/0010)
  test_nifty_multi_strategy_master.py              #   the façade's own tests + the shared loader's .env guards
  trading_runtime/                                 #   mirrors trading_runtime/: test_runtime_<module>.py per module
    runtime_test_support.py                        #   loads the runner ONCE (importlib + dhanhq mock + .env isolation)
  test_market_data_health.py                       #   unittest suite for the shared feed-health gates
requirements.txt                                   # exact core runtime + dev/CI tooling
requirements_brokers.txt                           # exact Kotak/Shoonya optional live set
requirements_ai.txt                                # exact optional AI-agent stack (Claude + Codex)
data_extractors/                                   # DhanHQ downloaders (shared engine + per-index wrappers)
                                                   #   index 1-min OHLC, plus expired-OPTION history
                                                   #   (premium/OI/IV) via expired_options_fetch_dhan_common.py
                                                   #   + expiry_calendar.py -- read docs/adr/0015 first: strikes
                                                   #   are RELATIVE (ATM+/-n), not contracts, and the expiry
                                                   #   date is derived rather than returned by the API
backtest_files/                                    # backtesting.py backtests (+ subhamoy_strategies/), plus
                                                   #   replay backtests: the 14 ATM ports and Renko's live replay
                                                   #   share signal_port_backtest_common.py, the two hedged sellers
                                                   #   hedged_option_selling_backtest_common.py; EMA Swing
                                                   #   models futures from index and share candles; option
                                                   #   premiums come from expired_option_book.py. Long Strangle,
                                                   #   Delta-0.2 and SL Hunting have none. MEASURED RESULTS
                                                   #   are in its README.md
signal_generators/                                 # strategy signal logic (+ cpr_strategy/, subhamoy_strategies/,
                                                   #   sl_hunting_ai_agent/ — optional Claude-agent strategy;
                                                   #   regime_adaptive_strategy/ — the ADX router plus its two
                                                   #   deliberately worker-less candidate rules; read its
                                                   #   regime_porting_notes.md before enabling it live)
dependencies/
  env.example                                      # template; copy to dependencies/.env (gitignored)
  dashboard_snapshot.py / dashboard_server.py      # the optional read-only dashboard: pure
                                                   #   shaping and transport (its page: frontend/)
  dhan_token_setup.py                              # DhanHQ OAuth token setup (tokens last ~24h: run it before each session)
  dhan_access_token.py                             # reads the client code and expiry out of a Dhan token
  hidden_prompt.py                                 # ask_hidden(): how every broker login asks for a secret
  check_env_config.py                              # `algo.py check-env` config-drift audit (read-only)
  overnight_book.py / atomic_json.py               # BTST's crash-durable overnight book (pure, no broker) and
                                                   #   the atomic temp+fsync+rename writer it shares with session_state
  swing_book.py / futures_contracts.py             # EMA Swing's multi-day paper book, and its futures lookup
  kotak_api/     -> kotak_execution.py, diagnose_kotak_symbol.py
  shoonya_api/   -> NorenApi.py (vendored client), shoonya_execution.py, diagnose_shoonya_symbol.py
  flattrade_api/ -> flattrade_execution.py, diagnose_flattrade_symbol.py
  dhan_api/      -> dhan_execution.py, diagnose_dhan_symbol.py
  zerodha_api/   -> zerodha_execution.py, diagnose_zerodha_symbol.py
  mstock_api/    -> mstock_execution.py, diagnose_mstock_symbol.py
  position_group_monitor.py / position_groups.py   # the optional carried-position target monitor
  position_groups_cli.py                           #   + `algo.py group-legs` (adr/0022)
  position_broker_token_setup.py                   # `algo.py setup-broker-token`: adapter login -> .env
pyproject.toml                                     # ruff + mypy quality-gate configuration
.github/workflows/quality_and_security.yml         # CI: tests + compileall + ruff + mypy + bandit
scripts/check_coverage_thresholds.py               # branch-coverage policy gate
scripts/migrate_folder_names.py                    # one-time move of UNTRACKED files into the snake_case folders
docs/                                              # committed architecture set: hld/, lld/, adr/
                                                   #   (docs/superpowers/ is a session scratchpad, gitignored)
backtest_outputs/                                  # generated CSVs/logs (gitignored)
```

## Conventions
- **Config:** one `.env` (gitignored) is the single source of truth, copied from `dependencies/env.example`.
  Read values through the `_env_str` / `_env_bool` / `_env_int` / `_env_float` helpers (`trading_runtime/config.py`),
  not ad-hoc `os.getenv`; size-bearing knobs go through `_scaled_int` / `_scaled_float` instead (see
  size multiplier below). Per-strategy knobs are namespaced `<PREFIX>_*` (e.g. `RENKO_*`, `CPR_*`); the
  name→prefix map is `STRATEGY_ENV_PREFIX`. **Never commit secrets** — `env.example` holds blank placeholders.
  `DHAN_CLIENT_CODE` may be blank once a Dhan token exists, so never use it on its own: pass it through
  `resolve_dhan_client_code` (`dependencies/dhan_access_token.py`). The setting wins, otherwise the code comes
  from the token, and only that function hides a derived code from the logs.
- **Live-trading safety (critical):** paper by default. A strategy trades live ONLY when the global
  `LIVE_TRADING_ENABLED` **and** that strategy's `<PREFIX>_LIVE_TRADING` are both true. `LIVE_BROKER`
  (`KOTAK` | `SHOONYA` | `FLATTRADE` | `DHAN` | `ZERODHA` | `MSTOCK`) selects the broker; an
  unknown value **fails closed**
  (live disabled, paper only).
  An entry falls back to paper only after an explicit `REJECTED` result with zero fill. `PARTIAL` or
  `UNKNOWN` means exposure may exist: freeze new live entries, keep exits available, and reconcile;
  never treat an acknowledgement, truthy value, or order ID as proof of fill. A rejected live exit
  keeps the position open. Every broker network/SDK call has a ten-second deadline that includes its
  shared lock/rate-limit wait; native HTTP timeouts remain enabled for Shoonya, Flattrade, Zerodha, mStock and Dhan
  (the Dhan SDK ships a 60s default that `_login_locked` overrides down to 10s).
- **Per-strategy on/off:** each strategy also has a `<PREFIX>_VIRTUAL_TRADING` gate (default true).
  Set it false to stop that strategy's worker thread from starting at all (so it does neither paper
  nor live). Unlike live trading there is **no** global master switch — default is everything runs.
  `main()` filters the `workers` list via `_strategy_virtual_trading_enabled` before starting threads.
- **Per-strategy size multiplier:** `<PREFIX>_SIZE_MULTIPLIER` (default 1, whole numbers 1-25,
  ceiling `MAX_SIZE_MULTIPLIER`) scales that strategy's whole size/risk set together — `_LOTS`,
  `_MAX_LOTS`, `_RISK_BUDGET` and the absolute `_MAX_LOSS` — so size can grow with the account by
  editing one number. Applied at env-read time via `_scaled_int` / `_scaled_float` /
  `_strategy_size_multiplier` (`trading_runtime/config.py`), so `dependencies/risk_sizing.py` is untouched and
  scaled values flow through sizing, the kill-switch, Telegram and the Sheet unchanged. Deliberately
  **per-strategy only** (no global switch) and it applies to **paper and live alike**. Malformed
  values fall back to 1 for paper but are **blocked from live** by `_live_config_errors`. Two things
  are deliberately NOT scaled, because their totals already inherit the multiplier and scaling them
  would square it: `<PREFIX>_MAX_LOSS_PER_LOT` (Delta20) and `<PREFIX>_STARTING_CAPITAL` /
  `_DAILY_MAX_LOSS_PCT` (their product carries it). A drift-guard test fails if a new strategy reads
  a size knob with the raw `_env_*` helpers.
- **Broker layer:** the Kotak, Shoonya, Flattrade, Dhan, Zerodha and mStock clients expose the
  SAME surface —
  `ensure_logged_in`, `preload_scrip_master`, `resolve_option_symbol`, `place_market_order`,
  `get_order_status`, `cancel_order`, `list_open_orders`, `list_open_positions`,
  `recover_after_reconciliation`, `extract_order_id`, `logout`, `is_logged_in` — so the runner only
  touches the generic `execution_client`. The shared result types live in
  `dependencies/broker_contract.py`. The Shoonya `NorenApi` client is vendored under
  `dependencies/shoonya_api/`. Dhan is the only broker whose SDK serves both market data and
  execution, but the two sessions stay separate (`DhanBrokerClient` vs `dhan_execution_client`).
  Two Dhan quirks the adapter exists to contain: its SDK returns `{'status':'failure',
  'remarks': str(exc)}` for *transport* errors, which is shape-identical to a real rejection — so
  `REJECTED` is never derived from the placement envelope (a `dict` `remarks` means the server
  refused, a `str` means it is indeterminate); and `order_tag` is sent as Dhan's `correlationId`
  so `get_order_by_correlationID` can recover an order whose response was lost. Dhan's
  non-contract states are aliased adapter-locally (`EXPIRED`→`CANCELLED`,
  `PART_TRADED`→`PARTIAL`); `TRANSIT`/`PENDING` stay unmapped so they remain transient.
  Dhan resolves contracts from the local `dependencies/all_instrument <date>.csv`, not a download.
  **Zerodha and mStock** are `requests`-only adapters (no SDK) that add ONE method to the surface,
  `list_position_details` (`PositionDetailClient`), for the position-group monitor; it reads
  identity from the cached contract list and never downloads. Three things they exist to contain:
  Kite's `tag` is alphanumeric, max 20, so the ledger's hyphenated tag is squeezed before it is
  sent AND before it is searched for; `REJECTED` needs a 4xx refusal AND an order-book search that
  finds no order with that tag (5xx, 429, `NetworkException`/`GeneralException` are `UNKNOWN`); and
  their interactive login runs on the MAIN thread only -- a worker or monitor thread gets `False`,
  never a prompt nobody would notice. The mStock adapter was written from documentation that contradicts
  itself and is UNTESTED against a real account: order-details fields go as query and body, a
  terminal history row wins wherever it sits, and an error body on HTTP 200 is not a refusal.
  The startup flat-account audit applies to them like any broker, so `LIVE_BROKER=ZERODHA` will
  not arm while carried NIFTY/BANKNIFTY positions sit in that same account -- unless the
  operator opts in with `LIVE_TOLERATE_DECLARED_CARRIED_LEGS` (default false, `docs/adr/0023`).
  Then a broker row is excused ONLY when it exactly matches (symbol, `NRML`, signed quantity) a
  leg INSIDE A GROUP of the groups file for `LIVE_BROKER` (`unassigned` legs never count), and
  only while the strategies trade INTRADAY; an unreadable file tolerates nothing and any open
  order still blocks.
  The overnight book is a SECOND excusal source (`docs/adr/0024`): when BTST is armed live, its LIVE
  book legs for `LIVE_BROKER` are excused on the same exact (symbol, `NRML`, signed quantity) match,
  then narrowed to what the broker still holds. When BTST is not armed live nothing in the book is
  excused and live stays disarmed with a `BTST_LEGS_UNMANAGED` alert. After every book save the
  excusal is replaced with exactly the LIVE legs BTST manages (today's included).
  `_audit_live_account` is the ONLY caller of `audit_startup_exposure`
  (startup, dashboard promotion, resume after a freeze, shutdown warning -- a test enforces it),
  and a live entry on a declared contract is refused and falls back to paper.
- **Credential-safe output:** `setup_logging()` calls `protect_process_output()`
  (`dependencies/secret_redaction.py`), which registers every `.env` value whose KEY looks sensitive and
  guards the root logger AND Python's crash reports (main thread and worker threads), so **every**
  record — lazy `%s` args and exception tracebacks included — is scrubbed before it reaches the console
  or the append-mode log. This matters concretely: dhanhq's marketfeed puts the live access token in its
  websocket URL, so a connect error would otherwise write it verbatim into a log operators routinely
  share. Do not hand-redact new LOG calls; the guard covers them. Five things it cannot do for you:
  a new program that sets up logging must call `protect_process_output()` right after (a policy test
  fails otherwise); a login that receives a NEW secret (session token, typed password) must pass it to
  `register_secrets` / `register_payload_secrets`; a secret the operator TYPES must be asked for with
  `ask_hidden` (`dependencies/hidden_prompt.py`), because `input()` shows it on the screen and a bare
  `getpass()` on Windows can wait forever and blocks Ctrl+C (policy tests allow `input()` only for
  the typed-YES confirmations and `getpass` only in the Dhan setup script);
  a script that `print()`s an error must wrap it in
  `redact_text`; and new alerts or journal rows go through `redact_free_text`, which never judges by
  field name. `OrderResult` and `BrokerQueryResult` clean their own `reason`. Short all-digit values
  (MPIN, OTP) are deliberately not matched by value — they would blank strike prices and quantities —
  and are caught by `redact_text`'s `name=value` pass instead. The end-of-day Sheet reads P&L back from
  the log, so check any new pattern against real log lines before adding it.
- **Code style:** detailed, beginner-friendly module + function docstrings and plain-English inline
  comments — match the existing density. Type hints where practical. `snake_case` functions/modules,
  `PascalCase` classes, `UPPER_SNAKE` constants and env keys. In library code use a module
  `logging.getLogger(__name__)` logger, **not `print()`**. Strategy modules import
  their siblings by bare name (`import sl_hunting_tools`) and their folders are not packages, so the runner
  loads them via `load_module()` (`trading_runtime/config.py`), not regular imports. Every `trading_runtime` module imports
  standard-library names (`os`, `datetime`, `Any`, ...) directly, never through `config.py`, which shares
  only settings, helpers and project/third-party names
  (`tests/trading_runtime/test_trading_runtime_package.py` enforces it).
- **Naming:** every folder and file is `snake_case` -- lowercase letters, digits and underscores, no spaces,
  capitals or hyphens (`signal_generators/cpr_strategy/`, `docs/lld/market_data.md`, `requirements_ai.txt`).
  The only exceptions are names fixed by a tool or a vendor: `README.md`, `CLAUDE.md`, `AGENTS.md`, `LICENSE`,
  `.pre-commit-config.yaml`, `package-lock.json` and the vendored `NorenApi.py`. React files follow the rule
  too (`open_trades_table.jsx`); the component inside is still `OpenTradesTable`.
  `tests/dependencies/test_repository_policy.py` enforces it. Display labels are NOT paths: the Google Sheet
  rows (`CPR Strategy`, `CPR AI Agent Strategy`, ...) keep their spaces because they must match the operator's
  Sheet, so never rename those with a find-and-replace. A checkout from before the rename needs
  `python scripts/migrate_folder_names.py` once, after pulling and with the runner stopped (`docs/adr/0025`).
- **CLI:** prefer `python algo.py <command>` (`fetch-data` / `fetch-expired-options` / `backtest` /
  `sandbox` / `run` / `setup-token` / `setup-broker-token` / `group-legs` / `diagnose` / `check-env`); each underlying
  script still runs standalone, and
  any flag beyond the selector passes straight through. A bare `python algo.py` prints help.
  `fetch-expired-options` is a long job (~40,000 calls for a 5-year NIFTY backfill since Dhan capped each call at two days in Dec 2026) -- it takes
  `--dry-run` to print the call plan first, and resumes per chunk from its `_manifest.json`.
- **Backtest results:** `backtest_files/README.md` holds the measured results of every strategy. After a
  new five-year run, update its tables from the `_summary.txt` / `_stats.txt` file the run wrote, never
  from memory, and keep the short summary in the root `README.md` in step.
- **Config drift:** `python algo.py check-env` (`dependencies/check_env_config.py`) audits
  `dependencies/.env` against `env.example` and against the keys the code's `_env_*` calls actually
  read, reporting settings missing from `.env` (an unseen in-code default is in force), mistyped or
  stale keys, and knobs missing from the template. Read-only, and it prints key NAMES only — never a
  value out of `.env` — so its output is safe to share. `tests/dependencies/test_repository_policy.py` imports the same
  helpers so CI fails when a new `_env_*` key lands without an `env.example` entry.
- **Tests:** EVERY Python suite lives under `tests/`, mirroring the source tree — the test for
  `signal_generators/<X>` sits at `tests/signal_generators/<X>`, and the test for
  `trading_runtime/<module>.py` at `tests/trading_runtime/test_runtime_<module>.py` (big modules
  have more than one, e.g. `workers/test_runtime_worker_atm_cpr.py`). Run the runner's suites with
  `python -m pytest tests/test_nifty_multi_strategy_master.py tests/trading_runtime -q`, in a
  process of their own: they share ONE runner that
  `tests/trading_runtime/runtime_test_support.py` loads via `importlib` (as `master_file`, the
  façade), with `dhanhq` mocked, `dependencies/.env` kept out, and `SL_HUNTING_ENABLED` switched on
  for the load only, so the SL Hunting worker tests run wherever `pydantic` is installed -- a guard
  test fails rather than let them skip silently again; broker/SDK-specific cases skip when those
  deps are absent. Each file also runs alone (`python -m unittest tests.trading_runtime.<...>`).
  Patch runtime values through `master_file` (the façade forwards the write to every module that
  holds the name); a fixture shared by several files goes in `runtime_test_support.py`, never
  imported from another test file (pytest would collect its tests twice). Two rules when adding
  a test: put it at the mirrored path, and keep its FILENAME unique repository-wide (pytest keys
  modules by basename — there are no `__init__.py` files). A `tests/` folder whose
  source modules import each other by bare name carries a `conftest.py` that puts the SOURCE folder on `sys.path`,
  never the test folder, so tests exercise the same import resolution production uses.
- **Frontend (`frontend/`, docs/adr/0027):** plain JavaScript React, tested with Vitest and React Testing
  Library in `frontend/tests/`, mirroring `frontend/src/` -- the one exception to "every test under `tests/`".
  The runner serves the COMMITTED build, so after any change run `npm run lint`, `npm test` and `npm run build`
  in `frontend/` and commit `frontend/dist/` with it; CI rebuilds and compares. Node.js is a
  development tool only: `python -m nodeenv --node=lts .node_env` puts it in a git-ignored folder. The chart
  lives outside React in `chart_controller.js`. The live page may send one POST, in `live_toggle_api.js`.
  The two pages are built SEPARATELY (`src/live/`, `src/sandbox/`, common parts in `src/shared/`), so sandbox
  work cannot change a byte of the page the runner serves. Each colour has one job (green/red money, amber to
  check, blue to press) and no font may be downloaded; the design rules head `src/shared/dashboard.css`. `frontend/tests/fixtures/sandbox_answers.json` holds
  real server answers for the page's tests; after changing an answer run
  `python tests/strategy_sandbox/test_sandbox_page_answers.py` to rewrite it.
- **Quality gates (run before pushing; CI enforces on Python 3.12 + 3.13 + 3.14):**
  `python -m pytest tests/test_nifty_multi_strategy_master.py tests/trading_runtime -q`,
  `python -m unittest tests.test_market_data_health`,
  `python -m pytest "tests/signal_generators" "tests/dependencies" "tests/data_extractors" "tests/backtest_files" "tests/strategy_sandbox" -q`,
  the branch-enabled Coverage.py run plus `scripts/check_coverage_thresholds.py`,
  pip-audit of committed pins locally plus the clean resolved CI environment (both temporarily
  skip only CVE-2026-137940 -- remove `--ignore-vuln` once Pillow 13.1.0 is released),
  Ruff, mypy (`python -m mypy` plus `python -m mypy nifty_multi_strategy_master.py`, which follows
  the façade's imports into `trading_runtime/`, plus `python -m mypy strategy_sandbox`), compileall,
  Bandit, pre-commit, and the frontend's audit, lint, tests and build. Coverage floors are 79% overall, 90% for new
  execution/reconciliation/data-safety modules, and 80% per broker adapter.
  Judge the overall floor from CI, never from a local run: a machine with the
  optional extras CI does not install (the broker SDKs, scikit-learn) runs 9
  tests CI's verify job skips and reads ~0.5 points high (CI measures 79.8%).
  The floor only ever moves UP, and only after a CI run shows headroom -- never
  lower it to make a red build pass.
- **Dependencies:** `pip install -r requirements.txt` installs the runtime AND
  the dev/CI gate tooling (requirements-dev.txt was merged into it); add
  `requirements_ai.txt` for BOTH optional AI agents.
  `requirements_brokers.txt` is the isolated upstream compatibility
  environment and must not be combined with core because Kotak's SDK declares
  `pandas<3`; use the safe per-broker commands in README. Kotak's SDK is the
  PyPI package `kotakneoapi` (v3, imported as `neo_api_client`), installed with
  `--no-deps`; it replaced the v2 Git tag, whose repository GitHub disabled.
  The adapter switches the SDK's own stdout/file logging off at import, because
  that logging bypasses the redaction filter.
- **Git / PRs:** branch off `main`; open PRs into `main` with `gh`; end commit messages with a
  `Co-Authored-By:` trailer identifying the agent that produced the change. `.env`,
  `backtest_outputs/`, and `*.log` stay gitignored.
