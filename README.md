# My-Algo-Trading-Code

**A multi-strategy NIFTY index-options trading system in Python. It downloads market data, backtests strategies on it, and runs about 30 of them side by side, on paper by default and through a real broker when you switch it on.**

![Equity curve of a sample backtest](docs/images/sample_backtest_equity.svg)
<!-- TODO(owner): replace or follow with a GIF of the live dashboard during a paper session (docs/images/dashboard.gif). Blur P&L and account details first. -->

## The problem it solves
Most retail algo-trading code is a single strategy in a single script. Running *many* intraday option strategies at once means a lot of shared plumbing: one market-data feed that all of them read, order handling that can tell a fill from a rejection, a kill-switch per strategy, end-of-day books, and recovery after a crash. This repo is that plumbing, and the strategies run on top of it.

## Main features
- **One pipeline, one CLI:** `python algo.py fetch-data` (DhanHQ 1-min history) → `backtest` → `run` (the multithreaded "front test").
- **~29 core strategies** (Renko, EMA, Heikin-Ashi, CPR family, Supertrend, ORB, hedged puts, long strangle, short straddle, a regime router and more), plus two **opt-in AI agents** (a Claude agent and a Codex agent) and two **opt-in** workers that hold trades overnight: **BTST** (options) and **EMA Swing** (index and share futures, paper only).
- **Paper by default.** A strategy trades real money only when the global `LIVE_TRADING_ENABLED` **and** its own `<PREFIX>_LIVE_TRADING` are both true.
- **Six brokers behind one interface:** Kotak Neo, Shoonya, Flattrade, Dhan, Zerodha and mStock. An unknown broker name fails closed to paper.
- **Safety plumbing:** fill confirmation (an order ID is never treated as a fill), daily max-loss kill-switches, feed-health gates, crash-durable session state, and a config-drift audit (`algo.py check-env`).
- **Strategy sandbox:** build your own strategy from 23 indicators in the browser and backtest five years of it in seconds, on index points or real weekly option prices (`python algo.py sandbox`).
- **Visibility:** Telegram alerts on every entry and exit, an optional read-only browser dashboard, and end-of-day P&L written to Google Sheets.
- **Tested:** unittest/pytest suites, branch-coverage floors, Ruff, mypy and Bandit in CI on Python 3.12-3.14.

## Who it's for
- Traders in Indian index options with a **DhanHQ** account (Dhan supplies the market data) who want to paper-test several intraday ideas side by side before risking money.
- Python developers who want a worked example of a threaded trading runner: shared market-data store, broker abstraction, order reconciliation and kill-switches.

It is **not** a plug-and-play money machine. It assumes you can read Python and will validate every strategy yourself.

> **Disclaimer.** This is personal research code, shared as-is under the MIT License. It is not investment advice, and nothing here is a recommendation to trade. Options trading can lose more than you expect, quickly. Backtest results are not future returns. Run on paper first; if you enable live trading, you alone are responsible for every order it places.

# Quick start (paper mode, no real orders)
You need Python 3.12+ and a DhanHQ account with API access (for market data).

1. **Clone and install**
   ```
   git clone https://github.com/DoRmAmMu1997/My-Algo-Trading-Code.git
   cd My-Algo-Trading-Code
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Configure.** Copy the template, then fill in only the Dhan block to begin with:
   ```
   copy dependencies\env.example dependencies\.env      # Linux/macOS: cp dependencies/env.example dependencies/.env
   ```
   ```
   # dependencies/.env  (git-ignored; never commit it)
   DHAN_CLIENT_CODE=your_client_code   # only needed to create your first token
   DHAN_API_KEY=your_api_key
   DHAN_API_SECRET=your_api_secret
   LIVE_TRADING_ENABLED=false      # the default: everything stays on paper
   ```
   Then create your access token (it walks you through Dhan's login and writes `DHAN_ACCESS_TOKEN` into `.env`):
   ```
   python algo.py setup-token
   python algo.py check-env        # read-only: lists missing or mistyped settings, never prints values
   ```
   **The client ID (`DHAN_CLIENT_CODE`) is optional once you have a token.** `setup-token` needs it only to create the first one. After that you can leave it blank: every command reads the ID from the token in `DHAN_ACCESS_TOKEN`, and `setup-token` reads it from the old token even after it expires. A token you generated on web.dhan.co and pasted into `DHAN_ACCESS_TOKEN` works the same way. If you clear the token, fill the client ID in again.
3. **Download some data.** Three months keeps the first backtest quick:
   ```
   python algo.py fetch-data --index nifty --start-date 2026-09-01 --end-date 2026-12-04 --output "backtest_outputs/nifty_3m.csv"
   ```
   Leave out the dates to fetch the full five years (the default CSV that every backtest reads).
4. **Backtest a strategy**
   ```
   python algo.py backtest --strategy ema --data "backtest_outputs/nifty_3m.csv"
   ```
   Sample output (a real run on Sep-Dec 2026 data, trimmed; it took about 8 minutes, so a five-year run takes hours):
   ```
   INFO | Loaded data | rows=24000 | start=2026-09-01 09:15:00 | end=2026-12-04 15:29:00
   INFO | Strategy counters | signals=816 | entry_submissions=816 | exits=816 | day_square_offs=8 | day_loss_halts=9
   INFO | Brokerage-adjusted trade PnL | brokerage_per_trade=80.00 | trades=816 | gross_total=78000.00 | final_total=12720.00
   INFO | Return [%]: 13.0
   INFO | Buy & Hold Return [%]: 6.92
   INFO | Max. Drawdown [%]: -16.15
   INFO | Win Rate [%]: 36.89
   INFO | Profit Factor: 1.08
   INFO | Sharpe Ratio: 1.03
   ```
   Trades, daily equity and stats are written to `backtest_outputs/` (git-ignored). One short window proves nothing about a strategy; use it to check that your setup works.
5. **Paper-trade the whole roster** during market hours (09:15-15:30 IST):
   ```
   python algo.py run
   ```
   Every strategy trades on paper and logs its entries, exits and P&L. Turn individual strategies off with `<PREFIX>_VIRTUAL_TRADING=false`, and turn on the dashboard with `DASHBOARD_ENABLED=true` (see Setup below).

Everything else (optional AI agents, Telegram, Google Sheets, live brokers) is in [Setup](#setup).

# About this project
I have been running these strategies **live** (real broker orders) since **May 2026**. The day-by-day results are recorded here:

📈 **[Live results spreadsheet](https://docs.google.com/spreadsheets/d/1-96aP1RwFG-JzM4_MXFsTXr2hsjJoh_27BxI5rsTePQ/edit?gid=202701#gid=202701)**

Although I own the code, the coding itself was done entirely using GPT-5.4-xhigh, GPT-5.5-xhigh, GPT-5.6 Sol xhigh and Claude Opus 4.7, Claude Opus 4.8, Claude Opus 5, Claude Opus 5.5 and Claude Opus 5.6 on Max/Ultracode effort. GPT wrote majority of the signal generators and the data fetch files. Claude wrote the big one - the multithreaded Front Test worker. I just did the reviews and the testing. While Claude Fable 5 did one thorough audit of the whole repository. [@WTRMLNv1](https://github.com/WTRMLNv1) contributed the split of the runner into `trading_runtime/`.

The full changelog of features is under [Recent additions](#recent-additions) at the end of this page.

# Backtest results
About five years of NIFTY data up to late 2026, one lot, after costs:
- **Buying ATM options:** all 16 strategies tested lost money, including the six that gained index points.
- **Renko** (30-point bricks): a small loss, profit factor 0.95 over 1,966 trades, priced with a nearer option than the bot buys. It stays on paper.
- **Selling a hedged option:** both strategies lost a little (profit factor 0.93).
- **Short Straddle VWAP** (sells an unhedged call and put): ₹7,27,940 loss over 4,428 trades, profit factor 0.69. It made money before costs, but costs were larger. It stays on paper.
- **BTST** (buy today, sell tomorrow): ₹3,27,361 profit over 905 trades with the live default settings, profit factor 1.25, weakest in 2025 and 2026.
- **CPR AI's Trend-Day Rider:** profit factor 1.69 over 264 trades, before its daily loss limit.
- **EMA Swing** (futures held for days): ₹3,69,796 loss over 2,346 trades in 13 instruments, profit factor 0.95. The three indexes made ₹3,51,876, the ten shares lost ₹7,21,672. It runs on paper only.

Every table, the yearly figures, what is still untested and what these numbers leave out are in the **[backtest README](backtest_files/README.md#results)**.

# What is included?
- Data extractors which download index candles (NIFTY/BANKNIFTY/FINNIFTY/SENSEX), NSE share candles and expired NIFTY option history
- The backtest files I used to backtest, with [their results](backtest_files/README.md#results)
- The signal generators I created to generate signals
- The main front test file which uses multithreading to execute all strategies together
- Live order execution to a real broker — selectable among **Kotak Neo**, **Shoonya (Finvasia)**, **Flattrade Pi v2**, **Dhan**, **Zerodha (Kite Connect)** and **mStock (Mirae Asset)** — gated by a global kill-switch and per-strategy paper/live toggles (everything defaults to paper)
- Live Telegram alerts: the front-test master file can post every entry/exit (option instrument, lot size, entry/exit price, and P&L) to a Telegram group/channel
- An **optional, opt-in LLM trading agent** — the "sl_hunting_ai_agent" — a Claude agent that trades a discretionary price-action method on NIFTY options; off by default, paper unless explicitly enabled, and fail-soft (see Recent additions)
- An optional **CPR Codex AI Agent** running the **Trend-Day Rider**: a backtested host gate flags midday trend-day candidates, Codex (behind four frozen read-only MCP tools) may only accept or veto them, and every entry sells the opposite current-week ATM option with a VWAP stop; safe disabled defaults and the standard live double gate

# Repository structure
```
.
├── algo.py                                            # the command-line tool: one entry point for everything below
├── nifty_multi_strategy_master.py                     # runner entry point (`algo.py run`) + compatibility façade
├── trading_runtime/                                   # the runner: ~29 core strategies + independently opt-in agents
│   ├── config.py                                      # .env load, `_env_*` helpers, settings, broker client selection
│   ├── market_data.py                                 # shared data store, contract resolver, REST/websocket fetchers
│   ├── live_safety.py / alerts.py                     # broker login + flat-account audit; runner alerts
│   ├── workers/                                       # base.py (run loop, live orders), atm.py, signal_gen.py,
│   │                                                  #   hedged.py, strangle.py, btst.py
│   └── runner/                                        # live.py (live gates), session.py, dashboard.py,
│                                                      #   reporting.py, supervisor.py, main.py
├── data_extractors/                                   # downloaders: 1m index candles + expired options
├── backtest_files/                                    # one backtest per strategy, and the results
├── signal_generators/                                 # strategy / signal logic modules
├── strategy_sandbox/                                  # backtest engine and local server of the sandbox page
├── frontend/                                          # the dashboard and sandbox pages: source, tests, and
│                                                      #   the finished pages in dist/
├── tests/                                             # EVERY Python test, mirroring the tree above
├── docs/                                              # architecture docs: hld/, lld/, adr/
├── scripts/                                           # coverage check (CI) + the one-time folder rename helper
└── dependencies/                                      # shared config + live-execution layer
    ├── env.example                                    # copy to dependencies/.env and fill in
    ├── dhan_token_setup.py                            # one-time DhanHQ OAuth token setup
    ├── kotak_api/                                     # kotak_execution.py + diagnose_kotak_symbol.py
    ├── shoonya_api/                                   # NorenApi.py + shoonya_execution.py + diagnose_shoonya_symbol.py
    ├── flattrade_api/                                 # flattrade_execution.py + diagnose_flattrade_symbol.py
    ├── dhan_api/                                      # dhan_execution.py + diagnose_dhan_symbol.py
    ├── zerodha_api/                                   # zerodha_execution.py + diagnose_zerodha_symbol.py
    └── mstock_api/                                    # mstock_execution.py + diagnose_mstock_symbol.py
```
More detail is in each folder's own README: [`data_extractors`](data_extractors/README.md), [`backtest_files`](backtest_files/README.md), [`signal_generators`](signal_generators/README.md), [`dependencies`](dependencies/README.md) and [`docs`](docs/README.md). The runner itself is described in [`docs/lld/master_runner.md`](docs/lld/master_runner.md). Inside `trading_runtime/`, every module imports standard-library names (`os`, `datetime`, ...) directly; `config.py` shares only settings, helpers and project/third-party names, and a test enforces this.

**Naming.** Every folder and file is `snake_case`: lowercase letters, digits and underscores, with no spaces, capitals or hyphens. The only exceptions are names that a tool or a vendor fixes (`README.md`, `CLAUDE.md`, `AGENTS.md`, `LICENSE`, `.pre-commit-config.yaml`, `package-lock.json` and the vendored `NorenApi.py`). A test enforces this; the reasoning is in [`docs/adr/0025_snake_case_for_every_path.md`](docs/adr/0025_snake_case_for_every_path.md).

**Updating a checkout from before the rename** (it still has folders such as `Signal Generators/` or `Dependencies/`). Git moves only the files it tracks, so your `.env`, downloaded data, trade journals and saved positions stay behind in the old folders. Stop the runner, pull, then run this once:
```
python scripts/migrate_folder_names.py --dry-run   # shows what it would move, changes nothing
python scripts/migrate_folder_names.py
```
It moves those files, updates the folder names inside `.env` (keeping a backup next to it) and never overwrites a file. Until it has run, `algo.py` stops with a reminder.

# Setup
1. Python 3.12+ (CI tests 3.12, 3.13 and 3.14; I'm running 3.14).
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   That covers the core (data fetch, backtests, runner) plus the quality-gate tooling. Install exact optional sets only when needed:
   ```
   pip install -r requirements_ai.txt        # BOTH AI agents: Claude + Codex SDK, shared MCP stack
   pip install pyotp==2.9.0 websocket-client==1.9.2  # Shoonya runtime
   pip uninstall -y neo-api-client            # Kotak: only if the retired v2 SDK is installed
   pip install --no-deps kotakneoapi==3.0.13  # Kotak v3 SDK (imported as neo_api_client)
   pip install "httpx[http2]==0.28.1" structlog==26.1.0 python-decouple==3.8 PyJWT==2.15.1  # what it imports beyond the core set
   ```
   Flattrade uses the core `requests` and `pandas` dependencies. Shoonya's NorenApi
   client is vendored. The optional dashboard's page is committed ready to use, with React
   and TradingView's Apache-2.0 `lightweight-charts` inside it; their licences are in
   `frontend/dist/third_party_licenses.md`. Kotak's official SDK is the PyPI package
   `kotakneoapi` (it replaced the v2 GitHub tag, whose repository GitHub disabled on
   2026-11-05). It declares `pandas<3`, so `--no-deps` prevents pip from downgrading the
   audited core runtime, and the line after it installs the four packages the SDK imports
   that the core set does not provide. Uninstall the old `neo-api-client` first: both
   packages install into the same `neo_api_client` folder and pip does not warn about the
   overlap. `requirements_brokers.txt` records and tests the upstream broker
   dependency environment separately in CI; do not combine it with `requirements.txt`.
3. Configure credentials. Copy `dependencies/env.example` to `dependencies/.env` and fill it in (`.env` is git-ignored). Set your Dhan credentials there, then run the one-time token setup:
   ```
   python "dependencies/dhan_token_setup.py"
   ```
   It walks you through the DhanHQ OAuth login and writes a fresh `DHAN_ACCESS_TOKEN` back into `.env`. All tunable strategy parameters live in this same `.env`.
4. (Optional) Turn on Telegram trade alerts by adding these to the master file's `.env`:
   ```
   TELEGRAM_ENABLED=true
   TELEGRAM_BOT_TOKEN=your_botfather_token
   TELEGRAM_CHAT_ID=@your_channel_or_-100xxxxxxxxxx
   ```
   Create the bot via @BotFather and add it to your group/channel as an admin. Leave `TELEGRAM_ENABLED=false` (the default) to run without alerts. The token stays in `.env`, which is git-ignored.

4b. (Optional) Turn on the read-only live dashboard by adding to the master file's `.env`:
   ```
   DASHBOARD_ENABLED=true
   DASHBOARD_PORT=8787
   ```
   Then open `http://127.0.0.1:8787/` while the runner is up. It binds loopback only and there is deliberately no host setting — reaching it from another machine is a reviewed code change plus a token, not a line in `.env`. Every other `DASHBOARD_*` knob has a sensible default and is clamped at read time; see `dependencies/env.example`.

5. (Optional) End-of-day P&L to Google Sheets. After all workers exit, the master writes each strategy's day-end P&L into a tracker sheet (one row per strategy, one column per day, with month backfill). Enable it by adding to the master's `.env`:
   ```
   GSHEET_ID=your_spreadsheet_id
   GSHEET_OAUTH_CLIENT_FILE=dependencies/gsheet_oauth_client.json
   GSHEET_OAUTH_TOKEN_FILE=dependencies/gsheet_oauth_token.json
   ```
   Auth is OAuth user-token via `gspread`: in Google Cloud enable the Sheets API, create an OAuth client of type **Desktop app**, download its JSON to `GSHEET_OAUTH_CLIENT_FILE`, and share the sheet with your Google account. The first run opens a browser once for consent and caches a token at `GSHEET_OAUTH_TOKEN_FILE`. PAPER results use the existing row labels in column A (e.g. `Renko Strategy`); LIVE and MIXED results use separate `Renko Strategy [LIVE]` and `Renko Strategy [MIXED]` rows so real-money outcomes cannot contaminate paper history. Unmatched strategies are skipped with a warning. Leave `GSHEET_ID` blank to disable (safe no-op).

6. (Optional) Live broker execution. Everything is paper by default. To place REAL orders, set in `dependencies/.env`:
   ```
   LIVE_TRADING_ENABLED=true        # global kill-switch (default false)
   LIVE_BROKER=KOTAK                # KOTAK, SHOONYA, FLATTRADE, DHAN, ZERODHA, or MSTOCK
   RENKO_LIVE_TRADING=true          # flip the specific strategies you want live
   ```
   Then fill the selected broker's credential block. Flattrade needs `FLATTRADE_CLIENT_ID`, `FLATTRADE_API_KEY`, and `FLATTRADE_API_SECRET`; its optional `FLATTRADE_ACCESS_TOKEN` is validated when supplied, otherwise startup opens browser authorization and asks for the returned `request_code`. A strategy trades live only when `LIVE_TRADING_ENABLED` **and** its own `<PREFIX>_LIVE_TRADING` are both true. An entry falls back to paper only after a typed zero-fill `REJECTED`; `PARTIAL` or `UNKNOWN` means exposure may exist, freezes new live entries, and starts reconciliation. Check connectivity first with the read-only diagnostics — they can place a confirmation-gated round-trip (buy + auto square-off) test order via `--place-order` and an explicit `--qty`:
   ```
   python algo.py diagnose --broker kotak CE 23950
   python algo.py diagnose --broker zerodha CE 24150 DDMMMYY
   python algo.py diagnose --broker zerodha CE 24150 DDMMMYY --place-order --qty <current-lot-size>
   ```
   Every broker except Kotak takes the expiry as `DDMMMYY`, for example `14JUL26`. The credentials each broker needs are listed in [`dependencies/README.md`](dependencies/README.md#credentials-in-env).

# Command-line interface
`algo.py` is a single entry point for every script in this repo via short commands. It just launches the underlying scripts (so each one still works on its own), and any flag beyond the selector passes straight through. From the repo root:

| Command | What it does | Example |
|---|---|---|
| `fetch-data --index {nifty,banknifty,finnifty,sensex,stocks}` | Download 1-min OHLC for an index, or for NSE shares (`--symbols`) | `python algo.py fetch-data --index nifty --interval 5 --lookback 5y` |
| `fetch-expired-options --index nifty` | Download expired option history (premium, OI, IV) — add `--dry-run` to see the call plan first | `python algo.py fetch-expired-options --index nifty --lookback 5y --verify-expiries` |
| `backtest --strategy <name>` (`python algo.py backtest --help` lists the names) | Backtest one strategy against a CSV | `python algo.py backtest --strategy renko --data "backtest_outputs/nifty_renko_futures_5y_1min_data.csv"` |
| `sandbox` | Build strategies from indicators and backtest them in the browser | `python algo.py sandbox` |
| `run` | Start the front-test master (paper by default; live per `.env`) | `python algo.py run` |
| `setup-token` | One-time DhanHQ token setup (writes `.env`) | `python algo.py setup-token` |
| `setup-broker-token --broker {zerodha,mstock}` | Daily login for the position-group monitor's broker (writes its token into `.env`) | `python algo.py setup-broker-token --broker zerodha` |
| `group-legs --broker {zerodha,mstock}` / `--check` | Add newly found carried legs to `position_groups.json`, or validate that file | `python algo.py group-legs --broker zerodha` |
| `diagnose --broker {kotak,shoonya,flattrade,dhan,zerodha,mstock}` | Read-only broker/symbol check (add `--place-order` for a test order) | `python algo.py diagnose --broker flattrade CE 24150 14JUL26` |
| `check-env` | Read-only audit of `.env` vs `env.example` vs the settings the code reads | `python algo.py check-env` |

Run `python algo.py --help`, or `python algo.py <command> --help`, for the details.

# Typical workflow
1. Pull historical data — e.g. `python "data_extractors/nifty_1m_5y_data_fetch_dhan.py"`. The CSV lands in `backtest_outputs/`.
2. Run a backtest against that CSV — e.g. `python "backtest_files/renko_strategy_backtest.py"`.
3. Once a strategy looks good, run `nifty_multi_strategy_master.py` for multi-strategy execution — paper by default, or live once you've configured a broker (Setup step 6).

(Or do all three with the unified CLI above: `python algo.py fetch-data --index nifty` → `python algo.py backtest --strategy renko --data ...` → `python algo.py run`.)

The `backtest_outputs/` folder is `.gitignore`-d, so generated CSVs/logs stay local.

# Strategy sandbox
A page for trying out ideas. It needs the NIFTY candles from `fetch-data`, and for option results the prices from `fetch-expired-options` (the [backtest README](backtest_files/README.md#data-you-need-first) lists both commands).
```
python algo.py sandbox
```
Open `http://127.0.0.1:8788/`, change a starter strategy or build one from nothing, and press **Run backtest**.

- **Rules:** entries and exits for each side from 23 indicators, prices and plain numbers, plus stops, targets, trailing stops, trading hours, overnight holding and lots that grow with profit.
- **Results:** what the idea earned, what each cost took and what is left, then drawdown, a monthly table, every trade on its chart, and saved strategies side by side.
- **Overfitting check:** reruns your strategy with nearby settings and on each half of the period. A strategy that works at only one exact setting has probably just matched the past.
- **Keyboard:** Ctrl+Enter runs the backtest from any field.
- **Limits:** options are NIFTY weekly contracts only, and BankNIFTY is tested on index points. The first option run takes about a minute while it prepares the prices.

It is a separate program with no connection to a broker, so it can run at any time, also beside the bot. Nothing you build there is traded. Design: [`docs/lld/strategy_sandbox.md`](docs/lld/strategy_sandbox.md).

# Tests
**Every Python test in this repository lives under `tests/`, mirroring the source tree** — the tests for `signal_generators/sl_hunting_ai_agent/` are at `tests/signal_generators/sl_hunting_ai_agent/`, and so on. Runtime folders contain only runtime code.

The front-test runner's suites cover env toggles, broker paper/live routing and the fail-closed `LIVE_BROKER` switch, order fill-confirmation, symbol resolution and every strategy worker. They mirror the `trading_runtime/` package — the tests for `trading_runtime/workers/btst.py` are in `tests/trading_runtime/workers/test_runtime_worker_btst.py` — and the façade's own tests stay in `tests/test_nifty_multi_strategy_master.py`. All of them share one copy of the runner, loaded once by `tests/trading_runtime/runtime_test_support.py` with the DhanHQ SDK mocked and `dependencies/.env` kept out. Run them from the repo root, in a process of their own:
```
python -m pytest tests/test_nifty_multi_strategy_master.py tests/trading_runtime -q
```
A single file also runs on its own, e.g. `python -m unittest tests.trading_runtime.workers.test_runtime_worker_btst`.
Broker/SDK-specific cases skip automatically when optional dependencies are absent, and all broker HTTP/browser/order behaviour is mocked. Signal generators, execution/reconciliation primitives, data extractors, and repository-policy checks have focused suites at their mirrored paths. CI runs the whole quality gate on every push/PR — see "Quality gates & CI" below.

The dashboard and sandbox pages are one React app with its own tests in `frontend/tests/`; see the [frontend README](frontend/README.md).

Adding a test? Put it at the mirrored path, and give it a filename that is unique across the repository — pytest keys modules by basename (there are no `__init__.py` files). Where the source modules import each other by bare name, their `tests/` folder carries a `conftest.py` that puts the **source** folder on `sys.path`, so tests resolve imports exactly the way the runner does. The reasoning is in [`docs/adr/0010_tests_in_a_mirrored_tests_tree.md`](docs/adr/0010_tests_in_a_mirrored_tests_tree.md).

# Quality gates & CI
A GitHub Actions workflow (`.github/workflows/quality_and_security.yml`) runs on every push and pull request across Python 3.12, 3.13 and 3.14. Locally, the same gate is:
```
pip install -r requirements.txt
pip install -r requirements_ai.txt
python -m pytest tests/test_nifty_multi_strategy_master.py tests/trading_runtime -q
python -m unittest tests.test_market_data_health
python -m pytest "tests/signal_generators" "tests/dependencies" "tests/data_extractors" "tests/backtest_files" "tests/strategy_sandbox" -q
python -m coverage erase
python -m coverage run -m pytest tests/test_nifty_multi_strategy_master.py tests/trading_runtime -q
python -m coverage run --append -m unittest tests.test_market_data_health
python -m coverage run --append -m pytest "tests/signal_generators" "tests/dependencies" "tests/data_extractors" "tests/backtest_files" "tests/strategy_sandbox" -q
python -m coverage json -o coverage.json
python scripts/check_coverage_thresholds.py coverage.json
python -m pip_audit -r requirements.txt --no-deps --progress-spinner off --ignore-vuln CVE-2026-137940
python -m pip_audit -r requirements_ai.txt --no-deps --progress-spinner off
python -m compileall -q .
python -m ruff check .
python -m mypy
python -m mypy nifty_multi_strategy_master.py
python -m mypy strategy_sandbox
python -m bandit -r . -q -x "./backtest_outputs,./backtest_files,./dependencies/shoonya_api/NorenApi.py" --skip B101,B105,B110
```
A change to the dashboard or sandbox page has its own gate, run in `frontend/` (setup is in the [frontend README](frontend/README.md)):
```
npm ci
npm audit
npm run lint
npm test
npm run build
```
Commit the rebuilt `frontend/dist/` with the change: the runner and the sandbox serve those files, and CI fails if they are not what the source builds.

Coverage is branch-enabled: overall runtime coverage may not fall below 79% (CI measures 79.8%; a local run with the optional extras CI does not install — the broker SDKs, scikit-learn — runs 9 tests CI skips and reads ~0.5 points higher — trust the CI number), new execution/reconciliation/data-safety modules require 90%, and every broker adapter requires 80%. The two local audit commands check committed direct pins; CI additionally audits the complete resolved dependency tree in a clean hosted environment. The CI audit and the first local one temporarily skip a single advisory, CVE-2026-137940 in Pillow (pulled in by `backtesting`), because no fixed version is released yet. Remove `--ignore-vuln` from both once Pillow 13.1.0 is out. `pyproject.toml` holds the coverage, Ruff, and mypy config (the plain `mypy` run covers the modules listed in `[tool.mypy] files`; the runner gets its own `mypy nifty_multi_strategy_master.py` run, which follows the façade's imports into `trading_runtime/`). `.pre-commit-config.yaml` wires the check-only hooks; install them once with `pre-commit install`.

# License
Released under the MIT License — see [LICENSE](LICENSE).

# Recent additions
- **EMA Swing: futures held for days, on paper (opt-in).** A 15-minute rule for NIFTY, BankNIFTY, Sensex and ten large shares, long and short. It enters when EMA 8 crosses EMA 9 with five averages in order, and leaves at a fixed stop, at six times the risk, or when the order breaks. Trades survive restarts in a file of their own, and nothing is ever sent to a broker ([ADR-0029](docs/adr/0029_ema_swing_futures_on_paper.md)). Switch it on with `EMA_SWING_ENABLED=true`, and add an `EMA Swing Futures Strategy` row to the Google Sheet for its P&L. **In a five-year backtest it lost money after costs**: a small profit on the indexes, a larger loss on the shares; see the [results](backtest_files/README.md#ema-swing-futures).
- **Strategy sandbox, and the dashboard in React.** `python algo.py sandbox` opens a page where you build a strategy from indicators and backtest it with one click; see [Strategy sandbox](#strategy-sandbox). The live dashboard moved to the same React app, with its address and safety limits unchanged. Its header now lists every open trade with its P&L and says how many strategies trade real money, and the browser tab shows the day's total ([ADR-0027](docs/adr/0027_react_frontend_with_a_committed_build.md), [ADR-0028](docs/adr/0028_strategy_sandbox_as_a_separate_program.md)).
- **Short Straddle VWAP: a new option seller, on paper.** After each 5-minute candle it compares the ATM call plus put price with that pair's own volume-weighted average: below it, it sells both; above it, it buys both back. Both legs are unhedged, so a daily loss limit (₹5,000 per lot) is the only brake, and a live entry is both legs or neither ([ADR-0026](docs/adr/0026_unhedged_short_straddle.md)). **In a five-year backtest it lost ₹7,27,940 per lot after costs**, although it made money before them; see the [results](backtest_files/README.md#short-straddle-vwap). Its P&L needs a `Short Straddle VWAP Strategy` row in the Google Sheet.
- **Renko trades wider bricks.** A brick is now 30 points instead of 12.5, pullback re-entries are off, and an optional opening-range filter can be switched on with `RENKO_USE_ORB_FILTER` ([#295](https://github.com/DoRmAmMu1997/My-Algo-Trading-Code/pull/295)). The worker loads its own 40 days of candles, because the shared 7 days hold too few of these bricks, and it decides only on finished minutes with an official price. Before, bricks that appeared and vanished within a minute made it buy and sell the same signal repeatedly. `python algo.py backtest --strategy renko-live` replays it: far better than the old rules, but still a small loss after costs, so it stays on paper. Details: [brick-size study](docs/renko_box_size_study_2026_12_23.md).
- **Backtests for almost every strategy, with published results.** Nineteen strategies gained a backtest in December 2026. The new ones replay the live rules candle by candle and price each trade with real expired-option history, costs included. Long Strangle, Delta-0.2 and the SL Hunting agent still have none. Results: [backtest README](backtest_files/README.md#results).
- **The runner is now a package, and every path is `snake_case`.** The single 17,000-line runner file was split into `trading_runtime/` without changing behaviour ([#283](https://github.com/DoRmAmMu1997/My-Algo-Trading-Code/pull/283), contributed by [@WTRMLNv1](https://github.com/WTRMLNv1)), and all folders and files were renamed to one style ([ADR-0025](docs/adr/0025_snake_case_for_every_path.md)). An older checkout needs one extra step after pulling; see [Repository structure](#repository-structure).
- **BTST — option trades held overnight (opt-in).** `BTSTWorker` buys, per side (CE and PE), the weekly NIFTY option nearest Rs 62.5 (accepted only inside Rs 50-75) once it trades 1.5 times that 09:20 price, sets a stop 45% under the fill (the video's rule is 50%; a five-year sweep favoured 45%, see ADR-0024), has no target, trades each side at most once a day and sells whatever is open at 09:25 the next trading day (next week's expiry on an expiry day). Backtest (PR #262, last entry 15:15 vs 15:29): 901 vs 909 trades, net Rs 2,83,535 vs Rs 2,75,799, profit factor 1.21 vs 1.20, max drawdown Rs 68,927 vs Rs 70,090 (with the 0.15% STT in force since April 2026). It is paper by default and live only when `LIVE_TRADING_ENABLED` and `BTST_LIVE_TRADING` are both true, on KOTAK, ZERODHA or MSTOCK only. Open legs are kept in a crash-durable overnight book (`dependencies/btst_overnight_book.json`, gitignored, never deleted automatically), and the startup account audit excuses a live leg only on an exact match with that book. The buy-stop and the stop are emulated (watch the price, send a market order), so a spike fills past the trigger and a gap-down is only seen from 09:15. **To run it:** set `BTST_ENABLED=true` in `dependencies/.env`, add a row labelled exactly `BTST Strategy` to column A of the Google Sheet (add `BTST Strategy [LIVE]` and `BTST Strategy [MIXED]` before going live), and run `python algo.py check-env`. **If a `BTST_LEGS_UNMANAGED` alert arrives**, a live leg is in the book but BTST is not managing it (BTST is not armed live, the leg belongs to another broker, or it could not be restored): it has no stop and no 09:25 exit, so close it in the broker app by hand, then delete it from the book file. See [ADR-0024](docs/adr/0024_btst_overnight_book_and_audit_excusal.md).
- **Position-group target monitor (opt-in, real orders).** For option-selling strategies you carry for weeks in Zerodha or mStock: put the legs in groups in `dependencies/position_groups.json`, give each group a rupee `target` (plus any `booked_pnl` from earlier adjustments), and set `GROUP_MONITOR_ENABLED=true`. The runner prices every leg off its Dhan feed and, once a group's P&L holds at or above its target, re-prices the group at the live bid/ask (shorts at the ask, longs at the bid) — a last traded price on a quiet strike is not a price you can trade at. Only if that P&L is also at target does it square the **whole group** off through that broker — shorts bought back first, only after the broker book proves every leg is still held, and only between 09:15 and 15:25. Any order it cannot prove filled stops the group and alerts you; it never retries blindly. Daily routine: `python algo.py setup-broker-token --broker zerodha`, then `python algo.py group-legs --broker zerodha` after any adjustment, edit the file, and `python algo.py group-legs --check`. This switch is the monitor's only live gate — it does not look at `LIVE_TRADING_ENABLED`. See `docs/adr/0022`.
- **CPR AI trades the Trend-Day Rider.** With CPR Algo 4 carrying the old SRSI/VWAP playbook, the optional Codex agent got a strategy chosen from a five-year study on NIFTY one-minute data and **real weekly option premiums** (the expired-options set, costs and a two-minute decision delay included). Of roughly a dozen ideas tested, one held up: by late morning, a session that has out-ranged its recent ATR and is pinned at one extreme on the trend side of VWAP tends to close near that extreme. The host flags such a bar (start 11:00-13:30, range > ATR5, close in the outer 15% on the VWAP trend side, bullish also needing 2 of 3 confluence factors) through `signal_generators/cpr_ai_agent/cpr_ai_trend_day.py`; Codex may accept or veto it, never reverse it; every entry **sells** the opposite current-week ATM option (bullish PE, bearish CE) with a fixed VWAP spot stop, no target and one entry per session. Backtest: 264 trades, +9.6 premium points per trade, profit factor 1.69, every year positive (2025-26 weakest); buying instead managed PF 1.27. The data also refuted several popular beliefs -- OI walls as support/resistance, the max-OI expiry pin, narrow CPR predicting trend days, BankNIFTY confirmation. Reproduce with `python algo.py backtest --strategy cpr-ai-trend-day`. Sold options need naked-option margin; the default `CPR_AI_MAX_LOSS` (Rs 5,500) cuts some recovering trades, see ADR-0019. See [ADR-0019](docs/adr/0019_cpr_ai_trend_day_rider.md) and [`docs/lld/cpr_codex_ai_agent.md`](docs/lld/cpr_codex_ai_agent.md).
- **CPR Algo 4 — the deterministic "Intraday SRSI VWAP" playbook.** A new `CPRAlgo4StrategyWorker` trades the SRSI/VWAP ideas the optional CPR AI agent used to judge with a model (it now runs the Trend-Day Rider, above), but every decision is a fixed rule. The 09:25 five-minute close against the zone [MIN(S1, PDL), MAX(R1, PDH)] fixes the day type: inside it is SIDEWAYS (buy the ATM CE on an oversold Stochastic RSI cross up, the ATM PE on an overbought cross down, stop at the last confirmed swing); outside it is TRENDING in that direction (buy on a close back across VWAP with at least 40% of the body beyond it, RSI and EMA5/20 filters, stop at the entry candle; a lower-high + lower-low or higher-high + higher-low flip cuts the trade and re-enters only through the reversal sequence). Every trade skips a stop wider than 30 points or a next CPR level (less 2 points) nearer than 1:1 and books at buffered R2/S2; `CPR_ALGO4_EXIT_MODE` chooses TARGET (1:1) or TRAIL (breakeven, then candle-by-candle), with an opt-in first-30-minute target and one R1 add on trending longs. It is its own worker — not a fourth algo inside the CPR worker — so it keeps its own position, live gate (`CPR_ALGO4_LIVE_TRADING`, paper by default) and Sheet row, and coexists with CPR, CPR Algo 3 and CPR AI. The broker-free engine lives in `signal_generators/cpr_strategy/cpr_algo4_signal_generator.py`, and `python algo.py backtest --strategy cpr-algo4` replays the same engine over the 5-year data. Add the Sheet rows `CPR Algo 4 Strategy`, `CPR Algo 4 Strategy [LIVE]` and `CPR Algo 4 Strategy [MIXED]` before relying on its P&L there. See `docs/lld/cpr_algo4.md` and `docs/adr/0018`.
- **Crash-durable session recovery.** Every entry/exit and per-strategy realized-P&L roll-up is atomically persisted during the session, while open positions are refreshed from cache every 30 seconds. A restart archives the exact prior file before writing anything, always carries same-day losses into matching workers so daily max-loss limits cannot reset, and only resumes an open position when the opt-in paper-only validation gate accepts its complete contract and risk geometry. Local shutdown completion and successful Google Sheet publication are recorded separately; see [ADR-0012](docs/adr/0012_crash_durable_session_state.md).
- **CPR Codex AI Agent (independent, opt-in).** `CPRAIWorker` runs in its own thread with its own live gate, position and Sheet row. Once per completed five-minute bar the host freezes the session levels, momentum/VWAP, market structure and position state, and Codex can only read that frozen copy. The host alone decides prices, stops, size, cut-off times and orders. It is disabled by default and live-disabled by default; real orders need both `LIVE_TRADING_ENABLED=true` and `CPR_AI_LIVE_TRADING=true`, plus the normal startup checks. A spot stop triggers the buy-back but cannot guarantee the loss limit through gaps, illiquidity, delays or a rejected exit. CPR, CPR Algo 3, CPR Algo 4, Regime Adaptive, and CPR AI are independent strategies that may run together with independent positions and independent P&L. Install its packages from `requirements_ai.txt` (shared with SL Hunting). What it trades today is the Trend-Day Rider, described above; setup and the zero-order smoke commands are in the [focused CPR AI README](signal_generators/cpr_ai_agent/README.md).
- **Config-drift audit — `python algo.py check-env`.** Settings live in three places that drift apart silently: your gitignored `.env`, the committed `env.example` template, and the in-code default behind every `_env_*` call. A key present in the code and the template but missing from `.env` is **not** an error — the runner just uses the in-code default — which is what makes it easy to miss: an unseen default ends up governing a live-money run. This read-only command reports settings missing from your `.env`, mistyped or stale keys (a typo means the setting you intended is not being applied at all), and knobs missing from the template. It exits non-zero on findings so it can gate a pre-flight script, and prints key **names only** — never a value out of your `.env` — so its output is safe to share. CI enforces the same rule in the other direction: a new `_env_*` key cannot land without its `env.example` entry.
- **Per-strategy size multiplier — `<PREFIX>_SIZE_MULTIPLIER`.** One knob per strategy (default **1**, whole numbers up to **25**) that scales that strategy's entire size/risk set together: its lot count, its per-trade risk budget, its hard lot cap, and its daily max-loss kill-switch. At `2` a 5-lot cap becomes 10, a Rs.2,500 budget becomes Rs.5,000, a Rs.5,500 daily cap becomes Rs.11,000, and a setup that would have taken 4 lots takes 8 — so position size can grow with the **account** by editing one number instead of four that must be kept consistent by hand. Deliberately **per-strategy only** (no global switch, so one typo cannot enlarge every enabled strategy) and it applies to **paper and live alike**, so an enlarged size can be paper-validated first. Anything malformed (`0`, `2.5`, `30`, `"two"`) falls back to 1 for paper and **blocks that strategy from live trading** rather than guessing a size. Leave every multiplier unset to trade exactly as before. Two consequences worth knowing: the scaled budget also loosens the "one lot exceeds the budget" skip, and because lots are floored a 2x can land slightly above a pure doubling (still strictly inside the scaled budget). For SL Hunting, note its BankNIFTY mirror already roughly doubles basket risk, so a multiplier of M leaves the basket near 2xM times the single-leg budget.
- **Optional websocket market data producer — `MARKET_DATA_SOURCE=WEBSOCKET`.** The runner can now source its market data from Dhan's marketfeed websocket instead of REST polling (requires Dhan's paid Data API subscription; any other value of the flag fails closed to the default REST poller). Ticks build the 1-minute candles live — the forming minute updates in real time — and once per minute the completed candles are trued-up against Dhan's official REST candles (official wins; divergence is logged), so strategy bars converge to exactly what the backtests used. All LTPs (NIFTY spot plus every subscribed option leg, including multi-leg baskets: hedged pairs, Delta-0.2's four legs, strangle legs, the SL Hunting BankNIFTY mirror) stream from ticks in real time, with legs subscribed/unsubscribed dynamically as workers enter and exit. REST stays for warmup history and reconnect gap-backfill; API load drops from one full-window pull every 2-5s to ~1/minute. The market-data health gates (10s LTP / 150s bar / 30s liquidation) behave identically, with one tick-feed-aware twist: quiet-but-subscribed legs stay fresh only while the socket is demonstrably alive. Rollback is `MARKET_DATA_SOURCE=REST` + restart; the tick logic lives in `dependencies/tick_bar_builder.py`.
- **Per-strategy "off" switch — `<PREFIX>_VIRTUAL_TRADING`.** Every strategy now has a virtual (paper) toggle that **defaults to true**. Set it false to stop that strategy's worker thread from starting at all — so it does no paper trading (and, since the thread never runs, no live trading either). Unlike live trading there is **no** global master switch: the default is that everything runs, and you silence individual strategies. Lets you run just the strategies you want on a given day instead of the whole roster.
- **Quality gates & CI.** A GitHub Actions workflow (`.github/workflows/quality_and_security.yml`) runs the full gate on every push/PR across Python 3.12 + 3.13 + 3.14: all repository suites, branch-coverage budgets, `pip-audit`, `compileall`, **Ruff**, **mypy** (scoped in `pyproject.toml`), **Bandit**, and pre-commit validation. Exact tooling lives in `requirements.txt` alongside the runtime pins.
- **SL Hunting AI Agent — BankNIFTY mirror basket + newer knowledge (v3c–v3e).** The agent now trades Intraday Hunter's multi-index style: every NIFTY entry is mirrored with an **equal-lot BankNIFTY ATM** leg (`SL_HUNTING_BNF_MIRROR`, default true). The two legs are **tied for hard risk** (stop/target, max-loss, 15:15 square-off close both) but the agent evaluates each leg's **premise independently** and can cut one alone via the EXIT `exit_leg` selector (`NIFTY` | `BNF` | `BOTH`). Entry stays NIFTY-only (the mirror copies it). Its knowledge also grew several distilled-from-video layers — a scoped **gap-up opening-drive**, a **2-week verbatim transcript sweep**, and a **live-day match** against the agent's own journal (details in `signal_generators/sl_hunting_ai_agent/README.md`).
- **Optional LLM trading agent — the "sl_hunting_ai_agent" (opt-in worker).** A Claude agent (via the [`claude-agent-sdk`](https://pypi.org/project/claude-agent-sdk/) on your Claude subscription — **no API key**) trades the discretionary *SL Hunting* price-action method on NIFTY ATM options. Once per completed 1-min bar (the method's native timeframe) it reads the NIFTY chart (with **BankNIFTY cross-confirmation**) and — only on a confirmed setup at a real level — acts through the SAME tested `enter_position`/`exit_position` path as every other worker. Position sizing floors affordable whole lots, never exceeds `SL_HUNTING_RISK_BUDGET`, skips one-lot-over-budget setups, and caps at `SL_HUNTING_MAX_LOTS` (default 5); the equal-lot BankNIFTY mirror can roughly double basket risk. It **stops opening new positions after 10:30** (`SL_HUNTING_NO_NEW_ENTRY_HOUR`/`_MINUTE`, default 10:30) — *not* a square-off: open positions, their stops/targets, and the 15:15 square-off are unaffected. Its post-exit cooldown starts only when the whole NIFTY/BankNIFTY basket is confirmed flat, so an independently surviving or partly closed leg cannot run the timer down; exits never consult this guard, while unreadable guard state rejects new live entries. It is **off by default** (`SL_HUNTING_ENABLED`), trades **paper** unless both `LIVE_TRADING_ENABLED` and `SL_HUNTING_LIVE_TRADING` are set, and is **fail-soft** — any agent/SDK error becomes a safe HOLD while its separate mechanical risk loop keeps checking stop, target, max-loss, stale data, and square-off. It can also **learn from its own trades** through a tool-free, schema-validated reflection coach with digest-bound human approval (paper-first, off by default). Install the exact optional stack with `pip install -r requirements_ai.txt` and run one-time `claude setup-token` (keep `ANTHROPIC_API_KEY` **UNSET** so it bills your Claude plan, not per-token API). Full details — knowledge, tools, safety model, the learning loop — are in `signal_generators/sl_hunting_ai_agent/README.md`. It joins the configuration-dependent worker roster only when enabled.
- **CPR Algo 3 (multi-instrument) is now wired into the front test.** A new `CPRAlgo3StrategyWorker` runs the "CPR basic setup" strategy, which watches THREE charts at once — the NIFTY spot plus a ~ITM CE and a ~ITM PE of the current-week expiry — and only fires when VWAP and the CPR band align across all three (RSI/ARSI on spot). The two ITM options are **observation only**: a signal still BUYS the ATM CE/PE of the next-next expiry through the same tested path as the other directional workers, so it shares CPR's risk knobs (tunable via `CPR_ALGO3_*` in `.env`, including `CPR_ALGO3_ITM_OFFSET`). It fetches the two option 1-min OHLC feeds on demand and drives its own spot target/stop exit. It belongs to the core roster, while the enabled total remains configuration-dependent. (The standalone Algo 3 signal generator + its unit tests live under `signal_generators/cpr_strategy/`.)
- **Code-quality pass.** Added a `requirements.txt`; gave every Shoonya broker HTTP call a timeout (a hung call could otherwise stall a worker thread and the shared broker lock); removed hardcoded credentials from the vendored Shoonya client; routed the execution layer's status/errors through `logging` instead of `print()`; and ported the master test suite into the repo (see [Tests](#tests)).
- **Live broker execution is broker-selectable (Kotak Neo, Shoonya, Flattrade, Dhan, Zerodha, or mStock).** `LIVE_BROKER` picks `KOTAK`, `SHOONYA`, `FLATTRADE`, `DHAN`, `ZERODHA`, or `MSTOCK`, and every real order goes through one generic `execution_client`. (Zerodha and mStock are new: run `python algo.py diagnose --broker zerodha` first, and treat mStock as untested against a real account. Live trading will not arm while the selected account holds NIFTY/BANKNIFTY positions, unless you declare your carried legs in a group of the groups file and opt in with `LIVE_TOLERATE_DECLARED_CARRIED_LEGS=true` -- see `docs/adr/0023`.) The global `LIVE_TRADING_ENABLED` kill-switch and each strategy's `<PREFIX>_LIVE_TRADING` flag must both be true; unknown broker names fail closed to paper. Each broker folder contains an execution client and a read-only diagnostic with an optional, typed-`YES`, round-trip test order. Flattrade uses its official Pi v2 browser-token flow, exact NFO index scrip master, documented request limits, market-order protection, and `SingleOrdHist` fill confirmation. Everything still defaults to paper. (Shoonya's legacy QuickAuth endpoint is being decommissioned by Finvasia.)
- **End-of-day P&L is now written to a Google Sheet.** When all workers exit on a clean end of day, the master parses the run's log for each strategy's realised P&L and writes it into a tracker sheet — one row per strategy, one column per calendar day — overwriting today's cell and backfilling any blank earlier-this-month cells from the (append-mode) log. Auth is OAuth user-token via `gspread`; configure `GSHEET_ID` + an OAuth client in `.env` (see Setup). It's a safe no-op when unconfigured, so it never disturbs shutdown.
- **13 TradingBot signal-generator ports.** Thirteen ATM single-leg strategies were ported into `signal_generators/` (SMA Crossover, Bollinger Bands, Keltner Squeeze, Mean Reversion Z-Score, ML Ensemble, Multi-Timeframe, Opening Range Breakout, Parabolic SAR, RSI Divergence, RSI Reversal, Stochastic, Supertrend, Volatility Breakout), all sharing `misc_strategy_common.py` and the mandatory TA-Lib 0.6.8 indicator backend. They're wired through the shared `AtmSingleLegStrategyWorker` factory and each is tunable from `.env` by its own prefix. ML Ensemble needs `scikit-learn`.
- **Regime Adaptive — one router, two rules.** A fourteenth port through the same factory, but from a different project ([`workratananmol-hub/nifty-options-paper-trading-bot`](https://github.com/workratananmol-hub/nifty-options-paper-trading-bot), MIT). Instead of one rule it reads ADX each bar and switches: an **opening-range breakout** confirmed by VWAP when the market trends, a **fade back to VWAP** when it ranges, and **no trade at all** when ADX is missing — it never guesses the regime. The two candidate rules live in `regime_adaptive_strategy/regime_candidates.py` as library code with no worker of their own, so the router can never double up on a candidate's signal. Tunable by `REGIME_ADAPTIVE_*`. **Read `signal_generators/regime_adaptive_strategy/regime_porting_notes.md` before enabling it live:** this runner receives no volume, so its VWAP is an equal-weight proxy. The source's India VIX and breadth vetoes are **not implemented** — absent by choice rather than for want of data (the source project runs on Dhan too).
- **Bid/ask spread gate — `<PREFIX>_MAX_SPREAD_PCT`.** Most single-leg strategies buy options; CPR AI instead sells one. Either opening side crosses the same quoted market, so a wide spread is an immediate execution cost before the idea has done anything. The runner reads `top_bid_price`/`top_ask_price` off the `/optionchain` response for the exact strike and expiry and refuses an entry quoted wider than the cap. A too-wide spread is refused in **paper and live alike** (it's a market fact, so paper rows stay predictive); an **unreadable** quote refuses **live only** and lets paper through with a warning (an API failure shouldn't cost you a paper data point, but it also shouldn't spend real money on a check that didn't run). Workers share one 3-second cache because Dhan allows a single option-chain request per 3s per underlying/expiry. **Default `0` — off — for every strategy except Regime Adaptive (2.0)**, so no existing strategy's behaviour changed.
- **CPR (Central Pivot Range) strategy is now live in the front test.** It runs as an ATM single-leg worker (`CPRStrategyWorker`) alongside the other strategies: the master file feeds it 1-min OHLC, the CPR logic resamples to complete 5-min candles internally, and a LONG/SHORT signal buys the ATM CE/PE of the next-next expiry. Tunable via `CPR_*` knobs in the `.env` (lots, max-loss, poll, 09:25-15:15 window). (This brought the master file to nine workers at the time; the running roster is now configuration-dependent.)
- **Read-only live dashboard (optional, off by default).** The runner can serve a browser page on `http://127.0.0.1:8787/` showing open trades with live marks and running P&L, today's closed trades grouped by strategy, per-strategy realized/open/total, and a live NIFTY candle chart. It answers "where do I stand right now", which the log, Telegram and the once-a-day Sheet do not. It is read-only by construction (GET only, never touches the broker, cannot place or cancel an order), binds loopback only with no host setting, and runs on its own thread so it can never delay a trading decision. Switch it on with `DASHBOARD_ENABLED=true`; see `docs/lld/monitoring_dashboard.md`. An opt-in `DASHBOARD_LIVE_TOGGLE_ENABLED=true` adds a per-strategy LIVE/PAPER button (you type the strategy name to confirm). It applies once that strategy is flat and lasts for the session only. Paper → live still needs `LIVE_TRADING_ENABLED=true` at startup, which the page can never change. See `docs/adr/0021_dashboard_live_mode_toggle.md`.
- **Telegram trade notifications.** A queue-based `TelegramMessageWorker` posts a message to a Telegram group/channel on every entry and exit from *any* worker. Each alert shows the strategy, the exact option instrument(s), lot size, entry and exit price, and P&L (hedged spreads show both legs). It runs on its own thread so Telegram latency or downtime never blocks the trading loop, and it's a cheap no-op when disabled. See [Setup](#setup) to switch it on.

