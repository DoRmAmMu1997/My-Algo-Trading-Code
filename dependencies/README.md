# Dependencies

Shared configuration, the safety/data primitives the front-test master imports on
every run (paper or live), and the live-execution layer. The broker subfolders only
come into play when live trading is switched on.

## Contents
```
dependencies/
├── env.example              # template; copy to .env (git-ignored) and fill in
├── dhan_token_setup.py      # one-time DhanHQ OAuth login; writes DHAN_ACCESS_TOKEN into .env
├── check_env_config.py      # `python algo.py check-env` — read-only .env vs template vs code audit
│
│   # Shared runtime primitives (imported by the master on every run)
├── broker_contract.py       # OrderResult/OrderStatus types + the contract every broker adapter implements
├── market_data_health.py    # OHLC validation + live feed-freshness gates (entry freeze / liquidation)
├── tick_bar_builder.py      # pure websocket tick -> 1-min bar + official-candle true-up helpers
├── execution_ledger.py      # per-leg live order ledger; exposure is never inferred from a boolean
├── startup_exposure.py      # startup broker-book audit; live workers blocked until proven flat
├── trading_lifecycle.py     # safe live-session stop/square-off state machine
├── next_open_entry.py       # "enter at next candle open" pending-entry primitive (Goldmine/Money Machine)
├── risk_sizing.py           # shared risk-budget position sizing (whole lots, skip-over-budget)
├── secret_redaction.py      # strips credentials/tokens from logs, crash reports, alerts and journals
├── hidden_prompt.py         # asks for a password or login code without showing it on the screen
├── diagnostic_preflight.py  # safety checks before a diagnostic test order's typed-YES prompt
├── broker_rate_limit.py     # request limiter shared by the broker adapters
├── order_splitting.py       # splits an oversized order into chunks the exchange accepts
├── session_state.py         # today's trades and open positions, saved during the session (ADR-0012)
├── overnight_book.py        # BTST's positions carried overnight (ADR-0024)
├── atomic_json.py           # writes a JSON file so that a crash cannot leave half of it
├── env_file.py              # replaces one KEY=value line of .env (used by the token scripts)
│
│   # Optional dashboard (ADR-0016)
├── dashboard_server.py      # serves the page on 127.0.0.1 only
├── dashboard_snapshot.py    # shapes the data the page shows
├── dashboard_history.py     # years of candles for scrolling back
├── dashboard_indicators.py  # CPR, VWAP and stochastic for the chart
├── dashboard_assets/        # the finished pages, BUILT from frontend/ (ADR-0027); never edit them here
├── live_mode_control.py     # the optional LIVE/PAPER button (ADR-0021)
│
│   # Optional position-group target monitor (ADR-0022)
├── position_group_monitor.py        # squares off a group of carried legs at its target
├── position_groups.py               # reads and checks position_groups.json
├── position_groups.example.json     # template for that file
├── position_groups_cli.py           # `python algo.py group-legs`
├── position_broker_token_setup.py   # `python algo.py setup-broker-token` (Zerodha / mStock)
│
│   # Broker live-execution adapters (one folder each, same surface)
├── kotak_api/           # Kotak Neo live execution
│   ├── kotak_execution.py        # KotakExecutionClient (shared singleton)
│   └── diagnose_kotak_symbol.py  # read-only symbol check + optional test order
├── shoonya_api/         # Shoonya (Finvasia) live execution
│   ├── NorenApi.py               # vendored Finvasia NorenApi client
│   ├── shoonya_execution.py      # ShoonyaExecutionClient (shared singleton)
│   └── diagnose_shoonya_symbol.py# read-only symbol check + optional test order
├── flattrade_api/       # Flattrade Pi v2 REST live execution
│   ├── flattrade_execution.py      # FlattradeExecutionClient (shared singleton)
│   └── diagnose_flattrade_symbol.py# read-only symbol check + optional test order
├── dhan_api/            # Dhan live execution (same SDK as market data, separate session)
│   ├── dhan_execution.py           # DhanExecutionClient (shared singleton)
│   └── diagnose_dhan_symbol.py     # read-only symbol check + optional test order
├── zerodha_api/         # Zerodha Kite Connect live execution
│   ├── zerodha_execution.py        # ZerodhaExecutionClient (shared singleton)
│   └── diagnose_zerodha_symbol.py  # read-only symbol check + optional test order
└── mstock_api/          # mStock (Mirae Asset) live execution
    ├── mstock_execution.py         # MstockExecutionClient (shared singleton)
    └── diagnose_mstock_symbol.py   # read-only symbol check + optional test order
```

`.env` itself is git-ignored (it holds secrets); `env.example` is the committed template.
All execution modules load `.env` from this `dependencies/` folder. A few files appear
here only at runtime and stay untracked:

- `.env`, and `.env.before_rename` if you ran the folder-rename script (it holds the same secrets, so delete it when you no longer need it);
- `log_files/`, the runner's append-mode log;
- `all_instrument <date>.csv`, Dhan's contract list, refreshed every evening and used by the runner and the Dhan adapter to find option contracts;
- `session_state*.json` and `btst_overnight_book*.json`, the saved trades and overnight positions. **Do not delete the overnight book while BTST holds a position**;
- `position_groups.json` and `position_groups.state.json`, when the position-group monitor is on;
- the Google Sheets OAuth files, when the end-of-day sheet is on.

(Tests for everything in this folder live at the mirrored path under `tests/dependencies/`,
alongside `tests/test_market_data_health.py` and the master's own suite. See
`docs/adr/0010_tests_in_a_mirrored_tests_tree.md` for why.)

## Keeping `.env` honest
Configuration drifts in three directions at once: your `.env`, the committed
`env.example`, and the in-code default behind every `_env_*` call. A key that is in
the code and the template but missing from your `.env` is **not** an error — the
runner silently uses the in-code default — which is exactly what makes it easy to
miss. Audit all three at once with:
```
python algo.py check-env
```
It reports settings missing from your `.env`, mistyped or stale keys (a typo means
the setting you intended is not being applied at all), and knobs missing from the
template. It is read-only, exits non-zero on findings so it can gate a pre-flight
script, and prints key NAMES only — never a value out of your `.env` — so its output
is safe to paste when asking for help. `test_repository_policy.py` reuses the same
helpers, so CI fails when a new `_env_*` key lands without an `env.example` entry.

## How live execution works
The master file guarded-loads all six broker clients and then picks one with
`LIVE_BROKER` (`KOTAK`, `SHOONYA`, `FLATTRADE`, `DHAN`, `ZERODHA` or `MSTOCK`). The rest of the runner
only touches a single generic `execution_client`, so the brokers are interchangeable.
All clients expose the **same surface**:
`ensure_logged_in()`, `preload_scrip_master()`, `resolve_option_symbol()`,
`place_market_order()` (with fill confirmation), `get_order_status()`,
`cancel_order()`, `list_open_orders()`, `list_open_positions()`,
`recover_after_reconciliation()`, `extract_order_id()`, `logout()`, and an
`is_logged_in` flag.

Safety gates (all in `.env`):
- `LIVE_TRADING_ENABLED` — global kill-switch (default `false` = everything paper).
- `LIVE_BROKER` — one of the six names above. An unrecognised value
  **fails closed** (live disabled, paper only) rather than guessing a broker.
- `<PREFIX>_LIVE_TRADING` — per strategy. A strategy goes live only when the global
  switch **and** its own flag are both true.
- A live entry falls back to paper only after an explicit typed `REJECTED` result
  with zero fill. `PARTIAL` or `UNKNOWN` means broker exposure may exist: entries
  freeze, exits remain available, and reconciliation continues. A rejected or
  ambiguous exit keeps the leg tracked and open.
- Startup queries open orders and relevant option positions before any live
  worker starts. Exposure or an indeterminate broker reply blocks all live
  workers; it is never auto-adopted or auto-flattened. There are two narrow exceptions,
  both needing an exact match: carried legs you declared in a group
  (`LIVE_TOLERATE_DECLARED_CARRIED_LEGS`, ADR-0023) and BTST's own overnight legs while
  BTST is armed live (ADR-0024).

Product/exchange per broker is derived from `LIVE_BROKER`: Kotak uses `nse_fo` +
`KOTAK_PRODUCT_TYPE`; Shoonya uses `NFO` + `SHOONYA_PRODUCT_TYPE`; Flattrade uses
`NFO` + `FLATTRADE_PRODUCT_TYPE` (INTRADAY → MIS/I, NORMAL → NRML/M); Dhan uses
`NSE_FNO` + `DHAN_PRODUCT_TYPE`; Zerodha and mStock use `NFO` + `ZERODHA_PRODUCT_TYPE` /
`MSTOCK_PRODUCT_TYPE`. BTST is the exception: it holds overnight, so it always sends its
live orders with the carry product.

## Credentials (in `.env`)
- **Kotak Neo:** `CONSUMER_KEY`, `MOBILE`, `MPIN`, `UCC`. TOTP is typed at startup
  (not stored).
- **Shoonya:** `SHOONYA_USERID`, `SHOONYA_PASSWORD`, `SHOONYA_VENDOR_CODE`,
  `SHOONYA_API_SECRET`, `SHOONYA_IMEI`, `SHOONYA_TOTP_SECRET` (base32 seed; the TOTP
  is auto-generated via `pyotp`, or you're prompted if blank). The client is vendored
  here.
- **Flattrade:** `FLATTRADE_CLIENT_ID`, `FLATTRADE_API_KEY`, and
  `FLATTRADE_API_SECRET`. `FLATTRADE_ACCESS_TOKEN` is optional: when blank, startup
  opens Flattrade authorization and asks for the returned `request_code`. Tokens
  remain in memory unless you manually paste one into `.env`. Uses core `requests`
  and `pandas`; no extra SDK is required. Token exchange must originate from the
  static IP registered against your Flattrade API key.
- **Dhan:** reuses the market-data `DHAN_ACCESS_TOKEN`; the runner derives
  `DHAN_CLIENT_CODE` from its JWT claim when the optional env value is blank.
  `dhan_token_setup.py` needs the client code only for the first token; later runs
  read it from the old one, even after it expired. Execution runs
  on its own SDK session, separate from the market-data session, and resolves
  option contracts from the local `all_instrument <date>.csv` instrument master.
- **Zerodha:** `ZERODHA_API_KEY` and `ZERODHA_API_SECRET`. The daily `ZERODHA_ACCESS_TOKEN`
  is written by `python algo.py setup-broker-token --broker zerodha`, or by the browser
  login at startup. Orders must come from the static IP registered for the API key.
- **mStock:** `MSTOCK_API_KEY` and `MSTOCK_USERNAME`; set `MSTOCK_TOTP_ENABLED=true` if you
  log in with an authenticator app. The password and code are typed at login and never
  stored. `setup-broker-token --broker mstock` writes the daily `MSTOCK_ACCESS_TOKEN`.
  **This adapter has not been tried on a real account yet.**

Passwords, login codes and redirect URLs are typed at hidden prompts: nothing appears as you
paste, so paste once and press Enter. If Ctrl+V does not paste in your window, the prompt says
so: right-click instead. A start without a keyboard skips the question. A start in a window
nobody sees looks the same as one with a person in front of it, so there the question is
skipped after five minutes without a key press. Either way the strategies stay on paper.

The exact upstream broker compatibility environment is recorded in:
```
pip install -r requirements_brokers.txt
```
Run that command only in a clean broker-validation environment: Kotak's SDK
(`kotakneoapi`, the v3 client that replaced the v2 GitHub tag) declares `pandas<3`,
which conflicts with the app's audited core
runtime. In the live app environment install Shoonya with
`pip install pyotp==2.9.0 websocket-client==1.9.2`, and install Kotak with the
`--no-deps` commands shown in the root README (uninstall the old `neo-api-client`
first if it is present). Flattrade uses the pinned core `requests`/`pandas` set.

> Note: Finvasia is decommissioning the legacy Shoonya QuickAuth endpoint (it returns
> HTTP 502), so Shoonya live login needs the new OAuth API before it works again.

## Diagnostics (read-only, with an optional REAL test order)
Each broker has a diagnostic that logs in and shows whether a contract resolves to a
valid trading symbol. Passing `--place-order` and an explicit `--qty` additionally
places a **real**, confirmation-gated BUY. It attempts the matching SELL only after
the BUY is confirmed fully filled; an ambiguous result requires broker reconciliation.
The diagnostic asks you to type `YES` before submitting anything:
```
python "dependencies/kotak_api/diagnose_kotak_symbol.py" CE 23950 --place-order --qty <current-lot-size>
python "dependencies/shoonya_api/diagnose_shoonya_symbol.py" CE 23950 DDMMMYY --place-order --qty <current-lot-size>
python "dependencies/flattrade_api/diagnose_flattrade_symbol.py" CE 24150 DDMMMYY --place-order --qty <current-lot-size>
python "dependencies/dhan_api/diagnose_dhan_symbol.py" CE 24150 DDMMMYY --place-order --qty <current-lot-size>
python "dependencies/zerodha_api/diagnose_zerodha_symbol.py" CE 24150 DDMMMYY --place-order --qty <current-lot-size>
python "dependencies/mstock_api/diagnose_mstock_symbol.py" CE 24150 DDMMMYY --place-order --qty <current-lot-size>
```
`python algo.py diagnose --broker <name> ...` runs the same scripts.
