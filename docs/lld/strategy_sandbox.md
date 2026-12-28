# Low-level design: the strategy sandbox

**Owns:** `strategy_sandbox/` · `frontend/src/sandbox/` · their tests · `backtest_outputs/sandbox/` (not tracked) · `algo.py sandbox`
**Decision record:** [`ADR-0028`](../adr/0028_strategy_sandbox_as_a_separate_program.md)

A separate program that backtests strategies described as JSON. It never touches the runner,
a broker or `.env`.

## How a run flows

```
page ──POST strategy──► strategy_spec     checks every value, or refuses with one sentence
                             │
     candle_store ───────────┤            1-minute tape + bars of 1 to 60 minutes
     indicator_catalog ──────┤            every indicator, once, for all bars
     rule_evaluator ─────────┤            yes/no per bar for each block of rules
     premium_store ──────────┤            option prices by real contract
                             ▼
                       trade_simulator    entry → exit → next entry
                             ▼
                        results_report    figures, curve, month table, trade list
```

| File | Job |
|---|---|
| `candle_store.py` | The 1-minute tape as arrays. Bars counted from 09:15, kept only when no minute is missing |
| `indicator_catalog.py` | The one list of indicators. The page's menus and the maths both come from it |
| `strategy_spec.py`, `examples/` | The document format, its limits, and four starter strategies |
| `rule_text.py` | The strategy in plain English |
| `rule_evaluator.py` | Prices and indicators compared, per bar |
| `premium_store.py` | A sorted, memory-mapped cache of the expired-option files |
| `trade_simulator.py` | Entries, exits, stops, lot scaling, money |
| `results_report.py`, `trade_chart.py` | What the page shows |
| `robustness.py` | The overfitting check |
| `strategy_store.py` | Saved strategies, one JSON file each |
| `sandbox_jobs.py` | One background job at a time, with progress and cancel |
| `sandbox_server.py` | The local addresses and who may use them |
| `run_sandbox.py` | What `python algo.py sandbox` starts. Only puts the repository on the import path |

## Rules of the replay

| Question | Answer |
|---|---|
| When is a decision made? | When a bar is complete |
| What price does it get? | The open of the next 1-minute candle that exists, for index and option alike |
| A stop, trailing stop or target? | Watched on 1-minute highs and lows; filled at the FOLLOWING minute's open |
| Two of them in one minute? | Stop before trailing stop before target |
| What does a trailing stop follow? | The best price of earlier minutes. Inside one minute nobody knows whether the high or the low came first |
| Exit rule and square-off together? | The square-off |
| Can a trade open where another closed? | Yes, except the same side on the bar whose exit rule just closed it |
| Both sides want to open? | Neither does, and the page says how often |
| The day's last bar, held overnight? | Fills at the next session's first minute |
| Short special sessions? | Nothing opens on them |
| Dates without any candles? | The run is refused, with the dates the download covers |

**Options.** Long buys a CE or sells a PE; short the reverse. The strike comes from a distance
in steps (positive is out of the money) or from the nearest premium among the 21 recorded
strikes. A position closes at 15:15 on its expiry day, and nothing buys that contract after
that. On an expiry day the user chooses this week's or next week's contract. Next week's prices
are recorded only for expiry days, which is exactly when they are needed.

**Money.** Slippage is a percentage of the premium for options and points for the index, on
each side. Options pay brokerage and today's statutory charges (`round_trip_costs`). Index
trades pay brokerage only; futures taxes and rollover are not modelled, and the page says so.

**Lot scaling.** One more lot per whole step of booked profit. With "cut", the size follows the
current profit down again; without it, it follows the best profit so far.

## The option price cache

The downloads are about 2.4 GB of CSV, one file per relative strike. The cache holds the same
rows keyed by real contract, using `expired_option_book.py`'s key: right, expiry, strike,
session, minute, packed into one sortable number. All candles of one contract therefore sit
next to each other across days, and a lookup is a binary search on a file that is never read
whole.

`index.json` holds a fingerprint of every source file's size and time. When it differs, new
files are written under new names and the index switches last, because Windows does not allow
replacing a file another sandbox has open. A cache file that is missing or damaged is built again:
they are large, and easy to delete by mistake.

## Addresses

All under `http://127.0.0.1:8788/api/sandbox/`. The server reuses the dashboard's Host check,
Origin check, security headers and loopback-only bind.

| Address | Does |
|---|---|
| `GET catalogue` | Indicators, limits, instruments with their date ranges, starter strategies |
| `GET strategies`, `GET strategy?id=` | Saved strategies |
| `POST describe` | The strategy in words, and which settings the check can vary |
| `POST run`, `POST check`, `POST compare` | Start a job; answers `{"job": id}`, or 409 while one runs |
| `GET job?id=`, `GET result?id=`, `POST cancel` | Follow, fetch or stop it |
| `GET trade?id=&n=` | One trade's chart |
| `POST save`, `POST delete` | Change saved strategies |

Every request gets an answer. One that fails unexpectedly, on a full disk for example, is a 500 with
one sentence for the page and the whole story in the sandbox window. Without an answer the page can
only assume that the sandbox is not running, and it says so.

## The page

`frontend/src/sandbox/`, built into `sandbox.html`, `sandbox.css` and `sandbox.js`.

| File | Job |
|---|---|
| `sandbox_page.jsx` | Holds the strategy on screen, saving, opening and the unsaved-changes question |
| `strategy_document.js` | Every change to the document, as plain functions |
| `builder/` | The left side. Menus, labels and limits come from `GET catalogue` |
| `sandbox_api.js`, `use_job.js` | The only code that talks to the server; starts, follows and cancels a job |
| `results/` | The right side, one file per tab, and `line_chart.jsx` around the chart library |

- **The server decides what is valid.** After each change the page asks `POST describe`. The
  answer is the strategy in words, or the reason it cannot run, which also switches off Run and
  Save. The page repeats no rule of `strategy_spec.py`. When nobody answers, it asks again every two
  seconds, so the buttons come back by themselves once the sandbox is started again.
- **A result opens as a contract note** (`contract_note.jsx`, `waterfall.js`): profit before costs,
  slippage, brokerage, charges, and what is left, each drawn as a step from the one before. That
  is the question a backtest has to answer. Many ideas make points and lose money: EMA 10/25 with
  ₹100 weekly calls earns ₹11,482 before costs and loses ₹52,082 after them. The costs are grey,
  because red belongs to the result. Drawdown comes next, before every other figure.
- **It can be used from the keyboard.** Ctrl+Enter runs the backtest from any field, and the arrow
  keys move between the tabs.
- **Results say when they are out of date.** They stay on screen while the strategy changes,
  under a line that says so.
- **The strategy on screen survives a reload.** It is kept in the browser
  (`algoSandbox.draft.v1`) and compared with its saved copy when the page opens.
- **A trade's chart draws what the rules used.** `trade_chart.py` sends each indicator with the
  pane it belongs to, and the fixed numbers it is compared with (RSI above 65) as lines.
- **Page and server cannot drift apart unnoticed.** `test_sandbox_page_answers.py` compares real
  answers with `frontend/tests/fixtures/sandbox_answers.json`, which the page's tests use.

## Traps worth remembering

**A breakout level must leave the current candle out.** A close can never be above a high that
already contains it. Donchian and "today so far" are therefore shifted by one candle. The day's
first candle has nothing before it and gets its own high and low.

**Two threads use the same indicators.** The page draws a trade while a check fills the cache, and
the cache is emptied when it is full. So `compute` returns the value it holds in its hand, and never
looks into the cache a second time.

**An unknown value must never read as a signal.** Comparing with NaN is always false, so rules
are written as "is above", never as "is not below".

**A cross needs both candles.** Without the previous one, "crosses above" is just "is above". So a
level must be known one candle before it can be broken: the opening range has a value from the
candle that completes it, not from the next one. Before that, a breakout on the first possible
candle gave no signal, and on the downloaded data that is 367 of 1,264 days.

**The day's last candle fills on another day.** Overnight, that day can be a short special session,
on which nothing may open. Both the day of the decision and the day of the fill are checked.

**A range of minutes needs minutes.** The opening range is measured on the 1-minute candles. Taken
from the strategy's own candles, a 15-minute range on a 60-minute chart was the high of the first
hour, and one missing minute moved it along by a candle.

**A half must not know what comes after it.** The overfitting check runs each half by itself.
Sorting the trades of one long run by their entry day looks the same, until a trade is held across
the middle: its whole result, made with later prices, then helped to choose the first half's best.

**A setting usually appears twice.** EMA 10 is in the entry and in the exit. The overfitting
check changes both, or it would test a different idea.

**Nothing buys a contract that is being closed.** Before a test caught it, the replay bought the
expiring contract again right after the 15:15 close and sold it in the same instant, paying
costs for nothing.

## Tests

- `tests/strategy_sandbox/`: one file per module, plus `slow_simulator.py`, the replay written
  again minute by minute, which the fast one must match trade for trade.
- `frontend/tests/sandbox/`: the page, driven the way a person would, against a pretend server.
- `tests/dependencies/test_frontend_policy.py`: the sandbox page knows no address but
  `/api/sandbox/`, and the live page does not know that one.
