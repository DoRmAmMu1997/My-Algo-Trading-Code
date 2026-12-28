# ADR-0028: The strategy sandbox is a separate program

**Status:** Accepted
**Date:** 2026-12-28
**Deciders:** repository owner

## Context

The operator asked for a page to build strategies from indicators and backtest them at the
push of a button. Three facts shaped the answer:

1. **The dashboard exists only while the runner runs.** Most backtesting happens in the
   evening or at the weekend, when it does not.
2. **The runner is one process with about 30 strategy threads, trading real money.** Python
   runs one thread at a time, so a backtest in that process would delay live decisions. A
   page that starts work also needs POST requests, and the runner accepts exactly one
   ([0021](0021_dashboard_live_mode_toggle.md)).
3. **The existing backtests take minutes to hours**, because they rebuild every indicator at
   every candle. That copies the live workers' seven-day window exactly, and it is far too
   slow for trying ideas.

## Decision

### 1. `python algo.py sandbox` starts its own process, on its own port

It serves the Sandbox page of the same React app ([0027](0027_react_frontend_with_a_committed_build.md))
on `127.0.0.1:8788`. The package `strategy_sandbox/` imports no broker, no worker, no runner
module and no `.env` setting. A test holds the exact list of what it may import. The process
lowers its own priority, so a running bot gets the processor first.

### 2. A strategy is data, never code

The page sends a JSON document. `strategy_spec.py` turns it into checked, frozen objects or
refuses it with one sentence. There is no way to send Python, so the page cannot run any.

### 3. Indicators once, then jump from signal to signal

Every indicator is computed one time for the whole history. That is only honest if no value
can depend on a later candle, so **a test computes every indicator on a cut-off history and
requires identical values**. The replay then jumps from each entry to its exit. A five-year run
takes well under a second, with option prices too.

The price of speed is a second replay engine beside `signal_port_backtest_common.py`. A slow,
obvious simulator in the tests keeps it right: both must produce the same trades for 150
random strategies.

### 4. Fills follow the live bot, not the ideal

A decision fills at the next minute's open. A stop or target touched inside a minute fills at
the following minute's open, because the live bot polls prices and sends market orders. If one
minute touches both, the stop counts.

### 5. What is not known is said, not hidden

A trade without an option price keeps its index points, has no rupees, and is counted on
screen. When an index move takes a held strike outside the recorded range, its exit is
estimated, marked and counted. The overfitting check reports counts and ranks, never "safe".

The two halves of that check are two separate runs. A trade held across the middle is closed at the
end of the first half, so later prices cannot help to choose the setting that looks best there.

## Options considered

| Option | Verdict |
|---|---|
| **A separate process, same React app** | **Chosen.** Works at any time, and the trading process gains no code path. Cost: one more command to start. |
| Inside the runner | Rejected. Not available when it is wanted, competes with live strategies, and widens what the runner accepts. |
| Streamlit, as in the video that inspired this | Rejected by the operator: it should be a page of the existing frontend. |
| Reuse the replay harness as it is | Rejected. Minutes to hours per run. |
| Let the user type Python rules | Rejected. A web page that runs whatever it is sent is a risk even on one computer. |

## Consequences

- **The page leads with what is left after costs**, not with points or with the win rate. An idea
  that earns points and loses money is the most common result, and the easiest one to misread.

- **Results differ slightly from the other backtests.** The live workers see seven days of
  candles, and the sandbox uses all of them, so a long average has a different start. For a
  strategy that is meant to go live, the replay harness stays the reference.
- **The first option run takes about a minute.** It writes a cache of about 0.6 GB to
  `backtest_outputs/sandbox/`, which is rebuilt only when an option file changes.
- **Weekly NIFTY options only**, because that is the history the downloader can fetch
  ([0015](0015_rolling_relative_strike_expired_options.md)). BankNIFTY is tested on index points.
- **Nothing here reaches the bot.** Turning a sandbox strategy into a live one is still a
  reviewed code change.
