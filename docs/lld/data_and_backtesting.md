# LLD — Data extraction and backtesting

**Owns:** `data_extractors/` · `backtest_files/` · the
`fetch-data` and `backtest` commands in `algo.py`

---

## 1. Responsibility

Produce the historical 1-minute OHLC that strategies are validated against, and
run those strategies over it before they are given capital.

Neither of these touches money or a broker. That is why they live outside the
runner's safety machinery entirely.

---

## 2. Data extraction

```
 data_extractors/
   index_1m_5y_data_fetch_dhan_common.py     ← the shared engine
   nifty_1m_5y_data_fetch_dhan.py            ┐
   banknifty_1m_5y_data_fetch_dhan.py        ├ thin per-index wrappers
   finnifty_1m_5y_data_fetch_dhan.py         │
   sensex_1m_5y_data_fetch_dhan.py           │
   nse_stock_1m_5y_data_fetch_dhan.py        ┘   (NSE shares, `--symbols`)
```

One engine, three wrappers. The wrappers differ only in the instrument they
name; everything about paging, retry, epoch-unit handling and CSV writing lives
in the common module. All four are under mypy: the wrappers were renamed to
identifier names under [ADR-0014](../adr/0014_tiered_rename_of_spaced_filenames.md)
and joined the type gate in the same commit.

Output lands in `backtest_outputs/`, which is gitignored.

```bash
python algo.py fetch-data --index nifty --interval 5 --lookback 5y
```

Any flag beyond the selector passes straight through to the underlying script,
and each script still runs standalone.

### 2.1 Epoch-unit inference

The Dhan intraday response has been observed with different epoch units.
`_infer_epoch_unit` / `_validate_single_epoch_unit` (in the master, mirrored in
the extractor engine) infer the unit and then **assert it is consistent across
the response** — a frame with mixed units would otherwise produce candles
decades apart with no obvious symptom.

### 2.2 Expired options

```
 data_extractors/
   expired_options_fetch_dhan_common.py     ← the engine
   expiry_calendar.py                       ← pure expiry derivation
   nifty_expired_options_fetch_dhan.py      ← thin wrapper
```

```bash
python algo.py fetch-expired-options --index nifty --dry-run
python algo.py fetch-expired-options --index nifty --lookback 5y --verify-expiries
```

Real expired NIFTY option bars — OHLC **plus volume, open interest, implied
volatility, the actual strike and the spot** — via `POST /v2/charts/rollingoption`
(`dhanhq.expired_options_data`). Five years, minute resolution. Output is one CSV
per `(strike label, option type)` under
`backtest_outputs/expired_options/nifty/`, alongside a
`_weekly_expiry_calendar.csv` and a `_manifest.json`.

Three properties worth knowing before using it, all covered by
[ADR-0015](../adr/0015_rolling_relative_strike_expired_options.md):

- **Strikes are relative, not contracts, and re-pick every bar.** Measured: the
  `ATM` call switched strike 69 times in one session, and a four-session `ATM`
  file held 13 distinct contracts. Re-key on `strike_price` and `expiry_date` to
  rebuild a fixed contract; never treat `strike_label` as an instrument.
- **The tail of a range is dropped.** Sessions after the last expiry inside the
  window cannot be labelled, so a backfill ending today loses the current
  part-week. The run warns about it; extend `--end-date` past the next expiry.
- **A session is usually 375 bars, but not always** — 20-Jan-2025 has a 15:30
  print as well, giving 376, and the six Diwali/special sessions run 60–107.
  Do not assume the last bar is 15:29.
- **Volume is unreliable on expiry-day afternoons.** 26 bars in 19.4M carried a
  corrupt negative volume, every one on an expiry day and most at 14:15; they
  are blanked to `NA`. OHLC, OI, IV and spot on those bars are fine.
- **±10 strikes is a ±500-point band.** A contract that drifts further from spot
  stops appearing. Silence is missing data, not a worthless option.
- **`expiryCode` is 1-based here** (1 = near), unlike the annexure's table for
  `/charts/historical`. A zero is rejected as a missing field.

The download is resumable per chunk: `_manifest.json` records each series' byte
length, and a restart trims any chunk a crash left half-written before carrying
on. Pacing goes through the shared `RollingWindowRateLimiter`.

---

## 3. Backtesting

```
 backtest_files/
   renko_strategy_backtest.py
   ema_trend_strategy_backtest.py
   heikin_ashi_futures_5y_backtest.py
   cpr_strategy_backtest.py
   renko_live_replay_backtest.py              (Renko as the live worker trades it, with option prices)
   signal_port_backtest_common.py             (candle replay shared by the 14 ATM strategies and Renko)
   hedged_option_selling_backtest_common.py   (the same for the two hedged sellers)
   short_straddle_vwap_backtest.py            (the unhedged straddle; the only one that needs option volume)
   ema_swing_futures_backtest.py              (futures held for days; models their premium over the index or share)
   expired_option_book.py                     (prices one exact contract from the option history)
   cpr_algo4_backtest.py        (plain replay of the live engine, spot points -- see cpr_algo4.md)
   cpr_ai_trend_day_backtest.py (CPR AI's Trend-Day Rider gate, priced on expired-option premiums -- see cpr_codex_ai_agent.md)
   profit_shooter_backtest.py
   subhamoy_strategies/
     goldmine_strategy_backtest.py
     money_machine_strategy_backtest.py
     subhamoy_backtest_common.py
```

The full file list, the data each script needs and **the measured results** are in
[`backtest_files/README.md`](../../backtest_files/README.md). The older scripts are built on
[`backtesting.py`](https://pypi.org/project/backtesting/); the newer ones replay the live
engine candle by candle. Both run against the CSVs from §2:

```bash
python algo.py backtest --strategy renko --data "backtest_outputs/nifty_renko_futures_5y_1min_data.csv"
```

To try an idea that is not a strategy yet, use [the strategy sandbox](strategy_sandbox.md)
(`python algo.py sandbox`) instead of writing a script.

Renko has one of each kind, and they answer different questions:

| `--strategy` | Trades | Bricks | Use it for |
|---|---|---|---|
| `renko` | the index, like a future | one chain over the whole file | comparing rule changes in index points |
| `renko-live` | the ATM option, with slippage and charges | rebuilt every morning from the last 40 days, like the worker | what the worker would have earned |

These are explicitly **reference material**. They are excluded from Ruff's
default treatment (`E402` is allowed — they keep the deliberate
`sys.path`-before-import pattern), excluded from Bandit, and excluded from
coverage. They are kept because they record how a strategy was evaluated, not
because they are part of the runtime.

---

## 4. The shared-candle invariant

The single most important property linking these three phases:

> **Backtests, the REST producer, and the websocket producer must all be looking
> at the same candles.**

That is why the websocket producer trues its tick-built bars up against official
REST candles once per minute, with official always winning (see
[`market_data.md`](market_data.md) §3.2). Without it, live bars would slowly
drift away from the bars every backtest result was computed on, and no
individual test would fail.

Both phases also share the "candles are labelled by their START time" convention
and the completed-candle rule.

---

## 5. Typical workflow

```
1. python algo.py fetch-data --index nifty          → CSV in backtest_outputs/
2. python algo.py backtest --strategy renko --data "…csv"
3. python algo.py run                                → paper by default
4. <PREFIX>_LIVE_TRADING=true + LIVE_TRADING_ENABLED=true → live, one strategy at a time
```

Step 3 should run for at least one full session before step 4 for any strategy
whose size or logic changed.

---

## 6. Testing

`tests/data_extractors/test_index_fetch_construction.py` covers the shared
engine's construction and request-building. Its module path anchor points back
at the **source** `data_extractors/` folder.

`test_expired_options_fetch.py` and `test_expiry_calendar.py` cover the
expired-options engine and its calendar. Neither touches the network — the
DhanHQ client is a `SimpleNamespace` duck. The cases that earn their keep encode
what the API taught us: `expiryCode` being 1-based, a `str` vs `dict` `remarks`
meaning two completely different things, the parallel-array response shape, the
holiday roll-back, and the 01-Sep-2025 Thursday→Tuesday change.

`tests/backtest_files/` covers the shared replay harnesses, the option pricing and
the costs. The older `backtesting.py` scripts have no tests of their own;
`compileall` is their only gate.

---

## 7. Limitations

- **No survivorship or corporate-action handling.** Index data, so not usually a
  concern, but it is not modelled.
- **Backtests do not model the spread gate, sizing rejections, or partial fills.**
  The replay backtests charge a flat 0.5% slippage per side instead.
  A backtest is an idea filter, not a P&L forecast. The paper-trading phase is
  what exercises the execution path.
- **No volume** in the *index* source data, so volume-derived indicators are
  proxies there — the same limitation the live feed has. The expired-options
  data of §2.2 does carry real volume, OI and IV; it is the one dataset here
  that does not need the proxy.
- **The expired-options set has no bid/ask** either, so spread and slippage
  still cannot be modelled from it, and its ±500-point strike band means a
  drifted contract goes missing rather than reading as worthless (§2.2).
