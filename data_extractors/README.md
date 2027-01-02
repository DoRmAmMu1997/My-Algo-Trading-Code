# Data extractors

These scripts download market history from DhanHQ for the backtests. There are two kinds:

- **Index and share candles:** 1-minute open/high/low/close for NIFTY, BANKNIFTY, FINNIFTY, SENSEX or NSE shares, up to five years back.
- **Expired options:** 1-minute history of NIFTY weekly options that have already expired, with premium, volume, open interest and implied volatility.

# Files in this folder

| File | What it does |
|---|---|
| `nifty_1m_5y_data_fetch_dhan.py` | NIFTY index candles (security id 13) |
| `banknifty_1m_5y_data_fetch_dhan.py` | BANKNIFTY index candles (security id 25) |
| `finnifty_1m_5y_data_fetch_dhan.py` | FINNIFTY index candles (security id 27) |
| `sensex_1m_5y_data_fetch_dhan.py` | SENSEX index candles (security id 51, a BSE index) |
| `nse_stock_1m_5y_data_fetch_dhan.py` | Candles of NSE shares; finds their ids in Dhan's instrument list |
| `index_1m_5y_data_fetch_dhan_common.py` | Shared code for the five scripts above; not run directly |
| `nifty_expired_options_fetch_dhan.py` | Expired NIFTY weekly options |
| `expired_options_fetch_dhan_common.py` | Shared code for expired options; not run directly |
| `expiry_calendar.py` | Works out weekly option expiries and monthly futures expiries, because Dhan does not return them |

# Credentials

Set `DHAN_ACCESS_TOKEN` in `dependencies/.env`. The runner and extractors derive the client code from the token's `dhanClientId` claim; `DHAN_CLIENT_CODE` remains available as an override. `python algo.py setup-token` needs the client code only for the first token; later runs read it from the old one. The older name `DHAN_TOKEN_ID` still works as a token fallback.

The client id may also be passed with `--client-id`. The token has no flag on purpose: anything typed on the command line ends up in the shell history.

# Index candles

```
python algo.py fetch-data --index nifty
```

The defaults fetch five years. Change them with `--lookback`, `--start-date`, `--end-date`, `--interval`, `--output` or `--chunk-days`; `--help` lists everything. Each script also runs on its own, for example `python data_extractors/nifty_1m_5y_data_fetch_dhan.py`.

**Where it goes:** `backtest_outputs/<index>_renko_futures_5y_1min_data.csv`, the file the backtests read by default. SENSEX and shares go to `backtest_outputs/<name>_5y_1min_data.csv`.

**Shares:** `python algo.py fetch-data --index stocks` fetches the ten that EMA Swing follows, one after another. Pick others with `--symbols RELIANCE,TCS`.

**If it stops halfway,** run the same command again. A five-year pull is around 21 requests over about ten minutes; every finished chunk is saved, and progress is kept in `<output>.manifest.json`. It continues only if the start date, interval, chunk size, security id and segment are the same as before. Otherwise it starts over, because progress from a different run would leave gaps. `--no-resume` ignores saved progress and replaces the file in one step at the end.

# Expired options

```
python algo.py fetch-expired-options --index nifty --lookback 5y --dry-run
python algo.py fetch-expired-options --index nifty --lookback 5y --verify-expiries
```

Run the `--dry-run` line first: it prints the plan and downloads nothing. Dhan allows only two days per request, so five years takes about 40,000 requests. The download continues where it stopped, like the index one.

**Where it goes:** `backtest_outputs/expired_options/nifty/`, one CSV per strike and side. Use `--output-dir` for another folder. Some backtests also need next week's options (`--expiry-code 2`); the [backtest README](../backtest_files/README.md#data-you-need-first) lists which.

**Before you use the files:**
- **Strikes are relative.** `ATM+1` means "one strike above the index at that minute", so the actual contract changes during the day. To follow one contract, match on `strike_price` and `expiry_date`.
- **The band is limited.** With the default of 10 strikes each side, a contract more than about 500 points from the index disappears from the files. That means missing data, not a worthless option.
- **The last part-week is dropped** when the range ends before the next expiry, because those days cannot be labelled yet.

The reasons are in [ADR-0015](../docs/adr/0015_rolling_relative_strike_expired_options.md), and more detail is in [`docs/lld/data_and_backtesting.md`](../docs/lld/data_and_backtesting.md).
