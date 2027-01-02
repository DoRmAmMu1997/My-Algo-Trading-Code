# ADR-0029: EMA Swing holds futures for days, on paper only, with its own swing book

**Status:** Accepted
**Date:** 2027-01-02
**Deciders:** repository owner

## Context

The operator asked for Sanket Thakkar's 15-minute swing strategy on index and share
futures. Every other strategy trades NIFTY or BankNIFTY options, and all but BTST are
flat by 15:15. Four things were new:

* **Trades last for days.** BTST keeps trades overnight too, but it always sells the
  next morning, so its overnight book drops a paper trade older than one trading day.
* **Futures.** The runner can find, price and order option contracts only.
* **Thirteen instruments**, ten of them shares, which the runner has never followed.
* **The runner stops at 15:15**, fifteen minutes before the market. Two of the day's
  twenty-five candles finish after that point or too close to it.

## Decision

### 1. The rule, as read from the sheet

| Item | Long (short is the mirror image) |
|---|---|
| Entry | EMA 8 crosses above EMA 9 on a closed candle, with 8 > 9 > 20 > 21 > 200, close above EMA 200 and RSI(14) above 60 |
| Hard stop | The lower Bollinger band (EMA 21, 1 deviation) of that candle, fixed for the trade |
| Trailing exit | The first closed candle where 8 > 9 > 20 > 21 > 200 no longer holds |
| Target | 6 times the distance from entry to stop |
| Re-entry | The next new crossover; one trade per instrument |
| Rollover | None: a contract is closed at 15:10 on its last day |

The sheet leaves some points open. The stop and target are watched on every poll, not
only at candle closes, because the sheet calls the stop "hard". A new trade uses the
nearest monthly future, or the next one on expiry day.

### 2. Levels from the index or share, money from the future

The signal, stop and target use the index or share price. That is the chart the rule was
written for, and the only price with five years of history. Fills and P&L use the future.
An entry is refused when the two are more than 5% apart, because then one of the prices
belongs to something else.

### 3. Paper only, without hurting the others

There is no order path for futures. The existing way to refuse live trading is a
configuration error, and **one strategy with a configuration error switches live trading
off for all of them**. So a worker can now declare `paper_only = True`. Startup and the
dashboard button then skip it with a clear message, and every other strategy is armed as
before.

### 4. A swing book of its own

`dependencies/swing_book.py` follows the same safety rules as BTST's overnight book: each
change is on disk before it is announced, the file is read completely or not at all, and
a damaged file is left alone and blocks new trades. It differs where swing trading does:
long or short, stop and target per trade, the last decided candle per instrument, and **no
age limit**. It accepts paper trades only.

Extending BTST's book was the alternative. That book feeds the audit that decides whether
the account may trade live, so it was left untouched.

### 5. The last two candles are decided the next morning

The candles that start at 15:00 and 15:15 are decided together at 09:15 on the next
trading day, at that morning's price. If the price is already past the stop, no trade is
opened. Keeping the runner alive until 15:30 would have delayed the end of day of every
other strategy. The backtest does the same, so its results include the cost.

"The next trading day" is taken from the runner's own NIFTY candles, not from the
calendar. On a holiday Dhan still answers with old prices, and no new candle appears.

### 6. Quiet shares cannot look like a broken feed

A feed that stays silent for 30 seconds makes the runner close every live position. A
share may well not trade for that long, so all of this worker's price subscriptions are
excluded from that check (`affects_feed_health=False`).

### 7. No new trades after an impossible overnight jump

A 1:1 bonus issue halves a share price overnight. Averages that mix both levels mean
nothing. An overnight jump above 20% anywhere in the loaded history blocks new trades in
that instrument and sends one alert.

### 8. Dhan's share history is already adjusted for bonuses

Checked on RELIANCE (October 2024) and HDFCBANK (August 2025): prices before the bonus are
halved already, so the backtest needs no correction table. The check in section 7 stays,
because nobody knows how soon after a bonus Dhan corrects its history.

## Consequences

* A gap over a night or a weekend can cost far more than the planned risk. In the
  backtest, 76 of 473 stopped trades were filled beyond their stop.
* The loss limit (Rs 1,30,000, from the sheet's "MTM" reserve) covers all instruments
  together and is checked only while the market is open. It cannot stop a gap.
* Dhan gets 13 more candle requests every 15 minutes, at most two per poll.
* Going live later needs an order path for futures, the carried legs in the account
  audit, and a decision on margin. None of that exists yet.

## Measured result

Over five years and 13 instruments, one lot each, the strategy lost Rs 3,69,796. The
three indexes made Rs 3,51,876 and the ten shares lost Rs 7,21,672. This is a
second reason to keep it on paper. See the [backtest README](../../backtest_files/README.md#ema-swing-futures).
