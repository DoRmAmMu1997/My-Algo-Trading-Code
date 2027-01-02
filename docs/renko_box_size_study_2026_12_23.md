# Renko (`renko_strategy_logic_9_21.py`) Brick-Size Study — 1-Year & 5-Year Backtest

**Date:** 2026-12-23  
**Strategy:** `Renko` ([renko_strategy_logic_9_21.py](../signal_generators/renko_strategy_logic_9_21.py))  
**Data source:** NIFTY 50 spot 1-minute OHLC (`2022-01-03 → 2026-12-17`, 1,221 trading days)  
**Follow-up note:** Updated defaults on `feat/renko-30pt-orb-no-reentry` apply `box_size = 30.0`, `allow_pullback_reentries = False`, `EMA9/EMA21` crossover alignment, and optional `RENKO_USE_ORB_FILTER` / `RENKO_ORB_MINUTES` (default `false` / `15`).

---

## 1. Market dynamics & lot-size considerations

| Year | Trading Days | Median NIFTY Spot | Median 1m `ATR(21)` | `12.5` pts as % of Spot | `30.0` pts as % of Spot | `35.0` pts as % of Spot |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 247 | 17,329.7 | 7.19 | 0.072% | 0.173% | 0.202% |
| 2023 | 245 | 19,009.2 | 5.65 | 0.066% | 0.158% | 0.184% |
| 2024 | 245 | 23,684.7 | 8.94 | 0.053% | 0.127% | 0.148% |
| 2025 | 248 | 24,802.9 | 7.94 | 0.050% | 0.121% | 0.141% |
| 2026 *(to Dec 17)* | 236 | 24,128.4 | 9.29 | 0.052% | 0.124% | 0.145% |

- Between 2022 and 2025–2026, NIFTY rose ~40%, shrinking `12.5` pts from **0.072%** of spot to **~0.050%** of spot.
- **Lot-size normalization:** Historical NIFTY option lot sizes changed across 2022–2026 (current lot size is `65`). Index-point metrics are lot-size independent; `OptNet~` / `OptDD~` normalize every year to 1 lot = `65` qty using `(index_pts × 0.5 delta × 65) − ₹80/trade` (excludes theta, gamma, spread, and slippage).

---

## 2. 1-Year Brick-Size Comparison (`2025-12-17 → 2026-12-17`, 246 days)

| Config | Trades | Tr/Day | Win% | Gross Pts | Avg Pts | PF | Max DD (Pts) | OptNet~ (₹) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 12.5 (old) | 1,447 | 5.88 | 45.6% | +4,233.3 | +2.93 | 1.17 | −907.6 | +21,821 |
| Fixed 15.0 | 1,122 | 4.56 | 46.3% | +3,195.0 | +2.85 | 1.15 | −887.2 | +14,078 |
| Fixed 20.0 | 751 | 3.05 | 44.2% | +1,307.4 | +1.74 | 1.07 | −943.1 | −17,591 |
| Fixed 25.0 | 539 | 2.19 | 41.6% | +256.3 | +0.48 | 1.01 | −2,252.2 | −34,789 |
| **Fixed 30.0** | 409 | 1.66 | 47.9% | +2,772.1 | +6.78 | **1.21** | −1,083.0 | **+57,373** |
| Fixed 35.0 | 337 | 1.37 | — | +2,571.9 | +7.63 | **1.21** | — | **+56,627** |
| Fixed 40.0 | 298 | 1.21 | 47.7% | +1,771.7 | +5.95 | 1.16 | −1,934.0 | +33,740 |
| Daily `ATR(21)` *(med 9.16)* | 2,736 | 11.12 | 43.9% | +3,319.0 | +1.21 | 1.10 | −943.2 | −111,011 |

---

## 3. 5-Year Comparison (`2022–2026`, 1,221 days)

| Config | Trades | Tr/Day | Win% | Gross Pts | PF | Max DD (Pts) | OptNet~ (₹) | OptDD~ (₹) | Win Yrs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `12.5`, pullback ON | 6,125 | 5.02 | 45.6% | +14,325.8 | 1.14 | −1,058.3 | −24,410 | −99,102 | 2/5 |
| `12.5`, fresh only (`no-re`) | 6,007 | 4.92 | — | +14,614 | 1.15 | — | −5,605 | −87,008 | 2/5 |
| `12.5`, fresh only + ORB 15m | 3,937 | 3.22 | — | — | 1.15 | — | −7,637 | −119,328 | 2/5 |
| `30.0`, pullback ON | 1,772 | 1.45 | 48.7% | +11,813.1 | 1.22 | −1,884.7 | +242,167 | −81,093 | 4/5 |
| `30.0`, fresh only (`no-re`) | 1,741 | 1.43 | 49.1% | +11,973.5 | 1.23 | −1,779.2 | +249,860 | −77,721 | 4/5 |
| **`30.0`, fresh only + ORB 15m** | **1,254** | **1.03** | — | — | **1.31** | — | **+261,727** | **−43,168** | **5/5** |
| `0.12%` prev close, fresh only | 2,130 | 1.74 | — | — | 1.21 | — | +236,857 | −42,459 | **5/5** |
| `0.12%` prev close + ORB 15m | 1,528 | 1.25 | — | — | 1.28 | — | +241,175 | −36,558 | **5/5** |

Year-by-year `OptNet~` (₹) for **`30.0` + fresh only + ORB `09:15–09:30`**:
- 2022: `+₹32,499` | 2023: `+₹49,187` | 2024: `+₹77,234` | 2025: `+₹16,893` | 2026: `+₹85,913`

*(Note on `RENKO_MAX_LOSS`: a `30.0`-pt brick creates a `60`-pt 2-brick initial stop, ~`₹1,950–₹2,200` on 1 ATM lot. Operators enabling `box_size = 30.0` should review their per-strategy `.env` `RENKO_MAX_LOSS` budget accordingly; `config.py`'s default is left unchanged here.)*

---

## 4. What the live worker earns with these rules

Sections 1-3 use one chain of bricks over all years. The runner starts a new process every day, so the same
rules were replayed the way it works: a fresh window of candles each morning, a decision after every finished
minute, the ₹5,500 daily loss limit and the 15:15 square-off. One lot of 65, 2021-12-15 to 2026-12-23, with
0.5% slippage per side, brokerage and taxes. On ten random days the real `RenkoStrategyWorker` made exactly
the trades of this backtest.

| Setup | Days it never had 60 bricks | Trades | Spot points | Net with option prices (₹) | PF |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Old rules: `12.5`, pullback ON, 7 days of candles | 0% | 7,564 | +2,435 | −11,21,619 | 0.78 |
| `30.0`, fresh only, 7 days of candles | 63% | 865 | +1,676 | −2,76,533 | 0.77 |
| **`30.0`, fresh only, 40 days of candles (live)** | **0%** | **1,966** | **+10,859** | **−1,25,797** | **0.95** |
| Same + ORB 15m | 0% | 1,264 | +8,803 | −1,29,254 | 0.91 |

The `30.0` rows were run again on 2 January 2027 with the 0.15% sales tax (STT) in force since April 2026 and with
option prices for 9-23 December 2026, which were missing before. The row of the old rules still uses 0.1%; the
correct rate would cost it roughly ₹28,000 more.

- The option is the ATM contract of the *current* week. The runner buys the *next* week's, for which complete
  prices were not available, so read the rupees as an indication. They include the time decay and the slippage
  that `OptNet~` leaves out.
- The wider brick is a large improvement on every measure, but the strategy has not made money at real option
  prices. Keep it on paper until it does.
- With enough candles, bricks from 25 to 40 points all did clearly better than 12.5 in spot points, so 30 is not
  a single lucky value.
- The replay reads Dhan's official candles. The live feed builds a minute from ticks first and corrects it a few
  seconds later, so the worker waits for the corrected candle (at most 15 seconds). A one-year simulation without
  that wait had 16 to 50 bricks that vanished again and 5 to 15 extra trades on top of 486.

Repeat it with `python algo.py backtest --strategy renko-live --start 2021-12-15 --options-dir
backtest_outputs/expired_options/nifty`, plus `--orb-minutes 15` or `--history-days 7`. The old rules were run with
the same script on the strategy file as it was before this change. The results by year are in the
[backtest README](../backtest_files/README.md#renko-30-point-bricks).
