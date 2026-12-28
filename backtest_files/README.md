# Backtest files

Each script here replays one strategy over past market data and reports how it would have done. The rules come from [`signal_generators/`](../signal_generators/README.md), so a backtest and the live worker use the same logic.

- [Results](#results): what we measured, and what it does not tell you
- [How to run a backtest](#how-to-run-a-backtest)
- [Files in this folder](#files-in-this-folder)

> Backtest results are not future returns, and nothing here is investment advice. Fills, spreads and rejections are simplified (see [What these numbers leave out](#what-these-numbers-leave-out)).

# Results

Runs from 6-11 December 2026 on NIFTY data from November 2021 to early December 2026, unless a table says otherwise. The strategy rules have not changed since then. **PF** is the profit factor: money won divided by money lost, so below 1.00 means a loss.

**In short:**
- **All 16 strategies that buy ATM options lost money after costs**, and would have lost even without brokerage and taxes. Six of them did gain index points. An ATM option captures only part of an index move and loses value with time, and every trade pays slippage.
- **Renko lost a little** (PF 0.96) with its new 30-point bricks, measured with a nearer option than the bot buys. Keep it on paper.
- **Both hedged option sellers lost a little** (PF 0.93).
- **The unhedged Short Straddle lost ₹6,96,843 after costs** (PF 0.70). It earned ₹4,59,628 before them, but brokerage and taxes alone (₹5,33,699) were more than that. Keep it on paper.
- **BTST and the Trend-Day Rider made money in every year tested**, but both were weakest in 2025 and 2026.
- **CPR Algo 1 made money on a futures-style test.** That test does not price options, which is what the live worker buys.

## Strategies that buy ATM options

One lot (65), buying the ATM option of the second-nearest weekly expiry like the live workers. P&L is in rupees after 0.5% slippage per side, ₹20 per order and statutory charges. "Spot points" is the same trades measured on the index, before any costs.

| Strategy | `--strategy` | Trades | Spot points | Spot PF | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|---|---|
| Supertrend | `supertrend-port` | 1,352 | +8,253 | 1.25 | −₹1,89,291 | 34.0% | 0.86 | ₹2,48,898 |
| ML Ensemble | `ml-ensemble` | 1,257 | −2,658 | 0.96 | −₹4,39,308 | 39.5% | 0.79 | ₹5,03,819 |
| Opening Range Breakout | `opening-range-breakout` | 1,285 | +3,018 | 1.05 | −₹4,77,718 | 41.6% | 0.78 | ₹4,79,643 |
| Opening Strike PCR/VWAP/ATR | `opening-strike-pcr` | 1,041 | +4,573 | 1.20 | −₹2,19,279 | 36.7% | 0.78 | ₹2,24,432 |
| Keltner Squeeze | `keltner-squeeze` | 948 | +2,454 | 1.09 | −₹2,51,808 | 38.5% | 0.77 | ₹2,92,390 |
| Volatility Breakout | `volatility-breakout` | 1,266 | −2,070 | 0.97 | −₹5,48,164 | 40.2% | 0.75 | ₹5,77,123 |
| SMA Crossover | `sma-crossover` | 2,537 | +5,206 | 1.11 | −₹5,22,862 | 29.7% | 0.73 | ₹5,58,736 |
| Bollinger Bands | `bollinger-bands` | 2,206 | −7,538 | 0.89 | −₹6,24,774 | 52.1% | 0.72 | ₹6,42,368 |
| Parabolic SAR | `parabolic-sar` | 2,795 | +214 | 1.00 | −₹5,74,162 | 29.8% | 0.70 | ₹5,86,025 |
| RSI Divergence | `rsi-divergence` | 899 | −2,403 | 0.93 | −₹3,55,150 | 39.0% | 0.70 | ₹3,92,842 |
| Stochastic | `stochastic-oscillator` | 886 | −574 | 0.98 | −₹3,29,792 | 40.7% | 0.70 | ₹3,55,131 |
| Multi-Timeframe | `multi-timeframe` | 1,011 | −2,992 | 0.92 | −₹4,53,460 | 39.1% | 0.68 | ₹4,86,830 |
| CPR Algo 3 | `cpr-algo3` | 2,244 | −2,096 | 0.96 | −₹5,98,118 | 52.3% | 0.66 | ₹6,20,934 |
| Regime Adaptive | `regime-adaptive` | 3,822 | −1,855 | 0.98 | −₹11,60,811 | 42.5% | 0.65 | ₹11,85,275 |
| RSI Reversal | `rsi-reversal` | 1,316 | −9,854 | 0.74 | −₹5,17,265 | 45.3% | 0.58 | ₹5,20,672 |
| Mean Reversion Z-Score | `mean-reversion-zscore` | 3,054 | −12,082 | 0.81 | −₹9,14,835 | 50.4% | 0.56 | ₹9,17,172 |

The daily loss limit was ₹5,500 for Opening Strike and CPR Algo 3, and ₹18,000 for the rest. A few trades had no option price (at most 63 per strategy); they count in spot points but not in rupees.

## Renko (30-point bricks)

Run on 24 December 2026 for 15 December 2021 to 23 December 2026: one lot (65), the same costs as above, and Renko's own daily loss limit of ₹5,500. It replays the live worker: 40 days of candles, finished minutes only. The optional midday window (`RENKO_NO_TRADE_*`, empty by default) is not included.

**These rows use the current week's ATM option.** The bot buys the second-nearest expiry, for which complete prices were not available. The current-week option loses value faster, so do not compare the rupees directly with the table above.

| Settings of `--strategy renko-live` | Trades | Spot points | Spot PF | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|---|
| Live defaults | 1,967 | +10,715 | 1.19 | −₹1,00,075 | 34.6% | 0.96 | ₹2,60,736 |
| With the opening-range filter: `--orb-minutes 15` | 1,264 | +8,775 | 1.25 | −₹1,14,578 | 36.1% | 0.92 | ₹1,82,695 |

Renko has gained index points in every year so far, but slippage and charges of about ₹130 per trade turn that into a loss. Of these trades, 25 and 13 had no option price; they count in spot points only. To repeat a run, add `--start 2021-12-15 --options-dir backtest_outputs/expired_options/nifty`. How the brick size was chosen is in the [brick-size study](../docs/renko_box_size_study_2026_12_23.md).

## Strategies that sell a hedged option

One lot (65), current weekly expiry: sell the option nearest ₹160 and buy one near ₹10 as the hedge. Same costs as above, with a daily loss limit of ₹5,500.

| Strategy | `--strategy` | Trades | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|
| Supertrend Bullish (sells puts) | `supertrend-bullish` | 1,969 | −₹1,26,018 | 39.3% | 0.93 | ₹2,08,607 |
| Donchian Bearish (sells calls) | `donchian-bearish` | 1,875 | −₹1,44,028 | 38.3% | 0.93 | ₹1,74,032 |

## Short Straddle VWAP

Run on 24 December 2026 for 15 November 2021 to 8 December 2026 (1,248 sessions): one lot (65) of the current week's ATM call and put, both sold without a hedge, with the live daily loss limit of ₹5,000. Same costs as above, but each trade is four orders instead of two. Rules: [ADR-0026](../docs/adr/0026_unhedged_short_straddle.md).

| `--strategy short-straddle-vwap` | Trades | Before costs | Slippage | Brokerage and taxes | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|---|---|
| All days | 4,428 | +₹4,59,628 | ₹6,22,770 | ₹5,33,699 | −₹6,96,843 | 28.6% | 0.70 | ₹7,04,488 |
| Expiry days only | 899 | | | | +₹43,529 | 35.3% | 1.07 | ₹45,068 |
| All other days | 3,529 | | | | −₹7,40,372 | 26.9% | 0.57 | ₹7,46,539 |

- **The rule has a small edge, and trading costs are larger than it.** A trade earns ₹104 on average before costs and costs about ₹261. Even with perfect fills (no slippage), brokerage and taxes alone would turn the total into a loss of about ₹74,000.
- **Re-entries do the damage.** The 3,226 trades closed by the VWAP signal lost ₹18,99,969. The 1,123 trades that lasted until 15:15 made ₹13,62,823.
- **The loss limit was reached on 83 days, and it is not a hard floor.** The worst day lost ₹12,527 after costs.
- Expiry days came out slightly ahead, but by little, and two of the six calendar years were negative.

## BTST (buy today, sell tomorrow)

One lot (65) of the weekly option nearest ₹62.50, bought on a 1.5x breakout and sold at 09:25 the next trading day. Same costs as above. Rules: [ADR-0024](../docs/adr/0024_btst_overnight_book_and_audit_excusal.md).

| Settings | Trades | Net P&L | Win rate | PF | Max drawdown | Monte Carlo drawdown (95th percentile) |
|---|---|---|---|---|---|---|
| Live defaults: 45% stop, last entry 15:15 | 905 | ₹3,30,296 | 40.2% | 1.25 | ₹66,863 | ₹1,12,379 |
| Script defaults (the source video's rules): 50% stop, last entry 15:29 | 909 | ₹2,78,721 | 40.9% | 1.20 | ₹69,870 | ₹1,24,641 |

"Monte Carlo drawdown" shuffles the trades 10,000 times: 95% of the shuffles had a smaller drawdown than this.

<details>
<summary>How the stop-loss level changes the result (905 trades each, last entry 15:15)</summary>

| Stop below the fill | Net P&L | Win rate | PF | Max drawdown | Monte Carlo drawdown (95th percentile) |
|---|---|---|---|---|---|
| 10% | −₹78,891 | 10.6% | 0.87 | ₹1,38,384 | ₹1,59,737 |
| 20% | −₹980 | 22.0% | 1.00 | ₹87,883 | ₹1,54,944 |
| 30% | ₹1,78,482 | 31.6% | 1.16 | ₹62,150 | ₹1,19,542 |
| 35% | ₹2,37,089 | 35.1% | 1.19 | ₹75,212 | ₹1,17,565 |
| 40% | ₹2,98,765 | 38.3% | 1.24 | ₹65,826 | ₹1,10,573 |
| **45% (live default)** | ₹3,30,296 | 40.2% | 1.25 | ₹66,863 | ₹1,12,379 |
| 50% | ₹2,77,310 | 41.0% | 1.20 | ₹68,712 | ₹1,27,076 |
| 55% | ₹2,80,880 | 42.1% | 1.20 | ₹61,519 | ₹1,28,291 |
| 60% | ₹3,01,223 | 43.1% | 1.21 | ₹66,025 | ₹1,28,482 |
| 65% | ₹2,95,404 | 43.3% | 1.21 | ₹71,083 | ₹1,32,311 |
| 70% | ₹2,83,065 | 43.4% | 1.19 | ₹71,392 | ₹1,36,640 |
| 80% | ₹2,67,394 | 43.4% | 1.18 | ₹76,264 | ₹1,42,247 |
| 90% | ₹2,60,088 | 43.4% | 1.18 | ₹78,563 | ₹1,43,957 |
| none | ₹2,62,260 | 43.4% | 1.18 | ₹78,239 | ₹1,44,079 |

Between 40% and 65% the results are close together, so 45% is a point inside a flat area rather than a precise optimum.

</details>

## CPR Algo 1 and Algo 2 (futures-style)

Trades the index itself as if it were a future: ₹6,00,000 capital, three lots (195), ₹80 brokerage per trade, and an ₹18,000 daily loss limit. Buying and holding NIFTY over the same period returned 44.3%.

| Run | Trades | Total return | Per year | Win rate | PF | Sharpe | Max drawdown |
|---|---|---|---|---|---|---|---|
| Algo 1: trend days (`--algorithms algo1`) | 1,061 | +117.6% | +16.9% | 51.4% | 1.20 | 0.85 | −24.5% |
| Algo 2 and RSI divergence: sideways days (`--algorithms algo2`) | 290 | −36.8% | −8.8% | 31.7% | 0.84 | −0.60 | −51.1% |

## Strategies measured in points

These figures were recorded when each strategy was built, in September 2026, on the five years up to then. The output files were not kept.

| Strategy | `--strategy` | Trades | Result | Win rate | PF | Max drawdown | Source |
|---|---|---|---|---|---|---|---|
| CPR Algo 4, TARGET exits (default) | `cpr-algo4` | 1,869 | +492 spot points, before option costs | 44.9% | 1.05 | 294 | [PR #185](https://github.com/DoRmAmMu1997/My-Algo-Trading-Code/pull/185) |
| CPR Algo 4, TRAIL exits | `cpr-algo4` | 1,783 | +1,642 spot points, before option costs | 27.1% | 1.14 | 424 | [PR #185](https://github.com/DoRmAmMu1997/My-Algo-Trading-Code/pull/185) |
| CPR AI's Trend-Day Rider, selling (live) | `cpr-ai-trend-day` | 264 | +9.6 premium points per trade | 58.0% | 1.69 | 300 | [PR #187](https://github.com/DoRmAmMu1997/My-Algo-Trading-Code/pull/187), [ADR-0019](../docs/adr/0019_cpr_ai_trend_day_rider.md) |
| CPR AI's Trend-Day Rider, buying instead | `cpr-ai-trend-day` | 264 | +5.1 premium points per trade | 40.9% | 1.27 | 687 | [PR #187](https://github.com/DoRmAmMu1997/My-Algo-Trading-Code/pull/187) |

The Trend-Day Rider rows use real weekly option premiums with a 2-point cost per trade. They assume Codex accepts every candidate and leave out the daily loss limit: with the default `CPR_AI_MAX_LOSS` of ₹5,500, the profit factor falls from 1.69 to 1.56.

## Profit and loss by year

Net P&L for one lot, in thousands of rupees (+84 means a profit of about ₹84,000).

| Strategy | 2021 (Nov-Dec) | 2022 | 2023 | 2024 | 2025 | 2026 (to early Dec) |
|---|---|---|---|---|---|---|
| Supertrend | −1 | +7 | −73 | −30 | −84 | −7 |
| ML Ensemble | +1 | −37 | −55 | −138 | −115 | −95 |
| Opening Range Breakout | −30 | −86 | +23 | −101 | −154 | −129 |
| Opening Strike PCR/VWAP/ATR | −3 | −82 | −44 | −23 | −16 | −51 |
| Keltner Squeeze | −9 | −17 | −44 | −76 | −53 | −53 |
| Volatility Breakout | −15 | −31 | −140 | −177 | −144 | −41 |
| SMA Crossover | −1 | −93 | −111 | −122 | −152 | −45 |
| Bollinger Bands | −37 | −167 | −94 | −126 | −116 | −86 |
| Parabolic SAR | +2 | −134 | −97 | −89 | −154 | −102 |
| RSI Divergence | −17 | +21 | −77 | −109 | −117 | −57 |
| Stochastic | −19 | −63 | −40 | −112 | −54 | −43 |
| Multi-Timeframe | −6 | −118 | −104 | −57 | −132 | −37 |
| CPR Algo 3 | −27 | −163 | −96 | −163 | −89 | −60 |
| Regime Adaptive | −28 | −148 | −164 | −257 | −270 | −295 |
| RSI Reversal | −20 | −106 | −89 | −144 | −87 | −71 |
| Mean Reversion Z-Score | −31 | −250 | −92 | −183 | −169 | −189 |
| Renko (current-week option; from 15 Dec 2021 to 23 Dec 2026) | +16 | +4 | +46 | −10 | −120 | −35 |
| Renko with the opening-range filter (same) | −1 | −7 | +1 | +22 | −100 | −30 |
| Supertrend Bullish (sells puts) | +8 | +24 | −75 | −8 | −41 | −33 |
| Donchian Bearish (sells calls) | +23 | −56 | −45 | −12 | −24 | −30 |
| Short Straddle VWAP (unhedged) | +4 | −151 | −123 | −136 | −118 | −173 |
| BTST (live settings) | +50 | +118 | +59 | +84 | +13 | +7 |

## Not measured over five years

| Strategy | Status |
|---|---|
| EMA Trend | Only a three-month sample (Sep-Dec 2026, futures-style): 816 trades, +13.0% return, PF 1.08, max drawdown −16.2%. Too short to judge the strategy. |
| Heikin Ashi, Profit Shooter, Goldmine, Money Machine | A backtest script exists, but no result is on record. |
| Long Strangle, Delta-0.2 | No backtest script yet. |
| SL Hunting AI Agent | No backtest: a model makes the decisions. Its trade journal is the record. |

## What these numbers leave out

- **Bid/ask spread and liquidity.** The history has no quotes, so slippage is a flat 0.5% per side.
- **Broker behaviour:** rejections, partial fills and delays.
- **Changing lot sizes and charges.** Today's lot of 65 and today's charges are applied to every year, so the years can be compared.
- **Far strikes.** Dhan's option history covers a limited band around the ATM strike. A strike that drifts outside it has no price.

Live results are in the [results spreadsheet](https://docs.google.com/spreadsheets/d/1y4VgThcLywZbOibKC_pyKbh0A5u1xtgL_cZvyHp3FYg/edit?pli=1&gid=442643267#gid=442643267).

# How to run a backtest

From the repository root. `python algo.py backtest --help` lists every strategy name:
```
python algo.py backtest --strategy supertrend-port
```
Any other flag goes straight to the script, for example `--start 2025-01-01 --end 2025-03-31` for a quick test of one of the replay scripts. A five-year run takes from about ten minutes to several hours.

To try your own rules without writing a script, use [the strategy sandbox](../README.md#strategy-sandbox): `python algo.py sandbox`.

## Data you need first

**Index candles** (every script except BTST): `python algo.py fetch-data --index nifty` writes the CSV that the scripts read by default. Use `--data <path>` for another file. Goldmine and Money Machine always need `--data`, pointing to a CSV that already holds **5-minute** candles.

**Option prices** go in folders under `backtest_outputs/expired_options/`. These downloads are large and slow, so add `--dry-run` first to see the plan:

| Folder | Command | Needed by |
|---|---|---|
| `nifty/` | `python algo.py fetch-expired-options --index nifty --lookback 5y` | BTST, Trend-Day Rider, the hedged sellers, CPR Algo 3, the strategy sandbox |
| `nifty_next/` | the same, plus `--expiry-code 2 --output-dir backtest_outputs/expired_options/nifty_next` | BTST and the strategy sandbox, on expiry days |
| `nifty_next_all/` | the same, plus `--expiry-code 2 --strike-range 5 --output-dir backtest_outputs/expired_options/nifty_next_all` | the 14 shared-harness strategies, Renko (`renko-live`), Opening Strike, CPR Algo 3 |

Without `nifty_next_all/`, the 14 shared-harness strategies and `renko-live` still report spot points.

## Where the results go

Everything lands in `backtest_outputs/`, which git ignores. Names start with the index and the strategy:
- **Trades:** `..._trades.csv`
- **Daily figures:** `..._daily.csv` or `..._daily_equity.csv`
- **Summary:** `..._summary.txt` or `..._stats.txt`
- **Run log:** `..._backtest.log`

A new run overwrites the previous results of the same strategy.

## Changing the settings

Most scripts take their settings as flags (`--help` lists them). EMA Trend, Renko and Profit Shooter instead read an optional `.env` file **in this folder**, separate from `dependencies/.env`; the setting names are near the top of each script.

# Files in this folder

There are three kinds of script:

**1. Built on [backtesting.py](https://kernc.github.io/backtesting.py/)**, a Python backtesting framework. They trade the index like a future.

| File | Strategy |
|---|---|
| `renko_strategy_backtest.py` | Renko with 9/21 EMA. For the live rules with option prices use `renko_live_replay_backtest.py` |
| `ema_trend_strategy_backtest.py` | 4/11/18 EMA trend with an ADX filter |
| `heikin_ashi_futures_5y_backtest.py` | Heikin Ashi with Bollinger Bands (has its own copy of the rules) |
| `profit_shooter_backtest.py` | Profit Shooter; `--dataset` picks NIFTY, BANKNIFTY or FINNIFTY |
| `cpr_strategy_backtest.py` | CPR; `--algorithms` picks `combined`, `algo1` or `algo2` |
| `subhamoy_strategies/goldmine_strategy_backtest.py` | Goldmine: SMA 20/200 pullback with an engulfing entry |
| `subhamoy_strategies/money_machine_strategy_backtest.py` | Money Machine: SMA 20/200 compression with a Hulk/Marubozu entry |

**2. Replays of the live engine.** They feed completed candles to the live rules one by one and, where possible, price each trade with real option history.

| File | Strategy |
|---|---|
| 14 short scripts: Bollinger Bands, Keltner Squeeze, Mean Reversion Z-Score, ML Ensemble, Multi-Timeframe, Opening Range Breakout, Parabolic SAR, Regime Adaptive, RSI Divergence, RSI Reversal, SMA Crossover, Stochastic, Supertrend, Volatility Breakout | One per ATM strategy; the work is done in `signal_port_backtest_common.py` |
| `renko_live_replay_backtest.py` | Renko as the live worker trades it: 40 days of candles, finished minutes only; `--orb-minutes 15` adds the opening-range filter |
| `opening_strike_pcr_backtest.py` | Opening Strike PCR/VWAP/ATR; also reads option open interest |
| `cpr_algo3_backtest.py` | CPR Algo 3: the index plus an ITM call and an ITM put |
| `cpr_algo4_backtest.py` | CPR Algo 4, in spot points |
| `cpr_ai_trend_day_backtest.py` | The Trend-Day Rider gate that CPR AI uses |
| `supertrend_bullish_backtest.py`, `donchian_bearish_backtest.py` | The two hedged option sellers |
| `short_straddle_vwap_backtest.py` | The unhedged ATM straddle seller; needs option files with a `volume` column |
| `btst_option_buying_backtest.py` | BTST, including the Monte Carlo drawdown |

**3. Shared helpers** (not run directly):

| File | What it does |
|---|---|
| `signal_port_backtest_common.py` | Candle replay, session rules, costs and reports for the 14 ATM strategies and the Renko replay |
| `hedged_option_selling_backtest_common.py` | The same for the two hedged sellers |
| `expired_option_book.py` | Finds the price of one exact contract in the option history |
| `subhamoy_strategies/subhamoy_backtest_common.py` | Shared code for Goldmine and Money Machine |
