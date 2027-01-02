# Backtest files

Each script here replays one strategy over past market data and reports how it would have done. The rules come from [`signal_generators/`](../signal_generators/README.md), so a backtest and the live worker use the same logic.

- [Results](#results): what we measured, and what it does not tell you
- [How to run a backtest](#how-to-run-a-backtest)
- [Files in this folder](#files-in-this-folder)

> Backtest results are not future returns, and nothing here is investment advice. Fills, spreads and rejections are simplified (see [What these numbers leave out](#what-these-numbers-leave-out)).

# Results

Runs from 6-11 December 2026 on NIFTY data from November 2021 to early December 2026, unless a table says otherwise. The strategy rules have not changed since then. **PF** is the profit factor: money won divided by money lost, so below 1.00 means a loss.

**Corrected on 2 January 2027:** option sales have been taxed at 0.15% (STT) since April 2026, but these backtests still used 0.1%. All option results below now use 0.15%, for every year. Most are 1-9% worse than before, and no conclusion changed. BTST (the two settings in its first table), Renko, the hedged sellers and the Short Straddle were replayed in full. The BTST stop-loss table and the 16 strategies that buy ATM options were recalculated from their saved trades. For those 16 the option prices are no longer on disk, and a recalculation cannot show one thing: a daily loss limit that now stops a day slightly earlier. In the full replays that changed at most 5 of about 2,000 trades.

**In short:**
- **All 16 strategies that buy ATM options lost money after costs**, and would have lost even without brokerage and taxes. Six of them did gain index points. An ATM option captures only part of an index move and loses value with time, and every trade pays slippage.
- **Renko lost a little** (PF 0.95) with its new 30-point bricks, measured with a nearer option than the bot buys. Keep it on paper.
- **Both hedged option sellers lost a little** (PF 0.93).
- **The unhedged Short Straddle lost ₹7,27,940 after costs** (PF 0.69). It earned ₹4,59,628 before them, but brokerage and taxes alone (₹5,64,797) were more than that. Keep it on paper.
- **BTST and the Trend-Day Rider made money in every year tested**, but both were weakest in 2025 and 2026.
- **EMA Swing on futures lost ₹3,69,796** (PF 0.95) over 13 instruments: three indexes made a little, ten shares lost more. Keep it on paper.
- **CPR Algo 1 made money on a futures-style test.** That test does not price options, which is what the live worker buys.

## Strategies that buy ATM options

One lot (65), buying the ATM option of the second-nearest weekly expiry like the live workers. P&L is in rupees after 0.5% slippage per side, ₹20 per order and statutory charges. "Spot points" is the same trades measured on the index, before any costs.

| Strategy | `--strategy` | Trades | Spot points | Spot PF | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|---|---|
| Supertrend | `supertrend-port` | 1,352 | +8,253 | 1.25 | −₹1,97,570 | 33.8% | 0.86 | ₹2,55,660 |
| ML Ensemble | `ml-ensemble` | 1,257 | −2,658 | 0.96 | −₹4,47,188 | 39.4% | 0.79 | ₹5,11,158 |
| Opening Range Breakout | `opening-range-breakout` | 1,285 | +3,018 | 1.05 | −₹4,85,832 | 41.5% | 0.78 | ₹4,87,751 |
| Opening Strike PCR/VWAP/ATR | `opening-strike-pcr` | 1,041 | +4,573 | 1.20 | −₹2,25,702 | 36.7% | 0.78 | ₹2,30,824 |
| Keltner Squeeze | `keltner-squeeze` | 948 | +2,454 | 1.09 | −₹2,57,605 | 38.5% | 0.76 | ₹2,97,945 |
| Volatility Breakout | `volatility-breakout` | 1,266 | −2,070 | 0.97 | −₹5,56,030 | 40.1% | 0.75 | ₹5,84,312 |
| SMA Crossover | `sma-crossover` | 2,537 | +5,206 | 1.11 | −₹5,38,582 | 29.7% | 0.73 | ₹5,73,931 |
| Bollinger Bands | `bollinger-bands` | 2,206 | −7,538 | 0.89 | −₹6,38,319 | 51.9% | 0.72 | ₹6,54,221 |
| Parabolic SAR | `parabolic-sar` | 2,795 | +214 | 1.00 | −₹5,91,294 | 29.6% | 0.70 | ₹6,02,756 |
| Stochastic | `stochastic-oscillator` | 886 | −574 | 0.98 | −₹3,35,215 | 40.7% | 0.70 | ₹3,60,380 |
| RSI Divergence | `rsi-divergence` | 899 | −2,403 | 0.93 | −₹3,60,700 | 38.7% | 0.69 | ₹3,97,544 |
| Multi-Timeframe | `multi-timeframe` | 1,011 | −2,992 | 0.92 | −₹4,59,622 | 38.9% | 0.68 | ₹4,92,688 |
| CPR Algo 3 | `cpr-algo3` | 2,244 | −2,096 | 0.96 | −₹6,11,003 | 52.1% | 0.65 | ₹6,33,563 |
| Regime Adaptive | `regime-adaptive` | 3,822 | −1,855 | 0.98 | −₹11,84,244 | 42.4% | 0.64 | ₹12,08,551 |
| RSI Reversal | `rsi-reversal` | 1,316 | −9,854 | 0.74 | −₹5,25,431 | 45.3% | 0.57 | ₹5,28,820 |
| Mean Reversion Z-Score | `mean-reversion-zscore` | 3,054 | −12,082 | 0.81 | −₹9,33,460 | 50.1% | 0.55 | ₹9,35,768 |

The daily loss limit was ₹5,500 for Opening Strike and CPR Algo 3, and ₹18,000 for the rest. A few trades had no option price (at most 63 per strategy); they count in spot points but not in rupees.

## Renko (30-point bricks)

Run on 2 January 2027 for 15 December 2021 to 23 December 2026: one lot (65), the same costs as above, and Renko's own daily loss limit of ₹5,500. It replays the live worker: 40 days of candles, finished minutes only. The optional midday window (`RENKO_NO_TRADE_*`, empty by default) is not included.

**These rows use the current week's ATM option.** The bot buys the second-nearest expiry, for which complete prices were not available. The current-week option loses value faster, so do not compare the rupees directly with the table above.

| Settings of `--strategy renko-live` | Trades | Spot points | Spot PF | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|---|
| Live defaults | 1,966 | +10,859 | 1.19 | −₹1,25,797 | 34.4% | 0.95 | ₹2,63,541 |
| With the opening-range filter: `--orb-minutes 15` | 1,264 | +8,803 | 1.25 | −₹1,29,254 | 36.0% | 0.91 | ₹1,84,645 |

Renko has gained index points in every year so far, but slippage and charges of about ₹140 per trade turn that into a loss. Two trades of the first row had no option price; they count in spot points only. The previous run showed ₹1,00,075 and ₹1,14,578: most of the difference comes from trades of 9-23 December 2026, whose option prices were not available then, and the rest from the tax correction. To repeat a run, add `--start 2021-12-15 --options-dir backtest_outputs/expired_options/nifty`. How the brick size was chosen is in the [brick-size study](../docs/renko_box_size_study_2026_12_23.md).

## Strategies that sell a hedged option

One lot (65), current weekly expiry: sell the option nearest ₹160 and buy one near ₹10 as the hedge. Same costs as above, with a daily loss limit of ₹5,500.

| Strategy | `--strategy` | Trades | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|
| Supertrend Bullish (sells puts) | `supertrend-bullish` | 1,969 | −₹1,36,683 | 39.3% | 0.93 | ₹2,16,974 |
| Donchian Bearish (sells calls) | `donchian-bearish` | 1,875 | −₹1,54,605 | 38.3% | 0.93 | ₹1,83,982 |

## Short Straddle VWAP

Run on 2 January 2027 for 15 November 2021 to 8 December 2026 (1,248 sessions): one lot (65) of the current week's ATM call and put, both sold without a hedge, with the live daily loss limit of ₹5,000. Same costs as above, but each trade is four orders instead of two. Rules: [ADR-0026](../docs/adr/0026_unhedged_short_straddle.md).

| `--strategy short-straddle-vwap` | Trades | Before costs | Slippage | Brokerage and taxes | Net P&L | Win rate | PF | Max drawdown |
|---|---|---|---|---|---|---|---|---|
| All days | 4,428 | +₹4,59,628 | ₹6,22,770 | ₹5,64,797 | −₹7,27,940 | 28.4% | 0.69 | ₹7,35,109 |
| Expiry days only | 899 | | | | +₹40,680 | 35.3% | 1.07 | ₹45,350 |
| All other days | 3,529 | | | | −₹7,68,621 | 26.7% | 0.56 | ₹7,74,713 |

- **The rule has a small edge, and trading costs are larger than it.** A trade earns ₹104 on average before costs and costs about ₹268. Even with perfect fills (no slippage), brokerage and taxes alone would turn the total into a loss of about ₹1,05,000.
- **Re-entries do the damage.** The 3,226 trades closed by the VWAP signal lost ₹19,23,106. The 1,123 trades that lasted until 15:15 made ₹13,55,380.
- **The loss limit was reached on 83 days, and it is not a hard floor.** The worst day lost ₹12,566 after costs.
- Expiry days came out slightly ahead, but by little, and two of the six calendar years were negative.

## EMA Swing (futures)

Run on 2 January 2027 for 22 November 2021 to 31 December 2026 (Sensex and the shares from January 2022): one futures lot per trade, held for up to 7 nights. Costs are 0.02% slippage and ₹20 per order, plus statutory charges. Rules: [ADR-0029](../docs/adr/0029_ema_swing_futures_on_paper.md).

| `--strategy ema-swing-futures` | Trades | Net P&L | Win rate | PF | Max drawdown | Longs | Shorts |
|---|---|---|---|---|---|---|---|
| NIFTY | 195 | +₹1,08,416 | 33.3% | 1.16 | ₹1,25,058 | −₹38,120 | +₹1,46,537 |
| BankNIFTY | 192 | +₹1,33,945 | 30.2% | 1.17 | ₹1,85,977 | +₹1,81,002 | −₹47,057 |
| Sensex | 187 | +₹1,09,514 | 30.5% | 1.13 | ₹1,62,939 | +₹21,234 | +₹88,281 |
| HDFCBANK | 168 | +₹1,34,876 | 38.7% | 1.35 | ₹77,723 | +₹35,016 | +₹99,860 |
| INFY | 184 | +₹53,583 | 36.4% | 1.08 | ₹1,78,104 | +₹91,796 | −₹38,213 |
| RELIANCE | 183 | +₹49,581 | 36.6% | 1.11 | ₹78,149 | −₹54,042 | +₹1,03,623 |
| TCS | 173 | +₹18,361 | 32.9% | 1.03 | ₹1,17,689 | −₹4,637 | +₹22,998 |
| BHARTIARTL | 183 | −₹55,289 | 29.0% | 0.88 | ₹1,57,217 | +₹55,349 | −₹1,10,638 |
| LT | 185 | −₹85,789 | 29.7% | 0.81 | ₹1,28,751 | −₹1,23,321 | +₹37,532 |
| ICICIBANK | 164 | −₹1,74,675 | 30.5% | 0.66 | ₹2,68,241 | −₹66,485 | −₹1,08,190 |
| SBIN | 187 | −₹1,94,164 | 21.9% | 0.62 | ₹2,22,538 | −₹1,59,243 | −₹34,921 |
| AXISBANK | 179 | −₹2,09,722 | 26.8% | 0.63 | ₹2,58,018 | −₹1,68,589 | −₹41,133 |
| ITC | 166 | −₹2,58,434 | 27.1% | 0.50 | ₹3,03,200 | −₹1,61,698 | −₹96,736 |
| **The three indexes** | **574** | **+₹3,51,876** | **31.4%** | **1.15** | **₹3,93,350** | **+₹1,64,115** | **+₹1,87,760** |
| **The ten shares** | **1,772** | **−₹7,21,672** | **30.9%** | **0.86** | **₹10,99,348** | **−₹5,55,854** | **−₹1,65,817** |
| **All** | **2,346** | **−₹3,69,796** | **31.0%** | **0.95** | **₹13,60,154** | **−₹3,91,739** | **+₹21,943** |

- **It lost money overall.** The indexes made ₹3,51,876 and the shares lost ₹7,21,672. Six of the ten shares lost.
- **Costs decide it.** Before costs all trades together made ₹17,65,161; costs took ₹21,34,957.
- **The index profit is not safe either.** All three made money, but less than their worst drawdown, and with 0.04% slippage instead of 0.02% the ₹3,51,876 turns into a loss of ₹4,016. Sensex futures trade rarely, so their real slippage is probably higher.
- **Do not pick the winners from this table.** With 13 instruments and two sides some look good by chance. The shares were also chosen today, which flatters their past.
- **The 1:6 target is rare:** 77 trades reached it, 473 hit the stop (76 of them filled beyond it after a gap), 1,787 ended when the averages fell out of order, and 9 at expiry.
- **Futures prices are modelled, not recorded:** the index or share price plus 6.5% a year until expiry. The drawdown counts closed trades only, so the worst moment in an open trade was deeper.

## BTST (buy today, sell tomorrow)

One lot (65) of the weekly option nearest ₹62.50, bought on a 1.5x breakout and sold at 09:25 the next trading day. Same costs as above. Rules: [ADR-0024](../docs/adr/0024_btst_overnight_book_and_audit_excusal.md).

| Settings | Trades | Net P&L | Win rate | PF | Max drawdown | Monte Carlo drawdown (95th percentile) |
|---|---|---|---|---|---|---|
| Live defaults: 45% stop, last entry 15:15 | 905 | ₹3,27,361 | 40.2% | 1.25 | ₹67,035 | ₹1,12,791 |
| Script defaults (the source video's rules): 50% stop, last entry 15:29 | 909 | ₹2,75,799 | 40.9% | 1.20 | ₹70,090 | ₹1,25,218 |

"Monte Carlo drawdown" shuffles the trades 10,000 times: 95% of the shuffles had a smaller drawdown than this.

<details>
<summary>How the stop-loss level changes the result (905 trades each, last entry 15:15)</summary>

| Stop below the fill | Net P&L | Win rate | PF | Max drawdown | Monte Carlo drawdown (95th percentile) |
|---|---|---|---|---|---|
| 10% | −₹81,620 | 10.6% | 0.86 | ₹1,39,875 | ₹1,61,536 |
| 20% | −₹3,749 | 22.0% | 1.00 | ₹89,279 | ₹1,56,277 |
| 30% | ₹1,75,623 | 31.6% | 1.15 | ₹62,352 | ₹1,20,369 |
| 35% | ₹2,34,201 | 35.1% | 1.19 | ₹75,407 | ₹1,18,205 |
| 40% | ₹2,95,846 | 38.3% | 1.23 | ₹65,998 | ₹1,11,026 |
| **45% (live default)** | ₹3,27,361 | 40.2% | 1.25 | ₹67,035 | ₹1,12,791 |
| 50% | ₹2,74,402 | 41.0% | 1.20 | ₹68,927 | ₹1,27,676 |
| 55% | ₹2,77,970 | 42.1% | 1.20 | ₹61,561 | ₹1,28,774 |
| 60% | ₹2,98,303 | 43.1% | 1.21 | ₹66,241 | ₹1,29,026 |
| 65% | ₹2,92,487 | 43.3% | 1.20 | ₹71,296 | ₹1,32,939 |
| 70% | ₹2,80,154 | 43.4% | 1.19 | ₹71,605 | ₹1,37,076 |
| 80% | ₹2,64,491 | 43.4% | 1.18 | ₹76,475 | ₹1,42,818 |
| 90% | ₹2,57,188 | 43.4% | 1.17 | ₹78,773 | ₹1,44,566 |
| none | ₹2,59,359 | 43.4% | 1.17 | ₹78,449 | ₹1,44,634 |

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
| Supertrend | −1 | +6 | −75 | −32 | −86 | −9 |
| ML Ensemble | 0 | −39 | −56 | −139 | −117 | −97 |
| Opening Range Breakout | −30 | −88 | +21 | −103 | −155 | −131 |
| Opening Strike PCR/VWAP/ATR | −3 | −83 | −45 | −24 | −18 | −52 |
| Keltner Squeeze | −9 | −18 | −45 | −77 | −54 | −54 |
| Volatility Breakout | −15 | −33 | −141 | −178 | −146 | −42 |
| SMA Crossover | −2 | −96 | −113 | −125 | −155 | −48 |
| Bollinger Bands | −37 | −169 | −96 | −129 | −119 | −88 |
| Parabolic SAR | +2 | −137 | −100 | −93 | −157 | −106 |
| RSI Divergence | −17 | +20 | −77 | −110 | −118 | −59 |
| Stochastic | −19 | −64 | −41 | −113 | −55 | −44 |
| Multi-Timeframe | −6 | −119 | −105 | −58 | −133 | −38 |
| CPR Algo 3 | −27 | −165 | −98 | −166 | −92 | −62 |
| Regime Adaptive | −28 | −153 | −167 | −262 | −275 | −300 |
| RSI Reversal | −20 | −107 | −90 | −146 | −89 | −73 |
| Mean Reversion Z-Score | −32 | −254 | −95 | −187 | −173 | −193 |
| Renko (current-week option; from 15 Dec 2021 to 23 Dec 2026) | +16 | +3 | +45 | −11 | −122 | −56 |
| Renko with the opening-range filter (same) | −1 | −8 | +1 | +21 | −101 | −41 |
| Supertrend Bullish (sells puts) | +7 | +21 | −77 | −10 | −43 | −35 |
| Donchian Bearish (sells calls) | +22 | −58 | −47 | −14 | −26 | −32 |
| Short Straddle VWAP (unhedged) | +3 | −158 | −127 | −143 | −124 | −180 |
| BTST (live settings) | +49 | +117 | +59 | +83 | +13 | +6 |
| EMA Swing futures, three indexes | +34 | −85 | +125 | −241 | +64 | +455 |
| EMA Swing futures, ten shares |  | −6 | −166 | −340 | −321 | +111 |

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

**Index candles** (every script except BTST; EMA Swing also reads `banknifty`, `sensex` and `stocks`, and skips what is missing): `python algo.py fetch-data --index nifty` writes the CSV that the scripts read by default. Use `--data <path>` for another file. Goldmine and Money Machine always need `--data`, pointing to a CSV that already holds **5-minute** candles.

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
| `ema_swing_futures_backtest.py` | EMA Swing on index and share futures, held for days |

**3. Shared helpers** (not run directly):

| File | What it does |
|---|---|
| `signal_port_backtest_common.py` | Candle replay, session rules, costs and reports for the 14 ATM strategies and the Renko replay |
| `hedged_option_selling_backtest_common.py` | The same for the two hedged sellers |
| `expired_option_book.py` | Finds the price of one exact contract in the option history |
| `subhamoy_strategies/subhamoy_backtest_common.py` | Shared code for Goldmine and Money Machine |
