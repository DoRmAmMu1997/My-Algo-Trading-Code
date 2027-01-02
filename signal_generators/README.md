# Signal Generator folder
This folder contains the signal generators: the rules that decide when to buy or sell. The runner (`trading_runtime/`) imports them for paper and live trading, and most have a backtest in [`backtest_files/`](../backtest_files/README.md), where the **results** are listed.

# What is a signal generator? 
A signal generator receives price candles (open, high, low, close) from the runner and answers with a bullish signal, a bearish signal or nothing. It never places orders; the runner does that.

# The coding itself?
- Claude Opus 4.7 Max: Generated donchian_signal_generator_bearish.py and supertrend_signal_generator_bullish.py
- GPT-5.4-xhigh: Generated ema_trend_strategy_logic.py, heikin_ashi_strategy_logic.py, profit_shooter_strategy_logic.py, renko_strategy_logic.py and renko_strategy_logic_9_21.py
- GPT-5.5-xhigh: Generated the `cpr_strategy/` folder with shared CPR logic, Algo 1, Algo 2, and combined signal-generator wrappers
- GPT-5.5-xhigh: Generated the `subhamoy_strategies/` folder with Goldmine and Money Machine shared engines and NIFTY wrappers
- Claude Opus 4.8 Max: Ported 13 strategies from the public TradingBot project (the `*_signal_generator.py` files listed below) plus the shared `misc_strategy_common.py`, and wired them into the front-test master
- Claude Opus 4.8 Max: Built the **SL Hunting AI Agent** (`sl_hunting_ai_agent/`) — an LLM-driven strategy (a Claude agent), unlike the deterministic generators above (see its own README)
- Codex: Built the independent, opt-in **CPR Codex AI Agent** (`cpr_ai_agent/`) — a five-minute SRSI/VWAP worker whose host owns every mechanical risk and execution gate
- Claude Opus 5.5: Replaced that agent's playbook with the **Trend-Day Rider** (`cpr_ai_agent/cpr_ai_trend_day.py`), chosen from a five-year study on real weekly option premiums (see `docs/adr/0019`)
- Claude Opus 5.5: Built **CPR Algo 4** (`cpr_strategy/cpr_algo4_signal_generator.py`) and the **BTST** engine (`btst_option_buying/`)
- Claude Opus 5.6: Built **Short Straddle VWAP** (`short_straddle_vwap_signal_generator.py`) and **EMA Swing** (`ema_swing_signal_generator.py`)

# Where each generator is used
| File | Shape | Used by |
|---|---|---|
| `cpr_strategy/cpr_strategy_logic.py` | Stateful CPR engine with CPR levels, Algo 1, Algo 2, and RSI divergence | CPR backtest + front-test master (`CPRStrategyWorker`) |
| `cpr_strategy/cpr_algo1_signal_generator.py` | Algo 1 trend-only CPR wrapper | not used by the runner; for callers that want Algo 1 alone |
| `cpr_strategy/cpr_algo2_signal_generator.py` | Algo 2 sideways/reversal CPR wrapper | not used by the runner; for callers that want Algo 2 alone |
| `cpr_strategy/cpr_combined_signal_generator.py` | Full CPR PDF strategy wrapper (Algo 1 + Algo 2, single-chart) | not used by the runner; for callers that want both |
| `cpr_strategy/cpr_algo3_signal_generator.py` | Multi-instrument CPR Algo 3 (spot + ITM CE + ITM PE); takes three frames, returns a `CPRDecision` | front-test master — the `CPRAlgo3StrategyWorker` fetches the ITM CE/PE feeds on demand |
| `cpr_strategy/cpr_algo4_signal_generator.py` | Deterministic "Intraday SRSI VWAP" engine: 09:25 day type (SIDEWAYS -> Stochastic RSI, TRENDING -> VWAP pullbacks), fed every completed 5-min bar, plus a pure `check_intrabar_exit` | front-test master (`CPRAlgo4StrategyWorker`) and `cpr_algo4_backtest.py`, which drive the same engine |
| `cpr_ai_agent/` | Trend-Day Rider: the deterministic candidate gate (`cpr_ai_trend_day.py`), frozen five-minute context, four no-argument tools, Codex accept/veto, and host-owned risk/execution policy | independently opt-in `CPRAIWorker` in the front-test master; `cpr_ai_trend_day_backtest.py` replays the same gate |
| `btst_option_buying/btst_option_buying_signal_generator.py` | BTST engine: picks the option at 09:20, then the breakout entry, the stop and the next-day 09:25 exit | BTST backtest + the opt-in `BTSTWorker`, which holds positions overnight |
| `ema_swing_signal_generator.py` | EMA Swing: builds 15-minute candles, then answers ENTER, EXIT or HOLD; also sets the stop and target | EMA Swing backtest + the opt-in `EMASwingWorker` (futures, paper only) |
| `opening_strike_pcr_vwap_atr_signal_generator.py` | Opening-strike put/call ratio with VWAP and ATR stops | Opening Strike backtest + front-test master |
| `subhamoy_strategies/goldmine_strategy_logic.py` | Stateful Goldmine pullback/engulfing engine | Goldmine backtest + front-test master |
| `subhamoy_strategies/money_machine_strategy_logic.py` | Stateful Money Machine compression/Hulk engine | Money Machine backtest + front-test master |
| `subhamoy_strategies/goldmine_signal_generator.py` | Thin NIFTY Goldmine wrapper | Goldmine callers that prefer wrapper functions |
| `subhamoy_strategies/money_machine_signal_generator.py` | Thin NIFTY Money Machine wrapper | Money Machine callers that prefer wrapper functions |
| `donchian_signal_generator_bearish.py` | DataFrame in -> DataFrame with signal columns out (stateless) | Donchian backtest + front-test master (sells hedged calls) |
| `supertrend_signal_generator_bullish.py` | DataFrame in -> DataFrame with signal columns out (stateless) | Supertrend backtest + front-test master (sells hedged puts) |
| `ema_trend_strategy_logic.py` | Stateful signal engine (class) | EMA backtest + front-test master |
| `heikin_ashi_strategy_logic.py` | Stateful signal engine (class) | front-test master (its backtest has its own copy of the rules) |
| `subhamoy_strategies/profit_shooter_strategy_logic.py` | Stateful signal engine (class) | Profit Shooter backtest + front-test master |
| `renko_strategy_logic.py` | Stateful Renko engine — 5/21/44 EMA variant | original Renko logic (kept for reference) |
| `renko_strategy_logic_9_21.py` | Stateful Renko engine — 9/21 EMA variant with fixed 30-point bricks ([study](../docs/renko_box_size_study_2026_12_23.md)) | front-test master (`RenkoStrategyWorker`) and both Renko backtests |

# TradingBot strategy ports (13, ATM single-leg)
Thirteen strategies ported from the public TradingBot project, kept flat in this
folder. Each is self-contained (frozen `Config` + `PositionContext` + `Decision`
dataclasses, a `build_*_with_indicators()`, a stateful `*SignalEngine`, and a
`*SignalGenerator`) and shares `misc_strategy_common.py` for its indicators
(the mandatory TA-Lib 0.6.8 backend). All are wired into the front-test master via the
shared `_build_signal_gen_worker_class` factory as ATM single-leg workers, each
independently tunable from `.env` by its own prefix (e.g. `SMA_CROSSOVER_*`).

| File | Strategy idea |
|---|---|
| `sma_crossover_signal_generator.py` | fast/slow SMA crossover |
| `bollinger_bands_signal_generator.py` | bounce off a band (mean reversion) |
| `keltner_squeeze_signal_generator.py` | BB-inside-KC squeeze release + MACD sign |
| `mean_reversion_zscore_signal_generator.py` | fade z-score extremes back to the mean |
| `ml_ensemble_signal_generator.py` | RandomForest P(up) — **requires scikit-learn** |
| `multi_timeframe_signal_generator.py` | trend SMA + EMA crossover + RSI band |
| `opening_range_breakout_signal_generator.py` | close breaks open +/- ATR |
| `parabolic_sar_signal_generator.py` | SAR flip filtered by ADX |
| `rsi_divergence_signal_generator.py` | price vs RSI swing divergence |
| `rsi_reversal_signal_generator.py` | oversold/overbought reversal |
| `stochastic_oscillator_signal_generator.py` | %K/%D cross in zone, trend-filtered |
| `supertrend_signal_generator.py` | ATR-band Supertrend flip |
| `volatility_breakout_signal_generator.py` | Larry Williams prev-range breakout |
| `misc_strategy_common.py` | shared indicators used by all 13 (SMA, EMA, RSI, MACD, Bollinger, Keltner, Stochastic, ADX, Parabolic SAR, Supertrend, z-score, swing detection) |

# Regime Adaptive port (`regime_adaptive_strategy/`) — different source project
One more ATM single-leg worker, adapted from the MIT-licensed
[`workratananmol-hub/nifty-options-paper-trading-bot`](https://github.com/workratananmol-hub/nifty-options-paper-trading-bot).
Same factory, same `.env` prefix convention (`REGIME_ADAPTIVE_*`), same execution
family — but it is a **router**, not a single rule. It reads ADX each bar and
switches which rule applies:

- ADX missing → **no trade** (it refuses to guess the regime)
- ADX ≥ `REGIME_ADAPTIVE_ADX_TREND_THRESHOLD` → opening-range breakout, confirmed by VWAP
- ADX below it → fade an extension away from VWAP

Everything for it lives in its own folder, `regime_adaptive_strategy/`:

| File | Role |
|---|---|
| `regime_adaptive_signal_generator.py` | the router — the only worker of the three |
| `regime_candidates.py` | the two candidate rules, as pure column-producing functions |
| `regime_common.py` | session date, session VWAP, session opening range — and this folder's **only** `sys.path` bootstrap, which is why it re-exports the shared indicators from `misc_strategy_common` one level up |
| `regime_porting_notes.md` | **read before enabling live** — what was dropped and why |
| _(tests)_ | at the mirrored path `tests/signal_generators/regime_adaptive_strategy/`, whose `conftest.py` is the pytest equivalent of that bootstrap (same pattern as `sl_hunting_ai_agent/`) |

Two things to know before touching it:

1. **The candidates are library code, deliberately.** They expose no
   `Config`/`Engine`/`PositionContext`, have no env prefix and no P&L row, and are
   absent from `test_trading_bot_ports.py`'s `PORTS` table. If either were also a
   worker, it and the router could take the *same signal in the same session* —
   real double size that the Google Sheet would not reveal.
2. **VWAP here is a proxy.** The live feed carries no volume, so `vwap` is an
   equal-weight session mean unless a `volume` column is present (backtests). Both
   rules are VWAP-centric, so this is a genuine fidelity gap that no test catches;
   every bar carries `vwap_is_proxy` to record which was used. Paper only until it
   has several clean sessions.

# CPR Codex AI Agent (`cpr_ai_agent/`) — independent, opt-in worker
This is not another deterministic CPR wrapper. `CPRAIWorker` runs the
Trend-Day Rider: a deterministic gate (`cpr_ai_trend_day.py`) flags midday
trend-day candidates, Codex -- behind four frozen no-argument tools -- may accept
or veto each one and judge premise exits, and the host owns every price, sizing,
time, lifecycle, and execution gate. Every entry sells the opposite current-week
ATM option with a VWAP spot stop. It is disabled by default and live-disabled
by default. Ordinary CPR, CPR Algo 3, CPR Algo 4, Regime Adaptive, SL Hunting, and CPR AI have
independent prefixes, workers, positions, and P&L and may coexist when their own
enable and virtual-trading gates permit it. See `cpr_ai_agent/README.md` for the
isolation boundary and order-free synthetic smoke command.

# SL Hunting AI Agent (`sl_hunting_ai_agent/`) — LLM-driven, a different kind
Unlike everything else in this folder (deterministic "DataFrame in → signal out" transforms,
or stateful engines that compute a signal from a formula), the **SL Hunting AI Agent** is an
**LLM trader**. A Claude agent — via [`claude-agent-sdk`](https://pypi.org/project/claude-agent-sdk/)
on your Claude subscription (no API key) — reasons over the recent NIFTY chart each completed
bar and acts through **tool calls**, rather than returning a computed signal. It trades the
discretionary *SL Hunting* price-action method on NIFTY ATM options, with **BankNIFTY
cross-confirmation** and dynamic **~₹2,500 risk-per-trade** sizing. Every NIFTY entry is also
mirrored with an **equal-lot BankNIFTY ATM** leg (`SL_HUNTING_BNF_MIRROR`) — tied for hard risk,
but cut per-leg on premise-invalidation (see its README). It is wired into the
front-test master as an **independently opt-in agent** (`SL_HUNTING_ENABLED`, off by default;
paper unless explicitly enabled; **fail-soft** — a safe HOLD on any error). It also **learns
from its own trades** (a per-trade journal → an off-loop reflection coach → human-gated lessons
injected into its prompt) and writes a **per-bar decision log**. The agent has its own subfolder
— deterministic detectors, an in-process MCP tool server, strict-Pydantic output validation, and
a pytest suite — fully documented (design, setup via `claude setup-token`, safety model, the
learning loop) in **`sl_hunting_ai_agent/README.md`**.

# Two flavors of "signal generator" in this folder
- The **Donchian / Supertrend** files are pure transformations: pass a DataFrame in, get one back with extra signal columns. Stateless.
- The **`*_strategy_logic.py`** files are stateful engines: create one engine object, then call `evaluate_candle(...)` per new bar. They track entries, exits, and re-entries internally.

Two core workers have no file here: **Long Strangle** and **Delta-0.2** act on the time of day and on option prices rather than on a chart signal, so their rules live in `trading_runtime/workers/strangle.py` and `trading_runtime/workers/hedged.py`.

# Short Straddle VWAP (`short_straddle_vwap_signal_generator.py`)
The one generator that reads **option** candles instead of NIFTY candles. It adds the ATM call and put into one price, compares each 5-minute close with that pair's volume-weighted average since 09:15, and answers ENTER (sell both), EXIT (buy both back) or HOLD. The live worker (`trading_runtime/workers/straddle.py`) and the backtest call the same two functions. Settings start with `SHORT_STRADDLE_`. Both legs are sold without a hedge, so read [ADR-0026](../docs/adr/0026_unhedged_short_straddle.md) before switching it to live.

# EMA Swing (`ema_swing_signal_generator.py`)
A swing rule for index and share futures on 15-minute candles. It buys when EMA 8 crosses above EMA 9 while all five averages are in order (8 > 9 > 20 > 21 > 200), the close is above EMA 200 and RSI is above 60; it sells short on the mirror image. The stop is the Bollinger band of the entry candle, the target is six times that distance, and the trade also ends when the averages fall out of order. Trades can last for days. The live worker (`trading_runtime/workers/ema_swing.py`) and the backtest call the same functions. Settings start with `EMA_SWING_`. It runs on paper only; see [ADR-0029](../docs/adr/0029_ema_swing_futures_on_paper.md).

# `renko_strategy_logic.py` vs `renko_strategy_logic_9_21.py`
- `renko_strategy_logic.py` — original 5/21/44 EMA variant.
- `renko_strategy_logic_9_21.py` — 9/21 EMA variant. Same public class/function names as the original so callers can swap imports without other code changes. This is the one the Renko backtest and front-test master currently use.
