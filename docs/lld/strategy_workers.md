# LLD — Strategy workers

**Owns:** `BasePaperStrategyWorker`, `AtmSingleLegStrategyWorker`,
`NextOpenAtmStrategyWorker`, the hedged/spread/strangle workers, and
`_build_signal_gen_worker_class` (all in `trading_runtime/workers/`) · `signal_generators/`
**Depends on:** [`market_data.md`](market_data.md), [`risk_and_safety.md`](risk_and_safety.md), [`execution_and_brokers.md`](execution_and_brokers.md)

---

## 1. Responsibility

One worker = one strategy = one thread. A worker owns its own positions, its own
P&L, its own risk knobs and its own poll cadence. Workers never call one another.
They share the market-data and execution-safety aggregate, lifecycle/shutdown
signals, and—when enabled—the Telegram event queue; each boundary is explicitly
synchronized.

That separation is why a strategy can be added or disabled without coupling its
position and decision state to another worker.

---

## 2. Class hierarchy

```
threading.Thread
 └─ BasePaperStrategyWorker            paper bookkeeping, P&L, max-loss,
     │                                 square-off, Telegram events, the
     │                                 enter_position / exit_position contract
     │
     ├─ AtmSingleLegStrategyWorker     buy ONE ATM option (CE or PE)
     │   │                             ── strike + expiry resolution
     │   │                             ── spread gate, sizing, stop/target
     │   │
     │   ├─ RenkoStrategyWorker        (loads its own longer candle history, §5.1)
     │   ├─ EMATrendStrategyWorker
     │   ├─ HeikinAshiStrategyWorker
     │   ├─ ProfitShooterStrategyWorker
     │   ├─ OpeningStrikePCRVWAPATRWorker
     │   ├─ CPRStrategyWorker
     │   ├─ CPRAlgo3StrategyWorker     (multi-instrument: spot + ITM CE + ITM PE)
     │   ├─ CPRAlgo4StrategyWorker     (Intraday SRSI VWAP — see cpr_algo4.md)
     │   ├─ CPRAIWorker                (optional — see cpr_codex_ai_agent.md)
     │   ├─ SLHuntingAIWorker          (optional — see sl_hunting_ai_agent.md)
     │   ├─ 14 factory-built ports     (_build_signal_gen_worker_class)
     │   │                              13 TradingBot ports + Regime Adaptive
     │   └─ NextOpenAtmStrategyWorker  signal on a completed bar, ENTER at the
     │       ├─ GoldmineStrategyWorker      next bar's OPEN
     │       └─ MoneyMachineStrategyWorker
     │
     ├─ SupertrendBullishWorker        hedged puts (main + protective leg)
     ├─ DonchianBearishWorker          hedged calls (main + protective leg)
     ├─ Delta20HedgedSpreadWorker      4-leg hedged spread
     ├─ LongStrangleWorker             time-based dual-leg OTM1 CE+PE buy
     ├─ ShortStraddleVWAPWorker        sells ATM CE+PE below their own VWAP, unhedged (ADR-0026)
     ├─ BTSTWorker                     optional, holds overnight (ADR-0024)
     └─ EMASwingWorker                 optional, futures held for days, paper only (ADR-0029)
```

`SLHuntingAIWorker` is defined only when its optional dependencies imported
successfully; otherwise the name stays `None` and `main()` skips it. A missing
optional dependency disables a strategy — it never breaks the run.

---

## 3. The worker loop

```
run():
  while not shutdown:
      sleep(<PREFIX>_POLL_SECONDS)

      # ---- always, position or not -------------------------------
      mechanical risk checks     stop · target · daily max-loss
                                 · stale-data liquidation · square-off time

      # ---- only when flat and inside the trading window -----------
      if flat and within window and not past entry cutoff:
          frame = store.read()                    # immutable copy
          if not health.entries_allowed(): continue
          candles = resample_ohlc_from_1m(frame, timeframe)
          signal  = <strategy logic>(candles)     # signal_generators/…
          if signal:
              strike, expiry = resolve_atm(...)
              if not _spread_gate_allows_entry(...): continue
              lots = SizingDecision(...)          # fail-closed
              enter_position(...)                 # paper or live
```

Two properties are load-bearing:

1. **The risk checks run first and unconditionally.** They do not depend on the
   signal logic succeeding, on the LLM agents answering, or on the feed being
   fresh enough to enter. A worker that cannot decide anything can still stop
   itself out.
2. **`enter_position` / `exit_position` are the only execution doors.** Every
   worker — including the AI agents, which reach them through an executor
   shim — goes through the same tested path, so paper/live routing, broker
   selection, max-loss, square-off and Telegram behave identically everywhere.

---

## 4. The signal-generator factory

14 of the ATM strategies are not hand-written worker classes. `_signal_gen_ops(prefix)`
builds the env-knob accessors for a prefix, and `_build_signal_gen_worker_class(...)`
produces a worker class from a spec tuple. The spec list `_SIGNAL_GEN_WORKER_SPECS`
also feeds `STRATEGY_ENV_PREFIX`, so a ported strategy gets its name→prefix
mapping automatically.

Adding a ported strategy is therefore: write the signal module in
`signal_generators/`, add one spec row, add its `<PREFIX>_*` keys to
`dependencies/env.example`. The CI drift gate fails the build if the last step
is skipped.

`STRATEGY_ENV_PREFIX` maps display name → env prefix for the hand-written
workers (`"Renko" → "RENKO"`, `"CPRAlgo3" → "CPR_ALGO3"`, …) and merges the
factory specs in.

---

## 5. Per-strategy knobs

Every strategy reads the same shape of configuration under its own prefix:

| Knob | Meaning |
|---|---|
| `<PREFIX>_VIRTUAL_TRADING` | Default **true**. False = the thread never starts. |
| `<PREFIX>_LIVE_TRADING` | Default false. Live needs this **and** the global switch. |
| `<PREFIX>_SIZE_MULTIPLIER` | Default 1. Scales `_LOTS`, `_MAX_LOTS`, `_RISK_BUDGET`, `_MAX_LOSS` together. |
| `<PREFIX>_LOTS` / `_MAX_LOTS` | Size and hard cap. |
| `<PREFIX>_RISK_BUDGET` | Rupee risk per trade, used by `SizingDecision`. |
| `<PREFIX>_MAX_LOSS` | Daily kill-switch for this strategy. |
| `<PREFIX>_MAX_SPREAD_PCT` | Bid/ask spread cap. Default 0 = off, except Regime Adaptive. |
| `<PREFIX>_POLL_SECONDS` | Loop cadence. |
| `<PREFIX>_*_HOUR` / `_MINUTE` | Trading window, entry cutoff, square-off. |

There is **no global virtual-trading switch**: the default is that everything
runs and you silence strategies individually. Live trading is the opposite —
default off, and it needs two flags. The asymmetry is intentional (see
[ADR-0004](../adr/0004_paper_by_default_double_gate.md)).

### 5.1 Renko loads its own candles

`RenkoStrategyWorker` needs 60 bricks before it trades. A brick is 30 points, so the shared
`INTRADAY_LOOKBACK_DAYS` window (7 days) usually holds only about 40. The worker therefore fetches
`RENKO_HISTORY_DAYS` (default 40) once per session and adds today's candles from the shared store.

```
 Dhan REST, once per session          SharedMarketDataStore, every poll
 candles of earlier days              today's candles that are final
              └───────────────┬───────────────┘
                              ▼
              30-point bricks + EMA(9) and EMA(21)
                              ▼
          a new brick? ── no ──► sleep   (one brick = one decision)
                              ▼ yes
        in a trade: exit rules only  ·  flat: entry rules, then the filters
```

- **Only finished minutes count.** Bricks from the running minute vanish again when the price turns
  back, and the worker then buys and sells the same signal repeatedly.
- **A finished minute waits for its official candle**, for the same reason: the candle built from ticks
  can differ slightly from the official one ([`market_data.md`](market_data.md) §3.2). If the official
  one is not in after 15 seconds, the worker uses what it has, so an exit is never held up for longer.
- **The first look comes after 09:15 has closed.** After an overnight gap, yesterday's last brick
  points the wrong way.
- **No history, no trades.** A failed fetch is logged and repeated every 30 seconds. The worker does
  not fall back to the short window, because the later switch would redraw every brick. The daily loss
  limit and the 15:15 square-off do not depend on it.

Two optional filters refuse new trades, never exits:

| Setting | Default | Effect |
|---|---|---|
| `RENKO_USE_ORB_FILTER`, `RENKO_ORB_MINUTES` | off, 15 | A long needs a close above the range of the first 15 minutes, a short a close below it. A missing minute in that range blocks the trade. |
| `RENKO_NO_TRADE_START_*`, `RENKO_NO_TRADE_END_*` | 12:30 to 12:30 | No new trades between the two times. The default window is empty. |

The measurements are in [`../renko_box_size_study_2026_12_23.md`](../renko_box_size_study_2026_12_23.md).
`backtest_files/renko_live_replay_backtest.py` replays these rules, except for the midday window.

---

## 6. Multi-leg workers

Four kinds of worker manage baskets rather than a single option:

| Worker | Legs | Notes |
|---|---|---|
| `SupertrendBullishWorker`, `DonchianBearishWorker` | sold main leg + bought hedge (puts for Supertrend, calls for Donchian) | Hedge sized and closed with the main leg. |
| `Delta20HedgedSpreadWorker` | 4 | `<PREFIX>_MAX_LOSS_PER_LOT` is deliberately **not** scaled by the size multiplier — the total already inherits it. |
| `LongStrangleWorker` | OTM1 CE + OTM1 PE | Time-based dual-leg BUY with momentum re-entry. |
| `ShortStraddleVWAPWorker` | sold ATM CE + sold ATM PE | No hedge. Both legs or neither; see below. |

For a basket, "flat" means **every** leg is closed. This matters most for the SL
Hunting BankNIFTY mirror, whose post-exit cooldown only starts once the whole
basket is confirmed flat — a lone surviving leg must not run the timer down.

### 6.1 Short Straddle VWAP

Once per finished 5-minute candle the worker fetches the two options' official
1-minute candles **with volume** and asks the generator for a decision:

```
wait WS_TRUEUP_DELAY_SECONDS after the close, so Dhan has finalised the last minute
flat      -> strike nearest NIFTY now; in a trade -> the strike we hold
candle not complete yet -> ask again every 5 s (flat: give up after 60 s;
                           in a trade: keep trying, the max-loss check still runs)
ENTER -> check both legs are tradable, sell CE, then PE
EXIT  -> buy both back; if refused, try again after 2, 4, 8 ... 30 s until flat
```

A late candle may still close a trade but never opens one. The order outcomes, and
why a single leg is never kept, are in
[ADR-0026](../adr/0026_unhedged_short_straddle.md).

### 6.2 EMA Swing

One worker, one slot per instrument. A slot holds the earlier days' candles and at most
one trade. The whole cycle runs inside `poll_safety_checks`, like BTST's:

```
every 2 s, market open  -> check each open trade: contract's last day, stop, target
once a day              -> load 89 days of candles per instrument
09:15                   -> decide the two candles that closed after yesterday's stop
every 15 minutes        -> wait for the official last minute, then decide that candle
anything changed        -> save the swing book, then announce it
```

At most two candle requests go out per poll, so 13 instruments need about 14 seconds.
An error in one instrument is logged and retried after 10 seconds; the others carry on.

| Situation | What happens |
|---|---|
| A flat slot sees a candle more than 3 minutes late | The candle is skipped. A late signal is not worth its price. |
| An open trade missed candles during an outage | Every missed candle is looked at, and the first broken pattern closes the trade. |
| The contract expired while the runner was off | The trade is closed at the index or share price, which is what it was settled at. |
| An instrument was removed from the settings | Its open trade is still managed to the end. |
| The book cannot be read | No new trades, and the file is left alone. |
| The book cannot be written | One alert, a retry on every poll, and no carrying of unsaved trades past 15:15. |

---

## 7. Coexistence

`CPR`, `CPRAlgo3`, `CPRAlgo4`, `Regime Adaptive` and `CPR AI` are independent
strategies that may run together with independent positions and independent P&L.
They are not variants of one another and none disables another. CPR Algo 4 is
deliberately a worker of its own rather than a fourth algo inside `CPRStrategyWorker`
— see [`cpr_algo4.md`](cpr_algo4.md) and ADR [0018](../adr/0018_cpr_algo4_as_separate_worker.md).

Regime Adaptive's two candidate rules live in
`signal_generators/regime_adaptive_strategy/regime_candidates.py` as library
code with **no worker of their own**, specifically so the router and a candidate
can never take the same signal twice. See [`regime_adaptive.md`](regime_adaptive.md).

---

## 8. Testing

| Suite | Covers |
|---|---|
| `tests/trading_runtime/workers/` | One file or more per worker module: construction, the loop, entry/exit routing, risk checks, factory output. Renko's candles and filters are in `test_runtime_worker_atm.py` |
| `tests/signal_generators/test_deterministic_strategy_safety.py` | Shared safety properties across the deterministic strategies |
| `tests/signal_generators/test_trading_bot_ports.py` | The 13 ported signal modules |
| `tests/signal_generators/test_short_straddle_vwap_signal_generator.py` | The straddle's VWAP and its entry/exit rule |
| `tests/signal_generators/test_ema_swing_signal_generator.py` | EMA Swing's entry, exit, stop and target, and that no value looks ahead |
| `tests/trading_runtime/workers/test_runtime_worker_ema_swing.py` | EMA Swing overnight, at expiry and after a restart; also that it makes the same trades as its backtest |
| `tests/signal_generators/test_renko_bounds.py` | Renko brick bounds |
| `tests/signal_generators/test_renko_9_21_rules.py` | Renko brick size and entry rules |
| `tests/signal_generators/cpr_strategy/`, `subhamoy_strategies/` | Per-family signal logic |

---

## 9. Adding a strategy — checklist

1. Signal logic in `signal_generators/` (pure function over a candle frame).
2. Either a spec row in `_SIGNAL_GEN_WORKER_SPECS`, or a worker subclass plus a
   `STRATEGY_ENV_PREFIX` entry.
3. `<PREFIX>_*` keys in `dependencies/env.example` — CI enforces this.
4. Size knobs read through `_scaled_int` / `_scaled_float`, never the raw
   `_env_*` helpers. A drift-guard test fails otherwise.
5. Tests under `tests/`, mirroring where the code lives.
6. A `_PNL_SHEET_ROW_LABELS` entry (and the worker in `_tracked_workers()` in the
   master suite, which checks both maps), plus the matching rows in the operator's
   Sheet. Without it the strategy trades normally but its P&L never reaches the Sheet.
7. Update this document if the worker introduces a new *shape* of strategy.
