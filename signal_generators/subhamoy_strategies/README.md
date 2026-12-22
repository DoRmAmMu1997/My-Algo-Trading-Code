# Subhamoy Strategies

This folder groups strategy files from Subhamoy-style setups.

Included strategies in this repo folder:
- Goldmine
- Money Machine
- Profit Shooter

All three run in the front-test runner, each as its own worker.

## Files

| File | What it does |
|---|---|
| `goldmine_strategy_logic.py` | Goldmine rules, used by the runner and the backtest |
| `money_machine_strategy_logic.py` | Money Machine rules, used by the runner and the backtest |
| `profit_shooter_strategy_logic.py` | Profit Shooter rules, used by the runner and the backtest |
| `subhamoy_strategy_common.py` | Code the three share |
| `goldmine_signal_generator.py`, `money_machine_signal_generator.py` | Small NIFTY wrappers for other callers; the runner does not use them |

The Goldmine and Money Machine modules expect 5-minute candles. They do not build
them from 1-minute data: the runner does that before calling them, and for a
backtest you prepare the 5-minute CSV yourself.

## Backtests

Goldmine and Money Machine need an explicit 5-minute CSV. Profit Shooter reads the
1-minute CSV that `fetch-data` writes:

```powershell
python algo.py backtest --strategy goldmine --data "path\to\five_minute_data.csv" --dataset nifty
python algo.py backtest --strategy money-machine --data "path\to\five_minute_data.csv" --dataset nifty
python algo.py backtest --strategy profit-shooter --dataset nifty
```

Each writes its trades, daily equity, stats and log to `backtest_outputs/`. No result is
on record for these three yet; results for the other strategies are in the
[backtest README](../../backtest_files/README.md#results).
