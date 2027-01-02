"""
algo.py - one friendly command-line entry point for the whole project.

============================== What is this? ==================================
This repo has several separate scripts you normally run one at a time, each with
its own long path and its own options:

    python "data_extractors/nifty_1m_5y_data_fetch_dhan.py" --lookback 5y
    python "backtest_files/renko_strategy_backtest.py" --data ...
    python "nifty_multi_strategy_master.py"

Remembering those exact paths is fiddly. This file is a small "front desk": you
tell it WHAT you want to do (a short command like `fetch-data` or `backtest`) and
it runs the right underlying script for you. It does not re-implement anything -
it just launches the existing scripts, so each one still works on its own exactly
as before. (This is the unified CLI requested in issue #16.)

============================== How do I use it? ===============================
From the repo root, the shape is always:

    python algo.py <command> [options...]

The commands:

  fetch-data   Download 1-minute historical OHLC data for an index, or for NSE shares.
      python algo.py fetch-data --index nifty
      python algo.py fetch-data --index banknifty --interval 5 --lookback 1y
      python algo.py fetch-data --index stocks --symbols RELIANCE,TCS
      python algo.py fetch-data --index nifty --start-date 2024-01-01 --end-date 2024-03-31 --output mydata.csv

  backtest     Run one strategy's backtest against a CSV of historical data.
      python algo.py backtest --strategy renko --data "backtest_outputs/nifty_renko_futures_5y_1min_data.csv"
      python algo.py backtest --strategy goldmine --data five_min.csv --dataset nifty

  sandbox      Build your own strategies from indicators and backtest them in the
               browser. Runs on this computer only, at any time of day, and never
               touches the live bot or a broker. Stop it with Ctrl+C.
      python algo.py sandbox

  run          Start the multithreaded front-test master (all strategies at once).
               Paper by default; goes live only if you configured a broker in
               dependencies/.env (see the README). Reads ALL its settings from
               that .env, so this command takes no options of its own.
      python algo.py run

  setup-token  One-time DhanHQ login that writes a fresh access token into .env.
               Interactive (opens a browser / asks you to paste a code).
      python algo.py setup-token

  setup-broker-token  Daily interactive Zerodha / mStock login, saved to .env as
               <BROKER>_ACCESS_TOKEN so the runner (and the position-group
               monitor) start without stopping at a prompt.
      python algo.py setup-broker-token --broker zerodha
      python algo.py setup-broker-token --broker mstock

  group-legs   Add newly found carried broker legs to dependencies/position_groups.json
               (read-only towards the broker), or validate that file with --check.
      python algo.py group-legs --broker zerodha
      python algo.py group-legs --check

  diagnose     Read-only broker connectivity + option-symbol check (can optionally
               place a confirmation-gated round-trip TEST order with --place-order).
      python algo.py diagnose --broker kotak CE 23950
      python algo.py diagnose --broker shoonya CE 23950 26JUN25 --place-order
      python algo.py diagnose --broker flattrade CE 24150 14JUL26

  check-env    Read-only audit of dependencies/.env against env.example and the
               settings the code actually reads. Reports settings missing from
               your .env (so an unseen in-code default is in force), mistyped or
               stale keys, and knobs missing from the template. Prints key names
               only -- never a value from your .env -- and changes nothing.
      python algo.py check-env

Tips:
  - `python algo.py --help` lists the commands; `python algo.py <command> --help`
    shows that command's selector choices.
  - Any option this CLI does not recognise is passed straight through to the
    underlying script, so every flag those scripts already accept still works.

============================== How it works ===================================
Each command maps to one existing script (see the dictionaries below). The CLI
parses only its own "selector" (e.g. --index / --strategy / --broker) and forwards
every other argument, untouched, to that script via a normal subprocess. The
script's own exit code is returned, so this CLI is transparent to automation.
"""

import argparse
import subprocess  # nosec B404 - this CLI exists to launch the repo's own scripts
import sys
from pathlib import Path

# The repo root is simply the folder this file lives in. We resolve script paths
# relative to it so the CLI works no matter which directory you launch it from.
REPO_ROOT = Path(__file__).resolve().parent

# These two folders hold files git does not track (`.env`, price data, journals),
# so `git pull` cannot rename them. Seeing an old name on disk means this checkout
# still needs the one-time move described in docs/adr/0025.
OLD_LOCAL_FOLDERS = frozenset({"Dependencies", "Backtest Outputs"})

# ---- command -> script mappings ----------------------------------------------
# Each key is the friendly value you pass on the command line; each value is the
# real script (relative to the repo root) that gets launched.

# `fetch-data --index <key>`
INDEX_SCRIPTS = {
    "nifty": "data_extractors/nifty_1m_5y_data_fetch_dhan.py",
    "banknifty": "data_extractors/banknifty_1m_5y_data_fetch_dhan.py",
    "finnifty": "data_extractors/finnifty_1m_5y_data_fetch_dhan.py",
    "sensex": "data_extractors/sensex_1m_5y_data_fetch_dhan.py",
    # Not an index: NSE shares, chosen with --symbols RELIANCE,TCS (default: ten large ones).
    "stocks": "data_extractors/nse_stock_1m_5y_data_fetch_dhan.py",
}

# `fetch-expired-options --index <key>`
# Separate from INDEX_SCRIPTS on purpose: these download expired OPTION
# contracts (premium, OI, IV) rather than the index itself, and they take a
# different flag set.
EXPIRED_OPTIONS_SCRIPTS = {
    "nifty": "data_extractors/nifty_expired_options_fetch_dhan.py",
}

# `backtest --strategy <key>`
BACKTEST_SCRIPTS = {
    "renko": "backtest_files/renko_strategy_backtest.py",
    # Renko as the live worker trades it, priced with option history.
    "renko-live": "backtest_files/renko_live_replay_backtest.py",
    "ema": "backtest_files/ema_trend_strategy_backtest.py",
    "heikin": "backtest_files/heikin_ashi_futures_5y_backtest.py",
    "cpr": "backtest_files/cpr_strategy_backtest.py",
    "cpr-algo4": "backtest_files/cpr_algo4_backtest.py",
    "cpr-ai-trend-day": "backtest_files/cpr_ai_trend_day_backtest.py",
    "btst-option-buying": "backtest_files/btst_option_buying_backtest.py",
    "profit-shooter": "backtest_files/profit_shooter_backtest.py",
    "goldmine": "backtest_files/subhamoy_strategies/goldmine_strategy_backtest.py",
    "money-machine": "backtest_files/subhamoy_strategies/money_machine_strategy_backtest.py",
    # The fourteen ATM "signal generator port" workers share one replay harness
    # (signal_port_backtest_common.py); each script below only names its engine.
    "sma-crossover": "backtest_files/sma_crossover_backtest.py",
    "bollinger-bands": "backtest_files/bollinger_bands_backtest.py",
    "keltner-squeeze": "backtest_files/keltner_squeeze_backtest.py",
    "mean-reversion-zscore": "backtest_files/mean_reversion_zscore_backtest.py",
    "ml-ensemble": "backtest_files/ml_ensemble_backtest.py",
    "multi-timeframe": "backtest_files/multi_timeframe_backtest.py",
    "opening-range-breakout": "backtest_files/opening_range_breakout_backtest.py",
    "parabolic-sar": "backtest_files/parabolic_sar_backtest.py",
    "rsi-divergence": "backtest_files/rsi_divergence_backtest.py",
    "rsi-reversal": "backtest_files/rsi_reversal_backtest.py",
    "stochastic-oscillator": "backtest_files/stochastic_oscillator_backtest.py",
    "supertrend-port": "backtest_files/supertrend_port_backtest.py",
    "volatility-breakout": "backtest_files/volatility_breakout_backtest.py",
    "regime-adaptive": "backtest_files/regime_adaptive_backtest.py",
    "opening-strike-pcr": "backtest_files/opening_strike_pcr_backtest.py",
    "cpr-algo3": "backtest_files/cpr_algo3_backtest.py",
    # The two hedged option-selling workers share hedged_option_selling_backtest_common.py.
    "supertrend-bullish": "backtest_files/supertrend_bullish_backtest.py",
    "donchian-bearish": "backtest_files/donchian_bearish_backtest.py",
    # Unhedged ATM straddle seller; the only backtest that needs option volume.
    "short-straddle-vwap": "backtest_files/short_straddle_vwap_backtest.py",
    # Multi-day futures on indexes and shares; the only backtest that holds overnight futures.
    "ema-swing-futures": "backtest_files/ema_swing_futures_backtest.py",
}

# `diagnose --broker <key>`. argparse builds its allowed --broker choices from
# these keys automatically; each value is the script that receives the remaining
# CE/PE, strike, expiry, and --place-order arguments unchanged.
BROKER_DIAGNOSTICS = {
    "dhan": "dependencies/dhan_api/diagnose_dhan_symbol.py",
    "flattrade": "dependencies/flattrade_api/diagnose_flattrade_symbol.py",
    "kotak": "dependencies/kotak_api/diagnose_kotak_symbol.py",
    "mstock": "dependencies/mstock_api/diagnose_mstock_symbol.py",
    "shoonya": "dependencies/shoonya_api/diagnose_shoonya_symbol.py",
    "zerodha": "dependencies/zerodha_api/diagnose_zerodha_symbol.py",
}

# Commands that always map to exactly one script (no selector needed).
SANDBOX_SCRIPT = "strategy_sandbox/run_sandbox.py"
MASTER_SCRIPT = "nifty_multi_strategy_master.py"
TOKEN_SETUP_SCRIPT = "dependencies/dhan_token_setup.py"
POSITION_BROKER_TOKEN_SCRIPT = "dependencies/position_broker_token_setup.py"
GROUP_LEGS_SCRIPT = "dependencies/position_groups_cli.py"

# `setup-broker-token --broker <key>`: the brokers whose daily token this
# command saves to .env (both are also LIVE_BROKER choices).
POSITION_BROKERS = ("mstock", "zerodha")
CHECK_ENV_SCRIPT = "dependencies/check_env_config.py"


def _run(relative_path: str, forwarded_args: list) -> int:
    """
    Launch one underlying script and return its exit code.

    `relative_path` is the script's location relative to the repo root, and
    `forwarded_args` are the leftover command-line options we hand straight to it.
    We run it with the repo root as the working directory so the script's own
    relative paths (e.g. the "backtest_outputs/" folder) resolve correctly.
    """
    script = REPO_ROOT / relative_path
    if not script.is_file():
        # A clear, beginner-friendly error beats a confusing Python traceback.
        print(f"[algo] ERROR: expected script not found:\n  {script}", file=sys.stderr)
        return 2
    command = [sys.executable, str(script), *forwarded_args]
    # Echo what we're about to do so it's obvious which script is running.
    print(f"[algo] running: {script.name} {' '.join(forwarded_args)}".rstrip())
    # nosec B603 - argv is [sys.executable, <repo-root script>, *user args]; no shell.
    return subprocess.run(command, cwd=str(REPO_ROOT)).returncode  # nosec B603


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one sub-command per task."""
    parser = argparse.ArgumentParser(
        prog="algo",
        description="Unified command-line entry point for data fetching, backtesting, "
                    "live/paper execution, and setup. Run `python algo.py <command> --help` "
                    "for a command's options.",
    )
    # Intentionally NOT `required=True`: a bare `python algo.py` (no command) should
    # print the full help (handled in main()) rather than raise a terse argparse error.
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    fetch = sub.add_parser(
        "fetch-data",
        help="Download 1-minute OHLC data for an index (NIFTY/BANKNIFTY/FINNIFTY/SENSEX) or NSE shares.",
    )
    fetch.add_argument(
        "--index", required=True, choices=sorted(INDEX_SCRIPTS),
        help="Which index to download. All other flags (--interval, --lookback, "
             "--start-date, --end-date, --output, ...) pass through to the fetcher.",
    )

    fetch_options = sub.add_parser(
        "fetch-expired-options",
        help="Download expired index-option history (premium, OI, IV) from DhanHQ.",
    )
    fetch_options.add_argument(
        "--index", required=True, choices=sorted(EXPIRED_OPTIONS_SCRIPTS),
        help="Which underlying to download. All other flags (--strike-range, "
             "--expiry-flag, --lookback, --dry-run, --verify-expiries, ...) pass "
             "through to the fetcher.",
    )

    backtest = sub.add_parser(
        "backtest",
        help="Run one strategy's backtest against a historical-data CSV.",
    )
    backtest.add_argument(
        "--strategy", required=True, choices=sorted(BACKTEST_SCRIPTS),
        help="Which strategy to backtest. Flags like --data and --dataset pass "
             "through to that strategy's backtest script.",
    )

    sub.add_parser(
        "sandbox",
        help="Build strategies and backtest them in the browser (--port to change the port).",
    )

    sub.add_parser(
        "run",
        help="Start the multithreaded front-test master (paper by default; live per dependencies/.env).",
    )

    sub.add_parser(
        "setup-token",
        help="One-time interactive DhanHQ login that writes a fresh token into .env.",
    )

    broker_token = sub.add_parser(
        "setup-broker-token",
        help="Daily interactive Zerodha / mStock login (saves the access token into .env).",
    )
    broker_token.add_argument(
        "--broker", required=True, choices=POSITION_BROKERS,
        help="Which broker to log in to.",
    )

    sub.add_parser(
        "group-legs",
        help="Add new carried broker legs to the position-groups file (--broker X), or --check it.",
    )

    diagnose = sub.add_parser(
        "diagnose",
        help="Read-only broker connectivity / option-symbol check (supports --place-order).",
    )
    diagnose.add_argument(
        "--broker", required=True, choices=sorted(BROKER_DIAGNOSTICS),
        help="Which broker to check. Extra args (e.g. CE 23950 --place-order) pass "
             "through to the broker's diagnostic script.",
    )

    sub.add_parser(
        "check-env",
        help="Read-only audit of dependencies/.env against env.example and the code "
             "(reports drift; prints key names only, never your values).",
    )

    return parser


def main(argv=None) -> int:
    """
    Parse the command line and launch the matching underlying script.

    Only the selector for each command (--index / --strategy / --broker) is parsed
    here; `parse_known_args` collects everything else into `forwarded` so it can be
    passed straight through. Returns the launched script's exit code.
    """
    parser = build_parser()
    args, forwarded = parser.parse_known_args(argv)

    # A bare `python algo.py` (no command) prints the full help and exits cleanly —
    # friendlier than argparse's terse "a command is required" error. (Explicit
    # `--help` on the program or any sub-command is handled by argparse already.)
    if not args.command:
        parser.print_help()
        return 0

    # Stop early with the fix. Otherwise Python would report only "No module named
    # 'dependencies'", or a script would quietly start a new, empty data folder.
    # `iterdir` gives the exact spelling on disk; `exists()` ignores capitals on Windows.
    left_behind = sorted(OLD_LOCAL_FOLDERS & {path.name for path in REPO_ROOT.iterdir()})
    if left_behind:
        print(f"[algo] ERROR: local files are still in the old folder(s): {', '.join(left_behind)}\n"
              "  Stop the runner, then run once: python scripts/migrate_folder_names.py", file=sys.stderr)
        return 2

    if args.command == "fetch-data":
        return _run(INDEX_SCRIPTS[args.index], forwarded)
    if args.command == "fetch-expired-options":
        return _run(EXPIRED_OPTIONS_SCRIPTS[args.index], forwarded)
    if args.command == "backtest":
        return _run(BACKTEST_SCRIPTS[args.strategy], forwarded)
    if args.command == "sandbox":
        return _run(SANDBOX_SCRIPT, forwarded)
    if args.command == "run":
        return _run(MASTER_SCRIPT, forwarded)
    if args.command == "setup-token":
        return _run(TOKEN_SETUP_SCRIPT, forwarded)
    if args.command == "setup-broker-token":
        return _run(POSITION_BROKER_TOKEN_SCRIPT, ["--broker", args.broker, *forwarded])
    if args.command == "group-legs":
        return _run(GROUP_LEGS_SCRIPT, forwarded)
    if args.command == "diagnose":
        return _run(BROKER_DIAGNOSTICS[args.broker], forwarded)
    if args.command == "check-env":
        return _run(CHECK_ENV_SCRIPT, forwarded)

    # Unreachable: argparse rejects unknown commands before we get here.
    parser.error(f"unknown command: {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
