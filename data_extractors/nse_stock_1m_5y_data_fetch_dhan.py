"""
Download 1-minute history of NSE shares, one CSV per share.

The index wrappers each know one security id. Shares are too many for that, so this
script looks the ids up in Dhan's instrument list (the same `all_instrument` file the
runner uses) and then hands each share to the shared downloader, which pages through
the years, resumes after an interruption and writes the file safely.

Only shares that have futures can be found, because that is where the lookup reads the
id from. That is intended: the data feeds the EMA Swing futures backtest.

Examples
--------
    python algo.py fetch-data --index stocks
    python algo.py fetch-data --index stocks --symbols RELIANCE,TCS
    python algo.py fetch-data --index stocks --symbols ITC --start-date 2026-01-01 --end-date 2026-03-31

The files are `backtest_outputs/<name>_5y_1min_data.csv`, for example
`reliance_5y_1min_data.csv`. Any other flag goes to the shared downloader unchanged.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from index_1m_5y_data_fetch_dhan_common import IndexFetchDefaults, run_index_fetcher

REPO_ROOT = Path(__file__).resolve().parents[1]
# The lookup lives beside the runner's other helpers; make it importable from here.
if str(REPO_ROOT / "dependencies") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "dependencies"))

from futures_contracts import load_futures  # noqa: E402

# The ten large shares the EMA Swing strategy follows by default.
DEFAULT_SYMBOLS = ("RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "BHARTIARTL", "ITC", "LT", "SBIN", "AXISBANK")


def newest_instrument_file() -> Path:
    """The most recent `all_instrument <date>.csv`; the date in the name sorts correctly."""

    files = sorted((REPO_ROOT / "dependencies").glob("all_instrument*.csv"))
    if not files:
        raise FileNotFoundError("No dependencies/all_instrument*.csv found; download Dhan's instrument list first.")
    return files[-1]


def stock_defaults(symbols: Sequence[str], instrument_file: Path) -> list[IndexFetchDefaults]:
    """One set of download settings per share. Raises ValueError if any name is unknown.

    All names are checked BEFORE the first download starts: a typo in the last of ten
    should not surface after an hour of work.
    """

    found = load_futures(instrument_file, symbols)
    unknown = [name for name in symbols if name not in found or found[name].exchange_segment != "NSE_EQ"]
    if unknown:
        raise ValueError(f"No NSE share futures found for: {', '.join(unknown)}")
    return [
        IndexFetchDefaults(
            display_name=name,
            security_id=str(found[name].security_id),
            default_output=str(REPO_ROOT / "backtest_outputs" / f"{name.lower()}_5y_1min_data.csv"),
            exchange_segment=found[name].exchange_segment,
            instrument_type=found[name].instrument_type,
        )
        for name in symbols
    ]


def main() -> None:
    """Read `--symbols`, then run the shared downloader once per share."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    own, remaining = parser.parse_known_args()
    symbols = list(dict.fromkeys(name.strip().upper() for name in own.symbols.split(",") if name.strip()))
    if len(symbols) != 1 and any(flag.split("=")[0] == "--output" for flag in remaining):
        raise SystemExit("--output names ONE file; use it with a single --symbols name.")
    # The shared downloader reads the command line itself, so leave it only its own flags.
    sys.argv = [sys.argv[0], *remaining]
    for defaults in stock_defaults(symbols, newest_instrument_file()):
        print(f"\n=== {defaults.display_name} ===")
        run_index_fetcher(defaults)


if __name__ == "__main__":
    main()
