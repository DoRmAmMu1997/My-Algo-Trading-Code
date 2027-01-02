"""The share downloader: names to ids, and one clean run per share."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

EXTRACTORS = Path(__file__).resolve().parents[2] / "data_extractors"
if str(EXTRACTORS) not in sys.path:
    sys.path.insert(0, str(EXTRACTORS))
_SPEC = importlib.util.spec_from_file_location(
    "nse_stock_fetch_under_test", EXTRACTORS / "nse_stock_1m_5y_data_fetch_dhan.py")
fetch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch)

HEADER = ("EXCH_ID,SEGMENT,SECURITY_ID,INSTRUMENT,UNDERLYING_SECURITY_ID,"
          "UNDERLYING_SYMBOL,SYMBOL_NAME,LOT_SIZE,SM_EXPIRY_DATE\n")


@pytest.fixture
def instruments(tmp_path):
    path = tmp_path / "all_instrument.csv"
    path.write_text(HEADER + "NSE,D,55121,FUTSTK,2885,RELIANCE,R,500.0,2027-01-25\n"
                    "NSE,D,55032,FUTSTK,1660,ITC,I,1975.0,2027-01-25\n"
                    "NSE,D,54749,FUTIDX,26000,NIFTY,N,65.0,2027-01-25\n", encoding="utf-8")
    return path


def test_each_share_gets_its_own_id_and_file(instruments):
    reliance, itc = fetch.stock_defaults(["RELIANCE", "ITC"], instruments)
    assert (reliance.security_id, reliance.exchange_segment, reliance.instrument_type) == ("2885", "NSE_EQ", "EQUITY")
    assert Path(itc.default_output).name == "itc_5y_1min_data.csv"


@pytest.mark.parametrize("names", [["RELIANCE", "RELAINCE"], ["NIFTY"]])
def test_a_wrong_name_stops_before_any_download(instruments, names):
    """NIFTY is an index and has its own script."""

    with pytest.raises(ValueError, match=names[-1]):
        fetch.stock_defaults(names, instruments)


def test_main_runs_once_per_share_and_passes_other_flags_on(instruments, monkeypatch):
    seen = []
    monkeypatch.setattr(fetch, "newest_instrument_file", lambda: instruments)
    monkeypatch.setattr(fetch, "run_index_fetcher", lambda defaults: seen.append((defaults.display_name, sys.argv[1:])))
    monkeypatch.setattr(sys, "argv", ["script", "--symbols", "itc, RELIANCE,ITC", "--lookback", "7d"])
    fetch.main()
    assert seen == [("ITC", ["--lookback", "7d"]), ("RELIANCE", ["--lookback", "7d"])]


def test_one_output_file_for_several_shares_is_refused(monkeypatch):
    """Each share would overwrite the one before it."""

    monkeypatch.setattr(sys, "argv", ["script", "--output", "one.csv"])
    with pytest.raises(SystemExit, match="ONE file"):
        fetch.main()
