"""Finding futures in Dhan's instrument list, on a small copy of its real layout."""

from __future__ import annotations

from datetime import date

import pytest
from futures_contracts import load_futures

HEADER = ("EXCH_ID,SEGMENT,SECURITY_ID,INSTRUMENT,UNDERLYING_SECURITY_ID,"
          "UNDERLYING_SYMBOL,SYMBOL_NAME,LOT_SIZE,SM_EXPIRY_DATE\n")
# Real rows from 2 January 2027, in the file's own (unsorted) order.
ROWS = """BSE,D,1172959,FUTIDX,1,SENSEX,BSXFUT,25.0,2027-01-28
BSE,D,1176487,FUTSTK,500325,RELIANCE,RELIFUT,500.0,2027-01-28
NSE,D,58834,FUTIDX,26000,NIFTY,NIFTY-Mar2027-FUT,65.0,2027-03-30
NSE,D,54749,FUTIDX,26000,NIFTY,NIFTY-Jan2027-FUT,65.0,2027-01-25
NSE,D,55121,FUTSTK,2885,RELIANCE,RELIANCE-Jan2027-FUT,500.0,2027-01-25
NSE,D,67655,FUTSTK,2885,RELIANCE,RELIANCE-Feb2027-FUT,500.0,2027-02-23
NSE,D,67118,FUTIDX,26000,NIFTY,NIFTY-Feb2027-FUT,65.0,2027-02-23
NSE,D,40001,OPTIDX,26000,NIFTY,NIFTY-Jan2027-26000-CE,65.0,2027-01-25
"""


@pytest.fixture
def instruments(tmp_path):
    """An instrument file holding the rows above."""

    path = tmp_path / "all_instrument.csv"
    path.write_text(HEADER + ROWS, encoding="utf-8")
    return path


def test_index_and_share_underlyings(instruments):
    found = load_futures(instruments, ["nifty", " RELIANCE ", "SENSEX"])
    nifty, reliance, sensex = (found[name] for name in ("NIFTY", "RELIANCE", "SENSEX"))
    assert (nifty.security_id, nifty.exchange_segment, nifty.instrument_type) == (13, "IDX_I", "INDEX")
    assert (reliance.security_id, reliance.exchange_segment, reliance.instrument_type) == (2885, "NSE_EQ", "EQUITY")
    assert (sensex.security_id, sensex.contracts[0].exchange_segment) == (51, "BSE_FNO")
    assert [contract.security_id for contract in nifty.contracts] == [54749, 67118, 58834]  # by expiry, no options
    assert nifty.contracts[0].lot_size == 65


def test_bse_share_futures_never_mix_in(instruments):
    """They belong to another share id and would price the wrong contract."""

    contracts = load_futures(instruments, ["RELIANCE"])["RELIANCE"].contracts
    assert [contract.security_id for contract in contracts] == [55121, 67655]
    assert {contract.exchange_segment for contract in contracts} == {"NSE_FNO"}


def test_contracts_get_a_name_that_says_which_month(instruments):
    assert load_futures(instruments, ["SENSEX"])["SENSEX"].contracts[0].symbol == "SENSEX-Jan2027-FUT"


def test_expiry_day_uses_the_next_contract(instruments):
    nifty = load_futures(instruments, ["NIFTY"])["NIFTY"]
    assert nifty.contract_for(date(2027, 1, 22)).expiry == date(2027, 1, 25)
    assert nifty.contract_for(date(2027, 1, 25)).expiry == date(2027, 2, 23)
    assert nifty.contract_for(date(2027, 3, 30)) is None


def test_unknown_names_are_left_out_and_broken_files_are_reported(instruments, tmp_path):
    assert list(load_futures(instruments, ["NIFTY", "NOSUCHSHARE", ""])) == ["NIFTY"]
    with pytest.raises(OSError):
        load_futures(tmp_path / "missing.csv", ["NIFTY"])
    broken = tmp_path / "broken.csv"
    broken.write_text(HEADER + "NSE,D,1,FUTIDX,26000,NIFTY,X,0,2027-01-25\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lot size"):
        load_futures(broken, ["NIFTY"])
