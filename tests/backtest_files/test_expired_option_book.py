"""Tests for the contract-keyed expired-option lookups shared by the backtests."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from expired_option_book import (
    STRIKE_STEP,
    Contract,
    OptionBook,
    day_offset,
    load_option_frame,
    round_trip_costs,
)

SESSION = date(2025, 1, 6)
EXPIRY = date(2025, 1, 9)


def frame(rows: list[tuple]) -> pd.DataFrame:
    """Build the frame ``load_option_frame`` returns: (right, strike, minute, o, h, l, c, oi)."""

    return pd.DataFrame(
        [
            {"session": day_offset(SESSION), "minute": minute, "expiry": day_offset(EXPIRY),
             "strike": strike // STRIKE_STEP, "open": o, "high": h, "low": low, "close": c, "oi": oi,
             "right": 0 if right == "CE" else 1}
            for right, strike, minute, o, h, low, c, oi in rows
        ]
    )


@pytest.fixture
def book() -> OptionBook:
    """A tiny book: three 23500 CE bars (one with blank OI), one 23550 CE bar, one 23500 PE bar."""

    return OptionBook(frame([
        ("CE", 23500, 556, 100, 102, 99, 101, 1000.0),
        ("CE", 23500, 557, 101, 104, 100, 103, np.nan),
        ("CE", 23500, 560, 105, 106, 104, 105, 1300.0),
        ("CE", 23550, 556, 80, 81, 79, 80, 500.0),
        ("PE", 23500, 556, 90, 91, 89, 90, 700.0),
    ]))


def test_bars_follow_one_real_contract_only(book):
    """Bars are filed by the REAL contract: a different right, strike or expiry never leaks in."""

    bars = book.bars(Contract("CE", EXPIRY, 23500), day_offset(SESSION))
    assert sorted(bars) == [556, 557, 560]
    assert bars[557] == (101.0, 104.0, 100.0, 103.0)
    # Same strike, other right; same right, other strike; other expiry: all separate.
    assert list(book.bars(Contract("PE", EXPIRY, 23500), day_offset(SESSION))) == [556]
    assert list(book.bars(Contract("CE", EXPIRY, 23550), day_offset(SESSION))) == [556]
    assert book.bars(Contract("CE", date(2025, 1, 16), 23500), day_offset(SESSION)) == {}


def test_price_at_fills_at_the_open_and_flags_a_stale_fallback(book):
    """A market order at a minute fills at that bar's open; a missing minute falls back to the last close, flagged."""

    contract = Contract("CE", EXPIRY, 23500)
    assert book.price_at(contract, day_offset(SESSION), 557) == (101.0, True)
    # 558 has no bar: the last earlier close (557's 103) stands in, marked stale.
    assert book.price_at(contract, day_offset(SESSION), 558) == (103.0, False)
    assert book.price_at(contract, day_offset(SESSION), 555) is None


def test_oi_at_carries_the_last_reported_value_forward(book):
    """Open interest is read as its last reported value, skipping minutes where OI was blank."""

    contract = Contract("CE", EXPIRY, 23500)
    assert book.oi_at(contract, day_offset(SESSION), 557) == 1000.0  # 557 printed no OI
    assert book.oi_at(contract, day_offset(SESSION), 600) == 1300.0
    assert book.oi_at(contract, day_offset(SESSION), 500) is None


def test_chain_lists_every_contract_printing_at_that_minute(book):
    """chain() is a one-minute snapshot of every contract of the expiry, with (close, OI)."""

    chain = book.chain(day_offset(SESSION), 556, EXPIRY)
    assert chain == {
        Contract("CE", EXPIRY, 23500): (101.0, 1000.0),
        Contract("CE", EXPIRY, 23550): (80.0, 500.0),
        Contract("PE", EXPIRY, 23500): (90.0, 700.0),
    }
    assert book.expiry_on(day_offset(SESSION)) == EXPIRY
    assert book.expiry_on(day_offset(SESSION) + 1) is None


def test_load_option_frame_rekeys_relative_files_by_contract(tmp_path):
    """When spot moves, one relative file holds different strikes; loading re-keys rows by contract."""

    header = ("timestamp,open,high,low,close,volume,oi,iv,strike_price,spot,strike_label,option_type,"
              "expiry_date,days_to_expiry\n")
    (tmp_path / "nifty_1m_WEEK_ATM_CALL.csv").write_text(
        header
        + "2025-01-06 09:16:00,100,102,99,101,0,1000,12,23500,23510,ATM,CALL,2025-01-09,3\n"
        # spot moved: the SAME relative file now holds a different strike
        + "2025-01-06 09:17:00,90,91,89,90,0,800,12,23550,23560,ATM,CALL,2025-01-09,3\n"
        # no derivable expiry -> cannot be keyed to a contract -> dropped
        + "2025-01-06 09:18:00,90,91,89,90,0,800,12,23550,23560,ATM,CALL,,\n",
        encoding="utf-8",
    )
    (tmp_path / "nifty_1m_WEEK_ATM_PUT.csv").write_text(
        header + "2025-01-06 09:16:00,50,51,49,50,0,900,12,23500,23510,ATM,PUT,2025-01-09,3\n", encoding="utf-8")

    book = OptionBook(load_option_frame(tmp_path))

    assert book.price_at(Contract("CE", EXPIRY, 23500), day_offset(SESSION), 556) == (100.0, True)
    assert book.price_at(Contract("CE", EXPIRY, 23550), day_offset(SESSION), 557) == (90.0, True)
    assert sorted(book.bars(Contract("CE", EXPIRY, 23550), day_offset(SESSION))) == [557]
    assert book.price_at(Contract("PE", EXPIRY, 23500), day_offset(SESSION), 556) == (50.0, True)


def test_round_trip_costs_charge_stt_on_the_sell_and_stamp_on_the_buy():
    """The cost formula: two orders' brokerage, exchange + SEBI on turnover, STT on the sell, stamp on the buy, GST."""

    # Rs 20 x 2 orders, + 18% GST on brokerage/exchange/SEBI, + STT 0.15% of the
    # sell value, + stamp 0.003% of the buy value.
    cost = round_trip_costs(100.0, 120.0, 65, 20.0)
    turnover = (100.0 + 120.0) * 65
    expected = (40 + turnover * 0.0003503 + turnover * 1e-6
                + 120.0 * 65 * 0.0015 + 100.0 * 65 * 0.00003
                + 0.18 * (40 + turnover * 0.0003503 + turnover * 1e-6))
    assert cost == pytest.approx(expected)


def test_candles_carry_volume_for_one_contract_in_time_order():
    """A VWAP strategy reads the same candle shape here as from the live Dhan feed."""

    rows = frame([
        ("CE", 23500, 557, 101, 104, 100, 103, 1.0),
        ("PE", 23500, 556, 90, 91, 89, 90, 1.0),
        ("CE", 23500, 556, 100, 102, 99, 101, 1.0),
    ]).assign(volume=[20.0, 999.0, 10.0])
    candles = OptionBook(rows).candles(Contract("CE", EXPIRY, 23500), day_offset(SESSION))
    assert list(candles["timestamp"]) == [pd.Timestamp("2025-01-06 09:16"), pd.Timestamp("2025-01-06 09:17")]
    assert candles["volume"].tolist() == [10.0, 20.0]
    assert candles["close"].tolist() == [101.0, 103.0]


def test_candles_refuse_a_book_loaded_without_volume(book):
    with pytest.raises(ValueError, match="with_volume"):
        book.candles(Contract("CE", EXPIRY, 23500), day_offset(SESSION))


def test_volume_is_loaded_from_the_files_only_on_request(tmp_path):
    header = "timestamp,open,high,low,close,volume,oi,strike_price,expiry_date\n"
    line = "2025-01-06 09:16:00,100,102,99,101,650,1000,23500,2025-01-09\n"
    for suffix in ("CALL", "PUT"):
        (tmp_path / f"nifty_1m_WEEK_ATM_{suffix}.csv").write_text(header + line, encoding="utf-8")
    assert "volume" not in load_option_frame(tmp_path).columns
    assert load_option_frame(tmp_path, with_volume=True)["volume"].tolist() == [650.0, 650.0]

    (tmp_path / "nifty_1m_WEEK_ATM_PUT.csv").write_text(
        header.replace("volume,", "") + line.replace("650,", ""), encoding="utf-8")
    with pytest.raises(KeyError):
        load_option_frame(tmp_path, with_volume=True)
