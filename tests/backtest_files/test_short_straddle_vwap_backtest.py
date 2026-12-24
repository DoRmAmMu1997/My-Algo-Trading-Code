"""The Short Straddle VWAP replay, checked on small hand-built trading days."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
import short_straddle_vwap_backtest as backtest
from expired_option_book import STRIKE_STEP, OptionBook, day_offset, round_trip_costs

DAY = date(2025, 1, 6)
EXPIRY = date(2025, 1, 9)
SESSION = day_offset(DAY)
# No friction, so rupees can be checked by eye. One unit per leg.
FREE = backtest.Settings(qty=1, slippage_pct=0.0, brokerage=0.0, max_loss=0.0)


def minute(clock: str) -> int:
    """``"09:20"`` as minutes after midnight (560), the form the backtest uses."""

    hours, minutes = clock.split(":")
    return int(hours) * 60 + int(minutes)


def make_book(strikes: dict[int, dict[str, float]]) -> OptionBook:
    """``{strike: {"09:15": price}}``: each 5-min bar is flat at that price in BOTH legs."""

    rows = []
    for strike, bars in strikes.items():
        for start, price in bars.items():
            for offset in range(5):
                for right in (0, 1):
                    rows.append({
                        "session": SESSION, "minute": minute(start) + offset, "expiry": day_offset(EXPIRY),
                        "strike": strike // STRIKE_STEP, "open": price, "high": price, "low": price,
                        "close": price, "oi": 1.0, "volume": 100.0, "right": right,
                    })
    return OptionBook(pd.DataFrame(rows))


def replay(book, spot=23510.0, settings=FREE):
    """Replay the test day. ``spot`` is one fixed NIFTY price, or a function of the minute."""

    notes = backtest.new_notes()
    spot_at = spot if callable(spot) else (lambda _minute: spot)
    return backtest.replay_day(book, SESSION, spot_at, settings, notes), notes


def test_sells_below_vwap_buys_back_above_and_fills_after_the_candle_closes():
    book = make_book({23500: {"09:15": 100, "09:20": 90, "09:25": 80, "09:30": 120, "09:35": 125, "09:40": 125}})
    trades, _ = replay(book)

    first = trades[0]
    # The 09:20 candle closes below VWAP at 09:25, so the fill is 09:25's open: 80.
    assert (first.entry_minute, first.ce_entry, first.pe_entry) == (minute("09:25"), 80.0, 80.0)
    # The 09:30 candle closes above it at 09:35, so the fill is 09:35's open: 125.
    assert (first.exit_minute, first.ce_exit, first.exit_reason) == (minute("09:35"), 125.0, "SIGNAL")
    assert backtest.trade_rupees(first, FREE)[0] == pytest.approx(2 * (80 - 125))
    assert len(trades) == 1  # above VWAP ever since, so no re-entry


def test_strike_is_locked_in_the_trade_and_repicked_when_flat():
    book = make_book({
        23500: {"09:15": 100, "09:20": 90, "09:25": 120, "09:30": 120, "09:35": 120},
        23600: {"09:15": 100, "09:20": 100, "09:25": 100, "09:30": 80, "09:35": 80},
    })
    trades, _ = replay(book, spot=lambda at: 23510.0 if at <= minute("09:25") else 23610.0)

    assert [(t.ce.strike, t.entry_minute, t.exit_minute) for t in trades] == [
        (23500, minute("09:25"), minute("09:30")),  # exits on ITS strike, though NIFTY moved
        (23600, minute("09:35"), minute("15:15")),
    ]
    assert trades[1].exit_reason == "TIME_CUTOFF"
    assert trades[1].stale  # no candle at 15:15, so the last known price was used


def test_the_daily_loss_limit_closes_the_trade_and_ends_the_day():
    book = make_book({23500: {"09:15": 100, "09:20": 90, "09:25": 90, "09:30": 85, "09:35": 80}})
    # A spike inside the 09:25 candle, over before that candle closes.
    spike = minute("09:27")
    keys = [i for i, m in enumerate(book._minutes) if m == spike]
    book._values[keys, 3] = 160.0
    settings = backtest.Settings(qty=1, slippage_pct=0.0, brokerage=0.0, max_loss=100.0)
    trades, notes = replay(book, settings=settings)

    assert [(t.exit_minute, t.exit_reason) for t in trades] == [(minute("09:28"), "MAX_LOSS")]
    assert notes["max_loss_days"] == 1  # and the 09:30/09:35 re-entry signals were ignored


def test_missing_data_is_counted_not_guessed():
    """Four kinds of gap, each ending up in its own counter of the report."""

    trades, notes = replay(make_book({23500: {"09:15": 100, "09:20": 90}}))
    assert trades[0].exit_reason == "TIME_CUTOFF"  # no exit signal could be computed
    assert notes["held_candles_without_data"] == 69  # every candle from 09:25 to 15:05

    trades, notes = replay(make_book({23500: {"09:15": 100}}), spot=lambda _at: None)
    assert trades == []
    assert notes["candles_without_data"] == 71

    trades, notes = replay(make_book({23500: {"09:30": 100, "09:35": 90}}))
    assert notes["entries_with_late_vwap"] == 1

    notes = backtest.new_notes()
    assert backtest.replay_day(make_book({23500: {"09:15": 1}}), SESSION + 1, lambda _m: 1.0, FREE, notes) == []
    assert notes["days_without_options"] == 1


def test_slippage_and_charges_both_make_the_result_worse():
    """A trade that ends at its entry price is not free: both kinds of cost remain."""

    book = make_book({23500: {"09:15": 100, "09:20": 90, "09:25": 100, "09:30": 100}})
    settings = backtest.Settings(qty=65, slippage_pct=1.0, brokerage=20.0, max_loss=0.0)
    (trade,), _ = replay(book, settings=settings)
    assert trade.ce_entry == trade.ce_exit == 100.0

    gross, after_slippage, net = backtest.trade_rupees(trade, settings)

    assert gross == 0.0
    assert after_slippage == pytest.approx(-2 * (101 - 99) * 65)  # sold at 99, bought at 101, twice
    assert net == pytest.approx(after_slippage - 2 * round_trip_costs(101.0, 99.0, 65, 20.0))


def test_report_and_table_agree():
    book = make_book({23500: {"09:15": 100, "09:20": 90, "09:25": 80, "09:30": 120, "09:35": 125}})
    trades, notes = replay(book)
    table = backtest.trades_table(trades, FREE)
    assert table.loc[0, "gross_rs"] == -90.0
    assert not table.loc[0, "expiry_day"]
    summary = backtest.summarize(table, notes, FREE, sessions=1)
    assert "Trades                 : 1 (1.0 per day)" in summary
    assert "other days" in summary
    assert "Trades: 0" in backtest.summarize(table.iloc[0:0], notes, FREE, sessions=1)


def test_command_line_run_writes_the_three_files(tmp_path, monkeypatch):
    options = tmp_path / "options"
    options.mkdir()
    prices = {"09:15": 100, "09:20": 90, "09:25": 80, "09:30": 120, "09:35": 125}
    stamps = [pd.Timestamp(f"{DAY} {start}") + pd.Timedelta(minutes=i) for start in prices for i in range(5)]
    price = [value for value in prices.values() for _ in range(5)]
    for suffix in ("CALL", "PUT"):
        pd.DataFrame({
            "timestamp": stamps, "open": price, "high": price, "low": price, "close": price,
            "volume": 100, "oi": 1, "strike_price": 23500, "expiry_date": EXPIRY,
        }).to_csv(options / f"nifty_1m_WEEK_ATM_{suffix}.csv", index=False)
    spot = tmp_path / "spot.csv"
    pd.DataFrame({"timestamp": stamps, "open": 23510, "high": 23510, "low": 23510, "close": 23510}).to_csv(
        spot, index=False)
    monkeypatch.setattr(backtest, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(backtest, "setup_logging", lambda prefix: None)

    assert backtest.main(["--data", str(spot), "--options-dir", str(options), "--tag", "unit", "--max-loss", "0"]) == 0

    table = pd.read_csv(tmp_path / "nifty_short_straddle_vwap_unit_trades.csv")
    assert table[["strike", "entry_time", "exit_time"]].to_numpy().tolist() == [[23500, "09:25", "09:35"]]
    assert (tmp_path / "nifty_short_straddle_vwap_unit_daily.csv").exists()
    assert "Trades" in (tmp_path / "nifty_short_straddle_vwap_unit_summary.txt").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        backtest.main(["--lots", "0"])
