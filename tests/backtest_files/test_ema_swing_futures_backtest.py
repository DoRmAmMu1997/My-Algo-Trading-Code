"""The EMA Swing replay: when it decides, how it fills, and what a trade costs.

The rule is replaced by a list of ready answers in most tests, so each test day can be
built by hand and every expected price can be read off it.
"""

from __future__ import annotations

from datetime import date

import ema_swing_futures_backtest as backtest
import numpy as np
import pandas as pd
import pytest

LOGIC = backtest.LOGIC
CONFIG = LOGIC.EMASwingConfig()
DAYS = ("2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07")  # Monday to Thursday


def minutes(price: float = 1000.0, days=DAYS) -> pd.DataFrame:
    """Flat 1-minute candles for whole trading days."""

    stamps = [t for day in days for t in pd.date_range(f"{day} 09:15", periods=375, freq="1min")]
    return pd.DataFrame({"timestamp": stamps, "open": price, "high": price, "low": price, "close": price})


def change(frame: pd.DataFrame, when: str, **prices: float) -> None:
    """Overwrite one minute, for example ``change(frame, "2027-01-04 10:07", low=980.0)``."""

    row = frame["timestamp"] == pd.Timestamp(when)
    assert row.sum() == 1
    for column, value in prices.items():
        frame.loc[row, column] = value


def replay(frame: pd.DataFrame, answers: dict[str, tuple], monkeypatch) -> list:
    """Run with ready answers: candle start -> ("LONG", stop) to enter, or "EXIT" to leave."""

    run = backtest.Replay("NIFTY", frame, 65, CONFIG)
    starts = [f"{t:%Y-%m-%d %H:%M}" for t in run.frame["timestamp"]]
    wanted = np.array([start in answers for start in starts])
    run.crossed = wanted
    run.holds = dict.fromkeys(("LONG", "SHORT"), ~wanted)

    def ask(bar, fresh, holding):
        answer = next((answers[s] for s in starts[bar - fresh + 1 : bar + 1] if s in answers), None)
        if answer is None or (answer == "EXIT") != bool(holding):
            return LOGIC.SwingDecision("HOLD", "NO_SIGNAL")
        if answer == "EXIT":
            return LOGIC.SwingDecision("EXIT", "EMA_PATTERN_BROKEN")
        return LOGIC.SwingDecision("ENTER", "EMA_CROSSOVER", direction=answer[0], stop=answer[1])

    monkeypatch.setattr(run, "_ask", ask)
    return run.run()


def test_candles_are_decided_when_they_close_and_the_last_two_next_morning():
    run = backtest.Replay("NIFTY", minutes(days=DAYS[:2]), 65, CONFIG)
    moments = [(f"{run.stamp.iloc[minute]:%d %H:%M}", f"{run.frame['timestamp'].iloc[bar]:%H:%M}", fresh)
               for minute, bar, fresh in run.decisions()]
    assert moments[0] == ("04 09:30", "09:15", 1)
    assert moments[22:25] == [("04 15:00", "14:45", 1), ("05 09:15", "15:15", 2), ("05 09:30", "09:15", 1)]
    assert len(moments) == 23 + 1 + 23  # the last evening's candles have no morning yet


def test_entry_fills_at_the_next_minutes_open_and_a_break_closes_the_trade(monkeypatch):
    frame = minutes()
    change(frame, "2027-01-04 10:15", open=1002.0)
    change(frame, "2027-01-05 11:00", open=1030.0, high=1030.0)
    (trade,) = replay(frame, {"2027-01-04 10:00": ("LONG", 990.0), "2027-01-05 10:45": "EXIT"}, monkeypatch)
    assert (str(trade.entry_time), trade.entry_spot) == ("2027-01-04 10:15:00", 1002.0)
    assert (trade.stop, trade.target) == (990.0, 1002.0 + 6 * 12)
    assert (str(trade.exit_time), trade.exit_spot) == ("2027-01-05 11:00:00", 1030.0)
    assert trade.reason == "EMA_PATTERN_BROKEN"


@pytest.mark.parametrize(
    ("direction", "stop", "minute", "price", "reason"),
    [
        ("LONG", 990.0, {"low": 989.0}, 990.0, "STOP"),
        ("LONG", 990.0, {"high": 1061.0}, 1060.0, "TARGET"),
        ("SHORT", 1010.0, {"high": 1011.0}, 1010.0, "STOP"),
        ("SHORT", 1010.0, {"low": 939.0}, 940.0, "TARGET"),
        ("LONG", 990.0, {"low": 989.0, "high": 1061.0}, 990.0, "STOP"),  # both in one minute
    ],
)
def test_levels_fill_at_their_own_price_inside_the_day(direction, stop, minute, price, reason, monkeypatch):
    frame = minutes()
    change(frame, "2027-01-04 12:34", **minute)
    (trade,) = replay(frame, {"2027-01-04 10:00": (direction, stop)}, monkeypatch)
    assert (str(trade.exit_time), trade.exit_spot, trade.reason) == ("2027-01-04 12:34:00", price, reason)


def test_an_overnight_gap_fills_at_the_mornings_price(monkeypatch):
    frame = minutes()
    frame.loc[frame["timestamp"] >= "2027-01-05", ["open", "high", "low", "close"]] = 950.0
    (trade,) = replay(frame, {"2027-01-04 10:00": ("LONG", 990.0)}, monkeypatch)
    assert (str(trade.exit_time), trade.exit_spot, trade.reason) == ("2027-01-05 09:15:00", 950.0, "STOP")


def test_nobody_watches_between_1515_and_1530(monkeypatch):
    frame = minutes()
    change(frame, "2027-01-04 15:20", low=900.0)
    assert replay(frame, {"2027-01-04 10:00": ("LONG", 990.0)}, monkeypatch) == []  # still open at the end


def test_a_late_signal_opens_next_morning_unless_the_price_is_past_the_stop(monkeypatch):
    signal = {"2027-01-04 15:00": ("LONG", 990.0), "2027-01-05 12:00": "EXIT"}
    (trade,) = replay(minutes(), signal, monkeypatch)
    assert str(trade.entry_time) == "2027-01-05 09:15:00"
    gapped = minutes()
    change(gapped, "2027-01-05 09:15", open=985.0)
    assert replay(gapped, signal, monkeypatch) == []


def test_a_contract_ends_at_1510_on_its_last_day(monkeypatch):
    days = ("2027-01-22", "2027-01-25", "2027-01-27")  # the 26th is a holiday, so expiry is the 25th
    (trade,) = replay(minutes(days=days), {"2027-01-22 10:00": ("LONG", 990.0)}, monkeypatch)
    assert (trade.expiry, str(trade.exit_time), trade.reason) == (date(2027, 1, 25), "2027-01-25 15:10:00", "EXPIRY")


def test_no_new_trade_while_a_split_is_in_the_history(monkeypatch):
    frame = minutes()
    frame.loc[frame["timestamp"] < "2027-01-05", ["open", "high", "low", "close"]] = 2000.0
    assert replay(frame, {"2027-01-06 10:00": ("LONG", 990.0)}, monkeypatch) == []


def test_skipping_quiet_candles_never_skips_a_trade():
    """The replay asks the rule only where something can happen; asking everywhere must agree."""

    rng = np.random.default_rng(11)
    days = pd.bdate_range("2026-06-01", periods=60)
    frame = minutes(days=[f"{day:%Y-%m-%d}" for day in days])
    walk = 1000 * np.exp(np.cumsum(rng.normal(0, 0.0006, len(frame))))
    frame["open"] = np.r_[walk[0], walk[:-1]]
    frame["close"] = walk
    frame["high"], frame["low"] = frame[["open", "close"]].max(axis=1), frame[["open", "close"]].min(axis=1)
    quick = backtest.Replay("NIFTY", frame, 65, CONFIG)
    thorough = backtest.Replay("NIFTY", frame, 65, CONFIG)
    thorough.crossed = np.ones_like(thorough.crossed)
    thorough.holds = {side: np.zeros_like(held) for side, held in thorough.holds.items()}
    trades = quick.run()
    assert len(trades) > 5
    assert trades == thorough.run()


def test_future_premium_costs_a_long_and_pays_a_short():
    assert backtest.future_price(26000.0, date(2027, 1, 5), date(2027, 1, 25), 6.5) == pytest.approx(26092.6, abs=0.1)
    assert backtest.future_price(26000.0, date(2027, 1, 25), date(2027, 1, 25), 6.5) == 26000.0
    for direction, sign in (("LONG", -1), ("SHORT", 1)):
        trade = backtest.SwingTrade(
            "NIFTY", direction, 65, date(2027, 1, 25), pd.Timestamp("2027-01-05 10:00"), 26000.0, 1.0, 2.0,
            pd.Timestamp("2027-01-10 10:00"), 26000.0, "X")
        spot, future, net = backtest.trade_rupees(trade, backtest.Settings())
        assert spot == 0.0
        assert future == pytest.approx(sign * 26000 * 0.065 * 5 / 365 * 65)
        assert net < future


def test_charges_match_the_worked_example():
    assert backtest.charges(1_690_000, 1_695_000, 20.0) == pytest.approx(1006, abs=2)


def test_report_shows_every_instrument_and_what_was_not_tested(tmp_path, monkeypatch):
    frame = minutes()
    frame.to_csv(tmp_path / "nifty_renko_futures_5y_1min_data.csv", index=False)
    monkeypatch.setattr(backtest, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(backtest, "setup_logging", lambda prefix: None)
    monkeypatch.setattr(backtest, "ROOT_DIR", tmp_path)
    (tmp_path / "dependencies").mkdir()
    (tmp_path / "dependencies" / "all_instrument 1.csv").write_text(
        "EXCH_ID,SEGMENT,SECURITY_ID,INSTRUMENT,UNDERLYING_SECURITY_ID,UNDERLYING_SYMBOL,SYMBOL_NAME,LOT_SIZE,"
        "SM_EXPIRY_DATE\nNSE,D,54749,FUTIDX,26000,NIFTY,N,65.0,2027-01-25\n"
        "NSE,D,55032,FUTSTK,1660,ITC,I,1975.0,2027-01-25\n", encoding="utf-8")
    trade = backtest.SwingTrade("NIFTY", "LONG", 65, date(2027, 1, 25), pd.Timestamp("2027-01-04 10:15"), 1000.0,
                                990.0, 1060.0, pd.Timestamp("2027-01-05 11:00"), 1030.0, "TARGET")
    monkeypatch.setattr(backtest.Replay, "run", lambda self, start=None: [trade])
    assert backtest.main(["--instruments", "NIFTY,ITC,NOSUCH", "--data-dir", str(tmp_path), "--tag", "unit"]) == 0
    summary = (tmp_path / "ema_swing_futures_unit_summary.txt").read_text(encoding="utf-8")
    assert "NIFTY LONG: n=    1" in summary
    assert "NOT TESTED             : ITC (no data file)" in summary
    assert "NOT TESTED             : NOSUCH (no futures found)" in summary
    table = pd.read_csv(tmp_path / "ema_swing_futures_unit_trades.csv")
    assert table.loc[0, ["spot_rs", "nights"]].tolist() == [30.0 * 65, 1]
    monkeypatch.setattr(backtest.Replay, "run", lambda self, start=None: [])
    assert backtest.main(["--instruments", "NIFTY", "--data-dir", str(tmp_path), "--tag", "none"]) == 0
    assert "Trades: 0" in (tmp_path / "ema_swing_futures_none_summary.txt").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        backtest.main(["--lots", "0"])
