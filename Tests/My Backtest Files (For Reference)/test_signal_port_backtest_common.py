"""Tests for the shared replay harness of the fourteen ATM port backtests.

A scripted fake engine stands in for a real strategy, so each test pins one
rule of the live worker the harness must copy: decisions only on completed
bars from 09:25, fills at the next minute's open, the 15:15 square-off, the
daily max-loss switch, and the ATM next-next-expiry option P&L.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import signal_port_backtest_common as harness
from expired_option_book import Contract, OptionBook, day_offset, round_trip_costs

DAY1, DAY2 = date(2025, 1, 6), date(2025, 1, 7)
EXPIRY = date(2025, 1, 16)


def spot_minutes(day: date, start_price: float = 23500.0, step: float = 1.0) -> pd.DataFrame:
    """A full 09:15-15:29 session of 1-minute candles rising by ``step`` a minute."""

    rows = []
    base = datetime.combine(day, datetime.min.time()) + timedelta(hours=9, minutes=15)
    for i in range(375):
        price = start_price + i * step
        rows.append((base + timedelta(minutes=i), price, price + 0.5, price - 0.5, price + 0.25))
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])


@dataclass
class Decision:
    """The shape every real engine's decision has (only the fields the harness reads)."""

    action: str = "HOLD"
    entry_underlying: float = 0.0
    stop_underlying: float = 0.0
    target_underlying: float = 0.0
    exit_reason: str = ""
    reason: str = ""


@dataclass
class Position:
    """Stand-in for a strategy's PositionContext; the harness builds it with these keywords."""

    direction: str
    entry_underlying: float
    stop_underlying: float
    target_underlying: float


class ScriptedEngine:
    """Returns a scripted action for the bar whose START time is listed."""

    def __init__(self, script: dict[str, str]) -> None:
        """``script`` maps "YYYY-MM-DD HH:MM" (a bar's START time) to the action to return."""

        self.script = script
        # Every call is recorded as (bar start time, was a position passed in?).
        self.seen: list[tuple[pd.Timestamp, bool]] = []

    def minimum_history_bars(self) -> int:
        """Ask for just one bar, so the very first completed bar is already evaluated."""

        return 1

    def evaluate_candle(self, frame: pd.DataFrame, position=None) -> Decision:
        """Return the scripted action for the newest bar (HOLD while in a trade unless it is EXIT)."""

        # Remember what was asked (bar time, in a trade or not) so tests can check it.
        stamp = frame["timestamp"].iloc[-1]
        self.seen.append((stamp, position is not None))
        action = self.script.get(f"{stamp.date()} {stamp:%H:%M}", "HOLD")
        if position is not None and action != "EXIT":
            return Decision()
        return Decision(action=action, entry_underlying=float(frame["close"].iloc[-1]),
                        stop_underlying=1.0, target_underlying=99999.0, exit_reason="SCRIPTED_EXIT")


def run(spot: pd.DataFrame, script: dict[str, str], book: OptionBook | None = None, **settings):
    """Replay ``spot`` through a ScriptedEngine; returns (trades, notes, engine).

    The frame builder just hands the window back, so the fake engine sees the
    raw 5-minute bars exactly as a real builder would receive them.
    """

    engine = ScriptedEngine(script)
    trades, notes = harness.replay_signal_engine(
        harness.resample_complete(spot, 5), harness.SpotTape(spot), book,
        make_engine=lambda: engine, build_frame=lambda window: window.reset_index(drop=True),
        make_position=Position, settings=harness.RunSettings(**settings),
    )
    return trades, notes, engine


def test_resample_keeps_only_buckets_with_every_minute():
    """A 5-minute bar missing even one minute is dropped, exactly like the master's resampler."""

    spot = spot_minutes(DAY1)
    spot = spot[spot["timestamp"] != pd.Timestamp("2025-01-06 09:22")]  # hole in the 09:20 bucket
    bars = harness.resample_complete(spot, 5)
    starts = bars["timestamp"].dt.strftime("%H:%M").tolist()
    assert starts[:3] == ["09:15", "09:25", "09:30"]  # 09:20 dropped, like resample_ohlc_from_1m
    first = bars.iloc[0]
    assert (first["open"], first["close"]) == (23500.0, 23504.25)
    assert first["high"] == 23504.5 and first["low"] == 23499.5


def test_first_decision_is_the_bar_completing_at_0925_and_fills_at_the_next_open():
    """The first decision is the bar completing at 09:25, and orders fill at the next minute's open."""

    spot = spot_minutes(DAY1)
    trades, _, engine = run(spot, {"2025-01-06 09:20": "ENTER_LONG", "2025-01-06 10:00": "EXIT"})
    # No decision on the 09:15 bar (it completes at 09:20, before the 09:25 start).
    assert engine.seen[0][0] == pd.Timestamp("2025-01-06 09:20")
    (trade,) = trades
    assert (trade.direction, trade.entry_minute, trade.exit_minute) == ("LONG", 9 * 60 + 25, 10 * 60 + 5)
    assert trade.entry_spot == 23510.0  # open of 09:25 = 23500 + 10 minutes
    assert trade.exit_spot == 23550.0
    assert trade.spot_points == pytest.approx(40.0)
    assert trade.exit_reason == "SCRIPTED_EXIT"


def test_a_short_earns_when_spot_falls_and_the_engine_sees_the_position():
    """A SHORT earns when spot falls, and the engine is told about the open trade on every later bar."""

    spot = spot_minutes(DAY1, step=-1.0)
    trades, _, engine = run(spot, {"2025-01-06 10:00": "ENTER_SHORT", "2025-01-06 10:30": "EXIT"})
    (trade,) = trades
    assert trade.direction == "SHORT" and trade.spot_points == pytest.approx(30.0)
    in_trade = [stamp for stamp, has_position in engine.seen if has_position]
    assert in_trade[0] == pd.Timestamp("2025-01-06 10:05") and in_trade[-1] == pd.Timestamp("2025-01-06 10:30")


def test_square_off_at_1515_beats_a_decision_and_stops_the_day():
    """At 15:15 the square-off runs before any strategy decision, and nothing is evaluated after it."""

    spot = spot_minutes(DAY1)
    trades, _, engine = run(spot, {"2025-01-06 14:00": "ENTER_LONG", "2025-01-06 15:10": "EXIT"})
    (trade,) = trades
    assert (trade.exit_minute, trade.exit_reason) == (15 * 60 + 15, "SQUARE_OFF")
    assert max(stamp for stamp, _ in engine.seen) == pd.Timestamp("2025-01-06 15:05")


def test_a_trade_never_carries_overnight_even_when_the_day_ends_early():
    """A day whose data stops early still closes its trade that day, at the last print."""

    day1 = spot_minutes(DAY1).iloc[:300]  # data stops at 14:14
    spot = pd.concat([day1, spot_minutes(DAY2)], ignore_index=True)
    trades, _, _ = run(spot, {"2025-01-06 13:00": "ENTER_LONG"})
    (trade,) = trades
    assert trade.session == DAY1 and trade.exit_reason == "SQUARE_OFF"
    assert trade.exit_spot == day1["close"].iloc[-1]  # the day's last print


def test_each_session_gets_a_fresh_engine_like_a_daily_master_run():
    """Engine state never carries overnight: every session is evaluated by a newly built engine."""

    spot = pd.concat([spot_minutes(DAY1), spot_minutes(DAY2)], ignore_index=True)
    built: list[ScriptedEngine] = []

    def make_engine() -> ScriptedEngine:
        """Build a new engine and remember it, so the test can see which one judged which day."""

        built.append(ScriptedEngine({}))
        return built[-1]

    harness.replay_signal_engine(
        harness.resample_complete(spot, 5), harness.SpotTape(spot), None,
        make_engine=make_engine, build_frame=lambda window: window.reset_index(drop=True),
        make_position=Position, settings=harness.RunSettings(),
    )
    # The engine that judged DAY2 never saw a DAY1 decision, and vice versa.
    day_engines = [e for e in built if e.seen]
    assert [{stamp.date() for stamp, _ in e.seen} for e in day_engines] == [{DAY1}, {DAY2}]


def option_book(premiums: dict[int, float], right: str = "CE", strike: int = 23500) -> OptionBook:
    """One contract on DAY1 whose price at each minute is ``premiums[minute]`` (a flat bar)."""

    rows = [{"session": day_offset(DAY1), "minute": m, "expiry": day_offset(EXPIRY), "strike": strike // 50,
             "open": p, "high": p, "low": p, "close": p, "oi": 0.0, "right": 0 if right == "CE" else 1}
            for m, p in premiums.items()]
    return OptionBook(pd.DataFrame(rows))


def test_option_pnl_prices_the_atm_contract_with_slippage_and_costs():
    """A LONG buys the ATM CE of the folder's expiry; its rupee P&L includes slippage and costs."""

    spot = spot_minutes(DAY1, step=0.0)  # flat at 23500 -> ATM 23500
    entry, exit_ = 9 * 60 + 25, 10 * 60 + 5
    book = option_book({m: (100.0 if m < exit_ else 120.0) for m in range(555, 930)})
    trades, notes, _ = run(spot, {"2025-01-06 09:20": "ENTER_LONG", "2025-01-06 10:00": "EXIT"}, book)
    (trade,) = trades
    assert trade.contract == Contract("CE", EXPIRY, 23500)
    assert (trade.entry_premium, trade.exit_premium) == (100.0, 120.0)
    row = harness.trades_table(trades, harness.RunSettings()).iloc[0]
    buy, sell = 100.0 * 1.005, 120.0 * 0.995
    assert row["net_rs"] == pytest.approx(round((sell - buy) * 65 - round_trip_costs(buy, sell, 65, 20.0), 2))
    assert entry == trade.entry_minute and notes["no_option_data"] == 0


def test_max_loss_marks_the_open_option_and_stops_the_day():
    """The kill switch marks the option minute by minute, exits at the next open, and halts the day."""

    spot = spot_minutes(DAY1, step=0.0)
    # The CE collapses from 100 to 20 at 10:00 -> about Rs 5,200 down on 65 units.
    book = option_book({m: (100.0 if m < 600 else 20.0) for m in range(555, 930)})
    trades, notes, engine = run(spot, {"2025-01-06 09:20": "ENTER_LONG", "2025-01-06 11:00": "ENTER_LONG"},
                                book, max_loss=5000.0)
    (trade,) = trades
    assert trade.exit_reason == "MAX_LOSS" and trade.exit_minute == 601
    assert notes["max_loss_days"] == 1
    assert max(stamp for stamp, _ in engine.seen) < pd.Timestamp("2025-01-06 10:00")  # halted


def test_booked_losses_alone_stop_the_day_even_when_flat():
    """Once booked losses reach the limit, no new entry is taken, just as live (realised + open, open = 0)."""

    spot = spot_minutes(DAY1, step=0.0)
    # The CE drops from 100 to 20 while held; the engine's own EXIT books about -Rs 5,300.
    book = option_book({m: (100.0 if m < 600 else 20.0) for m in range(555, 930)})
    script = {"2025-01-06 09:20": "ENTER_LONG", "2025-01-06 09:55": "EXIT", "2025-01-06 11:00": "ENTER_LONG"}
    # The limit sits above every open mark before 10:00, so only the booked loss can breach it.
    trades, notes, engine = run(spot, script, book, max_loss=5200.0)
    (trade,) = trades  # the 11:00 entry never happens
    assert trade.exit_reason == "SCRIPTED_EXIT"
    assert notes["max_loss_days"] == 1
    assert max(stamp for stamp, _ in engine.seen) == pd.Timestamp("2025-01-06 09:55")  # halted after it


def test_missing_option_data_still_reports_spot_points():
    """A trade the folder cannot price still counts in spot points, with blank rupee columns."""

    spot = spot_minutes(DAY1)
    # The folder has this session, but not the ATM strike the worker would buy.
    book = option_book({600: 50.0}, strike=30000)
    trades, notes, _ = run(spot, {"2025-01-06 09:20": "ENTER_LONG", "2025-01-06 10:00": "EXIT"}, book)
    assert trades[0].contract is None and notes["no_option_data"] == 1
    table = harness.trades_table(trades, harness.RunSettings())
    assert pd.isna(table["net_rs"].iloc[0]) and table["spot_points"].iloc[0] == pytest.approx(40.0)


def test_max_drawdown_and_stats_line_handle_edge_cases():
    """Drawdown and the stats line cope with empty input, a loss from the start, and no losing trade."""

    assert harness.max_drawdown(pd.Series([], dtype=float).to_numpy()) == 0.0
    assert harness.max_drawdown(pd.Series([100.0, -30.0, -50.0, 40.0]).to_numpy()) == 80.0
    assert harness.max_drawdown(pd.Series([-10.0, -5.0]).to_numpy()) == 15.0  # peak floored at zero
    assert harness.stats_line(pd.Series([], dtype=float), "") == "no trades"
    assert "PF=  n/a" in harness.stats_line(pd.Series([5.0, 7.0]), "")


def test_every_port_spec_resolves_to_its_engine_and_matches_the_master_defaults():
    """Each per-strategy script names an engine, builder, position and config that exist."""

    backtests = Path(harness.SCRIPT_DIR)
    specs = []
    for path in sorted(backtests.glob("*_backtest.py")):
        if "run_port_backtest(SPEC)" not in path.read_text(encoding="utf-8"):
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        specs.append(module.SPEC)
    assert len(specs) == 14
    for spec in specs:
        module = harness.load_module(spec.module_path)
        for attr in (spec.engine_attr, spec.build_attr, spec.position_attr, spec.config_attr):
            assert hasattr(module, attr), (spec.key, attr)
        try:
            engine = getattr(module, spec.engine_attr)(getattr(module, spec.config_attr)())
        except ImportError:
            # Only ML Ensemble has an optional dependency (scikit-learn), which
            # CI does not install; its names were still checked above.
            assert spec.key == "ml_ensemble"
            continue
        assert engine.minimum_history_bars() > 0


def test_every_registered_backtest_script_exists():
    """Every `algo.py backtest --strategy` name points at a file that exists."""

    algo = harness.load_module(harness.ROOT_DIR / "algo.py")
    for name, relative in algo.BACKTEST_SCRIPTS.items():
        assert (harness.ROOT_DIR / relative).is_file(), name
