"""
Shared backtest harness for the fourteen ATM "signal generator port" strategies.

Which strategies
----------------
The master runs thirteen strategies ported from the TradingBot project (SMA
Crossover, Bollinger Bands, Keltner Squeeze, Mean Reversion Z-score, ML
Ensemble, Multi Timeframe, Opening Range Breakout, Parabolic SAR, RSI
Divergence, RSI Reversal, Stochastic Oscillator, Supertrend, Volatility
Breakout) plus the Regime Adaptive router through ONE worker factory
(``_build_signal_gen_worker_class`` in ``trading_runtime/workers/signal_gen.py``).
They differ only in the engine they plug in, so they share this harness and
each strategy's own script (``sma_crossover_backtest.py`` ...) only names its
engine.

Renko is not one of them, but ``renko_live_replay_backtest.py`` borrows the parts
that are the same for every option buyer: the candle loop, the fills, the costs,
the daily loss limit and the reports. It brings its own bricks and starts at 09:15
(``trading_start``).

Every one of those engines has the same four pieces, which is what lets one
harness drive them all:
- a ``<Name>Config`` dataclass of settings (its defaults equal the master's);
- ``build_<name>_with_indicators(candles, config)`` -> the candles plus the
  indicator and "setup" columns the engine reads;
- ``<Name>SignalEngine(config).evaluate_candle(frame, position=...)`` -> a
  decision whose ``action`` is HOLD, ENTER_LONG, ENTER_SHORT or EXIT;
- ``<Name>PositionContext(direction, entry/stop/target_underlying)`` -> how
  the worker tells the engine about an open trade.

What it replays, step by step (mirroring that live worker)
----------------------------------------------------------
1. NIFTY 1-minute candles are resampled to ``--timeframe`` minutes (5 by
   default, the live ``<PREFIX>_DERIVED_TIMEFRAME_MINUTES``) keeping ONLY bars
   whose every minute exists, exactly like ``resample_ohlc_from_1m``.
2. A decision happens when a bar completes. The worker sees only the last
   ``INTRADAY_LOOKBACK_DAYS`` (7) calendar days of candles, so the strategy
   frame is REBUILT from that trailing window at every decision. This is slow,
   but it is the only way an indicator that peeks at later bars (a swing
   point, say) cannot leak the future into the backtest.
3. The engine's ``evaluate_candle`` is called with the open position, if any,
   exactly as the worker does: in a trade only EXIT is honoured; flat, an
   ENTER_LONG buys the ATM CE and an ENTER_SHORT buys the ATM PE.
4. Trading rules from the worker: no decision before 09:25, a square-off at
   15:15 (which wins over a decision at the same minute), and a daily
   max-loss kill switch (3% of Rs 6,00,000) on realised plus open option P&L
   that stops the strategy for the rest of the day.

Fills
-----
An order is sent the moment a bar completes, so it fills at the OPEN of the
next 1-minute candle -- for spot and for the option alike. The engine's
stop/target levels decide WHEN to exit (on the completed bar's high/low), but
the fill is the market price at that moment, which is what the live worker
gets too. A gap past the stop therefore costs the gap.

Two P&L views
-------------
- Spot points: LONG earns exit - entry, SHORT entry - exit. Always available,
  and the cleanest read of the signal itself.
- Option rupees: the live worker buys the ATM option of the NEXT-NEXT expiry
  (the second expiry on or after today). Those premiums come from a folder
  fetched with ``--expiry-code 2`` (default ``expired_options/nifty_next_all``).
  Days without that data are reported in spot points only and counted.
  Slippage (``--slippage-pct`` each side), ``--brokerage`` per order and
  statutory charges are deducted.

Not modelled: the bid/ask-spread and liquidity gates (Regime Adaptive ships
with them ON live; the history has no quotes), and broker rejections.

Time is handled as plain integers throughout: a "session" is a day offset
from ``EPOCH`` and a "minute" is minutes after midnight (09:15 = 555), which
keeps every lookup a fast array search.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

# This file lives in `backtest_files/`; the strategies live in
# `signal_generators/`, and they import their helpers by bare name (`import
# misc_strategy_common`), which only works when the folder holding the helper is
# on sys.path. Put every folder a strategy
# or a sibling backtest imports from on sys.path once, here.
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
SIGNAL_GEN_DIR = ROOT_DIR / "signal_generators"
for _path in (SCRIPT_DIR, SIGNAL_GEN_DIR, SIGNAL_GEN_DIR / "regime_adaptive_strategy",
              SIGNAL_GEN_DIR / "cpr_strategy", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# (Imported after the sys.path setup above.)
from expired_option_book import (
    EPOCH,
    STRIKE_STEP,
    Contract,
    OptionBook,
    day_offset,
    load_option_frame,
    round_trip_costs,
    session_offsets,
)

OUTPUT_DIR = ROOT_DIR / "backtest_outputs"  # gitignored; every result file goes here
DEFAULT_DATA = OUTPUT_DIR / "nifty_renko_futures_5y_1min_data.csv"  # what `algo.py fetch-data` writes
DEFAULT_OPTIONS_DIR = OUTPUT_DIR / "expired_options" / "nifty_next_all"  # --expiry-code 2 download

TRADING_START = 9 * 60 + 25  # worker's default <PREFIX>_TRADING_START 09:25 (as minutes after midnight)
SQUARE_OFF = 15 * 60 + 15  # worker's default <PREFIX>_SQUARE_OFF 15:15
LOOKBACK_DAYS = 7  # INTRADAY_LOOKBACK_DAYS: how many calendar days the live shared store holds
DEFAULT_CAPITAL = 600_000.0  # <PREFIX>_STARTING_CAPITAL default
DEFAULT_MAX_LOSS_PCT = 0.03  # <PREFIX>_DAILY_MAX_LOSS_PCT default -> Rs 18,000 a day


@dataclass(frozen=True)
class PortSpec:
    """Everything that distinguishes one ported strategy (mirrors the master's spec table).

    The master's ``_SIGNAL_GEN_WORKER_SPECS`` lists, per strategy, the module
    and the NAMES of its engine, builder and position classes. This is the same
    idea: the harness looks the names up with ``getattr`` at run time.
    """

    key: str  # output-file stem, e.g. "sma_crossover" -> backtest_outputs/nifty_sma_crossover_*.csv
    display: str  # human name for logs and the summary, e.g. "SMA Crossover"
    module_path: Path  # the signal generator file
    engine_attr: str  # e.g. "SMACrossoverSignalEngine"
    build_attr: str  # e.g. "build_sma_crossover_with_indicators"
    position_attr: str  # e.g. "SMACrossoverPositionContext"
    config_attr: str  # e.g. "SMACrossoverConfig" (its defaults equal the master's)


@dataclass
class Trade:
    """One finished trade. Spot fields are always set; option fields may be None.

    Option fields stay None when the option folder has no price for the ATM
    contract that day -- the trade still counts in the spot-point results.
    """

    session: date  # the trading day of the entry
    direction: str  # LONG (bought the ATM CE) or SHORT (bought the ATM PE)
    reason: str  # the engine's own reason text for the entry
    entry_minute: int  # minutes after midnight of the entry fill
    entry_spot: float  # NIFTY at the entry fill
    exit_minute: int
    exit_spot: float
    exit_reason: str  # STOP / TARGET / OPPOSITE_SIGNAL / SQUARE_OFF / MAX_LOSS ...
    contract: Contract | None = None  # the option bought, when priced
    entry_premium: float | None = None
    exit_premium: float | None = None
    stale_fill: bool = False  # an option price came from an earlier minute
    extra: dict[str, Any] = field(default_factory=dict)  # strategy-specific columns for the CSV

    @property
    def spot_points(self) -> float:
        """NIFTY points earned in the trade's direction (a SHORT earns when spot falls)."""

        move = self.exit_spot - self.entry_spot
        return move if self.direction == "LONG" else -move


def load_module(path: Path) -> ModuleType:
    """Import a strategy file by path (the strategy folders are not packages).

    The module is registered in ``sys.modules`` under its file stem, so a
    later plain ``import <stem>`` (for example a strategy importing a shared
    helper) gets this same loaded copy instead of a second one.
    """

    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def load_spot(path: Path, start: date | None, end: date | None) -> pd.DataFrame:
    """Read the 1-minute NIFTY CSV, keeping warm-up days before ``start``.

    A few days before ``start`` are kept on purpose: the first decision of the
    requested period needs the same 7-day window of history the live worker
    would have had that morning.
    """

    frame = pd.read_csv(path, usecols=["timestamp", "open", "high", "low", "close"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.dropna().sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if start is not None:
        frame = frame[frame["timestamp"] >= pd.Timestamp(start - timedelta(days=LOOKBACK_DAYS + 3))]
    if end is not None:
        frame = frame[frame["timestamp"] < pd.Timestamp(end + timedelta(days=1))]
    return frame.reset_index(drop=True)


def resample_complete(ohlc: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """N-minute bars keeping only buckets whose every minute exists exactly once.

    Same result as the master's ``resample_ohlc_from_1m`` (which uses
    ``complete_minute_bucket_mask``), vectorised so five years take seconds.
    Bars are labelled with their START time: the 09:15 bar covers 09:15-09:19
    and is complete at 09:20.

    Why drop incomplete buckets: a bar missing a minute has a wrong high, low
    or close, and the live worker never evaluates one -- so neither do we.
    """

    if minutes <= 1:
        return ohlc.copy()
    stamps = ohlc["timestamp"]
    # Which bucket each minute belongs to (09:17 -> 09:15 for 5-minute bars) ...
    bucket = stamps.dt.floor(f"{minutes}min")
    # ... and its position inside that bucket (09:17 -> 2).
    offset = ((stamps - bucket) // pd.Timedelta(minutes=1)).astype(int)
    grouped = ohlc.assign(bucket=bucket, offset=offset).groupby("bucket", sort=True)
    bars = grouped.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                       close=("close", "last"), count=("offset", "size"), offsets=("offset", "sum"))
    # Sorted unique timestamps inside one bucket with N rows and offsets
    # summing to 0+1+...+(N-1) can only be the N exact minutes.
    complete = (bars["count"] == minutes) & (bars["offsets"] == minutes * (minutes - 1) // 2)
    bars = bars.loc[complete, ["open", "high", "low", "close"]].reset_index()
    return bars.rename(columns={"bucket": "timestamp"})


class SpotTape:
    """Fast 'price at session/minute' lookups on the 1-minute spot candles.

    Each candle gets one integer key, ``session * 2048 + minute`` (2048 is more
    than the 1440 minutes in a day, so keys never collide and sort in time
    order). A lookup is then one binary search.
    """

    def __init__(self, ohlc: pd.DataFrame) -> None:
        """Build the sorted key array once from 1-minute candles (already sorted by time).

        ``load_spot`` sorts and de-duplicates the candles, which is what keeps
        ``_keys`` sorted -- the binary search in ``open_at`` relies on that.
        """

        sessions = session_offsets(ohlc["timestamp"])
        minutes = ohlc["timestamp"].dt.hour * 60 + ohlc["timestamp"].dt.minute
        self._keys = sessions.to_numpy(np.int64) * 2048 + minutes.to_numpy(np.int64)
        self._open = ohlc["open"].to_numpy(float)
        self._close = ohlc["close"].to_numpy(float)

    def open_at(self, session: int, minute: int) -> float | None:
        """Open of the 1-minute candle at ``minute``, else the last earlier close that day.

        None only when the day has no candle at or before ``minute`` at all.
        """

        key = session * 2048 + minute
        at = int(np.searchsorted(self._keys, key))
        if at < len(self._keys) and self._keys[at] == key:
            return float(self._open[at])
        # No candle at exactly that minute: fall back to the previous one, but
        # only if it is from the SAME day (key // 2048 recovers the session).
        if at > 0 and self._keys[at - 1] // 2048 == session:
            return float(self._close[at - 1])
        return None


@dataclass
class RunSettings:
    """Knobs a run needs besides the strategy itself (CLI flags fill these in)."""

    timeframe: int = 5  # strategy bar size in minutes
    lot_size: int = 65  # NIFTY units per lot (65 since 2026)
    lots: int = 1  # lots per trade
    slippage_pct: float = 0.5  # percent of premium lost on EACH side of a trade
    brokerage: float = 20.0  # rupees per order
    max_loss: float = DEFAULT_CAPITAL * DEFAULT_MAX_LOSS_PCT  # daily kill switch, rupees


def _option_for(book: OptionBook | None, session: int, minute: int, spot: float,
                direction: str) -> tuple[Contract | None, float | None, bool]:
    """The ATM next-next-expiry option the worker would buy, and its fill price.

    Returns ``(contract, premium, stale)``; ``(None, None, False)`` when the
    folder cannot price it (no data that day, or the strike is missing).
    """

    if book is None:
        return None, None, False
    expiry = book.expiry_on(session)  # the --expiry-code 2 folder holds next week's expiry
    if expiry is None:
        return None, None, False
    # ATM = spot rounded to the nearest 50-point strike (23,526 -> 23,550).
    strike = int(round(spot / STRIKE_STEP) * STRIKE_STEP)
    # LONG means bullish -> buy a call; SHORT means bearish -> buy a put.
    contract = Contract("CE" if direction == "LONG" else "PE", expiry, strike)
    priced = book.price_at(contract, session, minute)
    if priced is None:
        return None, None, False
    return contract, priced[0], not priced[1]


def replay_signal_engine(
    bars: pd.DataFrame,
    tape: SpotTape,
    book: OptionBook | None,
    *,
    make_engine: Callable[[], Any],
    build_frame: Callable[[pd.DataFrame], pd.DataFrame],
    make_position: Callable[..., Any],
    settings: RunSettings,
    start: date | None = None,
    end: date | None = None,
    trading_start: int = TRADING_START,
) -> tuple[list[Trade], dict[str, int]]:
    """Walk completed bars and act on the engine exactly as the live worker does.

    ``bars``          resampled candles (from ``resample_complete``), oldest first;
    ``tape``          1-minute spot, for fill prices;
    ``book``          option premiums, or None for spot points only;
    ``make_engine``   builds a fresh engine at the start of every session (engines
                      may keep state, which must not carry overnight);
    ``build_frame``   turns a window of bars into the engine's input frame; None
                      means "nothing new", and the engine is not asked;
    ``make_position`` builds the strategy's position-context object;
    ``trading_start`` first decision, in minutes after midnight (09:25 for the ports).

    Returns the finished trades and a dict of counters for the report.
    """

    engine = make_engine()
    minimum_rows = int(engine.minimum_history_bars())
    stamps = bars["timestamp"]
    sessions = session_offsets(stamps).to_numpy()
    bar_starts = (stamps.dt.hour * 60 + stamps.dt.minute).to_numpy()
    # For every bar, the index of the first bar inside its 7-day window. The
    # live store fetches from (today - 7 days), so a bar's window starts at the
    # first bar whose session is >= its own session - 7.
    window_floor = sessions - LOOKBACK_DAYS
    window_lo = np.searchsorted(sessions, window_floor, side="left")
    qty = settings.lot_size * settings.lots

    trades: list[Trade] = []
    notes = {"decisions": 0, "max_loss_days": 0, "no_option_data": 0, "stale_option_fills": 0}
    open_trade: Trade | None = None
    position_ctx: Any = None  # what the engine is told about the open trade
    halted_session = -1  # a session where the worker has stopped (max loss / square-off)
    realized_today = 0.0  # booked option rupees today, for the kill switch
    current_session = -1
    first = day_offset(start) if start else None
    last = day_offset(end) if end else None

    def option_pnl(trade: Trade, exit_premium: float) -> float:
        """Net rupees of ``trade`` if it were sold at ``exit_premium`` now."""

        assert trade.entry_premium is not None  # callers only use it for priced trades
        buy = trade.entry_premium * (1 + settings.slippage_pct / 100)  # we pay a little more
        sell = exit_premium * (1 - settings.slippage_pct / 100)  # and receive a little less
        return (sell - buy) * qty - round_trip_costs(buy, sell, qty, settings.brokerage)

    def close_trade(trade: Trade, session: int, minute: int, reason: str) -> None:
        """Book ``trade``'s exit at ``minute`` (spot and, when priced, option)."""

        nonlocal open_trade, position_ctx, realized_today
        spot = tape.open_at(session, minute)
        trade.exit_minute = minute
        trade.exit_spot = spot if spot is not None else trade.entry_spot
        trade.exit_reason = reason
        if trade.contract is not None:
            priced = book.price_at(trade.contract, session, minute) if book else None
            if priced is not None:
                trade.exit_premium = priced[0]
                trade.stale_fill = trade.stale_fill or not priced[1]
                realized_today += option_pnl(trade, priced[0])
        trades.append(trade)
        open_trade, position_ctx = None, None

    def check_max_loss(session: int, upto_minute: int, from_minute: int) -> bool:
        """Mark the open option minute by minute; True if the kill switch fired.

        The live worker checks realised + open P&L every few seconds. Between
        two decisions we replay that on each 1-minute close of the option, and
        exit at the next minute's open the first time the day's total reaches
        ``-max_loss``.
        """

        if open_trade is None or open_trade.contract is None or book is None:
            return False  # an unpriced trade cannot be marked in rupees
        bars_today = book.bars(open_trade.contract, session)
        for minute in range(from_minute, upto_minute):
            bar = bars_today.get(minute)
            if bar is None:
                continue
            if realized_today + option_pnl(open_trade, bar[3]) <= -settings.max_loss:
                close_trade(open_trade, session, minute + 1, "MAX_LOSS")
                return True
        return False

    last_mark_minute = 0  # how far today the open option has been marked
    for i in range(len(bars)):
        session = int(sessions[i])
        if session != current_session:
            if open_trade is not None:
                # The previous session ran out of complete bars before 15:15 (a
                # short or patchy day). Live squares off at 15:15 regardless; the
                # price falls back to that day's last print.
                close_trade(open_trade, current_session, SQUARE_OFF, "SQUARE_OFF")
            # A new day: the kill switch and the marking start from zero, and the
            # engine is rebuilt -- the master is a fresh process every trading
            # day, so no engine state (an ML model, a "last signal" memory)
            # survives overnight live, and none may survive here either.
            current_session, realized_today, last_mark_minute = session, 0.0, trading_start
            engine = make_engine()
        if (first is not None and session < first) or (last is not None and session > last):
            continue  # outside --start/--end (bars before --start are warm-up only)
        if session == halted_session:
            continue  # the worker has stopped for the day
        decision_minute = int(bar_starts[i]) + settings.timeframe  # the bar has just completed
        if decision_minute < trading_start:
            continue  # before its start time the worker only waits
        # The live loop checks, in this order: max loss, then the clock, then the strategy.
        if check_max_loss(session, min(decision_minute, SQUARE_OFF), last_mark_minute):
            notes["max_loss_days"] += 1
            halted_session = session
            continue
        if open_trade is None and realized_today <= -settings.max_loss:
            # Flat, but the day's BOOKED losses alone have reached the limit: the
            # live `is_max_loss_breached` (realised + open, open = 0) stops the
            # worker here too, so no further entry is allowed today.
            notes["max_loss_days"] += 1
            halted_session = session
            continue
        last_mark_minute = decision_minute
        if decision_minute >= SQUARE_OFF:
            if open_trade is not None:
                close_trade(open_trade, session, SQUARE_OFF, "SQUARE_OFF")
            halted_session = session
            continue

        # Rebuild the strategy frame from ONLY the bars the live worker would
        # hold right now: the trailing 7-day window ending at this bar.
        window = bars.iloc[int(window_lo[i]) : i + 1]
        frame = build_frame(window)
        if frame is None or frame.empty or len(frame) < minimum_rows:
            continue  # not enough warm-up yet; the worker would also wait
        notes["decisions"] += 1
        decision = engine.evaluate_candle(frame, position=position_ctx)

        if open_trade is not None:
            # In a trade, the worker honours only an EXIT (never a second entry).
            if decision.action == "EXIT":
                close_trade(open_trade, session, decision_minute, decision.exit_reason or "SIGNAL_EXIT")
            continue
        if decision.action not in ("ENTER_LONG", "ENTER_SHORT"):
            continue
        spot = tape.open_at(session, decision_minute)
        if spot is None:
            continue
        direction = "LONG" if decision.action == "ENTER_LONG" else "SHORT"
        contract, premium, stale = _option_for(book, session, decision_minute, spot, direction)
        if contract is None:
            notes["no_option_data"] += 1  # still traded in spot points
        elif stale:
            notes["stale_option_fills"] += 1
        open_trade = Trade(
            session=date.fromordinal(EPOCH + session), direction=direction,
            reason=str(getattr(decision, "reason", "") or ""), entry_minute=decision_minute,
            entry_spot=spot, exit_minute=0, exit_spot=0.0, exit_reason="",
            contract=contract, entry_premium=premium, stale_fill=stale,
        )
        # The engine's stop/target are SPOT levels from its own decision; the
        # worker stores them on the position and passes them back every bar.
        position_ctx = make_position(
            direction=direction,
            entry_underlying=float(decision.entry_underlying),
            stop_underlying=float(decision.stop_underlying),
            target_underlying=float(getattr(decision, "target_underlying", 0.0) or 0.0),
        )
    if open_trade is not None:
        close_trade(open_trade, current_session, SQUARE_OFF, "SQUARE_OFF")  # data ended mid-trade
    return trades, notes


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def trades_table(trades: list[Trade], settings: RunSettings) -> pd.DataFrame:
    """One row per finished trade with spot points and (when priced) option rupees.

    ``net_rs`` = (exit - entry premium, after slippage) x quantity - costs.
    Unpriced trades keep blank option columns so they can be told apart.
    """

    qty = settings.lot_size * settings.lots
    rows = []
    for t in trades:
        row: dict[str, Any] = {
            "session": t.session, "direction": t.direction, "reason": t.reason,
            "entry_time": f"{t.entry_minute // 60:02d}:{t.entry_minute % 60:02d}",  # 565 -> "09:25"
            "exit_time": f"{t.exit_minute // 60:02d}:{t.exit_minute % 60:02d}",
            "entry_spot": round(t.entry_spot, 2), "exit_spot": round(t.exit_spot, 2),
            "exit_reason": t.exit_reason, "spot_points": round(t.spot_points, 2),
            "option": None, "entry_premium": None, "exit_premium": None, "costs_rs": None,
            "net_rs": None, "stale_fill": t.stale_fill,
        }
        if t.contract is not None and t.entry_premium is not None and t.exit_premium is not None:
            buy = t.entry_premium * (1 + settings.slippage_pct / 100)
            sell = t.exit_premium * (1 - settings.slippage_pct / 100)
            costs = round_trip_costs(buy, sell, qty, settings.brokerage)
            row.update({
                "option": f"{t.contract.strike}{t.contract.right} {t.contract.expiry}",
                "entry_premium": round(t.entry_premium, 2), "exit_premium": round(t.exit_premium, 2),
                "costs_rs": round(costs, 2), "net_rs": round((sell - buy) * qty - costs, 2),
            })
        row.update(t.extra)  # e.g. the Opening Strike PCR or Algo 3's stop/target
        rows.append(row)
    return pd.DataFrame(rows)


def max_drawdown(pnl: np.ndarray) -> float:
    """Largest peak-to-trough fall of the running total (peak floored at zero).

    Example: trades +100, -30, -50, +40 -> running total 100, 70, 20, 60; the
    worst fall from a peak is 100 -> 20 = 80. Flooring the peak at zero means
    losing from the very first trade also counts as drawdown.
    """

    if len(pnl) == 0:
        return 0.0
    equity = np.cumsum(pnl)
    return float((np.maximum.accumulate(np.maximum(equity, 0.0)) - equity).max())


def stats_line(values: pd.Series, unit: str) -> str:
    """n / total / avg / win% / profit factor / max drawdown, guarded for empty sets.

    Profit factor = gross wins / gross losses (above 1 means the wins outweigh
    the losses). It prints "n/a" when there was no losing trade, instead of
    dividing by zero.
    """

    values = values.dropna()
    if values.empty:
        return "no trades"
    wins, losses = values[values > 0].sum(), -values[values < 0].sum()
    factor = f"{wins / losses:.2f}" if losses > 0 else "n/a"
    return (f"n={len(values):5d} total={unit}{values.sum():>12,.1f} avg={unit}{values.mean():>9,.1f} "
            f"win={(values > 0).mean() * 100:5.1f}% PF={factor:>5} maxDD={unit}{max_drawdown(values.to_numpy()):,.0f}")


def summarize(table: pd.DataFrame, notes: dict[str, int], *, title: str, settings: RunSettings,
              breakdowns: tuple[tuple[str, str], ...] = ()) -> str:
    """Plain-text report: spot-point and option-rupee headlines, then breakdowns.

    ``breakdowns`` adds extra (label, column) groupings on top of the default
    by-year, by-direction and by-exit-reason tables.
    """

    if table.empty:
        return f"{title}\nTrades: 0  (decisions evaluated: {notes.get('decisions', 0)})"
    table = table.copy()
    table["year"] = pd.to_datetime(table["session"]).dt.year
    priced = table.dropna(subset=["net_rs"])  # only trades the option folder could price
    lines = [
        title,
        f"Period                 : {table['session'].min()} -> {table['session'].max()} "
        f"| {settings.timeframe}-min bars | {settings.lots} lot x {settings.lot_size}",
        f"Trades                 : {len(table)}  ({notes.get('decisions', 0)} decisions evaluated; "
        f"max-loss days {notes.get('max_loss_days', 0)})",
        f"Spot points            : {stats_line(table['spot_points'], '')}",
        f"Option rupees (net)    : {stats_line(priced['net_rs'], 'Rs ')}",
        f"  priced {len(priced)}/{len(table)} trades; no option data {notes.get('no_option_data', 0)}, "
        f"stale fills {int(table['stale_fill'].sum())}; costs Rs {priced['costs_rs'].sum():,.0f}",
    ]
    groups = (("By year", "year"), ("By direction", "direction"), ("By exit reason", "exit_reason"), *breakdowns)
    for label, key in groups:
        lines.append(f"\n{label} (spot points | option rupees):")
        for value, group in table.groupby(key):
            # Two lines per group: spot points first, option rupees under it.
            lines.append(f"  {value!s:>16}: {stats_line(group['spot_points'], '')}")
            lines.append(f"  {'':>16}  {stats_line(group['net_rs'], 'Rs ')}")
    return "\n".join(lines)


def build_parser(description: str) -> argparse.ArgumentParser:
    """The flags every port backtest accepts (a script may add more or change defaults)."""

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="NIFTY 1-minute OHLC CSV")
    parser.add_argument("--options-dir", default=str(DEFAULT_OPTIONS_DIR),
                        help="Next-week (--expiry-code 2) expired-options folder; missing = spot points only")
    parser.add_argument("--no-options", action="store_true", help="Report spot points only")
    parser.add_argument("--timeframe", type=int, default=5, help="Bar size in minutes (live default 5)")
    parser.add_argument("--lot-size", type=int, default=65)
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--slippage-pct", type=float, default=0.5, help="Per side, percent of premium")
    parser.add_argument("--brokerage", type=float, default=20.0, help="Rupees per order")
    parser.add_argument("--max-loss", type=float, default=DEFAULT_CAPITAL * DEFAULT_MAX_LOSS_PCT,
                        help="Daily kill switch in rupees (0 = off)")
    parser.add_argument("--start", default="", help="First session, YYYY-MM-DD")
    parser.add_argument("--end", default="", help="Last session, YYYY-MM-DD")
    return parser


def parse_settings(args: argparse.Namespace, parser: argparse.ArgumentParser) -> RunSettings:
    """Validate the numeric flags and turn them into a ``RunSettings``.

    ``--max-loss 0`` switches the kill switch off by making the limit infinite.
    """

    if args.timeframe < 1 or args.lot_size <= 0 or args.lots <= 0 or args.slippage_pct < 0 or args.brokerage < 0:
        parser.error("timeframe/lot size/lots must be positive; slippage and brokerage non-negative")
    return RunSettings(timeframe=args.timeframe, lot_size=args.lot_size, lots=args.lots,
                       slippage_pct=args.slippage_pct, brokerage=args.brokerage,
                       max_loss=args.max_loss if args.max_loss > 0 else float("inf"))


def _as_date(text: str) -> date | None:
    """``"2025-01-31"`` -> ``date(2025, 1, 31)``; an empty flag means "no limit"."""

    return pd.Timestamp(text).date() if text else None


def load_option_book(args: argparse.Namespace, spot: pd.DataFrame) -> OptionBook | None:
    """The next-week option book, or None (spot points only) when absent or switched off.

    Only the sessions present in ``spot`` are loaded, so a short ``--start/--end``
    run does not read five years of premiums into memory.
    """

    options_dir = Path(args.options_dir)
    if args.no_options:
        return None
    if not options_dir.exists() or not list(options_dir.glob("nifty_1m_WEEK_ATM*_CALL.csv")):
        logging.warning("No option folder at %s: reporting spot points only.", options_dir)
        return None
    sessions = {int(s) for s in session_offsets(spot["timestamp"]).unique()}
    logging.info("Loading option premiums from %s", options_dir)
    return OptionBook(load_option_frame(options_dir, sessions))


def setup_logging(prefix: Path) -> None:
    """Log to the console and to ``<prefix>_backtest.log`` (``force`` replaces any earlier setup)."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(f"{prefix}_backtest.log"), logging.StreamHandler()],
                        force=True)


def write_outputs(prefix: Path, table: pd.DataFrame, summary: str) -> None:
    """Write ``<prefix>_trades.csv``, ``_daily.csv`` (per-day totals) and ``_summary.txt``."""

    table.to_csv(f"{prefix}_trades.csv", index=False)
    if not table.empty:
        # min_count=1 keeps a day with only unpriced trades blank rather than 0.
        daily = table.groupby("session")[["spot_points", "net_rs"]].sum(min_count=1)
        daily["cumulative_points"] = daily["spot_points"].cumsum()
        daily["cumulative_rs"] = daily["net_rs"].fillna(0).cumsum()
        daily.to_csv(f"{prefix}_daily.csv")
    Path(f"{prefix}_summary.txt").write_text(summary + "\n", encoding="utf-8")
    logging.info("Summary:\n%s", summary)
    logging.info("Outputs written with prefix %s", prefix)


def run_port_backtest(spec: PortSpec, argv: list[str] | None = None) -> int:
    """CLI entry point shared by every port's own script.

    Loads the strategy named by ``spec``, the spot candles and (if present) the
    option folder, replays them through ``replay_signal_engine`` and writes the
    trades, the daily table and the summary under ``backtest_outputs/``.
    """

    parser = build_parser(f"{spec.display} backtest (NIFTY, ATM option buying, live-worker replay)")
    args = parser.parse_args(argv)
    settings = parse_settings(args, parser)
    prefix = OUTPUT_DIR / f"nifty_{spec.key}"
    setup_logging(prefix)

    module = load_module(spec.module_path)
    config = getattr(module, spec.config_attr)()  # default settings == the master's defaults
    logging.info("%s | args=%s | config=%s", spec.display, vars(args), config)
    start, end = _as_date(args.start), _as_date(args.end)
    spot = load_spot(Path(args.data), start, end)
    bars = resample_complete(spot, settings.timeframe)
    tape = SpotTape(spot)
    book = load_option_book(args, spot)

    build = getattr(module, spec.build_attr)
    trades, notes = replay_signal_engine(
        bars, tape, book,
        make_engine=lambda: getattr(module, spec.engine_attr)(config),
        build_frame=lambda window: build(window, config),
        make_position=getattr(module, spec.position_attr),
        settings=settings, start=start, end=end,
    )
    table = trades_table(trades, settings)
    summary = summarize(table, notes, title=f"{spec.display} | NIFTY | ATM next-next-expiry options",
                        settings=settings)
    write_outputs(prefix, table, summary)
    return 0
