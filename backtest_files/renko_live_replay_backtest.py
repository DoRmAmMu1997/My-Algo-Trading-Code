"""
Backtest Renko the way the live worker trades it (NIFTY, ATM option buying).

``renko_strategy_backtest.py`` trades the index like a future with one chain of
bricks over the whole file. The live ``RenkoStrategyWorker`` works differently,
and this replay follows it:

1. Every morning the bricks are rebuilt from the last ``--history-days`` (40)
   calendar days of 1-minute candles, the live ``RENKO_HISTORY_DAYS``.
2. Only finished minutes count. The first look comes after 09:15 has closed, and
   the engine is asked again only when a new brick has formed.
3. No trade before 60 bricks exist.
4. With ``--orb-minutes 15`` an entry must also close outside the range of the
   first 15 minutes (the live ``RENKO_USE_ORB_FILTER``; 0 = off, the default).

Fills, slippage, charges, the 15:15 square-off and the daily loss limit (Rs 5,500,
the live ``RENKO_MAX_LOSS``) come from ``signal_port_backtest_common.py``, so the
results compare with those of the other option-buying strategies.

The worker buys the ATM option of the second-nearest weekly expiry. Without the
``nifty_next_all`` folder, ``--options-dir backtest_outputs/expired_options/nifty``
prices the trades with the CURRENT week's option instead. That option loses value
faster, so read such a result as an indication.

Not modelled: the optional midday window (``RENKO_NO_TRADE_*``, empty by default)
and the few seconds the live worker waits for a minute's official candle. The
trades here fill at the open of the next minute.

Terms used below: a "session" is a trading day written as a day number, and a
"minute" is minutes after midnight (09:15 = 555), as in the shared harness.

Run:  python algo.py backtest --strategy renko-live
Outputs: backtest_outputs/nifty_renko_live_trades.csv, _daily.csv, _summary.txt
"""

from __future__ import annotations

import logging
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Make the shared harness (a sibling file) importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from signal_port_backtest_common import (
    OUTPUT_DIR,
    SIGNAL_GEN_DIR,
    SpotTape,
    _as_date,
    build_parser,
    load_module,
    load_option_book,
    load_spot,
    parse_settings,
    replay_signal_engine,
    session_offsets,
    setup_logging,
    summarize,
    trades_table,
    write_outputs,
)

RENKO = load_module(SIGNAL_GEN_DIR / "renko_strategy_logic_9_21.py")
SESSION_OPEN = 9 * 60 + 15  # 09:15 as minutes after midnight
MINIMUM_BRICKS = 60  # RenkoStrategyWorker.minimum_strategy_rows()


class RenkoReplay:
    """Bricks for the harness, plus the opening-range filter around the engine.

    The harness calls ``build_frame`` after every finished minute and then, if it
    got bricks, ``evaluate_candle``. One object serves the whole run; the harness
    asks for a "new engine" every morning, which resets the signal engine.
    """

    def __init__(self, spot: pd.DataFrame, history_days: int, orb_minutes: int) -> None:
        """Keep the candles as arrays, because each day needs a different slice of them."""

        self.spot = spot
        self.history_days = history_days
        self.orb_minutes = orb_minutes
        self.sessions = session_offsets(spot["timestamp"]).to_numpy()
        self.minutes = (spot["timestamp"].dt.hour * 60 + spot["timestamp"].dt.minute).to_numpy()
        self.session = -1  # the day the bricks below belong to
        self.bricks = pd.DataFrame()
        self.formed_at = np.array([], dtype=int)  # for each brick, the candle that finished it
        self.seen = 0  # how many bricks the engine has already been asked about
        self.at = 0  # the candle that has just finished

    def new_day_engine(self) -> RenkoReplay:
        """A fresh signal engine, like the fresh process the runner starts every morning."""

        self.engine = RENKO.RenkoSignalEngine()
        return self

    def minimum_history_bars(self) -> int:
        """Bricks needed before the first decision (read by the harness)."""

        return MINIMUM_BRICKS

    def build_frame(self, window: pd.DataFrame) -> pd.DataFrame | None:
        """The bricks known after the newest candle of ``window``; None if none is new.

        Only the POSITION of ``window``'s last candle is used. The harness passes its
        usual 7 days, which are too few for these bricks, so the longer history is cut
        out of ``self.spot`` instead.
        """

        self.at = int(window.index[-1])
        session = int(self.sessions[self.at])
        if session != self.session:
            # A new day: build its bricks once. Nothing has been shown to the engine yet,
            # so the first call returns bricks even when today has not added one -- the
            # live worker also looks at yesterday's newest brick then.
            self.session, self.seen = session, 0
            first = int(np.searchsorted(self.sessions, session - self.history_days))
            last = int(np.searchsorted(self.sessions, session, side="right"))
            closes = self.spot["close"].to_numpy()[first:last]
            # A brick copies the "timestamp" of the candle that finished it. Row numbers in
            # place of times make that a direct answer to "known since which candle?".
            candles = pd.DataFrame({"timestamp": np.arange(first, last), "close": closes})
            # A brick and its averages depend only on earlier candles, so the whole day
            # can be built at once and then revealed minute by minute.
            self.bricks = RENKO.build_renko_with_indicators(candles)
            self.formed_at = self.bricks["timestamp"].to_numpy() if len(self.bricks) else np.array([], dtype=int)
        # ``formed_at`` is sorted, so this counts the bricks finished at or before this candle.
        known = int(np.searchsorted(self.formed_at, self.at, side="right"))
        if known == self.seen:
            return None
        self.seen = known
        return self.bricks.iloc[:known]

    def evaluate_candle(self, frame: pd.DataFrame, position: Any = None) -> Any:
        """Ask the live engine; the filter may refuse an entry but never an exit."""

        decision = self.engine.evaluate_candle(frame, position=position)
        if position is not None:
            position.rr_armed = decision.rr_armed  # the worker keeps this flag on its position
        elif decision.action.startswith("ENTER") and not self.outside_opening_range(decision.action):
            return RENKO.RenkoDecision()
        return decision

    def outside_opening_range(self, action: str) -> bool:
        """True when the filter is off, or the last close is beyond a complete opening range."""

        if self.orb_minutes <= 0:
            return True
        start = int(np.searchsorted(self.sessions, self.session))
        today = self.spot.iloc[start : self.at + 1]
        minutes = self.minutes[start : self.at + 1]
        in_range = (minutes >= SESSION_OPEN) & (minutes < SESSION_OPEN + self.orb_minutes)
        if int(in_range.sum()) != self.orb_minutes:
            return False  # not over yet, or a minute is missing
        # The close decides, not the high or low: a short spike beyond the range is no breakout.
        close = float(today["close"].iloc[-1])
        if action == "ENTER_LONG":
            return close > float(today.loc[in_range, "high"].max())
        return close < float(today.loc[in_range, "low"].min())


def make_position(*, direction: str, entry_underlying: float, stop_underlying: float, target_underlying: float) -> Any:
    """What the engine is told about an open trade. Renko has no price target."""

    return RENKO.RenkoPositionContext(direction, entry_underlying, stop_underlying)


def run(argv: list[str] | None = None) -> int:
    """Command-line entry point: load the data, replay it and write the results."""

    parser = build_parser("Renko backtest (NIFTY, ATM option buying, live-worker replay)")
    parser.add_argument("--history-days", type=int, default=40, help="Calendar days of candles per session (live: 40)")
    parser.add_argument("--orb-minutes", type=int, default=0, help="Opening-range filter length (0 = off, the default)")
    parser.set_defaults(timeframe=1, max_loss=5_500.0)
    args = parser.parse_args(argv)
    if args.timeframe != 1:
        parser.error("Renko builds its bricks from 1-minute candles; --timeframe cannot be changed")
    if not 1 <= args.history_days <= 90 or args.orb_minutes < 0:
        parser.error("--history-days must be 1 to 90 and --orb-minutes must not be negative")
    settings = parse_settings(args, parser)
    # Variants get their own files, so they never overwrite the results of the default run.
    variant = ("" if args.history_days == 40 else f"_history{args.history_days}") + (
        f"_orb{args.orb_minutes}" if args.orb_minutes else "")
    prefix = OUTPUT_DIR / f"nifty_renko_live{variant}"
    setup_logging(prefix)
    logging.info("Renko live replay | args=%s", vars(args))

    start: date | None = _as_date(args.start)
    end: date | None = _as_date(args.end)
    # Load the history of the first day too: its bricks need the days before ``--start``.
    spot = load_spot(Path(args.data), start - timedelta(days=args.history_days) if start else None, end)
    book = load_option_book(args, spot)
    replay = RenkoReplay(spot, args.history_days, args.orb_minutes)
    # The harness walks the candles, fills the trades and applies the daily loss limit and the
    # 15:15 square-off. The replay object only answers "which bricks?" and "what would Renko do?".
    trades, notes = replay_signal_engine(
        spot, SpotTape(spot), book,
        make_engine=replay.new_day_engine, build_frame=replay.build_frame, make_position=make_position,
        settings=settings, start=start, end=end, trading_start=SESSION_OPEN,
    )
    prices = f"option prices: {Path(args.options_dir).name}" if book else "spot points only"
    orb = f"{args.orb_minutes} min" if args.orb_minutes else "off"
    title = f"Renko live replay | NIFTY | {args.history_days} days of candles | ORB {orb} | {prices}"
    table = trades_table(trades, settings)
    write_outputs(prefix, table, summarize(table, notes, title=title, settings=settings))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
