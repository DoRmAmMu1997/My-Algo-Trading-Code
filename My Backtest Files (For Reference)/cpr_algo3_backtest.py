"""
Backtest CPR Algo 3 ("CPR basic setup", multi-instrument) on NIFTY.

The engine is ``NiftyCPRAlgo3SignalGenerator`` in
``Signal Generators/CPR Strategy/cpr_algo3_signal_generator.py``. It watches
THREE charts -- NIFTY spot, a ~100-point in-the-money CE and a ~100-point ITM
PE of the CURRENT-week expiry -- and fires only when VWAP, the CPR band and the
spot RSI/ARSI agree on all three. The replay mirrors ``CPRAlgo3StrategyWorker``:

1. The two observation strikes are fixed ONCE per session, at the first
   decision (09:25), from spot then: CE = ATM - 100, PE = ATM + 100, current
   week. Their 1-minute history comes from the near-week option folder.
2. On every completed 5-minute spot bar from 09:25: flat, ask Algo 3 for a
   decision on the newest candle the three charts share (it HOLDs unless all
   three end on the same candle); in a trade, exit when the 5-minute spot
   close crosses the stored stop or target.
3. A signal BUYS the ATM CE (LONG) / PE (SHORT) of the NEXT-NEXT expiry, like
   the rest of the ATM family, so premiums come from the next-week folder.
4. Square-off 15:15; a Rs 5,500 daily loss on realised plus open option P&L
   stops the day.

Speed: rebuilding three CPR frames at every 5-minute bar would take hours, so
each instrument's indicators are built ONCE per session from the 7-day window
the live worker would hold, and the decision reads the rows up to "now". That
is exact for everything Algo 3 reads (previous-day CPR, session VWAP, RSI and
its EMA are all causal, and the window start does not move within a day); the
engine's own swing/divergence columns, which DO look ahead, are not used by
Algo 3.

Data limits: an ITM strike only appears in the files while it sits within
ATM+-10, so a session whose observation leg has gaps can miss candles; the
report counts decisions the engine refused for unaligned charts.

Run:  python algo.py backtest --strategy cpr-algo3
"""

from __future__ import annotations

import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

# Make the sibling harness modules importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from expired_option_book import (
    EPOCH,
    STRIKE_STEP,
    Contract,
    OptionBook,
    load_option_frame,
    round_trip_costs,
    session_offsets,
)
from signal_port_backtest_common import (
    LOOKBACK_DAYS,
    OUTPUT_DIR,
    SIGNAL_GEN_DIR,
    RunSettings,
    SpotTape,
    Trade,
    build_parser,
    load_module,
    load_option_book,
    load_spot,
    parse_settings,
    setup_logging,
    summarize,
    trades_table,
    write_outputs,
)

# Algo 3 does `from cpr_strategy_logic import ...`, so its folder must be on the path.
CPR_DIR = SIGNAL_GEN_DIR / "CPR Strategy"
sys.path.insert(0, str(CPR_DIR))
LOGIC = load_module(CPR_DIR / "cpr_algo3_signal_generator.py")
CONFIG = LOGIC.CPRAlgo3Config()  # the master builds it with defaults too
# CPR_ALGO3_ITM_OFFSET: the observation CE sits 100 points BELOW the ATM strike and
# the PE 100 points ABOVE it -- both in the money.
ITM_OFFSET = 100
START, SQUARE_OFF = 9 * 60 + 25, 15 * 60 + 15  # CPR_ALGO3 start 09:25, square-off 15:15
DEFAULT_MAX_LOSS = 5500.0  # CPR_ALGO3_MAX_LOSS, rupees per day
# The observation charts are CURRENT-week options: the default near-week download.
DEFAULT_NEAR_DIR = OUTPUT_DIR / "expired_options" / "nifty"


def option_history(book: OptionBook, contract: Contract, sessions: list[int]) -> pd.DataFrame:
    """1-minute OHLC of one fixed contract over the given sessions (what the broker returns live).

    Live, the worker asks the broker for this contract's intraday history; here
    it is stitched together from the option files, one day at a time. Days the
    contract sat outside the files' ATM+-10 band simply contribute no rows.
    """

    rows = []
    for session in sessions:
        day = datetime.combine(date.fromordinal(EPOCH + session), datetime.min.time())
        for minute, (o, h, low, c) in sorted(book.bars(contract, session).items()):
            rows.append((day + timedelta(minutes=minute), o, h, low, c))
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])


def enrich(frame: pd.DataFrame, generator) -> pd.DataFrame | None:
    """One instrument's 5-minute CPR frame indexed by bar start, or None if unusable.

    ``generator._enrich`` is the engine's own indicator builder (CPR levels,
    VWAP, RSI, ARSI), so the backtest reads exactly the columns the live engine
    computes. Indexing by timestamp lets the replay slice "everything up to
    now" with ``frame.loc[:ts]``.
    """

    if frame.empty:
        return None
    try:
        return generator._enrich(frame).set_index("timestamp")
    except ValueError:  # e.g. a sparse option series whose spacing is not 1-minute
        return None


def replay(spot: pd.DataFrame, near: OptionBook, trade_book: OptionBook | None, settings: RunSettings,
           start: date | None, end: date | None) -> tuple[list[Trade], dict[str, int]]:
    """Replay every session and return the trades plus report counters.

    ``near`` prices the ITM observation charts (current week); ``trade_book``
    prices the ATM option actually bought (next-next expiry), or is None for a
    spot-points-only run.
    """

    generator = LOGIC.NiftyCPRAlgo3SignalGenerator(CONFIG)
    tape = SpotTape(spot)
    qty = settings.lot_size * settings.lots
    spot = spot.assign(session=session_offsets(spot["timestamp"]))
    all_sessions = sorted(int(s) for s in spot["session"].unique())
    first = (start.toordinal() - EPOCH) if start else None
    last = (end.toordinal() - EPOCH) if end else None
    trades: list[Trade] = []
    notes = {"decisions": 0, "max_loss_days": 0, "no_option_data": 0, "unaligned": 0, "no_observation_legs": 0}

    def net(t: Trade, exit_premium: float) -> float:
        """Net rupees of ``t`` if sold at ``exit_premium`` (slippage and costs included)."""

        buy = (t.entry_premium or 0.0) * (1 + settings.slippage_pct / 100)
        sell = exit_premium * (1 - settings.slippage_pct / 100)
        return (sell - buy) * qty - round_trip_costs(buy, sell, qty, settings.brokerage)

    def close(t: Trade, session: int, minute: int, reason: str) -> float:
        """Book an exit at ``minute`` and return its net rupees (0 for an unpriced trade)."""

        priced = trade_book.price_at(t.contract, session, minute) if (trade_book and t.contract) else None
        t.exit_minute, t.exit_reason = minute, reason
        t.exit_spot = tape.open_at(session, minute) or t.entry_spot
        if priced is not None:
            t.exit_premium = priced[0]
            t.stale_fill = t.stale_fill or not priced[1]
        trades.append(t)
        return net(t, t.exit_premium) if t.exit_premium is not None and t.entry_premium is not None else 0.0

    for session in all_sessions:
        if (first is not None and session < first) or (last is not None and session > last):
            continue
        # The live store holds the last 7 calendar days, so each day's frames are
        # built from that same window -- once per day (see the module docstring).
        window_sessions = [s for s in all_sessions if session - LOOKBACK_DAYS <= s <= session]
        spot_window = spot.loc[spot["session"].isin(window_sessions), ["timestamp", "open", "high", "low", "close"]]
        spot_frame = enrich(spot_window, generator)
        open_at_start = tape.open_at(session, START)
        expiry = near.expiry_on(session)
        if spot_frame is None or open_at_start is None:
            continue
        # Fix the two observation strikes ONCE for the day, from spot at 09:25,
        # exactly as `_ensure_observation_strikes` does live.
        legs = None
        if expiry is not None:
            atm = int(round(open_at_start / STRIKE_STEP) * STRIKE_STEP)
            ce = Contract("CE", expiry, atm - ITM_OFFSET)
            pe = Contract("PE", expiry, atm + ITM_OFFSET)
            ce_frame = enrich(option_history(near, ce, window_sessions), generator)
            pe_frame = enrich(option_history(near, pe, window_sessions), generator)
            if ce_frame is not None and pe_frame is not None:
                legs = (ce_frame, pe_frame)
        if legs is None:
            notes["no_observation_legs"] += 1
        day = datetime.combine(date.fromordinal(EPOCH + session), datetime.min.time())
        today = spot_frame[spot_frame.index >= day]  # only today's 5-minute bars are decision points
        trade: Trade | None = None
        realized, marked_to = 0.0, START  # booked rupees today; how far the option is marked
        for ts, row in today.iterrows():
            minute = ts.hour * 60 + ts.minute + 5  # the 5-minute bar has just completed
            if minute < START:
                continue
            if trade is not None and trade.contract is not None and trade_book is not None:
                option_bars = trade_book.bars(trade.contract, session)
                # Walk each minute since the last mark (stopping before 15:15) and
                # find the FIRST whose option close takes the day's total to the
                # limit; `next(..., None)` gives None when no minute does. The exit
                # then fills at the following minute's open (`hit + 1`).
                hit = next((m for m in range(marked_to, min(minute, SQUARE_OFF))
                            if m in option_bars and realized + net(trade, option_bars[m][3]) <= -settings.max_loss),
                           None)
                if hit is not None:
                    realized += close(trade, session, hit + 1, "MAX_LOSS")
                    trade = None
                    notes["max_loss_days"] += 1
                    break
            if trade is None and realized <= -settings.max_loss:
                # Flat, but today's booked losses alone hit the limit: the live
                # kill switch (realised + open, open = 0) stops the worker too.
                notes["max_loss_days"] += 1
                break
            marked_to = minute
            if minute >= SQUARE_OFF:
                if trade is not None:
                    realized += close(trade, session, SQUARE_OFF, "TIME_CUTOFF")
                    trade = None
                break
            if trade is not None:
                # In a trade: the generator is entry-only, so the worker exits on its
                # own when the 5-minute SPOT close crosses the stored stop or target.
                stop, target = trade.extra["stop"], trade.extra["target"]
                spot_close = float(row["close"])
                long = trade.direction == "LONG"
                reason = None
                if pd.notna(stop) and stop > 0 and (spot_close <= stop if long else spot_close >= stop):
                    reason = "ALGO3_STOP"
                elif pd.notna(target) and target > 0 and (spot_close >= target if long else spot_close <= target):
                    reason = "ALGO3_TARGET"
                if reason:
                    realized += close(trade, session, minute, reason)
                    trade = None
                continue
            if legs is None:
                continue
            ce_frame, pe_frame = legs
            notes["decisions"] += 1
            # Everything each chart knows "now". The engine only judges a candle all
            # three charts share, and only if it is the newest one on each.
            s, c, p = spot_frame.loc[:ts], ce_frame.loc[:ts], pe_frame.loc[:ts]
            if c.empty or p.empty or not (s.index[-1] == c.index[-1] == p.index[-1]):
                notes["unaligned"] += 1  # the engine's "cross-index timestamps are not current" HOLD
                continue
            decision = generator._evaluate(s.iloc[-1], c.iloc[-1], p.iloc[-1])
            if decision.action not in ("ENTER_LONG", "ENTER_SHORT"):
                continue
            spot_now = tape.open_at(session, minute)
            if spot_now is None:
                continue
            direction = "LONG" if decision.action == "ENTER_LONG" else "SHORT"
            # The signal BUYS the ATM option of the next-next expiry (not the ITM
            # observation contract), like every ATM-family worker.
            contract, premium, stale = None, None, False
            trade_expiry = trade_book.expiry_on(session) if trade_book else None
            if trade_expiry is not None and trade_book is not None:
                contract = Contract("CE" if direction == "LONG" else "PE", trade_expiry,
                                    int(round(spot_now / STRIKE_STEP) * STRIKE_STEP))
                priced = trade_book.price_at(contract, session, minute)
                if priced is None:
                    contract = None
                else:
                    premium, stale = priced[0], not priced[1]
            if contract is None:
                notes["no_option_data"] += 1
            trade = Trade(session=date.fromordinal(EPOCH + session), direction=direction, reason="CPR_ALGO3",
                          entry_minute=minute, entry_spot=spot_now, exit_minute=0, exit_spot=0.0, exit_reason="",
                          contract=contract, entry_premium=premium, stale_fill=stale,
                          extra={"stop": float(decision.stop_underlying), "target": float(decision.target_underlying)})
        if trade is not None:
            close(trade, session, SQUARE_OFF, "TIME_CUTOFF")
    return trades, notes


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python algo.py backtest --strategy cpr-algo3``."""

    parser = build_parser("CPR Algo 3 backtest (spot + ITM CE + ITM PE; buys ATM next-next-expiry options)")
    parser.add_argument("--near-options-dir", default=str(DEFAULT_NEAR_DIR),
                        help="Near-week (--expiry-code 1) folder for the ITM observation charts")
    parser.set_defaults(max_loss=DEFAULT_MAX_LOSS)
    args = parser.parse_args(argv)
    settings = parse_settings(args, parser)
    prefix = OUTPUT_DIR / "nifty_cpr_algo3"
    setup_logging(prefix)
    logging.info("CPR Algo 3 | args=%s | config=%s", vars(args), CONFIG)
    start = pd.Timestamp(args.start).date() if args.start else None
    end = pd.Timestamp(args.end).date() if args.end else None
    spot = load_spot(Path(args.data), start, end)
    sessions = {int(s) for s in session_offsets(spot["timestamp"]).unique()}
    logging.info("Loading near-week observation charts from %s", args.near_options_dir)
    near = OptionBook(load_option_frame(Path(args.near_options_dir), sessions))
    trade_book = load_option_book(args, spot)
    trades, notes = replay(spot, near, trade_book, settings, start, end)
    table = trades_table(trades, settings)  # carries each trade's spot stop/target columns
    summary = summarize(table, notes, title="CPR Algo 3 | NIFTY | ATM next-next-expiry options", settings=settings)
    summary += (f"\nDecisions {notes['decisions']}; refused for unaligned charts {notes['unaligned']}; "
                f"sessions without observation legs {notes['no_observation_legs']}")
    write_outputs(prefix, table, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
