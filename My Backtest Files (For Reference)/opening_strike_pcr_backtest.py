"""
Backtest the Opening Strike PCR / VWAP / ATR strategy (NIFTY, ATM option buying).

The engine is ``NiftyOpeningStrikePCRVWAPATRSignalGenerator`` in
``Signal Generators/opening_strike_pcr_vwap_atr_signal_generator.py``; the
replay mirrors ``OpeningStrikePCRVWAPATRWorker`` in the master, defaults and all:

1. Each session the engine fixes the "opening strike" (the session open
   rounded to 50) and reads PCR from the intraday OI CHANGE of that strike
   +/- 3 strikes on the NEXT-NEXT expiry chain -- the chain it would trade.
2. The worker only evaluates once TODAY has 16 completed 5-minute bars (ATR(14)
   + 2), i.e. from about 10:35. Its first option-chain read becomes the OI
   baseline, exactly as live: "OI change" means change since that first read,
   not since the open. A strike first seen later starts at zero change.
3. A BUY_CALL / BUY_PUT buys the ATM CE / PE of the next-next expiry. One
   entry per day; no new entry from a candle that starts after 15:00.
4. The stop is on the option PREMIUM, checked when each 5-minute bar
   completes: entry - 20 at first; once the best gain reaches 2R (R = 20) it
   ratchets to entry + (floor(best R) - 1) x R. Everything closes at 15:15, and
   a Rs 5,500 daily loss on realised plus open P&L stops the day.

Data: premiums AND open interest come from the next-week folder
(``--expiry-code 2``, default ``expired_options/nifty_next_all``). It holds
ATM-5..ATM+5 of each minute, so OI for a strike is its last value seen today;
a PCR strike never seen today blocks the signal, and the report counts how
often that happened (live would have had the full chain).

Run:  python algo.py backtest --strategy opening-strike-pcr
"""

from __future__ import annotations

import logging
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd

# Make the sibling harness modules importable from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from expired_option_book import EPOCH, STRIKE_STEP, Contract, OptionBook, round_trip_costs, session_offsets
from signal_port_backtest_common import (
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
    resample_complete,
    setup_logging,
    summarize,
    trades_table,
    write_outputs,
)

# The same engine file the live worker loads, configured exactly as the master
# builds OPENING_STRIKE_STRATEGY_CONFIG from its .env defaults.
LOGIC = load_module(SIGNAL_GEN_DIR / "opening_strike_pcr_vwap_atr_signal_generator.py")
CONFIG = LOGIC.NiftyOpeningStrikePCRVWAPATRConfig(
    strike_step=STRIKE_STEP, strike_window_n=3, pcr_bullish_threshold=1.2, pcr_bearish_threshold=0.8,
    option_moneyness="ATM", atr_period=14, vwap_near_atr_multiplier=0.5, enable_rsi_filter=False,
    rsi_period=14, buy_rsi_min=50.0, sell_rsi_max=50.0, initial_sl_points=20.0,
    expiry_selection="NEXT_WEEKLY", allow_multiple_entries=False,
)
# OPENING_STRIKE_MIN_BARS: ATR(14) needs 14 bars, plus 2 of slack. The worker counts
# only TODAY's 5-minute bars, so its first evaluation comes at about 10:35.
MIN_BARS = int(CONFIG.atr_period) + 2
# Worker defaults as minutes after midnight: start 09:25, hard square-off 15:15,
# and no NEW entry from a candle that starts after 15:00 (OPENING_STRIKE_LAST_SETUP).
START, SQUARE_OFF, LAST_SETUP = 9 * 60 + 25, 15 * 60 + 15, 15 * 60
DEFAULT_MAX_LOSS = 5500.0  # OPENING_STRIKE_MAX_LOSS, rupees per day


def oi_change_frame(book: OptionBook, session: int, minute: int, expiry: date, strikes: list[int],
                    baseline: dict[tuple[int, str], float]) -> pd.DataFrame:
    """The worker's per-strike OI-change table for the strikes the engine reads.

    "OI change" is today's flow: current open interest minus the value at the
    worker's FIRST option-chain read of the day (``baseline``, filled in here
    on first sight and reused for the rest of the session). Rising put OI means
    option writers expect NIFTY to hold up (bullish); rising call OI the reverse.

    A strike with no OI known yet (never inside the files' ATM+-5 band today)
    is left out of the table; the engine then reports it missing and holds.
    """

    rows = []
    for strike in strikes:
        values = {}
        # for/else: the `else` runs only if the loop did NOT `break`, i.e.
        # both the call and the put of this strike had an OI value.
        for right in ("CE", "PE"):
            current = book.oi_at(Contract(right, expiry, strike), session, minute)
            if current is None:
                break
            # First sighting sets the baseline, so it reports zero change.
            values[right] = current - baseline.setdefault((strike, right), current)
        else:
            rows.append({"strike": strike, "call_oi_change": values["CE"], "put_oi_change": values["PE"]})
    return pd.DataFrame(rows, columns=["strike", "call_oi_change", "put_oi_change"])


def premium_stop(entry: float, best_r: float, r_points: float) -> float:
    """The worker's ratchet: entry - R until 2R is seen, then entry + (floor(best) - 1) x R.

    R is ``initial_sl_points`` (20 premium points). ``best_r`` is the best gain
    seen so far, in R. Worked example with entry 100:
    best 1.5R -> stop 80 (entry - 1R); best 2.4R -> stop 120 (+1R locked);
    best 3.1R -> stop 140 (+2R locked). The stop never moves back down.
    """

    if best_r >= 2.0:
        return entry + (math.floor(best_r) - 1) * r_points
    return entry - r_points


def replay(spot: pd.DataFrame, book: OptionBook, settings: RunSettings, start: date | None,
           end: date | None) -> tuple[list[Trade], dict[str, int]]:
    """Replay every session in order and return the trades plus report counters.

    Each session gets a FRESH engine, like the worker that starts each morning:
    the engine fixes the opening strike on its first call and remembers that it
    has already fired, which enforces one entry per day.
    """

    tape = SpotTape(spot)
    bars = resample_complete(spot, settings.timeframe)
    bars["session"] = session_offsets(bars["timestamp"])
    qty = settings.lot_size * settings.lots
    r_points = float(CONFIG.initial_sl_points)
    first = (start.toordinal() - EPOCH) if start else None
    last = (end.toordinal() - EPOCH) if end else None
    trades: list[Trade] = []
    notes = {"decisions": 0, "max_loss_days": 0, "no_option_data": 0, "missing_pcr_strikes": 0}

    def net(trade: Trade, exit_premium: float) -> float:
        """Net rupees of ``trade`` if sold at ``exit_premium`` (slippage and costs included)."""

        buy = (trade.entry_premium or 0.0) * (1 + settings.slippage_pct / 100)
        sell = exit_premium * (1 - settings.slippage_pct / 100)
        return (sell - buy) * qty - round_trip_costs(buy, sell, qty, settings.brokerage)

    def close(t: Trade, session: int, minute: int, reason: str) -> float:
        """Book an exit at ``minute``'s option open and return its net rupees."""

        priced = book.price_at(t.contract, session, minute) if t.contract else None
        t.exit_minute, t.exit_reason = minute, reason
        t.exit_spot = tape.open_at(session, minute) or t.entry_spot
        trades.append(t)
        if priced is None:
            # No price at or before this minute today: leave exit_premium blank so
            # the trade drops out of the rupee results instead of booking an
            # invented zero-P&L exit (trades_table only prices complete trades).
            return 0.0
        t.exit_premium = priced[0]
        t.stale_fill = t.stale_fill or not priced[1]
        return net(t, t.exit_premium)

    for session, today in bars.groupby("session", sort=True):
        session = int(session)
        if (first is not None and session < first) or (last is not None and session > last):
            continue
        expiry = book.expiry_on(session)
        engine = LOGIC.NiftyOpeningStrikePCRVWAPATRSignalGenerator(CONFIG)
        # Only TODAY's bars: the worker filters its frame to the current session.
        today = today.drop(columns="session").reset_index(drop=True)
        baseline: dict[tuple[int, str], float] = {}  # (strike, right) -> OI at first read
        trade: Trade | None = None
        # best_r: best gain in R for the trailing stop; realized: booked rupees today;
        # marked_to: how far the open option has been marked for the max-loss check.
        best_r, realized, marked_to = 0.0, 0.0, START
        counted_no_data = False  # "no option data" is reported per day, not per bar

        for k in range(len(today)):
            # The bar starting at k completes `timeframe` minutes later: decide then.
            stamp = today["timestamp"].iloc[k]
            minute = int(stamp.hour * 60 + stamp.minute) + settings.timeframe
            if minute < START:
                continue
            # Max-loss: mark the open option minute by minute up to now.
            if trade is not None and trade.contract is not None and settings.max_loss != float("inf"):
                option_bars = book.bars(trade.contract, session)
                # Walk each minute since the last mark (stopping before 15:15) and
                # find the FIRST whose option close takes the day's total to the
                # limit; `next(..., None)` gives None when no minute does.
                hit = next((m for m in range(marked_to, min(minute, SQUARE_OFF))
                            if m in option_bars and realized + net(trade, option_bars[m][3]) <= -settings.max_loss),
                           None)
                if hit is not None:
                    realized += close(trade, session, hit + 1, "MAX_LOSS")
                    trade = None
                    notes["max_loss_days"] += 1
                    break  # the worker stops for the rest of the day
            marked_to = minute
            if minute >= SQUARE_OFF:
                if trade is not None:
                    realized += close(trade, session, SQUARE_OFF, "TIME_CUTOFF")
                    trade = None
                break
            # Today's bars up to the one that just completed.
            frame = today.iloc[: k + 1].copy()
            if len(frame) < MIN_BARS:
                continue
            if trade is not None:
                # In a trade the worker only manages its premium stop, once per new bar.
                priced = book.price_at(trade.contract, session, minute) if trade.contract else None
                if priced is None:
                    continue
                premium = priced[0]
                # Track the best gain seen, in units of R (ratchets up only).
                best_r = max(best_r, (premium - (trade.entry_premium or 0.0)) / r_points)
                stop = premium_stop(trade.entry_premium or 0.0, best_r, r_points)
                if premium <= stop:
                    label = f"TRAILING_SL_{math.floor(best_r) - 1}R" if best_r >= 2 else "INITIAL_SL"
                    realized += close(trade, session, minute, label)
                    trade = None
                continue
            if engine._entry_signal_sent:  # one entry per day, as the worker checks first
                continue
            if frame["timestamp"].iloc[-1].hour * 60 + frame["timestamp"].iloc[-1].minute > LAST_SETUP:
                continue  # too late in the day for a fresh setup
            if expiry is None:
                # Count the uncovered DAY once, not once per bar of it.
                if not counted_no_data:
                    notes["no_option_data"] += 1
                    counted_no_data = True
                continue
            typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
            frame["vwap"] = typical.expanding().mean()  # the worker's equal-weight VWAP proxy
            # The day's first open rounded to 50 is the "opening strike"; PCR reads
            # it and the 3 strikes either side (7 strikes in all).
            opening_strike = int(round(float(frame["open"].iloc[0]) / STRIKE_STEP) * STRIKE_STEP)
            reach = int(CONFIG.strike_window_n)
            strikes = [opening_strike + i * STRIKE_STEP for i in range(-reach, reach + 1)]
            # OI as of the minute that just ended (the live chain is re-read every 30s).
            oi = oi_change_frame(book, session, minute - 1, expiry, strikes, baseline)
            notes["decisions"] += 1
            if len(oi) < len(strikes):
                notes["missing_pcr_strikes"] += 1
            decision = engine.evaluate(frame, oi, opening_price=float(frame["open"].iloc[0]))
            if decision.action not in ("BUY_CALL", "BUY_PUT"):
                continue
            spot_now = tape.open_at(session, minute)
            if spot_now is None:
                continue
            direction = "LONG" if decision.action == "BUY_CALL" else "SHORT"
            contract = Contract("CE" if direction == "LONG" else "PE", expiry,
                                int(round(spot_now / STRIKE_STEP) * STRIKE_STEP))
            priced = book.price_at(contract, session, minute)
            if priced is None:
                # The signal repeats every bar until it fills; count the day once.
                if not counted_no_data:
                    notes["no_option_data"] += 1
                    counted_no_data = True
                continue
            # Tell the engine the entry happened, so it will not fire again today.
            engine.acknowledge_entry()
            best_r = 0.0
            pcr = (decision.debug or {}).get("change_pcr")
            trade = Trade(session=date.fromordinal(EPOCH + session), direction=direction, reason=decision.action,
                          entry_minute=minute, entry_spot=spot_now, exit_minute=0, exit_spot=0.0, exit_reason="",
                          contract=contract, entry_premium=priced[0], stale_fill=not priced[1],
                          extra={"change_pcr": None if pcr is None else round(float(pcr), 3)})
        if trade is not None:  # the day's data ended before 15:15
            close(trade, session, SQUARE_OFF, "TIME_CUTOFF")
    return trades, notes


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python algo.py backtest --strategy opening-strike-pcr``."""

    parser = build_parser("Opening Strike PCR/VWAP/ATR backtest (NIFTY, ATM next-next-expiry options)")
    parser.set_defaults(max_loss=DEFAULT_MAX_LOSS)  # this worker caps the day at Rs 5,500
    args = parser.parse_args(argv)
    settings = parse_settings(args, parser)
    prefix = OUTPUT_DIR / "nifty_opening_strike_pcr"
    setup_logging(prefix)
    logging.info("Opening Strike PCR | args=%s | config=%s", vars(args), CONFIG)
    start = pd.Timestamp(args.start).date() if args.start else None
    end = pd.Timestamp(args.end).date() if args.end else None
    spot = load_spot(Path(args.data), start, end)
    book = load_option_book(args, spot)
    if book is None:
        parser.error("this strategy reads option open interest; it needs --options-dir (next-week data)")
    trades, notes = replay(spot, book, settings, start, end)
    table = trades_table(trades, settings)
    summary = summarize(table, notes, title="Opening Strike PCR/VWAP/ATR | NIFTY | ATM next-next-expiry options",
                        settings=settings)
    summary += (f"\nPCR evaluations: {notes['decisions']}; with a PCR strike never seen today: "
                f"{notes['missing_pcr_strikes']} (data limit, ATM+-5 files)")
    write_outputs(prefix, table, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
