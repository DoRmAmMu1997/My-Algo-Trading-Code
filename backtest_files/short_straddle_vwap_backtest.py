"""
Backtest the Short Straddle VWAP worker (NIFTY weekly options, 5-minute candles).

The live rules (``ShortStraddleVWAPWorker``, all defaults)
---------------------------------------------------------
After every 5-minute candle, compare CE close + PE close with that pair's own
VWAP since 09:15. Flat and below it: SELL both at the strike nearest NIFTY. In a
trade and above it: BUY both back. Re-enter as often as the rule says, close
everything at 15:15, and stop for the day once the loss reaches Rs 5,000 per lot.

The rule is NOT re-written here. This script calls the very functions the live
worker calls (``short_straddle_vwap_signal_generator.py``), so the two cannot
disagree about what a signal is.

How a day is replayed
---------------------
At every minute from 09:20, in the order the live loop works:
1. max loss: both legs are marked at the close of the minute that just ended;
2. 15:15: whatever is open is closed;
3. if a 5-minute candle just closed, ask the generator and act on the answer.
Orders fill at that minute's OPEN, the first price after the candle closed.

Example, 25 November 2026 (a real day from the results): the 09:15 candle closes
at 09:20 with the 25,750 pair below its VWAP, so both are sold at 09:20 for
221.00 + 241.05. At 09:30 the pair closes above its VWAP and is bought back for
254.40 + 214.65. That is 462.05 received and 469.05 paid: 7 points, or Rs 455,
lost before costs. At 09:35 NIFTY is nearest 25,800, and that pair is sold next.

What makes a result look better or worse than live
--------------------------------------------------
- Slippage is a guess (0.5% of the premium per order by default). This strategy
  trades often, so test it with ``--slippage-pct`` before trusting any number.
- Max loss is checked once a minute here and every 2 seconds live. A spike inside
  a minute that reversed is invisible to 1-minute candles.
- The files hold strikes from ATM-10 to ATM+10. A strike that enters that range
  after 09:15 has a VWAP that starts late; such entries are counted.
- A held strike that leaves the range has no candles, so its exit signal cannot be
  computed. Those candles are counted too; max loss and 15:15 still apply.
- Lot size and charges use today's values for every year, so years compare fairly.

Run:  python algo.py backtest --strategy short-straddle-vwap
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

# Make the sibling helpers importable from any working directory.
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
    DEFAULT_DATA,
    OUTPUT_DIR,
    SIGNAL_GEN_DIR,
    SpotTape,
    load_module,
    load_spot,
    max_drawdown,
    setup_logging,
    stats_line,
)

LOGIC = load_module(SIGNAL_GEN_DIR / "short_straddle_vwap_signal_generator.py")

DEFAULT_OPTIONS_DIR = OUTPUT_DIR / "expired_options" / "nifty"  # near-week contracts
# Times are minutes after midnight, the form the option book uses (09:15 -> 555).
START_MINUTE = 9 * 60 + 20  # the 09:15 candle closes: the first decision
SQUARE_OFF_MINUTE = 15 * 60 + 15
SESSION_OPEN_MINUTE = 9 * 60 + 15
MAX_LOSS_PER_LOT = 5000.0  # same as the worker's SHORT_STRADDLE_MAX_LOSS_PER_LOT


@dataclass(frozen=True)
class Settings:
    """What a run needs besides the rule itself (CLI flags fill these in)."""

    qty: int = 65  # units per leg: lots x lot size
    slippage_pct: float = 0.5  # percent of premium lost on EACH order
    brokerage: float = 20.0  # rupees per order; a straddle round trip is four orders
    max_loss: float = MAX_LOSS_PER_LOT  # daily limit in rupees; 0 switches it off


@dataclass
class StraddleTrade:
    """One sold straddle, from entry to exit. Prices are raw market prices.

    "Raw" means before slippage: `trade_rupees` applies slippage and charges later,
    so the saved prices can be compared directly with the option files.
    """

    session: int  # day number, see `day_offset` in expired_option_book.py
    ce: Contract
    pe: Contract
    entry_minute: int
    ce_entry: float
    pe_entry: float
    exit_minute: int = 0
    ce_exit: float = 0.0
    pe_exit: float = 0.0
    exit_reason: str = ""
    stale: bool = False  # some fill used an older price, for want of a candle

    @property
    def legs(self) -> tuple[tuple[Contract, float, float], ...]:
        """(contract, entry, exit) for both legs."""

        return ((self.ce, self.ce_entry, self.ce_exit), (self.pe, self.pe_entry, self.pe_exit))


def trade_rupees(trade: StraddleTrade, settings: Settings) -> tuple[float, float, float]:
    """(gross, after slippage, net of slippage and charges) for a finished trade.

    Gross is what the raw prices say. We SELL a little lower and BUY a little
    higher than those, which is slippage; charges come on top of that.

    Example for one leg, 65 units, sold at 100 and bought back at 90 with 0.5%
    slippage: gross is 10 x 65 = Rs 650. We really sold at 99.50 and bought at
    90.45, so 9.05 x 65 = Rs 588 is left, and charges are then taken from that.
    """

    slip = settings.slippage_pct / 100.0
    gross = after_slippage = charges = 0.0
    for _contract, entry, exit_ in trade.legs:
        sold, bought = entry * (1 - slip), exit_ * (1 + slip)
        gross += (entry - exit_) * settings.qty
        after_slippage += (sold - bought) * settings.qty
        charges += round_trip_costs(bought, sold, settings.qty, settings.brokerage)
    return gross, after_slippage, after_slippage - charges


def replay_day(
    book: OptionBook,
    session: int,
    spot_at: Callable[[int], float | None],
    settings: Settings,
    notes: dict[str, int],
) -> list[StraddleTrade]:
    """Replay one trading day minute by minute and return its finished trades.

    ``spot_at(minute)`` gives NIFTY's price at that minute, or None. ``notes``
    collects data problems, so the report can show them instead of hiding them.

    Every day starts from nothing: no open trade and no loss so far, like a worker
    that is started fresh each morning.
    """

    expiry = book.expiry_on(session)
    if expiry is None:
        notes["days_without_options"] += 1
        return []
    day_end = pd.Timestamp(date.fromordinal(EPOCH + session)) + pd.Timedelta(hours=15, minutes=30)
    # One frame per strike for the whole day. Each row uses only its own and
    # earlier candles, so nothing here can look into the future.
    frames: dict[int, pd.DataFrame] = {}

    def frame_for(strike: int) -> pd.DataFrame:
        """The day's straddle candles for one strike, worked out once and kept."""

        if strike not in frames:
            ce, pe = (book.candles(Contract(right, expiry, strike), session) for right in ("CE", "PE"))
            frames[strike] = LOGIC.build_straddle_frame(ce, pe, as_of=day_end)
        return frames[strike]

    trades: list[StraddleTrade] = []
    current: StraddleTrade | None = None
    closes: tuple[dict, dict] = ({}, {})  # (CE, PE): minute -> bar, to value the open trade
    marks = [0.0, 0.0]  # last known price of each leg, in the same order
    realized = 0.0  # today's finished trades, after slippage but before charges
    slip = settings.slippage_pct / 100.0

    def close(trade: StraddleTrade, minute: int, reason: str) -> float:
        """Fill both buy-backs at ``minute`` and return the rupees after slippage."""

        ce = book.price_at(trade.ce, session, minute)
        pe = book.price_at(trade.pe, session, minute)
        # Both contracts printed at the entry, so an earlier price always exists.
        assert ce is not None and pe is not None
        trade.ce_exit, trade.pe_exit = ce[0], pe[0]
        trade.stale = trade.stale or not (ce[1] and pe[1])
        trade.exit_minute, trade.exit_reason = minute, reason
        trades.append(trade)
        return trade_rupees(trade, settings)[1]

    for minute in range(START_MINUTE, SQUARE_OFF_MINUTE + 1):
        # 1. Daily loss limit, before charges, exactly like the live worker.
        if current is not None:
            for index, bars in enumerate(closes):
                # Minute 11:30 has only just begun, so the newest finished candle
                # is 11:29. A minute without trades keeps the previous price.
                bar = bars.get(minute - 1)
                if bar is not None:
                    marks[index] = bar[3]
            entry_value = (current.ce_entry + current.pe_entry) * (1 - slip)
            open_pnl = (entry_value - sum(marks)) * settings.qty
        else:
            open_pnl = 0.0
        if settings.max_loss > 0 and realized + open_pnl <= -settings.max_loss:
            notes["max_loss_days"] += 1
            if current is not None:
                realized += close(current, minute, "MAX_LOSS")
            return trades

        # 2. Square-off.
        if minute == SQUARE_OFF_MINUTE:
            if current is not None:
                close(current, minute, "TIME_CUTOFF")
            return trades

        # 3. A 5-minute candle has just closed. The remainder is zero only at
        #    09:20, 09:25, ...; at every other minute there is nothing to decide.
        if (minute - SESSION_OPEN_MINUTE) % LOGIC.BAR_MINUTES:
            continue
        if current is not None:
            strike = current.ce.strike  # locked: judge the pair we actually hold
        else:
            spot = spot_at(minute)
            if spot is None:
                notes["candles_without_data"] += 1
                continue
            # Nearest strike, the live resolver's rule: 25,760 -> 25,750.
            strike = int(round(spot / STRIKE_STEP) * STRIKE_STEP)
        # Candles are named after their START, so the one that closed now began
        # five minutes ago.
        bar_start = pd.Timestamp(date.fromordinal(EPOCH + session)) + pd.Timedelta(minutes=minute - LOGIC.BAR_MINUTES)
        signal = LOGIC.get_straddle_signal(frame_for(strike), bar_start, in_position=current is not None)
        if not signal.ready:
            notes["held_candles_without_data" if current is not None else "candles_without_data"] += 1
            continue
        if current is not None and signal.action == LOGIC.EXIT:
            realized += close(current, minute, "SIGNAL")
            current = None
        elif current is None and signal.action == LOGIC.ENTER:
            ce, pe = Contract("CE", expiry, strike), Contract("PE", expiry, strike)
            ce_price, pe_price = book.price_at(ce, session, minute), book.price_at(pe, session, minute)
            assert ce_price is not None and pe_price is not None  # the signal needed both candles
            if frame_for(strike)["timestamp"].iloc[0].time() != LOGIC.SESSION_OPEN:
                notes["entries_with_late_vwap"] += 1
            current = StraddleTrade(
                session, ce, pe, minute, ce_price[0], pe_price[0], stale=not (ce_price[1] and pe_price[1])
            )
            closes = (book.bars(ce, session), book.bars(pe, session))
            marks = [ce_price[0], pe_price[0]]
    return trades


def new_notes() -> dict[str, int]:
    """The data-quality counters, all at zero."""

    return dict.fromkeys(
        ("days_without_options", "candles_without_data", "held_candles_without_data",
         "entries_with_late_vwap", "max_loss_days"), 0)


def _clock(minute: int) -> str:
    """Minutes after midnight as a readable time: 560 -> "09:20"."""

    return f"{minute // 60:02d}:{minute % 60:02d}"


def trades_table(trades: list[StraddleTrade], settings: Settings) -> pd.DataFrame:
    """One row per finished straddle, with every price needed to re-check it by hand."""

    rows = []
    for trade in trades:
        gross, after_slippage, net = trade_rupees(trade, settings)
        session = date.fromordinal(EPOCH + trade.session)
        rows.append({
            "session": session,
            "expiry": trade.ce.expiry,
            "expiry_day": session == trade.ce.expiry,
            "strike": trade.ce.strike,
            "entry_time": _clock(trade.entry_minute), "exit_time": _clock(trade.exit_minute),
            "ce_entry": trade.ce_entry, "pe_entry": trade.pe_entry,
            "ce_exit": trade.ce_exit, "pe_exit": trade.pe_exit,
            "exit_reason": trade.exit_reason, "stale_fill": trade.stale,
            "gross_rs": round(gross, 2),
            "slippage_rs": round(gross - after_slippage, 2),
            "charges_rs": round(after_slippage - net, 2),
            "net_rs": round(net, 2),
        })
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame, notes: dict[str, int], settings: Settings, sessions: int) -> str:
    """Plain-text report: headline, where the money went, then the breakdowns.

    ``sessions`` is the number of days replayed, including days without a trade, so
    "trades per day" is not flattered by leaving the quiet days out.
    """

    title = f"Short Straddle VWAP | NIFTY current-week ATM CE + PE sold, unhedged | qty {settings.qty} per leg"
    quality = (
        f"Data gaps              : {notes['days_without_options']} days without options, "
        f"{notes['candles_without_data']} flat and {notes['held_candles_without_data']} in-trade candles unusable, "
        f"{notes['entries_with_late_vwap']} entries on a late-starting VWAP"
    )
    if table.empty:
        return f"{title}\nTrades: 0 in {sessions} sessions\n{quality}"
    table = table.assign(year=pd.to_datetime(table["session"]).dt.year)
    daily = table.groupby("session")["net_rs"].sum()
    credit = table["ce_entry"] + table["pe_entry"]
    lines = [
        title,
        f"Period                 : {table['session'].min()} -> {table['session'].max()} ({sessions} sessions)",
        f"Trades                 : {len(table)} ({len(table) / sessions:.1f} per day); "
        f"max-loss days {notes['max_loss_days']}; stale fills {int(table['stale_fill'].sum())}",
        f"Gross rupees           : {stats_line(table['gross_rs'], 'Rs ')}",
        f"Net rupees             : {stats_line(table['net_rs'], 'Rs ')}",
        f"Where the gross went   : slippage Rs {table['slippage_rs'].sum():,.0f} "
        f"({settings.slippage_pct}% per order), charges Rs {table['charges_rs'].sum():,.0f}",
        f"Days                   : {(daily > 0).mean() * 100:.1f}% profitable; best Rs {daily.max():,.0f}; "
        f"worst Rs {daily.min():,.0f}; max drawdown Rs {max_drawdown(daily.to_numpy()):,.0f}",
        f"Credit per straddle    : median {credit.median():.1f} points",
        quality,
    ]
    table["day_type"] = np.where(table["expiry_day"], "expiry day", "other days")
    for label, key in (("By year", "year"), ("Expiry day or not", "day_type"), ("By exit reason", "exit_reason")):
        lines.append(f"\n{label} (net):")
        lines.extend(f"  {value!s:>12}: {stats_line(group['net_rs'], 'Rs ')}" for value, group in table.groupby(key))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Command-line flags; every default matches the live worker's."""

    parser = argparse.ArgumentParser(description="Short Straddle VWAP backtest (NIFTY weekly, unhedged)")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="NIFTY 1-minute OHLC CSV")
    parser.add_argument("--options-dir", default=str(DEFAULT_OPTIONS_DIR), help="Near-week expired-options folder")
    parser.add_argument("--lot-size", type=int, default=65)
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--slippage-pct", type=float, default=0.5, help="Per order, percent of premium")
    parser.add_argument("--brokerage", type=float, default=20.0, help="Rupees per order")
    parser.add_argument("--max-loss", type=float, default=MAX_LOSS_PER_LOT, help="Daily limit per lot (0 = off)")
    parser.add_argument("--start", default="", help="First session, YYYY-MM-DD")
    parser.add_argument("--end", default="", help="Last session, YYYY-MM-DD")
    parser.add_argument("--tag", default="", help="Added to the output file names, to keep runs apart")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load the data, replay every session and write trades, daily and summary files."""

    parser = build_parser()
    args = parser.parse_args(argv)
    # Refuse nonsense before the slow part: reading the option files takes minutes.
    if args.lot_size <= 0 or args.lots <= 0 or min(args.slippage_pct, args.brokerage, args.max_loss) < 0:
        parser.error("lot size/lots must be positive; slippage, brokerage and max loss non-negative")
    settings = Settings(args.lot_size * args.lots, args.slippage_pct, args.brokerage, args.max_loss * args.lots)
    prefix = OUTPUT_DIR / f"nifty_short_straddle_vwap{'_' + args.tag if args.tag else ''}"
    setup_logging(prefix)
    logging.info("Short Straddle VWAP | args=%s", vars(args))

    start = pd.Timestamp(args.start).date() if args.start else None
    end = pd.Timestamp(args.end).date() if args.end else None
    spot = load_spot(Path(args.data), start, end)
    # `load_spot` deliberately returns some days BEFORE --start (other strategies
    # need them to warm up). VWAP starts fresh every day, so skip them here.
    first = start.toordinal() - EPOCH if start else 0
    sessions = [int(s) for s in session_offsets(spot["timestamp"]).unique() if s >= first]
    logging.info("Loading option premiums and volume from %s", args.options_dir)
    book = OptionBook(load_option_frame(Path(args.options_dir), set(sessions), with_volume=True))
    # Judge only the period the option files cover; NIFTY history goes back further.
    covered = book.sessions
    sessions = [s for s in sessions if covered and covered[0] <= s <= covered[-1]]
    tape = SpotTape(spot)
    notes = new_notes()
    trades: list[StraddleTrade] = []
    for done, session in enumerate(sessions, start=1):
        trades += replay_day(book, session, partial(tape.open_at, session), settings, notes)
        if done % 250 == 0:
            logging.info("%d of %d sessions replayed, %d trades", done, len(sessions), len(trades))

    table = trades_table(trades, settings)
    summary = summarize(table, notes, settings, len(sessions))
    table.to_csv(f"{prefix}_trades.csv", index=False)
    if not table.empty:
        daily = table.groupby("session")[["gross_rs", "net_rs"]].sum()
        daily["cumulative_net_rs"] = daily["net_rs"].cumsum()
        daily.to_csv(f"{prefix}_daily.csv")
    Path(f"{prefix}_summary.txt").write_text(summary + "\n", encoding="utf-8")
    logging.info("Summary:\n%s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
