"""
Shared backtest harness for the two "Hedged Puts family" option-selling workers.

Which strategies
----------------
- Supertrend Bullish (``SupertrendBullishWorker``): on a 3-minute Supertrend
  flip to green, SELL the current-week PE priced nearest Rs 160 and BUY the
  current-week PE nearest Rs 10 as a hedge; close both on the flip back to red.
- Donchian Bearish (``DonchianBearishWorker``): on a 5-minute Donchian
  "bearish" signal between 09:25 and 10:59, SELL the CE nearest Rs 160 and BUY
  the CE nearest Rs 10; close both when spot rises 0.20% (stop) or falls
  0.40% (target) from the entry spot, checked every poll.

Both also close everything at 15:14, stop for the day once realised plus open
P&L reaches their max-loss (Rs 5,500 per lot by default), and price both legs
on the CURRENT-WEEK expiry -- the near-week folder ``algo.py
fetch-expired-options`` writes by default (``expired_options/nifty``).

How the replay mirrors the worker, minute by minute
---------------------------------------------------
At every minute ``m`` of a session, in the order the live loop runs:
1. the max-loss check marks both legs at the last completed minute's close;
2. the 15:14 square-off;
3. a strategy bar that has just completed is rebuilt from the trailing 7-day
   window (what the live store holds) and its entry/exit flag is acted on;
   orders fill at minute ``m``'s OPEN, and the strike picks use the closes of
   the minute that just ended (the LTPs the worker would have fetched);
4. a per-poll spot stop/target (Donchian only) is checked against minute
   ``m``'s high/low; a stop and a target in the same minute count as the stop,
   and the legs are priced at that minute's close.

Data limits, reported rather than hidden: the option files hold ATM-10 to
ATM+10 only, so a Rs 10 hedge that live would find further out is replaced by
the cheapest strike on file, and the report counts how often the hedge cost
more than ``--hedge-warn`` rupees.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Let this file import its siblings (expired_option_book, signal_port_backtest_common)
# no matter which folder the script is started from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from expired_option_book import (
    EPOCH,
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
    SpotTape,
    load_module,
    load_spot,
    max_drawdown,
    resample_complete,
    setup_logging,
    stats_line,
)

DEFAULT_DATA = OUTPUT_DIR / "nifty_renko_futures_5y_1min_data.csv"  # 1-minute NIFTY spot
# The hedged workers trade the CURRENT-week expiry, which is exactly what the
# default (--expiry-code 1) download holds.
DEFAULT_NEAR_OPTIONS_DIR = OUTPUT_DIR / "expired_options" / "nifty"

# Re-exported so the two thin strategy scripts import everything from here.
__all__ = ["DEFAULT_DATA", "SIGNAL_GEN_DIR", "HedgedSpec", "load_module", "run_hedged_backtest"]


@dataclass(frozen=True)
class HedgedSpec:
    """What distinguishes the two hedged workers (defaults = the master's).

    All times are minutes after midnight (09:25 = 565). A "spread" here is a
    CREDIT spread: we SELL a richer option (the main leg, ~Rs 160) and BUY a
    cheap one further out of the money (the hedge, ~Rs 10) so the worst-case
    loss is capped by the gap between their strikes.
    """

    key: str  # output-file stem, e.g. "supertrend_bullish"
    display: str  # human name for logs and the summary
    right: str  # "PE" for the bullish put spread, "CE" for the bearish call spread
    timeframe: int  # strategy bar size in minutes
    min_rows: int  # bars the worker needs before it evaluates
    start_minute: int  # no evaluation before this minute of day
    entry_cutoff_minute: int  # no NEW entry at or after this minute
    square_off_minute: int  # everything closes here (15:14)
    cooldown_minutes: int  # no entry this long after an exit (0 = none)
    entry_column: str  # bar flag that opens the spread
    exit_column: str | None  # bar flag that closes it (None = spot stop/target only)
    spot_stop_pct: float | None  # per-poll spot stop, fraction of entry spot (bearish: +0.20%)
    spot_target_pct: float | None  # per-poll spot target (bearish: -0.40%)
    main_target_premium: float = 160.0  # MAIN_PUT/CALL_TARGET_PREMIUM: sell the option priced nearest this
    hedge_target_premium: float = 10.0  # HEDGE_PUT/CALL_TARGET_PREMIUM: buy the option priced nearest this
    max_loss: float = 5500.0  # BULLISH/BEARISH_MAX_LOSS per lot, rupees


@dataclass
class Spread:
    """One hedged position: a SOLD main leg and a BOUGHT hedge leg.

    Selling the main leg collects its premium up front; it profits when that
    premium shrinks. The bought hedge costs a little and only pays off in a big
    adverse move, which is what caps the loss.
    """

    session: date  # trading day
    entry_minute: int  # minutes after midnight of the entry fill
    entry_spot: float  # NIFTY at entry (the Donchian stop/target are % of this)
    main: Contract  # the SOLD option
    hedge: Contract  # the BOUGHT option
    main_entry: float  # premium received for the main leg
    hedge_entry: float  # premium paid for the hedge
    exit_minute: int = 0
    exit_spot: float = 0.0
    main_exit: float = 0.0  # premium paid to buy the main leg back
    hedge_exit: float = 0.0  # premium received selling the hedge
    exit_reason: str = ""  # SIGNAL_EXIT / EXIT_SL / EXIT_TARGET / TIME_CUTOFF / MAX_LOSS
    stale: bool = False  # True if any leg price came from an earlier minute
    unpriced: bool = False  # True if a leg had NO exit price at all: excluded from rupee results
    extra: dict[str, Any] = field(default_factory=dict)


def _pick(chain: dict[Contract, tuple[float, float]], right: str, target: float,
          exclude: Contract | None = None) -> Contract | None:
    """The contract whose premium is nearest ``target`` (ties go to the lower strike).

    This mirrors the master's ``pick_put_by_target_premium``: scan every
    contract of the wanted right, measure how far its premium is from the
    target, keep the closest. ``exclude`` stops the hedge from landing on the
    very contract chosen as the main leg. Returns None for an empty chain.
    """

    best: tuple[float, int, Contract] | None = None
    for contract, (close, _oi) in chain.items():
        if contract.right != right or contract == exclude or not np.isfinite(close) or close <= 0:
            continue
        # Compare by (distance, strike): on equal distance the lower strike wins.
        candidate = (abs(close - target), contract.strike, contract)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return None if best is None else best[2]


def spread_pnl(s: Spread, main_exit: float, hedge_exit: float, qty: int, slippage_pct: float,
               brokerage: float) -> tuple[float, float]:
    """Net rupees and costs of a spread closed at the given leg prices.

    Returns ``(net, costs)``. Slippage always works against us: a sale fills a
    little lower and a purchase a little higher than the quoted price.

    Example (no slippage, qty 65): sold the main at 160, bought it back at 100
    (+60 x 65); bought the hedge at 10, sold it at 6 (-4 x 65) -> gross Rs 3,640
    before costs.
    """

    slip = slippage_pct / 100
    # Main leg: SOLD at entry, BOUGHT back at exit.
    main_sell, main_buy = s.main_entry * (1 - slip), main_exit * (1 + slip)
    # Hedge leg: BOUGHT at entry, SOLD at exit.
    hedge_buy, hedge_sell = s.hedge_entry * (1 + slip), hedge_exit * (1 - slip)
    costs = (round_trip_costs(main_buy, main_sell, qty, brokerage)
             + round_trip_costs(hedge_buy, hedge_sell, qty, brokerage))
    gross = (main_sell - main_buy) * qty + (hedge_sell - hedge_buy) * qty
    return gross - costs, costs


def replay_hedged(spec: HedgedSpec, spot: pd.DataFrame, book: OptionBook,
                  signals: Callable[[pd.DataFrame], pd.DataFrame], *, qty: int, slippage_pct: float,
                  brokerage: float, max_loss: float, start: date | None, end: date | None,
                  ) -> tuple[list[Spread], dict[str, int]]:
    """Walk every minute of every session exactly as the worker's loop would.

    Unlike the ATM harness (which only needs to wake when a bar completes),
    these workers act BETWEEN bars too -- the max-loss check and the Donchian
    spot stop run on every poll -- so this loop visits every 1-minute candle
    and asks "did a strategy bar just complete?" along the way.

    ``signals`` turns a window of strategy bars into the frame whose last row
    carries ``spec.entry_column`` / ``spec.exit_column`` flags.
    """

    bars = resample_complete(spot, spec.timeframe)
    bar_sessions = session_offsets(bars["timestamp"]).to_numpy()
    bar_end = (bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute).to_numpy() + spec.timeframe
    # The bar that completes at (session, minute), looked up by a packed key.
    completes_at = {int(s) * 2048 + int(m): i for i, (s, m) in enumerate(zip(bar_sessions, bar_end, strict=True))}
    # For every bar, where its 7-day live window starts (see the ATM harness).
    window_lo = np.searchsorted(bar_sessions, bar_sessions - LOOKBACK_DAYS, side="left")

    stamps = spot["timestamp"]
    sessions = session_offsets(stamps).to_numpy()
    minutes = (stamps.dt.hour * 60 + stamps.dt.minute).to_numpy()
    highs, lows = spot["high"].to_numpy(float), spot["low"].to_numpy(float)
    tape = SpotTape(spot)
    first = (start.toordinal() - EPOCH) if start else None
    last = (end.toordinal() - EPOCH) if end else None

    spreads: list[Spread] = []
    notes = {"signals": 0, "entries_skipped_no_chain": 0, "max_loss_days": 0, "hedge_off_target": 0}
    # Row ranges [start, end) of each trading day inside the 1-minute arrays.
    session_starts = np.flatnonzero(np.r_[True, sessions[1:] != sessions[:-1]])
    session_ends = np.r_[session_starts[1:], len(sessions)]

    def leg_price(contract: Contract, session: int, minute: int, field_close: bool) -> tuple[float, bool] | None:
        """One leg's price at ``minute``: its open (an order sent now), or its close.

        The close is used for a stop hit INSIDE a minute: the worker reacts
        within seconds, so the option's price by the end of that minute is the
        nearest the 1-minute data can get.
        """

        if field_close:  # the close of `minute` itself
            bar = book.bars(contract, session).get(minute)
            if bar is not None:
                return bar[3], True
            return book.price_at(contract, session, minute)
        return book.price_at(contract, session, minute)

    def close(s: Spread, session: int, minute: int, reason: str, *, at_close: bool,
              spot_price: float | None) -> float:
        """Book a spread's exit at ``minute`` and return its net rupees."""

        main = leg_price(s.main, session, minute, at_close)
        hedge = leg_price(s.hedge, session, minute, at_close)
        s.exit_minute, s.exit_reason = minute, reason
        s.exit_spot = spot_price if spot_price is not None else (tape.open_at(session, minute) or s.entry_spot)
        spreads.append(s)
        if main is None or hedge is None:
            # A leg has no price at or before this minute today: rather than
            # invent one, the spread is marked UNPRICED and left out of the
            # rupee results (it books nothing towards the kill switch either).
            s.unpriced = True
            return 0.0
        s.main_exit, s.hedge_exit = main[0], hedge[0]
        s.stale = s.stale or not (main[1] and hedge[1])
        return spread_pnl(s, s.main_exit, s.hedge_exit, qty, slippage_pct, brokerage)[0]

    for lo, hi in zip(session_starts, session_ends, strict=True):
        session = int(sessions[lo])
        if (first is not None and session < first) or (last is not None and session > last):
            continue
        expiry = book.expiry_on(session)
        open_spread: Spread | None = None
        realized = 0.0
        cooldown_until = -1
        halted = False

        # Fresh state for each trading day, like a worker that starts every morning.
        for j in range(lo, hi):
            minute = int(minutes[j])
            if halted or minute < spec.start_minute:
                continue  # stopped for the day, or before the strategy's start time
            # 1. max-loss on the last completed minute's marks
            if open_spread is None and max_loss > 0 and realized <= -max_loss:
                # Flat, but today's booked losses alone hit the limit: the live
                # kill switch (realised + open, open = 0) stops the worker too.
                halted = True
                notes["max_loss_days"] += 1
                continue
            if open_spread is not None and max_loss > 0:
                # Mark each leg at its LAST price (the live LTP): the close of the
                # minute that just ended, or the latest earlier close when that
                # minute had no print -- the cheap hedge often skips minutes, and
                # skipping the check then would let a breach run on unseen.
                main_mark = leg_price(open_spread.main, session, minute - 1, True)
                hedge_mark = leg_price(open_spread.hedge, session, minute - 1, True)
                if main_mark and hedge_mark:
                    open_pnl = spread_pnl(open_spread, main_mark[0], hedge_mark[0], qty, slippage_pct, brokerage)[0]
                    if realized + open_pnl <= -max_loss:
                        realized += close(open_spread, session, minute, "MAX_LOSS", at_close=False, spot_price=None)
                        open_spread, halted = None, True
                        notes["max_loss_days"] += 1
                        continue
            # 2. square-off
            if minute >= spec.square_off_minute:
                if open_spread is not None:
                    realized += close(open_spread, session, minute, "TIME_CUTOFF", at_close=False, spot_price=None)
                    open_spread = None
                halted = True
                continue
            # 3. a strategy bar completing now (None when this minute closes no bar)
            i = completes_at.get(session * 2048 + minute)
            window = bars.iloc[int(window_lo[i]) : i + 1] if i is not None else None
            if window is not None and len(window) >= spec.min_rows:
                frame = signals(window)
                row = frame.iloc[-1] if frame is not None and not frame.empty else None
                exit_flag = row is not None and spec.exit_column and bool(row.get(spec.exit_column, False))
                if open_spread is not None and exit_flag:
                    realized += close(open_spread, session, minute, "SIGNAL_EXIT", at_close=False, spot_price=None)
                    open_spread, cooldown_until = None, minute + spec.cooldown_minutes
                elif (row is not None and open_spread is None and bool(row.get(spec.entry_column, False))
                      and minute < spec.entry_cutoff_minute and minute >= cooldown_until and expiry is None):
                    # A signal on a day the option folder does not cover: count it,
                    # so missing days show up in the report instead of vanishing.
                    notes["entries_skipped_no_chain"] += 1
                elif (row is not None and open_spread is None and bool(row.get(spec.entry_column, False))
                      and minute < spec.entry_cutoff_minute and minute >= cooldown_until):
                    notes["signals"] += 1
                    # Pick strikes from the closes of the minute that just ended
                    # (the LTPs the worker fetches); fill at this minute's open.
                    chain = book.chain(session, minute - 1, expiry)
                    main = _pick(chain, spec.right, spec.main_target_premium)
                    hedge = _pick(chain, spec.right, spec.hedge_target_premium, exclude=main)
                    entry_spot = tape.open_at(session, minute)
                    main_px = book.price_at(main, session, minute) if main else None
                    hedge_px = book.price_at(hedge, session, minute) if hedge else None
                    if main is None or hedge is None or main_px is None or hedge_px is None or entry_spot is None:
                        notes["entries_skipped_no_chain"] += 1
                    else:
                        # The files stop at ATM+-10, so a true Rs 10 option may be
                        # further out than the data reaches; count those entries.
                        if chain[hedge][0] > spec.hedge_target_premium * 2:
                            notes["hedge_off_target"] += 1
                        open_spread = Spread(
                            session=date.fromordinal(EPOCH + session), entry_minute=minute, entry_spot=entry_spot,
                            main=main, hedge=hedge, main_entry=main_px[0], hedge_entry=hedge_px[0],
                            stale=not (main_px[1] and hedge_px[1]),
                        )
            # 4. per-poll spot stop/target inside this minute
            if open_spread is not None and spec.spot_stop_pct is not None:
                sign = 1 if spec.right == "CE" else -1  # a short-call spread loses when spot RISES
                stop = open_spread.entry_spot * (1 + sign * spec.spot_stop_pct)
                target = open_spread.entry_spot * (1 - sign * (spec.spot_target_pct or 0.0))
                hit_stop = highs[j] >= stop if sign > 0 else lows[j] <= stop
                hit_target = lows[j] <= target if sign > 0 else highs[j] >= target
                if hit_stop or hit_target:
                    reason = "EXIT_SL" if hit_stop else "EXIT_TARGET"
                    level = stop if hit_stop else target
                    realized += close(open_spread, session, minute, reason, at_close=True, spot_price=level)
                    open_spread = None
        if open_spread is not None:  # data ended before 15:14
            close(open_spread, session, spec.square_off_minute, "TIME_CUTOFF", at_close=False, spot_price=None)
    return spreads, notes


def spreads_table(spreads: list[Spread], *, qty: int, slippage_pct: float, brokerage: float) -> pd.DataFrame:
    """One row per finished spread: both legs' prices, costs and net rupees."""

    rows = []
    for s in spreads:
        # An unpriced spread keeps blank costs/net so the stats (which drop
        # blanks) leave it out rather than count an invented result.
        net, costs = (None, None) if s.unpriced else spread_pnl(s, s.main_exit, s.hedge_exit, qty,
                                                                  slippage_pct, brokerage)
        rows.append({
            "session": s.session,
            "entry_time": f"{s.entry_minute // 60:02d}:{s.entry_minute % 60:02d}",
            "exit_time": f"{s.exit_minute // 60:02d}:{s.exit_minute % 60:02d}",
            "entry_spot": round(s.entry_spot, 2), "exit_spot": round(s.exit_spot, 2),
            "main": f"SELL {s.main.strike}{s.main.right} {s.main.expiry}",
            "main_entry": round(s.main_entry, 2), "main_exit": round(s.main_exit, 2),
            "hedge": f"BUY {s.hedge.strike}{s.hedge.right}",
            "hedge_entry": round(s.hedge_entry, 2), "hedge_exit": round(s.hedge_exit, 2),
            "exit_reason": s.exit_reason, "stale_fill": s.stale,
            "costs_rs": None if costs is None else round(costs, 2),
            "net_rs": None if net is None else round(net, 2),
        })
    return pd.DataFrame(rows)


def summarize_hedged(table: pd.DataFrame, notes: dict[str, int], spec: HedgedSpec, qty: int) -> str:
    """Plain-text report: headline numbers, the data-quality counters, then by year / exit reason."""

    if table.empty:
        return f"{spec.display}\nTrades: 0  (signals {notes['signals']})"
    table = table.copy()
    table["year"] = pd.to_datetime(table["session"]).dt.year
    daily = table.groupby("session")["net_rs"].sum()
    lines = [
        f"{spec.display} | NIFTY current-week {spec.right} credit spread (SELL ~Rs {spec.main_target_premium:.0f}, "
        f"BUY ~Rs {spec.hedge_target_premium:.0f}) | qty {qty}",
        f"Period                 : {table['session'].min()} -> {table['session'].max()}",
        f"Trades                 : {len(table)}  (signals acted on {notes['signals']}, skipped for missing "
        f"chain {notes['entries_skipped_no_chain']}, max-loss days {notes['max_loss_days']})",
        f"Net rupees             : {stats_line(table['net_rs'], 'Rs ')}",
        f"Daily max drawdown     : Rs {max_drawdown(daily.to_numpy()):,.0f}; costs Rs {table['costs_rs'].sum():,.0f}",
        f"Hedge premium          : median Rs {table['hedge_entry'].median():.2f}; above Rs "
        f"{spec.hedge_target_premium * 2:.0f} on {notes['hedge_off_target']} entries (strike range limit); "
        f"stale fills {int(table['stale_fill'].sum())}",
        f"Main premium           : median Rs {table['main_entry'].median():.2f}",
    ]
    for label, key in (("By year", "year"), ("By exit reason", "exit_reason")):
        lines.append(f"\n{label}:")
        for value, group in table.groupby(key):
            lines.append(f"  {value!s:>12}: {stats_line(group['net_rs'], 'Rs ')}")
    return "\n".join(lines)


def run_hedged_backtest(spec: HedgedSpec, signals: Callable[[pd.DataFrame], pd.DataFrame],
                        argv: list[str] | None = None) -> int:
    """CLI entry point shared by the two hedged strategy scripts.

    Loads spot and the near-week option folder, replays ``spec`` minute by
    minute, and writes ``Backtest Outputs/nifty_<key>_{trades,daily,summary}``.
    """

    parser = argparse.ArgumentParser(description=f"{spec.display} backtest (hedged option selling)")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="NIFTY 1-minute OHLC CSV")
    parser.add_argument("--options-dir", default=str(DEFAULT_NEAR_OPTIONS_DIR),
                        help="Near-week (--expiry-code 1) expired-options folder")
    parser.add_argument("--lot-size", type=int, default=65)
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--slippage-pct", type=float, default=0.5, help="Per side, percent of premium")
    parser.add_argument("--brokerage", type=float, default=20.0, help="Rupees per order")
    parser.add_argument("--max-loss", type=float, default=spec.max_loss, help="Daily kill switch per lot set (0 = off)")
    parser.add_argument("--start", default="")
    parser.add_argument("--end", default="")
    args = parser.parse_args(argv)
    if args.lot_size <= 0 or args.lots <= 0 or args.slippage_pct < 0 or args.brokerage < 0:
        parser.error("lot size/lots must be positive; slippage and brokerage non-negative")

    prefix = OUTPUT_DIR / f"nifty_{spec.key}"
    setup_logging(prefix)
    logging.info("%s | args=%s | spec=%s", spec.display, vars(args), spec)
    start = pd.Timestamp(args.start).date() if args.start else None
    end = pd.Timestamp(args.end).date() if args.end else None
    spot = load_spot(Path(args.data), start, end)
    sessions = {int(s) for s in session_offsets(spot["timestamp"]).unique()}
    logging.info("Loading current-week option premiums from %s", args.options_dir)
    book = OptionBook(load_option_frame(Path(args.options_dir), sessions))
    qty = args.lot_size * args.lots
    # The worker's max loss is per lot of size, so more lots raise it in step.
    max_loss = args.max_loss * args.lots if args.max_loss > 0 else 0.0
    spreads, notes = replay_hedged(spec, spot, book, signals, qty=qty, slippage_pct=args.slippage_pct,
                                   brokerage=args.brokerage, max_loss=max_loss, start=start, end=end)
    table = spreads_table(spreads, qty=qty, slippage_pct=args.slippage_pct, brokerage=args.brokerage)
    summary = summarize_hedged(table, notes, spec, qty)
    table.to_csv(f"{prefix}_trades.csv", index=False)
    if not table.empty:
        daily = table.groupby("session")["net_rs"].sum().to_frame("net_rs")
        daily["cumulative_rs"] = daily["net_rs"].cumsum()
        daily.to_csv(f"{prefix}_daily.csv")
    Path(f"{prefix}_summary.txt").write_text(summary + "\n", encoding="utf-8")
    logging.info("Summary:\n%s", summary)
    return 0
