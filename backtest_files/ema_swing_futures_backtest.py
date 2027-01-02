"""
Backtest the EMA Swing worker (15-minute candles, index and share futures, held for days).

The rule is NOT re-written here. This script calls the very functions the live worker
calls (``ema_swing_signal_generator.py``), so the two cannot disagree about a signal.

How one instrument is replayed
------------------------------
The worker's day is copied, including its blind spots:
- a candle is decided at the first minute after it closes;
- the day's last two candles (15:00 and 15:15) are decided at 09:15 the next morning,
  because the runner stops at 15:15;
- stops and targets are watched minute by minute, but not between 15:15 and 15:30;
- a price that jumps past a stop or target overnight fills at the morning's price,
  which can be much worse (or better) than the level;
- when one minute touches both the stop and the target, the stop counts. 1-minute
  candles cannot show which came first, so the worse one is assumed;
- a contract is closed at 15:10 on its last day and never rolled over.

Where the futures prices come from
----------------------------------
The history holds index and share prices, not futures. A future normally costs a bit
more, and that extra shrinks to zero by its last day. ``--carry-pct`` (default 6.5% a
year) models it: future = price x (1 + 6.5% x days left / 365).

Example: NIFTY at 26,000 with 20 days left gives a future of 26,093. If NIFTY has not
moved five days later, the future is worth 26,069: a long lost 24 points to time alone,
and a short gained them. That is why ignoring it would flatter longs.

What makes a result look better or worse than live
--------------------------------------------------
- Real premiums vary, and can even be negative around dividends.
- Slippage is a flat guess. Sensex futures trade rarely, so theirs is probably too low.
- The worker's loss limit over ALL instruments is not replayed; the report counts the
  days on which the closed trades alone would have reached it.
- Lot sizes and charges are today's for every year, so that years compare fairly.
- The shares were picked today. Shares that did badly and dropped out are missing.

Run:  python algo.py backtest --strategy ema-swing-futures
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# Make the sibling helpers importable from any working directory.
ROOT_DIR = Path(__file__).resolve().parents[1]
for _folder in (ROOT_DIR / "backtest_files", ROOT_DIR / "dependencies", ROOT_DIR / "data_extractors"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from expiry_calendar import monthly_expiry_dates
from futures_contracts import load_futures
from signal_port_backtest_common import (
    OUTPUT_DIR,
    SIGNAL_GEN_DIR,
    load_module,
    max_drawdown,
    setup_logging,
    stats_line,
)

LOGIC = load_module(SIGNAL_GEN_DIR / "ema_swing_signal_generator.py")

INSTRUMENTS = ("NIFTY", "BANKNIFTY", "SENSEX", "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "BHARTIARTL",
               "ITC", "LT", "SBIN", "AXISBANK")
# The two older downloads have names of their own; every other one follows one pattern.
DATA_FILES = {
    "NIFTY": "nifty_renko_futures_5y_1min_data.csv",
    "BANKNIFTY": "banknifty_renko_futures_5y_1min_data.csv",
}

# Times as minutes after midnight (09:15 -> 555).
SESSION_OPEN, WORKER_STOP, EXPIRY_EXIT, SESSION_CLOSE = 555, 915, 910, 930
# The worker refuses new trades while an impossible overnight jump is in its history.
MAX_JUMP = 0.20
HISTORY_CANDLES = 1500  # about the 89 days the worker loads
LOSS_LIMIT = 130_000.0  # the worker's EMA_SWING_MAX_LOSS for one lot

# Charges on index and share futures since April 2026, as fractions of the trade's value.
STT_SELL = 0.0005  # Securities Transaction Tax, on the sale only
EXCHANGE = 0.0000183  # NSE's transaction charge, both ways
SEBI_FEE = 0.000001  # Rs 10 per crore, both ways
STAMP_BUY = 0.00002  # stamp duty, on the purchase only
GST = 0.18  # on brokerage, exchange charge and SEBI fee


@dataclass(frozen=True)
class Settings:
    """What a run needs besides the rule itself (CLI flags fill these in)."""

    lots: int = 1
    slippage_pct: float = 0.02  # percent of the price, on EACH order
    brokerage: float = 20.0  # rupees per order
    carry_pct: float = 6.5  # yearly premium of a future over its index or share


@dataclass
class SwingTrade:
    """One finished trade. ``spot`` prices are the index's or share's own."""

    instrument: str
    direction: str
    lot_size: int
    expiry: date
    entry_time: pd.Timestamp
    entry_spot: float
    stop: float
    target: float
    exit_time: pd.Timestamp
    exit_spot: float
    reason: str


def charges(buy_value: float, sell_value: float, brokerage: float) -> float:
    """Rupee charges for one bought and sold future (in either order), brokerage included.

    Example: one NIFTY lot bought for 16,90,000 and sold for 16,95,000 pays about Rs 848
    of STT, 62 to the exchange, 34 stamp duty, 40 brokerage and 19 GST: about Rs 1,006.
    """

    turnover = buy_value + sell_value
    taxed = 2 * brokerage + turnover * (EXCHANGE + SEBI_FEE)
    return taxed * (1 + GST) + sell_value * STT_SELL + buy_value * STAMP_BUY


def future_price(spot: float, day: date, expiry: date, carry_pct: float) -> float:
    """The modelled future: the price itself plus the premium for the days that are left."""

    return spot * (1 + carry_pct / 100 * max((expiry - day).days, 0) / 365)


def trade_rupees(trade: SwingTrade, settings: Settings) -> tuple[float, float, float]:
    """(from the price itself, after the premium, net of slippage and charges)."""

    sign, quantity = LOGIC.SIGN[trade.direction], trade.lot_size * settings.lots
    spot_result = sign * (trade.exit_spot - trade.entry_spot) * quantity
    entry = future_price(trade.entry_spot, trade.entry_time.date(), trade.expiry, settings.carry_pct)
    exit_ = future_price(trade.exit_spot, trade.exit_time.date(), trade.expiry, settings.carry_pct)
    future_result = sign * (exit_ - entry) * quantity
    slippage = (entry + exit_) * settings.slippage_pct / 100 * quantity
    bought, sold = (entry, exit_) if sign > 0 else (exit_, entry)
    return spot_result, future_result, future_result - slippage - charges(
        bought * quantity, sold * quantity, settings.brokerage
    )


class Replay:
    """One instrument's history, prepared once so that the replay itself is fast."""

    def __init__(self, name: str, minutes: pd.DataFrame, lot_size: int, config: object) -> None:
        """Keep regular-session minutes as arrays and work out all 15-minute indicators.

        Computing the indicators once over the whole history is honest because none of
        them looks ahead; a test of the generator proves that.
        """

        stamps = pd.to_datetime(minutes["timestamp"])
        clock = stamps.dt.hour * 60 + stamps.dt.minute
        inside = ((clock >= SESSION_OPEN) & (clock < SESSION_CLOSE)).to_numpy()
        minutes = minutes.loc[inside].reset_index(drop=True)
        self.name, self.lot_size, self.config = name, lot_size, config
        self.stamp = stamps[inside].reset_index(drop=True)
        self.clock = clock[inside].to_numpy()
        self.open, self.high, self.low = (minutes[c].to_numpy(float) for c in ("open", "high", "low"))

        self.frame = LOGIC.add_indicators(LOGIC.build_fifteen_minute_bars(minutes), config)
        # Which candles could possibly matter. Asking the full rule about all 32,000 would
        # take minutes per instrument; these two columns come from the rule's own module.
        crossed = LOGIC.crossed(self.frame, LOGIC.LONG) | LOGIC.crossed(self.frame, LOGIC.SHORT)
        self.crossed = crossed.to_numpy()
        self.holds = {side: LOGIC.pattern_holds(self.frame, side).to_numpy() for side in (LOGIC.LONG, LOGIC.SHORT)}
        self.jumps = (LOGIC.overnight_jumps(self.frame) > MAX_JUMP).to_numpy()
        self.expiries = monthly_expiry_dates(self.stamp.dt.date.unique(), name)

    def decisions(self) -> list[tuple[int, int, int]]:
        """Every moment the worker decides: (index of the minute, newest candle, how many new ones).

        A candle that closes by 15:00 is decided at the next minute of the same day. Later
        ones pile up and are decided together at the next day's first minute.
        """

        starts = self.frame["timestamp"]
        bar_clock = (starts.dt.hour * 60 + starts.dt.minute).to_numpy()
        close = (starts + pd.Timedelta(minutes=LOGIC.BAR_MINUTES)).to_numpy()
        # First traded minute at or after each candle's close. For a day's last candle
        # that is already the next morning.
        act = np.searchsorted(self.stamp.to_numpy(), close, side="left")
        late = bar_clock + LOGIC.BAR_MINUTES >= WORKER_STOP
        out: list[tuple[int, int, int]] = []
        waiting = 0
        for bar in range(len(starts)):
            waiting += 1
            last_of_day = bar + 1 == len(starts) or starts.iloc[bar + 1].date() != starts.iloc[bar].date()
            if late[bar] and not last_of_day:
                continue  # the 15:00 candle waits for the 15:15 one
            if act[bar] < len(self.stamp):
                out.append((int(act[bar]), bar, waiting))
            waiting = 0
        return out

    def run(self, start: date | None = None) -> list[SwingTrade]:
        """Replay the whole history and return the finished trades entered from ``start`` on.

        A trade still open when the data ends is left out: it has no result yet.
        """

        trades: list[SwingTrade] = []
        current: SwingTrade | None = None
        cursor = 0  # first minute not yet checked against the open trade's levels
        for minute, bar, fresh in self.decisions():
            if current is not None and self._watch(current, cursor, minute):
                trades.append(current)
                current = None
            if current is not None and self._hit(current, minute, self.open[minute]):
                # Like the worker: levels are looked at before the candle is decided.
                trades.append(current)
                current = None
            elif current is not None:
                if not self.holds[current.direction][bar - fresh + 1 : bar + 1].all():
                    decision = self._ask(bar, fresh, current.direction)
                    if decision.action == LOGIC.EXIT:
                        self._finish(current, minute, self.open[minute], decision.reason)
                        trades.append(current)
                        current = None
            elif self.crossed[bar - fresh + 1 : bar + 1].any():
                current = self._enter(minute, bar, fresh, start)
            cursor = minute
        if current is not None and self._watch(current, cursor, len(self.stamp)):
            trades.append(current)
        return trades

    def _ask(self, bar: int, fresh: int, holding: str):
        """Put the question to the shared rule, exactly as the worker does."""

        rows = self.frame.iloc[max(0, bar - fresh) : bar + 1]
        return LOGIC.decide(rows, holding=holding, fresh=fresh, config=self.config)

    def _enter(self, minute: int, bar: int, fresh: int, start: date | None) -> SwingTrade | None:
        """Open a trade at this minute's first price if the rule and the data allow it."""

        moment = self.stamp.iloc[minute]
        decision = self._ask(bar, fresh, "")
        if decision.action != LOGIC.ENTER or (start and moment.date() < start):
            return None
        if self.jumps[max(0, bar - HISTORY_CANDLES) : bar + 1].any():
            return None
        price = float(self.open[minute])
        plan = LOGIC.plan_trade(decision.direction, price, decision.stop, self.config)
        if plan is None:
            return None
        # As in the runner: on expiry day the next month's contract is used.
        expiry = next(day for day in self.expiries if day > moment.date())
        return SwingTrade(
            self.name, decision.direction, self.lot_size, expiry, moment, price, plan.stop, plan.target,
            exit_time=moment, exit_spot=price, reason="",  # filled in by `_finish`
        )

    def _watch(self, trade: SwingTrade, first: int, end: int) -> bool:
        """Check the minutes ``first`` to ``end`` (exclusive). True when the trade ended."""

        for i in range(first, end):
            if self.clock[i] >= WORKER_STOP:
                continue  # nobody is watching between 15:15 and 15:30
            today = self.stamp.iloc[i].date()
            if today > trade.expiry or (today == trade.expiry and self.clock[i] >= EXPIRY_EXIT):
                self._finish(trade, i, self.open[i], "EXPIRY")
                return True
            if self._hit(trade, i, self.open[i]):
                return True
            adverse, favourable = (self.low, self.high) if trade.direction == LOGIC.LONG else (self.high, self.low)
            # The stop comes first on purpose: see "the stop counts" above.
            touches = ((adverse[i], trade.stop, LOGIC.STOP), (favourable[i], trade.target, LOGIC.TARGET))
            for price, level, word in touches:
                if LOGIC.level_hit(trade.direction, price, trade.stop, trade.target) == word:
                    self._finish(trade, i, level, word)
                    return True
        return False

    def _hit(self, trade: SwingTrade, i: int, price: float) -> bool:
        """Close at ``price`` when it is already at or past a level (a gap, or a minute's open)."""

        reason = LOGIC.level_hit(trade.direction, price, trade.stop, trade.target)
        if reason:
            self._finish(trade, i, price, reason)
        return bool(reason)

    def _finish(self, trade: SwingTrade, i: int, price: float, reason: str) -> None:
        """Write the exit onto the trade."""

        trade.exit_time, trade.exit_spot, trade.reason = self.stamp.iloc[i], float(price), reason


def trades_table(trades: Sequence[SwingTrade], settings: Settings) -> pd.DataFrame:
    """One row per trade in order of exit, with every price needed to re-check it by hand."""

    rows = []
    for trade in sorted(trades, key=lambda item: (item.exit_time, item.instrument)):
        spot, future, net = trade_rupees(trade, settings)
        rows.append({
            "instrument": trade.instrument, "direction": trade.direction, "lot_size": trade.lot_size,
            "expiry": trade.expiry, "entry_time": trade.entry_time, "exit_time": trade.exit_time,
            "nights": (trade.exit_time.date() - trade.entry_time.date()).days,
            "entry_spot": round(trade.entry_spot, 2), "stop": round(trade.stop, 2), "target": round(trade.target, 2),
            "exit_spot": round(trade.exit_spot, 2), "exit_reason": trade.reason,
            "spot_rs": round(spot, 2), "premium_rs": round(future - spot, 2),
            "costs_rs": round(future - net, 2), "net_rs": round(net, 2),
        })
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame, settings: Settings, notes: Sequence[str]) -> str:
    """Plain-text report: the total, then every instrument, side, year and exit reason.

    All instruments are always shown, also the bad ones: with thirteen of them, picking
    out the best after the fact would say more about luck than about the rule.
    """

    title = f"EMA Swing futures | {settings.lots} lot(s) per trade | carry {settings.carry_pct}% a year"
    if table.empty:
        return "\n".join([title, "Trades: 0", *notes])
    exits = pd.to_datetime(table["exit_time"])
    table = table.assign(year=exits.dt.year, day=exits.dt.date)
    nights = table["nights"]
    daily = table.groupby("day")["net_rs"].sum()
    limit = LOSS_LIMIT * settings.lots
    lines = [
        title,
        f"Period                 : {table['entry_time'].min():%Y-%m-%d} -> {table['exit_time'].max():%Y-%m-%d}",
        f"Net rupees             : {stats_line(table['net_rs'], 'Rs ')}",
        f"Before all costs       : Rs {table['spot_rs'].sum():,.0f} from prices, "
        f"Rs {table['premium_rs'].sum():,.0f} from the futures premium",
        f"Costs                  : Rs {table['costs_rs'].sum():,.0f} "
        f"(slippage {settings.slippage_pct}% per order, brokerage, taxes)",
        f"Held overnight         : {(nights > 0).mean() * 100:.0f}% of trades, longest {nights.max()} nights",
        f"By exit day            : best Rs {daily.max():,.0f}; worst Rs {daily.min():,.0f}; "
        f"max drawdown Rs {max_drawdown(daily.to_numpy()):,.0f}; days past the Rs {limit:,.0f} limit: "
        f"{int((daily <= -limit).sum())}",
        *notes,
    ]
    table["side"] = table["instrument"] + " " + table["direction"]
    groups = (("By instrument", "instrument"), ("By instrument and side", "side"), ("By side", "direction"),
              ("By year of exit", "year"), ("By exit reason", "exit_reason"))
    for label, key in groups:
        lines.append(f"\n{label} (net):")
        lines.extend(f"  {value!s:>18}: {stats_line(group['net_rs'], 'Rs ')}" for value, group in table.groupby(key))
    return "\n".join(lines)


def read_minutes(path: Path, end: date | None) -> pd.DataFrame:
    """One instrument's 1-minute candles in time order, up to and including ``end``."""

    frame = pd.read_csv(path, usecols=["timestamp", "open", "high", "low", "close"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.dropna().sort_values("timestamp").drop_duplicates("timestamp")
    if end:
        frame = frame[frame["timestamp"] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return frame.reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    """Command-line flags; the defaults are the worker's own settings."""

    parser = argparse.ArgumentParser(description="EMA Swing futures backtest (15-minute, multi-day)")
    parser.add_argument("--instruments", default=",".join(INSTRUMENTS), help="Names separated by commas")
    parser.add_argument("--data-dir", default=str(OUTPUT_DIR), help="Folder with the 1-minute CSV files")
    parser.add_argument("--side", choices=["both", "long", "short"], default="both")
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--slippage-pct", type=float, default=0.02, help="Per order, percent of the price")
    parser.add_argument("--brokerage", type=float, default=20.0, help="Rupees per order")
    parser.add_argument("--carry-pct", type=float, default=6.5, help="Yearly futures premium, percent")
    parser.add_argument("--start", default="", help="First day a trade may open, YYYY-MM-DD")
    parser.add_argument("--end", default="", help="Last day of data, YYYY-MM-DD")
    parser.add_argument("--tag", default="", help="Added to the output file names, to keep runs apart")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Replay every instrument whose data exists and write trades, daily and summary files."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.lots <= 0 or min(args.slippage_pct, args.brokerage) < 0:
        parser.error("lots must be positive; slippage and brokerage non-negative")
    settings = Settings(args.lots, args.slippage_pct, args.brokerage, args.carry_pct)
    config = LOGIC.EMASwingConfig(long_enabled=args.side != "short", short_enabled=args.side != "long")
    prefix = OUTPUT_DIR / f"ema_swing_futures{'_' + args.tag if args.tag else ''}"
    setup_logging(prefix)
    logging.info("EMA Swing futures | args=%s", vars(args))

    start = date.fromisoformat(args.start) if args.start else None
    end = date.fromisoformat(args.end) if args.end else None
    names = [name.strip().upper() for name in args.instruments.split(",") if name.strip()]
    files = sorted((ROOT_DIR / "dependencies").glob("all_instrument*.csv"))
    if not files:
        parser.error("no dependencies/all_instrument*.csv found; it holds the lot sizes")
    futures = load_futures(files[-1], names)

    trades: list[SwingTrade] = []
    notes: list[str] = []
    for name in names:
        path = Path(args.data_dir) / DATA_FILES.get(name, f"{name.lower()}_5y_1min_data.csv")
        if name not in futures or not path.exists():
            why = "no data file" if name in futures else "no futures found"
            notes.append(f"NOT TESTED             : {name} ({why})")
            continue
        replay = Replay(name, read_minutes(path, end), futures[name].contracts[0].lot_size, config)
        found = replay.run(start)
        trades += found
        if replay.jumps.any():
            days = ", ".join(f"{day:%d %b %Y}" for day in replay.frame["timestamp"][replay.jumps])
            notes.append(f"Price jumps            : {name} on {days}; no new trades in the following months")
        logging.info("%s: %d candles, %d trades", name, len(replay.frame), len(found))

    table = trades_table(trades, settings)
    summary = summarize(table, settings, notes)
    table.to_csv(f"{prefix}_trades.csv", index=False)
    if not table.empty:
        daily = table.groupby(pd.to_datetime(table["exit_time"]).dt.date)["net_rs"].sum().to_frame("net_rs")
        daily["cumulative_rs"] = daily["net_rs"].cumsum()
        daily.to_csv(f"{prefix}_daily.csv", index_label="exit_day")
    Path(f"{prefix}_summary.txt").write_text(summary + "\n", encoding="utf-8")
    logging.info("Summary:\n%s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
