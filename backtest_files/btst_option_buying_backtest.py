"""
Backtest the BTST momentum option-buying strategy on real NIFTY weekly premiums.

The rules live in
``signal_generators/btst_option_buying/btst_option_buying_signal_generator.py``
(``BTSTEngine``). This script only feeds that engine with history and does the
accounting, so the backtest and any future live worker can never disagree
about the rules.

Beginner flow:
1. Load the expired weekly option files that ``python algo.py
   fetch-expired-options`` writes (ATM-10 ... ATM+10, CALL and PUT, 1-minute).
   Those files label strikes RELATIVE to spot, so every row is re-keyed by the
   real contract: (expiry, absolute strike, CE/PE). A held position then
   follows its own contract from file to file as spot moves, and can never
   be spliced onto a different week's contract overnight.
2. Each session, build the 09:20 chain (the close of every contract's 09:20
   bar) and let the engine pick the premium nearest Rs 62.5 inside Rs 50-75.
   On an expiry day the strategy trades NEXT week's options; those come from
   a second folder fetched with ``--expiry-code 2``. If that folder is
   missing, expiry days are skipped and the report counts them.
3. Feed every live contract's 1-minute bars to the engine. It handles the
   1.5x buy-stop, the 50% stop and the next-day 09:25 exit.
4. Charge slippage, brokerage and statutory costs, then write the trades,
   daily P&L and a summary with the breakdowns.

Costs (all per lot, per round trip; current NSE/SEBI rates, applied to every
year so the years compare like-for-like):
- slippage: ``--slippage-pct`` (0.5% by default, as in the video) makes every
  buy dearer and every sell cheaper;
- brokerage: ``--brokerage`` rupees per order (Rs 20 by default), two orders;
- STT 0.15% of the sell premium (the rate since April 2026); exchange transaction charge 0.03503% of
  premium turnover; SEBI fee Rs 10 per crore; stamp duty 0.003% on the buy;
  GST 18% on brokerage + exchange + SEBI charges.
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
STRATEGY_DIR = ROOT_DIR / "signal_generators" / "btst_option_buying"
if str(STRATEGY_DIR) not in sys.path:
    sys.path.insert(0, str(STRATEGY_DIR))

# (Imported after the sys.path setup above.)
from btst_option_buying_signal_generator import (
    OPEN,
    BTSTConfig,
    BTSTEngine,
    BTSTLeg,
    OptionBar,
    minute_of_day,
)

OUTPUT_DIR = ROOT_DIR / "backtest_outputs"
DEFAULT_OPTIONS_DIR = OUTPUT_DIR / "expired_options" / "nifty"
DEFAULT_NEXT_WEEK_DIR = OUTPUT_DIR / "expired_options" / "nifty_next"
STRIKE_STEP = 50
DEFAULT_LAST_ENTRY = "15:29"  # the engine's own default; the published numbers use it
EXIT_DATA_GAP = "DATA_GAP"

# Statutory charges as fractions of premium turnover.
STT_SELL = 0.0015
EXCHANGE_TXN = 0.0003503
SEBI_FEE = 10 / 1e7
STAMP_BUY = 0.00003
GST = 0.18

# One int64 key per row: right | expiry | strike | session | minute. Expiry
# and session are day offsets from EPOCH, the strike is in 50-point steps.
EPOCH = date(2015, 1, 1).toordinal()
_MINUTE_BITS, _SESSION_BITS, _STRIKE_BITS, _EXPIRY_BITS = 11, 14, 12, 14


def _key(right: np.ndarray, expiry: np.ndarray, strike: np.ndarray, session: np.ndarray,
         minute: np.ndarray) -> np.ndarray:
    """Pack the five row coordinates into sortable int64 keys."""

    key = right.astype(np.int64)
    for value, bits in ((expiry, _EXPIRY_BITS), (strike, _STRIKE_BITS), (session, _SESSION_BITS),
                        (minute, _MINUTE_BITS)):
        key = (key << bits) | value.astype(np.int64)
    return key


@dataclass(frozen=True)
class Contract:
    """A real option contract (not a relative ATM+n label)."""

    right: str  # "CE" or "PE"
    expiry: date
    strike: int


def _read_series(path: Path) -> pd.DataFrame:
    """Read one relative-strike file down to compact numeric columns."""

    columns = ["timestamp", "open", "high", "low", "close", "strike_price", "expiry_date"]
    try:
        raw = pd.read_csv(path, usecols=columns, engine="pyarrow")
    except (ImportError, ValueError):
        raw = pd.read_csv(path, usecols=columns)
    stamps = pd.to_datetime(raw["timestamp"])
    frame = pd.DataFrame({
        "session": (stamps.dt.normalize() - pd.Timestamp(date.fromordinal(EPOCH))).dt.days.astype(np.int32),
        "minute": (stamps.dt.hour * 60 + stamps.dt.minute).astype(np.int32),
        "expiry": (pd.to_datetime(raw["expiry_date"]) - pd.Timestamp(date.fromordinal(EPOCH))).dt.days,
        "strike": np.round(raw["strike_price"] / STRIKE_STEP),
        "open": raw["open"].astype(np.float32),
        "high": raw["high"].astype(np.float32),
        "low": raw["low"].astype(np.float32),
        "close": raw["close"].astype(np.float32),
    })
    frame = frame.dropna(subset=["expiry", "strike", "open", "high", "low", "close"])
    frame["expiry"] = frame["expiry"].astype(np.int32)
    frame["strike"] = frame["strike"].astype(np.int32)
    return frame


def load_option_frame(options_dir: Path, keep_sessions: set[int] | None = None) -> pd.DataFrame:
    """Merge all ATM+-n CALL/PUT files of one folder into one contract-keyed frame."""

    parts = []
    for right_code, suffix in ((0, "CALL"), (1, "PUT")):
        paths = sorted(glob.glob(str(options_dir / f"nifty_1m_WEEK_ATM*_{suffix}.csv")))
        if not paths:
            raise FileNotFoundError(f"No {suffix} files in {options_dir}")
        for path in paths:
            part = _read_series(Path(path))
            if keep_sessions is not None:
                part = part.loc[part["session"].isin(keep_sessions)]
            part["right"] = np.int8(right_code)
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


class OptionBook:
    """Contract-keyed 1-minute bars plus the 09:20 chain of every session."""

    def __init__(self, frame: pd.DataFrame, scan_minute: int) -> None:
        """Sort every bar by contract, day and minute, so one contract is quick to find.

        Everything that identifies a bar is packed into a single number (see ``_key``). With those
        numbers sorted, one contract's day is one unbroken block. The 09:20 rows are kept aside per
        session, because the daily scan needs them all at once.
        """
        keys = _key(frame["right"].to_numpy(), frame["expiry"].to_numpy(), frame["strike"].to_numpy(),
                    frame["session"].to_numpy(), frame["minute"].to_numpy())
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        unique, first = np.unique(keys, return_index=True)  # a duplicate minute keeps one row
        self._keys = unique
        self._ohlc = frame[["open", "high", "low", "close"]].to_numpy(dtype=float)[order][first]
        self._minutes = (unique & ((1 << _MINUTE_BITS) - 1)).astype(int)
        scan = frame.loc[frame["minute"] == scan_minute]
        # NOT dict(scan.groupby(...)): a GroupBy has a `.keys` attribute (the
        # string "session"), so dict() mistakes it for a mapping and crashes.
        self.scan_rows = {session: rows for session, rows in scan.groupby("session")}  # noqa: C416

    def bars(self, contract: Contract, session: int) -> dict[int, OptionBar]:
        """All bars of one contract in one session, keyed by minute of day."""

        right = np.array([0 if contract.right == "CE" else 1])
        base = _key(right, np.array([contract.expiry.toordinal() - EPOCH]),
                    np.array([contract.strike // STRIKE_STEP]),
                    np.array([session]), np.array([0]))[0]
        lo, hi = np.searchsorted(self._keys, [base, base + (1 << _MINUTE_BITS)])
        return {
            int(self._minutes[i]): OptionBar(int(self._minutes[i]), *map(float, self._ohlc[i]))
            for i in range(lo, hi)
        }


def chain_from_rows(rows: pd.DataFrame, expiry: int) -> dict[str, dict[Contract, float]]:
    """The 09:20 premium of every contract of one expiry, split into CE and PE."""

    chains: dict[str, dict[Contract, float]] = {"CE": {}, "PE": {}}
    rows = rows.loc[rows["expiry"] == expiry]
    for right, strike, close in zip(rows["right"], rows["strike"], rows["close"], strict=True):
        side = "CE" if right == 0 else "PE"
        contract = Contract(side, date.fromordinal(EPOCH + int(expiry)), int(strike) * STRIKE_STEP)
        chains[side][contract] = float(close)
    return chains


def round_trip_costs(entry: float, exit_: float, qty: int, brokerage: float) -> float:
    """Rupee charges for one bought-then-sold lot (prices already slipped)."""

    buy_value, sell_value = entry * qty, exit_ * qty
    turnover = buy_value + sell_value
    exchange = turnover * EXCHANGE_TXN
    sebi = turnover * SEBI_FEE
    total_brokerage = 2 * brokerage
    return (
        total_brokerage + exchange + sebi
        + sell_value * STT_SELL + buy_value * STAMP_BUY
        + GST * (total_brokerage + exchange + sebi)
    )


def run_backtest(near: OptionBook, next_week: OptionBook | None, sessions: list[int],
                 config: BTSTConfig, start: int | None, end: int | None) -> tuple[list[BTSTLeg], dict]:
    """Drive the engine over every session; returns legs and per-day scan notes."""

    engine = BTSTEngine(config)
    last_close: dict[int, float] = {}
    notes: dict = {"expiry_days": 0, "expiry_days_skipped": 0, "no_scan_data": 0,
                   "no_pick": {"CE": 0, "PE": 0}, "scan_days": 0, "picks": {}}
    for session in sessions:
        in_window = (start is None or session >= start) and (end is None or session <= end)
        chains: dict[str, dict[Contract, float]] = {"CE": {}, "PE": {}}
        rows = near.scan_rows.get(session)
        if in_window and rows is not None and not rows.empty:
            near_expiry = int(rows["expiry"].min())
            if near_expiry == session:  # expiry day -> trade next week's options
                notes["expiry_days"] += 1
                next_rows = next_week.scan_rows.get(session) if next_week is not None else None
                if next_rows is None or next_rows.empty:
                    notes["expiry_days_skipped"] += 1
                else:
                    chains = chain_from_rows(next_rows, int(next_rows["expiry"].min()))
            else:
                chains = chain_from_rows(rows, near_expiry)
        elif in_window:
            notes["no_scan_data"] += 1
        if in_window and (chains["CE"] or chains["PE"]):
            notes["scan_days"] += 1
            picks = engine.start_session(date.fromordinal(EPOCH + session), chains)
            notes["picks"][session] = picks
            for side, pick in picks.items():
                if pick is None:
                    notes["no_pick"][side] += 1

        live = engine.active_legs()
        if not live:
            continue
        day = date.fromordinal(EPOCH + session)
        per_leg: list[tuple[BTSTLeg, dict[int, OptionBar]]] = []
        for leg in live:
            contract = cast(Contract, leg.contract)
            bars = near.bars(contract, session)
            if not bars and next_week is not None:
                bars = next_week.bars(contract, session)
            per_leg.append((leg, bars))
        minutes = sorted({minute for _, bars in per_leg for minute in bars}) or [config.scan_minute]
        for minute in minutes:
            engine.on_minute(day, minute, {leg.contract: bars[minute] for leg, bars in per_leg if minute in bars})
            for leg, bars in per_leg:
                if minute in bars:
                    last_close[id(leg)] = bars[minute].close
        # A held contract that never printed at/after 09:25 today has drifted
        # out of the ATM+-10 files: exit at its last known price and flag it.
        for leg in engine.active_legs():
            if leg.state == OPEN and day > leg.session and id(leg) in last_close:
                engine.force_exit(leg, day, config.exit_minute, last_close[id(leg)], EXIT_DATA_GAP)
    return engine.legs, notes


def trades_table(legs: list[BTSTLeg], *, lot_size: int, slippage_pct: float, brokerage: float,
                 expiry_days: set[date]) -> pd.DataFrame:
    """One row per finished trade with gross points and net rupees per lot."""

    rows = []
    for leg in legs:
        if leg.state != "CLOSED" or leg.entry_price is None or leg.exit_price is None:
            continue
        entry = leg.entry_price * (1 + slippage_pct / 100)
        exit_ = leg.exit_price * (1 - slippage_pct / 100)
        costs = round_trip_costs(entry, exit_, lot_size, brokerage)
        contract = cast(Contract, leg.contract)
        entry_minute, exit_minute = int(leg.entry_minute or 0), int(leg.exit_minute or 0)
        rows.append({
            "session": leg.session,
            "side": leg.side,
            "expiry": contract.expiry,
            "strike": contract.strike,
            "days_to_expiry": (contract.expiry - leg.session).days,
            "expiry_day_entry": leg.session in expiry_days,
            "ref_0920": round(leg.ref_price, 2),
            "trigger": round(leg.trigger_price, 2),
            "entry_time": f"{entry_minute // 60:02d}:{entry_minute % 60:02d}",
            "entry_price": round(leg.entry_price, 2),
            "stop": round(leg.stop_price or 0.0, 2),
            "exit_session": leg.exit_session,
            "exit_time": f"{exit_minute // 60:02d}:{exit_minute % 60:02d}",
            "exit_price": round(leg.exit_price, 2),
            "exit_reason": leg.exit_reason,
            "gross_points": round(leg.points, 2),
            "net_points": round(exit_ - entry - costs / lot_size, 2),
            "costs_rs": round(costs, 2),
            "net_rs": round((exit_ - entry) * lot_size - costs, 2),
        })
    return pd.DataFrame(rows)


def _drawdown(pnl: np.ndarray) -> float:
    """Largest fall of the running total from its best point so far, in the input's unit.

    The starting point (0) counts as a peak too, so a series that only loses is measured from where
    it began.
    """
    equity = np.cumsum(pnl)
    return float((np.maximum.accumulate(np.maximum(equity, 0.0)) - equity).max()) if len(pnl) else 0.0


def _stats(values: pd.Series) -> str:
    """One-line n / total / avg / win% / PF / maxDD summary of rupee P&L."""

    values = values.dropna()
    if values.empty:
        return "no trades"
    wins, losses = values[values > 0].sum(), -values[values < 0].sum()
    factor = f"{wins / losses:.2f}" if losses > 0 else "n/a"
    return (f"n={len(values):4d} total=Rs {values.sum():>10,.0f} avg=Rs {values.mean():>7,.0f} "
            f"win={(values > 0).mean() * 100:5.1f}% PF={factor} maxDD=Rs {_drawdown(values.to_numpy()):,.0f}")


def monte_carlo_drawdowns(pnl: np.ndarray, runs: int, seed: int = 7) -> np.ndarray:
    """Max drawdown of ``runs`` random re-orderings of the same trades."""

    rng = np.random.default_rng(seed)
    out = np.empty(runs)
    for i in range(runs):
        out[i] = _drawdown(rng.permutation(pnl))
    return out


def summarize(table: pd.DataFrame, notes: dict, *, lot_size: int, mc_runs: int, unfinished: int) -> str:
    """Plain-text report: headline metrics, then the breakdowns."""

    if table.empty:
        return "Trades: 0"
    table = table.sort_values(["exit_session", "exit_time"]).reset_index(drop=True)
    net = table["net_rs"]
    wins, losses = net[net > 0], net[net < 0]
    daily = table.groupby("exit_session")["net_rs"].sum()
    equity = daily.cumsum()
    under = equity < np.maximum.accumulate(equity.clip(lower=0.0))
    longest, run = 0, 0
    for flag in under:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    both_lost = table.groupby("session").filter(lambda g: len(g) == 2 and (g["net_rs"] < 0).all())
    first, last = table["session"].min(), table["session"].max()
    lines = [
        f"BTST option buying | NIFTY weekly | lot {lot_size} | {first} -> {last}",
        f"Sessions scanned        : {notes['scan_days']}  (expiry days {notes['expiry_days']}, "
        f"skipped for missing next-week data {notes['expiry_days_skipped']}, no 09:20 data {notes['no_scan_data']})",
        f"No 50-75 pick at 09:20  : CE {notes['no_pick']['CE']} days, PE {notes['no_pick']['PE']} days",
        f"Trades                  : {len(table)}  ({len(table) / max(notes['scan_days'], 1):.2f} per scanned day; "
        f"{unfinished} still open at end of data, excluded)",
        f"Net P&L (per 1 lot)     : Rs {net.sum():,.0f}   gross points {table['gross_points'].sum():,.1f}, "
        f"costs Rs {table['costs_rs'].sum():,.0f}",
        f"Win rate                : {(net > 0).mean() * 100:.1f}%",
        f"Avg win / avg loss      : Rs {wins.mean():,.0f} / Rs {losses.mean():,.0f}  "
        f"(payoff {wins.mean() / -losses.mean():.2f})",
        f"Largest win / loss      : Rs {net.max():,.0f} / Rs {net.min():,.0f}",
        f"Profit factor           : {wins.sum() / -losses.sum():.2f}",
        f"Max drawdown (daily)    : Rs {_drawdown(daily.to_numpy()):,.0f}; longest underwater {longest} trading days",
        f"Days both sides lost    : {both_lost['session'].nunique()}",
        f"Data-gap exits          : {(table['exit_reason'] == EXIT_DATA_GAP).sum()}",
        f"Top 10 trades' share    : {net.nlargest(10).sum() / net.sum() * 100:.0f}% of net P&L",
    ]
    if mc_runs > 0:
        mc = monte_carlo_drawdowns(net.to_numpy(), mc_runs)
        lines.append(f"Monte Carlo maxDD ({mc_runs} shuffles): median Rs {np.median(mc):,.0f}, "
                     f"95th Rs {np.percentile(mc, 95):,.0f}, worst Rs {mc.max():,.0f}")
    table["year"] = pd.to_datetime(table["session"]).dt.year
    table["month"] = pd.to_datetime(table["session"]).dt.to_period("M")
    for label, key in (("By year", "year"), ("By side", "side"), ("By exit reason", "exit_reason"),
                       ("By days to expiry at entry", "days_to_expiry"),
                       ("Expiry-day entry (next-week contract)", "expiry_day_entry")):
        lines.append(f"\n{label}:")
        for value, group in table.groupby(key):
            lines.append(f"  {value!s:>6}: {_stats(group['net_rs'])}")
    monthly = table.groupby("month")["net_rs"].sum()
    lines.append(f"\nMonths: {len(monthly)}, profitable {(monthly > 0).sum()} "
                 f"({(monthly > 0).mean() * 100:.0f}%); best Rs {monthly.max():,.0f} ({monthly.idxmax()}), "
                 f"worst Rs {monthly.min():,.0f} ({monthly.idxmin()})")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser (kept separate from main() so tests can use it)."""

    parser = argparse.ArgumentParser(description="BTST momentum option-buying backtest (NIFTY weekly)")
    parser.add_argument("--options-dir", default=str(DEFAULT_OPTIONS_DIR), help="Near-week expired options folder")
    parser.add_argument("--next-week-dir", default=str(DEFAULT_NEXT_WEEK_DIR),
                        help="Next-week (--expiry-code 2) folder, used on expiry days")
    parser.add_argument("--no-next-week", action="store_true", help="Skip expiry days instead")
    parser.add_argument("--lot-size", type=int, default=65, help="NIFTY lot size (65 since 2026)")
    parser.add_argument("--slippage-pct", type=float, default=0.5, help="Slippage per side, percent of price")
    parser.add_argument("--brokerage", type=float, default=20.0, help="Rupees per order")
    parser.add_argument("--monte-carlo", type=int, default=10_000, help="Shuffle runs; 0 = off")
    parser.add_argument("--start", default="", help="First session to trade, YYYY-MM-DD")
    parser.add_argument("--end", default="", help="Last session to trade, YYYY-MM-DD")
    parser.add_argument("--last-entry", default=DEFAULT_LAST_ENTRY, metavar="HH:MM",
                        help="Last minute a buy-stop may fill (default 15:29; the live worker uses 15:15)")
    return parser


def build_config(args: argparse.Namespace) -> BTSTConfig:
    """Turn the parsed arguments into the engine config (only the entry cutoff is tunable here)."""

    return BTSTConfig(last_entry_minute=minute_of_day(args.last_entry))


def output_prefix(last_entry: str) -> Path:
    """Output file prefix; a non-default cutoff gets its own name so the default files survive."""

    name = "nifty_btst_option_buying"
    if last_entry != DEFAULT_LAST_ENTRY:
        name += f"_last{last_entry.replace(':', '')}"
    return OUTPUT_DIR / name


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint (also reachable as `python algo.py backtest --strategy btst-option-buying`)."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        minute_of_day(args.last_entry)
    except ValueError:
        parser.error("--last-entry must look like HH:MM")
    if args.lot_size <= 0 or args.slippage_pct < 0 or args.brokerage < 0 or args.monte_carlo < 0:
        parser.error("lot size must be positive; slippage, brokerage and runs non-negative")

    prefix = output_prefix(args.last_entry)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(f"{prefix}_backtest.log"), logging.StreamHandler()],
    )
    config = build_config(args)
    logging.info("BTST backtest | args=%s | config=%s", vars(args), config)

    logging.info("Loading near-week premiums from %s (a minute or two)", args.options_dir)
    near_frame = load_option_frame(Path(args.options_dir))
    expiry_sessions = set(near_frame.loc[near_frame["expiry"] == near_frame["session"], "session"].unique())
    near = OptionBook(near_frame, config.scan_minute)
    sessions = sorted(near_frame["session"].unique().tolist())
    del near_frame

    next_week = None
    next_dir = Path(args.next_week_dir)
    if not args.no_next_week and next_dir.exists() and glob.glob(str(next_dir / "nifty_1m_WEEK_ATM*_CALL.csv")):
        logging.info("Loading next-week premiums for %d expiry days from %s", len(expiry_sessions), next_dir)
        next_week = OptionBook(load_option_frame(next_dir, expiry_sessions), config.scan_minute)
    else:
        logging.warning("No next-week data (%s): expiry-day entries are skipped.", next_dir)

    def to_offset(text: str) -> int | None:
        return pd.Timestamp(text).date().toordinal() - EPOCH if text else None

    legs, notes = run_backtest(near, next_week, sessions, config, to_offset(args.start), to_offset(args.end))
    expiry_days = {date.fromordinal(EPOCH + int(s)) for s in expiry_sessions}
    table = trades_table(legs, lot_size=args.lot_size, slippage_pct=args.slippage_pct,
                         brokerage=args.brokerage, expiry_days=expiry_days)
    unfinished = sum(1 for leg in legs if leg.state == OPEN)
    table.to_csv(f"{prefix}_trades.csv", index=False)
    if not table.empty:
        daily = table.groupby("exit_session")["net_rs"].sum().to_frame("net_rs")
        daily["cumulative_rs"] = daily["net_rs"].cumsum()
        daily.to_csv(f"{prefix}_daily.csv")
    summary = summarize(table, notes, lot_size=args.lot_size, mc_runs=args.monte_carlo, unfinished=unfinished)
    Path(f"{prefix}_summary.txt").write_text(summary + "\n", encoding="utf-8")
    logging.info("Summary:\n%s", summary)
    logging.info("Outputs written with prefix %s", prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
