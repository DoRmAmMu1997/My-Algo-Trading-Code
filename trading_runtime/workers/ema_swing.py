"""The optional EMA Swing worker: index and share futures, held for days, on PAPER.

`EMASwingWorker` follows several instruments at once (NIFTY, BankNIFTY, Sensex and ten
large shares by default). The trading rule lives in
`signal_generators/ema_swing_signal_generator.py`; this file decides WHEN to ask it,
which future to use, and what to remember overnight.

It is the second worker that keeps positions past 15:15 (BTST is the first) and the
only one that keeps them for more than one night. Open trades live in the swing book
(`dependencies/swing_book.py`). Real orders are impossible here on purpose: the
runner's order path knows only options. See `docs/adr/0029`.
"""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from datetime import time as clock_time
from pathlib import Path
from typing import Any

import pandas as pd

from ..alerts import (
    _put_runner_alert,
)
from ..config import (
    EMA_SWING_BOOK_FILE,
    EMA_SWING_CARRY_REASONS,
    EMA_SWING_CONFIG,
    EMA_SWING_ENTRY_MAX_AGE_SECONDS,
    EMA_SWING_HISTORY_DAYS,
    EMA_SWING_INSTRUMENTS,
    EMA_SWING_LOGIC,
    EMA_SWING_LOTS,
    EMA_SWING_MAX_LOSS,
    EMA_SWING_MAX_OVERNIGHT_JUMP,
    EMA_SWING_REQUESTS_PER_POLL,
    EMA_SWING_RETRY_SECONDS,
    MARKET_DATA_LTP_WAIT_SECONDS,
    MARKET_DATA_MAX_LTP_AGE_SECONDS,
    ROOT_DIR,
    WS_TRUEUP_DELAY_SECONDS,
    FutureContract,
    FuturesUnderlying,
    SwingPosition,
    load_futures,
    load_swing_book,
    save_swing_book,
)
from ..market_data import (
    DhanBrokerClient,
    OptionSubscription,
    PaperPosition,
    SharedMarketDataStore,
    _ist_now,
)
from .base import (
    BasePaperStrategyWorker,
)

_BAR = pd.Timedelta(minutes=EMA_SWING_LOGIC.BAR_MINUTES)
_BAR_COLUMNS = ["timestamp", "open", "high", "low", "close"]
# A contract is closed a few minutes before the runner's own 15:15 end on its last day.
_EXPIRY_EXIT_TIME = clock_time(15, 10)


@dataclass
class _Slot:
    """One instrument: its price series, its candles of earlier days and its trade."""

    underlying: FuturesUnderlying
    # Finished 15-minute candles of every day BEFORE `history_day`. Today's are fetched
    # fresh at each decision, so a corrected candle can never be stuck in here.
    history: pd.DataFrame | None = None
    history_day: date | None = None
    # Earliest `time.monotonic()` for the next request after one that did not help.
    retry_at: float = 0.0
    # The trade as the swing book stores it, and the same trade in the shape the
    # dashboard and the crash file understand. Both are set and cleared together.
    position: SwingPosition | None = None
    paper: PaperPosition | None = None
    jump_reported: bool = False


class EMASwingWorker(BasePaperStrategyWorker):
    """
    EMA Swing on futures: 15-minute candles, several instruments, held for days.

    BEGINNER-FRIENDLY OVERVIEW
    --------------------------
    For each instrument the worker asks one question every 15 minutes: "do the five
    moving averages line up, and did the shortest two just cross?" If so, it opens one
    paper future. From then on three things can end the trade: the price reaches the
    stop, it reaches the target, or the averages fall out of line.

    TWO PRICES, TWO JOBS
    --------------------
    The signal, the stop and the target are measured on the INDEX or SHARE, because that
    is what the rule sheet's chart shows and what the backtest has data for. The money is
    made or lost on the FUTURE, which usually trades a little higher. So levels are
    compared with the index/share price, and profit uses the future's price.

    A DAY, STEP BY STEP
    -------------------
    09:00  load 89 days of candles per instrument, two instruments per poll
    09:15  stops and targets are checked from the first poll on. The two candles that
           closed after yesterday's 15:15 stop are decided now.
    09:30  the first candle of today is decided, and then one every 15 minutes
    15:10  a future that expires today is closed
    15:15  the worker stops and KEEPS its trades; they are already in the swing book

    WHY THE LAST TWO CANDLES WAIT FOR THE MORNING
    ---------------------------------------------
    The runner ends its day at 15:15, when the 15:00 candle has only just closed and the
    15:15 one has not started. Keeping the whole runner up until 15:30 for one paper
    strategy would delay the end of day of all the others. The backtest waits in the
    same way, so its results include what this costs.

    WHAT SURVIVES A RESTART
    -----------------------
    The swing book is saved the moment anything changes, before it is announced. It holds
    every open trade and the last candle decided per instrument. If it cannot be read,
    the worker opens nothing and leaves the file alone: guessing could forget a trade or
    open one twice.

    WHY NO OWN `run()`
    ------------------
    Like BTST, the whole cycle lives in `poll_safety_checks`, which the shared loop calls
    at the right moment (after max loss and the 15:15 cutoff). Future fixes to that loop
    therefore reach this worker too.
    """

    strategy_name = "EMASwing"
    # There is no live order path for futures. The live gate skips this worker instead of
    # treating it as a configuration error, which would disarm every OTHER strategy.
    paper_only = True
    timeframe = "1"
    poll_seconds = 2
    lots = EMA_SWING_LOTS
    max_loss = EMA_SWING_MAX_LOSS
    # Before the market opens there is only history to load (see `_market_is_open`).
    trading_start_hour = 9
    trading_start_minute = 0
    square_off_hour = 15
    square_off_minute = 15

    def __init__(
        self,
        store: SharedMarketDataStore,
        stop_event: threading.Event,
        broker: DhanBrokerClient,
    ):
        """Look up the futures and take over every trade the swing book remembers.

        The book is read here, before the thread starts, so that no shutdown can ever
        save an empty book over one that has not been read yet.
        """
        super().__init__(store, stop_event, broker)
        self.config = EMA_SWING_CONFIG
        self._notices: list[dict] = []
        self._book_path = Path(EMA_SWING_BOOK_FILE)
        if not self._book_path.is_absolute():
            self._book_path = ROOT_DIR / self._book_path

        load = load_swing_book(self._book_path)
        self._book_readable = load.readable
        # True while memory holds something the disk does not.
        self._book_dirty = False
        self._save_failed = False  # so that one disk problem raises one alert, not hundreds
        self._decided: dict[str, datetime] = dict(load.decided)

        held = {position.instrument: position for position in load.positions}
        # A trade in an instrument that was since removed from the settings is still
        # managed to its end; it just gets no successor.
        names = list(dict.fromkeys([*EMA_SWING_INSTRUMENTS, *held]))
        found = load_futures(Path(self.contract_resolver._get_latest_instrument_master_path()), names)
        self._slots: dict[str, _Slot] = {name: _Slot(found[name]) for name in names if name in found}
        # Trades whose instrument vanished from the instrument list. They cannot be
        # priced, so they stay in the book untouched until someone looks at them.
        self._unmanaged = tuple(position for name, position in held.items() if name not in found)

        self.signal_count = 0
        self.entry_submit_count = 0
        self.exit_count = 0
        for name, position in held.items():
            if name in self._slots:
                self._take(self._slots[name], position)
        self._report_start(missing=[name for name in names if name not in found], restored=len(held))

    def _report_start(self, *, missing: list[str], restored: int) -> None:
        """Tell the operator what the book brought back, and what did not work."""

        if not self._book_readable:
            self._notice("EMA_SWING_BOOK_UNREADABLE", f"{self._book_path.name} is damaged: no new trades. Check it.")
        if missing:
            self._notice("EMA_SWING_UNKNOWN_INSTRUMENT", "No futures found for: " + ", ".join(missing))
        if restored:
            trades = ", ".join(
                f"{slot.position.direction} {slot.position.contract_symbol}"
                for slot in self._slots.values()
                if slot.position
            )
            self._notice("EMA_SWING_RESTORED", f"Carrying on with {restored} open trade(s): {trades or 'none managed'}")
        self.log.info(
            "EMA Swing follows %d instruments, %d open trade(s), book %s",
            len(self._slots),
            restored,
            self._book_path,
        )

    # ------------------------------------------------------------------
    # Books and risk (many slots, not self.pos)
    # ------------------------------------------------------------------
    def _open_slots(self) -> list[_Slot]:
        """The instruments with an open trade."""

        return [slot for slot in self._slots.values() if slot.position is not None]

    def _paper_positions_active(self) -> bool:
        """Return whether any instrument has an open trade."""

        return bool(self._open_slots())

    def _owned_open_positions(self) -> tuple[tuple[str, Any], ...]:
        """Every open trade with its instrument, for the dashboard and the crash file."""

        return tuple((name.lower(), slot.paper) for name, slot in self._slots.items() if slot.paper is not None)

    def _get_open_position_pnl(self) -> float:
        """Profit or loss of all open trades since their entry, from cached prices only.

        It never asks the broker: this runs on every poll for every trade, and a future
        that has not traded yet today would otherwise cost one request each time.
        """
        total = 0.0
        for slot in self._open_slots():
            position = slot.position
            assert position is not None
            price = self.store.get_ltp_by_secid(
                position.contract_segment, position.contract_security_id, fallback=position.entry_fill
            )
            total += self._pnl(position, price)
        return total

    @staticmethod
    def _pnl(position: SwingPosition, price: float) -> float:
        """Rupees gained (+) or lost (-) if ``position`` were closed at ``price``."""

        return float(EMA_SWING_LOGIC.SIGN[position.direction] * (price - position.entry_fill) * position.quantity)

    def is_max_loss_breached(self):
        """The shared daily limit, but only while the market is open.

        Trades are restored before 09:15, when the newest prices are still yesterday's.
        Acting on those would sell at a price nobody can trade at.
        """
        if not self._market_is_open():
            return False, self.realized_pnl, 0.0
        return super().is_max_loss_breached()

    def summary_text(self) -> str:
        """One-line end-of-day summary. Only closed trades count as realized P&L."""
        return (
            f"Signals={self.signal_count} | Entries={self.entry_submit_count} | Exits={self.exit_count} | "
            f"Carried={len(self._open_slots())} | Trades={self.completed_trades} | RealizedPnL={self.realized_pnl:.2f}"
        )

    # ------------------------------------------------------------------
    # The shared loop's hooks
    # ------------------------------------------------------------------
    def build_strategy_frame(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        """Not used: `poll_safety_checks` consumes every poll (base-class hook)."""

        return pd.DataFrame()

    def process_strategy_frame(self, strategy_frame: pd.DataFrame) -> None:
        """Not used: `poll_safety_checks` consumes every poll (base-class hook)."""

    def poll_safety_checks(self) -> bool:
        """One complete pass over all instruments; always consumes the poll.

        Protection comes first: every open trade is checked against its levels before any
        request that could take time. One instrument's problem never stops the others.
        """

        now = pd.Timestamp(_ist_now()).tz_localize(None)
        if self._market_is_open():
            for slot in self._open_slots():
                self._guarded(slot, self._check_levels, slot, now)
        # Requests are rationed because thirteen at once would crowd out the other
        # strategies, which share Dhan's limit and often ask at the same moment.
        budget = EMA_SWING_REQUESTS_PER_POLL
        for slot in self._slots.values():
            if budget <= 0:
                break
            if slot.history_day != now.date():
                budget -= bool(self._guarded(slot, self._load_history, slot, now))
            elif self._market_is_open():
                budget -= bool(self._guarded(slot, self._decide_if_due, slot, now))
        if self._book_dirty:
            self._save_book()
        return True

    def _guarded(self, slot: _Slot, action: Any, *args: Any) -> Any:
        """Run one step for one instrument; log an error instead of passing it on."""

        try:
            return action(*args)
        except Exception as exc:  # noqa: BLE001 - twelve other instruments must carry on
            slot.retry_at = time.monotonic() + EMA_SWING_RETRY_SECONDS
            self.log.exception("%s: %s failed: %s", slot.underlying.name, action.__name__, exc)
            return True

    def _market_is_open(self) -> bool:
        """True from 09:15 on a day that really trades.

        The clock alone cannot tell a holiday from a trading day, and on a holiday Dhan
        still answers with the last known prices. The runner's NIFTY candles can: today's
        first one exists only when the market has opened.
        """

        meta = self.store.peek_snapshot_meta(self.timeframe)
        now = _ist_now()
        if meta is None or meta[1] is None:
            return False
        return meta[1].date() == now.date() and now.time() >= EMA_SWING_LOGIC.SESSION_OPEN

    # ------------------------------------------------------------------
    # Candles
    # ------------------------------------------------------------------
    def _load_history(self, slot: _Slot, now: pd.Timestamp) -> bool:
        """Fetch the candles of earlier days, once per day. True when a request was made.

        The EMA 200 needs 200 candles to exist and several times that before its starting
        value stops mattering; 89 days give about 1,500. Only the 15-minute candles are
        kept, so thirteen instruments cost little memory.
        """

        if time.monotonic() < slot.retry_at:
            return False
        bars = self._fetch_bars(slot, EMA_SWING_HISTORY_DAYS)
        earlier = bars[bars["timestamp"] < now.normalize()]
        if earlier.empty:
            raise ValueError("no candles before today")
        slot.history, slot.history_day = earlier.reset_index(drop=True), now.date()
        last = earlier["timestamp"].iloc[-1]
        self.log.info("%s: loaded %d candles up to %s", slot.underlying.name, len(earlier), last)
        return True

    def _fetch_bars(self, slot: _Slot, days: int) -> pd.DataFrame:
        """Official 1-minute candles of the last ``days`` days, as 15-minute candles."""

        underlying = slot.underlying
        minutes = self.broker.fetch_index_1m_ohlc(
            security_id=underlying.security_id,
            exchange_segment=underlying.exchange_segment,
            instrument_type=underlying.instrument_type,
            lookback_days=days,
            drop_impossible=True,  # one faulty candle in months must not cost the day
        )
        return EMA_SWING_LOGIC.build_fifteen_minute_bars(minutes)

    def _newest_finished(self, slot: _Slot, now: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        """(START of the newest finished candle, the moment we could first act on it).

        Until 09:30 no candle of today is finished, so the newest one is yesterday's last,
        and 09:15 today was the first chance to act on it.
        """

        market_open = now.normalize() + pd.Timedelta(hours=9, minutes=15)
        close = now.floor(_BAR)
        if close - _BAR >= market_open:
            return close - _BAR, close
        assert slot.history is not None
        return slot.history["timestamp"].iloc[-1], market_open

    def _candles_until(self, slot: _Slot, newest: pd.Timestamp, age: float) -> pd.DataFrame | None:
        """All candles up to ``newest`` with indicators, or None when it has not arrived."""

        assert slot.history is not None
        candles = slot.history
        if newest > candles["timestamp"].iloc[-1]:
            bars = self._fetch_bars(slot, 7)
            bars = bars[(bars["timestamp"] > candles["timestamp"].iloc[-1]) & (bars["timestamp"] <= newest)]
            if bars.empty or bars["timestamp"].iloc[-1] != newest:
                return None
            # A candle without its last minute is usually one that is still arriving. For
            # an open trade we stop waiting after a minute: then nobody traded in it.
            if not bars["has_last_minute"].iloc[-1] and (slot.position is None or age < 60):
                return None
            candles = pd.concat([candles[_BAR_COLUMNS], bars[_BAR_COLUMNS]], ignore_index=True)
        return EMA_SWING_LOGIC.add_indicators(candles, self.config)

    # ------------------------------------------------------------------
    # One decision per instrument and candle
    # ------------------------------------------------------------------
    def _decide_if_due(self, slot: _Slot, now: pd.Timestamp) -> bool:
        """Decide on the newest finished candle, once. True when a request was made.

        A new trade needs a fresh candle (three minutes at most). An exit does not: after
        an outage every missed candle is looked at, because the rule says to leave at the
        FIRST broken pattern, even if the averages have lined up again since.
        """

        name = slot.underlying.name
        newest, known_at = self._newest_finished(slot, now)
        decided = self._decided.get(name)
        if decided is not None and decided >= newest:
            return False
        overnight = newest < now.normalize()
        age = (now - known_at).total_seconds()
        # Dhan may still correct the last minute for a few seconds after it ended.
        if not overnight and age < WS_TRUEUP_DELAY_SECONDS:
            return False
        if slot.position is None and (age > EMA_SWING_ENTRY_MAX_AGE_SECONDS or not self._book_readable):
            self._mark_decided(name, newest)
            return False
        if time.monotonic() < slot.retry_at:
            return False

        frame = self._candles_until(slot, newest, age)
        if frame is None:
            slot.retry_at = time.monotonic() + EMA_SWING_RETRY_SECONDS
            return True
        # How many candles nobody has decided on. Flat: two in the morning, otherwise one.
        # In a trade: all of them, up to a limit that no real outage reaches.
        usual = 2 if overnight else 1
        missed = usual if decided is None else int((frame["timestamp"] > decided).sum())
        fresh = min(missed, 300 if slot.position else usual)
        decision = EMA_SWING_LOGIC.decide(
            frame, holding=slot.position.direction if slot.position else "", fresh=fresh, config=self.config
        )
        self._mark_decided(name, newest)
        if not decision.ready:
            self.log.warning("%s: not enough candle history to decide on %s", name, newest)
        elif decision.action == EMA_SWING_LOGIC.EXIT:
            self.signal_count += 1
            self._close(slot, decision.reason)
        elif decision.action == EMA_SWING_LOGIC.ENTER:
            self.signal_count += 1
            if not self._price_history_jumped(slot, frame):
                self._open(slot, decision, now)
        return True

    def _mark_decided(self, name: str, candle: pd.Timestamp) -> None:
        """Remember the candle; the book is written once at the end of the poll."""

        self._decided[name] = candle.to_pydatetime()
        self._book_dirty = True

    def _price_history_jumped(self, slot: _Slot, frame: pd.DataFrame) -> bool:
        """True when the price moved impossibly far overnight, for example by half.

        That is not trading: a 1:1 bonus issue halves the share price on paper. Averages
        that mix both price levels mean nothing, so no trade is opened until the jump has
        left the history or Dhan has corrected it.
        """

        change = EMA_SWING_LOGIC.overnight_jumps(frame)
        if not (change > EMA_SWING_MAX_OVERNIGHT_JUMP).any():
            return False
        if not slot.jump_reported:
            slot.jump_reported = True
            when = frame["timestamp"][change == change.max()].iloc[0]
            self._notice(
                "EMA_SWING_PRICE_JUMP",
                f"{slot.underlying.name} jumped {change.max():.0%} overnight on {when:%d %b}: no new trades in it. "
                "Probably a bonus or split.",
            )
        return True

    # ------------------------------------------------------------------
    # Opening and closing
    # ------------------------------------------------------------------
    def _open(self, slot: _Slot, decision: Any, now: pd.Timestamp) -> None:
        """Open one paper future for an entry signal, or say why not."""

        underlying = slot.underlying
        contract = underlying.contract_for(now.date())
        if contract is None:
            self.log.warning("%s: no future to trade after %s", underlying.name, now.date())
            return
        self._watch(slot, contract.exchange_segment, contract.security_id, contract.symbol, contract.expiry)
        level_price, level_fresh = self._get_dealable_option_ltp(underlying.exchange_segment, underlying.security_id)
        fill, fill_fresh = self._get_dealable_option_ltp(
            contract.exchange_segment, contract.security_id, wait_seconds=MARKET_DATA_LTP_WAIT_SECONDS
        )
        problem = ""
        if not (level_fresh and fill_fresh):
            problem = "no current price"
        elif abs(fill / level_price - 1) > 0.05:
            # A monthly future trades within a percent or two of its index or share. More
            # than that means one of the two prices belongs to something else.
            problem = f"future at {fill:.2f} does not fit {underlying.name} at {level_price:.2f}"
        plan = None if problem else EMA_SWING_LOGIC.plan_trade(
            decision.direction, level_price, decision.stop, self.config
        )
        if plan is None:
            self.log.warning(
                "%s %s skipped: %s", decision.direction, underlying.name, problem or "price already past the stop"
            )
            self._unwatch(slot, contract.exchange_segment, contract.security_id)
            return

        position = SwingPosition(
            instrument=underlying.name,
            direction=decision.direction,
            contract_symbol=contract.symbol,
            contract_security_id=contract.security_id,
            contract_segment=contract.exchange_segment,
            contract_expiry=contract.expiry,
            lot_size=contract.lot_size,
            quantity=contract.lot_size * self.lots,
            entry_fill=float(fill),
            entry_underlying=float(level_price),
            stop=float(plan.stop),
            target=float(plan.target),
            entry_time=now.to_pydatetime(),
        )
        self._take(slot, position)
        self.entry_submit_count += 1
        # On disk first, announced second: a crash in between loses a message, not a trade.
        self._save_book()
        self.log.info(
            "ENTRY %s | %s | Qty=%s | Future=%.2f | %s=%.2f | Stop=%.2f | Target=%.2f",
            position.direction,
            position.contract_symbol,
            position.quantity,
            position.entry_fill,
            position.instrument,
            position.entry_underlying,
            position.stop,
            position.target,
        )
        self.publish_trade_event(self._event(position, "ENTRY", contract))

    def _check_levels(self, slot: _Slot, now: pd.Timestamp) -> None:
        """Close the trade when its contract ends or its stop or target is reached."""

        position = slot.position
        assert position is not None
        today = now.date()
        if position.contract_expiry < today or (position.contract_expiry == today and now.time() >= _EXPIRY_EXIT_TIME):
            self._close(slot, "EXPIRY")
            return
        price = self._level_price(slot)
        if price <= 0:
            return  # no current price this poll; the next one is two seconds away
        hit = EMA_SWING_LOGIC.level_hit(position.direction, price, position.stop, position.target)
        if hit:
            self.log.info("%s %s reached at %.2f", position.instrument, hit, price)
            self._close(slot, hit)

    def _level_price(self, slot: _Slot) -> float:
        """The index or share price, or 0 when the newest one we have is too old to trust."""

        underlying = slot.underlying
        return self.store.get_ltp_by_secid(
            underlying.exchange_segment,
            underlying.security_id,
            fallback=0.0,
            max_age_seconds=MARKET_DATA_MAX_LTP_AGE_SECONDS,
        )

    def _close(self, slot: _Slot, reason: str) -> None:
        """Close one trade at the future's price and book the result."""

        position = slot.position
        if position is None:
            return
        price, _fresh = self._get_dealable_option_ltp(position.contract_segment, position.contract_security_id)
        if price <= 0 or position.contract_expiry < _ist_now().date():
            # An expired future has no price of its own any more. It was settled at the
            # index's or share's closing price, so that is the honest substitute.
            price = self._level_price(slot) or price or position.entry_fill
        pnl = self._pnl(position, price)
        self._release(slot)
        self.realized_pnl += pnl
        self.completed_trades += 1
        self.exit_count += 1
        self._save_book()
        nights = (_ist_now().date() - position.entry_time.date()).days
        self.log.info(
            "EXIT %s | %s | Qty=%s | Reason=%s | Future %.2f->%.2f | Nights=%d | P&L=%.2f | CumPnL=%.2f",
            position.direction,
            position.contract_symbol,
            position.quantity,
            reason,
            position.entry_fill,
            price,
            nights,
            pnl,
            self.realized_pnl,
        )
        event = self._event(position, "EXIT", None)
        event.update(reason=reason, pnl=pnl)
        event["legs"][0].update(side="SELL" if position.direction == EMA_SWING_LOGIC.LONG else "BUY", exit_price=price)
        self.publish_trade_event(event)

    def exit_position(self, reason: str) -> None:
        """Close every open trade (daily loss limit, or a carry that could not be saved)."""

        for slot in self._open_slots():
            self._close(slot, reason)

    def _event(self, position: SwingPosition, action: str, contract: FutureContract | None) -> dict[str, Any]:
        """The Telegram, dashboard and crash-file message for one entry or exit."""

        event: dict[str, Any] = {
            "action": action,
            "mode": "PAPER",
            "direction": f"{position.direction} {position.instrument}",
            "lots": position.quantity // position.lot_size,
            "lot_size": position.lot_size,
            "quantity": position.quantity,
            "expiry": position.contract_expiry.isoformat(),
            "legs": [
                {
                    "symbol": position.contract_symbol,
                    "side": "BUY" if position.direction == EMA_SWING_LOGIC.LONG else "SELL",
                    "right": "FUT",
                    "entry_price": position.entry_fill,
                }
            ],
        }
        if contract is not None:  # an entry: say where the trade will end
            event.update(stop=position.stop, target=position.target)
        return event

    # ------------------------------------------------------------------
    # Keeping memory, price feed and reporting view in step
    # ------------------------------------------------------------------
    def _take(self, slot: _Slot, position: SwingPosition) -> None:
        """Put a trade (new or restored) into its slot and keep both its prices current."""

        slot.position = position
        slot.paper = PaperPosition(
            active=True,
            direction=position.direction,
            symbol=position.contract_symbol,
            quantity=position.quantity,
            entry_underlying=position.entry_underlying,
            stop_underlying=position.stop,
            target_underlying=position.target,
            entry_trade_price=position.entry_fill,
            entry_timestamp=position.entry_time,
            # The reporting code calls every contract an "option". It only uses these
            # fields to find the price and the direction, which works for a future too.
            option_security_id=position.contract_security_id,
            option_exchange_segment=position.contract_segment,
            option_right="FUT",
            option_expiry=position.contract_expiry,
            option_lot_size=position.lot_size,
            option_opening_side="BUY" if position.direction == EMA_SWING_LOGIC.LONG else "SELL",
        )
        underlying = slot.underlying
        self._watch(slot, underlying.exchange_segment, underlying.security_id, underlying.name, None)
        self._watch(
            slot,
            position.contract_segment,
            position.contract_security_id,
            position.contract_symbol,
            position.contract_expiry,
        )

    def _release(self, slot: _Slot) -> None:
        """Empty a slot and stop following its prices."""

        position = slot.position
        assert position is not None
        slot.position = slot.paper = None
        self._unwatch(slot, position.contract_segment, position.contract_security_id)

    def _watch(self, slot: _Slot, segment: str, security_id: int, symbol: str, expiry: date | None) -> None:
        """Keep one price refreshing.

        ``affects_feed_health=False`` matters: without it, a share that does not trade for
        a minute would look like a broken feed, and a broken feed closes every LIVE
        position of every strategy after 30 seconds.
        """

        self.store.register_option_subscription(
            OptionSubscription(
                security_id=security_id,
                exchange_segment=segment,
                trading_symbol=symbol,
                right="FUT" if expiry else "",
                strike=0.0,
                expiry=expiry,
                affects_feed_health=False,
            ),
            owner_id=self._execution_owner_id,
        )

    def _unwatch(self, slot: _Slot, segment: str, security_id: int) -> None:
        """Stop following a future and the index or share behind it."""

        for key in ((segment, security_id), (slot.underlying.exchange_segment, slot.underlying.security_id)):
            self.store.unregister_option_subscription(*key, owner_id=self._execution_owner_id)

    # ------------------------------------------------------------------
    # The swing book
    # ------------------------------------------------------------------
    def _save_book(self) -> bool:
        """Write every open trade to disk. False, with an alert, when that failed.

        A failed save is tried again on every poll until it works. A damaged book is never
        overwritten: it may be the only record of a trade, and a human has to look at it.
        """

        if not self._book_readable:
            return False
        already_failing = self._save_failed
        try:
            positions = [slot.position for slot in self._slots.values() if slot.position is not None]
            save_swing_book(self._book_path, [*positions, *self._unmanaged], self._decided)
        except OSError as exc:
            self._book_dirty = self._save_failed = True
            if not already_failing:  # one alert per outage, not one every two seconds
                self.log.error("SWING BOOK NOT SAVED: %s. Trying again on every poll.", exc)
                self._notice("EMA_SWING_BOOK_NOT_SAVED", "Open trades are not safely stored; trying again.")
            return False
        self._book_dirty = self._save_failed = False
        return True

    def _carries_on_shutdown(self, reason: str) -> bool:
        """Keep the trades on a normal end of day, Ctrl+C or crash; sell on anything else."""

        return str(reason) in EMA_SWING_CARRY_REASONS

    def _prepare_carry(self, reason: str) -> bool:
        """True when everything that is open is safely on disk (base-class hook).

        False makes the shared shutdown close the trades instead: a trade nobody would
        remember tomorrow must not stay open.
        """

        del reason
        return not self._open_slots() or not self._book_dirty or self._save_book()

    # ------------------------------------------------------------------
    # Notices
    # ------------------------------------------------------------------
    def _notice(self, action: str, text: str) -> None:
        """Log a message for the operator and queue it for Telegram and the dashboard.

        It bypasses `publish_trade_event` because it is not a trade and must not show up
        in the trade books. The first notices are raised before the notifier exists, so
        they wait until `wait_for_next_poll` can deliver them.
        """

        self.log.warning("%s | %s", action, text)
        self._notices.append(
            {
                "action": action,
                "strategy": self.strategy_name,
                "mode": "PAPER",
                "ts": f"{_ist_now():%Y-%m-%d %H:%M:%S}",
                "direction": text,
            }
        )

    def wait_for_next_poll(self) -> None:
        """Deliver waiting notices, then wait as usual."""

        queue, dashboard = self.trade_event_queue, self.dashboard_event_sink
        if self._notices and (queue is not None or dashboard is not None):
            waiting, self._notices = self._notices, []
            for event in waiting:
                if queue is not None:
                    _put_runner_alert(queue, event, f"the {event['action']} notice")
                if dashboard is not None:
                    # Showing a message must never be able to stop the strategy.
                    with contextlib.suppress(Exception):
                        dashboard.record(event)
        super().wait_for_next_poll()


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
