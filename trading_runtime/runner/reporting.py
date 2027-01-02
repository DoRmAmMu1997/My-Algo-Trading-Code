"""Reporting: Telegram alerts, the end-of-day summary and the Google Sheet.

* `TelegramMessageWorker` -- the single consumer of the trade-event queue.
  It is best-effort: an alert that fails is logged, and trading never waits.
* `_publish_eod_summary` -- the end-of-day per-strategy summary message.
* `_update_pnl_google_sheet` -- writes each strategy's day P&L (PAPER / LIVE /
  MIXED rows) into the tracker sheet after a clean end of day, parsing the
  append-mode log; `_diagnose_empty_sheet_update` says WHY nothing was written.
* `_refresh_instrument_master_for_next_day` -- downloads tomorrow's Dhan
  instrument master after the session.
"""

from __future__ import annotations

import glob
import html
import logging
import os
import queue
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..config import (
    DHAN_SCRIP_MASTER_URL,
    LOG_FILE,
    LOGGER_NAME,
    ROOT_DIR,
    _env_str,
    logger,
    redact_free_text,
    redact_text,
    requests,
)
from ..market_data import (
    _safe_float,
    _to_int_safe,
)
from ..workers.base import (
    _combined_execution_mode,
)


def _refresh_instrument_master_for_next_day() -> None:
    """
    Pull a fresh DhanHQ scrip master and save it date-stamped for tomorrow.

    Lifecycle:
    1. Build the target path `dependencies/all_instrument <tomorrow>.csv`.
       Tomorrow's date (calendar day, not next trading day) is used so the
       file is in place before the next scheduled run, whichever day of the
       week that turns out to be.
    2. Stream the download to a sibling `*.part` file. We never write
       directly to the final path because a half-finished download whose
       process died would otherwise look like a complete file to the next
       run's glob.
    3. `os.replace(tmp, final)` to publish atomically.
    4. Sweep every OTHER `all_instrument *.csv` in the same folder so the
       glob only sees one master going forward. The just-written file is
       excluded from the sweep by an explicit resolved-path comparison.

    Failure handling: any exception is swallowed and logged. We must NOT
    crash `main()` here -- the trading session has already finished by the
    time we run -- and we must NOT have already deleted the previous file,
    which is why deletion happens last, after the successful `os.replace`.
    """
    try:
        next_day = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        deps_dir = ROOT_DIR / "dependencies"
        deps_dir.mkdir(parents=True, exist_ok=True)
        new_path = deps_dir / f"all_instrument {next_day}.csv"
        tmp_path = new_path.with_name(new_path.name + ".part")

        logger.info(
            "Refreshing instrument master from %s -> %s",
            DHAN_SCRIP_MASTER_URL,
            new_path.name,
        )

        # Stream so a ~30-50 MB CSV does not balloon memory. (15s connect,
        # 120s per-chunk read) covers a slow link without hanging forever.
        with requests.get(
            DHAN_SCRIP_MASTER_URL,
            timeout=(15.0, 120.0),
            stream=True,
        ) as response:
            response.raise_for_status()
            with open(tmp_path, "wb") as handle:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        handle.write(chunk)

        os.replace(tmp_path, new_path)

        # Sweep every other all_instrument *.csv. Compare resolved paths so
        # case differences and relative/absolute mixing cannot accidentally
        # delete the file we just wrote.
        new_resolved = new_path.resolve()
        for old in glob.glob(str(deps_dir / "all_instrument *.csv")):
            if Path(old).resolve() == new_resolved:
                continue
            try:
                os.remove(old)
                logger.info("Removed stale instrument master: %s", os.path.basename(old))
            except OSError as exc:
                logger.warning("Could not delete old instrument master %s: %s", old, exc)

        logger.info("Instrument master refresh complete: %s", new_path.name)
    except Exception as exc:
        logger.warning("Instrument master refresh failed (existing file preserved): %s", exc)


# =============================================================================
# TELEGRAM TRADE NOTIFIER
# =============================================================================
def _format_inr(value) -> str:
    """Format a rupee amount with an explicit sign and thousands separators."""
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return str(value)
    sign = "+" if amount >= 0 else "-"
    return f"{sign}₹{abs(amount):,.2f}"


def _format_eod_summary(event: dict) -> str:
    """
    Build the end-of-day cumulative P&L message: one line per strategy worker
    (sorted best to worst) plus a grand total. Sent once, after every worker
    has exited cleanly for the day.
    """
    mode = html.escape(str(event.get("mode", "PAPER")))
    ts = html.escape(str(event.get("ts", "")))
    rows = event.get("rows") or []
    lines = [f"\U0001f4ca <b>End-of-Day P&amp;L</b> [{mode}]"]
    if ts:
        lines.append(f"<i>{ts}</i>")
    for row in sorted(rows, key=lambda r: _safe_float(r.get("pnl", 0.0), 0.0), reverse=True):
        strat = html.escape(str(row.get("strategy", "?")))
        row_mode = html.escape(str(row.get("mode", "PAPER")))
        trades = _to_int_safe(row.get("trades", 0), 0)
        lines.append(f"{strat} [{row_mode}]: <b>{_format_inr(row.get('pnl', 0.0))}</b> ({trades} trade(s))")
    lines.append("──────────")
    lines.append(
        f"<b>Total: {_format_inr(event.get('total_pnl', 0.0))} "
        f"({_to_int_safe(event.get('total_trades', 0), 0)} trade(s))</b>"
    )
    return "\n".join(lines)


def format_trade_message(event: dict) -> str:
    """
    Build the Telegram message body for one trade event.

    Handles both single-leg (one element in `legs`) and hedged (two elements)
    trades from a single unified schema. Every message carries the fields asked
    for the group feed: the exact option instrument(s), the lot size / quantity,
    the exact entry price, the exact exit price (on exits), the realized P&L
    (on exits) and the strategy name.
    """
    action = str(event.get("action", "")).upper()
    if action == "EOD_SUMMARY":
        return _format_eod_summary(event)
    strategy = html.escape(str(event.get("strategy", "?")))
    direction = html.escape(str(event.get("direction", "")))
    mode = html.escape(str(event.get("mode", "PAPER")))
    legs = event.get("legs") or []

    if action == "ENTRY":
        # Rocket = entry-specific. The green/red circles are reserved for the
        # exit P&L sign (below), so entries never use a coloured dot.
        header = f"\U0001f680 <b>ENTRY</b> · {strategy}"
    elif action == "EXIT":
        # Chequered flag = exit-specific. Profit/loss is signalled separately by
        # the coloured dot on the P&L line.
        header = f"\U0001f3c1 <b>EXIT</b> · {strategy}"
        reason = html.escape(str(event.get("reason", "")))
        if reason:
            header += f" ({reason})"
    else:
        header = f"<b>{html.escape(action)}</b> · {strategy}"

    lines = [header]
    if direction:
        lines.append(f"Direction: <b>{direction}</b>")

    if action == "INDETERMINATE_EXPOSURE":
        side = html.escape(str(event.get("side", "")))
        symbol = html.escape(str(event.get("symbol", "?")))
        order_id = html.escape(str(event.get("order_id", "UNKNOWN")) or "UNKNOWN")
        status = html.escape(str(event.get("status", "UNKNOWN")))
        broker_state = html.escape(str(event.get("broker_state", "UNKNOWN")))
        requested = _to_int_safe(event.get("requested_quantity", 0), 0)
        filled = _to_int_safe(event.get("filled_quantity", 0), 0)
        remaining = _to_int_safe(event.get("remaining_quantity", 0), 0)
        reason = html.escape(str(event.get("reason", "")))
        side_prefix = f"{side} " if side else ""
        lines.extend(
            [
                f"Instrument: <b>{side_prefix}{symbol}</b>",
                f"Order ID: <b>{order_id}</b>",
                f"Outcome: <b>{status}</b> ({broker_state})",
                f"Fill: <b>{filled} / {requested}</b> (remaining {remaining})",
            ]
        )
        if reason:
            lines.append(f"Reason: {reason}")
    elif action == "EXIT_FAILED" or action.startswith("GROUP_"):
        # GROUP_* come from the position-group monitor: the reason IS the
        # message (what triggered, what filled, what is still open).
        reason = html.escape(str(event.get("reason", "")))
        if reason:
            lines.append(f"Reason: {reason}")
        if action.startswith("GROUP_") and event.get("pnl") is not None:
            lines.append(f"Group P&amp;L: <b>{_format_inr(event['pnl'])}</b>")

    for leg in legs:
        symbol = html.escape(str(leg.get("symbol", "?")))
        side = html.escape(str(leg.get("side", "")))
        prefix = f"{side} " if side else ""
        lines.append(f"Instrument: <b>{prefix}{symbol}</b>")
        entry_price = leg.get("entry_price")
        exit_price = leg.get("exit_price")
        if entry_price is not None and exit_price is not None:
            lines.append(f"  Entry: ₹{float(entry_price):.2f} → Exit: ₹{float(exit_price):.2f}")
        elif entry_price is not None:
            lines.append(f"  Entry: ₹{float(entry_price):.2f}")

    quantity = event.get("quantity")
    lot_size = event.get("lot_size")
    lots = event.get("lots")
    if quantity is not None:
        size_line = f"Qty: <b>{quantity}</b>"
        if lots is not None and lot_size:
            size_line += f" ({lots} lot(s) x {lot_size})"
        elif lot_size:
            size_line += f" (lot size {lot_size})"
        lines.append(size_line)

    if action == "EXIT" and event.get("pnl") is not None:
        # Coloured dot reserved for the exit outcome: green = profit, red =
        # loss, white = breakeven. Entry/exit themselves use the rocket and
        # chequered-flag emojis in the header, never a coloured dot.
        pnl_value = _safe_float(event["pnl"], 0.0)
        if pnl_value > 0:
            pnl_dot = "\U0001f7e2"
        elif pnl_value < 0:
            pnl_dot = "\U0001f534"
        else:
            pnl_dot = "\U000026aa"
        lines.append(f"{pnl_dot} P&amp;L: <b>{_format_inr(event['pnl'])}</b>")

    ts = html.escape(str(event.get("ts", "")))
    lines.append(f"<i>[{mode}] {ts}</i>")
    return "\n".join(lines)


class TelegramMessageWorker(threading.Thread):
    """
    Posts trade events to a Telegram group/channel, one message per entry/exit.

    Design notes:
    - Runs on its own daemon thread so Telegram's network latency or downtime
      never touches the trading threads. Workers only enqueue plain dicts via
      `BasePaperStrategyWorker.publish_trade_event`.
    - Polls the queue with a short timeout so Ctrl+C is honoured promptly, then
      flushes whatever is still queued before exiting so the final exit
      messages of the day are not lost.
    - If the token / chat id is blank it logs once and drops messages instead
      of crashing, so the runner still works with notifications half-configured.
    """

    def __init__(
        self,
        event_queue: queue.Queue,
        stop_event: threading.Event,
        bot_token: str,
        chat_id: str,
    ):
        """Create the notifier thread. A missing bot token or chat id is allowed: messages are
        then dropped, with one warning when the thread starts.
        """
        super().__init__(name="TelegramThread", daemon=True)
        self.event_queue = event_queue
        self.stop_event = stop_event
        self.bot_token = str(bot_token or "")
        self.chat_id = str(chat_id or "")
        self.log = logging.getLogger(f"{LOGGER_NAME}.telegram")
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        self.sent_count = 0
        self.failed_count = 0

    def run(self) -> None:
        """Thread body: send queued trade events until ``stop_event`` is set, then flush what is
        left so the end-of-day exits still go out.
        """
        if not self.bot_token or not self.chat_id:
            self.log.warning(
                "Telegram notifier started without a bot token / chat id; messages "
                "will be dropped. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in "
                "dependencies/.env to enable."
            )
        self.log.info("Starting Telegram notifier worker (chat id configured: %s).", bool(self.chat_id))
        while not self.stop_event.is_set():
            try:
                event = self.event_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            self._handle_event(event)
        # Flush anything still queued so end-of-day exits are not lost.
        self._drain_remaining()
        self.log.info("Telegram notifier exited. Sent=%d Failed=%d.", self.sent_count, self.failed_count)

    def _drain_remaining(self) -> None:
        """Send every event still on the queue, without waiting for more."""
        while True:
            try:
                event = self.event_queue.get_nowait()
            except queue.Empty:
                return
            self._handle_event(event)

    def _handle_event(self, event: dict) -> None:
        """Format one trade event and send it. An event that cannot be formatted is counted as
        failed and skipped; it never stops the notifier.

        The event is cleaned BEFORE formatting. A message leaves this computer for good, so it
        must not carry a credential from some error text. Cleaning the finished message instead
        would put "<redacted>" into its HTML, and Telegram rejects a message with an unknown tag.
        """
        try:
            text = format_trade_message(redact_free_text(event))
        except Exception as exc:
            self.failed_count += 1
            self.log.warning("Could not format trade event %s: %s", event, exc)
            return
        self._send(text)

    def _send(self, text: str) -> None:
        """POST one message to the Telegram Bot API, trying up to three times.

        The waits between tries are 1.5 s and then 3 s. The bot token is redacted from any
        logged error, and a failure is only counted and logged -- it never raises, because an
        alert must never disturb trading.
        """
        if not self.bot_token or not self.chat_id:
            return
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        for attempt in range(1, 4):
            try:
                response = requests.post(self.api_url, json=payload, timeout=10)
                if response.status_code == 200:
                    self.sent_count += 1
                    return
                self.log.warning(
                    "Telegram API returned HTTP %s on attempt %d: %s",
                    response.status_code,
                    attempt,
                    # Clean first, cut second: cutting first could leave half a token behind.
                    redact_text(response.text, (self.bot_token,))[:300],
                )
            except Exception as exc:
                self.log.warning(
                    "Telegram send error on attempt %d: %s",
                    attempt,
                    redact_text(exc, (self.bot_token,)),
                )
            if attempt < 3:
                self.stop_event.wait(1.5 * attempt)
        self.failed_count += 1


def _publish_eod_summary(workers, event_queue) -> None:
    """
    Log the cumulative paper P&L per strategy worker and, when Telegram is
    enabled, enqueue an end-of-day summary for the notifier to post.

    Called once on a clean end of day (every worker has exited on its own via
    square-off / max-loss, so each `realized_pnl` is final). The Telegram
    worker is still alive at this point, so it consumes the event before the
    shutdown join flushes it. Delivery is a no-op when `event_queue` is None
    (notifications disabled); the local log line is still written.
    """
    rows = []
    total_pnl = 0.0
    total_trades = 0
    for worker in workers:
        pnl = _safe_float(getattr(worker, "realized_pnl", 0.0), 0.0)
        trades = _to_int_safe(getattr(worker, "completed_trades", 0), 0)
        mode_getter = getattr(worker, "session_execution_mode", None)
        if callable(mode_getter):
            worker_mode = mode_getter()
        else:
            worker_mode = "LIVE" if getattr(worker, "live_trading", False) else "PAPER"
        rows.append({"strategy": worker.strategy_name, "pnl": pnl, "trades": trades, "mode": worker_mode})
        total_pnl += pnl
        total_trades += trades

    overall_mode = _combined_execution_mode(row["mode"] for row in rows)
    logger.info(
        "END-OF-DAY cumulative %s P&L across %d workers = %.2f over %d trade(s).",
        overall_mode,
        len(workers),
        total_pnl,
        total_trades,
    )
    if event_queue is None:
        return
    try:
        event_queue.put_nowait(
            {
                "action": "EOD_SUMMARY",
                "rows": rows,
                "total_pnl": total_pnl,
                "total_trades": total_trades,
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "mode": overall_mode,
            }
        )
    except Exception:
        logger.warning("Could not enqueue the end-of-day Telegram summary (queue full?).")


# =============================================================================
# END-OF-DAY GOOGLE SHEET P&L (per-strategy, with month backfill)
# =============================================================================
# After every worker has exited on a clean end of day, parse the day's log for
# each strategy's realised P&L and write it into the tracker Google Sheet: rows
# are strategies (column A), columns are calendar days of the month. Today's cell
# is (over)written; earlier-this-month cells that are still blank are backfilled
# from the (append-mode) log, so a missed day fills itself in on a later run.
#
# Auth is OAuth "user token" via gspread: set GSHEET_ID and point
# GSHEET_OAUTH_CLIENT_FILE at a Desktop OAuth client JSON; the first run opens a
# browser for consent and caches the token at GSHEET_OAUTH_TOKEN_FILE. The whole
# step is a guarded no-op (logs a warning) if unconfigured or on any error, so it
# never disturbs shutdown.

# Worker strategy_name -> exact sheet row label (column A). A strategy whose row
# is absent is skipped with a warning (e.g. split the sheet's "Stochastic
# Supertrend" row into the two labels below so all strategies map 1:1).
_PNL_SHEET_ROW_LABELS = {
    "Renko": "Renko Strategy",
    "EMA": "EMA Strategy",
    "HeikinAshi": "Heikin Ashi Strategy",
    "ProfitShooter": "Profit Shooter Strategy",
    "Goldmine": "Goldmine Strategy",
    "MoneyMachine": "Money Machine Strategy",
    "OpeningStrike": "Opening Strike PCR VWAP ATR Strategy",
    "CPR": "CPR Strategy",
    "CPRAlgo3": "CPR Algo 3 Strategy",
    "CPRAlgo4": "CPR Algo 4 Strategy",
    # CPR AI uses three physical rows: this base label for PAPER plus the
    # automatically suffixed ``[LIVE]`` and ``[MIXED]`` rows. Keeping modes
    # separate prevents broker-backed results from contaminating paper history.
    "CPR AI": "CPR AI Agent Strategy",
    "SMA Crossover": "SMA Crossover Strategy",
    "Bollinger Bands": "Bollinger Bands Strategy",
    "Keltner Squeeze": "Keltner Squeeze Strategy",
    "Mean Reversion Zscore": "Mean Reversion Z-score Strategy",
    "ML Ensemble": "ML Ensemble Strategy",
    "Multi Timeframe": "Multi-Timeframe Strategy",
    "Opening Range Breakout": "Opening Range Breakout Strategy",
    "Parabolic SAR": "Parabolic SAR Strategy",
    "RSI Divergence": "RSI Divergence Strategy",
    "RSI Reversal": "RSI Reversal Strategy",
    "Stochastic Oscillator": "Stochastic Oscillator Strategy",
    "Supertrend": "Supertrend Strategy",
    "Volatility Breakout": "Volatility Breakout Strategy",
    "Regime Adaptive": "Regime Adaptive Strategy",
    "SupertrendBullish": "Supertrend Bullish Strategy",
    "DonchianBearish": "Donchian Bearish Strategy",
    "Delta20Hedged": "Delta 0.2 Hedged Spread Strategy",
    "LongStrangle": "Long Strangle Strategy",
    # The operator adds a row with exactly this label to the live Sheet.
    "ShortStraddleVWAP": "Short Straddle VWAP Strategy",
    # Optional BTST worker. The operator adds a row with exactly this label to
    # the live Sheet; without it BTST's P&L is simply not written there.
    "BTST": "BTST Strategy",
    # Optional EMA Swing worker: one row for all its instruments, closed trades only.
    "EMASwing": "EMA Swing Futures Strategy",
    # Optional SL Hunting agent; this label is mapped only when the agent runs.
    "SL Hunting AI": "SL Hunting AI Agent Strategy",
}

_PNL_LOG_LINE_RE = re.compile(r"RealizedPnL=(-?\d+(?:\.\d+)?)")
_PNL_MODE_RE = re.compile(r"\bMode=(PAPER|LIVE|MIXED)\b")
# Trade count from the same summary line. Used to stop a RESTARTED runner erasing
# a finished session: on 2026-08-03 the process was restarted at ~15:29 and every
# worker immediately logged "Trades=0 | RealizedPnL=0.00" at square-off, seven
# minutes after the real figures. Under plain last-write-wins those zeros would
# overwrite a full trading day.
_PNL_TRADES_RE = re.compile(r"\bTrades=(\d+)\b")
# Only result-summary lines inside this window are used for the sheet. Covers
# max-loss during the session (from 9:15) through shutdown, while ignoring
# after-market test runs that log fresh summaries at 17:00+.
#
# The end is the market close. It was 15:21 until 2026-08-03, which left only
# ONE MINUTE of margin after the 15:20 the summaries normally land at -- and that
# day shutdown ran a little late, so 53 of the 54 summary lines fell outside the
# window and were silently discarded. Exactly one cell reached the Sheet (SL
# Hunting AI's, whose summary happened to be logged at 11:00). The guard itself
# is worth keeping: without it an evening test run would overwrite a real
# session's P&L. What was wrong was the margin, not the idea.
_PNL_LOG_WINDOW_START = (9, 15)
_PNL_LOG_WINDOW_END = (15, 30)


def _normalize_pnl_strategy_name(name: str) -> str:
    """Strip legacy 'Misc ' prefix from signal-generator thread names."""
    # Older runs logged the ported strategies as "Misc SMA Crossover", etc.;
    # newer runs drop that prefix. Removing it here means both old and new log
    # lines resolve to the same key in _PNL_SHEET_ROW_LABELS.
    return name[5:].strip() if name.startswith("Misc ") else name


def _asctime_in_pnl_window(asctime: str) -> bool:
    """True when the log timestamp falls in the trading-day P&L window (inclusive)."""
    try:
        # A log timestamp looks like "2026-06-09 15:18:07,420". Characters 11..15
        # are exactly the "HH:MM" portion, so slice those out and split on ":".
        time_part = asctime.strip()[11:16]
        hour, minute = (int(part) for part in time_part.split(":", 1))
    except (ValueError, IndexError):
        # If the timestamp is malformed we can't place it, so treat it as outside
        # the window (safer to skip a line than to mis-date a P&L figure).
        return False
    # Turn the window edges and the line's own time into "minutes since midnight"
    # so the in-window test is a single, easy integer range comparison.
    start_minutes = _PNL_LOG_WINDOW_START[0] * 60 + _PNL_LOG_WINDOW_START[1]
    end_minutes = _PNL_LOG_WINDOW_END[0] * 60 + _PNL_LOG_WINDOW_END[1]
    current_minutes = hour * 60 + minute
    return start_minutes <= current_minutes <= end_minutes


def _parse_eod_pnl_by_day(log_path, today_str: str | None = None) -> dict:
    """
    Parse the runner's log for each strategy's end-of-day realised P&L per day.

    Reads the per-strategy "Result summary | Mode=<mode> | ... RealizedPnL=<pnl>"
    lines that every worker logs at square-off / max-loss. Legacy "Paper summary"
    rows remain readable as PAPER. The log format is
    "<asctime> | <level> | <threadName> | <message>", and threadName is
    "<strategy_name>Thread", so we recover the date (from asctime), the strategy
    (from the thread name), and the figure. Returns {"YYYY-MM-DD":
    {strategy_name: pnl}} (last line wins per strategy/day). The log is opened in
    append mode, so it spans multiple days -- which is what enables month backfill.

    Only lines whose timestamp falls in 9:15-15:21 are considered, so after-market
    test runs do not overwrite real session P&L. Legacy thread names prefixed with
    "Misc " are normalized before lookup in _PNL_SHEET_ROW_LABELS.
    """
    # date -> strategy -> {"pnl", "mode", "trades"}. The previous annotation
    # said the innermost value was a float, which never matched what the rows
    # below actually store.
    result: dict[str, dict[str, dict[str, Any]]] = {}
    # Summary lines for TODAY that the window threw away. Counted so the drop can
    # announce itself: on 2026-08-03 a late shutdown put 53 of 54 summaries past
    # the cutoff and the only symptom was a Google Sheet that quietly stayed blank.
    skipped_today = 0
    if today_str is None:
        today_str = datetime.now().date().isoformat()
    try:
        # A missing log (e.g. a brand-new machine) just means "no figures yet".
        if not Path(log_path).exists():
            return result
        # errors="replace" stops one stray non-UTF-8 byte from aborting the parse.
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                # Cheap pre-filter: skip everything that isn't a P&L summary line
                # before doing the costlier split/regex work below.
                is_legacy_paper = "Paper summary" in line
                is_mode_result = "Result summary" in line
                if (not is_legacy_paper and not is_mode_result) or "RealizedPnL=" not in line:
                    continue
                # Break into the 4 log fields. maxsplit=3 keeps the message intact
                # even if the message itself contains " | ".
                parts = line.split(" | ", 3)
                if len(parts) < 4:
                    continue
                asctime, _level, thread_name, message = parts
                # Ignore lines logged outside trading hours (e.g. an after-market
                # test run) so they can't overwrite the real session's figures.
                if not _asctime_in_pnl_window(asctime):
                    if asctime.strip()[:10] == today_str:
                        skipped_today += 1
                    continue
                # The date is the first 10 chars of asctime: "YYYY-MM-DD".
                date_str = asctime.strip()[:10]
                if len(date_str) != 10 or date_str[4] != "-":
                    continue
                # threadName is "<strategy_name>Thread"; drop the suffix to get the
                # strategy, then strip any legacy "Misc " prefix so it matches a row.
                thread_name = thread_name.strip()
                if not thread_name.endswith("Thread"):
                    continue
                strategy = _normalize_pnl_strategy_name(thread_name[: -len("Thread")].strip())
                # Pull the number out of "...RealizedPnL=1234.5..." via the regex.
                match = _PNL_LOG_LINE_RE.search(message)
                if not match:
                    continue
                mode = "PAPER"
                if is_mode_result:
                    mode_match = _PNL_MODE_RE.search(message)
                    if not mode_match:
                        continue
                    mode = mode_match.group(1)
                trades_match = _PNL_TRADES_RE.search(message)
                trades = int(trades_match.group(1)) if trades_match else 0
                try:
                    # Last write wins: a later summary for the same strategy/day
                    # (e.g. a re-entry's final line) overwrites the earlier one --
                    # EXCEPT when the later line reports FEWER trades. A restarted
                    # runner logs "Trades=0" for every worker as soon as it reaches
                    # square-off, and those empty summaries must never erase the
                    # session that already happened. Equal counts still overwrite,
                    # so a genuine final line for the same run wins as before, and
                    # a strategy that really did nothing still records 0.00.
                    previous = result.setdefault(date_str, {}).get(strategy)
                    if previous is not None and trades < previous.get("trades", 0):
                        continue
                    result[date_str][strategy] = {
                        "pnl": float(match.group(1)),
                        "mode": mode,
                        "trades": trades,
                    }
                except ValueError:
                    continue
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not parse P&L from the log file: %s", exc)
    if skipped_today:
        # Loud on purpose. The failure mode this replaces was invisible: the run
        # looked clean and the Sheet simply did not fill in.
        logger.warning(
            "P&L SHEET: %d of today's result-summary lines fell OUTSIDE the "
            "%02d:%02d-%02d:%02d window and were IGNORED, so those strategies will "
            "not reach the Google Sheet. The figures are still in the log. This "
            "usually means shutdown ran late; re-running the summary writer inside "
            "the window will backfill them.",
            skipped_today,
            _PNL_LOG_WINDOW_START[0],
            _PNL_LOG_WINDOW_START[1],
            _PNL_LOG_WINDOW_END[0],
            _PNL_LOG_WINDOW_END[1],
        )
    return result


def _compute_pnl_sheet_updates(values, pnl_by_day, today_str):
    """
    Pure helper: decide which sheet cells to write (no I/O).

    INPUT:
      values     - the worksheet's current contents as a list of row-lists.
      pnl_by_day - {"YYYY-MM-DD": {strategy_name: pnl}} (from the log).
      today_str  - today's date "YYYY-MM-DD".

    Layout: row 0 holds the date column headers; column 0 holds strategy labels.
    Rule: only the current calendar month is touched; today's cell is always
    (over)written; an earlier day's cell is written only when it is currently
    blank (so manual edits and already-filled days are never clobbered).

    Returns (updates, unmatched): updates is a list of (row_idx, col_idx, value)
    with 0-based indices; unmatched is the sorted strategy names with no sheet row.
    """
    # An empty sheet (no header row) means there's nothing to line up against.
    if not values:
        return [], []
    # Build "date -> column index" from the header row, accepting only cells that
    # look exactly like YYYY-MM-DD so stray header text is ignored.
    header = values[0]
    date_to_col = {}
    for col_idx, cell in enumerate(header):
        text = str(cell).strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            date_to_col[text] = col_idx
    # Build "row label -> row index" from column A. First occurrence wins, so a
    # duplicate label further down can't hijack the row we write to.
    label_to_row = {}
    for row_idx, row in enumerate(values):
        if not row:
            continue
        label = str(row[0]).strip()
        if label and label not in label_to_row:
            label_to_row[label] = row_idx

    updates = []
    unmatched = set()
    # Restrict everything to the current month so backfill can't wander into a
    # previous month that happens to share day-of-month columns.
    current_month = today_str[:7]
    for date_str, per_strategy in pnl_by_day.items():
        # Skip days outside this month, or days the sheet has no column for.
        if date_str[:7] != current_month or date_str not in date_to_col:
            continue
        col_idx = date_to_col[date_str]
        for strategy, result_record in per_strategy.items():
            # Map the code's strategy name to the sheet's exact row label.
            base_label = _PNL_SHEET_ROW_LABELS.get(strategy)
            if isinstance(result_record, dict):
                pnl = result_record.get("pnl")
                mode = str(result_record.get("mode", "")).strip().upper()
                if mode not in {"PAPER", "LIVE", "MIXED"} or pnl is None:
                    # A record with no "pnl" is as malformed as one with no
                    # recognisable mode, and is reported the same way rather
                    # than raising later inside float().
                    unmatched.add(strategy)
                    continue
            else:
                # Backward-compatible input for older callers/tests: numeric
                # records came from the legacy Paper-summary parser.
                pnl = result_record
                mode = "PAPER"
            # Keep the existing paper rows intact. Live and mixed results require
            # distinct numeric rows so broker P&L can never contaminate the paper
            # tracker's historical series.
            if base_label is None:
                # No mapping, or the sheet is missing that row -> report it.
                unmatched.add(strategy)
                continue
            label = base_label if mode == "PAPER" else f"{base_label} [{mode}]"
            if label not in label_to_row:
                # Live and mixed modes use dedicated rows. If the operator has
                # not added that row yet, warn instead of overwriting paper P&L.
                unmatched.add(strategy)
                continue
            row_idx = label_to_row[label]
            # Read whatever is already in the target cell (a short row counts as
            # blank, since the cell hasn't been created yet).
            existing = ""
            if col_idx < len(values[row_idx]):
                existing = str(values[row_idx][col_idx]).strip()
            # Today's cell is always written; earlier days are only *backfilled*
            # when blank, so a value already on the sheet is never overwritten.
            if date_str == today_str or existing == "":
                updates.append((row_idx, col_idx, round(float(pnl), 2)))
    return updates, sorted(unmatched)


def _diagnose_empty_sheet_update(values, pnl_by_day, today_str, month_tab):
    """Explain WHY a sheet update produced no cells, or None if that is normal.

    OPS-002. An empty update used to log one bland INFO line, "nothing to write",
    which is indistinguishable from a genuinely quiet day. On 2026-09-01 that hid
    a real failure for a whole session: the new "September 2026" tab had been
    copied from August and still carried 2026-08-01..2026-08-30 as its date
    headers, so `_compute_pnl_sheet_updates` skipped every day at

        if date_str[:7] != current_month or date_str not in date_to_col: continue

    -- today for the missing column, August for the wrong month. Both `updates`
    and `unmatched` came back empty, because `unmatched` only tracks strategy ROW
    labels and the loop never reached the strategy inner loop. Nothing warned.

    This is the SAME failure mode `_parse_eod_pnl_by_day` already records for the
    time window ("the only symptom was a Google Sheet that quietly stayed blank"),
    and it is more likely, because it recurs at EVERY month boundary rather than
    on an unusual shutdown.

    Returns a warning string when the emptiness is a fault the operator must fix,
    and None when there was genuinely nothing to write.
    """
    if not values:
        return (
            f"Google Sheet P&L update wrote nothing: the {month_tab!r} tab is EMPTY "
            "(no header row), so there is nothing to line figures up against. Add "
            "the date header row and the strategy row labels."
        )
    header = values[0]
    date_columns = {str(cell).strip() for cell in header if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(cell).strip())}
    if today_str in pnl_by_day and today_str not in date_columns:
        sample = ", ".join(sorted(date_columns)[:3]) or "none"
        return (
            f"Google Sheet P&L update wrote nothing: today ({today_str}) has "
            f"{len(pnl_by_day[today_str])} strategy figures, but the {month_tab!r} "
            f"tab has NO column headed {today_str!r} (its date columns start: "
            f"{sample}). This is the month-boundary trap -- a new tab copied from "
            "the previous month keeps the old date headers. Relabel the header "
            "row, and the next run backfills today automatically."
        )
    return None


def _update_pnl_google_sheet() -> bool:
    """
    End-of-day: write each strategy's realised P&L into the current month's tab of
    the tracker Google Sheet (today's column, plus blank earlier-this-month cells
    backfilled from the log).

    Guarded no-op: if GSHEET_ID is unset, gspread is missing, the log has no
    figures, or anything goes wrong, it logs a warning and returns ``False``
    without disturbing shutdown.  ``True`` means a real batch of cells reached
    the configured Sheet; callers use that separate fact in session-state
    metadata rather than treating every orderly process exit as "published".
    """
    # Step 1: bail out early (and quietly) when the feature isn't configured.
    sheet_id = _env_str("GSHEET_ID", "")
    if not sheet_id:
        logger.info("Google Sheet P&L update skipped (GSHEET_ID not set in .env).")
        return False

    # Step 2: turn the log into {day: {strategy: pnl}}. No figures -> nothing to do.
    pnl_by_day = _parse_eod_pnl_by_day(LOG_FILE)
    if not pnl_by_day:
        logger.info("Google Sheet P&L update skipped (no per-strategy P&L found in the log).")
        return False

    # Step 3: gspread is an optional dependency, so import it lazily and treat a
    # missing install as a skip rather than a crash.
    try:
        import gspread
    except ImportError:
        logger.warning(
            "Google Sheet P&L update skipped: gspread not installed "
            "(pip install gspread). The figures are still in the log."
        )
        return False

    def _attempt() -> bool:
        # Step 4: authenticate with the cached OAuth user token. The very first
        # run opens a browser for consent and writes the token file; later runs
        # reuse (and silently refresh) it.
        client_file = _env_str(
            "GSHEET_OAUTH_CLIENT_FILE",
            str(ROOT_DIR / "dependencies" / "gsheet_oauth_client.json"),
        )
        token_file = _env_str(
            "GSHEET_OAUTH_TOKEN_FILE",
            str(ROOT_DIR / "dependencies" / "gsheet_oauth_token.json"),
        )
        gc = gspread.oauth(
            credentials_filename=client_file,
            authorized_user_filename=token_file,
            scopes=["https://www.googleapis.com/auth/spreadsheets"],
        )
        # Step 5: the tracker keeps one tab per month ("May 2026", "June 2026", ...),
        # so select the current month's tab by name (not just the first sheet) and
        # read it in full, letting the pure helper line figures up against its own
        # rows/columns. If this month's tab doesn't exist yet, skip with a clear note.
        spreadsheet = gc.open_by_key(sheet_id)
        month_tab = datetime.now().strftime("%B %Y")
        try:
            worksheet = spreadsheet.worksheet(month_tab)
        except gspread.WorksheetNotFound:
            logger.warning(
                "Google Sheet P&L update skipped: no '%s' tab in the spreadsheet (add a tab for the new month).",
                month_tab,
            )
            return False
        values = worksheet.get_all_values()
        today_str = datetime.now().strftime("%Y-%m-%d")
        # Step 6: work out the exact cells to write (no network I/O in here).
        updates, unmatched = _compute_pnl_sheet_updates(values, pnl_by_day, today_str)
        if unmatched:
            # A strategy with no row on the sheet is reported, never invented.
            logger.warning(
                "Google Sheet P&L: no matching row for %s -- add the corresponding "
                "strategy label in column A of the sheet (see _PNL_SHEET_ROW_LABELS).",
                ", ".join(unmatched),
            )
        if not updates:
            # OPS-002: distinguish a quiet day from a broken sheet. See
            # `_diagnose_empty_sheet_update` for the 2026-09-01 incident.
            problem = _diagnose_empty_sheet_update(values, pnl_by_day, today_str, month_tab)
            if problem:
                logger.warning("%s", problem)
            else:
                logger.info("Google Sheet P&L update: nothing to write.")
            return False
        # Step 7: gspread's Cell is 1-based, our tuples are 0-based, so add 1 to
        # each. One batched update_cells call is far fewer API hits than writing
        # cells one by one; USER_ENTERED makes Sheets store the value as a number.
        cells = [gspread.Cell(row + 1, col + 1, value) for (row, col, value) in updates]
        # Passed as the documented STRING, not gspread.utils.ValueInputOption:
        # reaching through `gspread.utils` raises AttributeError against the
        # suite's fake gspread module, and this writer treats that as a
        # transient failure and retries -- which is how the enum version got
        # caught. gspread accepts the plain string; only its stubs insist on
        # the enum, so the ignore is narrowed to exactly that argument.
        worksheet.update_cells(
            cells,
            value_input_option="USER_ENTERED",  # type: ignore[arg-type]
        )
        logger.info("Google Sheet P&L updated: %d cell(s) written (today=%s).", len(cells), today_str)
        return True

    # OPS-001: one transient Google/network hiccup used to skip the day's write
    # entirely. Take a few slow attempts (this runs AFTER the session, so a
    # short sleep costs nothing) before the existing non-fatal give-up. The
    # skip paths inside _attempt (missing tab, nothing to write) return
    # normally and are never retried.
    attempts = 3
    retry_delay_seconds = 5.0
    for attempt in range(1, attempts + 1):
        try:
            return _attempt()
        except Exception as exc:
            if attempt < attempts:
                logger.warning(
                    "Google Sheet P&L update attempt %d/%d failed (%r); retrying in %.0fs.",
                    attempt,
                    attempts,
                    exc,
                    retry_delay_seconds,
                )
                time.sleep(retry_delay_seconds)
                continue
            # gspread turns some API failures (e.g. a 403 when the Google Sheets API
            # is disabled for the project, or the account can't access the sheet)
            # into a *bare* exception whose str() is empty -- which would log a
            # blank reason. Use %r + exc_info so the type and the full chained
            # traceback (which carries Google's own message and fix URL) are shown.
            logger.warning("Google Sheet P&L update failed (non-fatal): %r", exc, exc_info=True)
    return False


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
