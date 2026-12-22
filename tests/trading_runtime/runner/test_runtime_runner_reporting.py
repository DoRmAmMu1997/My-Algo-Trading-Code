"""Tests for ``trading_runtime/runner/reporting.py``: the Google Sheet writer and the EOD/Telegram
formatting.

Split out of the former single master suite. The runner is loaded once, by
``tests/trading_runtime/runtime_test_support.py``, and reached here as
``master_file`` -- the facade, whose writes reach the owning runtime module.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import tests.trading_runtime.runtime_test_support as _support
from tests.trading_runtime.runtime_test_support import (
    master_file,
)

# unittest and pytest look module fixtures up by name on each TEST module, so
# re-bind the shared ones here (they collapse the first-tick LTP wait).
setUpModule = _support.setUpModule
tearDownModule = _support.tearDownModule


class TestGoogleSheetRetry(unittest.TestCase):
    """OPS-001: one transient gspread/network hiccup used to skip the day's P&L
    write entirely. The writer now takes a few slow retries before giving up
    (still strictly non-fatal)."""

    def _fake_gspread(self, fail_times: int):
        import types as _types

        calls = {"oauth": 0, "updates": []}

        class _WorksheetNotFound(Exception):
            pass

        class _FakeWorksheet:
            def get_all_values(self):
                return [["Strategy", "2026-07-07"], ["Renko", ""]]

            def update_cells(self, cells, value_input_option=""):
                calls["updates"].append(list(cells))

        class _FakeSpreadsheet:
            def worksheet(self, name):
                return _FakeWorksheet()

        class _FakeClient:
            def open_by_key(self, key):
                return _FakeSpreadsheet()

        def _oauth(**kwargs):
            calls["oauth"] += 1
            if calls["oauth"] <= fail_times:
                raise ConnectionError("simulated transient Google outage")
            return _FakeClient()

        module = _types.ModuleType("gspread")
        module.oauth = _oauth
        module.WorksheetNotFound = _WorksheetNotFound
        module.Cell = lambda row, col, value: (row, col, value)
        return module, calls

    def _run_writer(self, fake_module):
        with (
            patch.dict(sys.modules, {"gspread": fake_module}),
            patch.dict(os.environ, {"GSHEET_ID": "sheet-id"}),
            patch.object(master_file, "_parse_eod_pnl_by_day",
                         return_value={"2026-07-07": {"Renko": 123.0}}),
            patch.object(master_file, "_compute_pnl_sheet_updates",
                         return_value=([(1, 1, 123.0)], [])),
            patch.object(master_file.time, "sleep"),   # retries must not slow tests
        ):
            return master_file._update_pnl_google_sheet()

    def test_transient_failure_is_retried_then_writes(self):
        fake, calls = self._fake_gspread(fail_times=1)
        published = self._run_writer(fake)
        self.assertEqual(calls["oauth"], 2)            # failed once, then succeeded
        self.assertEqual(len(calls["updates"]), 1)     # the day's P&L was written
        self.assertTrue(published)

    def test_persistent_failure_stays_bounded_and_nonfatal(self):
        fake, calls = self._fake_gspread(fail_times=99)
        published = self._run_writer(fake)              # must not raise
        self.assertEqual(calls["oauth"], 3)             # bounded attempts
        self.assertEqual(calls["updates"], [])
        self.assertFalse(published)


class TestExecutionModeResults(unittest.TestCase):
    """End-of-day logs, Telegram, and Sheet rows must retain execution provenance."""

    @staticmethod
    def _worker(name: str, mode: str, pnl: float, trades: int):
        worker = MagicMock()
        worker.strategy_name = name
        worker.realized_pnl = pnl
        worker.completed_trades = trades
        worker.session_execution_mode.return_value = mode
        return worker

    def test_eod_summary_reports_mixed_mode_and_per_strategy_modes(self):
        event_queue = master_file.queue.Queue()
        workers = [
            self._worker("Renko", "LIVE", 100.0, 1),
            self._worker("EMA", "PAPER", -25.0, 2),
        ]

        master_file._publish_eod_summary(workers, event_queue)

        event = event_queue.get_nowait()
        self.assertEqual(event["mode"], "MIXED")
        self.assertEqual([row["mode"] for row in event["rows"]], ["LIVE", "PAPER"])
        self.assertIn("[MIXED]", master_file.format_trade_message(event))

    def test_log_parser_keeps_new_modes_and_legacy_paper_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-07-16 15:15:00,000 | INFO | RenkoThread | "
                "Result summary | Mode=LIVE | Trades=1 | RealizedPnL=100.00\n"
                "2026-07-16 15:16:00,000 | INFO | EMAThread | "
                "Result summary | Mode=MIXED | Trades=2 | RealizedPnL=-25.00\n"
                "2026-07-15 15:15:00,000 | INFO | RenkoThread | "
                "Paper summary | Trades=1 | RealizedPnL=50.00\n",
                encoding="utf-8",
            )

            parsed = master_file._parse_eod_pnl_by_day(path)

        # `trades` rides along so a restarted runner's empty summary cannot erase
        # a finished session; only pnl/mode reach the sheet.
        self.assertEqual(
            parsed["2026-07-16"]["Renko"], {"pnl": 100.0, "mode": "LIVE", "trades": 1}
        )
        self.assertEqual(
            parsed["2026-07-16"]["EMA"], {"pnl": -25.0, "mode": "MIXED", "trades": 2}
        )
        self.assertEqual(
            parsed["2026-07-15"]["Renko"], {"pnl": 50.0, "mode": "PAPER", "trades": 1}
        )

    def test_pnl_window_reaches_the_market_close(self):
        """2026-08-03: the window ended at 15:21 and shutdown ran late.

        Summaries normally land at 15:20, so the old cutoff left ONE MINUTE of
        margin. That day 53 of 54 lines fell outside it and were discarded; the
        only cell that reached the Sheet was the one strategy whose summary
        happened to be logged at 11:00. The end is now the market close.
        """
        self.assertEqual(master_file._PNL_LOG_WINDOW_END, (15, 30))
        # The exact times seen on 2026-08-03 must now be accepted...
        for stamp in ("2026-08-03 15:28:04,444", "2026-08-03 15:30:59,000"):
            self.assertTrue(master_file._asctime_in_pnl_window(stamp), stamp)
        # ...while an after-market run still cannot overwrite a real session.
        for stamp in ("2026-08-03 15:31:00,000", "2026-08-03 17:02:11,000",
                      "2026-08-03 09:14:59,000"):
            self.assertFalse(master_file._asctime_in_pnl_window(stamp), stamp)

    def test_discarded_summaries_for_today_are_reported(self):
        """The old failure was SILENT: a clean-looking run and a blank Sheet."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                # Inside the window -> parsed.
                "2026-08-03 15:20:00,000 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=100.00\n"
                # Today but too late -> dropped, and must be announced.
                "2026-08-03 15:44:00,000 | INFO | EMAThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=-25.00\n"
                # A different day outside the window must NOT be reported today.
                "2026-07-16 18:00:00,000 | INFO | GoldmineThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=5.00\n",
                encoding="utf-8",
            )
            with self.assertLogs(master_file.logger, level="WARNING") as captured:
                parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")

        self.assertEqual(parsed["2026-08-03"]["Renko"]["pnl"], 100.0)
        self.assertNotIn("EMA", parsed.get("2026-08-03", {}))
        warning = "\n".join(captured.output)
        self.assertIn("P&L SHEET", warning)
        self.assertIn("1 of today", warning)          # only today's line counted
        self.assertNotIn("2 of today", warning)

    def test_a_restarted_runner_cannot_erase_a_finished_session(self):
        """2026-08-03: the runner was restarted at ~15:29.

        Every worker in the fresh process logged "Trades=0 | RealizedPnL=0.00" as
        soon as it reached square-off -- seven minutes after the real figures.
        Under plain last-write-wins, widening the window to catch the real 15:28
        lines would have let those zeros overwrite a whole trading day, writing 27
        cells of 0.00. A later summary may only win if it saw at least as many
        trades.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 15:28:05,033 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=2 | RealizedPnL=3165.50\n"
                "2026-08-03 15:30:22,528 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=0 | RealizedPnL=0.00\n"
                # A strategy that genuinely did nothing all day still records 0.00.
                "2026-08-03 15:30:22,530 | INFO | MoneyMachineThread | "
                "Result summary | Mode=PAPER | Trades=0 | RealizedPnL=0.00\n",
                encoding="utf-8",
            )
            parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")

        self.assertEqual(parsed["2026-08-03"]["Renko"]["pnl"], 3165.50)
        self.assertEqual(parsed["2026-08-03"]["MoneyMachine"]["pnl"], 0.00)

    def test_a_later_summary_with_more_trades_still_wins(self):
        """Last-write-wins must survive for the ordinary re-entry case."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 11:00:00,000 | INFO | LongStrangleThread | "
                "Result summary | Mode=PAPER | Trades=4 | RealizedPnL=100.00\n"
                "2026-08-03 15:20:00,000 | INFO | LongStrangleThread | "
                "Result summary | Mode=PAPER | Trades=12 | RealizedPnL=-760.50\n",
                encoding="utf-8",
            )
            parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")

        self.assertEqual(parsed["2026-08-03"]["LongStrangle"]["pnl"], -760.50)

    def test_no_warning_when_every_summary_is_inside_the_window(self):
        """A normal day must stay quiet -- this warning has to mean something."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 15:20:00,000 | INFO | RenkoThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=100.00\n",
                encoding="utf-8",
            )
            with patch.object(master_file.logger, "warning") as warn:
                master_file._parse_eod_pnl_by_day(path, today_str="2026-08-03")
        warn.assert_not_called()

    def test_sheet_uses_mode_specific_labels_without_turning_pnl_into_text(self):
        values = [
            ["Strategy", "2026-07-16"],
            ["Renko Strategy [LIVE]", ""],
            ["EMA Strategy [MIXED]", ""],
            ["Renko Strategy", ""],
        ]
        pnl_by_day = {
            "2026-07-16": {
                "Renko": {"pnl": 100.0, "mode": "LIVE"},
                "EMA": {"pnl": -25.0, "mode": "MIXED"},
            }
        }

        updates, unmatched = master_file._compute_pnl_sheet_updates(
            values, pnl_by_day, "2026-07-16"
        )

        self.assertEqual(updates, [(1, 1, 100.0), (2, 1, -25.0)])
        self.assertEqual(unmatched, [])

    def test_cpr_ai_paper_live_and_mixed_results_reach_their_dedicated_rows(self):
        """Route CPR AI PAPER, LIVE, and MIXED totals to three distinct rows.

        The log text is synthetic, but it follows the real end-of-day summary
        format. Distinct row indices prove a broker-backed result cannot silently
        overwrite the paper strategy's historical series.
        """

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runner.log"
            path.write_text(
                "2026-08-03 15:20:00,000 | INFO | CPR AIThread | "
                "Result summary | Mode=PAPER | Trades=1 | RealizedPnL=10.00\n"
                "2026-08-04 15:20:00,000 | INFO | CPR AIThread | "
                "Result summary | Mode=LIVE | Trades=2 | RealizedPnL=20.00\n"
                "2026-08-05 15:20:00,000 | INFO | CPR AIThread | "
                "Result summary | Mode=MIXED | Trades=3 | RealizedPnL=30.00\n",
                encoding="utf-8",
            )
            parsed = master_file._parse_eod_pnl_by_day(path, today_str="2026-08-05")

        values = [
            ["Strategy", "2026-08-03", "2026-08-04", "2026-08-05"],
            ["CPR AI Agent Strategy", "", "", ""],
            ["CPR AI Agent Strategy [LIVE]", "", "", ""],
            ["CPR AI Agent Strategy [MIXED]", "", "", ""],
        ]
        updates, unmatched = master_file._compute_pnl_sheet_updates(
            values,
            parsed,
            "2026-08-05",
        )

        self.assertEqual(
            updates,
            [(1, 1, 10.0), (2, 2, 20.0), (3, 3, 30.0)],
        )
        self.assertEqual(unmatched, [])


class SheetEmptyUpdateDiagnosisTests(unittest.TestCase):
    """OPS-002: an empty Google Sheet update must say WHY when it is a fault.

    On 2026-09-01 the runner logged one bland INFO line, "nothing to write",
    and the day's P&L never reached the tracker. The new "September 2026" tab
    had been copied from August and still carried 2026-08-01..2026-08-30 as its
    date headers, so every day was skipped: today for the missing column, and
    August for the wrong month. Both `updates` and `unmatched` came back empty,
    because `unmatched` only tracks strategy ROW labels and the loop never
    reached the strategy inner loop -- so nothing warned, for a whole session.
    """

    HEADER_SEPT = ["", "2026-09-01", "2026-09-02"]
    HEADER_AUG = ["", "2026-08-01", "2026-08-02"]

    def _diagnose(self, values, pnl_by_day, today="2026-09-01", tab="September 2026"):
        if master_file is None:
            self.skipTest("master module unavailable")
        return master_file._diagnose_empty_sheet_update(values, pnl_by_day, today, tab)

    def test_month_boundary_tab_with_stale_date_headers_is_reported(self):
        """The 2026-09-01 incident itself: right tab, previous month's headers."""
        values = [self.HEADER_AUG, ["Renko Strategy", "", ""]]
        pnl = {"2026-09-01": {"Renko": 100.0, "CPR": -50.0}}

        message = self._diagnose(values, pnl)

        self.assertIsNotNone(message, "a stale-header tab must not fail silently")
        # It has to name the date, the tab, and the count, or the operator cannot
        # tell this from an ordinary quiet day.
        self.assertIn("2026-09-01", message)
        self.assertIn("September 2026", message)
        self.assertIn("2 strategy figures", message)
        self.assertIn("month-boundary trap", message)
        # And it must say the data is recoverable, so nobody re-keys it by hand.
        self.assertIn("backfills today automatically", message)

    def test_completely_empty_tab_is_reported(self):
        message = self._diagnose([], {"2026-09-01": {"Renko": 1.0}})
        self.assertIsNotNone(message)
        self.assertIn("EMPTY", message)

    def test_a_genuinely_quiet_day_stays_quiet(self):
        """The column exists and today has figures -> not this helper's business.

        Asserted so the warning cannot decay into noise on every normal run.
        """
        values = [self.HEADER_SEPT, ["Renko Strategy", "", ""]]
        self.assertIsNone(self._diagnose(values, {"2026-09-01": {"Renko": 1.0}}))

    def test_no_figures_for_today_at_all_is_not_a_fault(self):
        """A day the runner produced nothing for is quiet, not broken."""
        values = [self.HEADER_SEPT, ["Renko Strategy", "", ""]]
        self.assertIsNone(self._diagnose(values, {"2026-08-31": {"Renko": 1.0}}))


class TestTelegramRedaction(unittest.TestCase):
    """A Telegram message leaves this computer for good, so it must carry no credential."""

    def _send(self, event, response=None):
        """Handle one event with a fake HTTP call; return what would have been posted."""
        worker = master_file.TelegramMessageWorker(MagicMock(), MagicMock(), "123:BOT", "42")
        with patch.object(master_file.requests, "post") as post:
            post.return_value = response or MagicMock(status_code=200)
            worker._handle_event(event)
        return post.call_args.kwargs["json"]["text"]

    def test_a_credential_in_an_error_reason_is_removed_and_the_html_stays_valid(self):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJDQU5BUlkifQ.c2lnbmF0dXJl"
        text = self._send({
            "action": "EXIT_FAILED", "strategy": "Renko", "mode": "LIVE", "session": "2026-12-22",
            "reason": f"first exit of session: broker said {jwt} expired",
        })
        self.assertNotIn(jwt, text)
        # Escaped, because Telegram refuses a message containing an unknown <tag>.
        self.assertIn("first exit of session: broker said &lt;redacted&gt; expired", text)

    def test_an_ordinary_alert_is_sent_unchanged(self):
        event = {
            "action": "EXIT", "strategy": "Renko", "mode": "PAPER", "ts": "2026-12-22 15:15:00",
            "direction": "LONG", "reason": "TARGET", "quantity": 75, "lots": 1, "lot_size": 75, "pnl": 1234.5,
            "legs": [{"symbol": "NIFTY26D2224150CE", "side": "SELL", "entry_price": 112.55, "exit_price": 129.01}],
        }
        self.assertEqual(self._send(dict(event)), master_file.format_trade_message(event))

    def test_a_token_is_not_left_half_visible_when_the_reply_is_cut(self):
        """The reply is shortened to 300 characters; a token across that border must go too."""
        token = "123:" + "B" * 40
        reply = MagicMock(status_code=400, text="x" * 280 + token)
        worker = master_file.TelegramMessageWorker(MagicMock(), MagicMock(), token, "42")
        with (
            patch.object(master_file.requests, "post", return_value=reply),
            self.assertLogs(worker.log, level="WARNING") as captured,
        ):
            worker._send("hello")
        self.assertNotIn("BBBB", "".join(captured.output))


if __name__ == "__main__":
    # `python -m tests.<...>.<this module>` prints one line per test plus a summary.
    sys.exit(0 if _support._run_with_logging(sys.modules[__name__]) else 1)
