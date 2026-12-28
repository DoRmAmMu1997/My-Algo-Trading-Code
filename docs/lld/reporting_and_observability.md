# LLD — Reporting and observability

**Owns:** `TelegramMessageWorker`, `format_trade_message`, `_publish_eod_summary`,
`_parse_eod_pnl_by_day`, `_compute_pnl_sheet_updates`, `_update_pnl_google_sheet`,
`setup_logging` (master file)

---

## 1. Responsibility

Tell the operator what happened — during the session (Telegram), after it
(Google Sheet), and forensically (the log) — **without ever being able to affect
trading**.

The fourth surface, *where do I stand right now*, is the optional read-only
dashboard: [`monitoring_dashboard.md`](monitoring_dashboard.md). It follows the
same clause, more strictly — it is GET-only, loopback-only, and calls nothing
that can reach a broker or move a risk gate. Its header shows every open trade
and how many strategies trade real money, and the browser tab shows the day's
total, so both can be read without leaving another window.

Every design choice here follows from that last clause. Reporting is
best-effort, off the trading path, and a safe no-op when unconfigured.

---

## 2. Telegram alerts

```
 worker (any)                     queue.Queue                TelegramMessageWorker
 ────────────                     ───────────                ─────────────────────
 entry / exit  ──► event dict ──► put_nowait()  ──────────►  get() → format → POST
                                  (unbounded, non-blocking)      │
                                                                 └─ failure: log and continue
```

The queue is the whole point. Telegram latency or downtime can never block a
trading decision, because the worker thread never waits on the network — it
hands off a dict and returns to its loop.

Alerts carry the strategy, the exact option instrument(s), lot size, entry and
exit price, and P&L. Hedged spreads show both legs. `_format_inr` and
`_execution_mode_parts` / `_combined_execution_mode` keep the formatting
consistent, including the PAPER / LIVE / MIXED labelling.

Disabled (`TELEGRAM_ENABLED=false`, the default) it is a cheap no-op — the
worker is not started and events are dropped.

---

## 3. End-of-day P&L to Google Sheets

On a clean end of day, the runner writes each strategy's realised P&L into a
tracker sheet: one row per strategy, one column per calendar day.

```
 rotating log file (append mode)
        │
        ▼
 _parse_eod_pnl_by_day(log_path, today)     ← parses the RUN'S OWN LOG
        │                                     _asctime_in_pnl_window filters to
        │                                     the session; _normalize_pnl_strategy_name
        │                                     maps log labels to sheet rows
        ▼
 _compute_pnl_sheet_updates(values, pnl_by_day, today)
        │   ├─ overwrite today's cell
        │   └─ backfill BLANK earlier-this-month cells from the same log
        ▼
 gspread (OAuth user token) ──► the sheet
```

### 3.1 Why it parses a log instead of reading memory

Reading in-memory totals would be simpler and would also be wrong in the case
that matters: a session that ended messily. The append-mode log is the durable
record of what actually happened, so parsing it means a partial session still
reports honestly, and blank earlier-in-the-month cells can be backfilled without
re-running anything.

### 3.2 Row labelling

PAPER results use the existing row labels in column A (e.g. `Renko Strategy`).
LIVE and MIXED results use **separate** rows — `Renko Strategy [LIVE]`,
`Renko Strategy [MIXED]` — so real-money outcomes can never contaminate paper
history. Unmatched strategies are skipped with a warning rather than written to
a guessed row.

Auth is OAuth user-token via `gspread` (`GSHEET_OAUTH_CLIENT_FILE`,
`GSHEET_OAUTH_TOKEN_FILE`, both gitignored). Leave `GSHEET_ID` blank to disable —
a safe no-op that never disturbs shutdown.

---

## 4. Logging

`setup_logging()` returns the root logger with two things attached:

1. Console + append-mode file handlers.
2. **`protect_process_output()`** — see [`risk_and_safety.md`](risk_and_safety.md)
   §8. Every record is scrubbed, including lazy `%s` args and exception
   tracebacks, and so is the report Python prints when a thread crashes.

Conventions:

- Library code uses a module-level `logging.getLogger(__name__)`, **never
  `print()`**.
- Do not hand-redact new log calls; the root filter covers them.
- `*.log` is gitignored.

The log is load-bearing, not decorative: the EOD sheet is derived from it (§3),
so a change to a trade log line's format is a change to the P&L pipeline.

---

## 4a. Crash-durable session state

The Sheet write in §3 happens **once**, at the end of a clean session. A process
that dies before it writes nothing at all — and the trades-count guard cannot
help, because there is no summary to reject. On 2026-08-10 a machine hang cost a
whole morning's books plus thirteen open positions, all rebuilt by hand.

`dependencies/session_state.py` keeps a JSON file current *during* the session:

| What | When it is written | Why |
|---|---|---|
| Every trade event | Immediately, from `publish_trade_event` | Realized P&L is what a crash makes expensive to rebuild |
| Per-strategy rollup (`recorded_pnl` / `recorded_trades`) | With each `EXIT` event | Answers "what had banked" without re-summing the events |
| Open positions | Every `SESSION_STATE_SNAPSHOT_SECONDS` (30s) from the supervisor loop | Entry fill price, stop, target, quantity, contract ids and `last_mark_ltp` — everything a resume needs |
| `clean_shutdown: true` | After runner exposure is proven flat and local shutdown completes | Its **absence** is the crash signal for open-position recovery |
| `results_published: true` | Only after a real Google Sheet cell batch succeeds | Distinguishes local cleanup from external reporting success |

It is **two files**, split by how much their loss costs:

| File | Contents | Written by | fsync |
|---|---|---|---|
| `session_state.json` | session date, shutdown flags, `recorded_pnl` / `recorded_trades`, `trades[]` | trade events, clean shutdown, once at construction | **yes** |
| `session_state.marks.json` | live counters, `open_position` and `owned_positions`, each with `last_mark_ltp` | the 30 s supervisor snapshot | no |

The supervisor never touches the durable file. That is a safety property, not an
optimisation: `os.replace` is atomic for the *name* but not the *data*, so a
hard kill during an un-fsynced rewrite can publish a present-but-garbage file —
and if that file also held the trades, one torn snapshot would destroy the books.
The 2026-08-11 session measured 210 supervisor writes over the 250 ms threshold
(max 8.7 s) against 13 on trading threads, which is what forced the split.

`load_session_state` merges the pair back into one document, so every reader sees
the shape it always has. The merge is asymmetric on purpose: a corrupt **durable**
file means no recovery (`None`); a corrupt or missing **marks** file still
returns the P&L and simply offers no positions for resume.

Properties that make it trustworthy:

- **Atomic** — `.tmp` + `os.replace` for both files, plus `flush` + `fsync`
  before the replace on the durable one. A reader never sees a partial document.
- **Restart-safe** — an existing file is moved to a timestamped recovery archive
  before the replacement run writes anything. Compatible same-day trades and
  P&L totals seed the new session; old exposure never carries implicitly.
- **Never raises** — every entry point swallows and logs. Persistence failing is
  a reporting problem; the first failure logs loudly, then stays quiet.
- **Cache-only marks** — `_position_leg_marks` reads the shared LTP cache and
  never the broker, because it runs on the supervisor thread.
- **The whole local book, not just `worker.pos`** — three families keep their
  exposure elsewhere (the Delta-0.2 CE/PE spreads, the two long-strangle legs,
  the SL-Hunting BankNIFTY mirror), so a snapshot built from `worker.pos` alone
  simply omitted them and a mid-session crash lost them. Every worker now
  enumerates its open positions through `_owned_open_positions()`, and the
  marks file carries them as `owned_positions`, each record tagged with its
  `position_slot`. The key is **additive**: `open_position` keeps its exact
  prior shape because it is the only key resume reads, and resume can rebuild
  only a single-leg `PaperPosition`. A policy test fails the build if a worker
  overrides `_paper_positions_active` without also overriding the new hook.
- **Signed mark-to-market** — `_position_unrealized_pnl` takes its signs from
  `AtmSingleLegStrategyWorker._option_leg_pnl`, the same helper the exit path
  and the max-loss kill-switch use, and returns `None` rather than a guess when
  a leg has no cached mark or live exposure makes the quantity indeterminate.
  The arithmetic it replaced assumed every leg was BOUGHT, which wrote the
  wrong sign for a CPR-AI position that sold premium.
- **Observable liveness** — the supervisor logs a heartbeat every
  `SESSION_STATE_HEARTBEAT_SECONDS` (default 300) with workers alive, completed
  marks writes, marks age, open positions and trades recorded. MainThread is
  otherwise silent through a healthy session, which is why the 2026-08-12
  snapshot freeze (writes stopped at 12:30, trading continued to 15:10) left no
  evidence beyond a file mtime found hours later. `SessionStateStore.health()`
  supplies the numbers; `warn_if_marks_stalled()` raises one ERROR per stall
  episode once the marks age exceeds `MARKS_STALL_INTERVALS` × the interval.
- **Stale marks are never resumable** — `load_session_state` records
  `marks_age_seconds` from the two documents' timestamps, and
  `resumable_open_positions` refuses everything when that lag exceeds
  `MAX_RESUMABLE_MARKS_AGE_SECONDS` (300s) **or cannot be determined**. On
  2026-08-12 the marks described 11 positions where 23 were genuinely open;
  restoring them would have invented exposure that was closed and omitted
  exposure that was opened. Realized P&L is unaffected by this refusal.
- **Resume is opt-in and narrow** — `SESSION_STATE_RESUME_ENABLED` (default
  false), and a record is offered back only if it is from **today**, from an
  **unclean** shutdown, **paper**, and a single-leg `PaperPosition`. Live
  positions are never restored: the broker account is the authority there and
  the runner already reconciles against it. Everything refused is logged by name.

Same-day `recorded_pnl` / `recorded_trades` bookkeeping is always carried into
matching workers, in paper and live modes, so a restart cannot grant a fresh
daily max-loss budget. `SESSION_STATE_RESUME_ENABLED` controls only whether an
eligible open paper position is reconstructed.

See [ADR-0012](../adr/0012_crash_durable_session_state.md). The file is
gitignored — it holds live position and P&L detail.

---

## 5. Failure behaviour

| Failure | Effect on trading |
|---|---|
| Telegram down / token wrong | None. Logged, event dropped. |
| Google Sheet unreachable | None. Shutdown completes; the day can be backfilled on a later run. |
| Sheet row label unmatched | That strategy is skipped with a warning; nothing is written to a guessed row. |
| Log file unwritable | Console logging continues; the EOD sheet loses its source for that session. |
| Session state file unwritable | None. First failure logs loudly; trading continues without crash recovery for that session. |
| Session state durable write exceeds 250ms | Trading still waits for that `fsync` so the event is genuinely durable; a warning identifies local-disk latency for operator action. |
| Session state marks write exceeds 2s | Warned separately, and the message says so: this delays supervision, not a trading decision. |
| Session state marks file corrupt or missing | P&L is still recovered from the durable file; only open positions are lost, so nothing is offered for resume. |
| Snapshot loop stops writing marks | One ERROR per episode naming the age and last write; the heartbeat keeps reporting it. Trading and realized P&L are unaffected; open-position recovery is degraded and resume refuses. |
| Marks lag the durable file by >300s | No position is offered for resume, logged with the measured lag. An unknown lag is treated the same way — it fails closed. |
| Session state durable file corrupt on read | Ignored, logged; the run starts with no recovery rather than refusing to start. |

---

## 6. Testing

- `tests/test_nifty_multi_strategy_master.py` covers `format_trade_message`,
  the queue worker, `_parse_eod_pnl_by_day`, `_compute_pnl_sheet_updates` and
  the PAPER/LIVE/MIXED labelling.
- `tests/dependencies/test_secret_redaction.py` and `test_secret_redaction_gaps.py`
  cover the redaction layer.
- `tests/dependencies/test_session_state.py` covers the state module's own
  rules (atomicity, concurrency, resume eligibility); the runner's half — the
  `publish_trade_event` hook, snapshots and resume — is in
  `TestSessionStatePersistence` in the master suite.

Neither Telegram nor Google Sheets is contacted in tests.

---

## 7. Gaps

- **No metrics or health endpoint.** Observability is a log file plus Telegram.
  For a single-operator, single-session system that is proportionate; it would
  not be if the runner ever ran unattended.
- **P&L is derived from log parsing**, so log-line format is an implicit
  contract. If the runner ever grows a structured event store, this is the first
  thing that should move to it.
