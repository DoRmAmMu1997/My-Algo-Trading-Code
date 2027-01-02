# ADR-0024: BTST holds overnight, so it keeps its own book and the audit excuses it

**Status:** Accepted
**Date:** 2026-12-07
**Deciders:** repository owner

## Context

BTST (buy today, sell tomorrow) buys one weekly NIFTY option per side, keeps it
overnight and sells it at 09:25 the next trading day. The rules live in
`signal_generators/btst_option_buying/` and were backtested in PR #262. It is the
only worker that is *meant* to be holding something when the day ends. Three
things in the runner assume the opposite:

* **Crash-resume is for same-day paper only (ADR-0012).** It restores today's
  PAPER single-leg positions after an unclean shutdown. It never restores live
  positions, and it never restores yesterday's. That is deliberate, and BTST
  must not widen it for other strategies.
* **The account audit disarms live on any open position.** At startup the runner
  proves the account holds no NIFTY/BANKNIFTY position before it arms live
  (ADR-0023 explains why). A live BTST leg carried from yesterday is exactly such
  a position, so without a change live would stay disarmed for every strategy
  every morning.
* **Every worker flattens at the end of the day.** The 15:15 square-off, a
  Ctrl+C, a supervisor crash and a 30-second feed loss all close positions.
  For BTST, flattening is the opposite of the strategy.

## Decision

**Approach A: a `BTSTWorker` in the master, plus its own overnight book, plus an
exact-match excusal in the account audit.**

### 1. The worker

`BTSTWorker` (prefix `BTST_`) lives in `nifty_multi_strategy_master.py` and uses
the ordinary worker base, so it inherits the live double gate, the size
multiplier, the execution ledger, the order gate and the safety checks.

* **Opt-in:** it is built only when `BTST_ENABLED=true` (default `false`), the
  same pattern as `CPR_AI_ENABLED`. `BTST_VIRTUAL_TRADING` keeps the repository
  default (true) once it is built. It trades live only when
  `LIVE_TRADING_ENABLED` and `BTST_LIVE_TRADING` are both true.
* **Rules:** at 09:20 pick, per side, the weekly option nearest Rs 62.5 (accepted
  only inside Rs 50-75); arm a buy-stop at 1.5 times that price; on a fill set a
  stop 45% under the fill (the video's rule is 50%; see the amendment below); no target; each side trades at most once a day;
  anything open is sold at 09:25 the next trading day. On an expiry day the next
  week's expiry is used.
* **Live orders use the carry product.** The worker has an
  `order_product_type` attribute (`NORMAL`, label `NRML` at the broker). Every
  other worker keeps `INTRADAY`.
* **Stops are emulated.** The buy-stop and the stop are not resting broker
  orders. The worker watches the LTP and sends a market order.

### 2. The overnight book

`dependencies/overnight_book.py` is a pure module (no broker). The book file
(`BTST_BOOK_FILE`, default `dependencies/btst_overnight_book.json`) holds one
record per open BTST leg (side, mode PAPER or LIVE, broker symbol, security id,
expiry, strike, signed quantity, product, entry fill, entry session, stop, order
tag, broker) and a `day` record for the current session (sides already traded,
realised P&L, the part of it that came from carried legs).

* It is written after every fill and every confirmed exit, with the same
  temp-file, fsync, atomic-rename discipline as the session state. The shared
  writer is `dependencies/atomic_json.py`, lifted out of `session_state.py` so
  there is one implementation. The previous file is archived to a timestamped
  `.recovery` copy on the first write of a session.
* It fails closed. An unreadable file, a schema mismatch or an invalid value
  (a zero quantity, a duplicate leg id, a non-finite price) yields no legs and an
  `unreadable` note. The runner turns that into an ERROR and an alert. The file
  is not repaired or deleted: the first later save COPIES it to a durable
  `.recovery` archive, so its content is preserved for a human, and only then
  atomically replaces the active file -- the active book never goes missing,
  even if that write fails or the process dies mid-save. (A previous file
  that is readable but holds no legs and no day record is simply overwritten,
  so quiet days do not pile up archives.)
* **Paper legs go stale; live legs never do.** A paper leg older than the
  previous session is dropped (it is fictional). A live leg is real exposure and
  is never dropped for age.
* The end-of-day cleanup (`_remove_published_session_state`) never touches the
  book or its `.recovery` archives. Session state resume skips BTST entirely, so
  the two restore paths can never both restore a leg.

### 3. The audit excusal

`_declared_carried_legs` now has two sources: the groups file (ADR-0023, still
behind `LIVE_TOLERATE_DECLARED_CARRIED_LEGS`) and the book.

* **When it applies.** The book source is active only when BTST is armed live
  this session: `LIVE_TRADING_ENABLED`, `BTST_LIVE_TRADING` and
  `BTST_VIRTUAL_TRADING` on, and `_live_config_errors` clean for BTST. No extra
  switch is needed, because the runner wrote the legs itself and the match is
  exact.
* **What is excused.** Only LIVE legs whose recorded broker is `LIVE_BROKER`, as
  `(broker symbol, "NRML"): signed quantity`, through the same exact-match
  `tolerated_positions` mechanism ADR-0023 added. A broker row with the same
  symbol but a different quantity is not excused: that is a partial exit made
  elsewhere, and live stays disarmed. A contract that appears on two book legs is
  never excused.
* **BTST not live this session.** Nothing in the book is excused. Live stays
  disarmed for every strategy, and a `BTST_LEGS_UNMANAGED` alert names the live
  legs to exit by hand.
* **Reconciliation after the audit passes.** The runner reads the broker's
  positions. A book leg the broker no longer holds is removed with an alert
  ("closed outside the runner"; its P&L is unknown). The excusal is narrowed to
  the legs the broker still holds at the booked size. If the broker's reply
  cannot be trusted, everyone is disarmed.
* **`LIVE_PRODUCT_TYPE` must stay `INTRADAY`**, as in ADR-0023, so a carried NRML
  leg never merges with another strategy's intraday order.
* **Runner-flat check.** `_finalize_flat_session` accepts a ledger leg that the
  book carries (matched by the ledger's `exposure_id`), but only after the book
  write for that leg succeeded. Any other active state still blocks, as today.
* **The excusal follows the book all day.** After every successful book save
  while BTST is live, `store.overnight_declared_legs` is REPLACED with exactly
  the LIVE legs BTST manages and has just written (today's included), mirroring
  `carried_exposure_ids`. A failed save keeps only already-excused legs still
  held at the same size. So a leg bought today and carried tonight is excused,
  and a carried leg sold at 09:25 stops being excused at once. A book leg BTST
  could not put under management is not excused after that first save.
* **A freeze can still lift.** `_try_unfreeze_after_flat_reconciliation` ignores
  an active ledger leg whose `exposure_id` is a carried id AND whose entry is
  cleanly complete (fully open, no exit started); the account audit that follows
  must still excuse it at its exact size. Without this, one carried BTST leg
  would pin any other strategy's freeze until 09:25 the next day.

### 4. Carrying instead of flattening

An attribute only BTST sets ("carry on stop") changes four paths. Every other
worker flattens exactly as before.

* **15:15 square-off, Ctrl+C and a supervisor crash.** The worker writes the book,
  stops managing, and does not close its legs (today's or carried). The next
  start restores them and exits by the rules. A `BTST_CARRYING` notice lists the
  legs and their last marks.
* **Feed loss.** The 30-second unhealthy-feed rule blocks BTST's new entries but
  does not sell its legs. A live leg is held with no stop until the feed
  returns, and the worker publishes a `MARKET_DATA_HOLD_CARRIED` alert. A
  carried leg's 09:25 exit and expiry exit still run during the hold (R7).
  The "expiry exit" sells only a contract that has ALREADY expired (a missed
  day), at the first poll from 09:15. A leg that expires TODAY still trades
  until 15:30, so it takes the normal 09:25 exit, exactly as in the backtest.
* **Never a second night.** At a carry, a leg opened before today (its 09:25 or
  expiry exit was missed) is sold, not carried again (R7). If that sale is not
  confirmed, the carry is refused and the normal flatten-and-reconcile lifecycle
  takes over.

## Options rejected

* **B: a separate BTST process.** Two processes on one broker account. The
  master's audit would still see BTST's legs, the one-session-per-login rule
  breaks, and the shared order gate and poison flag would not be shared.
* **C: the operator declares each night's legs in the groups file.** No new
  excusal code, but a manual step every evening, and a typo either disarms live
  or excuses the wrong leg. It also needs the live runner to read what the
  operator typed instead of what it wrote.

## Operator decisions

* **Live-capable from the start**, under the usual double gate.
* **Carry, do not flatten**, on Ctrl+C, a supervisor crash, a stop and the 15:15
  square-off.
* **Feed loss blocks entries and holds legs** (alert `MARKET_DATA_HOLD_CARRIED`).
  Selling an overnight position at a blind price on a data blip is worse than
  waiting for the feed.
* **The last entry is before 15:15, with the rest of the roster** (a poll at
  15:15 refuses), not the backtest's 15:29. That keeps BTST inside the normal end
  of day and the Sheet parser's window. The cost was measured by re-running the
  backtest with both cutoffs:

  | Last entry | Trades | Net | Profit factor | Max drawdown |
  |---|---|---|---|---|
  | 15:15 | 901 | Rs 2,86,436 | 1.21 | Rs 68,712 |
  | 15:29 | 909 | Rs 2,78,721 | 1.20 | Rs 69,870 |

  The earlier cutoff was not worse on any of the four measures. (These runs used 0.1% STT.
  With the 0.15% in force since April 2026 both rows are about Rs 2,900 lower, and the
  comparison is unchanged.)
* **`BTST_MAX_LOSS` counts only legs opened today** (their realised plus open
  P&L). A carried leg follows its own stop and the 09:25 exit, so an overnight
  gap cannot cancel that morning's 09:20 scan.
* **The Sheet row label is `BTST Strategy`** (column A). Add `BTST Strategy [LIVE]` and
  `BTST Strategy [MIXED]` rows before going live. A carried leg's P&L lands on the row of
  the day it is sold, not the day it was bought.

## Controller rulings made while building it

* **R1.** BTST is built only when `BTST_ENABLED=true`; `BTST_VIRTUAL_TRADING`
  keeps the usual default of true. (The design said the virtual flag defaults to
  false; the `CPR_AI_ENABLED` pattern gives the same opt-in.)
* **R2.** The runner-flat check identifies a carried leg by the ledger's
  `exposure_id`, not the order tag. The id is the ledger's stable per-leg identity;
  the tag is per attempt.
* **R3.** The book loader does not check broker identity. The caller keeps only
  LIVE legs whose `broker` equals `LIVE_BROKER` before offering them for excusal.
* **R4.** No collision-guard exemption for BTST. The guard only blocks orders that
  open exposure, so BTST's own exits pass anyway. To avoid a re-entry on a
  contract it still carries, BTST does not arm a side whose selected contract it
  currently carries.
* **R5.** BTST's square-off stays 15:15 with the roster, and entries are allowed
  strictly before 15:15.
* **R6.** The day record may only tighten the budget. The P&L charged to today's
  `BTST_MAX_LOSS` is the lower of the figure computed without the restored day
  record and the figure computed with it, so a hand-edited record cannot widen
  the budget.
* **R7.** A feed outage must never carry a leg a second night or past expiry.
  While the feed is on hold, a carried leg's 09:25 and expiry exits still run
  (live: a market sell, which needs no price; paper: booked at the last known
  price, or the entry price with a warning). Only the price-based stop waits
  for the feed. And `_prepare_carry` never carries a leg opened before today: it
  sells it, and an unconfirmed sale refuses the carry. A bought option sold
  blind is judged better than an unmanaged second night.

## Consequences and known limits

* **Live BTST is allowed only on KOTAK, ZERODHA and MSTOCK.** The audit compares
  the product label the broker reports. Those three report `NRML`. Shoonya and
  Flattrade report `M` and Dhan reports `MARGIN`, which are not matched yet, so
  `_live_config_errors` forces BTST to paper there. Normalising the labels would
  also fix the same blind spot in ADR-0023. `LIVE_PRODUCT_TYPE` other than
  `INTRADAY`, or an unwritable `BTST_BOOK_FILE` directory, also forces BTST to
  paper.
* **Gap risk is real.** The stop and the buy-stop are market orders sent after the
  LTP crosses the trigger. A spike fills past it. Overnight the process may be
  down and nothing watches the stop; it is checked again from 09:15, so a gap
  down exits at the open, as in the backtest.
* **A restore failure freezes new live entries.** If a live leg the broker
  confirmed (and the audit excused) cannot be put under management at startup
  (the rebuild, subscription or adoption fails, or its slot is taken), the runner
  calls `freeze_entries`, logs an ERROR and publishes `BTST_LEGS_UNMANAGED`. Exits
  stay available. **The frozen legs have no stop and no 09:25 exit: close them by
  hand.** A dashboard promotion of BTST to live is refused while such legs exist.
* **Preserved legs stay in the book.** A LIVE leg recorded for a different broker,
  or one the worker could not verify, is kept in the file and is not managed. It
  stays there until the operator removes it by hand.
* **"Previous session" means the previous weekday.** The runner has no NSE holiday
  calendar, so after a holiday a PAPER carried leg may be dropped as stale. Live
  legs are never dropped for age.
* **A hand-deleted `day` record re-arms the sides.** The record is what stops a
  side trading twice after a restart. Removing it by hand lets a side that
  already traded today arm again. The record can only tighten the max-loss budget
  (R6); it can still be deleted.
* **The book is never cleaned up automatically.** The end-of-day cleanup leaves
  `dependencies/btst_overnight_book.json` and its `.recovery` archives alone. Both
  are gitignored.
* **Another worker's live entry on a BTST contract is refused** and falls back to
  paper, through ADR-0023's collision guard, because the book's symbols are added
  to the declared set. BTST itself has no exemption (R4).
* **The same audit path serves four decisions** (startup, a dashboard promotion,
  resume after a freeze, the shutdown warning). Because the excusal is refreshed
  on every book save, the shutdown advisory does not warn about the LIVE legs BTST
  manages and carries tonight, whether they were carried in or bought today. It
  still warns about a book leg BTST could not manage.
* **BTST switched off with live legs in the book.** With `BTST_ENABLED=false` or
  `BTST_VIRTUAL_TRADING=false`, no worker reads the book. `main()` then does a
  read-only load; if it holds LIVE legs for `LIVE_BROKER` (or cannot be read) it
  logs an ERROR and sends `BTST_LEGS_UNMANAGED` naming them. The book is never
  written or archived on that path.
* **Restarts around the scan fail safe.** A restart between 09:20 and 09:25 may
  re-arm a side that had not triggered yet, off a later reference premium (a
  side that already traded stays done through the day record). A restart after
  the scan window loses that day's still-armed buy-stops: BTST simply does not
  enter that day.
* **BTST alert actions.** `BTST_CARRYING` (legs carried tonight, with marks),
  `BTST_RESTORED` (morning restore outcome), `BTST_LEGS_UNMANAGED` (live legs no
  one manages: exit them by hand), `BTST_BOOK_SAVE_FAILED` (the book could not be
  written; a carry will sell instead) and `MARKET_DATA_HOLD_CARRIED` (feed lost;
  legs held without a stop). The first four bypass the trade books;
  `MARKET_DATA_HOLD_CARRIED` is published like the other feed-safety alerts and
  carries no P&L.

## Amendment (2026-12-11): live stop default 45%, not 50%

At the operator's direction the live default `BTST_STOP_PCT` is 0.45 (sell 45%
under the fill). The generator's own `BTSTConfig.stop_pct` default, and so the
published backtest, stays 0.50, the video's rule, the same way the live 15:15
last entry differs from the backtest's 15:29.

The evidence is a five-year sweep of the backtest (Nov 2021 to Nov 2026, 905
trades including 131 expiry-day trades, one lot of 65, 15:15 last entry, normal
costs and slippage) at stops of 10% to 90% and no stop:

* below about 35% the stop sells most trades on normal overnight noise and the
  strategy loses money (10%: -Rs 79k; 20%: about break-even);
* 40% to 65% is one flat plateau of Rs 2.8L to 3.3L, profit factor 1.20 to 1.25;
  45% is its top (Rs 3.30L, profit factor 1.25, max drawdown Rs 67k) against
  50% (Rs 2.77L, 1.20, Rs 69k);
* from about 70% the stop rarely fires and results slide towards no stop
  (Rs 2.62L, 1.18), with larger Monte Carlo drawdowns.

Neighbouring levels on the plateau differ by up to Rs 50k, mostly from a few
2024 trades, so the gain of 45% over 50% is partly noise; 45% was chosen as a
point inside the plateau rather than as a precise optimum. Every stop level
shows the same fade in 2025-26 (between -Rs 23k and +Rs 15k a year), so the stop
level does not restore the edge.

These figures used 0.1% STT. The rate has been 0.15% since April 2026, which takes about
Rs 2,900 off every stop level and changes neither their order nor this choice. The corrected
table is in the [backtest README](../../backtest_files/README.md#btst-buy-today-sell-tomorrow).
