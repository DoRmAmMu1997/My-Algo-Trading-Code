# Low-level design: the read-only monitoring dashboard

**Status:** implemented, opt-in, off by default (`DASHBOARD_ENABLED=false`).
**Decision records:** [`ADR-0016`](../adr/0016_read_only_loopback_monitoring_dashboard.md),
and [`ADR-0027`](../adr/0027_react_frontend_with_a_committed_build.md) for the page itself.

A browser page the runner serves itself, answering the one question the log
file, Telegram and the end-of-day Google Sheet do not: **where do I stand right
now?** Open positions with live marks, today's closed trades grouped by
strategy, per-strategy running P&L, and a candle chart of NIFTY or -- when
`DASHBOARD_BANKNIFTY_ENABLED` is on -- BankNIFTY.

## The safety contract

This runs inside a process that places real orders. Four properties hold, and
each has a test that fails if it stops holding.

| Property | How it is enforced |
|---|---|
| It cannot place, cancel or modify an order | `do_GET` is the only method implemented; every other verb answers `405 Allow: GET`. No route reaches a broker or a worker. |
| It cannot be reached from another machine | Binds `127.0.0.1`, and `DASHBOARD_BIND_HOST` is a **module constant with no `.env` knob**. A `Host` allowlist answers `403` to anything else (DNS-rebinding defence). |
| It cannot slow a trading decision | All work happens on one dedicated daemon thread; HTTP handler threads only hand out already-rendered bytes. Every read is an in-memory cache read or an attribute read. Assets are loaded once at start, so there is no per-request disk I/O. |
| It cannot move a risk gate | `market_data_health.snapshot()` is never called — it **mutates** the healthy-streak and unhealthy-since fields driving the 30 s liquidation clock. Neither are `_get_open_position_pnl()`, `_get_option_ltp()` or `_get_underlying_spot()`, which fall back to the broker on a cold cache. |

`tests/test_nifty_multi_strategy_master.py::TestDashboardCollector::test_building_a_document_never_reaches_the_broker_or_a_mutating_gate`
asserts the last two directly, with mocks.

## Components

```
trading threads ──publish_trade_event──► DashboardEventSink   (deque + own lock)
                                                  │
SharedMarketDataStore  ──cache-only reads─────────┤
worker objects         ──attribute reads──────────┤
                                                  ▼
                          DashboardBuilderThread  (1 daemon thread, 1 Hz)
                                                  │ one immutable JSON blob + ETag
                                                  ▼
                     ThreadingHTTPServer @127.0.0.1  ──►  browser polls /api/state
```

| Unit | File | Responsibility |
|---|---|---|
| Chart indicators | `dependencies/dashboard_indicators.py` | CPR from a truncated prior session, session VWAP, stochastic %K/%D, the forming higher-timeframe bucket, and the `/api/chart` document. Pure: pandas allowed, nothing else. The VWAP and stochastic helpers are INJECTED so the chart uses the strategies' own objects. |
| Pure shaping | `dependencies/dashboard_snapshot.py` | Pairs the event stream into closed trades and open-entry times; rolls up per-strategy and session totals; renders the document. No threads, no I/O, no clock, no `.env`. |
| Transport | `dependencies/dashboard_server.py` | Event sink, publisher, builder thread, HTTP server, asset whitelist. Reads **no** configuration of its own. |
| Collector | `nifty_multi_strategy_master.py` (after `_session_state_snapshots`) | The only code that reaches into live workers and the store. It lives in the master because a `dependencies/` module doing that would have to import the master back. |
| Page, source | `frontend/` | The React app and its tests. `src/live/` is the page, `src/live/chart/` the chart; see [the page](#the-page). |
| Page, built | `frontend/dist/` | `index.html`, `dashboard.css`, `dashboard.js` and the bundled packages' licences. Written by `npm run build`, committed, and never edited by hand. The `sandbox.*` files beside them belong to [the strategy sandbox](strategy_sandbox.md); the runner does not serve them. The header links to it, and that link is all the two pages share while running. |

A test asserts that neither `dependencies/` module imports `os` or reads an env
key, using the repo's own AST auditor (`check_env_config.env_keys_read_by`) so
it can never disagree with `algo.py check-env`.

## Where the data comes from

### Closed trades and open-position entry times

From the runner's own trade events, mirrored into `DashboardEventSink` by three
lines in `publish_trade_event`. Those lines sit **between** the session-state
write and the Telegram hand-off, with their own `try`/`except`, so a sink defect
can neither displace the durable write nor be skipped by the
`event_queue is None` early return. The sink is `None` unless the dashboard is
enabled, so with it off the choke point costs one attribute read.

Not read from `SessionStateStore` on a tick, for three reasons: `snapshot()`
serializes the whole document under the lock `record_trade_event` needs, it
disappears entirely when `SESSION_STATE_ENABLED=false`, and its
`trades_recorded` gate would freeze at the 5000-event cap. It **is** read once,
at startup, to seed the sink so a same-day restart still shows the carried-forward book.

### ENTRY → EXIT pairing

Three families publish several independent positions under **one** strategy
name, so pairing cannot be FIFO. The key is `(strategy, frozenset(leg symbols))`,
resolved down a ladder that records its own confidence:

| Rank | Rule | Why it is needed |
|---|---|---|
| `EXACT` | same strategy and same symbol set | Separates Delta-0.2's CE and PE spreads, and SL Hunting's NIFTY leg from its BankNIFTY mirror |
| `OVERLAP` | largest non-empty symbol intersection | A partial-leg close. Ranked **above** direction because SL Hunting's two legs share a direction but never a symbol |
| `DIRECTION` | oldest open entry with the same direction | Backstop for Delta-0.2 and the strangle, whose direction is `CE`/`PE` |
| `SOLE_OPEN` | the strategy has exactly one open entry | No ambiguity left |
| `UNPAIRED` | nothing matched | Entry time renders `—`, never a guess |

`EXIT_FAILED` **closes nothing.** The broker did not confirm, the runner keeps
retrying, and the position is still exposure — so it flags the matching entry
`EXIT FAILED — STILL OPEN` and emits a notice. The other five non-trade actions
(`INDETERMINATE_EXPOSURE`, `UNHEDGED_LEG_OPEN`, `UNHEDGED_LEG_CLOSED`,
`MARKET_DATA_AUTO_SQUARE_OFF`, `SHUTDOWN_DEGRADED`) become notices and never
touch pairing.

An unpaired EXIT is still a complete row: the exit event itself carries entry
price, exit price and realized P&L. Only the entry *time* is unknown.

The residue of unmatched entries is **not** the open book — it can hold ghosts
across a restart. The live worker read is always the sole authority on what is
open; the ledger only supplies times.

### Open positions and marks

Through `_owned_open_positions()`, so the Delta-0.2 spreads, the strangle legs
and the SL-Hunting mirror all appear (see
[`reporting_and_observability.md`](reporting_and_observability.md)). Marks come
from `store.get_ltp_by_secid`, which never calls the broker; a mark is "stale"
when the same read with `max_age_seconds=DASHBOARD_STALE_MARK_SECONDS` returns
nothing while the unbounded read returns a price.

### The instrument switch

NIFTY always; BankNIFTY when `DASHBOARD_BANKNIFTY_ENABLED` is on. The store's
OHLC pool is keyed `(instrument, timeframe)` with `instrument` keyword-only and
defaulting to the primary, so every worker's `store.get("1")` is untouched.
`SecondaryIndexPublisher` fetches BankNIFTY over REST in BOTH feed modes, on its
own cadence, strictly after the feed-health gate, in its own try/except. The
health gate reads `(PRIMARY_INSTRUMENT, "1")` hard-coded and must stay that way.
See [`ADR-0020`](../adr/0020_a_second_index_on_the_monitoring_chart.md).

Each instrument has its own chart cache, its own `/api/chart` publisher slot and
ETag, its own CPR ladder, and its own scroll-back -- so switching costs no
refetch of anything already loaded, for the same reason both timeframes ride in
one payload. The state document's `chart` block is keyed by instrument, and its
KEYS are what the page reads to dim the button for an instrument this run is not
publishing.

### The indicator menu

Eight indicators -- EMA, SMA, Bollinger and Supertrend as overlays; RSI, MACD,
ATR and ADX each in a pane of their own -- added from a menu with their own
parameters, several instances of one allowed, persisted per browser in
`prefs.indicators`.

They are computed in the BROWSER, in `frontend/src/live/chart/chart_indicators.js`,
because the history pages are rendered once at startup into immutable bytes: a
server-side indicator could only cover the live window and would vanish on
scroll-back. They are **chart-only**, like CPR, and no strategy reads them. The
second implementation is bounded by a drift test that compares every `compute`
with values from the strategies' own TA-Lib helpers, element by element, warm-up
included. See [`ADR-0020`](../adr/0020_a_second_index_on_the_monitoring_chart.md).

### Hand-drawn support and resistance

Horizontal lines (`createPriceLine`) and shaded zones (a `BaselineSeries` whose
base is a price, so the fill IS the band). Click to place, drag to move, edit to
an exact price in the panel's list, × to remove.

Persisted in `localStorage` under their OWN key, `algoDashboard.drawings.v1` —
not in `prefs`, whose version may be bumped — keyed per instrument and shared
across all three timeframes. The server never sees them: GET is the only method
it implements, which is the whole reason they live in the browser.

### Chart indicators and the 1m/5m/D toggle

Three overlays, and a toggle because several strategies derive 5-minute bars --
plus a Daily timeframe for the next-session macro read.

| Indicator | Source | Note |
|---|---|---|
| CPR | `dashboard_indicators.chart_cpr` (today) + `dashboard_history.cpr_segments` (every earlier day) | **Chart-only.** Prior session 09:15-15:15 inclusive -- high, low AND close -- against the strategies' full session. One band **per day**, spanning that day alone, from that day's predecessor. On the Daily timeframe the ladder is **monthly** instead. Thirteen levels in four toggle groups: `core` (pivot/BC/TC) and `pd` (PDH/PDL, the prior session's traded extremes) on by default, the two R/S ladders opt-in. All solid, matching VWAP. See [`ADR-0017`](../adr/0017_chart_only_cpr_on_a_truncated_prior_session.md). |
| VWAP | `regime_common.attach_session_vwap`, injected | The strategies' own object. Always an equal-weight proxy in live running -- the index feed carries no volume -- so it is labelled `VWAP*` with a footnote. |
| Stochastic %K/%D | `misc_strategy_common.stochastic`, injected | The same TA-Lib `STOCH` and the same `STOCHASTIC_*` periods the Stochastic Oscillator strategy trades on. Own pane, 80/20 guides. The **Daily** series carries its own, computed on daily candles -- the live payload's is a statement about one-minute bars. |

The helpers are reached with `load_module` under **bare** names, which returns
`sys.modules[name]` when already loaded -- so these are the very objects the
strategies use, not copies. A prefixed alias would create a second instance
that type-checks, runs, and diverges the moment anyone retunes a helper; a
test asserts identity against `sys.modules`.

Indicators are computed on **completed bars**; the forming candle carries no
indicator point. Cheaper, and truer to what the strategies evaluate.

Both timeframes ride in ONE `/api/chart` payload, so switching is instant from
data the browser already holds -- measured at zero network requests -- and the
transport keeps its single publisher slot and zero-argument builder.
`resample_ohlc_from_1m` is used unchanged for the completed 5-minute bars; the
forming bucket is aggregated separately and concatenated, so the resampler's
"completed buckets only" guarantee stays intact for the strategies that depend
on it.

Two things that look like details and are not:

- The 5-minute window is a **row** tail, not a time window. Anchored to
  "now minus 575 minutes" it reaches past midnight at 09:15 and excludes the
  entire prior session, leaving the pane near-empty every morning while the
  1-minute chart beside it shows yesterday's close.
- The 5-minute series is **de-duplicated** on append. The bulk rebuild can
  already hold the bucket the incremental path re-derives, and
  lightweight-charts requires strictly ascending times -- one repeat makes it
  silently drop bars, with nothing in the console to say why.

### Back-history

`dependencies/dashboard_history.py` reads the CSV `algo.py fetch-data` writes
and serves it as the chart's scroll-back. It is a module of its own because
`dashboard_indicators` is pure -- a test AST-asserts it never imports `os` --
and nothing that opens a file can live there.

It never touches the market-data store, a worker, the broker or the session
state. It reads one file. That is what lets the chart gain five years without
adding a single call to the trading path.

Measured on the real five-year download (459,152 bars, 28.8 MB, 1,226
sessions):

- **~45 MB of JSON**, so it is **paged**: 2,000 bars a page (~160 KB), page 0
  the NEWEST, because that is the order a browser wants them -- scroll left,
  ask for 0, then 1. A missing key IS the "nothing older" answer, so the
  endpoint needs no bounds arithmetic that could disagree with the store.
- **29.5 seconds** to read and render 277 pages, which is why it loads on a
  thread of its OWN. On the builder thread the live view would stop rebuilding
  for half a minute and the page would show its staleness banner.
- **~63 MB of RSS.** Real; the dashboard stays opt-in and off by default.

A missing or unreadable CSV is not an error: the chart shows the live session
alone, exactly as it did before history existed, and the log says how to
populate it.

The loader repeats the extractor's session and weekday checks rather than
trusting the file. A resumed download can leave one CSV cleaned by two rule
versions -- which is exactly what happened: 509 weekend rows survived in the
chunks fetched before the extractor learned the weekday rule.

History and the live window are spliced in the BROWSER, at draw time. History
is cut at the first live timestamp and the live copy wins, because it is the
one that keeps updating. Prepending never refits: `fitContent` exists for
timeframe switches, and firing it when a page arrives would yank the viewport
back to the whole series. Prepending N bars shifts every logical index by N,
so the range is moved by the same N.

### The chart

`store.get("1")` copies a ~2,200-row DataFrame, which is the wrong price for a
once-a-second "anything new?" question. `SharedMarketDataStore.peek_snapshot_meta`
answers it from three already-materialized attributes under the same lock,
mutating nothing:

- signature unchanged → **no copy at all**;
- signature changed, same `source_candle_ts` → copy, keep the last row only
  (the forming candle, ~120 bytes on the wire);
- `source_candle_ts` advanced → copy, re-serialize the tail, bump
  `series_version`, and the browser refetches `/api/chart` — about 375 times a
  session rather than 22,500.

Candle timestamps are naive IST wall-clock labelled **UTC** on purpose:
lightweight-charts renders every timestamp as UTC and has no timezone setting,
so this makes the axis read 09:15, 09:16 … Localizing to IST instead would draw
the session starting at 03:45. There is no volume histogram; the frame carries
no volume column and synthesising one would be a fabrication.

## Endpoints

| Route | Notes |
|---|---|
| `GET /` `/dashboard.css` `/dashboard.js` | Frozen whitelist, loaded into memory once at start |
| `GET /api/state` | The whole document; `ETag` + `If-None-Match` → `304`; `Cache-Control: no-store` |
| `GET /api/chart?inst=<NIFTY\|BANKNIFTY>` | One instrument's full candle array; fetched only when its `series_version` moves. One of **two** endpoints that read the request, so it validates rather than infers: `inst` from a frozen set, case-sensitive because the store's keys are the names as written; absent means the default instrument, so the bare URL still works; blank is refused |
| `GET /api/history?inst=<i>&tf=<1\|5\|D\|cpr>&page=<n>` | One page of back-history, or the CPR ladders. Validates rather than infers: `inst` and `tf` each from a frozen set, `page` a plain non-negative integer, blanks included (`keep_blank_values`, so `?page=` is refused rather than read as absent). Page keys are `"<instrument>:<tf>:<page>"`, so every instrument's pages share one dict without colliding. Past the start of history → `404`, which is how the browser learns to stop asking. No `ETag`: every response here is `no-store`, so a `304` would leave the browser with no body to draw |
| anything else | `404` |
| any non-GET | `405` + `Allow: GET` |

Every response carries `nosniff`, `Referrer-Policy: no-referrer`,
`X-Frame-Options: DENY` and a CSP of `default-src 'none'; script-src 'self';
style-src 'self' 'unsafe-inline'; connect-src 'self'`. There is never a CORS
header. Inline **styles** are allowed only because the bundled chart library
injects its own `<style>` element and a hash would have to be re-derived on
every upgrade; scripts and connections stay strict, which is where the risk is.

## Honesty rules

A number that cannot be derived truthfully renders as an em dash, never a zero.
The CSS styles a dash distinctly from a value for exactly that reason.

| Situation | Rendered |
|---|---|
| No cached LTP for a leg | Last price `—`, Open P&L `—` |
| A hedged pair with only one leg priced | Open P&L `—` — the unpriced leg is the one that offsets the other |
| `live_leg.exposure_indeterminate` | Open P&L `—` plus an `INDETERMINATE` flag; the *quantity* is unknown |
| A strategy with any unpriced position | its Open **and** Total `—`; Realized still shown |
| Session Open total | the sum of what could be priced, annotated `(N unpriced)`, in the header and in the browser tab |
| The numbers have stopped moving | a banner, and the browser tab says `Not updating` instead of a total |
| Unpaired closed trade | entry time `—` plus the pairing marker |

## Degraded states

| State | Behaviour |
|---|---|
| `SESSION_STATE_ENABLED=false` | Everything still works through the sink; the closed-trade pane notes it covers this process only |
| Pre-open | Empty tables that say so, "waiting for the first candle" |
| Cold LTP cache | Open rows show `—` for Last price and Open P&L; Realized still shown |
| Builder raised | The **last good** payload keeps serving; five identical polls in a row surface a "frozen" banner |
| Port already bound | `start_dashboard` returns `None`, the runner logs a warning and trades on |
| Runner exited | The page keeps the last data on screen behind a dimmed banner and retries every 5 s |

## Lifecycle

Started in `main()` between the session-state block and
`_start_and_supervise_runtime_threads` — after the virtual-trading filter and
live-mode decisions, and **before any worker thread starts**, so the sink is
attached before the first event can be published. Any exception detaches the
sink from every worker and continues.

Stopped **last**, after `_wait_for_shutdown_account_flat` → `_finalize_flat_session`
→ the Google Sheet write → `mark_clean_shutdown`, and immediately before
`stop_event.set()`. It never reads `stop_event`, so it stays visible through the
whole reconciliation — which is when an operator most wants to watch. Its
threads are daemons, so `DASHBOARD_SHUTDOWN_TIMEOUT_SECONDS` is a courtesy, not
something process exit depends on. A source-order test pins that sequence.

## Layout

The chart pane fills the viewport below the sticky header, TradingView-style;
the tables sit below the fold. So the header carries what must never need a
scroll: the day's totals, and a strip with every open trade, its P&L and its
warnings (`open_strip.jsx`). A click on one goes to the table. `#chart` is `flex: 1` inside a flex-column pane,
so the chart absorbs whatever the head and the provenance caption leave -- the
head wraps freely at narrow widths and nothing needs recalculating.

The one number CSS cannot know is the header's height, because `#header` wraps
(about 99px on a wide window, 229px on a phone-sized one). `header_bar.jsx` measures it and publishes
`--header-h`. It is re-measured **after every poll**, not left to a
`ResizeObserver` alone -- see the traps below.

## How it looks, and why

The page is glanced at from a second screen for six hours, so it is dark and quiet and
the exceptions stand out. The rules are at the top of `frontend/src/shared/dashboard.css`:

- **Each colour has one job.** Green and red are money, amber is something to check, blue is
  something to press. A colour used for anything else stops being noticed when it counts.
- **Real money is visible from across the room.** While any strategy is live, the header has a
  red edge and says how many: `LIVE: 1 of 29 strategies`.
- **Figures and titles are in Bahnschrift**, the DIN lettering of instrument panels. Its digits
  have one width, so columns line up. It comes with Windows, and it has to: the security headers
  let the page load no font. Elsewhere the next font in the list is used.
- **Words, not codes.** `EXIT_FAILED` is written "Exit failed", and "px" and "LTP" are spelled out.
- **A trade with several legs has a row for the whole and a row per leg.** Prices are only in the
  rows of the legs. The first leg's price in the top row read like the whole trade's.
- **"Per strategy" has a bar beside each total**, from the middle to the right for a gain and to the
  left for a loss, against the day's largest result. A strategy that has done nothing is dimmer.

## The page

A React app (`frontend/`). React draws everything except the chart, from the one document
`/api/state` returns.

| File in `frontend/src/live/` | What it does |
|---|---|
| `runner_poll.js` | The one polling loop: ETag, staleness, retry, hidden tab |
| `live_page.jsx`, `header_bar.jsx` and the table files beside them | The header, tables and notices |
| `open_strip.jsx`, `flags.jsx` | Every open trade in one line of the header, and the warnings of a trade |
| `tab_title.js` | The browser tab: today's total, or that the numbers are frozen |
| `live_toggle_api.js`, `live_toggle_dialog.jsx` | The opt-in toggle. The first file holds the page's only POST |
| `chart/chart_pane.jsx`, `chart_controls.jsx`, the menus | The controls, and the saved view and levels |
| `chart/chart_controller.js` | Owns the chart library: decides what to fetch and redraw |
| `chart/instrument_data.js` | What is loaded for ONE instrument; makes its own requests |
| `chart/chart_layers.js` | CPR levels, menu indicators and drawings over the candles |
| `chart/cpr_geometry.js`, `bar_merging.js`, `drawings.js`, `chart_indicators.js` | Plain calculations, with no page and no chart in them |

## Traps worth remembering

Each of these has a test in `frontend/tests/` unless it is about Python.

**A `ResizeObserver` that never fires leaves no trace.** In at least one
embedded browser the observer does not run at all -- not even the initial
callback the spec guarantees on `observe()`. Anything layout-critical hanging
off one needs a second, unconditional path: the chart's range fit and the
header-height measurement both retry from the once-a-second poll, which costs a
`getBoundingClientRect` and writes only on a change.

**A new CPR group must be added to the signature in `createCprLayer`**
(`chart_layers.js`). That memo skips the redraw when its signature is unchanged,
so a group left out of it sets its preference and then draws nothing -- the
checkbox appears to do nothing at all.

**`fitContent()` against a zero-width container silently does nothing** and
leaves a nonsense bar spacing behind, drawing every candle squeezed into a few
pixels. On a first paint, or in a tab that is still hidden, the container can
genuinely have no width. A `ResizeObserver` fits the range when layout gives
the element a size, with a per-render retry behind it.

**pandas 3 defaults to MICROSECOND datetime resolution.** The obvious
`astype("int64") // 10**9` for epoch seconds therefore yields values a
thousand times too small and draws the whole session in 1970. `bar_records`
integer-divides a `Timedelta` instead, which is resolution-independent, and a
test asserts it matches the master's `_bar_record` bar for bar.


`DashboardBuilderThread` keeps its stop flag in `_stop_event`, **not** `_stop`.
`threading.Thread` has a private `_stop()` *method* that CPython 3.12's
`join()` calls through `_wait_for_tstate_lock`, so shadowing it with an
`Event` makes every join raise `'Event' object is not callable`. Python 3.13
removed that call path, so the bug passed the local run *and* the 3.13 CI leg
while failing only on 3.12 — and `DashboardServer.stop()` would have failed
the same way in production on 3.12.

`test_the_builder_thread_shadows_nothing_that_threading_owns` guards it, and
deliberately unions the running interpreter's `dir(threading.Thread)` with the
names newer versions deleted: reflection alone is blind to this on exactly the
interpreter that is not failing.

**A scroll-back trigger that depends on a fit.** Loading the first history
page from a visible-range event looks natural and silently never fires: the
event only arrives once a FIT has landed, and `fitIfPending` refuses a
zero-width container -- a state the chart can sit in indefinitely, because the
`ResizeObserver` meant to catch the layout has been measured NOT firing in some
panes. The first page is fetched outright instead.

**A 404 has two meanings.** Past the start of history it means "nothing older";
before the server has finished building -- 29.5 seconds on the five-year file --
it means "not yet". Treating the second as the first disables scroll-back for
the whole session. It only counts as exhausted once a page has actually landed.

**A history page can add nothing.** If every bar in it falls inside the live
window the merge drops all of it: the chart does not grow, the viewport does
not move, and no range event arrives to ask for the next page -- scroll-back
just stops. Not reachable at the shipped sizes (2,000 against 375), but
`DASHBOARD_CHART_BARS` goes to 2,200. A page that adds nothing pulls the next.

**A flex item is never narrower than its content unless it is told so.** `.columns > *` has
`min-width: 0` for that reason. Without it one wide table made the whole page scroll sideways on
a narrow window, instead of scrolling inside its own pane.

**The build depends on line endings.** With Windows line endings in `index.html`, Vite writes a
stray character into the page, and CI calls the committed build out of date. `.gitattributes`
gives `frontend/` the same endings everywhere.

**CPR bands must be clipped to the bars loaded.** Every series shares one time
scale built from the UNION of their times, so handing over five years of bands
while a week of candles is loaded stretches the scale across five years of
empty chart.

**A whitespace point does NOT break a line series.** Lightweight-charts
(checked in 5.2.1 and 5.4.0) filters rows without a value in its data layer, so a `{ time }` with no `value`
never reaches the series: the stroke is one continuous path and the intended
gap never existed. The CPR levels therefore drew a diagonal from one day's
price to the next, longest across days the loaded candles cover but the ladder
has no band for. `LineType.WithSteps` is the mechanism that separates the days;
bands with no loaded candle are skipped, and every point sits on a real bar
time so the levels add no columns to the shared scale.

**The ladder is as fresh as the CSV; the candles are as fresh as the STORE.**
They are not the same thing, and the gap between them widens every day the
extractor is not run. The chart draws `INTRADAY_LOOKBACK_DAYS` of REST history
out of the store while the stored ladder stops at the CSV's last row, so by the
end of a week several sessions have candles and no band. Stepping alone then
drew the newest band's levels flat across all of them. Two halves to the fix,
and both are needed: the live payload carries `cpr_days` for the completed
sessions in the store (built by `dashboard_history.day_segments`, so there is
still one CPR implementation), and `cprRuns` cuts the levels into runs so a
level ends on the last bar its own band owns. Days no band can be computed for
show NO CPR -- the honest answer.

**A run break is by PERIOD, never by "any bar in between".** The store's copy
of a session can hold a bar the CSV's copy does not -- a 15:30 print, anything
before the open -- and the two ladders meet precisely there. Splitting on one
stray bar put a second set of price labels down the axis for a seam nobody can
see. `cprRuns` takes the grouping as an argument for that reason: the session
on the minute timeframes, the MONTH on Daily, where a per-day rule would split
every band into its own run.

**`lastValueVisible: false` does not remove a series' axis label.** The library
draws two axis views per series and gates the second on
`"" !== title || seriesLastValueMode === 0` -- `lastValueVisible` is nowhere in
that test. An older run with its `title` kept still printed "R1 (chart)" on the
axis with no number beside it. Clear BOTH.

**Verify a level by its SLOPE, not by column height.** The first check written
for the per-day bands sampled each CPR colour and asserted no column was more
than a pixel tall, to rule out a vertical connector. A shallow diagonal
satisfies that by construction, so it passed while the bug was on screen. Track
each coloured line left to right and sum its vertical travel instead: a level
that spans 450 columns should accumulate 0, and the broken build accumulated 43
to 66 pixels. Match the colour against the background BLEND rather than exactly,
too -- a sloped one-pixel line is anti-aliased across two rows and an exact
match sees neither of them. And pick colours the candles do not share: `#ef5f5f`
and `#35c46b` are R1/R2 and S1/S2 *and* the down and up candles.

**The memo cannot key on one pivot.** With hundreds of bands it has to key on
the set's extent and its newest pivot, or a new session, a newly loaded page
and a timeframe switch all look identical to it.

**The instrument belongs in that signature too.** Two indices' ladders can
agree on band count, extent and even a pivot while describing completely
different prices. The memo skips the redraw on an unchanged signature, so
without it one index's levels stay drawn over the other's candles -- the same
class of bug as a group pref left out, and just as silent.

**`historyExhausted` is PER INSTRUMENT, and has to be.** A 404 means "nothing
older" for the instrument that asked. The secondary's pages are built after the
primary's, so a shared flag would let the primary reaching the start of its
history switch off the secondary's scroll-back before it had served one page.
The 404-has-two-meanings trap, one level up.

**A reply must be filed under the instrument that was REQUESTED.** Each
instrument has its own `instrument_data.js` object that makes its own requests,
so there is nothing to mix up. The operator can switch instrument while a request is in the air,
and a reply filed under whichever instrument happens to be on screen when it
lands draws one index's data on the other's chart.

**Switching to an instrument with no payload clears every series.** Leaving the
outgoing candles on screen under the new instrument's name would be the chart
stating something untrue, which is the one thing this dashboard does not do.

**The feed-health gate must never become instrument-aware.**
`record_market_data_refresh` reads `(PRIMARY_INSTRUMENT, "1")` hard-coded. It
drives the 30-second liquidation clock, and a secondary instrument on a
60-second cadence is routinely staler than the primary -- so letting it in would
mean an ordinary BankNIFTY REST hiccup could pull a real auto-square-off
forward. `test_the_health_gate_reads_the_primary_frame_alone` compares two
independent stores, one with a two-year-old secondary frame and one with none,
and requires the health snapshots to be identical in full. Two stores rather
than two refreshes of one: the healthy streak counts refreshes, and would
differ for a reason that has nothing to do with the instrument.

**A hand-rolled indicator is a different indicator.** TA-Lib seeds an EMA
with the SMA of its first `period` values, not the first value; it starts
MACD's FAST ema at `slow - 1` rather than `fast - 1`, seeded on the values
ending there; and its ADX accumulates sums over `period - 1` before smoothing
rather than reusing the ATR's Wilder seed. Each of those was measurably wrong
in the obvious implementation -- 1.6 index points on MACD's first published
bar, and an ADX gap of `sum/period²` that never decays. The drift test is what
found them, and when it fails the fix is to match TA-Lib, never to loosen the
tolerance.

**Indicator series are built from the DRAW path, not from boot.** The chart is
made on the first draw, so at startup there is nothing to hang a series on:
building there alone left a page reloaded with four saved indicators drawing
only the two overlays, with the menu's count badge cheerfully reading 4. The
indicator layer's `draw` compares a signature of the active set, so boot, an add,
a removal and an instrument switch all converge on one path.

**Pane heights belong to the operator after the first draw.** Setting the
stochastic pane's height on every redraw would snap a pane the operator had
dragged back to its default once a minute. It is set when the pane is made and
when its checkbox changes, and never otherwise.

**The forming candle must not be older than the last one drawn.** The library
throws, and it happens whenever the candles were fetched a moment after the
state document was built. On the Daily chart the forming minute is folded into
today's candle; handing it over as it is adds a stray candle beside it.

**Panes are rebuilt, not patched.** The library re-indexes panes when one is
removed, so removing an indicator from the middle of the stack rebuilds the
whole set rather than trying to keep hold of indices. Removal walks from the
highest index DOWN for the same reason.

**A zone must be anchored to LOADED bar times.** `zoneSpan` takes the first
and last merged bar. Every series shares one time scale built from the union of
their times, so a zone anchored to a constructed timestamp -- "now", the
session open -- stretches that scale across empty chart. The same trap as
handing over five years of CPR bands while a week of candles is loaded.

**The chart's pan must be switched off while a level is dragged.** Otherwise
the same pointer drags the chart underneath and the level appears to stick
where it was. `mousedown` binds to the container so a drag can only start over
the chart; `mousemove` and `mouseup` bind to the WINDOW, so a pointer that
leaves the chart mid-drag still finishes the drag rather than leaving the level
glued to the cursor.

**React's `onChange` fires on every keystroke.** The "2" on the way to "22600"
would move a level to 2 and rescale the pane, so the drawing list uses the
browser's own `change` event (`FinishedInput`).

**A click that removes a row must still count as inside the menu.** The row is
gone by the time a listener on the page looks at it, so the click-away listener
runs in the capture phase, before the row's own handler.

**Assets are read into memory at startup.** Rebuilding the page does nothing to
a running server; restart it, or spend a while debugging code that is not the
code being served.

## Third-party code

React, React DOM and TradingView's Lightweight Charts (Apache-2.0) are inside
`dashboard.js`, at the exact versions `frontend/package-lock.json` records. Their
licences are in `third_party_licenses.md` beside it. The chart library's
attribution logo is left enabled and the page carries a footer credit; a test
checks both.

## Configuration

Nine keys, all read in the master and clamped at read time so a typo in a
monitoring knob cannot stop a session starting. See
[`configuration.md`](configuration.md) and `dependencies/env.example`. There is
deliberately no host key.

## Tests

| Suite | Covers |
|---|---|
| `tests/dependencies/test_dashboard_snapshot.py` | Every pairing confidence, the Delta-0.2 / SL-Hunting-mirror / re-entry shapes, `EXIT_FAILED` not closing, malformed events, the honesty rules, NaN rejection |
| `tests/dependencies/test_dashboard_server.py` | Real loopback socket: 200/304/403/404/405, security headers, no CORS, empty stderr, root logger untouched, bind-in-use, no config read; plus the `inst` parameter on both endpoints, the per-instrument chart ETag, and one instrument running out of history not exhausting the other |
| `tests/dependencies/test_frontend_policy.py` | The boundary between page and runner: one POST in one file, no address but the runner's own, every built file served, nothing the security headers would block, exact package pins |
| `frontend/tests/live/` | The page itself, with Vitest and React Testing Library: polling, tables, the honesty rules, menus, drawings, the toggle dialog |
| `frontend/tests/live/chart/` | The chart: which series are drawn and when, scroll-back, two instruments, dragging, and every calculation module |
| `tests/dependencies/test_dashboard_indicator_fixture.py` | Half of the indicator drift guard: the committed TA-Lib reference values are what the strategies' helpers compute today. The other half, `chart_indicators.test.js`, compares the page's indicators with them |
| `tests/dependencies/test_dashboard_indicators.py` | CPR truncation and every degenerate session shape; **the equality test that pins the CPR algebra against `_add_daily_cpr`**; VWAP and stochastic equality with the strategies' helpers; the forming bucket; and every fixture rendered through `render_document_bytes` |
| `tests/test_nifty_multi_strategy_master.py` | The collector, the chart cache, the sink wiring in `publish_trade_event`, the "never reaches the broker or a mutating gate" assertion, the recompute-cadence guards, and fail-soft when an indicator raises. `TestSecondaryInstrumentFeed` covers the instrument dimension: the two frames not overwriting each other, a worker still getting NIFTY without asking, **the health gate reading the primary alone**, the publisher's cadence and fail-soft, `validate_ohlc_frame` not relaxed, and the secondary being absent until its knob is on |

`dependencies/dashboard_snapshot.py` and `dependencies/dashboard_indicators.py`
each carry a 90 % coverage budget in `scripts/check_coverage_thresholds.py`
(the latter measures 98.9 %). `dashboard_server.py` deliberately does
not: socket-bound code has branches that cannot honestly be covered, and a
budget you cannot meet is worse than none.
