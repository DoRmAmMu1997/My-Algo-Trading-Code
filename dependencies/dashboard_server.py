"""Loopback transport for the monitoring dashboard.

This module owns everything between "the runner knows its state" and "a
browser tab on this machine shows it": a bounded in-memory mirror of the trade
events, one background thread that rebuilds the page's data on a fixed
cadence, and a tiny stdlib HTTP server that hands the result out.

**It is read-only by construction, with ONE opt-in exception (ADR-0021).**
`do_GET` is the only request method implemented unless the runner passes a
`LiveToggleRoute`; every other verb answers 405. With the route passed, exactly
one POST is served -- `/api/live-mode`, the per-strategy live/paper toggle --
and even that only VALIDATES a request and hands it to a callable that queues
it. No route reaches a broker or a worker from an HTTP thread, and there is no
code path from this module to placing, cancelling or modifying an order.

**It binds 127.0.0.1 and nothing else.** `DASHBOARD_BIND_HOST` is a module
constant rather than a setting on purpose: there is no value anybody can put in
`.env` that makes this reachable from another machine. Exposing it on a network
should require a reviewed code change plus an access token, not an edit to a
config file at 09:10 on a trading morning.

**It must never slow trading down.** Every read it performs is either a
pure in-memory cache read or an attribute read; the assets are loaded once at
start so there is no per-request disk I/O; and the HTTP threads only ever hand
out an already-built immutable blob, so no request can reach a worker object.

Why stdlib rather than Flask/FastAPI: this runs inside a live-money process on
an old machine. `http.server` adds no dependency, no import-time surprises and
no framework thread pool, and one browser polling once a second does not need
anything more.

Configuration note: this module reads NO environment variables. Every knob is
read in the master through its `_env_*` helpers and passed in, because that is
the only place `check_env_config` audits against `env.example`.
"""

from __future__ import annotations

import json
import logging
import secrets
import socket
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

#: Loopback only. Deliberately NOT configurable -- see the module docstring.
DASHBOARD_BIND_HOST = "127.0.0.1"

#: Series `/api/history` will answer for: the three timeframes, plus the CPR
#: ladders, which are the same kind of thing -- static chart data, rendered once
#: and handed out as bytes.
#:
#: A frozen set rather than "whatever the store happens to hold": this is the
#: ONLY endpoint that takes input from the request, so what it accepts is
#: written down rather than inferred from state that could change.
HISTORY_SERIES = frozenset({"1", "5", "D", "cpr"})

#: Instruments `/api/chart` and `/api/history` will answer for. Frozen for the
#: same reason `HISTORY_SERIES` is: these endpoints read the request, so what
#: they accept is written down here rather than inferred from whichever
#: instruments the runner happens to have published. An instrument that is
#: allowed but was never published answers the ordinary "nothing here" -- 503 on
#: the chart, 404 on a history page -- not a different error.
CHART_INSTRUMENTS = frozenset({"NIFTY", "BANKNIFTY"})

#: The instrument assumed when a request does not name one. Keeps a bare
#: `/api/chart` answering exactly what it answered before a second index existed.
DEFAULT_INSTRUMENT = "NIFTY"

#: Where the page's own files live. Read into memory once at start.
ASSETS_DIR = Path(__file__).resolve().parent / "dashboard_assets"

#: The complete set of servable URLs. A frozen whitelist rather than a path
#: join under a root directory: with no path arithmetic anywhere, directory
#: traversal is not merely blocked, it is unrepresentable.
ASSET_ROUTES: Mapping[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
    "/dashboard_indicators.js": (
        "dashboard_indicators.js",
        "text/javascript; charset=utf-8",
    ),
    # The live/paper toggle's click handler (ADR-0021). Always served; it draws
    # nothing unless GET /api/live-mode says the runner switched the toggle on.
    "/dashboard_live_toggle.js": (
        "dashboard_live_toggle.js",
        "text/javascript; charset=utf-8",
    ),
    "/vendor/lightweight-charts.standalone.production.js": (
        "vendor/lightweight-charts.standalone.production.js",
        "text/javascript; charset=utf-8",
    ),
}

#: Sent on every response. `default-src 'none'` plus `script-src 'self'` means
#: the page cannot pull anything from the internet even if a future edit tries
#: to, which is the property that makes vendoring the chart library worthwhile.
SECURITY_HEADERS: Mapping[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    # `style-src` allows inline styles because the vendored charting library
    # injects its own <style> element for canvas layout; a hash would have to
    # be re-derived on every library upgrade. Everything that matters stays
    # strict -- `script-src 'self'` means no remote or inline JavaScript can
    # run, and `connect-src 'self'` means the page can only talk to this
    # server. There is no `form-action` target and no framing.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'"
    ),
}

_JSON_CONTENT_TYPE = "application/json; charset=utf-8"

#: The one write path's URL (ADR-0021). GET on it tells the page whether the
#: toggle is on and, if so, hands out the per-process token.
LIVE_TOGGLE_PATH = "/api/live-mode"

#: Refused before the body is read. `live_mode_control` re-checks its own cap.
_MAX_TOGGLE_BODY_BYTES = 1024


@dataclass(frozen=True)
class LiveToggleRoute:
    """What the runner hands the server to switch on the live/paper toggle.

    Injected rather than imported, so this module keeps importing nothing from
    its siblings:

    * ``parse`` is ``live_mode_control.parse_toggle_request``: body, strategies
      and token in; a request object, or a refusal string, out.
    * ``submit`` must only QUEUE the parsed request and return at once -- True
      if queued, False if the queue was full. It runs on an HTTP thread, so it
      must never log in to a broker or touch a worker.
    * ``strategies`` is the frozen set of names a request may name.
    """

    parse: Callable[..., object]
    submit: Callable[[Any], bool]
    strategies: frozenset[str]


# ---------------------------------------------------------------------------
# Trade-event mirror
# ---------------------------------------------------------------------------
class DashboardEventSink:
    """A bounded, in-memory copy of the trade events, for reporting only.

    Why a second sink at all, when `SessionStateStore` already records every
    event: reading that store back means `json.loads(json.dumps(state))` while
    holding the very lock `record_trade_event` needs, so a once-a-second poll
    would contend with a trading thread on the exit path. This sink is an
    `append` to a deque under a lock nobody else touches, and it keeps working
    when session state is switched off.

    `record` is called from `publish_trade_event`, i.e. from trading threads,
    so it does the least possible work: one shallow copy and one append.
    """

    def __init__(self, maxlen: int = 2000) -> None:
        """Start empty; once ``maxlen`` events are held, the oldest are dropped."""
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, int(maxlen)))
        self._lock = threading.Lock()

    def record(self, event: Mapping[str, Any]) -> None:
        """Mirror one trade event. Called on a trading thread; keep it cheap."""

        with self._lock:
            self._events.append(dict(event))

    def seed(self, events: Iterable[Mapping[str, Any]]) -> None:
        """Preload events carried over from an earlier run of the same day.

        Called exactly once, at startup, from the session-state document. That
        is the only time this process reads that store, so a same-day restart
        still shows the whole day's closed trades without ever putting a
        `snapshot()` call on a repeating timer.
        """

        with self._lock:
            for event in events:
                if isinstance(event, Mapping):
                    self._events.append(dict(event))

    def events(self) -> list[dict[str, Any]]:
        """A point-in-time copy, oldest first."""

        with self._lock:
            return list(self._events)


# ---------------------------------------------------------------------------
# Publishing
# ---------------------------------------------------------------------------
class DashboardPublisher:
    """Holds the one rendered payload every HTTP thread serves.

    The whole concurrency story of this dashboard is here: exactly one thread
    ever builds a document, and request threads only swap out a reference to
    finished bytes. No handler thread touches a worker, a position or the
    market-data store, so no number of open browser tabs can add load to the
    trading path.
    """

    def __init__(self) -> None:
        """Start with nothing to serve; the page says "starting up" until the first build."""
        self._payload: bytes = b""
        self._etag: str = ""
        self._generated_at: str = ""
        # The candle array is published separately and refreshed only when a
        # new minute closes, so the once-a-second poll carries the forming
        # candle alone (~120 bytes) instead of the whole session's history.
        #
        # One slot per instrument: they are built from independent caches and
        # move at independent cadences, so a shared slot would have each
        # instrument's publish discard the other's.
        self._chart_payloads: dict[str, tuple[bytes, str]] = {}
        # Years of history, already cut into pages and rendered ONCE at startup.
        # Immutable for the life of the process, so request threads only ever
        # read it -- the same "hand out finished bytes" contract as the other
        # two slots, just filled once instead of every cycle.
        self._history: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def publish(self, payload: bytes, etag: str, generated_at: str = "") -> None:
        """Swap in the newest page data. Its ETag lets a browser skip data it already has."""
        with self._lock:
            self._payload = payload
            self._etag = etag
            self._generated_at = generated_at

    def current(self) -> tuple[bytes, str]:
        """Return the newest page data and its ETag (both empty before the first build)."""
        with self._lock:
            return self._payload, self._etag

    def publish_chart(
        self, payload: bytes, etag: str, instrument: str = DEFAULT_INSTRUMENT
    ) -> None:
        """Swap in the newest candles of one instrument, leaving the others alone."""
        with self._lock:
            self._chart_payloads[str(instrument)] = (payload, etag)

    def current_chart(
        self, instrument: str = DEFAULT_INSTRUMENT
    ) -> tuple[bytes, str]:
        """One instrument's candle payload, or empty bytes when it has none yet."""

        with self._lock:
            return self._chart_payloads.get(str(instrument), (b"", ""))

    def publish_history(self, pages: Mapping[str, bytes]) -> None:
        """Install the rendered history pages. Called once, from the builder."""

        with self._lock:
            self._history = dict(pages)

    def current_history(self, key: str) -> bytes:
        """One rendered page, or empty bytes when there is no such page."""

        with self._lock:
            return self._history.get(key, b"")

    @property
    def generated_at(self) -> str:
        """When the data on screen was built, or "" before the first build."""
        with self._lock:
            return self._generated_at


class DashboardBuilderThread(threading.Thread):
    """Rebuilds the page's data on a fixed cadence, and never dies trying.

    A build that raises keeps the LAST GOOD payload on screen and logs once;
    the page's `generated_at` visibly stops advancing, which tells the operator
    the numbers are frozen without blanking the screen mid-session. Silently
    serving stale data would be worse than either.
    """

    #: After the first failure, log at DEBUG rather than repeating an
    #: exception every second into the file the EOD Sheet parse reads.
    def __init__(
        self,
        *,
        builder: Callable[[], Mapping[str, Any]],
        renderer: Callable[[Mapping[str, Any]], bytes],
        publisher: DashboardPublisher,
        refresh_seconds: float,
        log: logging.Logger,
        chart_builder: Callable[[str], Mapping[str, Any]] | None = None,
        history_builder: Callable[[], Mapping[str, bytes]] | None = None,
    ) -> None:
        """Take the functions that build and render the data, and prepare the thread.

        ``chart_builder`` and ``history_builder`` are optional: without them the page simply has no
        live chart or no scroll-back. The thread is a daemon, so it can never keep the runner alive.
        """
        super().__init__(name="DashboardBuilder", daemon=True)
        self._builder = builder
        self._renderer = renderer
        self._publisher = publisher
        self._chart_builder = chart_builder
        self._history_builder = history_builder
        self._refresh_seconds = max(0.05, float(refresh_seconds))
        self._log = log
        # NOT `_stop`: `threading.Thread` has a private `_stop()` METHOD that
        # CPython 3.12's `join()` calls through `_wait_for_tstate_lock`.
        # Shadowing it with an Event makes every `join()` raise
        # "'Event' object is not callable" -- so `stop()` would fail on 3.12
        # while passing on 3.13, which no longer takes that path.
        self._stop_event = threading.Event()
        self._failure_logged = False
        self._version = 0
        # One remembered version per instrument: they move independently, so a
        # single scalar would have each instrument's new minute cancel the other's.
        self._chart_versions: dict[str, object] = {}

    def stop(self) -> None:
        """Ask the thread to end; it wakes from its wait at once."""
        self._stop_event.set()

    def build_once(self) -> bool:
        """One build/render/publish cycle. Returns False if it failed."""

        try:
            self._version += 1
            document = dict(self._builder())
            document.setdefault("version", self._version)
            payload = self._renderer(document)
            self._publisher.publish(
                payload,
                etag=f'W/"{self._version}"',
                generated_at=str(document.get("generated_at", "")),
            )
            self._publish_chart_if_new(document)
            self._failure_logged = False
            return True
        except Exception:  # noqa: BLE001 - a monitor must never stop a session
            if not self._failure_logged:
                self._failure_logged = True
                self._log.exception(
                    "Monitoring dashboard could not rebuild its view; the last good "
                    "page stays on screen and trading is unaffected."
                )
            else:
                self._log.debug("Monitoring dashboard rebuild failed again.", exc_info=True)
            return False

    def _publish_chart_if_new(self, document: Mapping[str, Any]) -> None:
        """Re-render each instrument's candle array when its minute closes.

        About 375 times a session per instrument rather than 22,500. The version
        in the state document is what tells the browser to refetch, so
        publishing here and stamping the same version keeps the two endpoints in
        step.

        `document["chart"]` is keyed by instrument. Each is checked against its
        OWN remembered version, so the instrument nobody is watching costs
        nothing and a quiet secondary feed never re-renders the primary.
        """

        if self._chart_builder is None:
            return
        charts = document.get("chart")
        if not isinstance(charts, Mapping):
            return
        for instrument, block in charts.items():
            version = block.get("series_version") if isinstance(block, Mapping) else None
            if version is None or version == self._chart_versions.get(instrument):
                continue
            series = self._chart_builder(instrument)
            self._publisher.publish_chart(
                self._renderer(series),
                etag=f'W/"chart-{instrument}-{version}"',
                instrument=instrument,
            )
            self._chart_versions[instrument] = version

    def _start_history_load(self) -> None:
        """Load the chart's back-history on a thread of its OWN.

        Measured on the real five-year file: 29.5 seconds to read ~30 MB of CSV
        and cut it into 277 pages. Running that between two build cycles would
        stop the live view rebuilding for half a minute -- long enough for the
        page to decide the runner had stopped and show the staleness banner.
        The builder keeps its one-second cadence and history arrives when it
        arrives.
        """

        if self._history_builder is None:
            return
        threading.Thread(
            target=self._load_history_once, name="DashboardHistory", daemon=True
        ).start()

    def _load_history_once(self) -> None:
        """Read and render years of candles. Never on the trading path.

        Deliberately not in `main()` either: the runner starts trading while
        this happens, and a failure costs the scroll-back rather than the
        session.
        """

        if self._history_builder is None:
            return
        try:
            pages = self._history_builder()
        except Exception:  # noqa: BLE001 - history is a luxury, trading is not
            self._log.exception(
                "Monitoring dashboard could not load chart history; the chart "
                "shows the live session only."
            )
            return
        self._publisher.publish_history(pages)
        self._log.info("Monitoring dashboard chart history ready (%d pages).", len(pages))

    def run(self) -> None:
        """Rebuild the page's data on a fixed beat until asked to stop."""
        # Build immediately so the first page load is never empty, then settle
        # into the cadence. `Event.wait` rather than `sleep` so a stop request
        # is honoured at once instead of after a full interval.
        self.build_once()
        # After the first payload, never before it: the live view is what the
        # operator needs on screen, and history can arrive later.
        self._start_history_load()
        while not self._stop_event.wait(self._refresh_seconds):
            self.build_once()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class _LoopbackHTTPServer(ThreadingHTTPServer):
    """A loopback-only threading server that cannot outlive the process.

    `allow_reuse_address = False` is the interesting one: if a previous runner
    is still holding the port, this bind FAILS and the caller logs and trades
    on without a dashboard. Silently sharing a port with an older process --
    and showing yesterday's numbers -- would be far worse than having no page.
    """

    daemon_threads = True
    allow_reuse_address = False
    address_family = socket.AF_INET

    def __init__(self, address, handler, *, publisher, log, allowed_hosts):
        """Attach what the request handlers need, then bind the port.

        Everything is set BEFORE the base class opens the socket, so no request can arrive at a
        half-built server.
        """
        self.publisher = publisher
        self.dashboard_log = log
        self.allowed_hosts = allowed_hosts
        # The live toggle (ADR-0021). None = off, and POST stays 405.
        self.live_toggle: LiveToggleRoute | None = None
        self.live_toggle_token = ""
        self.assets: dict[str, tuple[bytes, str]] = {}
        super().__init__(address, handler)

    def handle_error(self, request, client_address) -> None:
        """Send handler tracebacks to the logger, never to stderr.

        `socketserver`'s default prints straight to `sys.stderr`. The runner's
        `setup_logging` attaches its handlers to the ROOT logger and installs
        the secret-redaction filter there, so anything bypassing logging is
        both unredacted and absent from the log file the end-of-day Google
        Sheet write parses.
        """

        self.dashboard_log.debug(
            "Monitoring dashboard request failed (client=%s).", client_address, exc_info=True
        )


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """GET-only handler over a fixed route whitelist."""

    # HTTP/1.0 keeps every response connection-closing, so no keep-alive
    # threads accumulate over a six-hour session. A fresh loopback handshake
    # once a second costs nothing.
    protocol_version = "HTTP/1.0"
    # Per-socket read deadline. Without it a client that declares a POST body
    # and never sends it pins a handler thread for the rest of the session.
    timeout = 10
    server_version = "AlgoDashboard"
    sys_version = ""

    # -- plumbing --------------------------------------------------------
    def log_message(self, format: str, *args: Any) -> None:
        """Access logs go to DEBUG, not stderr (see `handle_error`)."""

        self.server.dashboard_log.debug(  # type: ignore[attr-defined]
            "dashboard %s - %s", self.address_string(), format % args
        )

    def _send(self, status: HTTPStatus, body: bytes, content_type: str, **headers: str) -> None:
        """Write one complete response, always with the security headers.

        Extra headers are passed as keywords, with ``_`` standing in for ``-`` because a Python
        keyword cannot contain a hyphen (``Cache_Control`` becomes ``Cache-Control``).
        """
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _plain(self, status: HTTPStatus, message: str, **headers: str) -> None:
        """Send a short plain-text reply, used for refusals and errors."""
        self._send(status, message.encode("utf-8"), "text/plain; charset=utf-8", **headers)

    def _host_is_allowed(self) -> bool:
        """Reject a request whose Host header is not one of ours.

        Defence against DNS rebinding: a page on the open internet can resolve
        its own name to 127.0.0.1 and then read this dashboard from the
        operator's browser. Pinning the Host header closes that, and costs
        nothing for a real localhost visit.
        """

        host = (self.headers.get("Host") or "").strip().lower()
        return host in self.server.allowed_hosts  # type: ignore[attr-defined]

    # -- the only verb ---------------------------------------------------
    def do_GET(self) -> None:
        """Answer one GET from a fixed list of routes; anything else is a 404.

        The live data, chart and history routes hand out bytes that are already built, and the
        page's own files were read into memory at startup. So a request never touches a worker, the
        broker or the disk. When the browser already holds the newest version (same ETag), the
        answer is a short "304 Not Modified" instead of the data.
        """
        if not self._host_is_allowed():
            self._plain(HTTPStatus.FORBIDDEN, "This dashboard serves localhost only.\n")
            return

        path = self.path.split("?", 1)[0]

        if path == "/api/state":
            payload, etag = self.server.publisher.current()  # type: ignore[attr-defined]
            if not payload:
                self._send(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    json.dumps({"error": "starting up"}).encode("utf-8"),
                    _JSON_CONTENT_TYPE,
                    Cache_Control="no-store",
                )
                return
            # A poll that finds nothing new should cost a header exchange, not
            # a re-render: the browser sends back the ETag it holds.
            if etag and self.headers.get("If-None-Match") == etag:
                self._send(
                    HTTPStatus.NOT_MODIFIED, b"", _JSON_CONTENT_TYPE,
                    ETag=etag, Cache_Control="no-store",
                )
                return
            self._send(
                HTTPStatus.OK, payload, _JSON_CONTENT_TYPE,
                ETag=etag, Cache_Control="no-store",
            )
            return

        if path == "/api/chart":
            instrument = self._requested_instrument()
            if instrument is None:
                self._plain(HTTPStatus.NOT_FOUND, "Unknown instrument.\n")
                return
            payload, etag = self.server.publisher.current_chart(  # type: ignore[attr-defined]
                instrument
            )
            if not payload:
                self._send(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    json.dumps({"error": "no candles yet"}).encode("utf-8"),
                    _JSON_CONTENT_TYPE,
                    Cache_Control="no-store",
                )
                return
            if etag and self.headers.get("If-None-Match") == etag:
                self._send(
                    HTTPStatus.NOT_MODIFIED, b"", _JSON_CONTENT_TYPE,
                    ETag=etag, Cache_Control="no-store",
                )
                return
            self._send(
                HTTPStatus.OK, payload, _JSON_CONTENT_TYPE,
                ETag=etag, Cache_Control="no-store",
            )
            return

        if path == "/api/history":
            self._serve_history()
            return

        if path == LIVE_TOGGLE_PATH:
            # Readable only by a page on this exact origin: there is no CORS
            # header, so a page on another website can make the browser ask but
            # can never read the answer -- which is what makes the token worth
            # having.
            route = self.server.live_toggle  # type: ignore[attr-defined]
            document: dict[str, Any] = {"enabled": route is not None}
            if route is not None:
                document["token"] = self.server.live_toggle_token  # type: ignore[attr-defined]
            self._send(
                HTTPStatus.OK,
                json.dumps(document).encode("utf-8"),
                _JSON_CONTENT_TYPE,
                Cache_Control="no-store",
            )
            return

        asset = self.server.assets.get(path)  # type: ignore[attr-defined]
        if asset is None:
            self._plain(HTTPStatus.NOT_FOUND, "Not found.\n")
            return
        body, content_type = asset
        self._send(HTTPStatus.OK, body, content_type, Cache_Control="no-store")

    def _requested_instrument(self) -> str | None:
        """The `inst` parameter, validated against the frozen whitelist.

        `None` means "not one of ours", which both callers answer with a 404 --
        the same answer an unknown `tf` gets, for the same reason: these
        endpoints read the request, so they validate rather than infer.

        An ABSENT parameter is the default instrument, so the URLs that worked
        before a second index existed still work. An EMPTY one is a client bug
        and is refused, which is what `keep_blank_values` exists to make
        visible -- see `_serve_history`.
        """

        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        raw = query.get("inst")
        if raw is None:
            return DEFAULT_INSTRUMENT
        instrument = raw[0]
        return instrument if instrument in CHART_INSTRUMENTS else None

    def _serve_history(self) -> None:
        """One page of the chart's back-history.

        One of two endpoints that read anything from the request -- `/api/chart`
        takes `inst` as well -- so it validates rather than infers: the series
        and the instrument must each be one of a frozen set, and the page must
        be a plain non-negative integer. Everything else is a 4xx with a
        one-line body, never a traceback.

        No ETag here, deliberately. Every response on this server is
        `no-store`, so the browser keeps nothing to revalidate AGAINST and a 304
        would leave it with no body to draw. The page holds its history in
        memory for the session instead, which is what makes scroll-back
        instant on the second pass.
        """

        # `keep_blank_values` so an explicitly EMPTY parameter is seen and
        # refused rather than silently reading as absent: `?page=` is a client
        # bug, and this endpoint validates rather than infers.
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        timeframe = (query.get("tf") or [""])[0]
        if timeframe not in HISTORY_SERIES:
            self._plain(HTTPStatus.NOT_FOUND, "Unknown series.\n")
            return

        instrument = self._requested_instrument()
        if instrument is None:
            self._plain(HTTPStatus.NOT_FOUND, "Unknown instrument.\n")
            return

        raw_page = (query.get("page") or ["0"])[0]
        try:
            page = int(raw_page)
        except ValueError:
            self._plain(HTTPStatus.BAD_REQUEST, "The page must be an integer.\n")
            return
        if page < 0:
            self._plain(HTTPStatus.BAD_REQUEST, "The page must not be negative.\n")
            return

        payload = self.server.publisher.current_history(  # type: ignore[attr-defined]
            f"{instrument}:{timeframe}:{page}"
        )
        if not payload:
            # Either history was never loaded or the operator has scrolled past
            # the start of it. Both mean "there is nothing older", and the page
            # simply stops asking.
            self._plain(HTTPStatus.NOT_FOUND, "No such history page.\n")
            return

        self._send(HTTPStatus.OK, payload, _JSON_CONTENT_TYPE, Cache_Control="no-store")

    # -- the one write path (ADR-0021) -----------------------------------
    def do_POST(self) -> None:
        """Validate a live/paper toggle and queue it. Nothing else, ever.

        With no `LiveToggleRoute` this is the same 405 every other verb gets.
        With one, the checks run cheapest-first and each refusal is a fixed
        one-line body:

        * Host must be ours (DNS rebinding), and Origin must be exactly this
          page's origin -- a browser always sends Origin on a POST, and a page
          on another website cannot fake it. A `Sec-Fetch-Site` header, when
          present, must say `same-origin`.
        * Content-Type must be JSON. A plain HTML form cannot send that, and a
          script on another site cannot send it without a CORS preflight,
          which answers 405 here.
        * The body is capped before it is read, then parsed by
          the injected `route.parse` (`parse_toggle_request`): token, typed
          confirmation, known strategy, LIVE or PAPER.

        Only then is the request handed to `submit`, which merely queues it.
        """

        route = self.server.live_toggle  # type: ignore[attr-defined]
        if route is None:
            self._method_not_allowed()
            return
        if not self._host_is_allowed():
            self._plain(HTTPStatus.FORBIDDEN, "This dashboard serves localhost only.\n")
            return
        if self.path.split("?", 1)[0] != LIVE_TOGGLE_PATH:
            self._plain(HTTPStatus.NOT_FOUND, "Not found.\n")
            return
        if not self._origin_is_ours():
            self._plain(HTTPStatus.FORBIDDEN, "Cross-origin requests are refused.\n")
            return
        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._plain(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send application/json.\n")
            return
        try:
            length = int(self.headers.get("Content-Length") or "-1")
        except ValueError:
            length = -1
        if length < 0:
            self._plain(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required.\n")
            return
        if length > _MAX_TOGGLE_BODY_BYTES:
            self.close_connection = True  # the unread body must not be parsed as a request
            self._plain(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large.\n")
            return

        parsed = route.parse(
            self.rfile.read(length),
            strategies=route.strategies,
            token=self.server.live_toggle_token,  # type: ignore[attr-defined]
        )
        if isinstance(parsed, str):
            self._plain(HTTPStatus.BAD_REQUEST, parsed + "\n")
            return
        try:
            accepted = route.submit(parsed) is True
        except Exception:  # noqa: BLE001 - a toggle failure must never reach the client as a traceback
            accepted = False
        if not accepted:
            self._plain(HTTPStatus.SERVICE_UNAVAILABLE, "The toggle is busy; try again.\n")
            return
        self._send(
            HTTPStatus.ACCEPTED,
            json.dumps({"accepted": True}).encode("utf-8"),
            _JSON_CONTENT_TYPE,
            Cache_Control="no-store",
        )

    def _origin_is_ours(self) -> bool:
        """True only for a request sent by this dashboard's own page."""

        origin = (self.headers.get("Origin") or "").strip().lower()
        allowed = {f"http://{host}" for host in self.server.allowed_hosts}  # type: ignore[attr-defined]
        if origin not in allowed:
            return False
        fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        return fetch_site in ("", "same-origin")

    # -- everything else -------------------------------------------------
    def _method_not_allowed(self) -> None:
        """Structural guarantee: nothing but GET (and the opt-in toggle POST)."""

        self._plain(
            HTTPStatus.METHOD_NOT_ALLOWED,
            "This dashboard is read-only; only GET is supported.\n",
            Allow="GET",
        )

    do_PUT = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_HEAD = _method_not_allowed
    do_OPTIONS = _method_not_allowed


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def load_assets(assets_dir: Path = ASSETS_DIR) -> dict[str, tuple[bytes, str]]:
    """Read every whitelisted asset into memory once.

    Done at start rather than per request because the machine this runs on has
    a DRAM-less SSD where multi-second stalls are routine; a page that touched
    the disk on every poll would eventually block a request thread for seconds.
    A missing file is skipped with a warning rather than refusing to start --
    a dashboard with no chart library still shows the tables.
    """

    assets: dict[str, tuple[bytes, str]] = {}
    for route, (filename, content_type) in ASSET_ROUTES.items():
        path = assets_dir / filename
        try:
            assets[route] = (path.read_bytes(), content_type)
        except OSError:
            logging.getLogger(__name__).warning(
                "Monitoring dashboard asset missing: %s (route %s will 404).", path, route
            )
    return assets


class DashboardServer:
    """Owns the builder thread and the HTTP server as one startable unit."""

    def __init__(
        self,
        *,
        httpd: _LoopbackHTTPServer,
        builder_thread: DashboardBuilderThread,
        log: logging.Logger,
    ) -> None:
        """Keep both parts and prepare the serving thread; nothing runs until ``start``."""
        self._httpd = httpd
        self._builder_thread = builder_thread
        self._log = log
        self._serve_thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="DashboardHTTP",
            daemon=True,
            kwargs={"poll_interval": 0.2},
        )

    @property
    def port(self) -> int:
        """The port that is really in use (it matters when port 0 asked for any free one)."""
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        """The address to open in a browser on this machine."""
        return f"http://{DASHBOARD_BIND_HOST}:{self.port}/"

    def start(self) -> None:
        """Start building data first, then start answering requests."""
        self._builder_thread.start()
        self._serve_thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Release the port and stop rebuilding.

        Both threads are daemons and `daemon_threads` is set on the server, so
        the timeout is a courtesy for a tidy log line, never something process
        exit depends on.
        """

        self._builder_thread.stop()
        try:
            self._httpd.shutdown()
        finally:
            self._httpd.server_close()
        self._builder_thread.join(timeout=timeout)
        self._serve_thread.join(timeout=timeout)
        if self._serve_thread.is_alive() or self._builder_thread.is_alive():
            self._log.debug("Monitoring dashboard threads outlived their stop timeout.")


def start_dashboard(
    *,
    port: int,
    refresh_seconds: float,
    builder: Callable[[], Mapping[str, Any]],
    renderer: Callable[[Mapping[str, Any]], bytes],
    log: logging.Logger,
    chart_builder: Callable[[str], Mapping[str, Any]] | None = None,
    history_builder: Callable[[], Mapping[str, bytes]] | None = None,
    assets_dir: Path = ASSETS_DIR,
    live_toggle: LiveToggleRoute | None = None,
) -> DashboardServer | None:
    """Bind, wire and start the dashboard, or return None and log why.

    Returning None rather than raising is the contract: the caller is `main()`
    in a live-money runner, and a monitoring page failing to start is never a
    reason not to trade. Pass `port=0` to let the OS pick a free one (the
    tests do; production passes the configured port so the URL is stable).
    """

    publisher = DashboardPublisher()
    try:
        httpd = _LoopbackHTTPServer(
            (DASHBOARD_BIND_HOST, int(port)),
            DashboardRequestHandler,
            publisher=publisher,
            log=log,
            allowed_hosts=frozenset(),
        )
    except OSError as exc:
        log.warning(
            "Monitoring dashboard could not bind %s:%s (%s); trading continues without it. "
            "An older runner may still be holding the port.",
            DASHBOARD_BIND_HOST,
            port,
            exc,
        )
        return None

    bound_port = int(httpd.server_address[1])
    # Built after binding because port 0 is only resolved by the bind itself.
    httpd.allowed_hosts = frozenset(
        {
            f"{DASHBOARD_BIND_HOST}:{bound_port}",
            f"localhost:{bound_port}",
        }
    )
    httpd.assets = load_assets(assets_dir)
    if live_toggle is not None:
        # Minted per process, so a token copied from an old tab dies with the
        # runner that issued it.
        httpd.live_toggle = live_toggle
        httpd.live_toggle_token = secrets.token_urlsafe(32)

    builder_thread = DashboardBuilderThread(
        builder=builder,
        renderer=renderer,
        publisher=publisher,
        refresh_seconds=refresh_seconds,
        log=log,
        chart_builder=chart_builder,
        history_builder=history_builder,
    )
    server = DashboardServer(httpd=httpd, builder_thread=builder_thread, log=log)
    server.start()
    return server
