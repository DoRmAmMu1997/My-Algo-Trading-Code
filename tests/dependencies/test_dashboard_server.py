"""Tests for the dashboard's transport (`dependencies/dashboard_server.py`).

Two properties matter more than the rest, and both are asserted directly:

* **Read-only.** GET is the only verb; everything else must answer 405. There
  must be no path arithmetic a traversal could exploit, and no CORS header.
* **Silent.** Nothing may reach `sys.stderr`, and nothing may attach a handler
  to the root logger. The runner's `setup_logging` early-returns when root
  already has handlers, so a monitoring module that touches root would take
  out the log file the end-of-day Google Sheet write parses.

The HTTP cases drive a real socket bound to an ephemeral loopback port, which
covers the header and status plumbing a mock would silently paper over.

What the PAGE does with the answers is tested in `frontend/tests/` (ADR-0027); the
rules at the boundary between the two are in `test_frontend_policy.py`.
"""

from __future__ import annotations

import ast
import io
import json
import logging
import socket
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

# Bare import: this folder's conftest.py puts the SOURCE `dependencies/` on
# sys.path, which is the same resolution the runtime performs.
from check_env_config import env_keys_read_by
from dashboard_server import (
    ASSET_ROUTES,
    ASSETS_DIR,
    DASHBOARD_BIND_HOST,
    DashboardBuilderThread,
    DashboardEventSink,
    DashboardPublisher,
    LiveToggleRoute,
    load_assets,
    start_dashboard,
)
from live_mode_control import LiveModeRequest, parse_toggle_request

QUIET = logging.getLogger("test_dashboard_server")
QUIET.addHandler(logging.NullHandler())
QUIET.propagate = False


def _render(document):
    return json.dumps(document).encode("utf-8")


@pytest.fixture()
def server():
    """A live dashboard on an ephemeral loopback port, torn down after."""

    state = {"n": 0}

    def builder():
        state["n"] += 1
        return {
            "generated_at": f"10:00:{state['n']:02d}",
            "chart": {"NIFTY": {"series_version": 1}},
        }

    running = start_dashboard(
        port=0,
        refresh_seconds=30.0,  # one build; the tests drive changes explicitly
        builder=builder,
        renderer=_render,
        chart_builder=lambda instrument: {
            "series_version": 1,
            "instrument": instrument,
            "bars": [{"time": 1, "close": 2}],
        },
        log=QUIET,
    )
    assert running is not None
    try:
        yield running
    finally:
        running.stop(timeout=2.0)


def get(url, *, method="GET", headers=None):
    """Return (status, headers, body) without raising on 3xx/4xx."""

    request = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        # The URL is always this test's own loopback server, built from the
        # ephemeral port the fixture bound: no external or caller-supplied
        # scheme exists here for B310 to audit.
        with urllib.request.urlopen(request, timeout=5) as response:  # nosec B310
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


# ---------------------------------------------------------------------------
# The event sink
# ---------------------------------------------------------------------------
def test_the_sink_copies_events_so_a_later_mutation_cannot_rewrite_history():
    sink = DashboardEventSink(maxlen=10)
    event = {"action": "ENTRY", "pnl": 1.0}
    sink.record(event)
    event["pnl"] = 999.0
    assert sink.events() == [{"action": "ENTRY", "pnl": 1.0}]


def test_the_sink_is_bounded_and_keeps_the_newest():
    sink = DashboardEventSink(maxlen=3)
    for index in range(6):
        sink.record({"seq": index})
    assert [event["seq"] for event in sink.events()] == [3, 4, 5]


def test_seeding_ignores_anything_that_is_not_an_event():
    sink = DashboardEventSink(maxlen=10)
    sink.seed([{"action": "ENTRY"}, None, "nope", 7])
    assert sink.events() == [{"action": "ENTRY"}]


# ---------------------------------------------------------------------------
# Publisher and builder
# ---------------------------------------------------------------------------
def test_the_publisher_round_trips_a_payload_and_its_etag():
    publisher = DashboardPublisher()
    assert publisher.current() == (b"", "")
    publisher.publish(b"{}", etag='W/"1"', generated_at="10:00:00")
    assert publisher.current() == (b"{}", 'W/"1"')
    assert publisher.generated_at == "10:00:00"


def test_a_builder_that_raises_keeps_the_last_good_payload_on_screen():
    """Blanking a live dashboard mid-session would be worse than freezing it."""
    publisher = DashboardPublisher()
    failing = {"now": False}

    def builder():
        if failing["now"]:
            raise RuntimeError("worker exploded")
        return {"generated_at": "10:00:00"}

    thread = DashboardBuilderThread(
        builder=builder, renderer=_render, publisher=publisher,
        refresh_seconds=30.0, log=QUIET,
    )
    assert thread.build_once() is True
    good, good_etag = publisher.current()

    failing["now"] = True
    assert thread.build_once() is False
    assert publisher.current() == (good, good_etag)


def test_the_chart_series_is_republished_only_when_its_version_moves():
    publisher = DashboardPublisher()
    version = {"n": 1}
    calls = {"n": 0}

    def chart_builder(instrument):
        calls["n"] += 1
        return {"series_version": version["n"], "instrument": instrument, "bars": []}

    thread = DashboardBuilderThread(
        builder=lambda: {"chart": {"NIFTY": {"series_version": version["n"]}}},
        renderer=_render, publisher=publisher, refresh_seconds=30.0, log=QUIET,
        chart_builder=chart_builder,
    )
    thread.build_once()
    thread.build_once()
    thread.build_once()
    assert calls["n"] == 1, "an unchanged minute must not re-serialize the candles"

    version["n"] = 2
    thread.build_once()
    assert calls["n"] == 2


def test_the_builder_thread_shadows_nothing_that_threading_owns():
    """Regression guard for a bug only Python 3.12 surfaced.

    `DashboardBuilderThread` originally kept its stop flag in `self._stop`.
    `threading.Thread` already has a private `_stop()` METHOD, which CPython
    3.12's `join()` calls through `_wait_for_tstate_lock` -- so every join
    raised "'Event' object is not callable". Python 3.13 no longer takes that
    path, so the local run and the 3.13 CI leg passed while 3.12 failed, and
    `dashboard.stop()` would have failed the same way in production.

    Checking every attribute, rather than re-testing `_stop` alone, means the
    next accidental collision fails here on any version.
    """

    thread = DashboardBuilderThread(
        builder=lambda: {}, renderer=_render, publisher=DashboardPublisher(),
        refresh_seconds=30.0, log=QUIET,
    )
    # Reflection over the RUNNING interpreter is not enough on its own: 3.13
    # deleted `Thread._stop`, so on 3.13 there is nothing left to collide with
    # and the original bug would sail straight through. The union with names
    # that existed in a supported-but-older version is what makes this guard
    # work on the interpreter that is not failing.
    removed_in_newer_pythons = {"_stop", "_wait_for_tstate_lock", "_reset_internal_locks"}
    reserved = {
        name
        for name in dir(threading.Thread)
        if callable(getattr(threading.Thread, name, None))
    } | removed_in_newer_pythons

    shadowed = sorted(set(vars(thread)) & reserved)
    assert shadowed == [], (
        "these instance attributes shadow threading.Thread methods and will "
        f"break join() or start() on at least one supported Python: {shadowed}"
    )


def test_joining_the_builder_thread_after_it_exits_does_not_raise():
    """The exact call `DashboardServer.stop` makes, which 3.12 broke on."""

    thread = DashboardBuilderThread(
        builder=lambda: {"generated_at": "x"}, renderer=_render,
        publisher=DashboardPublisher(), refresh_seconds=30.0, log=QUIET,
    )
    thread.start()
    thread.stop()
    thread.join(timeout=2.0)
    thread.join(timeout=2.0)  # a second join must be a no-op, not a TypeError
    assert not thread.is_alive()


def test_the_builder_thread_stops_promptly_when_asked():
    publisher = DashboardPublisher()
    thread = DashboardBuilderThread(
        builder=lambda: {"generated_at": "x"}, renderer=_render, publisher=publisher,
        refresh_seconds=30.0, log=QUIET,
    )
    thread.start()
    thread.stop()
    thread.join(timeout=2.0)
    assert not thread.is_alive(), "stop must not wait out the refresh interval"


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def test_the_state_endpoint_serves_json_with_an_etag(server):
    status, headers, body = get(server.url + "api/state")
    assert status == 200
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert headers["ETag"]
    assert headers["Cache-Control"] == "no-store"
    assert json.loads(body)["generated_at"].startswith("10:00:")


def test_an_unchanged_document_answers_304(server):
    _, headers, _ = get(server.url + "api/state")
    status, _, body = get(server.url + "api/state", headers={"If-None-Match": headers["ETag"]})
    assert status == 304
    assert body == b""


def test_the_chart_endpoint_serves_the_candle_array(server):
    status, _, body = get(server.url + "api/chart")
    assert status == 200
    assert json.loads(body)["bars"] == [{"time": 1, "close": 2}]


def test_the_index_page_and_its_assets_are_served(server):
    for route, (_filename, content_type) in ASSET_ROUTES.items():
        status, headers, body = get(server.url.rstrip("/") + route)
        assert status == 200, route
        assert headers["Content-Type"] == content_type
        assert body


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def test_every_verb_but_get_is_refused(server, method):
    """The read-only guarantee, asserted rather than asserted-in-a-docstring."""
    status, headers, _ = get(server.url, method=method)
    assert status == 405
    assert headers["Allow"] == "GET"


def test_an_unknown_path_is_404(server):
    assert get(server.url + "nope")[0] == 404


def test_traversal_cannot_reach_a_repository_file(server):
    """There is no path arithmetic to exploit -- routes are a frozen whitelist."""
    for path in (
        "../nifty_multi_strategy_master.py",
        "..%2F..%2FDependencies%2F.env",
        "vendor/../../session_state.py",
    ):
        assert get(server.url + path)[0] == 404, path


def test_a_foreign_host_header_is_refused(server):
    """DNS-rebinding defence: a page on the internet must not read this."""
    status, _, _ = get(server.url + "api/state", headers={"Host": "evil.example"})
    assert status == 403


@pytest.mark.parametrize("host_suffix", ["", "localhost"])
def test_the_expected_hosts_are_accepted(server, host_suffix):
    headers = {"Host": f"{host_suffix}:{server.port}"} if host_suffix else None
    assert get(server.url + "api/state", headers=headers)[0] == 200


def test_every_response_carries_the_security_headers_and_no_cors(server):
    _, headers, _ = get(server.url)
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["X-Frame-Options"] == "DENY"
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    assert "connect-src 'self'" in headers["Content-Security-Policy"]
    assert headers.get("Access-Control-Allow-Origin") is None


# ---------------------------------------------------------------------------
# Silence
# ---------------------------------------------------------------------------
def test_serving_writes_nothing_to_stderr(server, monkeypatch):
    """`http.server` logs every request to stderr by default.

    Stray stderr writes pollute the log the end-of-day Google Sheet parse
    reads, and would bypass the runner's secret-redaction filter.
    """
    captured = io.StringIO()
    monkeypatch.setattr(sys, "stderr", captured)
    get(server.url + "api/state")
    get(server.url + "definitely-not-a-route")
    assert captured.getvalue() == ""


def test_importing_and_running_the_server_never_touches_the_root_logger(server):
    """`setup_logging()` early-returns if root already has handlers.

    A monitoring module that attached one would silently disable the runner's
    log file AND its secret redaction.
    """
    before = list(logging.getLogger().handlers)
    get(server.url)
    assert logging.getLogger().handlers == before


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
def test_a_port_already_in_use_disables_the_dashboard_rather_than_raising():
    """A second runner must FAIL to bind, not quietly share the socket and
    show the older process's numbers."""
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind((DASHBOARD_BIND_HOST, 0))
    holder.listen(1)
    try:
        assert start_dashboard(
            port=holder.getsockname()[1],
            refresh_seconds=1.0,
            builder=lambda: {},
            renderer=_render,
            log=QUIET,
        ) is None
    finally:
        holder.close()


def test_every_declared_asset_route_resolves_to_a_file_that_exists():
    """Catches a rename that would leave the page serving a 404 for its own JS."""
    missing = [
        filename for filename, _ in ASSET_ROUTES.values()
        if not (ASSETS_DIR / filename).is_file()
    ]
    assert missing == []


def test_a_missing_asset_directory_still_yields_a_usable_server(tmp_path: Path):
    """A dashboard with no chart library still shows the tables."""
    assets = load_assets(tmp_path)
    assert assets == {}


def test_the_bind_host_is_loopback_and_not_configurable():
    """The safety property: no `.env` value can expose this off-box.

    Both dashboard modules must also read no configuration of their own. All
    of it is read in the master, which is where `check_env_config` audits
    against `env.example`; a knob read here would escape that audit -- and a
    host knob specifically would turn a reviewed code change into a one-line
    `.env` edit.
    """

    assert DASHBOARD_BIND_HOST == "127.0.0.1"
    dependencies = Path(__file__).resolve().parents[2] / "dependencies"
    for module in ("dashboard_server.py", "dashboard_snapshot.py"):
        path = dependencies / module
        # The repo's own AST auditor, so this test and `algo.py check-env`
        # can never disagree about what counts as reading a setting.
        assert env_keys_read_by(path) == set(), module
        # `os` is the only route to an unaudited read, and neither module has
        # any other use for it.
        imported = {
            alias.name.split(".")[0]
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            node.module.split(".")[0]
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.ImportFrom) and node.module
        }
        assert "os" not in imported, module


def test_the_server_stops_without_leaving_its_threads_running():
    running = start_dashboard(
        port=0, refresh_seconds=0.1, builder=lambda: {"generated_at": "x"},
        renderer=_render, log=QUIET,
    )
    assert running is not None
    running.stop(timeout=2.0)
    names = {thread.name for thread in threading.enumerate()}
    assert "DashboardBuilder" not in names
    assert "DashboardHTTP" not in names


# ---------------------------------------------------------------------------
# History paging
# ---------------------------------------------------------------------------
HISTORY_PAGES = {
    "NIFTY:1:0": b'{"tf":"1","page":0,"pages":2,"bars":[{"time":300}]}',
    "NIFTY:1:1": b'{"tf":"1","page":1,"pages":2,"bars":[{"time":100}]}',
    "NIFTY:D:0": b'{"tf":"D","page":0,"pages":1,"bars":[{"time":1}]}',
    # Only page 0, so a test can prove one instrument running out does not
    # make the other look exhausted.
    "BANKNIFTY:1:0": b'{"tf":"1","page":0,"pages":1,"bars":[{"time":300}]}',
}


def _serve(history_builder, *, refresh_seconds=30.0):
    """A dashboard whose history comes from `history_builder`."""

    return start_dashboard(
        port=0,
        refresh_seconds=refresh_seconds,
        builder=lambda: {
            "generated_at": "10:00:00",
            "chart": {"NIFTY": {"series_version": 1}},
        },
        renderer=_render,
        chart_builder=lambda instrument: {
            "series_version": 1,
            "instrument": instrument,
            "bars": [],
        },
        history_builder=history_builder,
        log=QUIET,
    )


def _await_history(url, *, expect=200, tries=50):
    """History loads on the builder thread just after the first payload."""

    for _ in range(tries):
        status, headers, body = get(url)
        if status == expect:
            return status, headers, body
        threading.Event().wait(0.05)
    return get(url)


@pytest.fixture()
def history_server():
    running = _serve(lambda: HISTORY_PAGES)
    assert running is not None
    try:
        yield running
    finally:
        running.stop(timeout=2.0)


def test_a_history_page_is_served(history_server):
    status, headers, body = _await_history(history_server.url + "api/history?tf=1&page=0")

    assert status == 200
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert headers["Cache-Control"] == "no-store"
    assert json.loads(body)["bars"] == [{"time": 300}]


def test_an_older_page_is_a_separate_request(history_server):
    _await_history(history_server.url + "api/history?tf=1&page=0")
    status, _, body = get(history_server.url + "api/history?tf=1&page=1")

    assert status == 200
    assert json.loads(body)["page"] == 1


def test_a_page_past_the_start_of_history_is_404(history_server):
    """How the browser learns to stop asking for older candles."""

    _await_history(history_server.url + "api/history?tf=1&page=0")
    status, _, _ = get(history_server.url + "api/history?tf=1&page=2")

    assert status == 404


def test_an_unknown_timeframe_is_refused(history_server):
    """The frozen set is the whole contract; nothing is inferred from the store."""

    _await_history(history_server.url + "api/history?tf=1&page=0")
    for timeframe in ("15", "", "../secrets", "1;DROP"):
        status, _, _ = get(history_server.url + f"api/history?tf={timeframe}&page=0")
        assert status == 404, timeframe


def test_a_page_that_is_not_a_number_is_a_bad_request(history_server):
    _await_history(history_server.url + "api/history?tf=1&page=0")
    for page in ("abc", "1.5", "0x1", ""):
        status, _, _ = get(history_server.url + f"api/history?tf=1&page={page}")
        assert status == 400, page


def test_a_negative_page_is_a_bad_request(history_server):
    _await_history(history_server.url + "api/history?tf=1&page=0")
    status, _, _ = get(history_server.url + "api/history?tf=1&page=-1")

    assert status == 400


def test_without_history_every_page_is_404_and_the_live_view_is_fine(server):
    """The operator may never have downloaded any of it."""

    status, _, _ = get(server.url + "api/history?tf=1&page=0")
    assert status == 404

    status, _, body = get(server.url + "api/state")
    assert status == 200
    assert json.loads(body)["generated_at"]


def test_a_history_builder_that_raises_costs_only_the_scroll_back():
    """History is a luxury; the session is not."""

    def explode():
        raise RuntimeError("no disk today")

    running = _serve(explode)
    assert running is not None
    try:
        status, _, _ = get(running.url + "api/history?tf=1&page=0")
        assert status == 404

        status, _, body = get(running.url + "api/state")
        assert status == 200, "the live view must be untouched by a history failure"
        assert json.loads(body)["generated_at"]
    finally:
        running.stop(timeout=2.0)


def test_a_query_string_still_does_not_reach_the_other_routes(server):
    """`do_GET` splits the query off before routing; that must stay true."""

    status, _, body = get(server.url + "api/state?cachebust=1")

    assert status == 200
    assert json.loads(body)["generated_at"]


def test_the_live_view_keeps_rebuilding_while_history_loads():
    """Half a minute of CSV must not freeze the page into its staleness banner.

    Building the real five-year history measured 29.5 seconds. On the builder
    thread that would stop the live document rebuilding for that whole time,
    and the page decides the runner has stopped after five quiet intervals.
    History therefore loads on a thread of its own, and this is what says so.
    """

    started = threading.Event()
    release = threading.Event()

    def slow_history():
        started.set()
        release.wait(timeout=10.0)
        return HISTORY_PAGES

    running = _serve(slow_history, refresh_seconds=0.05)
    assert running is not None
    try:
        assert started.wait(timeout=5.0), "history load never began"

        # History is still blocked here. The live view must keep advancing.
        first = get(running.url + "api/state")[1]["ETag"]
        for _ in range(60):
            threading.Event().wait(0.05)
            latest = get(running.url + "api/state")[1]["ETag"]
            if latest != first:
                break
        else:
            raise AssertionError("the live view froze while history loaded")

        # And history still arrives once it finishes.
        release.set()
        status, _, _ = _await_history(running.url + "api/history?tf=1&page=0")
        assert status == 200
    finally:
        release.set()
        running.stop(timeout=2.0)


# ---------------------------------------------------------------------------
# The instrument parameter
# ---------------------------------------------------------------------------
def test_an_absent_instrument_is_the_default_one(server):
    """A bare `/api/chart` answers what it answered before a second index.

    Worth pinning: the page always sends `inst`, so nothing would notice if
    this regressed, and the URL is the one an operator reaches for by hand.
    """

    status, _, body = get(server.url + "api/chart")

    assert status == 200
    assert json.loads(body)["instrument"] == "NIFTY"


def test_each_instrument_gets_its_own_chart_payload_and_etag(server):
    """Two slots, two ETags. One shared slot would have each publish evict
    the other's, and the browser would refetch the wrong index forever."""

    nifty_status, nifty_headers, nifty_body = get(server.url + "api/chart?inst=NIFTY")
    bnf_status, bnf_headers, bnf_body = get(server.url + "api/chart?inst=BANKNIFTY")

    assert nifty_status == 200
    assert json.loads(nifty_body)["instrument"] == "NIFTY"
    # The fixture's document offers NIFTY alone, so BANKNIFTY has nothing
    # published -- the ordinary "no candles yet", not a different error.
    assert bnf_status == 503
    assert json.loads(bnf_body)["error"] == "no candles yet"
    assert "NIFTY" in nifty_headers["ETag"]
    assert bnf_headers.get("ETag") is None


@pytest.mark.parametrize(
    "instrument",
    # Percent-encoded rather than a raw space: a raw one is refused by the
    # client before it leaves, which would prove nothing about the server.
    ["", "SENSEX", "nifty", "../secrets", "NIFTY;DROP", "NIFTY%20BANKNIFTY"],
)
def test_an_unknown_instrument_is_refused_on_both_endpoints(server, instrument):
    """Frozen whitelist, exact match, on the two endpoints that read the request.

    `nifty` lower-case is in here deliberately: the store's keys are the names
    as written, so a case-insensitive match would look up a key that does not
    exist and report "no candles yet" for an instrument that is in fact running.
    """

    for route in ("api/chart", "api/history?tf=1&page=0"):
        joiner = "&" if "?" in route else "?"
        status, _, _ = get(f"{server.url}{route}{joiner}inst={instrument}")
        assert status == 404, (route, instrument)


def test_one_instrument_running_out_of_history_does_not_exhaust_the_other(
    history_server,
):
    """The 404-has-two-meanings trap, now per instrument.

    The page stops asking for pages once a 404 lands after a page has loaded.
    The secondary's history is built AFTER the primary's, so a shared
    exhausted flag would let the primary reaching its start switch off the
    secondary's scroll-back before it had served a single page.
    """

    _await_history(history_server.url + "api/history?inst=NIFTY&tf=1&page=0")

    # NIFTY has two pages, BANKNIFTY one. Each runs out on its own terms.
    assert get(history_server.url + "api/history?inst=NIFTY&tf=1&page=1")[0] == 200
    assert get(history_server.url + "api/history?inst=NIFTY&tf=1&page=2")[0] == 404
    assert get(history_server.url + "api/history?inst=BANKNIFTY&tf=1&page=0")[0] == 200
    assert get(history_server.url + "api/history?inst=BANKNIFTY&tf=1&page=1")[0] == 404


def test_a_history_page_belongs_to_the_instrument_that_asked(history_server):
    """A shared `"<tf>:<page>"` keyspace would serve one index's bars for the
    other's request, which is the quietest possible way to be wrong."""

    _await_history(history_server.url + "api/history?inst=NIFTY&tf=1&page=0")

    # BANKNIFTY has no Daily series in the fixture; NIFTY does. If the keys
    # were not separated, this would answer with NIFTY's.
    assert get(history_server.url + "api/history?inst=NIFTY&tf=D&page=0")[0] == 200
    assert get(history_server.url + "api/history?inst=BANKNIFTY&tf=D&page=0")[0] == 404


# ---------------------------------------------------------------------------
# The live/paper toggle route (ADR-0021)
# ---------------------------------------------------------------------------
# The one write path this server has. Every check below is asserted on a real
# socket because a cross-site forgery is exactly the kind of thing a mock of
# the request object would paper over.
@pytest.fixture()
def toggle_server():
    """A dashboard with the live toggle wired to a recording submit callable."""

    submitted = []
    state = {"accept": True}

    def submit(request):
        submitted.append(request)
        return state["accept"]

    running = start_dashboard(
        port=0,
        refresh_seconds=30.0,
        builder=lambda: {"generated_at": "10:00:00"},
        renderer=_render,
        log=QUIET,
        live_toggle=LiveToggleRoute(
            parse=parse_toggle_request,
            submit=submit,
            strategies=frozenset({"Renko", "CPR"}),
        ),
    )
    assert running is not None
    running.submitted = submitted
    running.accept = state
    try:
        yield running
    finally:
        running.stop(timeout=2.0)


def _token(server) -> str:
    status, _, body = get(server.url + "api/live-mode")
    assert status == 200
    document = json.loads(body)
    assert document["enabled"] is True
    return document["token"]


def _post(server, payload, *, headers=None, raw=None):
    origin = server.url.rstrip("/")
    merged = {"Content-Type": "application/json", "Origin": origin}
    merged.update(headers or {})
    body = raw if raw is not None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        server.url + "api/live-mode", data=body, method="POST", headers=merged
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # nosec B310
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _payload(server, **overrides):
    payload = {"strategy": "Renko", "target": "LIVE", "confirm": "Renko", "token": _token(server)}
    payload.update(overrides)
    return payload


def test_a_valid_toggle_is_accepted_and_handed_to_submit(toggle_server):
    status, body = _post(toggle_server, _payload(toggle_server))
    assert status == 202, body
    assert json.loads(body) == {"accepted": True}
    assert toggle_server.submitted == [LiveModeRequest("Renko", "LIVE")]


def test_a_full_controller_queue_answers_503(toggle_server):
    toggle_server.accept["accept"] = False
    status, _ = _post(toggle_server, _payload(toggle_server))
    assert status == 503


@pytest.mark.parametrize(
    "overrides",
    [
        {"token": "forged"},
        {"confirm": "renko"},
        {"strategy": "Nope", "confirm": "Nope"},
        {"target": "MIXED"},
    ],
)
def test_a_bad_body_is_400_and_never_submitted(toggle_server, overrides):
    status, _ = _post(toggle_server, _payload(toggle_server, **overrides))
    assert status == 400
    assert toggle_server.submitted == []


def test_a_cross_site_origin_is_refused(toggle_server):
    """A page on another website can make the browser POST here; it must fail."""
    status, _ = _post(
        toggle_server, _payload(toggle_server), headers={"Origin": "https://evil.example"}
    )
    assert status == 403
    assert toggle_server.submitted == []


def test_a_missing_origin_is_refused(toggle_server):
    payload = _payload(toggle_server)
    request = urllib.request.Request(
        toggle_server.url + "api/live-mode",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(request, timeout=5)  # nosec B310
        raise AssertionError("expected a refusal")
    except urllib.error.HTTPError as exc:
        assert exc.code == 403
    assert toggle_server.submitted == []


def test_a_cross_site_fetch_metadata_header_is_refused(toggle_server):
    status, _ = _post(
        toggle_server, _payload(toggle_server), headers={"Sec-Fetch-Site": "cross-site"}
    )
    assert status == 403


def test_a_foreign_host_is_refused_on_post_too(toggle_server):
    status, _ = _post(toggle_server, _payload(toggle_server), headers={"Host": "evil.example"})
    assert status == 403


def test_a_form_encoded_post_is_refused(toggle_server):
    """A plain HTML form cannot send JSON, so it never reaches the parser."""
    status, _ = _post(
        toggle_server,
        None,
        raw=b"strategy=Renko&target=LIVE",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert status == 415
    assert toggle_server.submitted == []


def test_an_oversized_body_is_refused_unread(toggle_server):
    status, _ = _post(toggle_server, None, raw=b"{" + b" " * 4096 + b"}")
    assert status == 413


def test_post_to_any_other_path_is_still_refused(toggle_server):
    status, _, _ = get(toggle_server.url + "api/state", method="POST")
    assert status in (404, 405)


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE", "OPTIONS"])
def test_the_other_verbs_stay_refused_with_the_toggle_on(toggle_server, method):
    status, _, _ = get(toggle_server.url + "api/live-mode", method=method)
    assert status == 405


def test_with_the_toggle_off_the_route_reports_disabled_and_post_is_405(server):
    status, _, body = get(server.url + "api/live-mode")
    assert status == 200
    assert json.loads(body) == {"enabled": False}
    status, headers, _ = get(server.url + "api/live-mode", method="POST")
    assert status == 405
    assert headers["Allow"] == "GET"


def test_each_server_mints_its_own_token(toggle_server):
    first = _token(toggle_server)
    assert len(first) >= 32
    assert first == _token(toggle_server)  # stable for the process


def test_a_stalled_request_body_cannot_pin_a_handler_thread_forever():
    from dashboard_server import DashboardRequestHandler

    assert 0 < DashboardRequestHandler.timeout <= 30
