"""Tests for the sandbox's local server and its background jobs, over a real socket."""

from __future__ import annotations

import ast
import http.client
import json
import logging
import socket
import subprocess  # nosec B404 - used only to start this repository's own command
import sys
import threading
import time
from pathlib import Path

import pytest

from strategy_sandbox import sandbox_jobs, sandbox_server
from strategy_sandbox.premium_store import PremiumsUnavailable
from strategy_sandbox.sandbox_jobs import Workbench
from strategy_sandbox.sandbox_server import MAX_BODY_BYTES, start_server
from strategy_sandbox.strategy_store import StrategyStore
from tests.strategy_sandbox.sandbox_support import OPTION, business_days, cross_strategy, minute_frame

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def candle_files(tmp_path_factory):
    """One index with candles and one without, as after a partial download."""

    path = tmp_path_factory.mktemp("candles") / "nifty.csv"
    minute_frame(business_days("2026-01-05", 12)).to_csv(path, index=False)
    return {"NIFTY": path, "BANKNIFTY": path.with_name("missing.csv")}


class Client:
    """Talks to the server the way the page does, unless a test says otherwise."""

    def __init__(self, server):
        """Remember the port, and the name the server answers to."""

        self.port = server.server_address[1]
        self.host = f"127.0.0.1:{self.port}"

    def send(self, method, path, body=None, **headers):
        """One request. A header given as None is left out."""

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        sent = {"Host": self.host, **headers}
        if method == "POST":
            sent = {"Origin": f"http://{self.host}", "Content-Type": "application/json", **sent}
        data = body if isinstance(body, bytes | None) else json.dumps(body).encode()
        connection.request(method, path, body=data, headers={k: v for k, v in sent.items() if v is not None})
        reply = connection.getresponse()
        text = reply.read()
        connection.close()
        return reply.status, (
            json.loads(text) if reply.getheader("Content-Type").startswith("application/json") else text
        )

    def get(self, name, **headers):
        """Read from one of the sandbox's addresses."""

        return self.send("GET", f"/api/sandbox/{name}", **headers)

    def post(self, name, body, **headers):
        """Send to one of them."""

        return self.send("POST", f"/api/sandbox/{name}", body, **headers)

    def finished(self, job):
        """Wait for a job, the way the page does, and return how it ended."""

        for _ in range(400):
            status, state = self.get(f"job?id={job}")
            assert status == 200
            if state["state"] != "running":
                return state
            time.sleep(0.02)
        raise AssertionError("the job never finished")


@pytest.fixture()
def server(candle_files, tmp_path):
    """A running server on a free port, with its own folder for saved strategies and no option
    prices.
    """

    def no_options(progress):
        """Stands in for a computer without option files."""

        raise PremiumsUnavailable("No option prices were found.")

    running = start_server(0, workbench=Workbench(candle_files, no_options), store=StrategyStore(tmp_path))
    thread = threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    yield running
    running.shutdown()
    running.server_close()


@pytest.fixture()
def client(server):
    """Talks to that server."""

    return Client(server)


# ---------------------------------------------------------------------------
# Using it
# ---------------------------------------------------------------------------
def test_a_strategy_is_run_and_its_result_and_trades_can_be_opened(client):
    """The whole way the page goes: start, wait, fetch, open a trade."""

    status, reply = client.post("run", {"strategy": cross_strategy(timeframe=5)})
    assert status == 200
    assert client.finished(reply["job"])["state"] == "done"
    status, result = client.get(f"result?id={reply['job']}")
    assert (status, result["name"]) == (200, "EMA cross")
    assert result["headline"]["trades"] == len(result["trades"]["rows"]) > 3
    status, chart = client.get(f"trade?id={reply['job']}&n=2")
    assert (status, chart["number"]) == (200, 2)
    for bad in ("0", "9999", "-1", "x", ""):
        assert client.get(f"trade?id={reply['job']}&n={bad}")[0] == 404


def test_the_check_runs_and_reports_its_grid(client):
    """One setting, so five cells."""

    _status, reply = client.post("check", {"strategy": cross_strategy(timeframe=5), "settings": ["ema.period=10"]})
    assert client.finished(reply["job"])["state"] == "done"
    assert len(client.get(f"result?id={reply['job']}")[1]["cells"]) == 5


@pytest.mark.parametrize(
    "dates",
    [
        {"start": "2030-01-01"},
        {"end": "2020-01-01"},
        # A weekend inside the history.
        {"start": "2026-01-10", "end": "2026-01-11"},
    ],
)
def test_dates_without_candles_are_refused_with_the_dates_that_have_them(client, dates):
    """An empty result would look as if the rules had never fired."""

    strategy = cross_strategy(timeframe=5, **dates)
    for name, body in (("run", {}), ("check", {"settings": ["ema.period=10"]})):
        _status, reply = client.post(name, {"strategy": strategy, **body})
        state = client.finished(reply["job"])
        assert (state["state"], state["error"]) == (
            "failed",
            "There are no NIFTY candles between these dates. The download covers 05 Jan 2026 to 20 Jan 2026.",
        )


def test_one_day_is_enough_to_test(client):
    """The last day of the download is a day like any other."""

    strategy = cross_strategy(timeframe=5, start="2026-01-20", end="2026-01-20")
    _status, reply = client.post("run", {"strategy": strategy})
    assert client.finished(reply["job"])["state"] == "done"
    assert client.get(f"result?id={reply['job']}")[1]["period"] == {"first": "2026-01-20", "last": "2026-01-20"}


def test_saved_strategies_can_be_listed_opened_compared_and_deleted(client):
    """The life of a saved strategy, through the same addresses the page uses."""

    ids = [
        client.post("save", {"strategy": cross_strategy(name=name, timeframe=size)})[1]["id"]
        for name, size in (("One", 5), ("Two", 15))
    ]
    assert client.get("strategies")[1] == [{"id": "one", "name": "One"}, {"id": "two", "name": "Two"}]
    assert client.get("strategy?id=two")[1]["timeframe"] == 15
    _status, reply = client.post("compare", {"ids": ids, "start": "2026-01-08", "end": ""})
    assert client.finished(reply["job"])["state"] == "done"
    compared = client.get(f"result?id={reply['job']}")[1]["strategies"]
    assert [item["name"] for item in compared] == ["One", "Two"]
    assert {item["period"]["first"] for item in compared} == {"2026-01-08"}
    assert client.post("delete", {"id": "one"})[1] == {"deleted": True}
    assert client.post("compare", {"ids": ids, "start": "", "end": ""})[0] == 404
    assert client.post("compare", {"ids": ["two"], "start": "", "end": ""}) == (
        400,
        {"error": "Choose 2 to 4 saved strategies to compare."},
    )
    assert client.get("strategy?id=one")[0] == 404


def test_the_page_can_ask_what_a_strategy_means_before_running_it(client):
    """Asked after every change, so it must not start any work."""

    status, reply = client.post("describe", {"strategy": cross_strategy()})
    assert status == 200
    assert reply["rules"][0] == "NIFTY, 15-minute candles, all available dates."
    assert reply["settings"][0] == {"key": "ema.period=10", "label": "EMA period (10)", "values": [6, 8, 10, 12, 14]}


def test_the_catalogue_holds_what_the_menus_need(client, monkeypatch, candle_files):
    """Including an index whose candles were never downloaded."""

    monkeypatch.setattr(sandbox_server, "CANDLE_FILES", candle_files)
    status, found = client.get("catalogue")
    assert status == 200
    nifty, bank = found["instruments"]
    assert nifty == {
        "id": "NIFTY",
        "lot_size": 65,
        "options": True,
        "range": {"first": "2026-01-05", "last": "2026-01-20"},
    }
    assert (bank["options"], bank["range"]) == (False, None)
    assert {"ema", "rsi", "cpr", "vwap"} <= {item["id"] for item in found["indicators"]}
    assert len(found["examples"]) == 4


# ---------------------------------------------------------------------------
# When something is wrong
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("address", ["run", "check", "describe", "save"])
def test_a_bad_strategy_is_refused_with_its_reason(client, address):
    """At every address that takes one."""

    body = {"strategy": cross_strategy(timeframe=7), "settings": ["stop"]}
    assert client.post(address, body) == (400, {"error": "Candle size must be one of: 1, 3, 5, 10, 15, 30, 60."})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"instrument": "BANKNIFTY"},
            "No BANKNIFTY candles were found. Run `python algo.py fetch-data --index banknifty` first.",
        ),
        ({"trade": OPTION}, "No option prices were found."),
    ],
)
def test_missing_downloads_are_explained(client, changes, message):
    """With the command to run, not with a file name."""

    _status, reply = client.post("run", {"strategy": cross_strategy(**changes)})
    state = client.finished(reply["job"])
    assert (state["state"], state["error"]) == ("failed", message)
    assert client.get(f"result?id={reply['job']}")[0] == 404


def test_an_unexpected_error_is_logged_and_the_next_run_still_works(client, monkeypatch, caplog):
    """One broken run must not block the sandbox."""

    def broken(*_args, **_kwargs):
        """A mistake in the program itself."""

        raise ZeroDivisionError("secret detail")

    monkeypatch.setattr(sandbox_jobs, "build_report", broken)
    with caplog.at_level(logging.ERROR):
        _status, reply = client.post("run", {"strategy": cross_strategy()})
        state = client.finished(reply["job"])
    assert state["state"] == "failed"
    assert "secret detail" not in state["error"]
    assert "ZeroDivisionError" in caplog.text
    monkeypatch.undo()
    _status, reply = client.post("run", {"strategy": cross_strategy()})
    assert client.finished(reply["job"])["state"] == "done"


def test_a_disk_problem_is_said_instead_of_dropping_the_connection(client, server, monkeypatch, caplog):
    """Without an answer the page would tell the user that the sandbox is not running."""

    def full(*_args):
        """What a full disk does."""

        raise OSError("No space left on device")

    monkeypatch.setattr(server.store, "save", full)
    with caplog.at_level(logging.ERROR):
        status, reply = client.post("save", {"strategy": cross_strategy()})
    assert status == 500
    assert "details are in the sandbox window" in reply["error"]
    assert "No space left on device" in caplog.text


def test_a_number_too_large_for_the_computer_is_refused(client):
    """JSON allows whole numbers of any length. Python cannot turn all of them into a price."""

    body = json.dumps({"strategy": cross_strategy()}).replace('"lots": 1', '"lots": 1' + "0" * 400)
    assert client.post("describe", body.encode()) == (400, {"error": "Lots must be a number."})


def test_only_one_job_runs_and_it_can_be_cancelled(client, monkeypatch):
    """A second start is refused rather than queued, so the page never waits without knowing why."""

    started = threading.Event()

    def endless(_spec, _candles, _premiums, should_stop):
        """A run that only ends when it is cancelled."""

        started.set()
        while not should_stop():
            time.sleep(0.005)
        raise sandbox_jobs.Cancelled

    monkeypatch.setattr(sandbox_jobs, "simulate", endless)
    _status, reply = client.post("run", {"strategy": cross_strategy()})
    assert started.wait(5)
    assert client.post("run", {"strategy": cross_strategy()}) == (
        409,
        {"error": "Another backtest is still running. Wait for it or cancel it."},
    )
    assert client.post("cancel", {"id": reply["job"]})[1] == {"cancelled": True}
    assert client.finished(reply["job"])["state"] == "cancelled"
    assert client.post("cancel", {"id": "nope"})[1] == {"cancelled": False}


def test_a_new_download_is_picked_up_without_a_restart(tmp_path):
    """The candles are kept in memory, but not for longer than the file stays the same."""

    path = tmp_path / "nifty.csv"
    minute_frame(business_days("2026-01-05", 3)).to_csv(path, index=False)
    bench = Workbench({"NIFTY": path})

    def last_day():
        """The last day a fresh run covers."""

        job = bench.job(bench.start_run(cross_strategy(timeframe=5)))
        while job.state == "running":
            time.sleep(0.01)
        return job.result["period"]["last"]

    assert last_day() == "2026-01-07"
    time.sleep(0.02)
    minute_frame(business_days("2026-01-05", 4)).to_csv(path, index=False)
    assert last_day() == "2026-01-08"


# ---------------------------------------------------------------------------
# Who may talk to it
# ---------------------------------------------------------------------------
def test_only_this_computer_can_reach_it(server):
    """The address is fixed in the code. There is no setting for it."""

    assert server.server_address[0] == "127.0.0.1"


def test_a_website_in_the_same_browser_can_neither_read_nor_start_anything(client):
    """Each of the guards on its own: name, origin and content type."""

    body = {"strategy": cross_strategy()}
    assert client.get("strategies", Host="evil.example")[0] == 403
    assert client.post("run", body, Host="evil.example")[0] == 403
    for origin in ("http://evil.example", "null", None, "http://127.0.0.1:1"):
        assert client.post("run", body, Origin=origin)[0] == 403
    assert client.post("run", body, **{"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert client.post("run", body, **{"Content-Type": "text/plain"})[0] == 415


def test_a_body_that_is_too_large_or_unreadable_is_refused(client):
    """The size is checked before anything is read."""

    assert client.post("run", b"x" * (MAX_BODY_BYTES + 1))[0] == 413
    for junk in (b"{half", b"[1]", b'"text"', b"[" * 5000):
        assert client.post("run", junk) == (400, {"error": "The request is not readable."})
    assert client.post("check", {"strategy": cross_strategy(), "settings": "stop"})[0] == 400


def test_unknown_addresses_and_methods_are_refused(client):
    """The list of addresses is fixed. Nothing is looked up on disk."""

    assert client.get("nope")[0] == 404
    assert client.post("nope", {})[0] == 404
    assert client.send("GET", "/../algo.py")[0] == 404
    for method in ("PUT", "DELETE", "PATCH", "OPTIONS"):
        assert client.send(method, "/api/sandbox/run")[0] == 405


def test_every_answer_carries_the_security_headers(client):
    """The same ones the live dashboard sends."""

    connection = http.client.HTTPConnection("127.0.0.1", client.port, timeout=5)
    connection.request("GET", "/api/sandbox/strategies", headers={"Host": client.host})
    headers = connection.getresponse().headers
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    assert headers["Access-Control-Allow-Origin"] is None


def test_a_taken_port_is_explained_instead_of_crashing(caplog):
    """Most often the sandbox is simply running already."""

    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        with caplog.at_level(logging.ERROR):
            assert sandbox_server.main(["--port", str(holder.getsockname()[1])]) == 1
    assert "may already be running" in caplog.text


def test_the_command_starts_the_sandbox_and_passes_the_port_on():
    """``algo.py sandbox`` for real, in its own process. A taken port makes it end at once."""

    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = str(holder.getsockname()[1])
        command = [sys.executable, "algo.py", "sandbox", "--port", port]
        # nosec B603 - argv is this repository's own script and a port number; no shell.
        ended = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)  # nosec B603
    assert ended.returncode == 1
    assert f"Could not open port {port}" in ended.stderr


# ---------------------------------------------------------------------------
# What it must never touch
# ---------------------------------------------------------------------------
def test_the_sandbox_never_imports_the_runner_a_worker_or_a_broker():
    """The promise of ADR-0028. Checked on the source, so a new import cannot slip in.

    Every module that is neither Python's own nor one of three known packages must be on
    the short list below. A broker, a worker or the runner's settings would not be.
    """

    allowed = {
        "backtest_files.expired_option_book",
        "cpr_strategy_logic",
        "dependencies.atomic_json",
        "dependencies.dashboard_history",
        "dependencies.dashboard_server",
        "dependencies.secret_redaction",
        "misc_strategy_common",
        "regime_common",
    }
    used = set()
    files = sorted((ROOT / "strategy_sandbox").glob("*.py"))
    assert len(files) > 8
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                used.add(node.module)
            elif isinstance(node, ast.Import):
                used |= {alias.name for alias in node.names}
    known = sys.stdlib_module_names | {"numpy", "pandas", "talib", "strategy_sandbox"}
    assert {name for name in used if name.split(".")[0] not in known} == allowed
