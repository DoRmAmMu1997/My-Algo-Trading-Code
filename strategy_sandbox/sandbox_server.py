"""The sandbox's local web server.

Started with ``python algo.py sandbox``. It serves one page and a handful of JSON
addresses on 127.0.0.1, and is a separate program from the trading runner on purpose
(docs/adr/0028): it holds no broker, no login and no live strategy, so nothing a page
sends here can reach the market.

It accepts POST requests, which the live dashboard almost never does, so it keeps the same
guards. It answers only on this computer, only when addressed by its own name, and only to
its own page: a website open in the same browser can neither read from it nor start work.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
from collections.abc import Callable, Mapping
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from dependencies.dashboard_server import (
    ASSETS_DIR,
    DASHBOARD_BIND_HOST,
    DashboardRequestHandler,
    _LoopbackHTTPServer,
)
from dependencies.secret_redaction import protect_process_output
from strategy_sandbox import strategy_spec
from strategy_sandbox.candle_store import CANDLE_FILES, TIMEFRAMES
from strategy_sandbox.indicator_catalog import CATALOG
from strategy_sandbox.robustness import MAX_SETTINGS, settings_of
from strategy_sandbox.rule_text import describe
from strategy_sandbox.sandbox_jobs import MAX_COMPARED, Busy, Workbench
from strategy_sandbox.strategy_spec import SpecError, load_examples, parse_strategy
from strategy_sandbox.strategy_store import StrategyStore

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8788
#: Far more than any strategy needs. Checked before the body is read.
MAX_BODY_BYTES = 64 * 1024
_JSON = "application/json; charset=utf-8"

#: Every page file, by address. A fixed list, like the dashboard's.
PAGE_FILES: Mapping[str, tuple[str, str]] = {
    "/": ("sandbox.html", "text/html; charset=utf-8"),
    "/sandbox.css": ("sandbox.css", "text/css; charset=utf-8"),
    "/sandbox.js": ("sandbox.js", "text/javascript; charset=utf-8"),
}

#: Units per lot today. The user can change it for a test.
LOT_SIZES = {"NIFTY": 65, "BANKNIFTY": 30}


class _BadRequest(ValueError):
    """The request itself is wrong. The message goes back to the page."""


class _NotFound(LookupError):
    """There is no such strategy, job or trade."""


def _date_range(path: Path) -> dict[str, str] | None:
    """First and last day of a candle file, read from its two ends only."""

    try:
        with path.open("rb") as handle:
            handle.readline()
            first = handle.readline()[:10].decode()
            handle.seek(max(0, path.stat().st_size - 200))
            last = handle.read().decode().strip().splitlines()[-1][:10]
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    return {"first": first, "last": last}


def catalogue() -> dict[str, Any]:
    """Everything the page needs to draw its menus."""

    return {
        "version": strategy_spec.VERSION,
        "instruments": [
            {
                "id": name,
                "lot_size": LOT_SIZES[name],
                "options": name == strategy_spec.OPTION_INSTRUMENT,
                "range": _date_range(path),
            }
            for name, path in CANDLE_FILES.items()
        ],
        "timeframes": list(TIMEFRAMES),
        "indicators": [
            {
                "id": item.id,
                "label": item.label,
                "group": item.group,
                "note": item.note,
                "params": [
                    {
                        "name": p.name,
                        "label": p.label,
                        "default": p.default,
                        "min": p.minimum,
                        "max": p.maximum,
                        "step": p.step,
                    }
                    for p in item.params
                ],
                "lines": [{"key": key, "label": label} for key, label in item.lines],
            }
            for item in CATALOG.values()
        ],
        "limits": {
            "rules": strategy_spec.MAX_RULES,
            "ago": strategy_spec.MAX_AGO,
            "name": strategy_spec.MAX_NAME,
            "strikes": strategy_spec.STRIKE_BAND,
            "varied": MAX_SETTINGS,
            "compared": MAX_COMPARED,
        },
        "examples": load_examples(),
    }


class _SandboxHTTPServer(_LoopbackHTTPServer):
    """The dashboard's loopback-only server, plus what the sandbox's requests need."""

    def __init__(self, port: int, workbench: Workbench, store: StrategyStore) -> None:
        """Open the port and read the page's files into memory.

        With port 0 the system picks a free one, which the tests use. The names this server
        answers to contain the port, so they can only be written down once it is known.
        """

        self.workbench = workbench
        self.store = store
        super().__init__(
            (DASHBOARD_BIND_HOST, port), SandboxRequestHandler, publisher=None, log=logger, allowed_hosts=frozenset()
        )
        bound = int(self.server_address[1])
        self.allowed_hosts = frozenset({f"{DASHBOARD_BIND_HOST}:{bound}", f"localhost:{bound}"})
        self.url = f"http://{DASHBOARD_BIND_HOST}:{bound}/"
        for address, (name, kind) in PAGE_FILES.items():
            path = ASSETS_DIR / name
            if path.is_file():
                self.assets[address] = (path.read_bytes(), kind)
            else:
                logger.warning("The page file %s is missing, so the sandbox page will not load.", path)


class SandboxRequestHandler(DashboardRequestHandler):
    """Reuses the dashboard's host check, origin check, security headers and quiet logging."""

    server: _SandboxHTTPServer

    # -- answering ---------------------------------------------------------
    def _json(self, document: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send a document. ``allow_nan=False`` turns a stray NaN into an error here, because
        browsers cannot read one.
        """

        body = json.dumps(document, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._send(status, body, _JSON, Cache_Control="no-store")

    def _answer(self, routes: Mapping[str, Callable[[], Any]], address: str) -> None:
        """Run one route and turn whatever it raises into a short message for the page."""

        route = routes.get(address)
        if route is None:
            self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            self._json(route())
        except Busy as busy:
            self._json({"error": str(busy)}, HTTPStatus.CONFLICT)
        except _NotFound as missing:
            self._json({"error": str(missing)}, HTTPStatus.NOT_FOUND)
        except (SpecError, _BadRequest) as refused:
            self._json({"error": str(refused)}, HTTPStatus.BAD_REQUEST)
        except Exception:  # noqa: BLE001 - the page must hear about any failure
            # A full disk, or a file another program holds open. Without an answer the page
            # could only guess that the sandbox had stopped.
            logger.exception("A sandbox request failed: %s", address)
            self._json(
                {"error": "That did not work. The details are in the sandbox window."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    # -- reading -----------------------------------------------------------
    def do_GET(self) -> None:
        """Serve the page's own files and the read-only addresses."""

        if not self._host_is_allowed():
            self._plain(HTTPStatus.FORBIDDEN, "The sandbox serves localhost only.\n")
            return
        address = urlsplit(self.path).path
        if address in self.server.assets:
            body, kind = self.server.assets[address]
            self._send(HTTPStatus.OK, body, kind, Cache_Control="no-store")
            return
        self._answer(
            {
                "/api/sandbox/catalogue": catalogue,
                "/api/sandbox/strategies": self.server.store.names,
                "/api/sandbox/strategy": self._saved_strategy,
                "/api/sandbox/job": self._job_state,
                "/api/sandbox/result": self._job_result,
                "/api/sandbox/trade": self._trade,
            },
            address,
        )

    def _query(self, name: str) -> str:
        """One value from the address, or an empty text when it is not there."""

        return (parse_qs(urlsplit(self.path).query).get(name) or [""])[0]

    def _saved_strategy(self) -> dict[str, Any]:
        """The strategy named by ``?id=``. The id is looked up among the saved ones, never used as
        a path.
        """

        document = self.server.store.load(self._query("id"))
        if document is None:
            raise _NotFound("There is no saved strategy with that name any more.")
        return document

    def _job(self) -> Any:
        """The job named by ``?id=``, or "not found" once newer jobs have pushed it out."""

        job = self.server.workbench.job(self._query("id"))
        if job is None:
            raise _NotFound("That run is no longer available. Run it again.")
        return job

    def _job_state(self) -> dict[str, Any]:
        """How far a job is. Small, because the page asks for it several times a second."""

        job = self._job()
        return {"state": job.state, "step": job.step, "done": job.done, "total": job.total, "error": job.error}

    def _job_result(self) -> dict[str, Any]:
        """The finished result of a job. Asked for once, when the job is done."""

        result = self._job().result
        if result is None:
            raise _NotFound("That run has no result.")
        return result

    def _trade(self) -> dict[str, Any]:
        """The chart of trade ``?n=``, counted from 1."""

        number = self._query("n")
        chart = self.server.workbench.chart(self._query("id"), int(number)) if number.isdecimal() else None
        if chart is None:
            raise _NotFound("That trade is no longer available. Run the backtest again.")
        return chart

    # -- doing -------------------------------------------------------------
    def do_POST(self) -> None:
        """Start work or change a saved strategy, for this server's own page only."""

        if not self._host_is_allowed():
            self._plain(HTTPStatus.FORBIDDEN, "The sandbox serves localhost only.\n")
            return
        if not self._origin_is_ours():
            self._plain(HTTPStatus.FORBIDDEN, "Cross-origin requests are refused.\n")
            return
        # A plain web form cannot send this type, and a script on another site cannot send
        # it without first asking permission, which this server never gives.
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            self._plain(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send application/json.\n")
            return
        length = self.headers.get("Content-Length") or ""
        if not length.isdecimal():
            self._plain(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required.\n")
            return
        if int(length) > MAX_BODY_BYTES:
            self.close_connection = True  # the unread body must not be parsed as a request
            self._plain(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large.\n")
            return
        try:
            body = json.loads(self.rfile.read(int(length)))
        except (ValueError, RecursionError):
            body = None
        if not isinstance(body, dict):
            self._json({"error": "The request is not readable."}, HTTPStatus.BAD_REQUEST)
            return
        workbench, store = self.server.workbench, self.server.store
        self._answer(
            {
                "/api/sandbox/run": lambda: {"job": workbench.start_run(body.get("strategy"))},
                "/api/sandbox/check": lambda: {
                    "job": workbench.start_check(body.get("strategy"), _texts(body, "settings"))
                },
                "/api/sandbox/compare": lambda: {"job": self._compare(body)},
                "/api/sandbox/cancel": lambda: {"cancelled": workbench.cancel(str(body.get("id")))},
                "/api/sandbox/describe": lambda: _described(body.get("strategy")),
                "/api/sandbox/save": lambda: {"id": store.save(body.get("strategy"))},  # type: ignore[arg-type]
                "/api/sandbox/delete": lambda: {"deleted": store.delete(str(body.get("id")))},
            },
            urlsplit(self.path).path,
        )

    def _compare(self, body: Mapping[str, Any]) -> str:
        """Load the chosen strategies and start the comparison. A strategy deleted in another tab
        is reported, not skipped.
        """

        documents = [self.server.store.load(strategy_id) for strategy_id in _texts(body, "ids")]
        if None in documents:
            raise _NotFound("One of those strategies is no longer saved.")
        found = [document for document in documents if document is not None]
        return self.server.workbench.start_compare(found, str(body.get("start") or ""), str(body.get("end") or ""))


def _texts(body: Mapping[str, Any], name: str) -> list[str]:
    """A list of short texts from the request."""

    values = body.get(name)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise _BadRequest("The request is not readable.")
    return values


def _described(document: Any) -> dict[str, Any]:
    """The strategy in words, and the settings the overfitting check can vary."""

    spec = parse_strategy(document)
    return {
        "rules": describe(spec),
        "settings": [
            {"key": item.key, "label": item.label, "values": item.neighbours()} for item in settings_of(document)
        ],
    }


def start_server(
    port: int = DEFAULT_PORT, *, workbench: Workbench | None = None, store: StrategyStore | None = None
) -> _SandboxHTTPServer:
    """Open the port. Raises OSError when it is taken. Call `serve_forever` on the result."""

    return _SandboxHTTPServer(port, workbench or Workbench(), store or StrategyStore())


def step_aside() -> None:
    """Ask the system to run this program after everything else.

    The trading runner may be busy on the same computer, and a backtest can wait.
    """

    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            # Exists everywhere except on Windows, which took the other branch.
            os.nice(10)  # type: ignore[attr-defined, unused-ignore]
            return
        kernel = windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        below_normal = 0x4000
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), below_normal)
    except (OSError, AttributeError):
        logger.info("Could not lower this program's priority; it still works.")


def main(argv: list[str] | None = None) -> int:
    """``python algo.py sandbox``: serve the page until Ctrl+C."""

    parser = argparse.ArgumentParser(
        prog="algo.py sandbox", description="Build strategies and backtest them in the browser."
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Local port (default {DEFAULT_PORT})")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    protect_process_output()
    step_aside()
    try:
        server = start_server(args.port)
    except (OSError, OverflowError) as error:
        logger.error(
            "Could not open port %s (%s). The sandbox may already be running; otherwise try --port 8789.",
            args.port,
            error,
        )
        return 1
    logger.info("Strategy sandbox ready: open %s in your browser. Press Ctrl+C here to stop it.", server.url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        logger.info("Strategy sandbox stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
