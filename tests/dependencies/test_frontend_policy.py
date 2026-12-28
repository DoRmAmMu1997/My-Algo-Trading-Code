"""Rules for the React pages that must hold whatever their own tests say.

Both pages are written in `frontend/` and tested there with Vitest (docs/adr/0027). The
checks here belong on the Python side because they are about the boundary between a page
and the program that serves it, above all the live-money runner: what a page may send, what
is served, and what the browser will let a page load. They need no Node.js.
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from dashboard_server import ASSET_ROUTES, ASSETS_DIR

from strategy_sandbox.sandbox_server import PAGE_FILES

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
LIVE_PAGE = FRONTEND / "src" / "live"


def _sources(folder: Path) -> dict[str, str]:
    """Every JavaScript file under ``folder``, by its path inside it."""

    files = {
        path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(folder.rglob("*"))
        if path.suffix in {".js", ".jsx"}
    }
    assert files, f"no page source found in {folder}; this check would be checking nothing"
    return files


def test_the_live_pages_only_write_is_the_toggle_and_it_lives_in_its_own_file():
    """The page may ask for one thing: a strategy's LIVE/PAPER switch (ADR-0021).

    Everything else on it is read-only, drawings included. A second write would have to
    be added in plain sight, here and in `live_toggle_api.js`.
    """

    writes = {
        name: re.findall(r"""method:\s*["'`](\w+)["'`]""", source)
        for name, source in _sources(LIVE_PAGE).items()
    }
    assert {name: verbs for name, verbs in writes.items() if verbs} == {"live_toggle_api.js": ["POST"]}


def _addresses(bundle: str) -> set[str]:
    """Every server address written in one built file."""

    return set(re.findall(r"/api/[\w/-]+", (ASSETS_DIR / bundle).read_text(encoding="utf-8")))


def test_the_committed_live_page_talks_only_to_the_runners_own_addresses():
    """Checked on the BUILT file, because that is what the runner hands out."""

    assert _addresses("dashboard.js") == {"/api/state", "/api/chart", "/api/history", "/api/live-mode"}


def test_the_sandbox_page_never_talks_to_the_runner():
    """It starts backtests and stores strategies. It must hold no address of the live bot."""

    assert _addresses("sandbox.js") == {"/api/sandbox/"}


def test_every_built_file_is_served_and_every_served_file_is_built():
    """A build that adds a file nobody serves would load a page that is missing a part."""

    built = {path.relative_to(ASSETS_DIR).as_posix() for path in ASSETS_DIR.rglob("*") if path.is_file()}
    live = {filename for filename, _content_type in ASSET_ROUTES.values()}
    sandbox = {filename for filename, _content_type in PAGE_FILES.values()}
    assert not live & sandbox, "each program serves its own page and nothing of the other's"
    # The licences of the bundled packages travel with them but are not a page.
    assert built == live | sandbox | {"third_party_licenses.md"}


class _Scripts(HTMLParser):
    """Reads a page the way a browser does and keeps every script: its attributes and its text."""

    def __init__(self, html: str) -> None:
        """Read ``html`` at once; the result is in ``found``."""

        super().__init__()
        self.found: list[tuple[dict[str, str | None], str]] = []
        self._open = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        """A new tag. The parser has already made its name lower case."""

        if tag == "script":
            self._open = True
            self.found.append((dict(attrs), ""))

    def handle_endtag(self, tag):
        """The script is over; what follows is ordinary page text."""

        if tag == "script":
            self._open = False

    def handle_data(self, data):
        """Text between tags. It may arrive in pieces, so it is added to what is there."""

        if self._open:
            attributes, text = self.found[-1]
            self.found[-1] = (attributes, text + data)


def test_scripts_are_found_however_they_are_written():
    """The check below is only as good as this reader, so an odd spelling must not hide one."""

    page = "<SCRIPT Src='/a.js'></SCRIPT ><script\n>alert(1)</script\t>"
    assert _Scripts(page).found == [({"src": "/a.js"}, ""), ({}, "alert(1)")]


@pytest.mark.parametrize("page", ["index.html", "sandbox.html"])
def test_the_built_page_loads_nothing_the_security_headers_would_block(page):
    """`script-src 'self'` stops inline scripts and every other website's files."""

    html = (ASSETS_DIR / page).read_text(encoding="utf-8")
    scripts = _Scripts(html).found
    assert scripts, "the built page loads no script"
    for attributes, inline in scripts:
        assert inline.strip() == "", "an inline script would be blocked"
        assert re.match(r"/[^/]", attributes.get("src") or ""), attributes
    assert "http" not in html


def test_the_chart_librarys_attribution_stays_on():
    """Lightweight Charts is Apache-2.0; its logo and the footer credit are the attribution."""

    assert "attributionLogo: true" in _sources(FRONTEND / "src" / "shared")["chart_theme.js"]
    assert "Lightweight Charts" in _sources(LIVE_PAGE)["live_page.jsx"]
    assert "## lightweight-charts" in (ASSETS_DIR / "third_party_licenses.md").read_text(encoding="utf-8")


def test_frontend_packages_are_pinned_to_exact_versions():
    """A version range would let a later install build a different page (DEPS-001)."""

    package = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))
    pins = {**package["dependencies"], **package["devDependencies"]}
    assert {name: pin for name, pin in pins.items() if not re.fullmatch(r"\d+\.\d+\.\d+", pin)} == {}
    locked = json.loads((FRONTEND / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    assert {name: locked[f"node_modules/{name}"]["version"] for name in pins} == pins
