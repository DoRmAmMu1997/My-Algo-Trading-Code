"""Keeps the Sandbox page's sample answers shaped like the server's real ones.

The page's own tests (`frontend/tests/sandbox/`) run without Python, on answers stored in
`frontend/tests/fixtures/sandbox_answers.json`. If the server renames a field, those tests
would go on passing against the old name while the real page breaks. This test compares the
stored file with what the engine produces today: every field, and the type of every value.

After a deliberate change, rewrite the file and then run the page's tests:

    python tests/strategy_sandbox/test_sandbox_page_answers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # when run as a script, to rewrite the file
    sys.path.insert(0, str(ROOT))

from strategy_sandbox import robustness, sandbox_server  # noqa: E402
from strategy_sandbox.candle_store import IndexCandles  # noqa: E402
from strategy_sandbox.results_report import build_report  # noqa: E402
from strategy_sandbox.strategy_spec import parse_strategy  # noqa: E402
from strategy_sandbox.trade_chart import trade_chart  # noqa: E402
from strategy_sandbox.trade_simulator import simulate  # noqa: E402
from tests.strategy_sandbox.sandbox_support import business_days, cross_strategy, minute_frame  # noqa: E402

FIXTURE = ROOT / "frontend" / "tests" / "fixtures" / "sandbox_answers.json"


def answers() -> dict[str, Any]:
    """One real answer per address, on a few weeks of made-up candles."""

    candles = IndexCandles(minute_frame(business_days("2026-01-05", 30)))
    document = cross_strategy(timeframe=5)

    def run(changed: dict[str, Any]) -> Any:
        """Replay one document on those candles."""

        return simulate(parse_strategy(changed), candles)

    simulation = run(document)
    catalogue = sandbox_server.catalogue()
    for instrument in catalogue["instruments"]:
        # The real range depends on what has been downloaded on this computer.
        instrument["range"] = {"first": "2021-11-01", "last": "2026-12-24"}
    keys = ["ema.period=10", "ema.period=25"]
    return {
        "catalogue": catalogue,
        "describe": sandbox_server._described(document),
        "report": build_report(simulation),
        "check": robustness.check(document, keys, run, lambda _done, _total: None),
        "trade": trade_chart(simulation, 2, None),
    }


def shape(value: Any) -> Any:
    """A value with its contents replaced by types. A list is described by its first entry."""

    if isinstance(value, dict):
        return {key: shape(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [shape(value[0])] if value else []
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return type(value).__name__
    return "number"


def test_the_pages_sample_answers_have_todays_shape():
    """If this fails, the server's answers changed. Look at the page, then write the file again as
    described at the top.
    """

    stored = json.loads(FIXTURE.read_text(encoding="utf-8"))
    today = json.loads(json.dumps(answers(), allow_nan=False))
    # The menus must match word for word: the page is tested on finding them by name.
    assert stored["catalogue"] == today["catalogue"]
    for name, answer in today.items():
        assert shape(stored[name]) == shape(answer), name


if __name__ == "__main__":
    text = json.dumps(answers(), separators=(",", ":"), allow_nan=False)
    FIXTURE.write_text(text + "\n", encoding="utf-8", newline="\n")
