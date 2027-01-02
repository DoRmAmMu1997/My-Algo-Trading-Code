"""Enforce MAT-110's per-module branch-enabled coverage budgets.

Coverage.py's ``percent_covered`` combines statements and measured branch exits.
The CI run enables branch measurement globally, then this script applies stricter
budgets to the live-money safety core and each broker adapter.

Why this script exists at all: Coverage.py has exactly ONE global
``fail_under`` setting (pyproject pins it to the repository's 79% floor),
so the stricter 90%/80% per-module budgets have to be enforced from the JSON
report by hand.  The split is deliberate -- the global floor stops overall
erosion, while these budgets stop a specific safety module from quietly losing
its tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SAFETY_THRESHOLDS = {
    "dependencies/broker_contract.py": 90.0,
    "dependencies/execution_ledger.py": 90.0,
    "dependencies/startup_exposure.py": 90.0,
    "dependencies/trading_lifecycle.py": 90.0,
    "dependencies/market_data_health.py": 90.0,
    # Websocket tick-to-bar helpers feed the same live frames/LTP cache as the
    # REST producer, so they carry the same data-safety budget.
    "dependencies/tick_bar_builder.py": 90.0,
    "dependencies/next_open_entry.py": 90.0,
    "dependencies/risk_sizing.py": 90.0,
    # Exchange freeze-limit arithmetic: an off-by-one here means a live order
    # the exchange rejects, which this runner would treat as a paper fallback.
    "dependencies/order_splitting.py": 90.0,
    # MAT-108's redaction layer is data-safety code: a regression here leaks
    # credentials into logs, so it carries the same 90% budget.
    "dependencies/secret_redaction.py": 90.0,
    # The crash-durable session state IS the recovery path for a session that
    # dies before publishing results. A regression here is silent until the
    # day it matters, so it carries the data-safety budget.
    "dependencies/session_state.py": 90.0,
    # The dashboard's PURE half: it decides which trades closed and when each
    # open one started, so a defect here shows an operator a wrong entry time
    # or a wrong P&L beside a real position. It has no I/O and no threads, so
    # a high budget is cheap to honour. Its transport sibling
    # (dashboard_server.py) is deliberately NOT listed -- socket-bound code
    # has branches that cannot honestly be covered, and a budget you cannot
    # meet is worse than none.
    "dependencies/dashboard_snapshot.py": 90.0,
    # The chart's indicator maths. A defect here draws a CPR level or a
    # stochastic in the wrong place beside real positions, and it is pure
    # pandas with no I/O, so the budget is cheap to honour.
    "dependencies/dashboard_indicators.py": 90.0,
    # The rolling-window rate limiter, hoisted out of the Flattrade and Dhan
    # adapters (2026-09-02). It sits directly in front of every live broker
    # request those two make: if it under-counts, orders breach the broker's
    # published limits; if it over-waits, a trading decision goes stale. Given
    # its own row here so the code cannot escape a budget by moving files --
    # the exact failure this dict's header warns about.
    "dependencies/broker_rate_limit.py": 90.0,
    # The position-group monitor places real closing orders on carried
    # positions (docs/adr/0022); its decision logic and the file model that
    # feeds it are execution-safety code.
    "dependencies/position_group_monitor.py": 90.0,
    "dependencies/position_groups.py": 90.0,
    # The only memory of trades that stay open for days (docs/adr/0029): a defect here
    # forgets a position or brings a closed one back.
    "dependencies/swing_book.py": 90.0,
}

# EVERY live execution adapter belongs in this dict. A broker added without a
# row here silently escapes the "80% per broker adapter" policy that
# CLAUDE.md/AGENTS.md promise (exactly what happened when the Dhan adapter
# first landed), so treat this list as part of adding a broker.
BROKER_THRESHOLDS = {
    "dependencies/kotak_api/kotak_execution.py": 80.0,
    "dependencies/shoonya_api/shoonya_execution.py": 80.0,
    "dependencies/flattrade_api/flattrade_execution.py": 80.0,
    "dependencies/dhan_api/dhan_execution.py": 80.0,
    # Zerodha and mStock: LIVE_BROKER choices, and the brokers the
    # position-group monitor closes carried positions through.
    "dependencies/zerodha_api/zerodha_execution.py": 80.0,
    "dependencies/mstock_api/mstock_execution.py": 80.0,
}


def _portable_path(value: str) -> str:
    """Normalize Coverage.py paths from Windows or POSIX runners."""
    return str(value).replace("\\", "/").lstrip("./")


def evaluate_coverage(
    report: dict[str, Any],
    *,
    safety_thresholds: dict[str, float] | None = None,
    broker_thresholds: dict[str, float] | None = None,
) -> list[str]:
    """Return deterministic failure messages for missing/under-budget modules."""
    files = {
        _portable_path(path): details
        for path, details in (report.get("files") or {}).items()
    }
    thresholds = {
        **(SAFETY_THRESHOLDS if safety_thresholds is None else safety_thresholds),
        **(BROKER_THRESHOLDS if broker_thresholds is None else broker_thresholds),
    }
    failures: list[str] = []
    for raw_path, threshold in sorted(thresholds.items()):
        path = _portable_path(raw_path)
        details = files.get(path)
        if details is None:
            # A renamed/deleted module must FAIL the gate, not silently drop
            # out of it -- otherwise moving a file would retire its budget.
            failures.append(f"{path}: missing from coverage report")
            continue
        summary = details.get("summary") or {}
        if int(summary.get("num_branches", 0)) <= 0:
            # Percent alone can look fine while branch measurement was never
            # switched on (a broken [tool.coverage.run] branch=true would
            # silently weaken every budget). Zero measured branches in modules
            # this size is only ever a measurement failure.
            failures.append(f"{path}: branch data was not measured")
            continue
        measured = float(summary.get("percent_covered", 0.0))
        # The epsilon keeps an exactly-on-budget module passing despite float
        # representation (e.g. a true 80.0 stored as 79.999...).
        if measured + 1e-9 < float(threshold):
            failures.append(
                f"{path}: {measured:.2f}% is below the {float(threshold):.1f}% budget"
            )
    return failures


def main(argv: list[str] | None = None) -> int:
    """Read a ``coverage.json`` report and return 1 if any module is under its budget.

    CI treats a non-zero exit code as a failed step, so returning 1 blocks the merge.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", default="coverage.json")
    args = parser.parse_args(argv)
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    failures = evaluate_coverage(report)
    if failures:
        print("Coverage policy failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Coverage policy passed for all safety and broker modules.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
