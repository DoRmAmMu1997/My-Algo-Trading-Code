"""Shared loader and fixtures for the split runner test suites.

WHY THIS FILE EXISTS
--------------------
The runner's tests used to be one 18,000-line file. They now live next to the
module each one exercises (``tests/trading_runtime/...`` mirrors
``trading_runtime/...``), but they must all share ONE copy of the runner. This
module is that copy. Importing it (each test file does
``from tests.trading_runtime.runtime_test_support import ...``) runs the steps
below ONCE per process, because Python caches an imported module:

1. Load ``nifty_multi_strategy_master.py`` (the facade) under the name
   ``master_file``, with ``dhanhq.dhanhq`` patched so no test can reach the real
   SDK, and with ``SL_HUNTING_ENABLED`` switched on for the load only so the
   SL Hunting worker tests run in CI too.
2. Keep ``dependencies/.env`` out of the suite (``_isolated_from_dotenv``), so a
   machine's private ``.env`` can neither leak into ``os.environ`` nor change
   import-time constants.
3. Load the standalone Flattrade adapter and diagnostic for their offline tests.

It also holds the pieces several test files need: ``setUpModule`` /
``tearDownModule`` (each test file re-binds them, because unittest and pytest
look them up by name on the TEST module), shared fakes such as
``_FakeShoonya``, and the verbose ``_run_with_logging`` runner used by
``python -m tests.trading_runtime.<...>.test_<name>``.

It is not a test file itself (no ``test_`` prefix), so pytest never collects it.
"""

import importlib
import importlib.util
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from dependencies.broker_contract import BrokerQueryResult, OrderResult, OrderStatus

# =============================================================================
# DYNAMIC MODULE IMPORT
# =============================================================================
# The runner is loaded by FILE PATH with 'importlib' rather than with a plain
# `import`. That lets this file choose the moment it loads -- after the fake
# broker SDK is in place and the real `.env` is kept out -- and the name it gets.
#
# This suite lives under "tests/", so every path below is anchored on the
# REPOSITORY ROOT rather than on this file's own folder.
REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = REPO_ROOT / "trading_runtime"
file_path = REPO_ROOT / "nifty_multi_strategy_master.py"
spec = importlib.util.spec_from_file_location("master_file", file_path)
master_file = importlib.util.module_from_spec(spec)
sys.modules["master_file"] = master_file

# =============================================================================
# KEEPING dependencies/.env OUT OF THE SUITE
# =============================================================================
# Several repository modules call load_dotenv() on dependencies/.env as they are
# imported. Every repository import below goes through _isolated_from_dotenv, and
# the environment is snapshotted before the first and after the last, so a guard
# can prove the tests were handed back exactly the environment they started with.
_ENV_BEFORE_REPO_IMPORTS = dict(os.environ)
_DOTENV_ISOLATED_LOADS: list[str] = []


@contextmanager
def _isolated_from_dotenv(name: str, env: dict[str, str] | None = None):
    """Run a repository module's import as if dependencies/.env did not exist.

    The master, dhan_execution and flattrade_execution all call load_dotenv() at
    IMPORT time. Unguarded, that did two separate things on the trading machine,
    and CI -- which has no .env -- saw neither:

    * it copied the operator's whole .env (flags and broker credentials alike)
      into os.environ for every test that followed; and
    * it let those values decide the modules' import-time CONSTANTS, so a test
      could pass in CI and fail on the operator's box, or the other way round.

    Measured 2026-09-23 with a throwaway .env of 616 placeholder keys: all 616
    leaked into os.environ and 21 tests changed outcome. Stubbing load_dotenv
    stops the file being read at all; patch.dict restores the environment
    exactly, and carries any value a load genuinely needs via ``env``.
    """
    _DOTENV_ISOLATED_LOADS.append(name)
    with patch.dict(os.environ, env or {}), patch("dotenv.load_dotenv", return_value=False):
        yield


# =============================================================================
# MOCKING (FAKE DATA) FOR SAFE TESTING
# =============================================================================
# We do not want our tests to accidentally place real trades or connect to
# the DhanHQ API. So we "mock" (fake) the API connections.
# The patch of 'dhanhq.dhanhq' completely disables the real SDK while the
# script loads.
#
# SL_HUNTING_ENABLED is switched on for the LOAD only, so the master imports the
# optional SL Hunting modules and their worker tests actually run. Until this was
# added they ran only on a machine whose private dependencies/.env happened to
# switch the agent on -- CI has no .env, so every one of them skipped there, under
# a message blaming missing packages that were in fact installed. Production is
# unaffected: the master reads the flag ONCE, into a module constant at import,
# its default stays off, and the environment is restored the moment the load
# finishes. The .env is not read during the load at all (see _isolated_from_dotenv
# above), so every environment agrees.
_SL_HUNTING_ENV_BEFORE_LOAD = os.environ.get("SL_HUNTING_ENABLED")
with (
    _isolated_from_dotenv(
        "master_file",
        {"DHAN_CLIENT_CODE": "test", "DHAN_TOKEN_ID": "test", "SL_HUNTING_ENABLED": "true"},
    ),
    patch("dhanhq.dhanhq"),
):
    try:
        # We execute the file so that all classes and functions become available
        spec.loader.exec_module(master_file)
    except Exception as e:
        print(f"Failed to load master_file for testing: {e}")
# Read back the moment the load ends, not later, so the guard below pins what THIS
# loader put back, independent of anything imported after it. (Before the Flattrade
# imports were isolated too, a later load_dotenv() re-read .env on the operator's
# machine, which made the live environment the wrong thing to check.)
_SL_HUNTING_ENV_AFTER_LOAD = os.environ.get("SL_HUNTING_ENABLED")


def _sl_hunting_skip_reason() -> str:
    """Why the SL Hunting worker is missing -- the actual cause, never a guess.

    The old messages all blamed claude-agent-sdk / pydantic being absent, when the
    real cause was nearly always the flag being off. Only pydantic is needed at
    import (the Claude Agent SDK loads lazily, at decision time), so a genuine
    import failure and a switched-off flag are different problems with different
    fixes, and the skip should name the right one.
    """
    if not hasattr(master_file, "SL_HUNTING_ENABLED"):
        return "SL Hunting worker unavailable: the master module itself failed to load"
    if not master_file.SL_HUNTING_ENABLED:
        return (
            "SL Hunting worker unavailable: SL_HUNTING_ENABLED is off, so the master "
            "never imported the SL Hunting modules"
        )
    return (
        "SL Hunting worker unavailable: SL_HUNTING_ENABLED is on but the SL Hunting "
        "modules failed to import -- the master logged the cause at load as "
        "'SL Hunting AI Agent unavailable (...)'"
    )


SL_HUNTING_SKIP_REASON = _sl_hunting_skip_reason()


_LTP_WAIT_PATCHER = None


def setUpModule():
    """Collapse the first-tick wait for the whole suite.

    MAT-113 makes every worker subscribe a leg and then wait up to
    MARKET_DATA_LTP_WAIT_SECONDS for the feed's first tick. Tests drive fake
    brokers that never tick, so each entry that legitimately fails to find a price
    would sit through that wait for real -- it took the suite from 7s to 54s. The
    wait's own behaviour is covered directly by
    TestSLHuntingBnfMirror.test_mirror_waits_for_a_late_first_tick, which passes
    an explicit wait_seconds and is therefore unaffected by this patch.
    """
    global _LTP_WAIT_PATCHER
    _LTP_WAIT_PATCHER = patch.object(master_file, "MARKET_DATA_LTP_WAIT_SECONDS", 0.0)
    _LTP_WAIT_PATCHER.start()


def tearDownModule():
    """Undo ``setUpModule``: restore the real first-tick LTP wait."""
    if _LTP_WAIT_PATCHER is not None:
        _LTP_WAIT_PATCHER.stop()


# The Flattrade helper is loaded separately so its low-level REST behaviour can
# be tested without starting the master runner or making any network requests.
flattrade_file_path = REPO_ROOT / "dependencies" / "flattrade_api" / "flattrade_execution.py"
flattrade_module = None
if flattrade_file_path.is_file():
    flattrade_spec = importlib.util.spec_from_file_location(
        "flattrade_execution_under_test", flattrade_file_path
    )
    flattrade_module = importlib.util.module_from_spec(flattrade_spec)
    sys.modules["flattrade_execution_under_test"] = flattrade_module
    with _isolated_from_dotenv("flattrade_execution_under_test"):
        flattrade_spec.loader.exec_module(flattrade_module)

flattrade_diagnostic_path = (
    REPO_ROOT
    / "dependencies"
    / "flattrade_api"
    / "diagnose_flattrade_symbol.py"
)
flattrade_diagnostic_module = None
if flattrade_diagnostic_path.is_file():
    flattrade_diagnostic_spec = importlib.util.spec_from_file_location(
        "diagnose_flattrade_symbol_under_test", flattrade_diagnostic_path
    )
    flattrade_diagnostic_module = importlib.util.module_from_spec(
        flattrade_diagnostic_spec
    )
    sys.modules["diagnose_flattrade_symbol_under_test"] = flattrade_diagnostic_module
    # The diagnostic imports its sibling module by name, just like a standalone
    # invocation. Temporarily expose the already-loaded, network-free test copy.
    with (
        patch.dict(sys.modules, {"flattrade_execution": flattrade_module}),
        _isolated_from_dotenv("diagnose_flattrade_symbol_under_test"),
    ):
        flattrade_diagnostic_spec.loader.exec_module(flattrade_diagnostic_module)

# The last module-level repository import. What the guards compare against.
_ENV_AFTER_REPO_IMPORTS = dict(os.environ)


# =============================================================================
# TEST SUITE: SHOONYA LIVE-TRADING TOGGLE
# =============================================================================
class _FakeShoonya:
    """A stand-in for the active `execution_client` that records calls instead of
    hitting the broker.
    - `fail_on(symbol, side)` simulates an order reject on a specific leg.
    - `resolve_returns` overrides the resolved Shoonya symbol; pass "" to simulate
      a symbol-master resolution miss."""

    def __init__(
        self,
        fail_on=None,
        resolve_returns=None,
        result_status=OrderStatus.FILLED,
        fill_prices=None,
    ):
        """A fake broker for order-path tests. ``fill_prices`` are handed out one per filled order;
        ``fail_on(symbol, side)`` makes chosen orders fail; ``result_status`` forces an outcome.
        """
        self.calls = []      # (shoonya_symbol, side, quantity)
        self.order_tags = []
        self.resolved = []   # (underlying, option_type, strike)
        self._fail_on = fail_on or (lambda symbol, side: False)
        self._resolve_returns = resolve_returns
        self._result_status = result_status
        self._fill_prices = list(fill_prices or [])

    def resolve_option_symbol(self, underlying, expiry, option_type, strike,
                              exchange_segment="NFO"):
        """Map the runner's option leg to a fake broker symbol."""
        self.resolved.append((underlying, option_type, float(strike)))
        if self._resolve_returns is not None:
            return self._resolve_returns
        return f"SHOONYA-{underlying}-{int(strike)}-{option_type}"

    def place_market_order(self, symbol, side, quantity,
                           exchange_segment="NFO", product_type="INTRADAY",
                           *, order_tag=""):
        """Record the order and answer like a real adapter would (a filled, failed or forced result)."""
        self.calls.append((symbol, side, quantity))
        self.order_tags.append(order_tag)
        status = (
            OrderStatus.REJECTED
            if self._fail_on(symbol, side)
            else self._result_status
        )
        if callable(status):
            status = status(symbol, side)
        filled = {
            OrderStatus.FILLED: int(quantity),
            OrderStatus.PARTIAL: max(1, int(quantity) // 2),
            OrderStatus.REJECTED: 0,
            OrderStatus.UNKNOWN: 0,
        }[status]
        return OrderResult(
            order_id=f"ORD-{len(self.calls)}",
            requested_quantity=int(quantity),
            filled_quantity=filled,
            remaining_quantity=int(quantity) - filled,
            status=status,
            broker_state=status.value,
            reason=f"simulated {status.value.lower()} outcome",
            average_fill_price=(
                float(self._fill_prices[len(self.calls) - 1])
                if len(self._fill_prices) >= len(self.calls)
                else 0.0
            ),
        )

    def extract_order_id(self, resp):
        """Return the order id carried in a placement result."""
        return resp.order_id if isinstance(resp, OrderResult) else ""


# =============================================================================
# CUSTOM TEST RUNNER — per-test pass/fail log + final pretty summary
# =============================================================================
# Goal: when running this file (either via `python file.py` OR `python -m
# unittest file`) always show one line per test with PASS/FAIL/ERROR, and a
# final summary table that counts the totals.
#
# Why this exists:
# - `unittest.main(verbosity=2)` only prints verbose output when the file is
#   run directly. `python -m unittest` defaults to verbosity 1 (dots) unless
#   the user remembers to pass `-v`. The runner below forces verbosity 2 in
#   both invocation modes.
# - The standard `Ran N tests / OK` line is fine, but a per-test status list
#   (saved to disk too) is much more useful when scanning a long run.

class _LoggingTestResult(unittest.TextTestResult):
    """
    `TextTestResult` subclass that also records each test's outcome in a list
    so we can render a final summary table. Verbose per-test output is still
    delegated to the parent class (it prints the `... ok` / `... FAIL` line
    using `verbosity=2`).
    """

    def __init__(self, *args, **kwargs):
        """Start an empty list of per-test outcomes."""
        super().__init__(*args, **kwargs)
        # Each entry: {"name": "TestClass.test_method", "status": "PASS" | "FAIL" | "ERROR" | "SKIP"}
        self.outcomes: list[dict] = []

    def _record(self, test, status: str) -> None:
        """Remember one test's id and its PASS/FAIL/ERROR/SKIP status."""
        self.outcomes.append({"name": test.id(), "status": status})

    def addSuccess(self, test):
        """Record a pass (after the normal verbose output)."""
        super().addSuccess(test)
        self._record(test, "PASS")

    def addFailure(self, test, err):
        """Record a failure (after the normal verbose output)."""
        super().addFailure(test, err)
        self._record(test, "FAIL")

    def addError(self, test, err):
        """Record an error (after the normal verbose output)."""
        super().addError(test, err)
        self._record(test, "ERROR")

    def addSkip(self, test, reason):
        """Record a skip (after the normal verbose output)."""
        super().addSkip(test, reason)
        self._record(test, "SKIP")


def _print_final_summary(result: _LoggingTestResult) -> None:
    """Render a counts table + per-test status list at the end of a run."""
    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0, "SKIP": 0}
    for outcome in result.outcomes:
        counts[outcome["status"]] += 1
    total = sum(counts.values())

    print("\n" + "=" * 72)
    print("PER-TEST RESULTS")
    print("=" * 72)
    for outcome in result.outcomes:
        # Right-pad the status so the test names align in a column.
        print(f"  {outcome['status']:<6} {outcome['name']}")

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  Total tests run : {total}")
    print(f"  Passed          : {counts['PASS']}")
    print(f"  Failed          : {counts['FAIL']}")
    print(f"  Errored         : {counts['ERROR']}")
    print(f"  Skipped         : {counts['SKIP']}")
    print(f"  Overall         : {'OK' if result.wasSuccessful() else 'FAILED'}")
    print("=" * 72)


def _run_with_logging(module) -> bool:
    """Run every test in ``module`` with verbose output and a summary."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(module)
    runner = unittest.TextTestRunner(verbosity=2, resultclass=_LoggingTestResult)
    result = runner.run(suite)
    _print_final_summary(result)
    return result.wasSuccessful()


_TREND_DAY_CANDIDATE = {
    "eligible": True,
    "reason": "eligible",
    "direction": "LONG",
    "bar_start": "2026-08-03T11:30:00",
    "entry": 100.0,
    "stop": 95.0,
    "confluence_score": 2,
}


# =============================================================================
# FIXTURES SHARED ACROSS TEST FILES
# =============================================================================
# These began life nested inside one test class. Tests in other files use them
# too, so they live here; the original classes keep their old attribute names
# (e.g. `TestStartupLiveExposureWiring._Worker`) as aliases.

class _LiveGateWorker:
    """A minimal worker for the live-gate tests: just the attributes those checks read.

    It starts with ``live_trading=True`` on purpose, so a test proves the startup helper
    clears it first instead of trusting a constructor default.
    """
    def __init__(self, strategy_name: str) -> None:
        self.strategy_name = strategy_name
        # Starting true makes the test prove that the startup helper first
        # clears stale state rather than relying on constructor defaults.
        self.live_trading = True
        # Like every normal strategy: it has a live order path.
        self.paper_only = False
        self.lots = 1
        self.max_loss = 5500.0
        self.trading_start_hour = 9
        self.trading_start_minute = 15
        self.square_off_hour = 15
        self.square_off_minute = 15


class _LiveGateClient:
    """A fake broker for startup-arming tests. It records every READ (login, preload, orders,
    positions), fails the test if a read happens after any worker went live, and fails it
    outright if startup tries to place, cancel or recover anything.
    """
    def __init__(
        self,
        workers,
        *,
        orders,
        positions,
        login_ok: bool = True,
        preload_ok: bool = True,
    ) -> None:
        self.workers = workers
        self.orders = orders
        self.positions = positions
        self.login_ok = login_ok
        self.preload_ok = preload_ok
        self.calls = []
        self.mutations = []

    def _record_read(self, name: str) -> None:
        """Log a read, and fail if any worker is already live when it happens."""
        # Login, preload and both reconciliation reads must all happen while
        # every strategy is still paper-only.
        if any(worker.live_trading for worker in self.workers):
            raise AssertionError(f"{name} ran after a live worker was enabled")
        self.calls.append(name)

    def ensure_logged_in(self):
        """Pretend to log in; returns ``login_ok``."""
        self._record_read("login")
        return self.login_ok

    def preload_scrip_master(self):
        """Pretend to load the scrip master; returns ``preload_ok``."""
        self._record_read("preload")
        return self.preload_ok

    def list_open_orders(self):
        """Return the canned open-orders answer."""
        self._record_read("orders")
        return self.orders

    def list_open_positions(self):
        """Return the canned open-positions answer."""
        self._record_read("positions")
        return self.positions

    def place_market_order(self, *args, **kwargs):
        """Startup must never place an order: fail the test."""
        self.mutations.append("place_market_order")
        raise AssertionError("startup must not place orders")

    def cancel_order(self, *args, **kwargs):
        """Startup must never cancel an order: fail the test."""
        self.mutations.append("cancel_order")
        raise AssertionError("startup must not cancel orders")

    def recover(self, *args, **kwargs):
        """Startup must never recover broker state: fail the test."""
        self.mutations.append("recover")
        raise AssertionError("startup must not recover broker state")


class _FixedBrokerBooks:
    """A logged-in broker whose two books are fixed. It can place nothing."""

    is_logged_in = True

    def __init__(self, positions=(), orders=()):
        """Fix the broker's open positions and open orders for the whole test."""
        self._positions = tuple(positions)
        self._orders = tuple(orders)

    def list_open_orders(self):
        """Return the fixed open orders as a successful broker read."""
        return BrokerQueryResult.success(self._orders)

    def list_open_positions(self):
        """Return the fixed open positions as a successful broker read."""
        return BrokerQueryResult.success(self._positions)


def _calls_by_function(called_name):
    """{function name: [call nodes]} for every call to ``called_name`` in the runner."""
    import ast

    root = Path(master_file.ROOT_DIR)
    trees = [
        ast.parse(path.read_text(encoding="utf-8"))
        for package_dir in (
            root / "trading_runtime",
            root / "trading_runtime" / "runner",
            root / "trading_runtime" / "workers",
        )
        for path in package_dir.glob("*.py")
    ]
    found = {}
    for function in (node for tree in trees for node in ast.walk(tree)):
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == called_name
            ):
                found.setdefault(function.name, []).append(node)
    return found
