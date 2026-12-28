"""Runs backtests in the background, one at a time, for the page to ask about.

A run can take from a tenth of a second to a minute, so the page starts it, asks how far
it is, and fetches the result when it is done. Only one runs at once: it keeps a slow
computer usable, and there is one person looking at the page.
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backtest_files.expired_option_book import day_offset
from dependencies.dashboard_history import HistoryUnavailable
from strategy_sandbox import robustness
from strategy_sandbox.candle_store import CANDLE_FILES, IndexCandles
from strategy_sandbox.premium_store import PremiumStore, PremiumsUnavailable
from strategy_sandbox.results_report import build_report
from strategy_sandbox.strategy_spec import SpecError, StrategySpec, parse_strategy
from strategy_sandbox.trade_chart import trade_chart
from strategy_sandbox.trade_simulator import Cancelled, Simulation, simulate

logger = logging.getLogger(__name__)

#: Finished jobs kept in memory, so a second browser tab can still open its result.
_KEPT_JOBS = 4
MAX_COMPARED = 4

RUNNING, DONE, FAILED, CANCELLED = "running", "done", "failed", "cancelled"


class Busy(RuntimeError):
    """Another job is still running."""


@dataclass
class Job:
    """One piece of work and how far it is."""

    id: str
    state: str = RUNNING
    step: str = "Starting"
    done: int = 0
    total: int = 0
    error: str = ""
    result: dict[str, Any] | None = None
    #: Kept so the page can open the chart of any trade afterwards.
    simulation: Simulation | None = None
    premiums: PremiumStore | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def at(self, step: str, done: int = 0, total: int = 0) -> None:
        """Say what is happening now. Also the moment a cancelled job stops."""

        if self.cancel.is_set():
            raise Cancelled
        self.step, self.done, self.total = step, done, total


class Workbench:
    """Loads prices when first needed, and runs one job at a time on its own thread."""

    def __init__(
        self,
        candle_files: dict[str, Path] | None = None,
        open_premiums: Callable[..., PremiumStore] = PremiumStore.open,
    ) -> None:
        """The two arguments exist for the tests; the defaults are the real downloads."""

        self._candle_files = candle_files or CANDLE_FILES
        self._open_premiums = open_premiums
        self._candles: dict[str, tuple[int, IndexCandles]] = {}
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()

    # -- prices ------------------------------------------------------------
    def _load_candles(self, instrument: str, job: Job) -> IndexCandles:
        """One index's candles, read again when a new download has replaced the file."""

        path = self._candle_files[instrument]
        try:
            changed = path.stat().st_mtime_ns
        except OSError:
            command = f"python algo.py fetch-data --index {instrument.lower()}"
            raise HistoryUnavailable(f"No {instrument} candles were found. Run `{command}` first.") from None
        known = self._candles.get(instrument)
        if known is None or known[0] != changed:
            job.at(f"Reading {instrument} candles")
            known = (changed, IndexCandles.load(path))
            self._candles[instrument] = known
        return known[1]

    def _load_premiums(self, spec: StrategySpec, job: Job) -> PremiumStore | None:
        """The option prices, or None for a strategy that trades the index. Opened once per job and
        kept on it, because the page draws single trades from them later.
        """

        if spec.option is None:
            return None
        if job.premiums is None:
            job.at("Opening option prices")
            job.premiums = self._open_premiums(
                progress=lambda done, total: job.at(
                    "Preparing option prices (needed once after each download)", done, total
                )
            )
        return job.premiums

    def _load(self, spec: StrategySpec, job: Job) -> tuple[IndexCandles, PremiumStore | None]:
        """Everything one strategy needs, loaded or taken from memory. Dates without any candle are
        refused here.
        """

        candles = self._load_candles(spec.instrument, job)
        # Said here, or the page would show a test without trades and blame the entry rules.
        tape = candles.tape
        first = tape.at_or_after(day_offset(spec.start), 0) if spec.start else 0
        last = tape.last_of_session(day_offset(spec.end)) if spec.end else len(tape.session) - 1
        if first > last:
            raise SpecError(
                f"There are no {spec.instrument} candles between these dates. "
                f"The download covers {candles.first_day:%d %b %Y} to {candles.last_day:%d %b %Y}."
            )
        return candles, self._load_premiums(spec, job)

    def _simulate(self, document: Any, job: Job) -> Simulation:
        """Read one document and replay it. The candles come from memory after the first time."""

        spec = parse_strategy(document)
        candles, premiums = self._load(spec, job)
        return simulate(spec, candles, premiums, should_stop=job.cancel.is_set)

    # -- the three kinds of work -------------------------------------------
    def start_run(self, document: Any) -> str:
        """Backtest one strategy."""

        spec = parse_strategy(document)

        def work(job: Job) -> dict[str, Any]:
            """Replay the strategy, then add it up. The page shows the name of each step."""

            self._load(spec, job)
            job.at("Running the backtest")
            job.simulation = self._simulate(document, job)
            job.at("Adding up the results")
            return build_report(job.simulation)

        return self._start(work)

    def start_check(self, document: Any, keys: Sequence[str]) -> str:
        """Run the overfitting check around the named settings."""

        spec = parse_strategy(document)

        def work(job: Job) -> dict[str, Any]:
            """One replay per setting, plus one for each half of the period."""

            # First, so that the progress line below is not replaced by "Opening ...".
            self._load(spec, job)
            return robustness.check(
                document,
                keys,
                lambda changed: self._simulate(changed, job),
                lambda done, total: job.at("Trying nearby settings", done, total),
            )

        return self._start(work)

    def start_compare(self, documents: Sequence[dict[str, Any]], start: str, end: str) -> str:
        """Backtest several strategies over the same dates."""

        if not 2 <= len(documents) <= MAX_COMPARED:
            raise SpecError(f"Choose 2 to {MAX_COMPARED} saved strategies to compare.")
        same_dates = [{**document, "start": start, "end": end} for document in documents]
        for document in same_dates:
            parse_strategy(document)

        def work(job: Job) -> dict[str, Any]:
            """One report after the other, cut down to what the comparison shows."""

            reports = []
            for number, document in enumerate(same_dates):
                job.at(f"Running {document['name']}", number, len(same_dates))
                report = build_report(self._simulate(document, job))
                reports.append(
                    {
                        name: report[name]
                        for name in ("name", "rules", "period", "unit", "capital", "headline", "curve", "notes")
                    }
                )
            return {"strategies": reports}

        return self._start(work)

    # -- the background thread ---------------------------------------------
    def _start(self, work: Callable[[Job], dict[str, Any]]) -> str:
        """Put ``work`` on a thread of its own and return the job's id. Raises `Busy` while another
        job runs. Only the newest few jobs are kept: each holds every trade of its run.
        """

        with self._lock:
            if any(job.state == RUNNING for job in self._jobs.values()):
                raise Busy("Another backtest is still running. Wait for it or cancel it.")
            job = Job(secrets.token_hex(8))
            self._jobs[job.id] = job
            while len(self._jobs) > _KEPT_JOBS:
                self._jobs.popitem(last=False)
        threading.Thread(target=self._work, args=(job, work), name="SandboxJob", daemon=True).start()
        return job.id

    @staticmethod
    def _work(job: Job, work: Callable[[Job], dict[str, Any]]) -> None:
        """Runs on the job's thread: do the work, and record how it ended."""

        # `state` is set last in every branch: the page reads it from another thread, and
        # must never see "done" before the result is there.
        try:
            job.result = work(job)
            job.state = DONE
        except Cancelled:
            job.state = CANCELLED
        except (SpecError, HistoryUnavailable, PremiumsUnavailable) as refused:
            job.error = str(refused)
            job.state = FAILED
        except Exception:  # noqa: BLE001 - the page must hear about any failure
            logger.exception("A sandbox job failed.")
            job.error = "The backtest stopped because of an unexpected error. The details are in the sandbox window."
            job.state = FAILED

    # -- asking about a job ------------------------------------------------
    def job(self, job_id: str) -> Job | None:
        """One of the newest jobs, or None."""

        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        """Ask a job to stop. It ends at its next check, normally within a second."""

        job = self.job(job_id)
        if job is None:
            return False
        job.cancel.set()
        return True

    def chart(self, job_id: str, number: int) -> dict[str, Any] | None:
        """The chart of one trade of a finished run."""

        job = self.job(job_id)
        if job is None or job.simulation is None or job.state != DONE:
            return None
        return trade_chart(job.simulation, number, job.premiums)
