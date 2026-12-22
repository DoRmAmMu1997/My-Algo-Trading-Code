"""Non-blocking runner alerts (not trades) for the Telegram notifier queue.

The runner sometimes needs to tell the operator something that is not a trade:
a startup block, or a dashboard live/paper toggle. These two helpers put such
an alert on the notifier queue with `put_nowait`, so a full or broken queue
can never stall the trading thread. They deliberately do NOT go through
`publish_trade_event`: a toggle or a startup warning must not appear in the
session-state trade list, the dashboard's closed-trade ledger, or a Sheet row.
"""

from __future__ import annotations

import queue
from datetime import datetime

from .config import (
    logger,
)


def _put_runner_alert(event_queue: queue.Queue, event: dict, what: str) -> bool:
    """Non-blocking hand-off of a runner (non-trade) alert to the notifier queue."""

    try:
        event_queue.put_nowait(event)
        return True
    except Exception:  # noqa: BLE001 - alerts must never block the runner.
        logger.warning("Could not enqueue %s.", what)
        return False


def _enqueue_live_mode_alert(
    event_queue: queue.Queue | None,
    action: str,
    strategy: str,
    detail: str,
    mode: str,
) -> None:
    """Best-effort Telegram alert for a dashboard live/paper toggle (ADR-0021).

    Goes straight onto the notifier queue, like the startup-block alert, and
    deliberately NOT through ``publish_trade_event``: a toggle is not a trade,
    so it must not reach the session-state trade list, the dashboard's
    closed-trade ledger, or the PAPER/LIVE/MIXED provenance a Sheet row uses.
    """

    if event_queue is None:
        return
    event = {
        "action": action,
        "strategy": strategy,
        "direction": detail,
        "mode": mode,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    _put_runner_alert(event_queue, event, f"the live toggle alert for {strategy}")


# Export EVERY name, underscored helpers and imports included, so the root
# facade's `from trading_runtime.<module> import *` recreates the old
# single-module namespace (see nifty_multi_strategy_master.py).
__all__ = [name for name in globals() if not name.startswith("__")]
