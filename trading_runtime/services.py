"""Typed handles shared by one live runner session."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from typing import Any

from .market_data import DhanBrokerClient, SharedMarketDataStore
from .workers.base import BasePaperStrategyWorker


@dataclass
class RuntimeServices:
    """Shared mutable collaborators owned by one invocation of ``main``."""

    broker: DhanBrokerClient
    store: SharedMarketDataStore
    stop_event: threading.Event
    workers: list[BasePaperStrategyWorker] = field(default_factory=list)
    event_queue: queue.Queue | None = None
    session_state: Any | None = None
    dashboard_event_sink: Any | None = None
    fetcher: threading.Thread | None = None


__all__ = ["RuntimeServices"]
