"""Compatibility entrypoint for the NIFTY multi-strategy trading runner.

Runtime code lives in :mod:`trading_runtime`. This module re-exports the
historical names used by scripts, operators, and the test suite, while keeping
``python nifty_multi_strategy_master.py`` as the supported startup command.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from trading_runtime.config import *  # noqa: F403
from trading_runtime.market_data import *  # noqa: F403
from trading_runtime.runner.dashboard import *  # noqa: F403
from trading_runtime.runner.live import *  # noqa: F403
from trading_runtime.runner.main import main
from trading_runtime.runner.reporting import *  # noqa: F403
from trading_runtime.runner.session import *  # noqa: F403
from trading_runtime.runner.supervisor import *  # noqa: F403
from trading_runtime.services import RuntimeServices as RuntimeServices
from trading_runtime.workers.atm import *  # noqa: F403
from trading_runtime.workers.base import *  # noqa: F403
from trading_runtime.workers.btst import *  # noqa: F403
from trading_runtime.workers.hedged import *  # noqa: F403
from trading_runtime.workers.signal_gen import *  # noqa: F403
from trading_runtime.workers.strangle import *  # noqa: F403

_FACADE_MODULES = tuple(
    module
    for module_name, module in tuple(sys.modules.items())
    if module_name == "trading_runtime" or module_name.startswith("trading_runtime.")
    if isinstance(module, types.ModuleType)
)


class _CompatibilityFacade(types.ModuleType):
    """Keep legacy root-level reads and patches connected to their owners.

    Worker methods and runner functions now resolve globals in their extracted
    modules. Forwarding attribute writes lets existing integrations and tests
    that patch ``nifty_multi_strategy_master.SYMBOL`` continue to affect those
    globals while callers migrate to the owning modules.
    """

    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("__") and name not in {"_FACADE_MODULES"}:
            modules = types.ModuleType.__getattribute__(self, "_FACADE_MODULES")
            for owner in reversed(modules):
                if name in vars(owner):
                    return getattr(owner, name)
        return types.ModuleType.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        modules = types.ModuleType.__getattribute__(self, "_FACADE_MODULES")
        for owner in modules:
            if name in vars(owner):
                setattr(owner, name, value)
        types.ModuleType.__setattr__(self, name, value)


sys.modules[__name__].__class__ = _CompatibilityFacade

if __name__ == "__main__":
    main()
