"""Trade-execution seam for the SL Hunting AI Agent.

Beginner note (why this file exists)
------------------------------------
The agent decides WHAT to do (enter long/short, exit). WHERE that order goes —
paper bookkeeping, or a real broker order through the master's shared
broker session — is a separate concern. This module is that seam.

The agent core never imports a broker. Instead it is handed ONE `TradeExecutor`
(dependency injection, exactly like the Streamlit Scanner App injects a `runner`):

- `StandaloneExecutor`  — paper-only bookkeeping for the folder's standalone runner
  (`sl_hunting_runner.py`). P&L is a simple proxy on the NIFTY underlying, which is
  fine for validating the agent's direction/timing without an option chain.
- `MasterWorkerExecutor` — used inside the master front-test. It delegates to the
  worker's existing, safe `enter_position` / `exit_position` methods, which already
  resolve the ATM option, place paper OR real orders (via `_place_real_leg`),
  enforce max-loss / square-off, and publish Telegram alerts. The live-vs-paper and
  which-broker decision therefore stays exactly where the rest of the system
  makes it — nothing new is invented here.

SAFETY: the agent is only ever given the SINGLE execution tool the configuration
selected (see `execution_tool_name`). It can never choose paper-vs-real or the
broker — the environment does. Every executor guards state: you cannot ENTER while
already in a position, and cannot EXIT while flat.
"""

from __future__ import annotations

import contextlib
import logging
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    # ``dependencies`` is already a configured mypy import root, so use the
    # canonical module name seen by the repository-wide type checker.
    from risk_sizing import SizingDecision
else:
    try:
        from dependencies.risk_sizing import SizingDecision
    except ModuleNotFoundError as exc:
        if exc.name != "dependencies":
            raise
        # Direct ``python sl_hunting_runner.py`` starts with only this
        # folder on sys.path. Add the known repository root so the standalone paper
        # runner uses the same sizing authority as the live-capable master worker.
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from dependencies.risk_sizing import SizingDecision

# Valid directions the agent may request. LONG → buy CE (expect up); SHORT → buy PE.
VALID_DIRECTIONS = ("LONG", "SHORT")

# Default rupee risk budget per trade (used by dynamic position sizing). The agent
# does NOT choose the lot count — it is computed so the worst-case underlying-points
# loss never exceeds this budget, exactly like the repo's Profit Shooter sizer.
DEFAULT_RISK_BUDGET = 2500.0

# SLH-025: appended to every SIZING refusal the model reads. On 2026-10-21 a
# sizing refusal at the first-candle-low stop was answered by tightening the
# stop twice in sixteen seconds until one lot fit -- the cosmetic stop v5t and
# v5u forbid in prose. The order tool also enforces it (see SLHuntingToolContext).
SIZING_REFUSAL_GUIDANCE = (
    "Do not tighten the stop to make it fit: a stop squeezed inside the real "
    "invalidation is cosmetic. HOLD unless the REAL invalidation fits the risk "
    "budget (SLH-025)."
)

# THE single bound on a model-written order reason. `sl_hunting_tools` imports this
# rather than declaring its own, because two independent caps on the same string
# drift apart and then silently disagree about what was recorded.
#
# 300 matches the width the journal keeps. Measured on the shipped journal the model
# writes a median of 300 characters, so a tighter cap would amputate the sentence the
# reflection coach later reads -- and, when it was enforced by REJECTING the order,
# would have bounced 38 of 39 real entry reasons into a retry inside a 1-minute bar.
MAX_ORDER_REASON_CHARS = 300


def _single_line_reason(value: object, fallback: str = "") -> str:
    """Normalize an already-approved reason for logs and journal snapshots."""

    cleaned = " ".join(
        "".join(char if char.isprintable() else " " for char in str(value or "")).split()
    )
    return cleaned[:MAX_ORDER_REASON_CHARS] or fallback


def risk_based_lots(
    entry: float,
    stop: float,
    lot_size: int,
    risk_budget: float = DEFAULT_RISK_BUDGET,
    fallback_lots: int = 1,
    max_lots: int = 5,
) -> int:
    """Compatibility wrapper around the shared hard-budget decision.

    ``fallback_lots`` remains in the public signature for older callers but is
    intentionally ignored: invalid risk and one-lot-over-budget setups now return
    zero so the executor can reject the trade instead of exceeding the budget.
    """
    del fallback_lots
    return SizingDecision.from_risk_budget(
        entry=entry,
        stop=stop,
        lot_size=lot_size,
        budget=risk_budget,
        max_lots=max_lots,
    ).lots


def stop_or_target_hit(direction: str, stop: float, target: float, price: float) -> str | None:
    """Return 'AI_STOP' / 'AI_TARGET' / None for a spot `price` vs the open position's
    underlying stop/target levels.

    Used by the master worker to ENFORCE the agent's stop/target on every poll — the
    agent only re-decides once per completed bar, so without this an option position
    would stay open (only max-loss / square-off / a later AI EXIT would close it) and
    the configured risk guard would not be bounded. Zero levels mean "not set" (skip).
    """
    direction = (direction or "").strip().upper()
    price = float(price)
    s, t = float(stop or 0.0), float(target or 0.0)
    if direction == "LONG":
        if s and price <= s:
            return "AI_STOP"
        if t and price >= t:
            return "AI_TARGET"
    elif direction == "SHORT":
        if s and price >= s:
            return "AI_STOP"
        if t and price <= t:
            return "AI_TARGET"
    return None


# SLH-027 (operator, 2026-10-22): the NIFTY stop fires on a CLOSE. Whipsaw kept
# taking the stop on a wick and then running to the target (22 Oct, 10:19: the low
# poked 2.15 points through a long's stop, the candle closed 5 points above it, and
# NIFTY stood 88 points above the entry 16 minutes later). A wick no longer exits; a
# completed candle closing beyond the stop does. A closing stop alone lets one fast
# candle run arbitrarily far first, so an intrabar BACKSTOP still exits at once at
# this multiple of the stop's distance from the entry. Replayed on the book's 189
# trades: close-only +0.189R with a -3.32R worst trade; 1.5x backstop +0.201R with
# -1.5R worst (intrabar today: +0.187R).
DEFAULT_STOP_BACKSTOP_MULTIPLE = 1.5


def backstop_level(direction: str, entry: float, stop: float, multiple: float) -> float:
    """The intrabar emergency level `multiple` x the stop's distance beyond the entry.

    Worked example: a LONG at 22,679.20 with its stop at 22,656.00 (23.20 points)
    and a 1.5x multiple has its backstop at 22,679.20 - 34.80 = 22,644.40.
    Without an entry price there is no distance to scale, so the stop itself is
    returned -- the position falls back to an intrabar stop rather than to none.
    """
    s, e = float(stop or 0.0), float(entry or 0.0)
    if not s or e <= 0:
        return s
    reach = abs(e - s) * max(1.0, float(multiple))
    return e - reach if (direction or "").strip().upper() == "LONG" else e + reach


def closing_stop_or_target_hit(
    direction: str,
    entry: float,
    stop: float,
    target: float,
    price: float,
    last_close: float | None,
    backstop_multiple: float = DEFAULT_STOP_BACKSTOP_MULTIPLE,
) -> tuple[str, str] | None:
    """SLH-027's mechanical exit: `(exit_reason, trigger)` or None.

    - the BACKSTOP is checked against the live `price` (intrabar, like the old stop);
    - the STOP is checked only against `last_close`, the close of the newest
      COMPLETED candle since the entry (None = no candle has closed yet);
    - the TARGET still fires the moment `price` touches it.

    The exit reason stays "AI_STOP" / "AI_TARGET" so the journal, the Sheet and every
    review script keep reading one name; `trigger` ("backstop" / "close" / "target")
    is only for the log line. A stop is checked before a target, as in
    `stop_or_target_hit`.
    """
    side = (direction or "").strip().upper()
    if side not in ("LONG", "SHORT"):
        return None
    price = float(price)
    s, t = float(stop or 0.0), float(target or 0.0)
    if s:
        backstop = backstop_level(side, entry, s, backstop_multiple)
        if (price <= backstop) if side == "LONG" else (price >= backstop):
            return "AI_STOP", "backstop"
        if last_close is not None:
            close = float(last_close)
            if (close <= s) if side == "LONG" else (close >= s):
                return "AI_STOP", "close"
    if t and ((price >= t) if side == "LONG" else (price <= t)):
        return "AI_TARGET", "target"
    return None


# The furthest a target may sit from the current price, as a fraction of it. The
# order tool holds an entry's target to this (SLH-002), and a raised target is held
# to the same bound so MODIFY_TARGET cannot park a target where it never fires.
MAX_TARGET_DISTANCE_FRACTION = 0.10


def target_raise_error(direction: str, current_target: float, new_target: float, price: float) -> str | None:
    """Explain why this MODIFY_TARGET is refused, or return None when it may go ahead.

    Raise-only (operator, 2026-10-21): the action exists so a run that has not
    pulled back can be given more room (v5w), never so a target can be pulled in
    or removed -- booking early is what EXIT is for. A LONG's target may only go
    UP and a SHORT's only DOWN, and it must stay on the far side of the current
    price: a target the market has already passed would close the position on
    the next poll, which is an exit wearing a different name.
    """
    direction = (direction or "").strip().upper()
    if direction not in VALID_DIRECTIONS:
        return f"no open LONG or SHORT to raise a target on (direction {direction!r})"
    price = float(price)
    new_target = float(new_target)
    current_target = float(current_target or 0.0)
    if not (math.isfinite(price) and price > 0):
        return "no current underlying price available to validate the new target"
    if not (math.isfinite(new_target) and new_target > 0):
        return "the new target must be a positive, finite NIFTY underlying price"
    if direction == "LONG":
        if new_target <= current_target:
            return (
                f"a LONG's target can only be RAISED: the current target is "
                f"{current_target:.2f}, so the new one must be higher. To book earlier, EXIT instead."
            )
        if new_target <= price:
            return f"a LONG's target must stay above the current price {price:.2f}"
    else:
        if new_target >= current_target:
            return (
                f"a SHORT's target can only be LOWERED (moved further out): the current target is "
                f"{current_target:.2f}, so the new one must be lower. To book earlier, EXIT instead."
            )
        if new_target >= price:
            return f"a SHORT's target must stay below the current price {price:.2f}"
    if abs(new_target - price) > MAX_TARGET_DISTANCE_FRACTION * price:
        return f"the new target is more than {MAX_TARGET_DISTANCE_FRACTION:.0%} away from the current price"
    return None


# Every broker the runner can trade live with: the names `_select_execution_client`
# (trading_runtime/config.py) accepts for LIVE_BROKER. A test reads that function and
# fails if a broker is added there but not here.
LIVE_ORDER_BROKERS = ("KOTAK", "SHOONYA", "FLATTRADE", "DHAN", "ZERODHA", "MSTOCK")


def _live_order_broker(live_active: bool, broker: str | None) -> str:
    """Return the broker real orders go to, or "" when every order stays on paper.

    The tool's name and the venue shown to the model both come from this one answer,
    so they can never disagree. An unknown broker counts as paper because that is what
    really happens: the runner has no client for it and refuses to send the order.
    """
    name = (broker or "").strip().upper()
    return name if live_active and name in LIVE_ORDER_BROKERS else ""


def execution_tool_name(live_active: bool, broker: str | None) -> str:
    """Return the name of the single order tool the configuration selects.

    - on paper             → ``place_paper_order``
    - live with a broker   → ``place_<broker>_order``, for example ``place_kotak_order``

    Only this one name is ever registered, so the agent cannot pick the venue.
    """
    live_broker = _live_order_broker(live_active, broker)
    return f"place_{live_broker.lower()}_order" if live_broker else "place_paper_order"


def execution_venue_label(live_active: bool, broker: str | None) -> str:
    """Return the venue as the order tool describes it to the model.

    The model must know when real money is at stake. Until 2026-12-22 it was told
    "PAPER" while live on Dhan, Zerodha or mStock.
    """
    live_broker = _live_order_broker(live_active, broker)
    return f"{live_broker} (LIVE)" if live_broker else "PAPER"


@runtime_checkable
class TradeExecutor(Protocol):
    """The minimal surface the execution tool needs. Implemented two ways below."""

    def enter(self, direction: str, stop: float, target: float, reason: str, price: float) -> dict[str, Any]:
        """Open a position (or reject if already in one). Returns a result dict."""
        ...

    def exit(self, reason: str, price: float, leg: str = "BOTH") -> dict[str, Any]:
        """Close the open position (or reject if flat). `leg` selects a basket leg
        (NIFTY/BNF/BOTH) for the BankNIFTY-mirror worker; ignored where there's no
        mirror. Returns a result dict."""
        ...

    def snapshot(self) -> dict[str, Any]:
        """Return the current position state for the `position_state` tool."""
        ...


# ---------------------------------------------------------------------------
# Standalone (paper) executor
# ---------------------------------------------------------------------------

@dataclass
class _PaperPosition:
    """The standalone runner's one paper trade; the defaults mean "no trade open".

    Prices are NIFTY index levels, because this runner does not price options.
    """

    active: bool = False
    direction: str = ""
    entry: float = 0.0
    stop: float = 0.0
    target: float = 0.0
    entry_time: str = ""
    reason: str = ""
    lots: int = 0


class StandaloneExecutor:
    """Paper bookkeeping for the standalone runner.

    P&L is a proxy on the underlying: ``(last - entry)`` for LONG and
    ``(entry - last)`` for SHORT, in NIFTY points x lots x lot_size. This is
    deliberately simple — it validates the agent's *decisions*, not option pricing.
    The closed-trade log is kept so the runner can print a session summary.
    """

    def __init__(
        self,
        *,
        lots: int = 1,
        lot_size: int = 75,
        risk_budget: float = DEFAULT_RISK_BUDGET,
        max_lots: int = 5,
    ) -> None:
        """Keep the sizing limits and start flat, with no closed trades.

        Lots are worked out per trade from ``risk_budget`` and capped at ``max_lots``.
        """
        self.lots = int(lots)  # retained for CLI/backward-compatible snapshots
        self.lot_size = int(lot_size)
        self.risk_budget = float(risk_budget)
        self.max_lots = int(max_lots)
        self.pos = _PaperPosition()
        self.closed_trades: list[dict[str, Any]] = []

    def enter(self, direction: str, stop: float, target: float, reason: str, price: float) -> dict[str, Any]:
        """Open a paper position at ``price`` (rejects a bad direction or a double-entry).

        Records the entry/stop/target and the dynamically-sized lot count, then returns
        an ``accepted`` result dict the order tool relays back to the agent.
        """
        direction = (direction or "").strip().upper()
        if direction not in VALID_DIRECTIONS:
            return {"accepted": False, "reason": f"invalid direction {direction!r}; expected LONG or SHORT"}
        if self.pos.active:
            return {"accepted": False, "reason": "already in a position; EXIT first before entering again"}
        sizing = SizingDecision.from_risk_budget(
            entry=price,
            stop=stop,
            lot_size=self.lot_size,
            budget=self.risk_budget,
            max_lots=self.max_lots,
        )
        if not sizing.accepted:
            return {
                "accepted": False,
                "reason": f"{sizing.reason} {SIZING_REFUSAL_GUIDANCE}",
                "refusal_kind": "sizing",
            }
        lots = sizing.lots
        self.pos = _PaperPosition(
            active=True,
            direction=direction,
            entry=round(float(price), 2),
            stop=round(float(stop), 2),
            target=round(float(target), 2),
            entry_time=datetime.now().isoformat(timespec="seconds"),
            reason=_single_line_reason(reason),
            lots=lots,
        )
        return {
            "accepted": True, "action": f"ENTER_{direction}",
            "entry": self.pos.entry, "stop": self.pos.stop, "target": self.pos.target,
            "lots": lots, "quantity": lots * self.lot_size,
        }

    def exit(self, reason: str, price: float, leg: str = "BOTH") -> dict[str, Any]:
        """Close the open position at ``price``, append it to the trade log, go flat.

        P&L is the simple underlying-points proxy (LONG profits as price rises, SHORT as
        it falls) x lots x lot_size. Rejects if there is nothing open to close.

        The standalone paper runner has NO BankNIFTY mirror leg, so ``leg`` only accepts
        NIFTY/BOTH (both close the single position); BNF is rejected cleanly.
        """
        leg = (leg or "BOTH").strip().upper()
        if leg == "BNF":
            return {"accepted": False, "reason": "no BankNIFTY mirror leg in the standalone runner"}
        if not self.pos.active:
            return {"accepted": False, "reason": "no open position to exit"}
        last = float(price)
        # LONG makes money when price rises above entry; SHORT when it falls below entry.
        pts = (last - self.pos.entry) if self.pos.direction == "LONG" else (self.pos.entry - last)
        lots = self.pos.lots or self.lots
        pnl = round(pts * lots * self.lot_size, 2)
        trade = {
            "direction": self.pos.direction,
            "entry": self.pos.entry,
            "exit": round(last, 2),
            "points": round(pts, 2),
            "lots": lots,
            "pnl_proxy": pnl,
            "entry_time": self.pos.entry_time,
            "exit_time": datetime.now().isoformat(timespec="seconds"),
            "exit_reason": _single_line_reason(reason, "AI_EXIT"),
        }
        self.closed_trades.append(trade)
        self.pos = _PaperPosition()
        # SLH-019: the same reporting contract as the master executor. Here the
        # booked figure IS the proxy, and there is no mirror leg to leave behind.
        return {"accepted": True, "action": "EXIT", **trade, "realised_pnl": pnl, "open_legs_after": []}

    def modify_target(self, target: float, reason: str, price: float) -> dict[str, Any]:
        """Raise the open paper position's target (MODIFY_TARGET).

        Raise-only, validated by `target_raise_error`; nothing else about the
        position changes. A refusal leaves the old target exactly as it was.
        """
        if not self.pos.active:
            return {"accepted": False, "reason": "no open position whose target could be raised"}
        problem = target_raise_error(self.pos.direction, self.pos.target, float(target), float(price))
        if problem:
            return {"accepted": False, "reason": problem}
        old = self.pos.target
        self.pos.target = round(float(target), 2)
        return {
            "accepted": True, "action": "MODIFY_TARGET",
            "old_target": old, "target": self.pos.target, "reason": _single_line_reason(reason),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return the current position as a dict for the `position_state` tool (or flat)."""
        if not self.pos.active:
            return {"in_position": False}
        return {
            "in_position": True,
            "direction": self.pos.direction,
            "entry": self.pos.entry,
            "stop": self.pos.stop,
            "target": self.pos.target,
            "entry_time": self.pos.entry_time,
        }

    def mark(self, price: float) -> dict[str, Any]:
        """Return the live unrealised P&L proxy for the open position (helper)."""
        if not self.pos.active:
            return {"in_position": False}
        pts = (price - self.pos.entry) if self.pos.direction == "LONG" else (self.pos.entry - price)
        lots = self.pos.lots or self.lots
        return {
            "in_position": True, "points": round(pts, 2), "lots": lots,
            "pnl_proxy": round(pts * lots * self.lot_size, 2),
        }


# ---------------------------------------------------------------------------
# Master-worker executor (live-capable; delegates to the worker)
# ---------------------------------------------------------------------------

LOGGER = logging.getLogger(__name__)

# SLH-020: stated on an accepted same-side ENTRY after a winning exit today.
SAME_SIDE_AFTER_WIN_NOTE = (
    "You already closed a winning trade in this direction today (booked_pnl "
    "above). v5m/v5n: after a winning leg, the next same-side trade is the "
    "weak one -- it joins the late entrants the next retracement removes. "
    "Nothing was refused; the position is open."
)


class MasterWorkerExecutor:
    """Delegates to an `AtmSingleLegStrategyWorker` instance in the master runner.

    The worker already owns the safe path: `enter_position(direction,
    entry_underlying, stop_underlying, target_underlying)` resolves the ATM
    option and places a paper OR real order (per `worker.live_trading` +
    `LIVE_BROKER`), and `exit_position(reason)` closes it — both with max-loss /
    square-off / Telegram handled. We duck-type the worker so this module never
    imports the master.
    """

    def __init__(self, worker: Any) -> None:
        """Keep the master worker that will place the real or paper trades."""
        self._w = worker
        # Payload of the ENTER the order tool fired THIS bar (action/reason/levels).
        # The worker reads it in _journal_open_row so a real entry whose SDK call then
        # timed out is journaled from the model's actual reason, not the fail-soft
        # "Agent call timed out; holding." placeholder. Consumed (cleared) once journaled.
        self.last_entry_order: dict[str, Any] | None = None

    def enter(self, direction: str, stop: float, target: float, reason: str, price: float) -> dict[str, Any]:
        """Delegate the entry to the master worker's safe `enter_position`.

        The worker resolves the ATM option and places the paper/real order; we only
        guard against an invalid direction or entering while already in a position, and
        translate the worker's True/False into the result dict the order tool expects.
        """
        direction = (direction or "").strip().upper()
        if direction not in VALID_DIRECTIONS:
            return {"accepted": False, "reason": f"invalid direction {direction!r}; expected LONG or SHORT"}
        pos = getattr(self._w, "pos", None)
        if pos is not None and getattr(pos, "active", False):
            return {"accepted": False, "reason": "already in a position; EXIT first before entering again"}
        # A lone BankNIFTY mirror (NIFTY leg cut alone) still occupies the basket: a new
        # NIFTY entry can't be mirrored while the old mirror is live (it would pair the
        # new trade with a stale leg). Require closing it (exit_leg=BNF) first.
        mirror = getattr(self._w, "_mirror_pos", None)
        if mirror is not None and getattr(mirror, "active", False):
            return {
                "accepted": False,
                "reason": "BankNIFTY mirror leg still open; EXIT it (exit_leg=BNF) before a new entry",
            }
        # SLH-005: hard post-exit cooldown. The prompt's POST-EXIT RE-ENTRY GATE is
        # judgement and was talked past twice in live trading by relabelling the same
        # structure as a new setup, so the TIME arm is enforced here where the model
        # cannot reason around it. Duck-typed: runners whose worker predates this
        # (or the standalone paper runner) simply have no cooldown.
        remaining_fn = getattr(self._w, "post_exit_cooldown_remaining_seconds", None)
        if callable(remaining_fn):
            guard_failed = False
            try:
                remaining = float(remaining_fn())
            except Exception:  # noqa: BLE001 - live fails closed; paper remains available
                guard_failed = True
                remaining = 0.0
            if not math.isfinite(remaining) or remaining < 0:
                guard_failed = True
                remaining = 0.0
            if guard_failed and bool(getattr(self._w, "live_trading", False)):
                return {
                    "accepted": False,
                    "reason": (
                        "cooldown safety check unavailable; live entry rejected. "
                        "Exits remain available."
                    ),
                }
            if remaining > 0:
                return {
                    "accepted": False,
                    "reason": (
                        f"post-exit cooldown: {remaining:.0f}s still to run since the last close. "
                        "Re-entering straight after an exit is the relabelling trap (the same price "
                        "structure under a new setup name). Wait for genuinely new price action."
                    ),
                }
        # SLH-016: refuse an entry whose stop the market has ALREADY taken.
        # Deciding and filling are not the same moment -- inference runs on its
        # own thread and the order tool can fire tens of seconds after the bar
        # the model reasoned on. On 2026-09-15 that gap was 78 points: the order
        # went in claiming entry 23571.40 with a 5.1-point stop (so the risk
        # budget granted the LOT CAP) while spot already sat 73 points beyond
        # that stop, and the maximum-size position was closed four seconds
        # later. v4x states this in prose, and prose did not bind -- the same
        # reason the re-entry gate had to become SLH-005.
        #
        # Deliberately the NARROWEST checkable arm: "already breached" needs no
        # threshold. How much of the sized allowance is merely SPENT stays a
        # judgement the prompt owns, because choosing that fraction needs the
        # journals behind it rather than an intuition.
        spot_fn = getattr(self._w, "_get_underlying_spot", None)
        if callable(spot_fn):
            try:
                # Warms the same shared-store LTP that enter_position reads a
                # moment later, so this costs no extra broker call.
                spot = float(spot_fn(fallback=0.0))
            except Exception:  # noqa: BLE001 - an unreadable feed is not this gate's call
                spot = 0.0
            stop_value = float(stop)
            # A spot we cannot read is deliberately NOT refused here:
            # enter_position already skips the entry outright when the NIFTY
            # LTP comes back non-positive, and inventing a second opinion would
            # only make the failure harder to read in the log.
            if math.isfinite(spot) and spot > 0 and math.isfinite(stop_value):
                breached = spot <= stop_value if direction == "LONG" else spot >= stop_value
                if breached:
                    return {
                        "accepted": False,
                        "reason": (
                            f"stop {stop_value:.2f} is already breached: spot is "
                            f"{spot:.2f}, so the position would open past its own stop "
                            "and close on the next check. Re-derive the stop from the "
                            "price in front of you and take the smaller size, or take "
                            "no trade -- never keep the original stop in order to keep "
                            "the original size."
                        ),
                    }
        ok = bool(self._w.enter_position(
            direction,
            float(price),
            stop_underlying=float(stop),
            target_underlying=float(target),
        ))
        if not ok:
            # SLH-024: relay the worker's OWN reason. On 2026-10-14 a risk-budget
            # refusal reached the model as this generic text, and it reported the
            # refusal as "not a logic/risk rejection". A worker that predates the
            # attribute (or the standalone runner) keeps the generic message.
            refusal = getattr(self._w, "last_entry_refusal", None)
            if isinstance(refusal, str) and refusal.strip():
                refused: dict[str, Any] = {
                    "accepted": False, "reason": f"worker refused the entry: {refusal.strip()}",
                }
                # SLH-025: tag a SIZING refusal so the order tool can hold the
                # line on the stop without parsing text, and say why to the model.
                if refusal.strip().startswith("sizing:"):
                    refused["reason"] = f"{refused['reason']} {SIZING_REFUSAL_GUIDANCE}"
                    refused["refusal_kind"] = "sizing"
                return refused
            return {
                "accepted": False,
                "reason": "worker rejected the entry (e.g. could not resolve option / outside trading window)",
            }
        # Remember what the tool actually sent so the journal can recover the real
        # rationale if the SDK call times out (or its final JSON fails to parse) AFTER
        # this ENTER has already fired. reason is dropped from enter_position (the safe
        # path takes only levels); this is the one place it survives for journaling.
        self.last_entry_order = {
            "action": f"ENTER_{direction}", "reason": _single_line_reason(reason),
            "stop": round(float(stop), 2), "target": round(float(target), 2),
        }
        result: dict[str, Any] = {
            "accepted": True, "action": f"ENTER_{direction}", "entry": round(float(price), 2),
            "stop": round(float(stop), 2), "target": round(float(target), 2),
        }
        # SLH-020: a same-side re-entry after a winning exit today is the trade
        # v5m/v5n measured as weak, and on 2026-09-29 the agent made it with that
        # rule in its prompt, citing it nowhere. The numbers do not support a
        # gate, so this REFUSES NOTHING: it states the earlier close in the
        # result the model reads, which it cannot relabel away.
        last = self._last_closed_trade()
        if last is not None and last.get("direction") == direction:
            booked = last.get("booked_pnl")
            if isinstance(booked, (int, float)) and not isinstance(booked, bool) and booked > 0:
                result["same_side_after_winning_exit"] = {**last, "note": SAME_SIDE_AFTER_WIN_NOTE}
                LOGGER.info(
                    "SLH-020: %s entered after a winning %s closed at %s (booked %s).",
                    direction, direction, last.get("closed_at"), booked,
                )
        return result

    def exit(self, reason: str, price: float, leg: str = "BOTH") -> dict[str, Any]:
        """Delegate the close to the worker (which handles P&L/alerts).

        ``leg`` selects which basket leg to close on a premise-invalidation EXIT:
        - BOTH  -> `exit_position` (closes the NIFTY leg; the worker's after_exit
                   closes the BankNIFTY mirror too, as today).
        - NIFTY -> `exit_nifty_leg_only` (closes only NIFTY; mirror keeps running).
        - BNF   -> `exit_bnf_mirror_only` (closes only the mirror; NIFTY keeps running).
        Hard risk (stop/target/max-loss/square-off) is enforced elsewhere and always
        closes both. Falls back gracefully when the worker has no mirror hooks.

        SLH-019: an accepted EXIT also reports what it actually BOOKED. The model
        writes its reason from a position_state mark taken up to half a minute
        before the fill, and on 2026-09-23 a basket it called "+420" filled at
        -1,173.75. ``realised_pnl`` is the change in the worker's ``realized_pnl``
        across this call -- both legs book there, so the figure is right for NIFTY,
        BNF and BOTH alike -- and ``open_legs_after`` names any leg still open
        afterwards. A live exit that did not confirm books nothing and leaves its
        leg open, and the result says exactly that. The order tool makes this call
        under the lock the worker's stop/target/square-off paths also hold, so no
        mechanical exit can book in between the two readings.
        """
        leg = (leg or "BOTH").strip().upper()
        reason_s = _single_line_reason(reason, "AI_EXIT")
        pos = getattr(self._w, "pos", None)
        nifty_active = pos is not None and getattr(pos, "active", False)
        mirror = getattr(self._w, "_mirror_pos", None)
        mirror_active = mirror is not None and getattr(mirror, "active", False)
        before = self._realised()

        if leg == "BNF":
            closer = getattr(self._w, "exit_bnf_mirror_only", None)
            if not callable(closer):
                return {"accepted": False, "reason": "no BankNIFTY mirror leg to exit"}
            if not mirror_active:
                return {"accepted": False, "reason": "BankNIFTY mirror is not open"}
            closer(reason_s)
            return self._booked({"accepted": True, "action": "EXIT", "leg": "BNF", "reason": reason_s}, before)

        if leg == "NIFTY":
            closer = getattr(self._w, "exit_nifty_leg_only", None)
            if not nifty_active:
                return {"accepted": False, "reason": "no open NIFTY position to exit"}
            # Worker without the mirror hooks (standalone-style) just closes normally.
            (closer or self._w.exit_position)(reason_s)
            return self._booked({"accepted": True, "action": "EXIT", "leg": "NIFTY", "reason": reason_s}, before)

        # BOTH: close the NIFTY leg (which drags the mirror via after_exit). If only a
        # lone mirror remains (NIFTY already flat), still sweep it.
        if nifty_active:
            self._w.exit_position(reason_s)
            return self._booked({"accepted": True, "action": "EXIT", "leg": "BOTH", "reason": reason_s}, before)
        if mirror_active and callable(getattr(self._w, "exit_bnf_mirror_only", None)):
            self._w.exit_bnf_mirror_only(reason_s)
            return self._booked({"accepted": True, "action": "EXIT", "leg": "BOTH", "reason": reason_s}, before)
        return {"accepted": False, "reason": "no open position to exit"}

    def modify_target(self, target: float, reason: str, price: float) -> dict[str, Any]:
        """Raise the open NIFTY leg's mechanical target through the worker (MODIFY_TARGET).

        The target is a level the worker checks against spot on every poll -- no
        broker order rests there -- so this is a state change, not an order. It is
        validated here (`target_raise_error`) BEFORE the worker is touched, and a
        worker without the `raise_target_underlying` hook refuses rather than having
        its position edited from outside: the hook is where the change is logged.
        The BankNIFTY mirror carries no target of its own -- hard risk closes it with
        the NIFTY leg -- so raising the NIFTY target covers the whole basket.
        """
        pos = getattr(self._w, "pos", None)
        if pos is None or not getattr(pos, "active", False):
            return {"accepted": False, "reason": "no open NIFTY position whose target could be raised"}
        old = float(getattr(pos, "target_underlying", 0.0) or 0.0)
        problem = target_raise_error(str(getattr(pos, "direction", "")), old, float(target), float(price))
        if problem:
            return {"accepted": False, "reason": problem}
        hook = getattr(self._w, "raise_target_underlying", None)
        if not callable(hook):
            return {
                "accepted": False,
                "reason": "this runner cannot raise a target (the worker has no raise_target_underlying)",
            }
        reason_s = _single_line_reason(reason)
        if not bool(hook(float(target), reason_s)):
            return {"accepted": False, "reason": "the worker refused the target raise; the target is unchanged"}
        return {
            "accepted": True, "action": "MODIFY_TARGET", "old_target": round(old, 2),
            "target": round(float(getattr(pos, "target_underlying", target)), 2), "reason": reason_s,
        }

    def _last_closed_trade(self) -> dict[str, Any] | None:
        """SLH-020: today's last complete trade from the worker, or None.

        Duck-typed like the SLH-005 cooldown: a worker without the hook, or one
        whose hook fails, simply reports nothing -- this is informational and
        must never be the reason an order goes wrong.
        """
        getter = getattr(self._w, "last_closed_trade_today", None)
        if not callable(getter):
            return None
        try:
            record = getter()
        except Exception:  # noqa: BLE001 - informational only
            return None
        return dict(record) if isinstance(record, dict) and record else None

    def _realised(self) -> float | None:
        """The worker's realised P&L so far, or None when it keeps no numeric one."""
        value = getattr(self._w, "realized_pnl", None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    def _booked(self, result: dict[str, Any], before: float | None) -> dict[str, Any]:
        """SLH-019: add what this EXIT booked and which legs are still open after it.

        ``realised_pnl`` is omitted, never guessed, when the worker keeps no numeric
        realised figure: a missing number is honest, an invented zero is not.
        """
        after = self._realised()
        if before is not None and after is not None:
            result["realised_pnl"] = round(after - before, 2)
        pos = getattr(self._w, "pos", None)
        mirror = getattr(self._w, "_mirror_pos", None)
        result["open_legs_after"] = [
            name
            for name, leg_pos in (("NIFTY", pos), ("BNF", mirror))
            if leg_pos is not None and bool(getattr(leg_pos, "active", False))
        ]
        return result

    def snapshot(self) -> dict[str, Any]:
        """Read the worker's open position (duck-typed) into the `position_state` shape.

        The worker stores entry/stop/target on its ``pos`` object as ``*_underlying``
        attributes; we copy those across and best-effort attach unrealised P&L if the
        worker exposes a getter for it.

        A LONE BankNIFTY mirror (the agent cut the NIFTY leg alone, the mirror still
        runs) also counts as "in_position": otherwise the agent would be told it is flat
        and could open a fresh basket on top of the surviving leg.
        """
        pos = getattr(self._w, "pos", None)
        nifty_active = pos is not None and getattr(pos, "active", False)
        mirror = None
        mirror_getter = getattr(self._w, "mirror_snapshot", None)
        if callable(mirror_getter):
            with contextlib.suppress(Exception):
                mirror = mirror_getter()
        if not nifty_active and not mirror:
            flat: dict[str, Any] = {"in_position": False}
            # SLH-020: while flat, the last trade closed today and what it booked.
            last = self._last_closed_trade()
            if last is not None:
                flat["last_closed_trade_today"] = last
            self._attach_nifty_expiry(flat)
            return flat

        snap: dict[str, Any] = {"in_position": True}
        if nifty_active:
            snap.update({
                "direction": getattr(pos, "direction", ""),
                "entry": round(float(getattr(pos, "entry_underlying", 0.0) or 0.0), 2),
                "stop": round(float(getattr(pos, "stop_underlying", 0.0) or 0.0), 2),
                "target": round(float(getattr(pos, "target_underlying", 0.0) or 0.0), 2),
            })
            # SLH-027: how this stop actually fires (a candle close plus an intrabar
            # backstop, or a plain touch when the operator switched that off), read
            # from the worker so the model never relies on a description that the
            # configuration has made untrue.
            rule_getter = getattr(self._w, "stop_rule", None)
            if callable(rule_getter):
                with contextlib.suppress(Exception):
                    snap["stop_fires"] = str(rule_getter())
            # v6a: whether the option held expires this session (no MODIFY_TARGET
            # raise that day). Only these two keys are copied across.
            expiry_getter = getattr(self._w, "contract_expiry_state", None)
            if callable(expiry_getter):
                with contextlib.suppress(Exception):
                    expiry_state = expiry_getter()
                    for key in ("contract_expiry", "contract_expires_today"):
                        if key in expiry_state:
                            snap[key] = expiry_state[key]
        else:
            # Only the BankNIFTY mirror remains: no fresh NIFTY entry until it is
            # closed (EXIT exit_leg=BNF) -- the agent should manage this leg, not enter.
            snap["nifty_leg_flat"] = True
        getter = getattr(self._w, "_get_open_position_pnl", None)
        if callable(getter):
            # Best-effort enrichment only: any failure just omits the field.
            with contextlib.suppress(Exception):
                # NOTE: this is BASKET MTM (NIFTY leg + BankNIFTY mirror), matching the
                # daily max-loss kill-switch. Per-leg P&L is split out below.
                snap["unrealized_pnl"] = round(float(getter()), 2)
        # Expose the BankNIFTY mirror as its OWN leg so the agent can judge each leg's
        # premise independently.
        if mirror:
            snap["mirror"] = mirror
        leg_getter = getattr(self._w, "nifty_leg_pnl", None)
        if callable(leg_getter):
            with contextlib.suppress(Exception):
                snap["nifty_leg_pnl"] = round(float(leg_getter()), 2)
        self._attach_nifty_expiry(snap)
        return snap

    def _attach_nifty_expiry(self, snap: dict[str, Any]) -> None:
        """v6h: copy whether today is NIFTY's weekly expiry, flat or not.

        Only the two known keys are copied; any failure leaves them out.
        """
        getter = getattr(self._w, "nifty_expiry_state", None)
        if not callable(getter):
            return
        with contextlib.suppress(Exception):
            state = getter()
            for key in ("nifty_weekly_expiry", "nifty_expiry_today"):
                if key in state:
                    snap[key] = state[key]
