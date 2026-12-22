"""Agent + executor + tool-context tests (no SDK / CLI / network).

The agentic loop is driven by an injected ``_FakeRunner`` so these tests never
spawn the Claude CLI — mirroring the Streamlit Scanner App's testing seam.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from sl_hunting_agent import AgentRunResult, SLHuntingAgent, SLHuntingDecision
from sl_hunting_executor import (
    MasterWorkerExecutor,
    StandaloneExecutor,
    execution_tool_name,
)
from sl_hunting_knowledge import build_system_prompt
from sl_hunting_tools import SLHuntingToolContext, build_sl_hunting_mcp_server


def _candles(n=30, start_price=25000.0):
    ts = pd.date_range(start="2026-06-26 09:15", periods=n, freq="5min")
    closes = [start_price + i for i in range(n)]
    rows = []
    prev = closes[0]
    for c in closes:
        rows.append((prev, max(prev, c) + 2, min(prev, c) - 2, c))
        prev = c
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [100] * n,
        }
    )


class _FakeRunner:
    """Stand-in for the Claude Agent SDK runner; returns canned final text."""

    def __init__(self, text: str, *, cost_usd: float | None = 0.01):
        self.text = text
        self.cost_usd = cost_usd
        self.calls = 0
        self.last_model = None

    async def __call__(self, prompt, *, system_prompt, model, max_turns, tool_context=None):
        self.calls += 1
        self.last_model = model
        return AgentRunResult(text=self.text, cost_usd=self.cost_usd)


# --------------------------------------------------------------------------
# The order tool's name and venue: the environment picks one, and it must be true
# --------------------------------------------------------------------------

def _supported_live_brokers() -> list[str]:
    """Read the brokers LIVE_BROKER accepts from the runner's own selection function.

    Reading the source, rather than repeating the list here, is what makes the tests
    below fail when a seventh broker is added without a live tool name. Parsing it
    also avoids importing the runner, which needs every broker SDK.
    """
    config = Path(__file__).resolve().parents[3] / "trading_runtime" / "config.py"
    select = next(
        node
        for node in ast.walk(ast.parse(config.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == "_select_execution_client"
    )
    return [
        str(value.value)
        for node in ast.walk(select)
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "broker"
        for value in node.comparators
        if isinstance(value, ast.Constant)
    ]


SUPPORTED_LIVE_BROKERS = _supported_live_brokers()


def _order_tool_shown_to_the_model(monkeypatch, *, live_active, broker):
    """Build the real tool server on a stub SDK; return the order tool's name, text and allow-list."""
    shown: dict[str, str] = {}

    def tool(name, description, _schema):
        shown[name] = description
        return lambda function: function

    sdk = types.ModuleType("claude_agent_sdk")
    sdk.tool = tool
    sdk.create_sdk_mcp_server = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)

    context = SLHuntingToolContext.build(
        _candles(), StandaloneExecutor(), live_active=live_active, broker=broker
    )
    _servers, allowed = build_sl_hunting_mcp_server(context)
    [name] = [name for name in shown if name.startswith("place_")]
    return name, shown[name], allowed


def test_the_supported_broker_list_is_really_read_from_the_runner():
    """Without this, a refactor of the runner could leave the tests below with nothing to check."""
    assert sorted(SUPPORTED_LIVE_BROKERS) == [
        "DHAN", "FLATTRADE", "KOTAK", "MSTOCK", "SHOONYA", "ZERODHA",
    ]


@pytest.mark.parametrize("broker", [None, *SUPPORTED_LIVE_BROKERS])
def test_paper_mode_offers_the_paper_tool_whatever_the_broker(broker):
    assert execution_tool_name(False, broker) == "place_paper_order"


@pytest.mark.parametrize("broker", SUPPORTED_LIVE_BROKERS)
def test_every_supported_live_broker_has_its_own_live_tool(broker):
    expected = f"place_{broker.lower()}_order"
    assert execution_tool_name(True, broker) == expected
    assert execution_tool_name(True, f" {broker.lower()} ") == expected


@pytest.mark.parametrize("broker", [None, "", "NOT_A_BROKER"])
def test_an_unknown_live_broker_keeps_the_paper_tool(broker):
    """The runner has no client for such a name, so nothing it does can be a real order."""
    assert execution_tool_name(True, broker) == "place_paper_order"


@pytest.mark.parametrize("broker", SUPPORTED_LIVE_BROKERS)
def test_a_live_model_is_told_it_is_live(monkeypatch, broker):
    """Found 2026-12-22: live on DHAN, ZERODHA or MSTOCK, the model was told PAPER."""
    name, description, allowed = _order_tool_shown_to_the_model(
        monkeypatch, live_active=True, broker=broker
    )
    assert name == f"place_{broker.lower()}_order"
    assert f"via the {broker} (LIVE) venue" in description
    assert allowed[-1].endswith(f"__{name}")


def test_a_paper_model_is_told_it_is_on_paper(monkeypatch):
    name, description, _allowed = _order_tool_shown_to_the_model(
        monkeypatch, live_active=False, broker="ZERODHA"
    )
    assert name == "place_paper_order"
    assert "via the PAPER venue" in description


def test_the_prompt_names_only_order_tools_that_exist():
    real = {execution_tool_name(True, broker) for broker in SUPPORTED_LIVE_BROKERS}
    real.add(execution_tool_name(False, None))
    named = set(re.findall(r"place_[a-z]+_order", build_system_prompt()))
    assert named, "the prompt no longer names an order tool; update this test"
    assert named <= real


# --------------------------------------------------------------------------
# StandaloneExecutor guards + P&L proxy
# --------------------------------------------------------------------------

def test_standalone_executor_enter_exit_and_guards():
    ex = StandaloneExecutor(lots=1, lot_size=75)
    assert ex.exit("flat", price=25000)["accepted"] is False  # cannot exit when flat

    # A 30-point stop risks Rs.2,250 for one 75-unit lot, within the budget.
    r = ex.enter("LONG", stop=24970, target=25100, reason="test", price=25000)
    assert r["accepted"] is True
    assert ex.snapshot()["in_position"] is True

    # cannot enter again while in a position
    assert ex.enter("SHORT", 25050, 24900, "again", 25000)["accepted"] is False

    out = ex.exit("target", price=25075)
    assert out["accepted"] is True
    assert out["points"] == 75.0
    assert out["pnl_proxy"] == 75.0 * 75
    assert ex.snapshot()["in_position"] is False
    assert len(ex.closed_trades) == 1


def test_standalone_executor_rejects_bad_direction():
    ex = StandaloneExecutor()
    assert ex.enter("SIDEWAYS", 1, 2, "x", 100)["accepted"] is False


# --------------------------------------------------------------------------
# Tool context routes orders through the executor
# --------------------------------------------------------------------------

def test_tool_context_do_order_routes_to_executor():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex, live_active=False, broker=None)
    assert ctx.action_tool_name() == "place_paper_order"

    # The latest synthetic close is 25029, so this 29-point stop fits one lot.
    res = ctx.do_order("ENTER_LONG", stop=25000, target=25080, reason="pivot bounce")
    assert res["accepted"] is True
    assert ex.snapshot()["in_position"] is True
    assert ex.pos.direction == "LONG"

    # context tool payloads are JSON-serialisable dicts
    assert ctx.pivot_and_levels_payload()["available"] is True
    assert ctx.position_state_payload()["in_position"] is True


def test_tool_context_allows_only_one_accepted_side_effect_per_pass():
    """ENTER -> EXIT -> ENTER from one agent pass executes only the first action."""
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)

    # Reasons are realistic because SLH-007 rejects placeholder justifications on
    # entries; what this test exercises is the one-side-effect state machine.
    first = ctx.do_order("ENTER_LONG", stop=25000, target=25080, reason="first action of the pass")
    second = ctx.do_order("EXIT", stop=0, target=0, reason="second action of the pass")
    third = ctx.do_order("ENTER_SHORT", stop=25060, target=24950, reason="third action of the pass")

    assert first["accepted"] is True
    assert second["accepted"] is False
    assert third["accepted"] is False
    assert ctx.state.value == "CONSUMED"
    assert ex.snapshot()["direction"] == "LONG"


def test_tool_context_rechecks_generation_inside_execution_lock():
    ex = StandaloneExecutor()
    current = {"generation": 8}
    ctx = SLHuntingToolContext.build(
        _candles(),
        ex,
        generation=7,
        generation_is_current=lambda generation: generation == current["generation"],
    )

    result = ctx.do_order("ENTER_LONG", stop=25000, target=25080, reason="stale generation probe")

    assert result["accepted"] is False
    assert "generation" in result["reason"]
    assert ctx.state.value == "EXPIRED"
    assert ex.snapshot()["in_position"] is False


# --------------------------------------------------------------------------
# Agent.decide with the fake runner
# --------------------------------------------------------------------------

def test_agent_decide_parses_canned_json_and_stamps_model():
    canned = json.dumps(
        {
            "action": "HOLD",
            "stop": 0,
            "target": 0,
            "confidence": 3,
            "setup": "none",
            "reasoning": "No confirmed setup at a level; waiting.",
            "model_used": "ignored-will-be-overwritten",
        }
    )
    agent = SLHuntingAgent(model="test-model", runner=_FakeRunner(canned))
    decision = agent.decide(_candles(), StandaloneExecutor())
    assert isinstance(decision, SLHuntingDecision)
    assert decision.action == "HOLD"
    assert decision.confidence == 3
    assert decision.model_used == "test-model"  # stamped by the agent


def test_tool_execution_is_authoritative_when_final_json_disagrees():
    async def _runner(prompt, *, system_prompt, model, max_turns, tool_context=None):
        result = tool_context.do_order(
            "ENTER_LONG", stop=25000, target=25080, reason="accepted tool action"
        )
        assert result["accepted"] is True
        return AgentRunResult(
            text=json.dumps(
                {
                    "action": "HOLD",
                    "confidence": 2,
                    "setup": "contradictory_final",
                    "reasoning": "The final text disagrees with the accepted tool call.",
                }
            )
        )

    ex = StandaloneExecutor()
    decision = SLHuntingAgent(model="test-model", runner=_runner).decide(_candles(), ex)

    assert decision.action == "ENTER_LONG"
    assert decision.stop == 25000
    assert decision.target == 25080
    assert ex.snapshot()["in_position"] is True


def test_unexecuted_final_order_claim_is_downgraded_to_hold():
    claimed_entry = json.dumps(
        {
            "action": "ENTER_LONG",
            "stop": 25000,
            "target": 25080,
            "confidence": 9,
            "setup": "claimed_only",
            "reasoning": "Claims an entry without calling the order tool.",
        }
    )
    decision = SLHuntingAgent(model="test-model", runner=_FakeRunner(claimed_entry)).decide(
        _candles(), StandaloneExecutor()
    )
    assert decision.action == "HOLD"
    assert decision.setup == "unexecuted_action"


def test_sdk_timeout_must_be_between_five_and_120_seconds():
    import pytest

    for invalid in (0, 4.99, 120.01, float("inf")):
        with pytest.raises(ValueError):
            SLHuntingAgent(model="test-model", runner=_FakeRunner("{}"), sdk_timeout_seconds=invalid)
    assert SLHuntingAgent(model="test-model", runner=_FakeRunner("{}"), sdk_timeout_seconds=5)
    assert SLHuntingAgent(model="test-model", runner=_FakeRunner("{}"), sdk_timeout_seconds=120)


def test_agent_decide_holds_on_malformed_output():
    agent = SLHuntingAgent(model="test-model", runner=_FakeRunner("this is not json"))
    decision = agent.decide(_candles(), StandaloneExecutor())
    assert decision.action == "HOLD"
    assert decision.setup == "agent_error"


def test_agent_decide_on_empty_candles_holds():
    agent = SLHuntingAgent(model="test-model", runner=_FakeRunner("{}"))
    empty = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])
    decision = agent.decide(empty, StandaloneExecutor())
    assert decision.action == "HOLD"
    assert decision.setup == "no_data"


# --------------------------------------------------------------------------
# _raise_for_error_result — classify the CLI's failed-API-call result by HTTP status
# (the "is_error=True, subtype=success" case that otherwise surfaces opaquely as
#  "Claude Code returned an error result: success").
# --------------------------------------------------------------------------

class _FakeResult:
    """Minimal stand-in for the SDK ResultMessage (is_error / api_error_status / result)."""

    def __init__(self, is_error: bool, api_error_status=None, result: str | None = None):
        self.is_error = is_error
        self.api_error_status = api_error_status
        self.result = result


def test_raise_for_error_result_classifies_api_status():
    import pytest
    from sl_hunting_agent import (
        SLHuntingAgentError,
        SLHuntingAuthError,
        SLHuntingUsageLimitError,
        _raise_for_error_result,
    )

    # 401 / 403 -> auth error, with an actionable, content-free message.
    with pytest.raises(SLHuntingAuthError) as ei:
        _raise_for_error_result(_FakeResult(True, 401))
    assert "401" in str(ei.value) and "claude" in str(ei.value).lower()
    with pytest.raises(SLHuntingAuthError):
        _raise_for_error_result(_FakeResult(True, 403))

    # 429 -> usage limit
    with pytest.raises(SLHuntingUsageLimitError):
        _raise_for_error_result(_FakeResult(True, 429))

    # Other HTTP errors -> generic agent error (NOT the auth/usage subclasses).
    with pytest.raises(SLHuntingAgentError) as ei2:
        _raise_for_error_result(_FakeResult(True, 500))
    assert not isinstance(ei2.value, (SLHuntingAuthError, SLHuntingUsageLimitError))
    assert "500" in str(ei2.value)

    # Not an error result, or no result at all -> no raise (returns None).
    assert _raise_for_error_result(_FakeResult(False, None)) is None
    assert _raise_for_error_result(None) is None


def test_raise_for_error_result_classifies_no_status_auth_and_usage_text():
    """SLH-004 (live 2026-07-13): an expired LOCAL OAuth token the CLI cannot refresh
    headlessly comes back as an error result with NO api_error_status — the result
    text is the only tell. It must map to the actionable auth error (run
    `claude setup-token`), not the opaque generic one."""
    import pytest
    from sl_hunting_agent import (
        SLHuntingAgentError,
        SLHuntingAuthError,
        SLHuntingUsageLimitError,
        _raise_for_error_result,
    )

    with pytest.raises(SLHuntingAuthError) as ei:
        _raise_for_error_result(_FakeResult(
            True, None,
            result="Failed to authenticate: OAuth session expired and could not be refreshed",
        ))
    msg = str(ei.value)
    assert "setup-token" in msg
    assert "HTTP" not in msg  # no invented status code in the message

    # A no-status usage-limit text maps to the usage-limit error (same markers as
    # the ProcessError path's _mentions_usage_limit).
    with pytest.raises(SLHuntingUsageLimitError):
        _raise_for_error_result(_FakeResult(True, None, result="You have hit your usage limit."))

    # Unrecognised no-status text stays the generic, content-free error.
    with pytest.raises(SLHuntingAgentError) as ei2:
        _raise_for_error_result(_FakeResult(True, None, result="something exploded"))
    assert not isinstance(ei2.value, (SLHuntingAuthError, SLHuntingUsageLimitError))
    assert "no api_error_status" in str(ei2.value)


def test_agent_decide_logs_actionable_auth_error(caplog):
    """A 401 from the SDK path makes decide() HOLD AND log the fix, not an opaque trace."""
    import logging

    from sl_hunting_agent import SLHuntingAuthError

    class _AuthFailRunner:
        async def __call__(self, prompt, *, system_prompt, model, max_turns, tool_context=None):
            raise SLHuntingAuthError(401)

    agent = SLHuntingAgent(model="test-model", runner=_AuthFailRunner())
    with caplog.at_level(logging.WARNING):
        decision = agent.decide(_candles(), StandaloneExecutor())
    assert decision.action == "HOLD" and decision.setup == "agent_error"  # fail-soft held
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "401" in logged and "claude" in logged.lower()  # actionable fix in the log


# --------------------------------------------------------------------------
# Fast mode ("disable extended thinking") must build a VALID thinking config.
# Regression: ThinkingConfigDisabled is a TypedDict, so a bare ThinkingConfigDisabled()
# is {} (no "type" key). Passing that to the SDK makes _build_command raise
# `KeyError: 'type'` on `thinking["type"]` -- i.e. fast mode never worked.
# --------------------------------------------------------------------------

def test_disabled_thinking_config_carries_type_key():
    import pytest

    sdk = pytest.importorskip("claude_agent_sdk")
    from sl_hunting_agent import _disabled_thinking_config

    cfg = _disabled_thinking_config(sdk)
    assert cfg is not None
    # The SDK does `thinking["type"]`; a config without it KeyErrors in _build_command.
    assert cfg["type"] == "disabled"

    # Guard against regressing to the bare call: ThinkingConfigDisabled() is the {} trap.
    assert dict(sdk.ThinkingConfigDisabled()) == {}


def test_disabled_thinking_config_none_when_sdk_lacks_it():
    from sl_hunting_agent import _disabled_thinking_config

    class _OldSdk:  # too old to expose ThinkingConfigDisabled -> caller warns, no thinking
        pass

    assert _disabled_thinking_config(_OldSdk()) is None


# --------------------------------------------------------------------------
# MasterWorkerExecutor duck-types the worker
# --------------------------------------------------------------------------

class _FakePos:
    def __init__(self):
        self.active = False
        self.direction = ""
        self.entry_underlying = 0.0
        self.stop_underlying = 0.0
        self.target_underlying = 0.0


class _FakeWorker:
    def __init__(self):
        self.pos = _FakePos()
        self.entries = []

    def enter_position(self, direction, entry_underlying, stop_underlying=0.0, target_underlying=0.0):
        self.entries.append((direction, entry_underlying, stop_underlying, target_underlying))
        self.pos.active = True
        self.pos.direction = direction
        self.pos.entry_underlying = entry_underlying
        self.pos.stop_underlying = stop_underlying
        self.pos.target_underlying = target_underlying
        return True

    def exit_position(self, reason):
        self.pos = _FakePos()

    def _get_open_position_pnl(self):
        return 123.0


def test_master_worker_executor_delegates():
    w = _FakeWorker()
    ex = MasterWorkerExecutor(w)
    assert ex.snapshot() == {"in_position": False}

    r = ex.enter("LONG", stop=24950, target=25100, reason="x", price=25000)
    assert r["accepted"] is True
    assert w.entries == [("LONG", 25000.0, 24950.0, 25100.0)]
    snap = ex.snapshot()
    assert snap["in_position"] is True and snap["unrealized_pnl"] == 123.0

    # cannot enter again while in a position
    assert ex.enter("SHORT", 1, 2, "y", 25000)["accepted"] is False
    assert ex.exit("done", price=25050)["accepted"] is True
    assert ex.snapshot()["in_position"] is False


class _CooldownWorker(_FakeWorker):
    """Worker exposing the SLH-005 cooldown the real master worker provides."""

    def __init__(self, remaining):
        super().__init__()
        self.remaining = remaining

    def post_exit_cooldown_remaining_seconds(self):
        return self.remaining


def test_entry_rejected_while_post_exit_cooldown_runs():
    """SLH-005: the prompt's re-entry gate is judgement and was talked past twice in
    live trading (23 + 27 Jul 2026) by relabelling the same structure as a new setup.
    The order tool must refuse the entry outright, with a reason the model can read."""
    ex = MasterWorkerExecutor(_CooldownWorker(212.0))
    r = ex.enter("SHORT", stop=24000, target=23900, reason="4th trendline touch", price=23950)
    assert r["accepted"] is False
    assert "cooldown" in r["reason"].lower()
    assert "212" in r["reason"]          # tells the agent how long is left
    assert ex._w.entries == []           # nothing reached the worker


def test_entry_allowed_once_cooldown_has_elapsed():
    ex = MasterWorkerExecutor(_CooldownWorker(0.0))
    assert ex.enter("SHORT", stop=24000, target=23900, reason="ok", price=23950)["accepted"] is True


def test_cooldown_never_blocks_an_exit():
    """Entries only. A cooldown must never trap an open position."""
    w = _CooldownWorker(999.0)
    ex = MasterWorkerExecutor(w)
    w.pos.active = True
    assert ex.exit("premise dead", price=23950)["accepted"] is True


def test_broken_cooldown_hook_blocks_live_entry():
    """Live money must not enter when its post-exit safety state is unreadable."""

    class _Boom(_FakeWorker):
        live_trading = True

        def post_exit_cooldown_remaining_seconds(self):
            raise RuntimeError("clock unavailable")

    ex = MasterWorkerExecutor(_Boom())
    result = ex.enter("LONG", stop=1, target=2, reason="x", price=25000)
    assert result["accepted"] is False
    assert "cooldown safety check unavailable" in result["reason"].lower()
    assert ex._w.entries == []


def test_broken_cooldown_hook_remains_fail_open_for_paper():
    """Paper experiments stay available when the optional cooldown hook raises."""

    class _Boom(_FakeWorker):
        live_trading = False

        def post_exit_cooldown_remaining_seconds(self):
            raise RuntimeError("clock unavailable")

    ex = MasterWorkerExecutor(_Boom())
    assert ex.enter("LONG", stop=1, target=2, reason="x", price=25000)["accepted"] is True


def test_invalid_cooldown_values_block_live_entry():
    """NaN, infinity, negative, and non-numeric state cannot bypass live safety."""
    for invalid in (float("nan"), float("inf"), float("-inf"), -1.0, "broken"):
        worker = _CooldownWorker(invalid)
        worker.live_trading = True
        ex = MasterWorkerExecutor(worker)

        result = ex.enter("LONG", stop=1, target=2, reason="x", price=25000)

        assert result["accepted"] is False, invalid
        assert "cooldown safety check unavailable" in result["reason"].lower()
        assert worker.entries == []


def test_worker_without_cooldown_hook_still_enters():
    """Duck-typed: the standalone runner / older workers have no cooldown at all."""
    ex = MasterWorkerExecutor(_FakeWorker())
    assert ex.enter("LONG", stop=1, target=2, reason="x", price=25000)["accepted"] is True


# --------------------------------------------------------------------------
# SLH-016: an entry whose stop is already breached at the fill is refused
# --------------------------------------------------------------------------

class _SpotWorker(_FakeWorker):
    """Worker exposing the spot accessor the real master worker uses at fill.

    `AtmSingleLegStrategyWorker.enter_position` reads the live underlying through
    `_get_underlying_spot` and logs it beside the model's claimed entry, so the
    two were already side by side in every ENTRY line -- nothing compared them.
    """

    def __init__(self, spot):
        super().__init__()
        self.spot = spot

    def _get_underlying_spot(self, fallback=0.0):
        if isinstance(self.spot, BaseException):
            raise self.spot
        return self.spot


def test_long_entry_refused_when_the_stop_is_already_breached_at_the_fill():
    """SLH-016, measured on this book at 2026-09-15 09:15:55.

    The order tool fired with entry 23571.40 and stop 23566.30 -- a 5.1-point
    allowance, so the risk budget granted the 5-lot CAP -- while live spot was
    already 23493.25, i.e. 73 points BEYOND the stop. A maximum-size position
    opened past its own stop and was closed four seconds later. v4x has said
    since 2026-09-04 that the stop is a distance from the FILL; prose did not
    bind, exactly as it failed to for the re-entry gate before SLH-005.
    """
    worker = _SpotWorker(23493.25)
    ex = MasterWorkerExecutor(worker)

    result = ex.enter(
        "LONG", stop=23566.30, target=23650.0, reason="opening drive", price=23571.40
    )

    assert result["accepted"] is False
    assert "23566.30" in result["reason"]      # the stop it asked for
    assert "23493.25" in result["reason"]      # the price actually in front of it
    assert worker.entries == []                # nothing reached the worker


def test_short_entry_refused_when_the_stop_is_already_breached_at_the_fill():
    """A SHORT stop sits ABOVE price, so it is breached from the other side."""
    worker = _SpotWorker(23400.00)
    ex = MasterWorkerExecutor(worker)

    result = ex.enter(
        "SHORT", stop=23397.55, target=23300.0, reason="gap rejection", price=23376.90
    )

    assert result["accepted"] is False
    assert "23397.55" in result["reason"]
    assert "23400.00" in result["reason"]
    assert worker.entries == []


def test_an_entry_with_room_left_is_still_accepted():
    """The gate refuses only a stop already taken -- not a merely tight one."""
    worker = _SpotWorker(23571.40)
    ex = MasterWorkerExecutor(worker)

    assert ex.enter(
        "LONG", stop=23566.30, target=23650.0, reason="ok", price=23571.40
    )["accepted"] is True
    assert worker.entries == [("LONG", 23571.40, 23566.30, 23650.0)]


def test_a_stop_exactly_at_spot_is_refused():
    """Zero room is not room. Touching the stop closes the position."""
    worker = _SpotWorker(23566.30)
    ex = MasterWorkerExecutor(worker)

    assert ex.enter(
        "LONG", stop=23566.30, target=23650.0, reason="x", price=23571.40
    )["accepted"] is False
    assert worker.entries == []


def test_the_breached_stop_gate_never_blocks_an_exit():
    """Entries only. A breached stop is precisely when an exit must stay open."""
    worker = _SpotWorker(23493.25)
    ex = MasterWorkerExecutor(worker)
    worker.pos.active = True

    assert ex.exit("stop hit", price=23493.25)["accepted"] is True


def test_worker_without_a_spot_accessor_still_enters():
    """Duck-typed: the standalone paper runner exposes no spot at all."""
    ex = MasterWorkerExecutor(_FakeWorker())
    assert ex.enter(
        "LONG", stop=23566.30, target=23650.0, reason="x", price=23571.40
    )["accepted"] is True


def test_an_unreadable_spot_leaves_the_decision_to_enter_position():
    """No second opinion invented here when the feed is down.

    The gate cannot compare against a price it does not have, so it stands
    aside rather than guessing. Nothing is lost: the real
    `AtmSingleLegStrategyWorker.enter_position` already refuses outright when
    `_get_underlying_spot` comes back non-positive, logging "Skipping %s entry
    because NIFTY spot LTP was unavailable."
    """
    for unreadable in (0.0, -1.0, float("nan"), float("inf"), RuntimeError("feed down")):
        worker = _SpotWorker(unreadable)
        ex = MasterWorkerExecutor(worker)

        result = ex.enter(
            "LONG", stop=23566.30, target=23650.0, reason="x", price=23571.40
        )

        assert result["accepted"] is True, unreadable


def test_a_breached_stop_is_refused_for_paper_too():
    """Not live-only: a dead-on-arrival paper trade still poisons the journal."""
    worker = _SpotWorker(23493.25)
    worker.live_trading = False
    ex = MasterWorkerExecutor(worker)

    assert ex.enter(
        "LONG", stop=23566.30, target=23650.0, reason="x", price=23571.40
    )["accepted"] is False


# --------------------------------------------------------------------------
# SLH-002: agent-provided ENTRY stop/target must be sane at the order tool.
# The mechanical per-poll exit uses these UNDERLYING levels verbatim, so a
# hallucinated stop (wrong side / absurd distance / non-finite) silently
# disables the stop for that trade -- only max-loss and square-off remain.
# The order tool is the one price-aware choke point, so it validates there
# and rejects, which the agent sees mid-loop and can correct.
# --------------------------------------------------------------------------

def test_do_order_rejects_wrong_side_stop_for_long():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    res = ctx.do_order("ENTER_LONG", stop=price + 50, target=price + 100, reason="stop above price")
    assert res["accepted"] is False
    assert ex.snapshot()["in_position"] is False


def test_do_order_rejects_wrong_side_target_for_short():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    res = ctx.do_order("ENTER_SHORT", stop=price + 50, target=price + 100, reason="target above price")
    assert res["accepted"] is False
    assert ex.snapshot()["in_position"] is False


def test_do_order_rejects_nonpositive_and_nonfinite_levels():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    bad_pairs = [
        (0.0, price + 100),            # missing stop on an entry
        (-1e9, price + 100),           # hallucinated negative stop
        (float("nan"), price + 100),   # non-finite stop
        (price - 50, float("inf")),    # non-finite target
    ]
    for stop, target in bad_pairs:
        res = ctx.do_order("ENTER_LONG", stop=stop, target=target, reason="garbage levels")
        assert res["accepted"] is False, (stop, target)
    assert ex.snapshot()["in_position"] is False


def test_do_order_rejects_levels_too_far_from_price():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    # A stop 10% away dwarfs any real SL-Hunting stop (>3% band).
    res = ctx.do_order("ENTER_LONG", stop=price * 0.90, target=price + 100, reason="stop too far")
    assert res["accepted"] is False
    # A target 20% away is outside the 10% band.
    res2 = ctx.do_order("ENTER_LONG", stop=price - 30, target=price * 1.20, reason="target too far")
    assert res2["accepted"] is False
    assert ex.snapshot()["in_position"] is False


def test_do_order_accepts_sane_entry_and_exit_ignores_levels():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    res = ctx.do_order("ENTER_LONG", stop=price - 30, target=price + 60, reason="pivot bounce")
    assert res["accepted"] is True
    assert ex.snapshot()["in_position"] is True
    # A later agent pass gets a fresh context. EXIT carries no meaningful levels
    # (schema placeholder 0) and is never blocked by entry-level validation.
    exit_ctx = SLHuntingToolContext.build(_candles(), ex)
    out = exit_ctx.do_order("EXIT", stop=0.0, target=0.0, reason="premise done")
    assert out["accepted"] is True
    assert ex.snapshot()["in_position"] is False


# --------------------------------------------------------------------------
# SLH-007: the order tool's `reason` is the PERMANENT record of the trade.
#
# Root cause (2026-07-29, and 20/21/24 Jul before it): the string the model
# passes here is what reaches `exit_position(reason)` -> the journal's
# `outcome.exit_reason`, the log line and the Telegram alert. The model's own
# final-JSON reasoning is written ~25s LATER and never reaches the journal, so
# a throwaway `reason` here is lost information, not a cosmetic blemish. Four
# of 46 journal rows carry "placeholder" / "placeholder - will not call,
# holding" as their permanent exit reason.
#
# ENTRY may be rejected so the model corrects itself mid-loop (same mechanism
# as the levels check). An EXIT must NEVER be rejected for this -- refusing an
# exit would keep a live position open -- so it is accepted and the unusable
# reason is replaced with an explicit sentinel.
# --------------------------------------------------------------------------

def test_do_order_rejects_placeholder_reason_on_entry():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    for junk in ("placeholder", "  ", "", "n/a", "TBD", "placeholder - will not call, holding"):
        res = ctx.do_order("ENTER_LONG", stop=price - 30, target=price + 60, reason=junk)
        assert res["accepted"] is False, junk
        assert "reason" in res
    # Nothing was opened by any of the rejected attempts.
    assert ex.snapshot()["in_position"] is False
    # A real justification still goes through on the SAME context (rejections
    # leave the pass ACTIVE so the model can correct itself).
    ok = ctx.do_order(
        "ENTER_LONG", stop=price - 30, target=price + 60,
        reason="double bottom at the pivot with a confirmed hammer",
    )
    assert ok["accepted"] is True
    assert ex.snapshot()["in_position"] is True


def test_do_order_sanitises_rather_than_rejects_verbose_entry_reasons():
    """Length and control characters are TRIMMED on entry, never bounced.

    Rejecting on length would cost an SDK round-trip inside a one-minute bar on
    essentially every trade: measured on the shipped journal, 38 of 39
    model-written reasons run past 120 characters (median 300). Only a reason
    that says NOTHING is grounds for refusal -- see the placeholder test below.
    """
    from sl_hunting_tools import MAX_REASON_CHARS

    ex = StandaloneExecutor()
    price = SLHuntingToolContext.build(_candles(), ex).last_price
    for reason, expected in (
        ("pivot bounce\nwith confirmation", "pivot bounce with confirmation"),
        ("pivot bounce\twith confirmation", "pivot bounce with confirmation"),
        ("x" * (MAX_REASON_CHARS + 50), "x" * MAX_REASON_CHARS),
    ):
        ex = StandaloneExecutor()
        ctx = SLHuntingToolContext.build(_candles(), ex)
        result = ctx.do_order(
            "ENTER_LONG",
            stop=price - 30,
            target=price + 60,
            reason=reason,
        )
        assert result["accepted"] is True, reason
        # What was RECORDED is the sanitised one-liner, not the raw input.
        assert ex.pos.reason == expected


def test_a_realistic_model_reason_is_accepted_unchanged():
    """Regression guard for the 120-char cap that would have bounced real traffic."""
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    realistic = (
        "NIFTY formed a double top at ~24039 after the opening gap-fill spike, with a "
        "confirmed shooting star trapping breakout buyers; price then failed to reclaim "
        "the 50% fibo and is rolling over, with BankNIFTY corroborating below its pivot."
    )
    assert len(realistic) > 120
    result = ctx.do_order(
        "ENTER_LONG", stop=price - 30, target=price + 60, reason=realistic
    )
    assert result["accepted"] is True
    assert ex.pos.reason == realistic


def test_a_junk_exit_reason_bounces_once_then_exits_and_records_the_sentinel():
    """An exit is still always AVAILABLE -- now on the second attempt (SLH-018).

    "placeholder" resolves to the very same no-reason sentinel as an empty
    string, so it is the same class of anomaly and earns the same single
    bounce. What SLH-007 guarantees is untouched: the position comes out, and
    the junk never becomes the permanent record.
    """
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    assert ctx.do_order(
        "ENTER_LONG", stop=price - 30, target=price + 60, reason="pivot bounce with confirmation",
    )["accepted"] is True

    bounced = SLHuntingToolContext.build(_candles(), ex).do_order(
        "EXIT", stop=0.0, target=0.0, reason="placeholder"
    )
    assert bounced["accepted"] is False
    assert ex.snapshot()["in_position"] is True, "the bounce must not close anything"

    out = SLHuntingToolContext.build(_candles(), ex).do_order(
        "EXIT", stop=0.0, target=0.0, reason="placeholder"
    )
    assert out["accepted"] is True
    assert ex.snapshot()["in_position"] is False
    # The junk never becomes the permanent record; it is replaced by a sentinel
    # that says plainly that the model supplied nothing usable.
    recorded = ex.closed_trades[-1]["exit_reason"]
    assert "placeholder" not in recorded.lower()
    assert "no reason supplied" in recorded.lower()


def test_do_order_preserves_a_real_exit_reason_verbatim():
    """Regression guard: normalisation must not touch genuine model reasoning."""
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    ctx.do_order("ENTER_LONG", stop=price - 30, target=price + 60, reason="pivot bounce confirmed")
    real = "Long thesis stalled below the swing high; market structure flipped down."
    exit_ctx = SLHuntingToolContext.build(_candles(), ex)
    out = exit_ctx.do_order("EXIT", stop=0.0, target=0.0, reason=real)
    assert out["accepted"] is True
    assert ex.closed_trades[-1]["exit_reason"] == real


def test_do_order_sanitizes_and_truncates_exit_reason_without_blocking():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    price = ctx.last_price
    assert ctx.do_order(
        "ENTER_LONG",
        stop=price - 30,
        target=price + 60,
        reason="pivot bounce with confirmation",
    )["accepted"] is True

    from sl_hunting_tools import MAX_REASON_CHARS

    raw = "Premise failed\n" + ("x" * (MAX_REASON_CHARS + 100))
    result = SLHuntingToolContext.build(_candles(), ex).do_order(
        "EXIT", stop=0.0, target=0.0, reason=raw
    )

    assert result["accepted"] is True
    recorded = ex.closed_trades[-1]["exit_reason"]
    assert "\n" not in recorded
    assert len(recorded) == MAX_REASON_CHARS


def test_slh009_entry_requires_a_note_check_when_a_note_applies():
    """SLH-009: a pre-open note may not be passed over in silence.

    On 2026-08-03 the agent faded a gap-up on a day its own note said gap-up means
    do NOT target buyers, never mentioned the note at all, and was stopped in 27
    seconds. Code cannot check COMPLIANCE -- which branch applies depends on the
    open, which only the model can read -- but it can make silence impossible.
    """
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex, premarket_note_active=True)
    price = ctx.last_price

    res = ctx.do_order(
        "ENTER_LONG", stop=price - 30, target=price + 60,
        reason="double bottom at the pivot with a confirmed hammer",
    )
    assert res["accepted"] is False
    assert "note_check" in res["reason"]
    assert ex.snapshot()["in_position"] is False


def test_slh009_contradicting_the_note_is_allowed():
    """The note stays ADVISORY: disagreeing is a valid answer, not a refusal."""
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex, premarket_note_active=True)
    price = ctx.last_price

    res = ctx.do_order(
        "ENTER_SHORT", stop=price + 30, target=price - 60,
        reason="opening spike trapped fresh buyers; shooting star confirmed",
        note_check="CONTRADICTS: note says gap-up means follow the gap, but the "
                   "spike trapped buyers so I am fading it",
    )
    assert res["accepted"] is True
    assert ex.snapshot()["in_position"] is True


def test_slh009_rejects_a_verdict_without_a_branch():
    """AGREES on its own does not prove the note was read."""
    ex = StandaloneExecutor()
    price = SLHuntingToolContext.build(_candles(), ex).last_price
    for bad in ("AGREES", "MAYBE: the note is unclear", "   "):
        ctx = SLHuntingToolContext.build(_candles(), ex, premarket_note_active=True)
        res = ctx.do_order(
            "ENTER_LONG", stop=price - 30, target=price + 60,
            reason="double bottom at the pivot with a confirmed hammer",
            note_check=bad,
        )
        assert res["accepted"] is False, bad
    assert ex.snapshot()["in_position"] is False


def test_slh009_is_dormant_when_no_note_applies_and_never_blocks_an_exit():
    """No note today -> nothing changes. And an EXIT is never gated on it."""
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex, premarket_note_active=False)
    price = ctx.last_price
    assert ctx.do_order(
        "ENTER_LONG", stop=price - 30, target=price + 60,
        reason="double bottom at the pivot with a confirmed hammer",
    )["accepted"] is True

    # Even with a note active, exits must never be refused for want of a note_check.
    exit_ctx = SLHuntingToolContext.build(_candles(), ex, premarket_note_active=True)
    out = exit_ctx.do_order(
        "EXIT", stop=0.0, target=0.0, reason="premise invalidated; booking the loss"
    )
    assert out["accepted"] is True
    assert ex.snapshot()["in_position"] is False


def test_reason_bound_has_exactly_one_definition():
    """The tool and the executor must never disagree about what was recorded.

    They trim the same string in two places; if the two caps drift, the tool
    reports one width while the journal keeps another.
    """
    from sl_hunting_executor import MAX_ORDER_REASON_CHARS
    from sl_hunting_tools import MAX_REASON_CHARS

    assert MAX_REASON_CHARS is MAX_ORDER_REASON_CHARS


def test_order_tool_description_tells_the_model_the_reason_is_permanent():
    """The root cause was the model not knowing this string is kept."""
    from sl_hunting_tools import order_tool_description

    text = order_tool_description("paper").lower()
    assert "permanent" in text
    assert "journal" in text
    assert "placeholder" in text  # names the exact failure it is preventing


# --------------------------------------------------------------------------
# SLH-003: the system prompt must reach the SDK as a FILE, never a string.
# The SDK passes a string system prompt to the spawned `claude` CLI as a
# literal `--system-prompt` argv entry; Windows caps a child process command
# line at 32,767 characters and build_system_prompt() alone exceeds that
# (~37k chars since v3f-v3h), so the spawn dies with WinError 206 — which the
# SDK misreports as CLINotFoundError ("reinstall claude-agent-sdk").
# --------------------------------------------------------------------------

def test_system_prompt_as_file_writes_text_and_reuses_path():
    agent = SLHuntingAgent(model="test-model", runner=_FakeRunner("{}"))
    text = "K" * 40_000  # comfortably past the 32,767-char argv cap
    opt = agent._system_prompt_as_file(text)
    assert opt["type"] == "file"
    with open(opt["path"], encoding="utf-8") as fh:
        assert fh.read() == text
    # The next bar reuses the same file — no per-bar temp-file churn.
    assert agent._system_prompt_as_file(text)["path"] == opt["path"]


def test_default_run_hands_the_sdk_a_system_prompt_file(monkeypatch):
    import pytest

    sdk = pytest.importorskip("claude_agent_sdk")
    captured = {}

    def _fake_query(*, prompt, options):
        captured["options"] = options

        async def _gen():
            return
            yield  # pragma: no cover - makes this an async generator

        return _gen()

    monkeypatch.setattr(sdk, "query", _fake_query)

    ctx = SLHuntingToolContext.build(_candles(), StandaloneExecutor())
    agent = SLHuntingAgent(model="test-model")
    big = "K" * 40_000
    result = SLHuntingAgent._run_sync(
        agent._default_run(
            "prompt", system_prompt=big, model="test-model", max_turns=3, tool_context=ctx
        )
    )
    assert result.text == ""
    sp = captured["options"].system_prompt
    assert isinstance(sp, dict) and sp.get("type") == "file"  # never a raw argv string
    with open(sp["path"], encoding="utf-8") as fh:
        assert fh.read() == big


def test_default_run_switches_off_every_built_in_tool(monkeypatch):
    """SLH-022: the live agent must reach ONLY its own MCP tools.

    `permission_mode="dontAsk"` denies just the tools that would ask, so the
    CLI still ran the ones that never do: the agent executed `echo` shell
    commands on 1 and 5 Oct 2026 and spawned an Agent subagent on 6 Oct.
    `tools=[]` is what removes the built-ins; every allowed tool must be one of
    ours.
    """
    import pytest

    sdk = pytest.importorskip("claude_agent_sdk")
    captured = {}

    def _fake_query(*, prompt, options):
        captured["options"] = options

        async def _gen():
            return
            yield  # pragma: no cover - makes this an async generator

        return _gen()

    monkeypatch.setattr(sdk, "query", _fake_query)
    ctx = SLHuntingToolContext.build(_candles(), StandaloneExecutor())
    agent = SLHuntingAgent(model="test-model")
    SLHuntingAgent._run_sync(
        agent._default_run(
            "prompt", system_prompt="short", model="test-model", max_turns=3, tool_context=ctx
        )
    )
    options = captured["options"]
    assert options.tools == []
    assert options.permission_mode == "dontAsk"
    assert options.setting_sources == []
    assert options.allowed_tools
    assert all(name.startswith("mcp__slhunting__") for name in options.allowed_tools)


def test_cli_spawn_winerror_206_maps_to_actionable_message():
    """A WinError-206 CLINotFoundError must NOT tell the operator to reinstall."""
    import pytest

    sdk = pytest.importorskip("claude_agent_sdk")
    from sl_hunting_agent import SLHuntingAgentError

    class _Win206Error(FileNotFoundError):
        # Class attribute stands in for OSError.winerror so this test also runs
        # on the POSIX CI runners, where OSError has no winerror at all.
        winerror = 206

    def _fake_query(*, prompt, options):
        async def _gen():
            raise sdk.CLINotFoundError("Claude Code not found at: X") from _Win206Error(
                2, "The filename or extension is too long"
            )
            yield  # pragma: no cover - makes this an async generator

        return _gen()

    ctx = SLHuntingToolContext.build(_candles(), StandaloneExecutor())
    agent = SLHuntingAgent(model="test-model")

    import unittest.mock as mock

    with mock.patch.object(sdk, "query", _fake_query), pytest.raises(SLHuntingAgentError) as ei:
        SLHuntingAgent._run_sync(
            agent._default_run(
                "prompt", system_prompt="short", model="test-model",
                max_turns=3, tool_context=ctx,
            )
        )
    message = str(ei.value)
    assert "32,767" in message and "command line" in message.lower()
    assert "reinstall" not in message.lower()


def _result_error_class(sdk):
    """The SDK's ResultError (0.2.165+), or a stand-in with its shape on older SDKs."""
    cls = getattr(sdk, "ResultError", None)
    if cls is not None:
        return cls

    class _ResultError(sdk.ProcessError):
        def __init__(self, message, data=None, exit_code=None):
            data = data or {}
            self.api_error_status = data.get("api_error_status")
            self.result = data.get("result")
            super().__init__(message, exit_code=exit_code)

    return _ResultError


def _run_default_raising(sdk, exc):
    """Drive _default_run against a fake query() that raises `exc` immediately."""
    import unittest.mock as mock

    def _fake_query(*, prompt, options):
        async def _gen():
            raise exc
            yield  # pragma: no cover - makes this an async generator

        return _gen()

    ctx = SLHuntingToolContext.build(_candles(), StandaloneExecutor())
    agent = SLHuntingAgent(model="test-model")
    with mock.patch.object(sdk, "query", _fake_query):
        SLHuntingAgent._run_sync(
            agent._default_run(
                "prompt", system_prompt="short", model="test-model",
                max_turns=3, tool_context=ctx,
            )
        )


def test_result_error_is_classified_like_the_error_result_it_carries():
    """SDK 0.2.165 ends a failed run in ResultError, a ProcessError subclass.

    The ProcessError branch caught it before the typed classifier, so an expired
    login became a generic "process error" carrying the CLI's result text into
    the log, and the subscription's "session limit" wording was not recognised
    as a usage limit at all (both seen 2026-10-12).
    """
    import pytest

    sdk = pytest.importorskip("claude_agent_sdk")
    from sl_hunting_agent import SLHuntingAgentError, SLHuntingAuthError, SLHuntingUsageLimitError

    result_error = _result_error_class(sdk)
    limit = "You've hit your session limit · resets 8:20pm (Asia/Kolkata)"
    with pytest.raises(SLHuntingUsageLimitError):
        _run_default_raising(sdk, result_error(
            f"Claude Code returned an error result: {limit}",
            data={"is_error": True, "result": limit}, exit_code=1,
        ))
    with pytest.raises(SLHuntingAuthError):
        _run_default_raising(sdk, result_error(
            "Claude Code returned an error result: API Error: 401",
            data={"is_error": True, "api_error_status": 401, "result": "API Error: 401"},
            exit_code=1,
        ))
    with pytest.raises(SLHuntingAgentError) as ei:
        _run_default_raising(sdk, result_error(
            "Claude Code returned an error result: PRIVATE-RESULT-TEXT",
            data={"is_error": True, "result": "PRIVATE-RESULT-TEXT"}, exit_code=1,
        ))
    assert not isinstance(ei.value, (SLHuntingAuthError, SLHuntingUsageLimitError))
    assert "PRIVATE-RESULT-TEXT" not in str(ei.value)
    # A plain ProcessError (a CLI crash with no result) keeps its old message.
    with pytest.raises(SLHuntingAgentError) as ei2:
        _run_default_raising(sdk, sdk.ProcessError("Command failed", exit_code=2))
    assert "process error" in str(ei2.value)


# --------------------------------------------------------------------------
# SLH-001: the SDK call must be TIME-BOUNDED. decide() runs on the strategy
# worker's own thread -- while it blocks, the per-poll stop/target check,
# max-loss and the 15:15 square-off are all frozen, so a hung CLI call would
# suspend every mechanical protection for the open basket. And because the
# order tool has side effects, an ABANDONED call must also be disarmed so a
# late-waking loop cannot fire a zombie order against a market that moved on.
# --------------------------------------------------------------------------

def test_run_sync_raises_timeout_when_coroutine_hangs():
    import asyncio
    import time

    import pytest
    from sl_hunting_agent import SLHuntingTimeoutError

    async def _hang():
        await asyncio.sleep(30)
        return AgentRunResult(text="never")

    start = time.monotonic()
    with pytest.raises(SLHuntingTimeoutError):
        SLHuntingAgent._run_sync(_hang(), timeout_seconds=0.2)
    assert time.monotonic() - start < 5  # abandoned promptly, not after 30s


def test_run_sync_without_timeout_still_returns_result():
    async def _quick():
        return AgentRunResult(text="done", cost_usd=None)

    result = SLHuntingAgent._run_sync(_quick())
    assert result.text == "done"


def test_expired_tool_context_rejects_orders():
    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    ctx.expire("sdk_timeout")
    res = ctx.do_order("ENTER_LONG", stop=24990, target=25080, reason="late order after expiry")
    assert res["accepted"] is False
    assert "expired" in res["reason"]
    assert ex.snapshot()["in_position"] is False  # the executor was never touched


def test_agent_decide_times_out_holds_and_disarms_order_tool():
    """A hung SDK call ends as a fail-soft HOLD within the budget, and the
    abandoned loop's order tool is disarmed (no zombie orders later)."""
    import asyncio
    import time

    captured = {}

    class _HangingRunner:
        async def __call__(self, prompt, *, system_prompt, model, max_turns, tool_context=None):
            captured["tool_context"] = tool_context
            await asyncio.sleep(30)
            return AgentRunResult(text="{}")

    ex = StandaloneExecutor()
    agent = SLHuntingAgent(model="test-model", runner=_HangingRunner(), sdk_timeout_seconds=5)
    agent._sdk_timeout_seconds = 0.2
    start = time.monotonic()
    decision = agent.decide(_candles(), ex)
    assert time.monotonic() - start < 5          # bounded, not 30s
    assert decision.action == "HOLD"
    assert decision.setup == "agent_error"       # fail-soft, same family as other infra failures
    assert "timed out" in decision.reasoning.lower()

    # The runner's coroutine body runs on the abandoned daemon thread; give it a
    # beat to have captured the context (it starts well before the timeout).
    for _ in range(100):
        if "tool_context" in captured:
            break
        time.sleep(0.02)
    ctx = captured["tool_context"]
    late = ctx.do_order("ENTER_LONG", stop=24990, target=25080, reason="zombie order")
    assert late["accepted"] is False             # disarmed: refused, executor untouched
    assert ex.snapshot()["in_position"] is False


def test_timeout_error_carries_the_abandoned_thread():
    import asyncio

    import pytest
    from sl_hunting_agent import SLHuntingTimeoutError

    async def _hang():
        await asyncio.sleep(30)
        return AgentRunResult(text="never")

    with pytest.raises(SLHuntingTimeoutError) as ei:
        SLHuntingAgent._run_sync(_hang(), timeout_seconds=0.2)
    assert ei.value.thread is not None
    assert ei.value.thread.is_alive()  # still running -> the caller must gate on it


def test_hung_call_gates_next_bars_then_resumes_when_it_finishes():
    """Codex (PR #41): if the CLI keeps hanging, decide() must NOT spawn a fresh
    daemon thread + subprocess every bar. While a prior timed-out call is still
    alive, new bars are gated (fail-soft HOLD, no new call); once it finishes the
    agent resumes normally -- so at most ONE abandoned call exists at a time."""
    import asyncio
    import threading
    import time

    release = threading.Event()
    calls = {"n": 0}
    hold_json = '{"action": "HOLD", "confidence": 0, "reasoning": "ok", "setup": "none"}'

    async def _runner(prompt, *, system_prompt, model, max_turns, tool_context=None):
        calls["n"] += 1
        while not release.is_set():
            await asyncio.sleep(0.01)
        return AgentRunResult(text=hold_json)

    ex = StandaloneExecutor()
    agent = SLHuntingAgent(model="test-model", runner=_runner, sdk_timeout_seconds=5)
    agent._sdk_timeout_seconds = 0.2

    # Bar 1: the call hangs -> times out -> HOLD, one abandoned thread tracked.
    d1 = agent.decide(_candles(), ex)
    assert d1.action == "HOLD"
    assert calls["n"] == 1
    assert agent._abandoned_call is not None and agent._abandoned_call.is_alive()

    # Bar 2: prior call still hung -> gated, runner NOT invoked again.
    d2 = agent.decide(_candles(), ex)
    assert d2.action == "HOLD"
    assert "still" in d2.reasoning.lower()
    assert calls["n"] == 1

    # Let the abandoned call finish; once its thread dies the gate clears.
    release.set()
    for _ in range(200):
        if agent._abandoned_call is None or not agent._abandoned_call.is_alive():
            break
        time.sleep(0.02)

    # Bar 3: resumes normally -- a fresh call runs to completion.
    d3 = agent.decide(_candles(), ex)
    assert d3.action == "HOLD"
    assert calls["n"] == 2
    assert agent._abandoned_call is None


# --------------------------------------------------------------------------
# SLH-010: an EXIT the model did not mean to send.
#
# On 2026-08-19 09:38 the agent called the order tool with action=EXIT and an
# EMPTY reason, closing a live short. Its next pass reported: "analysis
# supported PROFIT-HOLD ... but the order tool was called with EXIT instead of
# intended HOLD". This was a MODEL error, not a host bug -- the tool call IS
# the execution -- and two things made it easy to make and easy to miss.
# --------------------------------------------------------------------------

def test_order_tool_description_says_hold_means_not_calling_the_tool():
    """The description offered three actions and never explained HOLD.

    A model deliberating "HOLD vs EXIT" found no way to express HOLD through
    the tool, and EXIT was the nearest available option. It must also learn
    that an EXIT is unlike an entry: not validated, and not correctable once
    it has executed.

    SLH-018 narrowed the old "never rejected" wording, so the description must
    now state the one exception exactly. A model told an EXIT can never be
    refused, that then receives a refusal, has been handed a contract its tool
    does not keep -- which is the same unwired-fact failure SLH-017 exists to
    prevent, arriving from the other side.
    """
    from sl_hunting_tools import order_tool_description

    text = order_tool_description("paper").lower()
    assert "calling this tool is itself the action" in text
    assert "do not call this tool at all" in text
    assert "there is no hold action" in text
    # Still not validated, and still final once it has gone through.
    assert "cannot be corrected or undone" in text
    # The single, bounded exception -- and the way out of it.
    assert "the only thing that can send an exit back is omitting the reason" in text
    assert "only once" in text
    assert "send the exit again and it is honoured" in text
    # The stale absolute must be gone, or the model keeps the old contract.
    assert "never rejected" not in text


def _enter(ex):
    """Open a position through a fresh context, as a real pass would."""
    ctx = SLHuntingToolContext.build(_candles(), ex, live_active=False, broker=None)
    assert ctx.do_order(
        "ENTER_SHORT", stop=25060, target=24950, reason="opening drive breakdown"
    )["accepted"] is True


def _exit_no_reason(ex, caplog=None):
    """One reasonless EXIT through its own fresh context (one decision pass)."""
    import logging

    ctx = SLHuntingToolContext.build(_candles(), ex, live_active=False, broker=None)
    if caplog is None:
        return ctx.do_order("EXIT", stop=0, target=0, reason="")
    with caplog.at_level(logging.WARNING, logger="sl_hunting_tools"):
        return ctx.do_order("EXIT", stop=0, target=0, reason="")


def test_the_first_reasonless_exit_is_bounced_once_and_announced(caplog):
    """SLH-018 narrows SLH-007 by an explicit operator decision (2026-09-16).

    SLH-007 said an EXIT is never refused over its wording, because bouncing it
    would strand a position. That still governs -- see the test below, where the
    second attempt is honoured no matter what it carries. What changed is that
    the FIRST one now gets sent back once, because on 16 Sep 09:16:38 a
    reasonless EXIT closed the day's only winner (+Rs.1,182 basket) about 100
    seconds before that trade's target printed, and the model's own next
    decision called the call erroneous. One round of friction separates the slip
    from the genuine wordless exit; it cannot strand anything, because the next
    attempt goes through.
    """
    import logging

    ex = StandaloneExecutor()
    _enter(ex)

    result = _exit_no_reason(ex, caplog)

    # Sent back, not executed.
    assert result["accepted"] is False
    assert ex.snapshot()["in_position"] is True, "the position must still be open"
    # The rejection tells the model exactly how to proceed, both ways.
    assert "reason" in result["reason"].lower()
    assert "again" in result["reason"].lower()

    # ...and the operator still hears about it the same session.
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings, "an EXIT with no reason must warn"
    message = warnings[0].getMessage().lower()
    assert "no reason" in message
    assert "unintended" in message


def test_the_second_reasonless_exit_is_honoured_unconditionally():
    """SLH-007's guarantee survives: a repeat cannot be refused.

    This is the half that makes the bounce safe. A model that really means it
    says so twice, and the position is out on the very next attempt -- so the
    worst case is one decision cycle, never a stranded position.
    """
    ex = StandaloneExecutor()
    _enter(ex)

    assert _exit_no_reason(ex)["accepted"] is False
    second = _exit_no_reason(ex)

    assert second["accepted"] is True
    assert ex.snapshot()["in_position"] is False


def test_a_reasoned_exit_is_never_bounced_even_after_a_bounce():
    """The ordinary path is untouched: supplying the reason exits immediately."""
    ex = StandaloneExecutor()
    _enter(ex)

    assert _exit_no_reason(ex)["accepted"] is False

    ctx = SLHuntingToolContext.build(_candles(), ex, live_active=False, broker=None)
    result = ctx.do_order("EXIT", stop=0, target=0, reason="premise invalidated at the level")

    assert result["accepted"] is True
    assert ex.snapshot()["in_position"] is False


def test_the_bounce_re_arms_for_each_new_position():
    """Scoped per episode, not once per process.

    A bounce spent on this morning's slip must not buy a later position a free
    pass, so any accepted order clears the armed state.
    """
    ex = StandaloneExecutor()

    _enter(ex)
    assert _exit_no_reason(ex)["accepted"] is False
    assert _exit_no_reason(ex)["accepted"] is True

    # A brand-new position gets its own bounce.
    _enter(ex)
    assert _exit_no_reason(ex)["accepted"] is False
    assert _exit_no_reason(ex)["accepted"] is True


def test_a_reasoned_exit_clears_the_armed_state_too():
    """Accepting ANY order resolves the anomaly, so the next slip bounces again."""
    ex = StandaloneExecutor()
    _enter(ex)

    assert _exit_no_reason(ex)["accepted"] is False

    ctx = SLHuntingToolContext.build(_candles(), ex, live_active=False, broker=None)
    assert ctx.do_order("EXIT", stop=0, target=0, reason="real reason")["accepted"] is True

    _enter(ex)
    # Armed state was cleared by the accepted exit, so this bounces rather than
    # cashing in the arm left over from before.
    assert _exit_no_reason(ex)["accepted"] is False


def test_exit_with_a_real_reason_does_not_warn(caplog):
    """The guard must stay quiet on ordinary exits or it becomes noise."""
    import logging

    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex, live_active=False, broker=None)
    ctx.do_order("ENTER_SHORT", stop=25060, target=24950, reason="opening drive breakdown")

    ctx = SLHuntingToolContext.build(_candles(), ex, live_active=False, broker=None)
    with caplog.at_level(logging.WARNING, logger="sl_hunting_tools"):
        ctx.do_order("EXIT", stop=0, target=0, reason="double top rejection, premise gone")

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --------------------------------------------------------------------------
# SLH-011: an order executed by a pass that then returned nothing parseable.
#
# On 2026-08-24 09:17 an ENTRY was recorded as `conf=0, setup=tool_execution`
# with the reasoning "The order tool accepted an action; its result is
# authoritative." The ORDER handling was correct -- `_tool_authoritative`
# records what actually executed rather than inventing a decision -- but the
# journal the reflection coach reads carried a placeholder instead of a
# rationale, and it logged at INFO, indistinguishable from a normal entry.
# --------------------------------------------------------------------------

def test_executed_order_without_parseable_decision_keeps_the_models_own_reason(caplog):
    """The justification given to the order tool is a real one; use it.

    On an ENTRY that string is guaranteed meaningful, because SLH-007 rejects
    placeholder reasons on entries. Recording it beats a generic sentence, and
    it is what the coach will later read as the trade's rationale.
    """
    import logging

    async def _runner(prompt, *, system_prompt, model, max_turns, tool_context=None):
        result = tool_context.do_order(
            "ENTER_LONG", stop=25000, target=25080,
            reason="pivot reclaim with confirmed hammer at the first-candle low",
        )
        assert result["accepted"] is True
        return AgentRunResult(text="not json at all -- the model never closed its answer")

    ex = StandaloneExecutor()
    with caplog.at_level(logging.WARNING):
        decision = SLHuntingAgent(model="test-model", runner=_runner).decide(_candles(), ex)

    # The executed order is still the record, unchanged.
    assert decision.action == "ENTER_LONG"
    assert decision.stop == 25000 and decision.target == 25080
    assert ex.snapshot()["in_position"] is True

    # ...but it now carries the model's OWN words rather than a placeholder.
    assert "pivot reclaim with confirmed hammer" in decision.reasoning
    assert "its result is authoritative" not in decision.reasoning
    # The honest gaps stay honest: no setup name and no confidence were given.
    assert decision.setup == "tool_execution"
    assert decision.confidence == 0

    # And the operator is told, because this is otherwise invisible.
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("no parseable" in m and "UNREVIEWED" in m for m in warnings)


def test_unexecuted_action_claim_warns_that_the_model_may_believe_it_traded(caplog):
    """The other direction of the same mismatch.

    Downgrading to HOLD is correct because nothing executed, but the model
    believed it had acted -- worth seeing rather than silently correcting.
    """
    import logging

    claimed = json.dumps(
        {
            "action": "ENTER_LONG",
            "stop": 25000,
            "target": 25080,
            "confidence": 9,
            "setup": "claimed_only",
            "reasoning": "Claims an entry without calling the order tool.",
        }
    )
    with caplog.at_level(logging.WARNING):
        decision = SLHuntingAgent(model="test-model", runner=_FakeRunner(claimed)).decide(
            _candles(), StandaloneExecutor()
        )

    assert decision.action == "HOLD"
    assert decision.setup == "unexecuted_action"
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("claimed ENTER_LONG" in m and "accepted nothing" in m for m in warnings)


def test_a_normal_decision_does_not_warn(caplog):
    """The guards must stay quiet on an ordinary pass or they become noise."""
    import logging

    async def _runner(prompt, *, system_prompt, model, max_turns, tool_context=None):
        tool_context.do_order(
            "ENTER_LONG", stop=25000, target=25080, reason="pivot bounce with confirmation"
        )
        return AgentRunResult(
            text=json.dumps(
                {
                    "action": "ENTER_LONG",
                    "stop": 25000,
                    "target": 25080,
                    "confidence": 7,
                    "setup": "pivot_support_hammer",
                    "reasoning": "Hammer at pivot with bullish confirmation.",
                }
            )
        )

    with caplog.at_level(logging.WARNING):
        SLHuntingAgent(model="test-model", runner=_runner).decide(_candles(), StandaloneExecutor())

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --------------------------------------------------------------------------
# SLH-013 — per-decision latency, the number that tracks prompt/latency creep
# --------------------------------------------------------------------------

_HOLD_JSON = '{"action": "HOLD", "confidence": 0, "reasoning": "ok", "setup": "none"}'


def test_slow_decision_warn_seconds_must_be_positive_and_finite():
    import pytest

    for invalid in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            SLHuntingAgent(
                model="test-model",
                runner=_FakeRunner(_HOLD_JSON),
                slow_decision_warn_seconds=invalid,
            )
    # A threshold at or above the deadline is ALLOWED: the call is abandoned
    # before it could fire, which is a legitimate way to switch the warning off
    # rather than a misconfiguration.
    assert SLHuntingAgent(
        model="test-model",
        runner=_FakeRunner(_HOLD_JSON),
        sdk_timeout_seconds=90,
        slow_decision_warn_seconds=1_000,
    )


def test_decision_latency_is_logged_even_when_the_sdk_reports_no_cost(caplog):
    """Latency must NOT inherit the cost line's condition.

    The cost line only fires when the SDK returned a cost. Latency is the number
    that says how close the prompt is to the 90s deadline, and a run that
    reported no cost is exactly the kind you would want timed, so it is logged
    unconditionally.
    """
    import logging

    agent = SLHuntingAgent(
        model="test-model",
        runner=_FakeRunner(_HOLD_JSON, cost_usd=None),
        slow_decision_warn_seconds=1_000,
    )
    with caplog.at_level(logging.INFO):
        agent.decide(_candles(), StandaloneExecutor())

    latency = [r for r in caplog.records if "decision latency" in r.getMessage()]
    cost = [r for r in caplog.records if "decision cost" in r.getMessage()]
    assert len(latency) == 1, "latency must be logged exactly once per decision"
    assert not cost, "this run reported no cost, so no cost line should appear"
    assert "deadline" in latency[0].getMessage()


def _pin_decision_duration(monkeypatch, seconds: float) -> None:
    """Make one decision appear to take exactly `seconds`, deterministically.

    An earlier version of these tests set the threshold to 0.001s and relied on
    a real call taking longer than a millisecond. It does on this machine and
    did NOT on CI, where the fake runner returned inside a millisecond and the
    warning never fired. Wall-clock is not something a test may assume, so the
    clock is pinned instead.

    The stub returns 0.0 for the first reading and `seconds` for every reading
    after, which is robust to anything else in the call path also reading the
    clock between the agent's two readings.
    """
    import time as _time

    state = {"first": True}

    def _clock() -> float:
        if state["first"]:
            state["first"] = False
            return 0.0
        return float(seconds)

    monkeypatch.setattr(_time, "perf_counter", _clock)


def test_slow_decision_warns_once_past_the_threshold(caplog, monkeypatch):
    import logging

    agent = SLHuntingAgent(
        model="test-model",
        runner=_FakeRunner(_HOLD_JSON),
        sdk_timeout_seconds=90,
        slow_decision_warn_seconds=60.0,
    )
    _pin_decision_duration(monkeypatch, 75.0)
    with caplog.at_level(logging.INFO):
        agent.decide(_candles(), StandaloneExecutor())

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    slow = [r for r in warnings if "at or past the" in r.getMessage()]
    assert len(slow) == 1
    message = slow[0].getMessage()
    # It must name what was breached and what the real limit is, or an operator
    # reading one line in a shared log cannot tell whether it mattered.
    assert "threshold" in message and "deadline" in message
    assert "HELD" in message


def test_fast_decision_does_not_warn(caplog, monkeypatch):
    """The quiet case, asserted so the warning cannot decay into noise."""
    import logging

    agent = SLHuntingAgent(
        model="test-model",
        runner=_FakeRunner(_HOLD_JSON),
        sdk_timeout_seconds=90,
        slow_decision_warn_seconds=60.0,
    )
    _pin_decision_duration(monkeypatch, 3.0)
    with caplog.at_level(logging.INFO):
        agent.decide(_candles(), StandaloneExecutor())

    assert [r for r in caplog.records if "decision latency" in r.getMessage()]
    assert not [
        r for r in caplog.records if r.levelno == logging.WARNING and "at or past the" in r.getMessage()
    ]


# --------------------------------------------------------------------------
# SLH-019: the mark is dated, and an accepted EXIT reports what it booked
# --------------------------------------------------------------------------
# On 2026-09-23 an exit reasoned "booking the still-positive basket (+420)" and
# filled at -1,173.75: the mark was read early in a turn that takes about half a
# minute. These pin both halves -- WHEN the mark was taken, and WHAT was booked.


class _BookingWorker(_FakeWorker):
    """Books a fixed figure into ``realized_pnl`` on exit, or -- when told the live
    exit did not confirm -- books nothing and leaves the position open, exactly as
    the master's base worker does."""

    def __init__(self, books: float, confirms: bool = True):
        super().__init__()
        self.realized_pnl = 0.0
        self._books = books
        self._confirms = confirms

    def exit_position(self, reason):
        if not self._confirms:
            return
        self.realized_pnl += self._books
        self.pos = _FakePos()


def _in_position(worker):
    ex = MasterWorkerExecutor(worker)
    assert ex.enter("LONG", stop=23360, target=23414.5, reason="seller hunt", price=23371.75)["accepted"]
    return ex


def test_slh019_exit_reports_what_this_exit_booked_not_the_day_so_far():
    w = _BookingWorker(books=-1173.75)
    w.realized_pnl = 250.0  # an earlier trade today must not leak into this exit's figure
    res = _in_position(w).exit("reversal cluster on both indices", price=23364.5)
    assert res["accepted"] is True
    assert res["realised_pnl"] == -1173.75
    assert res["open_legs_after"] == []


def test_slh019_an_unconfirmed_exit_says_nothing_was_booked_and_the_leg_is_open():
    w = _BookingWorker(books=-1173.75, confirms=False)
    res = _in_position(w).exit("reversal cluster on both indices", price=23364.5)
    assert res["accepted"] is True
    assert res["realised_pnl"] == 0.0
    assert res["open_legs_after"] == ["NIFTY"]


def test_slh019_no_figure_is_invented_for_a_worker_that_keeps_none():
    res = _in_position(_FakeWorker()).exit("done", price=23364.5)
    assert res["accepted"] is True
    assert "realised_pnl" not in res
    assert res["open_legs_after"] == []


def test_slh019_a_rejected_exit_carries_no_booking_fields():
    res = MasterWorkerExecutor(_FakeWorker()).exit("nothing is open", price=23364.5)
    assert res["accepted"] is False
    assert "realised_pnl" not in res and "open_legs_after" not in res


def test_slh019_the_standalone_executor_keeps_the_same_contract():
    ex = StandaloneExecutor(lot_size=65)
    ex.enter("LONG", 25000.0, 25080.0, "pivot bounce", 25029.0)
    res = ex.exit("done", 25019.0)
    assert res["realised_pnl"] == res["pnl_proxy"] == -650.0
    assert res["open_legs_after"] == []
    # The session trade log keeps its shape; only the tool result grew.
    assert "realised_pnl" not in ex.closed_trades[-1]


def test_slh019_position_state_is_dated_only_when_there_is_a_mark():
    from datetime import datetime

    ex = StandaloneExecutor()
    ctx = SLHuntingToolContext.build(_candles(), ex)
    ctx.now = lambda: datetime(2026, 9, 23, 9, 50, 6)
    assert ctx.position_state_payload() == {"in_position": False}

    ex.enter("LONG", 25000.0, 25080.0, "pivot bounce", 25029.0)
    snap = ctx.position_state_payload()
    assert snap["in_position"] is True
    assert snap["as_of"] == "2026-09-23T09:50:06"


def test_slh019_an_exit_reports_the_mark_you_read_and_how_long_before_the_fill():
    """23 Sep, replayed: +420 read at 09:50:06, the EXIT fills at 09:50:34."""
    from datetime import datetime

    w = _BookingWorker(books=-1173.75)
    w._get_open_position_pnl = lambda: 420.0
    ex = _in_position(w)
    ctx = SLHuntingToolContext.build(_candles(), ex)
    ticks = iter([datetime(2026, 9, 23, 9, 50, 6), datetime(2026, 9, 23, 9, 50, 34)])
    ctx.now = lambda: next(ticks)

    snap = ctx.position_state_payload()
    assert snap["unrealized_pnl"] == 420.0 and snap["as_of"] == "2026-09-23T09:50:06"

    res = ctx.do_order("EXIT", stop=0, target=0, reason="evening star on both indices, 6pts from stop")
    assert res["accepted"] is True
    assert res["realised_pnl"] == -1173.75
    assert res["exited_at"] == "2026-09-23T09:50:34"
    assert res["mark_you_read"] == {
        "as_of": "2026-09-23T09:50:06",
        "unrealized_pnl": 420.0,
        "seconds_before_exit": 28.0,
    }
    # The authoritative record the agent keeps is the stamped one too.
    assert ctx.execution_result["realised_pnl"] == -1173.75


def test_slh019_no_mark_is_reported_when_none_was_read_this_pass():
    w = _BookingWorker(books=500.0)
    ctx = SLHuntingToolContext.build(_candles(), _in_position(w))
    res = ctx.do_order("EXIT", stop=0, target=0, reason="target zone reached, stalling at 23400")
    assert res["accepted"] is True
    assert "exited_at" in res
    assert "mark_you_read" not in res


def test_slh019_entries_are_not_stamped_as_exits():
    ctx = SLHuntingToolContext.build(_candles(), StandaloneExecutor())
    res = ctx.do_order("ENTER_LONG", stop=25000, target=25080, reason="pivot bounce off 25000")
    assert res["accepted"] is True
    assert "exited_at" not in res and "mark_you_read" not in res


def test_slh019_the_tools_tell_the_model_what_the_new_fields_mean():
    from sl_hunting_tools import POSITION_STATE_DESCRIPTION, order_tool_description

    assert "point-in-time MARK stamped `as_of`" in POSITION_STATE_DESCRIPTION
    assert "about half a minute" in POSITION_STATE_DESCRIPTION
    assert "fills later than that mark" in POSITION_STATE_DESCRIPTION
    text = order_tool_description("paper")
    assert "An accepted EXIT also reports what it actually BOOKED" in text
    for name in ("realised_pnl", "open_legs_after", "exited_at", "mark_you_read"):
        assert name in text
    assert "realised_pnl covers only what did" in text
    assert "the realised figure is the fact" in text


# --------------------------------------------------------------------------
# SLH-020: today's last close is put in front of a same-side re-entry
# --------------------------------------------------------------------------
# On 2026-09-29 the agent booked a winning short, called the leg "played out"
# at 10:00, and sold the same box at 10:02 -- with v5m in its prompt and cited
# nowhere. The numbers do not support a gate, so these pin a STATEMENT: the
# earlier close in position_state while flat, and on the accepted ENTER. None
# of it may ever refuse an order.


class _ClosedTradeWorker(_FakeWorker):
    """Exposes the SLH-020 hook the real master worker provides."""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def last_closed_trade_today(self):
        return self.last


_WINNING_SHORT = {"direction": "SHORT", "closed_at": "09:32:29", "booked_pnl": 6246.75,
                  "nifty_when_flat": 22613.3}


def test_slh020_flat_position_state_names_todays_last_close():
    ex = MasterWorkerExecutor(_ClosedTradeWorker(dict(_WINNING_SHORT)))
    assert ex.snapshot() == {"in_position": False, "last_closed_trade_today": _WINNING_SHORT}


def test_slh020_same_side_entry_after_a_win_is_stated_and_never_refused():
    w = _ClosedTradeWorker(dict(_WINNING_SHORT))
    res = MasterWorkerExecutor(w).enter("SHORT", stop=22619.5, target=22500.0,
                                        reason="inside-bar breakdown", price=22593.85)
    assert res["accepted"] is True
    assert w.entries == [("SHORT", 22593.85, 22619.5, 22500.0)]   # the order went in
    flag = res["same_side_after_winning_exit"]
    assert flag["booked_pnl"] == 6246.75 and flag["closed_at"] == "09:32:29"
    assert flag["nifty_when_flat"] == 22613.3
    assert "Nothing was refused" in flag["note"]


def test_slh020_no_flag_unless_it_is_the_same_side_after_a_win():
    cases = {
        "opposite side": {**_WINNING_SHORT, "direction": "LONG"},
        "a losing close": {**_WINNING_SHORT, "booked_pnl": -1504.5},
        "a flat close is not a win": {**_WINNING_SHORT, "booked_pnl": 0.0},
        "a non-numeric figure": {**_WINNING_SHORT, "booked_pnl": "6246.75"},
        "nothing closed today": None,
    }
    for label, last in cases.items():
        res = MasterWorkerExecutor(_ClosedTradeWorker(last)).enter("SHORT", 22619.5, 22500.0, "x", 22593.85)
        assert res["accepted"] is True, label
        assert "same_side_after_winning_exit" not in res, label


def test_slh020_a_broken_hook_changes_nothing():
    class _Boom(_FakeWorker):
        def last_closed_trade_today(self):
            raise RuntimeError("boom")

    ex = MasterWorkerExecutor(_Boom())
    assert ex.snapshot() == {"in_position": False}
    res = ex.enter("SHORT", 22619.5, 22500.0, "x", 22593.85)
    assert res["accepted"] is True and "same_side_after_winning_exit" not in res


def test_slh020_a_refused_entry_is_refused_exactly_as_before():
    """The flag annotates an ACCEPTED entry only; SLH-005 still refuses unchanged."""

    class _CoolingAfterAWin(_CooldownWorker):
        def last_closed_trade_today(self):
            return dict(_WINNING_SHORT)

    res = MasterWorkerExecutor(_CoolingAfterAWin(120.0)).enter("SHORT", 22619.5, 22500.0, "x", 22593.85)
    assert res["accepted"] is False and "cooldown" in res["reason"].lower()
    assert "same_side_after_winning_exit" not in res


def test_slh020_the_tools_tell_the_model_what_the_fields_mean():
    from sl_hunting_tools import POSITION_STATE_DESCRIPTION, order_tool_description

    assert "`last_closed_trade_today`" in POSITION_STATE_DESCRIPTION
    assert "what it booked" in POSITION_STATE_DESCRIPTION
    text = order_tool_description("paper")
    assert "same_side_after_winning_exit" in text
    assert "closed at a PROFIT earlier today" in text
    assert "It refuses nothing" in text


# --------------------------------------------------------------------------
# SLH-024: a refused entry tells the model WHY
# --------------------------------------------------------------------------

class _RefusingWorker(_FakeWorker):
    """A worker whose enter_position declines and records its reason."""

    def __init__(self, refusal):
        super().__init__()
        self.last_entry_refusal = None
        self._refusal = refusal

    def enter_position(self, direction, entry_underlying, stop_underlying=0.0, target_underlying=0.0):
        self.last_entry_refusal = self._refusal
        return False


def test_slh024_the_order_tool_relays_the_workers_refusal_reason():
    """On 2026-10-14 a risk-budget refusal reached the model as the generic
    "worker rejected the entry (e.g. could not resolve option ...)", and the
    model reported it as "not a logic/risk rejection"."""
    sizing = (
        "sizing: One lot exceeds the configured risk budget. One lot at this stop "
        "risks 2957.50 against a budget of 2500.00; nothing was placed."
    )
    ex = MasterWorkerExecutor(_RefusingWorker(sizing))

    result = ex.enter("LONG", stop=22705, target=22800, reason="x", price=22750.5)

    assert result["accepted"] is False
    assert "One lot exceeds the configured risk budget" in result["reason"]
    assert "2957.50" in result["reason"]
    assert "could not resolve option" not in result["reason"]
    assert ex.last_entry_order is None


def test_slh024_a_worker_without_a_reason_keeps_the_generic_message():
    """The standalone runner and older workers have no last_entry_refusal."""

    class _PlainRefusal(_FakeWorker):
        def enter_position(self, *args, **kwargs):
            return False

    for worker in (_PlainRefusal(), _RefusingWorker(None), _RefusingWorker("   ")):
        result = MasterWorkerExecutor(worker).enter("LONG", stop=24950, target=25100, reason="x", price=25000)
        assert result["accepted"] is False
        assert result["reason"].startswith("worker rejected the entry")


def test_v6e_decide_hands_the_up_run_history_to_the_tool_context():
    """v6e: the worker's longer 3:15-level history must reach the levels tool."""
    from datetime import date

    seen = {}

    async def _runner(prompt, *, system_prompt, model, max_turns, tool_context=None):
        seen["history"] = tool_context.up_run_history
        return AgentRunResult(text=json.dumps(
            {"action": "HOLD", "confidence": 0, "setup": "none", "reasoning": "test"}))

    history = [(date(2026, 11, 5), 24542.45)]
    SLHuntingAgent(model="test-model", runner=_runner).decide(
        _candles(), StandaloneExecutor(), up_run_history=history)
    assert seen["history"] == ((date(2026, 11, 5), 24542.45),)
