"""Regression tests for MAT-110 dependency and CI policy.

These checks keep the safety controls reviewable in ordinary pytest runs. They
do not contact package indexes or GitHub; they only validate committed policy.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import shutil
import subprocess  # nosec B404 - used only to ask git for the tracked file names
import sys
import tomllib
import urllib.parse
from pathlib import Path

import pytest
import yaml
from check_env_config import audit, env_keys_read_by, source_files

# tests/dependencies/<this file> -> the repository root is two levels up.
ROOT = Path(__file__).resolve().parents[2]


def _requirement_lines(name: str) -> list[str]:
    return [
        line.strip()
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_optional_dependency_sets_are_exact_and_kotak_uses_official_tag():
    core = _requirement_lines("requirements.txt")
    ai = _requirement_lines("requirements_ai.txt")
    brokers = _requirement_lines("requirements_brokers.txt")

    assert "requests==2.34.2" in core
    # 1.2.2 -> 1.2.3 (2026-08-24, PR #135). Patch release on the .env loader;
    # the runner reads every setting through it at startup, so a break would
    # be immediate and total rather than subtle.
    # 1.2.3 -> 1.2.4 (2026-10-05, PR #198). Parser fix: `KEY= # comment` now reads
    # as an empty string, not the comment text. Neither .env nor env.example has
    # such a line (checked by key name), and load_dotenv(dotenv_path=, override=)
    # is unchanged, so the startup read is unaffected.
    assert "python-dotenv==1.2.4" in core
    # The full quality job imports the vendored Shoonya client while measuring
    # broker-adapter coverage, so its import-time WebSocket dependency belongs
    # in the core test/runtime environment as well as the isolated broker set.
    # 1.8.0 -> 1.9.2 (2026-11-12, PR #241). The first bump since the Dependabot
    # ignore was retired with the move to kotakneoapi (PR #240); it levels the
    # core pin with requirements_brokers.txt. The repo's one user is the vendored
    # NorenApi: a module-level `import websocket`, plus a WebSocketApp it builds
    # only inside start_websocket() -- which nothing here calls (the Shoonya
    # adapter is REST-only), so no socket is ever opened. On an isolated 1.9.2
    # install WebSocketApp's constructor is unchanged and run_forever() still
    # takes ping_interval / ping_payload by name (it only gains `suppress_host`).
    # The releases: 1.9.0 drops Python 3.8 and fixes teardown / ping-thread races,
    # 1.9.1 adds 3.14 and raises on malformed redirects, 1.9.2 fixes a close()
    # race. It needs Python >=3.10; CI runs 3.12-3.14. Side effect: the core set
    # now meets kotakneoapi's declared websocket-client>=1.9.0, which leaves
    # pandas<3 as that SDK's one conflict with it.
    assert "websocket-client==1.9.2" in core
    # dhanhq.marketfeed (the websocket market data producer) hard-imports the
    # async `websockets` library at package import time, so the exact version
    # must be pinned in core rather than left to transitive resolution.
    # Bumping this assertion is deliberate: dhanhq only declares
    # websockets>=12.0.1, so the pin is the only thing standing between a feed
    # regression and a live session. Move it together with requirements.txt, and
    # only once a PAPER session has confirmed the feed still ticks on the new
    # version -- CI never opens a real socket, so a green build proves nothing
    # about the transport.
    #
    # 17.0 -> 17.0.1 (2026-08-11, PR #119). The upstream tag-to-tag diff looks
    # alarming -- it removes `Server.wrap()` and reworks the asyncio server --
    # but every one of those is SERVER-side and marketfeed is a client. Its
    # entire surface is three names, all confirmed present in 17.0.1:
    # `websockets.connect`, `websockets.ConnectionClosed`, and
    # `websockets.protocol.State.CLOSED`. That rules out the import-time
    # "runner fails to start" failure this pin exists to prevent; it does NOT
    # prove the transport behaves, which only a session on the real socket can.
    # Operator decision: validate on the next run rather than ahead of the
    # merge, because MARKET_DATA_SOURCE=WEBSOCKET is active but every strategy
    # is PAPER (LIVE_TRADING_ENABLED=false), so a bad feed costs a session and
    # not money. If the feed does not tick, revert this pin first.
    # 17.0.1 -> 17.1 (2026-09-01, PR #144). Upstream calls 17.1 purely additive
    # and the changelog confirms it: the backward-incompatible release was 17.0,
    # where the new asyncio implementation became the default, and this pin is
    # already past that. Everything new in 17.1 — reconnect(), redirect-following,
    # alternate host/port — lands in the THREADING implementation, which
    # dhanhq.marketfeed does not use; it is an asyncio client. marketfeed's entire
    # surface is still the same three names, none of them touched: connect,
    # ConnectionClosed, protocol.State.CLOSED. The one behavioural change that
    # reaches any client is "connections are garbage collected immediately once
    # closed", which cannot break a feed that reconnects on ConnectionClosed.
    # Same operator decision as before: MARKET_DATA_SOURCE=WEBSOCKET is active
    # but every strategy is PAPER, so a bad feed costs a session, not money.
    # If the feed does not tick at 09:15, revert this pin first.
    # 17.1 -> 17.2 (2026-10-12, PR #205). Additive plus bug fixes again: a new
    # wait_closed() in the THREADING implementation, percent-encoded credentials
    # in URIs, and non-ASCII headers in the LEGACY implementation -- none of
    # which marketfeed uses (its token rides in the query string, not the
    # userinfo). The one asyncio change is that `connect` used as a CONTEXT
    # MANAGER now closes with code 1011 when the block raises; marketfeed calls
    # `await websockets.connect(...)` directly, so it does not apply. Its three
    # names (connect, ConnectionClosed, protocol.State.CLOSED) were confirmed on
    # an isolated 17.2 install. If the feed does not tick at 09:15, revert this
    # pin first.
    # 17.2 -> 17.3 (2026-10-26, PR #224). No new API and nothing removed: two bug
    # fixes plus non-blocking reads in the THREADING implementation, which
    # marketfeed does not use. The client fix is for non-ASCII HTTP Basic
    # credentials, which marketfeed never sends. The asyncio fix closes a race
    # between the next frame of a fragmented message and a CANCELLED recv();
    # marketfeed awaits recv() plainly and the runner never cancels it. Its three
    # names were confirmed on an isolated 17.3 install. If the feed does not tick
    # at 09:15, revert this pin first.
    # 17.3 -> 17.4 (2026-11-12, PR #241). A SECURITY fix: recv() now rejects a
    # fragmented message split into more than 4096 frames (WEBSOCKETS_MAX_FRAGMENTS),
    # closing a memory-exhaustion DoS that affected every implementation. Dhan's
    # feed sends small binary tick packets, nowhere near that limit, so the cap
    # cannot trip on it. The one other change chains context onto the
    # ConnectionClosed that closes a connection -- the exception TYPE is unchanged,
    # so marketfeed's `except ConnectionClosed` still catches it. Its three names
    # (connect, ConnectionClosed, protocol.State.CLOSED) are present on an isolated
    # 17.4 install and dhanhq.marketfeed imports. If the feed does not tick at
    # 09:15, revert this pin first.
    assert "websockets==17.4" in core
    # 2.3.3.260113 -> 3.0.5.260730 (2026-09-01, PR #150). A correction more than
    # an upgrade. `pandas` is pinned at 3.0.5 and is NOT in the Dependabot ignore
    # list, so it moved to the 3.x line while a semver-major ignore pinned the
    # stubs to the 2.3.3 line -- the mypy gate has been typing pandas 3 with
    # pandas 2 stubs ever since. pandas-stubs tracks the pandas release it
    # describes, so matching majors IS the point of this pin rather than a risk
    # to it, and the ignore has been retired accordingly. Unlike the transport
    # pins above this one was verified BEFORE the merge, because a stubs change
    # is typing-only and cannot reach the trading path: mypy reports no issues in
    # 54 source files against 3.0.5.260730. That is also the version the
    # operator's box already had installed while this file still asked for
    # 2.3.3, so `pip install -r requirements.txt` would have DOWNGRADED it.
    # 3.0.5.260730 -> 3.0.5.260914 (2026-09-22, PR #176). The pandas release
    # being described does not move (3.0.5 both sides), so the matching-majors
    # reason this pin exists for is untouched; only the stub snapshot advances.
    # Typing-only again, so it was verified BEFORE the merge like the bump
    # above: mypy checks all 80 source files against 3.0.5.260914 with ZERO
    # errors in repo code. NOTE for anyone repeating that run -- the new stubs
    # have to be staged on MYPYPATH as a plain `pandas/` tree (mypy only finds
    # a `-stubs` package in site-packages), and staged that way mypy also
    # analyses the stub package's own internals and reports ~24 errors inside
    # it. Those are an artifact of the staging, not a signal: CI installs the
    # stubs properly and never type-checks them.
    # The one upstream change that could have reached us is "move stub-only
    # helper types to _stubs_only" (#1935), which breaks anything importing
    # pandas' private typing helpers -- and nothing here does: the repo has no
    # `pandas._typing` or `_stubs_only` import at all. "Align Index subtraction
    # overloads" (#1938) is the other TYP change, and the mypy run covers it.
    # 3.0.5.260914 -> 3.1.0.261029 (2026-11-02, PR #232). The move PR #224 was
    # waiting for: the first 3.1 snapshot, so mypy finally types pandas 3.1.0
    # with 3.1 stubs and the majors-AND-minors match again. Typing-only, so
    # verified before the merge like the bumps above: on a clean install of this
    # PR's pins both CI invocations pass (82 source files, then the master alone)
    # with no issues.
    # 3.1.0.261029 -> 3.1.2.261202 (2026-12-07, PR #265), moving with pandas
    # 3.1.1 -> 3.1.2 in the same PR so the stubs keep typing the pandas actually
    # pinned. Both mypy invocations (91 source files, then the master alone)
    # pass with no issues on a clean install of this PR's pins.
    assert "pandas-stubs==3.1.2.261202" in core
    # Same reasoning for the agent transport: SL_HUNTING_ENABLED=true, so this
    # is an active path, but paper-only until the next session confirms it.
    #
    # 0.2.132 -> 0.2.137 (2026-08-17, PR #125). Upstream flags a BREAKING change
    # in 0.2.137: "the `Message` union was widened; exhaustive matching code
    # needs updates" (a new `ConversationResetMessage`, plus an `origin` field on
    # `UserMessage`/`ResultMessage` and two resume options). We are not exhaustive
    # matchers -- `sl_hunting_agent._run_query` and `sl_hunting_coach` both walk
    # the stream with an `isinstance(ResultMessage) / elif isinstance(
    # AssistantMessage)` chain and no else-raise, so an unrecognised member is
    # ignored rather than fatal. That is what makes this bump safe to take.
    # 0.2.133-0.2.136 are bundled-CLI bumps only (2.1.224 -> 2.1.228).
    #
    # 0.2.137 -> 0.2.143 (2026-08-24, PR #135). Five of the six releases are
    # bundled-CLI bumps only (2.1.232 -> 2.1.238). The one with substance is
    # 0.2.140, reviewed in three parts:
    #   * It adds `ConversationResetMessage`, breaking EXHAUSTIVE matchers. We
    #     are not one -- `_run_query` and `sl_hunting_coach` walk the stream with
    #     an isinstance chain and no else-raise, so an unknown member is ignored.
    #     Same reasoning that cleared 0.2.137.
    #   * It WIDENS its MCP requirement to mcp>=1.23.0,<3.0.0. That is a
    #     relaxation, and our shared pin (mcp==1.29.0, used by BOTH agents) sits
    #     inside it. Nothing to do; do not chase MCP 2.x on this alone.
    #   * It adds a `ResultError` exception. It cannot escape: `_run_query` ends
    #     in a broad `except Exception` that converts any SDK failure into a
    #     structured error, and the worker turns that into a fail-soft HOLD.
    # Unchanged from before: CI never spawns the bundled CLI, so confirm on the
    # next PAPER session that decisions still return ("SLHuntingAgent decision
    # cost ~$..." in the log). If they stop, revert this pin first.
    # 0.2.143 -> 0.2.145 (2026-09-01, PR #144). The narrowest SDK bump so far:
    # both 0.2.144 and 0.2.145 are CLI-bundle-only releases with NO user-facing
    # Python changes — query(), ClaudeAgentOptions, the in-process MCP server and
    # tool definitions are all untouched, so none of the reasoning above needs
    # revisiting. What DID change is the bundled Claude CLI (2.1.245 -> 2.1.247),
    # and that is the part actually running the agent. CI never spawns it, so
    # this build proves nothing about it. Confirm on the next PAPER session that
    # decisions still return ("SLHuntingAgent decision cost ~$..." in the log,
    # alongside the SLH-013 latency line). If they stop, revert this pin first.
    # 0.2.145 -> 0.2.148 (2026-09-02, PR #151). Three releases, all bundled-CLI
    # only (2.1.247 -> 2.1.251) with no user-facing Python changes, so none of
    # the reasoning above needs revisiting. Same standing check as before: CI
    # never spawns the bundled CLI, so confirm on the next PAPER session that
    # decisions still return ("SLHuntingAgent decision cost ~$..." in the log).
    # 0.2.148 -> 0.2.152 (2026-09-07, PR #157). Four releases, bundled CLI
    # 2.1.251 -> 2.1.259 (`claude_agent_sdk._cli_version.__cli_version__`).
    # All eight symbols the agent imports are still present on 0.2.152 --
    # AssistantMessage, ClaudeAgentOptions, CLINotFoundError, ProcessError,
    # ResultMessage, query, create_sdk_mcp_server, tool -- and the declared
    # windows still hold (mcp>=1.23.0,<3.0.0, anyio>=4.0.0), so mcp 2.2.0 and
    # anyio 4.15.1 resolve alongside it. Same standing check as before,
    # because CI never spawns the bundled CLI: confirm on the next PAPER
    # session that decisions still return ("SLHuntingAgent decision cost
    # ~$..." in the log).
    # 0.2.152 -> 0.2.154 (2026-09-22, PR #176). Two releases, and only one of
    # them has a Python surface at all. 0.2.154 is a bundled-CLI bump only
    # (2.1.273 -> 2.1.274). 0.2.153 adds a `snapshot` field to
    # `SystemPromptPreset` and a new `SystemPromptCustom` TypedDict -- both
    # ADDITIVE, and both on the PRESET form of `system_prompt`. We never use
    # that form: `SLHuntingAgent._system_prompt_as_file` passes the FILE form
    # ({"type": "file", "path": ...}) because the prompt is far past Windows'
    # 32,767-character command-line limit. So the new field cannot reach this
    # agent even as a default, and the isinstance-chain reasoning that cleared
    # every earlier bump does not need revisiting either.
    # What actually moved is the bundled Claude CLI, 2.1.259 -> 2.1.274, and
    # that is the part running the agent. Same standing check as every bump
    # before it, because CI never spawns the bundled CLI: confirm on the next
    # PAPER session that decisions still return ("SLHuntingAgent decision cost
    # ~$..." in the log). If they stop, revert this pin first.
    # 0.2.154 -> 0.2.159 (2026-09-28, PR #189). Four releases (.155, .156, .158,
    # .159 -- the changelog lists no .157), bundled CLI 2.1.274 -> 2.1.281.
    # Introspected against an isolated install rather than assumed: all nine
    # names the agent and the coach import are present (the eight above plus
    # ThinkingConfigDisabled, for fast mode); every ClaudeAgentOptions field we
    # pass survives; the FILE form of system_prompt is still a declared
    # `SystemPromptFile` that the transport maps to --system-prompt-file;
    # `dontAsk` is still a permission_mode; and the declared windows are
    # unchanged (mcp>=1.23.0,<3.0.0, anyio>=4.0.0, jsonschema>=4.20.0).
    # Two notes worth reading. 0.2.158 adds `verbatim_prompts` (default False),
    # which stops `@path` file expansion and slash commands in USER messages.
    # Additive, and not adopted in a dependency bump: the trading agent's user
    # message is our own serialized market data, and the one user message that
    # carries model-written text is the coach's bounded journal projection
    # (printable, <=120 chars a field) -- a candidate follow-up, not a reason
    # to hold this pin. 0.2.159 mentions "the CLI's new default model"; that
    # cannot reach either agent, because both pass `model` explicitly.
    # Same standing check as every bump before it, because CI never spawns the
    # bundled CLI: confirm on the next PAPER session that decisions still
    # return ("SLHuntingAgent decision cost ~$..." in the log). If they stop,
    # revert this pin first.
    # 0.2.159 -> 0.2.163 (2026-10-05, PR #198), bundled CLI 2.1.281 -> 2.1.286.
    # Introspected against an isolated install: all nine names, every
    # ClaudeAgentOptions field we pass, SystemPromptFile -> --system-prompt-file
    # and `dontAsk` survive; requirement windows unchanged. The one behaviour
    # change on our path is 0.2.160: with SDK MCP servers (ours), stdin now stays
    # open until the CLI reports `idle` (ceiling CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS,
    # default 10 min). The agent reads the stream to its end, so that wait sits
    # inside the 90s deadline. Standing check: on the next PAPER session decisions
    # still return AND "SLHuntingAgent decision latency" has not crept up. If
    # either fails, revert this pin first.
    # REVERTED 0.2.163 -> 0.2.159 (2026-10-06), after the first live session on it.
    # 0.2.160-0.2.163 publish NO win_amd64 wheel (0.2.160's notes: "skip wheels
    # over PyPI's per-file limit"), so on the runner pip fell back to the generic
    # py3-none-any wheel, whose _bundled/ holds no CLI. The SDK then silently ran
    # the `claude` on PATH -- CLI 2.1.138, against 2.1.281 the day before -- under
    # 0.2.160's new rule that a run with SDK MCP servers stays open until the CLI
    # reports `idle` (ceiling 600 s). Result on 6 Oct: 8 decisions completed
    # (72-74 on a normal day), 12 calls abandoned at the 90 s deadline and left
    # running (one for 12.7 min, one spawning an Agent subagent), 34 bars skipped
    # behind them. Every order attempt was refused (sdk_timeout / note_check), so
    # nothing reached the broker. The PR #198 check read _cli_version.py (2.1.286)
    # and never confirmed the binary was in the wheel -- CI runs on Linux, where
    # it is, so CI cannot catch this either.
    # BEFORE ANY FUTURE BUMP: `pip download claude-agent-sdk==X --no-deps
    # --only-binary=:all: --platform win_amd64` must find a wheel, and that wheel
    # must contain claude_agent_sdk/_bundled/claude.exe. No Windows wheel, no bump.
    # 0.2.159 -> 0.2.165 (2026-10-12, PR #205), bundled CLI 2.1.281 -> 2.1.294.
    # The Windows wheel is back: 0.2.164 raised the release job's per-file guard
    # to 250 MiB "to match the updated project limit", and 0.2.164 and 0.2.165
    # both publish py3-none-win_amd64 with _bundled/claude.exe -- read from the
    # wheel's own zip directory, then run from an isolated install
    # (`claude.exe --version` = 2.1.294). The 0.2.160 idle wait is still there,
    # reworked: with SDK MCP servers a run ends at the CLI's `idle`, and only an
    # in-flight local_agent / local_workflow task holds it past that, which
    # SLH-022's tools=[] rules out. Measured on the real CLI with subscription
    # auth: query() returned 0.58 s (claude-sonnet-5) and 0.62 s
    # (claude-sonnet-5-5) after the result, and a paper decision on each model
    # called only mcp__slhunting__* tools. One code change rides along: 0.2.165
    # ends a failed run in ResultError, a ProcessError subclass, which the
    # agent's ProcessError branch caught BEFORE its typed classifier -- an
    # expired login became a generic error with the CLI's result text in the
    # log. The agent now classifies it first
    # (test_result_error_is_classified_like_the_error_result_it_carries).
    # Standing check: on the next session decisions return and "SLHuntingAgent
    # decision latency" has not crept up. If either fails, revert this pin first.
    # 0.2.165 -> 0.2.168 (2026-10-19, PR #214), bundled CLI 2.1.294 -> 2.1.301.
    # The win_amd64 wheel is still published and still carries
    # _bundled/claude.exe (read from the wheel's zip directory; its
    # _cli_version.py says 2.1.301). Diffed against the installed 0.2.165, the
    # Python package changed only in types.py and __init__.py: 0.2.166's typed
    # hook outputs and SystemInitData are additive, and the one removal,
    # SandboxIgnoreViolations, is a sandbox type neither agent uses. The
    # transport, query() and the error classes are byte-identical, so the
    # ResultError classification above still holds. 0.2.167 and 0.2.168 only
    # move the bundled CLI, and that is where any risk sits: this bump was
    # taken during market hours, so the real CLI was not run. The standing
    # check is the test: on the next session decisions return and
    # "SLHuntingAgent decision latency" has not crept up. If either fails,
    # revert this pin first.
    # 0.2.168 -> 0.2.172 (2026-10-26, PR #224), bundled CLI 2.1.301 -> 2.1.308.
    # The win_amd64 wheel is still published and still carries
    # _bundled/claude.exe: installed from it on Windows and run
    # (`claude.exe --version` = 2.1.308). Diffed against the installed 0.2.168,
    # the Python package moved in two places only: a docstring in types.py
    # (0.2.169's include_hook_events note) and _internal/sessions.py, 0.2.170's
    # parallel-tool-call fix to get_session_messages -- a session-HISTORY reader
    # neither agent calls. The transport, query() and the error classes are
    # byte-identical and ClaudeAgentOptions changed only in that docstring, so
    # the options we pass, the FILE form of system_prompt and the ResultError
    # classification above all still hold. 0.2.171 and 0.2.172 only move the
    # bundled CLI, which is where any risk sits: it was run for --version, not
    # for a decision. The standing check is the test: on the next session
    # decisions return and "SLHuntingAgent decision latency" has not crept up.
    # If either fails, revert this pin first.
    # 0.2.172 -> 0.2.174 (2026-11-02, PR #232), bundled CLI 2.1.308 -> 2.1.310.
    # Both releases are bundled-CLI bumps only, and a diff of the installed
    # Python package against 0.2.172 confirms it: only _version.py and
    # _cli_version.py changed, so query(), ClaudeAgentOptions, the transport and
    # the error classes are byte-identical and none of the reasoning above needs
    # revisiting. The win_amd64 wheel is still published with _bundled/claude.exe
    # (installed from it on Windows; `claude.exe --version` = 2.1.310). Same
    # standing check: on the next session decisions return and "SLHuntingAgent
    # decision latency" has not crept up. If either fails, revert this pin first.
    # 0.2.174 -> 0.2.179 (2026-11-12, PR #241), bundled CLI 2.1.310 -> 2.1.319.
    # Four of the five releases only move the CLI. 0.2.177 adds `on_failure` to
    # HookMatcher, and a diff of the installed 0.2.179 against 0.2.174 confirms
    # that is the whole Python change: types.py gains the field and query.py
    # forwards it and raises CLIConnectionError only when some matcher sets a
    # blocking on_failure. Neither agent registers hooks at all, so that branch is
    # unreachable and query(), the options we pass and the error classification
    # are otherwise unchanged. The win_amd64 wheel still ships
    # _bundled/claude.exe (`--version` = 2.1.319 on Windows; there is no generic
    # wheel to fall back to). anyio moves 4.15.1 -> 4.16.0 in the same PR, inside
    # the SDK's >=4.0.0 and mcp's >=4.10; its fixes are cancellation and
    # socket-close edge cases, not the subprocess pipes the SDK reads. Same
    # standing check: on the next session decisions return and "SLHuntingAgent
    # decision latency" has not crept up. If either fails, revert this pin first.
    # 0.2.179 -> 0.2.180 (2026-11-17, PR #244). CLI-only: a diff of the installed
    # package against 0.2.179 shows nothing but the two version strings, and the
    # bundled CLI moves 2.1.319 -> 2.1.321. The win_amd64 wheel ships
    # _bundled/claude.exe (`--version` = 2.1.321 on Windows). Same standing check.
    # 0.2.180 -> 0.2.185 (2026-11-24, PR #249), bundled CLI 2.1.321 -> 2.1.328.
    # A diff of the installed package against 0.2.180 shows three Python changes,
    # none on a path either agent takes. (1) The CLI version check now reads the
    # version from the CLI's own init message instead of spawning `claude -v`
    # (2 s timeout) before each connect -- one subprocess fewer per decision.
    # (2) The PATH fallback for finding a CLI was rewritten; the bundled CLI is
    # still tried FIRST, so it only matters if _bundled/claude.exe were missing.
    # (3) can_use_tool permission updates are sent all-or-nothing; neither agent
    # sets can_use_tool. Messages also gain optional user_message_uuid(s) fields.
    # The win_amd64 wheel ships _bundled/claude.exe (`--version` = 2.1.328 on
    # Windows). Same standing check: on the next session decisions return and
    # "SLHuntingAgent decision latency" has not crept up. If either fails, revert
    # this pin first.
    # 0.2.185 -> 0.2.189 (2026-11-30, PR #256). CLI-only: a diff of the installed
    # package against 0.2.185 shows nothing but the two version strings, and the
    # bundled CLI moves 2.1.328 -> 2.1.332. The win_amd64 wheel ships
    # _bundled/claude.exe (`--version` = 2.1.332 on Windows). Same standing check.
    # 0.2.189 -> 0.2.191 (2026-12-14, PR #275), bundled CLI 2.1.332 -> 2.1.341.
    # The transport now sends every option as ONE `--flag=value` argument
    # instead of `--flag value`. That reaches SLH-022's `tools=[]`, the
    # prompt-injection boundary that strips every built-in tool: it now goes out
    # as `--tools=`. Run signed out (empty CLAUDE_CONFIG_DIR, no API key, so
    # nothing billed) on the bundled 2.1.341, the CLI's init reports tools []
    # for both `--tools ""` and `--tools=` (and 26 built-ins with no flag), and
    # the same permissionMode dontAsk and model for both forms. The other
    # changes miss both agents: query() now waits for a run the CLI reports
    # when NO prompt was written (both agents always pass a prompt), an empty
    # can_use_tool deny message gets a default (neither sets can_use_tool),
    # session-file listing was reworked (neither lists sessions), and new
    # sandbox config types were added (unused). The win_amd64 wheel ships
    # _bundled/claude.exe (`--version` = 2.1.341 on Windows). Same standing
    # check: on the next session decisions return and "SLHuntingAgent decision
    # latency" has not crept up. If either fails, revert this pin first.
    # 0.2.191 -> 0.2.199 (2026-12-21, PR #282), bundled CLI 2.1.341 -> 2.1.352.
    # The largest Python change in a while: query.py reworks how a run decides
    # it is over (prompt and background-agent bookkeeping, session-state
    # frames), can_use_tool handling moves into a new permissions.py (inert
    # without can_use_tool, which neither agent sets), and the transport now
    # stops the CLI 5 s after a cancelled close instead of possibly leaving it
    # running -- the right direction for SL Hunting's 90 s deadline. The
    # 10-minute run-end ceiling is unchanged from 0.2.191. Checked by running
    # a real query() with SL Hunting's options (tools=[], dontAsk,
    # setting_sources=[], file system prompt, an in-process SDK MCP server)
    # signed out (empty CLAUDE_CONFIG_DIR, no API key, nothing billed), twice
    # on each version: both expose only the MCP tool, report dontAsk, and end
    # the iterator ~0.5 s after the CLI's result with the same ResultError.
    # Not covered there: a real model turn with tool calls. The win_amd64 wheel
    # ships _bundled/claude.exe (`--version` = 2.1.352 on Windows). Same
    # standing check: on the next session decisions return and "SLHuntingAgent
    # decision latency" has not crept up. If either fails, revert this pin first.
    # 0.2.199 -> 0.2.200 (2026-12-22, PR #286). CLI-only: the installed package
    # differs from 0.2.199 in its two version strings alone, and the bundled CLI
    # moves 2.1.352 -> 2.1.353 (`--version` run from the win_amd64 wheel's
    # _bundled/claude.exe). Same standing check.
    # 0.2.200 -> 0.2.205 (2026-12-28, PR #299). The only code change is how the
    # `sandbox` option is merged with `settings` (subprocess_cli.py, types.py).
    # SL Hunting and its coach pass neither, and with SL Hunting's options both
    # versions build the same CLI command line. The bundled CLI moves 2.1.353 ->
    # 2.1.358 (`--version` run from the win_amd64 wheel's _bundled/claude.exe).
    # Signed out, both expose only the MCP tool, report dontAsk, and end the
    # iterator ~0.6 s after the result with the same ResultError. Not covered: a
    # signed-in model turn. Same standing check.
    assert "claude-agent-sdk==0.2.205" in ai
    # 2.13.4 -> 2.13.5 (2026-09-02, PR #151). Patch. Still inside every window
    # that matters: mcp 1.29.1 wants pydantic>=2.11.0,<3.0.0 and openai-codex
    # wants >=2.12, and the strict models both agents rely on are unaffected.
    # 2.13.5 -> 2.14.0 (2026-10-12, PR #205). A minor. The SL Hunting and CPR AI
    # suites (417 tests) pass against an isolated install of the whole bumped AI
    # set -- pydantic 2.14.0, mcp 2.3.0, claude-agent-sdk 0.2.165 -- and
    # openai-codex 0.162.0 still declares pydantic>=2.12.
    # 2.14.0 -> 2.14.1 (2026-10-19, PR #214). Patch: fewer allocations in model
    # validation, plus validator fixes (Decimal max_digits, timedelta range,
    # TypedDict closed/extra_items, named tuples in Sequence) for field types
    # neither agent's strict models declare. The whole suite ran on it in this
    # PR's own CI and failed only on these pin assertions.
    # 2.14.1 -> 2.14.2 (2026-11-02, PR #232). Patch. openai-codex 0.163.0 still
    # declares pydantic>=2.12 and mcp 2.3.0 stays inside its window; the whole
    # suite, SL Hunting and CPR AI included, passes on a clean install of this
    # PR's pins.
    # 2.14.2 -> 2.14.3 (2026-11-12, PR #241). Patch. openai-codex 0.167.0 and mcp
    # 2.3.0 both still declare pydantic>=2.12; the whole suite passes on a clean
    # install of this PR's pins.
    # 2.14.3 -> 2.14.4 (2026-11-24, PR #249). Patch: a jiter bump that undoes a
    # memory regression, JSON-schema and signature fixes, and strict=True now
    # honoured for complex. openai-codex 0.170.0 and mcp 2.3.0 still declare
    # pydantic>=2.12; the whole suite passes on a clean install of this PR's pins.
    assert "pydantic==2.14.4" in ai
    assert all("==" in line for line in ai)
    # The independent CPR Codex agent is an optional, subscription-authenticated
    # runtime and now shares this file. Both AI agents run inside the SAME
    # master process, so Python can only install one version of what they share
    # -- which is exactly why the two sets were merged (PR #125). Keeping them
    # apart meant `mcp` and `pydantic` were pinned twice and had to be kept
    # equal by hand.
    # 0.144.4 -> 0.147.0 (2026-08-24, PR #135). THE LEAST VERIFIABLE PIN IN THIS
    # FILE, and the reason is structural rather than a judgement about the
    # release: NOTHING in the automated gates can detect a break in it.
    #   * `tests/signal_generators/cpr_ai_agent/test_cpr_ai_runtime.py`
    #     monkeypatches a FAKE `openai_codex` into sys.modules, so the runtime
    #     tests exercise our code against a stub, never the SDK.
    #   * mypy has ignore_missing_imports for `openai_codex.*` (pyproject).
    #   * CI never runs the authenticated smoke command, by design.
    #   * The import is lazy, inside `_run_isolated_turn`, so even importing the
    #     module is not attempted until a real turn runs.
    # What was reviewed by hand instead: our entire surface is three names and
    # one call shape -- `Codex()`, `thread_start(model/config/cwd/
    # developer_instructions/ephemeral/sandbox/approval_mode)`, `thread.run(
    # prompt/approval_mode/output_schema/effort)`, and the result fields
    # `final_response`, `items`, `usage`. 0.147.0 still declares only
    # pydantic>=2.12 (our 2.13.4 satisfies it) and pins its own CLI binary.
    # 0.147.0 -> 0.154.0 (2026-09-14, PR #167). SEVEN minors on a young SDK, so
    # the surface was introspected against the installed 0.154.0 rather than
    # assumed. All three imported names survive (ApprovalMode, Codex, Sandbox),
    # `Codex` is still a context manager, and both enum members we pass by value
    # are present (Sandbox.read_only, ApprovalMode.deny_all). `thread_start`
    # still accepts every one of model/config/cwd/developer_instructions/
    # ephemeral/sandbox/approval_mode. `Codex.thread_start` is annotated to
    # return the SYNC `Thread`, whose `run` declares approval_mode, output_schema
    # and effort as REAL named parameters -- not swallowed by **kwargs -- and is
    # not a coroutine, which is what our synchronous call requires. `TurnResult`
    # still carries final_response, items and usage. It declares pydantic>=2.12
    # and our 2.13.5 satisfies it.
    # The standing check is unchanged, because none of the above exercises a real
    # turn: CPR_AI_ENABLED is true and the worker trades paper daily, so a
    # behavioural break surfaces as CPR AI errors in the next session -- that
    # session, not this build, is the actual test.
    # 0.154.0 -> 0.156.1 (2026-09-28, PR #189). Introspected against an
    # isolated install the same way: ApprovalMode, Codex and Sandbox survive,
    # Codex is still a context manager, Sandbox.read_only and
    # ApprovalMode.deny_all are present, and thread_start takes every one of
    # model/config/cwd/developer_instructions/ephemeral/sandbox/approval_mode as
    # a named parameter (no **kwargs). It still returns the SYNC `Thread`, whose
    # run takes approval_mode/output_schema/effort by name and is not a
    # coroutine, and TurnResult still carries final_response, items and usage.
    # The requirements kept their shape -- pydantic>=2.12, packaging>=26.2, and
    # the CLI binary openai-codex-cli-bin, which moves in lockstep to 0.156.1
    # and is what actually runs a turn. The standing check changes in one way:
    # since PR #187 the Trend-Day Rider consults Codex only on a candidate bar
    # (11:00-13:30), so a behavioural break shows up as CPR AI errors the next
    # time a candidate fires, which can take more than one session.
    # 0.156.1 -> 0.160.0 (2026-10-05, PR #198). Same isolated introspection, all
    # surfaces intact (names, context manager, thread_start params with no
    # **kwargs, sync Thread.run, TurnResult fields); openai-codex-cli-bin moves in
    # lockstep to 0.160.0. Standing check unchanged: CPR AI errors on the next
    # candidate bar.
    # 0.160.0 -> 0.162.0 (2026-10-12, PR #205). Same isolated introspection, all
    # surfaces intact (names, context manager, enum members, thread_start params
    # by name with no **kwargs, SYNC Thread.run taking approval_mode /
    # output_schema / effort by name, TurnResult fields). Our prompt goes in
    # positionally, as `input`, the name 0.160.0 already used. openai-codex is
    # pure Python; the CLI it pins in lockstep, openai-codex-cli-bin 0.162.0,
    # publishes a win_amd64 wheel. Standing check unchanged.
    # 0.162.0 -> 0.162.1 (2026-10-19, PR #214). The Python package is
    # byte-identical; only its METADATA moves the lockstep CLI pin,
    # openai-codex-cli-bin, to 0.162.1, which publishes a win_amd64 wheel.
    # Standing check unchanged.
    # 0.162.1 -> 0.163.0 (2026-10-26, PR #224). Same isolated introspection, all
    # surfaces intact (names, context manager, enum members, thread_start params
    # by name with no **kwargs, SYNC Thread.run taking approval_mode /
    # output_schema / effort by name, TurnResult fields). Diffed against the
    # installed 0.162.1, only the generated protocol models moved, and only by
    # addition (a thread read-state notification plus optional fields; no line
    # removed). The lockstep CLI, openai-codex-cli-bin 0.163.0, publishes a
    # win_amd64 wheel. Standing check unchanged.
    # 0.163.0 -> 0.167.0 (2026-11-12, PR #241); 0.164-0.166 were never published.
    # Same isolated introspection, all surfaces intact (names, context manager,
    # enum members, thread_start params by name with no **kwargs, SYNC Thread.run
    # taking approval_mode / output_schema / effort by name, TurnResult fields).
    # Diffed against the installed 0.163.0, every hand-written module is
    # byte-identical and only the generated protocol models moved. This time not
    # by addition alone: ImageGenerationThreadItem is gone and ReviewDelivery lost
    # `detached`, neither of which CPR AI touches. The four item types its
    # evidence gate reads (userMessage, agentMessage, reasoning, mcpToolCall) keep
    # their `type` literals, mcpToolCall keeps `tool` and `status`, and all four
    # only gain optional started/completed timestamps. The lockstep CLI,
    # openai-codex-cli-bin 0.167.0, publishes a win_amd64 wheel. Standing check
    # unchanged.
    # 0.167.0 -> 0.167.2 (2026-11-17, PR #244). The installed Python package is
    # byte-identical to 0.167.0; only its METADATA moves the lockstep CLI,
    # openai-codex-cli-bin, to 0.167.2, which publishes a win_amd64 wheel.
    # Standing check unchanged.
    # 0.167.2 -> 0.170.0 (2026-11-24, PR #249); 0.168.0, 0.169.0 and 0.169.1
    # came between. Every hand-written module is byte-identical; only the
    # generated protocol models moved. Same isolated introspection, all surfaces
    # intact (names, context manager, enum members, thread_start params by name
    # with no **kwargs, SYNC Thread.run taking approval_mode / output_schema /
    # effort by name, TurnResult fields), and the four item types the evidence
    # gate reads keep their `type` literals (mcpToolCall keeps tool/status). The
    # 0.170.0 CLI removed a legacy sandbox-policy setter from its Config; CPR AI
    # sets no sandbox key there (it passes Sandbox.read_only to thread_start),
    # and `codex features list` on 0.170.0 still lists every feature flag
    # build_isolated_thread_config switches off that 0.167.2 listed. The lockstep
    # CLI, openai-codex-cli-bin 0.170.0, publishes a win_amd64 wheel. Standing
    # check unchanged.
    # 0.170.0 -> 0.172.0 (2026-11-30, PR #256). Again only the generated
    # protocol models moved (v2_all.py, notification_registry.py); every
    # hand-written module is byte-identical. Same isolated introspection, all
    # surfaces identical, the four item types the evidence gate reads keep their
    # `type` literals (mcpToolCall keeps tool/status), and `codex features list`
    # on the 0.172.0 CLI lists the same flags build_isolated_thread_config
    # switches off as 0.170.0 did. The lockstep CLI, openai-codex-cli-bin
    # 0.172.0, ships a win_amd64 wheel (installed and run here). Standing check
    # unchanged.
    # 0.172.0 -> 0.173.0 (2026-12-07, PR #265). Only generated/v2_all.py moved;
    # every hand-written module is byte-identical. Same isolated introspection,
    # all surfaces identical, the four evidence-gate item types unchanged, and
    # `codex features list` on the 0.173.0 CLI lists the same flags
    # build_isolated_thread_config switches off as 0.172.0 did. The lockstep
    # CLI ships a win_amd64 wheel (installed and run here). Standing check
    # unchanged.
    # 0.173.0 -> 0.175.0 (2026-12-14, PR #275). Only the generated protocol
    # models moved (v2_all.py, notification_registry.py); every hand-written
    # module is byte-identical. Same isolated introspection, all surfaces
    # identical, the four evidence-gate item types unchanged, and `codex
    # features list` on the 0.175.0 CLI lists the same flags
    # build_isolated_thread_config switches off as 0.173.0 did. The lockstep
    # CLI ships a win_amd64 wheel (installed and run here). Standing check
    # unchanged.
    # 0.175.0 -> 0.178.0 (2026-12-21, PR #282). Only generated/v2_all.py moved;
    # every hand-written module is byte-identical. Same isolated introspection,
    # all surfaces identical, the four evidence-gate item types unchanged, and
    # `codex features list` on the 0.178.0 CLI lists the same flags
    # build_isolated_thread_config switches off as 0.175.0 did. The lockstep
    # CLI ships a win_amd64 wheel (installed and run here). Standing check
    # unchanged.
    # 0.178.0 -> 0.179.0 (2026-12-22, PR #286). Only generated/v2_all.py moved.
    # Same isolated introspection, all surfaces identical, the four
    # evidence-gate item types unchanged, and the 0.179.0 CLI lists the same
    # flags build_isolated_thread_config switches off. Standing check unchanged.
    # 0.179.0 -> 0.180.0 (2026-12-28, PR #299). Only generated/v2_all.py moved;
    # the surfaces CPR AI uses are identical but for one new optional field on
    # agentMessage. The CLI lists the same flags build_isolated_thread_config
    # switches off, but now turns incremental_exec_tools and statsig_gates on by
    # default. Checked by sending that config to a fake local model server: the
    # request offers exactly the same tools on both versions, and the shell tool
    # (exec_command) is absent. Not covered: a signed-in turn, where
    # statsig_gates may behave differently. Standing check unchanged.
    assert "openai-codex==0.180.0" in ai
    # 1.29.0 -> 1.29.1 (2026-09-01, PR #144). A patch, and it stays inside the
    # window BOTH agents require — claude-agent-sdk declares mcp>=1.23.0,<3.0.0
    # and openai-codex is satisfied too, so the shared single-version constraint
    # that forced these into one file still holds. Nothing to validate beyond a
    # clean resolve, which CI does perform.
    # 1.29.1 -> 2.1.1 (2026-09-02, PR #151). A MAJOR, taken together with the
    # port it required, in the same commit. Held first in this same PR, then
    # ported once the v2 surface had been read rather than assumed.
    # WHAT ACTUALLY BROKE: 2.x deletes `mcp.server.fastmcp` and renames FastMCP
    # to MCPServer, so cpr_ai_mcp_server failed at import and took
    # test_cpr_ai_context and test_cpr_ai_runtime with it -- the exact two tests
    # cited in PR #150 as the coverage that made retiring the mcp-major ignore
    # safe. They caught it the first week it could reach a PR.
    # WHAT DID NOT CHANGE, verified against 2.1.1 in an isolated venv rather
    # than inferred from the migration guide: the `@server.tool(name=,
    # description=)` decorator signature, `run(transport="stdio")`, the
    # constructor's `log_level`, and the tool objects the tests read
    # (`_tool_manager._tools`, `get_tool`, `.parameters["properties"] == {}`,
    # `.fn()`). So the port is the import and the class name, and the four
    # frozen no-argument tools are registered exactly as before.
    # THE OTHER AGENT WAS CHECKED TOO, because one process can hold only one
    # mcp: claude-agent-sdk imports the LOW-LEVEL `mcp.server.Server` plus
    # mcp.shared.memory / mcp.shared.message / mcp.types, and every one of those
    # paths still resolves on 2.1.1, so SL Hunting is unaffected.
    # 2.1.1 -> 2.2.0 (2026-09-07, PR #157). A MINOR, taken because the ignore
    # was retired on 2026-09-01 precisely so majors and minors arrive as a
    # reviewable PR. Every import path either agent uses was checked against
    # the installed 2.2.0: `mcp.server.mcpserver.MCPServer` (the CPR AI port)
    # plus the low-level `mcp.server.Server`, mcp.shared.memory,
    # mcp.shared.message and mcp.types that claude-agent-sdk imports. All
    # resolve, and the 106 CPR AI tests pass rather than skip.
    # 2.2.0 -> 2.3.0 (2026-10-12, PR #205). Every import path either agent uses
    # resolves on 2.3.0 (mcp.server.mcpserver.MCPServer, the low-level
    # mcp.server.Server, mcp.shared.memory, mcp.shared.message, mcp.types), and
    # the SL Hunting + CPR AI suites pass rather than skip against it. It also
    # carried the real-CLI decisions recorded under claude-agent-sdk above,
    # since the SDK's in-process MCP server runs on it.
    # 2.3.0 -> 2.4.0 (2026-12-22, PR #286). A MINOR, mostly a new OAuth client,
    # Skills and middleware neither agent uses; it also drops Python 3.10 (CI
    # runs 3.12-3.14). Two changes reach CPR AI's server: tool results are now
    # compact JSON text (no indent) and generated schema titles are gone.
    # Checked by running the real cpr_ai_mcp_server.py over stdio on 2.3.0 and
    # 2.4.0 with one snapshot: the same four no-argument tools, every result
    # equal to the snapshot once parsed, structuredContent still present. An
    # in-process claude-agent-sdk server answers a tool call on both, and the
    # signed-out CLI lists only that tool under dontAsk, so SL Hunting is
    # unaffected. Not covered: a signed-in model turn on either agent.
    # 2.4.0 -> 2.4.1 (2026-12-28, PR #299). Mostly docstrings; the code changes
    # are in the HTTP transport, elicitation lists and log formatting, none used
    # by either agent's tools. The real cpr_ai_mcp_server.py over stdio gave
    # byte-identical tool listings and results on both versions.
    assert "mcp==2.4.1" in ai
    assert "pyotp==2.9.0" in brokers
    # Kotak v2 (Git tag v2.0.1) -> kotakneoapi 3.0.13 (2026-11-10, PR #240). Forced, not
    # chosen: GitHub disabled Kotak-Neo/Kotak-neo-api-v2 on 2026-11-05, so the tag
    # could no longer be cloned and both broker-dependency jobs went red on main.
    # kotakneoapi is Kotak's own successor (MIT, same `neo_api_client` import
    # name, same REST endpoints and response fields). Read against the installed
    # 3.0.13 source: place_order LOST `market_protection` and `pf` (passing
    # either raises TypeError before any request; both were only ever sent at
    # v2's default values, and v3 sends "mp": "0" itself); the constructor's
    # positional order changed (the adapter already used keywords); v3 does NOT
    # retry requests, so it cannot duplicate an order; and it logs to stdout and
    # ./logs on import, outside the redaction filter, which the adapter switches
    # off. Verified with the REAL 3.0.13 SDK over an httpx mock transport (no
    # network): login, scrip master, a filled order with the exact payload, both
    # books incl. the empty-book reply, cancel, and reject / timeout / 502 on
    # placement. NOT verified, because it needs a real session: one live login
    # and one small order. Run `python algo.py diagnose --broker kotak` before
    # Kotak is next used live.
    assert "kotakneoapi==3.0.13" in brokers
    # kotakneoapi declares websocket-client>=1.9.0 (and never imports it). The
    # core set sat at 1.8.0 until PR #241 levelled it, so both files now carry
    # the same pin.
    assert "websocket-client==1.9.2" in brokers
    # Every adapter imports requests and v3 (httpx-based) no longer pulls it in,
    # so the isolated set names it -- at the core's version, never its own.
    assert [line for line in brokers if line.startswith("requests==")] == [
        line for line in core if line.startswith("requests==")
    ]
    assert all("==" in line for line in brokers)
    # The live route installs the SAME Kotak pin, with --no-deps (README.md), so
    # the command an operator copies can never drift from the validated version.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install --no-deps kotakneoapi==3.0.13" in readme


def test_precommit_ruff_rev_matches_the_requirements_dev_pin():
    """The commit hook must enforce the SAME ruff ruleset as the CI gate.

    These are pinned in two unrelated files -- `.pre-commit-config.yaml` carries
    a git TAG (`v0.16.3`) and `requirements.txt` carries a PyPI version
    (`ruff==0.16.3`) -- and nothing but a comment kept them together. They
    drifted to v0.15.1 against a 0.16.2 pin, which is worse than having no hook
    at all: ruff gains and changes rules every minor release, so a commit could
    pass locally and still fail CI's `Run Ruff static checks` on a rule the hook
    had never heard of. Dependabot bumps the requirement and cannot see the
    hook, so this only stays fixed if a test says so.
    """
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hook_revs = {
        repo["repo"].rstrip("/").rsplit("/", maxsplit=1)[-1]: repo["rev"]
        for repo in config["repos"]
    }

    pinned = [
        line for line in _requirement_lines("requirements.txt")
        if line.startswith("ruff==")
    ]
    assert len(pinned) == 1, f"expected exactly one ruff pin, found {pinned}"
    required_version = pinned[0].split("==", maxsplit=1)[1]

    assert hook_revs["ruff-pre-commit"] == f"v{required_version}", (
        f".pre-commit-config.yaml pins ruff-pre-commit at "
        f"{hook_revs['ruff-pre-commit']} but requirements.txt pins "
        f"ruff=={required_version}. Bump BOTH together so the commit hook "
        f"enforces the same ruleset as CI."
    )


def test_core_requirements_carry_both_the_runtime_and_the_dev_toolchain():
    """requirements-dev.txt was merged into requirements.txt (PR #125).

    Guards the merge in both directions: the runtime pins DEPS-001 protects
    must still be there, and the dev toolchain must not quietly drift back out
    into a second file that CI would then stop installing.
    """
    core = _requirement_lines("requirements.txt")

    assert not (ROOT / "requirements-dev.txt").exists(), (
        "requirements-dev.txt is back. If splitting it out again is deliberate, "
        "update the CI install step, the README gate block, and this test "
        "together -- CI installs requirements.txt only."
    )
    # numpy joined this list on 2026-09-01 (PR #150) when the MINOR half of its
    # Dependabot ignore was retired. Until then nothing asserted the numpy pin a
    # second time, so a bump could have gone green with no human reading it --
    # the same hole that was open on pandas-stubs. MAT-106's determinism
    # snapshot verifies numpy's BEHAVIOUR to 8 decimal places, which is the
    # stronger check; this assertion is the separate guarantee that the VERSION
    # cannot move without someone editing this line. Majors remain ignored:
    # TA-Lib ships a compiled extension built against the numpy 2.x C ABI and
    # declares a bare `numpy` with no ceiling, so nothing in the metadata would
    # stop pip resolving numpy 3.x against a wheel that cannot survive it.
    # numpy 2.4.6 -> 2.5.2 (2026-09-02, PR #151) -- the FIRST bump admitted by
    # retiring the minor half of numpy's Dependabot ignore, and the evidence that
    # retirement rested on held: MAT-106's determinism snapshot pins EMA, ATR,
    # ADX, SMA, Supertrend, MACD and Renko to 8 decimal places, and it passed
    # UNCHANGED on 2.5.2 on both 3.12 and 3.13. Nothing in the indicator pipeline
    # moved. Majors remain ignored (TA-Lib's compiled extension, no numpy ceiling
    # declared anywhere).
    # pandas 3.0.5 -> 3.0.6 (2026-09-28, PR #189). A patch: regression and bug
    # fixes only (read_csv, bool-mask setitem, interpolate, RangeIndex
    # copy-on-write), plus Python 3.15 support. The whole suite, MAT-106's
    # 8-decimal indicator snapshot included, ran on 3.0.6 in this PR's own CI
    # and failed only on these pin assertions. pandas-stubs stays at
    # 3.0.5.260914: it describes the 3.0 line, and matching the line is what
    # that pin exists for.
    # dhanhq 2.2.0 -> 2.3.0 (2026-10-12, PR #205). The market-data AND Dhan
    # execution SDK, so its source was diffed rather than its notes read. The
    # modules on our path are either untouched -- _historical_data (minute
    # bars), _option_chain, dhan_http (the timeout our login overrides),
    # dhan_context -- or changed without changing what we send: place_order
    # now builds `amoTime` but pops it unless after_market_order, so our
    # payload, correlationId included, is identical; marketfeed and fulldepth
    # swap utcfromtimestamp() for its timezone-aware equivalent with the same
    # output. The rest is additive (global stocks, conditional orders,
    # exit_all_positions, multi-leg margin, P&L-exit rules). The one removal,
    # place_forever's `symbol` parameter, is not called anywhere here. The
    # dependencies and data_extractors suites (1,028 tests) pass against an
    # isolated 2.3.0, failing only on these pin assertions. Because 2.3.0 no
    # longer calls utcfromtimestamp(), the master's warning filter for it, its
    # two pyproject filterwarnings entries and the five tests that pinned them
    # were removed in the same PR. The [tool.pytest.ini_options] table stays,
    # empty: it is what anchors pytest's rootdir at the repo root.
    # numpy 2.5.3 -> 2.5.4 (2026-10-19, PR #214). Patch: linalg svd/lstsq/cond
    # on non-finite input, StringDType hashing, typing fixes and an MSVC
    # workaround. MAT-106's 8-decimal indicator snapshot passed UNCHANGED on it
    # in this PR's own CI, on both 3.12 and 3.13.
    # numpy 2.5.4 -> 2.5.5 (2026-11-24, PR #249). Patch: crash, leak and
    # thread-safety fixes plus nanquantile on all-NaN slices, complex sqrt,
    # np.negative on strided arrays and StringDType casts -- none of which the
    # repo calls. The one change that can move float results is the bundled
    # OpenBLAS (0.3.34.106 -> 0.3.34.237); MAT-106's 8-decimal indicator snapshot
    # passed UNCHANGED on it in this PR's own CI on 3.12, 3.13 and 3.14.
    # pandas 3.0.6 -> 3.1.0 (2026-10-26, PR #224). A MINOR, so its
    # backwards-incompatible list was read against this repo rather than
    # assumed. What has any reach here: numeric input to to_datetime() now
    # defaults to MICROSECOND resolution whatever its `unit` (the master's bar
    # parser and the data_extractors pass one), which is harmless because nothing
    # reads a timestamp's raw integer -- the dashboard's epoch math divides a
    # Timedelta for exactly this reason; Index.values is now read-only; float
    # groupby sum/mean may differ in the last few digits. The whole suite,
    # MAT-106's 8-decimal indicator snapshot included, ran on 3.1.0 in this PR's
    # own CI on 3.12 and 3.13 and failed only on these pin assertions. Its new
    # Pandas4Warning on `.dayofweek` was cleared in the same PR by moving our three
    # uses to `.day_of_week`; the one left comes from inside backtesting.py.
    # pandas-stubs stayed at 3.0.5.260914 because no 3.1 stubs existed yet; the
    # first 3.1 snapshot arrived in PR #232 (see the pandas-stubs pin above).
    # pandas 3.1.0 -> 3.1.1 (2026-11-12, PR #241). Patch: three regression fixes
    # (pyarrow-backed astype filling NaT with the epoch, a read-only result from
    # Series.map on datetimes, and IO treating path objects that have read/write
    # methods as open handles -- we pass plain str paths) plus bug fixes for
    # dateutil 3.0 timezone strings (the repo uses none; IST comes from pytz),
    # PyArrow ffill/bfill copy-on-write and PyArrow regex whitespace. Nothing in
    # the indicator pipeline moves; MAT-106's snapshot passes unchanged on 3.1.1.
    # pandas-stubs stays 3.1.0.261029: same 3.1 line.
    # pandas 3.1.1 -> 3.1.2 (2026-12-07, PR #265). Patch, regression fixes only.
    # The one that changes numbers is ewm(adjust=False, ignore_na=False) with NaN
    # at com=1; the repo never calls ewm (every EMA comes from TA-Lib). The rest
    # are read_csv edge cases (tuple names on files over 5 MB, the pyarrow
    # engine), sort_values keeping object dtype, CategoricalIndex membership,
    # plotting and SparseArray -- none on a trading path. MAT-106's 8-decimal
    # indicator snapshot passed UNCHANGED in this PR's own CI on 3.12, 3.13 and
    # 3.14. pandas-stubs moves to 3.1.2.261202 with it (see above).
    for runtime_pin in ("dhanhq==2.3.0", "pandas==3.1.2", "TA-Lib==0.6.8", "numpy==2.5.5"):
        assert runtime_pin in core
    # mypy 1.20.2 -> 2.3.1 (2026-09-02, PR #151): a MAJOR, and the first one
    # admitted by retiring that ignore. It is exactly the case the retirement
    # argued for -- mypy cannot reach the trading path, so a bad major can only
    # turn the build red. Note the gate ORDER when reading this PR's history: the
    # test step runs BEFORE mypy, so the run that failed on mcp never reached
    # mypy at all and proved nothing about it. The green run on this commit is
    # what actually type-checks 2.3.1, on both 3.12 and 3.13.
    # mypy 2.3.1 -> 2.4.0 (2026-10-05, PR #198): both CI invocations (82 files, then
    # the master alone) pass on an isolated 2.4.0 install.
    # mypy 2.4.0 -> 2.4.1 and pytest 9.1.1 -> 9.2.0 (2026-11-02, PR #232): a mypy
    # patch and a pytest minor, tooling-only. Both mypy invocations and every
    # suite pass on a clean install of this PR's pins.
    # mypy 2.4.1 -> 2.5.0 (2026-12-21, PR #282): a minor, tooling-only; it
    # cannot reach the trading path. Both CI invocations pass on a clean
    # install of this PR's pins with no new findings.
    for tool_pin in ("pytest==9.2.0", "mypy==2.5.0", "bandit==1.9.4", "pip-audit==2.10.1"):
        assert tool_pin in core
    assert all("==" in line for line in core)


def test_every_precommit_hook_rev_is_a_pinned_tag():
    """No floating refs: a hook that tracks a branch is not a reproducible gate."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))

    for repo in config["repos"]:
        rev = repo["rev"]
        assert re.fullmatch(r"v?\d+\.\d+\.\d+", rev), (
            f"{repo['repo']} is pinned to {rev!r}, which is not an exact "
            f"version tag. Floating refs make the hook unreproducible."
        )


def test_ci_runs_audit_branch_coverage_and_every_exact_dependency_set():
    workflow = (ROOT / ".github/workflows/quality_and_security.yml").read_text(encoding="utf-8")
    parsed = yaml.safe_load(workflow)
    core_job = workflow.split("\n  broker-dependencies:", maxsplit=1)[0]

    assert set(parsed["jobs"]) == {"verify", "broker-dependencies", "frontend"}
    assert "requirements_ai.txt" in workflow
    assert "requirements_brokers.txt" in workflow
    assert "broker-dependencies:" in workflow
    assert "requirements_brokers.txt" not in core_job
    # Hosted verification is deliberately order-free and authentication-free.
    assert "--authenticated" not in workflow
    assert "python -m pip_audit" in workflow
    assert "python -m coverage run" in workflow
    assert "scripts/check_coverage_thresholds.py" in workflow
    # 3.14 is the operator's local runtime, so BOTH gates must cover it. The
    # isolated broker set could not until 2026-11-10: Kotak's v2.0.1 tag pinned
    # numpy==2.1.0, which has no cp314 wheel. kotakneoapi 3.x declares ranges, so
    # the broker set resolves on 3.14 and the exclusion went with the tag.
    verify_versions = parsed["jobs"]["verify"]["strategy"]["matrix"]["python-version"]
    broker_versions = parsed["jobs"]["broker-dependencies"]["strategy"]["matrix"]["python-version"]
    assert verify_versions == ["3.12", "3.13", "3.14"]
    assert broker_versions == ["3.12", "3.13", "3.14"]


def test_ci_tests_the_frontend_and_proves_the_committed_build_is_current():
    """The runner serves a committed build, so CI must rebuild it and compare.

    Without the comparison, a change to the page's source could be reviewed and merged
    while the runner kept serving the old page (docs/adr/0027).
    """

    workflow = yaml.safe_load((ROOT / ".github/workflows/quality_and_security.yml").read_text(encoding="utf-8"))
    commands = "\n".join(step.get("run", "") for step in workflow["jobs"]["frontend"]["steps"])
    for command in ("npm ci", "npm audit", "npm run lint", "npm test", "npm run build"):
        assert command in commands, command
    assert commands.index("npm run build") < commands.index("git status --porcelain -- frontend/dist")


def test_dependabot_updates_python_npm_and_github_actions_weekly():
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {
        item["package-ecosystem"]: item["schedule"]["interval"]
        for item in config["updates"]
    }

    assert ecosystems == {"pip": "weekly", "github-actions": "weekly", "npm": "weekly"}


def test_coverage_config_is_branch_enabled_and_preserves_overall_baseline():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert config["tool"]["coverage"]["run"]["branch"] is True
    # 68.0 -> 70.0 (2026-09-02). CI measured 70.2% on five consecutive main
    # runs, so the floor was raised into the headroom it had accumulated. The
    # remaining margin is ~0.2pp by design; per pyproject's own rule this only
    # ever moves UP.
    # 70.0 -> 73.0 (2026-09-23, PR #181), at the operator's direction. That PR
    # made CI run the ~60 SL Hunting worker tests it had always skipped, and CI's
    # figure rose 72.1% -> 73.8% on the same code, identically on 3.12 and 3.13.
    # Margin ~0.8pp.
    # 73.0 -> 74.0 (2026-10-01, PR #195), at the operator's direction. CI measured
    # 74.6% on main (2c3f4c7) and 74.7% on PR #195, identically on 3.12 and 3.13.
    # Margin ~0.6pp.
    # 74.0 -> 75.0 (2026-11-01, PR #230), at the operator's direction. CI measured
    # 75.1% on PR #230 (c1ee9f2), identically on 3.12, 3.13 and 3.14. Margin ~0.1pp.
    # 75.0 -> 76.0 (2026-11-17, PR #244), at the operator's direction. CI measured
    # 76.5% on main (5d95f1c), identically on 3.12, 3.13 and 3.14, after the
    # position-group monitor and its tests landed. Margin ~0.5pp.
    # 76.0 -> 77.0 (2026-12-07, PR #266), at the operator's direction. CI measured
    # 77.4% on the BTST worker branch (30f59fb), identically on 3.12, 3.13 and 3.14.
    # Margin ~0.4pp.
    # 77.0 -> 79.0 (2026-12-28, PR #303), at the operator's direction. CI measured
    # 79.8% on main (2f5594a), identically on 3.12, 3.13 and 3.14, after the strategy
    # sandbox and its test suite landed. Margin ~0.8pp.
    assert config["tool"]["coverage"]["report"]["fail_under"] == 79.0


def test_mypy_covers_the_complete_identifier_named_cpr_ai_runtime():
    """A new importable CPR module must not silently fall outside mypy."""

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    mypy = config["tool"]["mypy"]
    agent_dir = ROOT / "signal_generators/cpr_ai_agent"
    runtime_files = {
        path.relative_to(ROOT).as_posix()
        for path in agent_dir.glob("cpr_ai_*.py")
        if path.is_file()
    }
    configured_files = {
        path
        for path in mypy["files"]
        if path.startswith("signal_generators/cpr_ai_agent/cpr_ai_")
    }

    assert configured_files == runtime_files
    assert "signal_generators/cpr_ai_agent" in mypy["mypy_path"]
    # The master is type-checked, but NOT through `files`, and the distinction
    # is load-bearing rather than cosmetic. Listing it there makes mypy resolve
    # dependencies/broker_contract.py under two module names in one run: bare
    # `broker_contract`, which is how all four adapters import it because
    # dependencies/ has no __init__.py, and `dependencies.broker_contract`,
    # which is how the master imports it. Unifying those would change imports on
    # the live-order path, which ADR-0014 explicitly declines.
    #
    # So it is gated by its OWN mypy invocation in the CI workflow instead --
    # equally strict, and asserted below so the gate cannot be dropped. ADR-0014
    # tier 2b took that run from 288 errors to zero.
    assert "nifty_multi_strategy_master.py" not in mypy["files"]
    workflow_text = (ROOT / ".github/workflows/quality_and_security.yml").read_text(
        encoding="utf-8"
    )
    assert "python -m mypy nifty_multi_strategy_master.py" in workflow_text, (
        "The master runner is type-clean but sits outside [tool.mypy] files, so "
        "CI must check it in a dedicated `python -m mypy "
        "nifty_multi_strategy_master.py` step. Without that line nothing "
        "type-checks the largest file in the repository."
    )
    assert any(
        "openai_codex.*" in override.get("module", [])
        and override.get("ignore_missing_imports") is True
        for override in mypy["overrides"]
    )


def test_cpr_ai_env_defaults_match_the_independent_host_contract():
    """Catch stale arbiter knobs and undocumented mechanical host invariants."""

    env_text = (ROOT / "dependencies/env.example").read_text(encoding="utf-8")
    env_values = {
        key.strip(): value.strip()
        for line in env_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
        for key, value in [line.split("=", maxsplit=1)]
    }
    expected = {
        "CPR_AI_ENABLED": "false",
        "CPR_AI_MODEL": "gpt-5.6-terra",
        "CPR_AI_REASONING_EFFORT": "medium",
        "CPR_AI_SDK_TIMEOUT_SECONDS": "90",
        "CPR_AI_LOTS": "1",
        "CPR_AI_MAX_LOSS": "5500",
        "CPR_AI_SIZE_MULTIPLIER": "1",
        "CPR_AI_POLL_SECONDS": "5",
        "CPR_AI_TRADING_START_HOUR": "9",
        "CPR_AI_TRADING_START_MINUTE": "30",
        "CPR_AI_ENTRY_CUTOFF_HOUR": "15",
        "CPR_AI_ENTRY_CUTOFF_MINUTE": "0",
        "CPR_AI_SQUARE_OFF_HOUR": "15",
        "CPR_AI_SQUARE_OFF_MINUTE": "15",
        "CPR_AI_DECISION_LOGGING_ENABLED": "true",
        "CPR_AI_DECISION_LOG_PATH": "backtest_outputs/cpr_ai_decisions.jsonl",
        "CPR_AI_VIRTUAL_TRADING": "true",
        "CPR_AI_LIVE_TRADING": "false",
    }

    assert {key: env_values.get(key) for key in expected} == expected
    assert "CPR_AI_ITM_OFFSET" not in env_text
    cpr_ai_section = env_text.split(
        "# CPR Codex AI Agent", maxsplit=1
    )[1].split("# Supertrend Bullish strategy", maxsplit=1)[0]
    lower = cpr_ai_section.lower()
    # The Trend-Day Rider's code-owned gate and its sold-option expression must
    # stay explained next to the knobs an operator actually edits.
    for required_explanation in (
        "starting 11:00-13:30",
        "range > atr5",
        "outer 15%",
        "2 of 3 confluence factors",
        "may only accept or veto",
        "cpr_ai_trend_day.py",
        "sells the opposite atm",
        "fixed vwap spot stop",
        "no extra naked-sell",
        "live_trading_enabled=true",
        "cpr_ai_live_trading=true",
        "independent positions and p&l",
    ):
        assert required_explanation in lower
    # The retired SRSI/VWAP playbook's invariants must not linger as if live.
    for retired in ("one equal-size add", "30 nifty points", "sideways setups", "stochastic 14"):
        assert retired not in lower
    assert "paper only" not in lower


def test_cpr_ai_documentation_rejects_obsolete_arbiter_and_worker_disable_guidance():
    """Keep operator instructions aligned with the final independent worker."""

    repository_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    focused_readme = (ROOT / "signal_generators/cpr_ai_agent/README.md").read_text(
        encoding="utf-8"
    )
    cpr_ai_summary = "\n".join(
        line
        for line in repository_readme.splitlines()
        if "CPR Codex AI Agent" in line or "CPRAIWorker" in line
    )
    combined = f"{cpr_ai_summary}\n{focused_readme}"
    lower = combined.lower()

    for obsolete in (
        "cpr codex ai agent groundwork",
        "paper-only",
        "paper only",
        "computes the existing algo 1/2/3",
        "select one triggered strategy",
        "cpr_virtual_trading=false",
        "cpr_algo3_virtual_trading=false",
        "must be disabled",
        "can never be live",
    ):
        assert obsolete not in lower

    for tool_name in (
        "session_levels",
        "momentum_vwap",
        "market_structure",
        "position_state",
    ):
        assert tool_name in focused_readme
    assert "LIVE_TRADING_ENABLED=true" in focused_readme
    assert "CPR_AI_LIVE_TRADING=true" in focused_readme
    assert "independent positions" in lower
    assert "independent p&l" in lower
    assert (
        'python "signal_generators/cpr_ai_agent/cpr_ai_runner.py" --synthetic --fake'
        in focused_readme
    )
    assert (
        'python "signal_generators/cpr_ai_agent/cpr_ai_runner.py" --synthetic --authenticated'
        in focused_readme
    )
    assert "automated verification" in lower
    assert "no billed/model/broker call" in lower
    assert "inherits no environment variables" not in focused_readme
    assert "strict allowlist" in focused_readme
    assert "trading and api secrets" in focused_readme.lower()

    # The runner is the façade plus the trading_runtime package it re-exports,
    # so the stale wording must stay out of all of them, not just the 66-line
    # entry point.
    runner_sources = [ROOT / "nifty_multi_strategy_master.py", *sorted((ROOT / "trading_runtime").rglob("*.py"))]
    for source in runner_sources:
        assert "optional CPR arbiter" not in source.read_text(encoding="utf-8"), source


def test_current_architecture_docs_distinguish_core_from_optional_agents():
    """A 28-core description must not masquerade as the enabled total."""

    architecture_files = (
        ROOT / "README.md",
        ROOT / "signal_generators/README.md",
        ROOT / "AGENTS.md",
        ROOT / "CLAUDE.md",
        # The runner's architecture overview is the entry point's module docstring.
        ROOT / "nifty_multi_strategy_master.py",
        # The committed HLD is a whole-system overview, so the same rule applies:
        # a reader must be able to see both optional agents and must not mistake
        # the core count for the enabled total (docs/adr/0011 follow-up).
        ROOT / "docs/hld/system_overview.md",
    )
    failures: list[str] = []

    def roster_claim(count: int) -> re.Pattern[str]:
        # The count used AS a roster size ("~28", "approximately 28", "28 core",
        # "28-strategy", "28 workers") -- never a bare number such as the day of
        # a date ("2026-10-28: ... strategy"), which would fail CI for nothing.
        return re.compile(
            rf"(?:~|approximately\s+){count}(?!\d)"
            rf"|(?<![\d-]){count}[\s-]+(?:core|strateg|workers?|consumers?)"
        )

    current_core, stale_core = roster_claim(28), roster_claim(27)
    for path in architecture_files:
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        # Both agents are outside the core roster and can be independently
        # omitted. Every current architecture overview must make both visible.
        if "sl hunting" not in lower or "cpr codex ai" not in lower:
            failures.append(
                f"{path.relative_to(ROOT).as_posix()}: optional agents are incomplete"
            )

        for line_number, line in enumerate(text.splitlines(), start=1):
            normalized = (
                line.lower().replace("twenty-eight", "28").replace("twenty-seven", "27")
            )
            names_a_roster = re.search(
                r"\b(?:strategyworker|workers?|consumers?|strateg(?:y|ies))\b",
                normalized,
            )
            if not names_a_roster:
                continue
            # CPR Algo 4 legitimately makes the core approximately 28, but two
            # optional agents mean 28 can no longer describe the complete
            # configured or running worker total.
            if current_core.search(normalized) and "core" not in normalized:
                failures.append(
                    f"{path.relative_to(ROOT).as_posix()}:{line_number}: {line.strip()}"
                )
            # 27 was the core count before CPR Algo 4; a roster claim still
            # using it is stale, the same way 26 became stale before it.
            if stale_core.search(normalized):
                failures.append(
                    f"{path.relative_to(ROOT).as_posix()}:{line_number}: stale 27-strategy roster: "
                    f"{line.strip()}"
                )

        if re.search(
            r"\b(?:26|twenty[- ]six)\s+(?:strategyworker|workers?|consumers?|strateg(?:y|ies))\b",
            lower,
        ):
            failures.append(f"{path.relative_to(ROOT).as_posix()}: stale 26-worker roster")
        if re.search(r"\b27\s+(?:workers?|strateg(?:y|ies))\s+total\b", lower):
            failures.append(f"{path.relative_to(ROOT).as_posix()}: stale 27-worker total")

    assert not failures, "ambiguous current worker-roster claims:\n" + "\n".join(failures)
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "see the latest addition at the top of this list for the current total" not in root_readme


def test_agent_architecture_docs_stay_in_sync_and_cover_the_optional_cpr_agent():
    """The two agent guides share one runtime source of truth."""

    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    marker = "## What this project is"
    agents_runtime = agents.split(marker, maxsplit=1)[1]
    claude_runtime = claude.split(marker, maxsplit=1)[1]

    assert agents_runtime == claude_runtime
    lower = agents_runtime.lower()
    assert "cpr codex ai agent" in lower
    assert "four frozen" in lower
    assert "double gate" in lower


def _committed_design_documents() -> list[Path]:
    """Every tracked design document under docs/, excluding the scratchpad.

    ``docs/superpowers/`` is gitignored session working material, not product
    documentation, so it is deliberately outside every gate here (docs/adr/0011).
    """

    return sorted(
        path
        for folder in ("adr", "lld")
        for path in (ROOT / "docs" / folder).glob("*.md")
        if path.is_file()
    )


def test_every_committed_design_document_is_linked_from_the_docs_index():
    """A new ADR or LLD must reach the index, and the index must not rot.

    ``docs/README.md`` is the only navigation surface for the committed
    architecture set. A document that never gets linked is invisible -- it will
    not be read, will not be maintained, and will quietly go stale. The reverse
    is just as bad: a link left behind by a renamed or deleted file sends a
    reader to a 404 and makes the whole index untrustworthy.

    Checked in BOTH directions for that reason.
    """

    index_path = ROOT / "docs/README.md"
    index = index_path.read_text(encoding="utf-8")

    linked = {
        match.group(1)
        for match in re.finditer(r"\((?:\./)?((?:adr|lld)/[^)#]+\.md)[^)]*\)", index)
    }
    on_disk = {
        path.relative_to(ROOT / "docs").as_posix() for path in _committed_design_documents()
    }

    unlinked = sorted(on_disk - linked)
    assert not unlinked, (
        "these design documents exist but are not linked from docs/README.md: "
        + ", ".join(unlinked)
    )

    dangling = sorted(linked - on_disk)
    assert not dangling, (
        "docs/README.md links these documents, which do not exist: " + ", ".join(dangling)
    )


def test_every_program_that_sets_up_logging_also_guards_its_output():
    """Setting up logging without the redaction guard would print credentials unfiltered.

    Nine scripts did exactly that until 2026-12-22. The backtests are left out:
    they read price files, never log in, and so have no credential to print.
    """
    unguarded = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] in {"tests", "backtest_files"} or relative.parts[0].startswith((".", "backtest_o")):
            continue
        called = {
            node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call)
        }
        if called & {"basicConfig", "addHandler"} and "protect_process_output" not in called:
            unguarded.append(relative.as_posix())
    assert unguarded == [], "call protect_process_output() after setting up logging in these files"


def test_plain_input_is_only_used_for_the_typed_yes_confirmations():
    """``input()`` shows what is typed, so a login must use ``ask_hidden()`` instead.

    Zerodha, Flattrade and mStock logins showed a pasted login code on the screen
    until 2026-12-23. The redaction guard cannot help there: it cleans what the
    program writes, not what the operator types. The "type exactly YES" questions
    before a real test order hold no secret and are meant to be seen.
    """
    visible = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "tests" or relative.parts[0].startswith((".", "backtest_o")):
            continue
        source = path.read_text(encoding="utf-8")
        if "input(" not in source:
            continue  # Reading the syntax of every file would take far longer.
        for node in ast.walk(ast.parse(source)):
            is_input = isinstance(node, ast.Call) and getattr(node.func, "id", "") == "input"
            if is_input and "YES" not in ast.unparse(node):
                visible.append(f"{relative.as_posix()}:{node.lineno}")
    assert visible == [], "ask for these with dependencies.hidden_prompt.ask_hidden()"


def test_only_the_shared_prompt_and_the_dhan_setup_script_use_getpass():
    """On Windows a bare ``getpass()`` can wait forever, and it blocks Ctrl+C meanwhile.

    ``ask_hidden()`` does neither. The Dhan setup script may keep the bare call: a
    person always starts it by hand, and nothing else waits for it.
    """
    users = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*.py")
        if not path.relative_to(ROOT).parts[0].startswith(("tests", ".", "backtest_o"))
        and re.search(r"^\s*(?:from|import) getpass\b", path.read_text(encoding="utf-8"), re.MULTILINE)
    }
    assert users == {"dependencies/hidden_prompt.py", "dependencies/dhan_token_setup.py"}


# Names this repository does not get to choose. Everything else is snake_case.
_FIXED_NAMES = frozenset({
    "README.md",  # GitHub shows this file on a folder's page.
    "CLAUDE.md",  # Read by Claude Code under exactly this name.
    "AGENTS.md",  # Read by Codex and other coding agents under exactly this name.
    "LICENSE",  # Recognised by GitHub's licence detection.
    ".pre-commit-config.yaml",  # The default file name pre-commit looks for.
    "NorenApi.py",  # Vendored Shoonya client, imported as `NorenApi`.
    "package-lock.json",  # The only name npm accepts for its lock file.
})
# Lowercase letters, digits and underscores, in one or more dot-separated pieces
# ("env.example"). The optional leading dot allows names such as ".github".
_SNAKE_CASE = re.compile(r"\.?[a-z0-9_]+(?:\.[a-z0-9_]+)*")


def _tracked_files() -> list[str]:
    """Every path git tracks, with forward slashes. Skips the test outside a git checkout."""
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout to list the tracked files")
    # `-z` separates names with NUL characters, so git never quotes or escapes them.
    # nosec B603 - a fixed command with no user input, and no shell.
    listing = subprocess.run([git, "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)  # nosec B603
    tracked = [path for path in listing.stdout.decode("utf-8").split("\0") if path]
    assert tracked, "git listed no files, so this check would pass without checking anything"
    return tracked


def _names_breaking_the_convention(paths: list[str]) -> list[str]:
    """Return the paths that contain a folder or file name which is not snake_case."""
    return [
        path
        for path in paths
        if any(not _SNAKE_CASE.fullmatch(part) and part not in _FIXED_NAMES for part in path.split("/"))
    ]


def test_every_tracked_folder_and_file_is_snake_case():
    """One naming rule for the whole repository (docs/adr/0025).

    Git is asked for the names because Windows cannot answer reliably: its disks
    treat ``Dependencies`` and ``dependencies`` as the same folder, whereas the
    Linux machines that run CI do not.
    """
    assert _names_breaking_the_convention(_tracked_files()) == []


def test_everything_the_browser_loads_lives_in_the_frontend_folder():
    """One folder for the pages: their source, their tests and the finished build.

    `dependencies/` holds the Python scripts the programs import. The built pages were kept
    there at first, beside the server that hands them out, and were easy to mistake for code
    somebody maintains by hand (docs/adr/0027).
    """
    page_files = {".html", ".css", ".js", ".jsx"}
    found = [path for path in _tracked_files() if Path(path).suffix in page_files]
    assert "frontend/dist/dashboard.js" in found, "the built live page is not committed"
    assert [path for path in found if not path.startswith("frontend/")] == []


def test_the_naming_rule_rejects_the_old_styles():
    """Prove the check can fail: each retired style is caught, each exception is not."""
    bad = ["Signal Generators/a.py", "Dependencies/a.py", "docs/market-data.md", "tests/Readme.md"]
    good = ["README.md", ".github/workflows/a_b.yml", "dependencies/env.example",
            "dependencies/shoonya_api/NorenApi.py", "frontend/package-lock.json",
            "frontend/tests/live/live_page.test.jsx"]
    assert _names_breaking_the_convention(bad + good) == bad


def test_relative_links_inside_the_committed_docs_resolve():
    """No broken cross-reference anywhere in the committed docs set.

    The HLD, the LLDs and the ADRs reference each other and the source tree
    constantly. Renaming a file is the normal way those break, and a broken link
    is invisible until somebody follows it -- so it is checked mechanically
    rather than by review.

    Only relative targets are resolved. External URLs are not fetched: this
    suite must stay network-free.
    """

    docs_root = ROOT / "docs"
    link_pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    broken: list[str] = []

    for document in sorted(docs_root.rglob("*.md")):
        # The Superpowers scratchpad is gitignored and may reference paths that
        # only existed during one session.
        if "superpowers" in document.parts:
            continue
        for line_number, line in enumerate(
            document.read_text(encoding="utf-8").splitlines(), start=1
        ):
            for target in link_pattern.findall(line):
                target = target.strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                # Strip any "#section" anchor, then undo any %20-style
                # escaping a markdown link may carry.
                relative = urllib.parse.unquote(target.split("#", maxsplit=1)[0])
                if not relative:
                    continue
                if not (document.parent / relative).resolve().exists():
                    broken.append(
                        f"{document.relative_to(ROOT).as_posix()}:{line_number} -> {target}"
                    )

    assert not broken, "broken relative links in the committed docs:\n" + "\n".join(broken)


def test_every_env_setting_the_code_reads_is_documented_in_env_example():
    """A new `.env` knob must ship with its `env.example` entry.

    `env.example` is the ONLY discovery surface for configuration -- the real
    `.env` is gitignored, so a key that never reaches the template is invisible
    to the operator and silently runs on whatever in-code default it was born
    with. This gate closes that gap at the point it opens: twelve keys had
    already drifted out of the operator's file before it was added.

    One direction only (code -> template). The reverse would flag the ~200
    per-strategy `<PREFIX>_*` knobs that `_signal_gen_ops` builds from
    f-strings, which are real settings the AST cannot see.
    """
    # Same helpers the `python algo.py check-env` diagnostic uses, so the gate
    # and the operator-facing tool can never disagree about what "documented"
    # means.
    read: set[str] = set()
    for path in source_files(ROOT):
        read |= env_keys_read_by(path)

    # Sanity check: if the AST walk silently stopped matching (a helper was
    # renamed, say), this test would "pass" while checking nothing at all.
    assert len(read) > 300, f"env-key extraction looks broken: found only {len(read)}"

    undocumented = audit(ROOT)["undocumented"]
    assert not undocumented, (
        "these env settings are read by the code but missing from "
        "dependencies/env.example: " + ", ".join(undocumented)
    )


def test_env_source_discovery_includes_the_runtime_package():
    """The audit must scan code extracted from the root runner."""
    paths = {path.relative_to(ROOT).as_posix() for path in source_files(ROOT)}
    assert "trading_runtime/config.py" in paths
    assert "trading_runtime/workers/atm.py" in paths


def test_coverage_threshold_checker_enforces_safety_and_broker_budgets():
    path = ROOT / "scripts/check_coverage_thresholds.py"
    spec = importlib.util.spec_from_file_location("check_coverage_thresholds", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    safety_path = next(iter(module.SAFETY_THRESHOLDS))
    broker_path = next(iter(module.BROKER_THRESHOLDS))
    report = {
        "files": {
            safety_path: {
                "summary": {"percent_covered": 89.99, "num_branches": 2},
            },
            broker_path.replace("/", "\\"): {
                "summary": {"percent_covered": 80.0, "num_branches": 2},
            },
        }
    }

    failures = module.evaluate_coverage(
        report,
        safety_thresholds={safety_path: 90.0},
        broker_thresholds={broker_path: 80.0},
    )

    assert len(failures) == 1
    assert safety_path in failures[0]


def _test_function_bodies(source: str) -> dict[str, str]:
    """Split a test module into ``{function name: body}``.

    Needed because a file-wide substring count proves nothing here: this module
    has several tests that use a logger, so "at least N logger calls exist"
    stays true even after the one line that matters has been deleted. The
    assertion has to be made INSIDE the function that owns the line.
    """
    bodies: dict[str, str] = {}
    for match in re.finditer(r"^def (test_\w+)\(", source, re.MULTILINE):
        name = match.group(1)
        nxt = re.search(r"^def test_\w+\(", source[match.end() :], re.MULTILINE)
        end = match.end() + (nxt.start() if nxt else len(source))
        bodies[name] = source[match.start() : end]
    return bodies


def test_secret_redaction_canary_coverage_survives_codeql_pressure():
    """The canary-logging redaction tests must not be "fixed" away (ADR-0013).

    CodeQL flags three lines of ``tests/dependencies/test_secret_redaction.py``
    as ``py/clear-text-logging-sensitive-data``. That is EXPECTED and the alerts
    are dismissed: each line logs a fake CANARY secret through a handler that
    has ``RedactingFilter`` installed, into an in-memory buffer, and the test
    then asserts the secret never reached the output.

    The logging call is not incidental to those tests -- it IS the test. It is
    the only way to prove the filter scrubs a secret before it reaches a
    handler, and that filter exists because dhanhq's marketfeed puts a live
    access token in its websocket URL, so a connect error would otherwise write
    a working credential into a log operators routinely share.

    So the obvious way to quiet the scanner -- delete the logging call -- would
    remove the protection while leaving a green Security tab. This guard makes
    that edit fail loudly instead. If you are here because CodeQL complained
    again, re-dismiss the alert and read ADR-0013; do not patch the test.
    """
    source = (ROOT / "tests/dependencies/test_secret_redaction.py").read_text(
        encoding="utf-8"
    )
    bodies = _test_function_bodies(source)

    # The flagged lines, by the test that owns each and the FILTER PATH it
    # covers. Checked per path, not per test: the first test carries two of the
    # three alerts, so "this test still logs something" stays true after one of
    # them is deleted. CLAUDE.md names both paths -- "lazy %s args and exception
    # tracebacks included" -- and losing either is a real hole.
    required_paths = {
        "test_debug_and_exception_records_never_emit_canary_secrets": (
            (r"logger\.debug\([^)]*secret", "a lazy %s/dict argument"),
            (r"logger\.exception\([^)]*secret", "an exception traceback"),
        ),
        "test_install_redaction_filter_covers_logger_and_existing_handlers": (
            (r"logger\.debug\([^)]*secret", "a logger installed via install_redaction_filter"),
        ),
    }

    for name, paths in required_paths.items():
        body = bodies.get(name)
        assert body, (
            f"{name} has been removed or renamed. It is one of only two tests "
            "proving the redaction filter scrubs a secret before it reaches a "
            "handler -- see ADR-0013 before changing it."
        )
        for pattern, path_description in paths:
            assert re.search(pattern, body), (
                f"{name} no longer pushes the canary secret through {path_description}. "
                "That is exactly the CodeQL-silencing edit ADR-0013 rejects: the "
                "alert disappears and so does the coverage."
            )
        assert "assert secret not in output" in body, (
            f"{name} no longer asserts the secret is absent from the captured "
            "output. Logging a canary proves nothing without that check."
        )

    # The non-logging redaction test is not under CodeQL pressure, but it is the
    # only coverage for nested containers, so keep it from drifting away too.
    assert "test_redaction_reaches_secrets_inside_tuples_and_sets" in bodies
    assert "CANARY" in source, "the canary marker strings have been removed"
