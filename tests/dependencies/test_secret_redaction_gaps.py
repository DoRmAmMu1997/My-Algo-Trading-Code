"""Tests for the places a credential could slip past the redaction layer.

``test_secret_redaction.py`` covers the original guard. Every case here was first
shown to LEAK on 2026-12-22 by feeding fake secrets ("canaries") to the old code.
No value in this file is real.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import sys
import threading
import types
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from broker_contract import BrokerQueryResult, OrderStatus, normalize_order_result

from dependencies import dhan_token_setup, secret_redaction
from dependencies.secret_redaction import (
    REDACTED,
    RedactingFilter,
    environment_secrets,
    install_redaction_filter,
    protect_process_output,
    redact_free_text,
    redact_payload,
    redact_text,
    register_payload_secrets,
    register_secrets,
)

CANARY = "CANARYxyz123456"


@pytest.fixture
def log_output() -> Iterator[tuple[logging.Logger, io.StringIO]]:
    """A logger that writes to memory, with the guard installed and nothing registered."""
    stream = io.StringIO()
    logger = logging.getLogger("redaction.gap.canary")
    logger.handlers = [logging.StreamHandler(stream)]
    logger.filters.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    install_redaction_filter(logger)
    yield logger, stream
    logger.handlers.clear()
    logger.filters.clear()


# ---------------------------------------------------------------------------
# Free text: a secret nobody told the guard about, recognised by its surroundings
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        # The scheme word used to be blanked and the token after it kept.
        f"Authorization: Bearer {CANARY}",
        f"Authorization: token apikey:{CANARY}",
        f"{{'Authorization': 'Bearer {CANARY}'}}",
        f"sent header Bearer {CANARY}",
        # Login redirects: Dhan uses tokenId, Flattrade uses code.
        f"https://localhost/cb?tokenId={CANARY}&x=1",
        f"https://localhost/cb?code={CANARY}&client=x",
        f"https://localhost/cb?request_code={CANARY}",
        f"https://user:{CANARY}@proxy.example/x",
        # Names the old pattern did not know, or that carry a suffix.
        f"secretKey={CANARY}",
        f"session_id={CANARY}",
        f"Cookie: a={CANARY}; b={CANARY}",
        f"pwd={CANARY}",
        f"otp={CANARY}",
        f"mobileNumber={CANARY}",
        f"clientId={CANARY}",
        f"client_code={CANARY}",
        f"imei={CANARY}",
        f"uid={CANARY}",
        f"checksum={CANARY}",
        f"Sid: {CANARY}",
        # Quoted values that contain a space or a comma were cut short.
        f'"password": "ab, {CANARY}"',
        f"password='ab {CANARY}'",
        # JSON inside JSON, url-encoded JSON, bytes and lists.
        f'{{\\"password\\": \\"ab {CANARY}\\"}}',
        f"jData=x%22pwd%22%3A%22{CANARY}%22",
        f"{{'token': b'{CANARY}'}}",
        f"{{'token': ['{CANARY}']}}",
        # Every item of a list or a nested group goes, not only the first.
        f"tokens=['first-one', '{CANARY}']",
        f"{{'token': {{'a': 'first-one', 'b': '{CANARY}'}}}}",
        # camelCase names, which the dictionary rule already understood.
        f"loginOtp={CANARY}",
        f"kotakUcc: {CANARY}",
        f"'brokerUid': '{CANARY}'",
    ],
)
def test_unknown_secrets_are_recognised_in_free_text(text: str) -> None:
    """The value goes; enough of the line stays to see which field it was."""
    safe = redact_text(text)
    assert "CANARY" not in safe
    assert REDACTED in safe


@pytest.mark.parametrize(
    "token",
    [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJDQU5BUlkifQ.c2lnbmF0dXJl",
        "eyJhbGciOiJIUzI1NiIsInR5",  # the same kind of token, cut off mid-way
        "sk-" + "ant-api03-" + "A" * 24,
        "123456789:" + "A" * 35,
    ],
)
def test_well_known_token_shapes_need_no_label(token: str) -> None:
    """JWTs, Claude keys and Telegram bot tokens are recognisable on sight."""
    assert redact_text(f"server said {token} is stale") == f"server said {REDACTED} is stale"


@pytest.mark.parametrize(
    "line",
    [
        # The end-of-day Sheet writer reads P&L back out of the LOG, so blanking any
        # part of this line would silently lose a strategy's result.
        "Result summary | Mode=PAPER | Trades=3 | Wins=2 | RealizedPnL=-1234.50",
        "ENTER LONG | NIFTY26D2224150CE | qty=75 lots=1 entry=112.55 stop=98.00 target=140.00",
        "SIGNAL ENTER_LONG | Regime Adaptive | reason=BREAKOUT_long | entry=24150.00",
        "exit code=1, error code: 403, side: SELL, state=COMPLETE",
        "token_present=False max_tokens=4096 client=None",
        "Kotak OrderStatus error: timed out | status query failed: HTTP 502 | malformed quantity",
        # A status word after a name is the broker's explanation, not a credential.
        "Session: Expired",
        "Token: invalid. OTP: missing, api_key: not set",
        "mobile: not registered",
        '{"token": null, "session": "expired"}',
    ],
)
def test_ordinary_trading_lines_are_left_alone(line: str) -> None:
    """Redaction that eats real information is a bug too.

    The last line matters most: the adapters look for "error:", "query failed" and
    "malformed" in a result's reason to decide how to treat an order.
    """
    assert redact_text(line) == line


def test_a_status_word_must_stand_alone_to_be_kept() -> None:
    """A credential that merely STARTS with such a word is still removed."""
    for value in ("not-a-word-123", "expired_9f8e7d", "nothing", "Invalid1"):
        assert value not in redact_text(f"token={value}"), value


def test_redacting_twice_changes_nothing_more() -> None:
    """The logger and its handler both carry the guard, so text is processed twice."""
    once = redact_text(f"Authorization: Bearer {CANARY} password='a b' token={CANARY}")
    assert redact_text(once) == once


# ---------------------------------------------------------------------------
# Known secrets: other spellings, and secrets that appear after start-up
# ---------------------------------------------------------------------------
def test_a_known_secret_is_found_in_every_common_spelling() -> None:
    """A password with symbols looks different in a URL, in JSON and in a traceback."""
    secret = "p@ss w/rd\"+'é1"
    for spelling in (
        secret,
        urllib.parse.quote(secret, safe=""),
        urllib.parse.quote_plus(secret),
        json.dumps(secret)[1:-1],
        repr(secret.encode())[2:-1],
    ):
        assert redact_text(f"body {spelling} end", [secret]) == f"body {REDACTED} end"


def test_registered_secrets_are_removed_without_being_passed_in() -> None:
    """Session tokens do not exist at start-up; login registers them when they appear."""
    register_secrets([CANARY])
    assert redact_text(f"echo {CANARY}") == f"echo {REDACTED}"
    assert redact_payload({"note": CANARY}) == {"note": REDACTED}


def test_registering_ignores_values_that_would_blank_prices() -> None:
    """A 6-digit OTP or MPIN also looks like a price, a quantity or a contract number."""
    register_secrets(["123456", "", None, "24150"])
    assert redact_text("qty 123456 at 24150") == "qty 123456 at 24150"


def test_short_mixed_secrets_are_worth_matching() -> None:
    """A 7-character password or login id with letters AND digits cannot be a price."""
    assert environment_secrets({"SHOONYA_PASSWORD": "Ab@1234", "MPIN": "123456"}) == ("Ab@1234",)


def test_a_five_character_client_code_is_matched_by_value() -> None:
    """Kotak's client code has five characters; a five-digit price or a plain word stays."""
    register_secrets(["AB1C2", "24150", "NIFTY"])
    assert redact_text("user AB1C2 bought NIFTY at 24150") == f"user {REDACTED} bought NIFTY at 24150"


def test_the_shells_current_folder_is_not_a_password() -> None:
    """Linux, macOS and Git Bash always set PWD. It means "print working directory"."""
    assert environment_secrets({"PWD": "/home/me/trading-repo", "SHOONYA_PWD": CANARY}) == (CANARY,)


def test_a_value_that_is_not_valid_text_does_not_stop_the_program() -> None:
    """Half of an emoji, typed at a Windows password prompt, used to break every later login."""
    register_secrets(["broken\udcff-value"])
    register_secrets([CANARY])
    assert redact_text(f"broken\udcff-value {CANARY}") == f"{REDACTED} {REDACTED}"


def test_login_reply_registers_only_its_sensitive_fields() -> None:
    """Kotak returns its session token and session id inside a nested reply."""
    register_payload_secrets({"data": {"token": "TOKEN" + CANARY, "sid": "SID" + CANARY, "status": "success!!"}})
    assert redact_text(f"TOKEN{CANARY} SID{CANARY} success!!") == f"{REDACTED} {REDACTED} success!!"


def test_every_login_setting_in_the_template_is_recognised() -> None:
    """Some brokers' login fields have names that do not contain "token" or "secret"."""
    names = ("DHAN_CLIENT_CODE", "CONSUMER_KEY", "COSNSUMER_KEY", "MOBILE", "UCC", "SHOONYA_USERID",
             "SHOONYA_VENDOR_CODE", "SHOONYA_IMEI", "MSTOCK_USERNAME", "TELEGRAM_CHAT_ID")
    for name in names:
        assert environment_secrets({name: CANARY}) == (CANARY,), name
    # Windows' own USERNAME would blank every C:\\Users\\<name> path in the log.
    assert environment_secrets({"USERNAME": "administrator", "SUCCESS_COUNT": CANARY}) == ()


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------
@dataclass
class _Reply:
    """Stands in for any object whose text form includes a secret."""

    body: str


class _Unprintable:
    """An object that cannot be turned into text."""

    def __str__(self) -> str:
        raise RuntimeError(CANARY)

    __repr__ = __str__


@pytest.mark.parametrize(
    "leaf",
    [CANARY.encode(), bytearray(CANARY.encode()), _Reply(CANARY), types.SimpleNamespace(a=CANARY),
     frozenset([CANARY]), {CANARY: 1}, _Unprintable()],
)
def test_every_kind_of_leaf_is_cleaned(leaf: object) -> None:
    """These used to be passed through untouched."""
    register_secrets([CANARY])
    assert CANARY not in str(redact_payload({"x": leaf}))


def test_clean_leaves_keep_their_type() -> None:
    """A number must stay a number, or a later ``%d`` in a log line would fail."""
    reply = _Reply("fine")
    assert redact_payload([1, 2.5, None, True, reply]) == [1, 2.5, None, True, reply]


def test_free_text_mode_ignores_names_and_keeps_prose() -> None:
    """For alerts and journals, where "session" is an ordinary word and an ordinary key."""
    register_secrets([CANARY])
    event = {"session": "2026-12-22", "rows": [{"why": f"first of session: flat {CANARY}"}], "pnl": -12.5}
    assert redact_free_text(event) == {
        "session": "2026-12-22", "rows": [{"why": f"first of session: flat {REDACTED}"}], "pnl": -12.5,
    }


# ---------------------------------------------------------------------------
# Log records
# ---------------------------------------------------------------------------
def test_a_format_string_naming_a_secret_keeps_its_line(log_output, capsys) -> None:
    """``"token=%s"`` used to lose the whole line AND print the raw value to the console.

    The guard blanked the ``%s`` inside the template, so formatting failed, and
    Python's own error report then printed the arguments.
    """
    logger, stream = log_output
    logger.info("login token=%s for lots=%d", CANARY, 2)
    assert stream.getvalue() == f"login token={REDACTED} for lots=2\n"
    assert capsys.readouterr().err == ""


def test_secrets_that_only_appear_after_formatting_are_caught(log_output) -> None:
    """Bytes, objects, and a value split over two arguments."""
    register_secrets([CANARY])
    logger, stream = log_output
    logger.info("a %s", CANARY.encode())
    logger.info("b %r", _Reply(CANARY))
    logger.info("c %s%s", CANARY[:7], CANARY[7:])
    assert "CANARY" not in stream.getvalue()
    assert stream.getvalue().count(REDACTED) == 3


def test_stack_info_is_redacted(log_output) -> None:
    """``stack_info=True`` prints source lines, which can contain a literal."""
    register_secrets([CANARY])
    logger, stream = log_output
    logger.info("where", stack_info=len("CANARYxyz123456") > 0)  # the literal is in the listing
    assert "Stack (most recent call last)" in stream.getvalue()
    assert CANARY not in stream.getvalue()


def test_a_broken_log_call_is_reported_safely_and_never_raises(log_output, capsys) -> None:
    """A mistake in a log line must not leak, vanish, or reach the trading code."""
    register_secrets([CANARY])
    logger, stream = log_output
    logger.info("two %s %s", CANARY)
    logger.info("bad %s", _Unprintable())
    output = stream.getvalue()
    assert "two %s %s" in output and "bad" in output
    assert "CANARY" not in output + capsys.readouterr().err


def test_the_guard_fails_closed(log_output, monkeypatch, capsys) -> None:
    """If redaction itself breaks, the record is withheld rather than printed raw."""
    logger, stream = log_output
    monkeypatch.setattr(secret_redaction, "redact_text", lambda *_a, **_k: 1 / 0)
    logger.info("value %s", CANARY)
    assert "withheld" in stream.getvalue()
    assert "CANARY" not in stream.getvalue() + capsys.readouterr().err


def test_installing_twice_does_not_stack_guards() -> None:
    """The runner may set up logging twice; the second call adds secrets, not filters."""
    logger = logging.getLogger("redaction.twice")
    logger.handlers = [logging.StreamHandler(io.StringIO())]
    logger.filters.clear()
    install_redaction_filter(logger, ["first-secret-1"])
    install_redaction_filter(logger, ["second-secret-2"])
    for target in (logger, logger.handlers[0]):
        guards = [item for item in target.filters if isinstance(item, RedactingFilter)]
        assert len(guards) == 1
    record = logging.LogRecord("x", logging.INFO, "f", 1, "first-secret-1 second-secret-2", None, None)
    logger.filter(record)
    assert record.msg == f"{REDACTED} {REDACTED}"


# ---------------------------------------------------------------------------
# Output that never goes through logging
# ---------------------------------------------------------------------------
@pytest.fixture
def default_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore Python's own crash reporters (pytest replaces some), then undo our changes."""
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    monkeypatch.setattr(sys, "unraisablehook", sys.__unraisablehook__)
    root = logging.getLogger()
    before = list(root.filters), [(handler, list(handler.filters)) for handler in root.handlers]
    last_resort = logging.lastResort
    assert last_resort is not None
    last_resort_filters = list(last_resort.filters)
    yield
    root.filters[:] = before[0]
    for handler, filters in before[1]:
        handler.filters[:] = filters
    last_resort.filters[:] = last_resort_filters


def test_an_uncaught_crash_is_redacted(default_hooks, capsys) -> None:
    """A crash prints its traceback straight to the console, bypassing logging."""
    protect_process_output({"DHAN_ACCESS_TOKEN": CANARY})
    try:
        raise ConnectionError(f"wss://feed?auth={CANARY}")
    except ConnectionError:
        sys.excepthook(*sys.exc_info())
    printed = capsys.readouterr().err
    assert CANARY not in printed
    assert "Traceback (most recent call last)" in printed and "ConnectionError" in printed


def test_a_crash_in_a_worker_thread_is_redacted(default_hooks, capsys) -> None:
    """Every strategy runs on a thread, and threads report crashes separately."""
    protect_process_output({"DHAN_ACCESS_TOKEN": CANARY})

    def crash() -> None:
        raise ValueError(f"bad reply {CANARY}")

    thread = threading.Thread(target=crash, name="RenkoThread")
    thread.start()
    thread.join()
    printed = capsys.readouterr().err
    assert CANARY not in printed
    assert "RenkoThread" in printed and "ValueError" in printed


def test_a_crash_report_that_cannot_be_written_never_falls_back_to_the_raw_one(default_hooks, monkeypatch) -> None:
    """If a crash hook raises, Python prints the ORIGINAL exception, secrets included."""

    class AsciiOnly(io.StringIO):
        """A console that refuses every character outside ASCII."""

        def write(self, text: str) -> int:
            text.encode("ascii")
            return super().write(text)

    class Broken(io.StringIO):
        """A console that is gone."""

        def write(self, text: str) -> int:
            raise OSError("closed")

    protect_process_output({"DHAN_ACCESS_TOKEN": CANARY})
    error = ConnectionError(f"₹ {CANARY}")
    console = AsciiOnly()
    monkeypatch.setattr(sys, "stderr", console)
    sys.excepthook(ConnectionError, error, None)
    assert "ConnectionError" in console.getvalue() and CANARY not in console.getvalue()
    monkeypatch.setattr(sys, "stderr", Broken())
    sys.excepthook(ConnectionError, error, None)  # Must return quietly.


def test_someone_elses_crash_reporter_is_left_alone(default_hooks, monkeypatch) -> None:
    """Debuggers and test runners install their own hooks; replacing those would break them."""
    custom = lambda *_args: None  # noqa: E731
    monkeypatch.setattr(sys, "excepthook", custom)
    protect_process_output({})
    assert sys.excepthook is custom


def test_a_base64_value_after_a_basic_scheme_is_removed() -> None:
    """HTTP "Basic" login is only base64, so anybody can turn it back into the password."""
    encoded = base64.b64encode(f"user:{CANARY}".encode()).decode()
    assert encoded not in redact_text(f"Authorization: Basic {encoded}")


# ---------------------------------------------------------------------------
# Broker results: their reason text reaches alerts, the dashboard and saved state
# ---------------------------------------------------------------------------
def test_a_broker_reason_is_clean_as_soon_as_it_exists() -> None:
    """Four of the six adapters used to copy raw error text into ``reason``."""
    register_secrets([CANARY])
    result = normalize_order_result(
        order_id="1", requested_quantity=75, filled_quantity=0, broker_state="",
        reason=f"Dhan order-status query failed: GET /orders?token=abc {CANARY}",
    )
    assert result.status is OrderStatus.UNKNOWN
    # The adapters look for "query failed" in this text to decide what to do next.
    assert result.reason == f"Dhan order-status query failed: GET /orders?token={REDACTED} {REDACTED}"

    query = BrokerQueryResult.indeterminate(f"position query failed: password={CANARY}")
    assert query.reason == f"position query failed: password={REDACTED}"
    # An alert must still tell the operator why the broker refused.
    assert BrokerQueryResult.indeterminate("Session: Expired").reason == "Session: Expired"
    assert query.is_indeterminate


def test_the_dhan_token_setup_shows_only_the_end_of_the_client_id(monkeypatch, capsys) -> None:
    """Its output is often pasted into a chat, so it must not carry the account number."""
    login = types.SimpleNamespace(
        generate_login_session=lambda *_: "consent-id",
        consume_token_id=lambda *_: {"accessToken": "fresh-access-token"},
        user_profile=lambda *_: {"dhanClientId": "1100004321"},
    )
    written: list[str] = []
    for name, value in {"CLIENT_CODE": "1100004321", "API_KEY": "app-id", "API_SECRET": "app-secret"}.items():
        monkeypatch.setenv(f"DHAN_{name}", value)
    monkeypatch.setattr(dhan_token_setup, "_load_env", dict)  # Never read the real .env.
    monkeypatch.setattr(dhan_token_setup, "protect_process_output", lambda: None)
    monkeypatch.setattr(dhan_token_setup, "DhanLogin", lambda _code: login)
    monkeypatch.setattr(dhan_token_setup, "getpass", lambda _text: "typed-token-id")
    monkeypatch.setattr(dhan_token_setup, "_write_access_token_to_env", written.append)

    dhan_token_setup.main()

    shown = capsys.readouterr().out
    assert written == ["fresh-access-token"]
    assert "account ending in 4321." in shown
    assert "1100004321" not in shown and "typed-token-id" not in shown and "fresh-access-token" not in shown
