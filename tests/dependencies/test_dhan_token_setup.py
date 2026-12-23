"""Tests for the token-expiry advisory and the client-code lookup in the Dhan OAuth setup script.

The three weekday messages steer a live operator's next action, so each case
is locked in: mid-session expiry warns loudly, pre-open expiry gets the calmer
"session not covered" note, and post-close expiry is reported as the good
outcome.  Timestamps are built from the LOCAL clock (the same clock the helper
renders with), which keeps the tests deterministic on an IST box and on a UTC
CI runner alike.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta

import pytest

from dependencies import dhan_token_setup
from dependencies.dhan_token_setup import _describe_token_expiry


def _token_with(claims: dict[str, object]) -> str:
    """Build a JWT-shaped token whose middle segment carries ``claims``."""
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode("utf-8")).decode("ascii").rstrip("=")
    return f"header.{payload}.signature"


def _token_with_exp(expires_at: datetime) -> str:
    """Build a JWT-shaped token whose middle segment carries ``exp``."""
    return _token_with({"exp": int(expires_at.timestamp())})


def _upcoming_weekday_at(hour: int, minute: int, *, weekday: int = 0) -> datetime:
    """Return the NEXT occurrence of ``weekday`` (0=Monday) at HH:MM local time."""
    now = datetime.now().astimezone()
    days_ahead = (weekday - now.weekday()) % 7 or 7
    return (now + timedelta(days=days_ahead)).replace(
        hour=hour, minute=minute, second=0, microsecond=0
    )


def test_mid_session_weekday_expiry_warns_during_market_hours():
    expiry = _upcoming_weekday_at(11, 0)
    text = _describe_token_expiry(_token_with_exp(expiry))
    assert "DURING market hours" in text


def test_pre_open_weekday_expiry_notes_uncovered_session_not_market_hours():
    expiry = _upcoming_weekday_at(8, 0)
    text = _describe_token_expiry(_token_with_exp(expiry))
    assert "DURING market hours" not in text
    assert "BEFORE that day's 09:15 open" in text


def test_post_close_weekday_expiry_reports_the_session_as_covered():
    expiry = _upcoming_weekday_at(17, 0)
    text = _describe_token_expiry(_token_with_exp(expiry))
    assert "DURING market hours" not in text
    assert "covers that" in text


def test_weekend_expiry_carries_no_session_message():
    expiry = _upcoming_weekday_at(11, 0, weekday=6)  # next Sunday, mid-day
    text = _describe_token_expiry(_token_with_exp(expiry))
    assert text.startswith("Token expires ")
    assert "\n" not in text


def test_non_jwt_token_degrades_to_an_unknown_validity_note():
    assert "unknown" in _describe_token_expiry("not-a-jwt")


def test_yesterdays_token_supplies_the_client_code(monkeypatch):
    """Tokens last about a day, so this script runs every morning.

    With DHAN_CLIENT_CODE blank, the old token is the only place that still holds
    the client code. It has expired by then, but its text can still be read.
    """

    class _StopHere(Exception):
        """Ends main() before it would contact DhanHQ."""

    logins: list[str] = []

    def _fake_login(client_code: str) -> None:
        logins.append(client_code)
        raise _StopHere

    monkeypatch.setenv("DHAN_CLIENT_CODE", "")
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", _token_with({"dhanClientId": "1100000001", "exp": 1}))
    monkeypatch.setenv("DHAN_API_KEY", "app-id")
    monkeypatch.setenv("DHAN_API_SECRET", "app-secret")
    monkeypatch.setattr(dhan_token_setup, "_load_env", dict)  # Never read the real .env.
    monkeypatch.setattr(dhan_token_setup, "protect_process_output", lambda: None)
    monkeypatch.setattr(dhan_token_setup, "DhanLogin", _fake_login)

    with pytest.raises(_StopHere):
        dhan_token_setup.main()

    assert logins == ["1100000001"]


def test_a_configured_client_code_wins_over_the_old_token(monkeypatch):
    """The setting stays an override, for example after switching accounts."""
    monkeypatch.setenv("DHAN_CLIENT_CODE", '"1100000002"')  # Quotes are tolerated, as before.
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", _token_with({"dhanClientId": "1100000001"}))

    assert dhan_token_setup._client_code() == "1100000002"


@pytest.mark.parametrize("old_token", ["", "not-a-jwt"])
def test_the_first_token_still_needs_the_setting(monkeypatch, capsys, old_token):
    """Without a readable old token there is nothing to derive it from, so say so clearly."""
    monkeypatch.delenv("DHAN_CLIENT_CODE", raising=False)
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", old_token)

    with pytest.raises(SystemExit):
        dhan_token_setup._client_code()

    assert "DHAN_CLIENT_CODE is empty" in capsys.readouterr().out
