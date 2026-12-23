"""Tests for reading Dhan's public access-token claims."""

from __future__ import annotations

import base64
import json

from dependencies.dhan_access_token import decode_jwt_payload, resolve_dhan_client_code
from dependencies.secret_redaction import REDACTED, redact_text


def _token(payload: object) -> str:
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"header.{encoded}.signature"


def test_client_code_is_derived_from_jwt_claim_when_not_configured() -> None:
    token = _token({"dhanClientId": "1100000000", "exp": 1_900_000_000})

    assert resolve_dhan_client_code(token) == "1100000000"


def test_configured_client_code_remains_an_override() -> None:
    token = _token({"dhanClientId": "1100000000"})

    assert resolve_dhan_client_code(token, "1100000001") == "1100000001"


def test_missing_or_malformed_client_claim_resolves_to_empty() -> None:
    assert resolve_dhan_client_code("not-a-jwt") == ""
    assert resolve_dhan_client_code(_token({"sub": "account"})) == ""


def test_payload_decode_rejects_non_object_payloads() -> None:
    assert decode_jwt_payload(_token(["not", "a", "claim", "object"])) is None


def test_a_derived_client_code_is_hidden_from_logs_like_a_configured_one() -> None:
    """The redaction guard reads the environment, and a derived value is never there."""
    token = _token({"dhanClientId": "1100000000"})

    assert redact_text("user 1100000000 not subscribed") == "user 1100000000 not subscribed"
    resolve_dhan_client_code(token)

    assert redact_text("user 1100000000 not subscribed") == f"user {REDACTED} not subscribed"
