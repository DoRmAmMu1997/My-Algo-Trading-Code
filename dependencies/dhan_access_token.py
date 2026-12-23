"""Read public claims from a Dhan access token without treating them as trusted."""

from __future__ import annotations

import base64
import json
from typing import Any


def decode_jwt_payload(access_token: str) -> dict[str, Any] | None:
    """Return a JWT payload when the token is well-formed, otherwise ``None``.

    The payload is not signature-verified. Callers may use its claims to fill
    in configuration or display expiry, but Dhan's authenticated API remains
    responsible for deciding whether the token is valid.
    """
    try:
        segments = access_token.split(".")
        if len(segments) != 3 or not segments[1]:
            return None
        padded = segments[1] + "=" * (-len(segments[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def resolve_dhan_client_code(access_token: str, configured: str = "") -> str:
    """Use the configured client code, or derive it from the token's claim."""
    configured = configured.strip()
    if configured:
        return configured

    payload = decode_jwt_payload(access_token)
    client_code = payload.get("dhanClientId") if payload else None
    if isinstance(client_code, (str, int)) and not isinstance(client_code, bool):
        return str(client_code).strip()
    return ""
