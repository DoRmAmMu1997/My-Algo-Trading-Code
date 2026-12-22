"""Shared fail-safe redaction for broker, OAuth, and notifier diagnostics.

Broker replies, login errors, and Telegram failures are exactly the payloads
an operator most wants to see in a log -- and exactly the payloads most likely
to carry a session token, password, TOTP, or personal identifier.  This module
gives every diagnostic call site one shared way to strip those values before
they can reach a log file or an alert.

Which helper to use when
------------------------
- ``protect_process_output`` : call this ONCE when a program starts.  It guards
  all logging and the console report Python prints when a program crashes.
- ``register_secrets`` / ``register_payload_secrets`` : a login just produced a
  NEW secret (a session token).  Registering it makes every helper here remove
  it from then on.
- ``redact_text``    : you have ONE string (an exception message, a response
  body, a URL) and want a safe copy of it.
- ``redact_payload`` : you have a STRUCTURE (the dict/list a broker returned)
  and want a safe deep copy -- sensitive KEYS are blanked wholesale, and every
  string VALUE inside is additionally run through ``redact_text``.
- ``redact_free_text`` : you have an alert or a journal row, where words such as
  "session" are ordinary language.  Only values that are certainly credentials
  are removed; nothing is judged by its name.
- ``RedactingFilter`` / ``install_redaction_filter`` : the logging guard on its
  own, for one logger.

How a secret is recognised
--------------------------
1. By VALUE: it is in ``.env`` or was registered at login.  This is the reliable
   way, and it also finds the value when it is written differently (url-encoded,
   inside JSON, ...).
2. By SHAPE: some tokens are recognisable on sight, such as a JWT (``eyJ...``).
3. By NAME: something like ``password=...`` stands in front of it.

Redaction here deliberately prefers false positives (blanking something
harmless) over false negatives (leaking a credential): a blanked field costs a
little debugging convenience, a leaked token is a live-money security problem.
The one exception is a short all-digit value such as a 4-6 digit MPIN or OTP.  It
is removed only by NAME, because removing it by value would also blank matching
prices, quantities and contract numbers.  A plain status word is kept as well:
"session: expired" is the broker's explanation, not a credential.
"""

from __future__ import annotations

import contextlib
import html
import json
import logging
import os
import re
import sys
import threading
import traceback
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache
from typing import Any

# Standalone scripts can load this file as plain ``secret_redaction`` while the
# runner loads it as ``dependencies.secret_redaction``.  Point both names at this
# one module: a second copy would have its own, empty list of registered secrets.
# (broker_contract.py does the same, for the same reason.)
sys.modules.setdefault("secret_redaction", sys.modules[__name__])
sys.modules.setdefault("dependencies.secret_redaction", sys.modules[__name__])

REDACTED = "<redacted>"

# ---------------------------------------------------------------------------
# Recognising a secret by the NAME in front of it
# ---------------------------------------------------------------------------
# Substrings that mark a dict KEY as sensitive.  Matching is by substring on a
# normalized (lowercased, punctuation-stripped) key, so "jKey", "JKey" and
# "j-key" all hit "jkey", and "accessToken"/"access_token" both hit "token".
# The cost of that looseness is occasional over-redaction (e.g. a key named
# "companyName" contains "pan") -- accepted on purpose, see the module note.
_SENSITIVE_PARTS = (
    "token", "jkey", "password", "passwd", "mpin", "totp", "secret",
    "appkey", "app_key", "api_key", "apikey", "authorization", "cookie",
    "session", "pan", "dob", "birth", "client_id", "clientid",
)

# Names that are too short or too common to match as a substring: "ucc" (Kotak's
# client code) sits inside "success", and "uid" inside "guide".  They count only
# as a complete word, where words are separated by punctuation or a capital
# letter ("mobileNumber", "SHOONYA_USERID").
_WHOLE_WORD_NAMES = (
    r"otp|pwd|sid|ucc|uid|actid|imei|mobile|client[_-]?code|chat[_-]?id|user[_-]?id|user[_-]?name|"
    # "cosnsumer" is a typo in Kotak's setting name that the adapter still accepts.
    r"vendor[_-]?code|(?:consumer|cosnsumer)[_-]?key|private[_-]?key|factor2|two[_-]?fa|checksum|"
    r"(?:request|auth|access)[_-]?code"
)
_WHOLE_WORD_KEY_RE = re.compile(rf"(?:^|_)(?:{_WHOLE_WORD_NAMES})(?:_|$)")

# What can stand between a name and its value: an optional closing quote, then
# ':' or '=', then optionally an opening bracket.  `%22`, `%3A` and `%3D` are the
# url-encoded forms of `"`, `:` and `=`; `\"` is a quote inside nested JSON.
_BETWEEN = r"(?:\\?[\"']|%22)?\s*(?:[:=]|%3[ad])\s*[\[({]*"
# The value itself.  A quoted value runs to its closing quote, so one containing
# a space or a comma is removed completely; an unquoted one stops at a separator.
_VALUE = (
    r"(?:"
    r"(?<=[\[({])[^\])}\r\n]+"        # everything inside brackets: ['a', 'b']
    r"|"
    r"\\\"(?:(?!\\\").)+\\\""        # \"value\"  (JSON inside JSON)
    r"|b?\"(?:[^\"\\\r\n]|\\.)+\""   # "value"    (b"value" for bytes)
    r"|b?'(?:[^'\\\r\n]|\\.)+'"      # 'value'
    r"|%22(?:(?!%22)\S)+%22"         # %22value%22
    r"|[\"']?[^\s,;&}\"']+"          # value
    r")"
)

# Credential ASSIGNMENTS embedded in free text.  Matches shapes such as
#   token=abc123        "password": "hunter2"      jKey='SESSIONKEY'
# i.e. a known credential word, then ':' or '=' (optionally quoted), then the
# value itself.  Group 1 keeps the name and separator and group 2, the value, is
# replaced -- so the log still shows WHICH field was present, just never what it
# contained.  The optional ending covers "tokenId", "session_id" and "secretKey",
# but not "token_count" or "SessionPnL", which hold no credential.
#
# One kind of value is kept: a status word standing on its own.  "Session: Expired"
# and "mobile: not registered" explain why a broker refused, and blanking the word
# would leave the operator without the reason.  "not-a-word-123" is still removed.
_STATUS_WORDS = (
    r"(?!(?:\\?[\"'])?(?:expired|invalid|incorrect|wrong|missing|required|unknown|rejected|failed|blocked|"
    r"disabled|inactive|empty|blank|not|none|null|true|false)(?:[\s.,;:!)\]}\"'\\]|$))"
)
_ASSIGNMENT_RE = re.compile(
    r"((?:"
    r"(?:token|jkey|password|passwd|mpin|totp|secret|app[_-]?key|api[_-]?key|session|pan|dob|client[_-]?id)"
    r"(?:[_-]?(?:id|key|value|code))?"
    # A plural counts only in front of a list: "tokens=['a']", but not "max_tokens=4096".
    r"(?:s(?=(?:\\?[\"'])?\s*[:=]\s*[\[({]))?"
    # A whole word: no letter or digit right before it, unless that is a url-encoded quote
    # or the word starts with a capital after a small letter ("loginOtp").
    rf"|(?:(?<![a-z0-9])|(?<=%22)|(?-i:(?<=[a-z0-9])(?=[A-Z])))(?:{_WHOLE_WORD_NAMES})(?:[_-]?(?:no|number))?"
    rf"){_BETWEEN}){_STATUS_WORDS}({_VALUE})",
    re.IGNORECASE,
)
# The Authorization header holds a scheme word and THEN the credential
# ("Bearer eyJ..."), so the scheme must not be mistaken for the whole value.
_AUTHORIZATION_RE = re.compile(
    rf"(authorization{_BETWEEN})((?:(?:bearer|basic|digest|token|enctoken)\s+)?{_VALUE})", re.IGNORECASE
)
# One Cookie header holds many name=value pairs; all of them go, to the line's end.
_COOKIE_RE = re.compile(rf"(cookies?{_BETWEEN})([^\r\n]+)", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Recognising a secret by its SHAPE
# ---------------------------------------------------------------------------
# Telegram bakes the bot token INTO the request URL
# (https://api.telegram.org/bot<token>/sendMessage), so an HTTP exception's
# text leaks it verbatim.  Replace everything between "/bot" and the next "/".
_TELEGRAM_URL_RE = re.compile(r"(?i)(api\.telegram\.org/bot)[^/\s]+")
# Each entry is (pattern, replacement); `\1` puts back the harmless first part.
_SHAPE_RULES = (
    (_TELEGRAM_URL_RE, rf"\1{REDACTED}"),
    # "Bearer <token>" without the header name in front of it.
    (re.compile(r"(?i)\b((?:bearer|enctoken)\s+)[\w.~+/=:-]{8,}"), rf"\1{REDACTED}"),
    # Login details inside an address: https://user:password@host
    (re.compile(r"(://[^/\s:@]+:)[^/\s@]+(?=@)"), rf"\1{REDACTED}"),
    # The one-time code a login page adds when it redirects back (Flattrade).
    # Only inside an address: "error code=403" is not a secret.
    (re.compile(r"(?i)([?&]code=)[^&\s\"'#]+"), rf"\1{REDACTED}"),
    (
        re.compile(
            r"\beyJ[\w-]{16,}(?:\.[\w-]+){0,2}"  # JWT, the format of Dhan's access token
            r"|\bsk-[\w-]{16,}"                  # Claude / OpenAI API key
            r"|\bya29\.[\w.-]{10,}"              # Google access token (Sheets)
            r"|\bgh[opsur]_\w{20,}"              # GitHub token
            r"|\b\d{6,12}:[\w-]{30,}"            # Telegram bot token
        ),
        REDACTED,
    ),
)

# ---------------------------------------------------------------------------
# Recognising a secret by its VALUE
# ---------------------------------------------------------------------------
# Secrets every helper removes, wherever it is called from.  `.env` fills this at
# start-up and each broker login adds the session token it was given.  The list
# lives in memory only.  Readers use the tuple, which is replaced in one step, so
# they never need the lock.
_registry_lock = threading.Lock()
_registered: set[str] = set()
_registered_spellings: tuple[str, ...] = ()


def _sensitive_key(key: object) -> bool:
    """Return whether a mapping key names credential/identity material."""
    text = str(key)
    normalized = re.sub(r"[^a-z0-9_]", "", text.lower())
    if any(part in normalized for part in _SENSITIVE_PARTS):
        return True
    # "mobileNumber" -> "mobile_number", so whole words can be compared.
    words = re.sub(r"[^a-z0-9]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text).lower())
    return _WHOLE_WORD_KEY_RE.search(words) is not None


def _worth_matching(text: str, min_length: int = 8) -> bool:
    """Decide whether removing every copy of ``text`` is safe for the rest of a log.

    Long values are.  A shorter one, from five characters, is safe only when it
    mixes letters with digits or symbols ("Ab@1234", or a client code such as
    "AB1C2"): that cannot be a price, a quantity or an ordinary word.
    """
    if len(text) >= max(1, int(min_length)):
        return True
    has_letter = any(char.isalpha() for char in text)
    return len(text) >= 5 and has_letter and not text.isalpha()


@lru_cache(maxsize=512)
def _spellings(secret: str) -> tuple[str, ...]:
    """Return ``secret`` as it looks in plain text, URLs, JSON, HTML and Python output.

    A password such as ``p@ss word`` is sent as ``p%40ss+word``.  Searching only
    for the original would miss it in an error that quotes the request.

    ``errors="replace"`` matters: a value that is not valid text, such as half of an
    emoji typed at a Windows prompt, must not raise here and stop a broker login.
    """
    return tuple({
        secret,
        urllib.parse.quote(secret, safe="", errors="replace"),
        urllib.parse.quote_plus(secret, errors="replace"),
        json.dumps(secret)[1:-1],
        json.dumps(secret, ensure_ascii=False)[1:-1],
        repr(secret)[1:-1],
        repr(secret.encode("utf-8", "replace"))[2:-1],
        html.escape(secret),
    })


def _longest_first(secrets: Iterable[str]) -> tuple[str, ...]:
    """Expand secrets to all their spellings, longest first.

    The order matters: if a short secret is part of a longer one, replacing the
    short one first would leave the rest of the long one readable.
    """
    return tuple(sorted({form for secret in secrets for form in _spellings(secret)}, key=len, reverse=True))


def register_secrets(values: Iterable[object]) -> None:
    """Remember credentials that every helper in this module must remove from now on.

    Call it as soon as a login returns a session token, or the operator types a
    password: such values are not in ``.env``, so nothing else can know them.
    Blank values are ignored, and so are short numbers such as an OTP (see the
    module note).
    """
    global _registered_spellings

    new = {text for value in values if value is not None and _worth_matching(text := str(value).strip())}
    with _registry_lock:
        if not new <= _registered:
            # Work the spellings out first.  If that ever failed, the list would stay
            # as it was instead of breaking every registration after this one.
            spellings = _longest_first(_registered | new)
            _registered.update(new)
            _registered_spellings = spellings


def register_payload_secrets(payload: object) -> None:
    """Register every sensitive field of a login reply, however deeply it is nested.

    Brokers name and nest their session fields differently.  Going by the field
    name means an adapter does not have to list them one by one.
    """
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if isinstance(value, str) and _sensitive_key(key):
                register_secrets([value])
            else:
                register_payload_secrets(value)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            register_payload_secrets(item)


def _as_text(value: object) -> str:
    """Turn a value into text; bytes are decoded, so their content can be searched."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    return str(value)


def _remove_certain_secrets(value: object, secrets: Iterable[str] = ()) -> str:
    """Remove what is a credential beyond doubt: known values and known token shapes."""
    text = _as_text(value)
    extra = {str(item) for item in secrets if str(item)}
    known = _longest_first(_registered | extra) if extra else _registered_spellings
    for spelling in known:
        text = text.replace(spelling, REDACTED)
    for pattern, replacement in _SHAPE_RULES:
        text = pattern.sub(replacement, text)
    return text


def _blank_value(match: re.Match[str]) -> str:
    """Keep the name and the quotes of a ``name=value`` match, and blank the value."""
    name, value = match.group(1), match.group(2)
    for quote in ('\\"', '"', "'", "%22"):
        if value.startswith(quote):
            closing = quote if value.endswith(quote) and len(value) > len(quote) else ""
            return f"{name}{quote}{REDACTED}{closing}"
    return f"{name}{REDACTED}"


def redact_text(value: object, secrets: Iterable[str] = ()) -> str:
    """Return a log-safe string: known secrets, URL tokens, and assignments gone.

    ``secrets`` are the exact values THIS call site already holds (the
    password it sent, the token it used).  They are removed together with every
    registered secret, longest value first, so a secret that happens to contain a
    shorter secret cannot leave a recognizable fragment behind.  The shape and
    ``name=value`` passes then catch credentials the caller did not know were
    embedded in the text.
    """
    text = _remove_certain_secrets(value, secrets)
    text = _AUTHORIZATION_RE.sub(_blank_value, text)
    text = _COOKIE_RE.sub(_blank_value, text)
    return _ASSIGNMENT_RE.sub(_blank_value, text)


# Variables the operating system sets, whose names only look like a login field.
# USERNAME is the Windows account and PWD the current folder ("print working
# directory").  Blanking either would damage every file path in the log.
_SYSTEM_VARIABLES = frozenset({"USERNAME", "PWD"})


def environment_secrets(
    environ: Mapping[str, str],
    *,
    min_length: int = 8,
) -> tuple[str, ...]:
    """Collect the credential VALUES currently set in the environment.

    Intended for :func:`protect_process_output`, so the runner's log guard
    knows every real secret without a hand-maintained list that a newly added
    broker would silently fall off.  Selection is by KEY name using the same
    ``_sensitive_key`` rule the payload redactor uses, so `DHAN_ACCESS_TOKEN`,
    `TELEGRAM_BOT_TOKEN`, `SHOONYA_TOTP_SECRET` and friends are all picked up
    automatically.

    ``min_length`` exists to keep logs readable and is a genuine safety
    trade-off: a 4-digit MPIN would otherwise blank every matching digit
    sequence in the file, including strike prices and quantities, which makes
    the log useless and can itself hide a problem.  Short numbers are therefore
    left to the assignment-pattern pass in :func:`redact_text`, which still
    catches them when they appear as ``mpin=1234``.  A shorter value that mixes
    letters with digits or symbols is included anyway; see ``_worth_matching``.
    """
    secrets: set[str] = set()
    for key, value in environ.items():
        if key.upper() in _SYSTEM_VARIABLES or not _sensitive_key(key):
            continue
        text = str(value).strip()
        if text and _worth_matching(text, min_length):
            secrets.add(text)
    return tuple(sorted(secrets, key=len, reverse=True))


def _walk(value: Any, clean: Callable[[object], str], *, blank_keys: bool) -> Any:
    """Copy a nested structure, passing every piece of text in it through ``clean``.

    Values without a secret keep their type, so a number stays usable for ``%d``.
    A value that does contain one becomes the redacted STRING, because the only
    use of a redacted copy is to be read.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, Mapping):
        return {
            (clean(key) if isinstance(key, str) else key): (
                REDACTED if blank_keys and _sensitive_key(key) else _walk(item, clean, blank_keys=blank_keys)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_walk(item, clean, blank_keys=blank_keys) for item in value]
        for kind in (tuple, set, frozenset):
            if isinstance(value, kind):
                return kind(items)
        return items
    if isinstance(value, (bytes, bytearray, BaseException)):
        # An exception passed as a LAZY log argument (`log.warning("...: %s",
        # exc)`) is the most common way this codebase surfaces failures, and
        # its text is exactly where a credential-bearing URL shows up.
        return clean(value)
    # Anything else: a number, a date, or an object of some class.  Python shows an
    # object either as str() or as repr(), and either could contain the secret.
    try:
        for text in (str(value), repr(value)):
            safe = clean(text)
            if safe != text:
                return safe
    except Exception:  # noqa: BLE001 - an object that cannot be shown cannot be checked
        return f"<unprintable {type(value).__name__}>"
    return value


def redact_payload(value: Any, secrets: Iterable[str] = ()) -> Any:
    """Recursively return a log-safe copy without mutating the broker response.

    Dictionaries get key-based blanking (a key like ``jKey`` loses its whole
    value regardless of what that value looks like); every nested string also
    goes through :func:`redact_text`.  Other values (numbers, dates, objects) pass
    through untouched unless their text contains a secret.  The original object
    is never modified -- the caller may still need the real values to trade.
    """
    held = tuple(secrets)  # May be a generator, and it is needed once per string.
    return _walk(value, lambda item: redact_text(item, held), blank_keys=True)


def redact_free_text(value: Any) -> Any:
    """Return a copy of an alert or journal row without any certain credential.

    Unlike :func:`redact_payload` this never judges by NAME.  In a trade alert
    ``session`` is an ordinary key, and "first trade of session: flat" is an
    ordinary sentence; guessing there would damage real records.
    """
    return _walk(value, _remove_certain_secrets, blank_keys=False)


class RedactingFilter(logging.Filter):
    """Last-line log guard, including DEBUG records and exception strings.

    Attached to a logger (or handler), this rewrites each record in place
    BEFORE it is written: the finished message, any attached exception, and
    the optional stack listing.
    """

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        """Remember secrets for this logger only; registered ones are always included."""
        super().__init__()
        self._secrets = tuple(str(secret) for secret in secrets if str(secret))

    def add_secrets(self, secrets: Iterable[str]) -> None:
        """Extend this guard's own list, so installing twice needs no second guard."""
        self._secrets = tuple(dict.fromkeys((*self._secrets, *(str(secret) for secret in secrets if str(secret)))))

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact one record.  Always returns True: a log line is cleaned, never dropped.

        Nothing may escape from here.  This runs inside the trading code's own
        ``log.info(...)`` call, so an error raised here would surface there.
        """
        try:
            self._redact(record)
        except Exception as exc:  # noqa: BLE001 - fail closed: no line rather than a raw one
            record.msg = (
                f"<log record withheld: {type(exc).__name__} while redacting "
                f"{record.module}.py line {record.lineno}>"
            )
            record.args = record.exc_info = record.exc_text = record.stack_info = None
        return True

    def _redact(self, record: logging.LogRecord) -> None:
        """Build the final text first, then clean it.

        The template and its values must be joined BEFORE redaction.  Cleaning
        ``"token=%s"`` on its own would blank the ``%s``; the line would then be
        lost, and Python's error report would print the raw value.  Joining first
        also catches a secret that only appears once an object is written out.
        """
        # Cleaning the arguments first keeps the key-based blanking of dictionaries.
        args = redact_payload(record.args, self._secrets) if record.args else None
        template = str(record.msg)
        try:
            message = template % args if args else template
        except Exception:  # noqa: BLE001 - e.g. too few arguments: show both parts instead
            message = f"{template} | arguments: {args!r}"
        if record.exc_info:
            # Logging would normally format the traceback AFTER all filters have
            # run, bypassing this guard entirely.  Format it NOW, fold it into the
            # message, and clear exc_info/exc_text so the logging machinery has
            # nothing secret-bearing left to append.
            message = f"{message}\n{logging.Formatter().formatException(record.exc_info)}"
        elif record.exc_text:
            message = f"{message}\n{record.exc_text}"
        record.msg = redact_text(message, self._secrets)
        record.args = record.exc_info = record.exc_text = None
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info, self._secrets)


def _guard(target: logging.Filterer, secrets: tuple[str, ...]) -> None:
    """Give a logger or handler one guard, or extend the guard it already has."""
    for existing in target.filters:
        if isinstance(existing, RedactingFilter):
            existing.add_secrets(secrets)
            return
    target.addFilter(RedactingFilter(secrets))


def install_redaction_filter(logger: logging.Logger, secrets: Iterable[str] = ()) -> None:
    """Install the guard on a logger and all of its current handlers.

    The filter goes on the handlers as well because logger-level filters only
    see records CREATED through that logger -- records propagated up from
    child loggers reach the handlers directly.  Handlers added after this call
    are not covered; install the filter after logging setup is complete.  Calling
    it again is safe and covers any handler added in between.
    """
    held = tuple(secrets)
    for target in (logger, *logger.handlers):
        _guard(target, held)


def _write_redacted_crash(heading: str, exc_type: Any, exc: Any, trace: Any) -> None:
    """Print a crash the way Python does, minus the secrets.

    Never raises.  When a crash hook fails, Python prints the ORIGINAL exception
    instead, and that text has not been cleaned.
    """
    if sys.stderr is None:  # A program started without a console has nowhere to print.
        return
    try:
        report = redact_text(heading + "".join(traceback.format_exception(exc_type, exc, trace)))
    except Exception:  # noqa: BLE001 - fail closed: name the error, never its text
        report = f"{heading}{getattr(exc_type, '__name__', 'Exception')} (details withheld)\n"
    try:
        sys.stderr.write(report)
    except Exception:  # noqa: BLE001 - e.g. a console that cannot show every character
        with contextlib.suppress(Exception):  # Or a console that is gone: nothing left to do.
            sys.stderr.write(report.encode("ascii", "backslashreplace").decode("ascii"))


def _redacted_excepthook(exc_type: Any, exc: Any, trace: Any) -> None:
    """Replacement for ``sys.excepthook``: a crash on the main thread."""
    _write_redacted_crash("", exc_type, exc, trace)


def _redacted_thread_excepthook(args: threading.ExceptHookArgs) -> None:
    """Replacement for ``threading.excepthook``: a crash on a worker thread."""
    if args.exc_type is SystemExit:  # Python ignores this one as well: it is a normal exit.
        return
    name = args.thread.name if args.thread else "<unknown>"
    _write_redacted_crash(f"Exception in thread {name}:\n", args.exc_type, args.exc_value, args.exc_traceback)


def _redacted_unraisablehook(args: Any) -> None:
    """Replacement for ``sys.unraisablehook``: an error while Python cleans up an object."""
    _write_redacted_crash(
        f"{args.err_msg or 'Exception ignored in'}:\n", args.exc_type, args.exc_value, args.exc_traceback
    )


def protect_process_output(environ: Mapping[str, str] | None = None) -> None:
    """Guard everything this program writes on its own: all logging, and crash reports.

    Every program in this repository that sets up logging calls this once, right
    AFTER the setup, because only handlers that already exist are covered.
    Calling it again is safe.

    Plain ``print()`` calls are not intercepted.  A script that prints an error or
    a broker reply passes it through :func:`redact_text` itself.

    ``environ`` is the settings to take the secrets from; the default is the
    environment, which includes ``.env`` once that has been loaded.
    """
    register_secrets(environment_secrets(os.environ if environ is None else environ))
    install_redaction_filter(logging.getLogger())
    if logging.lastResort is not None:
        # Python's fallback printer, used while no handler has been set up.
        _guard(logging.lastResort, ())
    # Without these, a crash prints its traceback straight to the console.  Replace
    # only Python's own reporters: a debugger or test runner installs its own.
    if sys.excepthook is sys.__excepthook__:
        sys.excepthook = _redacted_excepthook
    if threading.excepthook is threading.__excepthook__:
        threading.excepthook = _redacted_thread_excepthook
    if sys.unraisablehook is sys.__unraisablehook__:
        sys.unraisablehook = _redacted_unraisablehook
