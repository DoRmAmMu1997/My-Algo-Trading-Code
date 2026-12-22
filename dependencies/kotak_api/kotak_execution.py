"""
Shared Kotak Neo (v3 SDK) order-execution layer for the Multithreading master runner.

============================== Plain-English overview ==========================
This file is the ONE place that talks to the Kotak Neo broker to place real
orders. The strategies decide *what* to trade; this module knows *how* to send
that order to Kotak. When a strategy is in "paper" mode it never touches this
file at all; only "real"/live strategies do.

Glossary for newcomers (the broker world is full of jargon):
- TOTP   : the 6-digit code from an authenticator app (Google Authenticator,
           etc.) that changes every 30 seconds. Part of 2-factor login.
- 2FA    : two-factor authentication. Kotak needs your MPIN *and* a TOTP before
           it will let you trade. "edit_token"/"edit_sid" are the proof that 2FA
           finished; without them every order is rejected.
- MPIN   : the numeric PIN for your Kotak account.
- UCC    : "Unique Client Code" - your account id at the broker.
- lot    : options trade in fixed bundles ("lots"), e.g. 1 NIFTY lot = 75 units.
           quantity = lot_size * number_of_lots.
- MIS / NRML : product types. MIS = intraday (auto square-off same day),
           NRML = carry-forward/overnight.
- pTrdSymbol : Kotak's own name for a contract (e.g. "NIFTY26JUN23950CE"). It is
           DIFFERENT from DhanHQ's name for the same contract, so we must look it
           up in Kotak's "scrip master" file before ordering.
- scrip master : a big list (CSV) of every tradable contract and its details.
- thread / lock : the runner uses many parallel "threads" (one per strategy). A
           "lock" makes sure only one thread talks to Kotak at a time, because the
           Kotak session is not safe to use from two threads at once.
- lazy login : we only log in to Kotak the first time it is actually needed, not
           at import time.
===============================================================================

Design rules (mirrors `Renko Strategy/kotak_client.py`):
- This file owns ONLY order-side concerns. No strategy logic, no symbol
  resolution, no market-data logic. The master runner still resolves every
  contract from DhanHQ and passes the Dhan `trading_symbol` straight through
  as the Kotak order symbol (the pattern already used by the live Renko
  execution script).

Why a dedicated module (instead of importing the Renko v1 wrapper):
- The official SDK now used is Kotak's v3 client: the PyPI package `kotakneoapi`,
  which is imported as `neo_api_client` (the same import name the v2 client
  used; v2 came from a GitHub repository that GitHub disabled on 2026-11-05).
  A "Kotak Neo API/" folder above this file is still put on `sys.path` when one
  exists, so a downloaded copy also resolves without a pip install.
- 24 strategy workers run as threads sharing ONE process. This wrapper holds a
  single authenticated session behind a lock, logs in lazily on the first real
  order, and is therefore safe to call from any worker thread.

How the master file uses this module:
1. `from dependencies.kotak_execution import kotak_execution_client` (guarded by
   try/except ImportError so pure-paper runs work even without the SDK folder).
2. Workers call `kotak_execution_client.place_market_order(...)` on a real
   entry/exit leg. Login happens automatically on the first such call.
3. `logout()` is called during graceful shutdown.

NOTE: the v3 SDK accepts ONLY Kotak's exact codes (B/S, MKT, MIS/NRML, nse_fo)
and rejects the friendly aliases v2 used to translate, so the BUY/SELL->B/S,
MARKET->MKT, INTRADAY->MIS maps below must keep producing exactly those codes.
The calls this file makes are valid on v2 as well: the two place_order
arguments v3 removed (market_protection, pf) were only ever passed at v2's own
default values.
"""

import io
import logging
import math
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from getpass import getpass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# Make the broker-neutral contract importable when this helper is loaded by the
# master and when the sibling diagnostic executes it as a standalone script.
#
# The REPO ROOT has to go on the path too, not just ``dependencies``: the
# redaction helpers below are imported as ``dependencies.secret_redaction``,
# which needs the package's PARENT directory.  The master already has it because
# it is launched from the repo root, but ``python <script>`` puts the SCRIPT's
# directory on ``sys.path[0]`` and never the working directory -- so the sibling
# diagnostic (directly or via ``algo.py diagnose``) used to die on import with
# "No module named 'dependencies'".
_DEPENDENCIES_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _DEPENDENCIES_DIR.parent
for _import_root in (_REPO_ROOT, _DEPENDENCIES_DIR):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from broker_contract import (  # noqa: E402
    TERMINAL_BROKER_STATES,
    BrokerQueryResult,
    OpenOrder,
    OpenPosition,
    OrderResult,
    OrderStatus,
    exact_int,
    normalize_order_result,
)

# This module and its tests refer to the helper by its historical private name,
# so keep that binding rather than editing 8-9 call sites and the suites that
# read `<module>._exact_int`. The implementation now lives in broker_contract.
_exact_int = exact_int

from dependencies.secret_redaction import (  # noqa: E402
    redact_payload,
    redact_text,
    register_payload_secrets,
    register_secrets,
)

# --- Make the downloaded "Kotak Neo API" SDK importable (if vendored) ---------
# The SDK may live in a "Kotak Neo API" folder somewhere above this file, but the
# depth differs by repo layout (e.g. <repo>/dependencies/ vs
# <repo>/Multithreading/dependencies/). Rather than hardcode a parents[] index
# (which is wrong in one layout or the other), walk UP the directory tree and use
# the first "Kotak Neo API" folder found. If none exists - the SDK was pip
# installed instead - we skip this and rely on the plain `import neo_api_client`.
for _ancestor in Path(__file__).resolve().parents:
    _sdk_dir = _ancestor / "Kotak Neo API"
    if _sdk_dir.exists():
        if str(_sdk_dir) not in sys.path:
            sys.path.insert(0, str(_sdk_dir))
        break

# Defensively load the runner's .env so credentials are available even when this
# module is imported/used outside the master file (e.g. in unit tests). The
# master file also loads this same .env with override=False, so this is a no-op
# in the normal run.
try:
    from dotenv import load_dotenv

    # .env lives one level up in dependencies/ (this file is in dependencies/kotak_api/).
    load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env", override=False)
except Exception:
    pass

# The v3 SDK sets up its OWN logging the moment it is imported: a JSON console
# handler on stdout plus a rotating file at ./logs/neo-api-client.log (relative
# to whatever directory the runner was started from), both on a logger that does
# NOT propagate.  Nothing it writes therefore passes through this repo's
# redaction filter, and at its default WARNING level it logs every failed
# request WITH its body -- a rejected login would print the mobile number and
# UCC in clear, and all but the middle of the MPIN and TOTP.  Its rotated files
# (``.log.<date>``) also fall outside the ``*.log`` gitignore.  So both outputs
# are switched off BEFORE the import; every failure is still reported, scrubbed,
# through this adapter's own logger.  ``setdefault`` keeps an explicit operator
# choice: set either variable (in the environment or .env, which is loaded just
# above) to turn the SDK's own log back on.  v2 ignores both variables.
os.environ.setdefault("NEO_LOG_LEVEL", "NOLOG")
os.environ.setdefault("NEO_LOG_FILE_ENABLED", "false")

from neo_api_client import NeoAPI  # noqa: E402  (PyPI ``kotakneoapi``)

# Route status/errors through the logging system so they land in the master
# runner's log file/handlers (with timestamps + levels), not just stdout.
log = logging.getLogger(__name__)


# Kotak's API expects short codes, not friendly words. These three dicts
# translate the readable values our code uses (left) into the exact codes Kotak
# wants (right). Example: we say "BUY", Kotak wants "B".
_ORDER_TYPE_MAP = {"MARKET": "MKT", "LIMIT": "L", "SL": "SL", "SL-M": "SL-M"}
_PRODUCT_MAP = {"INTRADAY": "MIS", "NORMAL": "NRML"}
_SIDE_MAP = {"BUY": "B", "SELL": "S"}

# Fill confirmation: Kotak's place_order only ACKNOWLEDGES that the request was
# accepted - the broker can still reject it or leave it unfilled. After an ack we
# poll order_history until the order reaches a terminal state. Market orders
# normally fill in well under a second; we wait a few seconds then give up.
_FILL_TIMEOUT_SECONDS = 8.0
_FILL_POLL_INTERVAL = 0.5
_BROKER_DEADLINE_SECONDS = 10.0

# The scrip master is a multi-megabyte bulk CSV fetched once, not an order, so
# it gets its own (longer) budget.  Holding it to the ORDER deadline was a
# category error: ten seconds is chosen so a live order can never go stale in
# flight, and a catalogue download simply is not that kind of call -- on a
# slower link it was timing out and disabling live trading for the session.
#
# ``_BROKER_DEADLINE_SECONDS`` deliberately stays at exactly 10s: every order
# path still uses it, and a test pins that value.  The startup preload keeps
# this download off the order path in practice; the lazy fallback inside
# ``resolve_option_symbol`` runs before the order-submission gate, so a slow
# catalogue delays symbol resolution rather than an in-flight order.
_SCRIP_MASTER_TIMEOUT_SECONDS = 60.0
# Stream the CSV rather than reading it in one go, and report progress every few
# seconds.  Two fixed guesses (10s, then 20s) both expired with no way to tell
# whether the transfer was slow-but-moving or stalled outright; byte counts in
# the log answer that directly the next time it happens.
_SCRIP_MASTER_CHUNK_BYTES = 1 << 20
_SCRIP_MASTER_PROGRESS_SECONDS = 5.0


class _SdkDeadlineExceeded(TimeoutError):
    """Raised when a Kotak SDK call outlives the fixed broker deadline."""


def _response_rows(response: Any) -> list[Any] | None:
    """Extract the common Kotak list shapes without treating errors as empty."""

    if not isinstance(response, dict):
        return response if isinstance(response, list) else None

    def _is_error_envelope(value: Any) -> bool:
        if not isinstance(value, dict):
            return False
        state = str(
            value.get("stat")
            or value.get("State")
            or value.get("state")
            or value.get("status")
            or ""
        ).strip().lower()
        if state in {"not_ok", "notok", "rejected", "failed", "failure", "error"}:
            return True
        return bool(value.get("Error") or value.get("Error Message") or value.get("error"))

    if _is_error_envelope(response):
        return None
    data = response.get("data")
    if isinstance(data, list):
        return data
    if _is_error_envelope(data):
        return None
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    return None


# Kotak's empty-book reply, captured live on 2026-07-23 from BOTH the order and
# position books before the day's first order:
#
#   {'stCode': 5203, 'errMsg': 'No Data', 'desc': 'data not found',
#    'stat': 'Not_Ok'}
#
# It arrives with stat=Not_Ok, so the generic error-envelope check treats it as a
# failed query -- which is why a brand-new trading day (both books legitimately
# empty) blocked live trading at startup until the first order existed.
_KOTAK_NO_DATA_CODE = 5203


def _is_kotak_no_data_envelope(value: Any) -> bool:
    """Recognize ONLY Kotak's exact, determinate empty-book response.

    Every field is matched exactly, and the message comparison is equality
    rather than a substring test.  That strictness is the whole point: this
    repo already learned with Shoonya that a session failure can *contain* the
    words "no data" (``"No data because session expired"``), and accepting that
    as an empty book would report a flat account and enable live trading
    against exposure nobody can see.

    A genuine session problem also looks different earlier in the call: the SDK
    gates ``order_report``/``positions`` on ``edit_token``/``edit_sid`` and
    returns ``{"Error Message": "Complete the 2fa process..."}`` when they are
    missing, so reaching a structured ``stCode`` reply at all means the
    authenticated request was made and the server answered on its merits.
    """

    if not isinstance(value, dict):
        return False
    if _exact_int(value.get("stCode")) != _KOTAK_NO_DATA_CODE:
        return False
    state = str(value.get("stat") or "").strip().lower().replace("_", "")
    if state not in {"notok", "rejected"}:
        return False
    message = " ".join(
        str(value.get("errMsg") or value.get("emsg") or "").strip().lower().split()
    )
    description = " ".join(str(value.get("desc") or "").strip().lower().split())
    return message == "no data" and description == "data not found"


def _kotak_net_quantity(row: dict[str, Any]) -> int | None:
    """Return one position row's net size, or ``None`` when it cannot be read.

    Kotak's position book carries NO net-quantity field.  It reports the four
    component quantities and leaves the arithmetic to the caller::

        net = (cfBuyQty + flBuyQty) - (cfSellQty + flSellQty)

    ``cf*`` are carry-forward (overnight) legs and ``fl*`` are the day's filled
    legs.  A BUY 65 / SELL 65 round trip therefore appears as ``flBuyQty 65``
    and ``flSellQty 65`` -- net zero, i.e. flat.

    Reading a missing ``netQty`` as "unparseable" is what made the startup audit
    fail on 2026-07-22: a genuinely flat account was reported as indeterminate
    and live trading stayed blocked.

    ``None`` is returned only when the row truly cannot be trusted, because the
    caller turns a number into a flatness claim -- and a wrong "flat" is what
    would let live trading start against real exposure.  So a quantity that is
    PRESENT but unparseable fails closed rather than defaulting to zero.
    """

    # Prefer an explicit net if a future master revision ever supplies one.
    for key in ("netQty", "netqty"):
        if key in row:
            return _exact_int(row.get(key))

    components: dict[str, int] = {}
    for key in ("cfBuyQty", "flBuyQty", "cfSellQty", "flSellQty"):
        if key not in row:
            continue
        value = _exact_int(row.get(key))
        if value is None:
            return None  # Present but unreadable: never guess at exposure.
        components[key] = value
    if not components:
        return None  # No quantity information at all.

    bought = components.get("cfBuyQty", 0) + components.get("flBuyQty", 0)
    sold = components.get("cfSellQty", 0) + components.get("flSellQty", 0)
    return bought - sold


def _indeterminate_book(
    kind: str,
    reason: str,
    *,
    broker_state: str = "UNKNOWN",
) -> BrokerQueryResult[Any]:
    """Log why a reconciliation query failed, then return the typed result.

    ``audit_startup_exposure`` deliberately keeps broker-provided text out of
    its operator alert, so without this the startup log says only
    "indeterminate" and the actual cause has to be reproduced by hand against a
    live session.  The adapter's own logger is already scrubbed by the shared
    redaction filter, so it is the right place to record the detail.
    """

    log.warning("Kotak %s query indeterminate: %s", kind, reason)
    return BrokerQueryResult.indeterminate(reason, broker_state=broker_state)


class KotakExecutionClient:
    """
    One shared "phone line" to Kotak that every live strategy uses.

    Think of an instance of this class as a single logged-in Kotak session that
    the whole program shares. It is:
    - "lazy-login": it only logs in the first time someone actually needs it.
    - "thread-safe": many strategy threads can call it at once; a lock makes sure
      only one of them is talking to Kotak at any moment (the broker session
      cannot be used by two threads simultaneously). Orders are infrequent, so
      this queuing has no real cost.

    The module creates ONE instance at the bottom (`kotak_execution_client`) and
    everything imports and reuses that single object.
    """

    def __init__(self) -> None:
        """Set up an empty, logged-out session; nothing connects until the first login.

        Besides the session this holds the contract list and the symbols already resolved.

        Only one broker call runs at a time, through a one-thread executor with a deadline. A call
        that overruns "poisons" the session: no new order is accepted until the account has been
        reconciled, because the abandoned call may still be placing something.
        """
        # The live Kotak SDK object. Stays None until we successfully log in.
        self.client: NeoAPI | None = None
        # Simple flag so we don't re-login every call once we're authenticated.
        self.is_logged_in = False
        # The "one thread at a time" gate for login + orders + scrip lookups.
        self._lock = threading.RLock()
        # Kotak's SDK calls take no per-call deadline (v3's own HTTP timeout is
        # 30s per phase; v2 had none at all). Every SDK interaction
        # therefore runs through ONE single-worker executor. If a call times out,
        # its thread may still be inside the SDK, but the one-worker queue ensures
        # no later SDK call can overlap it.
        self._sdk_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="KotakBroker",
        )
        # Serialize callers before they reach the executor.  This prevents an
        # entry from sitting in the executor queue behind a call that later
        # times out: poison is recorded before the waiting entry can submit.
        self._sdk_call_lock = threading.Lock()
        self._session_poisoned = False
        self._timed_out_future: Future[Any] | None = None
        self._timed_out_futures: set[Future[Any]] = set()
        # Make the poison check and executor submission one atomic operation.
        # Without this gate, two strategy threads can both see a healthy session,
        # queue two orders, and let the second execute after the first times out.
        self._order_submission_lock = threading.Lock()
        # Cache of resolved Kotak symbols, keyed by
        # (underlying, expiry "DDMMMYYYY", option_type, int_strike). search_scrip
        # downloads the whole NFO scrip-master CSV per call, so caching per
        # contract keeps real trading cheap (one lookup per option per day).
        self._symbol_cache: dict[tuple, str] = {}
        # The full NSE F&O scrip master, downloaded once per process and reused
        # for every symbol lookup (the SDK's search_scrip re-downloads it on
        # EVERY call, which is far too slow for a live multi-strategy runner).
        self._scrip_df: pd.DataFrame | None = None

    @property
    def session_poisoned(self) -> bool:
        """Whether an SDK timeout requires explicit reconciliation/recovery."""

        with self._lock:
            return self._session_poisoned

    def _sdk_call(
        self,
        label: str,
        operation,
        *,
        block_when_poisoned: bool = False,
        deadline_seconds: float | None = None,
    ) -> Any:
        """Run one SDK operation serially under a total wall-clock deadline.

        Args:
            label: Operation name used in deadline messages.
            operation: Zero-argument callable performing the SDK request.
            block_when_poisoned: Refuse to start when the session is poisoned.
            deadline_seconds: Override the default budget.  Only the bulk
                scrip-master download uses this; every ORDER path keeps the
                fixed ten-second deadline, so a live order can never go stale
                in flight.
        """

        budget = (
            _BROKER_DEADLINE_SECONDS if deadline_seconds is None else deadline_seconds
        )
        started = time.monotonic()
        if not self._sdk_call_lock.acquire(timeout=budget):
            raise _SdkDeadlineExceeded(
                f"Kotak {label} exceeded {budget:g}s "
                "waiting for the SDK interaction gate"
            )
        try:
            with self._lock:
                if block_when_poisoned and self._session_poisoned:
                    raise RuntimeError(
                        "Kotak session is poisoned; a new order cannot be submitted "
                        "before explicit reconciliation and recovery."
                    )
            remaining = budget - (time.monotonic() - started)
            if remaining <= 0:
                raise _SdkDeadlineExceeded(
                    f"Kotak {label} exceeded {budget:g}s before SDK submission"
                )
            future = self._sdk_executor.submit(operation)
            try:
                return future.result(timeout=remaining)
            except FutureTimeoutError as exc:
                # ``concurrent.futures.TimeoutError`` aliases built-in TimeoutError.
                # If the SDK callable itself raised one, the future is already done;
                # propagate that broker error without falsely poisoning the executor.
                if future.done():
                    raise
                # A future queued behind another stuck SDK call may still be
                # cancellable. Cancel it so an entry whose caller already received
                # UNKNOWN can never execute later. Running futures cannot be killed;
                # track every one until reconciliation proves all have ended.
                cancelled_before_start = future.cancel()
                with self._lock:
                    self._session_poisoned = True
                    self._timed_out_future = future
                    if not cancelled_before_start:
                        self._timed_out_futures.add(future)
                raise _SdkDeadlineExceeded(
                    f"Kotak {label} exceeded {budget:g}s"
                ) from exc
        finally:
            self._sdk_call_lock.release()

    def recover_after_reconciliation(self) -> bool:
        """Clear timeout poison only after the abandoned SDK call has returned.

        "Poisoned" means an earlier SDK call outlived its 10-second budget and
        was abandoned -- but Python cannot kill a running thread, so that call
        may STILL be executing inside the SDK and may still place/affect an
        order.  MAT-102 can call this hook after it reconciles orders and
        positions.  The method refuses early recovery while any timed-out
        operation is still running, preserving the no-overlap guarantee.
        """

        with self._lock:
            self._timed_out_futures = {
                future for future in self._timed_out_futures if not future.done()
            }
            if self._timed_out_futures:
                return False
            self._session_poisoned = False
            self._timed_out_future = None
            return True

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_mobile(raw: str) -> str:
        """
        Kotak Neo requires the mobile number WITH the country code
        (e.g. "+919876543210"); a bare 10-digit number is rejected with
        "Invalid field 'MobileNumber'". Kotak accounts are India-only, so a
        plain 10-digit number is prefixed with +91. Already-prefixed numbers
        (or anything unexpected) are left untouched.
        """
        # Tidy up: drop spaces/dashes a user might have typed.
        m = str(raw).strip().replace(" ", "").replace("-", "")
        # Blank, or already in "+91..." form -> nothing to do.
        if not m or m.startswith("+"):
            return m
        # Keep only the digits so "(0)90136..." style input still works.
        digits = "".join(ch for ch in m if ch.isdigit())
        if len(digits) == 10:                      # plain local number -> add +91
            return "+91" + digits
        if len(digits) == 12 and digits.startswith("91"):  # "91" prefix, missing the +
            return "+" + digits
        return m  # anything unexpected: leave it as-is rather than guess wrong

    @staticmethod
    def _prompt_totp() -> str:
        """
        Interactively read the current 6-digit TOTP from the authenticator app.

        Returns "" if no input is available (e.g. a non-interactive / headless
        run), which the caller treats as an aborted login -> paper fallback.
        For the live runner this is called once at startup (see main()), never
        from a worker thread mid-session, so it cannot stall trading.
        """
        try:
            return getpass("Enter Kotak Neo TOTP (input hidden): ").strip()
        except (EOFError, OSError):
            return ""

    def _login_locked(self) -> bool:
        """
        Do the actual Kotak login (the multi-step 2FA handshake) and return True
        on success. "_locked" in the name means the caller must already hold
        self._lock (so two threads never try to log in at the same time).

        The flow is: read credentials from .env -> ask the user for a TOTP ->
        send mobile+UCC+TOTP -> send MPIN -> confirm 2FA actually completed.
        """
        try:
            # Credentials come from the .env file. (COSNSUMER_KEY is an old
            # misspelling kept for compatibility; CONSUMER_KEY also works.)
            consumer_key = (
                os.getenv("COSNSUMER_KEY") or os.getenv("CONSUMER_KEY") or ""
            ).strip()
            mobile = self._normalize_mobile(os.getenv("MOBILE") or "")
            mpin = (os.getenv("MPIN") or "").strip()
            ucc = (os.getenv("UCC") or "").strip()

            # Fail early (with a clear message) if any required key is blank.
            missing = []
            if not consumer_key:
                missing.append("COSNSUMER_KEY/CONSUMER_KEY")
            if not mobile:
                missing.append("MOBILE")
            if not mpin:
                missing.append("MPIN")
            if not ucc:
                missing.append("UCC")
            if missing:
                raise ValueError("Missing Kotak env keys: " + ", ".join(missing))

            # The TOTP is entered interactively (no secret stored in .env), so it
            # is read just before use to minimise the 30s expiry window.
            totp = self._prompt_totp()
            if not totp:
                self.is_logged_in = False
                self.client = None
                log.error("Kotak login aborted: no TOTP entered.")
                return False

            # From here on these values must not appear in any log, alert or crash report.
            register_secrets((consumer_key, mobile, mpin, ucc, totp))

            # Step 1: initialise API client. KEYWORDS ONLY: v3 reordered the
            # constructor's positional parameters, so a positional call would
            # silently put "prod" where the consumer key belongs.
            self.client = NeoAPI(
                environment="prod",
                access_token=None,
                neo_fin_key=None,
                consumer_key=consumer_key,
            )
            # Step 2: TOTP login handshake (generates the view token + session id).
            login_resp = self._sdk_call(
                "totp_login",
                lambda: self.client.totp_login(
                    mobile_number=mobile,
                    ucc=ucc,
                    totp=totp,
                ),
            )
            # Both replies carry session tokens that did not exist until now.
            register_payload_secrets(login_resp)
            # Step 3: validate MPIN to generate the trade token (edit_token/edit_sid).
            validate_resp = self._sdk_call(
                "totp_validate",
                lambda: self.client.totp_validate(mpin=mpin),
            )

            register_payload_secrets(validate_resp)

            # CRITICAL: totp_login / totp_validate RETURN error dicts instead of
            # raising, so a failed 2FA otherwise looks successful. Every order and
            # scrip-master call gates on configuration.edit_token + edit_sid
            # ("Complete the 2fa process..."), so verify those are actually set.
            cfg = getattr(self.client, "configuration", None)
            register_secrets((getattr(cfg, "edit_token", None), getattr(cfg, "edit_sid", None)))
            two_fa_complete = bool(
                getattr(cfg, "edit_token", None) and getattr(cfg, "edit_sid", None)
            )
            if not two_fa_complete:
                self.is_logged_in = False
                self.client = None
                secrets = (mobile, ucc, mpin, totp, consumer_key)
                log.error("Kotak login did NOT complete 2FA - orders & scrip lookups will be rejected.")
                log.error("  totp_login    -> %s", redact_payload(login_resp, secrets))
                log.error("  totp_validate -> %s", redact_payload(validate_resp, secrets))
                return False

            # Surface the ORDER-routing fields too, not just edit_token/edit_sid:
            # every order call is sent to ``base_url``, which totp_validate
            # returns for this account's data centre.  (v2 also kept a
            # ``serverId`` here for its streaming socket; v3 has no such field
            # and this REST-only adapter never used it.)
            self.is_logged_in = True
            log.info(
                "Kotak execution client login successful (2FA complete). "
                f"base_url={'set' if getattr(cfg, 'base_url', None) else 'MISSING'}, "
                f"data_center={getattr(cfg, 'data_center', None)!r}"
            )
            return True
        except Exception as exc:
            # Reset state on any failure so a stale half-session never leaks.
            self.is_logged_in = False
            self.client = None
            log.error("Kotak execution client login failed: %s", redact_text(exc))
            return False

    def ensure_logged_in(self) -> bool:
        """
        Make sure we have a live Kotak session, logging in the first time only.

        Call this before any order/lookup. If we're already logged in it returns
        immediately; otherwise it performs the one-time login. Returns True when a
        usable session exists, False if login failed (caller falls back to paper).
        """
        with self._lock:  # only one thread may log in at a time
            if self.is_logged_in and self.client is not None:
                return True  # already authenticated - nothing to do
            return self._login_locked()

    # ------------------------------------------------------------------
    # Symbol resolution (Dhan contract -> Kotak pTrdSymbol)
    # ------------------------------------------------------------------
    def preload_scrip_master(self) -> bool:
        """
        Download + cache the NSE F&O scrip master NOW (e.g. at startup) so the
        first live order doesn't pay the multi-second download mid-session.
        Requires a logged-in session. Returns True if the master is loaded.
        """
        if not self.ensure_logged_in():
            return False
        with self._lock:
            return self._ensure_scrip_master_locked()

    def _ensure_scrip_master_locked(self) -> bool:
        """
        Download Kotak's full NSE F&O contract list ONCE and keep it in memory.

        "_locked" => the caller already holds self._lock. We do this once because
        the list is large; after this, looking up any contract is instant. Returns
        True if the table is ready. (Caller holds _lock.)
        """
        if self._scrip_df is not None:
            return True  # already downloaded earlier in this run
        if self.client is None:
            log.warning("Kotak scrip master unavailable: not logged in yet.")
            return False
        # Step 1: ask Kotak for the download URL of the F&O contract CSV.
        try:
            url = self._sdk_call(
                "scrip_master",
                lambda: self.client.scrip_master(exchange_segment="nse_fo"),
            )
        except Exception as exc:
            log.warning(f"Kotak scrip_master() call failed: {exc}")
            return False
        if not isinstance(url, str) or not url.lower().startswith("http"):
            # On failure the SDK returns an error dict instead of a URL string.
            log.warning(f"Kotak scrip_master() returned no CSV url: {url!r}")
            return False
        # Step 2: download the CSV and load it into a pandas table (DataFrame).
        # Log the URL so a stuck download can be reproduced with curl/a browser
        # outside this process.  It is a plain contract-catalogue path, but it
        # goes through redact_text in case Kotak ever signs it with a token.
        log.info("Kotak scrip master URL: %s", redact_text(url))
        try:
            def download_scrip_master() -> str:
                # Streamed, not response.text, so the log can show HOW FAR the
                # transfer got.  A timeout that reports "0.0 MB after 60s" is a
                # stall; one reporting steady megabytes is simply a slow link,
                # and only the second is fixed by a longer deadline.
                started_download = time.monotonic()
                received = 0
                next_report = _SCRIP_MASTER_PROGRESS_SECONDS
                parts: list[bytes] = []
                with requests.get(
                    url,
                    timeout=_SCRIP_MASTER_TIMEOUT_SECONDS,
                    stream=True,
                ) as response:  # native timeout stays the inactivity cap
                    response.raise_for_status()
                    encoding = response.encoding or "utf-8"
                    for chunk in response.iter_content(
                        chunk_size=_SCRIP_MASTER_CHUNK_BYTES
                    ):
                        parts.append(chunk)
                        received += len(chunk)
                        elapsed = time.monotonic() - started_download
                        if elapsed >= next_report:
                            log.info(
                                "Kotak scrip master: %.1f MB after %.0fs (%.2f MB/s).",
                                received / 1_000_000,
                                elapsed,
                                received / 1_000_000 / max(elapsed, 1e-9),
                            )
                            next_report = elapsed + _SCRIP_MASTER_PROGRESS_SECONDS
                log.info(
                    "Kotak scrip master downloaded %.1f MB in %.1fs.",
                    received / 1_000_000,
                    time.monotonic() - started_download,
                )
                return b"".join(parts).decode(encoding, errors="replace")

            # ``requests`` alone has no total wall-clock deadline for a body
            # that keeps dribbling bytes. Reuse the isolated serial executor so
            # the complete download is capped and poisons the session on timeout.
            csv_text = self._sdk_call(
                "scrip_master_download",
                download_scrip_master,
                deadline_seconds=_SCRIP_MASTER_TIMEOUT_SECONDS,
            )
            df = pd.read_csv(io.StringIO(csv_text))
            df = df.rename(columns=lambda c: c.strip())  # trim stray spaces in headers
            # Kotak stores the expiry as a quirky epoch number. Decode it exactly
            # like the SDK does (seconds since epoch + a ~10-year offset) and turn
            # it into a readable "DDMMMYYYY" string such as "26JUN2025".
            exp = pd.to_datetime(df["pExpiryDate"], unit="s", errors="coerce")
            exp = exp + pd.to_timedelta(315511200, unit="s")
            # Pre-compute a few helper columns so every later lookup is a fast,
            # consistent comparison (uppercased symbol/type, normalized expiry,
            # numeric strike). The leading "_" marks them as our own additions.
            df["_expiry_str"] = exp.dt.strftime("%d%b%Y").str.upper()
            df["_sym_u"] = df["pSymbolName"].astype(str).str.strip().str.upper()
            df["_opt_u"] = df["pOptionType"].astype(str).str.strip().str.upper()
            df["_strike_f"] = pd.to_numeric(df["dStrikePrice;"], errors="coerce")
            self._scrip_df = df
            log.info(f"Kotak NSE F&O scrip master loaded ({len(df)} rows).")
            return True
        except Exception as exc:
            log.warning(f"Kotak scrip master download/parse failed: {exc}")
            return False

    def resolve_option_symbol(
        self,
        underlying: str,
        expiry,
        option_type: str,
        strike: float,
        exchange_segment: str = "nse_fo",
    ) -> str:
        """
        Resolve a Kotak Neo `pTrdSymbol` for an option contract, cached.

        Kotak's place_order expects `trading_symbol` = the `pTrdSymbol` from
        Kotak's own ScripMaster, which differs from DhanHQ's trading symbol. We
        resolve it from the locally-cached scrip master (downloaded once) rather
        than the SDK's search_scrip, which re-downloads the whole CSV per call.

        Returns the Kotak trading symbol, or "" if it could not be resolved
        (caller then falls back to paper for that leg).

        Inputs: underlying e.g. "NIFTY"; expiry as a date object; option_type
        "CE"/"PE"; strike e.g. 23950.
        """
        # Guard against obviously bad inputs before doing any work.
        if expiry is None or strike is None or float(strike) <= 0:
            log.warning(f"Kotak resolve skipped (bad inputs): expiry={expiry!r} strike={strike!r}")
            return ""
        underlying = str(underlying).strip().upper()
        option_type = str(option_type).strip().upper()
        try:
            # Convert the date into the same "DDMMMYYYY" text the scrip master uses.
            expiry_str = expiry.strftime("%d%b%Y").upper()  # e.g. "26JUN2025"
        except Exception:
            log.warning(f"Kotak resolve skipped (expiry not a date): expiry={expiry!r} type={type(expiry).__name__}")
            return ""
        int_strike = round(float(strike))
        cache_key = (underlying, expiry_str, option_type, int_strike)

        # Fast path: have we already resolved this exact contract today?
        with self._lock:
            cached = self._symbol_cache.get(cache_key)
            if cached is not None:
                return cached

        # Not cached -> we need a session (login may prompt for a TOTP).
        if not self.ensure_logged_in():
            return ""

        with self._lock:
            cached = self._symbol_cache.get(cache_key)  # re-check: another thread may have filled it
            if cached is not None:
                return cached
            if not self._ensure_scrip_master_locked():   # make sure the contract list is loaded
                return ""
            # Find the one row matching our exact contract and read its pTrdSymbol.
            resolved = self._match_in_df(self._scrip_df, underlying, option_type, expiry_str, int_strike)
            if not resolved:
                self._log_resolution_miss(underlying, option_type, expiry_str, int_strike)
            else:
                self._symbol_cache[cache_key] = resolved  # remember it for next time
            return resolved

    @staticmethod
    def _match_in_df(df, underlying: str, option_type: str, expiry_str: str, int_strike: int) -> str:
        """
        Look up one contract in the cached contract table and return its Kotak
        symbol (pTrdSymbol), or "" if there's no exact match.

        We require ALL FOUR to match: underlying, CE/PE, expiry, and strike.
        Note Kotak stores the strike multiplied by 100 (23950 -> 2395000), so we
        compare against strike * 100.
        """
        if df is None or len(df) == 0:
            return ""
        # `mask` is a True/False per row; rows where ALL conditions hold are kept.
        mask = (
            (df["_sym_u"] == underlying)
            & (df["_opt_u"] == option_type)
            & (df["_expiry_str"] == expiry_str)
            & (df["_strike_f"] == float(int_strike) * 100.0)  # Kotak strikes are x100
        )
        rows = df[mask]
        if len(rows):
            return str(rows.iloc[0]["pTrdSymbol"]).strip()  # take the first match
        return ""

    def _log_resolution_miss(self, underlying: str, option_type: str, expiry_str: str, int_strike: int) -> None:
        """
        Print a helpful breakdown when a lookup finds nothing, so we can tell
        WHICH part didn't match (wrong expiry vs wrong strike). Debug aid only.
        """
        df = self._scrip_df
        if df is None:
            log.warning("Kotak symbol NOT resolved (scrip master not loaded).")
            return
        base = df[(df["_sym_u"] == underlying) & (df["_opt_u"] == option_type)]
        exp_match = base[base["_expiry_str"] == expiry_str]
        log.warning(f"Kotak symbol NOT resolved: {underlying}/{option_type}/{expiry_str}/strike {int_strike} "
              f"-> {len(base)} {underlying} {option_type} row(s), {len(exp_match)} on that expiry.")
        if len(exp_match):
            strikes = sorted(exp_match["_strike_f"].dropna().unique().tolist())
            log.info(f"  strikes on expiry (dStrikePrice;): {strikes[:3]} ... {strikes[-3:]}; "
                  f"wanted {float(int_strike) * 100.0}")
        else:
            # Sort by real date (the "DDMMMYYYY" strings sort by day-of-month as text).
            exp = pd.to_datetime(base["_expiry_str"].dropna().unique(), format="%d%b%Y", errors="coerce")
            expiries = [d.strftime("%d%b%Y").upper() for d in sorted(exp.dropna())]
            log.info(f"  available expiries: {expiries[:12]}")

    # ------------------------------------------------------------------
    # Order placement
    # ------------------------------------------------------------------
    def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        exchange_segment: str = "nse_fo",
        product_type: str = "INTRADAY",
        *,
        order_tag: str = "",
    ) -> OrderResult:
        """
        Place ONE market order (buy or sell at the current price) on Kotak.

        Parameters:
          symbol   : Kotak's pTrdSymbol for the contract (from resolve_option_symbol).
          side     : "BUY" or "SELL".
          quantity : total units (lot_size * lots), NOT number of lots.
          product_type : "INTRADAY" (MIS, same-day) or "NORMAL" (NRML, overnight).

        Local input errors still raise before submission. Broker acknowledgements,
        fills, rejections, partials, and deadline failures return ``OrderResult``.
        Once any SDK call times out, new orders are blocked until explicit
        reconciliation calls :meth:`recover_after_reconciliation`.
        """
        side_norm = str(side).upper().strip()
        product_norm = str(product_type).upper().strip()
        quantity_i = _exact_int(quantity)
        if side_norm not in _SIDE_MAP:
            raise ValueError(f"Invalid side: {side!r}")
        if product_norm not in _PRODUCT_MAP:
            raise ValueError(f"Invalid product_type: {product_type!r}")
        if not symbol:
            raise ValueError("Missing trading symbol for order.")
        if quantity_i is None or quantity_i <= 0:
            raise ValueError(f"Invalid quantity: {quantity!r}")
        if not self._order_submission_lock.acquire(
            timeout=_BROKER_DEADLINE_SECONDS
        ):
            return normalize_order_result(
                order_id="",
                requested_quantity=quantity_i,
                filled_quantity=0,
                broker_state="ORDER_GATE_TIMEOUT",
                reason=(
                    "Kotak order outcome is indeterminate because the submission "
                    f"gate did not become available within {_BROKER_DEADLINE_SECONDS:g}s."
                ),
            )
        try:
            if self.session_poisoned:
                return normalize_order_result(
                    order_id="",
                    requested_quantity=quantity_i,
                    filled_quantity=0,
                    broker_state="SESSION_POISONED",
                    reason=(
                        "Kotak session is poisoned by an earlier timeout; reconcile "
                        "orders/positions and recover explicitly before another order."
                    ),
                )

            if not self.ensure_logged_in():
                return normalize_order_result(
                    order_id="",
                    requested_quantity=quantity_i,
                    filled_quantity=0,
                    broker_state="REJECTED",
                    reason="Order was not submitted because Kotak login failed.",
                )

            with self._lock:
                client = self.client
            if client is None:
                return normalize_order_result(
                    order_id="",
                    requested_quantity=quantity_i,
                    filled_quantity=0,
                    broker_state="REJECTED",
                    reason="Order was not submitted because Kotak client is not initialised.",
                )
            try:
                resp = self._sdk_call(
                    "place_order",
                    lambda: client.place_order(
                        exchange_segment=str(exchange_segment).strip(),
                        product=_PRODUCT_MAP[product_norm],
                        price="0",
                        order_type=_ORDER_TYPE_MAP["MARKET"],
                        quantity=str(quantity_i),
                        validity="DAY",
                        trading_symbol=str(symbol),
                        transaction_type=_SIDE_MAP[side_norm],
                        amo="NO",
                        disclosed_quantity="0",
                        # No market_protection / pf here: v3 removed both
                        # parameters (it always sends protection "0"), and
                        # passing either raises TypeError before any request.
                        trigger_price="0",
                        tag=order_tag or None,
                    ),
                    block_when_poisoned=True,
                )
            except Exception as exc:
                return normalize_order_result(
                    order_id="",
                    requested_quantity=quantity_i,
                    filled_quantity=0,
                    broker_state="SESSION_POISONED" if self.session_poisoned else "",
                    reason=f"Kotak PlaceOrder response is indeterminate: {exc}",
                )

            # Keep the atomic entry gate until the acknowledged order reaches a
            # typed outcome. If status polling times out, poison is visible
            # before another strategy can even consider submitting an order.
            return self._normalize_place_ack_and_confirm(resp, quantity_i)
        finally:
            self._order_submission_lock.release()

    def _normalize_place_ack_and_confirm(
        self,
        resp: Any,
        quantity_i: int,
    ) -> OrderResult:
        """Normalize one placement acknowledgement and confirm its final fill."""

        # The SDK's place_order does NOT raise on failure -- it RETURNS an
        # error dict instead (e.g. {"Error": ...}, {"Error Message": "Complete
        # the 2fa ..."} when not logged in, or {"stat": "Not_Ok", ...} on a
        # broker rejection). Treat anything without a genuine order
        # acknowledgement as a failure so the caller falls back to paper rather
        # than recording an unconfirmed fill.
        if not self._is_order_ack(resp):
            explicit_rejection = (
                isinstance(resp, dict)
                and str(resp.get("stat", "")).strip().lower()
                in {"not_ok", "notok", "rejected"}
            )
            reason = (
                str(
                    resp.get("Error")
                    or resp.get("Error Message")
                    or resp.get("message")
                    or resp
                )
                if isinstance(resp, dict)
                else f"Malformed acknowledgement: {resp!r}"
            )
            return normalize_order_result(
                order_id=self.extract_order_id(resp),
                requested_quantity=quantity_i,
                filled_quantity=0,
                broker_state="REJECTED" if explicit_rejection else "",
                reason=reason,
            )

        # Acceptance != fill: Kotak can still reject the order or leave it
        # unfilled after the ack. Confirm a REAL fill before returning success,
        # so the caller never records an entry as LIVE (or flattens an exit's
        # position) on an order that did not actually execute.
        order_id = self.extract_order_id(resp)
        if not order_id:
            return normalize_order_result(
                order_id="",
                requested_quantity=quantity_i,
                filled_quantity=0,
                broker_state="",
                reason=f"Kotak acknowledged the order without an order id: {resp}",
            )
        return self._confirm_fill(order_id, quantity_i)

    def _order_status(self, order_id: str):
        """
        Read the latest state of one order via order_history.

        Returns (state, filled_qty, order_qty, reason, avg_price). `state` is None
        when the status cannot be read yet (a transient error, or the order not
        visible yet), in which case the caller should simply keep polling.
        `avg_price` is 0.0 whenever the broker did not report a traded price.
        """
        with self._lock:
            client = self.client
        if client is None:
            return (None, None, None, "client not initialised", 0.0)
        try:
            resp = self._sdk_call(
                "order_history",
                lambda: client.order_history(order_id=order_id),
            )
        except Exception as exc:
            return (None, None, None, f"order_history error: {exc}", 0.0)
        # Kotak shape: {"data": {"stat": "Ok", "data": [ {rows, newest first} ]}}.
        rows = _response_rows(resp)
        if not isinstance(rows, list) or not rows:
            return (None, None, None, f"unrecognised order_history: {resp}", 0.0)
        latest = rows[0]  # history is newest-first; row 0 is the current state
        if not isinstance(latest, dict):
            return (None, None, None, "malformed order_history row", 0.0)

        return (
            str(latest.get("ordSt", "")).strip().lower(),
            _exact_int(latest.get("fldQty")),
            _exact_int(latest.get("qty")),
            str(latest.get("rejRsn", "")).strip(),
            self._traded_price(latest),
        )

    # Kotak Neo's official order-history schema names this field ``avgPrc``.
    # Do not guess aliases: an unrecognized payload is missing evidence, not a
    # reason to reinterpret some other numeric field as money.
    _TRADED_PRICE_KEYS = ("avgPrc",)
    _logged_price_keys = False

    @classmethod
    def _traded_price(cls, row: dict) -> float:
        """Best-effort average traded price from one order-history row."""

        for key in cls._TRADED_PRICE_KEYS:
            if key in row:
                try:
                    price = float(str(row[key]).strip())
                except (TypeError, ValueError):
                    continue
                if math.isfinite(price) and price > 0:
                    return price
        if not cls._logged_price_keys:
            cls._logged_price_keys = True
            # Keys only, never values: safe to share, and enough to identify the
            # real field name so this guesswork can be replaced with a constant.
            log.info(
                "Kotak order-history row carried no recognised traded-price key; "
                "available keys were: %s",
                sorted(row.keys()),
            )
        return 0.0

    def get_order_status(
        self,
        order_id: str,
        requested_quantity: int = 0,
    ) -> OrderResult:
        """Return a normalized order-history snapshot without hiding timeouts."""

        requested = _exact_int(requested_quantity)
        if requested is None or requested < 0:
            requested = 0
        state, filled, broker_qty, reason, avg_price = self._order_status(str(order_id))
        effective_requested = requested or broker_qty or 0
        if requested and broker_qty not in {None, requested}:
            return normalize_order_result(
                order_id=order_id,
                requested_quantity=requested,
                filled_quantity=None,
                broker_state=state or "",
                reason=(
                    f"Malformed Kotak status: broker quantity {broker_qty} "
                    f"does not match requested quantity {requested}. {reason}"
                ),
            )
        return normalize_order_result(
            order_id=order_id,
            requested_quantity=effective_requested,
            filled_quantity=filled,
            broker_state=state or ("SESSION_POISONED" if self.session_poisoned else ""),
            reason=reason,
            average_fill_price=avg_price,
        )

    def _confirm_fill(self, order_id: str, want_qty: int) -> OrderResult:
        """Poll until the order reaches a truly terminal state, or time out.

        Every status read still flows through the same single-worker executor, so
        it cannot overlap the placement call that preceded it.

        Why the loop keeps polling on PARTIAL/UNKNOWN snapshots: a market order
        is often observed mid-fill (state "open" with some quantity already
        traded) or in one of Kotak's routine hand-off states ("validation
        pending", "put order req received").  Those are TRANSIENT -- the next
        0.5s poll usually shows COMPLETE -- so returning them as the final
        outcome would freeze every live strategy over a perfectly healthy
        order.  A partial/unknown snapshot becomes the real outcome only when
        the broker label is terminal (the order can never fill further, e.g. a
        partial fill followed by a cancel) or the timeout below expires.
        """
        deadline = time.monotonic() + _FILL_TIMEOUT_SECONDS
        last_result = normalize_order_result(
            order_id=order_id,
            requested_quantity=want_qty,
            filled_quantity=0,
            broker_state="",
            reason="Kotak acknowledgement received; fill status not read yet.",
        )
        while time.monotonic() < deadline:
            last_result = self.get_order_status(order_id, requested_quantity=want_qty)
            if last_result.status in {OrderStatus.FILLED, OrderStatus.REJECTED}:
                return last_result
            if last_result.broker_state in TERMINAL_BROKER_STATES:
                # Terminal label with a partial/contradictory quantity snapshot:
                # no further fills are possible, so this IS the final outcome.
                return last_result
            if "error:" in last_result.reason.lower() or self.session_poisoned:
                # A failed status read is already indeterminate; repeating it
                # inside the same order interaction adds no evidence.
                return last_result
            time.sleep(_FILL_POLL_INTERVAL)
        return normalize_order_result(
            order_id=order_id,
            requested_quantity=want_qty,
            filled_quantity=last_result.filled_quantity,
            broker_state=last_result.broker_state,
            reason=(
                f"Kotak order {order_id} was not terminal within "
                f"{_FILL_TIMEOUT_SECONDS:.0f}s; exposure is indeterminate."
            ),
            average_fill_price=last_result.average_fill_price,
        )

    def cancel_order(
        self,
        order_id: str,
        requested_quantity: int = 0,
    ) -> OrderResult:
        """Request cancellation, then normalize the resulting order state."""

        order_id_s = str(order_id).strip()
        requested = _exact_int(requested_quantity)
        if not order_id_s:
            raise ValueError("Missing order id for cancellation.")
        if requested is None or requested < 0:
            raise ValueError(f"Invalid requested_quantity: {requested_quantity!r}")
        with self._lock:
            client = self.client
        if client is None:
            return normalize_order_result(
                order_id=order_id_s,
                requested_quantity=requested,
                filled_quantity=0,
                broker_state="",
                reason="Kotak cancellation was not submitted: client not initialised.",
            )
        try:
            self._sdk_call(
                "cancel_order",
                lambda: client.cancel_order(order_id=order_id_s),
            )
        except Exception as exc:
            return normalize_order_result(
                order_id=order_id_s,
                requested_quantity=requested,
                filled_quantity=0,
                broker_state="SESSION_POISONED" if self.session_poisoned else "",
                reason=f"Kotak cancellation response is indeterminate: {exc}",
            )
        return self.get_order_status(order_id_s, requested_quantity=requested)

    def list_open_orders(self) -> BrokerQueryResult[OpenOrder]:
        """Return non-terminal Kotak orders or an indeterminate query result."""

        with self._lock:
            client = self.client
        if client is None:
            return _indeterminate_book("open-order", "Kotak client not initialised.")
        try:
            response = self._sdk_call("order_report", client.order_report)
        except Exception as exc:
            return _indeterminate_book(
                "open-order",
                f"Kotak open-order query failed: {exc}",
                broker_state="SESSION_POISONED" if self.session_poisoned else "UNKNOWN",
            )
        # Checked BEFORE the generic parser: the empty-book reply carries
        # stat=Not_Ok, which _response_rows would otherwise read as a failure.
        if _is_kotak_no_data_envelope(response):
            log.info("Kotak order book is empty (broker reported no data).")
            return BrokerQueryResult.success([])
        rows = _response_rows(response)
        if rows is None:
            return _indeterminate_book(
                "open-order",
                f"Kotak open-order query returned malformed data: {response!r}",
            )
        orders: list[OpenOrder] = []
        for row in rows:
            if not isinstance(row, dict):
                return _indeterminate_book(
                    "open-order",
                    "Kotak open-order query contained a malformed row.",
                )
            raw_state = str(row.get("ordSt") or "").strip().upper()
            snapshot = normalize_order_result(
                order_id=row.get("nOrdNo") or row.get("orderId"),
                requested_quantity=row.get("qty"),
                filled_quantity=row.get("fldQty"),
                broker_state=row.get("ordSt"),
                reason="Open-order snapshot",
            )
            symbol = str(
                row.get("trdSym") or row.get("tradingSymbol") or row.get("pTrdSymbol") or ""
            ).strip()
            if (
                not snapshot.order_id
                or not symbol
                or "malformed" in snapshot.reason.lower()
                or snapshot.requested_quantity <= 0
            ):
                return _indeterminate_book(
                    "open-order",
                    "Kotak open-order query contained incomplete order data.",
                )
            if raw_state in TERMINAL_BROKER_STATES:
                continue
            if snapshot.remaining_quantity <= 0:
                continue
            side = {"B": "BUY", "S": "SELL"}.get(
                str(row.get("trnsTp") or row.get("transactionType") or "").strip().upper(),
                str(row.get("trnsTp") or row.get("transactionType") or "").strip().upper(),
            )
            orders.append(
                OpenOrder(
                    order_id=snapshot.order_id,
                    symbol=symbol,
                    side=side,
                    requested_quantity=snapshot.requested_quantity,
                    filled_quantity=snapshot.filled_quantity,
                    remaining_quantity=snapshot.remaining_quantity,
                    broker_state=snapshot.broker_state,
                )
            )
        return BrokerQueryResult.success(orders)

    def list_open_positions(self) -> BrokerQueryResult[OpenPosition]:
        """Return non-flat Kotak positions or an indeterminate query result."""

        with self._lock:
            client = self.client
        if client is None:
            return _indeterminate_book("open-position", "Kotak client not initialised.")
        try:
            response = self._sdk_call("positions", client.positions)
        except Exception as exc:
            return _indeterminate_book(
                "open-position",
                f"Kotak open-position query failed: {exc}",
                broker_state="SESSION_POISONED" if self.session_poisoned else "UNKNOWN",
            )
        # Checked BEFORE the generic parser: see list_open_orders above.
        if _is_kotak_no_data_envelope(response):
            log.info("Kotak position book is empty (broker reported no data).")
            return BrokerQueryResult.success([])
        rows = _response_rows(response)
        if rows is None:
            return _indeterminate_book(
                "open-position",
                f"Kotak open-position query returned malformed data: {response!r}",
            )
        positions: list[OpenPosition] = []
        for row in rows:
            if not isinstance(row, dict):
                return _indeterminate_book(
                    "open-position",
                    "Kotak open-position query contained a malformed row.",
                )
            quantity = _kotak_net_quantity(row)
            symbol = str(
                row.get("trdSym") or row.get("tradingSymbol") or row.get("pTrdSymbol") or ""
            ).strip()
            if quantity is None or not symbol:
                return _indeterminate_book(
                    "open-position",
                    "Kotak open-position query contained incomplete position data.",
                )
            if quantity == 0:
                continue
            positions.append(
                OpenPosition(
                    symbol=symbol,
                    quantity=quantity,
                    product_type=str(row.get("prod") or row.get("product") or "").strip(),
                    broker_state="OPEN",
                )
            )
        return BrokerQueryResult.success(positions)

    def _is_order_ack(self, resp: Any) -> bool:
        """
        True only when `resp` is a genuine order acknowledgement.

        The SDK's place_order returns a dict either way, so we must distinguish a
        real ack from a returned error. A placed order carries a broker order
        number (nOrdNo); we also accept an explicit Ok / 200 status. Any
        Error / Error Message / Not_Ok marker is treated as failure.
        """
        if not isinstance(resp, dict):
            return False
        if "Error" in resp or "Error Message" in resp:
            return False
        stat = str(resp.get("stat", "")).strip().lower()
        if stat in ("not_ok", "notok", "rejected", "error"):
            return False
        if self.extract_order_id(resp):
            return True
        return stat == "ok" or str(resp.get("stCode", "")).strip() == "200"

    def extract_order_id(self, order_response: Any) -> str:
        """
        Dig the broker's order number ("nOrdNo") out of Kotak's reply.

        Kotak's reply can be a dict, a list, or nested combinations, so this
        function calls itself (recurses) to search at any depth and returns the
        first order-id-looking value it finds (or "" if none). Used only for
        logging, so we know which order we placed.
        """
        if isinstance(order_response, OrderResult):
            return order_response.order_id
        if order_response is None:
            return ""
        if isinstance(order_response, dict):
            for key in ("nOrdNo", "order_id", "orderId", "id"):
                if order_response.get(key):
                    return str(order_response.get(key))
            for value in order_response.values():
                found = self.extract_order_id(value)
                if found:
                    return found
            return ""
        if isinstance(order_response, list):
            for item in order_response:
                found = self.extract_order_id(item)
                if found:
                    return found
            return ""
        if isinstance(order_response, str):
            return order_response.strip()
        return ""

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------
    def logout(self) -> dict[str, Any]:
        """Close the Kotak session cleanly at shutdown (safe to call if never logged in)."""
        with self._lock:
            client = self.client
        if client is None:
            return {"State": "NOT_OK", "message": "Client not initialised"}
        try:
            out = self._sdk_call("logout", client.logout)
            with self._lock:
                self.is_logged_in = False
                self.client = None
            return out if isinstance(out, dict) else {"State": "OK", "message": str(out)}
        except Exception as exc:
            with self._lock:
                self.is_logged_in = False
                self.client = None
            return {"State": "NOT_OK", "message": str(exc)}


# The ONE shared instance the whole program uses. Every file that needs to place
# a real order does `from dependencies.kotak_execution import kotak_execution_client`
# and reuses this object (so there's a single login + single contract list).
kotak_execution_client = KotakExecutionClient()
