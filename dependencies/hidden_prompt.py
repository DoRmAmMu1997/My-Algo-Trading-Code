"""Ask the operator for a password or login code without showing it on the screen.

Python's plain ``input()`` displays every character, so a pasted login URL or a
one-time code would sit in the terminal's scroll-back, in screenshots and in a
shared screen.  The redaction guard (``secret_redaction.py``) cannot help there:
it cleans what the program writes, not what the operator types.

Python's own ``getpass()`` hides the typing, but on Windows it has a trap.  When
no keyboard is attached (a scheduled task, a background start) it waits for a key
press that can never come.  The runner logs in before any strategy starts, so
that wait would stop paper trading as well.  ``ask_hidden`` checks first, and
answers with an empty string instead.
"""

from __future__ import annotations

import logging
import sys
from getpass import getpass

log = logging.getLogger(__name__)


def _keyboard_attached() -> bool:
    """Tell whether somebody could type an answer to this process."""
    stream = sys.stdin
    try:
        if stream is None or not stream.isatty():
            return False
        if sys.platform != "win32":
            return True
        # Windows also calls its empty device ``NUL`` a terminal, which is what a
        # background start usually gets.  Only a real console has a console mode.
        import ctypes
        import msvcrt

        handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(ctypes.c_ulong())))
    except (OSError, ValueError):  # The stream is closed or has no file behind it.
        return False


def ask_hidden(question: str) -> str:
    """Return exactly what the operator typed, or ``""`` when nobody could answer.

    Every login treats an empty answer as "not logged in", which leaves the
    strategies on paper.  Spaces are kept because a password may contain them;
    callers that ask for a code strip it themselves.
    """
    if not _keyboard_attached():
        log.warning(
            "No keyboard is attached, so the login question was skipped. To log in, "
            "start the program from PowerShell or Command Prompt."
        )
        return ""
    try:
        return getpass(f"{question} (input hidden): ")
    except (EOFError, OSError):
        return ""
