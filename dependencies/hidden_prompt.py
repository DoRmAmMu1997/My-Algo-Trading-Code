"""Ask the operator for a password or login code without showing it on the screen.

Python's plain ``input()`` displays every character, so a pasted login URL or a
one-time code would sit in the terminal's scroll-back, in screenshots and in a
shared screen.  The redaction guard (``secret_redaction.py``) cannot help there:
it cleans what the program writes, not what the operator types.

Python's own ``getpass()`` hides the typing, but on Windows it blocks until a key
arrives, and that has three bad effects here:

* A start that nobody watches waits forever.  The runner logs in before any
  strategy starts, so paper trading would never begin either.
* Ctrl+C stops working while it waits.  The dashboard's LIVE button logs in on a
  side thread, so an operator who wants to stop the bot would press it in vain.
* In the classic console window, Ctrl+V can arrive as one invisible character
  instead of the copied text, and the login then fails for no visible reason.

``ask_hidden`` therefore looks for a key before it reads one, and gives up after
``ANSWER_TIMEOUT_SECONDS``.  Other systems have none of these problems and keep
using ``getpass()``.
"""

from __future__ import annotations

import _thread
import logging
import sys
import threading
import time
from getpass import getpass
from typing import Any

log = logging.getLogger(__name__)

# How long to wait for the next key.  Long enough to finish a browser login and copy
# the result; short enough that a start nobody watches still trades on paper that day.
ANSWER_TIMEOUT_SECONDS = 300.0


def _keyboard_attached() -> bool:
    """Tell whether this process could receive typed keys at all.

    ``True`` does not promise that a person is there: Windows can give a program
    an invisible console of its own, which looks the same.  The time limit covers
    that case.
    """
    stream = sys.stdin
    try:
        if stream is None or not stream.isatty():
            return False
        if sys.platform != "win32":
            return True
        # Windows also calls its empty device ``NUL`` a terminal, which is what a
        # background start often gets.  Only a real console has a console mode.
        import ctypes
        import msvcrt

        handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(ctypes.c_ulong())))
    except (OSError, ValueError):  # The stream is closed or has no file behind it.
        return False


def _read_windows_keys(prompt: str, console: Any) -> str:
    """Read one line key by key without showing it; raise ``TimeoutError`` if nobody types.

    ``console`` is Windows' ``msvcrt`` module; the tests pass a stand-in.  Reading a
    key switches Ctrl+C handling off until the key arrives, so this only reads
    once ``kbhit()`` says that one is waiting.
    """

    def show(text: str) -> None:
        for char in text:
            console.putwch(char)

    show(prompt)
    typed = ""
    last_key_at = time.monotonic()
    while True:
        if not console.kbhit():
            if time.monotonic() - last_key_at >= ANSWER_TIMEOUT_SECONDS:
                show("\r\n")
                raise TimeoutError
            time.sleep(0.05)
            continue
        key = console.getwch()
        last_key_at = time.monotonic()
        if key in ("\r", "\n"):
            show("\r\n")
            return typed
        if key == "\x03":  # Ctrl+C, in a window that delivers it as an ordinary key.
            if threading.current_thread() is threading.main_thread():
                raise KeyboardInterrupt
            # Raised here it would end only this side thread, not the bot.
            _thread.interrupt_main()
            return ""
        if key == "\x16":  # Ctrl+V, in a window that does not paste with it.
            typed = ""
            show(f"\r\nCtrl+V does not paste in this window. Right-click to paste, then press Enter.\r\n{prompt}")
        elif key == "\b":
            typed = typed[:-1]
        else:
            typed += key


def _read_answer(prompt: str) -> str:
    """Read one hidden line with the method that suits this system."""
    if sys.platform != "win32":
        return getpass(prompt)
    import msvcrt

    return _read_windows_keys(prompt, msvcrt)


def ask_hidden(question: str) -> str:
    """Return exactly what the operator typed, or ``""`` when nobody answered.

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
        return _read_answer(f"{question} (input hidden): ")
    except TimeoutError:
        log.warning(
            "Nobody answered the login question within %.0f minutes, so it was skipped.",
            ANSWER_TIMEOUT_SECONDS / 60,
        )
        return ""
    except (EOFError, OSError):
        return ""
