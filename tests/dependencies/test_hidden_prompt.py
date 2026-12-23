"""Tests for the one way broker logins ask the operator for a secret."""

from __future__ import annotations

import subprocess  # nosec B404 - used only to start this repository's own helper
import sys
import threading
from pathlib import Path

import pytest

from dependencies import hidden_prompt

ROOT = Path(__file__).resolve().parents[2]


class _Console:
    """Stand-in for Windows' ``msvcrt``: hands out prepared keys, records what is shown."""

    def __init__(self, keys: str) -> None:
        self.keys = list(keys)
        self.shown = ""

    def kbhit(self) -> bool:
        return bool(self.keys)

    def getwch(self) -> str:
        assert self.keys, "reading without a waiting key would block, and Ctrl+C with it"
        return self.keys.pop(0)

    def putwch(self, char: str) -> None:
        self.shown += char


# ---------------------------------------------------------------------------
# ask_hidden(): what every login calls
# ---------------------------------------------------------------------------
def test_the_answer_comes_back_unchanged_and_the_prompt_says_it_is_hidden(monkeypatch) -> None:
    """The operator sees nothing while pasting, so the prompt must explain why."""
    prompts: list[str] = []
    monkeypatch.setattr(hidden_prompt, "_keyboard_attached", lambda: True)
    monkeypatch.setattr(hidden_prompt, "_read_answer", lambda text: prompts.append(text) or " my pass ")

    assert hidden_prompt.ask_hidden("mStock password") == " my pass "  # A space can be part of it.
    assert prompts == ["mStock password (input hidden): "]


@pytest.mark.parametrize("error", [EOFError, OSError, TimeoutError])
def test_a_prompt_that_cannot_be_answered_counts_as_no_answer(monkeypatch, caplog, error) -> None:
    def _broken(_text: str) -> str:
        raise error

    monkeypatch.setattr(hidden_prompt, "_keyboard_attached", lambda: True)
    monkeypatch.setattr(hidden_prompt, "_read_answer", _broken)

    assert hidden_prompt.ask_hidden("OTP") == ""
    assert ("Nobody answered" in caplog.text) == (error is TimeoutError)


def test_a_program_without_any_input_stream_is_not_asked(monkeypatch, caplog) -> None:
    """``pythonw`` and some services start Python with no ``sys.stdin`` at all."""
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(hidden_prompt, "_read_answer", lambda _text: pytest.fail("must not prompt"))

    assert hidden_prompt.ask_hidden("OTP") == ""
    assert "No keyboard is attached" in caplog.text


# ---------------------------------------------------------------------------
# The Windows reader, driven by a stand-in so that it is tested on every system
# ---------------------------------------------------------------------------
def test_typed_keys_are_read_but_never_shown() -> None:
    console = _Console("REQ12x\b3\r")

    assert hidden_prompt._read_windows_keys("Code: ", console) == "REQ123"
    assert console.shown == "Code: \r\n"


def test_a_ctrl_v_that_did_not_paste_is_explained_and_asked_again() -> None:
    """The classic Windows console can deliver Ctrl+V as one invisible character."""
    console = _Console("\x16REQ123\r")

    assert hidden_prompt._read_windows_keys("Code: ", console) == "REQ123"
    assert "Right-click" in console.shown and console.shown.count("Code: ") == 2
    assert "REQ123" not in console.shown


def test_the_wait_ends_when_nobody_answers(monkeypatch) -> None:
    monkeypatch.setattr(hidden_prompt, "ANSWER_TIMEOUT_SECONDS", 0.1)

    with pytest.raises(TimeoutError):
        hidden_prompt._read_windows_keys("Code: ", _Console("half an answ"))


def test_ctrl_c_stops_the_program_from_the_main_thread() -> None:
    with pytest.raises(KeyboardInterrupt):
        hidden_prompt._read_windows_keys("Code: ", _Console("ab\x03"))


def test_ctrl_c_in_a_side_thread_is_passed_on_to_the_main_thread(monkeypatch) -> None:
    """The dashboard's LIVE button logs in on a side thread.

    An interrupt raised there would end only that thread and leave the
    strategies trading, although the operator asked the bot to stop.
    """
    passed_on: list[bool] = []
    answers: list[str] = []
    monkeypatch.setattr(hidden_prompt._thread, "interrupt_main", lambda: passed_on.append(True))
    worker = threading.Thread(
        target=lambda: answers.append(hidden_prompt._read_windows_keys("Code: ", _Console("ab\x03")))
    )
    worker.start()
    worker.join(5)

    assert passed_on == [True] and answers == [""]


# ---------------------------------------------------------------------------
# Real processes: only they show how Windows treats a start without a keyboard
# ---------------------------------------------------------------------------
def test_a_background_start_returns_at_once_instead_of_waiting_forever() -> None:
    """On Windows a bare ``getpass()`` ignores the empty input and waits for a key.

    The runner logs in before any strategy starts, so that wait would stop paper
    trading too.
    """
    done = subprocess.run(  # nosec B603 - fixed command, no outside input
        [sys.executable, "-c", "from dependencies.hidden_prompt import ask_hidden; print(repr(ask_hidden('OTP')))"],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )

    assert done.stdout.strip() == "''"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows gives a program its own invisible console")
def test_a_start_in_an_invisible_console_gives_up_after_a_while(tmp_path) -> None:
    """Such a console looks exactly like one with a person in front of it.

    Nothing can tell the two apart, so the time limit is what lets the bot go on.
    """
    result = tmp_path / "answer.txt"
    code = (
        "import sys; from dependencies import hidden_prompt as h; h.ANSWER_TIMEOUT_SECONDS = 0.5; "
        "attached = h._keyboard_attached(); answer = h.ask_hidden('OTP'); "
        "open(sys.argv[1], 'w').write(f'{attached} {answer!r}')"
    )
    subprocess.run(  # nosec B603 - fixed command, no outside input
        [sys.executable, "-c", code, str(result)],
        cwd=ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=30,
        check=True,
    )

    assert result.read_text() == "True ''"
