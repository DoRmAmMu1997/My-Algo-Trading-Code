"""Tests for the one way broker logins ask the operator for a secret."""

from __future__ import annotations

import subprocess  # nosec B404 - used only to start this repository's own helper
import sys
from pathlib import Path

import pytest

from dependencies import hidden_prompt

ROOT = Path(__file__).resolve().parents[2]


def test_the_answer_is_read_with_getpass_and_the_prompt_says_so(monkeypatch) -> None:
    """The operator sees nothing while pasting, so the prompt must explain why."""
    prompts: list[str] = []
    monkeypatch.setattr(hidden_prompt, "_keyboard_attached", lambda: True)
    monkeypatch.setattr(hidden_prompt, "getpass", lambda text: prompts.append(text) or " my pass ")

    assert hidden_prompt.ask_hidden("mStock password") == " my pass "  # A space can be part of it.
    assert prompts == ["mStock password (input hidden): "]


@pytest.mark.parametrize("error", [EOFError, OSError])
def test_a_prompt_that_cannot_be_read_counts_as_no_answer(monkeypatch, error) -> None:
    def _broken(_text: str) -> str:
        raise error

    monkeypatch.setattr(hidden_prompt, "_keyboard_attached", lambda: True)
    monkeypatch.setattr(hidden_prompt, "getpass", _broken)

    assert hidden_prompt.ask_hidden("OTP") == ""


def test_a_program_without_any_input_stream_is_not_asked(monkeypatch, caplog) -> None:
    """``pythonw`` and some services start Python with no ``sys.stdin`` at all."""
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(hidden_prompt, "getpass", lambda _text: pytest.fail("must not prompt"))

    assert hidden_prompt.ask_hidden("OTP") == ""
    assert "No keyboard is attached" in caplog.text


def test_a_background_start_returns_at_once_instead_of_waiting_forever() -> None:
    """On Windows a bare ``getpass()`` ignores the empty input and waits for a key.

    The runner logs in before any strategy starts, so that wait would stop paper
    trading too. A real process is used because only that shows the difference.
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
