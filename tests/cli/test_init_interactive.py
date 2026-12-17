#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the interactive scaffold path of `pipecat init` (the wizard).

When the developer chooses "Scaffold a runnable bot now", init runs the interactive
questionary wizard (`ask_project_questions`) and the real `scaffold_interactive` +
`ProjectGenerator`, in-place. These stub only the wizard and the build-method prompt,
and give init in-memory streams that report themselves as a terminal, exercising that
path end to end.
"""

import io
import re
import sys

import pytest

import pipecat.cli.scaffold as scaffold_mod
from pipecat.cli.main import app
from pipecat.cli.prompts import ProjectConfig


class _Terminal(io.StringIO):
    """A text stream that reports itself as a terminal."""

    def isatty(self) -> bool:
        return True


def _invoke_in_terminal(monkeypatch, args: list[str]) -> tuple[int, str]:
    """Run the CLI with a terminal on both ends, so init can prompt.

    Returns the exit code and the output, without its color codes.
    """
    out = _Terminal()
    with monkeypatch.context() as m:
        m.setattr(sys, "stdin", _Terminal())
        m.setattr(sys, "stdout", out)
        with pytest.raises(SystemExit) as exit_info:
            app(args, prog_name="pipecat")
    return exit_info.value.code, re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", out.getvalue())


def _config(name="demo-bot"):
    """A minimal known-good web/cascade config, as the wizard would return."""
    return ProjectConfig(
        project_name=name,
        bot_type="web",
        transports=["smallwebrtc"],
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_llm",
        tts_service="cartesia_tts",
        deploy_to_cloud=False,
    )


def _force_scaffold_choice(monkeypatch):
    """Make the build-method prompt return 'scaffold'."""
    import questionary

    class _Q:
        def ask(self):
            return "scaffold"

    monkeypatch.setattr(questionary, "select", lambda *a, **k: _Q())


def test_interactive_scaffold_in_place_uses_derived_name(tmp_path, monkeypatch):
    # The build-method prompt returns "scaffold", so init runs the wizard in-place,
    # deriving the wizard's default name from the directory (no <name> subfolder).
    captured = {}

    def fake_questions(default_name=None):
        captured["default_name"] = default_name
        return _config(name=default_name or "demo-bot")

    monkeypatch.setattr(scaffold_mod, "ask_project_questions", fake_questions)
    _force_scaffold_choice(monkeypatch)

    target = tmp_path / "my-bot"
    code, output = _invoke_in_terminal(monkeypatch, ["init", str(target)])
    assert code == 0, output
    assert captured["default_name"] == "my-bot"
    assert (target / "server" / "bot.py").exists()
    assert not (target / "my-bot").exists()
    # init initializes for agent-led dev before scaffolding.
    assert (target / "AGENTS.md").exists()
