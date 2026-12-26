#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the interactive path of `pipecat init` (the wizard).

Interactive init runs the questionary wizard (`ask_project_questions`) and the real
`scaffold_interactive` + `ProjectGenerator`, in place. These stub only the wizard's
questions and give init in-memory streams that report themselves as a terminal,
exercising that path end to end.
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


def test_interactive_scaffold_in_place_names_project_after_dir(tmp_path, monkeypatch):
    # Init runs the wizard in place, naming the project after the directory it scaffolds
    # into (no <name> subfolder).
    captured = {}

    def fake_questions(project_name):
        captured["project_name"] = project_name
        return _config(name=project_name)

    monkeypatch.setattr(scaffold_mod, "ask_project_questions", fake_questions)

    target = tmp_path / "my-bot"
    code, output = _invoke_in_terminal(monkeypatch, ["init", str(target)])
    assert code == 0, output
    assert captured["project_name"] == "my-bot"
    assert (target / "server" / "bot.py").exists()
    assert not (target / "my-bot").exists()
    # The scaffolded project is set up for coding agents.
    assert (target / "AGENTS.md").exists()
