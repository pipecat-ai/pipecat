#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The ``pipecat`` console script survives streams that can't encode its output.

On Windows, a stream redirected to a file or pipe uses the ANSI code page (e.g.
cp1252), which has no check marks, arrows or the logo glyphs. Without UTF-8
output, ``pipecat --version > out.txt`` and ``pipecat init ... > out.txt`` raised
``UnicodeEncodeError`` part way through.
"""

import io
import sys

import pytest

from pipecat.cli.main import run


def _cp1252_streams():
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="backslashreplace")
    return stdout, stderr


def _run_cli(monkeypatch, args, stdout, stderr) -> int:
    """Run the console script with *args*, writing to the given streams."""
    monkeypatch.setattr("pipecat.cli.hub_status.freshness_warning", lambda: None)
    monkeypatch.setattr(sys, "argv", ["pipecat", *args])
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    with pytest.raises(SystemExit) as exit_info:
        run()
    return exit_info.value.code


class TestCliOutputEncoding:
    def test_version_prints_to_a_cp1252_stdout(self, monkeypatch):
        stdout, stderr = _cp1252_streams()

        code = _run_cli(monkeypatch, ["--version"], stdout, stderr)

        stdout.flush()
        assert code == 0
        assert "ᓚᘏᗢ Pipecat CLI Version" in stdout.buffer.getvalue().decode("utf-8")
        assert stderr.encoding == "utf-8"
        assert stderr.errors == "backslashreplace"

    def test_init_scaffolds_a_project_with_a_cp1252_stdout(self, monkeypatch, tmp_path):
        stdout, stderr = _cp1252_streams()
        project = tmp_path / "bot"

        code = _run_cli(
            monkeypatch,
            [
                "init",
                str(project),
                "--no-context-hub",
                "--bot-type",
                "web",
                "--mode",
                "cascade",
                "-t",
                "smallwebrtc",
                "--stt",
                "deepgram_stt",
                "--llm",
                "openai_llm",
                "--tts",
                "cartesia_tts",
            ],
            stdout,
            stderr,
        )

        stdout.flush()
        output = stdout.buffer.getvalue().decode("utf-8")
        assert code in (0, None), output
        assert "✔" in output
        assert (project / "AGENTS.md").exists()
        assert (project / "server" / "bot.py").exists()

    def test_utf8_streams_are_left_alone(self, monkeypatch):
        class RecordingWrapper(io.TextIOWrapper):
            reconfigured = False

            def reconfigure(self, **kwargs):
                self.reconfigured = True
                super().reconfigure(**kwargs)

        stdout = RecordingWrapper(io.BytesIO(), encoding="utf-8", errors="replace")
        stderr = RecordingWrapper(io.BytesIO(), encoding="UTF8")

        _run_cli(monkeypatch, ["--version"], stdout, stderr)

        assert not stdout.reconfigured
        assert not stderr.reconfigured

    def test_streams_that_are_not_text_wrappers_are_skipped(self, monkeypatch):
        stdout = io.StringIO()

        code = _run_cli(monkeypatch, ["--version"], stdout, io.StringIO())

        assert code == 0
        assert "Pipecat CLI Version" in stdout.getvalue()
