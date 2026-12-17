#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Context Hub setup `pipecat init` performs.

The hub ships with the `cli` extra, so there is nothing to install. `init` registers the
MCP server on every scaffolding path except `init quickstart`, and, when there is no index
yet, tells the developer how to build one; it never builds the index itself.
"""

import sqlite3
import subprocess

import pytest
from typer.testing import CliRunner

from pipecat.cli.main import app

runner = CliRunner()

# A complete non-interactive web/cascade invocation, minus the destination.
SERVICE_FLAGS = [
    "-t",
    "daily",
    "-m",
    "cascade",
    "--stt",
    "deepgram_stt",
    "--llm",
    "openai_llm",
    "--tts",
    "cartesia_tts",
]

REFRESH = "pipecat context-hub refresh"


@pytest.fixture(autouse=True)
def _hub_data_dir(monkeypatch, tmp_path):
    """Point the hub at an empty data dir: no index has been built."""
    monkeypatch.setenv("PIPECAT_HUB_DATA_DIR", str(tmp_path / "hub"))


def _fake_hub_install(
    monkeypatch, returncode: int = 0, stderr: str = "", error: Exception | None = None
) -> list[list[str]]:
    """Answer the hub's ``install`` with ``returncode``, or raise ``error``.

    Returns the hub commands run, filled in as they are. Other commands run as usual.
    """
    real_run = subprocess.run
    commands: list[list[str]] = []

    def _run(args, *a, **kwargs):
        if "pipecat_context_hub" not in args:
            return real_run(args, *a, **kwargs)
        commands.append(list(args))
        if error:
            raise error
        return subprocess.CompletedProcess(args, returncode, stdout="", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", _run)
    return commands


def _scaffolded(path):
    """Mark a directory as an already-scaffolded project, so init only refreshes the guide."""
    (path / "server").mkdir(parents=True, exist_ok=True)
    (path / "server" / "bot.py").write_text("# bot\n", encoding="utf-8")
    return path


class TestQuickstartShortCircuit:
    """`pipecat init quickstart` is a fixed preset for a first run, so it skips the hub."""

    def test_quickstart_never_sets_up_the_hub(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        commands = _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", "quickstart"])
        assert result.exit_code == 0, result.output
        assert commands == []

    def test_quickstart_still_writes_the_agent_guide(self, tmp_path, monkeypatch):
        """The carve-out is about setup cost, not about skipping the guide."""
        monkeypatch.chdir(tmp_path)
        _fake_hub_install(monkeypatch)
        runner.invoke(app, ["init", "quickstart"])
        assert (tmp_path / "pipecat-quickstart" / "AGENTS.md").exists()


class TestRegistration:
    def test_flag_scaffold_registers_the_hub(self, tmp_path, monkeypatch):
        commands = _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", str(tmp_path), *SERVICE_FLAGS])
        assert result.exit_code == 0, result.output
        assert [command[-2:] for command in commands] == [["install", "--no-refresh"]]

    def test_no_context_hub_flag_skips_it(self, tmp_path, monkeypatch):
        commands = _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", str(tmp_path), *SERVICE_FLAGS, "--no-context-hub"])
        assert result.exit_code == 0, result.output
        assert commands == []

    def test_rerun_in_a_scaffolded_project_registers_the_hub(self, tmp_path, monkeypatch):
        commands = _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", str(_scaffolded(tmp_path))])
        assert result.exit_code == 0, result.output
        assert len(commands) == 1


class TestIndexStep:
    """The closing message points at `refresh` until an index exists.

    These build a real index database rather than mocking the reader, so they exercise
    the metadata contract an installed hub actually publishes.
    """

    def _index(self, tmp_path, **metadata):
        data_dir = tmp_path / "hub"
        data_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(data_dir / "metadata.db")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS index_metadata "
            "(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.executemany(
            "INSERT OR REPLACE INTO index_metadata VALUES (?, ?, ?)",
            [(k, str(v), "now") for k, v in metadata.items()],
        )
        conn.commit()
        conn.close()

    def _next_steps(self, tmp_path, monkeypatch, *extra) -> str:
        _fake_hub_install(monkeypatch)
        project = _scaffolded(tmp_path / "bot")
        result = runner.invoke(app, ["init", str(project), *extra])
        assert result.exit_code == 0, result.output
        assert "describe what to build" in result.output
        return result.output

    def test_without_an_index_it_says_how_to_build_one(self, tmp_path, monkeypatch):
        assert REFRESH in self._next_steps(tmp_path, monkeypatch)

    def test_no_step_once_an_index_exists(self, tmp_path, monkeypatch):
        """An index cannot exist unless someone ran refresh, so this is the 'been here' flag."""
        self._index(tmp_path, metadata_contract_version=2, last_refresh_at="2026-08-03T00:00:00Z")
        assert REFRESH not in self._next_steps(tmp_path, monkeypatch)

    def test_an_index_from_a_newer_hub_still_counts(self, tmp_path, monkeypatch):
        """A contract bump changes what the interpreted keys mean, never whether a
        refresh completed — so an index from a newer hub is still an index.
        """
        self._index(tmp_path, metadata_contract_version=99, last_refresh_at="2026-08-03T00:00:00Z")
        assert REFRESH not in self._next_steps(tmp_path, monkeypatch)

    def test_an_index_without_a_completed_refresh_still_gets_the_step(self, tmp_path, monkeypatch):
        """Metadata can exist before any refresh finished; that is not a built index."""
        self._index(tmp_path, metadata_contract_version=2)
        assert REFRESH in self._next_steps(tmp_path, monkeypatch)

    def test_no_step_without_the_hub(self, tmp_path, monkeypatch):
        assert REFRESH not in self._next_steps(tmp_path, monkeypatch, "--no-context-hub")


class TestRegistrationOutcomes:
    """`install` output is captured, so its exit code is all init has to go on.

    Three outcomes look identical from the outside, and reporting only the first leaves
    an editor user believing a registration happened that did not.
    """

    def _init(self, tmp_path, monkeypatch, returncode: int, stderr: str = "") -> str:
        _fake_hub_install(monkeypatch, returncode, stderr)
        result = runner.invoke(app, ["init", str(_scaffolded(tmp_path))])
        assert result.exit_code == 0, result.output
        return result.output

    def test_a_configured_client_is_reported(self, tmp_path, monkeypatch):
        assert "Registered the Context Hub MCP server" in self._init(tmp_path, monkeypatch, 0)

    def test_an_editor_user_is_told_how_to_finish(self, tmp_path, monkeypatch):
        """Cursor, VS Code, and Zed are configured by hand, so they need the config block."""
        out = self._init(tmp_path, monkeypatch, 3)
        assert "pipecat context-hub install --print-config" in out
        assert "Registered" not in out

    def test_a_rejected_registration_is_surfaced(self, tmp_path, monkeypatch):
        """A client CLI that refuses must not be swallowed into silence."""
        out = self._init(tmp_path, monkeypatch, 1, stderr="claude exited 1: boom")
        assert "Could not register" in out
        assert "boom" in out
        assert "pipecat context-hub install --no-refresh" in out


class TestFailureIsNeverFatal:
    """Setting up a side tool must not fail the command that scaffolded the project."""

    def test_a_broken_hub_does_not_fail_init(self, tmp_path, monkeypatch):
        _fake_hub_install(monkeypatch, error=RuntimeError("hub is broken"))
        result = runner.invoke(app, ["init", str(tmp_path), *SERVICE_FLAGS])
        assert result.exit_code == 0, result.output
        assert (tmp_path / "server" / "bot.py").exists()
        assert (tmp_path / "AGENTS.md").exists()
        assert "pipecat context-hub install --no-refresh" in result.output
