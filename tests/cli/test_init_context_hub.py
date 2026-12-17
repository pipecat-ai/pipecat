#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Context Hub setup `pipecat init` performs.

The hub ships with the `cli` extra, so there is nothing to install — `init` registers
the MCP server and, when there is no index yet, offers to build one. Two properties are
easy to break without noticing: `init quickstart` is a deliberate short circuit that
must never reach this, and the index question must not return once an index exists.
"""

import io
import re
import sqlite3
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pipecat.cli.commands.init import console
from pipecat.cli.main import app

runner = CliRunner()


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


class _Terminal(io.StringIO):
    """A text stream that reports itself as a terminal."""

    def isatty(self) -> bool:
        return True


def _invoke_in_terminal(monkeypatch, args: list[str]) -> tuple[int, str]:
    """Run the CLI with a terminal on both ends, so init can prompt.

    The console decided whether it can redraw in place when it was created, so it
    is told here, for the spinner to show. Returns the exit code and the output,
    without its cursor codes.
    """
    out = _Terminal()
    with monkeypatch.context() as m:
        m.setattr(sys, "stdin", _Terminal())
        m.setattr(sys, "stdout", out)
        m.setattr(console, "is_interactive", True)
        with pytest.raises(SystemExit) as exit_info:
            app(args, prog_name="pipecat")
    return exit_info.value.code, re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", out.getvalue())


class _StubAsk:
    """Stand-in for a questionary prompt object: ``.ask()`` returns a preset value."""

    def __init__(self, value):
        self._value = value

    def ask(self):
        return self._value


def _answer_prompts(monkeypatch, *, build_index: bool) -> None:
    """Take the coding-agent path, and answer the index question with ``build_index``."""
    import questionary

    def _confirm(message, *args, **kwargs):
        if "Build it now" in message:
            return _StubAsk(build_index)
        pytest.fail(f"unexpected question: {message}")

    monkeypatch.setattr(questionary, "select", lambda *a, **k: _StubAsk("agent"))
    monkeypatch.setattr(questionary, "confirm", _confirm)


class TestQuickstartShortCircuit:
    """`pipecat init quickstart` is the fast path and must stay fast.

    It scaffolds a runnable bot from a fixed preset with no questions. Registering an
    MCP server or offering a multi-minute index build there would defeat the point.
    """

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


class TestCodingAgentPath:
    def test_sets_up_the_hub(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        commands = _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", "."])
        assert result.exit_code == 0, result.output
        assert [command[-2:] for command in commands] == [["install", "--no-refresh"]]

    def test_no_context_hub_flag_skips_it(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        commands = _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", ".", "--no-context-hub"])
        assert result.exit_code == 0, result.output
        assert commands == []


class TestIndexPrompt:
    """The index build is the only expensive step, so it is the only question.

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

    def _init_in_terminal(self, tmp_path, monkeypatch) -> str:
        """Run an interactive ``init`` that fails if the index question comes up."""
        import questionary

        project = tmp_path / "project"
        _fake_hub_install(monkeypatch)
        monkeypatch.setattr(questionary, "select", lambda *a, **k: _StubAsk("agent"))
        monkeypatch.setattr(
            questionary, "confirm", lambda message, *a, **k: pytest.fail(f"asked: {message}")
        )
        code, output = _invoke_in_terminal(monkeypatch, ["init", str(project)])
        assert code == 0, output
        return output

    def test_no_question_once_an_index_exists(self, tmp_path, monkeypatch):
        """An index cannot exist unless someone ran refresh, so this is the 'been here' flag."""
        self._index(tmp_path, metadata_contract_version=2, last_refresh_at="2026-08-03T00:00:00Z")
        output = self._init_in_terminal(tmp_path, monkeypatch)
        assert "pipecat context-hub refresh" not in output

    def test_an_index_from_a_newer_hub_still_counts(self, tmp_path, monkeypatch):
        """A contract bump changes what the interpreted keys mean, never whether a
        refresh completed — so an index from a newer hub is still an index.
        """
        self._index(tmp_path, metadata_contract_version=99, last_refresh_at="2026-08-03T00:00:00Z")
        output = self._init_in_terminal(tmp_path, monkeypatch)
        assert "pipecat context-hub refresh" not in output

    def test_non_interactive_prints_the_command_instead_of_asking(self, tmp_path, monkeypatch):
        _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", str(tmp_path / "project")])
        assert result.exit_code == 0, result.output
        assert "pipecat context-hub refresh" in result.output

    def test_an_index_without_a_completed_refresh_still_prompts(self, tmp_path, monkeypatch):
        """Metadata can exist before any refresh finished; that is not a built index."""
        self._index(tmp_path, metadata_contract_version=2)
        _fake_hub_install(monkeypatch)
        result = runner.invoke(app, ["init", str(tmp_path / "project")])
        assert result.exit_code == 0, result.output
        assert "pipecat context-hub refresh" in result.output


def _fake_refresh(monkeypatch, returncode: int, *writes: str) -> list[list[str]]:
    """Stand in for the hub's ``refresh`` process.

    Each poll while it runs writes the next of ``writes`` to its log, and it ends
    with ``returncode`` once they are all written. Returns the commands it was
    started with.
    """
    commands: list[list[str]] = []

    class _Process:
        def __init__(self, args, **kwargs):
            commands.append(args)
            self._log = kwargs["stdout"]
            self._writes = list(writes)
            self.returncode = None

        def poll(self):
            if self._writes:
                self._log.write(self._writes.pop(0))
                self._log.flush()
            else:
                self.returncode = returncode
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", _Process)
    return commands


def _build_index_in_terminal(monkeypatch, tmp_path) -> str:
    """Run an interactive ``init`` that accepts the index build; return its output."""
    _fake_hub_install(monkeypatch)
    _answer_prompts(monkeypatch, build_index=True)
    code, output = _invoke_in_terminal(monkeypatch, ["init", str(tmp_path / "project")])
    assert code == 0, output
    return output


class TestIndexBuild:
    """The build shows one line of the hub's stream at a time, so failure must resurface."""

    def test_asks_the_hub_for_the_stream_it_echoes(self, tmp_path, monkeypatch):
        """The status line needs INFO; the hub's default is not ours to depend on."""
        commands = _fake_refresh(monkeypatch, 0)
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        assert "Built the Context Hub index" in output
        assert commands[0][-3:] == ["--log-level", "INFO", "refresh"]

    def test_failure_shows_the_error_and_how_to_retry(self, tmp_path, monkeypatch):
        _fake_refresh(monkeypatch, 1, "ERROR could not clone pipecat-ai/pipecat\n")
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        _, _, failure = output.partition("could not be built")
        assert "could not clone" in failure
        assert "pipecat context-hub refresh" in failure

    def test_failure_output_is_not_read_as_markup(self, tmp_path, monkeypatch):
        """Hub errors quote bracketed values, which Rich would otherwise eat."""
        _fake_refresh(monkeypatch, 1, "ERROR bad source [pipecat]\n")
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        _, _, failure = output.partition("could not be built")
        assert "ERROR bad source [pipecat]" in failure


_STATUS = "Building the Context Hub index... · "


class TestIndexBuildCleanup:
    @pytest.mark.parametrize(
        "failure",
        [KeyboardInterrupt(), RuntimeError("progress failed")],
        ids=["interrupt", "error"],
    )
    @pytest.mark.parametrize("stop", ["terminate", "timeout", "interrupt"])
    def test_progress_failure_stops_the_child(self, monkeypatch, failure, stop):
        from pipecat.cli.commands.init import _build_context_hub_index

        popen = subprocess.Popen
        children = []
        second_interrupt = KeyboardInterrupt()

        def _refresh(args, **kwargs):
            # Windows virtualenv redirectors spawn a grandchild; test the owned process itself.
            executable = getattr(sys, "_base_executable", sys.executable)
            child = popen([executable, "-c", "import time; time.sleep(60)"], **kwargs)
            children.append(child)
            if stop != "terminate":
                monkeypatch.setattr(child, "terminate", lambda: None)
                wait = child.wait

                def wait_for_child(timeout=None):
                    if timeout is None:
                        return wait()
                    if stop == "interrupt":
                        raise second_interrupt
                    return wait(0.01)

                monkeypatch.setattr(child, "wait", wait_for_child)
            return child

        def _fail(*args, **kwargs):
            raise failure

        monkeypatch.setattr("subprocess.Popen", _refresh)
        monkeypatch.setattr("pipecat.cli.commands.init._latest_log_line", _fail)
        monkeypatch.setattr("pipecat.cli.commands.init._INDEX_BUILD_POLL_SECONDS", 0)
        try:
            with pytest.raises(BaseException) as caught:
                _build_context_hub_index()
            assert children[0].poll() is not None
            assert caught.value is (second_interrupt if stop == "interrupt" else failure)
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows log sharing")
    def test_locked_log_does_not_mask_interrupt(self, monkeypatch):
        from pipecat.cli.commands.init import _build_context_hub_index

        popen = subprocess.Popen
        interrupt = KeyboardInterrupt()
        with ExitStack() as log_handles:

            def start_child(args, **kwargs):
                log_path = Path(kwargs["stdout"].name)

                def cleanup_log():
                    log_path.unlink(missing_ok=True)
                    if log_path.parent.exists():
                        log_path.parent.rmdir()

                log_handles.callback(cleanup_log)
                log_handles.enter_context(log_path.open())
                executable = getattr(sys, "_base_executable", sys.executable)
                return popen([executable, "-c", "import time; time.sleep(60)"], **kwargs)

            def fail(*args):
                raise interrupt

            monkeypatch.setattr("subprocess.Popen", start_child)
            monkeypatch.setattr("pipecat.cli.commands.init._latest_log_line", fail)
            monkeypatch.setattr("pipecat.cli.commands.init._INDEX_BUILD_POLL_SECONDS", 0)
            with pytest.raises(KeyboardInterrupt) as caught:
                _build_context_hub_index()
            assert caught.value is interrupt


class TestStatusLine:
    """What the spinner echoes while the hub works."""

    def test_shows_the_message_without_the_log_furniture(self, tmp_path, monkeypatch):
        line = (
            "2026-08-03 18:39:34,739 pipecat_context_hub.cli INFO "
            "GitHub ingest (pipecat-ai/pipecat): upserted=1421\n"
        )
        _fake_refresh(monkeypatch, 0, line)
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        assert f"{_STATUS}GitHub ingest" in output
        assert "pipecat_context_hub.cli INFO" not in output

    def test_an_unfamiliar_line_is_shown_whole(self, tmp_path, monkeypatch):
        """A change to the hub's log format must cost legibility, not the status line."""
        _fake_refresh(monkeypatch, 0, "cloning pipecat\n")
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        assert f"{_STATUS}cloning pipecat" in output

    def test_a_half_written_line_is_carried_to_the_next_read(self, tmp_path, monkeypatch):
        _fake_refresh(monkeypatch, 0, "one\ndone\nhalf", " written\n")
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        # Only the newest complete line of a read is shown.
        assert f"{_STATUS}one" not in output
        assert f"{_STATUS}done" in output
        assert f"{_STATUS}half written" in output
        assert not re.search(f"{re.escape(_STATUS)}half(?! written)", output)

    def test_long_lines_are_trimmed_to_the_terminal(self, tmp_path, monkeypatch):
        """A wrapped status line leaves its overflow on screen when the spinner redraws."""
        _fake_refresh(monkeypatch, 0, "x" * 500 + "\n")
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        status = re.search(f"{re.escape(_STATUS)}x+…", output)
        assert status
        assert len(status.group()) <= console.width

    def test_bracketed_values_are_not_read_as_markup(self, tmp_path, monkeypatch):
        _fake_refresh(monkeypatch, 0, "ingesting [pipecat]\n")
        output = _build_index_in_terminal(monkeypatch, tmp_path)
        assert f"{_STATUS}ingesting [pipecat]" in output


class TestRegistrationOutcomes:
    """`install` output is captured, so its exit code is all init has to go on.

    Three outcomes look identical from the outside, and reporting only the first leaves
    an editor user believing a registration happened that did not.
    """

    def _init(self, tmp_path, monkeypatch, returncode: int, stderr: str = "") -> str:
        _fake_hub_install(monkeypatch, returncode, stderr)
        result = runner.invoke(app, ["init", str(tmp_path / "project")])
        assert result.exit_code == 0, result.output
        return result.output

    def test_a_configured_client_is_reported(self, tmp_path, monkeypatch):
        output = self._init(tmp_path, monkeypatch, 0)
        assert "Registered the Context Hub MCP server" in output

    def test_an_editor_user_is_told_how_to_finish(self, tmp_path, monkeypatch):
        """Cursor, VS Code, and Zed are configured by hand, so they need the config block."""
        output = self._init(tmp_path, monkeypatch, 3)
        assert "pipecat context-hub install --print-config" in output
        assert "Registered" not in output

    def test_a_rejected_registration_is_surfaced(self, tmp_path, monkeypatch):
        """A client CLI that refuses must not be swallowed into silence."""
        output = self._init(tmp_path, monkeypatch, 1, stderr="claude exited 1: boom")
        assert "Could not register" in output
        assert "boom" in output
        assert "pipecat context-hub install --no-refresh" in output


class TestFailureIsNeverFatal:
    """Setting up a side tool must not fail the command that scaffolded the project."""

    def test_a_broken_hub_does_not_fail_init(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _fake_hub_install(monkeypatch, error=RuntimeError("hub is broken"))
        result = runner.invoke(app, ["init", "."])
        assert result.exit_code == 0, result.output
        assert (tmp_path / "AGENTS.md").exists()
        assert "pipecat context-hub install --no-refresh" in result.output
