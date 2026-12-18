#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval run --bot``: spawning one bot for the scenarios."""

import contextlib
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult
from pipecat.evals.suite import DEFAULT_BASE_PORT, DEFAULT_SPAWN

SCENARIO = "name: s\nscenarios:\n  - name: a\n    turns: []\n"


class _Interrupted(BaseException):
    """Escapes the harness's per-scenario error handling, as a cancellation would."""


class _RunBotHarness(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.scenario = self.base / "s.yaml"
        self.scenario.write_text(SCENARIO)
        self.bot = self.base / "my_bot.py"
        self.bot.write_text("")
        self.logs = self.base / "logs"
        self.proc = object()
        self.spawn = mock.AsyncMock(return_value=self.proc)
        self.stop = mock.AsyncMock()
        # Every session started: its scenario, the bot URL, and its params.
        self.seen: list[SimpleNamespace] = []

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args: str, error: BaseException | None = None, logs_dir: bool = True):
        """Invoke ``pipecat eval run`` with stand-in bots and sessions, from the temp dir.

        Each session passes and leaves a decision trace, or raises ``error`` as it runs.
        ``logs_dir`` adds ``--logs-dir``.
        """
        seen = self.seen

        class _Session:
            @classmethod
            def from_scenario(cls, scenario, bot_url, *, params, **kwargs):
                seen.append(SimpleNamespace(scenario=scenario, bot_url=bot_url, params=params))
                return cls()

            def add_event_handler(self, name, handler):
                pass

            async def run(self):
                if error:
                    raise error
                return EvalScriptResult(scenario_name="a", passed=True, debug_log=["trace"])

        extra = ["--logs-dir", str(self.logs)] if logs_dir else []
        with (
            mock.patch("pipecat.cli.commands.eval.spawn_bot", self.spawn),
            mock.patch("pipecat.cli.commands.eval.stop_bot", self.stop),
            mock.patch("pipecat.cli.commands.eval.EvalSession", _Session),
            contextlib.chdir(self.base),
        ):
            return CliRunner().invoke(eval_app, ["run", *args, *extra])

    def assert_result_line(self, output: str, label: str):
        """Assert ``output`` has the passing result line for ``s/a`` under ``label``."""
        self.assertRegex(output, rf"(?m)^\s+\S+ {re.escape(label)} s/a ")


class TestRunBot(_RunBotHarness):
    def test_bot_and_bot_url_are_exclusive(self):
        result = self.invoke(str(self.scenario), "--bot", str(self.bot), "--bot-url", "ws://x/ws")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--bot-url", result.output)
        self.spawn.assert_not_called()

    def test_port_and_runner_body_need_bot(self):
        for flag, value in (("--port", "7999"), ("--runner-body", str(self.scenario))):
            with self.subTest(flag=flag):
                result = self.invoke(str(self.scenario), flag, value)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn("--bot", result.output)
        self.spawn.assert_not_called()

    def test_missing_bot_is_rejected(self):
        result = self.invoke(str(self.scenario), "--bot", str(self.base / "nope.py"))
        self.assertEqual(result.exit_code, 2, result.output)
        self.spawn.assert_not_called()

    def test_bot_is_spawned_and_scenarios_connect_to_it(self):
        result = self.invoke(str(self.scenario), "--bot", str(self.bot))
        self.assertEqual(result.exit_code, 0, result.output)
        self.spawn.assert_awaited_once()
        kwargs = self.spawn.call_args.kwargs
        self.assertEqual(kwargs["spawn_template"], DEFAULT_SPAWN)
        self.assertEqual(kwargs["python"], sys.executable)
        self.assertEqual(kwargs["bot_path"], self.bot)
        self.assertEqual(kwargs["port"], DEFAULT_BASE_PORT)
        self.assertEqual(kwargs["log_path"], self.logs / "my_bot.log")
        self.assertIsNone(kwargs["runner_body_path"])
        self.assertEqual([r.bot_url for r in self.seen], [f"ws://localhost:{DEFAULT_BASE_PORT}/ws"])
        self.assert_result_line(result.output, "my_bot")
        self.stop.assert_awaited_once_with(self.proc)

    def test_port_and_runner_body_are_passed(self):
        body = self.base / "body.json"
        body.write_text("{}")
        result = self.invoke(
            str(self.scenario), "--bot", str(self.bot), "--port", "7988", "--runner-body", str(body)
        )
        self.assertEqual(result.exit_code, 0, result.output)
        kwargs = self.spawn.call_args.kwargs
        self.assertEqual(kwargs["port"], 7988)
        self.assertEqual(kwargs["runner_body_path"], body)
        self.assertEqual(self.seen[0].bot_url, "ws://localhost:7988/ws")

    def test_bot_is_stopped_when_a_scenario_errors(self):
        result = self.invoke(str(self.scenario), "--bot", str(self.bot), error=RuntimeError("boom"))
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("RuntimeError: boom", result.output)
        self.stop.assert_awaited_once_with(self.proc)

    def test_bot_is_stopped_when_the_run_is_interrupted(self):
        with self.assertRaises(_Interrupted):
            self.invoke(str(self.scenario), "--bot", str(self.bot), error=_Interrupted())
        self.stop.assert_awaited_once_with(self.proc)

    def test_bot_token_and_bot_key_need_bot_url(self):
        for flag, value in (("--bot-token", "tok"), ("--bot-key", "pk_123")):
            with self.subTest(flag=flag):
                result = self.invoke(str(self.scenario), "--bot", str(self.bot), flag, value)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn(flag, result.output)
        self.spawn.assert_not_called()

    def test_bot_key_reaches_the_session_params(self):
        result = self.invoke(
            str(self.scenario),
            "--bot-url",
            "https://host/v1/public/my-agent/start",
            "--bot-key",
            "pk_123",
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.seen[0].params.bot_start_key, "pk_123")
        self.assertEqual([r.bot_url for r in self.seen], ["https://host/v1/public/my-agent/start"])

    def test_bot_token_is_sent_as_an_authorization_header(self):
        result = self.invoke(str(self.scenario), "--bot-url", "wss://x/ws", "--bot-token", "tok")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.seen[0].params.bot_headers, {"Authorization": "Bearer tok"})

    def test_bot_token_over_a_remote_ws_url_is_refused(self):
        result = self.invoke(str(self.scenario), "--bot-url", "ws://x/ws", "--bot-token", "tok")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("cleartext", result.output)

    def test_bot_token_over_a_local_ws_url_is_fine(self):
        result = self.invoke(
            str(self.scenario), "--bot-url", "ws://localhost:7860/ws", "--bot-token", "tok"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.seen[0].params.bot_headers, {"Authorization": "Bearer tok"})

    def test_no_headers_without_bot_token(self):
        result = self.invoke(str(self.scenario), "--bot-url", "ws://x/ws")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIsNone(self.seen[0].params.bot_headers)

    def test_logs_and_recordings_default_under_eval_runs(self):
        result = self.invoke(
            str(self.scenario), "--bot-url", "ws://x/ws", "--record", logs_dir=False
        )
        self.assertEqual(result.exit_code, 0, result.output)
        # <eval-runs>/<timestamp>/{logs,recordings}
        [run_dir] = (self.base / "eval-runs").iterdir()
        self.assertTrue((run_dir / "logs" / "s__a.eval.log").is_file())
        self.assertEqual(
            Path(self.seen[0].params.record_path),
            Path("eval-runs") / run_dir.name / "recordings" / "s__a.wav",
        )

    def test_name_sets_the_run_subdir(self):
        result = self.invoke(
            str(self.scenario),
            "--bot-url",
            "ws://x/ws",
            "--record",
            "--runs-dir",
            "out",
            "--name",
            "nightly",
            logs_dir=False,
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue((self.base / "out" / "nightly" / "logs" / "s__a.eval.log").is_file())
        self.assertEqual(
            Path(self.seen[0].params.record_path), Path("out/nightly/recordings/s__a.wav")
        )

    def test_logs_dir_override_still_wins(self):
        mine = self.base / "mine"
        result = self.invoke(
            str(self.scenario), "--bot-url", "ws://x/ws", "--logs-dir", str(mine), logs_dir=False
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue((mine / "s__a.eval.log").is_file())
        self.assertFalse((self.base / "eval-runs").exists())

    def test_bot_url_mode_spawns_nothing(self):
        result = self.invoke(str(self.scenario), "--bot-url", "ws://x/ws")
        self.assertEqual(result.exit_code, 0, result.output)
        self.spawn.assert_not_called()
        self.assert_result_line(result.output, "ws://x/ws")


class TestRunSubjectForm(_RunBotHarness):
    """``run <bot.py | url> --against <scenario>``, the subject-first shape."""

    def test_bot_subject_spawns(self):
        result = self.invoke(str(self.bot), "--against", str(self.scenario))
        self.assertEqual(result.exit_code, 0, result.output)
        self.spawn.assert_awaited_once()
        self.assertEqual([run.scenario.name for run in self.seen], ["s/a"])

    def test_url_subject_connects(self):
        url = "ws://localhost:9999/ws"
        result = self.invoke(url, "--against", str(self.scenario))
        self.assertEqual(result.exit_code, 0, result.output)
        self.spawn.assert_not_called()
        self.assertEqual([run.bot_url for run in self.seen], [url])

    def test_subject_requires_against(self):
        result = self.invoke(str(self.bot))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--against", result.output)

    def test_subject_rejects_bot_flag(self):
        result = self.invoke(str(self.bot), "--against", str(self.scenario), "--bot", str(self.bot))
        self.assertEqual(result.exit_code, 2, result.output)

    def test_two_subjects_point_at_compare(self):
        result = self.invoke(str(self.bot), str(self.bot), "--against", str(self.scenario))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("compare", result.output)


if __name__ == "__main__":
    unittest.main()
