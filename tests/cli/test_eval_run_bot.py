#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval run --bot``: spawning one bot for the scenarios."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult
from pipecat.evals.suite import DEFAULT_BASE_PORT, DEFAULT_SPAWN

SCENARIO = "name: s\nscenarios:\n  - name: a\n    turns: []\n"


class TestRunBot(unittest.TestCase):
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
        self.seen: list = []

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args: str, execute=None):
        async def passing(run, **kwargs):
            self.seen.append(run)
            run.result = EvalScriptResult(scenario_name=run.scenario, passed=True)
            run.status = "done"

        with (
            mock.patch("pipecat.cli.commands.eval.spawn_bot", self.spawn),
            mock.patch("pipecat.cli.commands.eval.stop_bot", self.stop),
            mock.patch("pipecat.cli.commands.eval._execute_scenario", execute or passing),
        ):
            return CliRunner().invoke(eval_app, ["run", *args, "--logs-dir", str(self.logs)])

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
        self.assertEqual(self.seen[0].label, "my_bot")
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

    def test_bot_is_stopped_when_a_scenario_raises(self):
        async def boom(run, **kwargs):
            raise RuntimeError("boom")

        result = self.invoke(str(self.scenario), "--bot", str(self.bot), execute=boom)
        self.assertNotEqual(result.exit_code, 0)
        self.stop.assert_awaited_once_with(self.proc)

    def test_bot_url_mode_spawns_nothing(self):
        result = self.invoke(str(self.scenario), "--bot-url", "ws://x/ws")
        self.assertEqual(result.exit_code, 0, result.output)
        self.spawn.assert_not_called()
        self.assertEqual(self.seen[0].label, "ws://x/ws")


if __name__ == "__main__":
    unittest.main()
