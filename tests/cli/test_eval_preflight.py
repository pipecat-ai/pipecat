#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The pre-run warning for a bot a nearby manifest never pairs with a tool-using scenario."""

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult

TOOL_SCENARIO = """\
name: s
scenarios:
  - name: a
    turns:
      - user: "weather?"
        expect:
          - event: function_call
            calls:
              - name: get_current_weather
              - name: get_forecast
      - user: "and tomorrow?"
        expect:
          - event: function_call
            calls:
              - name: get_current_weather
"""

PLAIN_SCENARIO = "name: p\nscenarios:\n  - name: a\n    turns: []\n"

MANIFEST = """\
bots_dir: bots
scenarios_dir: scenarios
suite:
  - bot: right_bot.py
    scenarios:
      - s
"""


class TestWarnUnregisteredTools(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        (self.base / "scenarios").mkdir()
        (self.base / "bots").mkdir()
        (self.base / "scenarios" / "s.yaml").write_text(TOOL_SCENARIO)
        (self.base / "scenarios" / "p.yaml").write_text(PLAIN_SCENARIO)
        (self.base / "bots" / "right_bot.py").write_text("")
        self._cwd = contextlib.chdir(self.base)
        self._cwd.__enter__()

    def tearDown(self):
        self._cwd.__exit__(None, None, None)
        self._tmp.cleanup()

    def _warn(self, scenario: str, bot: str) -> str:
        """The tool warning ``pipecat eval run <bot> --against scenarios/<scenario>`` prints.

        The bot is never spawned; every scenario passes.
        """
        (self.base / bot).parent.mkdir(parents=True, exist_ok=True)
        (self.base / bot).touch()

        class _Session:
            def __init__(self, loaded):
                self.loaded = loaded

            @classmethod
            def from_scenario(cls, loaded, url, **kwargs):
                return cls(loaded)

            def add_event_handler(self, name, handler):
                pass

            async def run(self):
                return EvalScriptResult(scenario_name=self.loaded.name, passed=True)

        with (
            mock.patch("pipecat.cli.commands.eval.spawn_bot", mock.AsyncMock()),
            mock.patch("pipecat.cli.commands.eval.stop_bot", mock.AsyncMock()),
            mock.patch("pipecat.cli.commands.eval.EvalSession", _Session),
        ):
            result = CliRunner().invoke(
                eval_app,
                ["run", bot, "--against", f"scenarios/{scenario}", "--logs-dir", "logs"],
                catch_exceptions=False,
            )
        self.assertEqual(result.exit_code, 0, result.output)
        return "".join(line + "\n" for line in result.output.splitlines() if "may not" in line)

    def test_no_manifest_nearby_is_silent(self):
        self.assertEqual(self._warn("s.yaml", "wrong_bot.py"), "")

    def test_an_unpaired_bot_warns(self):
        # The manifest sits a directory above the scenario, and the warning
        # names each expected call once, in the order the turns expect them.
        (self.base / "manifest.yaml").write_text(MANIFEST)
        self.assertEqual(
            self._warn("s.yaml", "wrong_bot.py"),
            "the scenario expects function calls (get_current_weather, get_forecast) "
            "that this bot (wrong_bot.py) may not register\n",
        )

    def test_the_paired_bot_is_silent(self):
        (self.base / "manifest.yaml").write_text(MANIFEST)
        self.assertEqual(self._warn("s.yaml", "bots/right_bot.py"), "")

    def test_a_scenario_without_calls_is_silent(self):
        (self.base / "manifest.yaml").write_text(MANIFEST)
        self.assertEqual(self._warn("p.yaml", "wrong_bot.py"), "")

    def test_a_broken_manifest_warns_about_nothing(self):
        (self.base / "manifest.yaml").write_text("suite:\n  - bot: [not a mapping\n")
        self.assertEqual(self._warn("s.yaml", "wrong_bot.py"), "")


if __name__ == "__main__":
    unittest.main()
