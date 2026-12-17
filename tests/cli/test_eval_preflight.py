#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The pre-run warning for a bot a nearby manifest never pairs with a tool-using scenario."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from pipecat.cli.commands.eval import (
    _build_selected_runs,
    _expected_call_names,
    _nearest_manifest,
    _select_scenarios,
    _warn_unregistered_tools,
)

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
        runs = _build_selected_runs(_select_scenarios([Path("scenarios") / scenario]), "ws://x")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            _warn_unregistered_tools(runs, Path(bot))
        return out.getvalue()

    def test_expected_call_names_are_deduped_in_order(self):
        runs = _build_selected_runs(_select_scenarios([Path("scenarios/s.yaml")]), "ws://x")
        self.assertEqual(
            _expected_call_names(runs[0].loaded), ["get_current_weather", "get_forecast"]
        )

    def test_no_manifest_nearby_is_silent(self):
        self.assertEqual(self._warn("s.yaml", "wrong_bot.py"), "")

    def test_an_unpaired_bot_warns(self):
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

    def test_the_manifest_is_found_up_from_the_scenario(self):
        (self.base / "manifest.yaml").write_text(MANIFEST)
        self.assertEqual(
            _nearest_manifest(self.base / "scenarios" / "s.yaml"), self.base / "manifest.yaml"
        )

    def test_a_broken_manifest_warns_about_nothing(self):
        (self.base / "manifest.yaml").write_text("suite:\n  - bot: [not a mapping\n")
        self.assertEqual(self._warn("s.yaml", "wrong_bot.py"), "")


if __name__ == "__main__":
    unittest.main()
