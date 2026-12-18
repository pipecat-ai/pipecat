#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval list`` and ``pipecat eval run`` resolving scenario names."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult

SCRIPTED = (
    "name: greeting\nscenarios:\n  - name: hello\n    turns: []\n  - name: bye\n    turns: []\n"
)
RUBRIC = "name: polite\nscenarios:\n  - name: tone\n    success: the bot is polite\n"
MIXED = (
    "name: mixed\nscenarios:\n  - name: s\n    turns: []\n"
    "  - name: t\n    persona: a diner\n    goal: book\n    success: booked\n"
)
LIST_FRAGMENT = "- user: hi\n  expect:\n    - event: response\n"


class _InTmpCwd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self._cwd = os.getcwd()
        os.chdir(self.base)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def write(self, rel: str, text: str) -> Path:
        path = self.base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path


class TestList(_InTmpCwd):
    def test_no_roots_is_an_error_with_hint(self):
        result = CliRunner().invoke(eval_app, ["list"])
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("evals/", result.output)

    def test_lists_default_roots_one_line_per_file(self):
        self.write("evals/hi.yaml", SCRIPTED)
        self.write("scenarios/polite.yaml", RUBRIC)
        result = CliRunner().invoke(eval_app, ["list"])
        self.assertEqual(result.exit_code, 0, result.output)
        lines = result.output.strip().splitlines()
        self.assertEqual(len(lines), 2, result.output)
        self.assertEqual(lines[0].split(), ["scripted", "evals/hi.yaml"])
        self.assertEqual(lines[1].split()[:2], ["rubric", "scenarios/polite.yaml"])
        self.assertIn("judge only", lines[1])
        self.assertNotIn("greeting", result.output)
        # Columns align.
        self.assertEqual(lines[0].index("evals/"), lines[1].index("scenarios/"))

    def test_mixed_kind_file_shows_both_kinds(self):
        self.write("evals/mixed.yaml", MIXED)
        result = CliRunner().invoke(eval_app, ["list"])
        self.assertEqual(result.exit_code, 0, result.output)
        lines = result.output.strip().splitlines()
        self.assertEqual(len(lines), 1, result.output)
        self.assertEqual(lines[0].split(), ["scripted,simulation", "evals/mixed.yaml"])

    def test_list_fragment_is_not_listed(self):
        self.write("evals/hi.yaml", SCRIPTED)
        self.write("evals/turns/accepted.yaml", LIST_FRAGMENT)
        result = CliRunner().invoke(eval_app, ["list"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotIn("accepted", result.output)
        self.assertNotIn("error", result.output)

    def test_explicit_dir(self):
        self.write("evals/hi.yaml", SCRIPTED)
        self.write("other/polite.yaml", RUBRIC)
        result = CliRunner().invoke(eval_app, ["list", "other"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("polite.yaml", result.output)
        self.assertNotIn("hi.yaml", result.output)

    def test_missing_explicit_dir(self):
        result = CliRunner().invoke(eval_app, ["list", "nope"])
        self.assertEqual(result.exit_code, 2, result.output)

    def test_broken_file_shows_error(self):
        self.write("evals/broken.yaml", "name: broken\nscenarios: []\n")
        result = CliRunner().invoke(eval_app, ["list"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("broken", result.output)
        self.assertIn("error", result.output)


class TestRunByName(_InTmpCwd):
    def setUp(self):
        super().setUp()
        self.scenario = self.write("evals/hi.yaml", SCRIPTED)
        self.seen: list = []

    def invoke(self, *args: str):
        seen = self.seen

        class _Session:
            """Stand-in for EvalSession: records each scenario started and passes it."""

            def __init__(self, loaded):
                self.loaded = loaded

            @classmethod
            def from_scenario(cls, loaded, url, **kwargs):
                seen.append(loaded.name)
                return cls(loaded)

            def add_event_handler(self, name, handler):
                pass

            async def run(self):
                return EvalScriptResult(scenario_name=self.loaded.name, passed=True)

        with mock.patch("pipecat.cli.commands.eval.EvalSession", _Session):
            return CliRunner().invoke(eval_app, ["run", *args, "--logs-dir", "logs"])

    def test_file_name_runs_every_scenario(self):
        result = self.invoke("greeting")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.seen, ["greeting/hello", "greeting/bye"])

    def test_file_slash_scenario_runs_one(self):
        result = self.invoke("greeting/bye")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.seen, ["greeting/bye"])

    def test_ambiguous_name(self):
        self.write("evals/more/greeting.yaml", SCRIPTED.replace("greeting", "other"))
        result = self.invoke("greeting")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("ambiguous", result.output)
        self.assertEqual(self.seen, [])

    def test_unknown_name(self):
        result = self.invoke("nope")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("pipecat eval list", result.output)
        self.assertEqual(self.seen, [])

    def test_path_still_works(self):
        result = self.invoke("evals/hi.yaml")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(self.seen), 2)


if __name__ == "__main__":
    unittest.main()
