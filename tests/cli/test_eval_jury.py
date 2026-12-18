#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval``'s ``--jury`` flag and its jury file discovery."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult
from pipecat.evals.scenario import JURY_FILE, jury_search_paths

AUDIO_SCENARIO = """\
name: s
judge:
  modality: audio
  transcription: {service: moonshine}
scenarios:
  - name: a
    turns:
      - user: hi
        expect:
          - event: response
"""
TEXT_SCENARIO = """\
name: t
scenarios:
  - name: a
    turns:
      - user: hi
        expect:
          - event: response
"""
JURY = """\
modality: audio
eval:
  service: ollama
transcription:
  - service: moonshine
    model: small-streaming
  - service: deepgram
    model: nova-3
"""
MANIFEST = "suite:\n  - bot: bot.py\n    scenarios: [s]\n"


def _session_class(started: list):
    """A stand-in for ``EvalSession`` that appends each scenario it is started with."""

    class _Session:
        @classmethod
        def from_scenario(cls, scenario, bot_url, **kwargs):
            started.append(scenario)
            return cls()

        def add_event_handler(self, name, handler):
            pass

        async def run(self):
            return EvalScriptResult(scenario_name="a", passed=True)

    return _Session


class _Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.sub = self.base / "evals" / "scripted"
        self.sub.mkdir(parents=True)
        self.audio = self.sub / "s.yaml"
        self.audio.write_text(AUDIO_SCENARIO)
        self.text = self.sub / "t.yaml"
        self.text.write_text(TEXT_SCENARIO)
        self._cwd = os.getcwd()
        os.chdir(self.base)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def invoke(self, *args: str):
        """Invoke ``pipecat eval`` with stand-in sessions and bots.

        Returns the CLI result and the scenarios the sessions were started with.
        """
        started: list = []
        with (
            mock.patch("pipecat.cli.commands.eval.EvalSession", _session_class(started)),
            mock.patch("pipecat.cli.commands.eval.spawn_bot", mock.AsyncMock()),
            mock.patch("pipecat.cli.commands.eval.stop_bot", mock.AsyncMock()),
        ):
            result = CliRunner().invoke(eval_app, [*args, "--logs-dir", str(self.base / "logs")])
        return result, started

    def run_cmd(self, *args: str):
        return self.invoke("run", *args)


class TestJurySearchPaths(_Dir):
    def test_scenario_dir_then_parents_up_to_cwd(self):
        self.assertEqual(
            jury_search_paths(self.audio, self.base),
            [
                self.sub / JURY_FILE,
                self.base / "evals" / JURY_FILE,
                self.base / JURY_FILE,
            ],
        )

    def test_a_scenario_outside_cwd_searches_its_own_dir(self):
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        self.assertEqual(jury_search_paths(self.audio, elsewhere), [self.sub / JURY_FILE])


class TestRunJury(_Dir):
    def test_the_nearest_jury_file_replaces_the_judge(self):
        (self.base / "evals" / JURY_FILE).write_text(JURY)
        result, runs = self.run_cmd(str(self.audio), "--jury")
        self.assertEqual(result.exit_code, 0, result.output)
        loaded = runs[0]
        self.assertEqual([ear["service"] for ear in loaded.transcriber], ["moonshine", "deepgram"])
        self.assertEqual(loaded.judge, {"service": "ollama"})
        self.assertIn("moonshine/small-streaming + deepgram/nova-3", result.output)
        self.assertNotIn("--jury:", result.output)

    def test_without_the_flag_the_jury_file_is_ignored(self):
        (self.sub / JURY_FILE).write_text(JURY)
        result, runs = self.run_cmd(str(self.audio))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(runs[0].transcriber, {"service": "moonshine"})

    def test_no_jury_file_says_so_and_runs_unchanged(self):
        result, runs = self.run_cmd(str(self.audio), "--jury")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("--jury: no jury file found (searched", result.output)
        self.assertIn(str(self.sub / JURY_FILE), result.output)
        self.assertIn("with its own judge", result.output)
        self.assertEqual(runs[0].transcriber, {"service": "moonshine"})

    def test_a_text_scenario_keeps_its_judge(self):
        (self.sub / JURY_FILE).write_text(JURY)
        result, runs = self.run_cmd(str(self.text), "--jury")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("judges the bot's text, not its audio", result.output)
        self.assertIsNone(runs[0].transcriber)

    def test_a_text_jury_file_is_an_error(self):
        (self.sub / JURY_FILE).write_text("modality: text\n")
        result, _ = self.run_cmd(str(self.audio), "--jury")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("jury file", result.output)

    def test_a_manifest_rejects_the_flag(self):
        manifest = self.base / "manifest.yaml"
        manifest.write_text(MANIFEST)
        result = CliRunner().invoke(eval_app, ["run", str(manifest), "--jury"])
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--jury", result.output)

    def test_suite_has_no_jury_flag(self):
        manifest = self.base / "manifest.yaml"
        manifest.write_text(MANIFEST)
        result = CliRunner().invoke(eval_app, ["suite", str(manifest), "--jury"])
        self.assertEqual(result.exit_code, 2, result.output)


class TestCompareJury(_Dir):
    def test_every_variant_is_judged_by_the_jury_and_the_message_prints_once(self):
        bots = []
        for name in ("a", "b"):
            bot = self.base / f"{name}.py"
            bot.write_text("")
            bots += ["--bot", str(bot)]
        result, _ = self.invoke("compare", str(self.audio), str(self.text), *bots, "--jury")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.output.count("--jury: no jury file found"), 1)
        (self.sub / JURY_FILE).write_text(JURY)
        result, started = self.invoke("compare", str(self.audio), *bots, "--jury")
        self.assertEqual(result.exit_code, 0, result.output)
        # One session per variant, each judged by the jury's two ears.
        self.assertEqual(len(started), 2)
        for scenario in started:
            self.assertIsInstance(scenario.transcriber, list)
