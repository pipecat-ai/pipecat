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

from pipecat.cli.commands import eval as eval_cmd
from pipecat.cli.commands.eval import eval_app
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

    def run_cmd(self, *args: str):
        with (
            mock.patch.object(eval_cmd, "_run_scenarios_all", mock.AsyncMock()) as run_all,
            mock.patch.object(eval_cmd, "_finalize_evals", return_value=0),
        ):
            result = CliRunner().invoke(eval_app, ["run", *args])
        runs = run_all.call_args.args[0] if run_all.call_args else []
        return result, runs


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
        loaded = runs[0].loaded
        self.assertEqual([ear["service"] for ear in loaded.transcriber], ["moonshine", "deepgram"])
        self.assertEqual(loaded.judge, {"service": "ollama"})
        self.assertIn("moonshine/small-streaming + deepgram/nova-3", result.output)
        self.assertNotIn("--jury:", result.output)

    def test_without_the_flag_the_jury_file_is_ignored(self):
        (self.sub / JURY_FILE).write_text(JURY)
        result, runs = self.run_cmd(str(self.audio))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(runs[0].loaded.transcriber, {"service": "moonshine"})

    def test_no_jury_file_says_so_and_runs_unchanged(self):
        result, runs = self.run_cmd(str(self.audio), "--jury")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("--jury: no jury file found (searched", result.output)
        self.assertIn(str(self.sub / JURY_FILE), result.output)
        self.assertIn("with its own judge", result.output)
        self.assertEqual(runs[0].loaded.transcriber, {"service": "moonshine"})

    def test_a_text_scenario_keeps_its_judge(self):
        (self.sub / JURY_FILE).write_text(JURY)
        result, runs = self.run_cmd(str(self.text), "--jury")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("judges the bot's text, not its audio", result.output)
        self.assertIsNone(runs[0].loaded.transcriber)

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
        with (
            mock.patch.object(eval_cmd, "_run_compare_sequential", mock.AsyncMock()) as seq,
            mock.patch.object(eval_cmd, "_finalize_evals", return_value=0),
        ):
            result = CliRunner().invoke(
                eval_app, ["compare", str(self.audio), str(self.text), *bots, "--jury"]
            )
        self.assertIn(result.exit_code, (0, 1), result.output)
        self.assertEqual(result.output.count("--jury: no jury file found"), 1)
        (self.sub / JURY_FILE).write_text(JURY)
        with (
            mock.patch.object(eval_cmd, "_run_compare_sequential", mock.AsyncMock()) as seq,
            mock.patch.object(eval_cmd, "_finalize_evals", return_value=0),
        ):
            result = CliRunner().invoke(eval_app, ["compare", str(self.audio), *bots, "--jury"])
        variant_runs = seq.call_args.args[0]
        for _, runs in variant_runs:
            self.assertIsInstance(runs[0].loaded.transcriber, list)
