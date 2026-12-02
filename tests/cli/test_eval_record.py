#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval``'s ``--record`` flag and the deprecated ``-a/--audio``."""

import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands import eval as eval_cmd
from pipecat.cli.commands.eval import eval_app
from pipecat.utils import deprecation

SCENARIO = "name: s\nscenarios:\n  - name: a\n    turns: []\n"
MANIFEST = "suite:\n  - bot: bot.py\n    scenarios: [s]\n"
AUDIO_WARNING = (
    "`--audio` is deprecated since 1.18.0 and will be removed in 2.0.0. Use `--record` instead."
)


class _Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.scenario = self.base / "s.yaml"
        self.scenario.write_text(SCENARIO)
        self.manifest = self.base / "manifest.yaml"
        self.manifest.write_text(MANIFEST)
        self.bot_a = self.base / "bot_a.py"
        self.bot_b = self.base / "bot_b.py"
        for bot in (self.bot_a, self.bot_b):
            bot.write_text("")

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args: str):
        deprecation._warned_sites.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = CliRunner().invoke(eval_app, list(args))
        self.warnings = [str(w.message) for w in caught if w.category is DeprecationWarning]
        return result


class TestRunRecord(_Dir):
    def run_cmd(self, *flags: str):
        with (
            mock.patch.object(eval_cmd, "_run_scenarios_all", mock.AsyncMock()) as run_all,
            mock.patch.object(eval_cmd, "_finalize_evals", return_value=0),
        ):
            result = self.invoke("run", str(self.scenario), *flags)
        self.assertEqual(result.exit_code, 0, result.output)
        return run_all.call_args.kwargs

    def test_record_records_into_record_dir(self):
        kwargs = self.run_cmd("--record", "--record-dir", "rec")
        self.assertTrue(kwargs["record"])
        self.assertEqual(kwargs["record_dir"], "rec")
        self.assertEqual(self.warnings, [])

    def test_off_by_default(self):
        self.assertFalse(self.run_cmd()["record"])

    def test_audio_still_records_and_warns(self):
        for flag in ("-a", "--audio"):
            self.assertTrue(self.run_cmd(flag)["record"])
            self.assertIn(AUDIO_WARNING, self.warnings)

    def test_audio_and_record_together_agree(self):
        self.assertTrue(self.run_cmd("--audio", "--record")["record"])

    def test_manifest_takes_record(self):
        with mock.patch.object(eval_cmd, "_run_manifest", return_value=0) as run:
            result = self.invoke("run", str(self.manifest), "--record")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(run.call_args.kwargs["record"])

    def test_manifest_audio_warns(self):
        with mock.patch.object(eval_cmd, "_run_manifest", return_value=0) as run:
            result = self.invoke("run", str(self.manifest), "-a")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(run.call_args.kwargs["record"])
        self.assertIn(AUDIO_WARNING, self.warnings)


class TestSuiteRecord(_Dir):
    def suite_cmd(self, *flags: str):
        with mock.patch.object(eval_cmd, "_run_manifest", return_value=0) as run:
            result = self.invoke("suite", str(self.manifest), *flags)
        self.assertEqual(result.exit_code, 0, result.output)
        return run.call_args.kwargs

    def test_record(self):
        self.assertTrue(self.suite_cmd("--record")["record"])
        self.assertNotIn(AUDIO_WARNING, self.warnings)

    def test_audio_warns(self):
        self.assertTrue(self.suite_cmd("--audio")["record"])
        self.assertIn(AUDIO_WARNING, self.warnings)


class TestCompareRecord(_Dir):
    def compare_cmd(self, *flags: str):
        with mock.patch.object(eval_cmd, "_run_compare_sequential", mock.AsyncMock()) as run:
            result = self.invoke(
                "compare",
                str(self.scenario),
                "--bot",
                str(self.bot_a),
                "--bot",
                str(self.bot_b),
                *flags,
            )
        return result, run

    def test_record(self):
        result, run = self.compare_cmd("--record", "--record-dir", "rec")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(run.call_args.kwargs["record"])
        self.assertEqual(run.call_args.kwargs["record_dir"], "rec")

    def test_audio_is_gone(self):
        for flag in ("-a", "--audio"):
            result, run = self.compare_cmd(flag)
            self.assertEqual(result.exit_code, 2, result.output)
            run.assert_not_called()


class TestHelp(_Dir):
    def test_record_dir_help_names_record(self):
        for command in ("run", "compare"):
            result = CliRunner().invoke(eval_app, [command, "--help"], terminal_width=200)
            self.assertIn("--record", result.output)
            self.assertNotIn("--audio recordings", result.output)


if __name__ == "__main__":
    unittest.main()
