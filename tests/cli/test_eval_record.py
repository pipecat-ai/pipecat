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
from types import SimpleNamespace
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult
from pipecat.evals.suite import EvalRun

SCENARIO = "name: s\nscenarios:\n  - name: a\n    turns: []\n"
MANIFEST = "suite:\n  - bot: bot.py\n    scenarios: [s]\n"
AUDIO_WARNING = (
    "`--audio` is deprecated since 1.18.0 and will be removed in 2.0.0. Use `--record` instead."
)


def _session_class(started: list):
    """A stand-in for ``EvalSession`` that appends the params each session starts with."""

    class _Session:
        @classmethod
        def from_scenario(cls, scenario, bot_url, *, params, **kwargs):
            started.append(params)
            return cls()

        def add_event_handler(self, name, handler):
            pass

        async def run(self):
            return EvalScriptResult(scenario_name="a", passed=True)

    return _Session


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
        self.logs = str(self.base / "logs")

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args: str):
        """Invoke ``pipecat eval`` with stand-in sessions and bots, recording its warnings.

        Sets ``self.params``, the params of every session started.
        """
        self.params: list = []
        with (
            mock.patch("pipecat.cli.commands.eval.EvalSession", _session_class(self.params)),
            mock.patch("pipecat.cli.commands.eval.spawn_bot", mock.AsyncMock()),
            mock.patch("pipecat.cli.commands.eval.stop_bot", mock.AsyncMock()),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = CliRunner().invoke(eval_app, list(args))
        self.warnings = [str(w.message) for w in caught if w.category is DeprecationWarning]
        return result

    def record_paths(self) -> list[str | None]:
        """Where each session started was told to record, None when it wasn't."""
        return [params.record_path for params in self.params]


class TestRunRecord(_Dir):
    def run_cmd(self, *flags: str) -> list[str | None]:
        result = self.invoke("run", str(self.scenario), "--logs-dir", self.logs, *flags)
        self.assertEqual(result.exit_code, 0, result.output)
        return self.record_paths()

    def test_record_records_into_record_dir(self):
        self.assertEqual(
            self.run_cmd("--record", "--record-dir", "rec"), [str(Path("rec") / "s__a.wav")]
        )
        self.assertEqual(self.warnings, [])

    def test_off_by_default(self):
        self.assertEqual(self.run_cmd(), [None])

    def test_short_audio_flag_still_records_and_warns(self):
        [path] = self.run_cmd("-a")
        self.assertIsNotNone(path)
        self.assertIn(AUDIO_WARNING, self.warnings)

    def test_audio_still_records_and_warns(self):
        [path] = self.run_cmd("--audio")
        self.assertIsNotNone(path)
        self.assertIn(AUDIO_WARNING, self.warnings)

    def test_audio_and_record_together_agree(self):
        [path] = self.run_cmd("--audio", "--record")
        self.assertIsNotNone(path)


class _ManifestCommand(_Dir):
    """Runs a manifest command with a stand-in manifest and suite."""

    def manifest_cmd(self, *args: str):
        """Invoke ``args`` and return the CLI result and the manifest's ``load`` kwargs."""
        runs_dir = self.base / "runs"
        done = EvalRun(bot="bot.py", scenario="s/a", scenario_path=self.scenario)
        done.result = EvalScriptResult(scenario_name="s/a", passed=True)
        done.status = "done"

        class _Suite:
            def __init__(self, manifest):
                self.runs = [done]

            def filter(self, **kwargs):
                return self.runs

            def add_event_handler(self, name, handler):
                pass

            async def run(self, *args, **kwargs):
                pass

        with (
            mock.patch("pipecat.cli.commands.eval.EvalManifest") as manifest,
            mock.patch("pipecat.cli.commands.eval.EvalSuite", _Suite),
        ):
            manifest.load.return_value = SimpleNamespace(
                runs_dir=runs_dir, record=True, concurrency=1
            )
            result = self.invoke(*args)
        return result, manifest.load.call_args.kwargs


class TestRunManifestRecord(_ManifestCommand):
    def test_manifest_takes_record(self):
        result, load = self.manifest_cmd("run", str(self.manifest), "--record")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(load["record"])

    def test_manifest_audio_warns(self):
        result, load = self.manifest_cmd("run", str(self.manifest), "-a")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(load["record"])
        self.assertIn(AUDIO_WARNING, self.warnings)


class TestSuiteRecord(_ManifestCommand):
    def suite_cmd(self, *flags: str):
        result, load = self.manifest_cmd("suite", str(self.manifest), *flags)
        self.assertEqual(result.exit_code, 0, result.output)
        return load

    def test_record(self):
        self.assertTrue(self.suite_cmd("--record")["record"])
        self.assertNotIn(AUDIO_WARNING, self.warnings)

    def test_audio_warns(self):
        self.assertTrue(self.suite_cmd("--audio")["record"])
        self.assertIn(AUDIO_WARNING, self.warnings)


class TestCompareRecord(_Dir):
    def compare_cmd(self, *flags: str):
        return self.invoke(
            "compare",
            str(self.scenario),
            "--bot",
            str(self.bot_a),
            "--bot",
            str(self.bot_b),
            "--logs-dir",
            self.logs,
            *flags,
        )

    def test_record(self):
        result = self.compare_cmd("--record", "--record-dir", "rec")
        self.assertEqual(result.exit_code, 0, result.output)
        # Each variant records into rec/, its label keeping the files apart.
        self.assertEqual(
            self.record_paths(),
            [str(Path("rec") / "s__a.bot_a.wav"), str(Path("rec") / "s__a.bot_b.wav")],
        )

    def test_audio_is_gone(self):
        for flag in ("-a", "--audio"):
            result = self.compare_cmd(flag)
            self.assertEqual(result.exit_code, 2, result.output)
            self.assertEqual(self.params, [])


class TestHelp(_Dir):
    def test_record_dir_help_names_record(self):
        for command in ("run", "compare"):
            result = CliRunner().invoke(eval_app, [command, "--help"], terminal_width=200)
            self.assertIn("--record", result.output)
            self.assertNotIn("--audio recordings", result.output)


if __name__ == "__main__":
    unittest.main()
