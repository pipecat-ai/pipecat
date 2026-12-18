#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval run``'s manifest detection, ``-r`` against a fixed bot, and ``suite``."""

import contextlib
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult, EvalSimulationResult
from pipecat.evals.suite import EvalRun

SCENARIO = "name: s\nscenarios:\n  - name: a\n    turns: []\n  - name: b\n    turns: []\n"
SIMULATION = (
    "name: sim\nscenarios:\n  - name: book\n    persona: a caller\n    goal: book a table\n"
    "    success: booked\n    runs: 5\n"
)
MANIFEST = "suite:\n  - bot: bot.py\n    scenarios: [s]\n"


class _Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.manifest = self.base / "manifest.yaml"
        self.manifest.write_text(MANIFEST)
        self.scenario = self.base / "s.yaml"
        self.scenario.write_text(SCENARIO)
        self.simulation = self.base / "sim.yaml"
        self.simulation.write_text(SIMULATION)

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args: str):
        with contextlib.chdir(self.base):
            return CliRunner().invoke(eval_app, list(args))


class _ManifestHarness(_Dir):
    """Runs ``pipecat eval run|suite <manifest>`` with a stand-in manifest and suite.

    ``self.load`` is the manifest's ``load`` mock, ``self.filters`` the kwargs the
    suite was filtered with, and ``self.suite_runs`` the args and kwargs of each
    suite run. The suite's runs are ``self.runs``, already finished.
    """

    def setUp(self):
        super().setUp()
        self.runs = [self.finished("s/a", passed=True)]
        self.filters: list[dict] = []
        self.suite_runs: list[tuple] = []

    def finished(self, scenario: str, *, passed: bool) -> EvalRun:
        run = EvalRun(bot="bot.py", scenario=scenario, scenario_path=self.scenario)
        run.result = EvalScriptResult(scenario_name=scenario, passed=passed)
        run.status = "done"
        return run

    def invoke(self, *args: str):
        harness = self

        class _Suite:
            def __init__(self, manifest):
                self.runs = harness.runs

            def filter(self, **kwargs):
                harness.filters.append(kwargs)
                return self.runs

            def add_event_handler(self, name, handler):
                pass

            async def run(self, *args, **kwargs):
                harness.suite_runs.append((args, kwargs))

        with (
            mock.patch("pipecat.cli.commands.eval.EvalManifest") as manifest,
            mock.patch("pipecat.cli.commands.eval.EvalSuite", _Suite),
        ):
            manifest.load.side_effect = lambda path, **kwargs: SimpleNamespace(
                runs_dir=kwargs["runs_dir"], record=False, concurrency=1
            )
            self.load = manifest.load
            return super().invoke(*args)


class TestRunDetectsManifest(_ManifestHarness):
    def test_a_manifest_runs_as_a_suite(self):
        result = self.invoke("run", str(self.manifest), "-p", "bot", "-r", "3", "-t", "5")
        self.assertEqual(result.exit_code, 0, result.output)
        self.load.assert_called_once()
        self.assertEqual(self.load.call_args.args[0], self.manifest)
        self.assertEqual(self.load.call_args.kwargs["repeat"], 3)
        self.assertEqual(self.filters, [{"pattern": "bot", "scenario": None, "kind": None}])
        [(_, kwargs)] = self.suite_runs
        self.assertEqual(kwargs["params"].default_timeout_ms, 5000)

    def test_runs_dir_and_name_still_reach_the_manifest(self):
        result = self.invoke("run", str(self.manifest), "--runs-dir", "out", "--name", "nightly")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.load.call_args.kwargs["runs_dir"], Path("out"))
        [(args, kwargs)] = self.suite_runs
        self.assertEqual(Path(args[0]), Path("out/nightly/logs"))
        self.assertEqual(Path(kwargs["results_path"]), Path("out/nightly/results.jsonl"))

    def test_the_manifest_exit_code_is_the_commands(self):
        self.runs = [self.finished("s/a", passed=False)]
        result = self.invoke("run", str(self.manifest))
        self.assertEqual(result.exit_code, 1, result.output)

    def test_a_manifest_mixed_with_scenarios_is_rejected(self):
        result = self.invoke("run", str(self.manifest), str(self.scenario))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("manifest", result.output)
        self.load.assert_not_called()

    def test_manifest_only_flags_are_rejected_with_scenarios(self):
        for flag, value in (
            ("-p", "x"),
            ("--kind", "script"),
            ("-c", "2"),
            ("--spawn", "x {bot}"),
            ("--base-port", "7900"),
        ):
            result = self.invoke("run", str(self.scenario), flag, value)
            self.assertEqual(result.exit_code, 2, f"{flag}: {result.output}")
            self.assertIn("manifest", result.output, flag)

    def test_against_is_rejected_with_scenario_paths(self):
        result = self.invoke("run", str(self.scenario), "--against", "a")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("subject", result.output)

    def test_scenario_only_flags_are_rejected_with_a_manifest(self):
        result = self.invoke("run", str(self.manifest), "--bot-url", "ws://x/ws")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--bot-url", result.output)
        self.load.assert_not_called()


class TestRepeatAgainstAFixedBot(_Dir):
    """``run <scenario> -r N``: each scenario runs N times against the same bot."""

    def setUp(self):
        super().setUp()
        self.logs = self.base / "logs"
        # (scenario, attempt) of every session started, in order.
        self.started: list[tuple[str, int]] = []

    def run_cmd(self, *args: str, fails=lambda scenario, attempt: False):
        """Invoke ``pipecat eval run`` with stand-in sessions.

        A session fails when ``fails(scenario, attempt)``, and passes otherwise.
        """
        started = self.started

        class _Session:
            @classmethod
            def from_scenario(cls, scenario, bot_url, *, params, **kwargs):
                started.append((scenario.name, params.attempt))
                session = cls()
                session.passed = not fails(scenario.name, params.attempt)
                session.simulation = hasattr(scenario, "persona")
                return session

            def add_event_handler(self, name, handler):
                pass

            async def run(self):
                if self.simulation:
                    return EvalSimulationResult(simulation_name="sim", succeeded=self.passed)
                return EvalScriptResult(scenario_name="s", passed=self.passed, debug_log=["t"])

        with mock.patch("pipecat.cli.commands.eval.EvalSession", _Session):
            return self.invoke("run", *args, "--logs-dir", str(self.logs))

    def log_files(self, suffix: str) -> list[str]:
        return sorted(p.name.removesuffix(suffix) for p in self.logs.glob(f"*{suffix}"))

    def test_runs_expand_attempt_major_with_numbered_logs(self):
        result = self.run_cmd(str(self.scenario), "-r", "3")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            self.started,
            [("s/a", 1), ("s/b", 1), ("s/a", 2), ("s/b", 2), ("s/a", 3), ("s/b", 3)],
        )
        self.assertEqual(
            self.log_files(".eval.log"),
            [f"s__{s}__{n:03d}" for s in "ab" for n in (1, 2, 3)],
        )

    def test_without_repeat_each_scenario_runs_once_with_plain_logs(self):
        result = self.run_cmd(str(self.scenario))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.started, [("s/a", 1), ("s/b", 1)])
        self.assertEqual(self.log_files(".eval.log"), ["s__a", "s__b"])

    def test_a_repeated_run_reports_rates_and_failures_are_data(self):
        result = self.run_cmd(
            str(self.scenario), "-r", "2", fails=lambda s, attempt: s == "s/b" and attempt == 2
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("s/b #2", result.output)
        self.assertIn("3/4 passed", result.output)
        self.assertNotIn("results.jsonl", result.output)

    def test_a_single_attempt_failure_is_a_verdict(self):
        result = self.run_cmd(str(self.scenario), "-r", "1", fails=lambda s, attempt: s == "s/b")
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(self.log_files(".eval.log"), ["s__a", "s__b"])

    def test_a_simulation_repeats_instead_of_its_own_runs(self):
        result = self.run_cmd(
            str(self.simulation), "-r", "3", fails=lambda s, attempt: attempt == 1
        )
        # The sweep measures a rate, so a failed attempt is data, not a break.
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.started, [("sim/book", 1), ("sim/book", 2), ("sim/book", 3)])
        self.assertEqual(
            self.log_files(".conversation.json"),
            ["sim__book__001", "sim__book__002", "sim__book__003"],
        )

    def test_a_file_that_failed_to_load_stays_one_failing_run(self):
        broken = self.base / "broken.yaml"
        broken.write_text("name: broken\nscenarios: [\n")
        result = self.run_cmd(str(broken), str(self.scenario), "-r", "2")
        # Every attempt that ran passed; the load failure is not a sweep, so it breaks.
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(self.started, [("s/a", 1), ("s/b", 1), ("s/a", 2), ("s/b", 2)])
        self.assertIn("broken #1", result.output)
        self.assertNotIn("broken #2", result.output)
        self.assertIn("4/5 passed", result.output)


class TestSuiteCommand(_ManifestHarness):
    def test_suite_forwards_to_run_without_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = self.invoke("suite", str(self.manifest), "-s", "a")
        self.assertEqual(result.exit_code, 0, result.output)
        self.load.assert_called_once()
        self.assertEqual(self.filters[0]["scenario"], "a")
        self.assertEqual([str(w.message) for w in caught if w.category is DeprecationWarning], [])


if __name__ == "__main__":
    unittest.main()
