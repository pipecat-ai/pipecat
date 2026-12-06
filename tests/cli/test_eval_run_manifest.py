#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval run``'s manifest detection, ``-r`` against a fixed bot, and ``suite``."""

import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands.eval import _log_stem, _repeat_runs, eval_app
from pipecat.evals.results import EvalScriptResult, EvalSimulationResult
from pipecat.evals.scenario import EvalKind
from pipecat.evals.suite import EvalRun
from pipecat.utils import deprecation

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
        return CliRunner().invoke(eval_app, list(args))


class TestRunDetectsManifest(_Dir):
    def test_a_manifest_runs_as_a_suite(self):
        with mock.patch("pipecat.cli.commands.eval._run_manifest", return_value=0) as run:
            result = self.invoke("run", str(self.manifest), "-p", "bot", "-r", "3", "-t", "5")
        self.assertEqual(result.exit_code, 0, result.output)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], self.manifest)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["pattern"], "bot")
        self.assertEqual(kwargs["repeat"], 3)
        self.assertEqual(kwargs["timeout"], 5)

    def test_runs_dir_and_name_still_reach_the_manifest(self):
        with mock.patch("pipecat.cli.commands.eval._run_manifest", return_value=0) as run:
            result = self.invoke(
                "run", str(self.manifest), "--runs-dir", "out", "--name", "nightly"
            )
        self.assertEqual(result.exit_code, 0, result.output)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["runs_dir"], Path("out"))
        self.assertEqual(kwargs["name"], "nightly")

    def test_the_manifest_exit_code_is_the_commands(self):
        with mock.patch("pipecat.cli.commands.eval._run_manifest", return_value=1):
            result = self.invoke("run", str(self.manifest))
        self.assertEqual(result.exit_code, 1, result.output)

    def test_a_manifest_mixed_with_scenarios_is_rejected(self):
        with mock.patch("pipecat.cli.commands.eval._run_manifest") as run:
            result = self.invoke("run", str(self.manifest), str(self.scenario))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("manifest", result.output)
        run.assert_not_called()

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
        with mock.patch("pipecat.cli.commands.eval._run_manifest") as run:
            result = self.invoke("run", str(self.manifest), "--bot-url", "ws://x/ws")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--bot-url", result.output)
        run.assert_not_called()


def _run(kind: EvalKind = EvalKind.SCRIPT, **kwargs) -> EvalRun:
    fields = {"bot": "ws://bot", "scenario": "s/a", "scenario_path": Path("s.yaml"), **kwargs}
    return EvalRun(kind=kind, **fields)


class TestRepeatAgainstAFixedBot(_Dir):
    def test_runs_expand_attempt_major(self):
        runs = _repeat_runs([_run(), _run(scenario="s/b")], 3)
        self.assertEqual(len(runs), 6)
        self.assertEqual(
            [(r.scenario, r.attempt) for r in runs],
            [("s/a", 1), ("s/b", 1), ("s/a", 2), ("s/b", 2), ("s/a", 3), ("s/b", 3)],
        )
        self.assertTrue(all(r.attempts == 3 and r.sweep for r in runs))

    def test_a_simulation_runs_repeat_times_instead_of_its_own_runs(self):
        runs = _repeat_runs([_run(EvalKind.SIMULATION, attempts=5)], 2)
        self.assertEqual([r.attempt for r in runs], [1, 2])
        self.assertTrue(all(r.attempts == 2 and r.sweep for r in runs))

    def test_a_file_that_failed_to_load_stays_one_failing_run(self):
        broken = _run(status="done", error="failed to load: x")
        runs = _repeat_runs([broken, _run(scenario="s/b")], 2)
        self.assertEqual([r.scenario for r in runs], ["s/a", "s/b", "s/b"])
        self.assertEqual(runs[0].attempts, 1)
        self.assertFalse(runs[0].sweep)

    def test_no_repeat_leaves_runs_alone(self):
        runs = [_run()]
        self.assertIs(_repeat_runs(runs, None), runs)

    def test_attempt_logs_are_numbered(self):
        self.assertEqual(_log_stem(_run()), "s__a")
        self.assertEqual(_log_stem(_run(attempt=2, attempts=3)), "s__a__002")

    def test_a_repeated_run_reports_rates_and_failures_are_data(self):
        async def fake_execute(run, **kwargs):
            # Attempt 2 of s/b fails; everything else passes.
            passed = not (run.scenario == "s/b" and run.attempt == 2)
            run.result = EvalScriptResult(scenario_name=run.scenario, passed=passed)
            run.status = "done"

        with mock.patch("pipecat.cli.commands.eval._execute_scenario", fake_execute):
            result = self.invoke("run", str(self.scenario), "-r", "2", "--logs-dir", str(self.base))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("s/b #2", result.output)
        self.assertIn("3/4 passed", result.output)
        self.assertNotIn("results.jsonl", result.output)

    def test_a_simulation_repeats_against_a_fixed_bot(self):
        seen: list[tuple[int, int]] = []

        async def fake_execute(run, **kwargs):
            seen.append((run.attempt, run.attempts))
            run.result = EvalSimulationResult(simulation_name=run.scenario, succeeded=True)
            run.status = "done"

        with mock.patch("pipecat.cli.commands.eval._execute_scenario", fake_execute):
            result = self.invoke(
                "run", str(self.simulation), "-r", "3", "--logs-dir", str(self.base)
            )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])


class TestSuiteIsDeprecated(_Dir):
    def test_suite_forwards_to_run_and_warns(self):
        deprecation._warned_sites.clear()
        with mock.patch("pipecat.cli.commands.eval._run_manifest", return_value=0) as run:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = self.invoke("suite", str(self.manifest), "-s", "a")
        self.assertEqual(result.exit_code, 0, result.output)
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["scenario"], "a")
        messages = [str(w.message) for w in caught if w.category is DeprecationWarning]
        self.assertIn(
            "`pipecat eval suite` is deprecated since 1.18.0 and will be removed in 2.0.0. "
            "Use `pipecat eval run` instead.",
            messages,
        )


if __name__ == "__main__":
    unittest.main()
