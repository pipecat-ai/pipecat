#
# Copyright (c) 2025-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how `pipecat eval` renders a run's outcome."""

import contextlib
import io
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import typer
from rich.console import Console, ConsoleRenderable
from typer.testing import CliRunner

from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import (
    EvalAssertionFailure,
    EvalScriptResult,
    EvalScriptTurnProgress,
    EvalScriptTurnResult,
    EvalSimulationProgress,
    EvalSimulationResult,
)
from pipecat.evals.scenario import EvalKind
from pipecat.evals.suite import EvalRun

# A scripted scenario file and a simulation file, as `pipecat eval run` loads them.
_SCRIPT = "name: s\nscenarios: [{name: s, turns: []}]\n"
_SIMULATION = (
    "name: book\nsimulator: {service: openai, model: gpt-4o-mini}\nscenarios:\n"
    "  - name: book\n    persona: A diner.\n    goal: Book a table.\n"
    "    success: the bot booked a table\n"
)

# A run's turn tally beside its verdict, e.g. "2/3 turns".
_TALLY = re.compile(r"\d+/\d+ turns")


def _script_result(statuses: list[str]) -> EvalScriptResult:
    """A scripted scenario's result with turns in the given statuses."""
    turns = [EvalScriptTurnResult(turn_index=i, status=s) for i, s in enumerate(statuses)]
    return EvalScriptResult(
        scenario_name="s", passed=all(t.status == "passed" for t in turns), turns=turns
    )


def _simulation_result(succeeded: bool | None) -> EvalSimulationResult:
    """A simulation's result; ``succeeded=None`` is one that errored out."""
    if succeeded is None:
        return EvalSimulationResult(
            simulation_name="book", succeeded=False, error="bot never answered"
        )
    return EvalSimulationResult(
        simulation_name="book",
        succeeded=succeeded,
        reason="judged",
        ended_by="end_call" if succeeded else "max_turns",
    )


def _invoke_run(
    paths: list[Path],
    *,
    result: EvalScriptResult | EvalSimulationResult | None = None,
    progress: tuple = (),
    error: Exception | None = None,
    verbose: bool = False,
):
    """Run ``pipecat eval run`` over ``paths`` with stand-in sessions.

    Each session reports ``progress`` and returns ``result``, or fails to start
    with ``error``. Returns the CLI result and the (scenario, bot URL) of every
    session started, in order.
    """
    started: list[tuple[str, str]] = []

    class _Session:
        def __init__(self):
            self.handlers = []

        @classmethod
        def from_scenario(cls, scenario, bot_url, **kwargs):
            started.append((scenario.name, bot_url))
            if error:
                raise error
            return cls()

        def add_event_handler(self, name, handler):
            self.handlers.append(handler)

        async def run(self):
            for p in progress:
                for handler in self.handlers:
                    handler(self, p)
            return result

    args = ["run", *map(str, paths), "--bot-url", "ws://bot"]
    with (
        tempfile.TemporaryDirectory() as logs,
        patch("pipecat.cli.commands.eval.EvalSession", _Session),
    ):
        cli = CliRunner().invoke(eval_app, [*args, "--logs-dir", logs, *(["-v"] * verbose)])
    return cli, started


def _invoke_suite(runs: list[EvalRun]):
    """Run ``pipecat eval suite`` over ``runs``, already finished; return the CLI result."""

    class _Suite:
        def __init__(self, manifest):
            self.runs = runs

        def filter(self, **kwargs):
            return runs

        def add_event_handler(self, name, handler):
            self.on_update = handler

        async def run(self, *args, **kwargs):
            for run in runs:
                self.on_update(self, run)

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("pipecat.cli.commands.eval.EvalManifest") as manifest,
        patch("pipecat.cli.commands.eval.EvalSuite", _Suite),
    ):
        manifest.load.return_value = SimpleNamespace(
            runs_dir=Path(tmp), record=False, concurrency=1
        )
        return CliRunner().invoke(eval_app, ["suite", "manifest.yaml"])


class _Terminal(io.StringIO):
    """Standard output that reports itself as a terminal, so the suite shows its dashboard."""

    def isatty(self) -> bool:
        return True


def _dashboard(runs: list[EvalRun]) -> ConsoleRenderable:
    """The live dashboard ``pipecat eval suite`` shows on a terminal for ``runs``.

    Every run is in the state the test left it in; the dashboard reads them as
    it renders, so a test can change a run between two renders.
    """
    shown: list[ConsoleRenderable] = []

    class _Live:
        def __init__(self, renderable, **kwargs):
            shown.append(renderable)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

    class _Suite:
        def __init__(self, manifest):
            self.runs = runs

        def filter(self, **kwargs):
            return runs

        async def run(self, *args, **kwargs):
            pass

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch("pipecat.cli.commands.eval.EvalManifest") as manifest,
        patch("pipecat.cli.commands.eval.EvalSuite", _Suite),
        patch("pipecat.cli.commands.eval.Live", _Live),
        contextlib.redirect_stdout(_Terminal()),
    ):
        manifest.load.return_value = SimpleNamespace(
            runs_dir=Path(tmp), record=False, concurrency=1
        )
        typer.main.get_command(eval_app).main(["suite", "manifest.yaml"], standalone_mode=False)
    [dashboard] = shown
    return dashboard


def _scenario(tmp: str, text: str = _SCRIPT, name: str = "s.yaml") -> Path:
    """Write a scenario file in ``tmp``."""
    path = Path(tmp) / name
    path.write_text(text)
    return path


class TestTurnTally(unittest.TestCase):
    def _output(self, result: EvalScriptResult) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            cli, _ = _invoke_run([_scenario(tmp)], result=result)
        return cli.output

    def test_fully_driven_run_is_counted(self):
        self.assertIn("2/3 turns", self._output(_script_result(["passed", "failed", "passed"])))
        # Nothing passing is still a rate worth printing: every turn was scored.
        self.assertIn("0/2 turns", self._output(_script_result(["failed", "failed"])))

    def test_stopped_run_has_no_rate(self):
        # The undriven turns were never attempted, so any fraction over them would
        # read as turns that failed. Where it stopped is in the failure listing.
        for statuses in (["passed", "failed", "not_run"], ["failed", "not_run"]):
            with self.subTest(statuses=statuses):
                self.assertNotRegex(self._output(_script_result(statuses)), _TALLY)

    def test_passing_run_says_nothing(self):
        # The ✓ already says it; a tally beside it would only add noise.
        self.assertNotRegex(self._output(_script_result(["passed", "passed"])), _TALLY)

    def test_run_without_turns(self):
        self.assertNotRegex(self._output(_script_result([])), _TALLY)
        with tempfile.TemporaryDirectory() as tmp:
            cli, _ = _invoke_run([_scenario(tmp)], error=RuntimeError("no bot"))
        self.assertIn("error: RuntimeError: no bot", cli.output)
        self.assertNotRegex(cli.output, _TALLY)


class TestScenarioPathExpansion(unittest.TestCase):
    def test_directory_arguments_expand_in_sorted_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            _scenario(tmp, "name: zeta\nscenarios: [{name: a, turns: []}]\n", "zeta.yaml")
            _scenario(tmp, "name: alpha\nscenarios: [{name: a, turns: []}]\n", "alpha.yaml")
            _scenario(tmp, "not a scenario\n", "notes.txt")

            _, started = _invoke_run([Path(tmp)], result=_script_result([]))

        self.assertEqual([name for name, _ in started], ["alpha/a", "zeta/a"])

    def test_both_yaml_suffixes_are_taken(self):
        """A manifest resolves either suffix, so a directory does too."""
        with tempfile.TemporaryDirectory() as tmp:
            _scenario(tmp, "name: beta\nscenarios: [{name: a, turns: []}]\n", "beta.yml")
            _scenario(tmp, "name: alpha\nscenarios: [{name: a, turns: []}]\n", "alpha.yaml")

            _, started = _invoke_run([Path(tmp)], result=_script_result([]))

        self.assertEqual([name for name, _ in started], ["alpha/a", "beta/a"])

    def test_include_fragments_are_left_out(self):
        """The judge, user, and simulator blocks a directory's scenarios include have no name."""
        with tempfile.TemporaryDirectory() as tmp:
            _scenario(tmp, "name: alpha\nscenarios: [{name: alpha, turns: []}]\n", "alpha.yaml")
            _scenario(tmp, "modality: text\n", "judge_text.yaml")
            _scenario(tmp, "service: openai\n", "simulator.yaml")

            cli, started = _invoke_run([Path(tmp)], result=_script_result([]))

        self.assertEqual(cli.exit_code, 0, cli.output)
        self.assertEqual(started, [("alpha/alpha", "ws://bot")])

    def test_a_file_that_is_not_valid_yaml_is_taken(self):
        """Taken so the run fails on it instead of hiding it."""
        with tempfile.TemporaryDirectory() as tmp:
            _scenario(tmp, "name: alpha\nscenarios: [{name: alpha, turns: []}]\n", "alpha.yaml")
            _scenario(tmp, "name: [broken\n", "broken.yaml")

            cli, _ = _invoke_run([Path(tmp)], result=_script_result([]))

        self.assertEqual(cli.exit_code, 1)

    def test_file_arguments_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli, _ = _invoke_run([Path(tmp) / "scenario.yaml"])
        self.assertRegex(cli.output, r"scenario.*failed to load")

    def test_empty_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli, started = _invoke_run([Path(tmp)])
        self.assertEqual(cli.exit_code, 2)
        self.assertRegex(" ".join(cli.output.split()), r"No \.yaml or \.yml scenario files found")
        self.assertEqual(started, [])


class TestScenarioRuns(unittest.TestCase):
    def test_a_group_file_becomes_a_run_per_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            group = _scenario(
                tmp,
                "name: g\nscenarios:\n  - name: a\n    turns: []\n  - name: b\n    turns: []\n",
                "group.yaml",
            )
            single = _scenario(
                tmp, "name: single\nscenarios: [{name: single, turns: []}]\n", "single.yaml"
            )

            _, started = _invoke_run([group, single], result=_script_result([]))

        self.assertEqual(
            started, [("g/a", "ws://bot"), ("g/b", "ws://bot"), ("single/single", "ws://bot")]
        )

    def test_a_rubric_entry_has_nothing_to_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            mixed = _scenario(
                tmp,
                "name: m\nscenarios:\n  - name: a\n    turns: []\n"
                "  - name: production\n    success: the bot booked a table\n",
                "mixed.yaml",
            )

            _, started = _invoke_run([mixed], result=_script_result([]))

        self.assertEqual([name for name, _ in started], ["m/a"])

    def test_paths_with_nothing_to_run_fail_the_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            rubrics = Path(tmp) / "rubrics.yaml"
            rubrics.write_text("name: r\nscenarios:\n  - name: production\n    success: booked\n")

            result = CliRunner().invoke(
                eval_app, ["run", str(rubrics), "--bot-url", "ws://localhost:0"]
            )

        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("Nothing to run", result.output)

    def test_a_file_that_fails_to_load_is_one_failed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = _scenario(tmp, "name: broken\n", "broken.yaml")

            cli, started = _invoke_run([broken])

        self.assertEqual(started, [])
        self.assertEqual(cli.exit_code, 1)
        self.assertIn("failed to load", cli.output)
        self.assertIn("0/1 passed, 1 failed", cli.output)


def _run(statuses: list[str] | None) -> EvalRun:
    """An EvalRun whose result has turns in the given statuses (None for no result)."""
    result = _script_result(statuses) if statuses is not None else None
    return EvalRun(bot="bot", scenario="s", scenario_path=Path("s.yaml"), result=result)

    def test_a_file_that_is_not_valid_yaml_is_one_failed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken.yaml"
            broken.write_text("name: broken\nscenarios: [\n")

            result = CliRunner().invoke(
                eval_app, ["run", str(broken), "--bot-url", "ws://localhost:0"]
            )

        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("failed to load", result.output)


def _simulation_run(
    succeeded: bool | None,
    *,
    attempt: int = 1,
    attempts: int = 3,
    sweep: bool = False,
) -> EvalRun:
    """A finished simulation run; ``succeeded=None`` is one that errored out."""
    return EvalRun(
        bot="bot",
        scenario="book",
        scenario_path=Path("book.yaml"),
        kind=EvalKind.SIMULATION,
        attempt=attempt,
        attempts=attempts,
        sweep=sweep,
        status="done",
        result=_simulation_result(succeeded),
    )


class TestSimulationProgress(unittest.TestCase):
    def test_lines_print_as_spoken_and_the_end_says_how(self):
        progress = (
            EvalSimulationProgress("bot", "Hi! How can I help?", 0),
            EvalSimulationProgress("user", "A table for two.", 1),
            EvalSimulationProgress("ended", "end_call", 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cli, _ = _invoke_run(
                [_scenario(tmp, _SIMULATION, "book.yaml")],
                result=_simulation_result(True),
                progress=progress,
                verbose=True,
            )
        lines = cli.output.splitlines()
        start = lines.index("      bot: Hi! How can I help?")
        self.assertEqual(
            lines[start : start + 4],
            [
                "      bot: Hi! How can I help?",
                "      user: A table for two.",
                "",
                "      ended by end_call after 1 persona turn(s)",
            ],
        )


class TestJudgedReplyDisplay(unittest.TestCase):
    """A failed judged expectation quotes the reply the judge rejected."""

    def _lines(self, progress: EvalScriptTurnProgress, result=None) -> list[str]:
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, {"COLUMNS": "200"}),
        ):
            cli, _ = _invoke_run(
                [_scenario(tmp, _SCRIPT, "s.yaml")],
                result=result or _script_result(["passed"]),
                progress=(progress,),
                verbose=True,
            )
        return cli.output.splitlines()

    def test_failed_line_quotes_the_reply_before_the_verdict(self):
        lines = self._lines(
            EvalScriptTurnProgress(
                0,
                0,
                "response",
                "failed",
                "judge said no: P(yes)=0.01",
                said="The capital of Germany is Erlen.",
            )
        )
        self.assertIn(
            '        ✗ response — "The capital of Germany is Erlen." — judge said no: P(yes)=0.01',
            lines,
        )

    def test_failed_line_without_reply_is_unchanged(self):
        lines = self._lines(EvalScriptTurnProgress(0, 0, "response", "timeout", "no event"))
        self.assertIn("        ✗ response — no event", lines)

    def test_pass_line_is_unchanged(self):
        lines = self._lines(
            EvalScriptTurnProgress(0, 0, "response", "matched", "Berlin.", said="ignored")
        )
        self.assertIn('        ✓ response — "Berlin."', lines)

    def test_summary_bullet_quotes_the_reply(self):
        failure = EvalAssertionFailure(
            0, 0, "response", "judge said no: wrong city", "judge_no", said="It's Erlen."
        )
        result = EvalScriptResult(
            scenario_name="s",
            passed=False,
            failures=[failure],
            turns=[EvalScriptTurnResult(turn_index=0, status="failed", failures=[failure])],
        )
        lines = self._lines(
            EvalScriptTurnProgress(0, 0, "response", "failed", "judge said no: wrong city"),
            result=result,
        )
        self.assertTrue(
            any(
                '• turn 0 response judge_no — "It\'s Erlen." — judge said no: wrong city' in line
                for line in lines
            ),
            "\n".join(lines),
        )


class TestSimulationVerdicts(unittest.TestCase):
    def _output(self, succeeded: bool | None) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            cli, _ = _invoke_run(
                [_scenario(tmp, _SIMULATION, "book.yaml")], result=_simulation_result(succeeded)
            )
        return cli.output

    def test_a_simulation_run_reads_its_own_outcome(self):
        self.assertIn("1/1 passed", self._output(True))
        failed = self._output(False)
        self.assertIn("0/1 passed, 1 failed", failed)
        self.assertIn("goal not met: judged", failed)
        errored = self._output(None)
        self.assertIn("0/1 passed, 1 failed", errored)
        self.assertIn("— bot never answered", errored)
        self.assertNotIn("goal not met", errored)

    def test_detail_is_how_it_ended(self):
        self.assertIn("book/book end_call", self._output(True))
        self.assertIn("book/book max_turns", self._output(False))

    def test_errored_runs_stay_out_of_the_rate(self):
        # The errors are reported on their own rather than counted as the bot failing.
        group = [_simulation_run(s, attempt=i) for i, s in enumerate((True, None, None), 1)]
        output = _invoke_suite(group).output
        self.assertRegex(output, r"book\s+1/1 \(100%\).*2 errored")

    def test_every_required_run_must_pass_and_a_sweep_only_measures(self):
        required = [_simulation_run(s, attempt=i) for i, s in enumerate((True, True, True), 1)]
        self.assertEqual(_invoke_suite(required).exit_code, 0)
        one_failed = [_simulation_run(s, attempt=i) for i, s in enumerate((True, True, False), 1)]
        result = _invoke_suite(one_failed)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("goal not met", result.output)
        # The same runs as a --repeat sweep are data, not a break.
        sweep = [
            _simulation_run(s, attempt=i, sweep=True) for i, s in enumerate((True, True, False), 1)
        ]
        self.assertEqual(_invoke_suite(sweep).exit_code, 0)
        # A single-run simulation is judged on that run alone.
        self.assertEqual(_invoke_suite([_simulation_run(False, attempts=1)]).exit_code, 1)


class TestDurations(unittest.TestCase):
    """A row's duration: tenths, then minutes, with no sixty seconds in between."""

    def test_tenths_then_minutes_with_no_sixty_seconds_in_between(self):
        for duration_ms, shown in (
            (5040, "5.0s"),
            (59940, "59.9s"),
            (59960, "1m 00s"),
            (124400, "2m 04s"),
        ):
            with self.subTest(duration_ms=duration_ms):
                # A repeated row, whose clock is its two attempts' durations together.
                runs = [_simulation_run(True, attempt=n, attempts=2) for n in (1, 2)]
                for run in runs:
                    run.duration_ms = duration_ms // 2
                console = Console(width=120, height=24, record=True, force_terminal=False)
                console.print(_dashboard(runs))
                text = console.export_text()
                self.assertIn(shown, text)
                self.assertNotIn("60.0s", text)


class TestDashboard(unittest.TestCase):
    """A plain run's dashboard: one row per run, the tally last, sized to the terminal."""

    def test_rows_and_the_tally_render(self):
        runs = [_simulation_run(True, attempt=1, attempts=1) for _ in range(3)]
        for i, run in enumerate(runs):
            run.scenario = f"scenario_{i}"
            run.duration_ms = 1234
        console = Console(width=100, height=24, record=True, force_terminal=False)
        console.print(_dashboard(runs))
        lines = console.export_text().rstrip("\n").splitlines()
        self.assertEqual(len([line for line in lines if "scenario_" in line]), 3)
        self.assertIn("1234ms", lines[0])
        self.assertIn("3/3 passed", lines[-1])

    def test_a_long_run_is_windowed_to_the_terminal(self):
        runs = []
        for i in range(30):
            run = _simulation_run(True, attempt=1, attempts=1)
            run.scenario = f"scenario_{i:02d}"
            if i > 20:
                run.status = "pending"
                run.result = None
            runs.append(run)
        runs[21].status = "running"
        console = Console(width=100, height=12, record=True, force_terminal=False)
        console.print(_dashboard(runs))
        lines = console.export_text().rstrip("\n").splitlines()
        self.assertLessEqual(len(lines), 12)
        self.assertIn("↑", lines[0])
        self.assertIn("scenario_21", "".join(lines))
        self.assertIn("passed", lines[-1])


class TestDashboardSpinner(unittest.TestCase):
    """A running row's spinner advances from frame to frame."""

    @staticmethod
    def _status_glyph(dashboard: ConsoleRenderable, at: float) -> str:
        console = Console(
            width=100, height=24, record=True, force_terminal=False, get_time=lambda: at
        )
        console.print(dashboard)
        row = next(line for line in console.export_text().splitlines() if "scenario_1" in line)
        return row[0]

    def test_the_spinner_animates_across_frames(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                # Repeated runs make the suite show a row per (bot, scenario).
                attempts = 2 if grouped else 1
                runs = [_simulation_run(True, attempt=1, attempts=attempts) for _ in range(2)]
                for i, run in enumerate(runs):
                    run.scenario = f"scenario_{i}"
                runs[1].status = "running"
                runs[1].result = None
                dashboard = _dashboard(runs)
                first = self._status_glyph(dashboard, 0.0)
                later = self._status_glyph(dashboard, 0.3)
                self.assertNotEqual(first, later)

    def test_a_row_keeps_spinning_while_a_finished_attempts_bot_is_stopped(self):
        # The finished attempt holds the row's slot until its bot has stopped,
        # so the row is still busy rather than waiting for a slot.
        stopping = _simulation_run(True, attempt=1, attempts=2)
        pending = _simulation_run(True, attempt=2, attempts=2)
        pending.status = "pending"
        pending.result = None
        for run in (stopping, pending):
            run.scenario = "scenario_1"
        dashboard = _dashboard([stopping, pending])
        self.assertEqual(self._status_glyph(dashboard, 0.0), "·")
        stopping.stopping = True
        first = self._status_glyph(dashboard, 0.0)
        later = self._status_glyph(dashboard, 0.3)
        self.assertNotIn("·", (first, later))
        self.assertNotEqual(first, later)


class TestGroupedDashboard(unittest.TestCase):
    """A repeated row reads what is left beside passed over its total, and only the rate once every attempt is in."""

    @staticmethod
    def _render(
        runs: list[EvalRun], *, width: int = 120, height: int = 24, styles: bool = False
    ) -> str:
        console = Console(width=width, height=height, record=True, force_terminal=styles)
        console.print(_dashboard(runs))
        return console.export_text(styles=styles)

    def test_a_row_still_running_shows_what_is_left_and_its_rate_so_far(self):
        pending = _simulation_run(True, attempt=3, attempts=3)
        pending.status = "pending"
        pending.result = None
        text = self._render(
            [_simulation_run(True, attempt=1), _simulation_run(True, attempt=2), pending]
        )
        self.assertRegex(text, r"1 left\s+2/3 \(66%\)")
        self.assertNotIn("—", text)

    def test_a_running_rows_rate_is_a_verdict_on_the_finished_attempts(self):
        # Green while every finished attempt passed, red once one has not, and
        # dim before the first is in.
        for succeeded, code in ((True, "32"), (False, "31")):
            with self.subTest(succeeded=succeeded):
                pending = _simulation_run(True, attempt=2, attempts=2)
                pending.status = "pending"
                pending.result = None
                text = self._render(
                    [_simulation_run(succeeded, attempt=1, attempts=2), pending], styles=True
                )
                self.assertRegex(text, rf"\x1b\[{code}m\s*{int(succeeded)}/2 \({50 * succeeded}%\)")
        waiting = [_simulation_run(True, attempt=n, attempts=2) for n in (1, 2)]
        for run in waiting:
            run.status = "pending"
            run.result = None
        self.assertRegex(self._render(waiting, styles=True), r"\x1b\[2m\s*0/2 \(0%\)")

    def test_a_running_row_shows_the_attempts_clock(self):
        running = _simulation_run(True, attempt=3, attempts=3)
        running.status = "running"
        running.result = None
        running.started_at = time.monotonic() - 5
        text = self._render(
            [_simulation_run(True, attempt=1), _simulation_run(True, attempt=2), running]
        )
        # The row's clock runs from its first attempt's start; the finished
        # attempts here carry no start time, so it is the running one's.
        self.assertRegex(text, r"1 left\s+2/3 \(66%\)\s+5\.\ds")

    def test_what_is_left_and_the_clock_keep_their_columns(self):
        # A waiting row's "left" lines up with a running row's, not with its clock.
        running = _simulation_run(True, attempt=3, attempts=3)
        running.status = "running"
        running.result = None
        running.started_at = time.monotonic() - 5
        waiting = _simulation_run(True, attempt=1, attempts=3)
        waiting.status = "pending"
        waiting.result = None
        waiting.scenario = "other"
        text = self._render(
            [_simulation_run(True, attempt=1), _simulation_run(True, attempt=2), running, waiting]
        )
        lines = [line for line in text.splitlines() if "left" in line]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0].index("left"), lines[1].index("left"))

    def test_the_progress_column_is_as_wide_as_a_rate_from_the_start(self):
        # Every row still running: the column already leaves room for
        # "3/3 (100%)", so the rows do not shift when the first one finishes.
        rows = []
        for i in range(2):
            run = _simulation_run(True, attempt=1, attempts=3)
            run.status = "running"
            run.result = None
            run.scenario = f"scenario_{i}"
            run.started_at = time.monotonic()
            rows.append(run)
        before = self._render(rows)
        rows[0].status = "done"
        rows[0].duration_ms = 1000
        for attempt in (2, 3):
            more = _simulation_run(True, attempt=attempt, attempts=3)
            more.scenario = "scenario_0"
            more.duration_ms = 1000
            rows.append(more)
        after = self._render(rows)
        line_before = next(l for l in before.splitlines() if "scenario_1" in l)
        line_after = next(l for l in after.splitlines() if "scenario_1" in l)
        self.assertEqual(line_before.index("left"), line_after.index("left"))

    def test_a_finished_row_drops_what_was_left_and_keeps_its_rate_in_place(self):
        finished = [_simulation_run(True, attempt=n) for n in (1, 2, 3)]
        running = _simulation_run(True, attempt=1, attempts=3)
        running.status = "running"
        running.result = None
        running.scenario = "other"
        running.started_at = time.monotonic()
        text = self._render([*finished, running])
        rate_line = next(line for line in text.splitlines() if "100%" in line)
        left_line = next(line for line in text.splitlines() if "left" in line)
        self.assertNotIn("left", rate_line)
        self.assertEqual(
            rate_line.index("100%)") + len("100%)"), left_line.index("(0%)") + len("(0%)")
        )

    def test_a_finished_row_shows_the_rate_and_how_long_it_took(self):
        # Three attempts, each 30 s, run one after another: the row took 90 s
        # from the first start to the last end.
        runs = [_simulation_run(True, attempt=n) for n in (1, 2, 3)]
        now = time.monotonic()
        for i, run in enumerate(runs):
            run.duration_ms = 30000
            run.started_at = now - 90 + 30 * i
        text = self._render(runs)
        self.assertIn("3/3 (100%)", text)
        self.assertIn("1m 30s", text)
        self.assertNotIn("left", text)

    def test_a_row_that_ran_once_shows_its_duration(self):
        run = _simulation_run(True, attempt=1, attempts=1)
        run.scenario = "once"
        run.duration_ms = 12300
        repeated = [_simulation_run(True, attempt=n) for n in (1, 2, 3)]
        text = self._render([run, *repeated])
        row = next(line for line in text.splitlines() if "once" in line)
        self.assertIn("12.3s", row)

    def test_a_long_sweep_is_windowed_with_the_tally_kept_on_screen(self):
        # More rows than a terminal shows: the window follows the active row,
        # the rest is counted on scroll markers, and the tally stays below.
        runs = []
        for i in range(40):
            for attempt in (1, 2, 3):
                run = _simulation_run(True, attempt=attempt)
                run.scenario = f"scenario_{i:02d}"
                if i > 25:
                    run.status = "pending"
                    run.result = None
                runs.append(run)
        runs[26 * 3].status = "running"
        text = self._render(runs)
        lines = [line for line in text.splitlines() if line.strip()]
        self.assertLess(len(lines), 30)
        self.assertIn("↑", text)
        self.assertIn("↓", text)
        self.assertIn("scenario_26", text)
        self.assertNotIn("scenario_00", text)
        self.assertNotIn("scenario_39", text)
        self.assertIn("passed", lines[-1])

    def test_the_window_follows_the_terminal_height_and_rows_never_wrap(self):
        # A short, narrow pane: fewer rows fit, and a bot path too long for the
        # width is cut rather than wrapped, so the tally is the last line and
        # Rich never has to crop the dashboard with an ellipsis.
        runs = []
        for i in range(12):
            for attempt in (1, 2):
                run = _simulation_run(True, attempt=attempt, attempts=2)
                run.bot = f"function-calling/function-calling-openai-responses-async-{i:02d}.py"
                run.scenario = f"async_tool_deferred_delivery_audio_{i:02d}"
                runs.append(run)
        text = self._render(runs, width=60, height=12)
        lines = text.rstrip("\n").splitlines()
        self.assertLessEqual(len(lines), 12)
        self.assertIn("passed", lines[-1])
        self.assertTrue(all(len(line) <= 60 for line in lines))
        self.assertIn("↑", text)
        # The path is what gets shortened; the glyph and the rate survive.
        row = next(line for line in lines if "function-calling" in line)
        self.assertTrue(row.startswith("✓"))
        self.assertIn("…", row)
        self.assertIn("100%", row)
