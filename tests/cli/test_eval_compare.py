#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval compare``: running scenarios against several bot variants."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import typer
from rich.console import Console
from typer.testing import CliRunner

from pipecat.cli.commands import eval as eval_cmd
from pipecat.cli.commands.eval import eval_app
from pipecat.evals.judge import JudgeVerdict
from pipecat.evals.results import EvalScriptResult
from pipecat.evals.simulation_judge import EvalSimulationJudgement
from pipecat.evals.suite import DEFAULT_BASE_PORT

SCENARIO = "name: s\nscenarios:\n  - name: a\n    turns: []\n  - name: b\n    turns: []\n"


class _FakeSession:
    """Stand-in for EvalSession: returns a canned result and records its params."""

    created: list = []
    failing_urls: set = set()

    def __init__(self, loaded, url, params):
        self.loaded = loaded
        self.url = url
        self.params = params

    @classmethod
    def from_scenario(cls, loaded, url, *, params):
        session = cls(loaded, url, params)
        cls.created.append(session)
        return session

    def add_event_handler(self, name, handler):
        pass

    async def run(self):
        return EvalScriptResult(
            scenario_name=self.loaded.name,
            passed=self.url not in self.failing_urls,
            debug_log=[f"{self.loaded.name} @ {self.url}"],
        )


class _CompareHarness(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.scenario = self.base / "s.yaml"
        self.scenario.write_text(SCENARIO)
        self.bot_a = self.base / "bot_a.py"
        self.bot_b = self.base / "bot_b.py"
        for bot in (self.bot_a, self.bot_b):
            bot.write_text("")
        self.logs = self.base / "logs"
        self.events: list = []
        self.procs: list = []

        async def spawn(**kwargs):
            proc = object()
            self.procs.append(proc)
            self.events.append(("spawn", kwargs))
            return proc

        async def stop(proc):
            self.events.append(("stop", proc))

        self.spawn = mock.AsyncMock(side_effect=spawn)
        self.stop = mock.AsyncMock(side_effect=stop)
        _FakeSession.created = []
        _FakeSession.failing_urls = set()

    def tearDown(self):
        self._tmp.cleanup()

    def invoke(self, *args: str, session: type | None = None):
        with (
            mock.patch.object(eval_cmd, "spawn_bot", self.spawn),
            mock.patch.object(eval_cmd, "stop_bot", self.stop),
            mock.patch.object(eval_cmd, "EvalSession", session or _FakeSession),
        ):
            return CliRunner().invoke(
                eval_app, ["compare", *args, "--logs-dir", str(self.logs)], catch_exceptions=False
            )

    def spawns(self) -> list[dict]:
        return [kwargs for event, kwargs in self.events if event == "spawn"]


class TestCompare(_CompareHarness):
    def test_needs_two_bots(self):
        result = self.invoke(str(self.scenario), "--bot", str(self.bot_a))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--bot", result.output)
        self.spawn.assert_not_called()

    def test_missing_bot_is_rejected(self):
        result = self.invoke(
            str(self.scenario), "--bot", str(self.bot_a), "--bot", str(self.base / "nope.py")
        )
        self.assertEqual(result.exit_code, 2, result.output)
        self.spawn.assert_not_called()

    def test_duplicate_labels_are_rejected(self):
        result = self.invoke(
            str(self.scenario), "--bot", f"{self.bot_a}:x", "--bot", f"{self.bot_b}:x"
        )
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("x", result.output)
        self.spawn.assert_not_called()

    def test_same_file_twice_needs_labels(self):
        result = self.invoke(str(self.scenario), "--bot", str(self.bot_a), "--bot", str(self.bot_a))
        self.assertEqual(result.exit_code, 2, result.output)

    def test_a_deployed_variant_is_not_spawned(self):
        url = "wss://us-west.api.example.com/ws/generic/my-agent.my-org"
        result = self.invoke(
            str(self.scenario), "--bot-url", f"{url}:baseline", "--bot", f"{self.bot_a}:candidate"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        kinds = [event for event, _ in self.events]
        self.assertEqual(kinds, ["spawn", "stop"])  # only the file variant
        self.assertEqual(self.spawns()[0]["bot_path"], self.bot_a)
        self.assertEqual(
            [(s.loaded.name, s.url) for s in _FakeSession.created],
            [
                ("s/a", url),
                ("s/b", url),
                ("s/a", f"ws://localhost:{DEFAULT_BASE_PORT}/ws"),
                ("s/b", f"ws://localhost:{DEFAULT_BASE_PORT}/ws"),
            ],
        )
        self.assertIn("variant: baseline", result.output)
        self.assertIn("variant: candidate", result.output)

    def test_a_bot_url_needs_a_label(self):
        for value in ("wss://host/ws", "wss://host:443"):
            result = self.invoke(str(self.scenario), "--bot-url", value, "--bot", str(self.bot_a))
            self.assertEqual(result.exit_code, 2, result.output)
            self.assertIn("label", result.output)
        self.spawn.assert_not_called()

    def test_a_bot_token_reaches_only_its_variant(self):
        url = "wss://us-west.api.example.com/ws/generic/my-agent.my-org"
        result = self.invoke(
            str(self.scenario),
            "--bot-url",
            f"{url}:baseline",
            "--bot",
            f"{self.bot_a}:candidate",
            "--bot-token",
            "baseline:tok",
        )
        self.assertEqual(result.exit_code, 0, result.output)
        headers = {s.url: s.params.bot_headers for s in _FakeSession.created}
        self.assertEqual(headers[url], {"Authorization": "Bearer tok"})
        self.assertIsNone(headers[f"ws://localhost:{DEFAULT_BASE_PORT}/ws"])

    def test_a_bot_token_needs_a_deployed_variant(self):
        for token in ("candidate:tok", "nope:tok", "tok"):
            result = self.invoke(
                str(self.scenario),
                "--bot-url",
                "wss://host/ws:baseline",
                "--bot",
                f"{self.bot_a}:candidate",
                "--bot-token",
                token,
            )
            self.assertEqual(result.exit_code, 2, result.output)
            self.assertIn("--bot-token", result.output)
        self.spawn.assert_not_called()

    def test_a_bot_key_reaches_only_its_start_url_variant(self):
        url = "https://api.example.com/v1/public/my-agent/start"
        result = self.invoke(
            str(self.scenario),
            "--bot-url",
            f"{url}:baseline",
            "--bot",
            f"{self.bot_a}:candidate",
            "--bot-key",
            "baseline:pk_123",
        )
        self.assertEqual(result.exit_code, 0, result.output)
        keys = {s.url: s.params.bot_start_key for s in _FakeSession.created}
        self.assertEqual(keys[url], "pk_123")
        self.assertIsNone(keys[f"ws://localhost:{DEFAULT_BASE_PORT}/ws"])

    def test_credentials_must_match_the_url_kind(self):
        # A token on a session-start variant, and a key on a WebSocket variant.
        for urls, flag, value in (
            (("https://host/start:baseline",), "--bot-token", "baseline:tok"),
            (("wss://host/ws:baseline",), "--bot-key", "baseline:pk_123"),
        ):
            with self.subTest(flag=flag):
                result = self.invoke(
                    str(self.scenario),
                    "--bot-url",
                    urls[0],
                    "--bot",
                    f"{self.bot_a}:candidate",
                    flag,
                    value,
                )
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn(flag, result.output)
        self.spawn.assert_not_called()

    def test_two_tokens_for_one_variant_are_rejected(self):
        result = self.invoke(
            str(self.scenario),
            "--bot-url",
            "wss://host/ws:baseline",
            "--bot",
            f"{self.bot_a}:candidate",
            "--bot-token",
            "baseline:tok",
            "--bot-token",
            "baseline:tok2",
        )
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("two tokens", result.output)
        self.spawn.assert_not_called()

    def test_a_bot_url_keeps_its_port(self):
        result = self.invoke(
            str(self.scenario),
            "--bot-url",
            "ws://remote-host:7860/ws:baseline",
            "--bot",
            f"{self.bot_a}:candidate",
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(_FakeSession.created[0].url, "ws://remote-host:7860/ws")

    def test_an_unknown_url_scheme_is_rejected(self):
        result = self.invoke(
            str(self.scenario), "--bot-url", "ftp://host/ws:baseline", "--bot", str(self.bot_a)
        )
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("ws://", result.output)

    def test_url_and_file_labels_share_one_namespace(self):
        result = self.invoke(
            str(self.scenario), "--bot-url", "wss://host/ws:x", "--bot", f"{self.bot_a}:x"
        )
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("x", result.output)

    def test_one_url_alone_is_not_enough(self):
        result = self.invoke(str(self.scenario), "--bot-url", "wss://host/ws:baseline")
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("at least two", result.output)

    def test_variants_run_sequentially_in_bot_order(self):
        result = self.invoke(
            str(self.scenario), "--bot", str(self.bot_a), "--bot", f"{self.bot_b}:new"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        kinds = [event for event, _ in self.events]
        self.assertEqual(kinds, ["spawn", "stop", "spawn", "stop"])
        spawns = self.spawns()
        self.assertEqual([s["bot_path"] for s in spawns], [self.bot_a, self.bot_b])
        self.assertEqual([s["port"] for s in spawns], [DEFAULT_BASE_PORT, DEFAULT_BASE_PORT + 1])
        self.assertEqual(
            [s["env"] for s in spawns],
            [{"PIPECAT_EVAL_VARIANT": "bot_a"}, {"PIPECAT_EVAL_VARIANT": "new"}],
        )
        self.assertEqual(
            [s["log_path"] for s in spawns], [self.logs / "bot_a.log", self.logs / "new.log"]
        )
        self.assertEqual(
            [(s.loaded.name, s.url) for s in _FakeSession.created],
            [
                ("s/a", f"ws://localhost:{DEFAULT_BASE_PORT}/ws"),
                ("s/b", f"ws://localhost:{DEFAULT_BASE_PORT}/ws"),
                ("s/a", f"ws://localhost:{DEFAULT_BASE_PORT + 1}/ws"),
                ("s/b", f"ws://localhost:{DEFAULT_BASE_PORT + 1}/ws"),
            ],
        )
        self.assertIn("variant: bot_a", result.output)
        self.assertIn("variant: new", result.output)

    def test_include_dir_finds_a_judge_kept_elsewhere(self):
        shared = self.base / "shared"
        shared.mkdir()
        (shared / "judge_text.yaml").write_text(
            "modality: text\neval: {service: ollama, model: shared-judge}\n"
        )
        self.scenario.write_text(
            "name: s\njudge: !include judge_text.yaml\nscenarios:\n  - name: a\n    turns: []\n"
        )
        args = (str(self.scenario), "--bot", str(self.bot_a), "--bot", f"{self.bot_b}:new")

        with mock.patch.dict("os.environ", {"PIPECAT_EVAL_INCLUDE_PATH": ""}):
            missing = self.invoke(*args)
        self.assertNotEqual(missing.exit_code, 0, missing.output)
        self.assertEqual(_FakeSession.created, [])

        with mock.patch.dict("os.environ", {"PIPECAT_EVAL_INCLUDE_PATH": ""}):
            found = self.invoke(*args, "--include-dir", str(shared))
        self.assertEqual(found.exit_code, 0, found.output)
        self.assertEqual(
            [s.loaded.judge["model"] for s in _FakeSession.created], ["shared-judge"] * 2
        )

    def test_output_files_carry_the_label(self):
        record_dir = self.base / "rec"
        result = self.invoke(
            str(self.scenario),
            "--bot",
            f"{self.bot_a}:old",
            "--bot",
            f"{self.bot_b}:new",
            "--record",
            "--record-dir",
            str(record_dir),
        )
        self.assertEqual(result.exit_code, 0, result.output)
        for label in ("old", "new"):
            for scenario in ("s__a", "s__b"):
                self.assertTrue((self.logs / f"{scenario}.{label}.eval.log").is_file())
        records = [s.params.record_path for s in _FakeSession.created]
        self.assertIn(str(record_dir / "s__a.old.wav"), records)
        self.assertIn(str(record_dir / "s__b.new.wav"), records)

    def test_logs_default_under_timestamped_eval_runs(self):
        cwd = self.base / "run_here"
        cwd.mkdir()
        prev = os.getcwd()
        os.chdir(cwd)
        try:
            with (
                mock.patch.object(eval_cmd, "spawn_bot", self.spawn),
                mock.patch.object(eval_cmd, "stop_bot", self.stop),
                mock.patch.object(eval_cmd, "EvalSession", _FakeSession),
            ):
                result = CliRunner().invoke(
                    eval_app,
                    [
                        "compare",
                        str(self.scenario),
                        "--bot",
                        f"{self.bot_a}:old",
                        "--bot",
                        f"{self.bot_b}:new",
                    ],
                    catch_exceptions=False,
                )
        finally:
            os.chdir(prev)
        self.assertEqual(result.exit_code, 0, result.output)
        # <cwd>/eval-runs/<timestamp>/logs/<scenario>.<label>.eval.log
        run_dirs = list((cwd / "eval-runs").iterdir())
        self.assertEqual(len(run_dirs), 1, result.output)
        logs = run_dirs[0] / "logs"
        self.assertTrue(list(logs.glob("*.eval.log")), result.output)

    def test_summary_pairs_variants_side_by_side(self):
        result = self.invoke(
            str(self.scenario), "--bot", f"{self.bot_a}:old", "--bot", f"{self.bot_b}:new"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        summary = result.output.split("Summary")[-1]
        lines = [line for line in summary.splitlines() if " | " in line]
        self.assertEqual(len(lines), 2, summary)
        for line, scenario in zip(lines, ("s/a", "s/b"), strict=True):
            left, right = line.split(" | ")
            self.assertIn(f"old {scenario}", left)
            self.assertIn(f"new {scenario}", right)
        # One scenario per row, columns aligned on the separator.
        self.assertEqual(lines[0].index(" | "), lines[1].index(" | "))

    def test_exit_one_when_a_variant_fails(self):
        _FakeSession.failing_urls = {f"ws://localhost:{DEFAULT_BASE_PORT + 1}/ws"}
        result = self.invoke(
            str(self.scenario), "--bot", f"{self.bot_a}:old", "--bot", f"{self.bot_b}:new"
        )
        self.assertEqual(result.exit_code, 1, result.output)

    def test_spawn_failure_fails_only_that_variant(self):
        async def spawn(**kwargs):
            if kwargs["bot_path"] == self.bot_a:
                raise OSError("cannot start")
            self.events.append(("spawn", kwargs))
            return object()

        self.spawn.side_effect = spawn
        result = self.invoke(
            str(self.scenario), "--bot", f"{self.bot_a}:old", "--bot", f"{self.bot_b}:new"
        )
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("cannot start", result.output)
        self.assertEqual(len(_FakeSession.created), 2)

    def test_parallel_spawns_every_variant_first_on_distinct_ports(self):
        bot_c = self.base / "bot_c.py"
        bot_c.write_text("")
        events = self.events

        class _SessionRecorder(_FakeSession):
            @classmethod
            def from_scenario(cls, loaded, url, *, params):
                events.append(("session", url))
                return super().from_scenario(loaded, url, params=params)

        result = self.invoke(
            str(self.scenario),
            "--bot",
            str(self.bot_a),
            "--bot",
            str(self.bot_b),
            "--bot",
            str(bot_c),
            "--parallel",
            session=_SessionRecorder,
        )
        self.assertEqual(result.exit_code, 0, result.output)
        kinds = [event for event, _ in self.events]
        # Every spawn precedes the first session start, and the stops come last.
        self.assertEqual(kinds[:3], ["spawn"] * 3)
        self.assertEqual(kinds[3:9], ["session"] * 6)
        self.assertEqual(kinds[9:], ["stop"] * 3)
        ports = [s["port"] for s in self.spawns()]
        self.assertEqual(len(set(ports)), 3)
        self.assertEqual(len(_FakeSession.created), 6)
        self.assertEqual(len({s.url for s in _FakeSession.created}), 3)

    def test_parallel_uses_dashboard_in_a_terminal(self):
        shown: list = []

        class _Live:
            def __init__(self, renderable, **kwargs):
                shown.append(renderable)

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return None

        class _Terminal(io.StringIO):
            def isatty(self) -> bool:
                return True

        args = [
            "compare",
            str(self.scenario),
            "--bot",
            f"{self.bot_a}:old",
            "--bot",
            f"{self.bot_b}:new",
            "--parallel",
            "--logs-dir",
            str(self.logs),
        ]
        with (
            mock.patch.object(eval_cmd, "spawn_bot", self.spawn),
            mock.patch.object(eval_cmd, "stop_bot", self.stop),
            mock.patch.object(eval_cmd, "EvalSession", _FakeSession),
            mock.patch.object(eval_cmd, "Live", _Live),
            contextlib.redirect_stdout(_Terminal()),
        ):
            exit_code = typer.main.get_command(eval_app).main(args, standalone_mode=False)
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(_FakeSession.created), 4)
        [dashboard] = shown
        rendered = io.StringIO()
        Console(file=rendered, width=120, color_system=None).print(dashboard)
        # Every variant's runs are on the one dashboard, finished.
        for row in ("old s/a", "old s/b", "new s/a", "new s/b"):
            self.assertIn(row, " ".join(rendered.getvalue().split()))


SIM_SCENARIO = (
    "name: order\n"
    "scenarios:\n"
    "  - name: sim\n"
    "    persona: A caller.\n"
    "    goal: Learn the order status.\n"
    "    success: the caller learned the status\n"
)


class TestCompareSubjects(_CompareHarness):
    """``compare <subjects...> --against <scenario>``, the subject-first shape."""

    def setUp(self):
        super().setUp()
        self.sim = self.base / "order.yaml"
        self.sim.write_text(SIM_SCENARIO)
        self.recording = self.base / "prod.conversation.json"
        self.recording.write_text('[{"role": "user", "content": "hi"}]')

    def invoke_subjects(self, *args: str):
        """Invoke ``compare`` with a judge that finds every conversation met its goal.

        Returns the CLI result and the judge's ``judge`` mock, awaited once per
        conversation judged.
        """
        judge = mock.AsyncMock(
            return_value=EvalSimulationJudgement(
                goal=JudgeVerdict(verdict="yes", reason="judged", raw_response=""), metrics=[]
            )
        )

        class _Judge:
            def __init__(self, simulation, **kwargs):
                pass

            async def judge(self, messages):
                return await judge(messages)

        with mock.patch.object(eval_cmd, "EvalSimulationJudge", _Judge):
            result = self.invoke(*args)
        return result, judge

    def test_two_bot_subjects(self):
        result, judge = self.invoke_subjects(
            str(self.bot_a), str(self.bot_b), "--against", str(self.scenario)
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(self.spawns()), 2)
        judge.assert_not_called()

    def test_recording_variant_is_judged_not_driven(self):
        result, judge = self.invoke_subjects(
            f"{self.bot_a}:candidate", f"{self.recording}:prod", "--against", str(self.sim)
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(len(self.spawns()), 1)
        judge.assert_awaited_once()

    def test_recording_label_defaults_to_stem(self):
        result, _ = self.invoke_subjects(
            str(self.bot_a), str(self.recording), "--against", str(self.sim)
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("prod", result.output)

    def test_subjects_require_against(self):
        result, _ = self.invoke_subjects(str(self.bot_a), str(self.bot_b))
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--against", result.output)

    def test_subjects_reject_bot_flag(self):
        result, _ = self.invoke_subjects(
            str(self.bot_a),
            str(self.recording),
            "--against",
            str(self.sim),
            "--bot",
            str(self.bot_b),
        )
        self.assertEqual(result.exit_code, 2, result.output)

    def test_recording_variant_needs_simulations(self):
        result, judge = self.invoke_subjects(
            str(self.bot_a), str(self.recording), "--against", str(self.scenario)
        )
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("simulations", result.output)
        judge.assert_not_called()

    def test_mixed_subject_and_scenario_arguments(self):
        result, _ = self.invoke_subjects(str(self.bot_a), str(self.scenario))
        self.assertEqual(result.exit_code, 2, result.output)


if __name__ == "__main__":
    unittest.main()
