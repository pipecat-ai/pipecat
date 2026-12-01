#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``pipecat eval compare``: running scenarios against several bot variants."""

import asyncio
import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from pipecat.cli.commands import eval as eval_cmd
from pipecat.cli.commands.eval import eval_app
from pipecat.evals.results import EvalScriptResult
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


class TestCompare(unittest.TestCase):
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

    def invoke(self, *args: str):
        with (
            mock.patch.object(eval_cmd, "spawn_bot", self.spawn),
            mock.patch.object(eval_cmd, "stop_bot", self.stop),
            mock.patch.object(eval_cmd, "EvalSession", _FakeSession),
        ):
            return CliRunner().invoke(
                eval_app, ["compare", *args, "--logs-dir", str(self.logs)], catch_exceptions=False
            )

    def spawns(self) -> list[dict]:
        return [kwargs for event, kwargs in self.events if event == "spawn"]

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

    def test_a_non_websocket_url_is_rejected(self):
        result = self.invoke(
            str(self.scenario), "--bot-url", "https://host/ws:baseline", "--bot", str(self.bot_a)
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

    def test_summary_groups_variants_by_scenario(self):
        result = self.invoke(
            str(self.scenario), "--bot", f"{self.bot_a}:old", "--bot", f"{self.bot_b}:new"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        summary = result.output.split("Summary")[-1]
        lines = [line for line in summary.splitlines() if " old " in line or " new " in line]
        order = [tuple(line.split()[1:3]) for line in lines]
        self.assertEqual(order, [("old", "s/a"), ("new", "s/a"), ("old", "s/b"), ("new", "s/b")])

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
        result = self.invoke(
            str(self.scenario),
            "--bot",
            str(self.bot_a),
            "--bot",
            str(self.bot_b),
            "--bot",
            str(bot_c),
            "--parallel",
        )
        self.assertEqual(result.exit_code, 0, result.output)
        kinds = [event for event, _ in self.events]
        self.assertEqual(kinds[:3], ["spawn"] * 3)
        self.assertEqual(kinds[3:], ["stop"] * 3)
        ports = [s["port"] for s in self.spawns()]
        self.assertEqual(len(set(ports)), 3)
        self.assertEqual(len(_FakeSession.created), 6)
        self.assertEqual(len({s.url for s in _FakeSession.created}), 3)

    def test_parallel_uses_dashboard_in_a_terminal(self):
        runs = eval_cmd._build_scenario_runs([self.scenario], "ws://x/ws", name="old")
        console = mock.Mock(is_terminal=True)
        with (
            mock.patch.object(eval_cmd, "spawn_bot", self.spawn),
            mock.patch.object(eval_cmd, "stop_bot", self.stop),
            mock.patch.object(eval_cmd, "EvalSession", _FakeSession),
            mock.patch.object(eval_cmd, "_console", console),
            mock.patch.object(eval_cmd, "Live", lambda *a, **k: contextlib.nullcontext()),
            mock.patch.object(eval_cmd, "_EvalDashboard", wraps=eval_cmd._EvalDashboard) as dash,
        ):
            variant = eval_cmd._CompareVariant(bot=self.bot_a, label="old", port=7999)
            asyncio.run(
                eval_cmd._run_compare_parallel(
                    [(variant, runs)],
                    record=False,
                    record_dir="rec",
                    params=eval_cmd.EvalSessionParams(),
                    logs_dir=str(self.logs),
                    debug=False,
                    started=0.0,
                )
            )
        dash.assert_called_once()
        self.assertTrue(all(r.status == "done" for r in runs))


if __name__ == "__main__":
    unittest.main()
