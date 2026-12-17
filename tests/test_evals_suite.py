#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the eval suite's manifest parsing, per-run log capture, and run updates."""

import asyncio
import contextlib
import dataclasses
import json
import os
import sys
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from loguru import logger

from pipecat.evals.results import (
    EvalExpectationResult,
    EvalScriptResult,
    EvalScriptTurnResult,
    EvalSimulationMetricScore,
    EvalSimulationResult,
    EvalSimulationTurnVerdict,
)
from pipecat.evals.scenario import EvalKind
from pipecat.evals.suite import (
    DEFAULT_CONCURRENCY,
    DEFAULT_SPAWN,
    EvalManifest,
    EvalRun,
    EvalSuite,
    _append_result,
    capture_pipeline_logs,
    is_manifest_file,
)


class _FakeBot:
    """A spawned bot that runs until the suite stops it."""

    def __init__(self):
        self.returncode: int | None = None
        self._stopped = asyncio.Event()

    def terminate(self):
        self._stop(-15)

    def kill(self):
        self._stop(-9)

    async def wait(self) -> int | None:
        await self._stopped.wait()
        return self.returncode

    def _stop(self, returncode: int):
        if self.returncode is None:
            self.returncode = returncode
        self._stopped.set()


class _FakeWorker:
    """A harness worker that writes back its run's result after a while."""

    def __init__(self, config: dict, processes: "_SuiteProcesses"):
        self.returncode: int | None = None
        self._config = config
        self._processes = processes

    def kill(self):
        self.returncode = -9

    async def wait(self) -> int | None:
        if self.returncode is None:
            await self._processes.before_result()
            result = self._processes.results.get(
                self._config["scenario_name"],
                dataclasses.asdict(
                    EvalScriptResult(scenario_name=self._config["scenario_name"], passed=True)
                ),
            )
            Path(self._config["result_path"]).write_text(json.dumps(result), encoding="utf-8")
            self.returncode = 0
        return self.returncode


class _SuiteProcesses:
    """Stands in for the processes an :class:`EvalSuite` spawns while :meth:`patched`.

    Each harness worker waits ``hold`` seconds, then writes back the result
    given for its scenario, or a passing one. A bot is a stand-in that runs
    until the suite stops it, or with ``real_bots`` the manifest's own spawn
    command, whose exit the workers wait for when ``wait_for_bots`` is set.
    """

    def __init__(
        self,
        *,
        hold: float = 0.0,
        results: dict[str, dict] | None = None,
        real_bots: bool = False,
        wait_for_bots: bool = False,
    ):
        self.hold = hold
        self.results = results or {}
        self.real_bots = real_bots
        self.wait_for_bots = wait_for_bots
        self.bots: list = []
        self._spawn_process = asyncio.create_subprocess_exec

    @contextlib.contextmanager
    def patched(self):
        with patch.object(asyncio, "create_subprocess_exec", new=self.spawn):
            yield self

    async def spawn(self, *argv, **kwargs):
        # The harness worker runs as a module; a bot runs from its file.
        if argv[1] == "-m":
            return _FakeWorker(json.loads(Path(argv[-1]).read_text()), self)
        bot = await self._spawn_process(*argv, **kwargs) if self.real_bots else _FakeBot()
        self.bots.append(bot)
        return bot

    async def before_result(self):
        await asyncio.sleep(self.hold)
        if self.wait_for_bots:
            await asyncio.gather(*(bot.wait() for bot in self.bots))


def _manifest(runs: list[EvalRun], *, concurrency: int = 1, repeat: int = 1) -> EvalManifest:
    return EvalManifest(
        runs=runs,
        spawn=DEFAULT_SPAWN,
        python=sys.executable,
        concurrency=concurrency,
        repeat=repeat,
        base_port=7900,
        runs_dir=None,
        record=False,
        cache_dir=None,
    )


def _restore_logger():
    # EvalSuite.run() drops every log sink to keep stdout clean for its caller;
    # put loguru's default back so the rest of the session still logs.
    logger.remove()
    logger.add(sys.stderr)


MANIFEST = """
bots_dir: bots
scenarios_dir: my-scenarios
concurrency: 2
runs_dir: out
record: true
suite:
  - bot: voice/voice-a.py
    scenarios: [simple_math, multi_turn]
  - bot: vision/vision-b.py
    runner_body:
      path: bodies/cat.yaml
    scenarios: [other/special.yaml]
"""


class TestEvalManifestLoad(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.manifest_path = self.base / "manifest.yaml"
        self.manifest_path.write_text(MANIFEST)

    def tearDown(self):
        self._tmp.cleanup()

    def test_paths_resolve_relative_to_manifest(self):
        m = EvalManifest.load(self.manifest_path)
        self.assertEqual(m.concurrency, 2)
        self.assertTrue(m.record)
        self.assertEqual(m.runs_dir, self.base / "out")
        self.assertEqual(len(m.runs), 3)  # 2 + 1 scenarios

        first = m.runs[0]
        self.assertEqual(first.bot, "voice/voice-a.py")
        self.assertEqual(first.bot_path, self.base / "bots" / "voice" / "voice-a.py")
        # Bare scenario names resolve under scenarios_dir, with .yaml appended.
        self.assertEqual(first.scenario, "simple_math")
        self.assertEqual(first.scenario_path, self.base / "my-scenarios" / "simple_math.yaml")

    def test_url_bots_connect_instead_of_spawning(self):
        self.manifest_path.write_text(
            "scenarios_dir: my-scenarios\n"
            "suite:\n"
            "  - bot: https://api.example.com/v1/public/appt/start\n"
            "    name: deployed\n"
            "    runner_body: {data: {prompt: prompts/v1.md}}\n"
            "    scenarios: [simple_math]\n"
            "  - bot: wss://host/ws\n"
            "    scenarios: [simple_math]\n"
        )
        runs = EvalManifest.load(self.manifest_path).runs
        start, ws = runs[0], runs[1]
        self.assertEqual(start.bot_url, "https://api.example.com/v1/public/appt/start")
        self.assertIsNone(start.bot_path)
        self.assertEqual(start.runner_body, {"prompt": "prompts/v1.md"})
        self.assertEqual(ws.bot_url, "wss://host/ws")
        self.assertIsNone(ws.bot_path)

    def test_scenario_paths_resolve_relative_to_manifest(self):
        m = EvalManifest.load(self.manifest_path)
        special = m.runs[2]
        # A path-like scenario bypasses scenarios_dir and resolves to the manifest.
        self.assertEqual(special.scenario, "special")
        self.assertEqual(special.scenario_path, self.base / "other" / "special.yaml")
        self.assertEqual(special.runner_body_path, self.base / "bodies" / "cat.yaml")
        self.assertIsNone(special.runner_body)

    def test_include_dirs_load_scenarios_that_include_shared_blocks(self):
        (self.base / "shared").mkdir()
        (self.base / "shared" / "judge_text.yaml").write_text(
            "modality: text\neval: {service: ollama, model: shared-judge}\n"
        )
        (self.base / "my-scenarios").mkdir()
        (self.base / "my-scenarios" / "greet.yaml").write_text(
            "name: greet\njudge: !include judge_text.yaml\n"
            "scenarios:\n  - name: hello\n    turns: [{user: hi}]\n"
        )
        self.manifest_path.write_text(
            "scenarios_dir: my-scenarios\ninclude_dirs: [shared]\n"
            "suite:\n  - bot: a.py\n    scenarios: [greet]\n"
        )
        cli_dir = self.base / "first"
        run = EvalManifest.load(self.manifest_path, include_dirs=[cli_dir]).runs[0]
        self.assertEqual(run.scenario, "greet/hello")
        self.assertEqual(run.loaded.judge["model"], "shared-judge")
        # The command line's directories come first, then the manifest's.
        self.assertEqual(run.include_dirs, (cli_dir.resolve(), self.base / "shared"))
        # A run that reads its file again (as the harness worker does) finds the block too.
        self.assertEqual(
            dataclasses.replace(run, loaded=None).load().judge["model"], "shared-judge"
        )

    def test_include_dirs_must_be_a_list(self):
        self.manifest_path.write_text("include_dirs: shared\nsuite:\n  - bot: a.py\n")
        with self.assertRaisesRegex(ValueError, "'include_dirs:' must be a list"):
            EvalManifest.load(self.manifest_path)

    def test_runner_body_given_inline(self):
        self.manifest_path.write_text(
            "suite:\n"
            "  - bot: a.py\n"
            "    runner_body:\n"
            "      data: {model: gpt-4o-mini, question: hi}\n"
            "    scenarios: [x]\n"
        )
        run = EvalManifest.load(self.manifest_path).runs[0]
        self.assertEqual(run.runner_body, {"model": "gpt-4o-mini", "question": "hi"})
        self.assertIsNone(run.runner_body_path)

    def test_bare_runner_body_path_is_deprecated(self):
        self.manifest_path.write_text(
            "suite:\n  - bot: a.py\n    runner_body: bodies/cat.yaml\n    scenarios: [x]\n"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run = EvalManifest.load(self.manifest_path).runs[0]
        self.assertEqual([w.category for w in caught], [DeprecationWarning])
        self.assertIn("runner_body: {path: <file>}", str(caught[0].message))
        self.assertEqual(run.runner_body_path, self.base / "bodies" / "cat.yaml")

    def test_runner_body_must_be_a_path_or_data(self):
        for bad in (
            "{path: a.yaml, data: {}}",
            "{}",
            "{file: a.yaml}",
            "[a.yaml]",
            "{data: a.yaml}",
        ):
            self.manifest_path.write_text(
                f"suite:\n  - bot: a.py\n    runner_body: {bad}\n    scenarios: [x]\n"
            )
            with self.assertRaises(ValueError, msg=bad) as ctx:
                EvalManifest.load(self.manifest_path)
            self.assertIn("'runner_body:'", str(ctx.exception))

    def test_defaults(self):
        (self.base / "minimal.yaml").write_text("suite: []\n")
        m = EvalManifest.load(self.base / "minimal.yaml")
        self.assertEqual(m.concurrency, DEFAULT_CONCURRENCY)
        self.assertEqual(m.spawn, DEFAULT_SPAWN)
        self.assertFalse(m.record)
        self.assertIsNone(m.runs_dir)
        self.assertEqual(m.runs, [])

    def test_overrides_win(self):
        m = EvalManifest.load(self.manifest_path, concurrency=8, record=False, spawn="x {bot}")
        self.assertEqual(m.concurrency, 8)
        self.assertFalse(m.record)
        self.assertEqual(m.spawn, "x {bot}")

    def test_an_entry_caps_its_own_concurrency(self):
        self.manifest_path.write_text(
            "suite:\n"
            "  - bot: a.py\n    concurrency: 2\n    scenarios: [x, y]\n"
            "  - bot: b.py\n    scenarios: [x]\n"
            "  - bot: a.py\n    scenarios: [z]\n"
        )
        m = EvalManifest.load(self.manifest_path, concurrency=8)
        self.assertEqual([r.concurrency for r in m.runs], [2, 2, None, None])
        self.assertEqual([r.entry for r in m.runs], [0, 0, 1, 2])
        # The command line's cap is the suite's, not the entry's.
        self.assertEqual(m.concurrency, 8)

    def test_entry_concurrency_must_be_a_positive_integer(self):
        for bad in ("0", "-1", "two", "true", "1.5"):
            self.manifest_path.write_text(
                f"suite:\n  - bot: a.py\n    concurrency: {bad}\n    scenarios: [x]\n"
            )
            with self.assertRaises(ValueError, msg=bad) as ctx:
                EvalManifest.load(self.manifest_path)
            self.assertIn("'concurrency:'", str(ctx.exception))


class TestManifestDetection(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name: str, text: str) -> Path:
        path = self.base / name
        path.write_text(text)
        return path

    def test_a_suite_list_is_a_manifest(self):
        self.assertTrue(is_manifest_file(self._write("m.yaml", MANIFEST)))
        self.assertTrue(is_manifest_file(self._write("empty.yaml", "suite: []\n")))

    def test_a_scenario_file_is_not_a_manifest(self):
        for text in (
            "name: g\nscenarios:\n  - name: a\n    turns: []\n",
            "name: s\nturns: []\n",
            "name: sim\npersona: a caller\ngoal: book\nsuccess: booked\n",
        ):
            self.assertFalse(is_manifest_file(self._write("s.yaml", text)), text)

    def test_an_include_fragment_is_not_a_manifest(self):
        self.assertFalse(is_manifest_file(self._write("judge.yaml", "model: gemma4:12b\n")))

    def test_an_unreadable_file_is_not_a_manifest(self):
        self.assertFalse(is_manifest_file(self.base / "missing.yaml"))
        self.assertFalse(is_manifest_file(self._write("bad.yaml", "suite: [\n")))
        self.assertFalse(is_manifest_file(self._write("list.yaml", "- a\n- b\n")))

    def test_loading_a_file_without_a_suite_list_is_an_error(self):
        for text in ("name: s\nturns: []\n", "bots_dir: bots\n", "", "suite: x\n"):
            path = self._write("not-a-manifest.yaml", text)
            with self.assertRaises(ValueError, msg=text) as ctx:
                EvalManifest.load(path)
            self.assertIn("'suite:'", str(ctx.exception))
            self.assertIn("scenario", str(ctx.exception))


class TestCapturePipelineLogs(unittest.TestCase):
    def test_writes_sections_per_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            with capture_pipeline_logs(logs_dir, "run1", name="simple_math", enabled=True):
                with logger.contextualize(eval_pipeline="judge"):
                    logger.debug("judge line")
                logger.debug("harness line")

            content = (logs_dir / "run1.debug.log").read_text()
            self.assertIn("===== judge logs: simple_math =====", content)
            self.assertIn("judge line", content)
            self.assertIn("===== harness logs: simple_math =====", content)
            self.assertIn("harness line", content)

    def test_disabled_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            with capture_pipeline_logs(logs_dir, "run1", name="x", enabled=False):
                logger.debug("dropped")
            self.assertEqual(list(logs_dir.iterdir()), [])

    def test_concurrent_runs_do_not_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp)
            # Logs emitted under a different eval_run id must not land in run1's file.
            with capture_pipeline_logs(logs_dir, "run1", name="a", enabled=True):
                logger.debug("mine")
                with logger.contextualize(eval_run="run2"):
                    logger.debug("theirs")
            content = (logs_dir / "run1.debug.log").read_text()
            self.assertIn("mine", content)
            self.assertNotIn("theirs", content)


class TestSuiteUpdateEvent(unittest.IsolatedAsyncioTestCase):
    """``on_update`` handlers see each run enter ``running`` and reach ``done``."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logs_dir = Path(self._tmp.name)
        # A bot path that doesn't exist: the run errors out before spawning
        # anything, which is enough to drive both status changes.
        run = EvalRun(
            bot="missing.py",
            scenario="none",
            scenario_path=self.logs_dir / "none.yaml",
            bot_path=self.logs_dir / "missing.py",
        )
        self.suite = EvalSuite(
            EvalManifest(
                runs=[run],
                spawn=DEFAULT_SPAWN,
                python=sys.executable,
                concurrency=1,
                repeat=1,
                base_port=7900,
                runs_dir=self.logs_dir,
                record=False,
                cache_dir=None,
            )
        )

    def tearDown(self):
        self._tmp.cleanup()
        # EvalSuite.run() drops every log sink to keep stdout clean for its caller;
        # put loguru's default back so the rest of the session still logs.
        logger.remove()
        logger.add(sys.stderr)

    async def test_event_handler_receives_runs(self):
        seen = []

        @self.suite.event_handler("on_update")
        async def on_update(source, run):
            seen.append((source, run.status))

        await self.suite.run(self.logs_dir)

        self.assertTrue(all(source is self.suite for source, _ in seen))
        self.assertEqual([status for _, status in seen], ["running", "done"])

    async def test_callback_is_deprecated_and_still_called(self):
        seen = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await self.suite.run(self.logs_dir, on_update=lambda run: seen.append(run.status))
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DeprecationWarning)
        # The callback takes only the run, not the suite an event handler gets.
        self.assertEqual(seen, ["running", "done"])

    async def test_deprecated_knobs_still_work(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await self.suite.run(self.logs_dir, use_cache=False, default_timeout_ms=1234)
        self.assertEqual([w.category for w in caught], [DeprecationWarning])
        self.assertIn("`EvalSuite.run(", str(caught[0].message))

    async def test_callback_stays_scoped_to_the_call_it_was_passed_to(self):
        """The callback is a per-call parameter, so a reused suite doesn't accumulate it."""
        seen = []
        callback = lambda run: seen.append(run.status)  # noqa: E731

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            await self.suite.run(self.logs_dir, on_update=callback)
            self.assertEqual(seen, ["running", "done"])

            # Passing it again reports each change once more, not twice.
            await self.suite.run(self.logs_dir, on_update=callback)
            self.assertEqual(seen, ["running", "done"] * 2)

        # Omitting it stops the reporting.
        await self.suite.run(self.logs_dir)
        self.assertEqual(seen, ["running", "done"] * 2)


class TestBotConcurrency(unittest.IsolatedAsyncioTestCase):
    """The suite keeps ``concurrency`` runs going; an entry's own cap limits its runs in flight."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logs_dir = Path(self._tmp.name)
        (self.logs_dir / "s.yaml").write_text("name: s\n")

    def tearDown(self):
        self._tmp.cleanup()
        _restore_logger()

    def _suite(self, runs: list[EvalRun], concurrency: int, repeat: int = 1) -> EvalSuite:
        for run in runs:
            assert run.bot_path is not None
            run.bot_path.touch()
        return EvalSuite(_manifest(runs, concurrency=concurrency, repeat=repeat))

    async def _run(self, suite: EvalSuite, hold: float = 0.05):
        with _SuiteProcesses(hold=hold).patched():
            await suite.run(self.logs_dir)

    @staticmethod
    def _count_overlap(suite: EvalSuite, key=lambda run: run.bot) -> dict:
        """Record the most runs going at once per ``key`` (the bot) and in all."""
        active: dict = {}
        peak: dict = {"total": 0}

        @suite.event_handler("on_update")
        async def on_update(suite, run):
            k = key(run)
            if run.status == "running":
                active[k] = active.get(k, 0) + 1
                peak[k] = max(peak.get(k, 0), active[k])
                peak["total"] = max(peak["total"], sum(active.values()))
            elif run.status == "done":
                active[k] -= 1

        return peak

    @staticmethod
    def _record_starts(suite: EvalSuite, describe) -> list:
        """Record each run as it starts, as ``describe`` gives it."""
        started = []

        @suite.event_handler("on_update")
        async def on_update(suite, run):
            if run.status == "running":
                started.append(describe(run))

        return started

    def _runs(self, bots: dict[str, int], **kwargs) -> list[EvalRun]:
        return [
            EvalRun(
                bot=bot,
                scenario=f"s{i}",
                scenario_path=self.logs_dir / "s.yaml",
                bot_path=self.logs_dir / bot,
                concurrency=kwargs.get(bot),
                entry=entry,
            )
            for entry, (bot, count) in enumerate(bots.items())
            for i in range(count)
        ]

    def _entry_run(
        self, label: str, scenario: str, entry: int, attempt: int = 1, concurrency=None
    ) -> EvalRun:
        return EvalRun(
            bot="bot.py",
            name=label,
            scenario=scenario,
            bot_path=self.logs_dir / "bot.py",
            scenario_path=self.logs_dir / "s.yaml",
            entry=entry,
            attempt=attempt,
            concurrency=concurrency,
        )

    async def test_one_entry_fills_every_slot(self):
        runs = self._runs({"a.py": 10})
        suite = self._suite(runs, concurrency=4)
        peak = self._count_overlap(suite)

        await self._run(suite)

        self.assertEqual(peak["a.py"], 4)
        self.assertEqual([r.status for r in runs], ["done"] * 10)

    async def test_an_entry_cap_limits_its_runs_in_flight(self):
        runs = self._runs({"capped.py": 3, "plain.py": 3}, **{"capped.py": 1})
        suite = self._suite(runs, concurrency=4)
        peak = self._count_overlap(suite)

        await self._run(suite)

        self.assertEqual(peak["capped.py"], 1)
        self.assertEqual(peak["total"], 4)
        self.assertEqual([r.status for r in runs], ["done"] * 6)

    async def test_each_entry_has_its_own_cap_and_none_without_one(self):
        runs = [
            self._entry_run(label, f"s{i}", entry, concurrency=cap)
            for entry, (label, cap) in enumerate((("a", 3), ("b", 2), ("c", None)))
            for i in range(5)
        ]
        suite = self._suite(runs, concurrency=15)
        peak = self._count_overlap(suite, key=lambda run: run.entry)

        await self._run(suite)

        self.assertEqual((peak[0], peak[1], peak[2]), (3, 2, 5))

    async def test_an_entry_cap_holds_across_attempts(self):
        runs = [
            EvalRun(
                bot=bot,
                scenario="s",
                scenario_path=self.logs_dir / "s.yaml",
                bot_path=self.logs_dir / bot,
                concurrency=1 if bot == "capped.py" else None,
                entry=entry,
                attempt=attempt,
            )
            for attempt in (1, 2, 3)
            for entry, bot in enumerate(("capped.py", "plain.py"))
        ]
        suite = self._suite(runs, concurrency=2, repeat=3)
        peak = self._count_overlap(suite)

        await self._run(suite)

        self.assertEqual(peak["capped.py"], 1)
        self.assertEqual(peak["total"], 2)
        self.assertEqual([r.status for r in runs], ["done"] * 6)

    async def test_an_entry_cap_leaves_another_entry_for_the_same_bot_alone(self):
        runs = [
            EvalRun(
                bot="a.py",
                scenario=f"s{entry}{i}",
                scenario_path=self.logs_dir / "s.yaml",
                bot_path=self.logs_dir / "a.py",
                concurrency=1 if entry == 0 else None,
                entry=entry,
            )
            for entry in (0, 1)
            for i in range(3)
        ]
        suite = self._suite(runs, concurrency=4)
        peak = self._count_overlap(suite, key=lambda run: run.entry)

        await self._run(suite)

        self.assertEqual(peak[0], 1)
        self.assertEqual(peak[1], 3)
        self.assertEqual(peak["total"], 4)
        self.assertEqual([r.status for r in runs], ["done"] * 6)

    async def test_runs_are_taken_in_manifest_order(self):
        runs = [
            EvalRun(
                bot=bot,
                scenario=scenario,
                scenario_path=self.logs_dir / "s.yaml",
                bot_path=self.logs_dir / bot,
                entry=entry,
            )
            for entry, bot, scenario in (
                (0, "a.py", "s1"),
                (0, "a.py", "s2"),
                (0, "a.py", "s3"),
                (1, "b.py", "s1"),
                (2, "c.py", "s1"),
                (2, "c.py", "s2"),
                (3, "a.py", "s4"),
            )
        ]
        suite = self._suite(runs, concurrency=1)
        started = self._record_starts(suite, lambda run: (run.bot, run.scenario))

        await self._run(suite, hold=0)

        # One at a time, each entry's scenarios run together, in manifest
        # order, and a bot's second entry waits for its place.
        self.assertEqual(
            started,
            [
                ("a.py", "s1"),
                ("a.py", "s2"),
                ("a.py", "s3"),
                ("b.py", "s1"),
                ("c.py", "s1"),
                ("c.py", "s2"),
                ("a.py", "s4"),
            ],
        )

    async def test_a_labels_second_entry_keeps_its_manifest_place(self):
        runs = [
            self._entry_run("a", "s1", 0),
            self._entry_run("a", "s2", 0),
            self._entry_run("b", "s1", 1),
            self._entry_run("a", "s3", 2),
            self._entry_run("c", "s1", 3),
        ]
        suite = self._suite(runs, concurrency=1)
        started = self._record_starts(suite, lambda run: (run.label, run.scenario))

        await self._run(suite, hold=0)

        self.assertEqual(started, [("a", "s1"), ("a", "s2"), ("b", "s1"), ("a", "s3"), ("c", "s1")])

    async def test_attempts_run_attempt_major(self):
        runs = [
            self._entry_run("a", "s1", 0, 1),
            self._entry_run("a", "s2", 0, 1),
            self._entry_run("b", "s1", 1, 1),
            self._entry_run("a", "s1", 0, 2),
            self._entry_run("a", "s2", 0, 2),
            self._entry_run("b", "s1", 1, 2),
        ]
        # Given entry-major, the suite still takes every first attempt first.
        runs.sort(key=lambda run: run.entry)
        suite = self._suite(runs, concurrency=1, repeat=2)
        started = self._record_starts(suite, lambda run: (run.label, run.scenario, run.attempt))

        await self._run(suite, hold=0)

        self.assertEqual(
            started,
            [
                ("a", "s1", 1),
                ("a", "s2", 1),
                ("b", "s1", 1),
                ("a", "s1", 2),
                ("a", "s2", 2),
                ("b", "s1", 2),
            ],
        )


class TestRunFiles(unittest.IsolatedAsyncioTestCase):
    async def test_prefix_carries_the_bot_and_the_name_when_the_entry_has_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "bot.py").touch()
            (base / "s.yaml").touch()

            def run(**kwargs) -> EvalRun:
                return EvalRun(
                    bot="turns/bot.py",
                    bot_path=base / "bot.py",
                    scenario_path=base / "s.yaml",
                    **kwargs,
                )

            suite = EvalSuite(
                _manifest(
                    [
                        run(scenario="scripted/turn"),
                        run(name="groq/llama", scenario="scripted/turn"),
                        run(name="groq/llama", scenario="turn", attempts=2, attempt=2),
                    ]
                )
            )
            try:
                with _SuiteProcesses().patched():
                    await suite.run(base / "logs", results_path=base / "results.jsonl")
            finally:
                _restore_logger()
            lines = (base / "results.jsonl").read_text().splitlines()
            logs = {Path(json.loads(line)["artifacts"]["log"]).name for line in lines}

        self.assertEqual(
            logs,
            {
                "turns_bot.py__scripted__turn.log",
                "turns_bot.py__groq_llama__scripted__turn.log",
                "turns_bot.py__groq_llama__turn__002.log",
            },
        )


class TestSpawnWithRunnerBody(unittest.IsolatedAsyncioTestCase):
    """An inline body reaches the bot as a file; a body file sets the bot's directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        (self.base / "bodies").mkdir()
        (self.base / "x.yaml").touch()
        # The "bot" records its argv and working directory, then exits.
        self.bot = self.base / "bot.py"
        self.bot.write_text(
            "import json, os, sys\nprint(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd()}))\n"
        )

    def tearDown(self):
        self._tmp.cleanup()
        _restore_logger()

    async def _spawn(self, run: EvalRun) -> dict:
        """What the bot saw when the suite spawned it for ``run``."""
        suite = EvalSuite(_manifest([run]))
        results = self.base / "results.jsonl"
        with _SuiteProcesses(real_bots=True, wait_for_bots=True).patched():
            await suite.run(self.base / "logs", results_path=results)
        log = Path(json.loads(results.read_text())["artifacts"]["log"])
        return json.loads(log.read_text())

    async def test_inline_body_is_written_for_the_bot(self):
        run = EvalRun(
            bot="bot.py",
            scenario="x",
            scenario_path=self.base / "x.yaml",
            bot_path=self.bot,
            runner_body={"model": "gpt-4o-mini"},
        )
        seen = await self._spawn(run)
        self.assertEqual(seen["argv"][:2], ["--port", "7900"])
        self.assertEqual(seen["argv"][2], "--runner-body")
        body_path = Path(seen["argv"][3])
        self.assertEqual(body_path.parent, self.base / "logs")
        self.assertEqual(json.loads(body_path.read_text()), {"model": "gpt-4o-mini"})
        # No body file to anchor it, so the bot runs where the suite does.
        self.assertEqual(seen["cwd"], os.getcwd())

    async def test_body_file_is_the_bots_directory(self):
        body = self.base / "bodies" / "cat.yaml"
        body.write_text("image_path: cat.jpg\n")
        run = EvalRun(
            bot="bot.py",
            scenario="x",
            scenario_path=self.base / "x.yaml",
            bot_path=self.bot,
            runner_body_path=body,
        )
        seen = await self._spawn(run)
        self.assertEqual(seen["argv"][2:], ["--runner-body", str(body)])
        self.assertEqual(Path(seen["cwd"]).resolve(), body.parent)


class TestStopBot(unittest.IsolatedAsyncioTestCase):
    """A run's bot is terminated as soon as the run ends: its dev runner outlives the session."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        (self.base / "x.yaml").touch()

    def tearDown(self):
        self._tmp.cleanup()
        _restore_logger()

    async def _run(self, bot_code: str, *, wait_for_bots: bool):
        """Run a scenario against a bot running ``bot_code``; return the bot's process."""
        bot = self.base / "bot.py"
        bot.write_text(bot_code)
        run = EvalRun(bot="bot.py", scenario="x", scenario_path=self.base / "x.yaml", bot_path=bot)
        processes = _SuiteProcesses(real_bots=True, wait_for_bots=wait_for_bots)
        with processes.patched():
            await EvalSuite(_manifest([run])).run(self.base / "logs")
        return processes.bots[0]

    async def test_running_bot_is_terminated_promptly(self):
        started = time.monotonic()

        bot = await self._run("import time; time.sleep(60)", wait_for_bots=False)

        self.assertIsNotNone(bot.returncode)
        self.assertLess(time.monotonic() - started, 5)

    async def test_exited_bot_is_left_alone(self):
        bot = await self._run("pass", wait_for_bots=True)

        self.assertEqual(bot.returncode, 0)


class TestSpawnBotHelper(unittest.IsolatedAsyncioTestCase):
    """Module-level ``spawn_bot`` / ``stop_bot`` start and stop one bot outside a suite."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        (self.base / "bodies").mkdir()
        # The "bot" records its argv, working directory, and variant env var, then exits.
        self.bot = self.base / "my bot.py"
        self.bot.write_text(
            "import json, os, sys\n"
            "print(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd(),"
            " 'variant': os.environ.get('PIPECAT_EVAL_VARIANT'),"
            " 'path': os.environ.get('PATH')}))\n"
        )
        self.log = self.base / "bot.log"

    def tearDown(self):
        self._tmp.cleanup()

    async def _spawn(self, **kwargs) -> dict:
        from pipecat.evals.suite import spawn_bot

        proc = await spawn_bot(
            spawn_template=kwargs.pop("spawn_template", DEFAULT_SPAWN),
            python=sys.executable,
            bot_path=self.bot,
            port=kwargs.pop("port", 7911),
            log_path=self.log,
            **kwargs,
        )
        await proc.wait()
        return json.loads(self.log.read_text())

    async def test_argv_from_template_keeps_spaced_path_whole(self):
        seen = await self._spawn()
        self.assertEqual(seen["argv"], ["--port", "7911"])
        self.assertEqual(seen["cwd"], os.getcwd())

    async def test_custom_template_tokens_substituted(self):
        seen = await self._spawn(spawn_template="{python} {bot} --port {port} --extra x{port}")
        self.assertEqual(seen["argv"], ["--port", "7911", "--extra", "x7911"])

    async def test_inline_body_written_to_body_path(self):
        body_path = self.base / "run.body.json"
        seen = await self._spawn(runner_body={"model": "m"}, body_path=body_path)
        self.assertEqual(seen["argv"][2:], ["--runner-body", str(body_path)])
        self.assertEqual(json.loads(body_path.read_text()), {"model": "m"})
        self.assertEqual(seen["cwd"], os.getcwd())

    async def test_body_file_sets_cwd(self):
        body = self.base / "bodies" / "cat.yaml"
        body.write_text("image_path: cat.jpg\n")
        seen = await self._spawn(runner_body_path=body)
        self.assertEqual(seen["argv"][2:], ["--runner-body", str(body)])
        self.assertEqual(Path(seen["cwd"]).resolve(), body.parent)

    async def test_env_overlays_parent_environment(self):
        seen = await self._spawn(env={"PIPECAT_EVAL_VARIANT": "b"})
        self.assertEqual(seen["variant"], "b")
        self.assertEqual(seen["path"], os.environ.get("PATH"))

    async def test_stop_bot_terminates_running_bot(self):
        from pipecat.evals.suite import stop_bot

        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(60)"
        )
        await stop_bot(proc)
        self.assertIsNotNone(proc.returncode)

    async def test_stop_bot_kills_after_timeout(self):
        from pipecat.evals.suite import stop_bot

        # Ignores SIGTERM, so only the kill after the timeout ends it.
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
            " print('ready', flush=True); time.sleep(60)",
            stdout=asyncio.subprocess.PIPE,
        )
        await proc.stdout.readline()
        started = asyncio.get_running_loop().time()
        await stop_bot(proc, timeout_s=0.5)
        self.assertEqual(proc.returncode, -9)
        self.assertLess(asyncio.get_running_loop().time() - started, 5)

    async def test_stop_bot_leaves_exited_bot_alone(self):
        from pipecat.evals.suite import stop_bot

        proc = await asyncio.create_subprocess_exec(sys.executable, "-c", "pass")
        await proc.wait()
        await stop_bot(proc)
        self.assertEqual(proc.returncode, 0)


# ---------------------------------------------------------------------------
# Simulations in a manifest's scenarios: list, and their results.jsonl records.
# ---------------------------------------------------------------------------

SIMULATION = """
name: {name}
simulator: {{service: openai}}
scenarios:
  - name: {name}
    persona: "A caller."
    goal: "Get it done."
    success: "it got done"
    runs: {runs}
"""

SCRIPT = "name: {name}\nscenarios:\n  - name: {name}\n    turns: []\n"


class TestManifestSimulations(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        (self.base / "scenarios").mkdir()
        (self.base / "scenarios" / "book.yaml").write_text(SIMULATION.format(name="book", runs=3))
        (self.base / "scenarios" / "once.yaml").write_text(SIMULATION.format(name="once", runs=1))
        (self.base / "scenarios" / "greet.yaml").write_text(SCRIPT.format(name="greet"))

    def tearDown(self):
        self._tmp.cleanup()

    def _manifest(self, text: str, **overrides) -> EvalManifest:
        path = self.base / "manifest.yaml"
        path.write_text(text)
        return EvalManifest.load(path, **overrides)

    def test_the_file_says_which_kind_a_scenario_is_and_how_often_it_runs(self):
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [greet, book, once]\n")
        by_name = {}
        for run in manifest.runs:
            by_name.setdefault(run.scenario, []).append(run)
        self.assertEqual([r.attempt for r in by_name["book/book"]], [1, 2, 3])
        self.assertEqual([r.attempt for r in by_name["once/once"]], [1])
        self.assertEqual([r.attempt for r in by_name["greet/greet"]], [1])
        book = by_name["book/book"][0]
        self.assertEqual(book.kind, "simulation")
        self.assertEqual(book.attempts, 3)
        self.assertFalse(book.sweep)  # its runs are a requirement
        self.assertEqual(book.scenario_path, self.base / "scenarios" / "book.yaml")
        greet = by_name["greet/greet"][0]
        self.assertEqual(greet.kind, "script")
        self.assertEqual(greet.attempts, 1)
        self.assertFalse(greet.sweep)
        # Attempt-major: every scenario's first attempt precedes any second one.
        self.assertEqual([r.attempt for r in manifest.runs], [1, 1, 1, 2, 3])

    def test_a_rubric_entry_has_no_run(self):
        (self.base / "scenarios" / "mixed.yaml").write_text(
            SCRIPT.format(name="mixed") + "  - name: production\n    success: it got done\n"
        )
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [mixed]\n")
        self.assertEqual([r.scenario for r in manifest.runs], ["mixed/mixed"])

    def test_repeat_overrides_a_simulations_runs(self):
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [book]\n", repeat=2)
        self.assertEqual([r.attempt for r in manifest.runs], [1, 2])
        self.assertEqual(manifest.runs[0].attempts, 2)
        # A repeat makes the suite a measurement.
        self.assertTrue(all(r.sweep for r in manifest.runs))

    def test_a_repeat_of_one_is_an_override_too(self):
        """Set on the command line or in the manifest, 1 means one run, not the file's three."""
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [book]\n", repeat=1)
        self.assertEqual([r.attempt for r in manifest.runs], [1])
        manifest = self._manifest("repeat: 1\nsuite:\n  - bot: bot.py\n    scenarios: [book]\n")
        self.assertEqual([r.attempt for r in manifest.runs], [1])

    def test_a_folder_in_a_name_stays_under_the_scenarios_dir(self):
        (self.base / "scenarios" / "scripted").mkdir()
        (self.base / "scenarios" / "scripted" / "greet.yaml").write_text(
            SCRIPT.format(name="greet")
        )
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [scripted/greet]\n")
        run = manifest.runs[0]
        self.assertEqual(run.scenario, "greet/greet")
        self.assertEqual(run.scenario_path, self.base / "scenarios" / "scripted" / "greet.yaml")

    def test_the_suite_filters_by_kind(self):
        from pipecat.evals.suite import EvalSuite

        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [greet, book]\n")
        runs = EvalSuite(manifest).filter(kind=EvalKind.SIMULATION)
        self.assertEqual({r.scenario for r in runs}, {"book/book"})
        self.assertEqual(len(runs), 3)

    def test_a_missing_scenario_still_gets_a_run(self):
        """Its kind can't be read, so it runs once as a scenario and reports the error."""
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [nope]\n")
        self.assertEqual(len(manifest.runs), 1)
        self.assertEqual(manifest.runs[0].scenario, "nope")
        self.assertEqual(manifest.runs[0].kind, "script")
        self.assertEqual(manifest.runs[0].attempts, 1)

    def test_a_scenario_that_is_not_valid_yaml_still_gets_a_run(self):
        (self.base / "scenarios" / "broken.yaml").write_text("name: broken\nscenarios: [\n")
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [broken]\n")
        self.assertEqual([r.scenario for r in manifest.runs], ["broken"])

    def test_a_file_contributes_a_run_per_scenario(self):
        """Each scenario runs under its own name and as its own kind."""
        (self.base / "scenarios" / "mixed.yaml").write_text(
            "name: mixed\n"
            "scenarios:\n"
            "  - name: hi\n    turns: []\n"
            "  - name: call\n    persona: p\n    goal: g\n    success: s\n    runs: 2\n"
        )
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [greet, mixed]\n")
        first = [r for r in manifest.runs if r.attempt == 1]
        self.assertEqual([r.scenario for r in first], ["greet/greet", "mixed/hi", "mixed/call"])
        self.assertEqual([r.kind for r in first], ["script", "script", "simulation"])
        self.assertEqual([r.attempts for r in first], [1, 1, 2])
        self.assertTrue(all(r.scenario_path.name == "mixed.yaml" for r in first[1:]))
        # A scenario's name is a file stem without the slash.
        self.assertEqual(first[1].stem, "mixed__hi")

    def test_the_suite_filters_by_scenario_name_or_either_half(self):
        from pipecat.evals.suite import EvalSuite

        (self.base / "scenarios" / "mixed.yaml").write_text(
            "name: mixed\nscenarios:\n  - name: hi\n    turns: []\n  - name: bye\n    turns: []\n"
        )
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [greet, mixed]\n")
        names = lambda runs: [r.scenario for r in runs]
        self.assertEqual(names(EvalSuite(manifest).filter(scenario="mixed/hi")), ["mixed/hi"])
        self.assertEqual(names(EvalSuite(manifest).filter(scenario="hi")), ["mixed/hi"])
        self.assertEqual(
            names(EvalSuite(manifest).filter(scenario="mixed")), ["mixed/hi", "mixed/bye"]
        )
        self.assertEqual(names(EvalSuite(manifest).filter(scenario="greet")), ["greet/greet"])

    def test_a_run_loads_its_own_scenario(self):
        (self.base / "scenarios" / "mixed.yaml").write_text(
            "name: mixed\nscenarios:\n  - name: hi\n    turns: []\n  - name: bye\n    turns: []\n"
        )
        manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [mixed]\n")
        # Built from a loaded file, the runs hold their scenarios already.
        self.assertTrue(all(r.loaded is not None for r in manifest.runs))
        self.assertEqual([r.load().name for r in manifest.runs], ["mixed/hi", "mixed/bye"])
        # A run that only knows its file and name reads the file.
        path = manifest.runs[0].scenario_path
        self.assertEqual(
            EvalRun(bot="b", scenario="mixed/bye", scenario_path=path).load().name, "mixed/bye"
        )
        with self.assertRaises(KeyError) as cm:
            EvalRun(bot="b", scenario="mixed/nope", scenario_path=path).load()
        self.assertIn("no scenario called 'mixed/nope'", str(cm.exception))

    def test_an_entry_name_labels_its_runs(self):
        manifest = self._manifest(
            "suite:\n"
            "  - bot: bot.py\n    name: openai/gpt-4o-mini\n    scenarios: [greet]\n"
            "  - bot: bot.py\n    name: groq/llama\n    scenarios: [greet]\n"
            "  - bot: other.py\n    scenarios: [greet]\n"
        )
        self.assertEqual(
            [r.label for r in manifest.runs], ["openai/gpt-4o-mini", "groq/llama", "other.py"]
        )
        self.assertEqual(
            [r.name for r in manifest.runs], ["openai/gpt-4o-mini", "groq/llama", None]
        )
        self.assertEqual([r.bot for r in manifest.runs], ["bot.py", "bot.py", "other.py"])
        # The pattern filter sees the name and the bot path alike.
        from pipecat.evals.suite import EvalSuite

        self.assertEqual(
            [r.label for r in EvalSuite(manifest).filter(pattern="groq")], ["groq/llama"]
        )
        self.assertEqual(len(EvalSuite(manifest).filter(pattern="bot.py")), 2)

    def test_two_entries_may_not_run_a_scenario_under_one_label(self):
        with self.assertRaises(ValueError) as cm:
            self._manifest(
                "suite:\n  - bot: bot.py\n    scenarios: [greet]\n  - bot: bot.py\n    scenarios: [greet]\n"
            )
        self.assertIn("'bot.py' runs 'greet/greet' twice", str(cm.exception))
        # The same bot on different scenarios is fine, as is a named second entry.
        self._manifest(
            "suite:\n  - bot: bot.py\n    scenarios: [greet]\n  - bot: bot.py\n    scenarios: [book]\n"
        )
        self._manifest(
            "suite:\n  - bot: bot.py\n    scenarios: [greet]\n"
            "  - bot: bot.py\n    name: again\n    scenarios: [greet]\n"
        )

    def test_an_entry_name_must_be_a_non_empty_string(self):
        for bad in ('""', "3", "[a]"):
            with self.assertRaises(ValueError, msg=bad) as cm:
                self._manifest(
                    f"suite:\n  - bot: bot.py\n    name: {bad}\n    scenarios: [greet]\n"
                )
            self.assertIn("'name:'", str(cm.exception))

    def test_a_flat_file_still_loads_and_warns(self):
        (self.base / "scenarios" / "old.yaml").write_text("name: old\nturns: []\n")
        with self.assertWarns(DeprecationWarning):
            manifest = self._manifest("suite:\n  - bot: bot.py\n    scenarios: [old]\n")
        self.assertEqual([r.scenario for r in manifest.runs], ["old"])


async def _run_with_results(base: Path, runs: list[EvalRun], results: dict[str, dict]) -> list:
    """Run ``runs`` with their workers writing back ``results``; return the results.jsonl records."""
    for run in runs:
        assert run.bot_path is not None
        run.bot_path.touch()
        run.scenario_path.touch()
    try:
        with _SuiteProcesses(results=results).patched():
            await EvalSuite(_manifest(runs)).run(base, results_path=base / "results.jsonl")
    finally:
        _restore_logger()
    return [json.loads(line) for line in (base / "results.jsonl").read_text().splitlines()]


def _worker_json(result) -> dict:
    """A result as the harness worker writes it back."""
    return json.loads(json.dumps(dataclasses.asdict(result)))


class TestScenarioRecords(unittest.IsolatedAsyncioTestCase):
    def _result(self) -> EvalScriptResult:
        return EvalScriptResult(
            scenario_name="greet",
            passed=True,
            failures=[],
            turns=[
                EvalScriptTurnResult(
                    turn_index=0,
                    status="passed",
                    expectations=[
                        EvalExpectationResult(0, "llm_marker", True, "◐"),
                        EvalExpectationResult(1, "llm_response", True, "Hi"),
                    ],
                    duration_ms=50,
                )
            ],
            duration_ms=60,
            bot_metrics=[
                {"at": 1.2, "data": {"ttfb": [{"processor": "STT#0", "value": 0.31}]}},
            ],
            function_calls=[
                {
                    "name": "cancel_appointment",
                    "args": {"appointment_id": "APT_0000"},
                    "tool_call_id": "call_1",
                    "at": 0.9,
                    "cancelled": False,
                    "result": {"status": "cancelled"},
                }
            ],
            bot_messages=[{"at": 1.0, "data": {"type": "eval-backend-state", "appointments": []}}],
        )

    def _run(self, base: Path, **kwargs) -> EvalRun:
        return EvalRun(
            bot="voice/x.py",
            scenario="greet",
            scenario_path=base / "greet.yaml",
            bot_path=base / "x.py",
            **kwargs,
        )

    async def test_result_roundtrips_through_the_worker_json(self):
        result = self._result()
        with tempfile.TemporaryDirectory() as tmp:
            run = self._run(Path(tmp))
            await _run_with_results(Path(tmp), [run], {"greet": _worker_json(result)})
        self.assertEqual(run.result, result)

    async def test_results_jsonl_record_keeps_what_each_expectation_matched(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = self._run(base, name="openai/gpt-4o-mini")
            [record] = await _run_with_results(base, [run], {"greet": _worker_json(self._result())})
        self.assertTrue(record["passed"])
        self.assertEqual((record["bot"], record["name"]), ("voice/x.py", "openai/gpt-4o-mini"))
        self.assertEqual(
            record["turns"][0]["expectations"],
            [
                {
                    "expectation_index": 0,
                    "event_name": "llm_marker",
                    "passed": True,
                    "matched": "◐",
                },
                {
                    "expectation_index": 1,
                    "event_name": "llm_response",
                    "passed": True,
                    "matched": "Hi",
                },
            ],
        )
        self.assertNotIn("events_seen", record)

    async def test_results_jsonl_record_keeps_the_bot_metrics_of_a_passed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            [record] = await _run_with_results(
                base, [self._run(base)], {"greet": _worker_json(self._result())}
            )
        self.assertTrue(record["passed"])
        self.assertEqual(
            record["bot_metrics"],
            [{"at": 1.2, "data": {"ttfb": [{"processor": "STT#0", "value": 0.31}]}}],
        )

    def test_results_jsonl_record_keeps_the_bots_calls_and_messages_of_a_passed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = EvalRun(
                bot="voice/x.py",
                scenario="greet",
                scenario_path=base / "greet.yaml",
                status="done",
                result=self._result(),
            )
            _append_result(base / "results.jsonl", run, "voice_x.py__greet", base, None)
            record = json.loads((base / "results.jsonl").read_text())
            self.assertTrue(record["passed"])
            self.assertEqual(record["function_calls"][0]["result"], {"status": "cancelled"})
            self.assertEqual(
                record["bot_messages"],
                [{"at": 1.0, "data": {"type": "eval-backend-state", "appointments": []}}],
            )


def _simulation_run(base: Path, scenario: str = "book", **kwargs) -> EvalRun:
    return EvalRun(
        bot="flows/x.py",
        scenario=scenario,
        scenario_path=base / "book.yaml",
        bot_path=base / "x.py",
        kind=EvalKind.SIMULATION,
        **kwargs,
    )


class TestSimulationRecords(unittest.IsolatedAsyncioTestCase):
    async def test_result_roundtrips_through_the_worker_json(self):
        result = EvalSimulationResult(
            simulation_name="book",
            succeeded=True,
            reason="booked",
            metrics=[
                EvalSimulationMetricScore(
                    name="politeness",
                    score=0.5,
                    passed=False,
                    reason="turn 2: curt",
                    min_score=1.0,
                    criterion="stays polite",
                    verdicts=[
                        EvalSimulationTurnVerdict(1, True, "warm"),
                        EvalSimulationTurnVerdict(
                            2, False, "curt", "no", 0.9, {"meets": 0.1, "fails": 0.9}
                        ),
                    ],
                )
            ],
            messages=[{"role": "user", "content": "hi"}],
            conversation=[
                {"role": "user", "content": "hi"},
                {"role": "tool_call", "name": "book", "arguments": {}, "cancelled": False},
            ],
            turns=2,
            ended_by="end_call",
            end_call={"success": True, "reason": "done"},
            duration_ms=1234,
            confidence=0.8,
            probabilities={"yes": 0.8, "no": 0.2},
            success="the bot booked a table",
            bot_metrics=[{"at": 0.5, "data": {"tokens": [{"prompt_tokens": 12}]}}],
            function_calls=[
                {
                    "name": "cancel_appointment",
                    "args": {"appointment_id": "APT_0000"},
                    "tool_call_id": "call_1",
                    "at": 0.9,
                    "cancelled": False,
                    "result": {"status": "cancelled"},
                }
            ],
            bot_messages=[{"at": 1.0, "data": {"type": "eval-backend-state", "appointments": []}}],
        )
        with tempfile.TemporaryDirectory() as tmp:
            run = _simulation_run(Path(tmp))
            await _run_with_results(Path(tmp), [run], {"book": _worker_json(result)})
        self.assertEqual(run.result, result)

    async def test_a_failed_runs_kind_is_saved_and_read_back(self):
        result = EvalSimulationResult(
            simulation_name="book",
            succeeded=False,
            reason="server rejected WebSocket connection: HTTP 403",
            error="server rejected WebSocket connection: HTTP 403",
            failure_kind="connect_failed",
        )
        saved = _worker_json(result)
        # A saved result without the field reads back without a kind.
        without_kind = {k: v for k, v in saved.items() if k != "failure_kind"}
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run, old_run = _simulation_run(base), _simulation_run(base, scenario="old")
            records = await _run_with_results(
                base, [run, old_run], {"book": saved, "old": without_kind}
            )
        assert isinstance(run.result, EvalSimulationResult)
        assert isinstance(old_run.result, EvalSimulationResult)
        self.assertEqual(run.result.failure_kind, "connect_failed")
        self.assertIsNone(old_run.result.failure_kind)
        by_scenario = {record["scenario"]: record for record in records}
        self.assertEqual(by_scenario["book"]["failure_kind"], "connect_failed")
        self.assertIsNone(by_scenario["old"]["failure_kind"])

    async def test_results_jsonl_record_for_a_simulation_run(self):
        result = EvalSimulationResult(
            simulation_name="book",
            succeeded=False,
            reason="no table",
            turns=3,
            ended_by="bot",
            events_seen=[{"type": "llm_started"}],
            bot_metrics=[{"at": 0.5, "data": {"tokens": [{"prompt_tokens": 12}]}}],
            success="the bot booked a table",
            metrics=[
                EvalSimulationMetricScore(name="politeness", score=1.0, criterion="stays polite")
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = _simulation_run(base, attempts=3, attempt=2)
            [record] = await _run_with_results(base, [run], {"book": _worker_json(result)})
        self.assertEqual(record["scenario"], "book")
        self.assertEqual(record["name"], "flows/x.py")
        self.assertEqual(record["kind"], "simulation")
        self.assertEqual(record["attempt"], 2)
        self.assertFalse(record["passed"])
        self.assertFalse(record["succeeded"])
        self.assertEqual(record["ended_by"], "bot")
        self.assertEqual(record["reason"], "no table")
        self.assertEqual(record["success"], "the bot booked a table")
        self.assertEqual(record["metrics"][0]["criterion"], "stays polite")
        self.assertEqual(
            record["bot_metrics"], [{"at": 0.5, "data": {"tokens": [{"prompt_tokens": 12}]}}]
        )
        self.assertEqual(record["events_seen"], [{"type": "llm_started"}])


class TestSimulationConversationFile(unittest.IsolatedAsyncioTestCase):
    async def test_a_finished_simulation_writes_its_conversation_and_the_record_points_to_it(self):
        conversation = [
            {"role": "user", "content": "A table at six."},
            {"role": "tool_call", "name": "book", "arguments": {"time": "6"}, "cancelled": False},
            {"role": "assistant", "content": "Booked."},
        ]
        result = EvalSimulationResult(
            simulation_name="book", succeeded=True, conversation=conversation
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run = _simulation_run(base)
            [record] = await _run_with_results(base, [run], {"book": _worker_json(result)})
            path = Path(record["artifacts"]["conversation"])
            self.assertEqual(path.parent, base)
            self.assertEqual(json.loads(path.read_text()), conversation)


if __name__ == "__main__":
    unittest.main()
