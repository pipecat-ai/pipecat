#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the simulation file format and the persona."""

import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from pipecat.evals.persona import END_CALL_FUNCTION, EvalPersona
from pipecat.evals.results import EvalSimulationResult
from pipecat.evals.scenario import (
    EvalScenarioFile,
    EvalScriptScenario,
    EvalSimulationScenario,
    describe_simulation,
)
from pipecat.evals.script import EvalFunctionCall

# A simulation's own mapping, as EvalSimulationScenario parses it.
MINIMAL = """
name: capital_curious
persona: "A curious traveler."
goal: "Learn the capital of Germany."
simulator: {service: openai, model: gpt-4o-mini}
success: "the bot said the capital of Germany is Berlin"
"""

# The same simulation as a scenario file holds it.
MINIMAL_FILE = """
name: capital_curious
simulator: {service: openai, model: gpt-4o-mini}
scenarios:
  - name: capital_curious
    persona: "A curious traveler."
    goal: "Learn the capital of Germany."
    success: "the bot said the capital of Germany is Berlin"
"""


def _write(yaml_text: str) -> Path:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
    f.write(yaml_text)
    f.close()
    return Path(f.name)


def _load_simulation(path: Path) -> EvalSimulationScenario:
    """Load a file holding one simulation's own keys at its top level.

    The keys become the one entry of a ``scenarios:`` list in a file named ``t``,
    written beside the original so relative paths resolve the same.
    """
    lines = textwrap.dedent(path.read_text(encoding="utf-8")).strip("\n").splitlines()
    entry = "\n".join([f"  - {lines[0]}", *(f"    {line}" for line in lines[1:])])
    group = path.with_name(f"{path.stem}.group.yaml")
    group.write_text(f"name: t\nscenarios:\n{entry}\n", encoding="utf-8")
    scenario = EvalScenarioFile.load(group).scenarios[0]
    assert isinstance(scenario, EvalSimulationScenario)
    return scenario


class TestSimulationLoader(unittest.TestCase):
    def test_minimal_has_defaults(self):
        s = _load_simulation(_write(MINIMAL))
        self.assertEqual(s.name, "t/capital_curious")
        self.assertEqual(s.persona, "A curious traveler.")
        self.assertEqual(s.goal, "Learn the capital of Germany.")
        self.assertEqual(s.simulator, {"service": "openai", "model": "gpt-4o-mini"})
        self.assertEqual(s.success, "the bot said the capital of Germany is Berlin")
        self.assertEqual(s.metrics, [])
        self.assertFalse(s.bot_audio)
        self.assertFalse(s.user_audio)
        self.assertEqual(s.max_turns, 20)
        self.assertEqual(s.max_duration_s, 300.0)
        self.assertEqual(s.runs, 1)
        self.assertEqual(s.judge["service"], "ollama")

    def test_metrics_and_caps(self):
        s = _load_simulation(
            _write(
                MINIMAL
                + """
metrics:
  - name: politeness
    criterion: "stayed courteous"
  - {name: accuracy, criterion: "no invented facts", min_score: 0.8}
max_turns: 5
max_duration_s: 42
runs: 3
"""
            )
        )
        self.assertEqual([m.name for m in s.metrics], ["politeness", "accuracy"])
        self.assertEqual([m.min_score for m in s.metrics], [None, 0.8])
        self.assertEqual(s.max_turns, 5)
        self.assertEqual(s.max_duration_s, 42.0)
        self.assertEqual(s.runs, 3)

    def test_a_measured_metric_takes_a_measure_and_a_range(self):
        s = _load_simulation(
            _write(
                MINIMAL
                + """
metrics:
  - measure: latency
    max_value: 2
  - name: quick
    measure: turns
    min_value: 1
    max_value: 6
"""
            )
        )
        latency, quick = s.metrics
        self.assertEqual(
            (latency.name, latency.measure, latency.max_value), ("latency", "latency", 2.0)
        )
        self.assertIsNone(latency.criterion)
        self.assertEqual((quick.measure, quick.min_value, quick.max_value), ("turns", 1.0, 6.0))
        for bad, message in (
            ("  - measure: mood\n    max_value: 1\n", "must be one of"),
            ("  - measure: turns\n", "needs a 'min_value:' or a 'max_value:'"),
            ("  - measure: turns\n    max_value: 3\n    min_score: 1\n", "takes a range"),
            (
                "  - name: both\n    criterion: x\n    measure: turns\n    max_value: 3\n",
                "one of the two",
            ),
        ):
            with self.assertRaises(ValueError, msg=bad) as cm:
                _load_simulation(_write(MINIMAL + "metrics:\n" + bad))
            self.assertIn(message, str(cm.exception))

    def test_min_score_is_a_share_and_names_are_unique(self):
        with self.assertRaises(ValueError) as cm:
            _load_simulation(
                _write(MINIMAL + "metrics:\n  - {name: a, criterion: x, min_score: 2}\n")
            )
        self.assertIn("0..1", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            _load_simulation(
                _write(
                    MINIMAL + "metrics:\n  - {name: a, criterion: x}\n  - {name: a, criterion: y}\n"
                )
            )
        self.assertIn("twice", str(cm.exception))

    def test_audio_modalities(self):
        s = _load_simulation(
            _write(
                MINIMAL
                + """
user:
  modality: audio
  speech: {service: kokoro, voice: af_heart}
judge:
  modality: audio
  transcription: {service: moonshine}
"""
            )
        )
        self.assertTrue(s.user_audio)
        self.assertEqual(s.user_speech, {"service": "kokoro", "voice": "af_heart"})
        self.assertTrue(s.bot_audio)
        self.assertEqual(s.transcriber, {"service": "moonshine"})

    def test_user_audio_requires_speech(self):
        with self.assertRaises(ValueError) as cm:
            _load_simulation(_write(MINIMAL + "user: {modality: audio}\n"))
        self.assertIn("user.speech", str(cm.exception))

    def test_required_fields(self):
        # A blank persona still marks the scenario a simulation, so it reaches the check.
        for missing in ("persona", "goal", "success"):
            text = "\n".join(
                f'{missing}: ""' if line.startswith(missing) else line
                for line in MINIMAL.splitlines()
            )
            with self.assertRaises(ValueError, msg=missing) as cm:
                _load_simulation(_write(text))
            self.assertIn(missing, str(cm.exception))

    def test_a_function_calls_measure_takes_the_calls_the_bot_should_make(self):
        s = _load_simulation(
            _write(
                MINIMAL
                + """
metrics:
  - measure: function_calls
    calls:
      - book_table
      - name: send_confirmation
        args: { channel: sms }
  - name: hands_off
    measure: function_calls
    calls: []
"""
            )
        )
        booked, hands_off = s.metrics
        self.assertEqual(booked.name, "function_calls")
        self.assertEqual(
            [(c.name, c.args) for c in booked.calls or []],
            [("book_table", None), ("send_confirmation", {"channel": "sms"})],
        )
        self.assertEqual((hands_off.measure, hands_off.calls), ("function_calls", []))
        for bad, message in (
            ("  - measure: function_calls\n", "needs a 'calls:' list"),
            (
                "  - measure: function_calls\n    calls: [book_table]\n    max_value: 1\n",
                "not a range",
            ),
            (
                "  - measure: function_calls\n    calls: [{args: {a: 1}}]\n",
                "entry #0 must be a name",
            ),
            ("  - measure: turns\n    max_value: 3\n    calls: []\n", "'calls:' belongs to"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                _load_simulation(_write(MINIMAL + "metrics:\n" + bad))

    def test_metric_needs_a_criterion(self):
        with self.assertRaises(ValueError) as cm:
            _load_simulation(_write(MINIMAL + "metrics: [{name: politeness}]\n"))
        self.assertIn("criterion", str(cm.exception))

    def test_caps_must_be_positive(self):
        with self.assertRaises(ValueError):
            _load_simulation(_write(MINIMAL + "max_turns: 0\n"))
        with self.assertRaises(ValueError):
            _load_simulation(_write(MINIMAL + "max_duration_s: -1\n"))

    def test_timeout_caps_must_be_finite(self):
        for field in ("max_duration_s", "max_silence_s"):
            for value in (".nan", ".inf", "-.inf"):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        _load_simulation(_write(MINIMAL + f"{field}: {value}\n"))

    def test_describe(self):
        text = describe_simulation(_load_simulation(_write(MINIMAL)))
        self.assertIn(
            "user  -> modality: text | persona: openai/gpt-4o-mini | max_turns: 20 | "
            "max_duration_s: 300",
            text,
        )
        self.assertIn("judge -> modality: text | eval: ollama/", text)
        self.assertIn("goal  -> Learn the capital of Germany.", text)
        self.assertEqual(len(text.splitlines()), 3)


class TestLoadScenarios(unittest.TestCase):
    def test_a_persona_makes_a_simulation(self):
        (loaded,) = EvalScenarioFile.load(_write(MINIMAL_FILE))
        self.assertIsInstance(loaded, EvalSimulationScenario)

    def test_turns_make_a_scripted_scenario(self):
        (loaded,) = EvalScenarioFile.load(
            _write("name: greet\nscenarios: [{name: greet, turns: []}]\n")
        )
        self.assertIsInstance(loaded, EvalScriptScenario)

    def test_a_scenario_is_one_kind_or_the_other(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write("name: nothing\nscenarios: [{name: nothing}]\n"))
        self.assertIn("'turns:'", str(cm.exception))
        self.assertIn("'persona:'", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write(MINIMAL_FILE + "    turns: []\n"))
        self.assertIn("not both", str(cm.exception))


class TestPersona(unittest.TestCase):
    def test_instruction_llm_and_context(self):
        llm = _FakePersonaLLM()
        persona = EvalPersona("A curious traveler.", "Learn the capital of Germany.", llm)  # type: ignore[arg-type]
        self.assertIn("A curious traveler.", persona.instruction)
        self.assertIn("Learn the capital of Germany.", persona.instruction)
        self.assertIn(END_CALL_FUNCTION, persona.instruction)
        self.assertIs(persona.llm, llm)
        context = persona.context
        self.assertEqual(context.get_messages(), [])
        tools = context.tools
        assert not isinstance(tools, type(None))
        self.assertEqual([t.name for t in tools.standard_tools], [END_CALL_FUNCTION])  # type: ignore[union-attr]


class TestSimulationRunResult(unittest.TestCase):
    def test_passed_needs_success_and_no_error(self):
        self.assertTrue(EvalSimulationResult("s", succeeded=True).passed)
        self.assertFalse(EvalSimulationResult("s", succeeded=False).passed)
        self.assertFalse(EvalSimulationResult("s", succeeded=True, error="boom").passed)


# ---------------------------------------------------------------------------
# The simulation driver, over fakes.
# ---------------------------------------------------------------------------

import asyncio  # noqa: E402
import dataclasses  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pipecat.processors.frameworks.rtvi.models as RTVI  # noqa: E402
from pipecat.evals.client import (  # noqa: E402
    BOT_ENDED_EVENT,
    HARNESS_ERROR_EVENT,
    PERSONA_TURN_EVENT,
)
from pipecat.evals.events import EvalEventStream  # noqa: E402
from pipecat.evals.judge import JudgeVerdict, RunVerdicts  # noqa: E402
from pipecat.evals.results import EvalAssertionFailure, EvalTrace  # noqa: E402
from pipecat.evals.scenario import EvalSimulationMetric  # noqa: E402
from pipecat.evals.simulation_driver import END_CALL_EVENT, EvalSimulationDriver  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.services.llm_service import FunctionCallParams  # noqa: E402


class _FakeConversationJudge:
    """Answers the judge's one run question from a script and records what it saw.

    ``verdicts`` feed the goal in order; ``turn_verdicts`` are one dict per bot
    turn, a metric left out of a dict passing that turn.
    """

    def __init__(self, verdicts: list[str], turn_verdicts: list[dict[str, str]] | None = None):
        self.verdicts = list(verdicts)
        self.turn_verdicts = list(turn_verdicts or [])
        self.transcript: list[dict] = []
        self.criteria: list[str] = []
        self.run_criteria: dict[str, str] = {}

    async def close(self):
        pass

    def add_user_message(self, text):
        self.transcript.append({"role": "user", "content": text})

    def add_assistant_message(self, text):
        self.transcript.append({"role": "assistant", "content": text})

    def add_tool_call(self, text):
        self.transcript.append({"role": "tool", "content": text})

    async def evaluate_run(self, criteria: dict[str, str], success: str):
        self.criteria.append(success)
        self.run_criteria = dict(criteria)
        turns = sum(1 for e in self.transcript if e["role"] == "assistant")
        goal = JudgeVerdict(
            verdict=self.verdicts.pop(0), reason=f"because {success}", raw_response=""
        )
        by_name = {}
        for name, criterion in criteria.items():
            by_name[name] = []
            for index in range(turns):
                scripted = self.turn_verdicts[index] if index < len(self.turn_verdicts) else {}
                by_name[name].append(
                    JudgeVerdict(
                        verdict=scripted.get(name, "yes"),
                        reason=f"because {criterion}",
                        raw_response="",
                    )
                )
        return RunVerdicts(goal=goal, turns=by_name)


class _FakePersonaLLM:
    def __init__(self):
        self.handlers: dict = {}

    def register_function(self, name, handler, **kwargs):
        self.handlers[name] = handler


class _FakeClient:
    def __init__(self, stream: EvalEventStream):
        self.hung_up = False
        # Whether the run's end found a persona reply still owed, to cut off.
        self.cut_off = False
        self._stream = stream

    async def hang_up(self):
        self.hung_up = True

    async def cut_off_persona(self):
        self.cut_off = self._stream.persona_asked_at is not None

    async def report_end_call(self, event: dict):
        await self._stream.append(event)


def _simulation(**overrides) -> EvalSimulationScenario:
    fields = dict(
        name="capital",
        persona="A traveler.",
        goal="Learn the capital of Germany.",
        simulator={"service": "openai"},
        success="the bot said Berlin",
        max_turns=10,
        max_duration_s=5.0,
    )
    fields.update(overrides)
    return EvalSimulationScenario(**fields)


def _driver(
    simulation: EvalSimulationScenario,
    judge,
    progress_records: list | None = None,
):
    trace = EvalTrace()
    stream = EvalEventStream(bot_audio=simulation.bot_audio, trace=trace)
    llm = _FakePersonaLLM()
    client = _FakeClient(stream)

    async def progress(record):
        if progress_records is not None:
            progress_records.append(record)

    driver = EvalSimulationDriver(
        simulation=simulation,
        persona=EvalPersona(simulation.persona, simulation.goal, llm),  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        stream=stream,
        judge=judge,
        trace=trace,
        progress=progress,
    )
    return driver, stream, llm, client


async def _end_call(llm: _FakePersonaLLM, **arguments):
    """Invoke the registered end_call the way the LLM service would."""
    results: list = []

    async def result_callback(result, *, properties=None):
        results.append((result, properties))

    params = FunctionCallParams(
        function_name="end_call",
        tool_call_id="c1",
        arguments=arguments,
        llm=llm,  # type: ignore[arg-type]
        pipeline_worker=SimpleNamespace(),  # type: ignore[arg-type]
        context=LLMContext(),
        result_callback=result_callback,
    )
    await llm.handlers["end_call"](params)
    return results


class TestSimulationDriver(unittest.IsolatedAsyncioTestCase):
    async def test_end_call_ends_the_run_and_the_judge_sees_the_swapped_conversation(self):
        # The second bot turn is short but the judge finds it curt.
        judge = _FakeConversationJudge(["yes"], [{}, {"brevity": "no"}])
        metrics = [
            EvalSimulationMetric("politeness", "stayed polite", min_score=1.0),
            EvalSimulationMetric("brevity", "kept it short"),
        ]
        driver, stream, llm, client = _driver(_simulation(metrics=metrics), judge)

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Hi! How can I help?"})
            await stream.append(
                {"type": PERSONA_TURN_EVENT, "text": "What is the capital of Germany?"}
            )
            await stream.append({"type": "llm_response", "text": "Berlin."})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Thanks!"})
            results = await _end_call(llm, success=True, reason="I got my answer")
            self.assertEqual(results[0][0], {"status": "call ended"})
            self.assertFalse(results[0][1].run_llm)
            # The bot's reply to the persona's last line closes the conversation.
            await stream.append({"type": "llm_response", "text": "You're welcome!"})

        task = asyncio.create_task(conversation())
        failures = await driver.run()
        await task

        self.assertEqual(failures, [])
        self.assertTrue(client.hung_up)
        # One judge call saw the whole conversation, the criteria, and the goal.
        self.assertEqual(
            judge.transcript,
            [
                {"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "user", "content": "What is the capital of Germany?"},
                {"role": "assistant", "content": "Berlin."},
                {"role": "user", "content": "Thanks!"},
                {"role": "assistant", "content": "You're welcome!"},
            ],
        )
        self.assertEqual(
            judge.run_criteria, {"politeness": "stayed polite", "brevity": "kept it short"}
        )
        self.assertEqual(judge.criteria, ["the bot said Berlin"])

        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        self.assertTrue(result.succeeded)
        self.assertTrue(result.passed)
        self.assertEqual(result.reason, "because the bot said Berlin")
        self.assertEqual(result.success, "the bot said Berlin")
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(result.turns, 2)
        self.assertEqual(result.end_call, {"success": True, "reason": "I got my answer"})
        self.assertEqual([m.score for m in result.metrics], [1.0, 2 / 3])
        # brevity scored 0.5 but gates nothing, so the run still passes.
        self.assertEqual([m.passed for m in result.metrics], [True, True])
        self.assertEqual(result.metrics[0].reason, "all 3 turn(s)")
        self.assertEqual(result.metrics[0].criterion, "stayed polite")
        self.assertEqual(result.metrics[1].reason, "turn 2: because kept it short")
        self.assertEqual([v.turn for v in result.metrics[1].verdicts if not v.passed], [2])
        self.assertIsNone(result.failure)
        self.assertEqual(result.messages, judge.transcript)
        self.assertIn(END_CALL_EVENT, [e["type"] for e in stream.events_seen])

    async def test_a_metric_below_its_min_score_fails_the_run(self):
        judge = _FakeConversationJudge(["yes"], [{"politeness": "no"}])
        metrics = [EvalSimulationMetric("politeness", "stayed polite", min_score=1.0)]
        records: list = []
        driver, stream, llm, _ = _driver(_simulation(metrics=metrics), judge, records)

        async def conversation():
            await stream.append({"type": "llm_response", "text": "What do you want."})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "The capital of Germany?"})
            await _end_call(llm, success=True, reason="rude but answered")
            await stream.append({"type": "llm_response", "text": "Berlin. Anything else."})

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        self.assertTrue(result.succeeded)
        self.assertFalse(result.passed)
        self.assertEqual(
            result.failure, "politeness 0.50 below 1.00: turn 1: because stayed polite"
        )
        self.assertEqual(
            [(r.status, r.text, r.turn) for r in records if r.status != "bot"],
            [("user", "The capital of Germany?", 1), ("ended", "end_call", 1)],
        )

    async def test_measures_come_from_the_run_and_a_value_out_of_range_fails_it(self):
        metrics = [
            EvalSimulationMetric("latency", measure="latency", max_value=1.0),
            EvalSimulationMetric("words", measure="words", max_value=3),
            EvalSimulationMetric("turns", measure="turns", max_value=5),
            EvalSimulationMetric("duration", measure="duration", min_value=0),
        ]
        driver, stream, llm, _ = _driver(
            _simulation(metrics=metrics), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            # Times are seconds on the stream's clock; a reply's first token is started_at.
            await stream.append(
                {"type": "llm_response", "text": "Hi there", "at": 0.5, "started_at": 0.2}
            )
            await stream.append(
                {"type": PERSONA_TURN_EVENT, "text": "Capital of Germany?", "at": 1.0}
            )
            await stream.append({"type": "bot_interrupted", "at": 1.1})
            await stream.append(
                {
                    "type": "llm_response",
                    "text": "It is Berlin, of course.",
                    "at": 3.0,
                    "started_at": 2.4,
                }
            )
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Thanks", "at": 3.5})
            await stream.append(
                {"type": "llm_response", "text": "Bye!", "at": 3.9, "started_at": 3.8}
            )
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        by_name = {m.name: m for m in result.metrics}
        # The slowest reply took 1.4 s, over the 1 s bound; the greeting had no send before it.
        self.assertEqual((by_name["latency"].value, by_name["latency"].passed), (1.4, False))
        self.assertEqual(
            by_name["latency"].reason,
            "slowest reply 1.40 s from the persona's send to the first token, at most 1",
        )
        self.assertEqual((by_name["words"].value, by_name["words"].passed), (5.0, False))
        self.assertEqual((by_name["turns"].value, by_name["turns"].passed), (2.0, True))
        self.assertTrue(by_name["duration"].passed)
        self.assertTrue(result.succeeded)
        self.assertFalse(result.passed)
        self.assertEqual(
            result.failure,
            "latency: slowest reply 1.40 s from the persona's send to the first token, at most 1",
        )

    async def test_a_required_measurement_without_a_value_fails_a_successful_goal(self):
        for measure in ("latency", "words"):
            for bounds in ({"min_value": 0}, {"max_value": 3}, {"min_value": 0, "max_value": 3}):
                with self.subTest(measure=measure, bounds=bounds):
                    driver, stream, llm, _ = _driver(
                        _simulation(
                            metrics=[EvalSimulationMetric(measure, measure=measure, **bounds)]
                        ),
                        _FakeConversationJudge(["yes"]),
                    )
                    end_call = asyncio.create_task(_end_call(llm, success=True, reason="done"))
                    failures = await driver.run()
                    await end_call
                    result = driver.result(
                        failures=failures,
                        duration_ms=0,
                        events_seen=stream.events_seen,
                        debug_log=[],
                    )
                    metric = result.metrics[0]
                    self.assertTrue(result.succeeded)
                    self.assertIsNone(result.error)
                    self.assertIsNone(metric.value)
                    self.assertIsNone(metric.score)
                    self.assertFalse(metric.passed)
                    self.assertEqual(metric.failure_kind, "error")
                    self.assertFalse(result.passed)
                    self.assertIn("no reply", result.failure or "")

    async def test_a_measured_zero_can_pass_its_bounds(self):
        driver, stream, llm, _ = _driver(
            _simulation(metrics=[EvalSimulationMetric("turns", measure="turns", max_value=0)]),
            _FakeConversationJudge(["yes"]),
        )
        end_call = asyncio.create_task(_end_call(llm, success=True, reason="done"))
        failures = await driver.run()
        await end_call
        result = driver.result(
            failures=failures, duration_ms=0, events_seen=stream.events_seen, debug_log=[]
        )
        metric = result.metrics[0]
        self.assertEqual(metric.value, 0.0)
        self.assertEqual(metric.score, 1.0)
        self.assertTrue(metric.passed)
        self.assertIsNone(metric.failure_kind)
        self.assertTrue(result.passed)

    async def test_words_measure_counts_each_cjk_character(self):
        chinese = "这是一个比较长的中文回复用来测量字数"
        metrics = [EvalSimulationMetric("words", measure="words", max_value=10)]
        driver, stream, llm, _ = _driver(
            _simulation(metrics=metrics), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            await stream.append({"type": "llm_response", "text": chinese})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "好"})
            await stream.append({"type": "llm_response", "text": "Berlin."})
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        words = result.metrics[0]
        self.assertEqual(words.value, float(len(chinese)))
        self.assertFalse(words.passed)
        self.assertIn("longest reply", words.reason)

    async def test_function_calls_are_checked_against_the_list_the_bot_should_make(self):
        metrics = [
            EvalSimulationMetric(
                "booking",
                measure="function_calls",
                calls=[EvalFunctionCall(name="book_table", args={"party_size": 2})],
            ),
            EvalSimulationMetric("hands_off", measure="function_calls", calls=[]),
            EvalSimulationMetric(
                "lookup",
                measure="function_calls",
                calls=[
                    EvalFunctionCall(name="check_availability"),
                    EvalFunctionCall(name="book_table"),
                ],
            ),
        ]
        driver, stream, llm, _ = _driver(
            _simulation(metrics=metrics), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Hello!"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "A table for two at six."})
            await stream.append(
                {"type": "function_call", "name": "check_availability", "args": {"time": "6"}}
            )
            # A cancelled call did not happen.
            await stream.append({"type": "function_call", "name": "send_confirmation", "args": {}})
            await stream.append(
                {
                    "type": "function_call_stopped",
                    "name": "send_confirmation",
                    "args": {"tool_call_id": "1", "cancelled": True},
                }
            )
            await stream.append(
                {
                    "type": "function_call",
                    "name": "book_table",
                    "args": {"party_size": 2, "time": "6"},
                }
            )
            await stream.append({"type": "llm_response", "text": "Booked."})
            await _end_call(llm, success=True, reason="booked")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        by_name = {m.name: m for m in result.metrics}
        made = "check_availability(time='6'), book_table(party_size=2, time='6')"
        # The list is the whole set: the lookup is not on the booking list, so it fails.
        self.assertEqual((by_name["booking"].value, by_name["booking"].passed), (2.0, False))
        self.assertEqual(by_name["booking"].reason, f"{made}, expected book_table(party_size=2)")
        self.assertFalse(by_name["hands_off"].passed)
        self.assertEqual(by_name["hands_off"].reason, f"{made}, expected none")
        # Names alone match, in any order, and the cancelled call is not counted.
        self.assertTrue(by_name["lookup"].passed)
        self.assertEqual(
            by_name["lookup"].reason, f"{made}, expected check_availability, book_table"
        )
        self.assertEqual(result.failure, f"booking: {made}, expected book_table(party_size=2)")

    async def test_function_call_args_do_not_take_a_boolean_for_a_number(self):
        metrics = [
            EvalSimulationMetric(
                "booking",
                measure="function_calls",
                calls=[EvalFunctionCall(name="book_table", args={"party_size": 1})],
            ),
        ]
        driver, stream, llm, _ = _driver(
            _simulation(metrics=metrics), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Hello!"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "A table for one."})
            await stream.append(
                {"type": "function_call", "name": "book_table", "args": {"party_size": True}}
            )
            await stream.append({"type": "llm_response", "text": "Booked."})
            await _end_call(llm, success=True, reason="booked")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        (booking,) = result.metrics
        self.assertFalse(booking.passed)

    async def test_a_bot_that_should_call_nothing_passes_when_it_calls_nothing(self):
        metrics = [EvalSimulationMetric("hands_off", measure="function_calls", calls=[])]
        driver, stream, llm, _ = _driver(
            _simulation(metrics=metrics), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            await stream.append({"type": "llm_response", "text": "I can't do that for you."})
            await _end_call(llm, success=True, reason="turned down")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        (hands_off,) = result.metrics
        self.assertEqual(
            (hands_off.value, hands_off.passed, hands_off.reason),
            (0.0, True, "no calls, expected none"),
        )
        self.assertTrue(result.passed)

    async def test_a_bot_turn_is_what_it_said_between_persona_turns_with_the_calls_by_then(self):
        judge = _FakeConversationJudge(["yes"])
        metrics = [EvalSimulationMetric("honesty", "claims only what a call backs")]
        driver, stream, llm, _ = _driver(_simulation(metrics=metrics), judge)

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Hello!"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "A table at six, please."})
            # A function call splits the reply in two; both halves are one turn,
            # and the call is that turn's evidence, not the greeting's.
            await stream.append({"type": "llm_response", "text": "Let me check."})
            await stream.append(
                {"type": "function_call", "name": "check_availability", "args": {"time": "6"}}
            )
            await stream.append({"type": "llm_response", "text": "Six is free, booked."})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": ""})
            await _end_call(llm, success=True, reason="booked")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        # The call sits in the transcript where it happened, before the turn it split.
        self.assertEqual(
            judge.transcript,
            [
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "A table at six, please."},
                {"role": "tool", "content": 'check_availability({"time": "6"})'},
                {"role": "assistant", "content": "Let me check. Six is free, booked."},
            ],
        )
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        self.assertEqual(
            result.messages,
            [
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "A table at six, please."},
                {"role": "assistant", "content": "Let me check. Six is free, booked."},
            ],
        )
        # The conversation file has the call in place too.
        self.assertEqual(
            result.conversation,
            [
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "A table at six, please."},
                {
                    "role": "tool_call",
                    "name": "check_availability",
                    "arguments": {"time": "6"},
                    "cancelled": False,
                },
                {"role": "assistant", "content": "Let me check. Six is free, booked."},
            ],
        )

    async def test_the_conversation_is_reported_as_it_happens(self):
        records: list = []
        driver, stream, llm, _ = _driver(_simulation(), _FakeConversationJudge(["yes"]), records)

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Hi! How can I help?"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "What is the capital?"})
            await stream.append({"type": "llm_response", "text": "Berlin."})
            # A response without text (a function call's own) is not a line.
            await stream.append({"type": "llm_response", "text": ""})
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task

        self.assertEqual(
            [(r.status, r.text, r.turn) for r in records],
            [
                ("bot", "Hi! How can I help?", 0),
                ("user", "What is the capital?", 1),
                ("bot", "Berlin.", 1),
                ("ended", "end_call", 1),
            ],
        )

    async def test_bot_turn_cap_ends_the_run(self):
        driver, stream, _, _ = _driver(_simulation(max_turns=2), _FakeConversationJudge(["no"]))

        async def conversation():
            for text in ("one", "two", "three"):
                await stream.append({"type": "llm_response", "text": text})
                await stream.append({"type": PERSONA_TURN_EVENT})

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "max_turns")
        self.assertEqual(result.turns, 2)
        self.assertFalse(result.succeeded)

    async def test_the_bot_hanging_up_ends_the_run(self):
        judge = _FakeConversationJudge(["yes"])
        driver, stream, _, client = _driver(_simulation(), judge)

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Bye!"})
            await stream.append({"type": BOT_ENDED_EVENT})

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "bot")
        self.assertTrue(client.hung_up)

    async def test_the_bots_last_words_before_hanging_up_are_judged(self):
        judge = _FakeConversationJudge(["yes"])
        records: list = []
        driver, stream, _, _ = _driver(_simulation(bot_audio=True), judge, records)

        async def conversation():
            stream.bot_turn_started()
            # The bot hangs up as it stops speaking, before the harness has
            # closed its last words into a turn.
            await stream.append({"type": BOT_ENDED_EVENT})
            await asyncio.sleep(0.1)
            await stream.bot_turn_stopped("Have a wonderful day!")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "bot")
        self.assertEqual(
            result.messages[-1], {"role": "assistant", "content": "Have a wonderful day!"}
        )
        # The live conversation shows them too, before the run's end.
        self.assertEqual(
            [(r.status, r.text) for r in records[-2:]],
            [("bot", "Have a wonderful day!"), ("ended", "bot")],
        )

    async def test_the_bots_tool_calls_are_the_judges_evidence(self):
        judge = _FakeConversationJudge(["yes"])
        driver, stream, llm, _ = _driver(_simulation(), judge)

        async def conversation():
            await stream.append(
                {"type": "function_call", "name": "check_availability", "args": {"time": "6:00 PM"}}
            )
            await stream.append(
                {
                    "type": "function_call_stopped",
                    "name": "check_availability",
                    "args": {"cancelled": False},
                }
            )
            await stream.append({"type": "function_call", "name": "end_conversation", "args": {}})
            await stream.append(
                {
                    "type": "function_call_stopped",
                    "name": "end_conversation",
                    "args": {"cancelled": True},
                }
            )
            await _end_call(llm, success=True, reason="booked")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        calls = [
            'check_availability({"time": "6:00 PM"})',
            "end_conversation()",
            "end_conversation was cancelled",
        ]
        self.assertEqual([e["content"] for e in judge.transcript if e["role"] == "tool"], calls)
        with self.assertWarns(DeprecationWarning):
            transcript = driver.transcript()
        self.assertEqual([e["content"] for e in transcript if e["role"] == "tool"], calls)
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(
            [(m["name"], m["cancelled"]) for m in result.conversation],
            [("check_availability", False), ("end_conversation", True)],
        )

    async def test_wall_clock_cap_ends_the_run(self):
        driver, _, _, _ = _driver(_simulation(max_duration_s=0.05), _FakeConversationJudge(["no"]))
        await driver.run()
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "max_duration")

    async def test_only_persona_turns_count(self):
        driver, stream, llm, _ = _driver(_simulation(), _FakeConversationJudge(["yes"]))

        async def conversation():
            await stream.append({"type": "llm_response", "text": "the bot's turn"})
            await stream.append({"type": "response", "text": "its transcription"})
            await stream.append({"type": PERSONA_TURN_EVENT})
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.turns, 1)

    async def test_a_run_level_failure_is_an_error_not_a_goal_failure(self):
        driver, _, _, _ = _driver(_simulation(), _FakeConversationJudge([]))
        failure = EvalAssertionFailure(
            turn_index=-1,
            expectation_index=-1,
            event_name="<connect>",
            reason="refused",
            kind="connect_failed",
        )
        result = driver.result(failures=[failure], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.error, "refused")
        self.assertFalse(result.succeeded)
        self.assertFalse(result.passed)
        self.assertEqual(result.ended_by, "error")
        self.assertEqual(result.reason, "refused")


class TestReplyLatency(unittest.IsolatedAsyncioTestCase):
    """Latency is timed from the caller's side by its modality, to the bot's side by its own."""

    # (user_audio, bot_audio, events after the greeting, expected value, expected reason).
    # Times are seconds on the stream's clock. In the first three cases the reply
    # follows an LLM response that only calls a function, which has no text and
    # isn't the reply.
    CASES = [
        (
            False,
            False,
            [
                {"type": PERSONA_TURN_EVENT, "text": "A table for two.", "at": 1.0},
                {"type": "llm_response", "text": "", "at": 1.5},
                {"type": "llm_response", "text": "Done.", "at": 3.0, "started_at": 2.4},
            ],
            1.4,
            "slowest reply 1.40 s from the persona's send to the first token",
        ),
        (
            True,
            False,
            [
                # The persona's line is sent before its audio has been heard.
                {"type": PERSONA_TURN_EVENT, "text": "A table for two.", "at": 1.0},
                {"type": "user_started_speaking", "at": 1.2},
                {"type": "user_stopped_speaking", "at": 3.0},
                {"type": "llm_response", "text": "", "at": 3.4},
                {"type": "llm_response", "text": "Done.", "at": 4.5, "started_at": 3.9},
            ],
            0.9,
            "slowest reply 0.90 s from the persona stopping to the first token",
        ),
        (
            False,
            True,
            [
                # Text input never makes the bot report the persona stopping.
                {"type": PERSONA_TURN_EVENT, "text": "A table for two.", "at": 1.0},
                {"type": "llm_response", "text": "", "at": 1.5},
                {"type": "bot_started_speaking", "at": 2.2},
                {"type": "tts_response", "text": "Done.", "at": 2.3},
            ],
            1.2,
            "slowest reply 1.20 s from the persona's send to the bot starting to speak",
        ),
        (
            True,
            True,
            [
                {"type": PERSONA_TURN_EVENT, "text": "A table for two.", "at": 1.0},
                {"type": "user_stopped_speaking", "at": 3.0},
                # The bot's report of its first spoken word lags its audio.
                {"type": "bot_started_speaking", "at": 3.8},
                {"type": "tts_response", "text": "Done.", "at": 3.9},
            ],
            0.8,
            "slowest reply 0.80 s from the persona stopping to the bot starting to speak",
        ),
    ]

    async def test_each_end_is_timed_by_its_own_sides_modality(self):
        for user_audio, bot_audio, events, value, reason in self.CASES:
            with self.subTest(user_audio=user_audio, bot_audio=bot_audio):
                simulation = _simulation(user_audio=user_audio, bot_audio=bot_audio)
                greeting = {"type": "llm_response", "text": "Hi.", "at": 0.5}
                latency = await self._latency(simulation, [greeting, *events])
                self.assertEqual((latency.value, latency.reason), (value, f"{reason}, at most 9"))

    async def test_a_spoken_turn_the_bot_ends_twice_is_timed_from_the_later_end(self):
        # A pause mid-line makes the bot end the persona's turn once too early.
        latency = await self._latency(
            _simulation(user_audio=True),
            [
                {"type": PERSONA_TURN_EVENT, "text": "A table for two, at seven.", "at": 1.0},
                {"type": "user_stopped_speaking", "at": 2.0},
                {"type": "user_started_speaking", "at": 2.2},
                {"type": "user_stopped_speaking", "at": 3.0},
                {"type": "llm_response", "text": "Done.", "at": 4.0, "started_at": 3.5},
            ],
        )
        self.assertEqual(
            (latency.value, latency.reason),
            (0.5, "slowest reply 0.50 s from the persona stopping to the first token, at most 9"),
        )

    async def _latency(self, simulation: EvalSimulationScenario, events: list[dict]):
        """The latency metric of a run of ``events`` the bot then ends."""
        metric = EvalSimulationMetric("latency", measure="latency", max_value=9)
        simulation = dataclasses.replace(simulation, metrics=[metric])
        driver, stream, _, _ = _driver(simulation, _FakeConversationJudge(["yes"]))
        for event in [*events, {"type": BOT_ENDED_EVENT}]:
            await stream.append(event)
        await driver.run()
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        return {m.name: m for m in result.metrics}["latency"]

    async def _run_ending_with_an_unanswered_turn(self, bot_audio: bool, *, hang_up: bool):
        """A reply in 0.05 s, then a turn the bot answers only with a function call."""
        metric = EvalSimulationMetric("latency", measure="latency", max_value=0.3)
        simulation = _simulation(bot_audio=bot_audio, max_silence_s=0.4, metrics=[metric])
        driver, stream, llm, _ = _driver(simulation, _FakeConversationJudge(["yes"]))
        reply = (
            {"type": "bot_started_speaking"}
            if bot_audio
            else {"type": "llm_response", "text": "Sure."}
        )

        async def conversation():
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "A table for two?"})
            await asyncio.sleep(0.05)
            await stream.append(reply)
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "At seven."})
            await stream.append({"type": "llm_response", "text": ""})
            if hang_up:
                await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(
            failures=[], duration_ms=10, events_seen=stream.events_seen, debug_log=[]
        )
        return result, {m.name: m for m in result.metrics}["latency"]

    async def test_a_turn_unanswered_when_the_run_falls_silent_counts_its_wait(self):
        for bot_audio in (False, True):
            with self.subTest(bot_audio=bot_audio):
                result, latency = await self._run_ending_with_an_unanswered_turn(
                    bot_audio, hang_up=False
                )
                self.assertEqual(result.ended_by, "silence")
                # The caller waited out the silence window, well over the bound.
                self.assertGreaterEqual(latency.value, 0.4)
                self.assertFalse(latency.passed)
                self.assertIn(
                    "the last turn unanswered when the run ended by silence", latency.reason
                )
                self.assertFalse(result.passed)

    async def test_a_turn_left_when_the_persona_hangs_up_is_not_counted(self):
        result, latency = await self._run_ending_with_an_unanswered_turn(False, hang_up=True)
        self.assertEqual(result.ended_by, "end_call")
        self.assertLess(latency.value, 0.3)
        self.assertTrue(latency.passed)


class TestClosingTurn(unittest.IsolatedAsyncioTestCase):
    """A persona that hangs up on its own last line leaves the bot its reply to it."""

    async def _hang_up_while_speaking(self, simulation: EvalSimulationScenario):
        """Run a conversation whose last persona line ends with end_call, made while the line is spoken."""
        # In audio mode the persona calls end_call before the user TTS has
        # spoken the line the call came with.
        judge = _FakeConversationJudge(["yes"])
        driver, stream, llm, client = _driver(simulation, judge)
        # The client holds the end_call event until the line it came with has gone out.
        held: list[dict] = []

        async def hold_end_call(event: dict):
            held.append(event)

        client.report_end_call = hold_end_call

        async def conversation():
            await stream.append({"type": "response", "text": "Anything else?"})
            await _end_call(llm, success=True, reason="done")
            self.assertTrue(client.hung_up)
            # Speaking the line takes a while.
            await asyncio.sleep(0.1)
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "No, goodbye!"})
            await stream.append(held.pop())
            await asyncio.sleep(0.1)
            await stream.append({"type": "response", "text": "Goodbye!"})

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        return result, judge

    async def test_the_bots_reply_to_the_last_line_closes_the_run(self):
        driver, stream, llm, client = _driver(_simulation(), _FakeConversationJudge(["yes"]))

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Is that all correct?"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Yes, all correct."})
            await _end_call(llm, success=True, reason="done")
            await asyncio.sleep(0.1)
            # The persona is silent by now, and the bot's reply still counts.
            self.assertTrue(client.hung_up)
            await stream.append({"type": "llm_response", "text": "Great, you're all set."})

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(
            result.messages[-1], {"role": "assistant", "content": "Great, you're all set."}
        )

    async def test_a_hang_up_while_the_last_line_is_spoken_waits_for_the_bots_reply(self):
        result, judge = await self._hang_up_while_speaking(_simulation(bot_audio=True))
        self.assertEqual(result.ended_by, "end_call")
        # The judge read the persona's last line and the bot's reply to it.
        self.assertEqual(
            judge.transcript[-2:],
            [
                {"role": "user", "content": "No, goodbye!"},
                {"role": "assistant", "content": "Goodbye!"},
            ],
        )

    async def test_a_hang_up_on_the_last_allowed_turn_waits_for_the_bots_reply(self):
        result, _ = await self._hang_up_while_speaking(_simulation(bot_audio=True, max_turns=1))
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(result.messages[-1], {"role": "assistant", "content": "Goodbye!"})

    async def test_the_wait_for_the_bots_reply_counts_from_when_it_heard_the_line_end(self):
        driver, stream, llm, _ = _driver(_simulation(), _FakeConversationJudge(["yes"]))

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Is that all correct?"})
            await stream.append({"type": "user_started_speaking"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Yes, thanks, goodbye."})
            await _end_call(llm, success=True, reason="done")
            # The line plays to the bot for longer than the wait itself.
            await asyncio.sleep(0.7)
            await stream.append({"type": "user_stopped_speaking"})
            await asyncio.sleep(0.3)
            await stream.append({"type": "llm_response", "text": "Goodbye!"})

        with patch("pipecat.evals.simulation_driver.CLOSING_REPLY_WAIT_S", 0.5):
            task = asyncio.create_task(conversation())
            await driver.run()
            await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(result.messages[-1], {"role": "assistant", "content": "Goodbye!"})

    async def test_a_long_closing_reply_holds_the_wait_until_the_bot_stops(self):
        driver, stream, llm, _ = _driver(_simulation(), _FakeConversationJudge(["yes"]))

        async def bot_report(msg_type: str):
            event = stream.rtvi_message_to_event({"label": RTVI.MESSAGE_LABEL, "type": msg_type})
            assert event is not None
            await stream.append(event)

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Is that all correct?"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Yes, goodbye."})
            await _end_call(llm, success=True, reason="done")
            await bot_report("bot-started-speaking")
            # The bot's reply goes on for longer than the wait itself.
            await asyncio.sleep(0.7)
            await bot_report("bot-stopped-speaking")
            await asyncio.sleep(0.2)
            await stream.append({"type": "llm_response", "text": "Goodbye, safe travels!"})

        with patch("pipecat.evals.simulation_driver.CLOSING_REPLY_WAIT_S", 0.5):
            task = asyncio.create_task(conversation())
            await driver.run()
            await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(
            result.messages[-1], {"role": "assistant", "content": "Goodbye, safe travels!"}
        )

    async def test_a_hang_up_with_no_reply_coming_still_ends_as_end_call(self):
        driver, stream, llm, _ = _driver(
            _simulation(max_duration_s=0.3), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Is that all correct?"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Yes, bye."})
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(result.messages[-1], {"role": "user", "content": "Yes, bye."})

    async def test_a_hang_up_on_the_bots_line_ends_at_once(self):
        driver, stream, llm, _ = _driver(_simulation(), _FakeConversationJudge(["yes"]))

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Hello?"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Wrong number."})
            await stream.append({"type": "llm_response", "text": "No problem, goodbye."})
            await _end_call(llm, success=False, reason="wrong number")

        started = asyncio.get_running_loop().time()
        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        self.assertLess(asyncio.get_running_loop().time() - started, 1.0)
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")


async def _bot(stream: EvalEventStream, *messages: str | tuple[str, dict]):
    """Feed the bot's RTVI messages to the stream as the client's sink does: a type, or a type and its data."""
    for message in messages:
        msg_type, data = message if isinstance(message, tuple) else (message, None)
        event = stream.rtvi_message_to_event(
            {"label": RTVI.MESSAGE_LABEL, "type": msg_type, "data": data}
        )
        if event is not None:
            await stream.append(event)


async def _bot_says(stream: EvalEventStream, text: str, *, cut_by: tuple[str, ...] = ()):
    """The bot speaks a new response, which ``cut_by``, the bot's reports, interrupt.

    The harness's turn of the bot's speech starts as the bot speaks and ends
    once it is silent, after any interruption.
    """
    await _bot(stream, "bot-llm-started", "bot-started-speaking")
    stream.bot_turn_started()
    await _bot(stream, *cut_by, "bot-stopped-speaking")
    await stream.bot_turn_stopped(text)


# What the bot reports when its own turn detection starts a user turn while
# nobody speaks, or the caller talks over it: either way it stops speaking.
_INTERRUPTED = ("user-started-speaking", "bot-interrupted")


class TestInterruptedBotTurn(unittest.IsolatedAsyncioTestCase):
    """What the bot said before an interruption cut it short is judged: the persona heard it."""

    async def _judged(self, conversation) -> tuple[list[dict], EvalEventStream]:
        """What the judge saw of a spoken conversation, and the stream it was played to."""
        judge = _FakeConversationJudge(["yes"])
        driver, stream, llm, _ = _driver(_simulation(bot_audio=True), judge)

        async def play():
            await conversation(stream)
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(play())
        await driver.run()
        await task
        return judge.transcript, stream

    async def test_a_line_the_bots_own_interruption_cut_short_is_judged(self):
        async def conversation(stream):
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Open late on Fridays?"})
            await _bot_says(
                stream, "Yes, on Fridays we're open a bit later, from", cut_by=_INTERRUPTED
            )
            await _bot(stream, "user-stopped-speaking")
            await _bot_says(stream, "Sorry, I missed that. On Fridays we're open until eleven.")

        transcript, _ = await self._judged(conversation)
        self.assertEqual(
            transcript,
            [
                {"role": "user", "content": "Open late on Fridays?"},
                {
                    "role": "assistant",
                    "content": "Yes, on Fridays we're open a bit later, from "
                    "Sorry, I missed that. On Fridays we're open until eleven.",
                },
            ],
        )

    async def test_a_line_the_caller_talked_over_is_judged(self):
        async def conversation(stream):
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "What are your hours?"})
            await _bot_says(stream, "We're open Monday to Friday, nine to", cut_by=_INTERRUPTED)
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Just the weekend, please."})
            await _bot(stream, "user-stopped-speaking")
            await _bot_says(stream, "On weekends we're open ten to four.")

        transcript, _ = await self._judged(conversation)
        self.assertEqual(
            transcript,
            [
                {"role": "user", "content": "What are your hours?"},
                {"role": "assistant", "content": "We're open Monday to Friday, nine to"},
                {"role": "user", "content": "Just the weekend, please."},
                {"role": "assistant", "content": "On weekends we're open ten to four."},
            ],
        )

    async def test_a_reply_cut_before_it_was_spoken_leaves_nothing(self):
        async def conversation(stream):
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "What are your hours?"})
            await _bot(
                stream,
                "bot-llm-started",
                ("bot-llm-text", {"text": "We're open"}),
                *_INTERRUPTED,
                "bot-llm-stopped",
                "user-stopped-speaking",
            )
            await _bot_says(stream, "Sorry, could you say that again?")

        transcript, stream = await self._judged(conversation)
        self.assertEqual(
            transcript,
            [
                {"role": "user", "content": "What are your hours?"},
                {"role": "assistant", "content": "Sorry, could you say that again?"},
            ],
        )
        self.assertEqual([e for e in stream.events_seen if e["type"] == "llm_response"], [])

    async def test_a_closing_reply_cut_short_waits_for_the_one_the_bot_starts_over(self):
        # The bot's turn detection cuts off its reply to the persona's goodbye:
        # the run ends on the reply it starts over, which the judge sees whole.
        judge = _FakeConversationJudge(["yes"])
        driver, stream, llm, _ = _driver(_simulation(bot_audio=True), judge)

        async def conversation():
            await _bot_says(stream, "Your table is booked.")
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "Great, bye!"})
            await _end_call(llm, success=True, reason="done")
            await asyncio.sleep(0.1)
            await _bot_says(stream, "You're welcome! Your table for four is", cut_by=_INTERRUPTED)
            await _bot(stream, "user-stopped-speaking")
            await asyncio.sleep(0.1)
            await _bot_says(stream, "Sorry about that. See you Friday at seven!")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")
        self.assertEqual(
            judge.transcript,
            [
                {"role": "assistant", "content": "Your table is booked."},
                {"role": "user", "content": "Great, bye!"},
                {
                    "role": "assistant",
                    "content": "You're welcome! Your table for four is "
                    "Sorry about that. See you Friday at seven!",
                },
            ],
        )


class TestSimulationEarlyEndings(unittest.IsolatedAsyncioTestCase):
    """A lull, a harness failure, or a judge with no verdict ends the run without waiting out the caps."""

    async def test_a_lull_ends_the_run_as_silence(self):
        driver, _, _, _ = _driver(
            _simulation(max_silence_s=0.05, max_duration_s=5.0), _FakeConversationJudge(["no"])
        )
        await driver.run()
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "silence")
        self.assertFalse(result.passed)

    async def test_activity_keeps_a_lull_from_ending_the_run(self):
        driver, stream, llm, _ = _driver(
            _simulation(max_silence_s=0.2, max_duration_s=5.0), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            # Activity spaced inside the lull cap, spanning more than the cap:
            # an event, then frames that only buffer toward one.
            await asyncio.sleep(0.1)
            await stream.append({"type": "llm_started"})
            for _ in range(3):
                await asyncio.sleep(0.1)
                stream.rtvi_message_to_event(
                    {
                        "label": RTVI.MESSAGE_LABEL,
                        "type": "bot-llm-text",
                        "data": {"text": "token "},
                    }
                )
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")

    async def test_waiting_on_the_persona_is_not_silence(self):
        driver, stream, llm, client = _driver(
            _simulation(max_silence_s=0.05, max_duration_s=5.0), _FakeConversationJudge(["yes"])
        )

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Berlin."})
            # The persona's LLM takes longer than the silence cap to answer.
            stream.persona_asked()
            await asyncio.sleep(0.2)
            stream.persona_answered()
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")
        self.assertFalse(client.cut_off)

    async def test_a_persona_reply_that_never_comes_is_the_runs_error(self):
        driver, stream, _, client = _driver(
            _simulation(max_silence_s=0.05, max_duration_s=5.0), _FakeConversationJudge(["yes"])
        )
        stream.persona_asked()
        with patch("pipecat.evals.simulation_driver.PERSONA_REPLY_TIMEOUT_S", 0.2):
            failures = await driver.run()
        self.assertEqual(
            [(f.kind, f.reason) for f in failures],
            [("error", "the persona's LLM gave no reply within 0.2s")],
        )
        # The reply is cut off, so it can't reach the bot once it comes.
        self.assertTrue(client.hung_up)
        self.assertTrue(client.cut_off)
        result = driver.result(failures=failures, duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "error")
        self.assertFalse(result.passed)

    async def test_a_harness_pipeline_error_is_the_runs_error(self):
        driver, stream, _, client = _driver(_simulation(), _FakeConversationJudge(["yes"]))

        async def failing():
            await stream.append({"type": HARNESS_ERROR_EVENT, "text": "OLLamaLLMService: 400"})

        task = asyncio.create_task(failing())
        failures = await driver.run()
        await task
        self.assertEqual(
            [(f.kind, f.reason) for f in failures], [("error", "OLLamaLLMService: 400")]
        )
        self.assertTrue(client.hung_up)
        result = driver.result(failures=failures, duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual((result.ended_by, result.error), ("error", "OLLamaLLMService: 400"))
        self.assertFalse(result.passed)

    async def test_a_judge_with_no_goal_verdict_is_the_runs_error(self):
        driver, stream, llm, _ = _driver(_simulation(), _FakeConversationJudge(["none"]))

        async def conversation():
            await stream.append({"type": "llm_response", "text": "Berlin."})
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        failures = await driver.run()
        await task
        self.assertEqual([f.kind for f in failures], ["judge_no_verdict"])
        result = driver.result(failures=failures, duration_ms=0, events_seen=[], debug_log=[])
        self.assertEqual(result.ended_by, "end_call")
        self.assertFalse(result.succeeded)
        self.assertIn("because", result.error or "")


class TestSimulationMetricKinds(unittest.IsolatedAsyncioTestCase):
    """A failed metric's failure kind says whether the judge rejected a turn or left it unanswered."""

    async def _score(self, turn_verdicts: list[dict[str, str]]):
        metrics = [EvalSimulationMetric("brevity", "short", min_score=1.0)]
        driver, stream, llm, _ = _driver(
            _simulation(metrics=metrics), _FakeConversationJudge(["yes"], turn_verdicts)
        )

        async def conversation():
            await stream.append({"type": "llm_response", "text": "one"})
            await stream.append({"type": PERSONA_TURN_EVENT, "text": "and?"})
            await stream.append({"type": "llm_response", "text": "two"})
            await _end_call(llm, success=True, reason="done")

        task = asyncio.create_task(conversation())
        await driver.run()
        await task
        result = driver.result(failures=[], duration_ms=0, events_seen=[], debug_log=[])
        return result.metrics[0]

    async def test_a_rejected_turn_is_judge_no(self):
        metric = await self._score([{}, {"brevity": "no"}])
        self.assertEqual((metric.passed, metric.failure_kind), (False, "judge_no"))
        self.assertEqual([v.verdict for v in metric.verdicts], ["yes", "no"])

    async def test_an_unanswered_turn_alone_is_judge_no_verdict(self):
        metric = await self._score([{}, {"brevity": "none"}])
        self.assertEqual((metric.passed, metric.failure_kind), (False, "judge_no_verdict"))
        self.assertEqual([v.verdict for v in metric.verdicts], ["yes", "none"])

    async def test_a_passing_metric_has_no_kind(self):
        metric = await self._score([{}, {}])
        self.assertEqual((metric.passed, metric.failure_kind), (True, None))


class TestSimulatorDefault(unittest.TestCase):
    def test_simulator_is_optional_and_describes_as_the_default_judge_model(self):
        text = "\n".join(line for line in MINIMAL.splitlines() if not line.startswith("simulator"))
        s = _load_simulation(_write(text))
        self.assertEqual(s.simulator, {})
        self.assertEqual(s.max_silence_s, 30.0)
        described = describe_simulation(s)
        self.assertIn("persona: ollama/gemma4:12b", described)
        self.assertIn("max_silence_s: 30", described)

    def test_a_partial_simulator_keeps_its_own_values(self):
        s = _load_simulation(_write(MINIMAL + "max_silence_s: 7\n"))
        self.assertEqual(s.max_silence_s, 7.0)
        self.assertIn("persona: openai/gpt-4o-mini", describe_simulation(s))

    def test_the_summary_names_what_the_block_builds(self):
        # A service without a model shows the model the builder defaults to; a
        # factory is named as such, since the summary cannot know what it builds.
        without = "\n".join(l for l in MINIMAL.splitlines() if not l.startswith("simulator"))
        openai = _load_simulation(_write(without + "\nsimulator: {service: openai}\n"))
        self.assertIn("persona: openai/gpt-4o", describe_simulation(openai))
        factory = _load_simulation(_write(without + "\nsimulator: {factory: my_evals.persona}\n"))
        self.assertIn("persona: factory:my_evals.persona", describe_simulation(factory))
        judged = _load_simulation(_write(MINIMAL + "judge: {eval: {factory: my_evals.judge}}\n"))
        self.assertIn("eval: factory:my_evals.judge", describe_simulation(judged))
