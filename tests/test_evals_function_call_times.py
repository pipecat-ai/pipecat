#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""How a simulation's ``function_calls`` metric counts the bot's calls, on a support call about a refund."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pipecat.evals.client import PERSONA_TURN_EVENT
from pipecat.evals.conversation import EvalConversation
from pipecat.evals.events import EvalEventStream
from pipecat.evals.judge import JudgeVerdict, RunVerdicts
from pipecat.evals.persona import EvalPersona
from pipecat.evals.results import EvalSimulationResult, EvalTrace
from pipecat.evals.scenario import EvalScenarioFile, EvalSimulationScenario
from pipecat.evals.simulation_driver import EvalSimulationDriver
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frameworks.rtvi import models as RTVI
from pipecat.services.llm_service import FunctionCallParams

LOOK_UP = ("look_up_order", {"order": "A1"})
REFUND_A1 = ("issue_refund", {"order": "A1", "amount": 40})
REFUND_B2 = ("issue_refund", {"order": "B2", "amount": 15})

SIMULATION = """\
name: support
scenarios:
  - name: refund
    persona: A caller whose kettle arrived broken.
    goal: Get order A1 refunded.
    success: the bot refunded order A1
    metrics:
      - name: refunds
        measure: function_calls
        calls: {calls}
"""

SCRIPT = """\
name: support
scenarios:
  - name: refund
    turns:
      - user: My kettle arrived broken.
        expect:
          - event: function_call
            calls: [{name: issue_refund, times: 1}]
"""


class _SatisfiedJudge:
    """Says the goal was met, so only the measured metric can fail a run."""

    def add_user_message(self, text):
        pass

    def add_assistant_message(self, text):
        pass

    def add_tool_call(self, text):
        pass

    async def evaluate_run(self, criteria, success):
        return RunVerdicts(goal=JudgeVerdict("yes", "refunded", ""), turns={})


class _Persona:
    """The persona's LLM, down to the ``end_call`` it is given."""

    def __init__(self):
        self.handlers = {}

    def register_function(self, name, handler, **kwargs):
        self.handlers[name] = handler


class _Client:
    """A connection whose only traffic is the persona hanging up."""

    def __init__(self, stream: EvalEventStream):
        self.stream = stream

    async def hang_up(self):
        pass

    async def cut_off_persona(self):
        pass

    async def report_end_call(self, event: dict):
        await self.stream.append(event)


def _load(text: str) -> EvalScenarioFile:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "support.yaml"
        path.write_text(text, encoding="utf-8")
        return EvalScenarioFile.load(path)


def _simulation(calls: str) -> EvalSimulationScenario:
    simulation = _load(SIMULATION.replace("{calls}", calls))["support/refund"]
    assert isinstance(simulation, EvalSimulationScenario)
    return simulation


async def _run(
    calls: str, made: list[tuple[str, dict]], cancelled: str = ""
) -> EvalSimulationResult:
    """Run a simulation whose bot makes the calls ``made``, then cancels its latest one to ``cancelled``."""
    events = [{"type": "function_call", "name": name, "args": args} for name, args in made]
    if cancelled:
        events.append(
            {"type": "function_call_stopped", "name": cancelled, "args": {"cancelled": True}}
        )
    return await _run_events(calls, events, EvalEventStream(bot_audio=False, trace=EvalTrace()))


async def _run_reported(
    calls: str, made: list[tuple[str, dict]], stopped: str
) -> EvalSimulationResult:
    """Run a simulation from a bot's own messages: the calls ``made``, as call_0 and on, then ``stopped`` is cancelled."""
    messages = [
        RTVI.LLMFunctionCallInProgressMessage(
            data=RTVI.LLMFunctionCallInProgressMessageData(
                tool_call_id=f"call_{index}", function_name=name, arguments=args
            )
        )
        for index, (name, args) in enumerate(made)
    ]
    messages.append(
        RTVI.LLMFunctionCallStoppedMessage(
            data=RTVI.LLMFunctionCallStoppedMessageData(
                tool_call_id=stopped, function_name="issue_refund", cancelled=True
            )
        )
    )
    stream = EvalEventStream(bot_audio=False, trace=EvalTrace())
    events = [stream.rtvi_message_to_event(message.model_dump()) for message in messages]
    return await _run_events(calls, [event for event in events if event], stream)


async def _run_events(
    calls: str, events: list[dict], stream: EvalEventStream
) -> EvalSimulationResult:
    """Run a simulation over ``events``, then have the bot answer and the persona hang up."""
    simulation = _simulation(calls)
    trace = EvalTrace()
    persona = _Persona()

    async def progress(record):
        pass

    driver = EvalSimulationDriver(
        simulation=simulation,
        persona=EvalPersona(simulation.persona, simulation.goal, persona),  # type: ignore[arg-type]
        client=_Client(stream),  # type: ignore[arg-type]
        stream=stream,
        judge=_SatisfiedJudge(),  # type: ignore[arg-type]
        trace=trace,
        progress=progress,
    )

    async def result_callback(result, *, properties=None):
        pass

    async def conversation():
        await stream.append({"type": PERSONA_TURN_EVENT, "text": "Order A1 arrived broken."})
        for event in events:
            await stream.append(event)
        await stream.append({"type": "llm_response", "text": "That's refunded."})
        await persona.handlers["end_call"](
            FunctionCallParams(
                function_name="end_call",
                tool_call_id="1",
                arguments={"success": True, "reason": "refunded"},
                llm=persona,  # type: ignore[arg-type]
                pipeline_worker=SimpleNamespace(),  # type: ignore[arg-type]
                context=LLMContext(),
                result_callback=result_callback,
            )
        )

    task = asyncio.create_task(conversation())
    failures = await driver.run()
    await task
    return driver.result(
        failures=failures, duration_ms=1, events_seen=stream.events_seen, debug_log=[]
    )


class TestFunctionCallTimes(unittest.IsolatedAsyncioTestCase):
    async def test_an_entry_with_times_takes_exactly_that_many_matching_calls(self):
        once = "[look_up_order, {name: issue_refund, times: 1}]"
        twice = "[look_up_order, {name: issue_refund, times: 2}]"
        for calls, made, passed in (
            (once, [LOOK_UP], False),
            (once, [LOOK_UP, REFUND_A1], True),
            (once, [LOOK_UP, REFUND_A1, REFUND_A1], False),
            # The entry gives no arguments, so a refund of any order counts.
            (once, [LOOK_UP, REFUND_A1, REFUND_B2], False),
            (twice, [LOOK_UP, REFUND_A1], False),
            (twice, [LOOK_UP, REFUND_A1, REFUND_B2], True),
            (twice, [LOOK_UP, REFUND_A1, REFUND_A1, REFUND_B2], False),
        ):
            with self.subTest(calls=calls, made=made):
                result = await _run(calls, made)
                self.assertEqual(result.passed, passed, result.failure)

    async def test_times_counts_only_the_calls_its_args_match(self):
        each_once = (
            "[{name: issue_refund, args: {order: A1}, times: 1},"
            " {name: issue_refund, args: {order: B2}, times: 1}]"
        )
        for made, passed in (
            ([REFUND_A1, REFUND_B2], True),
            ([REFUND_B2, REFUND_A1], True),
            ([REFUND_A1, REFUND_A1], False),
            ([REFUND_A1, REFUND_B2, REFUND_B2], False),
        ):
            with self.subTest(made=made):
                result = await _run(each_once, made)
                self.assertEqual(result.passed, passed, result.failure)

    async def test_an_entry_without_times_may_be_repeated(self):
        result = await _run("[look_up_order, issue_refund]", [LOOK_UP, LOOK_UP, REFUND_A1])
        self.assertTrue(result.passed, result.failure)

    async def test_a_cancelled_call_does_not_count(self):
        calls = "[{name: issue_refund, times: 1}]"
        result = await _run(calls, [REFUND_A1, REFUND_A1], cancelled="issue_refund")
        self.assertTrue(result.passed, result.failure)
        result = await _run(calls, [REFUND_A1], cancelled="issue_refund")
        self.assertFalse(result.passed)

    async def test_a_cancelled_call_is_told_from_others_to_the_same_function_by_its_id(self):
        each_once = (
            "[{name: issue_refund, args: {order: A1}, times: 1},"
            " {name: issue_refund, args: {order: B2}, times: 1}]"
        )
        for calls, made, stopped, passed in (
            # A1 went through, its repeat was cancelled after B2 went through: one of each is left.
            (each_once, [REFUND_A1, REFUND_A1, REFUND_B2], "call_1", True),
            # A1 was cancelled after two B2 went through: no A1 and two B2 are left.
            (each_once, [REFUND_A1, REFUND_B2, REFUND_B2], "call_0", False),
            (
                "[{name: issue_refund, args: {order: B2}, times: 2}]",
                [REFUND_A1, REFUND_B2, REFUND_B2],
                "call_0",
                True,
            ),
            # The latest call is the cancelled one.
            (each_once, [REFUND_A1, REFUND_B2, REFUND_B2], "call_2", True),
            # A call that was never reported is none of these.
            (each_once, [REFUND_A1, REFUND_B2], "call_9", True),
        ):
            with self.subTest(calls=calls, made=made, stopped=stopped):
                result = await _run_reported(calls, made, stopped)
                self.assertEqual(result.passed, passed, result.failure)

    def test_a_cancellation_without_an_id_is_of_the_latest_call_to_the_function(self):
        conversation = EvalConversation()
        for index, (name, args) in enumerate((REFUND_A1, REFUND_B2, LOOK_UP)):
            conversation.add_tool_call(name, args, f"call_{index}")
        for cancelled in ([False, True, False], [True, True, False]):
            conversation.cancel_tool_call("issue_refund")
            self.assertEqual([call["cancelled"] for call in conversation.messages], cancelled)

    async def test_the_failure_names_the_calls_made_and_the_count_expected(self):
        result = await _run(
            "[{name: issue_refund, args: {order: A1}, times: 1}]", [REFUND_A1, REFUND_A1]
        )
        [metric] = result.metrics
        made = "issue_refund(order='A1', amount=40)"
        self.assertEqual((metric.value, metric.score), (2.0, 0.0))
        self.assertEqual(metric.failure_kind, "function_calls")
        self.assertEqual(
            result.failure, f"refunds: {made}, {made}, expected issue_refund(order='A1') x1"
        )

    def test_times_must_be_a_positive_integer(self):
        for times in ("0", "-1", "1.5", "true", "once"):
            with self.subTest(times=times):
                with self.assertRaisesRegex(ValueError, "entry #0 'times:' must be a positive"):
                    _simulation(f"[{{name: issue_refund, times: {times}}}]")

    def test_a_scripted_expectation_takes_no_times(self):
        with self.assertRaisesRegex(ValueError, "'times:' belongs to a simulation's"):
            _load(SCRIPT)


if __name__ == "__main__":
    unittest.main()
