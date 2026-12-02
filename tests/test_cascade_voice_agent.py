#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for CascadeVoiceAgent: the pipeline it builds and the defaults it chooses."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.agents import CascadeMultiAgentVoiceAgent, CascadeVoiceAgent, VoiceAgentProfile
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.bus import BusBridgeProcessor
from pipecat.frames.frames import (
    FilterControlFrame,
    LLMRunFrame,
    LLMServiceMetadataFrame,
    STTMetadataFrame,
)
from pipecat.pipeline.llm_with_backend import LLMWithBackend
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.registry.types import WorkerReadyData
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import run_test
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_start import ExternalUserTurnStartStrategy
from pipecat.turns.user_stop import LLMTurnCompletionUserTurnStopStrategy
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import (
    LLMTurnCompletionLLMExtension,
)
from pipecat.turns.user_turn_strategies import (
    ExternalUserTurnStrategies,
    FilterIncompleteUserTurnStrategies,
    MergeMode,
    UserTurnStrategies,
)
from pipecat.turns.wait_reassurance.llm_extension import WaitReassuranceLLMExtension
from pipecat.workers.llm import BackendLLMWorker, LLMWorker

KRISP = "pipecat.agents.base_voice_agent.krisp_viva_filter_if_available"


class _FakeTransport(BaseTransport):
    def __init__(self, params: TransportParams | None = None):
        super().__init__()
        params = params or TransportParams(audio_in_enabled=True, audio_out_enabled=True)
        self._input = BaseInputTransport(params)
        self._output = BaseOutputTransport(params)
        self._register_event_handler("on_client_disconnected")

    def input(self):
        return self._input

    def output(self):
        return self._output


class _Filter(BaseAudioFilter):
    async def start(self, sample_rate: int):
        pass

    async def stop(self):
        pass

    async def process_frame(self, frame: FilterControlFrame):
        pass

    async def filter(self, audio: bytes) -> bytes:
        return audio


def _settings() -> LLMSettings:
    return LLMSettings(
        model="test-model",
        system_instruction="You are a voice assistant.",
        temperature=None,
        max_tokens=None,
        top_p=None,
        top_k=None,
        frequency_penalty=None,
        presence_penalty=None,
        seed=None,
        filter_incomplete_user_turns=None,
        user_turn_completion_config=None,
    )


class _TextLLM(LLMService):
    def __init__(self, **kwargs):
        super().__init__(settings=_settings(), **kwargs)


class _RealtimeLLM(_TextLLM):
    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        return LLMServiceMetadataFrame(service_name=self.name, is_realtime_service=True)


def _agent(**kwargs) -> CascadeVoiceAgent:
    kwargs.setdefault("transport", _FakeTransport())
    kwargs.setdefault("llm", _TextLLM())
    with patch(KRISP, return_value=None):
        return CascadeVoiceAgent(stt=IdentityFilter(), tts=IdentityFilter(), **kwargs)


def _choice(agent: CascadeVoiceAgent, feature: str) -> str:
    return next(d.choice for d in agent.resolved_defaults if d.feature == feature)


class TestPipeline(unittest.TestCase):
    def test_builds_the_cascade_pipeline_in_order(self):
        transport = _FakeTransport()
        stt, tts, llm = IdentityFilter(), IdentityFilter(), _TextLLM()
        with patch(KRISP, return_value=None):
            agent = CascadeVoiceAgent(transport=transport, stt=stt, llm=llm, tts=tts)
        # The worker wraps the agent's pipeline between its own source and sink.
        pipeline = next(p for p in agent.pipeline.processors if isinstance(p, Pipeline))
        self.assertEqual(
            pipeline.processors[1:-1],
            [
                transport.input(),
                stt,
                agent.user_aggregator,
                llm,
                tts,
                transport.output(),
                agent.assistant_aggregator,
            ],
        )

    def test_rejects_a_realtime_llm(self):
        with self.assertRaisesRegex(ValueError, "realtime"):
            _agent(llm=_RealtimeLLM())

    def test_rejects_a_realtime_frontend(self):
        with self.assertRaisesRegex(ValueError, "realtime"):
            _agent(llm=LLMWithBackend(frontend=_RealtimeLLM(), backend="backend"))

    def test_accepts_any_processor_as_llm(self):
        agent = _agent(llm=IdentityFilter())
        self.assertNotIn("wait reassurance", [d.feature for d in agent.resolved_defaults])


class TestRecommendedProfile(unittest.TestCase):
    def test_filters_incomplete_turns_and_keeps_a_services_turn_detection(self):
        agent = _agent()
        params = agent.user_aggregator._params
        self.assertIsInstance(params.user_turn_strategies, FilterIncompleteUserTurnStrategies)
        self.assertEqual(params.user_turn_strategies_params.start_merge_mode, MergeMode.EXTEND)
        self.assertEqual(params.user_turn_strategies_params.stop_merge_mode, MergeMode.EXTEND)

    def test_ends_the_call_when_a_processor_is_unusable(self):
        agent = _agent()
        self.assertEqual(agent._processor_unusable_policy, ProcessorUnusablePolicy.END)

    def test_uses_krisp_when_available(self):
        krisp = _Filter()
        transport = _FakeTransport()
        with patch(KRISP, return_value=krisp):
            CascadeVoiceAgent(
                transport=transport, stt=IdentityFilter(), llm=_TextLLM(), tts=IdentityFilter()
            )
        self.assertIs(transport.input().audio_in_filter, krisp)

    def test_runs_without_a_filter_when_krisp_is_unavailable(self):
        transport = _FakeTransport()
        agent = _agent(transport=transport)
        self.assertIsNone(transport.input().audio_in_filter)
        self.assertEqual(_choice(agent, "noise filter"), "none")

    def test_keeps_the_transports_own_filter(self):
        own = _Filter()
        transport = _FakeTransport(TransportParams(audio_in_enabled=True, audio_in_filter=own))
        with patch(KRISP) as krisp:
            CascadeVoiceAgent(
                transport=transport, stt=IdentityFilter(), llm=_TextLLM(), tts=IdentityFilter()
            )
        krisp.assert_not_called()
        self.assertIs(transport.input().audio_in_filter, own)


class TestMinimalProfile(unittest.TestCase):
    def test_uses_only_the_core_defaults(self):
        transport = _FakeTransport()
        with patch(KRISP) as krisp:
            agent = CascadeVoiceAgent(
                transport=transport,
                stt=IdentityFilter(),
                llm=_TextLLM(),
                tts=IdentityFilter(),
                profile=VoiceAgentProfile.MINIMAL,
            )
        krisp.assert_not_called()
        self.assertIsNone(agent.user_aggregator._params.user_turn_strategies)
        self.assertEqual(agent._processor_unusable_policy, ProcessorUnusablePolicy.CONTINUE)


class TestOverrides(unittest.TestCase):
    def test_noise_filter_none_turns_krisp_off(self):
        transport = _FakeTransport()
        with patch(KRISP, return_value=_Filter()):
            CascadeVoiceAgent(
                transport=transport,
                stt=IdentityFilter(),
                llm=_TextLLM(),
                tts=IdentityFilter(),
                noise_filter=None,
            )
        self.assertIsNone(transport.input().audio_in_filter)

    def test_filter_incomplete_turns_false(self):
        agent = _agent(filter_incomplete_turns=False)
        self.assertIsNone(agent.user_aggregator._params.user_turn_strategies)

    def test_turn_strategies_replace_the_profiles(self):
        strategies = UserTurnStrategies()
        agent = _agent(turn_strategies=strategies)
        self.assertIs(agent.user_aggregator._params.user_turn_strategies, strategies)

    def test_turn_strategies_and_filter_incomplete_turns_conflict(self):
        with self.assertRaisesRegex(ValueError, "filter_incomplete_turns"):
            _agent(turn_strategies=UserTurnStrategies(), filter_incomplete_turns=True)

    def test_vad_is_used(self):
        vad = SileroVADAnalyzer()
        agent = _agent(vad=vad)
        self.assertIs(agent.user_aggregator._params.vad_analyzer, vad)

    def test_processor_unusable_policy_is_kept(self):
        agent = _agent(processor_unusable_policy=ProcessorUnusablePolicy.CONTINUE)
        self.assertEqual(agent._processor_unusable_policy, ProcessorUnusablePolicy.CONTINUE)


class TestServiceTurnDetection(unittest.IsolatedAsyncioTestCase):
    async def test_stt_turn_detection_kept_with_the_llm_gate(self):
        agent = _agent()
        aggregator = agent.user_aggregator
        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=ExternalUserTurnStrategies(),
        )
        await run_test(Pipeline([aggregator]), frames_to_send=[frame])

        strategies = aggregator._user_turn_controller.user_turn_strategies
        self.assertTrue(any(isinstance(s, ExternalUserTurnStartStrategy) for s in strategies.start))
        self.assertTrue(
            any(isinstance(s, LLMTurnCompletionUserTurnStopStrategy) for s in strategies.stop)
        )


class TestLLMWithBackend(unittest.TestCase):
    def test_adds_wait_reassurance_to_the_frontend(self):
        frontend = _TextLLM()
        _agent(llm=LLMWithBackend(frontend=frontend, backend="backend"))
        self.assertIsNotNone(frontend.get_extension(WaitReassuranceLLMExtension))

    def test_wait_reassurance_runs_after_turn_completion(self):
        self.assertLess(LLMTurnCompletionLLMExtension.order, WaitReassuranceLLMExtension.order)

    def test_keeps_the_frontends_own_wait_reassurance(self):
        frontend = _TextLLM()
        own = WaitReassuranceLLMExtension(interval_secs=3.0)
        frontend.add_extension(own)
        _agent(llm=LLMWithBackend(frontend=frontend, backend="backend"))
        self.assertIs(frontend.get_extension(WaitReassuranceLLMExtension), own)

    def test_reports_backend_calls_instead_of_delegate(self):
        llm = LLMWithBackend(frontend=_TextLLM(), backend="backend")
        agent = _agent(llm=llm)
        self.assertIn(llm.tool.name, _choice(agent, "RTVI function call reports"))

    def test_minimal_profile_adds_nothing_to_the_frontend(self):
        frontend = _TextLLM()
        _agent(
            llm=LLMWithBackend(frontend=frontend, backend="backend"),
            profile=VoiceAgentProfile.MINIMAL,
        )
        self.assertIsNone(frontend.get_extension(WaitReassuranceLLMExtension))


class TestLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_cancels_when_the_client_disconnects(self):
        agent = _agent()
        with patch.object(agent, "cancel", new=AsyncMock()) as cancel:
            await agent.on_client_disconnected(None)
        cancel.assert_awaited_once()


async def get_weather(params: FunctionCallParams, location: str):
    """Get the current weather.

    Args:
        location: The city.
    """
    await params.result_callback({"conditions": "sunny"})


async def get_time(params: FunctionCallParams):
    """Get the current time."""
    await params.result_callback({"time": "noon"})


def _tool_names(context: LLMContext) -> list[str]:
    return [w.name for w in context.tools.direct_functions]


class TestInstructions(unittest.TestCase):
    def test_added_to_the_llms_system_instruction(self):
        llm = _TextLLM()
        _agent(llm=llm, instructions="Be brief.")
        instruction = llm._settings.system_instruction
        self.assertTrue(instruction.startswith("You are a voice assistant."))
        self.assertIn("Be brief.", instruction)

    def test_go_to_the_frontend_of_a_backend_pairing(self):
        frontend = _TextLLM()
        _agent(llm=LLMWithBackend(frontend=frontend, backend="backend"), instructions="Be brief.")
        self.assertIn("Be brief.", frontend._settings.system_instruction)

    def test_need_an_llm_the_agent_can_configure(self):
        with self.assertRaisesRegex(ValueError, "instructions"):
            _agent(llm=IdentityFilter(), instructions="Be brief.")


class TestTools(unittest.TestCase):
    def test_tools_go_to_the_agents_context(self):
        agent = _agent(tools=[get_weather])
        self.assertEqual(_tool_names(agent.context), ["get_weather"])

    def test_decorator_adds_to_the_given_tools(self):
        agent = _agent(tools=[get_weather])
        agent.tool(get_time)
        self.assertEqual(_tool_names(agent.context), ["get_weather", "get_time"])

    def test_decorator_with_options(self):
        agent = _agent()

        @agent.tool(cancel_on_interruption=False)
        async def book_table(params: FunctionCallParams, time: str):
            """Book a table.

            Args:
                time: When.
            """

        wrapper = agent.context.tools.direct_functions[0]
        self.assertIs(wrapper.function, book_table)
        # tool_options keeps the call options on the function.
        self.assertFalse(book_table._pipecat_cancel_on_interruption)

    def test_keeps_tools_already_in_the_context(self):
        agent = _agent(context=LLMContext(tools=[get_time]), tools=[get_weather])
        self.assertEqual(_tool_names(agent.context), ["get_time", "get_weather"])

    def test_tools_go_to_a_local_backend(self):
        backend = BackendLLMWorker(llm=_TextLLM(), context=LLMContext())
        agent = _agent(
            llm=LLMWithBackend(frontend=_TextLLM(), backend=backend), tools=[get_weather]
        )
        self.assertEqual(_tool_names(backend.context), ["get_weather"])
        self.assertFalse(agent.context.tools.direct_functions if agent.context.tools else [])

    def test_tools_for_a_remote_backend_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "runs elsewhere"):
            _agent(llm=LLMWithBackend(frontend=_TextLLM(), backend="backend"), tools=[get_weather])


class TestGreeting(unittest.IsolatedAsyncioTestCase):
    async def test_greets_when_the_client_connects(self):
        agent = _agent(greeting="Greet the user.")
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent.on_client_connected(None)
        self.assertEqual(
            agent.context.get_messages()[-1], {"role": "developer", "content": "Greet the user."}
        )
        self.assertIsInstance(queue_frame.await_args.args[0], LLMRunFrame)


class TestWorkers(unittest.IsolatedAsyncioTestCase):
    async def test_workers_are_added_when_the_pipeline_starts(self):
        helper = BackendLLMWorker(llm=_TextLLM(), context=LLMContext())
        agent = _agent(workers=[helper])
        with patch.object(agent, "add_workers", new=AsyncMock()) as add_workers:
            await agent._on_pipeline_started(agent, None)
        add_workers.assert_awaited_once_with(helper)

    def test_workers_turn_wait_reassurance_on(self):
        llm = _TextLLM()
        _agent(llm=llm, workers=[BackendLLMWorker(llm=_TextLLM(), context=LLMContext())])
        self.assertIsNotNone(llm.get_extension(WaitReassuranceLLMExtension))

    def test_no_wait_reassurance_without_background_work(self):
        llm = _TextLLM()
        _agent(llm=llm)
        self.assertIsNone(llm.get_extension(WaitReassuranceLLMExtension))


def _agent_pipeline(agent: CascadeVoiceAgent) -> list:
    """The agent's own pipeline, without the worker's source and sink around it."""
    pipeline = next(p for p in agent.pipeline.processors if isinstance(p, Pipeline))
    return pipeline.processors[1:-1]


class TestSlots(unittest.TestCase):
    def test_processors_go_in_their_slots(self):
        transport = _FakeTransport()
        stt, tts, llm = IdentityFilter(), IdentityFilter(), _TextLLM()
        slots = {
            name: [IdentityFilter()]
            for name in (
                "before_stt",
                "after_stt",
                "before_llm",
                "before_tts",
                "after_tts",
                "after_output",
            )
        }
        with patch(KRISP, return_value=None):
            agent = CascadeVoiceAgent(transport=transport, stt=stt, llm=llm, tts=tts, **slots)
        self.assertEqual(
            _agent_pipeline(agent),
            [
                transport.input(),
                *slots["before_stt"],
                stt,
                *slots["after_stt"],
                agent.user_aggregator,
                *slots["before_llm"],
                llm,
                *slots["before_tts"],
                tts,
                *slots["after_tts"],
                transport.output(),
                *slots["after_output"],
                agent.assistant_aggregator,
            ],
        )

    def test_a_slot_keeps_the_order_given(self):
        first, second = IdentityFilter(), IdentityFilter()
        agent = _agent(before_tts=[first, second])
        processors = _agent_pipeline(agent)
        self.assertEqual(processors.index(second), processors.index(first) + 1)

    def test_an_unknown_slot_is_an_error(self):
        with self.assertRaises(TypeError):
            _agent(before_output=[IdentityFilter()])


class _ShortPipelineAgent(CascadeVoiceAgent):
    def build_pipeline(self) -> Pipeline:
        return Pipeline([self.transport.input(), self.user_aggregator, self.llm])


class _CustomHooksAgent(CascadeVoiceAgent):
    def __init__(self, **kwargs):
        self.connected = False
        super().__init__(**kwargs)

    async def on_client_connected(self, client):
        self.connected = True


class TestSubclassing(unittest.IsolatedAsyncioTestCase):
    def test_build_pipeline_can_be_overridden(self):
        transport, llm = _FakeTransport(), _TextLLM()
        with patch(KRISP, return_value=None):
            agent = _ShortPipelineAgent(
                transport=transport, stt=IdentityFilter(), llm=llm, tts=IdentityFilter()
            )
        self.assertEqual(_agent_pipeline(agent), [transport.input(), agent.user_aggregator, llm])

    async def test_on_client_connected_can_be_overridden(self):
        with patch(KRISP, return_value=None):
            agent = _CustomHooksAgent(
                transport=_FakeTransport(),
                stt=IdentityFilter(),
                llm=_TextLLM(),
                tts=IdentityFilter(),
                greeting="Greet the user.",
            )
        await agent._handle_client_connected(agent.transport, None)
        self.assertTrue(agent.connected)
        self.assertEqual(agent.context.get_messages(), [])


def _llm_agent(name: str) -> LLMWorker:
    return LLMWorker(name, llm=_TextLLM(), bridged=())


def _multi_agent(**kwargs) -> CascadeMultiAgentVoiceAgent:
    kwargs.setdefault("agents", [_llm_agent("greeter"), _llm_agent("support")])
    with patch(KRISP, return_value=None):
        return CascadeMultiAgentVoiceAgent(
            transport=_FakeTransport(), stt=IdentityFilter(), **kwargs
        )


class TestCascadeMultiAgentVoiceAgent(unittest.IsolatedAsyncioTestCase):
    def test_a_bridge_takes_the_place_of_the_llm_and_tts(self):
        agent = _multi_agent()
        processors = _agent_pipeline(agent)
        self.assertIsInstance(processors[3], BusBridgeProcessor)
        self.assertEqual(
            processors,
            [
                agent.transport.input(),
                agent.stt,
                agent.user_aggregator,
                processors[3],
                agent.transport.output(),
                agent.assistant_aggregator,
            ],
        )

    def test_agents_run_alongside(self):
        agent = _multi_agent()
        self.assertEqual([w.name for w in agent.workers], ["greeter", "support"])

    def test_every_agent_gets_the_turn_completion_extension(self):
        agent = _multi_agent()
        for child in agent.agents:
            self.assertIsNotNone(child.llm.get_extension(LLMTurnCompletionLLMExtension))

    def test_no_turn_completion_extension_without_the_filter(self):
        agent = _multi_agent(filter_incomplete_turns=False)
        for child in agent.agents:
            self.assertIsNone(child.llm.get_extension(LLMTurnCompletionLLMExtension))

    async def test_starts_the_first_agent_with_the_greeting(self):
        agent = _multi_agent(greeting="Greet the user.")
        with patch.object(agent, "activate_worker", new=AsyncMock()) as activate:
            await agent._on_agent_ready(agent, WorkerReadyData(worker_name="greeter", runner="r"))
            await agent.on_client_connected(None)
        name = activate.await_args.args[0]
        args = activate.await_args.kwargs["args"]
        self.assertEqual(name, "greeter")
        self.assertEqual(args.messages, [{"role": "developer", "content": "Greet the user."}])

    async def test_waits_for_the_start_agent_to_be_ready(self):
        agent = _multi_agent(start_with="support")
        with patch.object(agent, "activate_worker", new=AsyncMock()) as activate:
            connect = asyncio.create_task(agent.on_client_connected(None))
            await asyncio.sleep(0.01)
            await agent._on_agent_ready(agent, WorkerReadyData(worker_name="greeter", runner="r"))
            await asyncio.sleep(0.01)
            activate.assert_not_awaited()
            await agent._on_agent_ready(agent, WorkerReadyData(worker_name="support", runner="r"))
            await connect
        self.assertEqual(activate.await_args.args[0], "support")

    def test_needs_an_agent(self):
        with self.assertRaisesRegex(ValueError, "at least one agent"):
            _multi_agent(agents=[])

    def test_takes_no_llm_tts_instructions_or_tts_slots(self):
        for kwargs in (
            {"llm": _TextLLM()},
            {"tts": IdentityFilter()},
            {"instructions": "Be brief."},
            {"before_tts": [IdentityFilter()]},
        ):
            with self.subTest(**{k: type(v).__name__ for k, v in kwargs.items()}):
                with self.assertRaises(TypeError):
                    _multi_agent(**kwargs)

    def test_keeps_other_workers(self):
        helper = BackendLLMWorker(llm=_TextLLM(), context=LLMContext())
        agent = _multi_agent(workers=[helper])
        self.assertEqual(agent.workers[0], helper)
        self.assertEqual(len(agent.workers), 3)

    def test_cascade_agent_needs_an_llm_and_tts(self):
        with self.assertRaises(TypeError):
            with patch(KRISP, return_value=None):
                CascadeVoiceAgent(transport=_FakeTransport(), stt=IdentityFilter())

    def test_an_agent_must_be_bridged(self):
        with self.assertRaisesRegex(ValueError, "bridged"):
            _multi_agent(agents=[LLMWorker("greeter", llm=_TextLLM())])

    def test_start_with_must_be_an_agent(self):
        with self.assertRaisesRegex(ValueError, "start_with"):
            _multi_agent(start_with="sales")


if __name__ == "__main__":
    unittest.main()
