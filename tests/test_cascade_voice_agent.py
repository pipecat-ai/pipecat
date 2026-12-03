#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the cascade voice agents: the pipelines they build and the defaults they choose."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.agents import (
    CascadeMultiAgentVoiceAgent,
    CascadeProcessors,
    CascadeServices,
    CascadeVoiceAgent,
    Features,
    FirstTurn,
    Idle,
    Turns,
    Voicemail,
)
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.bus import BusBridgeProcessor
from pipecat.classifiers.base_classifier import BaseClassifier
from pipecat.extensions.voicemail.voicemail_detector import VoicemailDetector
from pipecat.frames.frames import (
    EndWorkerFrame,
    FilterControlFrame,
    LLMRunFrame,
    LLMServiceMetadataFrame,
    STTMetadataFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.llm_with_backend import LLMWithBackend
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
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
from pipecat.turns.user_mute import FunctionCallUserMuteStrategy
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
        self._register_event_handler("on_client_connected")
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


class _Classifier(BaseClassifier):
    async def _ask(self, state, questions, inputs=()):
        raise NotImplementedError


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


def _agent(llm=None, **kwargs) -> CascadeVoiceAgent:
    kwargs.setdefault("transport", _FakeTransport())
    services = CascadeServices(stt=IdentityFilter(), llm=llm or _TextLLM(), tts=IdentityFilter())
    with patch(KRISP, return_value=None):
        return CascadeVoiceAgent(services=services, **kwargs)


def _choice(agent: CascadeVoiceAgent, feature: str) -> str:
    return next(d.choice for d in agent.resolved_defaults if d.feature == feature)


def _agent_pipeline(agent) -> list:
    """The agent's own pipeline, without the worker's source and sink around it."""
    pipeline = next(p for p in agent.pipeline.processors if isinstance(p, Pipeline))
    return pipeline.processors[1:-1]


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
    return [s.name for s in context.tools.standard_tools]


class TestPipeline(unittest.TestCase):
    def test_builds_the_cascade_pipeline_in_order(self):
        transport = _FakeTransport()
        stt, tts, llm = IdentityFilter(), IdentityFilter(), _TextLLM()
        with patch(KRISP, return_value=None):
            agent = CascadeVoiceAgent(
                transport=transport, services=CascadeServices(stt=stt, llm=llm, tts=tts)
            )
        self.assertEqual(
            _agent_pipeline(agent),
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

    def test_needs_an_llm_and_a_tts(self):
        with self.assertRaisesRegex(ValueError, "services.llm and services.tts"):
            CascadeVoiceAgent(
                transport=_FakeTransport(), services=CascadeServices(stt=IdentityFilter())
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


class TestFailover(unittest.TestCase):
    def test_lists_become_failover_switchers(self):
        services = CascadeServices(
            stt=[IdentityFilter(), IdentityFilter()],
            llm=[_TextLLM(), _TextLLM()],
            tts=[IdentityFilter(), IdentityFilter()],
        )
        with patch(KRISP, return_value=None):
            agent = CascadeVoiceAgent(transport=_FakeTransport(), services=services)
        self.assertIsInstance(agent.stt, ServiceSwitcher)
        self.assertIsInstance(agent.llm, LLMSwitcher)
        self.assertIsInstance(agent.tts, ServiceSwitcher)

    def test_a_one_item_list_is_the_service_itself(self):
        stt = IdentityFilter()
        services = CascadeServices(stt=[stt], llm=_TextLLM(), tts=IdentityFilter())
        with patch(KRISP, return_value=None):
            agent = CascadeVoiceAgent(transport=_FakeTransport(), services=services)
        self.assertIs(agent.stt, stt)

    def test_system_instruction_reaches_every_llm(self):
        primary, fallback = _TextLLM(), _TextLLM()
        _agent(llm=[primary, fallback], system_instruction="Be brief.")
        for llm in (primary, fallback):
            self.assertIn("Be brief.", llm._settings.system_instruction)


class TestDefaults(unittest.TestCase):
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
        services = CascadeServices(stt=IdentityFilter(), llm=_TextLLM(), tts=IdentityFilter())
        with patch(KRISP, return_value=krisp):
            CascadeVoiceAgent(transport=transport, services=services)
        self.assertIs(transport.input().audio_in_filter, krisp)

    def test_runs_without_a_filter_when_krisp_is_unavailable(self):
        transport = _FakeTransport()
        agent = _agent(transport=transport)
        self.assertIsNone(transport.input().audio_in_filter)
        self.assertEqual(_choice(agent, "noise suppression"), "none")

    def test_keeps_the_transports_own_filter(self):
        own = _Filter()
        transport = _FakeTransport(TransportParams(audio_in_enabled=True, audio_in_filter=own))
        services = CascadeServices(stt=IdentityFilter(), llm=_TextLLM(), tts=IdentityFilter())
        with patch(KRISP) as krisp:
            CascadeVoiceAgent(transport=transport, services=services)
        krisp.assert_not_called()
        self.assertIs(transport.input().audio_in_filter, own)

    def test_the_user_speaks_first_without_a_first_turn(self):
        self.assertIsNone(_agent()._first_turn)


class TestOverrides(unittest.TestCase):
    def test_noise_suppression_off(self):
        transport = _FakeTransport()
        services = CascadeServices(stt=IdentityFilter(), llm=_TextLLM(), tts=IdentityFilter())
        with patch(KRISP, return_value=_Filter()):
            CascadeVoiceAgent(
                transport=transport,
                services=services,
                features=Features(noise_suppression=False),
            )
        self.assertIsNone(transport.input().audio_in_filter)

    def test_noise_suppression_with_a_filter_of_your_own(self):
        own = _Filter()
        transport = _FakeTransport()
        _agent(transport=transport, features=Features(noise_suppression=own))
        self.assertIs(transport.input().audio_in_filter, own)

    def test_turn_strategies_replace_the_defaults(self):
        strategies = UserTurnStrategies()
        agent = _agent(turns=Turns(strategies=strategies))
        self.assertIs(agent.user_aggregator._params.user_turn_strategies, strategies)

    def test_vad_is_used(self):
        vad = SileroVADAnalyzer()
        agent = _agent(turns=Turns(vad=vad))
        self.assertIs(agent.user_aggregator._params.vad_analyzer, vad)

    def test_mute_strategies_are_used(self):
        mute = FunctionCallUserMuteStrategy()
        agent = _agent(turns=Turns(mute=[mute]))
        self.assertEqual(agent.user_aggregator._params.user_mute_strategies, [mute])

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


class TestSystemInstruction(unittest.TestCase):
    def test_added_to_the_llms_system_instruction(self):
        llm = _TextLLM()
        _agent(llm=llm, system_instruction="Be brief.")
        instruction = llm._settings.system_instruction
        self.assertTrue(instruction.startswith("You are a voice assistant."))
        self.assertIn("Be brief.", instruction)

    def test_goes_to_the_frontend_of_a_backend_pairing(self):
        frontend = _TextLLM()
        _agent(
            llm=LLMWithBackend(frontend=frontend, backend="backend"),
            system_instruction="Be brief.",
        )
        self.assertIn("Be brief.", frontend._settings.system_instruction)

    def test_needs_an_llm_the_agent_can_configure(self):
        with self.assertRaisesRegex(ValueError, "system_instruction"):
            _agent(llm=IdentityFilter(), system_instruction="Be brief.")


class TestMessages(unittest.TestCase):
    def test_messages_start_the_conversation(self):
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        agent = _agent(messages=messages)
        self.assertEqual(agent.context.get_messages(), messages)

    def test_a_context_is_used_as_the_conversation(self):
        context = LLMContext()
        self.assertIs(_agent(context=context).context, context)

    def test_messages_and_context_are_exclusive(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            _agent(messages=[], context=LLMContext())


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

    def test_a_function_schema_with_a_handler_is_a_tool(self):
        async def handler(params: FunctionCallParams):
            await params.result_callback({"booked": True})

        schema = FunctionSchema(
            name="book_room",
            description="Book a room.",
            properties={"nights": {"type": "integer"}},
            required=["nights"],
            handler=handler,
        )
        agent = _agent(tools=[schema])
        self.assertEqual(_tool_names(agent.context), ["book_room"])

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


class TestFirstTurn(unittest.IsolatedAsyncioTestCase):
    async def test_an_llm_first_turn_runs_the_llm_with_its_instruction(self):
        agent = _agent(first_turn=FirstTurn.llm("Greet the user."))
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent.on_client_connected(None)
        self.assertEqual(
            agent.context.get_messages()[-1], {"role": "developer", "content": "Greet the user."}
        )
        self.assertIsInstance(queue_frame.await_args.args[0], LLMRunFrame)

    async def test_a_greeting_speaks_its_text(self):
        agent = _agent(first_turn=FirstTurn.greeting("Hi, how can I help?"))
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent.on_client_connected(None)
        frame = queue_frame.await_args.args[0]
        self.assertIsInstance(frame, TTSSpeakFrame)
        self.assertEqual(frame.text, "Hi, how can I help?")
        self.assertEqual(agent.context.get_messages(), [])

    def test_a_greeting_needs_text(self):
        with self.assertRaises(ValueError):
            FirstTurn(type="greeting")


class TestFeatures(unittest.IsolatedAsyncioTestCase):
    async def test_idle_speaks_the_message(self):
        agent = _agent(features=Features(idle=Idle(after_secs=20, message="Still there?")))
        self.assertEqual(agent.user_aggregator._params.user_idle_timeout, 20)
        aggregator = agent.user_aggregator
        with patch.object(aggregator, "push_frame", new=AsyncMock()) as push_frame:
            await agent._on_user_turn_idle(aggregator)
        self.assertEqual(push_frame.await_args.args[0].text, "Still there?")

    def test_voicemail_adds_the_detector_and_its_gate(self):
        agent = _agent(
            features=Features(
                voicemail=Voicemail(message="Call us back.", classifier=_Classifier())
            )
        )
        processors = _agent_pipeline(agent)
        detector = agent._voicemail
        self.assertIsInstance(detector, VoicemailDetector)
        self.assertLess(processors.index(agent.stt), processors.index(detector.detector()))
        self.assertLess(
            processors.index(detector.detector()), processors.index(agent.user_aggregator)
        )
        self.assertEqual(processors.index(detector.gate()), processors.index(agent.tts) + 1)

    async def test_voicemail_holds_the_first_turn_for_a_person(self):
        agent = _agent(
            first_turn=FirstTurn.greeting("Hi."),
            features=Features(
                voicemail=Voicemail(message="Call us back.", classifier=_Classifier())
            ),
        )
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent.on_client_connected(None)
            queue_frame.assert_not_awaited()
            await agent._on_conversation_detected(agent._voicemail)
        self.assertIsInstance(queue_frame.await_args.args[0], TTSSpeakFrame)

    async def test_voicemail_leaves_the_message_and_ends(self):
        agent = _agent(
            features=Features(
                voicemail=Voicemail(message="Call us back.", classifier=_Classifier())
            )
        )
        detector = agent._voicemail
        with patch.object(detector, "push_frame", new=AsyncMock()) as push_frame:
            await agent._on_voicemail_detected(detector)
        frames = [call.args[0] for call in push_frame.await_args_list]
        self.assertEqual(frames[0].text, "Call us back.")
        self.assertIsInstance(frames[1], EndWorkerFrame)


class TestLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_cancels_when_the_client_disconnects(self):
        agent = _agent()
        with patch.object(agent, "cancel", new=AsyncMock()) as cancel:
            await agent.on_client_disconnected(None)
        cancel.assert_awaited_once()


class TestWaitReassurance(unittest.IsolatedAsyncioTestCase):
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

    def test_async_tool_turns_wait_reassurance_on(self):
        llm = _TextLLM()
        agent = _agent(llm=llm)

        @agent.tool(cancel_on_interruption=False)
        async def slow_lookup(params: FunctionCallParams, query: str):
            """Look something up slowly.

            Args:
                query: What to look up.
            """

        self.assertIsNotNone(llm.get_extension(WaitReassuranceLLMExtension))

    def test_async_tool_in_tools_turns_wait_reassurance_on(self):
        async def slow_lookup(params: FunctionCallParams, query: str):
            """Look something up slowly.

            Args:
                query: What to look up.
            """

        llm = _TextLLM()
        _agent(llm=llm, tools=[tool_options(cancel_on_interruption=False)(slow_lookup)])
        self.assertIsNotNone(llm.get_extension(WaitReassuranceLLMExtension))

    def test_wait_reassurance_turned_off(self):
        llm = _TextLLM()
        _agent(
            llm=LLMWithBackend(frontend=llm, backend="backend"),
            features=Features(wait_reassurance=False),
        )
        self.assertIsNone(llm.get_extension(WaitReassuranceLLMExtension))

    def test_no_wait_reassurance_without_background_work(self):
        llm = _TextLLM()
        _agent(llm=llm, tools=[get_weather])
        self.assertIsNone(llm.get_extension(WaitReassuranceLLMExtension))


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
            agent = CascadeVoiceAgent(
                transport=transport,
                services=CascadeServices(stt=stt, llm=llm, tts=tts),
                processors=CascadeProcessors(**slots),
            )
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
        agent = _agent(processors=CascadeProcessors(before_tts=[first, second]))
        processors = _agent_pipeline(agent)
        self.assertEqual(processors.index(second), processors.index(first) + 1)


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
                transport=transport,
                services=CascadeServices(stt=IdentityFilter(), llm=llm, tts=IdentityFilter()),
            )
        self.assertEqual(_agent_pipeline(agent), [transport.input(), agent.user_aggregator, llm])

    async def test_on_client_connected_can_be_overridden(self):
        with patch(KRISP, return_value=None):
            agent = _CustomHooksAgent(
                transport=_FakeTransport(),
                services=CascadeServices(
                    stt=IdentityFilter(), llm=_TextLLM(), tts=IdentityFilter()
                ),
                first_turn=FirstTurn.llm("Greet the user."),
            )
        await agent._handle_client_connected(agent.transport, None)
        self.assertTrue(agent.connected)
        self.assertEqual(agent.context.get_messages(), [])


def _llm_agent(name: str) -> LLMWorker:
    return LLMWorker(name, llm=_TextLLM(), bridged=())


def _multi_agent(**kwargs) -> CascadeMultiAgentVoiceAgent:
    kwargs.setdefault("agents", [_llm_agent("greeter"), _llm_agent("support")])
    kwargs.setdefault("services", CascadeServices(stt=IdentityFilter()))
    with patch(KRISP, return_value=None):
        return CascadeMultiAgentVoiceAgent(transport=_FakeTransport(), **kwargs)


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
        agent = _multi_agent(turns=Turns(strategies=UserTurnStrategies()))
        for child in agent.agents:
            self.assertIsNone(child.llm.get_extension(LLMTurnCompletionLLMExtension))

    async def test_starts_the_first_agent_with_an_llm_first_turn(self):
        agent = _multi_agent(first_turn=FirstTurn.llm("Greet the user."))
        with patch.object(agent, "activate_worker", new=AsyncMock()) as activate:
            await agent._on_agent_ready(agent, WorkerReadyData(worker_name="greeter", runner="r"))
            await agent.on_client_connected(None)
        name = activate.await_args.args[0]
        args = activate.await_args.kwargs["args"]
        self.assertEqual(name, "greeter")
        self.assertEqual(args.messages, [{"role": "developer", "content": "Greet the user."}])

    async def test_a_greeting_goes_to_the_agent_started(self):
        agent = _multi_agent(first_turn=FirstTurn.greeting("Hi."))
        with (
            patch.object(agent, "activate_worker", new=AsyncMock()) as activate,
            patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame,
        ):
            await agent._on_agent_ready(agent, WorkerReadyData(worker_name="greeter", runner="r"))
            await agent.on_client_connected(None)
        self.assertIsNone(activate.await_args.kwargs["args"].messages)
        self.assertEqual(queue_frame.await_args.args[0].text, "Hi.")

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

    def test_takes_no_llm_or_tts_service(self):
        with self.assertRaisesRegex(ValueError, "services.stt only"):
            _multi_agent(services=CascadeServices(stt=IdentityFilter(), llm=_TextLLM()))

    def test_takes_no_tts_slots(self):
        with self.assertRaisesRegex(ValueError, "before_tts"):
            _multi_agent(processors=CascadeProcessors(before_tts=[IdentityFilter()]))

    def test_takes_no_voicemail(self):
        with self.assertRaisesRegex(ValueError, "Voicemail"):
            _multi_agent(
                features=Features(voicemail=Voicemail(message="Hi.", classifier=_Classifier()))
            )

    def test_takes_no_system_instruction(self):
        with self.assertRaises(TypeError):
            _multi_agent(system_instruction="Be brief.")

    def test_keeps_other_workers(self):
        helper = BackendLLMWorker(llm=_TextLLM(), context=LLMContext())
        agent = _multi_agent(workers=[helper])
        self.assertEqual(agent.workers[0], helper)
        self.assertEqual(len(agent.workers), 3)

    def test_an_agent_must_be_bridged(self):
        with self.assertRaisesRegex(ValueError, "bridged"):
            _multi_agent(agents=[LLMWorker("greeter", llm=_TextLLM())])

    def test_start_with_must_be_an_agent(self):
        with self.assertRaisesRegex(ValueError, "start_with"):
            _multi_agent(start_with="sales")


if __name__ == "__main__":
    unittest.main()
