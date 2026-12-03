#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for VoiceAgent: the pipelines it builds, its defaults, features and events."""

import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.agents import (
    CascadeServices,
    EndCall,
    Features,
    FirstTurn,
    Idle,
    Recording,
    Transcript,
    TranscriptMessage,
    Turns,
    VoiceAgent,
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
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    UserTurnStoppedMessage,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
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

KRISP = "pipecat.agents.voice_agent.krisp_viva_filter_if_available"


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


def _services(llm=None) -> CascadeServices:
    return CascadeServices(stt=IdentityFilter(), llm=llm or _TextLLM(), tts=IdentityFilter())


def _agent(llm=None, **kwargs) -> VoiceAgent:
    kwargs.setdefault("transport", _FakeTransport())
    kwargs.setdefault("services", _services(llm))
    with patch(KRISP, return_value=None):
        return VoiceAgent(**kwargs)


def _choice(agent: VoiceAgent, feature: str) -> str:
    return next(d.choice for d in agent.resolved_defaults if d.feature == feature)


def _pipeline(agent: VoiceAgent) -> list:
    """The agent's own pipeline, without the worker's source and sink around it."""
    pipeline = next(p for p in agent.pipeline.processors if isinstance(p, Pipeline))
    return pipeline.processors[1:-1]


def _user(agent: VoiceAgent):
    return agent._aggregators.user()


def _assistant(agent: VoiceAgent):
    return agent._aggregators.assistant()


def _tool_names(context: LLMContext) -> list[str]:
    return [s.name for s in context.tools.standard_tools]


async def _settle():
    """Let event handler tasks run."""
    for _ in range(5):
        await asyncio.sleep(0)


def _record(agent: VoiceAgent, event: str) -> list:
    calls = []

    @agent.event_handler(event)
    async def handler(agent, *args):
        calls.append(args)

    return calls


async def get_weather(params: FunctionCallParams, location: str):
    """Get the current weather.

    Args:
        location: The city.
    """
    await params.result_callback({"conditions": "sunny"})


async def get_time(params: FunctionCallParams):
    """Get the current time."""
    await params.result_callback({"time": "noon"})


class TestPipeline(unittest.TestCase):
    def test_builds_the_cascade_pipeline_in_order(self):
        transport = _FakeTransport()
        stt, tts, llm = IdentityFilter(), IdentityFilter(), _TextLLM()
        agent = _agent(transport=transport, services=CascadeServices(stt=stt, llm=llm, tts=tts))
        self.assertEqual(
            _pipeline(agent),
            [
                transport.input(),
                stt,
                _user(agent),
                llm,
                tts,
                transport.output(),
                _assistant(agent),
            ],
        )

    def test_needs_an_llm_and_a_tts_without_agents(self):
        with self.assertRaisesRegex(ValueError, "services.llm and services.tts"):
            _agent(services=CascadeServices(stt=IdentityFilter()))

    def test_rejects_a_realtime_llm(self):
        with self.assertRaisesRegex(ValueError, "realtime"):
            _agent(llm=_RealtimeLLM())

    def test_rejects_a_realtime_frontend(self):
        with self.assertRaisesRegex(ValueError, "realtime"):
            _agent(llm=LLMWithBackend(frontend=_RealtimeLLM(), backend="backend"))

    def test_accepts_any_processor_as_llm(self):
        agent = _agent(llm=IdentityFilter())
        self.assertNotIn("wait reassurance", [d.feature for d in agent.resolved_defaults])

    def test_start_with_needs_agents(self):
        with self.assertRaisesRegex(ValueError, "start_with needs agents"):
            _agent(start_with="greeter")


class TestFailover(unittest.TestCase):
    def test_lists_become_failover_switchers(self):
        agent = _agent(
            services=CascadeServices(
                stt=[IdentityFilter(), IdentityFilter()],
                llm=[_TextLLM(), _TextLLM()],
                tts=[IdentityFilter(), IdentityFilter()],
            )
        )
        processors = _pipeline(agent)
        self.assertIsInstance(processors[1], ServiceSwitcher)
        self.assertIsInstance(processors[3], LLMSwitcher)
        self.assertIsInstance(processors[4], ServiceSwitcher)

    def test_a_one_item_list_is_the_service_itself(self):
        stt = IdentityFilter()
        agent = _agent(services=CascadeServices(stt=[stt], llm=_TextLLM(), tts=IdentityFilter()))
        self.assertIs(_pipeline(agent)[1], stt)

    def test_system_instruction_reaches_every_llm(self):
        primary, fallback = _TextLLM(), _TextLLM()
        _agent(llm=[primary, fallback], system_instruction="Be brief.")
        for llm in (primary, fallback):
            self.assertIn("Be brief.", llm._settings.system_instruction)


class TestDefaults(unittest.TestCase):
    def test_filters_incomplete_turns_and_keeps_a_services_turn_detection(self):
        params = _user(_agent())._params
        self.assertIsInstance(params.user_turn_strategies, FilterIncompleteUserTurnStrategies)
        self.assertEqual(params.user_turn_strategies_params.start_merge_mode, MergeMode.EXTEND)
        self.assertEqual(params.user_turn_strategies_params.stop_merge_mode, MergeMode.EXTEND)

    def test_ends_the_call_when_a_processor_is_unusable(self):
        self.assertEqual(_agent()._processor_unusable_policy, ProcessorUnusablePolicy.END)

    def test_uses_krisp_when_available(self):
        krisp, transport = _Filter(), _FakeTransport()
        with patch(KRISP, return_value=krisp):
            VoiceAgent(transport=transport, services=_services())
        self.assertIs(transport.input().audio_in_filter, krisp)

    def test_runs_without_a_filter_when_krisp_is_unavailable(self):
        transport = _FakeTransport()
        agent = _agent(transport=transport)
        self.assertIsNone(transport.input().audio_in_filter)
        self.assertEqual(_choice(agent, "noise suppression"), "none")

    def test_keeps_the_transports_own_filter(self):
        own = _Filter()
        transport = _FakeTransport(TransportParams(audio_in_enabled=True, audio_in_filter=own))
        with patch(KRISP) as krisp:
            VoiceAgent(transport=transport, services=_services())
        krisp.assert_not_called()
        self.assertIs(transport.input().audio_in_filter, own)

    def test_no_feature_is_on_unless_given(self):
        features = [d.feature for d in _agent().resolved_defaults]
        for feature in ("recording", "transcript", "end call", "voicemail", "idle"):
            self.assertNotIn(feature, features)


class TestOverrides(unittest.TestCase):
    def test_noise_suppression_off(self):
        transport = _FakeTransport()
        with patch(KRISP, return_value=_Filter()):
            VoiceAgent(
                transport=transport,
                services=_services(),
                features=Features(noise_suppression=False),
            )
        self.assertIsNone(transport.input().audio_in_filter)

    def test_noise_suppression_with_a_filter_of_your_own(self):
        own, transport = _Filter(), _FakeTransport()
        _agent(transport=transport, features=Features(noise_suppression=own))
        self.assertIs(transport.input().audio_in_filter, own)

    def test_turn_strategies_replace_the_defaults(self):
        strategies = UserTurnStrategies()
        agent = _agent(turns=Turns(strategies=strategies))
        self.assertIs(_user(agent)._params.user_turn_strategies, strategies)

    def test_vad_is_used(self):
        vad = SileroVADAnalyzer()
        self.assertIs(_user(_agent(turns=Turns(vad=vad)))._params.vad_analyzer, vad)

    def test_mute_strategies_are_used(self):
        mute = FunctionCallUserMuteStrategy()
        agent = _agent(turns=Turns(mute=[mute]))
        self.assertEqual(_user(agent)._params.user_mute_strategies, [mute])

    def test_processor_unusable_policy_is_kept(self):
        agent = _agent(processor_unusable_policy=ProcessorUnusablePolicy.CONTINUE)
        self.assertEqual(agent._processor_unusable_policy, ProcessorUnusablePolicy.CONTINUE)


class TestServiceTurnDetection(unittest.IsolatedAsyncioTestCase):
    async def test_stt_turn_detection_kept_with_the_llm_gate(self):
        aggregator = _user(_agent())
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

    def test_system_instruction_goes_to_the_frontend(self):
        frontend = _TextLLM()
        _agent(
            llm=LLMWithBackend(frontend=frontend, backend="backend"),
            system_instruction="Be brief.",
        )
        self.assertIn("Be brief.", frontend._settings.system_instruction)


class TestSystemInstruction(unittest.TestCase):
    def test_added_to_the_llms_system_instruction(self):
        llm = _TextLLM()
        _agent(llm=llm, system_instruction="Be brief.")
        instruction = llm._settings.system_instruction
        self.assertTrue(instruction.startswith("You are a voice assistant."))
        self.assertIn("Be brief.", instruction)

    def test_needs_an_llm_the_agent_can_configure(self):
        with self.assertRaisesRegex(ValueError, "system_instruction"):
            _agent(llm=IdentityFilter(), system_instruction="Be brief.")


class TestConversation(unittest.TestCase):
    def test_messages_start_the_conversation(self):
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        self.assertEqual(_agent(messages=messages)._context.get_messages(), messages)

    def test_a_context_is_used_as_the_conversation(self):
        context = LLMContext()
        self.assertIs(_agent(context=context)._context, context)

    def test_messages_and_context_are_exclusive(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            _agent(messages=[], context=LLMContext())

    def test_no_access_to_built_parts(self):
        agent = _agent()
        for name in ("stt", "llm", "tts", "user_aggregator", "assistant_aggregator", "context"):
            self.assertFalse(hasattr(agent, name), name)


class TestTools(unittest.TestCase):
    def test_tools_go_to_the_agents_context(self):
        self.assertEqual(_tool_names(_agent(tools=[get_weather])._context), ["get_weather"])

    def test_decorator_adds_to_the_given_tools(self):
        agent = _agent(tools=[get_weather])
        agent.tool(get_time)
        self.assertEqual(_tool_names(agent._context), ["get_weather", "get_time"])

    def test_decorator_with_options(self):
        agent = _agent()

        @agent.tool(cancel_on_interruption=False)
        async def book_table(params: FunctionCallParams, time: str):
            """Book a table.

            Args:
                time: When.
            """

        self.assertIs(agent._context.tools.direct_functions[0].function, book_table)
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
        self.assertEqual(_tool_names(_agent(tools=[schema])._context), ["book_room"])

    def test_keeps_tools_already_in_the_context(self):
        agent = _agent(context=LLMContext(tools=[get_time]), tools=[get_weather])
        self.assertEqual(_tool_names(agent._context), ["get_time", "get_weather"])

    def test_tools_go_to_a_local_backend(self):
        backend = BackendLLMWorker(llm=_TextLLM(), context=LLMContext())
        _agent(llm=LLMWithBackend(frontend=_TextLLM(), backend=backend), tools=[get_weather])
        self.assertEqual(_tool_names(backend.context), ["get_weather"])

    def test_tools_for_a_remote_backend_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "runs elsewhere"):
            _agent(llm=LLMWithBackend(frontend=_TextLLM(), backend="backend"), tools=[get_weather])


class TestFirstTurn(unittest.IsolatedAsyncioTestCase):
    async def test_an_llm_first_turn_runs_the_llm_with_its_instruction(self):
        agent = _agent(first_turn=FirstTurn.llm("Greet the user."))
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent._on_client_connected(agent._transport, None)
        self.assertEqual(
            agent._context.get_messages()[-1], {"role": "developer", "content": "Greet the user."}
        )
        self.assertIsInstance(queue_frame.await_args.args[0], LLMRunFrame)

    async def test_a_greeting_speaks_its_text(self):
        agent = _agent(first_turn=FirstTurn.greeting("Hi, how can I help?"))
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent._on_client_connected(agent._transport, None)
        frame = queue_frame.await_args.args[0]
        self.assertIsInstance(frame, TTSSpeakFrame)
        self.assertEqual(frame.text, "Hi, how can I help?")

    async def test_the_user_speaks_first_without_one(self):
        agent = _agent()
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent._on_client_connected(agent._transport, None)
        queue_frame.assert_not_awaited()


class TestIdleAndVoicemail(unittest.IsolatedAsyncioTestCase):
    async def test_idle_speaks_the_message_and_fires_on_user_idle(self):
        agent = _agent(features=Features(idle=Idle(after_secs=20, message="Still there?")))
        calls = _record(agent, "on_user_idle")
        aggregator = _user(agent)
        self.assertEqual(aggregator._params.user_idle_timeout, 20)
        with patch.object(aggregator, "push_frame", new=AsyncMock()) as push_frame:
            await aggregator._call_event_handler("on_user_turn_idle")
            await _settle()
        self.assertEqual(push_frame.await_args.args[0].text, "Still there?")
        self.assertEqual(calls, [()])

    def test_voicemail_adds_the_detector_and_its_gate(self):
        agent = _agent(
            features=Features(
                voicemail=Voicemail(message="Call us back.", classifier=_Classifier())
            )
        )
        processors = _pipeline(agent)
        detector = agent._responder._voicemail
        self.assertIsInstance(detector, VoicemailDetector)
        self.assertEqual(processors.index(detector.detector()), 2)
        self.assertEqual(processors.index(detector.gate()), processors.index(_user(agent)) + 3)

    async def test_voicemail_holds_the_first_turn_for_a_person(self):
        agent = _agent(
            first_turn=FirstTurn.greeting("Hi."),
            features=Features(
                voicemail=Voicemail(message="Call us back.", classifier=_Classifier())
            ),
        )
        calls = _record(agent, "on_conversation_detected")
        detector = agent._responder._voicemail
        with patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame:
            await agent._on_client_connected(agent._transport, None)
            queue_frame.assert_not_awaited()
            await detector._call_event_handler("on_conversation_detected")
            await _settle()
        self.assertIsInstance(queue_frame.await_args.args[0], TTSSpeakFrame)
        self.assertEqual(calls, [()])

    async def test_voicemail_leaves_the_message_and_ends(self):
        agent = _agent(
            features=Features(
                voicemail=Voicemail(message="Call us back.", classifier=_Classifier())
            )
        )
        calls = _record(agent, "on_voicemail_detected")
        detector = agent._responder._voicemail
        with patch.object(detector, "push_frame", new=AsyncMock()) as push_frame:
            await detector._call_event_handler("on_voicemail_detected")
            await _settle()
        frames = [call.args[0] for call in push_frame.await_args_list]
        self.assertEqual(frames[0].text, "Call us back.")
        self.assertIsInstance(frames[1], EndWorkerFrame)
        self.assertEqual(calls, [()])


class TestRecording(unittest.IsolatedAsyncioTestCase):
    def test_a_recorder_goes_after_the_output(self):
        agent = _agent(features=Features(recording=Recording()))
        processors = _pipeline(agent)
        recorder = processors[-2]
        self.assertIsInstance(recorder, AudioBufferProcessor)
        self.assertEqual(
            processors.index(recorder), processors.index(agent._transport.output()) + 1
        )

    def test_no_recorder_without_the_feature(self):
        agent = _agent()
        self.assertFalse(any(isinstance(p, AudioBufferProcessor) for p in _pipeline(agent)))

    async def test_fires_on_recording_and_saves_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            agent = _agent(features=Features(recording=Recording(save_to=folder)))
            calls = _record(agent, "on_recording")
            await agent._recorder._call_event_handler("on_audio_data", b"\x00\x01" * 160, 16000, 1)
            await _settle()
            await asyncio.sleep(0.05)
            self.assertEqual(calls, [(b"\x00\x01" * 160, 16000, 1)])
            self.assertEqual(os.listdir(folder), [f"{agent._call}.wav"])


class TestTranscript(unittest.IsolatedAsyncioTestCase):
    async def _turns(self, agent):
        await _user(agent)._call_event_handler(
            "on_user_turn_stopped", None, UserTurnStoppedMessage(content="Hi", timestamp="t1")
        )
        await _settle()
        await _assistant(agent)._call_event_handler(
            "on_assistant_turn_stopped",
            AssistantTurnStoppedMessage(content="Hello!", interrupted=True, timestamp="t2"),
        )
        await _settle()
        await asyncio.sleep(0.05)

    async def test_fires_on_transcript_with_who_said_each_line(self):
        agent = _agent(features=Features(transcript=Transcript()))
        calls = _record(agent, "on_transcript")
        await self._turns(agent)
        self.assertEqual(
            [args[0] for args in calls],
            [
                TranscriptMessage("user", "Hi", "t1"),
                TranscriptMessage("assistant", "Hello!", "t2", interrupted=True),
            ],
        )

    async def test_saves_the_transcript(self):
        with tempfile.TemporaryDirectory() as folder:
            agent = _agent(features=Features(transcript=Transcript(save_to=folder)))
            await self._turns(agent)
            with open(os.path.join(folder, f"{agent._call}.txt")) as f:
                self.assertEqual(f.read(), "t1 user: Hi\nt2 assistant: Hello!\n")

    async def test_no_transcript_without_the_feature(self):
        agent = _agent()
        calls = _record(agent, "on_transcript")
        await self._turns(agent)
        self.assertEqual(calls, [])


class TestEndCall(unittest.IsolatedAsyncioTestCase):
    def _handler(self, agent):
        schema = next(s for s in agent._context.tools.standard_tools if s.name == "end_call")
        return schema.handler

    async def _call(self, handler):
        llm = AsyncMock()
        result_callback = AsyncMock()
        params = type("Params", (), {"llm": llm, "result_callback": result_callback})()
        await handler(params)
        return [call.args[0] for call in llm.push_frame.await_args_list], result_callback

    async def test_ends_after_the_llms_own_goodbye(self):
        agent = _agent(features=Features(end_call=EndCall()))
        frames, result_callback = await self._call(self._handler(agent))
        self.assertEqual(len(frames), 1)
        self.assertIsInstance(frames[0], EndWorkerFrame)
        self.assertFalse(result_callback.await_args.kwargs["properties"].run_llm)

    async def test_speaks_its_message_before_ending(self):
        agent = _agent(features=Features(end_call=EndCall(message="Goodbye!")))
        frames, _ = await self._call(self._handler(agent))
        self.assertEqual(frames[0].text, "Goodbye!")
        self.assertIsInstance(frames[1], EndWorkerFrame)

    def test_brings_no_wait_reassurance(self):
        llm = _TextLLM()
        _agent(llm=llm, features=Features(end_call=EndCall()))
        self.assertIsNone(llm.get_extension(WaitReassuranceLLMExtension))

    def test_stays_on_the_frontend_with_a_backend(self):
        backend = BackendLLMWorker(llm=_TextLLM(), context=LLMContext())
        agent = _agent(
            llm=LLMWithBackend(frontend=_TextLLM(), backend=backend),
            features=Features(end_call=EndCall()),
        )
        self.assertIn("end_call", _tool_names(agent._context))


class TestEvents(unittest.IsolatedAsyncioTestCase):
    async def test_client_connected_and_disconnected(self):
        agent = _agent()
        connected = _record(agent, "on_client_connected")
        disconnected = _record(agent, "on_client_disconnected")
        await agent._on_client_connected(agent._transport, "client")
        with patch.object(agent, "cancel", new=AsyncMock()) as cancel:
            await agent._on_client_disconnected(agent._transport, "client")
        await _settle()
        self.assertEqual(connected, [("client",)])
        self.assertEqual(disconnected, [("client",)])
        cancel.assert_awaited_once()

    async def test_user_and_bot_turns(self):
        agent = _agent()
        events = {
            name: _record(agent, name)
            for name in (
                "on_user_turn_started",
                "on_user_turn_stopped",
                "on_bot_turn_started",
                "on_bot_turn_stopped",
            )
        }
        user_message = UserTurnStoppedMessage(content="Hi", timestamp="t1")
        bot_message = AssistantTurnStoppedMessage(
            content="Hello", interrupted=False, timestamp="t2"
        )
        await _user(agent)._call_event_handler("on_user_turn_started", None)
        await _user(agent)._call_event_handler("on_user_turn_stopped", None, user_message)
        await _assistant(agent)._call_event_handler("on_assistant_turn_started")
        await _assistant(agent)._call_event_handler("on_assistant_turn_stopped", bot_message)
        await _settle()
        self.assertEqual(events["on_user_turn_started"], [()])
        self.assertEqual(events["on_user_turn_stopped"], [(user_message,)])
        self.assertEqual(events["on_bot_turn_started"], [()])
        self.assertEqual(events["on_bot_turn_stopped"], [(bot_message,)])

    async def test_function_calls(self):
        llm = _TextLLM()
        agent = _agent(llm=llm)
        calls = _record(agent, "on_function_calls_started")
        await llm._call_event_handler("on_function_calls_started", ["call"])
        await _settle()
        self.assertEqual(calls, [(["call"],)])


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


def _llm_agent(name: str) -> LLMWorker:
    return LLMWorker(name, llm=_TextLLM(), bridged=())


def _with_agents(**kwargs) -> VoiceAgent:
    kwargs.setdefault("agents", [_llm_agent("greeter"), _llm_agent("support")])
    kwargs.setdefault("services", CascadeServices(stt=IdentityFilter()))
    return _agent(**kwargs)


class TestAgents(unittest.IsolatedAsyncioTestCase):
    def test_a_bridge_takes_the_place_of_the_llm_and_tts(self):
        agent = _with_agents()
        processors = _pipeline(agent)
        self.assertIsInstance(processors[3], BusBridgeProcessor)
        self.assertEqual(len(processors), 6)

    def test_agents_run_alongside(self):
        self.assertEqual([w.name for w in _with_agents()._workers], ["greeter", "support"])

    def test_every_agent_gets_the_turn_completion_extension(self):
        for child in _with_agents()._responder.agents:
            self.assertIsNotNone(child.llm.get_extension(LLMTurnCompletionLLMExtension))

    def test_no_turn_completion_extension_without_the_filter(self):
        agent = _with_agents(turns=Turns(strategies=UserTurnStrategies()))
        for child in agent._responder.agents:
            self.assertIsNone(child.llm.get_extension(LLMTurnCompletionLLMExtension))

    async def test_starts_the_first_agent_with_an_llm_first_turn(self):
        agent = _with_agents(first_turn=FirstTurn.llm("Greet the user."))
        with patch.object(agent, "activate_worker", new=AsyncMock()) as activate:
            await agent._responder._on_worker_ready(
                agent, WorkerReadyData(worker_name="greeter", runner="r")
            )
            await agent._on_client_connected(agent._transport, None)
        self.assertEqual(activate.await_args.args[0], "greeter")
        self.assertEqual(
            activate.await_args.kwargs["args"].messages,
            [{"role": "developer", "content": "Greet the user."}],
        )

    async def test_a_greeting_goes_to_the_agent_started(self):
        agent = _with_agents(first_turn=FirstTurn.greeting("Hi."))
        with (
            patch.object(agent, "activate_worker", new=AsyncMock()) as activate,
            patch.object(agent, "queue_frame", new=AsyncMock()) as queue_frame,
        ):
            await agent._responder._on_worker_ready(
                agent, WorkerReadyData(worker_name="greeter", runner="r")
            )
            await agent._on_client_connected(agent._transport, None)
        self.assertIsNone(activate.await_args.kwargs["args"].messages)
        self.assertEqual(queue_frame.await_args.args[0].text, "Hi.")

    async def test_waits_for_the_start_agent_to_be_ready(self):
        agent = _with_agents(start_with="support")
        responder = agent._responder
        with patch.object(agent, "activate_worker", new=AsyncMock()) as activate:
            connect = asyncio.create_task(agent._on_client_connected(agent._transport, None))
            await asyncio.sleep(0.01)
            await responder._on_worker_ready(
                agent, WorkerReadyData(worker_name="greeter", runner="r")
            )
            await asyncio.sleep(0.01)
            activate.assert_not_awaited()
            await responder._on_worker_ready(
                agent, WorkerReadyData(worker_name="support", runner="r")
            )
            await connect
        self.assertEqual(activate.await_args.args[0], "support")

    async def test_reports_each_agent_activated(self):
        agents = [_llm_agent("greeter"), _llm_agent("support")]
        agent = _with_agents(agents=agents)
        calls = _record(agent, "on_agent_activated")
        await agents[1]._call_event_handler("on_activated", None)
        await _settle()
        self.assertEqual(calls, [("support",)])

    def test_needs_an_agent(self):
        with self.assertRaisesRegex(ValueError, "at least one agent"):
            _with_agents(agents=[])

    def test_takes_no_llm_or_tts_service(self):
        with self.assertRaisesRegex(ValueError, "services.stt only"):
            _with_agents(services=CascadeServices(stt=IdentityFilter(), llm=_TextLLM()))

    def test_takes_no_tools_or_system_instruction(self):
        with self.assertRaisesRegex(ValueError, "own tools"):
            _with_agents(tools=[get_weather])
        with self.assertRaisesRegex(ValueError, "own system instruction"):
            _with_agents(system_instruction="Be brief.")

    def test_takes_no_voicemail_or_end_call(self):
        with self.assertRaisesRegex(ValueError, "Voicemail"):
            _with_agents(
                features=Features(voicemail=Voicemail(message="Hi.", classifier=_Classifier()))
            )
        with self.assertRaisesRegex(ValueError, "end-call"):
            _with_agents(features=Features(end_call=EndCall()))

    def test_add_tool_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "own tools"):
            _with_agents().add_tool(get_weather)

    def test_an_agent_must_be_bridged(self):
        with self.assertRaisesRegex(ValueError, "bridged"):
            _with_agents(agents=[LLMWorker("greeter", llm=_TextLLM())])

    def test_start_with_must_be_an_agent(self):
        with self.assertRaisesRegex(ValueError, "start_with"):
            _with_agents(start_with="sales")

    def test_recording_and_transcript_work_with_agents(self):
        agent = _with_agents(features=Features(recording=Recording(), transcript=Transcript()))
        self.assertIsInstance(_pipeline(agent)[-2], AudioBufferProcessor)


if __name__ == "__main__":
    unittest.main()
