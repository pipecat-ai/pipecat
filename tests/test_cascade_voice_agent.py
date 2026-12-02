#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for CascadeVoiceAgent: the pipeline it builds and the defaults it chooses."""

import unittest
from unittest.mock import AsyncMock, patch

from pipecat.agents import CascadeVoiceAgent, VoiceAgentProfile
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import FilterControlFrame, LLMServiceMetadataFrame, STTMetadataFrame
from pipecat.pipeline.llm_with_backend import LLMWithBackend
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import ProcessorUnusablePolicy
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.services.llm_service import LLMService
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
            await agent._on_client_disconnected(agent.transport, None)
        cancel.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
