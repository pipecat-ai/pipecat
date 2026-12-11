#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the user aggregator's default VAD analyzer."""

import unittest

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import STTMetadataFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.tests.utils import run_test
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies, UserTurnStrategies


class TestDefaultVAD(unittest.IsolatedAsyncioTestCase):
    def test_default_strategies_require_vad(self):
        self.assertTrue(UserTurnStrategies().requires_vad)

    def test_external_strategies_do_not_require_vad(self):
        self.assertFalse(ExternalUserTurnStrategies().requires_vad)

    async def test_silero_used_when_no_analyzer_given(self):
        aggregator = LLMUserAggregator(LLMContext())
        await run_test(Pipeline([aggregator]), frames_to_send=[])
        self.assertIsNotNone(aggregator._vad_controller)
        self.assertIsInstance(aggregator._vad_controller._vad_analyzer, SileroVADAnalyzer)

    async def test_no_default_vad_at_a_sample_rate_silero_does_not_support(self):
        aggregator = LLMUserAggregator(LLMContext())
        await run_test(
            Pipeline([aggregator]),
            frames_to_send=[],
            pipeline_params=PipelineParams(audio_in_sample_rate=24000),
        )
        self.assertIsNone(aggregator._vad_controller)

    def test_users_analyzer_kept(self):
        analyzer = SileroVADAnalyzer(params=VADParams(stop_secs=0.5))
        aggregator = LLMUserAggregator(
            LLMContext(), params=LLMUserAggregatorParams(vad_analyzer=analyzer)
        )
        self.assertIs(aggregator._vad_controller._vad_analyzer, analyzer)

    async def test_no_default_vad_for_strategies_without_vad(self):
        aggregator = LLMUserAggregator(
            LLMContext(),
            params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )
        await run_test(Pipeline([aggregator]), frames_to_send=[])
        self.assertIsNone(aggregator._vad_controller)

    async def test_default_vad_stops_when_service_recommends_external_turns(self):
        aggregator = LLMUserAggregator(LLMContext())
        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=ExternalUserTurnStrategies(),
        )
        await run_test(Pipeline([aggregator]), frames_to_send=[frame])
        self.assertFalse(aggregator._vad_active)

    async def test_default_vad_stops_when_a_vad_processor_runs_upstream(self):
        vad_processor = VADProcessor(vad_analyzer=SileroVADAnalyzer())
        aggregator = LLMUserAggregator(LLMContext())
        # The recommended strategies need VAD, which the VADProcessor provides.
        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=UserTurnStrategies(),
        )
        await run_test(Pipeline([vad_processor, aggregator]), frames_to_send=[frame])
        self.assertFalse(aggregator._vad_active)

    async def test_users_vad_keeps_running_when_service_recommends_external_turns(self):
        aggregator = LLMUserAggregator(
            LLMContext(), params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
        )
        frame = STTMetadataFrame(
            service_name="some-stt",
            ttfs_p99_latency=0.0,
            user_turn_strategies=ExternalUserTurnStrategies(),
        )
        await run_test(Pipeline([aggregator]), frames_to_send=[frame])
        self.assertTrue(aggregator._vad_active)


if __name__ == "__main__":
    unittest.main()
