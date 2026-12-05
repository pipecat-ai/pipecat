#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for activity_handling setting in GeminiLiveLLMService."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai.types import ActivityHandling, TurnCoverage

from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService, GeminiVADParams
from pipecat.services.google.gemini_live.vertex.llm import GeminiLiveVertexLLMService


async def _capture_connect_config(service: GeminiLiveLLMService):
    captured = {}

    async def fake_handler(config):
        captured["config"] = config

    service._connection_task_handler = fake_handler
    service.create_task = MagicMock(side_effect=lambda coro: coro)

    await service._connect()
    # Execute the coroutine passed to create_task so fake_handler runs
    coro = service.create_task.call_args[0][0]
    await coro
    return captured["config"]


@pytest.mark.asyncio
async def test_activity_handling_sets_realtime_input_config():
    service = GeminiLiveLLMService(
        api_key="test-key",
        settings=GeminiLiveLLMService.Settings(
            activity_handling=ActivityHandling.NO_INTERRUPTION,
        ),
    )

    config = await _capture_connect_config(service)
    assert config.realtime_input_config is not None
    assert config.realtime_input_config.activity_handling == ActivityHandling.NO_INTERRUPTION


@pytest.mark.asyncio
async def test_activity_handling_combines_with_vad_and_turn_coverage():
    service = GeminiLiveLLMService(
        api_key="test-key",
        settings=GeminiLiveLLMService.Settings(
            vad=GeminiVADParams(silence_duration_ms=500),
            turn_coverage=TurnCoverage.TURN_INCLUDES_ALL_INPUT,
            activity_handling=ActivityHandling.NO_INTERRUPTION,
        ),
    )

    config = await _capture_connect_config(service)
    assert config.realtime_input_config is not None
    assert config.realtime_input_config.automatic_activity_detection is not None
    assert config.realtime_input_config.automatic_activity_detection.silence_duration_ms == 500
    assert config.realtime_input_config.turn_coverage == TurnCoverage.TURN_INCLUDES_ALL_INPUT
    assert config.realtime_input_config.activity_handling == ActivityHandling.NO_INTERRUPTION


@pytest.mark.asyncio
async def test_activity_handling_omitted_by_default():
    service = GeminiLiveLLMService(api_key="test-key")

    config = await _capture_connect_config(service)
    assert config.realtime_input_config is None


def test_vertex_settings_inherits_activity_handling():
    settings = GeminiLiveVertexLLMService.Settings(
        activity_handling=ActivityHandling.NO_INTERRUPTION,
    )
    assert settings.activity_handling == ActivityHandling.NO_INTERRUPTION
