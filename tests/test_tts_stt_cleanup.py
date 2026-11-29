#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for TTS/STT SDK client teardown."""

import pytest

from pipecat.services.groq.tts import GroqTTSService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.services.whisper.base_stt import BaseWhisperSTTService


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service",
    [
        OpenAITTSService(api_key="test-key"),
        GroqTTSService(api_key="test-key"),
        BaseWhisperSTTService(
            api_key="test-key", settings=BaseWhisperSTTService.Settings(model="whisper-1")
        ),
    ],
)
async def test_cleanup_closes_tts_stt_client(service):
    """Teardown closes the SDK client, including on repeated cleanup."""
    client = service._client
    try:
        assert not client.is_closed()
        await service.cleanup()
        assert client.is_closed()
        await service.cleanup()
        assert client.is_closed()
    finally:
        await client.close()
