#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for TTS/STT SDK client teardown."""

import pytest
from openai import DefaultAsyncHttpxClient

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
    assert not client.is_closed()
    await service.cleanup()
    assert client.is_closed()
    await service.cleanup()
    assert client.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("service_type", [OpenAITTSService, BaseWhisperSTTService])
async def test_cleanup_does_not_close_shared_http_client(service_type):
    """Closing a service must not invalidate a caller-owned shared transport."""
    async with DefaultAsyncHttpxClient() as http_client:
        kwargs = {"api_key": "test-key", "http_client": http_client}
        if service_type is BaseWhisperSTTService:
            kwargs["settings"] = BaseWhisperSTTService.Settings(model="whisper-1")
        first = service_type(**kwargs)
        second = service_type(**kwargs)
        await first.cleanup()
        assert not http_client.is_closed
        assert not second._client.is_closed()
        await second.cleanup()
        assert not http_client.is_closed
