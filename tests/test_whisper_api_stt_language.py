#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the language sent by the OpenAI and Groq transcription services."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from openai.types.audio import Transcription

from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.transcriptions.language import Language


class FakeOpenAIClient:
    """Stands in for ``AsyncOpenAI``: records each transcription request."""

    def __init__(self):
        self.requests: list[dict] = []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return Transcription(text="hello world")


@pytest.fixture
def openai_client():
    client = FakeOpenAIClient()
    with patch("pipecat.services.whisper.base_stt.AsyncOpenAI", lambda **kwargs: client):
        yield client


def _make(service_cls, language):
    settings = service_cls.Settings(language=language)
    return service_cls(api_key="test-key", settings=settings)


async def _transcribe(service):
    return [f async for f in service.run_stt(b"\x01\x02") if isinstance(f, TranscriptionFrame)]


@pytest.mark.parametrize("service_cls", [OpenAISTTService, GroqSTTService])
@pytest.mark.asyncio
async def test_no_language_lets_the_api_detect_it(openai_client, service_cls):
    service = _make(service_cls, None)

    frames = await _transcribe(service)

    assert [f.text for f in frames] == ["hello world"]
    [request] = openai_client.requests
    assert "language" not in request


@pytest.mark.parametrize("service_cls", [OpenAISTTService, GroqSTTService])
@pytest.mark.asyncio
async def test_language_is_sent_when_set(openai_client, service_cls):
    service = _make(service_cls, Language.FR)

    await _transcribe(service)

    [request] = openai_client.requests
    assert request["language"] == "fr"
