#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the language carried by transcription frames from Whisper API services."""

from types import SimpleNamespace

import pytest

from pipecat.frames.frames import TranscriptionFrame
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.transcriptions.language import Language


class _FakeTranscriptions:
    async def create(self, **kwargs):
        return SimpleNamespace(text="Bonjour")


class _FakeClient:
    audio = SimpleNamespace(transcriptions=_FakeTranscriptions())


async def _transcribe(monkeypatch, language):
    monkeypatch.setattr(
        "pipecat.services.whisper.base_stt.AsyncOpenAI", lambda **kwargs: _FakeClient()
    )
    service = OpenAISTTService(api_key="key", settings=OpenAISTTService.Settings(language=language))
    frames = [frame async for frame in service.run_stt(b"\x00\x00" * 160)]
    return [frame for frame in frames if isinstance(frame, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_transcription_frame_carries_the_configured_language(monkeypatch):
    frames = await _transcribe(monkeypatch, Language.FR)

    assert [frame.language for frame in frames] == [Language.FR]
