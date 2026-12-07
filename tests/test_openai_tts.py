#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for OpenAI Speech model retirement warnings."""

import io
from collections.abc import Iterator

import pytest
from loguru import logger

from pipecat.frames.frames import TTSUpdateSettingsFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.tts import OpenAITTSService


@pytest.fixture
def warning_log(monkeypatch) -> Iterator[io.StringIO]:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    sink = io.StringIO()
    handler = logger.add(sink, level="WARNING", format="{message}")
    yield sink
    logger.remove(handler)


@pytest.mark.parametrize(
    "model",
    [None, "tts-1", "tts-1-hd", "gpt-4o-mini-tts-2025-03-20", "gpt-4o-mini-tts-2025-12-15"],
)
def test_warns_when_using_a_retiring_speech_model(model, warning_log):
    settings = OpenAITTSService.Settings(model=model) if model is not None else None
    OpenAITTSService(api_key="test-key", settings=settings)

    message = warning_log.getvalue()
    assert (model or "gpt-4o-mini-tts") in message
    assert "January 6, 2027" in message
    assert "Realtime API" in message


def test_warns_on_openai_regional_endpoint(warning_log):
    OpenAITTSService(api_key="test-key", base_url="https://eu.api.openai.com/v1")

    assert "January 6, 2027" in warning_log.getvalue()


@pytest.mark.parametrize("use_env", [False, True])
def test_compatible_endpoint_has_its_own_model_lifecycle(use_env, monkeypatch, warning_log):
    base_url = "https://speech.example.com/v1"
    if use_env:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    OpenAITTSService(api_key="test-key", base_url=None if use_env else base_url)

    assert "January 6, 2027" not in warning_log.getvalue()


@pytest.mark.asyncio
async def test_warns_only_when_a_settings_update_selects_a_retiring_model(warning_log):
    service = OpenAITTSService(
        api_key="test-key", settings=OpenAITTSService.Settings(model="gpt-4o-mini-tts-custom")
    )
    assert "January 6, 2027" not in warning_log.getvalue()

    model_update = TTSUpdateSettingsFrame(delta=OpenAITTSService.Settings(model="tts-1"))
    await service.process_frame(model_update, FrameDirection.DOWNSTREAM)
    assert "tts-1" in warning_log.getvalue()
    assert warning_log.getvalue().count("January 6, 2027") == 1

    for delta in (OpenAITTSService.Settings(voice="ash"), OpenAITTSService.Settings(model="tts-1")):
        await service.process_frame(TTSUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM)

    assert warning_log.getvalue().count("January 6, 2027") == 1
