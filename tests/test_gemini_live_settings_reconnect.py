#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Runtime settings updates reconnect Gemini Live at a safe point."""

import pytest

from pipecat.frames.frames import LLMUpdateSettingsFrame
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from tests.gemini_live_helpers import FakeLiveAPI, LivePipeline


def _service(live: FakeLiveAPI, **settings) -> GeminiLiveLLMService:
    return live.service(settings=GeminiLiveLLMService.Settings(**settings))


@pytest.mark.asyncio
async def test_settings_update_reconnects_an_idle_session():
    """An idle service reconnects at once and connects with the new settings."""
    live = FakeLiveAPI()
    pipeline = LivePipeline(_service(live, temperature=0.1))

    async with pipeline.running():
        await live.connected()
        await pipeline.send(
            LLMUpdateSettingsFrame(delta=GeminiLiveLLMService.Settings(temperature=0.7))
        )
        await live.connected(attempts=2)

    assert [config.generation_config.temperature for config in live.configs] == [0.1, 0.7]


@pytest.mark.asyncio
async def test_settings_update_waits_for_the_reply_to_finish():
    """A settings update during a reply reconnects after the reply ends."""
    live = FakeLiveAPI()
    service = _service(live, temperature=0.1)
    pipeline = LivePipeline(service)

    async with pipeline.running():
        await live.connected()
        service._bot_is_responding = True
        await pipeline.send(
            LLMUpdateSettingsFrame(delta=GeminiLiveLLMService.Settings(temperature=0.7))
        )
        assert live.attempts == 1
        assert service._settings_reconnect_pending

        await service._set_bot_is_responding(False)
        await live.connected(attempts=2)

    assert [config.generation_config.temperature for config in live.configs] == [0.1, 0.7]
    assert not service._settings_reconnect_pending


@pytest.mark.asyncio
async def test_settings_update_without_changes_does_not_reconnect():
    """An empty delta leaves the active connection alone."""
    live = FakeLiveAPI()
    pipeline = LivePipeline(_service(live, temperature=0.1))

    async with pipeline.running():
        await live.connected()
        await pipeline.send(LLMUpdateSettingsFrame(delta=GeminiLiveLLMService.Settings()))
        assert live.attempts == 1
