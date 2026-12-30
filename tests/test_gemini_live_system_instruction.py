#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the system instruction GeminiLiveLLMService configures sessions with.

These tests fake the Live API connection and read the system instruction of
every connect from the config it recorded.
"""

from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import LLMContextFrame, LLMUpdateSettingsFrame
from pipecat.processors.aggregators.async_tool_messages import ASYNC_TOOL_INSTRUCTIONS
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from tests.gemini_live_helpers import FakeLiveAPI, LivePipeline, connection_dropped, wait_until


def _service(live: FakeLiveAPI, system_instruction: str) -> GeminiLiveLLMService:
    return live.service(
        settings=GeminiLiveLLMService.Settings(system_instruction=system_instruction)
    )


def _context_frame() -> LLMContextFrame:
    return LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Hello"}]))


async def _send_first_context(live: FakeLiveAPI, pipeline: LivePipeline):
    """Send the first context once connected, and wait for the session to be seeded with it."""
    await live.connected()
    await pipeline.send(_context_frame())
    await wait_until(
        lambda: any(session.client_contents() for session in live.sessions),
        "the session to be seeded with the context",
    )


def _system_instructions(live: FakeLiveAPI) -> list:
    return [config.system_instruction for config in live.configs]


@pytest.mark.asyncio
async def test_first_connect_sends_composed_instruction():
    """Async-tool guidance composed at setup reaches the model on the first connect."""
    live = FakeLiveAPI()
    service = _service(live, "base prompt")
    service.register_function("check_order", AsyncMock(), cancel_on_interruption=False)
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _send_first_context(live, pipeline)

    (first,) = _system_instructions(live)
    assert first.startswith("base prompt")
    assert ASYNC_TOOL_INSTRUCTIONS in first


@pytest.mark.asyncio
async def test_first_context_reconnects_with_instruction_composed_after_setup():
    """An instruction appended after setup reaches the model on the first context."""
    live = FakeLiveAPI()
    service = _service(live, "base prompt")
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await live.connected()
        service.append_system_instruction("more guidance")
        await _send_first_context(live, pipeline)

    first, reconnect = _system_instructions(live)
    assert first == "base prompt"
    assert reconnect.startswith("base prompt")
    assert "more guidance" in reconnect


@pytest.mark.asyncio
async def test_first_context_keeps_session_when_instruction_unchanged():
    """Without composed additions the first context does not reconnect."""
    live = FakeLiveAPI()
    pipeline = LivePipeline(_service(live, "base prompt"))
    async with pipeline.running():
        await _send_first_context(live, pipeline)

    assert _system_instructions(live) == ["base prompt"]


@pytest.mark.asyncio
async def test_reconnect_sends_current_instruction():
    """A runtime system_instruction update reconnects with the new value."""
    live = FakeLiveAPI()
    pipeline = LivePipeline(_service(live, "first"))
    async with pipeline.running():
        await _send_first_context(live, pipeline)
        await pipeline.send(
            LLMUpdateSettingsFrame(delta=GeminiLiveLLMService.Settings(system_instruction="second"))
        )
        await live.connected(attempts=2)
        live.session.deliver(connection_dropped())
        await live.connected(attempts=3)

    assert _system_instructions(live) == ["first", "second", "second"]
