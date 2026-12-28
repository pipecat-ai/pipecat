#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for SambaNova LLM service."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import InterruptionFrame, LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.sambanova.llm import SambaNovaLLMService
from pipecat.tests.utils import SleepFrame, run_test


class HangingStream:
    """A chunk stream that sends one chunk and then waits forever, recording whether it's closed."""

    def __init__(self):
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.closed = True
        return False

    async def __aiter__(self):
        delta = SimpleNamespace(content="Hi", tool_calls=None, audio=None)
        yield SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta)])
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_sambanova_llm_stream_closed_on_interruption():
    """An interruption closes the stream, so the pipeline doesn't leak its socket.

    See issue #3639.
    """
    service = SambaNovaLLMService(
        api_key="test-key", settings=SambaNovaLLMService.Settings(model="test-model")
    )
    stream = HangingStream()
    service.get_chat_completions = AsyncMock(return_value=stream)
    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

    down, _ = await run_test(
        service,
        frames_to_send=[LLMContextFrame(context), SleepFrame(sleep=0.2), InterruptionFrame()],
    )

    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Hi"]
    assert stream.closed, "Stream should be closed when the response is interrupted"
