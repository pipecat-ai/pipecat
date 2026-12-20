#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that LLM services end TTFB at the model's first output.

TTFB is comparable across services only when they all stop it on the same thing:
the first output the model produces, rather than an earlier event that merely
acknowledges the request. These tests pin that boundary for the services whose
streams open with such an event.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from google.genai.types import (
    Candidate,
    Content,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    Part,
)

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.tests.utils import run_test


async def _stop_index(service, stream_call: AsyncMock, chunks) -> int | None:
    """Have `stream_call` stream canned chunks and report which one ended TTFB.

    Returns:
        Index of the chunk being processed when TTFB stopped, or None if it
        never stopped.
    """
    state = {"index": -1, "stopped_at": None}

    async def fake_stop_ttfb(**kwargs):
        if state["stopped_at"] is None:
            state["stopped_at"] = state["index"]

    async def generator():
        for index, chunk in enumerate(chunks):
            state["index"] = index
            yield chunk

    stream_call.return_value = generator()
    service.stop_ttfb_metrics = fake_stop_ttfb
    await run_test(service, frames_to_send=[LLMContextFrame(LLMContext())])

    return state["stopped_at"]


# -- Google -----------------------------------------------------------------


def _google_service() -> tuple[GoogleLLMService, AsyncMock]:
    """A GoogleLLMService and the client it streams from."""
    client = AsyncMock()
    with patch("google.genai.Client", return_value=client):
        service = GoogleLLMService(api_key="test-key")
    return service, client


def _google_usage_chunk() -> GenerateContentResponse:
    """A chunk carrying only usage metadata, with no candidates."""
    return GenerateContentResponse(
        candidates=None,
        usage_metadata=GenerateContentResponseUsageMetadata(prompt_token_count=10),
    )


def _google_text_chunk(text: str) -> GenerateContentResponse:
    """A chunk carrying model output."""
    return GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[Part(text=text)]))]
    )


@pytest.mark.asyncio
async def test_google_usage_only_chunk_does_not_stop_ttfb():
    service, client = _google_service()
    stopped_at = await _stop_index(
        service,
        client.aio.models.generate_content_stream,
        [_google_usage_chunk(), _google_text_chunk("Hello")],
    )
    assert stopped_at == 1


@pytest.mark.asyncio
async def test_google_stops_ttfb_on_first_output_chunk():
    service, client = _google_service()
    stopped_at = await _stop_index(
        service,
        client.aio.models.generate_content_stream,
        [_google_text_chunk("Hello")],
    )
    assert stopped_at == 0


# -- Anthropic --------------------------------------------------------------


def _anthropic_service() -> tuple[AnthropicLLMService, AsyncMock]:
    """An AnthropicLLMService and the client it streams from."""
    client = AsyncMock()
    return AnthropicLLMService(api_key="test-key", client=client), client


def _message_start() -> SimpleNamespace:
    """The event opening an Anthropic stream, which carries no model output."""
    return SimpleNamespace(type="message_start", message=SimpleNamespace(usage=None))


def _content_block_start(block_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="content_block_start", content_block=SimpleNamespace(type=block_type)
    )


def _text_delta(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text=text))


def _thinking_delta(thinking: str) -> SimpleNamespace:
    return SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(thinking=thinking))


@pytest.mark.asyncio
async def test_anthropic_message_start_does_not_stop_ttfb():
    service, client = _anthropic_service()
    stopped_at = await _stop_index(
        service,
        client.beta.messages.create,
        [_message_start(), _content_block_start("text"), _text_delta("Hello")],
    )
    assert stopped_at == 1


@pytest.mark.asyncio
async def test_anthropic_stops_ttfb_on_thinking_before_any_answer_text():
    """Reasoning is output, so it ends TTFB just as answer text would."""
    service, client = _anthropic_service()
    stopped_at = await _stop_index(
        service,
        client.beta.messages.create,
        [
            _message_start(),
            _content_block_start("thinking"),
            _thinking_delta("Considering..."),
            _content_block_start("text"),
            _text_delta("Hello"),
        ],
    )
    assert stopped_at == 1
