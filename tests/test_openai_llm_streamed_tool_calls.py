#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for tool calls streamed by OpenAI-compatible LLM services."""

from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat import ChatCompletionChunk

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.sambanova.llm import SambaNovaLLMService


def _chunk(tool_calls):
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": None}],
        }
    )


def _call(index, call_id, name, arguments):
    return {
        "index": index,
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class _Stream:
    def __init__(self, chunks):
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def close(self):
        pass


async def _run(service_class, chunks):
    with patch.object(service_class, "create_client"):
        service = service_class(
            api_key="test-key", settings=service_class.Settings(model="test-model")
        )
    service._client = AsyncMock()
    service.get_chat_completions = AsyncMock(return_value=_Stream(chunks))
    service.start_ttfb_metrics = AsyncMock()
    service.stop_ttfb_metrics = AsyncMock()
    service.stop_ttfat_metrics = AsyncMock()
    service.start_llm_usage_metrics = AsyncMock()
    service.run_function_calls = AsyncMock()

    await service._process_context(LLMContext(messages=[{"role": "user", "content": "Hi"}]))

    service.run_function_calls.assert_awaited_once()
    calls = service.run_function_calls.await_args.args[0]
    return [(c.tool_call_id, c.function_name, c.arguments) for c in calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [OpenAILLMService, SambaNovaLLMService])
async def test_parallel_tool_calls_in_one_chunk(service_class):
    """Several complete tool calls in one delta (as Ollama sends them) all run."""
    chunks = [
        _chunk(
            [
                _call(0, "call_a", "get_weather", '{"city": "Paris"}'),
                _call(1, "call_b", "get_time", '{"tz": "CET"}'),
            ]
        )
    ]

    calls = await _run(service_class, chunks)

    assert calls == [
        ("call_a", "get_weather", {"city": "Paris"}),
        ("call_b", "get_time", {"tz": "CET"}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [OpenAILLMService, SambaNovaLLMService])
async def test_parallel_tool_calls_streamed_one_per_chunk(service_class):
    """Tool calls whose arguments arrive in fragments, one call after another."""
    chunks = [
        _chunk([_call(0, "call_a", "get_weather", "")]),
        _chunk([{"index": 0, "function": {"arguments": '{"city": '}}]),
        _chunk([{"index": 0, "function": {"arguments": '"Paris"}'}}]),
        _chunk([_call(1, "call_b", "get_time", "")]),
        _chunk([{"index": 1, "function": {"arguments": '{"tz": "CET"}'}}]),
    ]

    calls = await _run(service_class, chunks)

    assert calls == [
        ("call_a", "get_weather", {"city": "Paris"}),
        ("call_b", "get_time", {"tz": "CET"}),
    ]
