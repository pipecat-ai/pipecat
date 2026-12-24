#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for tool calls streamed by OpenAI-compatible LLM services."""

from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall

from pipecat.frames.frames import LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.sambanova.llm import SambaNovaLLMService


def _chunk(tool_calls=None, content=None):
    delta = {"tool_calls": tool_calls} if tool_calls is not None else {"content": content}
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
    )


def _unindexed_chunk(tool_calls):
    """A chunk whose tool calls carry no index, as SambaNova sends them.

    The openai SDK builds streamed objects without validation, so a missing
    index reaches the service as None even though the field is typed int.
    """
    chunk = _chunk([{**tc, "index": 0} for tc in tool_calls])
    chunk.choices[0].delta.tool_calls = [
        ChoiceDeltaToolCall.model_construct(**{**tc.__dict__, "index": None})
        for tc in chunk.choices[0].delta.tool_calls
    ]
    return chunk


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


async def _process(service_class, chunks):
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
    service.push_frame = AsyncMock()

    await service._process_context(LLMContext(messages=[{"role": "user", "content": "Hi"}]))
    return service


async def _run(service_class, chunks):
    service = await _process(service_class, chunks)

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


BOTH = pytest.mark.parametrize("service_class", [OpenAILLMService, SambaNovaLLMService])
WEATHER_AND_TIME = [
    ("call_a", "get_weather", {"city": "Paris"}),
    ("call_b", "get_time", {"tz": "CET"}),
]


@pytest.mark.asyncio
@BOTH
async def test_parallel_tool_calls_started_together_args_interleaved(service_class):
    """Two calls start in one chunk and their argument fragments arrive interleaved later."""
    chunks = [
        _chunk(
            [
                _call(0, "call_a", "get_weather", '{"city": '),
                _call(1, "call_b", "get_time", '{"tz": '),
            ]
        ),
        _chunk(
            [
                {"index": 0, "function": {"arguments": '"Paris"}'}},
                {"index": 1, "function": {"arguments": '"CET"}'}},
            ]
        ),
    ]

    assert await _run(service_class, chunks) == WEATHER_AND_TIME


@pytest.mark.asyncio
@BOTH
async def test_tail_of_one_call_and_start_of_next_in_one_chunk(service_class):
    chunks = [
        _chunk([_call(0, "call_a", "get_weather", '{"city": ')]),
        _chunk(
            [
                {"index": 0, "function": {"arguments": '"Paris"}'}},
                _call(1, "call_b", "get_time", '{"tz": '),
            ]
        ),
        _chunk([{"index": 1, "function": {"arguments": '"CET"}'}}]),
    ]

    assert await _run(service_class, chunks) == WEATHER_AND_TIME


@pytest.mark.asyncio
@BOTH
async def test_first_call_resumes_after_second_call_in_same_delta(service_class):
    """A fragmented first call and a complete second call share a delta; the first finishes later."""
    chunks = [
        _chunk(
            [
                _call(0, "call_a", "get_weather", '{"city": '),
                _call(1, "call_b", "get_time", '{"tz": "CET"}'),
            ]
        ),
        _chunk([{"index": 0, "function": {"arguments": '"Paris"}'}}]),
    ]

    assert await _run(service_class, chunks) == WEATHER_AND_TIME


@pytest.mark.asyncio
@BOTH
@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(
            [
                _chunk([_call(0, "call_a", "get_weather", '{"city": "Paris"}')]),
                _chunk([_call(0, "call_b", "get_time", '{"tz": "CET"}')]),
            ],
            id="one_call_per_chunk",
        ),
        pytest.param(
            [
                _chunk(
                    [
                        _call(0, "call_a", "get_weather", '{"city": "Paris"}'),
                        _call(0, "call_b", "get_time", '{"tz": "CET"}'),
                    ]
                )
            ],
            id="both_calls_in_one_chunk",
        ),
        pytest.param(
            [
                _chunk([_call(0, "call_a", "get_weather", '{"city": ')]),
                _chunk([{"index": 0, "function": {"arguments": '"Paris"}'}}]),
                _chunk([_call(0, "call_b", "get_time", '{"tz": "CET"}')]),
            ],
            id="fragmented_first_call",
        ),
    ],
)
async def test_calls_reusing_index_zero_with_distinct_ids(service_class, chunks):
    """Gemini's OpenAI-compatible API reuses index 0 and tells calls apart by id."""
    assert await _run(service_class, chunks) == WEATHER_AND_TIME


@pytest.mark.asyncio
@pytest.mark.parametrize("one_chunk", [True, False], ids=["one_chunk", "chunk_per_call"])
async def test_sambanova_calls_without_index(one_chunk):
    """SambaNova sends no index; each entry is a whole call."""
    calls = [
        _call(0, "call_a", "get_weather", '{"city": "Paris"}'),
        _call(0, "call_b", "get_time", '{"tz": "CET"}'),
    ]
    chunks = [_unindexed_chunk(calls)] if one_chunk else [_unindexed_chunk([c]) for c in calls]

    assert await _run(SambaNovaLLMService, chunks) == WEATHER_AND_TIME


@pytest.mark.asyncio
@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "unindexed"])
async def test_sambanova_trailing_empty_call_does_not_drop_complete_call(indexed):
    """A trailing named call with empty arguments is skipped; the complete call before it runs."""
    calls = [
        _call(0, "call_a", "get_weather", '{"city": "Paris"}'),
        _call(1, "call_b", "get_time", ""),
    ]
    chunk = _chunk(calls) if indexed else _unindexed_chunk(calls)

    assert await _run(SambaNovaLLMService, [chunk]) == [WEATHER_AND_TIME[0]]


@pytest.mark.asyncio
async def test_sambanova_leading_empty_call_does_not_drop_next_call():
    chunks = [
        _chunk(
            [
                _call(0, "call_a", "get_weather", ""),
                _call(1, "call_b", "get_time", '{"tz": "CET"}'),
            ]
        )
    ]

    assert await _run(SambaNovaLLMService, chunks) == [WEATHER_AND_TIME[1]]


@pytest.mark.asyncio
async def test_openai_empty_arguments_become_empty_dict():
    chunks = [
        _chunk(
            [
                _call(0, "call_a", "get_weather", '{"city": "Paris"}'),
                _call(1, "call_b", "get_time", ""),
            ]
        )
    ]

    assert await _run(OpenAILLMService, chunks) == [
        WEATHER_AND_TIME[0],
        ("call_b", "get_time", {}),
    ]


@pytest.mark.asyncio
@BOTH
@pytest.mark.parametrize("bad_index", [0, 1])
async def test_unparseable_arguments_skip_only_that_call(service_class, bad_index):
    calls = [
        _call(0, "call_a", "get_weather", '{"city": "Paris"}'),
        _call(1, "call_b", "get_time", '{"tz": "CET"}'),
    ]
    calls[bad_index]["function"]["arguments"] = '{"broken": '

    good = [c for i, c in enumerate(WEATHER_AND_TIME) if i != bad_index]
    assert await _run(service_class, [_chunk(calls)]) == good


@pytest.mark.asyncio
@BOTH
async def test_text_only_response_pushes_text_and_runs_no_calls(service_class):
    service = await _process(service_class, [_chunk(content="Hello"), _chunk(content=" there")])

    service.run_function_calls.assert_not_awaited()
    texts = [
        c.args[0].text
        for c in service.push_frame.await_args_list
        if isinstance(c.args[0], LLMTextFrame)
    ]
    assert texts == ["Hello", " there"]
