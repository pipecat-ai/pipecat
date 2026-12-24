#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the token usage reported by GoogleLLMService."""

import pytest
from google.genai.types import (
    Candidate,
    Content,
    GenerateContentResponse,
    GenerateContentResponseUsageMetadata,
    Part,
)

from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import LLMUsageMetricsData
from tests.google_llm_helpers import FakeGenaiModels, chunks, google_llm_service, run_context


async def _reported_usage(*responses):
    """Stream canned chunks through the service and return the usage it reported."""
    service = google_llm_service(FakeGenaiModels(chunks(*responses)))

    frames, _ = await run_context(service, usage_metrics=True)

    usage = [
        data.value
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]
    assert len(usage) == 1
    return usage[0]


@pytest.mark.asyncio
async def test_thinking_tokens_are_counted_as_completion_tokens():
    """Gemini counts thoughts apart from the candidates, and both are generated output."""
    usage = await _reported_usage(
        GenerateContentResponse(
            candidates=[Candidate(content=Content(role="model", parts=[Part(text="Hi!")]))],
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=40,
                candidates_token_count=10,
                thoughts_token_count=120,
                total_token_count=170,
            ),
        )
    )
    assert usage.completion_tokens == 130
    assert usage.reasoning_tokens == 120
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens


@pytest.mark.asyncio
async def test_tool_results_are_counted_as_prompt_tokens():
    """Code execution, URL context and search results fed back to the model are input."""
    usage = await _reported_usage(
        GenerateContentResponse(
            candidates=[Candidate(content=Content(role="model", parts=[Part(text="5117")]))],
            usage_metadata=GenerateContentResponseUsageMetadata(
                prompt_token_count=23,
                candidates_token_count=57,
                tool_use_prompt_token_count=79,
                total_token_count=159,
            ),
        )
    )
    assert usage.prompt_tokens == 102
    assert usage.completion_tokens == 57
    assert usage.total_tokens == 159
