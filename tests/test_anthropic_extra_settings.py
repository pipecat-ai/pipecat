#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how AnthropicLLMService applies ``Settings.extra`` to a request.

``extra`` overrides the other request parameters, but its ``betas`` are added to
the service's own and its ``output_config`` is merged key by key.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.anthropic.llm import AnthropicLLMService

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}
TASK_BUDGET = {"type": "tokens", "total": 64000}


async def _run_inference_request(
    settings: AnthropicLLMService.Settings, **kwargs: Any
) -> dict[str, Any]:
    """Return the request params run_inference sends for these settings."""
    service = AnthropicLLMService(api_key="test-key", settings=settings)
    service._client = AsyncMock()
    service._client.beta.messages.create.return_value = SimpleNamespace(content=[])

    await service.run_inference(LLMContext(messages=[{"role": "user", "content": "hi"}]), **kwargs)

    return service._client.beta.messages.create.call_args.kwargs


async def _streaming_request(settings: AnthropicLLMService.Settings) -> dict[str, Any]:
    """Return the request params an in-pipeline turn sends for these settings."""
    requests: list[dict[str, Any]] = []

    async def fake_stream(api_call, params):
        requests.append(params)

        async def no_events():
            return
            yield

        return no_events()

    async def drop_frame(frame, direction=None):
        pass

    service = AnthropicLLMService(api_key="test-key", settings=settings)
    with (
        patch.object(service, "push_frame", drop_frame),
        patch.object(service, "run_function_calls", AsyncMock()),
        patch.object(service, "_create_message_stream", fake_stream),
    ):
        await service._process_context(LLMContext())

    return requests[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["streaming", "run_inference"])
async def test_betas_from_extra_are_added_to_the_service_betas(path):
    settings = AnthropicLLMService.Settings(
        model="claude-opus-5-5",
        extra={"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"},
    )

    if path == "streaming":
        request = await _streaming_request(settings)
    else:
        request = await _run_inference_request(settings)

    assert request["betas"] == [
        "interleaved-thinking-2025-05-14",
        "server-side-fallback-2026-07-01",
    ]
    assert request["fallbacks"] == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["streaming", "run_inference"])
async def test_output_config_from_extra_keeps_the_effort_setting(path):
    settings = AnthropicLLMService.Settings(
        model="claude-opus-5-5",
        effort="high",
        extra={"output_config": {"task_budget": TASK_BUDGET}},
    )

    if path == "streaming":
        request = await _streaming_request(settings)
    else:
        request = await _run_inference_request(settings)

    assert request["output_config"] == {"effort": "high", "task_budget": TASK_BUDGET}
    assert "thinking" not in request


@pytest.mark.asyncio
async def test_output_config_from_extra_keeps_the_response_schema():
    settings = AnthropicLLMService.Settings(
        model="claude-opus-5-5",
        extra={"output_config": {"task_budget": TASK_BUDGET}},
    )

    request = await _run_inference_request(settings, response_schema=SCHEMA)

    assert request["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert request["output_config"]["task_budget"] == TASK_BUDGET


@pytest.mark.asyncio
async def test_output_config_from_extra_wins_per_key():
    settings = AnthropicLLMService.Settings(
        model="claude-opus-5-5", effort="high", extra={"output_config": {"effort": "max"}}
    )

    request = await _run_inference_request(settings)

    assert request["output_config"] == {"effort": "max"}


@pytest.mark.asyncio
async def test_other_extra_keys_still_override():
    settings = AnthropicLLMService.Settings(
        model="claude-opus-5-5", max_tokens=1024, extra={"max_tokens": 2048}
    )

    request = await _streaming_request(settings)

    assert request["max_tokens"] == 2048
