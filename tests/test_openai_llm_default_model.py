#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The request OpenAILLMService sends for its default model."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService

Settings = OpenAILLMService.Settings


async def _request(settings: Settings | None = None) -> dict:
    """The JSON body the service posts for a context with one tool."""
    bodies = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        message = {"role": "assistant", "content": "ok"}
        return httpx.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    class Service(OpenAILLMService):
        def create_client(self, **kwargs):
            return AsyncOpenAI(
                api_key="test-key",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            )

    service = Service(api_key="test-key", settings=settings)
    tool = FunctionSchema(name="lookup", description="Look up", properties={}, required=[])
    context = LLMContext(
        [{"role": "user", "content": "Hi"}], tools=ToolsSchema(standard_tools=[tool])
    )
    try:
        assert await service.run_inference(context) == "ok"
    finally:
        await service.cleanup()
    return bodies[0]


@pytest.mark.asyncio
async def test_default_model_is_sent_with_reasoning_off():
    """Chat Completions accepts tools for gpt-6-luna only with reasoning off."""
    body = await _request()
    assert body["model"] == "gpt-6-luna"
    assert body["tools"]
    assert body["reasoning_effort"] == "none"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra", [{"reasoning_effort": "low"}, {"extra_body": {"reasoning_effort": "low"}}]
)
async def test_configured_reasoning_wins(extra):
    body = await _request(Settings(extra=extra))
    assert body["reasoning_effort"] == "low"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        Settings(use_provider_thinking_default=True),
        Settings(model="gpt-4.1"),
        Settings(model="gpt-6-luna-healthcare"),
        Settings(model="gpt-6-astra"),
        Settings(model="openai/gpt-6-luna"),
        Settings(extra={"model": "gpt-4.1"}),
    ],
)
async def test_nothing_is_sent_otherwise(settings):
    assert "reasoning_effort" not in await _request(settings)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        Settings(model="gpt-6-luna-2026-10-01"),
        Settings(model="gpt-4.1", extra={"model": "gpt-6-luna"}),
        Settings(extra={"extra_body": None}),
    ],
)
async def test_reasoning_is_off_however_the_model_is_chosen(settings):
    body = await _request(settings)
    assert body["reasoning_effort"] == "none"
