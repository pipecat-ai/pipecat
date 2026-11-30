#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Deepgram LLM service's wire format."""

import json
import sys

import pytest

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.deepgram.llm import DeepgramLLMService
from pipecat.tests.utils import run_test

_CHUNK = {
    "id": "chatcmpl-1",
    "object": "chat.completion.chunk",
    "created": 0,
    "model": "think-fast",
    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}],
}

_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "think-fast",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hi"},
        }
    ],
}


def _mock_http(service: DeepgramLLMService, requests: list):
    """Answer the service's requests, streamed or not, recording each request."""
    http = service._client._client
    # openai < 3 is built on httpx, openai >= 3 on httpx2.
    family = next(
        module
        for module in (sys.modules.get("httpx2"), sys.modules.get("httpx"))
        if module is not None and isinstance(http, module.AsyncClient)
    )

    def handler(request):
        requests.append(request)
        if json.loads(request.content).get("stream"):
            body = f"data: {json.dumps(_CHUNK)}\n\ndata: [DONE]\n\n"
            return family.Response(
                200, headers={"content-type": "text/event-stream"}, content=body.encode()
            )
        return family.Response(200, json=_COMPLETION)

    http._transport = family.MockTransport(handler)


@pytest.mark.asyncio
async def test_request_matches_what_think_accepts():
    service = DeepgramLLMService(
        api_key="test-key",
        settings=DeepgramLLMService.Settings(temperature=0.2, max_tokens=20, top_p=0.5),
    )
    requests = []
    _mock_http(service, requests)
    context = LLMContext(messages=[{"role": "developer", "content": "Introduce yourself."}])

    down, _ = await run_test(service, frames_to_send=[LLMContextFrame(context)])

    (request,) = requests
    body = json.loads(request.content)
    assert request.url.host == "api.deepgram.com"
    assert request.url.path == "/v1/think"
    assert request.headers["authorization"] == "Token test-key"
    # `/v1/think` rejects unknown fields, so `max_tokens` and `top_p` must be left out.
    assert set(body) == {"model", "temperature", "messages", "stream", "stream_options"}
    assert body["temperature"] == 0.2
    assert body["stream_options"] == {"include_usage": True}
    assert body["messages"] == [{"role": "user", "content": "Introduce yourself."}]
    assert "".join(f.text for f in down if isinstance(f, LLMTextFrame)) == "hi"


@pytest.mark.asyncio
async def test_reasoning_effort_mip_opt_out_and_tools_reach_the_request():
    service = DeepgramLLMService(
        api_key="test-key",
        mip_opt_out=False,
        settings=DeepgramLLMService.Settings(reasoning_effort="none"),
    )
    requests = []
    _mock_http(service, requests)
    tool = FunctionSchema(
        name="get_weather",
        description="Get the weather.",
        properties={"location": {"type": "string"}},
        required=["location"],
    )
    context = LLMContext(
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=ToolsSchema(standard_tools=[tool]),
        tool_choice="auto",
    )

    await run_test(service, frames_to_send=[LLMContextFrame(context)])

    (request,) = requests
    body = json.loads(request.content)
    assert body["reasoning_effort"] == "none"
    assert body["mip_opt_out"] is False
    assert body["tools"][0]["function"]["name"] == "get_weather"
    assert "tool_choice" not in body


@pytest.mark.asyncio
async def test_run_inference_leaves_out_max_tokens_and_response_format():
    service = DeepgramLLMService(api_key="test-key")
    requests = []
    _mock_http(service, requests)
    context = LLMContext(messages=[{"role": "user", "content": "Say hi."}])

    result = await service.run_inference(context, max_tokens=10, response_schema={"type": "object"})

    (request,) = requests
    body = json.loads(request.content)
    assert result == "hi"
    assert request.url.path == "/v1/think"
    assert set(body) == {"model", "messages", "stream"}
    assert body["stream"] is False
