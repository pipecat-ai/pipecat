#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Ollama LLM service's client configuration and requests."""

import json

import pytest

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.ollama.llm import OLLamaLLMService
from tests.openai_http_helpers import answered_by, http

_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "llama2",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi!"}}
    ],
}


def _service(requests: list, **kwargs) -> OLLamaLLMService:
    """A service whose requests are recorded and answered locally."""

    def handler(request):
        requests.append(request)
        return http.Response(200, json=_COMPLETION)

    with answered_by("pipecat.services.openai.base_llm", handler):
        return OLLamaLLMService(**kwargs)


async def _say_hello(service: OLLamaLLMService, **kwargs) -> str | None:
    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    return await service.run_inference(context, **kwargs)


@pytest.mark.asyncio
async def test_api_key_is_sent_to_the_server():
    requests = []
    service = _service(requests, api_key="proxy-key")

    await _say_hello(service)

    (request,) = requests
    assert request.headers["authorization"] == "Bearer proxy-key"


@pytest.mark.asyncio
async def test_local_ollama_needs_no_api_key():
    requests = []
    service = _service(requests)

    await _say_hello(service)

    (request,) = requests
    assert request.url.host == "localhost"
    assert request.headers["authorization"] == "Bearer ollama"


@pytest.mark.asyncio
async def test_run_inference_caps_the_reply_with_max_tokens():
    requests = []
    service = _service(requests)

    result = await _say_hello(service, max_tokens=50)

    assert result == "Hi!"
    (request,) = requests
    params = json.loads(request.content)
    assert params["max_tokens"] == 50
    assert "max_completion_tokens" not in params
