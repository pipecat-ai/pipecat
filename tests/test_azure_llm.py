#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import json

import httpx
import pytest

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.azure.llm import AzureLLMService

ENDPOINT = "https://my-resource.openai.azure.com/openai/v1"


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"settings": AzureLLMService.Settings(temperature=0.5)},
        {"settings": AzureLLMService.Settings(model=None)},
        {"settings": AzureLLMService.Settings(model="")},
        {"model": ""},
    ],
)
def test_missing_deployment_name_raises(kwargs):
    with pytest.raises(ValueError, match="deployment name"):
        AzureLLMService(api_key="key", endpoint=ENDPOINT, **kwargs)


def test_deployment_name_from_settings():
    AzureLLMService(
        api_key="key",
        endpoint=ENDPOINT,
        settings=AzureLLMService.Settings(model="my-deployment"),
    )


def test_deployment_name_from_deprecated_model_argument():
    with pytest.warns(DeprecationWarning):
        AzureLLMService(api_key="key", endpoint=ENDPOINT, model="my-deployment")


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [ENDPOINT, "https://my-resource.openai.azure.com"])
@pytest.mark.parametrize("extra", [{}, {"reasoning_effort": "low"}])
async def test_deployment_named_like_an_openai_model_keeps_its_settings(endpoint, extra):
    """A deployment's name doesn't say which model it runs."""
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

    class Service(AzureLLMService):
        def create_client(self, **kwargs):
            return (
                super()
                .create_client(**kwargs)
                .with_options(http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
            )

    service = Service(
        api_key="key",
        endpoint=endpoint,
        settings=AzureLLMService.Settings(model="gpt-6-luna", extra=extra),
    )
    try:
        assert await service.run_inference(LLMContext([{"role": "user", "content": "Hi"}])) == "ok"
    finally:
        await service.cleanup()
    assert bodies[0]["model"] == "gpt-6-luna"
    assert bodies[0].get("reasoning_effort") == extra.get("reasoning_effort")
