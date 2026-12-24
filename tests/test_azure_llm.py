#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

from unittest.mock import patch

import pytest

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


@pytest.mark.parametrize(
    "endpoint, client_class",
    [
        (ENDPOINT, "AsyncOpenAI"),
        ("https://my-resource.openai.azure.com", "AsyncAzureOpenAI"),
    ],
)
def test_default_headers_reach_the_client(endpoint, client_class):
    with patch(f"pipecat.services.azure.llm.{client_class}") as client:
        AzureLLMService(
            api_key="key",
            endpoint=endpoint,
            settings=AzureLLMService.Settings(model="my-deployment"),
            default_headers={"X-Team": "voice"},
        )

    assert client.call_args.kwargs.get("default_headers") == {"X-Team": "voice"}
