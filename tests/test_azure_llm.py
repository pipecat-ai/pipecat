#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the OpenAI client AzureLLMService builds."""

from unittest.mock import patch

import pytest

from pipecat.services.azure.llm import AzureLLMService

SURFACES = [
    ("https://my-resource.openai.azure.com/openai/v1", "AsyncOpenAI"),
    ("https://my-resource.openai.azure.com", "AsyncAzureOpenAI"),
]


@pytest.mark.parametrize("endpoint, client_class", SURFACES)
def test_default_headers_reach_the_client(endpoint: str, client_class: str):
    with patch(f"pipecat.services.azure.llm.{client_class}") as client:
        AzureLLMService(api_key="test-key", endpoint=endpoint, default_headers={"X-Team": "voice"})

    assert client.call_args.kwargs.get("default_headers") == {"X-Team": "voice"}


@pytest.mark.parametrize("endpoint, client_class", SURFACES)
def test_client_still_gets_the_api_key(endpoint: str, client_class: str):
    with patch(f"pipecat.services.azure.llm.{client_class}") as client:
        AzureLLMService(api_key="test-key", endpoint=endpoint)

    assert client.call_args.kwargs["api_key"] == "test-key"
    assert client.call_args.kwargs.get("default_headers") is None
