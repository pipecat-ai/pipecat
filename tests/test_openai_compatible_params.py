#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Deprecated ``params`` must reach the request in OpenAI-compatible services."""

import warnings
from unittest.mock import patch

import pytest
from openai._types import NOT_GIVEN as OPENAI_NOT_GIVEN

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.services.azure.llm import AzureLLMService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.together.llm import TogetherLLMService

SERVICES = [
    (OpenAILLMService, {}),
    (GroqLLMService, {}),
    (TogetherLLMService, {}),
    (AzureLLMService, {"endpoint": "https://example.test"}),
]


def _build_params(service_class, kwargs, **init):
    with patch.object(service_class, "create_client"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        service = service_class(api_key="test-key", **kwargs, **init)
    invocation = OpenAILLMInvocationParams(
        messages=[{"role": "user", "content": "Hello"}],
        tools=OPENAI_NOT_GIVEN,
        tool_choice=OPENAI_NOT_GIVEN,
    )
    return service.build_chat_completion_params(invocation)


@pytest.mark.parametrize("service_class,kwargs", SERVICES)
def test_params_applied(service_class, kwargs):
    params = OpenAILLMService.InputParams(temperature=0.2, max_completion_tokens=50)
    built = _build_params(service_class, kwargs, params=params)
    assert built["temperature"] == 0.2
    assert built["max_completion_tokens"] == 50


@pytest.mark.parametrize("service_class,kwargs", SERVICES)
def test_settings_win_over_params(service_class, kwargs):
    params = OpenAILLMService.InputParams(temperature=0.2, max_completion_tokens=50)
    settings = service_class.Settings(temperature=0.9)
    built = _build_params(service_class, kwargs, params=params, settings=settings)
    assert built["temperature"] == 0.9
    assert built["max_completion_tokens"] == 50
