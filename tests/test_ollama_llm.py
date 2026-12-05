#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Ollama LLM service's client configuration and requests."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.ollama.llm import OLLamaLLMService


def test_api_key_is_sent_to_the_server():
    service = OLLamaLLMService(api_key="proxy-key")

    assert service._client.api_key == "proxy-key"


def test_local_ollama_needs_no_api_key():
    service = OLLamaLLMService()

    assert service._client.api_key == "ollama"


@pytest.mark.asyncio
async def test_run_inference_caps_the_reply_with_max_tokens():
    service = OLLamaLLMService()
    service._client = AsyncMock()
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "Hi!"
    service._client.chat.completions.create.return_value = response

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    result = await service.run_inference(context, max_tokens=50)

    assert result == "Hi!"
    params = service._client.chat.completions.create.call_args.kwargs
    assert params["max_tokens"] == 50
    assert "max_completion_tokens" not in params
