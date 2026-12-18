#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for OpenAI-compatible LLM client teardown."""

import pytest

from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService


def _recording_client(service_class: type[BaseOpenAILLMService]):
    """A subclass of the service that keeps the SDK client it creates."""

    class RecordingService(service_class):
        def create_client(self, *args, **kwargs):
            self.client = super().create_client(*args, **kwargs)
            return self.client

    return RecordingService


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [OpenAILLMService, GroqLLMService])
async def test_cleanup_closes_openai_compatible_client(service_class: type[BaseOpenAILLMService]):
    """Teardown closes the real SDK client, including on repeated cleanup."""
    service = _recording_client(service_class)(api_key="test-key")
    client = service.client
    try:
        assert not client.is_closed()
        await service.cleanup()
        assert client.is_closed()
        await service.cleanup()
        assert client.is_closed()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_cleanup_runs_registered_tool_cleanup_before_closing_client():
    """Registered tool resources are released while the LLM client is available."""
    pytest.importorskip("mcp")
    from tests.mcp_client_helpers import fake_mcp_client

    service = _recording_client(OpenAILLMService)(api_key="test-key")
    client_states = []

    with fake_mcp_client(on_close=lambda: client_states.append(service.client.is_closed())) as mcp:
        [tool] = (await mcp.tools()).standard_tools
        service.register_function(tool.name, tool.handler)

        try:
            await service.cleanup()
            assert client_states == [False]
            assert service.client.is_closed()
        finally:
            await service.client.close()
