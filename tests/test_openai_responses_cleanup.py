#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for OpenAI Responses API LLM client teardown."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from openai import AsyncOpenAI

from pipecat.services.openai.responses.llm import (
    OpenAIResponsesHttpLLMService,
    OpenAIResponsesLLMService,
)
from pipecat.services.perplexity.llm import PerplexityAgentHttpLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.openai_responses_helpers import fake_responses_websocket


@contextmanager
def sdk_clients() -> Iterator[list[AsyncOpenAI]]:
    """Record the real SDK clients the services created inside the block use."""
    clients = []

    def create(**kwargs):
        client = AsyncOpenAI(**kwargs)
        clients.append(client)
        return client

    with patch("pipecat.services.openai.responses.llm.AsyncOpenAI", side_effect=create):
        yield clients


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_class",
    [OpenAIResponsesLLMService, OpenAIResponsesHttpLLMService, PerplexityAgentHttpLLMService],
)
async def test_cleanup_closes_responses_client(service_class):
    """Teardown closes the real SDK client, including on repeated cleanup."""
    with sdk_clients() as clients:
        service = service_class(api_key="test-key")
    [client] = clients
    try:
        assert not client.is_closed()
        await service.cleanup()
        assert client.is_closed()
        await service.cleanup()
        assert client.is_closed()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_websocket_cleanup_disconnects_websocket_and_closes_client():
    """The WebSocket variant closes both its socket and its HTTP client."""
    with sdk_clients() as clients, fake_responses_websocket() as connections:
        service = OpenAIResponsesLLMService(api_key="test-key")
        await service.setup(frame_processor_setup(TaskManager()))
    [client] = clients
    [websocket] = connections
    try:
        await service.cleanup()
        assert websocket.closed
        assert client.is_closed()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_cleanup_runs_registered_tool_cleanup_before_closing_client():
    """Registered tool resources are released while the LLM client is available."""
    pytest.importorskip("mcp")
    from tests.mcp_client_helpers import fake_mcp_client

    with sdk_clients() as clients:
        service = OpenAIResponsesHttpLLMService(api_key="test-key")
    [client] = clients
    client_states = []

    with fake_mcp_client(on_close=lambda: client_states.append(client.is_closed())) as mcp:
        [tool] = (await mcp.tools()).standard_tools
        service.register_function(tool.name, tool.handler)

        try:
            await service.cleanup()
            assert client_states == [False]
            assert client.is_closed()
        finally:
            await client.close()
