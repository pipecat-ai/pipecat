#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import pytest

from pipecat.services.azure.realtime.llm import AzureRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.openai_realtime_helpers import FakeRealtimeServer

BASE_URL = "wss://my-resource.openai.azure.com/openai/v1/realtime"


async def _connection_headers(service: AzureRealtimeLLMService) -> dict[str, str]:
    """Connect the service to a fake server and return the headers it connected with."""
    server = FakeRealtimeServer()
    with server.serving():
        await service.setup(frame_processor_setup(TaskManager()))
        await service.cleanup()
    [connection] = server.connections
    return connection.headers


@pytest.mark.asyncio
async def test_auth_headers_use_api_key():
    service = AzureRealtimeLLMService(base_url=BASE_URL, api_key="test-key")

    assert await _connection_headers(service) == {"api-key": "test-key"}


@pytest.mark.asyncio
async def test_auth_headers_prefer_token_provider():
    async def token_provider():
        return "entra-token"

    service = AzureRealtimeLLMService(base_url=BASE_URL, token_provider=token_provider)

    assert await _connection_headers(service) == {"Authorization": "Bearer entra-token"}
