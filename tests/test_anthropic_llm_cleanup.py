#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Anthropic LLM client teardown."""

import pytest

from pipecat.services.anthropic.llm import AnthropicLLMService


@pytest.mark.asyncio
async def test_cleanup_closes_anthropic_client():
    """Teardown closes the real SDK client, including on repeated cleanup."""
    service = AnthropicLLMService(api_key="test-key")
    client = service._client
    try:
        assert not client.is_closed()
        await service.cleanup()
        assert client.is_closed()
        await service.cleanup()
        assert client.is_closed()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_cleanup_leaves_caller_supplied_client_open():
    """A client passed in by the caller may be shared and must stay open."""
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key="test-key")
    service = AnthropicLLMService(api_key="test-key", client=client)
    try:
        assert service._client is client
        await service.cleanup()
        # The caller still owns this client; cleanup must not close it.
        assert not client.is_closed()
    finally:
        await client.close()
