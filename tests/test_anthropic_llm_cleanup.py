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
