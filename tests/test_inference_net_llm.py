#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Inference.net LLM service."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.inference_net.llm import InferenceNetLLMService


def test_inference_net_defaults():
    """Test default base URL and model configuration."""
    service = InferenceNetLLMService(api_key="test-key")
    assert str(service._client.base_url).rstrip("/") == "https://api.inference.net/v1"
    assert service._client.api_key == "test-key"
    assert service._settings.model == "deepseek-v4.1-flash"


def test_inference_net_custom_settings():
    """Test custom model and base URL overrides."""
    service = InferenceNetLLMService(
        api_key="test-key",
        base_url="https://us.api.inference.net/v1",
        settings=InferenceNetLLMService.Settings(model="moonshotai/kimi-k3.1-pro"),
    )
    assert str(service._client.base_url).rstrip("/") == "https://us.api.inference.net/v1"
    assert service._settings.model == "moonshotai/kimi-k3.1-pro"


@pytest.mark.asyncio
async def test_inference_net_llm_stream_closed_on_cancellation():
    """Test that the stream is closed when CancelledError occurs during iteration."""
    with patch.object(InferenceNetLLMService, "create_client"):
        service = InferenceNetLLMService(
            api_key="test-key",
            settings=InferenceNetLLMService.Settings(model="deepseek-v4.1-flash"),
        )
        service._client = AsyncMock()

        stream_closed = False

        class MockAsyncStream:
            def __init__(self):
                self.iteration_count = 0

            def __aiter__(self):
                return self

            async def __anext__(self):
                self.iteration_count += 1
                if self.iteration_count > 1:
                    raise asyncio.CancelledError()
                mock_chunk = AsyncMock()
                mock_chunk.usage = None
                mock_chunk.choices = []
                return mock_chunk

            async def close(self):
                nonlocal stream_closed
                stream_closed = True

        service.get_chat_completions = AsyncMock(return_value=MockAsyncStream())
        service.start_ttfb_metrics = AsyncMock()
        service.stop_ttfb_metrics = AsyncMock()
        service.start_llm_usage_metrics = AsyncMock()

        context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

        with pytest.raises(asyncio.CancelledError):
            await service._process_context(context)

        assert stream_closed, "Stream should be closed even when CancelledError occurs"
