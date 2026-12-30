#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Ainestra Cloud LLM service."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ainestra.llm import AinestraLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


@pytest.fixture
def service_factory(monkeypatch):
    """Build an AinestraLLMService without opening a live client connection."""

    def _build(**kwargs):
        monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
        with patch.object(AinestraLLMService, "create_client") as mock_create_client:
            service = AinestraLLMService(**kwargs)
        return service, mock_create_client

    return _build


def test_default_base_url_and_model(service_factory):
    """Defaults point to Ainestra Cloud's v1 gateway and frontier model."""
    service, mock_create_client = service_factory(api_key="test-key")

    assert mock_create_client.call_args.kwargs["api_key"] == "test-key"
    assert mock_create_client.call_args.kwargs["base_url"] == "https://api.ainestracloud.com/v1"
    params = service.build_chat_completion_params({})
    assert params["model"] == "deepseek-v4.1-flash"


def test_custom_base_url_is_honored(service_factory):
    """An explicit base_url overrides the default Ainestra Cloud endpoint."""
    _, mock_create_client = service_factory(
        api_key="test-key",
        base_url="https://custom-gateway.example.com/v1",
    )

    assert (
        mock_create_client.call_args.kwargs["base_url"] == "https://custom-gateway.example.com/v1"
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "gpt-6.3-astra",
        "chatgpt-plus/gpt-6.3-astra",
        "deepseek-flash/deepseek-v4.1-flash",
    ],
)
def test_single_and_multi_group_model_ids_pass_through_unchanged(service_factory, model_id):
    """Both bare model IDs and multi-group <route_slug>/<model> IDs reach the request untouched."""
    service, _ = service_factory(
        api_key="test-key",
        settings=AinestraLLMService.Settings(model=model_id),
    )

    params = service.build_chat_completion_params({})
    assert params["model"] == model_id


@pytest.mark.parametrize("api_key", [None, ""])
def test_missing_api_key_raises_without_using_openai_env(service_factory, api_key):
    """Missing or blank API keys raise instead of falling back to OPENAI_API_KEY."""
    with pytest.raises(ValueError, match="requires an api_key"):
        service_factory(api_key=api_key)


def test_developer_role_is_disabled_for_cross_family_compatibility():
    """Ainestra Cloud routes across model families, so developer role is disabled."""
    assert AinestraLLMService.supports_developer_role is False


@pytest.mark.asyncio
async def test_ainestra_llm_stream_closed_on_cancellation():
    """Test that the stream is closed when CancelledError occurs during iteration."""
    with patch.object(AinestraLLMService, "create_client", return_value=AsyncMock()):
        service = AinestraLLMService(
            api_key="test-key",
            settings=AinestraLLMService.Settings(model="deepseek-v4.1-flash"),
        )
        await service.setup(frame_processor_setup(TaskManager()))

        stream_closed = False

        class MockAsyncStream:
            """Mock AsyncStream that tracks close() calls and raises CancelledError."""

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

        mock_stream = MockAsyncStream()

        service.get_chat_completions = AsyncMock(return_value=mock_stream)
        service.start_ttfb_metrics = AsyncMock()
        service.stop_ttfb_metrics = AsyncMock()
        service.start_llm_usage_metrics = AsyncMock()

        context = LLMContext(
            messages=[{"role": "user", "content": "Hello"}],
        )

        with pytest.raises(asyncio.CancelledError):
            await service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)

        assert stream_closed, "Stream should be closed even when CancelledError occurs"
        await service.cleanup()
