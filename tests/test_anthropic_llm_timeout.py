#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for Anthropic LLM timeout handling."""

import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.tests.utils import run_test
from pipecat.utils.http import TIMEOUT_EXCEPTIONS
from tests.anthropic_llm_helpers import FakeAnthropicClient


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_exception", TIMEOUT_EXCEPTIONS, ids=lambda e: e.__module__)
async def test_anthropic_llm_emits_error_frame_on_timeout(timeout_exception):
    """Test that Anthropic LLM service emits ErrorFrame when its stream times out.

    Runs against every installed HTTP client family, since a timeout mid-stream
    surfaces as that family's own exception.
    """
    client = FakeAnthropicClient(stream_error=timeout_exception("Read timed out"))
    service = AnthropicLLMService(api_key="test-key", client=client)

    timeouts = []

    @service.event_handler("on_completion_timeout")
    async def on_completion_timeout(service):
        timeouts.append(service)

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    down, up = await run_test(service, frames_to_send=[LLMContextFrame(context)])

    response_types = (LLMFullResponseStartFrame, LLMFullResponseEndFrame)
    assert [type(f) for f in down if isinstance(f, response_types)] == list(response_types)
    assert timeouts == [service]
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert errors[0].error == "LLM completion timeout"
    assert isinstance(errors[0].exception, timeout_exception)
