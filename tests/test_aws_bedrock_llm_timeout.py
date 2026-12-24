#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for AWS Bedrock LLM timeout handling."""

import pytest
from botocore.exceptions import ReadTimeoutError

from pipecat.frames.frames import (
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test
from tests.aws_bedrock_llm_helpers import FakeBedrockClient, bedrock_service


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout_exception",
    [ReadTimeoutError(endpoint_url="https://bedrock.test"), TimeoutError()],
    ids=lambda e: type(e).__name__,
)
@pytest.mark.parametrize("raised_by", ["error", "stream_error"])
async def test_bedrock_llm_emits_error_frame_on_timeout(timeout_exception, raised_by):
    """Test that Bedrock LLM service emits ErrorFrame when a timeout occurs.

    Covers a timeout on the ``converse_stream`` call itself and one while the
    response stream is being read.
    """
    service = bedrock_service(FakeBedrockClient(**{raised_by: timeout_exception}))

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
    assert errors[0].exception is timeout_exception
