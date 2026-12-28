#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for AWSBedrockLLMService's file-message cleanup on error."""

import pytest
from botocore.exceptions import ClientError, EventStreamError

from pipecat.frames.frames import ErrorFrame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test
from tests.aws_bedrock_llm_helpers import FakeBedrockClient, bedrock_service


async def _context_with_file_message(format: str = "application/pdf") -> LLMContext:
    context = LLMContext()
    context.add_message({"role": "user", "content": "hello"})
    await context.add_file_frame_message(
        type="bytes", format=format, file=f"data:{format};base64,ZmFrZSBwZGY="
    )
    return context


async def _run(client: FakeBedrockClient, context: LLMContext) -> list[ErrorFrame]:
    """Run the context through a service on the fake client; return the errors it pushed."""
    _, up_frames = await run_test(
        bedrock_service(client), frames_to_send=[LLMContextFrame(context=context)]
    )
    return [f for f in up_frames if isinstance(f, ErrorFrame)]


@pytest.mark.asyncio
async def test_aws_bedrock_llm_removes_file_message_on_context_conversion_error():
    """Test that an LLMContextConversionError triggers file-message cleanup.

    An unsupported file MIME type (or corrupt base64) fails during local
    message conversion, before any request reaches Bedrock at all — so it
    never surfaces as an API rejection, but it's just as much evidence the
    file was the problem. Without this, the file stays in context forever,
    since it was never actually sent for Bedrock to reject.
    """
    client = FakeBedrockClient()
    context = await _context_with_file_message(format="application/x-unsupported")

    errors = await _run(client, context)

    assert client.requests == []
    assert len(errors) == 1
    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_aws_bedrock_llm_removes_file_message_on_client_error():
    """A 4xx ClientError from Bedrock (e.g. a rejected document) triggers cleanup.

    This prevents the context from getting permanently stuck retrying a file
    Bedrock has already rejected (e.g. ValidationException on document name).
    """
    error = ClientError(
        {
            "Error": {"Code": "ValidationException", "Message": "bad document name"},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        },
        "ConverseStream",
    )
    context = await _context_with_file_message()

    errors = await _run(FakeBedrockClient(error=error), context)

    assert len(errors) == 1
    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_aws_bedrock_llm_removes_file_message_on_mid_stream_validation_error():
    """A rejection arriving mid-stream triggers cleanup too.

    When the model rejects content after ConverseStream has started (e.g. file
    bytes not matching the declared format), botocore raises an
    EventStreamError whose code is the event stream's modeled
    ``validationException`` — lowercase, unlike the up-front rejection's
    ``ValidationException``.
    """
    error = EventStreamError(
        {
            "Error": {
                "Code": "validationException",
                "Message": "The detected file MIME type image/webp does not match "
                "the expected type image/png.",
            },
        },
        "ConverseStream",
    )
    client = FakeBedrockClient([{"messageStart": {"role": "assistant"}}], stream_error=error)
    context = await _context_with_file_message()

    errors = await _run(client, context)

    assert len(errors) == 1
    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_aws_bedrock_llm_leaves_context_alone_on_server_error():
    """A 5xx ClientError from Bedrock does not trigger file-message cleanup.

    A server-side failure isn't evidence that our request (or its file) was
    bad, so the message should survive to be retried.
    """
    error = ClientError(
        {
            "Error": {"Code": "InternalServerException", "Message": "internal error"},
            "ResponseMetadata": {"HTTPStatusCode": 500},
        },
        "ConverseStream",
    )
    context = await _context_with_file_message()

    errors = await _run(FakeBedrockClient(error=error), context)

    assert len(errors) == 1
    assert len(context.get_messages()) == 2


@pytest.mark.asyncio
async def test_aws_bedrock_llm_leaves_context_alone_on_throttling_error():
    """A ThrottlingException from Bedrock does not trigger file-message cleanup.

    Throttling arrives as a 4xx ClientError like ValidationException does,
    but it says nothing about whether the request (or its file) was bad —
    removing the file wouldn't help the next retry succeed, and would just
    discard it for no reason.
    """
    error = ClientError(
        {
            "Error": {"Code": "ThrottlingException", "Message": "rate exceeded"},
            "ResponseMetadata": {"HTTPStatusCode": 429},
        },
        "ConverseStream",
    )
    context = await _context_with_file_message()

    errors = await _run(FakeBedrockClient(error=error), context)

    assert len(errors) == 1
    assert len(context.get_messages()) == 2
