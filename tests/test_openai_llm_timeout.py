#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for OpenAI LLM error handling."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import openai
import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    MetricsFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.http import TIMEOUT_EXCEPTIONS
from tests.openai_http_helpers import answered_by, http

PDF_DATA_URL = "data:application/pdf;base64,ZmFrZSBwZGY="


def _openai_status_error(status_code: int):
    """Build a real OpenAI API status error of the given HTTP status."""
    from openai import APIStatusError, BadRequestError, RateLimitError, UnprocessableEntityError

    classes = {400: BadRequestError, 422: UnprocessableEntityError, 429: RateLimitError}
    response = http.Response(
        status_code,
        request=http.Request("POST", "https://api.openai.com/v1/chat/completions"),
    )
    cls = classes.get(status_code, APIStatusError)
    return cls("simulated api error", response=response, body={"error": {}})


def _bad_request_with_code(code: str | None):
    """Build a real OpenAI ``BadRequestError`` carrying the given error ``code``."""
    from openai import BadRequestError

    response = http.Response(
        400, request=http.Request("POST", "https://api.openai.com/v1/chat/completions")
    )
    return BadRequestError(
        "simulated api error",
        response=response,
        body={"code": code, "message": "simulated api error"},
    )


def _make_service(*, error: Exception | None = None, stream=None) -> OpenAILLMService:
    """An OpenAI service whose client raises ``error`` or returns ``stream``."""
    client = AsyncMock()
    if error is not None:
        client.chat.completions.create.side_effect = error
    else:
        client.chat.completions.create.return_value = stream
    with patch.object(OpenAILLMService, "create_client", return_value=client):
        return OpenAILLMService(
            api_key="test-key", settings=OpenAILLMService.Settings(model="gpt-4")
        )


def _empty_chunk():
    """A streamed chunk carrying no choices."""
    return SimpleNamespace(usage=None, model=None, choices=[])


async def _context_with_pending_file(text: str = "hello", format: str = "application/pdf"):
    """A context holding a user message followed by a file not yet answered."""
    context = LLMContext()
    context.add_message({"role": "user", "content": text})
    await context.add_file_frame_message(
        type="bytes", format=format, file=f"data:{format};base64,ZmFrZSBwZGY="
    )
    return context


async def _run_context(service: OpenAILLMService, context: LLMContext, **kwargs):
    """Run one completion for the context.

    Returns:
        The response frames pushed downstream and the errors pushed upstream.
    """
    down, up = await run_test(service, frames_to_send=[LLMContextFrame(context=context)], **kwargs)
    response_types = (LLMFullResponseStartFrame, MetricsFrame, LLMFullResponseEndFrame)
    return (
        [f for f in down if isinstance(f, response_types)],
        [f for f in up if isinstance(f, ErrorFrame)],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_exception", TIMEOUT_EXCEPTIONS, ids=lambda e: e.__module__)
async def test_openai_llm_emits_error_frame_on_timeout(timeout_exception):
    """Test that OpenAI LLM service emits ErrorFrame when a timeout occurs.

    This enables LLMSwitcher to trigger failover to backup LLMs when the
    primary LLM times out. Runs against every installed HTTP client family,
    since a timeout mid-stream surfaces as that family's own exception.
    """
    service = _make_service(error=timeout_exception("Connection timed out"))

    timeouts = []

    @service.event_handler("on_completion_timeout")
    async def on_completion_timeout(service):
        timeouts.append(service)

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    down, errors = await _run_context(service, context)

    assert [type(f) for f in down] == [LLMFullResponseStartFrame, LLMFullResponseEndFrame]
    assert timeouts == [service]
    assert len(errors) == 1
    assert errors[0].error == "LLM completion timeout"
    assert isinstance(errors[0].exception, timeout_exception)


@pytest.mark.asyncio
async def test_openai_llm_timeout_still_pushes_end_frame():
    """Test that LLMFullResponseEndFrame is pushed even when timeout occurs.

    The finally block should ensure proper cleanup regardless of timeout.
    """
    service = _make_service(error=http.TimeoutException("Timeout"))

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    down, _ = await _run_context(
        service, context, pipeline_params=PipelineParams(enable_metrics=True)
    )

    start = next(i for i, f in enumerate(down) if isinstance(f, LLMFullResponseStartFrame))
    assert isinstance(down[-1], LLMFullResponseEndFrame)
    # Processing metrics were stopped during the response.
    metrics = [d for f in down[start:] if isinstance(f, MetricsFrame) for d in f.data]
    assert any(isinstance(d, ProcessingMetricsData) for d in metrics)


@pytest.mark.asyncio
async def test_openai_llm_stream_closed_on_cancellation():
    """Test that the stream is closed when the completion is cancelled mid-stream.

    This prevents socket leaks when the pipeline is interrupted (e.g., user interruption).
    See issue #3589.
    """
    stream_closed = False

    class MockAsyncStream:
        """Stream that yields one chunk and then waits until cancelled."""

        def __init__(self):
            self.iteration_count = 0

        async def close(self):
            nonlocal stream_closed
            stream_closed = True

        def __aiter__(self):
            return self

        async def __anext__(self):
            self.iteration_count += 1
            if self.iteration_count > 1:
                await asyncio.Event().wait()
            return _empty_chunk()

    service = _make_service(stream=MockAsyncStream())

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    await run_test(
        service,
        frames_to_send=[
            LLMContextFrame(context=context),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
        ],
    )

    assert stream_closed, "Stream should be closed even when the completion is cancelled"


@pytest.mark.asyncio
async def test_openai_llm_emits_error_frame_on_exception():
    """Test that OpenAI LLM service emits ErrorFrame when a general exception occurs.

    This enables proper error handling for API errors, rate limits, and other failures.
    """
    service = _make_service(error=RuntimeError("API Error"))

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    _, errors = await _run_context(service, context)

    assert len(errors) == 1
    assert "Error during completion" in errors[0].error
    assert "API Error" in errors[0].error
    assert isinstance(errors[0].exception, RuntimeError)


@pytest.mark.asyncio
async def test_openai_llm_removes_file_message_on_context_conversion_error():
    """Test that an LLMContextConversionError also triggers file-message cleanup.

    An unsupported file MIME type (or corrupt base64) fails during local
    message conversion, before any request reaches OpenAI at all — so it
    never surfaces as an invalid_request_error, but it's just as much
    evidence the file was the problem.
    """
    service = _make_service(stream=None)

    context = await _context_with_pending_file(format="application/zip")
    _, errors = await _run_context(service, context)

    assert len(errors) == 1
    assert "Unsupported 'file' MIME type" in errors[0].error
    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_openai_llm_removes_file_message_on_bad_request_error():
    """Test that a payload-shaped API error (400) triggers file-message cleanup.

    OpenAI receives files inline (file_data), so a rejected file surfaces as a
    BadRequestError rather than anything file-specific. Cleanup prevents the
    context from getting permanently stuck retrying a file OpenAI has already
    rejected.
    """
    service = _make_service(error=_openai_status_error(400))

    context = await _context_with_pending_file()
    await _run_context(service, context)

    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_openai_llm_removes_file_message_despite_newer_message():
    """Test that the right file message is found even if it's no longer the newest.

    A file arriving alongside a separately-aggregated user utterance (e.g. the
    user was mid-turn when the file was sent) can end up with a plain-text
    message added after it, before either has gone through a completion. The
    file should still be identified as the removal candidate.
    """
    service = _make_service(error=_openai_status_error(400))

    context = LLMContext()
    await context.add_file_frame_message(type="bytes", format="application/pdf", file=PDF_DATA_URL)
    context.add_message({"role": "user", "content": "what does it say?"})
    await _run_context(service, context)

    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "what does it say?"


@pytest.mark.asyncio
async def test_openai_llm_leaves_a_confirmed_file_message_alone():
    """Test that a file already confirmed accepted by a prior completion is untouched.

    Once an assistant reply has followed the file, it's no longer a removal
    candidate — a later, unrelated turn erroring out shouldn't discard it.
    """
    service = _make_service(error=_openai_status_error(400))

    context = LLMContext()
    await context.add_file_frame_message(type="bytes", format="application/pdf", file=PDF_DATA_URL)
    # Simulates an earlier, separate completion that succeeded with this file.
    context.add_message({"role": "assistant", "content": "Here's a summary."})
    context.add_message({"role": "user", "content": "what does it say?"})
    await _run_context(service, context)

    messages = context.get_messages()
    assert len(messages) == 3
    assert messages[2]["content"] == "what does it say?"


@pytest.mark.asyncio
async def test_openai_llm_leaves_context_alone_on_unrelated_error():
    """Test that an unrelated error does not trigger file-message cleanup."""
    service = _make_service(error=RuntimeError("rate limited"))

    context = await _context_with_pending_file()
    await _run_context(service, context)

    assert len(context.get_messages()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,removed",
    [(400, True), (422, True), (413, True), (429, False)],
)
async def test_openai_llm_file_cleanup_only_for_payload_shaped_errors(status_code, removed):
    """Bad request (400), unprocessable content (422), and payload too large
    (413) indicate the request itself was bad, so the pending file is removed;
    rate limiting (429) says nothing about the file, so it's kept for retry."""
    service = _make_service(error=_openai_status_error(status_code))

    context = await _context_with_pending_file()
    await _run_context(service, context)

    assert len(context.get_messages()) == (1 if removed else 2)


@pytest.mark.asyncio
async def test_openai_llm_async_iterator_closed_on_stream_end():
    """Test that the async iterator is explicitly closed after stream consumption.

    This prevents uvloop's broken asyncgen finalizer from firing on Python 3.12+
    when async generators are garbage-collected without explicit cleanup.
    See MagicStack/uvloop#699.
    """
    iterator_aclosed = False
    stream_closed = False

    class MockAsyncIterator:
        """Mock async iterator that tracks aclose() calls."""

        def __init__(self):
            self.iteration_count = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            self.iteration_count += 1
            if self.iteration_count > 2:
                raise StopAsyncIteration()
            return _empty_chunk()

        async def aclose(self):
            nonlocal iterator_aclosed
            iterator_aclosed = True

    class MockAsyncStream:
        """Mock stream whose __aiter__ returns a separate iterator object."""

        def __init__(self, iterator):
            self.iterator = iterator

        def __aiter__(self):
            return self.iterator

        async def close(self):
            nonlocal stream_closed
            stream_closed = True

    service = _make_service(stream=MockAsyncStream(MockAsyncIterator()))

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    down, errors = await _run_context(service, context)

    assert [type(f) for f in down] == [LLMFullResponseStartFrame, LLMFullResponseEndFrame]
    assert not errors
    # Verify the iterator was explicitly closed (prevents uvloop crash)
    assert iterator_aclosed, "Async iterator should be explicitly closed"
    # Verify the stream was also closed (releases HTTP resources)
    assert stream_closed, "Stream should be closed to release HTTP resources"


@pytest.mark.asyncio
async def test_openai_llm_rejected_api_key_misconfigures_the_service():
    """Test that a rejected API key marks the service as misconfigured."""
    request = http.Request("POST", "https://api.openai.com/v1/chat/completions")
    service = _make_service(
        error=openai.AuthenticationError(
            "Incorrect API key provided",
            response=http.Response(401, request=request),
            body=None,
        )
    )

    await _run_context(service, LLMContext())

    assert not service.is_usable


@pytest.mark.asyncio
async def test_openai_llm_server_error_leaves_the_service_usable():
    """Test that a provider-side failure leaves the service retryable."""
    request = http.Request("POST", "https://api.openai.com/v1/chat/completions")
    service = _make_service(
        error=openai.InternalServerError(
            "server had an error",
            response=http.Response(500, request=request),
            body=None,
        )
    )

    await _run_context(service, LLMContext())

    assert service.is_usable


@pytest.mark.asyncio
async def test_openai_llm_starts_usable():
    """Test that a service is usable until something proves otherwise.

    The client is constructed without contacting the provider, so an invalid
    API key builds just as happily as a valid one; only a rejected request
    tells us anything.
    """
    service = OpenAILLMService(
        api_key="test-key", settings=OpenAILLMService.Settings(model="gpt-4")
    )
    try:
        assert service.is_usable
    finally:
        await service.cleanup()


@pytest.mark.asyncio
async def test_openai_llm_unexpected_failure_leaves_the_service_usable():
    """Test that a failure of unattributable cause is not held against the service."""
    service = _make_service(error=RuntimeError("boom"))

    await _run_context(service, LLMContext())

    assert service.is_usable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, expect_usable",
    [
        ("content_filter", True),
        ("context_length_exceeded", False),
        (None, False),
    ],
)
async def test_openai_llm_usability_after_bad_request(code, expect_usable):
    """Test that only a content-filter rejection leaves the service usable.

    A content filter rejects one request's content with an HTTP 400, and the next
    request can succeed, so it must not cost the service its usability. Any other
    400 still classifies as permanent. Goes through the real ``push_error_frame``
    path, which classifies the error and flips ``is_usable``.
    """
    service = _make_service(error=_bad_request_with_code(code))

    errors = []

    @service.event_handler("on_error")
    async def on_error(processor, error):
        # pipecat marks the service unusable before on_error handlers run.
        errors.append((error.category, processor.is_usable))

    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    await _run_context(service, context)

    assert len(errors) == 1
    category, usable_at_handler_time = errors[0]
    assert usable_at_handler_time is expect_usable
    assert service.is_usable is expect_usable
    assert category.is_permanent is not expect_usable
    assert (category == ErrorCategory.CONTENT_FILTERED) is (code == "content_filter")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, category",
    [
        ("rate_limit_exceeded", ErrorCategory.RATE_LIMIT),
        ("server_error", ErrorCategory.SERVER),
        ("other_error", ErrorCategory.UNKNOWN),
    ],
)
async def test_openai_llm_classifies_errors_inside_a_stream(code, category):
    """Test that an error sent inside an open stream is classified by its code.

    The SDK raises it without an HTTP status, since the response began as a 200.
    """

    def respond(request):
        return http.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps({'error': {'code': code, 'message': 'Try later'}})}\n\n",
        )

    with answered_by("pipecat.services.openai.base_llm", respond):
        service = OpenAILLMService(
            api_key="test-key", settings=OpenAILLMService.Settings(model="gpt-4")
        )
    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    _, errors = await _run_context(service, context)

    assert [error.category for error in errors] == [category]
    assert service.is_usable


@pytest.mark.asyncio
async def test_openai_llm_content_filter_on_file_keeps_its_category():
    """Test that a content-filter rejection reports CONTENT_FILTERED despite file cleanup.

    The pending file is still removed, since it may be what the filter rejected.
    """
    service = _make_service(error=_bad_request_with_code("content_filter"))

    errors = []

    @service.event_handler("on_error")
    async def on_error(processor, error):
        errors.append(error.category)

    context = await _context_with_pending_file()
    await _run_context(service, context)

    assert errors == [ErrorCategory.CONTENT_FILTERED]
    assert service.is_usable
    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"
