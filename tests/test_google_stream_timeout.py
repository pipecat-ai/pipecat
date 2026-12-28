#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the streamed-response timeouts and retry in GoogleLLMService."""

import asyncio
import inspect

import pytest
from google import genai
from google.genai.types import (
    Candidate,
    Content,
    FinishReason,
    GenerateContentResponse,
    Part,
)

from pipecat.frames.frames import ErrorFrame, LLMFullResponseEndFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService
from tests.google_llm_helpers import FakeGenaiModels, google_llm_service, run_context

# Short enough to keep tests quick, long enough to outlast scheduling jitter.
IDLE_TIMEOUT = 0.2
RETRY_TIMEOUT = 0.05


def _chunk(text=None, finish_reason=None) -> GenerateContentResponse:
    """Build a single streamed chunk, optionally carrying text."""
    parts = [Part(text=text)] if text is not None else []
    return GenerateContentResponse(
        candidates=[
            Candidate(content=Content(role="model", parts=parts), finish_reason=finish_reason)
        ]
    )


async def _stream(*generators, timeout=IDLE_TIMEOUT, **service_kwargs):
    """Run a context through the service against canned streams, one per request.

    Returns:
        The pushed frames, any errors pushed upstream, the names of any service
        events fired, and the number of requests made. The last generator is
        reused if the service makes more requests than there are generators.
    """
    models = FakeGenaiModels(*generators)
    service = google_llm_service(models, stream_idle_timeout_secs=timeout, **service_kwargs)
    events = []

    @service.event_handler("on_completion_timeout")
    async def on_completion_timeout(_):
        events.append("on_completion_timeout")

    frames, up = await run_context(service)

    errors = [f.error for f in up if isinstance(f, ErrorFrame)]
    return frames, errors, events, len(models.requests)


@pytest.mark.asyncio
async def test_completed_stream_does_not_time_out():
    """A stream that closes normally ends on its own terms."""

    async def generator():
        yield _chunk("Hello there.")
        yield _chunk(finish_reason=FinishReason.STOP)

    frames, errors, events, _ = await _stream(generator)

    assert [f.text for f in frames if isinstance(f, LLMTextFrame)] == ["Hello there."]
    assert errors == []
    assert events == []


@pytest.mark.asyncio
async def test_stalled_stream_times_out_and_closes_the_response():
    """A stream that stops producing without closing is bounded, not waited on forever."""

    async def generator():
        yield _chunk("Starting to answer")
        await asyncio.Event().wait()

    frames, errors, events, _ = await _stream(generator)

    assert errors == ["LLM completion timeout"]
    assert events == ["on_completion_timeout"]
    # The text that did arrive is kept, and the response is still closed so the
    # aggregator downstream isn't left waiting on a turn that will never end.
    assert [f.text for f in frames if isinstance(f, LLMTextFrame)] == ["Starting to answer"]
    assert isinstance(frames[-1], LLMFullResponseEndFrame)


@pytest.mark.asyncio
async def test_slow_stream_is_not_cut_short():
    """The timeout covers the gap between chunks, not the response as a whole."""

    async def generator():
        for i in range(5):
            await asyncio.sleep(IDLE_TIMEOUT / 2)
            yield _chunk(f"chunk{i} ")
        yield _chunk(finish_reason=FinishReason.STOP)

    frames, errors, events, _ = await _stream(generator)

    # Total run outlasts the idle timeout several times over without tripping it.
    assert len([f for f in frames if isinstance(f, LLMTextFrame)]) == 5
    assert errors == []
    assert events == []


@pytest.mark.asyncio
async def test_timeout_can_be_disabled():
    """Passing None waits on the stream indefinitely."""

    async def generator():
        await asyncio.sleep(IDLE_TIMEOUT * 3)
        yield _chunk("Worth the wait.")
        yield _chunk(finish_reason=FinishReason.STOP)

    frames, errors, events, _ = await _stream(generator, timeout=None)

    assert [f.text for f in frames if isinstance(f, LLMTextFrame)] == ["Worth the wait."]
    assert errors == []
    assert events == []


@pytest.mark.asyncio
async def test_stalled_first_chunk_is_not_retried_by_default():
    """Re-issuing a request is opt-in, since the wait covers the model's thinking."""

    async def stalled():
        await asyncio.Event().wait()
        yield  # pragma: no cover - unreachable, keeps this an async generator

    _, errors, events, attempts = await _stream(stalled)

    assert attempts == 1
    assert errors == ["LLM completion timeout"]
    assert events == ["on_completion_timeout"]


@pytest.mark.asyncio
async def test_stalled_first_chunk_is_retried():
    """A request that is accepted and then produces nothing is issued again."""

    async def stalled():
        await asyncio.Event().wait()
        yield  # pragma: no cover - unreachable, keeps this an async generator

    async def answered():
        yield _chunk("Second time lucky.")
        yield _chunk(finish_reason=FinishReason.STOP)

    frames, errors, events, attempts = await _stream(
        stalled, answered, retry_on_timeout=True, retry_timeout_secs=RETRY_TIMEOUT
    )

    assert attempts == 2
    assert [f.text for f in frames if isinstance(f, LLMTextFrame)] == ["Second time lucky."]
    assert errors == []
    assert events == []


@pytest.mark.asyncio
async def test_stream_that_stalls_after_its_first_chunk_is_not_retried():
    """Once a chunk is downstream, re-issuing would duplicate the response."""

    async def generator():
        yield _chunk("Starting to answer")
        await asyncio.Event().wait()

    frames, errors, events, attempts = await _stream(
        generator, retry_on_timeout=True, retry_timeout_secs=RETRY_TIMEOUT
    )

    assert attempts == 1
    assert [f.text for f in frames if isinstance(f, LLMTextFrame)] == ["Starting to answer"]
    assert errors == ["LLM completion timeout"]
    assert events == ["on_completion_timeout"]


@pytest.mark.asyncio
async def test_request_is_re_issued_only_once():
    """A second stall ends the turn rather than issuing a third request."""

    async def stalled():
        await asyncio.Event().wait()
        yield  # pragma: no cover - unreachable, keeps this an async generator

    _, errors, events, attempts = await _stream(
        stalled, retry_on_timeout=True, retry_timeout_secs=RETRY_TIMEOUT
    )

    assert attempts == 2
    assert errors == ["LLM completion timeout"]
    assert events == ["on_completion_timeout"]


@pytest.mark.asyncio
async def test_abandoned_stream_is_closed():
    """The stream left behind by a retry doesn't hold its HTTP resources open."""
    closed = []

    async def stalled():
        try:
            await asyncio.Event().wait()
            yield  # pragma: no cover - unreachable, keeps this an async generator
        finally:
            closed.append("stalled")

    async def answered():
        try:
            yield _chunk("Second time lucky.")
            yield _chunk(finish_reason=FinishReason.STOP)
        finally:
            closed.append("answered")

    await _stream(stalled, answered, retry_on_timeout=True, retry_timeout_secs=RETRY_TIMEOUT)

    assert closed == ["stalled", "answered"]


@pytest.mark.asyncio
async def test_client_stream_can_be_closed():
    """Closing an abandoned stream reaches the API client's own stream object.

    The tests above stand in canned async generators, which support ``aclose()``
    by construction. This one holds the real client to the same contract, since
    a stream that can't be closed is one whose HTTP resources leak on a retry.
    """
    client = genai.Client(api_key="test-key")

    # The request goes out when the first chunk is pulled, so the stream can be
    # created and closed without reaching the network.
    stream = await client.aio.models.generate_content_stream(
        model="gemini-2.5-flash", contents="Hello"
    )

    assert callable(getattr(stream, "aclose", None))
    await stream.aclose()


def test_timeouts_are_enabled_by_default():
    """The stream is bounded unless a caller opts out."""
    parameters = inspect.signature(GoogleLLMService).parameters

    assert parameters["stream_idle_timeout_secs"].default == 20.0
    assert parameters["retry_timeout_secs"].default == 5.0
    assert parameters["retry_on_timeout"].default is False


@pytest.mark.asyncio
async def test_google_llm_removes_file_message_on_client_error():
    """A 4xx ClientError from Gemini triggers file-message cleanup.

    This prevents the context from getting permanently stuck retrying a file
    Gemini has already rejected (unsupported MIME type, corrupt bytes, etc.).
    """
    from google.genai.errors import ClientError

    service = google_llm_service(
        FakeGenaiModels(
            error=ClientError(
                400, {"error": {"code": 400, "message": "bad file", "status": "INVALID_ARGUMENT"}}
            )
        )
    )

    context = LLMContext()
    context.add_message({"role": "user", "content": "hello"})
    await context.add_file_frame_message(
        type="bytes", format="application/pdf", file="data:application/pdf;base64,ZmFrZSBwZGY="
    )

    await run_context(service, context)

    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_google_llm_removes_file_message_on_context_conversion_error():
    """An LLMContextConversionError also triggers file-message cleanup.

    Corrupt file data (e.g. malformed base64) fails during local message
    conversion, before any request reaches Gemini at all — so this never
    surfaces as a ClientError, but it's just as much evidence the file was
    the problem.
    """
    models = FakeGenaiModels()
    service = google_llm_service(models)

    context = LLMContext()
    context.add_message({"role": "user", "content": "hello"})
    await context.add_file_frame_message(
        type="bytes", format="application/pdf", file="data:application/pdf;base64,ZmFrZ"
    )

    await run_context(service, context)

    assert models.requests == []
    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "hello"


@pytest.mark.asyncio
async def test_google_llm_removes_file_message_despite_newer_message():
    """Test that the right file message is found even if it's no longer the newest.

    A file arriving alongside a separately-aggregated user utterance (e.g. the
    user was mid-turn when the file was sent) can end up with a plain-text
    message added after it, before either has gone through a completion. The
    file should still be identified as the removal candidate.
    """
    from google.genai.errors import ClientError

    service = google_llm_service(
        FakeGenaiModels(
            error=ClientError(
                400, {"error": {"code": 400, "message": "bad file", "status": "INVALID_ARGUMENT"}}
            )
        )
    )

    context = LLMContext()
    await context.add_file_frame_message(
        type="bytes", format="application/pdf", file="data:application/pdf;base64,ZmFrZSBwZGY="
    )
    context.add_message({"role": "user", "content": "what does it say?"})

    await run_context(service, context)

    messages = context.get_messages()
    assert len(messages) == 1
    assert messages[0]["content"] == "what does it say?"


@pytest.mark.asyncio
async def test_google_llm_leaves_a_confirmed_file_message_alone():
    """Test that a file already confirmed accepted by a prior completion is untouched.

    Once an assistant reply has followed the file, it's no longer a removal
    candidate — a later, unrelated turn erroring out shouldn't discard it.
    """
    from google.genai.errors import ClientError

    service = google_llm_service(
        FakeGenaiModels(
            error=ClientError(
                400, {"error": {"code": 400, "message": "bad file", "status": "INVALID_ARGUMENT"}}
            )
        )
    )

    context = LLMContext()
    await context.add_file_frame_message(
        type="bytes", format="application/pdf", file="data:application/pdf;base64,ZmFrZSBwZGY="
    )
    # Simulates an earlier, separate completion that succeeded with this file.
    context.add_message({"role": "assistant", "content": "Here's a summary."})
    context.add_message({"role": "user", "content": "what does it say?"})

    await run_context(service, context)

    messages = context.get_messages()
    assert len(messages) == 3
    assert messages[2]["content"] == "what does it say?"


@pytest.mark.asyncio
async def test_google_llm_leaves_context_alone_on_server_error():
    """A 5xx ServerError from Gemini does not trigger file-message cleanup.

    A server-side failure isn't evidence that our request (or its file) was
    bad, so the message should survive to be retried.
    """
    from google.genai.errors import ServerError

    service = google_llm_service(
        FakeGenaiModels(
            error=ServerError(
                500, {"error": {"code": 500, "message": "internal error", "status": "INTERNAL"}}
            )
        )
    )

    context = LLMContext()
    context.add_message({"role": "user", "content": "hello"})
    await context.add_file_frame_message(
        type="bytes", format="application/pdf", file="data:application/pdf;base64,ZmFrZSBwZGY="
    )

    await run_context(service, context)

    assert len(context.get_messages()) == 2


@pytest.mark.asyncio
async def test_google_llm_leaves_context_alone_on_resource_exhausted_error():
    """A RESOURCE_EXHAUSTED ClientError from Gemini does not trigger file-message cleanup.

    Rate limiting arrives as a 4xx ClientError like INVALID_ARGUMENT does,
    but it says nothing about whether the request (or its file) was bad —
    removing the file wouldn't help the next retry succeed, and would just
    discard it for no reason.
    """
    from google.genai.errors import ClientError

    service = google_llm_service(
        FakeGenaiModels(
            error=ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "rate exceeded",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        )
    )

    context = LLMContext()
    context.add_message({"role": "user", "content": "hello"})
    await context.add_file_frame_message(
        type="bytes", format="application/pdf", file="data:application/pdf;base64,ZmFrZSBwZGY="
    )

    await run_context(service, context)

    assert len(context.get_messages()) == 2
