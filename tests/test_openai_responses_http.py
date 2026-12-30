#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the HTTP variant of OpenAIResponsesHttpLLMService."""

import asyncio
import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from openai import (
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    RateLimitError,
    UnprocessableEntityError,
)
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseTextDeltaEvent,
)
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMServiceMetadataFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.services.llm_service import FunctionCallFromLLM
from pipecat.services.openai.responses.llm import OpenAIResponsesHttpLLMService
from pipecat.tests.utils import run_test
from pipecat.utils.errors import ErrorCategory
from tests.openai_http_helpers import http
from tests.openai_responses_helpers import (
    FakeEventStream,
    FakeResponsesClient,
    errors,
    fake_responses_client,
    function_calls,
    texts,
    token_usage,
    usage_metrics_params,
)


def _service(**kwargs) -> OpenAIResponsesHttpLLMService:
    return OpenAIResponsesHttpLLMService(api_key="test-key", **kwargs)


def _context_frame() -> LLMContextFrame:
    return LLMContextFrame(LLMContext(messages=[{"role": "user", "content": "hi"}]))


@dataclass
class _Run:
    """What one inference pushed, and the requests the fake client received."""

    down: Sequence[Frame]
    up: Sequence[Frame]
    client: FakeResponsesClient

    @property
    def errors(self) -> list[str]:
        return errors(self.up)

    @property
    def texts(self) -> list[str]:
        return texts(self.down)

    @property
    def usage(self) -> list[LLMTokenUsage]:
        return token_usage(self.down)

    @property
    def function_calls(self) -> list[FunctionCallFromLLM]:
        return function_calls(self.down)


async def _run(*replies, **kwargs) -> _Run:
    """Run one inference, answering its requests with the given replies."""
    with fake_responses_client(*replies) as client:
        service = _service(**kwargs)
    down, up = await run_test(
        service, frames_to_send=[_context_frame()], pipeline_params=usage_metrics_params()
    )
    return _Run(down, up, client)


def _completed_event(usage, output=()):
    """Build a ResponseCompletedEvent carrying the given usage and output."""
    response = MagicMock()
    response.id = "resp_1"
    response.usage = usage
    response.model = "gpt-4.1"
    response.output = list(output)
    event = MagicMock(spec=ResponseCompletedEvent)
    event.response = response
    return event


def _stalled(seconds, events):
    """A reply that streams the given events after stalling for a while."""

    async def reply(**params):
        await asyncio.sleep(seconds)
        return FakeEventStream(events)

    return reply


def _failed_event(error, usage=None):
    """Build a ResponseFailedEvent whose response carries the given error object."""
    response = MagicMock()
    response.error = error
    response.usage = usage
    event = MagicMock(spec=ResponseFailedEvent)
    event.response = response
    return event


def _incomplete_event(incomplete_details, usage=None):
    """Build a ResponseIncompleteEvent carrying the given incomplete_details."""
    response = MagicMock()
    response.incomplete_details = incomplete_details
    response.usage = usage
    event = MagicMock(spec=ResponseIncompleteEvent)
    event.response = response
    return event


def _error_event(message):
    """Build a top-level ResponseErrorEvent with the given message."""
    event = MagicMock(spec=ResponseErrorEvent)
    event.message = message
    return event


def _text_delta_event(text):
    """Build a ResponseTextDeltaEvent carrying the given delta."""
    event = MagicMock(spec=ResponseTextDeltaEvent)
    event.delta = text
    return event


# ---------------------------------------------------------------------------
# Token usage parsing
# ---------------------------------------------------------------------------


class TestHttpTokenUsageMetrics:
    @pytest.mark.asyncio
    async def test_token_usage_with_details(self):
        """Native OpenAI responses (detail objects present) pass through unchanged."""
        usage = ResponseUsage(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            input_tokens_details=InputTokensDetails(cached_tokens=20, cache_write_tokens=30),
            output_tokens_details=OutputTokensDetails(reasoning_tokens=10),
        )
        run = await _run([_completed_event(usage)])

        [tokens] = run.usage
        assert tokens.prompt_tokens == 100
        assert tokens.completion_tokens == 50
        assert tokens.total_tokens == 150
        assert tokens.cache_read_input_tokens == 20
        # Both cache buckets sit inside input_tokens, so the totals stay as sent.
        assert tokens.cache_creation_input_tokens == 30
        assert tokens.reasoning_tokens == 10

    @pytest.mark.asyncio
    async def test_token_usage_with_missing_details(self):
        """A third-party server may omit input/output token detail sub-objects.

        The OpenAI SDK leaves them as None. The handler must not raise and must
        fall back to 0 for cache/reasoning tokens. Regression test for the
        'NoneType' object has no attribute 'cached_tokens' crash.
        """
        # construct() mirrors the SDK's lenient parse of a usage object that
        # lacks the detail sub-objects: the fields end up as None.
        usage = ResponseUsage.construct(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            input_tokens_details=None,
            output_tokens_details=None,
        )
        run = await _run([_completed_event(usage)])

        [tokens] = run.usage
        assert tokens.prompt_tokens == 10
        assert tokens.completion_tokens == 5
        assert tokens.total_tokens == 15
        assert tokens.cache_read_input_tokens == 0
        assert tokens.cache_creation_input_tokens == 0
        assert tokens.reasoning_tokens == 0

    @pytest.mark.asyncio
    async def test_token_usage_with_empty_details(self):
        """A third-party server may send empty detail sub-objects.

        The detail object is present but its fields (cached_tokens/
        cache_write_tokens/reasoning_tokens) come back as None under the SDK's
        lenient parse. The handler must coalesce those to 0 rather than leak
        None into metrics.
        """
        usage = ResponseUsage.construct(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            input_tokens_details=InputTokensDetails.construct(),
            output_tokens_details=OutputTokensDetails.construct(),
        )
        run = await _run([_completed_event(usage)])

        [tokens] = run.usage
        assert tokens.cache_read_input_tokens == 0
        assert tokens.cache_creation_input_tokens == 0
        assert tokens.reasoning_tokens == 0

    @pytest.mark.asyncio
    async def test_token_usage_with_missing_top_level_counts(self):
        """A third-party server may omit the top-level token counts.

        The SDK's lenient parse leaves omitted required counts as None. The
        handler must coalesce them to 0 so metrics never receive None.
        """
        usage = ResponseUsage.construct(input_tokens=10)
        run = await _run([_completed_event(usage)])

        [tokens] = run.usage
        assert tokens.prompt_tokens == 10
        assert tokens.completion_tokens == 0
        assert tokens.total_tokens == 0
        assert tokens.cache_read_input_tokens == 0
        assert tokens.cache_creation_input_tokens == 0
        assert tokens.reasoning_tokens == 0


# ---------------------------------------------------------------------------
# Reasoning capture
# ---------------------------------------------------------------------------


class TestHttpReasoningCapture:
    @pytest.mark.asyncio
    async def test_summary_streamed_and_reasoning_item_persisted(self):
        delta1 = MagicMock(spec=ResponseReasoningSummaryTextDeltaEvent)
        delta1.delta = "Think"
        delta2 = MagicMock(spec=ResponseReasoningSummaryTextDeltaEvent)
        delta2.delta = "ing..."

        summary_part = MagicMock()
        summary_part.text = "Thinking..."
        item = MagicMock(spec=ResponseReasoningItem)
        item.id = "rs_1"
        item.summary = [summary_part]
        item.encrypted_content = "ENCRYPTED"
        done = MagicMock(spec=ResponseOutputItemDoneEvent)
        done.item = item

        run = await _run([delta1, delta2, done])

        pushed = run.down
        assert sum(isinstance(f, LLMThoughtStartFrame) for f in pushed) == 1
        assert [f.text for f in pushed if isinstance(f, LLMThoughtTextFrame)] == ["Think", "ing..."]
        assert sum(isinstance(f, LLMThoughtEndFrame) for f in pushed) == 1

        [append_frame] = [f for f in pushed if isinstance(f, LLMMessagesAppendFrame)]
        [stored] = append_frame.messages
        assert isinstance(stored, LLMSpecificMessage)
        assert stored.message == {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Thinking..."}],
            "encrypted_content": "ENCRYPTED",
        }


# ---------------------------------------------------------------------------
# In-stream terminal error events
# ---------------------------------------------------------------------------


class TestHttpStreamErrorEvents:
    """In-stream terminal events must surface an error, not an empty turn.

    Errors raised before streaming starts are handled by the caller's except
    blocks. These events arrive on an otherwise healthy 200 stream, so without
    an explicit branch the loop ends and the turn looks successful.
    """

    @pytest.mark.asyncio
    async def test_response_failed_pushes_error(self):
        error = MagicMock()
        error.message = "Content filter triggered"
        run = await _run([_failed_event(error)])

        [message] = run.errors
        assert "Content filter triggered" in message

    @pytest.mark.asyncio
    async def test_response_failed_without_error_details(self):
        """A third-party server may omit the error object on a failed response.

        The SDK's lenient parse leaves it as None; the handler must still push
        an error rather than raise on attribute access.
        """
        run = await _run([_failed_event(None)])

        [message] = run.errors
        assert "Response failed" in message

    @pytest.mark.asyncio
    async def test_response_failed_with_empty_error_message(self):
        """A server may send an error object whose message is empty.

        The generic fallback must still apply, so the pushed error is never
        just the bare prefix.
        """
        error = MagicMock()
        error.message = None
        run = await _run([_failed_event(error)])

        [message] = run.errors
        assert "Response failed" in message

    @pytest.mark.asyncio
    async def test_response_incomplete_pushes_error(self):
        details = MagicMock()
        details.reason = "max_output_tokens"
        run = await _run([_incomplete_event(details)])

        [message] = run.errors
        assert "max_output_tokens" in message

    @pytest.mark.asyncio
    async def test_response_incomplete_reports_token_usage(self):
        """A response cut short is billed for the tokens it used."""
        details = MagicMock()
        details.reason = "max_output_tokens"
        usage = ResponseUsage.construct(
            input_tokens=12,
            output_tokens=50,
            total_tokens=62,
            input_tokens_details=None,
            output_tokens_details=None,
        )
        run = await _run([_incomplete_event(details, usage)])

        [tokens] = run.usage
        assert tokens.prompt_tokens == 12
        assert tokens.completion_tokens == 50
        assert tokens.total_tokens == 62

    @pytest.mark.asyncio
    async def test_response_failed_reports_token_usage(self):
        error = MagicMock()
        error.message = "server_error"
        usage = ResponseUsage.construct(
            input_tokens=12,
            output_tokens=3,
            total_tokens=15,
            input_tokens_details=None,
            output_tokens_details=None,
        )
        run = await _run([_failed_event(error, usage)])

        [tokens] = run.usage
        assert tokens.prompt_tokens == 12
        assert tokens.completion_tokens == 3

    @pytest.mark.asyncio
    async def test_response_incomplete_without_details(self):
        run = await _run([_incomplete_event(None)])

        [message] = run.errors
        assert "Response incomplete" in message

    @pytest.mark.asyncio
    async def test_error_event_pushes_error(self):
        run = await _run([_error_event("Internal server error")])

        [message] = run.errors
        assert "Internal server error" in message

    @pytest.mark.asyncio
    async def test_real_sdk_events_are_read_from_the_right_fields(self):
        """Drive genuine SDK event objects rather than mocks.

        ``failed`` and ``incomplete`` carry their detail on different fields,
        and a mock would satisfy any attribute path, so build the events the
        way the streaming decoder does and assert the text arrives.
        """
        failed = ResponseFailedEvent.construct(
            type="response.failed",
            sequence_number=1,
            response={"error": {"code": "server_error", "message": "Content filter triggered"}},
        )
        incomplete = ResponseIncompleteEvent.construct(
            type="response.incomplete",
            sequence_number=1,
            response={"incomplete_details": {"reason": "max_output_tokens"}},
        )
        error = ResponseErrorEvent.construct(
            type="error", sequence_number=1, message="Internal server error", code=None, param=None
        )

        for event, expected in (
            (failed, "Content filter triggered"),
            (incomplete, "max_output_tokens"),
            (error, "Internal server error"),
        ):
            run = await _run([event])

            [message] = run.errors
            assert expected in message

    @pytest.mark.asyncio
    async def test_terminal_error_stops_consuming_the_stream(self):
        """A terminal event ends the turn: later events must not be processed."""
        error = MagicMock()
        error.message = "Content filter triggered"
        run = await _run([_failed_event(error), _text_delta_event("should not be spoken")])

        assert len(run.errors) == 1
        assert run.texts == []

    @pytest.mark.asyncio
    async def test_terminal_error_does_not_run_announced_function_call(self):
        """A function call whose arguments never finished streaming before a
        terminal error must not be executed with fabricated empty arguments."""
        item = MagicMock(spec=ResponseFunctionToolCall)
        item.id = "item_1"
        item.name = "get_weather"
        item.call_id = "call_1"
        added = MagicMock(spec=ResponseOutputItemAddedEvent)
        added.item = item

        delta = MagicMock(spec=ResponseFunctionCallArgumentsDeltaEvent)
        delta.item_id = "item_1"
        delta.delta = '{"city": "SF"'

        error = MagicMock()
        error.message = "upstream provider error"

        run = await _run([added, delta, _failed_event(error)])

        assert len(run.errors) == 1
        assert run.function_calls == []

    @pytest.mark.asyncio
    async def test_terminal_error_still_runs_completed_function_calls(self):
        """Parallel tool calls: a call whose arguments finished streaming before
        the terminal error (e.g. a later item truncated by max_output_tokens)
        must still run — only the unfinished call is dropped."""

        def _tool_call_added(item_id, name, call_id):
            item = MagicMock(spec=ResponseFunctionToolCall)
            item.id = item_id
            item.name = name
            item.call_id = call_id
            event = MagicMock(spec=ResponseOutputItemAddedEvent)
            event.item = item
            return event

        args_done = MagicMock(spec=ResponseFunctionCallArgumentsDoneEvent)
        args_done.item_id = "item_1"
        args_done.arguments = '{"city": "SF"}'

        done_item = MagicMock(spec=ResponseFunctionToolCall)
        done_item.id = "item_1"
        done_item.name = "get_weather"
        done_item.call_id = "call_1"
        done_item.arguments = '{"city": "SF"}'
        item_done = MagicMock(spec=ResponseOutputItemDoneEvent)
        item_done.item = done_item

        partial_delta = MagicMock(spec=ResponseFunctionCallArgumentsDeltaEvent)
        partial_delta.item_id = "item_2"
        partial_delta.delta = '{"city": "NY'

        details = MagicMock()
        details.reason = "max_output_tokens"

        run = await _run(
            [
                _tool_call_added("item_1", "get_weather", "call_1"),
                args_done,
                item_done,
                _tool_call_added("item_2", "get_time", "call_2"),
                partial_delta,
                _incomplete_event(details),
            ]
        )

        assert len(run.errors) == 1
        assert [fc.function_name for fc in run.function_calls] == ["get_weather"]
        assert run.function_calls[0].arguments == {"city": "SF"}

    @pytest.mark.asyncio
    async def test_response_failed_reaches_pipeline_as_error_frame(self):
        """Pipeline-level check: an in-stream response.failed event must surface
        as an ErrorFrame, which is what failover strategies react to."""
        error = MagicMock()
        error.message = "upstream provider error"
        with fake_responses_client([_failed_event(error)]):
            service = _service()

        down_frames, up_frames = await run_test(
            service,
            frames_to_send=[LLMContextFrame(context=LLMContext())],
            expected_down_frames=[
                LLMServiceMetadataFrame,
                LLMFullResponseStartFrame,
                LLMFullResponseEndFrame,
            ],
        )

        error_frames = [f for f in list(down_frames) + list(up_frames) if isinstance(f, ErrorFrame)]
        assert error_frames, "Expected an ErrorFrame after an in-stream response.failed event"


class TestHttpEmptyResponse:
    """A response that completes with no text and no function call is reported."""

    @staticmethod
    def _completed(output):
        response = MagicMock()
        response.id = "resp_1"
        response.model = "gpt-5.4-mini"
        response.usage = None
        response.output = output
        event = MagicMock(spec=ResponseCompletedEvent)
        event.response = response
        return event

    @staticmethod
    def _message(content):
        return ResponseOutputMessage(
            id="msg_1", type="message", role="assistant", status="completed", content=content
        )

    async def _run(self, *events):
        with patch("pipecat.services.openai.responses.llm.logger") as mock_logger:
            run = await _run(list(events))
        return run, mock_logger

    @pytest.mark.asyncio
    async def test_reasoning_only_response_pushes_error(self):
        reasoning = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
        run, mock_logger = await self._run(self._completed([reasoning]))

        [message] = run.errors
        assert "resp_1" in message
        assert "['reasoning']" in mock_logger.warning.call_args.args[0]

    @pytest.mark.asyncio
    async def test_refusal_is_named_in_the_warning(self):
        refusal = ResponseOutputRefusal(type="refusal", refusal="I can't help with that.")
        run, mock_logger = await self._run(self._completed([self._message([refusal])]))

        assert len(run.errors) == 1
        assert "['message[refusal]']" in mock_logger.warning.call_args.args[0]

    @pytest.mark.asyncio
    async def test_text_response_pushes_no_error(self):
        text = ResponseOutputText(type="output_text", text="Hello", annotations=[])
        run, mock_logger = await self._run(
            _text_delta_event("Hello"), self._completed([self._message([text])])
        )

        assert run.errors == []
        mock_logger.warning.assert_not_called()

    @pytest.mark.asyncio
    async def test_function_call_only_response_pushes_no_error(self):
        call = ResponseFunctionToolCall(
            id="fc_1", type="function_call", name="end_session", call_id="call_1", arguments="{}"
        )
        added = MagicMock(spec=ResponseOutputItemAddedEvent)
        added.item = call
        done = MagicMock(spec=ResponseOutputItemDoneEvent)
        done.item = call
        run, _ = await self._run(added, done, self._completed([call]))

        assert run.errors == []
        assert [fc.function_name for fc in run.function_calls] == ["end_session"]

    @pytest.mark.asyncio
    async def test_empty_response_reaches_pipeline_as_error_frame(self):
        reasoning = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[])
        with fake_responses_client([self._completed([reasoning])]):
            service = _service()

        down_frames, up_frames = await run_test(
            service,
            frames_to_send=[LLMContextFrame(context=LLMContext())],
            expected_down_frames=[
                LLMServiceMetadataFrame,
                LLMFullResponseStartFrame,
                LLMFullResponseEndFrame,
            ],
        )

        error_frames = [f for f in list(down_frames) + list(up_frames) if isinstance(f, ErrorFrame)]
        assert len(error_frames) == 1
        assert not error_frames[0].fatal


# ---------------------------------------------------------------------------
# retry_on_timeout
# ---------------------------------------------------------------------------


class TestHttpRetryOnTimeout:
    def test_disabled_by_default(self):
        parameters = inspect.signature(OpenAIResponsesHttpLLMService).parameters
        assert parameters["retry_on_timeout"].default is False
        assert parameters["retry_timeout_secs"].default == 5.0

    @pytest.mark.asyncio
    async def test_no_timeout_applied_when_disabled(self):
        run = await _run(_stalled(0.1, [_text_delta_event("hi")]), retry_timeout_secs=0.05)

        assert len(run.client.requests) == 1
        assert run.texts == ["hi"]

    @pytest.mark.asyncio
    async def test_reissues_request_on_timeout(self):
        run = await _run(
            _stalled(10, [_text_delta_event("late")]),
            [_text_delta_event("hi")],
            retry_on_timeout=True,
            retry_timeout_secs=0.05,
        )

        assert len(run.client.requests) == 2
        assert run.client.requests[1] == run.client.requests[0]
        assert run.texts == ["hi"]

    @pytest.mark.asyncio
    async def test_retry_is_unbounded(self):
        """The retry must outlive retry_timeout_secs, or it would be pointless."""
        run = await _run(
            _stalled(10, [_text_delta_event("late")]),
            # Longer than retry_timeout_secs.
            _stalled(0.15, [_text_delta_event("hi")]),
            retry_on_timeout=True,
            retry_timeout_secs=0.05,
        )

        assert len(run.client.requests) == 2
        assert run.texts == ["hi"]

    @pytest.mark.asyncio
    async def test_api_timeout_error_also_retries(self):
        run = await _run(
            APITimeoutError(request=http.Request("POST", "https://api.openai.com")),
            [_text_delta_event("hi")],
            retry_on_timeout=True,
            retry_timeout_secs=0.05,
        )

        assert len(run.client.requests) == 2
        assert run.texts == ["hi"]


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------


def _bad_request_with_code(code: str | None):
    """Build a real OpenAI ``BadRequestError`` carrying the given error ``code``."""
    response = http.Response(
        400, request=http.Request("POST", "https://api.openai.com/v1/responses")
    )
    return BadRequestError(
        "simulated api error",
        response=response,
        body={"code": code, "message": "simulated api error"},
    )


class TestHttpErrorClassification:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "code, category, usable",
        [
            ("content_filter", ErrorCategory.CONTENT_FILTERED, True),
            (None, ErrorCategory.INVALID_REQUEST, False),
        ],
    )
    async def test_bad_request_usability(self, code, category, usable):
        """Only a content-filter 400 leaves the service usable."""
        with fake_responses_client(_bad_request_with_code(code)):
            service = _service()

        categories = []

        @service.event_handler("on_error")
        async def on_error(processor, error):
            categories.append(error.category)

        await run_test(service, frames_to_send=[_context_frame()])

        assert categories == [category]
        assert service.is_usable is usable


# ---------------------------------------------------------------------------
# Invalid file cleanup
# ---------------------------------------------------------------------------


def _status_error(status_code: int):
    classes = {400: BadRequestError, 422: UnprocessableEntityError, 429: RateLimitError}
    response = http.Response(
        status_code, request=http.Request("POST", "https://api.openai.com/v1/responses")
    )
    cls = classes.get(status_code, APIStatusError)
    return cls("simulated api error", response=response, body=None)


async def _context_with_pending_file(type="bytes", file="data:application/pdf;base64,ZmFrZSBwZGY="):
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    await context.add_file_frame_message(type=type, format="application/pdf", file=file)
    return context


class TestHttpInvalidFileCleanup:
    @pytest.mark.asyncio
    async def test_unresolvable_file_is_removed(self):
        with fake_responses_client([_text_delta_event("ok")]) as client:
            service = _service()
        context = await _context_with_pending_file(
            type="url", file="pipecat:0123456789abcdef0123456789abcdef"
        )

        down, up = await run_test(
            service, frames_to_send=[LLMContextFrame(context), LLMContextFrame(context)]
        )

        assert len(errors(up)) == 1
        [request] = client.requests
        assert request["input"] == [{"role": "user", "content": "hi"}]
        assert texts(down) == ["ok"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rejection, category",
        [
            pytest.param(_status_error(400), ErrorCategory.APPLICATION, id="400"),
            pytest.param(_status_error(413), ErrorCategory.APPLICATION, id="413"),
            pytest.param(_status_error(422), ErrorCategory.APPLICATION, id="422"),
            pytest.param(
                _bad_request_with_code("content_filter"),
                ErrorCategory.CONTENT_FILTERED,
                id="content_filter",
            ),
        ],
    )
    async def test_rejected_file_is_removed(self, rejection, category):
        with fake_responses_client(rejection):
            service = _service()
        context = await _context_with_pending_file()

        categories = []

        @service.event_handler("on_error")
        async def on_error(processor, error):
            categories.append(error.category)

        await run_test(service, frames_to_send=[LLMContextFrame(context)])

        assert categories == [category]
        assert service.is_usable
        assert context.get_messages() == [{"role": "user", "content": "hi"}]

    @pytest.mark.asyncio
    async def test_rate_limit_keeps_file(self):
        with fake_responses_client(_status_error(429)):
            service = _service()
        context = await _context_with_pending_file()

        await run_test(service, frames_to_send=[LLMContextFrame(context)])

        assert len(context.get_messages()) == 2


# ---------------------------------------------------------------------------
# Default reasoning effort
# ---------------------------------------------------------------------------


class TestHttpReasoningParams:
    async def _params(self, model):
        with fake_responses_client(SimpleNamespace(output_text="ok")) as client:
            service = _service(settings=OpenAIResponsesHttpLLMService.Settings(model=model))
        await service.run_inference(LLMContext(messages=[{"role": "user", "content": "hi"}]))
        [request] = client.requests
        return request

    @pytest.mark.asyncio
    async def test_listed_models_get_their_effort(self):
        """Models listed in the reasoning defaults get their lowest effort."""
        assert (await self._params("gpt-5.5"))["reasoning"] == {"effort": "none"}
        assert (await self._params("gpt-6.3-astra"))["reasoning"] == {"effort": "low"}
        assert (await self._params("gpt-5.5-pro"))["reasoning"] == {"effort": "medium"}

    @pytest.mark.asyncio
    async def test_unlisted_models_run_at_openais_default(self):
        """Every other model is left at the provider default."""
        for model in ("gpt-6.2", "gpt-4.1"):
            assert "reasoning" not in await self._params(model), model
