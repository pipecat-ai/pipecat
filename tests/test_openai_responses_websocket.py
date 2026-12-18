#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the WebSocket variant of OpenAIResponsesLLMService."""

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from websockets.exceptions import ConnectionClosedError

from pipecat.adapters.llm.services.open_ai_responses_adapter import OpenAIResponsesLLMAdapter
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.services.llm_service import FunctionCallFromLLM
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService
from pipecat.tests.utils import SleepFrame, run_test
from tests.openai_responses_helpers import (
    FakeResponsesWebsocket,
    errors,
    fake_responses_client,
    fake_responses_websocket,
    function_calls,
    texts,
    token_usage,
    usage_metrics_params,
)


def _service(**kwargs) -> OpenAIResponsesLLMService:
    return OpenAIResponsesLLMService(api_key="test-key", **kwargs)


def _user(text):
    return {"role": "user", "content": text}


def _assistant(text):
    return {"role": "assistant", "content": text}


def _tool_call(call_id):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{}"},
            }
        ],
    }


def _tool_result(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "sunny"}


def _reasoning(item_id):
    """A reasoning item kept in the context, as the service appends it."""
    return OpenAIResponsesLLMAdapter().create_llm_specific_message(
        {"type": "reasoning", "id": item_id, "summary": [], "encrypted_content": "ENC"}
    )


def _turn(*messages) -> LLMContextFrame:
    return LLMContextFrame(LLMContext(messages=list(messages)))


def _interrupted(*messages) -> list[Frame]:
    """An inference interrupted while it waits for its response."""
    return [_turn(*messages), SleepFrame(sleep=0.1), InterruptionFrame()]


# Server events. Those without a lane (stream_id) go on the lane of the request they answer.


def _created(response_id):
    return {"type": "response.created", "response": {"id": response_id}}


def _delta(text, lane=None):
    return _on_lane({"type": "response.output_text.delta", "delta": text}, lane)


def _completed(response_id, output=(), lane=None, usage=None):
    response = {"id": response_id, "model": "gpt-4.1", "output": list(output)}
    if usage is not None:
        response["usage"] = usage
    return _on_lane({"type": "response.completed", "response": response}, lane)


def _error(code, message, lane=None):
    return _on_lane({"type": "error", "error": {"code": code, "message": message}}, lane)


def _on_lane(event, lane):
    return {**event, "stream_id": lane} if lane else event


def _output_message(text):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _output_call(call_id):
    return {
        "type": "function_call",
        "id": "fc_1",
        "call_id": call_id,
        "name": "get_weather",
        "arguments": '{"location": "SF"}',
    }


def _answer(response_id, text):
    """The events of a response that answers with the given text."""
    return [_delta(text), _completed(response_id, [_output_message(text)])]


def _usage(**counts):
    return {
        "input_tokens": counts.get("input", 0),
        "output_tokens": counts.get("output", 0),
        "total_tokens": counts.get("total", 0),
        "input_tokens_details": counts.get("input_details", {"cached_tokens": 0}),
        "output_tokens_details": {"reasoning_tokens": counts.get("reasoning", 0)},
    }


@dataclass
class _Run:
    """What a run pushed, and the connections it opened."""

    down: Sequence[Frame]
    up: Sequence[Frame]
    connections: list[FakeResponsesWebsocket]

    @property
    def requests(self) -> list[dict]:
        return [request for connection in self.connections for request in connection.requests]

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


async def _run(service, frames, *connections) -> _Run:
    """Run the service through the given frames over fake connections."""
    with fake_responses_websocket(*connections) as opened:
        down, up = await run_test(
            service, frames_to_send=frames, pipeline_params=usage_metrics_params()
        )
    return _Run(down, up, opened)


async def _respond(*replies) -> _Run:
    """Run one inference per reply, each continuing the previous one's conversation.

    The context holds ``answer <i>`` as the reply to the inference numbered i.
    """
    messages = [_user("hi")]
    frames = []
    for i in range(len(replies)):
        frames.append(_turn(*messages))
        messages = [*messages, _assistant(f"answer {i}"), _user(f"more {i}")]
    return await _run(_service(), frames, FakeResponsesWebsocket(*replies))


# ---------------------------------------------------------------------------
# previous_response_id optimization
# ---------------------------------------------------------------------------


class TestIncrementalContext:
    @pytest.mark.asyncio
    async def test_first_request_sends_full_context(self):
        run = await _run(
            _service(), [_turn(_user("hi"))], FakeResponsesWebsocket(_answer("resp_1", "hello"))
        )

        [request] = run.requests
        assert request["type"] == "response.create"
        assert request["input"] == [_user("hi")]
        assert "previous_response_id" not in request

    @pytest.mark.parametrize(
        "first_output, later_messages, new_input",
        [
            pytest.param(
                [_output_message("Hello!")],
                [_assistant("Hello!"), _user("how are you?")],
                [_user("how are you?")],
                id="text message matched by its text",
            ),
            pytest.param(
                [_output_call("call_1")],
                [_tool_call("call_1"), _tool_result("call_1")],
                [{"type": "function_call_output", "call_id": "call_1", "output": "sunny"}],
                id="function call matched by its call id",
            ),
            pytest.param(
                [_output_message("Let me check."), _output_call("call_1")],
                [_assistant("Let me check."), _tool_call("call_1"), _tool_result("call_1")],
                [{"type": "function_call_output", "call_id": "call_1", "output": "sunny"}],
                id="text and function call",
            ),
            pytest.param(
                [{"type": "reasoning", "id": "rs_1", "encrypted_content": "ENC"}],
                [_reasoning("rs_1"), _user("next")],
                [_user("next")],
                id="reasoning matched by its id",
            ),
            pytest.param([], [_user("more")], [_user("more")], id="no output"),
            pytest.param(
                [{"type": "message", "role": "assistant", "content": []}],
                [_user("hi")],
                None,
                id="role mismatch",
            ),
            pytest.param(
                [_output_message("Hello!")],
                [_assistant("Something completely different")],
                None,
                id="text mismatch",
            ),
            pytest.param(
                [_output_message("hello")],
                [{"role": "developer", "content": "something unexpected"}, _user("how are you?")],
                None,
                id="output stored differently",
            ),
            pytest.param(
                [_output_call("call_1")],
                [_tool_call("call_999"), _tool_result("call_999")],
                None,
                id="call id mismatch",
            ),
            pytest.param(
                [_output_message("hi"), _output_call("call_1")],
                [_assistant("hi")],
                None,
                id="fewer items than the output",
            ),
            pytest.param(
                [{"type": "unknown_thing", "data": "something"}],
                [_assistant("hi")],
                None,
                id="unknown output type",
            ),
            pytest.param(
                [{"type": "reasoning", "id": "rs_1"}],
                [_reasoning("rs_2")],
                None,
                id="reasoning id mismatch",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_next_request_continues_from_the_previous_response(
        self, first_output, later_messages, new_input
    ):
        """The next request sends only the items after the previous response's
        output, when the context starts with what was sent and that output.
        Otherwise it sends the full context. ``new_input`` None means the full
        context."""
        first = [_user("hi")]
        run = await _run(
            _service(),
            [_turn(*first), _turn(*first, *later_messages)],
            FakeResponsesWebsocket([_completed("resp_1", first_output)], _answer("resp_2", "ok")),
        )

        request = run.requests[1]
        if new_input is None:
            assert "previous_response_id" not in request
            assert len(request["input"]) == len(first) + len(later_messages)
        else:
            assert request["previous_response_id"] == "resp_1"
            assert request["input"] == new_input

    @pytest.mark.asyncio
    async def test_changed_history_sends_full_context(self):
        later = [_user("different"), _assistant("hello")]
        run = await _run(
            _service(),
            [_turn(_user("hi")), _turn(*later)],
            FakeResponsesWebsocket(_answer("resp_1", "hello"), _answer("resp_2", "ok")),
        )

        request = run.requests[1]
        assert "previous_response_id" not in request
        assert request["input"] == later

    @pytest.mark.asyncio
    async def test_key_order_does_not_change_what_was_sent(self):
        """A provider item kept in the context matches whatever order its keys are in."""
        adapter = OpenAIResponsesLLMAdapter()
        sent = adapter.create_llm_specific_message(
            {"type": "message", "role": "user", "content": "hi"}
        )
        reordered = adapter.create_llm_specific_message(
            {"content": "hi", "role": "user", "type": "message"}
        )
        run = await _run(
            _service(),
            [_turn(sent), _turn(reordered, _user("more"))],
            FakeResponsesWebsocket([_completed("resp_1", [])], _answer("resp_2", "ok")),
        )

        request = run.requests[1]
        assert request["previous_response_id"] == "resp_1"
        assert request["input"] == [_user("more")]

    @pytest.mark.asyncio
    async def test_unchanged_context_sends_full_context(self):
        """A context no longer than the previous request's has nothing new to send."""
        run = await _run(
            _service(),
            [_turn(_user("hi")), _turn(_user("hi"))],
            FakeResponsesWebsocket(_answer("resp_1", "hello"), _answer("resp_2", "ok")),
        )

        assert "previous_response_id" not in run.requests[1]


# ---------------------------------------------------------------------------
# Response events: text and usage
# ---------------------------------------------------------------------------


class TestResponseEventsText:
    @pytest.mark.asyncio
    async def test_text_deltas_pushed(self):
        run = await _respond(
            [
                _delta("Hello"),
                _delta(" world"),
                _completed("resp_1", usage=_usage(input=10, output=5, total=15)),
            ]
        )

        assert run.texts == ["Hello", " world"]

    @pytest.mark.asyncio
    async def test_token_usage_metrics(self):
        run = await _respond(
            [
                _completed(
                    "resp_1",
                    usage=_usage(
                        input=100,
                        output=50,
                        total=150,
                        input_details={"cached_tokens": 20, "cache_write_tokens": 30},
                        reasoning=10,
                    ),
                )
            ]
        )

        [tokens] = run.usage
        assert tokens.prompt_tokens == 100
        assert tokens.completion_tokens == 50
        assert tokens.total_tokens == 150
        assert tokens.cache_read_input_tokens == 20
        # Both cache buckets sit inside input_tokens, so the totals stay as sent.
        assert tokens.cache_creation_input_tokens == 30
        assert tokens.reasoning_tokens == 10

    @pytest.mark.asyncio
    async def test_token_usage_metrics_without_a_cache_write_count(self):
        """A server without prompt caching omits the field entirely."""
        run = await _respond([_completed("resp_1", usage=_usage(input=100, output=50, total=150))])

        [tokens] = run.usage
        assert tokens.cache_creation_input_tokens == 0


# ---------------------------------------------------------------------------
# Response events: function calls
# ---------------------------------------------------------------------------


class TestResponseEventsFunctionCalls:
    @pytest.mark.asyncio
    async def test_function_call_sequence(self):
        run = await _respond(
            [
                {
                    "type": "response.output_item.added",
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "name": "get_weather",
                        "call_id": "call_1",
                    },
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "delta": '{"loc',
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "fc_1",
                    "delta": 'ation": "SF"}',
                },
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_1",
                    "arguments": '{"location": "SF"}',
                },
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "id": "fc_1",
                        "name": "get_weather",
                        "call_id": "call_1",
                        "arguments": '{"location": "SF"}',
                    },
                },
                _completed("resp_1"),
            ]
        )

        [call] = run.function_calls
        assert call.function_name == "get_weather"
        assert call.tool_call_id == "call_1"
        assert call.arguments == {"location": "SF"}


# ---------------------------------------------------------------------------
# Response events: errors
# ---------------------------------------------------------------------------


class TestResponseEventsErrors:
    @pytest.mark.asyncio
    async def test_response_incomplete_reports_reason_and_usage(self):
        run = await _respond(
            [
                {
                    "type": "response.incomplete",
                    "response": {
                        "id": "resp_1",
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                        "usage": _usage(input=12, output=50, total=62),
                    },
                },
            ]
        )

        [message] = run.errors
        assert "max_output_tokens" in message
        [tokens] = run.usage
        assert tokens.prompt_tokens == 12
        assert tokens.completion_tokens == 50

    @pytest.mark.asyncio
    async def test_response_failed_pushes_error(self):
        run = await _respond(
            [
                {
                    "type": "response.failed",
                    "response": {
                        "id": "resp_1",
                        "status": "failed",
                        "error": {"code": "server_error", "message": "The model failed to respond"},
                    },
                },
            ]
        )

        [message] = run.errors
        assert "The model failed to respond" in message

    @pytest.mark.asyncio
    async def test_response_incomplete_pushes_error(self):
        run = await _respond(
            [
                {
                    "type": "response.incomplete",
                    "response": {"id": "resp_1", "incomplete_details": None},
                }
            ]
        )

        assert len(run.errors) == 1

    @pytest.mark.asyncio
    async def test_previous_response_not_found_retries_with_full_context(self):
        run = await _run(
            _service(),
            [_turn(_user("hi")), _turn(_user("hi"), _assistant("Hello"), _user("go"))],
            FakeResponsesWebsocket(
                _answer("resp_1", "Hello"),
                [
                    _error(
                        "previous_response_not_found",
                        "Previous response with id 'resp_1' not found.",
                    )
                ],
                _answer("resp_2", "fine"),
            ),
        )

        assert len(run.connections) == 1
        incremental, retry = run.requests[1:]
        assert incremental["previous_response_id"] == "resp_1"
        assert "previous_response_id" not in retry
        assert len(retry["input"]) == 3
        assert run.texts == ["Hello", "fine"]
        assert run.errors == []

    @pytest.mark.asyncio
    async def test_connection_limit_reached_reconnects_and_retries_with_full_context(self):
        first = FakeResponsesWebsocket(
            _answer("resp_1", "Hello"),
            [_error("websocket_connection_limit_reached", "Connection limit reached.")],
            # Would answer a retry sent on this connection.
            _answer("resp_2", "same connection"),
        )
        second = FakeResponsesWebsocket(_answer("resp_2", "fine"))
        run = await _run(
            _service(),
            [_turn(_user("hi")), _turn(_user("hi"), _assistant("Hello"), _user("go"))],
            first,
            second,
        )

        assert run.connections == [first, second]
        assert first.closed
        assert first.requests[1]["previous_response_id"] == "resp_1"
        [retry] = second.requests
        assert "previous_response_id" not in retry
        assert len(retry["input"]) == 3
        assert run.texts == ["Hello", "fine"]

    @pytest.mark.asyncio
    async def test_generic_error_pushes_error(self):
        run = await _respond([_error("server_error", "Internal server error")])

        [message] = run.errors
        assert "Internal server error" in message


class TestResponseEventsEmpty:
    """A response that completes with no text and no function call is reported."""

    async def _respond(self, *replies):
        with patch("pipecat.services.openai.responses.llm.logger") as mock_logger:
            run = await _respond(*replies)
        warnings = [
            call.args[0]
            for call in mock_logger.warning.call_args_list
            if "no text or function call" in call.args[0]
        ]
        return run, warnings

    @staticmethod
    def _completed(output):
        return {
            "type": "response.completed",
            "response": {"id": "resp_1", "model": "gpt-5.4-mini", "output": output},
        }

    @pytest.mark.asyncio
    async def test_reasoning_only_response_pushes_error(self):
        run, [warning] = await self._respond(
            _answer("resp_0", "answer 0"),
            [self._completed([{"type": "reasoning", "id": "rs_1", "summary": []}])],
        )

        [message] = run.errors
        assert "resp_1" in message
        assert "['reasoning']" in warning
        assert "incremental: True" in warning

    @pytest.mark.asyncio
    async def test_refusal_is_named_in_the_warning(self):
        run, [warning] = await self._respond(
            [
                self._completed(
                    [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "refusal", "refusal": "I can't help with that."}],
                        }
                    ]
                )
            ],
        )

        assert len(run.errors) == 1
        assert "['message[refusal]']" in warning
        assert "incremental: False" in warning

    @pytest.mark.asyncio
    async def test_whitespace_only_text_pushes_error(self):
        run, _ = await self._respond([_delta(" \n"), self._completed([])])

        assert len(run.errors) == 1

    @pytest.mark.asyncio
    async def test_text_response_pushes_no_error(self):
        run, warnings = await self._respond([_delta("Hello"), self._completed([])])

        assert run.errors == []
        assert warnings == []

    @pytest.mark.asyncio
    async def test_function_call_only_response_pushes_no_error(self):
        call = {
            "type": "function_call",
            "id": "fc_1",
            "name": "end_session",
            "call_id": "call_1",
            "arguments": "{}",
        }
        run, _ = await self._respond(
            [
                {"type": "response.output_item.added", "item": {**call, "arguments": ""}},
                {"type": "response.output_item.done", "item": call},
                self._completed([call]),
            ]
        )

        assert run.errors == []
        assert [fc.function_name for fc in run.function_calls] == ["end_session"]


# ---------------------------------------------------------------------------
# Response lanes
# ---------------------------------------------------------------------------


class TestResponseLanes:
    @pytest.mark.asyncio
    async def test_next_response_does_not_wait_for_an_abandoned_one(self):
        """A cancelled response is abandoned on its lane; the next goes out at
        once on another, continuing from the last completed response, and the
        abandoned response's events are discarded."""
        first = [_user("hi")]
        later = [*first, _assistant("Hello"), _user("go")]
        last = [*later, _assistant("fresh"), _user("more")]
        connection = FakeResponsesWebsocket(
            [_created("resp_1"), *_answer("resp_1", "Hello")],
            [_created("resp_2")],
            [
                _delta("stale", "lane-1"),
                _created("resp_3"),
                _completed("resp_2", [_output_message("stale")], "lane-1"),
                *_answer("resp_3", "fresh"),
            ],
            _answer("resp_4", "done"),
        )

        run = await _run(
            _service(),
            [_turn(*first), *_interrupted(*later), _turn(*later), _turn(*last)],
            connection,
        )

        requests = run.requests
        assert [r["type"] for r in requests] == ["response.create"] * 4
        assert [r["stream_id"] for r in requests] == ["lane-0", "lane-1", "lane-2", "lane-0"]
        assert requests[2]["previous_response_id"] == "resp_1"
        assert requests[3]["previous_response_id"] == "resp_3"
        assert run.texts == ["Hello", "fresh", "done"]

    @pytest.mark.asyncio
    async def test_responses_alternate_lanes(self):
        """Each response goes on a lane other than the previous response's."""
        run = await _respond(
            _answer("resp_1", "answer 0"),
            _answer("resp_2", "answer 1"),
            _answer("resp_3", "answer 2"),
        )

        requests = run.requests
        assert [r["stream_id"] for r in requests] == ["lane-0", "lane-1", "lane-0"]
        assert [r.get("previous_response_id") for r in requests] == [None, "resp_1", "resp_2"]

    @pytest.mark.asyncio
    async def test_cancellation_keeps_the_connection(self):
        """A cancelled response is abandoned on its lane, with no request to
        the server, and the connection is kept."""
        connection = FakeResponsesWebsocket([], _answer("resp_2", "Hello"))

        run = await _run(_service(), [*_interrupted(_user("hi")), _turn(_user("hi"))], connection)

        assert run.connections == [connection]
        assert [m["type"] for m in connection.sent] == ["response.create"] * 2
        assert [r["stream_id"] for r in connection.requests] == ["lane-0", "lane-1"]
        assert run.texts == ["Hello"]

    @pytest.mark.asyncio
    async def test_an_abandoned_responses_error_is_not_reported(self):
        """An abandoned response's events are discarded, and its last one frees its lane."""
        connection = FakeResponsesWebsocket(
            [],
            [
                _error("server_error", "stale", "lane-0"),
                *_answer("resp_1", "Hello"),
            ],
            _answer("resp_2", "again"),
        )
        later = [_user("hi"), _assistant("Hello"), _user("go")]

        run = await _run(
            _service(),
            [*_interrupted(_user("hi")), _turn(_user("hi")), _turn(*later)],
            connection,
        )

        assert run.errors == []
        assert [r["stream_id"] for r in connection.requests] == ["lane-0", "lane-1", "lane-0"]

    @pytest.mark.asyncio
    async def test_every_lane_taken_reconnects(self):
        """With every lane holding an abandoned response or the previous
        response, the connection is closed, which ends the abandoned ones."""
        later = [_user("hi"), _assistant("Hello"), _user("go")]
        # The last reply would answer a request sent on the first connection.
        first = FakeResponsesWebsocket(
            _answer("resp_1", "Hello"), *[[]] * 15, _answer("resp_2", "same connection")
        )
        second = FakeResponsesWebsocket(_answer("resp_2", "fine"))
        abandoned = [frame for _ in range(15) for frame in _interrupted(*later)]

        run = await _run(_service(), [_turn(_user("hi")), *abandoned, _turn(*later)], first, second)

        assert [r["stream_id"] for r in first.requests] == [f"lane-{i}" for i in range(16)]
        assert run.connections == [first, second]
        assert first.closed
        [request] = second.requests
        assert request["stream_id"] == "lane-0"
        assert "previous_response_id" not in request


# ---------------------------------------------------------------------------
# Connection lifecycle
# ---------------------------------------------------------------------------


class TestConnectionLifecycle:
    @pytest.mark.asyncio
    async def test_connects_with_the_api_key(self):
        run = await _run(_service(), [], FakeResponsesWebsocket())

        [connection] = run.connections
        assert connection.uri == "wss://api.openai.com/v1/responses"
        assert connection.headers == {"Authorization": "Bearer test-key"}

    @pytest.mark.asyncio
    async def test_dropped_connection_reconnects_and_retries_with_full_context(self):
        first = FakeResponsesWebsocket(
            _answer("resp_1", "Hello"), [ConnectionClosedError(None, None)]
        )
        second = FakeResponsesWebsocket(_answer("resp_2", "fine"))
        run = await _run(
            _service(),
            [_turn(_user("hi")), _turn(_user("hi"), _assistant("Hello"), _user("go"))],
            first,
            second,
        )

        assert run.connections == [first, second]
        assert first.closed
        [retry] = second.requests
        assert "previous_response_id" not in retry
        assert len(retry["input"]) == 3
        assert run.texts == ["Hello", "fine"]

    @pytest.mark.asyncio
    async def test_inference_fails_when_no_connection_can_be_established(self):
        service = _service(reconnect_backoff_min_wait=0.01, reconnect_backoff_max_wait=0.01)
        refused = [ConnectionRefusedError("refused") for _ in range(10)]

        run = await _run(service, [_turn(_user("hi"))], *refused)

        assert run.connections == []
        assert any("failed to establish WebSocket connection" in e for e in run.errors)


class TestReasoningConfig:
    def test_config_accepts_object(self):
        c = OpenAIResponsesLLMService.ReasoningConfig(effort="high", summary="detailed")
        assert c.effort == "high"
        assert c.summary == "detailed"

    def test_config_forward_compat_effort(self):
        """Forward compat: an unknown effort string passes through (`| str`)."""
        c = OpenAIResponsesLLMService.ReasoningConfig(effort="ultra")
        assert c.effort == "ultra"


async def _requests(settings=None, count=1) -> list[dict]:
    """The requests of ``count`` out-of-band inferences run with the given settings."""
    with fake_responses_client(*[SimpleNamespace(output_text="ok")] * count) as client:
        service = _service(settings=settings)
    for _ in range(count):
        await service.run_inference(LLMContext(messages=[_user("hi")]))
    return client.requests


async def _params(settings=None) -> dict:
    """The request of one out-of-band inference run with the given settings."""
    [request] = await _requests(settings)
    return request


class TestReasoningParams:
    @pytest.mark.asyncio
    async def test_default_model_gets_no_reasoning(self):
        """The default model (gpt-4.1) does not reason, so no reasoning param is set."""
        params = await _params()
        assert "reasoning" not in params
        assert "include" not in params

    @pytest.mark.asyncio
    async def test_original_gpt_5_gets_minimal(self):
        """The original gpt-5 models reason before most replies and reject "none"."""
        for model in ("gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5-2025-08-07"):
            params = await _params(OpenAIResponsesLLMService.Settings(model=model))
            assert params["reasoning"] == {"effort": "minimal"}, model
            assert "include" not in params

    @pytest.mark.asyncio
    async def test_later_models_get_none(self):
        """From gpt-5.1 on, most models can skip reasoning entirely."""
        for model in ("gpt-5.1", "gpt-5.4-mini", "gpt-5.5", "gpt-5.6-sol", "gpt-6-luna"):
            params = await _params(OpenAIResponsesLLMService.Settings(model=model))
            assert params["reasoning"] == {"effort": "none"}, model
            assert "include" not in params

    @pytest.mark.asyncio
    async def test_models_that_must_reason_get_their_lowest_effort(self):
        """Models that reject "none" get the lowest effort they accept."""
        for model, effort in (
            ("gpt-6-astra", "low"),
            ("gpt-6.1-sol", "low"),
            ("gpt-6.2-sol-healthcare", "low"),
            ("o3", "low"),
            ("gpt-5.5-pro", "medium"),
            ("gpt-5-pro", "high"),
        ):
            params = await _params(OpenAIResponsesLLMService.Settings(model=model))
            assert params["reasoning"] == {"effort": effort}, model

    @pytest.mark.asyncio
    async def test_unlisted_models_run_at_openais_default(self):
        """Only listed models get an effort, so a model is never sent one it rejects."""
        for model in ("gpt-6.2", "gpt-5-codex", "gpt-4.1", "gpt-5-chat-latest"):
            params = await _params(OpenAIResponsesLLMService.Settings(model=model))
            assert "reasoning" not in params, model

    @pytest.mark.asyncio
    async def test_reasoning_in_extra_replaces_the_default(self):
        """Reasoning passed through extra wins over the lowest-effort default."""
        params = await _params(
            OpenAIResponsesLLMService.Settings(
                model="gpt-5-mini", extra={"reasoning": {"effort": "low"}}
            )
        )
        assert params["reasoning"] == {"effort": "low"}

    @pytest.mark.asyncio
    async def test_the_applied_default_is_logged_once_per_model(self):
        """The developer learns what Pipecat sent, and when to change it, once per model."""
        service = _service(settings=OpenAIResponsesLLMService.Settings(model="gpt-5-mini"))
        frames = [
            _turn(_user("hi")),
            _turn(_user("hi")),
            LLMUpdateSettingsFrame(delta=OpenAIResponsesLLMService.Settings(model="gpt-5-nano")),
            _turn(_user("hi")),
        ]
        connection = FakeResponsesWebsocket(*[_answer(f"resp_{i}", "ok") for i in range(3)])
        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await _run(service, frames, connection)
        messages = [
            call.args[0]
            for call in mock_logger.info.call_args_list + mock_logger.warning.call_args_list
            if "thinking default" in call.args[0]
        ]
        assert len(messages) == 2
        assert "to gpt-5-mini," in messages[0]
        assert "multistep reasoning" in messages[0]
        assert "set `reasoning` in OpenAIResponsesLLMService.Settings" in messages[0]
        assert "to gpt-5-nano," in messages[1]
        assert [r["reasoning"] for r in connection.requests] == [{"effort": "minimal"}] * 3

    @pytest.mark.asyncio
    async def test_an_unlisted_reasoning_model_is_warned_about_once(self):
        """A reasoning model without a default may reason before replying, so the developer hears."""
        settings = OpenAIResponsesLLMService.Settings(model="gpt-6.2")
        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await _requests(settings, count=2)
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_called_once()
        assert "no thinking default for gpt-6.2" in mock_logger.warning.call_args.args[0]

    @pytest.mark.asyncio
    async def test_nothing_is_logged_for_a_model_that_doesnt_reason(self):
        """Models without reasoning have no latency to recover."""
        for model in ("gpt-4.1", "gpt-5-chat-latest", "my-azure-deployment"):
            with patch("pipecat.services.llm_service.logger") as mock_logger:
                await _params(OpenAIResponsesLLMService.Settings(model=model))
            mock_logger.info.assert_not_called()
            mock_logger.warning.assert_not_called()

    @pytest.mark.asyncio
    async def test_nothing_is_logged_when_reasoning_is_configured(self):
        """An explicit setting is the developer's choice, and needs no comment."""
        settings = OpenAIResponsesLLMService.Settings(
            model="gpt-6.2",
            reasoning=OpenAIResponsesLLMService.ReasoningConfig(effort="low"),
        )
        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await _params(settings)
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()

    @pytest.mark.asyncio
    async def test_use_provider_thinking_default_runs_at_openais_default(self):
        """The setting sends no default and logs the reason at DEBUG."""
        settings = OpenAIResponsesLLMService.Settings(
            model="gpt-5.5", use_provider_thinking_default=True
        )
        with patch("pipecat.services.llm_service.logger") as mock_logger:
            requests = await _requests(settings, count=2)
        assert "reasoning" not in requests[0]
        mock_logger.debug.assert_called_once()
        assert (
            "use_provider_thinking_default is set, so gpt-5.5 runs"
            in mock_logger.debug.call_args.args[0]
        )
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()

    @pytest.mark.asyncio
    async def test_use_provider_thinking_default_on_a_model_that_doesnt_reason_logs_nothing(self):
        """A model without reasoning has no default to skip."""
        settings = OpenAIResponsesLLMService.Settings(
            model="gpt-4.1", use_provider_thinking_default=True
        )
        with patch("pipecat.services.llm_service.logger") as mock_logger:
            await _params(settings)
        mock_logger.debug.assert_not_called()
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()

    @pytest.mark.asyncio
    async def test_gpt_6_1_sol_explicit_effort_honored(self):
        """An explicit effort on gpt-6.1-sol reaches the request unchanged."""
        params = await _params(
            OpenAIResponsesLLMService.Settings(
                model="gpt-6.1-sol",
                reasoning=OpenAIResponsesLLMService.ReasoningConfig(effort="low"),
            )
        )
        assert params["reasoning"] == {"effort": "low"}
        assert params["include"] == ["reasoning.encrypted_content"]

    @pytest.mark.asyncio
    async def test_gpt5_chat_variant_left_untouched(self):
        """The non-reasoning gpt-5-chat variant is excluded from the default-off logic."""
        params = await _params(OpenAIResponsesLLMService.Settings(model="gpt-5-chat-latest"))
        assert "reasoning" not in params

    @pytest.mark.asyncio
    async def test_explicit_reasoning_overrides_default(self):
        """An explicit config is honored as-is (not replaced by the none default)."""
        params = await _params(
            OpenAIResponsesLLMService.Settings(
                model="gpt-5.5",
                reasoning=OpenAIResponsesLLMService.ReasoningConfig(effort="high", summary="auto"),
            )
        )
        assert params["reasoning"] == {"effort": "high", "summary": "auto"}
        assert params["include"] == ["reasoning.encrypted_content"]

    @pytest.mark.asyncio
    async def test_reasoning_mode_is_passed_through(self):
        """`mode` reaches the request alongside `effort`."""
        params = await _params(
            OpenAIResponsesLLMService.Settings(
                model="gpt-5.6-sol",
                reasoning=OpenAIResponsesLLMService.ReasoningConfig(effort="low", mode="pro"),
            )
        )
        assert params["reasoning"] == {"effort": "low", "mode": "pro"}

    @pytest.mark.asyncio
    async def test_empty_reasoning_config_falls_back_to_default(self):
        """An all-unset config is treated as unconfigured."""
        params = await _params(
            OpenAIResponsesLLMService.Settings(
                model="gpt-5-mini",
                reasoning=OpenAIResponsesLLMService.ReasoningConfig(),
            )
        )
        assert params["reasoning"] == {"effort": "minimal"}
        assert "include" not in params


class TestModelSupportsReasoning:
    """Whether a model reasons decides what the service says about its reasoning.

    A model that can reason gets a note when it runs at OpenAI's default, and
    one known not to reason gets an error when reasoning is configured for it.
    An unrecognized model gets neither.
    """

    async def _logs(self, model) -> tuple[bool, bool]:
        """Whether the model is said to reason, and whether it is said not to."""
        with (
            patch("pipecat.services.llm_service.logger") as llm_logger,
            patch("pipecat.services.openai.responses.llm.logger") as responses_logger,
        ):
            await _params(
                OpenAIResponsesLLMService.Settings(model=model, use_provider_thinking_default=True)
            )
            await _params(
                OpenAIResponsesLLMService.Settings(
                    model=model, reasoning=OpenAIResponsesLLMService.ReasoningConfig(effort="high")
                )
            )
        reasons = any(
            "use_provider_thinking_default is set" in call.args[0]
            for call in llm_logger.debug.call_args_list
        )
        does_not_reason = any(
            "does not support reasoning" in call.args[0]
            for call in responses_logger.error.call_args_list
        )
        return reasons, does_not_reason

    @pytest.mark.asyncio
    async def test_reasoning_capable_models(self):
        """The o-series and the mainline gpt series from gpt-5 onward reason."""
        for model in ("gpt-5", "gpt-5.4", "gpt-5.5", "gpt-6", "gpt-7.1", "o1", "o3", "o4-mini"):
            assert await self._logs(model) == (True, False), model

    @pytest.mark.asyncio
    async def test_known_non_reasoning_models(self):
        """gpt-4.x and earlier, plus the gpt-5-chat variant, don't reason."""
        for model in ("gpt-4.1", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo", "gpt-5-chat-latest"):
            assert await self._logs(model) == (False, True), model

    @pytest.mark.asyncio
    async def test_unrecognized_models_are_unknown(self):
        """An unrecognized model is left alone either way."""
        for model in ("some-custom-model", "llama-3", "mistral-large"):
            assert await self._logs(model) == (False, False), model


class TestReasoningUnsupportedWarning:
    """Reasoning configured on a model that can't use it should log a clear error."""

    async def _errors(self, model, count=1):
        settings = OpenAIResponsesLLMService.Settings(
            model=model,
            reasoning=OpenAIResponsesLLMService.ReasoningConfig(effort="high"),
        )
        with patch("pipecat.services.openai.responses.llm.logger") as mock_logger:
            await _requests(settings, count=count)
        return [call.args[0] for call in mock_logger.error.call_args_list]

    @pytest.mark.asyncio
    async def test_warns_on_known_non_reasoning_model(self):
        [message] = await self._errors("gpt-4.1")
        assert "does not support reasoning" in message

    @pytest.mark.asyncio
    async def test_warns_once_per_model(self):
        assert len(await self._errors("gpt-4.1", count=2)) == 1

    @pytest.mark.asyncio
    async def test_no_warning_on_reasoning_capable_model(self):
        assert await self._errors("gpt-5.5") == []

    @pytest.mark.asyncio
    async def test_no_warning_on_unrecognized_model(self):
        """We can't be sure an unrecognized model lacks reasoning, so stay quiet."""
        assert await self._errors("some-custom-model") == []


# ---------------------------------------------------------------------------
# Response events: reasoning
# ---------------------------------------------------------------------------


class TestResponseEventsReasoning:
    @pytest.mark.asyncio
    async def test_summary_streamed_and_reasoning_item_persisted(self):
        run = await _respond(
            [
                {
                    "type": "response.output_item.added",
                    "item": {"type": "reasoning", "id": "rs_1"},
                },
                {"type": "response.reasoning_summary_text.delta", "delta": "Think"},
                {"type": "response.reasoning_summary_text.delta", "delta": "ing..."},
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [{"type": "summary_text", "text": "Thinking..."}],
                        "encrypted_content": "ENCRYPTED",
                    },
                },
                _completed("resp_1"),
            ]
        )

        pushed = run.down
        # Thought frames bracket the streamed summary: start, text, text, end.
        assert sum(isinstance(f, LLMThoughtStartFrame) for f in pushed) == 1
        assert [f.text for f in pushed if isinstance(f, LLMThoughtTextFrame)] == ["Think", "ing..."]
        assert sum(isinstance(f, LLMThoughtEndFrame) for f in pushed) == 1

        # The reasoning item is persisted for round-tripping, with its encrypted
        # content, via an LLMMessagesAppendFrame.
        [append_frame] = [f for f in pushed if isinstance(f, LLMMessagesAppendFrame)]
        [stored] = append_frame.messages
        assert isinstance(stored, LLMSpecificMessage)
        assert stored.message == {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Thinking..."}],
            "encrypted_content": "ENCRYPTED",
        }

    @pytest.mark.asyncio
    async def test_reasoning_without_encrypted_content_not_persisted(self):
        """No encrypted content (e.g. effort='none') → nothing to round-trip."""
        run = await _respond(
            [
                {
                    "type": "response.output_item.done",
                    "item": {"type": "reasoning", "id": "rs_1", "summary": []},
                },
                _completed("resp_1"),
            ]
        )

        assert not [f for f in run.down if isinstance(f, LLMMessagesAppendFrame)]


# ---------------------------------------------------------------------------
# retry_on_timeout
# ---------------------------------------------------------------------------


class TestRetryOnTimeout:
    @pytest.mark.asyncio
    async def test_silent_response_is_retried_on_a_new_connection(self):
        # The first connection answers too late, and would answer a retry sent on it.
        first = FakeResponsesWebsocket(
            [0.5, *_answer("resp_0", "late")], _answer("resp_0", "same connection")
        )
        second = FakeResponsesWebsocket(_answer("resp_1", "hi"))
        service = _service(retry_on_timeout=True, retry_timeout_secs=0.05)

        run = await _run(service, [_turn(_user("hi"))], first, second)

        assert run.connections == [first, second]
        assert first.closed
        assert len(first.requests) == len(second.requests) == 1
        assert run.texts == ["hi"]

    @pytest.mark.asyncio
    async def test_response_created_alone_does_not_close_the_window(self):
        """An acknowledged-but-silent response is exactly what retrying is for."""
        first = FakeResponsesWebsocket([_created("resp_1"), 0.5, *_answer("resp_1", "late")])
        second = FakeResponsesWebsocket(_answer("resp_2", "hi"))
        service = _service(retry_on_timeout=True, retry_timeout_secs=0.05)

        run = await _run(service, [_turn(_user("hi"))], first, second)

        assert run.connections == [first, second]
        assert run.texts == ["hi"]

    @pytest.mark.asyncio
    async def test_response_in_progress_does_not_close_the_window(self):
        """The server sends response.in_progress right after response.created;
        it carries no output, so a silent response must still be retried."""
        from pipecat.services.openai.responses.llm import _ResponseTimeoutError

        service = _make_service()
        service._websocket = _ws_script(
            {"type": "response.created", "response": {"id": "resp_1"}},
            {"type": "response.in_progress", "response": {"id": "resp_1"}},
        )

        with pytest.raises(_ResponseTimeoutError):
            await asyncio.wait_for(
                service._receive_response_events(MagicMock(spec=LLMContext), [], 0.05),
                timeout=2,
            )

    @pytest.mark.asyncio
    async def test_message_item_without_output_does_not_close_the_window(self):
        """A message item announced before its first delta is not yet output."""
        from pipecat.services.openai.responses.llm import _ResponseTimeoutError

        service = _make_service()
        service.stop_ttfb_metrics = AsyncMock()
        service._websocket = _ws_script(
            {"type": "response.created", "response": {"id": "resp_1"}},
            {"type": "response.in_progress", "response": {"id": "resp_1"}},
            {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
            {"type": "response.content_part.added", "item_id": "msg_1"},
        )

        with pytest.raises(_ResponseTimeoutError):
            await asyncio.wait_for(
                service._receive_response_events(MagicMock(spec=LLMContext), [], 0.05),
                timeout=2,
            )

    @pytest.mark.asyncio
    async def test_function_call_item_closes_the_window(self):
        """A function call is output: once announced, a stall must not re-issue it."""
        service = _make_service()
        service.stop_ttfb_metrics = AsyncMock()
        service.stop_ttfat_metrics = AsyncMock()
        service.start_llm_usage_metrics = AsyncMock()
        service.run_function_calls = AsyncMock()
        service._websocket = _ws_script(
            {"type": "response.created", "response": {"id": "resp_1"}},
            {"type": "response.in_progress", "response": {"id": "resp_1"}},
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "id": "fc_1", "name": "f", "call_id": "c1"},
            },
            0.15,  # longer than the timeout below
            {"type": "response.function_call_arguments.done", "item_id": "fc_1", "arguments": "{}"},
            {"type": "response.completed", "response": {"id": "resp_1", "model": "gpt-4.1"}},
        )

        await service._receive_response_events(MagicMock(spec=LLMContext), [], 0.05)

        service.run_function_calls.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reasoning_item_closes_the_window(self):
        """A finished reasoning item is appended to the context, so it is output."""
        service = _make_service()
        service.start_llm_usage_metrics = AsyncMock()
        service._append_reasoning_message = AsyncMock()
        service._websocket = _ws_script(
            {"type": "response.created", "response": {"id": "resp_1"}},
            {"type": "response.in_progress", "response": {"id": "resp_1"}},
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "encrypted_content": "x",
                },
            },
            0.15,  # longer than the timeout below
            {"type": "response.completed", "response": {"id": "resp_1", "model": "gpt-4.1"}},
        )

        await service._receive_response_events(MagicMock(spec=LLMContext), [], 0.05)

        service._append_reasoning_message.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_timeout_when_not_requested(self):
        service = _service(retry_timeout_secs=0.05)

        run = await _run(
            service,
            [_turn(_user("hi"))],
            FakeResponsesWebsocket([0.1, *_answer("resp_1", "hi")]),
        )

        assert len(run.requests) == 1
        assert run.texts == ["hi"]

    @pytest.mark.asyncio
    async def test_first_output_makes_the_wait_unbounded(self):
        """Once content is downstream, a stall must not abandon the response."""
        service = _service(retry_on_timeout=True, retry_timeout_secs=0.05)

        run = await _run(
            service,
            [_turn(_user("hi"))],
            # The stall is longer than the timeout.
            FakeResponsesWebsocket([_delta("hi"), 0.15, _completed("resp_1")]),
            FakeResponsesWebsocket(_answer("resp_2", "retried")),
        )

        assert len(run.requests) == 1
        assert run.texts == ["hi"]

    @pytest.mark.asyncio
    async def test_timeout_reconnects_and_retries_with_full_context(self):
        later = [_user("hi"), _assistant("Hello"), _user("go")]
        # The last reply would answer a retry sent on the first connection.
        first = FakeResponsesWebsocket(
            _answer("resp_1", "Hello"), [], _answer("resp_2", "same connection")
        )
        # The retry outlives the timeout: only the first attempt is bounded.
        second = FakeResponsesWebsocket([0.1, *_answer("resp_2", "fine")])
        service = _service(retry_on_timeout=True, retry_timeout_secs=0.05)

        run = await _run(service, [_turn(_user("hi")), _turn(*later)], first, second)

        assert first.requests[1]["previous_response_id"] == "resp_1"
        [retry] = second.requests
        assert "previous_response_id" not in retry
        assert retry["input"] == later
        assert run.texts == ["Hello", "fine"]
