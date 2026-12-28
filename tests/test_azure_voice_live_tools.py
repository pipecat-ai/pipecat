#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for function calls in AzureVoiceLiveLLMService.

Voice Live announces a call as a ``function_call`` item and sends its arguments
in ``response.function_call_arguments.done``; the service runs the call then.
The service sends each result to Voice Live from its ``FunctionCallResultFrame``,
and creates the response to it when the assistant aggregator asks. It answers a
cancelled call from its ``FunctionCallCancelFrame``.
"""

import asyncio
import json
from typing import Any

import pytest

from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    LLMContextFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams
from tests.azure_voice_live_helpers import (
    SESSION_UPDATED,
    VoiceLive,
    connected,
    response_created,
    response_done,
    voice_live_service,
)

CALL_ID = "call_1"


def _function_call_item(name: str = "get_current_weather") -> dict[str, Any]:
    return {
        "id": "item_call",
        "object": "realtime.item",
        "type": "function_call",
        "status": "in_progress",
        "call_id": CALL_ID,
        "name": name,
        "arguments": "",
    }


def _arguments_done(name: str | None, call_id: str = CALL_ID) -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.done",
        "event_id": "event_args",
        "response_id": "resp_1",
        "item_id": "item_call",
        "output_index": 0,
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps({"location": "Hyderabad", "format": "celsius"}),
    }


def _record_calls(live: VoiceLive) -> list[FunctionCallParams]:
    """Register ``get_current_weather`` and return the calls it gets."""
    calls: list[FunctionCallParams] = []

    async def get_current_weather(params: FunctionCallParams):
        calls.append(params)

    live.service.register_function("get_current_weather", get_current_weather)
    return calls


async def _model_calls_the_tool(live: VoiceLive):
    """Have the model call ``get_current_weather``, so Voice Live is waiting on the call.

    The tool keeps running: a test pushes the call's result or cancellation itself.
    """

    async def get_current_weather(params: FunctionCallParams):
        await asyncio.Event().wait()

    live.service.register_function("get_current_weather", get_current_weather)
    await live.socket.feed(
        {"type": "conversation.item.created", "event_id": "e1", "item": _function_call_item()},
        _arguments_done("get_current_weather"),
    )


async def _push(
    live: VoiceLive, context: LLMContext, direction: FrameDirection = FrameDirection.DOWNSTREAM
):
    await live.send(LLMContextFrame(context=context), direction)


def _result(*, is_final: bool = True) -> FunctionCallResultFrame:
    return FunctionCallResultFrame(
        function_name="get_current_weather",
        tool_call_id=CALL_ID,
        arguments={},
        result={"temp": 24},
        properties=FunctionCallResultProperties(is_final=is_final),
    )


@pytest.mark.parametrize(
    "name_in_arguments_event",
    ["get_current_weather", None],
    ids=["named", "name-from-item"],
)
@pytest.mark.asyncio
async def test_a_function_call_runs_once_its_arguments_are_done(name_in_arguments_event):
    """The call item is announced twice, by conversation.item.created and
    response.output_item.added, and runs once."""
    async with connected(voice_live_service()) as live:
        calls = _record_calls(live)
        await live.start_conversation(LLMContext())

        await live.socket.feed(
            {"type": "conversation.item.created", "event_id": "e1", "item": _function_call_item()},
            {
                "type": "response.output_item.added",
                "event_id": "e2",
                "response_id": "resp_1",
                "output_index": 0,
                "item": _function_call_item(),
            },
            _arguments_done(name_in_arguments_event),
        )
        await live.wait_for(lambda: bool(calls))

        # The call is settled once it runs: repeated arguments run nothing more.
        await live.socket.feed(_arguments_done(name_in_arguments_event))

        # One run, broadcast upstream and downstream.
        assert len(live.of_types(FunctionCallsStartedFrame)) == 2
        assert len(calls) == 1
        assert calls[0].function_name == "get_current_weather"
        assert calls[0].tool_call_id == CALL_ID
        assert calls[0].arguments == {"location": "Hyderabad", "format": "celsius"}


@pytest.mark.asyncio
async def test_arguments_for_an_unannounced_call_run_nothing():
    async with connected(voice_live_service()) as live:
        calls = _record_calls(live)
        await live.start_conversation(LLMContext())

        await live.socket.feed(_arguments_done("get_current_weather", call_id="call_unknown"))

        assert not live.of_types(FunctionCallsStartedFrame)
        assert calls == []


@pytest.mark.asyncio
async def test_a_tool_result_is_sent_and_answered():
    async with connected(voice_live_service()) as live:
        context = LLMContext()
        await live.start_conversation(context)
        await _model_calls_the_tool(live)

        await live.service.push_frame(_result())
        assert live.socket.tool_outputs() == [(CALL_ID, '{"temp": 24}')]
        assert live.socket.of_type("response.create") == []

        # The assistant aggregator records the result, then asks for a response.
        context.add_message({"role": "tool", "tool_call_id": CALL_ID, "content": '{"temp": 24}'})
        await _push(live, context, FrameDirection.UPSTREAM)

        assert live.socket.tool_outputs() == [(CALL_ID, '{"temp": 24}')]
        assert len(live.socket.of_type("response.create")) == 1


@pytest.mark.asyncio
async def test_a_cancelled_call_is_answered_as_cancelled():
    async with connected(voice_live_service()) as live:
        await live.start_conversation(LLMContext())
        await _model_calls_the_tool(live)

        await live.service.push_frame(
            FunctionCallCancelFrame(function_name="get_current_weather", tool_call_id=CALL_ID)
        )

        assert live.socket.tool_outputs() == [(CALL_ID, async_tool_messages.CANCELLED_CALL_RESULT)]
        assert live.socket.of_type("response.create") == []


@pytest.mark.asyncio
async def test_a_cancel_for_a_call_voice_live_is_not_waiting_on_sends_nothing():
    async with connected(voice_live_service()) as live:
        await live.start_conversation(LLMContext())

        await live.service.push_frame(
            FunctionCallCancelFrame(function_name="get_current_weather", tool_call_id=CALL_ID)
        )

        assert live.socket.sent == []


@pytest.mark.asyncio
async def test_an_async_tool_final_result_is_sent_like_a_regular_one():
    """The started marker needs nothing sent: Voice Live is already waiting on the call."""
    async with connected(voice_live_service()) as live:
        context = LLMContext()
        await live.start_conversation(context)
        await _model_calls_the_tool(live)

        context.add_message(async_tool_messages.build_started_message(CALL_ID))
        await _push(live, context)
        assert live.socket.tool_outputs() == []

        await live.service.push_frame(_result())
        context.add_message(async_tool_messages.build_final_result_message(CALL_ID, '{"temp": 24}'))
        await _push(live, context, FrameDirection.UPSTREAM)
        await live.socket.feed(response_created())
        await _push(live, context, FrameDirection.UPSTREAM)

        assert live.socket.tool_outputs() == [(CALL_ID, '{"temp": 24}')]
        assert len(live.socket.of_type("response.create")) == 1

        # The second ask found nothing new to answer, so no response waits for this one to finish.
        await live.socket.feed(response_done())
        assert len(live.socket.of_type("response.create")) == 1
        assert live.errors == []


@pytest.mark.asyncio
async def test_a_result_for_a_call_still_running_at_a_reset_goes_in_as_a_message():
    """The new session's conversation is set up with the call and the started marker as
    its output, so the result that arrives later has no call to answer."""
    async with connected(voice_live_service()) as live:
        context = LLMContext()
        await live.start_conversation(context)
        await _model_calls_the_tool(live)
        # The assistant aggregator records the call and that it is running.
        started = async_tool_messages.build_started_message(CALL_ID)
        context.add_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": CALL_ID,
                        "type": "function",
                        "function": {"name": "get_current_weather", "arguments": "{}"},
                    }
                ],
            }
        )
        context.add_message(started)

        await live.service.reset_conversation()
        await live.socket.feed(SESSION_UPDATED)
        assert live.socket.tool_outputs() == [(CALL_ID, started["content"])]

        await live.service.push_frame(_result())

        assert live.socket.tool_outputs() == [(CALL_ID, started["content"])]
        item = live.socket.of_type("conversation.item.create")[-1]["item"]
        assert (item["type"], item["role"]) == ("message", "system")
        payload = async_tool_messages.parse_message(
            {"role": "developer", "content": item["content"][0]["text"]}
        )
        assert payload is not None
        assert (payload.kind, payload.tool_call_id) == ("final", CALL_ID)
        assert json.loads(payload.result or "") == {"temp": 24}


@pytest.mark.asyncio
async def test_an_async_tool_intermediate_result_is_dropped_with_an_error():
    """Voice Live has no channel for streamed results."""
    async with connected(voice_live_service()) as live:
        context = LLMContext([async_tool_messages.build_started_message(CALL_ID)])
        await live.start_conversation(context)

        await live.service.push_frame(_result(is_final=False))
        await _push(live, context, FrameDirection.UPSTREAM)

        assert live.socket.tool_outputs() == []
        assert live.socket.of_type("response.create") == []
        assert len(live.errors) == 1
        assert "streamed" in live.errors[0].error
