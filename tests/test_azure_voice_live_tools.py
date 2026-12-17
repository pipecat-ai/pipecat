#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for function calls in AzureVoiceLiveLLMService.

Voice Live announces a call as a ``function_call`` item and sends its arguments
in ``response.function_call_arguments.done``; the service runs the call then.
Results come back through the context, either as regular tool messages or, for
tools registered with ``cancel_on_interruption=False``, as async-tool messages.
"""

import json
from typing import Any

import pytest

from pipecat.frames.frames import FunctionCallsStartedFrame, LLMContextFrame
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import FunctionCallParams
from tests.azure_voice_live_helpers import VoiceLive, connected, voice_live_service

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


async def _push(live: VoiceLive, context: LLMContext):
    await live.send(LLMContextFrame(context=context))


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

        context.add_message({"role": "tool", "tool_call_id": CALL_ID, "content": '{"temp": 24}'})
        await _push(live, context)

        assert live.socket.tool_outputs() == [(CALL_ID, '{"temp": 24}')]
        assert len(live.socket.of_type("response.create")) == 1


@pytest.mark.asyncio
async def test_an_async_tool_final_result_is_sent_like_a_regular_one():
    """The started marker needs nothing sent: Voice Live is already waiting on the call."""
    async with connected(voice_live_service()) as live:
        context = LLMContext([async_tool_messages.build_started_message(CALL_ID)])
        await live.start_conversation(context)

        await _push(live, context)
        assert live.socket.tool_outputs() == []

        context.add_message(async_tool_messages.build_final_result_message(CALL_ID, '{"temp": 24}'))
        await _push(live, context)
        await _push(live, context)

        assert live.socket.tool_outputs() == [(CALL_ID, '{"temp": 24}')]
        assert len(live.socket.of_type("response.create")) == 1
        assert live.errors == []


@pytest.mark.asyncio
async def test_an_async_tool_intermediate_result_is_dropped_with_an_error():
    """Voice Live has no channel for streamed results."""
    async with connected(voice_live_service()) as live:
        context = LLMContext([async_tool_messages.build_started_message(CALL_ID)])
        await live.start_conversation(context)

        context.add_message(
            async_tool_messages.build_intermediate_result_message(CALL_ID, '{"progress": 50}')
        )
        await _push(live, context)

        assert live.socket.tool_outputs() == []
        assert live.socket.of_type("response.create") == []
        assert len(live.errors) == 1
        assert "streamed" in live.errors[0].error
