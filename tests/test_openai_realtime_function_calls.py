#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for function calls in OpenAIRealtimeLLMService.

The API announces a call as a ``function_call`` item and sends its arguments in
``response.function_call_arguments.done``. It sends that event for a response
interrupted mid call too, with only the arguments streamed so far.
"""

import io
import json

import pytest
from loguru import logger

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

CALL_ID = "call_1"


def _event(payload: dict) -> events.ServerEvent:
    return events.parse_server_event(json.dumps(payload))


def _item_added() -> events.ServerEvent:
    return _event(
        {
            "type": "conversation.item.added",
            "event_id": "event_item",
            "item": {
                "id": "item_call",
                "object": "realtime.item",
                "type": "function_call",
                "status": "in_progress",
                "call_id": CALL_ID,
                "name": "check_availability",
                "arguments": "",
            },
        }
    )


def _arguments_done(arguments: str) -> events.ServerEvent:
    return _event(
        {
            "type": "response.function_call_arguments.done",
            "event_id": "event_args",
            "response_id": "resp_1",
            "item_id": "item_call",
            "output_index": 0,
            "call_id": CALL_ID,
            "arguments": arguments,
        }
    )


async def _run(arguments: str):
    """Announce a call, finish its arguments, and return the calls run and errors logged."""
    service = OpenAIRealtimeLLMService(api_key="test")
    service._context = LLMContext()
    calls = []

    async def _record_calls(function_calls):
        calls.extend(function_calls)

    service.run_function_calls = _record_calls
    await service._handle_evt_conversation_item_added(_item_added())

    errors = io.StringIO()
    handler_id = logger.add(errors, level="ERROR", format="{message}")
    try:
        await service._handle_evt_function_call_arguments_done(_arguments_done(arguments))
    finally:
        logger.remove(handler_id)
    return service, calls, errors.getvalue()


@pytest.mark.asyncio
async def test_a_function_call_runs_once_its_arguments_are_done():
    service, calls, errors = await _run('{"date": "2026-12-14"}')

    assert [(c.tool_call_id, c.function_name, c.arguments) for c in calls] == [
        (CALL_ID, "check_availability", {"date": "2026-12-14"})
    ]
    assert service._pending_function_calls == {}
    assert errors == ""


@pytest.mark.asyncio
async def test_a_call_cut_off_by_an_interruption_is_dropped_without_an_error():
    service, calls, errors = await _run('{"date": "2026-12')

    assert calls == []
    assert service._pending_function_calls == {}
    assert CALL_ID not in service._open_function_calls
    assert errors == ""
