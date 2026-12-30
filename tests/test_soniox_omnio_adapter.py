#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Soniox Omnio LLM adapter.

The adapter converts the universal context and tool schemas into the parts of
Omnio's ``create`` message. It has no I/O, so these tests call it directly.
"""

import pytest

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.adapters.llm.services.soniox_omnio_adapter import (
    MAX_HISTORY_CHARS,
    MAX_HISTORY_ITEMS,
    SonioxOmnioLLMAdapter,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage

WEATHER = FunctionSchema(
    name="get_current_weather",
    description="Get the current weather.",
    properties={"location": {"type": "string"}},
    required=["location"],
)


def _tool_call_message(call_id: str) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "get_current_weather", "arguments": '{"location":"Pune"}'},
            }
        ],
    }


@pytest.fixture
def adapter() -> SonioxOmnioLLMAdapter:
    return SonioxOmnioLLMAdapter()


def test_provider_id(adapter):
    assert adapter.id_for_llm_specific_messages == "soniox-omnio"


def test_tools_convert_to_omnio_function_tools(adapter):
    tools = adapter.to_provider_tools_format(
        ToolsSchema(
            standard_tools=[WEATHER],
            custom_tools={AdapterType.OPENAI: [{"type": "web_search"}]},
        )
    )

    assert tools == [
        {
            "type": "function",
            "name": "get_current_weather",
            "description": "Get the current weather.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        }
    ]


@pytest.mark.asyncio
async def test_context_tools_reach_the_invocation_params(adapter):
    context = LLMContext([{"role": "user", "content": "Weather?"}], ToolsSchema([WEATHER]))

    params = await adapter.get_llm_invocation_params(context)

    assert [t["name"] for t in params["tools"]] == ["get_current_weather"]


@pytest.mark.asyncio
async def test_a_leading_system_message_becomes_the_instructions(adapter):
    context = LLMContext(
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi."}]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert params["instructions"] == "Be brief."
    assert params["history"] == [{"type": "user_input", "text": "Hi."}]


@pytest.mark.asyncio
async def test_a_settings_system_instruction_wins_over_the_context(adapter):
    context = LLMContext([{"role": "system", "content": "From context."}])

    params = await adapter.get_llm_invocation_params(context, system_instruction="From settings.")

    assert params["instructions"] == "From settings."
    assert params["history"] == []


@pytest.mark.asyncio
async def test_an_empty_context_has_no_instructions(adapter):
    params = await adapter.get_llm_invocation_params(LLMContext([]))

    assert params == {"instructions": None, "history": [], "tools": []}


@pytest.mark.asyncio
async def test_a_conversation_becomes_history_items(adapter):
    context = LLMContext(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Weather in Pune?"}]},
            {**_tool_call_message("call_1"), "content": "Let me check."},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 30}'},
            _tool_call_message("call_2"),
            {"role": "tool", "tool_call_id": "call_2", "content": "CANCELLED"},
            _tool_call_message("call_3"),
            {"role": "tool", "tool_call_id": "call_3", "content": "IN_PROGRESS"},
            {"role": "developer", "content": "The user is on the checkout page."},
            {"role": "system", "content": "The order shipped."},
            {"role": "assistant", "content": "It's 30 degrees."},
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    call = {"type": "tool_call", "name": "get_current_weather", "arguments": '{"location":"Pune"}'}
    assert params["history"] == [
        {"type": "user_input", "text": "Weather in Pune?"},
        {"type": "agent_output", "text": "Let me check."},
        {**call, "call_id": "call_1"},
        {"type": "tool_result", "call_id": "call_1", "output": '{"temp": 30}', "status": "ok"},
        {**call, "call_id": "call_2"},
        {"type": "tool_result", "call_id": "call_2", "output": "", "status": "cancelled"},
        {**call, "call_id": "call_3"},
        {"type": "event", "source": "system", "content": "The user is on the checkout page."},
        {"type": "event", "source": "system", "content": "The order shipped."},
        {"type": "agent_output", "text": "It's 30 degrees."},
    ]


@pytest.mark.asyncio
async def test_a_call_settled_with_an_unknown_outcome_reads_as_cancelled(adapter):
    context = LLMContext(
        [
            _tool_call_message("call_1"),
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": async_tool_messages.CANCELLED_CALL_RESULT,
            },
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert params["history"][-1] == {
        "type": "tool_result",
        "call_id": "call_1",
        "output": "",
        "status": "cancelled",
    }


@pytest.mark.asyncio
async def test_messages_without_a_history_form_are_skipped(adapter):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    context = LLMContext(
        [
            {"role": "user", "content": [image]},
            async_tool_messages.build_started_message("call_1"),
            {"role": "user", "content": "Hi."},
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert params["history"] == [{"type": "user_input", "text": "Hi."}]


@pytest.mark.asyncio
async def test_an_omnio_specific_message_is_a_history_item_as_is(adapter):
    context = LLMContext(
        [
            {"role": "user", "content": "Hi."},
            adapter.create_llm_specific_message({"type": "interruption"}),
            LLMSpecificMessage(llm="other", message={"role": "user", "content": "Ignored."}),
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert params["history"] == [{"type": "user_input", "text": "Hi."}, {"type": "interruption"}]


@pytest.mark.asyncio
async def test_history_keeps_the_most_recent_items_within_the_character_limit(adapter):
    half = "x" * (MAX_HISTORY_CHARS // 2)
    context = LLMContext(
        [
            {"role": "user", "content": "oldest"},
            {"role": "assistant", "content": half},
            {"role": "user", "content": half},
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert params["history"] == [
        {"type": "agent_output", "text": half},
        {"type": "user_input", "text": half},
    ]


@pytest.mark.asyncio
async def test_history_keeps_the_most_recent_items_within_the_item_limit(adapter):
    context = LLMContext(
        [{"role": "user", "content": str(i)} for i in range(MAX_HISTORY_ITEMS + 2)]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert len(params["history"]) == MAX_HISTORY_ITEMS
    assert params["history"][0] == {"type": "user_input", "text": "2"}


@pytest.mark.asyncio
async def test_truncated_history_drops_results_whose_call_was_dropped(adapter):
    two_calls = _tool_call_message("call_1")
    two_calls["tool_calls"].append({**two_calls["tool_calls"][0], "id": "call_2"})
    filler = [{"role": "user", "content": str(i)} for i in range(MAX_HISTORY_ITEMS - 3)]
    context = LLMContext(
        [
            two_calls,
            {"role": "tool", "tool_call_id": "call_1", "content": "one"},
            {"role": "tool", "tool_call_id": "call_2", "content": "two"},
            *filler,
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    history = params["history"]
    assert history[0]["type"] == "tool_call" and history[0]["call_id"] == "call_2"
    assert history[1] == {
        "type": "tool_result",
        "call_id": "call_2",
        "output": "two",
        "status": "ok",
    }
    assert len(history) == MAX_HISTORY_ITEMS - 1


def test_messages_for_logging_replace_binary_data(adapter):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 5000}}
    context = LLMContext([{"role": "user", "content": [image]}])

    logged = adapter.get_messages_for_logging(context)

    assert len(logged[0]["content"][0]["image_url"]["url"]) < 100
