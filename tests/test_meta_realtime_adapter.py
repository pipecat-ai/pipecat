#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The Muse Realtime Voice adapter: context to instructions, preseeded history and tools."""

import json

import pytest

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.meta_realtime_adapter import MetaRealtimeLLMAdapter
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.services.meta.realtime import events


def _history(params):
    return [(entry.role, entry.text) for entry in params["preseeded_history"]]


@pytest.mark.asyncio
async def test_settings_instruction_wins_over_a_context_system_message():
    context = LLMContext(
        [{"role": "system", "content": "From the context."}, {"role": "user", "content": "Hi"}]
    )
    with pytest.warns(DeprecationWarning):
        params = await MetaRealtimeLLMAdapter().get_llm_invocation_params(
            context, system_instruction="From the settings."
        )
    assert params["system_instruction"] == "From the settings."
    assert _history(params) == [("user", "Hi")]


@pytest.mark.asyncio
async def test_a_context_system_message_becomes_the_instructions():
    context = LLMContext([{"role": "system", "content": "Be brief."}])
    with pytest.warns(DeprecationWarning):
        params = await MetaRealtimeLLMAdapter().get_llm_invocation_params(context)
    assert params["system_instruction"] == "Be brief."
    assert _history(params) == []


@pytest.mark.asyncio
async def test_history_roles():
    context = LLMContext(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "developer", "content": "Speak English."},
            {"role": "system", "content": "Be warm."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Two"}, {"type": "text", "text": "parts"}],
            },
        ]
    )
    params = await MetaRealtimeLLMAdapter().get_llm_invocation_params(context)
    assert params["system_instruction"] is None
    assert _history(params) == [
        ("user", "Hi"),
        ("assistant", "Hello!"),
        ("developer", "Speak English."),
        ("developer", "Be warm."),
        ("user", "Two parts"),
    ]


@pytest.mark.asyncio
async def test_history_leaves_out_function_calls_and_async_tool_messages():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    context = LLMContext(
        [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Checking.", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"sunny": True})},
            async_tool_messages.build_started_message("c2"),
            async_tool_messages.build_intermediate_result_message("c2", '"half"'),
            async_tool_messages.build_final_result_message("c2", '"done"'),
            {"role": "assistant", "content": "It's sunny."},
        ]
    )
    params = await MetaRealtimeLLMAdapter().get_llm_invocation_params(context)
    assert _history(params) == [("user", "Weather?"), ("assistant", "It's sunny.")]


@pytest.mark.asyncio
async def test_history_leaves_out_provider_specific_and_empty_messages():
    adapter = MetaRealtimeLLMAdapter()
    context = LLMContext(
        [
            {"role": "user", "content": "Hi"},
            LLMSpecificMessage(llm=adapter.id_for_llm_specific_messages, message={"x": 1}),
            {"role": "assistant", "content": ""},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]},
        ]
    )
    params = await adapter.get_llm_invocation_params(context)
    assert _history(params) == [("user", "Hi")]


@pytest.mark.asyncio
async def test_history_keeps_the_newest_turns_that_fit():
    context = LLMContext(
        [
            {"role": "user", "content": "x" * 20_000},
            {"role": "assistant", "content": "y" * 20_000},
            {"role": "user", "content": "z" * 10},
        ]
    )
    params = await MetaRealtimeLLMAdapter().get_llm_invocation_params(context)
    assert _history(params) == [("assistant", "y" * 20_000), ("user", "z" * 10)]
    assert sum(len(e.text) for e in params["preseeded_history"]) <= events.MAX_HISTORY_CHARS


@pytest.mark.asyncio
async def test_tools_are_in_muse_format_with_their_schemas_as_given():
    properties = {
        "city": {"title": "City", "type": "string", "description": "Where."},
        "unit": {"anyOf": [{"type": "string", "enum": ["c", "f"]}, {"type": "null"}]},
        "days": {"type": "integer", "enum": [1, 3, 7]},
        "scores": {"type": "object", "additionalProperties": {"type": "number"}},
    }
    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="get_weather",
                description="Get the weather.",
                properties=properties,
                required=["city"],
            ),
            FunctionSchema(name="ping", description="", properties={}, required=[]),
        ]
    )
    params = await MetaRealtimeLLMAdapter().get_llm_invocation_params(LLMContext(tools=tools))
    assert params["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the weather.",
            "parameters": {"type": "object", "properties": properties, "required": ["city"]},
        },
        {"type": "function", "name": "ping"},
    ]


@pytest.mark.asyncio
async def test_built_in_tools_ride_along():
    adapter = MetaRealtimeLLMAdapter()
    assert (await adapter.get_llm_invocation_params(LLMContext()))["tools"] == []
    adapter.builtin_tools["cancel_task"] = FunctionSchema(
        name="cancel_task", description="Cancel a task.", properties={}, required=[]
    )
    without_tools = await adapter.get_llm_invocation_params(LLMContext())
    assert [t["name"] for t in without_tools["tools"]] == ["cancel_task"]
    tools = ToolsSchema(
        standard_tools=[FunctionSchema(name="f", description="", properties={}, required=[])]
    )
    with_tools = await adapter.get_llm_invocation_params(LLMContext(tools=tools))
    assert [t["name"] for t in with_tools["tools"]] == ["f", "cancel_task"]
