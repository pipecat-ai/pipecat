#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Azure Voice Live LLM adapter.

The adapter converts the universal context and tool schemas into the shapes the
Voice Live API accepts. It has no I/O, so these tests call it directly.
"""

import json

import pytest

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.azure_voice_live_adapter import AzureVoiceLiveLLMAdapter
from pipecat.processors.aggregators.llm_context import LLMContext

WEATHER = FunctionSchema(
    name="get_current_weather",
    description="Get the current weather.",
    properties={"location": {"type": "string"}},
    required=["location"],
)


@pytest.fixture
def adapter() -> AzureVoiceLiveLLMAdapter:
    return AzureVoiceLiveLLMAdapter()


def test_provider_id(adapter):
    assert adapter.id_for_llm_specific_messages == "azure-voice-live"


def test_tools_convert_to_the_voice_live_shape(adapter):
    tools = adapter.to_provider_tools_format(ToolsSchema(standard_tools=[WEATHER]))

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
async def test_a_single_user_message_is_sent_as_one_item(adapter):
    context = LLMContext([{"role": "user", "content": "Hello there."}])

    params = await adapter.get_llm_invocation_params(context)

    assert len(params["messages"]) == 1
    item = params["messages"][0]
    assert item.role == "user"
    assert item.type == "message"
    assert item.content[0].type == "input_text"
    assert item.content[0].text == "Hello there."


@pytest.mark.asyncio
async def test_a_leading_system_message_becomes_the_session_instruction(adapter):
    context = LLMContext(
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi."}]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert params["system_instruction"] == "Be brief."
    assert len(params["messages"]) == 1
    assert params["messages"][0].content[0].text == "Hi."


@pytest.mark.asyncio
async def test_an_init_system_instruction_wins_over_the_context(adapter):
    context = LLMContext([{"role": "system", "content": "From context."}])

    params = await adapter.get_llm_invocation_params(context, system_instruction="From init.")

    assert params["system_instruction"] == "From init."


@pytest.mark.asyncio
async def test_a_system_only_context_sends_no_messages(adapter):
    context = LLMContext([{"role": "system", "content": "Be brief."}])

    params = await adapter.get_llm_invocation_params(context)

    assert params["messages"] == []
    assert params["system_instruction"] == "Be brief."


@pytest.mark.asyncio
async def test_an_empty_context_sends_nothing(adapter):
    params = await adapter.get_llm_invocation_params(LLMContext([]))

    assert params["messages"] == []
    assert params["system_instruction"] is None


@pytest.mark.asyncio
async def test_a_history_is_sent_as_an_item_for_each_message(adapter):
    context = LLMContext(
        [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
            {"role": "developer", "content": "Keep answers to one word."},
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert [
        (item.role, item.content[0].type, item.content[0].text) for item in params["messages"]
    ] == [
        ("user", "input_text", "What is the capital of France?"),
        ("assistant", "text", "Paris."),
        ("system", "input_text", "Keep answers to one word."),
    ]


@pytest.mark.asyncio
async def test_list_content_is_flattened_to_text(adapter):
    context = LLMContext(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is"},
                    {"type": "text", "text": "the time?"},
                ],
            }
        ]
    )

    params = await adapter.get_llm_invocation_params(context)

    assert params["messages"][0].content[0].text == "What is the time?"


def test_an_assistant_tool_call_becomes_a_function_call_item(adapter):
    message = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "function": {"name": "get_current_weather", "arguments": '{"location":"Pune"}'},
            }
        ],
    }

    (item,) = adapter.to_conversation_items(message)

    assert item.type == "function_call"
    assert item.call_id == "call_1"
    assert item.name == "get_current_weather"
    assert json.loads(item.arguments) == {"location": "Pune"}


def test_a_function_call_result_becomes_a_function_call_output_item(adapter):
    message = {"role": "tool", "tool_call_id": "call_1", "content": '{"temperature": 21}'}

    (item,) = adapter.to_conversation_items(message)

    assert item.type == "function_call_output"
    assert item.call_id == "call_1"
    assert item.output == '{"temperature": 21}'


@pytest.mark.asyncio
async def test_context_tools_reach_the_invocation_params(adapter):
    context = LLMContext([{"role": "user", "content": "Weather?"}], [WEATHER])

    params = await adapter.get_llm_invocation_params(context)

    assert [t["name"] for t in params["tools"]] == ["get_current_weather"]
