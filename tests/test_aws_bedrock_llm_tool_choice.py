#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for how AWSBedrockLLMService sends the context's tool_choice to Converse."""

import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.aws.llm import AWSBedrockLLMService

NOVA_LITE = "us.amazon.nova-lite-v1:0"
HAIKU_4_5 = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
SONNET_5_5 = "us.anthropic.claude-sonnet-5-5"
OPUS_5_5 = "us.anthropic.claude-opus-5-5"

NAMED = {"type": "function", "function": {"name": "get_weather"}}

TOOLS = ToolsSchema(
    standard_tools=[
        FunctionSchema(
            name="get_weather",
            description="Get the weather",
            properties={"city": {"type": "string"}},
            required=["city"],
        )
    ]
)

TOOL_HISTORY = [
    {"role": "user", "content": "What's the weather in Paris?"},
    {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
    {"role": "assistant", "content": "It's 18C and sunny in Paris."},
    {"role": "user", "content": "And in Berlin?"},
]


def _make_service(
    model: str, additional_model_request_fields: dict | None = None
) -> tuple[AWSBedrockLLMService, AsyncMock]:
    """A service whose Bedrock client records each converse_stream call."""
    service = AWSBedrockLLMService(
        settings=AWSBedrockLLMService.Settings(
            model=model, additional_model_request_fields=additional_model_request_fields or {}
        ),
        aws_access_key="test",
        aws_secret_key="test",
        aws_region="us-east-1",
    )
    service.push_frame = AsyncMock()
    service.push_error = AsyncMock()

    async def stream():
        yield {"messageStop": {"stopReason": "end_turn"}}

    client = MagicMock()
    client.converse_stream = AsyncMock(side_effect=lambda **_: {"stream": stream()})

    @asynccontextmanager
    async def create_client(**_):
        yield client

    service._aws_session = MagicMock(create_client=create_client)
    return service, client.converse_stream


async def _tool_config_sent(
    model: str, tool_choice, messages=None, additional_model_request_fields=None
) -> dict | None:
    service, converse_stream = _make_service(model, additional_model_request_fields)
    context = LLMContext(
        messages=messages or [{"role": "user", "content": "What's the weather in Paris?"}],
        tools=TOOLS,
        tool_choice=tool_choice,
    )
    await service._process_context(context)
    converse_stream.assert_awaited_once()
    return converse_stream.call_args.kwargs.get("toolConfig")


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [NOVA_LITE, HAIKU_4_5, SONNET_5_5, OPUS_5_5])
async def test_auto_is_sent_as_auto(model):
    tool_config = await _tool_config_sent(model, "auto")
    assert tool_config["toolChoice"] == {"auto": {}}
    assert [t["toolSpec"]["name"] for t in tool_config["tools"]] == ["get_weather"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, tool_choice, expected",
    [
        (NOVA_LITE, "required", {"any": {}}),
        (HAIKU_4_5, "required", {"any": {}}),
        (NOVA_LITE, NAMED, {"tool": {"name": "get_weather"}}),
        (HAIKU_4_5, NAMED, {"tool": {"name": "get_weather"}}),
    ],
)
async def test_forced_tool_choice_is_sent(model, tool_choice, expected):
    tool_config = await _tool_config_sent(model, tool_choice)
    assert tool_config["toolChoice"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [SONNET_5_5, OPUS_5_5])
@pytest.mark.parametrize("tool_choice", ["required", NAMED])
async def test_forced_tool_choice_falls_back_to_auto_where_rejected(model, tool_choice):
    tool_config = await _tool_config_sent(model, tool_choice)
    assert tool_config["toolChoice"] == {"auto": {}}
    assert [t["toolSpec"]["name"] for t in tool_config["tools"]] == ["get_weather"]


THINKING_ON = {"thinking": {"type": "enabled", "budget_tokens": 1024}}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", ["required", NAMED])
async def test_forced_tool_choice_falls_back_to_auto_with_thinking_enabled(tool_choice):
    # Claude rejects a forced tool choice while extended thinking is on.
    warnings = []
    sink = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        tool_config = await _tool_config_sent(
            HAIKU_4_5, tool_choice, additional_model_request_fields=THINKING_ON
        )
    finally:
        logger.remove(sink)
    assert tool_config["toolChoice"] == {"auto": {}}
    assert [t["toolSpec"]["name"] for t in tool_config["tools"]] == ["get_weather"]
    assert any("extended thinking is enabled" in w for w in warnings)


@pytest.mark.asyncio
async def test_forced_tool_choice_is_sent_with_thinking_disabled():
    tool_config = await _tool_config_sent(
        HAIKU_4_5, "required", additional_model_request_fields={"thinking": {"type": "disabled"}}
    )
    assert tool_config["toolChoice"] == {"any": {}}


@pytest.mark.asyncio
async def test_forced_tool_choice_fallback_warns_once_per_model():
    service, _ = _make_service(SONNET_5_5)
    warnings = []
    sink = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        for _ in range(3):
            context = LLMContext(
                messages=[{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="required"
            )
            await service._process_context(context)
    finally:
        logger.remove(sink)
    forced = [w for w in warnings if "forced tool choice" in w]
    assert len(forced) == 1
    assert SONNET_5_5 in forced[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [NOVA_LITE, HAIKU_4_5, SONNET_5_5, OPUS_5_5])
async def test_none_offers_no_tools(model):
    assert await _tool_config_sent(model, "none") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [NOVA_LITE, HAIKU_4_5, SONNET_5_5, OPUS_5_5])
async def test_none_with_tool_history_offers_only_the_placeholder(model):
    tool_config = await _tool_config_sent(model, "none", messages=TOOL_HISTORY)
    assert [t["toolSpec"]["name"] for t in tool_config["tools"]] == ["no_operation"]
    assert "toolChoice" not in tool_config


@pytest.mark.parametrize(
    "model_id, name",
    [
        ("us.anthropic.claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("global.anthropic.claude-opus-5-5", "claude-opus-5-5"),
        ("anthropic.claude-opus-5-5", "claude-opus-5-5"),
        (
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-5-5",
            "claude-opus-5-5",
        ),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
        ("anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
        ("us.amazon.nova-lite-v1:0", "nova-lite"),
    ],
)
def test_bedrock_model_name(model_id, name):
    from pipecat.services.aws.llm import _bedrock_model_name

    assert _bedrock_model_name(model_id) == name
