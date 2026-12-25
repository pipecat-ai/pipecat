#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for AWSBedrockLLMService.run_inference tool handling.

Bedrock rejects toolUse/toolResult blocks in the history unless the request
includes a toolConfig, so run_inference must add the no-op tool in that case.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.aws.llm import AWSBedrockLLMService


def _service():
    return AWSBedrockLLMService(
        aws_access_key="test",
        aws_secret_key="test",
        aws_region="us-east-1",
        settings=AWSBedrockLLMService.Settings(model="us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    )


def _context_with_tool_call():
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "What's the weather in Paris?"})
    ctx.add_message(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        }
    )
    ctx.add_message({"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22C"})
    ctx.add_message({"role": "user", "content": "Summarize that in one line."})
    return ctx


async def _run_inference(service, context):
    client = MagicMock()
    client.converse = AsyncMock(return_value={"output": {"message": {"content": [{"text": "ok"}]}}})

    @asynccontextmanager
    async def create_client(**kwargs):
        yield client

    service._aws_session = MagicMock(create_client=create_client)
    await service.run_inference(context)
    return client.converse.call_args.kwargs


@pytest.mark.asyncio
async def test_run_inference_defines_tool_config_when_history_has_tool_blocks():
    request = await _run_inference(_service(), _context_with_tool_call())

    has_tool_blocks = any(
        "toolUse" in block or "toolResult" in block
        for m in request["messages"]
        if isinstance(m.get("content"), list)
        for block in m["content"]
    )
    assert has_tool_blocks
    # Bedrock rejects toolUse/toolResult blocks without a toolConfig
    tools = request["toolConfig"]["tools"]
    assert [t["toolSpec"]["name"] for t in tools] == ["no_operation"]


@pytest.mark.asyncio
async def test_run_inference_has_no_tool_config_without_tool_blocks():
    ctx = LLMContext()
    ctx.add_message({"role": "user", "content": "Hello"})

    request = await _run_inference(_service(), ctx)

    assert "toolConfig" not in request


async def _run_inference_text(content):
    client = MagicMock()
    client.converse = AsyncMock(return_value={"output": {"message": {"content": content}}})

    @asynccontextmanager
    async def create_client(**kwargs):
        yield client

    service = _service()
    service._aws_session = MagicMock(create_client=create_client)
    return await service.run_inference(_context_with_tool_call())


@pytest.mark.asyncio
async def test_run_inference_strips_nova_thinking_across_blocks():
    content = [
        {"text": "<thinking>check the weather</thinking>\n"},
        {"toolUse": {"toolUseId": "t1", "name": "no_operation", "input": {}}},
        {"text": "\n\nIt was sunny in Paris."},
    ]
    assert await _run_inference_text(content) == "It was sunny in Paris."


@pytest.mark.asyncio
async def test_run_inference_strips_nova_thinking_in_single_block():
    content = [{"text": "<thinking>x</thinking>\nanswer"}]
    assert await _run_inference_text(content) == "answer"


@pytest.mark.asyncio
async def test_run_inference_plain_text_unchanged():
    assert await _run_inference_text([{"text": "Just text."}]) == "Just text."


@pytest.mark.asyncio
async def test_run_inference_thinking_only_returns_none():
    assert await _run_inference_text([{"text": "<thinking>only this</thinking>"}]) is None
