#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the context's tool choice in GoogleLLMService requests."""

import pytest
from google.genai.types import FunctionCallingConfig, ToolConfig

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test
from tests.google_llm_helpers import FakeGenaiModels, google_llm_service, run_context

TOOLS = ToolsSchema(
    standard_tools=[
        FunctionSchema(name="get_weather", description="Weather", properties={}, required=[])
    ]
)

FORCED = {"function_calling_config": {"mode": "ANY"}}


def _tool_config(mode: str, names: list[str] | None = None) -> ToolConfig:
    return ToolConfig(
        function_calling_config=FunctionCallingConfig(mode=mode, allowed_function_names=names)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice, expected",
    [
        ("auto", _tool_config("AUTO")),
        ("none", _tool_config("NONE")),
        ("required", _tool_config("ANY")),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            _tool_config("ANY", ["get_weather"]),
        ),
    ],
)
async def test_context_tool_choice_sent_with_streamed_request(tool_choice, expected):
    """auto, none, required and a named function each become the request's tool config."""
    models = FakeGenaiModels()
    service = google_llm_service(models)

    await run_context(service, LLMContext(tools=TOOLS, tool_choice=tool_choice))

    assert models.requests[-1]["config"].tool_config == expected


@pytest.mark.asyncio
async def test_context_tool_choice_replaces_constructor_tool_config():
    """The context's tool choice wins; without one, the constructor's is sent."""
    models = FakeGenaiModels()
    service = google_llm_service(models, tool_config=FORCED)

    await run_test(
        service,
        frames_to_send=[
            LLMContextFrame(LLMContext(tools=TOOLS, tool_choice="none")),
            LLMContextFrame(LLMContext(tools=TOOLS)),
        ],
    )

    assert models.requests[0]["config"].tool_config == _tool_config("NONE")
    assert models.requests[1]["config"].tool_config == _tool_config("ANY")


@pytest.mark.asyncio
async def test_run_inference_sends_only_context_tool_choice():
    """A one-shot request carries the context's tool choice, never the constructor's."""
    models = FakeGenaiModels()
    service = google_llm_service(models, tool_config=FORCED)

    await service.run_inference(LLMContext(tools=TOOLS, tool_choice="none"))
    await service.run_inference(LLMContext())

    assert models.requests[0]["config"].tool_config == _tool_config("NONE")
    assert models.requests[1]["config"].tool_config is None
