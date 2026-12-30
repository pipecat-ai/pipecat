#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the request, tools, timing and token usage an LLM span records."""

import json

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.adapters.llm.services.anthropic_adapter import AnthropicLLMAdapter
from pipecat.adapters.llm.services.bedrock_adapter import AWSBedrockLLMAdapter
from pipecat.adapters.llm.services.gemini_adapter import GeminiLLMAdapter
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.adapters.llm.services.open_ai_responses_adapter import OpenAIResponsesLLMAdapter
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.utils.tracing.tracing_context import TracingContext
from tests.frame_processor_helpers import frame_processor_setup


class TracedLLMService(LLMService):
    """Traces the contexts it runs, as LLM services do."""

    answers = True

    def can_generate_metrics(self) -> bool:
        return True

    @traced_llm
    async def run_context(self, context: LLMContext):
        await self.start_ttfb_metrics()
        if self.answers:
            await self.stop_ttfb_metrics()
        await self.start_llm_usage_metrics(
            LLMTokenUsage(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                cache_read_input_tokens=30,
                cache_creation_input_tokens=40,
            )
        )


async def _traced_attributes(
    settings: LLMSettings | None = None,
    *,
    context: LLMContext | None = None,
    adapter_class=OpenAILLMAdapter,
    answers: bool = True,
):
    """The attributes on the span of a service that runs a context."""
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    service_class = type("TracedLLMService", (TracedLLMService,), {"adapter_class": adapter_class})
    service = service_class(settings=settings or LLMSettings())
    service.answers = answers
    await service.setup(
        frame_processor_setup(
            TaskManager(),
            enable_metrics=True,
            enable_tracing=True,
            tracing_context=TracingContext(),
        )
    )
    await service.run_context(context or LLMContext())
    await service.cleanup()

    (span,) = exporter.get_finished_spans()
    return span.attributes


@pytest.mark.asyncio
async def test_records_only_the_settings_that_have_a_value():
    attributes = await _traced_attributes(
        LLMSettings(temperature=0.0, top_k=None, user_turn_completion_config=None)
    )

    assert attributes["gen_ai.request.temperature"] == 0.0
    assert "gen_ai.request.top_k" not in attributes
    assert "param.user_turn_completion_config" not in attributes


@pytest.mark.asyncio
async def test_records_token_usage():
    attributes = await _traced_attributes()

    assert attributes["gen_ai.usage.input_tokens"] == 100
    assert attributes["gen_ai.usage.output_tokens"] == 20
    assert attributes["gen_ai.usage.cache_read.input_tokens"] == 30
    assert attributes["gen_ai.usage.cache_write.input_tokens"] == 40


@pytest.mark.asyncio
async def test_records_time_to_first_chunk():
    attributes = await _traced_attributes()

    assert attributes["gen_ai.request.stream"] is True
    assert attributes["gen_ai.response.time_to_first_chunk"] >= 0


@pytest.mark.asyncio
async def test_no_time_to_first_chunk_without_a_chunk():
    attributes = await _traced_attributes(answers=False)

    assert "gen_ai.response.time_to_first_chunk" not in attributes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "adapter_class",
    [
        AnthropicLLMAdapter,
        AWSBedrockLLMAdapter,
        GeminiLLMAdapter,
        OpenAILLMAdapter,
        OpenAIResponsesLLMAdapter,
    ],
)
async def test_records_functions_alike_for_every_provider(adapter_class):
    tools = [
        FunctionSchema(
            name=name,
            description="Weather lookup",
            properties={"city": {"type": "string"}},
            required=["city"],
        )
        for name in ("get_weather", "get_forecast")
    ]
    attributes = await _traced_attributes(
        context=LLMContext(tools=ToolsSchema(standard_tools=tools)), adapter_class=adapter_class
    )

    assert attributes["tool_count"] == 2
    assert json.loads(attributes["gen_ai.tool.definitions"]) == [
        {
            "type": "function",
            "name": name,
            "description": "Weather lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
        for name in ("get_weather", "get_forecast")
    ]


@pytest.mark.asyncio
async def test_records_provider_tools_without_their_configuration():
    mcp = {"type": "mcp", "server_label": "docs", "authorization": "secret-token"}
    tools = ToolsSchema(standard_tools=[], custom_tools={AdapterType.OPENAI: [mcp]})
    attributes = await _traced_attributes(
        context=LLMContext(tools=tools), adapter_class=OpenAIResponsesLLMAdapter
    )

    assert json.loads(attributes["gen_ai.tool.definitions"]) == [
        {"type": "traced.mcp", "name": "mcp"}
    ]
    assert "secret-token" not in str(dict(attributes))
