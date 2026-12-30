#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the ``llm_setup`` span of the Gemini Live service.

The real service connects to a fake of the provider's session, and the
exported spans are checked.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("opentelemetry.sdk")

from google.genai.types import GoogleSearch, Tool
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.tracing.tracing_context import TracingContext


@pytest.fixture(scope="module")
def module_exporter():
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def exporter(module_exporter):
    module_exporter.clear()
    return module_exporter


class FakeLiveSession:
    """A Gemini Live session in which the server stays silent."""

    def __init__(self, listening: asyncio.Event):
        self._listening = listening

    async def receive(self):
        self._listening.set()
        await asyncio.Event().wait()
        yield

    async def send_client_content(self, **kwargs):
        pass

    async def send_realtime_input(self, **kwargs):
        pass

    async def close(self):
        pass


def _tool(name: str) -> FunctionSchema:
    return FunctionSchema(
        name=name,
        description="Weather lookup",
        properties={"city": {"type": "string"}},
        required=["city"],
    )


async def _setup_spans(exporter, *, tools=None, context=None, enable_tracing=True):
    """Set sessions up and return their spans and the configs sent to the provider."""
    configs = []
    listening = asyncio.Event()

    @asynccontextmanager
    async def connect(*, model, config):
        configs.append(config)
        yield FakeLiveSession(listening)

    client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect)))
    with patch("pipecat.services.google.gemini_live.llm.Client", return_value=client):
        service = GeminiLiveLLMService(
            api_key="test-key",
            tools=tools,
            settings=GeminiLiveLLMService.Settings(
                model="models/gemini-3.8-live", system_instruction="Be brief.", voice="Puck"
            ),
        )
    await service.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
            enable_tracing=enable_tracing,
            tracing_context=TracingContext(),
        )
    )
    await asyncio.wait_for(listening.wait(), timeout=5)
    if context:
        # Tools in the context make the service open a second session.
        listening.clear()
        await service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)
        await asyncio.wait_for(listening.wait(), timeout=5)
    await service.cleanup()

    return [s for s in exporter.get_finished_spans() if s.name == "llm_setup"], configs


@pytest.mark.asyncio
async def test_records_configuration(exporter):
    (span,), _ = await _setup_spans(exporter)

    attrs = span.attributes
    assert attrs["gen_ai.operation.name"] == "llm_setup"
    assert attrs["gen_ai.request.model"] == "models/gemini-3.8-live"
    assert attrs["gen_ai.system_instructions"] == "Be brief."
    assert attrs["settings.voice"] == "Puck"
    assert attrs["modalities"] == "AUDIO"
    assert "tools.count" not in attrs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [
        ToolsSchema(standard_tools=[_tool("get_weather"), _tool("get_forecast")]),
        [
            {
                "function_declarations": [
                    {"name": "get_weather", "description": "Weather lookup"},
                    {"name": "get_forecast", "description": "Weather lookup"},
                ]
            }
        ],
    ],
    ids=["tools_schema", "provider_dicts"],
)
async def test_records_each_service_tool(exporter, tools):
    (span,), _ = await _setup_spans(exporter, tools=tools)

    assert span.attributes["tools.count"] == 2
    assert span.attributes["tools.names"] == "get_weather,get_forecast"
    definitions = json.loads(span.attributes["gen_ai.tool.definitions"])
    assert [(d["type"], d["name"], d["description"]) for d in definitions] == [
        ("function", "get_weather", "Weather lookup"),
        ("function", "get_forecast", "Weather lookup"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "search",
    [{"google_search": {}}, {"google_search": GoogleSearch()}, Tool(google_search=GoogleSearch())],
    ids=["dict", "dict_of_model", "model"],
)
async def test_records_provider_tools(exporter, search):
    tools = ToolsSchema(
        standard_tools=[_tool("get_weather")], custom_tools={AdapterType.GEMINI: [search]}
    )
    (span,), _ = await _setup_spans(exporter, tools=tools)

    assert span.status.status_code != StatusCode.ERROR
    assert span.attributes["tools.count"] == 2
    assert span.attributes["tools.names"] == "get_weather,google_search"
    assert json.loads(span.attributes["gen_ai.tool.definitions"])[1] == {
        "type": "gcp.gemini.google_search",
        "name": "google_search",
    }


@pytest.mark.asyncio
async def test_context_tools_take_precedence(exporter):
    context = LLMContext(
        messages=[{"role": "user", "content": "Hi"}],
        tools=ToolsSchema(standard_tools=[_tool("from_context")]),
    )
    spans, configs = await _setup_spans(exporter, tools=[_tool("from_service")], context=context)

    assert [s.attributes["tools.names"] for s in spans] == ["from_service", "from_context"]
    assert [c.tools[0]["function_declarations"][0]["name"] for c in configs] == [
        "from_service",
        "from_context",
    ]


@pytest.mark.asyncio
async def test_tracing_disabled_records_nothing(exporter):
    spans, _ = await _setup_spans(exporter, enable_tracing=False)

    assert spans == []
