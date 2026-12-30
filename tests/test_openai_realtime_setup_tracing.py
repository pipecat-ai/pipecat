#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the ``llm_setup`` span of the OpenAI Realtime service.

The real service connects to a fake of the provider's WebSocket, which
announces the session, and the exported span is checked.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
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


class FakeRealtimeSocket:
    """Announces a session when told to, and records what the service sends."""

    def __init__(self):
        self._messages: asyncio.Queue = asyncio.Queue()
        self.session_updated = asyncio.Event()
        self.session: dict = {}

    def announce_session(self):
        self._messages.put_nowait(
            json.dumps({"type": "session.created", "event_id": "ev_1", "session": {}})
        )

    async def send(self, message: str):
        event = json.loads(message)
        if event["type"] == "session.update":
            self.session = event["session"]
            self.session_updated.set()

    async def close(self):
        self._messages.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self._messages.get()
        if message is None:
            raise StopAsyncIteration
        return message


def _tool(name: str) -> FunctionSchema:
    return FunctionSchema(
        name=name,
        description="Weather lookup",
        properties={"city": {"type": "string"}},
        required=["city"],
    )


async def _setup_span(exporter, session_properties, *, context=None):
    """Set a session up and return its span and the session sent to the provider."""
    service = OpenAIRealtimeLLMService(
        api_key="test-key",
        settings=OpenAIRealtimeLLMService.Settings(
            model="gpt-realtime",
            system_instruction="Be brief.",
            session_properties=session_properties,
        ),
    )
    socket = FakeRealtimeSocket()
    with patch(
        "pipecat.services.openai.realtime.llm.websocket_connect",
        AsyncMock(return_value=socket),
    ):
        await service.setup(
            FrameProcessorSetup(
                clock=SystemClock(),
                task_manager=TaskManager(),
                pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
                enable_tracing=True,
                tracing_context=TracingContext(),
            )
        )
    if context:
        await service.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)
    socket.announce_session()
    await asyncio.wait_for(socket.session_updated.wait(), timeout=5)
    await service.cleanup()

    (span,) = [s for s in exporter.get_finished_spans() if s.name == "llm_setup"]
    return span, socket.session


@pytest.mark.asyncio
async def test_records_session_properties_and_instruction(exporter):
    span, _ = await _setup_span(
        exporter,
        events.SessionProperties(
            output_modalities=["audio"],
            tool_choice="auto",
            audio=events.AudioConfiguration(
                input=events.AudioInput(
                    turn_detection=events.SemanticTurnDetection(eagerness="low")
                ),
                output=events.AudioOutput(voice="marin"),
            ),
        ),
    )

    attrs = span.attributes
    assert attrs["gen_ai.system_instructions"] == "Be brief."
    assert attrs["session.tool_choice"] == "auto"
    assert attrs["session.output_modalities"] == ("audio",)
    assert attrs["session.audio.input.turn_detection.type"] == "semantic_vad"
    assert attrs["session.audio.input.turn_detection.eagerness"] == "low"
    assert attrs["session.audio.output.voice"] == "marin"
    assert "tools.count" not in attrs


@pytest.mark.asyncio
async def test_records_disabled_turn_detection(exporter):
    span, _ = await _setup_span(
        exporter,
        events.SessionProperties(
            audio=events.AudioConfiguration(input=events.AudioInput(turn_detection=False))
        ),
    )

    assert span.attributes["session.audio.input.turn_detection"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [
        ToolsSchema(standard_tools=[_tool("get_weather")]),
        [_tool("get_weather")],
        [{"type": "function", "name": "get_weather", "parameters": {}}],
    ],
    ids=["tools_schema", "function_schemas", "provider_dicts"],
)
async def test_records_service_tools_as_sent(exporter, tools):
    span, session = await _setup_span(exporter, events.SessionProperties(tools=tools))

    assert span.status.status_code != StatusCode.ERROR
    assert span.attributes["tools.count"] == 1
    assert span.attributes["tools.names"] == "get_weather"
    assert json.loads(span.attributes["gen_ai.tool.definitions"]) == session["tools"]


@pytest.mark.asyncio
async def test_records_provider_tools_without_their_configuration(exporter):
    mcp = {
        "type": "mcp",
        "server_label": "docs",
        "server_url": "https://example.com/mcp",
        "authorization": "secret-token",
    }
    span, _ = await _setup_span(exporter, events.SessionProperties(tools=[mcp]))

    assert span.attributes["tools.names"] == "mcp"
    assert json.loads(span.attributes["gen_ai.tool.definitions"]) == [
        {"type": "openai.mcp", "name": "mcp"}
    ]
    assert "secret-token" not in str(dict(span.attributes))


@pytest.mark.asyncio
async def test_context_tools_take_precedence(exporter):
    span, session = await _setup_span(
        exporter,
        events.SessionProperties(tools=[_tool("from_service")]),
        context=LLMContext(tools=ToolsSchema(standard_tools=[_tool("from_context")])),
    )

    assert span.attributes["tools.names"] == "from_context"
    assert json.loads(span.attributes["gen_ai.tool.definitions"]) == session["tools"]
