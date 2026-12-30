#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Service-level tests for ``traced_realtime_llm`` and ``traced_openai_realtime``.

The real services connect to a fake of their provider's connection at
``setup()``, are fed server messages through it, and the exported
spans are checked. The services have no pipeline neighbours,
so the frames they push go nowhere; the tracing wrapper still sees them.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    HAS_OPENTELEMETRY = True
except ImportError:  # pragma: no cover
    HAS_OPENTELEMETRY = False

from google.genai.types import (
    Blob,
    Content,
    LiveServerContent,
    LiveServerMessage,
    MediaModality,
    Part,
)

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.clocks.system_clock import SystemClock
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.azure.realtime.llm import AzureRealtimeLLMService
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.services.openai.realtime.events import SessionProperties
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.zoom_ai.realtime.llm import ZoomAIRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.tracing.tracing_context import TracingContext

pytestmark = pytest.mark.skipif(not HAS_OPENTELEMETRY, reason="opentelemetry not installed")

_exporter: "InMemorySpanExporter | None" = None


def _install_exporter():
    global _exporter
    if _exporter is not None:
        return _exporter
    _exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(_exporter)
    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider):
        existing.add_span_processor(processor)
    else:
        provider = TracerProvider()
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
    return _exporter


@pytest.fixture
def exporter():
    exp = _install_exporter()
    exp.clear()
    return exp


def _reply_spans(exporter):
    return [s for s in exporter.get_finished_spans() if s.name == "llm_response"]


class FakeServer:
    """Hands a service the messages a test feeds, one at a time."""

    def __init__(self):
        self._messages: asyncio.Queue = asyncio.Queue()
        self._idle = asyncio.Event()

    async def feed(self, message):
        """Hand the service a message and wait until it has handled it."""
        self._idle.clear()
        self._messages.put_nowait(message)
        await self.wait_idle()

    async def wait_idle(self):
        """Wait until the service is waiting for a message."""
        await asyncio.wait_for(self._idle.wait(), timeout=5)

    async def next_message(self):
        if self._messages.empty():
            self._idle.set()
        return await self._messages.get()


async def _setup(service):
    await service.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
            enable_tracing=True,
            tracing_context=TracingContext(),
        )
    )


# ---------------------------------------------------------------------------
# Gemini Live
# ---------------------------------------------------------------------------


class _FakeServerContent:
    def __init__(self, *, turn_complete=False, interaction_status=None):
        self.model_turn = None
        self.input_transcription = None
        self.output_transcription = None
        self.grounding_metadata = None
        self.turn_complete = turn_complete
        self.interrupted = False
        self.interaction_status = interaction_status


def _usage_metadata(prompt, response, thoughts=0, audio_prompt=None):
    details = None
    if audio_prompt is not None:
        details = [SimpleNamespace(modality=MediaModality.AUDIO, token_count=audio_prompt)]
    return SimpleNamespace(
        prompt_token_count=prompt,
        tool_use_prompt_token_count=0,
        response_token_count=response,
        thoughts_token_count=thoughts,
        cached_content_token_count=None,
        prompt_tokens_details=details,
        response_tokens_details=None,
        cache_tokens_details=None,
    )


class _FakeServerMessage:
    def __init__(self, server_content=None, usage_metadata=None):
        self.server_content = server_content
        self.tool_call = None
        self.usage_metadata = usage_metadata
        self.session_resumption_update = None


class FakeLiveSession(FakeServer):
    """Stands in for a Gemini Live session."""

    def receive(self):
        return self._receive()

    async def _receive(self):
        while True:
            yield await self.next_message()

    async def close(self):
        pass


async def _gemini_mid_reply(model="models/gemini-3.8-live"):
    """A service whose session has started a spoken reply."""
    session = FakeLiveSession()

    @asynccontextmanager
    async def connect(*, model, config):
        yield session

    client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect)))
    with patch("pipecat.services.google.gemini_live.llm.Client", return_value=client):
        service = GeminiLiveLLMService(
            api_key="test-key", settings=GeminiLiveLLMService.Settings(model=model)
        )
    await _setup(service)
    await session.wait_idle()
    audio = Blob(data=b"\x00\x00" * 240, mime_type="audio/pcm;rate=24000")
    await session.feed(
        LiveServerMessage(
            server_content=LiveServerContent(model_turn=Content(parts=[Part(inline_data=audio)]))
        )
    )
    return service, session


@pytest.mark.asyncio
async def test_gemini_turn_complete_produces_one_span_with_usage(exporter):
    service, session = await _gemini_mid_reply()

    await session.feed(
        _FakeServerMessage(
            _FakeServerContent(turn_complete=True),
            usage_metadata=_usage_metadata(prompt=300, response=40, audio_prompt=250),
        )
    )

    (span,) = _reply_spans(exporter)
    attrs = span.attributes
    assert attrs["gen_ai.provider.name"] == "gcp.gemini"
    assert attrs["gen_ai.request.model"] == "models/gemini-3.8-live"
    assert attrs["gen_ai.usage.input_tokens"] == 300
    assert attrs["gen_ai.usage.output_tokens"] == 40
    assert attrs["gen_ai.usage.audio.input_tokens"] == 250
    assert attrs["llm.interrupted"] is False
    assert [s.name for s in exporter.get_finished_spans() if s.name == "stt"] == []


@pytest.mark.asyncio
async def test_gemini_held_thinking_turn_sums_usage_of_every_chunk(exporter):
    """A thinking model reports usage per model call; the reply's span adds them up.

    This needs usage to be reported before the turn_complete frames: the
    second report lands on the reply only while it is still open.
    """
    service, session = await _gemini_mid_reply(model="models/gemini-3.8-live-extended-thinking")

    await session.feed(
        _FakeServerMessage(
            _FakeServerContent(turn_complete=True, interaction_status="IN_PROGRESS"),
            usage_metadata=_usage_metadata(prompt=3228, response=61, thoughts=104),
        )
    )
    assert _reply_spans(exporter) == []

    await session.feed(
        _FakeServerMessage(
            _FakeServerContent(turn_complete=True, interaction_status="IDLE"),
            usage_metadata=_usage_metadata(prompt=3368, response=20, thoughts=10),
        )
    )

    (span,) = _reply_spans(exporter)
    attrs = span.attributes
    assert attrs["gen_ai.usage.input_tokens"] == 3228 + 3368
    assert attrs["gen_ai.usage.output_tokens"] == (61 + 104) + (20 + 10)
    assert attrs["gen_ai.usage.reasoning.output_tokens"] == 114


# ---------------------------------------------------------------------------
# OpenAI Realtime and Azure Realtime
# ---------------------------------------------------------------------------


def _response_done_evt(usage: dict) -> dict:
    return {
        "event_id": "ev_1",
        "type": "response.done",
        "response": {
            "id": "resp_1",
            "object": "realtime.response",
            "status": "completed",
            "status_details": None,
            "output": [],
            "usage": usage,
        },
    }


_USAGE = {
    "total_tokens": 100,
    "input_tokens": 60,
    "output_tokens": 40,
    "input_token_details": {
        "cached_tokens": 30,
        "text_tokens": 20,
        "audio_tokens": 40,
        "cached_tokens_details": {"text_tokens": 10, "audio_tokens": 20},
    },
    "output_token_details": {"text_tokens": 15, "audio_tokens": 25},
}


class FakeRealtimeSocket(FakeServer):
    """Stands in for the OpenAI realtime WebSocket."""

    async def feed(self, message: dict):
        await super().feed(json.dumps(message))

    async def send(self, message: str):
        pass

    async def close(self):
        self._messages.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.next_message()
        if message is None:
            raise StopAsyncIteration
        return message


async def _openai_mid_reply(service):
    """Connect the service to a fake socket, which starts an assistant reply."""
    socket = FakeRealtimeSocket()
    with patch(
        "pipecat.services.openai.realtime.llm.websocket_connect",
        AsyncMock(return_value=socket),
    ):
        await _setup(service)
    await socket.feed(
        {
            "type": "conversation.item.added",
            "event_id": "ev_item",
            "item": {"id": "item_1", "type": "message", "role": "assistant", "content": []},
        }
    )
    return socket


@pytest.mark.asyncio
async def test_openai_response_done_produces_one_span_with_audio_breakdown(exporter):
    socket = await _openai_mid_reply(
        OpenAIRealtimeLLMService(
            api_key="test-key", settings=OpenAIRealtimeLLMService.Settings(model="gpt-realtime")
        )
    )

    await socket.feed(_response_done_evt(_USAGE))

    (span,) = _reply_spans(exporter)
    attrs = span.attributes
    assert attrs["gen_ai.provider.name"] == "openai"
    assert attrs["gen_ai.request.model"] == "gpt-realtime"
    assert attrs["gen_ai.usage.input_tokens"] == 60
    assert attrs["gen_ai.usage.output_tokens"] == 40
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 30
    assert attrs["gen_ai.usage.audio.input_tokens"] == 40
    assert attrs["gen_ai.usage.audio.output_tokens"] == 25
    assert attrs["gen_ai.usage.audio.cache_read.input_tokens"] == 20


@pytest.mark.asyncio
async def test_azure_realtime_reports_its_provider_name(exporter):
    socket = await _openai_mid_reply(
        AzureRealtimeLLMService(
            api_key="test-key",
            base_url="wss://example.openai.azure.com/openai/realtime",
            settings=AzureRealtimeLLMService.Settings(model="gpt-realtime"),
        )
    )

    await socket.feed(_response_done_evt(_USAGE))

    (span,) = _reply_spans(exporter)
    assert span.attributes["gen_ai.provider.name"] == "azure.ai.openai"


_WEATHER = FunctionSchema(
    name="get_weather",
    description="Get the weather in a city.",
    properties={"city": {"type": "string"}},
    required=["city"],
)
_WEATHER_DICT = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the weather in a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools",
    [[_WEATHER_DICT], ToolsSchema(standard_tools=[_WEATHER])],
    ids=["dicts", "tools_schema"],
)
async def test_openai_setup_span_records_the_session_sent(exporter, tools):
    service = OpenAIRealtimeLLMService(
        api_key="test-key",
        settings=OpenAIRealtimeLLMService.Settings(
            system_instruction="Be a pirate.",
            session_properties=SessionProperties(tools=tools),
        ),
    )
    socket = FakeRealtimeSocket()
    with patch(
        "pipecat.services.openai.realtime.llm.websocket_connect",
        AsyncMock(return_value=socket),
    ):
        await _setup(service)

    await socket.feed({"type": "session.created", "event_id": "ev_session", "session": {}})

    (span,) = [s for s in exporter.get_finished_spans() if s.name == "llm_setup"]
    assert span.attributes["instructions"] == "Be a pirate."
    assert span.attributes["session.instructions"] == "Be a pirate."
    assert span.attributes["tools.names"] == "get_weather"
    assert json.loads(span.attributes["tools.definitions"]) == [_WEATHER_DICT]


@pytest.mark.asyncio
async def test_zoom_setup_span_records_the_session_sent(exporter):
    service = ZoomAIRealtimeLLMService(
        api_key="test-key",
        settings=ZoomAIRealtimeLLMService.Settings(system_instruction="Be a pirate."),
    )
    socket = FakeRealtimeSocket()
    with patch(
        "pipecat.services.zoom_ai.realtime.llm.websocket_connect",
        AsyncMock(return_value=socket),
    ):
        await _setup(service)

    await socket.feed({"type": "session.created", "session": {}})

    (span,) = [s for s in exporter.get_finished_spans() if s.name == "llm_setup"]
    assert span.attributes["instructions"] == "Be a pirate."
