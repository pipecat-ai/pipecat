#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for provider request, response, and session IDs recorded on tracing spans."""

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from websockets.protocol import State

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pipecat.frames.frames import (
    EndFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    STTUpdateSettingsFrame,
    UserAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.assemblyai.tts import AssemblyAITTSService
from pipecat.services.aws.llm import AWSBedrockLLMService
from pipecat.services.cartesia.tts import CartesiaHttpTTSService
from pipecat.services.cartesia.turns.stt import CartesiaTurnsSTTService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService, ElevenLabsSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsHttpTTSService
from pipecat.services.gladia.stt import GladiaSTTService
from pipecat.services.google.interactions.llm import GoogleInteractionsLLMService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.inworld.stt import InworldSTTService
from pipecat.services.inworld.tts import InworldHttpTTSService
from pipecat.services.meta.stt import MetaSTTService
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.openai.responses.llm import (
    OpenAIResponsesHttpLLMService,
    OpenAIResponsesLLMService,
)
from pipecat.services.resembleai.tts import ResembleAITTSService
from pipecat.services.sambanova.llm import SambaNovaLLMService
from pipecat.services.smallest.stt import SmallestSTTService
from pipecat.services.smallest.tts import SmallestTTSService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame
from pipecat.workers.runner import WorkerRunner

AUDIO = b"\x00\x01" * 1600


@pytest.fixture
def span_exporter():
    """Export finished OpenTelemetry spans to an in-memory buffer."""
    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)
    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider):
        existing.add_span_processor(processor)
    else:
        provider = TracerProvider()
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
    yield exporter
    processor.shutdown()


async def _run_pipeline(service, frames):
    """Run a single-service pipeline with tracing enabled."""
    worker = PipelineWorker(
        Pipeline([service]),
        enable_rtvi=False,
        enable_tracing=True,
        cancel_on_idle_timeout=False,
    )
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def _on_started(w, frame):
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def push():
        await asyncio.wait_for(started.wait(), timeout=5.0)
        for frame in frames:
            if isinstance(frame, SleepFrame):
                await asyncio.sleep(frame.sleep)
            elif isinstance(frame, WaitUntilFrame):
                async with asyncio.timeout(frame.timeout):
                    while not frame.condition():
                        await asyncio.sleep(0.01)
            else:
                await worker.queue_frame(frame)

    await asyncio.gather(push(), runner.run())


class _FakeHttpContent:
    """Minimal aiohttp StreamReader-like content supporting both line and chunk iteration."""

    def __init__(self, lines: list[bytes]):
        self._lines = lines

    def __aiter__(self):
        return self._iter_lines()

    async def _iter_lines(self):
        for line in self._lines:
            yield line

    async def iter_any(self):
        for line in self._lines:
            yield line


class _FakeHttpResponse:
    """Minimal aiohttp response context manager with headers and body/stream."""

    def __init__(
        self,
        *,
        headers: dict[str, str],
        json_data: dict | None = None,
        lines: list[bytes] | None = None,
        body: bytes = b"",
    ):
        self.status = 200
        self.ok = True
        self.headers = headers
        self._json_data = json_data or {}
        self._body = body
        self.content = _FakeHttpContent(lines or [])

    async def read(self):
        return self._body

    async def json(self):
        return self._json_data

    async def text(self):
        return json.dumps(self._json_data)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeHttpSession:
    """Minimal aiohttp ClientSession returning a fixed response."""

    def __init__(self, response: _FakeHttpResponse):
        self._response = response

    def post(self, *args, **kwargs):
        return self._response


class _FakeSmallestTTSWebsocket:
    """Smallest WebSocket emitting session_id and distinct request_ids per text."""

    def __init__(self):
        self.state = State.OPEN
        self.messages: asyncio.Queue[str | None] = asyncio.Queue()
        self.requests = 0

    async def send(self, data: str):
        msg = json.loads(data)
        if "context_id" not in msg:
            return
        if msg["text"].strip():
            self.requests += 1
            req_id = f"sm-req-{self.requests}"
            audio = base64.b64encode(AUDIO).decode()
            self.messages.put_nowait(
                json.dumps(
                    {
                        "session_id": "sm-tts-sess-1",
                        "request_id": req_id,
                        "status": "chunk",
                        "data": {"audio": audio},
                    }
                )
            )
            self.messages.put_nowait(
                json.dumps(
                    {
                        "session_id": "sm-tts-sess-1",
                        "request_id": req_id,
                        "status": "word_timestamp",
                        "data": {"id": 0, "word": msg["text"].strip(), "start": 0.0, "end": 0.1},
                    }
                )
            )
        elif msg.get("continue") is False:
            self.messages.put_nowait(
                json.dumps({"session_id": "sm-tts-sess-1", "status": "complete"})
            )

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.messages.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self.messages.get()
        if item is None:
            raise StopAsyncIteration
        return item


class _FakeSTTWebsocket:
    """WebSocket stub for STT services with optional handshake headers."""

    def __init__(
        self,
        replies: list[dict],
        *,
        handshake_headers: dict[str, str] | None = None,
        on_connect: list[dict] | None = None,
    ):
        self.state = State.OPEN
        self.response = (
            SimpleNamespace(headers=handshake_headers) if handshake_headers is not None else None
        )
        self._replies = list(replies)
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        for msg in on_connect or []:
            self._incoming.put_nowait(json.dumps(msg))

    async def send(self, message: str | bytes):
        if self._replies:
            for reply in self._replies:
                self._incoming.put_nowait(json.dumps(reply))
            self._replies = []

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self._incoming.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


@pytest.mark.asyncio
async def test_smallest_tts_records_session_and_multiple_request_ids(span_exporter, monkeypatch):
    fake_ws = _FakeSmallestTTSWebsocket()

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = SmallestTTSService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello. "),
            LLMTextFrame("World."),
            LLMFullResponseEndFrame(),
            SleepFrame(0.05),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "tts"]
    assert span.attributes["provider.session_id"] == "sm-tts-sess-1"
    assert span.attributes["provider.request_id"] == "sm-req-1"
    assert span.attributes["provider.request_ids"] == "sm-req-1,sm-req-2"
    assert span.attributes["tts.context_id"]


@pytest.mark.asyncio
async def test_smallest_stt_records_session_and_request_id(span_exporter, monkeypatch):
    fake_ws = _FakeSTTWebsocket(
        replies=[
            {
                "transcript": "hello world",
                "is_final": True,
                "language": "en",
                "session_id": "sm-stt-sess-42",
                "request_id": "sm-stt-req-99",
            }
        ]
    )

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = SmallestSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            VADUserStoppedSpeakingFrame(timestamp=1.2, stop_secs=0.1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert span.attributes["provider.session_id"] == "sm-stt-sess-42"
    assert span.attributes["provider.request_id"] == "sm-stt-req-99"


@pytest.mark.asyncio
async def test_elevenlabs_http_tts_records_request_id(span_exporter):
    audio_b64 = base64.b64encode(AUDIO).decode("ascii")
    payload = json.dumps(
        {
            "audio_base64": audio_b64,
            "alignment": {
                "characters": ["H", "i"],
                "character_start_times_seconds": [0.0, 0.05],
                "character_end_times_seconds": [0.05, 0.1],
            },
        }
    ).encode("utf-8")
    session = _FakeHttpSession(
        _FakeHttpResponse(headers={"request-id": "el-tts-req-123"}, lines=[payload + b"\n"])
    )

    service = ElevenLabsHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=ElevenLabsHttpTTSService.Settings(voice="voice-1"),
        sample_rate=16000,
    )
    await _run_pipeline(
        service,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi."),
            LLMFullResponseEndFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "tts"]
    assert span.attributes["provider.request_id"] == "el-tts-req-123"


@pytest.mark.asyncio
async def test_elevenlabs_http_stt_records_request_id(span_exporter):
    session = _FakeHttpSession(
        _FakeHttpResponse(
            headers={"request-id": "el-stt-req-456"},
            json_data={"text": "hello elevenlabs", "language_code": "eng"},
        )
    )

    service = ElevenLabsSTTService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        sample_rate=16000,
    )
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            VADUserStoppedSpeakingFrame(timestamp=1.2, stop_secs=0.1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert span.attributes["provider.request_id"] == "el-stt-req-456"


@pytest.mark.asyncio
async def test_elevenlabs_realtime_stt_records_session_id(span_exporter, monkeypatch):
    fake_ws = _FakeSTTWebsocket(
        on_connect=[{"message_type": "session_started", "session_id": "el-rt-sess-789"}],
        replies=[
            {
                "message_type": "committed_transcript",
                "text": "hello realtime",
                "language_code": "eng",
            }
        ],
    )

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = ElevenLabsRealtimeSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            VADUserStoppedSpeakingFrame(timestamp=1.2, stop_secs=0.1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert span.attributes["provider.session_id"] == "el-rt-sess-789"


@pytest.mark.asyncio
async def test_websocket_handshake_header_captured_for_deepgram_stt(span_exporter, monkeypatch):
    fake_ws = _FakeSTTWebsocket(
        handshake_headers={"dg-request-id": "dg-req-999"},
        replies=[
            {
                "type": "Results",
                "is_final": True,
                "channel": {"alternatives": [{"transcript": "hello deepgram", "words": []}]},
                "metadata": {"model_info": {"name": "nova-3", "arch": "nova-3"}},
            }
        ],
    )

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = DeepgramSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            VADUserStoppedSpeakingFrame(timestamp=1.2, stop_secs=0.1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert span.attributes["provider.session_id"] == "dg-req-999"


@pytest.mark.asyncio
async def test_openai_llm_records_request_id_and_response_id(span_exporter, monkeypatch):
    class _FakeStream:
        def __init__(self):
            self.response = SimpleNamespace(headers={"x-request-id": "req_openai_1"})
            self._chunks = [
                SimpleNamespace(
                    id="chatcmpl-123",
                    model="gpt-4.1",
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Hello!", tool_calls=None, audio=None)
                        )
                    ],
                )
            ]

        def __aiter__(self):
            self._idx = 0
            return self

        async def __anext__(self):
            if self._idx >= len(self._chunks):
                raise StopAsyncIteration
            chunk = self._chunks[self._idx]
            self._idx += 1
            return chunk

        async def close(self):
            pass

    class _FakeCompletions:
        async def create(self, **kwargs):
            return _FakeStream()

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr("pipecat.services.openai.base_llm.AsyncOpenAI", _FakeAsyncOpenAI)

    service = OpenAILLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["provider.request_id"] == "req_openai_1"
    assert span.attributes["gen_ai.response.id"] == "chatcmpl-123"


@pytest.mark.asyncio
async def test_sambanova_llm_records_request_id_and_response_id(span_exporter, monkeypatch):
    class _FakeStream:
        def __init__(self):
            self.response = SimpleNamespace(headers={"x-request-id": "req_samba_1"})
            self._chunks = [
                SimpleNamespace(
                    id="chatcmpl-samba-1",
                    model="Meta-Llama-3.3-70B-Instruct",
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Hello!", tool_calls=None, audio=None)
                        )
                    ],
                )
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __aiter__(self):
            self._idx = 0
            return self

        async def __anext__(self):
            if self._idx >= len(self._chunks):
                raise StopAsyncIteration
            chunk = self._chunks[self._idx]
            self._idx += 1
            return chunk

    class _FakeCompletions:
        async def create(self, **kwargs):
            return _FakeStream()

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr("pipecat.services.openai.base_llm.AsyncOpenAI", _FakeAsyncOpenAI)

    service = SambaNovaLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["provider.request_id"] == "req_samba_1"
    assert span.attributes["gen_ai.response.id"] == "chatcmpl-samba-1"


@pytest.mark.asyncio
async def test_anthropic_llm_records_request_id_and_response_id(span_exporter):
    class _FakeAnthropicStream:
        def __init__(self):
            self.response = SimpleNamespace(headers={"request-id": "req_anthropic_1"})
            self._events = [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        id="msg_123",
                        usage=SimpleNamespace(
                            input_tokens=1,
                            output_tokens=1,
                            cache_creation_input_tokens=None,
                            cache_read_input_tokens=None,
                            output_tokens_details=None,
                        ),
                    ),
                ),
                SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text="Hi!")),
                SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn", stop_details=None),
                    usage=None,
                ),
            ]

        def __aiter__(self):
            self._idx = 0
            return self

        async def __anext__(self):
            if self._idx >= len(self._events):
                raise StopAsyncIteration
            ev = self._events[self._idx]
            self._idx += 1
            return ev

    class _FakeMessages:
        async def create(self, **kwargs):
            return _FakeAnthropicStream()

    client = SimpleNamespace(beta=SimpleNamespace(messages=_FakeMessages()))
    service = AnthropicLLMService(api_key="test-key", client=client)
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["provider.request_id"] == "req_anthropic_1"
    assert span.attributes["gen_ai.response.id"] == "msg_123"


@pytest.mark.asyncio
async def test_google_llm_records_response_id(span_exporter, monkeypatch):
    from google.genai.types import Candidate, Content, GenerateContentResponse, Part

    class _FakeModels:
        async def generate_content_stream(self, **kwargs):
            async def gen():
                yield GenerateContentResponse(
                    response_id="resp_gemini_1",
                    candidates=[Candidate(content=Content(role="model", parts=[Part(text="Hi!")]))],
                )

            return gen()

    class _FakeGenaiClient:
        def __init__(self, **kwargs):
            self.aio = SimpleNamespace(models=_FakeModels(), aclose=self._aclose)

        async def _aclose(self):
            pass

    monkeypatch.setattr("pipecat.services.google.llm.genai.Client", _FakeGenaiClient)

    service = GoogleLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["gen_ai.response.id"] == "resp_gemini_1"
    assert span.attributes["provider.request_id"] == "resp_gemini_1"


@pytest.mark.asyncio
async def test_google_interactions_llm_records_interaction_id(span_exporter, monkeypatch):
    from google.genai.interactions import InteractionCompletedEvent, StepDelta, StepStart, StepStop

    class _FakeInteractions:
        async def create(self, **kwargs):
            async def gen():
                yield StepStart.model_validate(
                    {"index": 0, "step": {"type": "model_output"}, "event_type": "step.start"}
                )
                yield StepDelta.model_validate(
                    {
                        "index": 0,
                        "delta": {"type": "text", "text": "Hi!"},
                        "event_type": "step.delta",
                    }
                )
                yield StepStop.model_validate({"index": 0, "event_type": "step.stop"})
                yield InteractionCompletedEvent.model_validate(
                    {
                        "event_type": "interaction.completed",
                        "interaction": {
                            "id": "inter_123",
                            "model": "gemini-3.6-flash",
                            "status": "completed",
                            "created": "2026-01-01T00:00:00Z",
                            "updated": "2026-01-01T00:00:00Z",
                            "steps": [],
                        },
                    }
                )

            return gen()

    class _FakeGenaiClient:
        def __init__(self, **kwargs):
            self.aio = SimpleNamespace(interactions=_FakeInteractions(), aclose=self._aclose)

        async def _aclose(self):
            pass

    monkeypatch.setattr("pipecat.services.google.interactions.llm.genai.Client", _FakeGenaiClient)

    service = GoogleInteractionsLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "llm" and s.attributes.get("gen_ai.response.id")
    ]
    assert span.attributes["gen_ai.response.id"] == "inter_123"
    assert span.attributes["provider.request_id"] == "inter_123"


@pytest.mark.asyncio
async def test_aws_bedrock_llm_records_request_id(span_exporter, monkeypatch):
    class _FakeBedrockClient:
        async def converse_stream(self, **kwargs):
            async def stream():
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockDelta": {"delta": {"text": "Hi!"}, "contentBlockIndex": 0}}
                yield {"contentBlockStop": {"contentBlockIndex": 0}}
                yield {"messageStop": {"stopReason": "end_turn"}}

            return {"ResponseMetadata": {"RequestId": "aws-req-777"}, "stream": stream()}

    class _FakeSession:
        @asynccontextmanager
        async def create_client(self, **kwargs):
            yield _FakeBedrockClient()

    monkeypatch.setattr(
        "pipecat.services.aws.llm.aiobotocore.session.get_session", lambda: _FakeSession()
    )

    service = AWSBedrockLLMService(aws_region="us-east-1")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["provider.request_id"] == "aws-req-777"


@pytest.mark.asyncio
async def test_openai_responses_http_llm_records_request_and_response_id(
    span_exporter, monkeypatch
):
    from openai.types.responses import ResponseCompletedEvent, ResponseTextDeltaEvent

    class _FakeStream:
        def __init__(self):
            self.response = SimpleNamespace(headers={"x-request-id": "req_resp_http_1"})
            self._events = [
                ResponseTextDeltaEvent.model_construct(
                    type="response.output_text.delta", delta="Hi!"
                ),
                ResponseCompletedEvent.model_construct(
                    type="response.completed",
                    response=SimpleNamespace(
                        id="resp_http_1", model="gpt-4.1", usage=None, output=[]
                    ),
                ),
            ]

        def __aiter__(self):
            self._idx = 0
            return self

        async def __anext__(self):
            if self._idx >= len(self._events):
                raise StopAsyncIteration
            ev = self._events[self._idx]
            self._idx += 1
            return ev

        async def close(self):
            pass

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.responses = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs):
            return _FakeStream()

    monkeypatch.setattr("pipecat.services.openai.responses.llm.AsyncOpenAI", _FakeAsyncOpenAI)

    service = OpenAIResponsesHttpLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["provider.request_id"] == "req_resp_http_1"
    assert span.attributes["gen_ai.response.id"] == "resp_http_1"


@pytest.mark.asyncio
async def test_openai_responses_ws_llm_records_response_id(span_exporter, monkeypatch):
    class _FakeResponsesWS:
        def __init__(self):
            self.state = State.OPEN
            self.incoming: asyncio.Queue[str | None] = asyncio.Queue()

        async def send(self, data: str):
            msg = json.loads(data)
            if msg.get("type") == "response.create":
                lane = msg.get("stream_id")
                for event in [
                    {
                        "type": "response.created",
                        "stream_id": lane,
                        "response": {"id": "resp_ws_1"},
                    },
                    {
                        "type": "response.output_text.delta",
                        "stream_id": lane,
                        "delta": "Hi!",
                    },
                    {
                        "type": "response.completed",
                        "stream_id": lane,
                        "response": {
                            "id": "resp_ws_1",
                            "model": "gpt-4.1",
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "id": "msg_1",
                                    "role": "assistant",
                                    "status": "completed",
                                    "content": [{"type": "output_text", "text": "Hi!"}],
                                }
                            ],
                        },
                    },
                ]:
                    self.incoming.put_nowait(json.dumps(event))

        async def recv(self):
            return await self.__anext__()

        async def ping(self):
            pass

        async def close(self):
            self.state = State.CLOSED
            self.incoming.put_nowait(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    fake_ws = _FakeResponsesWS()

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = OpenAIResponsesLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["gen_ai.response.id"] == "resp_ws_1"
    assert span.attributes["provider.request_id"] == "resp_ws_1"


@pytest.mark.asyncio
async def test_openai_realtime_llm_records_session_and_response_id(span_exporter, monkeypatch):
    class _FakeRealtimeWS:
        def __init__(self):
            self.state = State.OPEN
            self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
            self.incoming.put_nowait(
                json.dumps(
                    {
                        "event_id": "evt_1",
                        "type": "session.created",
                        "session": {"id": "sess_rt_1", "type": "realtime"},
                    }
                )
            )

        async def send(self, data: str):
            msg = json.loads(data)
            if msg.get("type") == "session.update":
                self.incoming.put_nowait(
                    json.dumps(
                        {
                            "event_id": "evt_2",
                            "type": "session.updated",
                            "session": {"id": "sess_rt_1", "type": "realtime"},
                        }
                    )
                )
                for ev in [
                    {
                        "event_id": "evt_3",
                        "type": "response.created",
                        "response": {"id": "resp_rt_1"},
                    },
                    {
                        "event_id": "evt_3b",
                        "type": "conversation.item.added",
                        "item": {
                            "id": "item_1",
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                        },
                    },
                    {
                        "event_id": "evt_4",
                        "type": "response.output_text.delta",
                        "response_id": "resp_rt_1",
                        "item_id": "item_1",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "Hello!",
                    },
                    {
                        "event_id": "evt_5",
                        "type": "response.done",
                        "response": {
                            "id": "resp_rt_1",
                            "object": "realtime.response",
                            "status": "completed",
                            "status_details": None,
                            "output": [],
                            "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                        },
                    },
                ]:
                    self.incoming.put_nowait(json.dumps(ev))

        async def recv(self):
            return await self.__anext__()

        async def ping(self):
            pass

        async def close(self):
            self.state = State.CLOSED
            self.incoming.put_nowait(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    fake_ws = _FakeRealtimeWS()

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.openai.realtime.llm.websocket_connect", fake_connect)

    service = OpenAIRealtimeLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            SleepFrame(0.05),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm_response"]
    assert span.attributes["provider.session_id"] == "sess_rt_1"
    assert span.attributes["gen_ai.response.id"] == "resp_rt_1"
    assert span.attributes["provider.request_id"] == "resp_rt_1"


@pytest.mark.asyncio
async def test_cartesia_turns_stt_records_session_id(span_exporter, monkeypatch):
    fake_ws = _FakeSTTWebsocket(
        on_connect=[{"type": "connected", "request_id": "cart-stt-1"}],
        replies=[{"type": "turn.end", "transcript": "hello cartesia"}],
    )

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = CartesiaTurnsSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert span.attributes["provider.session_id"] == "cart-stt-1"


@pytest.mark.asyncio
async def test_cartesia_http_tts_records_request_id(span_exporter):
    session = _FakeHttpSession(
        _FakeHttpResponse(headers={"X-Request-ID": "cart-tts-req-1"}, body=AUDIO)
    )

    service = CartesiaHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=CartesiaHttpTTSService.Settings(voice="voice-1"),
        sample_rate=16000,
    )
    await _run_pipeline(
        service,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi."),
            LLMFullResponseEndFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "tts"]
    assert span.attributes["provider.request_id"] == "cart-tts-req-1"


@pytest.mark.asyncio
async def test_inworld_stt_and_http_tts_record_request_ids(span_exporter, monkeypatch):
    sent_headers: dict[str, str] = {}
    fake_ws = _FakeSTTWebsocket(
        replies=[
            {
                "result": {
                    "transcription": {
                        "transcript": "hello inworld",
                        "isFinal": True,
                    }
                }
            }
        ]
    )

    async def fake_connect(*args, **kwargs):
        for k, v in kwargs.get("additional_headers") or []:
            sent_headers[k] = v
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    stt = InworldSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        stt,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [stt_span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert stt_span.attributes["provider.session_id"] == sent_headers["X-Request-Id"]

    span_exporter.clear()

    audio_b64 = base64.b64encode(AUDIO).decode("ascii")
    line = json.dumps({"result": {"audioContent": audio_b64}}).encode("utf-8") + b"\n"
    session = _FakeHttpSession(
        _FakeHttpResponse(headers={"X-Request-Id": "inw-tts-req-1"}, lines=[line])
    )
    tts = InworldHttpTTSService(
        api_key="test-key",
        aiohttp_session=session,  # type: ignore[arg-type]
        settings=InworldHttpTTSService.Settings(voice="Ashley"),
        sample_rate=16000,
    )
    await _run_pipeline(
        tts,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi."),
            LLMFullResponseEndFrame(),
            EndFrame(),
        ],
    )

    [tts_span] = [s for s in span_exporter.get_finished_spans() if s.name == "tts"]
    assert tts_span.attributes["provider.request_id"] == "inw-tts-req-1"


@pytest.mark.asyncio
async def test_assemblyai_tts_records_session_id(span_exporter, monkeypatch):
    class _FakeAssemblyAIWS:
        def __init__(self):
            self.state = State.OPEN
            self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
            self.incoming.put_nowait(
                json.dumps({"type": "Begin", "id": "aai-sess-1", "configuration": {}})
            )

        async def send(self, data: str):
            msg = json.loads(data)
            if msg.get("type") == "Flush":
                flush_id = msg.get("flush_id", 0)
                audio_b64 = base64.b64encode(AUDIO).decode("ascii")
                self.incoming.put_nowait(
                    json.dumps({"type": "Audio", "flush_id": flush_id, "audio": audio_b64})
                )
                self.incoming.put_nowait(json.dumps({"type": "FlushDone", "flush_id": flush_id}))

        async def recv(self):
            return await self.__anext__()

        async def ping(self):
            pass

        async def close(self):
            self.state = State.CLOSED
            self.incoming.put_nowait(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    fake_ws = _FakeAssemblyAIWS()

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = AssemblyAITTSService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi."),
            LLMFullResponseEndFrame(),
            SleepFrame(0.05),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "tts"]
    assert span.attributes["provider.session_id"] == "aai-sess-1"


@pytest.mark.asyncio
async def test_meta_stt_records_session_id(span_exporter, monkeypatch):
    class _FakeMetaWS:
        def __init__(self):
            self.state = State.OPEN
            self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
            self.incoming.put_nowait(json.dumps({"type": "ack", "sessionId": "meta-sess-1"}))

        async def send(self, data):
            if isinstance(data, bytes):
                self.incoming.put_nowait(
                    json.dumps(
                        {
                            "type": "speechComplete",
                            "transcript": "hello meta",
                            "turnId": 1,
                        }
                    )
                )

        async def recv(self):
            return await self.__anext__()

        async def ping(self):
            pass

        async def close(self):
            self.state = State.CLOSED
            self.incoming.put_nowait(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    fake_ws = _FakeMetaWS()

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = MetaSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert span.attributes["provider.session_id"] == "meta-sess-1"


@pytest.mark.asyncio
async def test_resembleai_tts_records_request_id(span_exporter, monkeypatch):
    class _FakeResembleWS:
        def __init__(self):
            self.state = State.OPEN
            self.incoming: asyncio.Queue[str | None] = asyncio.Queue()

        async def send(self, data: str):
            msg = json.loads(data)
            req_id = msg.get("request_id")
            if req_id is not None:
                audio_b64 = base64.b64encode(AUDIO).decode("ascii")
                self.incoming.put_nowait(
                    json.dumps({"type": "audio", "request_id": req_id, "audio_content": audio_b64})
                )
                self.incoming.put_nowait(json.dumps({"type": "audio_end", "request_id": req_id}))

        async def recv(self):
            return await self.__anext__()

        async def ping(self):
            pass

        async def close(self):
            self.state = State.CLOSED
            self.incoming.put_nowait(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    fake_ws = _FakeResembleWS()

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = ResembleAITTSService(
        api_key="test-key",
        settings=ResembleAITTSService.Settings(voice="voice-1"),
        sample_rate=16000,
    )
    await _run_pipeline(
        service,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi."),
            LLMFullResponseEndFrame(),
            SleepFrame(0.05),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "tts"]
    assert span.attributes["provider.request_id"] == "0"


@pytest.mark.asyncio
async def test_websocket_reconnect_without_header_clears_stale_handshake_id(
    span_exporter, monkeypatch
):
    ws_first = _FakeSTTWebsocket(
        handshake_headers={"dg-request-id": "dg-conn-1"},
        replies=[
            {
                "type": "Results",
                "is_final": True,
                "channel": {"alternatives": [{"transcript": "first turn", "words": []}]},
                "metadata": {"model_info": {"name": "nova-3", "arch": "nova-3"}},
            }
        ],
    )
    ws_second = _FakeSTTWebsocket(
        handshake_headers={},
        replies=[
            {
                "type": "Results",
                "is_final": True,
                "channel": {"alternatives": [{"transcript": "second turn", "words": []}]},
                "metadata": {"model_info": {"name": "nova-3", "arch": "nova-3"}},
            }
        ],
    )
    connections = [ws_first, ws_second]

    async def fake_connect(*args, **kwargs):
        return connections.pop(0)

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = DeepgramSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            STTUpdateSettingsFrame(delta=DeepgramSTTService.Settings(model="nova-2")),
            SleepFrame(0.05),
            VADUserStartedSpeakingFrame(timestamp=2.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert len(spans) == 2
    assert spans[0].attributes["provider.session_id"] == "dg-conn-1"
    assert "provider.session_id" not in spans[1].attributes


@pytest.mark.asyncio
async def test_gladia_stt_preserves_session_id_over_websocket_handshake_header(
    span_exporter, monkeypatch
):
    class _FakeGladiaSession(_FakeHttpSession):
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def close(self):
            pass

    fake_session = _FakeGladiaSession(
        _FakeHttpResponse(
            headers={},
            json_data={"id": "gladia-sess-1", "url": "wss://api.gladia.io/v2/live?token=1"},
        )
    )
    monkeypatch.setattr(
        "pipecat.services.gladia.stt.aiohttp.ClientSession", lambda *a, **kw: fake_session
    )

    fake_ws = _FakeSTTWebsocket(
        handshake_headers={"x-request-id": "ws-handshake-should-not-win"},
        replies=[
            {
                "type": "transcript",
                "data": {"is_final": True, "utterance": {"text": "hello gladia", "language": "en"}},
            }
        ],
    )

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", fake_connect)

    service = GladiaSTTService(api_key="test-key", sample_rate=16000)
    await _run_pipeline(
        service,
        [
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.1),
            UserAudioRawFrame(audio=AUDIO, sample_rate=16000, num_channels=1),
            SleepFrame(0.05),
            UserStoppedSpeakingFrame(),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "stt"]
    assert span.attributes["provider.session_id"] == "gladia-sess-1"


@pytest.mark.asyncio
async def test_nvidia_llm_records_request_id_before_stream_wrapping(span_exporter, monkeypatch):
    class _FakeStream:
        def __init__(self):
            self.response = SimpleNamespace(headers={"x-request-id": "req_nvidia_1"})
            self._chunks = [
                SimpleNamespace(
                    id="chatcmpl-nvidia-1",
                    model="meta/llama-3.1-8b-instruct",
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="Hello!", tool_calls=None, audio=None)
                        )
                    ],
                )
            ]

        def __aiter__(self):
            self._idx = 0
            return self

        async def __anext__(self):
            if self._idx >= len(self._chunks):
                raise StopAsyncIteration
            chunk = self._chunks[self._idx]
            self._idx += 1
            return chunk

        async def close(self):
            pass

    class _FakeCompletions:
        async def create(self, **kwargs):
            return _FakeStream()

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr("pipecat.services.openai.base_llm.AsyncOpenAI", _FakeAsyncOpenAI)

    service = NvidiaLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["provider.request_id"] == "req_nvidia_1"
    assert span.attributes["gen_ai.response.id"] == "chatcmpl-nvidia-1"


@pytest.mark.asyncio
async def test_openai_responses_http_records_response_id_on_failed_event(
    span_exporter, monkeypatch
):
    from openai.types.responses import ResponseFailedEvent

    class _FakeStream:
        def __init__(self):
            self.response = SimpleNamespace(headers={"x-request-id": "req_resp_fail_1"})
            self._events = [
                ResponseFailedEvent.model_construct(
                    type="response.failed",
                    response=SimpleNamespace(
                        id="resp_fail_1",
                        model="gpt-4.1",
                        usage=None,
                        error=SimpleNamespace(message="boom"),
                    ),
                ),
            ]

        def __aiter__(self):
            self._idx = 0
            return self

        async def __anext__(self):
            if self._idx >= len(self._events):
                raise StopAsyncIteration
            ev = self._events[self._idx]
            self._idx += 1
            return ev

        async def close(self):
            pass

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            self.responses = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs):
            return _FakeStream()

    monkeypatch.setattr("pipecat.services.openai.responses.llm.AsyncOpenAI", _FakeAsyncOpenAI)

    service = OpenAIResponsesHttpLLMService(api_key="test-key")
    await _run_pipeline(
        service,
        [
            LLMContextFrame(LLMContext([{"role": "user", "content": "Hi"}])),
            EndFrame(),
        ],
    )

    [span] = [s for s in span_exporter.get_finished_spans() if s.name == "llm"]
    assert span.attributes["provider.request_id"] == "req_resp_fail_1"
    assert span.attributes["gen_ai.response.id"] == "resp_fail_1"


@pytest.mark.asyncio
async def test_realtime_llm_pending_reply_keeps_its_own_response_and_session_ids(
    span_exporter, monkeypatch
):
    class _FakeRealtimeWS:
        def __init__(self):
            self.state = State.OPEN
            self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
            self.incoming.put_nowait(
                json.dumps(
                    {
                        "event_id": "evt_1",
                        "type": "session.created",
                        "session": {"id": "sess_1", "type": "realtime"},
                    }
                )
            )

        async def send(self, data: str):
            msg = json.loads(data)
            if msg.get("type") == "session.update":
                self.incoming.put_nowait(
                    json.dumps(
                        {
                            "event_id": "evt_2",
                            "type": "session.updated",
                            "session": {"id": "sess_1", "type": "realtime"},
                        }
                    )
                )

        def emit(self, ev: dict):
            self.incoming.put_nowait(json.dumps(ev))

        async def recv(self):
            return await self.__anext__()

        async def ping(self):
            pass

        async def close(self):
            self.state = State.CLOSED
            self.incoming.put_nowait(None)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.incoming.get()
            if item is None:
                raise StopAsyncIteration
            return item

    fake_ws = _FakeRealtimeWS()

    async def fake_connect(*args, **kwargs):
        return fake_ws

    monkeypatch.setattr("pipecat.services.openai.realtime.llm.websocket_connect", fake_connect)

    service = OpenAIRealtimeLLMService(api_key="test-key")

    async def drive():
        worker = PipelineWorker(
            Pipeline([service]),
            enable_rtvi=False,
            enable_tracing=True,
            cancel_on_idle_timeout=False,
        )
        started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def _on_started(w, frame):
            started.set()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)

        async def script():
            await asyncio.wait_for(started.wait(), timeout=5.0)
            # Mark speech end so reply A waits in the export grace period instead of exporting immediately.
            await worker.queue_frame(VADUserStoppedSpeakingFrame(timestamp=1.0, stop_secs=0.1))
            await asyncio.sleep(0.02)

            # Reply A under sess_1
            fake_ws.emit(
                {
                    "event_id": "evt_a1",
                    "type": "response.created",
                    "response": {"id": "resp_A"},
                }
            )
            fake_ws.emit(
                {
                    "event_id": "evt_a2",
                    "type": "conversation.item.added",
                    "item": {"id": "item_A", "type": "message", "role": "assistant", "content": []},
                }
            )
            fake_ws.emit(
                {
                    "event_id": "evt_a3",
                    "type": "response.output_text.delta",
                    "response_id": "resp_A",
                    "item_id": "item_A",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "First",
                }
            )
            fake_ws.emit(
                {
                    "event_id": "evt_a4",
                    "type": "response.done",
                    "response": {
                        "id": "resp_A",
                        "object": "realtime.response",
                        "status": "completed",
                        "status_details": None,
                        "output": [],
                        "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                    },
                }
            )
            await asyncio.sleep(0.03)

            # While A is still pending in grace period, session changes to sess_2 and response B starts
            # BEFORE B's assistant item pushes LLMFullResponseStartFrame.
            fake_ws.emit(
                {
                    "event_id": "evt_s2",
                    "type": "session.created",
                    "session": {"id": "sess_2", "type": "realtime"},
                }
            )
            fake_ws.emit(
                {
                    "event_id": "evt_b1",
                    "type": "response.created",
                    "response": {"id": "resp_B"},
                }
            )
            fake_ws.emit(
                {
                    "event_id": "evt_b2",
                    "type": "conversation.item.added",
                    "item": {"id": "item_B", "type": "message", "role": "assistant", "content": []},
                }
            )
            fake_ws.emit(
                {
                    "event_id": "evt_b3",
                    "type": "response.output_text.delta",
                    "response_id": "resp_B",
                    "item_id": "item_B",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "Second",
                }
            )
            fake_ws.emit(
                {
                    "event_id": "evt_b4",
                    "type": "response.done",
                    "response": {
                        "id": "resp_B",
                        "object": "realtime.response",
                        "status": "completed",
                        "status_details": None,
                        "output": [],
                        "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                    },
                }
            )
            await asyncio.sleep(0.05)
            await worker.queue_frame(EndFrame())

        await asyncio.gather(script(), runner.run())

    await drive()

    spans = [s for s in span_exporter.get_finished_spans() if s.name == "llm_response"]
    assert len(spans) == 2
    assert spans[0].attributes["gen_ai.response.id"] == "resp_A"
    assert spans[0].attributes["provider.session_id"] == "sess_1"
    assert spans[1].attributes["gen_ai.response.id"] == "resp_B"
    assert spans[1].attributes["provider.session_id"] == "sess_2"
