#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for GeminiLiveInteractionsLLMService.

A fake Live Interactions server runs on localhost (``aiohttp``): it answers
``POST /interactions`` with an interaction id and serves the WebSocket, records
every client event and plays scripted server events. No request leaves the
machine.
"""

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import unused_port

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputImageRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    SpeechOutputAudioRawFrame,
    TranscriptionFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.gemini_live_interactions import events
from pipecat.services.google.gemini_live_interactions.llm import (
    MAX_RECONNECTS,
    GeminiLiveInteractionsLLMService,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test

ServerScript = Callable[["FakeServer", web.WebSocketResponse, int], Awaitable[None]]


class FakeServer:
    """A Live Interactions server on localhost that records what clients send."""

    def __init__(self, script: ServerScript | None = None):
        self.script = script
        self.created: list[dict[str, Any]] = []
        self.received: list[dict[str, Any]] = []
        self.connections = 0
        self.headers: list[dict[str, str]] = []
        self.script_done = asyncio.Event()
        self.runner: web.AppRunner | None = None
        self.port = unused_port()

    async def __aenter__(self) -> "FakeServer":
        app = web.Application()
        app.router.add_post("/v1beta/interactions", self.create)
        app.router.add_get("/v1beta/interactions/live", self.live)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        return self

    async def __aexit__(self, *exc):
        assert self.runner is not None
        await self.runner.cleanup()

    def service(self, **kwargs) -> GeminiLiveInteractionsLLMService:
        return GeminiLiveInteractionsLLMService(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{self.port}/v1beta",
            ws_url=f"ws://127.0.0.1:{self.port}/v1beta/interactions/live",
            **kwargs,
        )

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [e for e in self.received if e.get("event_type") == event_type]

    async def create(self, request: web.Request) -> web.Response:
        self.headers.append(dict(request.headers))
        self.created.append(await request.json())
        return web.json_response({"id": "int_test_1", "status": "in_progress"})

    async def run_script(self, ws: web.WebSocketResponse, connection: int):
        if self.script:
            await self.script(self, ws, connection)
        self.script_done.set()

    async def live(self, request: web.Request) -> web.WebSocketResponse:
        self.headers.append(dict(request.headers))
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.connections += 1
        self.received.append(await ws.receive_json())
        await ws.send_json({"event_type": "interaction.connected"})
        script_task = asyncio.create_task(self.run_script(ws, self.connections))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    break
                event = json.loads(msg.data)
                self.received.append(event)
                if event.get("event_type") == "interaction.complete":
                    await ws.send_json({"event_type": "interaction.completed", "usage": {}})
                    await ws.close()
        finally:
            script_task.cancel()
        return ws


class ServiceFrames(BaseObserver):
    """Records the frames a service pushes, in order."""

    def __init__(self, service: GeminiLiveInteractionsLLMService):
        super().__init__()
        self.service = service
        self.frames: list[Frame] = []

    async def on_push_frame(self, data: FramePushed):
        if data.source is self.service and data.first_push:
            self.frames.append(data.frame)

    def of_types(self, *types: type) -> list[Any]:
        return [f for f in self.frames if isinstance(f, types)]

    def audio_seconds(self) -> float:
        audio = self.of_types(SpeechOutputAudioRawFrame)
        return sum(len(f.audio) for f in audio) / (24000 * 2)


def _audio_event(seconds: float) -> dict[str, Any]:
    pcm = bytes(int(24000 * seconds) * 2)
    return {"event_type": "output.audio.append", "data": base64.b64encode(pcm).decode()}


def _context(tools: ToolsSchema | None = None) -> LLMContext:
    return LLMContext(tools=tools) if tools is not None else LLMContext()


def _weather_tool() -> FunctionSchema:
    return FunctionSchema(
        name="get_weather",
        description="Get the weather.",
        properties={"location": {"type": "string"}},
        required=["location"],
    )


async def _run(server: FakeServer, service, *frames, observer: ServiceFrames | None = None):
    """Run the service until the server's script is done, plus ``frames``."""
    return await run_test(
        service,
        frames_to_send=[
            LLMContextFrame(_context()),
            WaitUntilFrame(condition=server.script_done.is_set),
            *frames,
        ],
        observers=[observer] if observer else None,
    )


#
# events
#


def test_parse_batched_and_unknown_events():
    frame = json.dumps(
        {
            "events": [
                {"event_type": "output.transcript.start", "transcript_id": "t1", "source": "user"},
                {"event_type": "step.delta", "index": 0},
            ]
        }
    )
    parsed = events.parse_server_events(frame)
    assert isinstance(parsed[0], events.TranscriptStartEvent)
    assert parsed[0].source == "user"
    assert isinstance(parsed[1], events.UnknownServerEvent)
    assert parsed[1].model_extra == {"index": 0}


def test_parse_rejects_events_without_type():
    with pytest.raises(ValueError):
        events.parse_server_events(json.dumps({"text": "no type"}))


#
# interaction creation and lifecycle
#


@pytest.mark.asyncio
async def test_interaction_is_created_from_settings_and_context():
    async with FakeServer() as server:
        service = server.service(
            settings=GeminiLiveInteractionsLLMService.Settings(
                system_instruction="Greet the user.",
                voice="Fola",
                language="en-US",
                thinking_level="low",
            )
        )
        await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(_context(tools=ToolsSchema([_weather_tool()]))),
                WaitUntilFrame(condition=server.script_done.is_set),
            ],
        )

    assert server.created == [
        {
            "model": "gemini-live-duplex-1",
            "store": False,
            "system_instruction": "Greet the user.",
            "generation_config": {
                "audio_config": {"input_stream": "audio/pcm;rate=16000"},
                "thinking_level": "low",
                "speech_config": [{"voice": "Fola", "language": "en-US"}],
            },
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
            ],
        }
    ]
    assert server.headers[0]["x-goog-api-key"] == "test-key"
    assert server.headers[0]["api-revision"] == "2026-05-20"
    assert service.interaction_id == "int_test_1"
    # The socket attaches to the interaction, and the end of the pipeline ends it.
    assert server.received[0] == {"event_type": "interaction.connect", "id": "int_test_1"}
    assert server.of_type("interaction.complete") == [{"event_type": "interaction.complete"}]


@pytest.mark.asyncio
async def test_unset_options_are_not_sent():
    async with FakeServer() as server:
        service = server.service(
            settings=GeminiLiveInteractionsLLMService.Settings(model="gemini-live-1")
        )
        await _run(server, service)

    body = server.created[0]
    assert body["model"] == "gemini-live-1"
    assert "system_instruction" not in body
    assert "tools" not in body
    assert set(body["generation_config"]) == {"audio_config"}


@pytest.mark.asyncio
async def test_reconnects_to_the_same_interaction():
    async def script(server: FakeServer, ws: web.WebSocketResponse, connection: int):
        if connection == 1:
            await ws.send_json({"event_type": "interaction.requires_reconnection"})
            await ws.close()

    async with FakeServer(script) as server:
        service = server.service()
        await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(_context()),
                WaitUntilFrame(condition=lambda: server.connections >= 2),
                SleepFrame(sleep=0.1),
            ],
        )

    connects = server.of_type("interaction.connect")
    assert connects == [{"event_type": "interaction.connect", "id": "int_test_1"}] * 2
    assert len(server.created) == 1


@pytest.mark.asyncio
async def test_gives_up_when_the_connection_keeps_dropping():
    async def script(server: FakeServer, ws: web.WebSocketResponse, connection: int):
        await ws.close()

    async with FakeServer(script) as server:
        service = server.service()
        _, up = await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(_context()),
                WaitUntilFrame(condition=lambda: server.connections > MAX_RECONNECTS, timeout=10),
                SleepFrame(sleep=0.2),
            ],
        )

    assert server.connections == MAX_RECONNECTS + 1
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert errors and "reconnecting failed" in errors[-1].error


@pytest.mark.asyncio
async def test_function_result_waits_for_the_next_connection():
    async def script(server: FakeServer, ws: web.WebSocketResponse, connection: int):
        if connection == 1:
            await ws.send_json(
                {
                    "event_type": "function_call",
                    "call_id": "call_1",
                    "name": "slow",
                    "arguments": {},
                }
            )
            await ws.send_json({"event_type": "interaction.requires_reconnection"})
            await ws.close()

    async def slow(params: FunctionCallParams):
        await asyncio.sleep(0.3)
        await params.result_callback("done")

    async with FakeServer(script) as server:
        service = server.service()
        service.register_function("slow", slow)
        await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(_context()),
                WaitUntilFrame(condition=lambda: server.of_type("function_result")),
            ],
        )

    assert server.connections == 2
    assert server.of_type("function_result") == [
        {
            "event_type": "function_result",
            "call_id": "call_1",
            "name": "slow",
            "is_error": False,
            "result": {"value": "done"},
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "expect_keepalive"),
    [("gemini-live-duplex-1", True), ("gemini-live-1", False)],
)
async def test_keepalive_only_for_duplex(model, expect_keepalive):
    async with FakeServer() as server:
        service = server.service(settings=GeminiLiveInteractionsLLMService.Settings(model=model))
        await _run(server, service, SleepFrame(sleep=0.35))

    audio = server.of_type("input.audio.append")
    assert bool(audio) is expect_keepalive
    assert not server.of_type("input.audio.stop")
    for event in audio:
        # 100 ms of 16 kHz, 16-bit silence.
        assert base64.b64decode(event["data"]) == bytes(3200)


#
# output
#


@pytest.mark.asyncio
async def test_model_reply_becomes_audio_and_turn_frames():
    async def script(server: FakeServer, ws: web.WebSocketResponse, connection: int):
        await ws.send_json(
            {
                "events": [
                    {
                        "event_type": "output.transcript.start",
                        "transcript_id": "m1",
                        "source": "model",
                    },
                    _audio_event(0.1),
                    {
                        "event_type": "output.transcript.delta",
                        "transcript_id": "m1",
                        "text": "Hello",
                        "transcription_type": "interim",
                    },
                    {
                        "event_type": "output.transcript.delta",
                        "transcript_id": "m1",
                        "text": "Hello there.",
                        "transcription_type": "final",
                    },
                    {"event_type": "output.transcript.stop", "transcript_id": "m1"},
                ]
            }
        )

    async with FakeServer(script) as server:
        service = server.service()
        pushed = ServiceFrames(service)
        await _run(server, service, SleepFrame(sleep=0.2), observer=pushed)

    kinds = [
        type(f)
        for f in pushed.of_types(
            LLMFullResponseStartFrame,
            TTSStartedFrame,
            SpeechOutputAudioRawFrame,
            LLMTextFrame,
            TTSTextFrame,
            TTSStoppedFrame,
            LLMFullResponseEndFrame,
        )
    ]
    # Each audio chunk is one frame; only the final text is spoken text.
    assert kinds == [
        LLMFullResponseStartFrame,
        TTSStartedFrame,
        SpeechOutputAudioRawFrame,
        LLMTextFrame,
        TTSTextFrame,
        TTSStoppedFrame,
        LLMFullResponseEndFrame,
    ]
    assert all(f.sample_rate == 24000 for f in pushed.of_types(SpeechOutputAudioRawFrame))
    assert [f.text for f in pushed.of_types(TTSTextFrame)] == ["Hello there."]


@pytest.mark.asyncio
async def test_interrupted_broadcasts_an_interruption_and_closes_the_turn():
    async def script(server: FakeServer, ws: web.WebSocketResponse, connection: int):
        await ws.send_json(
            {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"}
        )
        await ws.send_json(_audio_event(0.1))
        await ws.send_json({"event_type": "output.interrupted"})

    async with FakeServer(script) as server:
        service = server.service(
            settings=GeminiLiveInteractionsLLMService.Settings(model="gemini-live-1")
        )
        pushed = ServiceFrames(service)
        await _run(server, service, SleepFrame(sleep=0.2), observer=pushed)

    # The interruption is broadcast both ways, ahead of the turn's end frames.
    kinds = [
        type(f)
        for f in pushed.of_types(
            LLMFullResponseStartFrame, InterruptionFrame, LLMFullResponseEndFrame
        )
    ]
    assert kinds == [
        LLMFullResponseStartFrame,
        InterruptionFrame,
        InterruptionFrame,
        LLMFullResponseEndFrame,
    ]


#
# transcripts, tools and video
#


@pytest.mark.asyncio
async def test_user_transcripts_go_upstream():
    async def script(server: FakeServer, ws: web.WebSocketResponse, connection: int):
        await ws.send_json(
            {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"}
        )
        for text, kind in (("what's", "interim"), ("What's the weather?", "final")):
            await ws.send_json(
                {
                    "event_type": "output.transcript.delta",
                    "transcript_id": "u1",
                    "text": text,
                    "transcription_type": kind,
                }
            )
        await ws.send_json({"event_type": "output.transcript.stop", "transcript_id": "u1"})

    async with FakeServer(script) as server:
        service = server.service()
        pushed = ServiceFrames(service)
        _, up = await _run(server, service, SleepFrame(sleep=0.2), observer=pushed)

    assert [f.text for f in up if isinstance(f, InterimTranscriptionFrame)] == [
        "what's",
        "What's the weather?",
    ]
    assert [f.text for f in up if isinstance(f, TranscriptionFrame)] == ["What's the weather?"]


@pytest.mark.asyncio
async def test_function_call_result_goes_back_to_the_api():
    async def script(server: FakeServer, ws: web.WebSocketResponse, connection: int):
        await ws.send_json(
            {
                "event_type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": {"location": "Paris"},
            }
        )

    async def get_weather(params: FunctionCallParams):
        await params.result_callback({"conditions": "sunny", "for": params.arguments["location"]})

    async with FakeServer(script) as server:
        service = server.service()
        service.register_function("get_weather", get_weather)
        await run_test(
            service,
            frames_to_send=[
                LLMContextFrame(_context(tools=ToolsSchema([_weather_tool()]))),
                WaitUntilFrame(condition=lambda: server.of_type("function_result")),
            ],
        )

    assert server.of_type("function_result") == [
        {
            "event_type": "function_result",
            "call_id": "call_1",
            "name": "get_weather",
            "is_error": False,
            "result": {"conditions": "sunny", "for": "Paris"},
        }
    ]


@pytest.mark.asyncio
async def test_video_is_sent_as_jpeg_at_most_once_a_second():
    async with FakeServer() as server:
        service = server.service(
            settings=GeminiLiveInteractionsLLMService.Settings(model="gemini-live-1")
        )
        await _run(
            server,
            service,
            WaitUntilFrame(condition=lambda: server.connections >= 1),
            SleepFrame(sleep=0.1),
            InputImageRawFrame(image=bytes(4 * 4 * 3), size=(4, 4), format="RGB"),
            InputImageRawFrame(image=bytes(4 * 4 * 3), size=(4, 4), format="RGB"),
            WaitUntilFrame(condition=lambda: server.of_type("input.video.append")),
            SleepFrame(sleep=0.1),
        )

    video = server.of_type("input.video.append")
    assert len(video) == 1
    assert video[0]["mime_type"] == "image/jpeg"
    assert base64.b64decode(video[0]["data"])[:2] == b"\xff\xd8"
