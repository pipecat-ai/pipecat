#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for how OpenAIRealtimeTTSService maps Realtime responses to audio contexts."""

import asyncio
import base64
import json
from collections.abc import Callable

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.tests.utils import SleepFrame, run_test

# 0.1 s of 24 kHz audio.
AUDIO = b"\x01\x02" * 2400


def _created(context_id: str, response_id: str) -> dict:
    return {
        "type": "response.created",
        "response": {"id": response_id, "metadata": {"context_id": context_id}},
    }


def _done(response_id: str, status: str = "completed") -> dict:
    return {"type": "response.done", "response": {"id": response_id, "status": status}}


def _delta(response_id: str, audio: bytes) -> dict:
    return {
        "type": "response.output_audio.delta",
        "response_id": response_id,
        "delta": base64.b64encode(audio).decode(),
    }


class FakeRealtimeWebsocket:
    """A Realtime API connection that records what the service sends.

    ``respond`` is called with each ``response.create`` message, its response
    ID and the connection, and feeds the server's events back.
    """

    def __init__(self, respond: Callable[[dict, str, "FakeRealtimeWebsocket"], None]):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._respond = respond
        self._incoming: asyncio.Queue[str] = asyncio.Queue()

    @property
    def responses(self) -> list[dict]:
        return [m["response"] for m in self.sent if m["type"] == "response.create"]

    def feed(self, event: dict):
        self._incoming.put_nowait(json.dumps(event))

    async def send(self, data: str):
        message = json.loads(data)
        self.sent.append(message)
        if message["type"] == "response.create":
            self._respond(message, f"resp-{len(self.responses)}", self)

    async def close(self):
        self.state = State.CLOSED

    async def __aiter__(self):
        while True:
            yield await self._incoming.get()


def speak(message: dict, response_id: str, ws: FakeRealtimeWebsocket):
    """Answer a response.create with one chunk of audio."""
    ws.feed(_created(message["response"]["metadata"]["context_id"], response_id))
    ws.feed(_delta(response_id, AUDIO))
    ws.feed(_done(response_id))


def stay_silent(message: dict, response_id: str, ws: FakeRealtimeWebsocket):
    """Leave a response.create unanswered."""


class FakeRealtime:
    """Opens a FakeRealtimeWebsocket for each connection the service makes."""

    def __init__(self, monkeypatch, respond=speak):
        self.uris: list[str] = []
        self.connections: list[FakeRealtimeWebsocket] = []
        self._respond = respond
        monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", self.connect)

    async def connect(self, uri: str, **kwargs):
        self.uris.append(uri)
        self.connections.append(FakeRealtimeWebsocket(self._respond))
        return self.connections[-1]

    @property
    def responses(self) -> list[dict]:
        return [r for ws in self.connections for r in ws.responses]

    @property
    def sent(self) -> list[dict]:
        return [m for ws in self.connections for m in ws.sent]


def _service(**settings) -> OpenAIRealtimeTTSService:
    return OpenAIRealtimeTTSService(
        api_key="test-key", settings=OpenAIRealtimeTTSService.Settings(**settings)
    )


def _audio_by_context(frames) -> dict[str, bytes]:
    audio: dict[str, bytes] = {}
    for frame in frames:
        if isinstance(frame, TTSAudioRawFrame):
            audio[frame.context_id] = audio.get(frame.context_id, b"") + frame.audio
    return audio


async def _run(service, frames, **kwargs):
    kwargs.setdefault("pipeline_params", PipelineParams(audio_out_sample_rate=24000))
    return await asyncio.wait_for(run_test(service, frames_to_send=frames, **kwargs), timeout=10)


@pytest.mark.asyncio
async def test_each_sentence_gets_its_own_audio_context(monkeypatch):
    # Responses run in parallel, so sentences sharing a context would interleave.
    server = FakeRealtime(monkeypatch)

    down, _ = await _run(
        _service(),
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello there. "),
            LLMTextFrame("Goodbye now."),
            LLMFullResponseEndFrame(),
        ],
    )

    context_ids = [r["metadata"]["context_id"] for r in server.responses]
    assert len(context_ids) == 2
    assert len(set(context_ids)) == 2
    assert set(_audio_by_context(down)) == set(context_ids)


@pytest.mark.asyncio
async def test_response_is_out_of_band_and_names_its_context(monkeypatch):
    server = FakeRealtime(monkeypatch)

    down, _ = await _run(
        _service(voice="cedar", instructions="Speak slowly."), [TTSSpeakFrame("Hello.")]
    )

    [response] = server.responses
    [context_id] = _audio_by_context(down)
    assert response["conversation"] == "none"
    assert response["metadata"] == {"context_id": context_id}
    assert response["input"][0]["content"][0]["text"] == "Hello."
    assert response["audio"]["output"]["voice"] == "cedar"
    assert "Speak slowly." in response["instructions"]


@pytest.mark.asyncio
async def test_parallel_responses_append_to_their_own_contexts(monkeypatch):
    first = b"\x01\x02" * 480
    second = b"\x03\x04" * 480
    pending: list[str] = []

    def respond_once_both_are_requested(message, response_id, ws):
        pending.append(message["response"]["metadata"]["context_id"])
        if len(pending) < 2:
            return
        ws.feed(_created(pending[0], "resp-a"))
        ws.feed(_created(pending[1], "resp-b"))
        ws.feed(_delta("resp-b", second))
        ws.feed(_delta("resp-a", first))
        ws.feed(_delta("resp-unknown", b"\x05\x06" * 480))
        ws.feed(_done("resp-a"))
        ws.feed(_done("resp-b"))

    FakeRealtime(monkeypatch, respond=respond_once_both_are_requested)

    down, _ = await _run(_service(), [TTSSpeakFrame("Hello."), TTSSpeakFrame("Goodbye.")])

    assert _audio_by_context(down) == {pending[0]: first, pending[1]: second}


@pytest.mark.asyncio
async def test_audio_is_resampled_from_the_sessions_24khz_rate(monkeypatch):
    # The base class resamples to the pipeline's rate only when the label differs.
    FakeRealtime(monkeypatch)

    down, _ = await _run(
        _service(),
        [TTSSpeakFrame("Hello.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=8000),
    )

    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == 8000 for f in audio_frames)
    # 0.1 s at 8 kHz is 1600 bytes (plus the resampler's tail); unresampled
    # 24 kHz audio would be 4800.
    assert sum(len(f.audio) for f in audio_frames) == pytest.approx(1600, rel=0.1)


@pytest.mark.asyncio
async def test_response_done_closes_its_context(monkeypatch):
    FakeRealtime(monkeypatch)
    # A context left open would only end after this timeout.
    service = OpenAIRealtimeTTSService(api_key="test-key", stop_frame_timeout_s=30)

    down, _ = await _run(service, [TTSSpeakFrame("Hello.")])

    [context_id] = _audio_by_context(down)
    stopped = [f for f in down if isinstance(f, TTSStoppedFrame)]
    assert [f.context_id for f in stopped] == [context_id]


def created_only(message: dict, response_id: str, ws: FakeRealtimeWebsocket):
    """Answer a response.create with its response.created event only."""
    ws.feed(_created(message["response"]["metadata"]["context_id"], response_id))


class OnInterruption(BaseObserver):
    """Calls ``callback`` once the service has pushed an interruption on."""

    def __init__(self, service: OpenAIRealtimeTTSService, callback: Callable[[], None]):
        super().__init__()
        self._service = service
        self._callback = callback

    async def on_push_frame(self, data: FramePushed):
        if isinstance(data.frame, InterruptionFrame) and data.source is self._service:
            self._callback()


@pytest.mark.asyncio
async def test_interruption_cancels_the_contexts_response(monkeypatch):
    late = b"\x07\x08" * 480

    def silent_then_speak(message: dict, response_id: str, ws: FakeRealtimeWebsocket):
        if response_id == "resp-1":
            created_only(message, response_id, ws)
            return
        # The cancelled response's audio keeps arriving among the next one's.
        ws.feed(_created(message["response"]["metadata"]["context_id"], response_id))
        ws.feed(_delta("resp-1", late))
        ws.feed(_delta(response_id, AUDIO))
        ws.feed(_done(response_id))

    server = FakeRealtime(monkeypatch, respond=silent_then_speak)
    service = _service()

    def send_late_audio():
        server.connections[0].feed(_delta("resp-1", late))

    down, _ = await _run(
        service,
        [
            TTSSpeakFrame("Hello."),
            SleepFrame(sleep=0.2),
            InterruptionFrame(),
            SleepFrame(0.2),
            TTSSpeakFrame("Again."),
        ],
        observers=[OnInterruption(service, send_late_audio)],
    )

    cancels = [m for m in server.sent if m["type"] == "response.cancel"]
    assert cancels == [{"type": "response.cancel", "response_id": "resp-1"}]
    # Only the cancelled response's audio is dropped; the next turn's plays.
    next_context = server.responses[1]["metadata"]["context_id"]
    assert _audio_by_context(down) == {next_context: AUDIO}


@pytest.mark.asyncio
async def test_response_for_an_interrupted_context_is_cancelled_when_created(monkeypatch):
    server = FakeRealtime(monkeypatch, respond=stay_silent)
    service = _service()

    def create_the_response():
        context_id = server.responses[0]["metadata"]["context_id"]
        server.connections[-1].feed(_created(context_id, "resp-late"))

    await _run(
        service,
        [TTSSpeakFrame("Hello."), SleepFrame(sleep=0.2), InterruptionFrame(), SleepFrame(0.2)],
        observers=[OnInterruption(service, create_the_response)],
    )

    cancels = [m for m in server.sent if m["type"] == "response.cancel"]
    assert cancels == [{"type": "response.cancel", "response_id": "resp-late"}]


@pytest.mark.asyncio
async def test_error_events_are_reported_without_closing_the_session(monkeypatch):
    def fail_then_speak(message, response_id, ws):
        ws.feed({"type": "error", "error": {"code": "invalid_value"}})
        ws.feed({"type": "error", "error": {"code": "response_cancel_not_active"}})
        speak(message, response_id, ws)

    server = FakeRealtime(monkeypatch, respond=fail_then_speak)

    down, up = await _run(_service(), [TTSSpeakFrame("Hello.")])

    assert len([f for f in up if isinstance(f, ErrorFrame)]) == 1
    assert len(server.connections) == 1
    assert _audio_by_context(down)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,expected",
    [
        ("gpt-realtime-2.1-mini", {"effort": "minimal"}),
        ("gpt-realtime-2", {"effort": "minimal"}),
        ("gpt-realtime-mini", None),
        ("gpt-realtime-2025-08-28", None),
    ],
)
async def test_reasoning_is_sent_only_to_reasoning_models(monkeypatch, model, expected):
    server = FakeRealtime(monkeypatch)

    await _run(_service(model=model), [TTSSpeakFrame("Hello.")])

    assert server.responses[-1].get("reasoning") == expected


def _session_updates(ws: FakeRealtimeWebsocket) -> list[dict]:
    return [m["session"] for m in ws.sent if m["type"] == "session.update"]


@pytest.mark.asyncio
async def test_model_change_reconnects_and_speed_change_updates_the_session(monkeypatch):
    server = FakeRealtime(monkeypatch)

    await _run(
        _service(),
        [
            TTSUpdateSettingsFrame(delta=OpenAIRealtimeTTSService.Settings(speed=1.2)),
            SleepFrame(sleep=0.1),
            TTSUpdateSettingsFrame(
                delta=OpenAIRealtimeTTSService.Settings(model="gpt-realtime-2.1")
            ),
        ],
    )

    first = server.connections[0]
    assert _session_updates(first)[-1]["audio"]["output"]["speed"] == 1.2
    assert len(_session_updates(first)) == 2
    assert len(server.uris) == 2
    assert server.uris[1].endswith("?model=gpt-realtime-2.1")


@pytest.mark.asyncio
async def test_clearing_speed_resets_the_session_to_normal_speed(monkeypatch):
    # session.update keeps fields it leaves out, so a cleared speed must be sent.
    server = FakeRealtime(monkeypatch)

    await _run(
        _service(speed=1.5),
        [TTSUpdateSettingsFrame(delta=OpenAIRealtimeTTSService.Settings(speed=None))],
    )

    [initial, cleared] = _session_updates(server.connections[0])
    assert initial["audio"]["output"]["speed"] == 1.5
    assert cleared["audio"]["output"]["speed"] == 1.0
