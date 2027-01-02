#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for AsyncAITTSService runtime settings updates."""

import asyncio
import io
import json
from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.asyncai.tts import AsyncAIHttpTTSService, AsyncAITTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class FakeWebsocket:
    """Websocket that records what the service sends and never yields a message.

    The receive loop reconnects on its own whenever it sees the connection
    drop, so the iterator parks until close instead of ending: a socket that
    stops iterating would leave the base class opening sessions of its own,
    on top of the ones under test.
    """

    def __init__(self):
        self.sent: list[dict] = []
        self.state = State.OPEN
        self.closed = asyncio.Event()

    async def send(self, msg: str):
        self.sent.append(json.loads(msg))

    async def ping(self):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.closed.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.closed.wait()
        raise StopAsyncIteration


@asynccontextmanager
async def _running(monkeypatch):
    """Set up and start the service with every websocket it opens recorded."""
    websockets: list[FakeWebsocket] = []

    async def fake_websocket_connect(_uri, **_kwargs):
        websocket = FakeWebsocket()
        websockets.append(websocket)
        return websocket

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    service = AsyncAITTSService(
        api_key="test-key",
        settings=AsyncAITTSService.Settings(model="m1", voice="v1", language=None),
    )
    await service.setup(frame_processor_setup(TaskManager()))
    await service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
    try:
        yield service, websockets
    finally:
        await service.cleanup()


async def _update(service: AsyncAITTSService, **delta):
    frame = TTSUpdateSettingsFrame(delta=AsyncAITTSService.Settings(**delta))
    await service.process_frame(frame, FrameDirection.DOWNSTREAM)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value,key",
    [("voice", "v2", "voice"), ("model", "m2", "model_id"), ("language", "es", "language")],
)
async def test_session_init_field_change_starts_a_new_session(monkeypatch, field, value, key):
    # model, voice and language are only ever sent in the init message, so the
    # session has to be rebuilt for a change to them to reach Async at all.
    async with _running(monkeypatch) as (service, websockets):
        assert len(websockets) == 1

        await _update(service, **{field: value})

        assert len(websockets) == 2, f"{field} must open exactly one new session"
        assert websockets[0].state is State.CLOSED, f"{field} must close the old session"
        init = websockets[1].sent[0]
        if key == "voice":
            assert init["voice"]["id"] == value
        else:
            assert init[key] == value


@pytest.mark.asyncio
async def test_unchanged_settings_keep_the_session(monkeypatch):
    async with _running(monkeypatch) as (service, websockets):
        await _update(service, voice="v1")

        assert len(websockets) == 1
        assert websockets[0].state is State.OPEN


@pytest.mark.asyncio
async def test_a_field_that_is_not_in_the_init_message_still_warns(monkeypatch):
    # Anything outside model/voice/language genuinely cannot be applied to a
    # live session, so it must keep warning rather than look handled.
    async with _running(monkeypatch) as (service, websockets):
        sink = io.StringIO()
        handler_id = logger.add(sink, level="WARNING", format="{message}")
        try:
            await _update(service, extra={"pace": 1.2})
        finally:
            logger.remove(handler_id)

        assert "pace" in sink.getvalue()
        assert len(websockets) == 1


@asynccontextmanager
async def _http_server(handler):
    """Run an aiohttp server on an ephemeral loopback port and yield its base URL."""
    app = web.Application()
    app.router.add_post("/text_to_speech/streaming", handler)
    async with TestServer(app) as server:
        yield str(server.make_url("")).rstrip("/")


class _FirstAudioNotifier(FrameProcessor):
    """Signals an event as soon as the first TTS audio frame passes through."""

    def __init__(self, first_audio: asyncio.Event):
        super().__init__()
        self._first_audio = first_audio

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            self._first_audio.set()
        await self.push_frame(frame, direction)


@pytest.mark.asyncio
async def test_http_tts_non_200_reports_single_error():
    async def handler(_request):
        return web.Response(status=401, text="invalid api key")

    async with _http_server(handler) as url, aiohttp.ClientSession() as session:
        service = AsyncAIHttpTTSService(
            api_key="bad-key",
            aiohttp_session=session,
            url=url,
            sample_rate=16000,
            settings=AsyncAIHttpTTSService.Settings(voice="v1"),
        )
        down, up = await run_test(
            service, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.1)]
        )

    api_errors = [
        f.error
        for f in up
        if isinstance(f, ErrorFrame) and "completed with no audio" not in f.error
    ]
    assert len(api_errors) == 1, f"expected one API ErrorFrame, got {api_errors}"
    assert "401" in api_errors[0]
    assert "invalid api key" in api_errors[0]
    assert not any(isinstance(f, TTSAudioRawFrame) for f in down)


@pytest.mark.asyncio
async def test_http_tts_streams_first_audio_before_response_ends():
    first_audio_received = asyncio.Event()
    saw_first_before_second_chunk = False
    chunk1 = b"\x01\x00" * 4000
    chunk2 = b"\x02\x00" * 4000

    async def handler(request):
        nonlocal saw_first_before_second_chunk
        response = web.StreamResponse(status=200)
        response.enable_chunked_encoding()
        await response.prepare(request)
        await response.write(chunk1)
        try:
            await asyncio.wait_for(first_audio_received.wait(), timeout=1.0)
            saw_first_before_second_chunk = True
        except TimeoutError:
            saw_first_before_second_chunk = False
        await response.write(chunk2)
        await response.write_eof()
        return response

    async with _http_server(handler) as url, aiohttp.ClientSession() as session:
        service = AsyncAIHttpTTSService(
            api_key="test-key",
            aiohttp_session=session,
            url=url,
            sample_rate=16000,
            settings=AsyncAIHttpTTSService.Settings(voice="v1"),
        )
        pipeline = Pipeline([service, _FirstAudioNotifier(first_audio_received)])
        down, up = await run_test(
            pipeline, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.1)]
        )

    assert saw_first_before_second_chunk
    assert not any(isinstance(f, ErrorFrame) for f in up)
    audio = b"".join(f.audio for f in down if isinstance(f, TTSAudioRawFrame))
    assert audio == chunk1 + chunk2


@pytest.mark.asyncio
async def test_http_tts_preserves_sample_alignment_across_odd_chunks():
    first_audio_received = asyncio.Event()

    async def handler(request):
        response = web.StreamResponse(status=200)
        response.enable_chunked_encoding()
        await response.prepare(request)
        await response.write(b"\x01\x02\x03")
        await asyncio.wait_for(first_audio_received.wait(), timeout=1.0)
        await response.write(b"\x04\x05\x06")
        await response.write_eof()
        return response

    async with _http_server(handler) as url, aiohttp.ClientSession() as session:
        service = AsyncAIHttpTTSService(
            api_key="test-key",
            aiohttp_session=session,
            url=url,
            sample_rate=16000,
            settings=AsyncAIHttpTTSService.Settings(voice="v1"),
        )
        pipeline = Pipeline([service, _FirstAudioNotifier(first_audio_received)])
        down, up = await run_test(
            pipeline, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.1)]
        )

    assert not any(isinstance(f, ErrorFrame) for f in up)
    frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert len(frames) >= 2
    assert all(len(f.audio) % 2 == 0 for f in frames)
    assert b"".join(f.audio for f in frames) == b"\x01\x02\x03\x04\x05\x06"
