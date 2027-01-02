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

import pytest
from loguru import logger
from websockets.asyncio.server import serve
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    StartFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.asyncai.tts import AsyncAITTSService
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


@pytest.mark.asyncio
async def test_an_error_without_a_context_id_is_reported():
    async def handler(ws):
        async for message in ws:
            if json.loads(message).get("transcript", "").startswith("Hello"):
                # The documented shape of an error.
                error = {"error_code": "invalid_voice", "message": "Voice not found"}
                await ws.send(json.dumps(error))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        service = AsyncAITTSService(
            api_key="test-key",
            url=f"ws://127.0.0.1:{port}",
            settings=AsyncAITTSService.Settings(voice="v1"),
        )

        _, up = await run_test(
            service, frames_to_send=[TTSSpeakFrame("Hello."), SleepFrame(sleep=0.2)]
        )

    errors = [f.error for f in up if isinstance(f, ErrorFrame)]
    assert "Async API error (invalid_voice): Voice not found" in errors
