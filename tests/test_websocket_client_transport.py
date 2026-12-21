#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the WebSocket client transport."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import websockets

import pipecat.transports.websocket.client as websocket_client
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.websocket.client import (
    WebsocketClientCallbacks,
    WebsocketClientParams,
    WebsocketClientSession,
    WebsocketClientTransport,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.websocket_transport_helpers import PacingClock

CLIENT_MODULE = "pipecat.transports.websocket.client"


class _FakeWebsocket:
    """A connection that carries no messages and stays open until closed."""

    def __init__(self):
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(3600)
        raise StopAsyncIteration

    async def close(self):
        self.closed = True


def _make_session(monkeypatch) -> tuple[WebsocketClientSession, list[_FakeWebsocket], AsyncMock]:
    opened = []

    async def fake_connect(**kwargs):
        await asyncio.sleep(0.01)  # the real one dials the server
        websocket = _FakeWebsocket()
        opened.append(websocket)
        return websocket

    monkeypatch.setattr(websocket_client, "websocket_connect", fake_connect)

    on_connected = AsyncMock()
    callbacks = WebsocketClientCallbacks(
        on_connected=on_connected,
        on_disconnected=AsyncMock(),
        on_message=AsyncMock(),
    )
    session = WebsocketClientSession("ws://example.com", WebsocketClientParams(), callbacks, "Test")
    return session, opened, on_connected


@pytest.mark.asyncio
async def test_concurrent_setup_opens_a_single_websocket(monkeypatch):
    """The input and output transports share one session, and both connect it.

    They are set up concurrently, so a socket opened per caller would leave the
    losing one dialled with nobody reading it, its handler task overwritten.
    """
    session, opened, on_connected = _make_session(monkeypatch)

    task_manager = TaskManager()
    await session.setup(task_manager)
    await session.setup(task_manager)
    await asyncio.gather(session.connect(), session.connect())

    assert len(opened) == 1, f"{len(opened)} websockets opened, so one goes unread"
    on_connected.assert_awaited_once()

    await session.disconnect()
    await session.disconnect()


@pytest.mark.asyncio
async def test_the_websocket_outlives_the_first_transport_to_disconnect(monkeypatch):
    """Closing on the first disconnect would leave the other transport sending
    over a closed socket."""
    session, opened, _ = _make_session(monkeypatch)

    task_manager = TaskManager()
    await session.setup(task_manager)
    await session.setup(task_manager)
    await asyncio.gather(session.connect(), session.connect())

    await session.disconnect()
    assert not opened[0].closed

    await session.disconnect()
    assert opened[0].closed


class _CoalescingSerializer(FrameSerializer):
    """Emits one coalesced payload every third frame, buffering the two before it."""

    def __init__(self):
        super().__init__()
        self.seen = 0

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Emit the accumulated block on every third audio frame."""
        if not isinstance(frame, OutputAudioRawFrame):
            return []
        self.seen += 1
        if self.seen % 3:
            return []
        return [frame.audio * 3]

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Unused; only the output transport is exercised here."""
        return []


@contextlib.asynccontextmanager
async def _server() -> AsyncIterator[tuple[str, list]]:
    """A local WebSocket server, its URI and the messages it receives.

    Leaving the block waits for the server's handlers, so the messages are all in.
    """
    received = []

    async def handler(connection):
        async for message in connection:
            received.append(message)

    async with websockets.serve(handler, "localhost", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://localhost:{port}", received


async def _connected_output(uri: str, params: WebsocketClientParams):
    """An output transport set up for 16 kHz audio, which connects it to ``uri``."""
    output = WebsocketClientTransport(uri=uri, params=params).output()
    await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=16000))
    return output


@pytest.mark.asyncio
async def test_every_frame_is_paced_when_payloads_are_coalesced():
    """Tests for issue #5592.

    A serializer that buffers audio across calls emits no payload on most of
    them. Those frames have still been written, so pacing follows the frames
    taken rather than the payloads that go out.
    """
    params = WebsocketClientParams(serializer=_CoalescingSerializer(), audio_out_enabled=True)
    frame = OutputAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)

    async with _server() as (uri, received):
        output = await _connected_output(uri, params)
        interval = output.audio_chunk_size / (16000 * 2)
        with PacingClock().patching(CLIENT_MODULE) as clock:
            written = [await output.write_frame(frame) for _ in range(9)]
        await output.cleanup()

    assert written == [True] * 9
    assert len(received) == 3
    assert clock.sleeps == [0] + [pytest.approx(interval)] * 8


@pytest.mark.asyncio
async def test_every_payload_of_a_list_is_sent_in_order():
    serializer = _CoalescingSerializer()
    serializer.serialize = AsyncMock(return_value=["first", b"second"])
    params = WebsocketClientParams(serializer=serializer)

    async with _server() as (uri, received):
        output = await _connected_output(uri, params)
        assert await output.write_frame(TextFrame("hello"))
        await output.cleanup()

    assert received == ["first", b"second"]


@pytest.mark.asyncio
async def test_interruption_frame_is_serialized_and_sent_to_server():
    """Tests for issue #7289.

    An InterruptionFrame processed by WebsocketClientOutputTransport must be
    serialized and sent to the server (e.g. as a protobuf interruption frame).
    """
    params = WebsocketClientParams(serializer=ProtobufFrameSerializer())

    async with _server() as (uri, received):
        output = await _connected_output(uri, params)
        await output.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await output.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await output.cleanup()

    assert len(received) == 1
    deserialized = await ProtobufFrameSerializer().deserialize(received[0])
    assert len(deserialized) == 1
    assert isinstance(deserialized[0], InterruptionFrame)


@pytest.mark.asyncio
async def test_interruption_frame_resets_audio_pacing_clock():
    params = WebsocketClientParams(serializer=ProtobufFrameSerializer(), audio_out_enabled=True)
    audio = OutputAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)

    async with _server() as (uri, received):
        output = await _connected_output(uri, params)
        await output.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        interval = output.audio_chunk_size / (16000 * 2)
        with PacingClock().patching(CLIENT_MODULE) as clock:
            assert await output.write_frame(audio)
            assert await output.write_frame(audio)
            await output.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            assert output._next_send_time == 0
            assert await output.write_frame(audio)
        await output.cleanup()

    # First audio frame sleeps 0, second waits one interval; after interruption
    # resets pacing, the next audio frame sends immediately with 0 sleep.
    assert clock.sleeps == [0, pytest.approx(interval), 0]
    assert len(received) == 4


@pytest.mark.asyncio
async def test_interruption_frame_is_safe_when_disconnected():
    params = WebsocketClientParams(serializer=ProtobufFrameSerializer())

    async with _server() as (uri, received):
        output = await _connected_output(uri, params)
        await output.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)
        await output._session.disconnect()
        assert not output._session.is_connected

        output._next_send_time = 123.0
        await output.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        assert output._next_send_time == 0
        await output.cleanup()

    assert received == []
