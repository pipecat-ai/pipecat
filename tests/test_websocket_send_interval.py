#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Websocket output transports pace each audio chunk for its duration."""

import contextlib
from collections.abc import AsyncIterator

import pytest
import websockets

from pipecat.frames.frames import Frame, OutputAudioRawFrame
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.websocket.client import WebsocketClientParams, WebsocketClientTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.websocket_transport_helpers import FakeWebSocket, PacingClock

CHUNKS = 4

# 40 ms of audio, whatever the rate and the channel count.
INTERVAL = 0.04


class _AudioSerializer(FrameSerializer):
    """Serializes an audio frame as its audio."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        return [frame.audio] if isinstance(frame, OutputAudioRawFrame) else []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return []


class _Connection:
    """A server client connection that takes whatever it is sent."""

    async def send(self, payload: str | bytes):
        pass

    async def close(self):
        pass


@contextlib.asynccontextmanager
async def _server_output(sample_rate: int, channels: int) -> AsyncIterator[BaseOutputTransport]:
    params = SingleClientWebsocketServerParams(
        serializer=_AudioSerializer(),
        audio_out_enabled=True,
        audio_out_sample_rate=sample_rate,
        audio_out_channels=channels,
        audio_out_10ms_chunks=CHUNKS,
    )
    output = SingleClientWebsocketServerTransport(params=params).output()
    await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=sample_rate))
    await output.set_client_connection(_Connection())
    yield output


@contextlib.asynccontextmanager
async def _fastapi_output(sample_rate: int, channels: int) -> AsyncIterator[BaseOutputTransport]:
    params = FastAPIWebsocketParams(
        serializer=_AudioSerializer(),
        audio_out_enabled=True,
        audio_out_sample_rate=sample_rate,
        audio_out_channels=channels,
        audio_out_10ms_chunks=CHUNKS,
    )
    output = FastAPIWebsocketTransport(
        FakeWebSocket(),  # pyright: ignore[reportArgumentType]
        params,
    ).output()
    await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=sample_rate))
    yield output


@contextlib.asynccontextmanager
async def _client_output(sample_rate: int, channels: int) -> AsyncIterator[BaseOutputTransport]:
    async def handler(connection):
        async for _ in connection:
            pass

    params = WebsocketClientParams(
        serializer=_AudioSerializer(),
        audio_out_enabled=True,
        audio_out_sample_rate=sample_rate,
        audio_out_channels=channels,
        audio_out_10ms_chunks=CHUNKS,
    )
    async with websockets.serve(handler, "localhost", 0) as server:
        port = server.sockets[0].getsockname()[1]
        output = WebsocketClientTransport(uri=f"ws://localhost:{port}", params=params).output()
        await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=sample_rate))
        try:
            yield output
        finally:
            await output.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_output,module,sample_rate,channels,chunk_size",
    [
        (_server_output, "pipecat.transports.websocket.server", 16000, 1, 1280),
        # 40ms of stereo is twice the bytes of mono, and the same amount of time.
        (_server_output, "pipecat.transports.websocket.server", 16000, 2, 2560),
        (_fastapi_output, "pipecat.transports.websocket.fastapi", 48000, 2, 7680),
        (_client_output, "pipecat.transports.websocket.client", 48000, 2, 7680),
    ],
    ids=["server-mono", "server-stereo", "fastapi-stereo", "client-stereo"],
)
async def test_each_audio_chunk_is_paced_for_its_duration(
    make_output, module, sample_rate, channels, chunk_size
):
    async with make_output(sample_rate, channels) as output:
        frame = OutputAudioRawFrame(
            audio=b"\x00" * output.audio_chunk_size,
            sample_rate=sample_rate,
            num_channels=channels,
        )
        with PacingClock().patching(module) as clock:
            written = [await output.write_frame(frame) for _ in range(3)]

    assert output.audio_chunk_size == chunk_size
    assert written == [True] * 3
    assert clock.sleeps == [0, pytest.approx(INTERVAL), pytest.approx(INTERVAL)]
