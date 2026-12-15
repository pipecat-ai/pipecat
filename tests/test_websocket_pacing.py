#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""WebSocket output transports send audio at the speed it plays unless pacing is skipped."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipecat.frames.frames import Frame, OutputAudioRawFrame
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.websocket.client import (
    WebsocketClientOutputTransport,
    WebsocketClientParams,
)
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
)
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)


class _Serializer(FrameSerializer):
    async def serialize(self, frame: Frame) -> list[str | bytes]:
        return [b"payload"]

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return []


def _connection() -> MagicMock:
    connection = MagicMock(is_closing=False, is_connected=True)
    connection.send = AsyncMock(return_value=True)
    return connection


async def _fastapi(skip: bool) -> BaseOutputTransport:
    params = FastAPIWebsocketParams(serializer=_Serializer(), audio_out_skip_pacing=skip)
    return FastAPIWebsocketOutputTransport(MagicMock(), _connection(), params)


async def _client(skip: bool) -> BaseOutputTransport:
    params = WebsocketClientParams(
        serializer=_Serializer(), add_wav_header=False, audio_out_skip_pacing=skip
    )
    return WebsocketClientOutputTransport(MagicMock(), _connection(), params)


async def _server(skip: bool) -> BaseOutputTransport:
    params = SingleClientWebsocketServerParams(serializer=_Serializer(), audio_out_skip_pacing=skip)
    output = SingleClientWebsocketServerTransport(params).output()
    await output.set_client_connection(_connection())
    return output


@pytest.mark.asyncio
@pytest.mark.parametrize("make_output", [_fastapi, _client, _server])
@pytest.mark.parametrize("skip, paced", [(False, True), (True, False)])
async def test_audio_is_paced_unless_pacing_is_skipped(make_output, skip, paced):
    output = await make_output(skip)
    audio = OutputAudioRawFrame(b"\x00\x00" * 160, sample_rate=16000, num_channels=1)

    # Pacing waits for the next send time after each write.
    with patch("asyncio.sleep") as sleep:
        assert await output.write_frame(audio)

    assert sleep.called == paced
