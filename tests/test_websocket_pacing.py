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
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class _Serializer(FrameSerializer):
    async def serialize(self, frame: Frame) -> list[str | bytes]:
        return [b"payload"]

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return []


def _connection() -> MagicMock:
    connection = MagicMock(is_closing=False, is_connected=True)
    connection.send = AsyncMock(return_value=True)
    connection.setup = AsyncMock()
    connection.connect = AsyncMock()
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
@pytest.mark.parametrize("skip", [False, True])
async def test_audio_is_paced_unless_pacing_is_skipped(make_output, skip):
    output = await make_output(skip)
    # 40 ms chunks, so each chunk takes 40 ms to play.
    await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=16000))
    audio = OutputAudioRawFrame(b"\x00\x00" * 640, sample_rate=16000, num_channels=1)

    # The clock stands still, so the second chunk waits out all of the first one's playback.
    with (
        patch(f"{type(output).__module__}.time.monotonic", return_value=100.0),
        patch("asyncio.sleep") as sleep,
    ):
        assert await output.write_frame(audio)
        assert await output.write_frame(audio)

    if skip:
        sleep.assert_not_called()
    else:
        assert sleep.call_args_list[-1].args[0] == pytest.approx(0.04)
