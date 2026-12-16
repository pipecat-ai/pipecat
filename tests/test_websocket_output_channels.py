#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for channel handling in WebSocket output transports."""

import struct
from unittest.mock import AsyncMock, MagicMock

import pytest

from pipecat.frames.frames import OutputAudioRawFrame
from pipecat.transports.websocket.client import (
    WebsocketClientOutputTransport,
    WebsocketClientParams,
)
from pipecat.transports.websocket.server import (
    WebsocketServerOutputTransport,
    WebsocketServerParams,
)


def _mono_pcm() -> bytes:
    return struct.pack("<4h", 100, -200, 300, -400)


def _expected_stereo_pcm() -> bytes:
    return struct.pack("<8h", 100, 100, -200, -200, 300, 300, -400, -400)


@pytest.mark.asyncio
async def test_websocket_client_upmixes_mono_to_stereo():
    session = MagicMock(is_closing=False, is_connected=True)
    params = WebsocketClientParams(
        audio_out_enabled=True, audio_out_channels=2, add_wav_header=False
    )
    transport = WebsocketClientOutputTransport(
        transport=MagicMock(), session=session, params=params
    )
    transport._sample_rate = 16000
    sent = []

    async def capture(frame):
        sent.append(frame)
        return True

    transport._write_frame = capture
    transport._write_audio_sleep = AsyncMock()

    mono_frame = OutputAudioRawFrame(audio=_mono_pcm(), sample_rate=16000, num_channels=1)
    assert await transport.write_audio_frame(mono_frame) is True
    assert len(sent) == 1
    assert sent[0].num_channels == 2
    assert sent[0].audio == _expected_stereo_pcm()


@pytest.mark.asyncio
async def test_websocket_client_upmixes_mono_to_stereo_with_wav_header():
    session = MagicMock(is_closing=False, is_connected=True)
    params = WebsocketClientParams(
        audio_out_enabled=True, audio_out_channels=2, add_wav_header=True
    )
    transport = WebsocketClientOutputTransport(
        transport=MagicMock(), session=session, params=params
    )
    transport._sample_rate = 16000
    sent = []

    async def capture(frame):
        sent.append(frame)
        return True

    transport._write_frame = capture
    transport._write_audio_sleep = AsyncMock()

    mono_frame = OutputAudioRawFrame(audio=_mono_pcm(), sample_rate=16000, num_channels=1)
    assert await transport.write_audio_frame(mono_frame) is True
    assert len(sent) == 1
    assert sent[0].num_channels == 2
    assert sent[0].audio[:4] == b"RIFF"
    assert struct.unpack("<H", sent[0].audio[22:24])[0] == 2
    assert sent[0].audio[44:] == _expected_stereo_pcm()


@pytest.mark.asyncio
async def test_fastapi_websocket_upmixes_mono_to_stereo_with_wav_header():
    pytest.importorskip("fastapi")
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketOutputTransport,
        FastAPIWebsocketParams,
    )

    client = MagicMock(is_closing=False, is_connected=True)
    params = FastAPIWebsocketParams(
        audio_out_enabled=True, audio_out_channels=2, add_wav_header=True
    )
    transport = FastAPIWebsocketOutputTransport(transport=MagicMock(), client=client, params=params)
    transport._sample_rate = 16000
    sent = []

    async def capture(frame):
        sent.append(frame)
        return True

    transport._write_frame = capture
    transport._write_audio_sleep = AsyncMock()

    mono_frame = OutputAudioRawFrame(audio=_mono_pcm(), sample_rate=16000, num_channels=1)
    assert await transport.write_audio_frame(mono_frame) is True
    assert len(sent) == 1
    assert sent[0].num_channels == 2
    # WAV header is 44 bytes; bytes 22..24 store num_channels (little-endian uint16), payload follows
    assert sent[0].audio[:4] == b"RIFF"
    assert struct.unpack("<H", sent[0].audio[22:24])[0] == 2
    assert sent[0].audio[44:] == _expected_stereo_pcm()


@pytest.mark.asyncio
async def test_websocket_server_upmixes_mono_to_stereo():
    params = WebsocketServerParams(audio_out_enabled=True, audio_out_channels=2)
    transport = WebsocketServerOutputTransport(transport=MagicMock(), params=params)
    transport._websocket = MagicMock()
    transport._sample_rate = 16000
    sent = []

    async def capture(frame):
        sent.append(frame)
        return True

    transport._write_frame = capture
    transport._write_audio_sleep = AsyncMock()

    mono_frame = OutputAudioRawFrame(audio=_mono_pcm(), sample_rate=16000, num_channels=1)
    assert await transport.write_audio_frame(mono_frame) is True
    assert len(sent) == 1
    assert sent[0].num_channels == 2
    assert sent[0].audio == _expected_stereo_pcm()
