#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Regression tests for MiniMax's streaming response framing."""

import json

import pytest

from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame
from pipecat.services.minimax.tts import MiniMaxHttpTTSService
from pipecat.tests.utils import run_test


class _Response:
    status = 200

    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def iter_chunked(self, _size):
        for chunk in self._chunks:
            yield chunk


class _Session:
    def __init__(self, response: _Response):
        self.response = response

    def post(self, url, headers=None, json=None):
        return self.response


@pytest.mark.asyncio
async def test_minimax_emits_audio_from_a_single_final_sse_data_block():
    payload = json.dumps({"data": {"audio": "0001"}}).encode()
    session = _Session(_Response([b"data: " + payload + b"\n"]))
    service = MiniMaxHttpTTSService(
        api_key="key",
        group_id="group",
        aiohttp_session=session,
    )

    down_frames, _ = await run_test(service, frames_to_send=[TTSSpeakFrame("Hello.")])

    audio = [frame for frame in down_frames if isinstance(frame, TTSAudioRawFrame)]
    assert [frame.audio for frame in audio] == [b"\x00\x01"]
