#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the errors MiniMax TTS reports in a successful HTTP response."""

import json

import pytest

from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.services.minimax.tts import MiniMaxHttpTTSService
from pipecat.tests.utils import run_test

_REFUSED = json.dumps({"base_resp": {"status_code": 1004, "status_msg": "login fail"}})
_AUDIO = json.dumps({"data": {"audio": "0100" * 480}, "base_resp": {"status_code": 0}})
_DONE = json.dumps({"data": {}, "extra_info": {}, "base_resp": {"status_code": 0}})


class _Response:
    status = 200

    def __init__(self, body: str):
        self._body = body.encode()
        self.content = self

    async def iter_chunked(self, size):
        yield self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _Session:
    def __init__(self, body: str):
        self._body = body

    def post(self, url, headers=None, json=None):
        return _Response(self._body)


async def _speak(body: str):
    service = MiniMaxHttpTTSService(
        api_key="key", group_id="group", aiohttp_session=_Session(body), sample_rate=24000
    )
    down, up = await run_test(service, frames_to_send=[TTSSpeakFrame("Hello.")])
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    return audio, [f.error for f in up if isinstance(f, ErrorFrame)]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [_REFUSED, f"data: {_REFUSED}\n\n"])
async def test_refused_request_reports_an_error(body):
    audio, errors = await _speak(body)
    assert not audio
    assert "MiniMax TTS error: login fail (1004)" in errors


@pytest.mark.asyncio
async def test_completed_stream_reports_no_error():
    audio, errors = await _speak(f"data: {_AUDIO}\n\ndata: {_DONE}\n\n")
    assert audio
    assert not errors
