#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Deepgram TTS services."""

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response
from websockets.protocol import State

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.metrics.metrics import TTSUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.deepgram.tts import DeepgramHttpTTSService, DeepgramTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import run_test


class _FakeTTSWebsocket:
    def __init__(self):
        self.state = State.OPEN
        self.response = None
        self.messages = asyncio.Queue()

    async def send(self, data):
        kind = json.loads(data)["type"]
        if kind == "Speak":
            self.messages.put_nowait(b"\x00\x01" * 1600)
        elif kind == "Flush":
            self.messages.put_nowait(json.dumps({"type": "Flushed", "sequence_id": 0}))

    async def close(self):
        self.state = State.CLOSED

    async def __aiter__(self):
        while True:
            yield await self.messages.get()


def _websocket_rejection(status_code: int, reason: str | None = None) -> InvalidStatus:
    """Build the exception `websockets` raises when a handshake is rejected."""
    headers = Headers({"dg-error": reason}) if reason else Headers()
    return InvalidStatus(Response(status_code, "", headers))


@pytest.mark.asyncio
async def test_deepgram_rejected_api_key_makes_the_service_unusable(monkeypatch):
    async def fake_websocket_connect(*args, **kwargs):
        raise _websocket_rejection(401)

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = DeepgramTTSService(api_key="wrong-key", sample_rate=24000)

    await service._connect_websocket()

    assert not service.is_usable


@pytest.mark.asyncio
async def test_deepgram_server_error_leaves_the_service_usable(monkeypatch):
    async def fake_websocket_connect(*args, **kwargs):
        raise _websocket_rejection(503)

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = DeepgramTTSService(api_key="test-key", sample_rate=24000)

    await service._connect_websocket()

    assert service.is_usable


@pytest.mark.asyncio
async def test_deepgram_refusal_reports_deepgram_reason(monkeypatch):
    """Deepgram's reason for refusing the handshake reaches the error and the event."""
    reason = "'speed' must be within documented range."

    async def fake_websocket_connect(*args, **kwargs):
        raise _websocket_rejection(400, reason)

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )

    service = DeepgramTTSService(api_key="test-key", sample_rate=24000)
    connection_errors = []

    @service.event_handler("on_connection_error")
    async def on_connection_error(service, error):
        connection_errors.append(error)

    await service._connect_websocket()
    # Event handlers run as background tasks; let it finish.
    await asyncio.sleep(0)

    assert connection_errors == [f"Deepgram refused the connection (HTTP 400): {reason}"]


@pytest.mark.asyncio
async def test_deepgram_http_frames_stay_sample_aligned(aiohttp_client):
    """HTTP TTS audio frames hold whole 16-bit samples however the stream is split."""
    pcm_audio = b"\x00\x01\x02\x03" * 1024

    async def handler(request):
        response = web.StreamResponse(headers={"Content-Type": "audio/l16"})
        await response.prepare(request)
        await response.write(pcm_audio[:2047])
        await asyncio.sleep(0.01)
        await response.write(pcm_audio[2047:])
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/speak", handler)
    client = await aiohttp_client(app)

    async with aiohttp.ClientSession() as session:
        tts_service = DeepgramHttpTTSService(
            api_key="test-key",
            aiohttp_session=session,
            base_url=str(client.make_url("")).rstrip("/"),
            sample_rate=24000,
        )

        # Metrics on: the TTFA scan reads the audio as 16-bit samples.
        down_frames, _ = await run_test(
            tts_service,
            frames_to_send=[TTSSpeakFrame(text="Hello from Deepgram.")],
            pipeline_params=PipelineParams(enable_metrics=True),
        )

    audio_frames = [frame for frame in down_frames if isinstance(frame, TTSAudioRawFrame)]
    assert audio_frames
    assert all(len(frame.audio) % 2 == 0 for frame in audio_frames)
    assert b"".join(frame.audio for frame in audio_frames) == pcm_audio


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, expected_usage",
    [(TextAggregationMode.SENTENCE, [7, 9]), (TextAggregationMode.TOKEN, [12])],
)
async def test_deepgram_websocket_reports_tts_usage(monkeypatch, mode, expected_usage):
    async def fake_websocket_connect(*args, **kwargs):
        return _FakeTTSWebsocket()

    monkeypatch.setattr(
        "pipecat.services.websocket_service.websocket_connect", fake_websocket_connect
    )
    service = DeepgramTTSService(api_key="test-key", sample_rate=24000, text_aggregation_mode=mode)
    if mode == TextAggregationMode.SENTENCE:
        frames = [TTSSpeakFrame("Hello."), TTSSpeakFrame("Goodbye.")]
    else:
        frames = [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello"),
            LLMTextFrame(" there."),
            LLMFullResponseEndFrame(),
        ]

    down, _ = await asyncio.wait_for(
        run_test(
            service,
            frames_to_send=frames,
            pipeline_params=PipelineParams(enable_usage_metrics=True),
        ),
        timeout=8,
    )

    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down)
    assert [
        item.value
        for frame in down
        if isinstance(frame, MetricsFrame)
        for item in frame.data
        if isinstance(item, TTSUsageMetricsData)
    ] == expected_usage
