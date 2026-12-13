#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SperoTTSService."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from aiohttp import web

from pipecat.audio.utils import pcm_to_wav
from pipecat.frames.frames import (
    ErrorFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.spero.tts import SperoTTSService, _split_text
from pipecat.tests.utils import run_test
from pipecat.utils.errors import ErrorCategory


@asynccontextmanager
async def _tts_service(client, sample_rate: int = 24000, **kwargs):
    async with aiohttp.ClientSession() as session:
        yield SperoTTSService(
            api_key="test-key",
            aiohttp_session=session,
            base_url=f"{client.make_url('/')!s}v1",
            sample_rate=sample_rate,
            **kwargs,
        )


def _make_tts_app(
    requests: list,
    audio: bytes = b"",
    *,
    status: int = 200,
    error_body: dict | None = None,
    wav: bool = False,
    sample_rate: int = 24000,
    truncate_stream: bool = False,
):
    async def handler(request):
        requests.append({"headers": dict(request.headers), "body": await request.json()})
        if status != 200:
            return web.json_response(
                error_body or {"error": {"code": "rate_limit_exceeded", "message": "Too fast"}},
                status=status,
            )

        payload = pcm_to_wav(audio, sample_rate) if wav else audio
        if truncate_stream:
            response = web.StreamResponse(
                status=200,
                headers={"Content-Type": "audio/pcm", "Content-Length": str(len(payload) + 1000)},
            )
            await response.prepare(request)
            await response.write(payload[:100])
            await response.write_eof()
            return response

        response = web.StreamResponse(status=200, headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        # Split mid-sample to verify output frames remain 2-byte aligned.
        await response.write(payload[:2047])
        await asyncio.sleep(0.01)
        await response.write(payload[2047:])
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", handler)
    return app


@pytest.mark.asyncio
async def test_spero_tts_streams_24khz_pcm_with_default_voice(aiohttp_client):
    """Streaming mode posts expected OpenAI-compatible JSON and emits sample-aligned PCM."""
    requests: list = []
    pcm_audio = b"\x00\x01\x02\x03" * 1024
    client = await aiohttp_client(_make_tts_app(requests, pcm_audio))

    async with _tts_service(client) as tts:
        down_frames, _ = await run_test(
            tts, frames_to_send=[TTSSpeakFrame(text="Hello from Spero.")]
        )

    frame_types = [type(f) for f in down_frames]
    assert TTSStartedFrame in frame_types
    assert TTSStoppedFrame in frame_types

    audio_frames = [f for f in down_frames if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == 24000 and f.num_channels == 1 for f in audio_frames)
    assert all(len(f.audio) % 2 == 0 for f in audio_frames)
    assert b"".join(f.audio for f in audio_frames) == pcm_audio

    assert len(requests) == 1
    assert requests[0]["headers"]["Authorization"] == "Bearer test-key"
    assert requests[0]["headers"]["Content-Type"] == "application/json"
    assert "X-Data-Retention" not in requests[0]["headers"]
    assert requests[0]["body"] == {
        "model": "spero-v1",
        "input": "Hello from Spero.",
        "voice": "spero-f1",
        "response_format": "pcm",
        "stream": True,
    }


@pytest.mark.asyncio
async def test_spero_tts_omits_speed_and_sample_rate_in_stream_mode(aiohttp_client):
    """Streaming mode omits speed and sample_rate even when configured, and resamples output."""
    requests: list = []
    pcm_audio = b"\x00\x01" * 12000
    client = await aiohttp_client(_make_tts_app(requests, pcm_audio))

    async with _tts_service(
        client,
        sample_rate=16000,
        zero_data_retention=True,
        settings=SperoTTSService.Settings(voice="spero-m1", speed=1.05),
    ) as tts:
        with patch("pipecat.services.spero.tts.logger") as log:
            down_frames, _ = await run_test(tts, frames_to_send=[TTSSpeakFrame(text="Testing.")])

    body = requests[0]["body"]
    assert body["voice"] == "spero-m1"
    assert body["stream"] is True
    assert "speed" not in body
    assert "sample_rate" not in body
    assert requests[0]["headers"]["X-Data-Retention"] == "zero"
    log.warning.assert_called_once()

    audio_frames = [f for f in down_frames if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == 16000 for f in audio_frames)


@pytest.mark.asyncio
async def test_spero_tts_file_mode_includes_speed_and_sample_rate(aiohttp_client):
    """Non-streaming file mode sends speed and sample_rate and strips WAV headers."""
    requests: list = []
    pcm_audio = b"\x01\x02" * 2048
    client = await aiohttp_client(_make_tts_app(requests, pcm_audio, wav=True))

    async with _tts_service(
        client,
        sample_rate=16000,
        stream=False,
        response_format="wav",
        settings=SperoTTSService.Settings(voice="spero-m1", speed=1.05),
    ) as tts:
        down_frames, _ = await run_test(tts, frames_to_send=[TTSSpeakFrame(text="File mode.")])

    assert requests[0]["body"] == {
        "model": "spero-v1",
        "input": "File mode.",
        "voice": "spero-m1",
        "response_format": "wav",
        "stream": False,
        "speed": 1.05,
        "sample_rate": 16000,
    }
    audio_frames = [f for f in down_frames if isinstance(f, TTSAudioRawFrame)]
    assert b"".join(f.audio for f in audio_frames) == pcm_audio


@pytest.mark.asyncio
async def test_spero_tts_splits_long_and_multiparagraph_text_in_stream_mode(aiohttp_client):
    """Streaming mode splits inputs > 600 chars or multiple paragraphs into compliant requests."""
    requests: list = []
    pcm_audio = b"\x00\x00" * 512
    client = await aiohttp_client(_make_tts_app(requests, pcm_audio))

    long_text = (
        ("First paragraph sentence. " * 25).strip()
        + "\n\n"
        + ("Second paragraph sentence. " * 10).strip()
    )

    async with _tts_service(client) as tts:
        await run_test(tts, frames_to_send=[TTSSpeakFrame(text=long_text)])

    assert len(requests) >= 3
    for req in requests:
        piece = req["body"]["input"]
        assert len(piece) <= 600
        assert "\n" not in piece


def test_split_text_respects_600_char_and_single_paragraph_limits():
    """_split_text enforces single-paragraph <= 600 char chunks."""
    text = "Word " * 200 + "\nAnother paragraph."
    pieces = _split_text(text)
    assert len(pieces) >= 3
    assert all(len(p) <= 600 and "\n" not in p for p in pieces)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("response_format", ["mp3", "flac", "opus", "ulaw", "unknown"])
def test_invalid_response_format_raises(stream, response_format):
    """Both streaming and file modes reject non-PCM/WAV formats at initialization."""
    with pytest.raises(ValueError, match="raw PCM16 / WAV audio"):
        SperoTTSService(
            api_key="test-key",
            aiohttp_session=None,  # type: ignore[arg-type]
            stream=stream,
            response_format=response_format,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["wav", "pcm"])
@pytest.mark.parametrize("sample_rate", [8000, 16000, 24000])
async def test_spero_tts_file_mode_formats_and_sample_rates(
    aiohttp_client, response_format, sample_rate
):
    """Non-streaming file mode supports wav and pcm across 8000/16000/24000 Hz."""
    requests: list = []
    pcm_audio = b"\x01\x02" * 1024
    client = await aiohttp_client(
        _make_tts_app(
            requests,
            pcm_audio,
            wav=(response_format == "wav"),
            sample_rate=sample_rate,
        )
    )

    async with _tts_service(
        client,
        sample_rate=sample_rate,
        stream=False,
        response_format=response_format,
    ) as tts:
        down_frames, _ = await run_test(tts, frames_to_send=[TTSSpeakFrame(text="File mode.")])

    assert requests[0]["body"] == {
        "model": "spero-v1",
        "input": "File mode.",
        "voice": "spero-f1",
        "response_format": response_format,
        "stream": False,
        "sample_rate": sample_rate,
    }
    audio_frames = [f for f in down_frames if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == sample_rate and f.num_channels == 1 for f in audio_frames)
    assert b"".join(f.audio for f in audio_frames) == pcm_audio


@pytest.mark.asyncio
async def test_spero_tts_settings_update_changes_voice(aiohttp_client):
    """TTSUpdateSettingsFrame updates voice for subsequent synthesis requests."""
    requests: list = []
    client = await aiohttp_client(_make_tts_app(requests, b"\x00\x01" * 1024))

    async with _tts_service(client) as tts:
        await run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame(text="First."),
                TTSUpdateSettingsFrame(delta=SperoTTSService.Settings(voice="spero-m1")),
                TTSSpeakFrame(text="Second."),
            ],
        )

    assert [r["body"]["voice"] for r in requests] == ["spero-f1", "spero-m1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected_category"),
    [
        (401, ErrorCategory.AUTHENTICATION),
        (402, ErrorCategory.QUOTA),
        (429, ErrorCategory.RATE_LIMIT),
        (503, ErrorCategory.SERVER),
    ],
)
async def test_spero_tts_http_errors_emit_error_frame(aiohttp_client, status, expected_category):
    """Non-200 HTTP responses yield ErrorFrame with classified ErrorCategory."""
    requests: list = []
    client = await aiohttp_client(
        _make_tts_app(
            requests,
            status=status,
            error_body={"error": {"code": "api_error", "message": "Request rejected"}},
        )
    )

    async with _tts_service(client) as tts:
        _, up_frames = await run_test(tts, frames_to_send=[TTSSpeakFrame(text="Hi.")])

    errors = [f for f in up_frames if isinstance(f, ErrorFrame)]
    assert errors
    assert errors[0].category == expected_category
    assert str(status) in errors[0].error
    assert "Request rejected" in errors[0].error


@pytest.mark.asyncio
async def test_spero_tts_payload_error_emits_server_error():
    """A truncated HTTP stream emits an ErrorFrame with ErrorCategory.SERVER."""
    from unittest.mock import MagicMock

    async def broken_iter_chunked(_size):
        raise aiohttp.ClientPayloadError("Response payload is not completed")
        yield b""  # pragma: no cover

    fake_response = MagicMock()
    fake_response.status = 200
    fake_response.content.iter_chunked = broken_iter_chunked

    fake_ctx = MagicMock()
    fake_ctx.__aenter__ = AsyncMock(return_value=fake_response)
    fake_ctx.__aexit__ = AsyncMock(return_value=False)

    fake_session = MagicMock(spec=aiohttp.ClientSession)
    fake_session.post.return_value = fake_ctx

    tts = SperoTTSService(api_key="test-key", aiohttp_session=fake_session)
    _, up_frames = await run_test(tts, frames_to_send=[TTSSpeakFrame(text="Hi.")])

    errors = [f for f in up_frames if isinstance(f, ErrorFrame)]
    assert errors
    assert errors[0].category == ErrorCategory.SERVER
    assert "stream ended early" in errors[0].error
