"""Tests for the FonadaLabs Pipecat services."""

import json

import pytest

from pipecat.frames.frames import ErrorFrame, TranscriptionFrame, TTSAudioRawFrame
from pipecat.services.fonadalabs import (
    FonadaSTTService,
    FonadaSTTSettings,
    FonadaTTSService,
    FonadaTTSSettings,
)


class FakeResponse:
    def __init__(self, status: int, body: str = "", chunks: list[bytes] | None = None):
        self.status = status
        self._body = body
        self.headers = {}
        self.content = self
        self._chunks = chunks or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def text(self):
        return self._body

    async def iter_chunked(self, size):
        for chunk in self._chunks:
            yield chunk


class FakeSession:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return next(self.responses)

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_stt_emits_transcription_frame():
    session = FakeSession(
        [FakeResponse(200, json.dumps({"text": "नमस्ते", "transcript_chunks": []}))]
    )
    service = FonadaSTTService(api_key="secret", language="hi", aiohttp_session=session)

    frames = [frame async for frame in service.run_stt(b"wav")]

    assert len(frames) == 1
    assert isinstance(frames[0], TranscriptionFrame)
    assert frames[0].text == "नमस्ते"
    assert session.calls[0][0].endswith("/v3/asr/transcribe")
    await service.cleanup()


@pytest.mark.asyncio
async def test_stt_retries_transient_status():
    first = FakeResponse(502, "temporary")
    first.headers["Retry-After"] = "0"
    session = FakeSession([first, FakeResponse(200, json.dumps({"text": "hello"}))])
    service = FonadaSTTService(api_key="secret", aiohttp_session=session, max_retries=1)

    frames = [frame async for frame in service.run_stt(b"wav")]

    assert isinstance(frames[0], TranscriptionFrame)
    assert len(session.calls) == 2
    await service.cleanup()


@pytest.mark.asyncio
async def test_services_accept_caller_settings():
    stt = FonadaSTTService(
        api_key="secret",
        settings=FonadaSTTSettings(model="kapture-v3", language="hi"),
        aiohttp_session=FakeSession([]),
    )
    tts = FonadaTTSService(
        api_key="secret",
        settings=FonadaTTSSettings(
            model="klone_v3_flash", language="hi", share_id="voice-1", speed=0.8
        ),
        aiohttp_session=FakeSession([]),
    )

    assert stt._settings.language == "hi"
    assert tts._settings.speed == 0.8
    await stt.cleanup()
    await tts.cleanup()


@pytest.mark.asyncio
async def test_tts_merges_constructor_values_with_caller_settings():
    service = FonadaTTSService(
        api_key="secret",
        share_id="voice-1",
        language="en",
        settings=FonadaTTSSettings(speed=0.8),
        aiohttp_session=FakeSession([]),
    )

    assert service._settings.share_id == "voice-1"
    assert service._settings.language == "en"
    assert service._settings.speed == 0.8
    await service.cleanup()


@pytest.mark.asyncio
async def test_tts_emits_pcm_audio_frames():
    session = FakeSession([FakeResponse(200, chunks=[b"pcm-", b"audi"])])
    service = FonadaTTSService(
        api_key="secret", share_id="voice-1", language="en", aiohttp_session=session
    )

    frames = [frame async for frame in service.run_tts("hello", "context")]

    audio = [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
    assert b"".join(frame.audio for frame in audio) == b"pcm-audi"
    assert all(len(frame.audio) % 2 == 0 for frame in audio)
    assert all(frame.sample_rate == 24000 and frame.num_channels == 1 for frame in audio)
    assert session.calls[0][1]["data"]["share_id"] == "voice-1"
    await service.cleanup()


@pytest.mark.asyncio
async def test_tts_buffers_incomplete_pcm_sample():
    session = FakeSession([FakeResponse(200, chunks=[b"abc", b"de"])])
    service = FonadaTTSService(api_key="secret", share_id="voice-1", aiohttp_session=session)

    frames = [frame async for frame in service.run_tts("hello", "context")]

    audio = [frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame)]
    assert b"".join(audio) == b"abcd"
    assert all(len(chunk) % 2 == 0 for chunk in audio)
    await service.cleanup()


@pytest.mark.asyncio
async def test_tts_reports_missing_voice():
    service = FonadaTTSService(api_key="secret", aiohttp_session=FakeSession([]))

    frames = [frame async for frame in service.run_tts("hello", "context")]

    assert isinstance(frames[0], ErrorFrame)
    assert "VOICE_SHARE_ID" in frames[0].error
    await service.cleanup()
