#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for OpenAICompatibleTTSService."""

import unittest.mock

import pytest
from openai import APIConnectionError, AuthenticationError

from pipecat.frames.frames import (
    ErrorFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.openai.tts import OpenAICompatibleTTSService
from pipecat.tests.utils import run_test
from pipecat.utils.errors import ErrorCategory
from tests.openai_http_helpers import http

BASE_URL = "http://localhost:8880/v1"


class _SpeechResponse:
    """Stands in for the SDK's streamed speech response."""

    status_code = 200

    def __init__(self, audio: bytes, chunks: list[int] | None = None):
        self._audio = audio
        self._chunks = chunks

    async def iter_bytes(self, chunk_size: int):
        if self._chunks is None:
            for i in range(0, len(self._audio), chunk_size):
                yield self._audio[i : i + chunk_size]
            return
        start = 0
        for size in self._chunks:
            yield self._audio[start : start + size]
            start += size

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _service(settings=None, **kwargs) -> OpenAICompatibleTTSService:
    return OpenAICompatibleTTSService(
        base_url=BASE_URL,
        settings=settings or OpenAICompatibleTTSService.Settings(model="kokoro", voice="af_heart"),
        **kwargs,
    )


def _mock_client(service, *responses):
    service._client = unittest.mock.MagicMock()
    create = service._client.audio.speech.with_streaming_response.create
    create.side_effect = list(responses)
    return create


@pytest.fixture(autouse=True)
def _openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")


def test_openai_api_key_is_not_read():
    assert _service()._client.api_key != "openai-key"


def test_explicit_api_key_is_used():
    assert _service(api_key="server-key")._client.api_key == "server-key"


def test_base_url_is_used():
    assert str(_service()._client.base_url).rstrip("/") == BASE_URL


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_url": "", "settings": OpenAICompatibleTTSService.Settings(model="m", voice="v")},
        {"base_url": BASE_URL, "settings": OpenAICompatibleTTSService.Settings(voice="v")},
        {"base_url": BASE_URL, "settings": OpenAICompatibleTTSService.Settings(model="m")},
        {"base_url": BASE_URL},
        {
            "base_url": BASE_URL,
            "audio_sample_rate": 0,
            "settings": OpenAICompatibleTTSService.Settings(model="m", voice="v"),
        },
    ],
)
def test_missing_required_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        OpenAICompatibleTTSService(**kwargs)


def test_request_sends_any_voice_and_omits_unset_fields():
    params = _service()._build_speech_params("Hello.")
    assert params == {
        "input": "Hello.",
        "model": "kokoro",
        "voice": "af_heart",
        "response_format": "pcm",
    }


def test_request_sends_instructions_speed_and_extra_fields():
    service = _service(
        OpenAICompatibleTTSService.Settings(
            model="kokoro",
            voice="bf_emma",
            instructions="Speak slowly.",
            speed=1.25,
            extra={"lang_code": "b", "unset": None},
        )
    )
    params = service._build_speech_params("Hello.")
    assert params["instructions"] == "Speak slowly."
    assert params["speed"] == 1.25
    assert params["extra_body"] == {"lang_code": "b"}


@pytest.mark.asyncio
async def test_audio_at_the_server_rate_is_resampled_to_the_pipeline_rate():
    # 0.1 s of 16 kHz audio, played in a 24 kHz pipeline.
    audio_16k = b"\x00\x00" * 1600
    service = _service(audio_sample_rate=16000)
    _mock_client(service, _SpeechResponse(audio_16k))

    down, _ = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text="Hello there.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=24000),
    )

    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == 24000 for f in audio_frames)
    # 0.1 s at 24 kHz is 4800 bytes; unresampled 16 kHz audio would be 3200.
    assert sum(len(f.audio) for f in audio_frames) == pytest.approx(4800, rel=0.1)


@pytest.mark.asyncio
async def test_chunks_that_split_a_sample_are_rejoined():
    audio = bytes(range(10))
    service = _service()
    _mock_client(service, _SpeechResponse(audio, chunks=[3, 1, 5, 1]))

    down, _ = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text="Hello there.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=24000),
    )

    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert all(len(f.audio) % 2 == 0 for f in audio_frames)
    assert b"".join(f.audio for f in audio_frames) == audio


@pytest.mark.asyncio
async def test_settings_update_applies_to_the_next_request():
    service = _service()
    create = _mock_client(
        service, _SpeechResponse(b"\x00\x00" * 240), _SpeechResponse(b"\x00\x00" * 240)
    )

    await run_test(
        service,
        frames_to_send=[
            TTSSpeakFrame(text="First."),
            TTSUpdateSettingsFrame(delta=OpenAICompatibleTTSService.Settings(voice="am_adam")),
            TTSSpeakFrame(text="Second."),
        ],
        pipeline_params=PipelineParams(audio_out_sample_rate=24000),
    )

    voices = [call.kwargs["voice"] for call in create.call_args_list]
    assert voices == ["af_heart", "am_adam"]


@pytest.mark.asyncio
async def test_server_errors_become_error_frames():
    service = _service()
    request = http.Request("POST", f"{BASE_URL}/audio/speech")
    _mock_client(service, APIConnectionError(request=request))

    _, up = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text="Hello there.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=24000),
    )

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert errors
    assert "error getting audio" in errors[0].error
    assert isinstance(errors[0].exception, APIConnectionError)


@pytest.mark.asyncio
async def test_auth_error_keeps_exception_and_category():
    service = _service()
    request = http.Request("POST", f"{BASE_URL}/audio/speech")
    response = http.Response(401, request=request)
    _mock_client(service, AuthenticationError("bad key", response=response, body=None))

    _, up = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text="Hello there.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=24000),
    )

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert errors
    assert isinstance(errors[0].exception, AuthenticationError)
    assert errors[0].category == ErrorCategory.AUTHENTICATION
