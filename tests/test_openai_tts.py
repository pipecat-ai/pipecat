#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for OpenAITTSService."""

import unittest.mock

import pytest

from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.tests.utils import run_test


class _SpeechResponse:
    """Stands in for the SDK's streamed speech response."""

    status_code = 200

    def __init__(self, audio: bytes):
        self._audio = audio

    async def iter_bytes(self, chunk_size: int):
        for i in range(0, len(self._audio), chunk_size):
            yield self._audio[i : i + chunk_size]

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


@pytest.mark.asyncio
async def test_audio_is_resampled_to_a_pipeline_rate_other_than_24khz():
    """OpenAI always returns 24 kHz PCM. In a 16 kHz pipeline it must be resampled,
    not labeled 16 kHz and played slow."""
    # 0.1s of 24 kHz audio.
    audio_24k = b"\x00\x00" * 2400
    client = unittest.mock.MagicMock()
    client.audio.speech.with_streaming_response.create.return_value = _SpeechResponse(audio_24k)
    with unittest.mock.patch("pipecat.services.openai.tts.AsyncOpenAI", return_value=client):
        service = OpenAITTSService(api_key="test-key")

    down, _ = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text="Hello there.")],
        pipeline_params=PipelineParams(audio_out_sample_rate=16000),
    )

    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(f.sample_rate == 16000 for f in audio_frames)
    # 0.1s at 16 kHz is 3200 bytes (plus the resampler's tail); unresampled
    # 24 kHz audio would be 4800.
    assert sum(len(f.audio) for f in audio_frames) == pytest.approx(3200, rel=0.1)
