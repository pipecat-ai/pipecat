#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for GroqTTSService."""

import io
import wave

import pytest

from pipecat.frames.frames import ErrorFrame, MetricsFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.metrics.metrics import TTSUsageMetricsData
from pipecat.pipeline.task import PipelineParams
from pipecat.services.groq.tts import GroqTTSService
from pipecat.tests.utils import run_test


def _wav_bytes(sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x01" * 480)
    return buffer.getvalue()


class _FakeResponse:
    async def iter_bytes(self):
        yield _wav_bytes()


class _FakeSpeech:
    async def create(self, **kwargs):
        return _FakeResponse()


class _FakeAudio:
    speech = _FakeSpeech()


class _FakeClient:
    audio = _FakeAudio()


@pytest.mark.asyncio
async def test_groq_tts_reports_tts_usage_metrics():
    """The characters sent to Groq are reported when usage metrics are enabled."""
    tts_service = GroqTTSService(api_key="test-key")
    tts_service._client = _FakeClient()

    down_frames, up_frames = await run_test(
        tts_service,
        frames_to_send=[TTSSpeakFrame(text="Hello from Groq.")],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )

    assert not any(isinstance(frame, ErrorFrame) for frame in list(down_frames) + list(up_frames))
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down_frames)

    usage = [
        item
        for frame in down_frames
        if isinstance(frame, MetricsFrame)
        for item in frame.data
        if isinstance(item, TTSUsageMetricsData)
    ]
    assert [item.value for item in usage] == [len("Hello from Groq.")]
