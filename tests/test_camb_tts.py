#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for CambTTSService."""

import pytest

pytest.importorskip("camb")

from pipecat.frames.frames import TTSAudioRawFrame, TTSSpeakFrame, TTSUpdateSettingsFrame
from pipecat.services.camb.tts import CambTTSService
from pipecat.tests.utils import run_test


class _FakeTextToSpeech:
    """Stands in for the SDK's text_to_speech client, returning 0.1s of PCM
    at the requested model's native rate."""

    _MODEL_RATES = {"mars-flash": 22050, "mars-pro": 48000}

    async def tts(self, **kwargs):
        rate = self._MODEL_RATES[kwargs["speech_model"]]
        yield b"\x00\x00" * (rate // 10)


class _FakeClient:
    text_to_speech = _FakeTextToSpeech()


async def _run(service: CambTTSService, frames: list) -> list[TTSAudioRawFrame]:
    original_setup = service.setup

    async def setup(setup):
        await original_setup(setup)
        service._client = _FakeClient()

    service.setup = setup
    down, _ = await run_test(service, frames_to_send=frames)
    return [f for f in down if isinstance(f, TTSAudioRawFrame)]


@pytest.mark.asyncio
async def test_native_audio_is_resampled_to_a_requested_sample_rate():
    """mars-flash returns 22.05 kHz PCM. With sample_rate=16000 it must be
    resampled, not labeled 16 kHz and played slow."""
    service = CambTTSService(
        api_key="test-key",
        sample_rate=16000,
        settings=CambTTSService.Settings(model="mars-flash"),
    )

    audio_frames = await _run(service, [TTSSpeakFrame(text="Hello there.")])

    assert audio_frames
    assert all(f.sample_rate == 16000 for f in audio_frames)
    # 0.1s at 16 kHz is 3200 bytes; unresampled 22.05 kHz audio would be 4410.
    assert sum(len(f.audio) for f in audio_frames) == pytest.approx(3200, rel=0.1)


@pytest.mark.asyncio
async def test_audio_is_labeled_with_the_new_model_rate_after_a_model_switch():
    """Switching mars-flash (22.05 kHz) to mars-pro (48 kHz) mid-session must
    not keep labeling the 48 kHz audio with the old model's rate."""
    service = CambTTSService(
        api_key="test-key",
        settings=CambTTSService.Settings(model="mars-flash"),
    )

    audio_frames = await _run(
        service,
        [
            TTSUpdateSettingsFrame(delta=CambTTSService.Settings(model="mars-pro")),
            TTSSpeakFrame(text="Hello there."),
        ],
    )

    assert audio_frames
    rate = audio_frames[0].sample_rate
    assert all(f.sample_rate == rate for f in audio_frames)
    # 0.1s of audio, whatever rate it is played at.
    duration = sum(len(f.audio) for f in audio_frames) / 2 / rate
    assert duration == pytest.approx(0.1, rel=0.1)
