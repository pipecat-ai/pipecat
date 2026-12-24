#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the audio HeyGen receives from the video service and the transport.

``FakeHeyGenClient`` stands in for ``HeyGenClient`` and records what it is
asked to do. The video service creates its client at setup, so the fake is
patched in at the name the service imports; the output transport is given one.
"""

from dataclasses import dataclass, field
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import pipecat.services.heygen.video as heygen_video
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    InterruptionFrame,
    OutputAudioRawFrame,
    SpeechOutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.services.heygen.client import HEY_GEN_SAMPLE_RATE
from pipecat.services.heygen.video import HeyGenVideoService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transports.heygen.transport import HeyGenOutputTransport, HeyGenParams


@dataclass
class FakeHeyGenClient:
    """Stands in for ``HeyGenClient``, recording what it is asked to do."""

    spoken: list[tuple[bytes, str]] = field(default_factory=list)
    ended: list[str] = field(default_factory=list)
    interrupted: list[str | None] = field(default_factory=list)
    listening: list[bool] = field(default_factory=list)
    audio_when_ended: list[int] = field(default_factory=list)

    @property
    def out_sample_rate(self) -> int:
        return HEY_GEN_SAMPLE_RATE

    @property
    def audio(self) -> bytes:
        """All the audio the avatar was given to speak."""
        return b"".join(audio for audio, _ in self.spoken)

    async def setup(self, setup):
        pass

    async def cleanup(self):
        pass

    async def stop(self):
        pass

    def transport_ready(self):
        pass

    async def agent_speak(self, audio: bytes, event_id: str):
        self.spoken.append((audio, event_id))

    async def agent_speak_end(self, event_id: str):
        self.ended.append(event_id)
        self.audio_when_ended.append(len(self.audio))

    async def interrupt(self, event_id: str | None):
        self.interrupted.append(event_id)

    async def start_agent_listening(self):
        self.listening.append(True)

    async def stop_agent_listening(self):
        self.listening.append(False)


def _tone(rate: int, samples: int) -> bytes:
    t = np.arange(samples) / rate
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()


async def _resampled(clip: bytes, in_rate: int) -> bytes:
    """Resample a whole clip in one go, the audio HeyGen should receive."""
    resampler = create_stream_resampler(clear_after_secs=None)
    return await resampler.resample(clip, in_rate, HEY_GEN_SAMPLE_RATE) + await resampler.flush()


async def _run_video_service(frames) -> tuple[FakeHeyGenClient, list]:
    """Run a HeyGenVideoService on a fake client; return it and the frames pushed downstream."""
    client = FakeHeyGenClient()
    service = HeyGenVideoService(api_key="key", session=MagicMock())
    with patch("pipecat.services.heygen.video.HeyGenClient", return_value=client):
        down, _ = await run_test(service, frames_to_send=frames(client))
    return client, list(down)


def _until(condition) -> WaitUntilFrame:
    return WaitUntilFrame(condition=condition)


@pytest.mark.asyncio
async def test_a_pause_in_a_reply_leaves_no_gap_in_the_avatar_audio(monkeypatch):
    # Long enough that the pause below doesn't end the utterance.
    monkeypatch.setattr(heygen_video, "AVATAR_VAD_STOP_SECS", 1.0)
    clip = _tone(16000, 8000)
    half = len(clip) // 2

    client, _ = await _run_video_service(
        lambda client: [
            TTSAudioRawFrame(clip[:half], 16000, 1),
            # Longer than a stream resampler that clears on a pause waits.
            SleepFrame(sleep=0.3),
            TTSAudioRawFrame(clip[half:], 16000, 1),
            _until(lambda: client.ended),
        ]
    )

    assert client.audio == await _resampled(clip, 16000)
    assert len(client.ended) == 1


@pytest.mark.asyncio
async def test_a_user_turn_interrupts_the_avatar_and_drops_the_audio_it_holds(monkeypatch):
    # Long enough that the first reply doesn't end before the user speaks.
    monkeypatch.setattr(heygen_video, "AVATAR_VAD_STOP_SECS", 1.0)
    # More than the first chunk HeyGen is sent, so some of it is held back.
    interrupted = TTSAudioRawFrame(_tone(16000, 8000), 16000, 1)
    reply = _tone(16000, 1600)

    client, _ = await _run_video_service(
        lambda client: [
            interrupted,
            _until(lambda: client.spoken),
            UserStartedSpeakingFrame(),
            _until(lambda: client.listening),
            TTSAudioRawFrame(reply, 16000, 1),
            _until(lambda: client.ended),
        ]
    )

    assert client.interrupted == [str(interrupted.id)]
    assert client.listening == [True]
    # The reply after the interruption starts clean, with nothing left of the first.
    (_, first_event), *rest = client.spoken
    assert first_event == str(interrupted.id)
    assert b"".join(audio for audio, _ in rest) == await _resampled(reply, 16000)


@pytest.mark.asyncio
@pytest.mark.parametrize("frame_type", [TTSAudioRawFrame, SpeechOutputAudioRawFrame])
async def test_the_bot_voice_reaches_the_avatar_instead_of_downstream(frame_type):
    clip = _tone(HEY_GEN_SAMPLE_RATE, 4800)

    client, down = await _run_video_service(
        lambda client: [
            frame_type(clip, HEY_GEN_SAMPLE_RATE, 1),
            _until(lambda: client.ended),
        ]
    )

    assert client.audio == await _resampled(clip, HEY_GEN_SAMPLE_RATE)
    assert not [f for f in down if isinstance(f, OutputAudioRawFrame)]


@pytest.mark.asyncio
async def test_the_transport_sends_the_resampler_tail_before_ending_the_speech():
    client = FakeHeyGenClient()
    # Played at 16 kHz, so the transport resamples it for HeyGen.
    transport = HeyGenOutputTransport(client, HeyGenParams(audio_out_sample_rate=16000))
    # Whole 40 ms chunks, so the transport plays no silence after it.
    clip = _tone(16000, 1920)

    await run_test(
        transport,
        frames_to_send=[
            TTSAudioRawFrame(clip, 16000, 1),
            TTSStoppedFrame(),
            _until(lambda: client.ended),
        ],
    )

    assert client.audio == await _resampled(clip, 16000)
    assert client.audio_when_ended == [len(client.audio)]
    assert {event for _, event in client.spoken} == set(client.ended)


@pytest.mark.asyncio
async def test_the_transport_pushes_user_and_interruption_frames_once():
    client = FakeHeyGenClient()
    transport = HeyGenOutputTransport(client, HeyGenParams())

    await run_test(
        transport,
        frames_to_send=[
            InterruptionFrame(),
            UserStartedSpeakingFrame(),
            UserStoppedSpeakingFrame(),
        ],
        expected_down_frames=[
            InterruptionFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
        ],
    )

    assert client.listening == [True, False]
