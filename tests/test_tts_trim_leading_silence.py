#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ``TTSService(trim_leading_silence=True)``.

The service drops the silence a provider sends ahead of the first word of each
audio context, keeping 25 ms in front of it.
"""

import asyncio
from collections.abc import AsyncGenerator

import numpy as np
import pytest

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.metrics.metrics import TTFAMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import SleepFrame, run_test

_SAMPLE_RATE = 16000
_CHUNK_MS = 20


def _silence(ms: int, sample_rate: int = _SAMPLE_RATE) -> bytes:
    return b"\x00\x00" * (sample_rate * ms // 1000)


def _tone(ms: int, sample_rate: int = _SAMPLE_RATE, amplitude: int = 8000) -> bytes:
    """A 200 Hz tone standing in for a voiced sound, about -15 dBFS."""
    n = sample_rate * ms // 1000
    wave = amplitude * np.sin(2 * np.pi * 200 * np.arange(n) / sample_rate)
    return wave.astype(np.int16).tobytes()


def _hiss(ms: int, peak: int) -> bytes:
    """Uniform noise; its RMS is ``peak / sqrt(3)``."""
    n = _SAMPLE_RATE * ms // 1000
    return np.random.default_rng(0).integers(-peak, peak, n).astype(np.int16).tobytes()


def _ms(pcm: bytes, sample_rate: int = _SAMPLE_RATE) -> float:
    return len(pcm) / 2 * 1000 / sample_rate


class _MockTTSService(TTSService):
    """Yields ``audio`` in chunks for each sentence, as an HTTP service does."""

    def __init__(
        self,
        audio: bytes,
        *,
        chunk_ms: int | None = _CHUNK_MS,
        audio_rate: int = _SAMPLE_RATE,
        word_times: list[tuple[str, float]] | None = None,
        metrics: bool = False,
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=word_times is None,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._audio = audio
        self._chunk_bytes = audio_rate * chunk_ms // 1000 * 2 if chunk_ms else len(audio) or 1
        self._audio_rate = audio_rate
        self._word_times = word_times
        self._metrics_on = metrics

    def can_generate_metrics(self) -> bool:
        return self._metrics_on

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if self._word_times:
            await self.add_word_timestamps(self._word_times, context_id=context_id)
        for start in range(0, len(self._audio), self._chunk_bytes):
            yield TTSAudioRawFrame(
                audio=self._audio[start : start + self._chunk_bytes],
                sample_rate=self._audio_rate,
                num_channels=1,
                context_id=context_id,
            )


def _reply(*sentences: str) -> list[Frame]:
    return [
        LLMFullResponseStartFrame(),
        *(LLMTextFrame(f"{sentence} ") for sentence in sentences),
        LLMFullResponseEndFrame(),
    ]


async def _run(tts: TTSService, frames: list[Frame], **kwargs) -> list[Frame]:
    down, _ = await run_test(tts, frames_to_send=frames, **kwargs)
    return down


def _played(frames: list[Frame]) -> bytes:
    return b"".join(f.audio for f in frames if isinstance(f, TTSAudioRawFrame))


async def _dropped_ms(audio: bytes, **kwargs) -> float:
    tts = _MockTTSService(audio, trim_leading_silence=True, **kwargs)
    played = _played(await _run(tts, _reply("Hello there.")))
    assert audio.endswith(played)
    return _ms(audio) - _ms(played)


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_ms", [_CHUNK_MS, None])
async def test_drops_the_lead_in_up_to_25ms_before_the_first_word(chunk_ms):
    # Speech starts at 200 ms. Streamed in chunks or sent as one frame, the cut is the same.
    assert 165 <= await _dropped_ms(_silence(200) + _tone(300), chunk_ms=chunk_ms) <= 175


@pytest.mark.asyncio
async def test_lead_in_of_low_level_noise_is_dropped():
    # Noise at about -42 dBFS, under detect_speech_onset's -40 dBFS threshold.
    assert 165 <= await _dropped_ms(_hiss(200, peak=450) + _tone(300)) <= 175


@pytest.mark.asyncio
async def test_short_first_syllable_before_a_closure_is_kept():
    # A 40 ms sound, an 80 ms closure, then the rest of the word.
    audio = _silence(200) + _tone(40) + _silence(80) + _tone(300)
    assert 165 <= await _dropped_ms(audio) <= 175


@pytest.mark.asyncio
async def test_audio_starting_with_speech_is_untouched():
    assert await _dropped_ms(_tone(300)) == 0


@pytest.mark.asyncio
async def test_audio_without_speech_is_pushed_whole_before_the_stop_frame():
    tts = _MockTTSService(_silence(500), trim_leading_silence=True)

    frames = await _run(tts, _reply("Hello there."))

    assert _played(frames) == _silence(500)
    kinds = [type(f) for f in frames if isinstance(f, (TTSAudioRawFrame, TTSStoppedFrame))]
    assert kinds == [TTSAudioRawFrame, TTSStoppedFrame]


@pytest.mark.asyncio
async def test_speech_past_the_searched_audio_is_pushed_whole():
    assert await _dropped_ms(_silence(3500) + _tone(300)) == 0


@pytest.mark.asyncio
async def test_only_the_first_audio_of_a_context_is_trimmed():
    # Both sentences of a reply share one audio context: the silence ahead of
    # the second one is its pause.
    audio = _silence(200) + _tone(300)
    tts = _MockTTSService(audio, trim_leading_silence=True)

    played = _played(await _run(tts, _reply("Hello there.", "How are you?")))

    assert 165 <= _ms(audio) * 2 - _ms(played) <= 175
    assert played.endswith(audio)


@pytest.mark.asyncio
async def test_each_audio_context_is_trimmed():
    audio = _silence(200) + _tone(300)
    tts = _MockTTSService(audio, trim_leading_silence=True)

    frames = await _run(tts, [TTSSpeakFrame("Hello there."), TTSSpeakFrame("How are you?")])

    assert 330 <= _ms(audio) * 2 - _ms(_played(frames)) <= 350


@pytest.mark.asyncio
async def test_audio_is_untouched_by_default():
    audio = _silence(200) + _tone(300)
    tts = _MockTTSService(audio)

    frames = await _run(tts, _reply("Hello there."))

    chunks = [f.audio for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert len(chunks) == _ms(audio) // _CHUNK_MS
    assert b"".join(chunks) == audio


@pytest.mark.asyncio
async def test_resampled_audio_is_trimmed_at_the_service_rate():
    audio = _silence(200, 8000) + _tone(300, 8000)
    tts = _MockTTSService(audio, audio_rate=8000, trim_leading_silence=True)

    frames = [f for f in await _run(tts, _reply("Hello there.")) if isinstance(f, TTSAudioRawFrame)]

    assert {f.sample_rate for f in frames} == {_SAMPLE_RATE}
    assert all(f.num_frames == len(f.audio) // 2 for f in frames)
    assert 155 <= 500 - _ms(_played(frames)) <= 185


class _StalledTTSService(TTSService):
    """Sends silence, then nothing more: its first word never arrives."""

    def __init__(self, **kwargs):
        super().__init__(push_start_frame=True, sample_rate=_SAMPLE_RATE, **kwargs)

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        yield TTSAudioRawFrame(_silence(400), _SAMPLE_RATE, 1, context_id=context_id)
        await asyncio.sleep(1)


@pytest.mark.asyncio
async def test_held_audio_is_dropped_on_interruption():
    tts = _StalledTTSService(trim_leading_silence=True)

    frames = await _run(
        tts,
        [TTSSpeakFrame("Hello there."), SleepFrame(sleep=0.1), InterruptionFrame()],
    )

    assert _played(frames) == b""


@pytest.mark.asyncio
async def test_text_frames_follow_the_trimmed_audio():
    tts = _MockTTSService(_silence(200) + _tone(300), trim_leading_silence=True)

    frames = await _run(tts, _reply("Hello there."))

    kinds = [type(f) for f in frames if isinstance(f, (TTSStartedFrame, TTSAudioRawFrame))]
    assert kinds[:2] == [TTSStartedFrame, TTSAudioRawFrame]
    assert any(isinstance(f, TTSTextFrame) for f in frames)


@pytest.mark.asyncio
async def test_words_keep_their_spacing():
    audio = _silence(200) + _tone(800)
    words = [("Hello", 0.2), ("there.", 0.6)]
    tts = _MockTTSService(audio, word_times=words, chunk_ms=None, trim_leading_silence=True)

    frames = await _run(tts, [*_reply("Hello there."), SleepFrame(sleep=0.2)])

    timed = [f for f in frames if isinstance(f, TTSTextFrame) and f.pts]
    assert [f.text for f in timed] == ["Hello", "there."]
    assert timed[1].pts - timed[0].pts == 400_000_000


@pytest.mark.asyncio
async def test_word_timestamps_start_earlier_by_the_audio_dropped():
    tts = _MockTTSService(b"", trim_leading_silence=True)
    tts.get_clock = lambda: type("Clock", (), {"get_time": staticmethod(lambda: 1_000_000_000)})()

    await tts.start_word_timestamps(170_000_000)

    assert tts._word_timestamp_tracker.pts(0.2) == 1_030_000_000


@pytest.mark.asyncio
async def test_ttfa_metrics_measure_the_audio_as_the_service_sent_it():
    tts = _MockTTSService(_silence(200) + _tone(300), metrics=True, trim_leading_silence=True)

    frames = await _run(
        tts, _reply("Hello there."), pipeline_params=PipelineParams(enable_metrics=True)
    )

    ttfa = [
        d
        for f in frames
        if isinstance(f, MetricsFrame)
        for d in f.data
        if isinstance(d, TTFAMetricsData)
    ]
    assert len(ttfa) == 1
    assert 0.19 <= ttfa[0].leading_silence <= 0.2
