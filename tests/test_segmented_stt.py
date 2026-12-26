#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import io
import wave
from collections.abc import AsyncGenerator

import pytest

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    MetricsFrame,
    STTMuteFrame,
    TranscriptionFrame,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, WorkerParams
from pipecat.processors.frame_processor import FrameProcessor, FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager

SAMPLE_RATE = 16000
# Distinct, non-zero 16-bit samples so a misread WAV header would be obvious.
PCM = bytes(range(0, 240)) * 4  # 960 bytes, even length
# What the default trailing_silence_secs (0.5 s) appends, as 16-bit mono PCM.
DEFAULT_SILENCE = bytes(int(SAMPLE_RATE * 0.5) * 2)


def _make_capturing_service(
    wants_wav: bool | None = None,
    segment_sample_rate: int | None = None,
    transcribe_secs: float = 0.0,
    **kwargs,
) -> SegmentedSTTService:
    """Build a SegmentedSTTService that captures the bytes handed to run_stt().

    Defined as a factory (not a module-level class) so this concrete subclass
    isn't picked up by the service-discovery scan in test_service_init.py, which
    would try to construct it and fail on its (intentionally minimal) settings.

    Args:
        wants_wav: If None, inherit the base default; otherwise force the
            ``wants_wav_segments`` contract to this value.
        segment_sample_rate: If None, inherit the base default; otherwise force
            ``segment_sample_rate`` to this value.
        transcribe_secs: When set, ``run_stt`` takes this long and then yields
            a ``TranscriptionFrame`` naming the segment ("segment 1", ...).
        **kwargs: Passed to the service constructor.
    """

    class _CapturingSegmentedSTTService(SegmentedSTTService):
        def __init__(self, **kwargs):
            super().__init__(sample_rate=SAMPLE_RATE, **kwargs)
            self.captured: list[bytes] = []

        def can_generate_metrics(self) -> bool:
            return True

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
            self.captured.append(audio)
            if transcribe_secs:
                await asyncio.sleep(transcribe_secs)
                yield TranscriptionFrame(
                    text=f"segment {len(self.captured)}", user_id="", timestamp=""
                )

    if wants_wav is not None:
        _CapturingSegmentedSTTService.wants_wav_segments = property(lambda self: wants_wav)
    if segment_sample_rate is not None:
        _CapturingSegmentedSTTService.segment_sample_rate = property(
            lambda self: segment_sample_rate
        )

    return _CapturingSegmentedSTTService(**kwargs)


def _segment_frames() -> list[Frame]:
    return [
        VADUserStartedSpeakingFrame(),
        InputAudioRawFrame(audio=PCM, sample_rate=SAMPLE_RATE, num_channels=1),
        VADUserStoppedSpeakingFrame(),
    ]


async def _drive_one_segment(service: SegmentedSTTService):
    await run_test(service, frames_to_send=_segment_frames())


async def _drive_one_segment_with_usage(service: SegmentedSTTService) -> float:
    """Drive one segment with usage metrics on and return the reported audio seconds."""
    received_down, _ = await run_test(
        service,
        frames_to_send=_segment_frames(),
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )
    usage_data = [
        d
        for f in received_down
        if isinstance(f, MetricsFrame)
        for d in f.data
        if isinstance(d, STTUsageMetricsData)
    ]
    assert len(usage_data) == 1
    return usage_data[0].value.audio_seconds


def _wav_frames(audio: bytes) -> bytes:
    with wave.open(io.BytesIO(audio), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getsampwidth() == 2
        assert wav.getnchannels() == 1
        return wav.readframes(wav.getnframes())


@pytest.mark.asyncio
async def test_audio_keeps_flowing_while_a_segment_is_transcribed():
    # A streaming STT never holds the audio path while a transcript is pending;
    # neither does a segmented one: audio sent after the VAD stop reaches
    # downstream before the segment's transcript does.
    service = _make_capturing_service(transcribe_secs=0.2, trailing_silence_secs=0)
    after_stop = [
        InputAudioRawFrame(audio=PCM, sample_rate=SAMPLE_RATE, num_channels=1) for _ in range(3)
    ]

    received_down, _ = await run_test(service, frames_to_send=_segment_frames() + after_stop)

    kinds = [type(f) for f in received_down]
    transcript_at = kinds.index(TranscriptionFrame)
    audio_at = [i for i, k in enumerate(kinds) if k is InputAudioRawFrame]
    assert len(audio_at) == 4
    assert all(i < transcript_at for i in audio_at)


@pytest.mark.asyncio
async def test_segments_are_transcribed_in_order_and_flushed_on_stop():
    service = _make_capturing_service(transcribe_secs=0.05, trailing_silence_secs=0)

    received_down, _ = await run_test(
        service, frames_to_send=_segment_frames() + _segment_frames() + _segment_frames()
    )

    transcripts = [f.text for f in received_down if isinstance(f, TranscriptionFrame)]
    assert transcripts == ["segment 1", "segment 2", "segment 3"]


@pytest.mark.asyncio
async def test_in_flight_and_queued_segments_keep_their_user_ids():
    started = asyncio.Event()
    all_queued = asyncio.Event()

    class DelayedSTT(SegmentedSTTService):
        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
            started.set()
            await asyncio.wait_for(all_queued.wait(), timeout=5)
            yield TranscriptionFrame(text="hello", user_id=self._user_id, timestamp="")

    def user_segment(user_id: str) -> list[Frame]:
        return [
            VADUserStartedSpeakingFrame(),
            UserAudioRawFrame(audio=PCM, sample_rate=SAMPLE_RATE, num_channels=1, user_id=user_id),
            VADUserStoppedSpeakingFrame(),
        ]

    service = DelayedSTT(settings=STTSettings(model=None, language=None))
    anonymous_segment = _segment_frames()

    @service.event_handler("on_after_process_frame")
    async def release_transcription(processor, frame):
        if frame is anonymous_segment[-1]:
            all_queued.set()

    received_down, _ = await run_test(
        service,
        frames_to_send=[
            *user_segment("alice"),
            WaitUntilFrame(condition=started.is_set),
            *user_segment("bob"),
            *anonymous_segment,
        ],
    )

    user_ids = [f.user_id for f in received_down if isinstance(f, TranscriptionFrame)]
    assert user_ids == ["alice", "bob", ""]


@pytest.mark.asyncio
async def test_cleanup_stops_the_transcription_task():
    # A processor after the service times out setting up, so the pipeline that
    # the service already started in is only cleaned up: no EndFrame or
    # CancelFrame ever reaches it.
    class _BlockedSetup(FrameProcessor):
        async def setup(self, setup: FrameProcessorSetup):
            await super().setup(setup)
            await asyncio.sleep(30)

    task_manager = TaskManager()
    worker = PipelineWorker(
        Pipeline([_make_capturing_service(), _BlockedSetup()]), setup_timeout_secs=0.2
    )

    await asyncio.wait_for(worker.run(WorkerParams(task_manager=task_manager)), timeout=5.0)

    assert not task_manager.current_tasks()


@pytest.mark.asyncio
async def test_a_transcript_is_finalized_when_its_segment_is_the_latest():
    service = _make_capturing_service(transcribe_secs=0.05, trailing_silence_secs=0)

    received_down, _ = await run_test(service, frames_to_send=_segment_frames())

    (transcript,) = [f for f in received_down if isinstance(f, TranscriptionFrame)]
    assert transcript.finalized


@pytest.mark.asyncio
async def test_transcripts_of_segments_spoken_past_are_not_finalized():
    # Segments are transcribed in order, so an earlier one can finish after
    # the user's next stop.
    service = _make_capturing_service(transcribe_secs=0.2, trailing_silence_secs=0)

    received_down, _ = await run_test(
        service, frames_to_send=_segment_frames() + _segment_frames() + _segment_frames()
    )

    finalized = [f.finalized for f in received_down if isinstance(f, TranscriptionFrame)]
    assert finalized == [False, False, True]


@pytest.mark.asyncio
async def test_a_transcript_landing_while_the_user_speaks_again_is_not_finalized():
    service = _make_capturing_service(transcribe_secs=0.1, trailing_silence_secs=0)
    resumed = [
        VADUserStartedSpeakingFrame(),
        InputAudioRawFrame(audio=PCM, sample_rate=SAMPLE_RATE, num_channels=1),
        SleepFrame(sleep=0.3),
        VADUserStoppedSpeakingFrame(),
    ]

    received_down, _ = await run_test(service, frames_to_send=_segment_frames() + resumed)

    finalized = [f.finalized for f in received_down if isinstance(f, TranscriptionFrame)]
    assert finalized == [False, True]


@pytest.mark.asyncio
async def test_default_mode_wraps_segment_in_wav():
    service = _make_capturing_service(trailing_silence_secs=0)
    assert service.wants_wav_segments is True

    await _drive_one_segment(service)

    assert len(service.captured) == 1
    # A valid WAV container with the right sample rate and the exact PCM payload.
    assert _wav_frames(service.captured[0]) == PCM


@pytest.mark.asyncio
async def test_passthrough_mode_preserves_exact_pcm():
    service = _make_capturing_service(wants_wav=False, trailing_silence_secs=0)
    assert service.wants_wav_segments is False

    await _drive_one_segment(service)

    assert len(service.captured) == 1
    # Raw PCM, byte-for-byte: no WAV header prepended.
    assert service.captured[0] == PCM


@pytest.mark.asyncio
async def test_segment_is_resampled_to_the_segment_sample_rate():
    service = _make_capturing_service(
        wants_wav=False, segment_sample_rate=SAMPLE_RATE // 2, trailing_silence_secs=0
    )

    await _drive_one_segment(service)

    # The same duration at half the rate.
    assert len(service.captured) == 1
    assert len(service.captured[0]) == len(PCM) // 2


@pytest.mark.asyncio
async def test_wav_segment_is_labeled_with_the_segment_sample_rate():
    service = _make_capturing_service(segment_sample_rate=SAMPLE_RATE // 2, trailing_silence_secs=0)

    await _drive_one_segment(service)

    with wave.open(io.BytesIO(service.captured[0]), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE // 2
        assert wav.getnframes() == len(PCM) // 4


@pytest.mark.asyncio
async def test_usage_measures_the_input_audio_of_a_resampled_segment():
    service = _make_capturing_service(segment_sample_rate=SAMPLE_RATE // 2, trailing_silence_secs=0)

    audio_seconds = await _drive_one_segment_with_usage(service)

    assert audio_seconds == pytest.approx(len(PCM) / (SAMPLE_RATE * 2))


@pytest.mark.asyncio
async def test_a_segment_starts_with_the_last_second_before_speech():
    service = _make_capturing_service(wants_wav=False, trailing_silence_secs=0)
    earlier = bytes([1]) * (SAMPLE_RATE * 2 * 2)
    last_second = bytes([2]) * (SAMPLE_RATE * 2)

    await run_test(
        service,
        frames_to_send=[
            InputAudioRawFrame(audio=earlier, sample_rate=SAMPLE_RATE, num_channels=1),
            InputAudioRawFrame(audio=last_second, sample_rate=SAMPLE_RATE, num_channels=1),
            *_segment_frames(),
        ],
    )

    assert service.captured == [last_second + PCM]


@pytest.mark.asyncio
async def test_segment_emits_usage_for_raw_buffer_duration():
    # WAV mode: usage must measure the PCM audio, not the WAV container.
    service = _make_capturing_service(trailing_silence_secs=0)

    audio_seconds = await _drive_one_segment_with_usage(service)

    assert audio_seconds == pytest.approx(len(PCM) / (SAMPLE_RATE * 2))


@pytest.mark.asyncio
async def test_segment_is_padded_with_trailing_silence_by_default():
    service = _make_capturing_service(wants_wav=False)

    await _drive_one_segment(service)

    assert service.captured == [PCM + DEFAULT_SILENCE]


@pytest.mark.asyncio
async def test_wav_segment_includes_trailing_silence():
    service = _make_capturing_service()

    await _drive_one_segment(service)

    assert _wav_frames(service.captured[0]) == PCM + DEFAULT_SILENCE


@pytest.mark.asyncio
async def test_trailing_silence_is_configurable():
    service = _make_capturing_service(wants_wav=False, trailing_silence_secs=0.1)

    await _drive_one_segment(service)

    assert service.captured == [PCM + bytes(int(SAMPLE_RATE * 0.1) * 2)]


@pytest.mark.asyncio
async def test_usage_includes_trailing_silence():
    # The padding is submitted to the provider, so it counts as audio usage.
    service = _make_capturing_service()

    audio_seconds = await _drive_one_segment_with_usage(service)

    assert audio_seconds == pytest.approx((len(PCM) + len(DEFAULT_SILENCE)) / (SAMPLE_RATE * 2))


def _marked_audio(sample: int) -> InputAudioRawFrame:
    """Audio whose every 16-bit sample is ``sample``, to tell the phases apart."""
    return InputAudioRawFrame(
        audio=bytes([sample, 0]) * 160, sample_rate=SAMPLE_RATE, num_channels=1
    )


def _muted_turn() -> list[Frame]:
    return [
        STTMuteFrame(mute=True),
        VADUserStartedSpeakingFrame(),
        _marked_audio(3),
        VADUserStoppedSpeakingFrame(),
    ]


def _mute_mid_segment() -> list[Frame]:
    return [
        VADUserStartedSpeakingFrame(),
        _marked_audio(2),
        STTMuteFrame(mute=True),
        _marked_audio(3),
        STTMuteFrame(mute=False),
        _marked_audio(4),
        VADUserStoppedSpeakingFrame(),
    ]


def _audio_before_a_muted_turn() -> list[Frame]:
    return [_marked_audio(1), *_muted_turn()]


def _unmuted_before_speech() -> list[Frame]:
    return [
        _marked_audio(1),
        STTMuteFrame(mute=True),
        _marked_audio(3),
        STTMuteFrame(mute=False),
        _marked_audio(4),
        VADUserStartedSpeakingFrame(),
        _marked_audio(2),
        VADUserStoppedSpeakingFrame(),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frames, expected",
    [
        pytest.param(_muted_turn, [], id="turn spoken while muted"),
        pytest.param(_mute_mid_segment, [(2, 4)], id="mute in the middle of a segment"),
        pytest.param(_audio_before_a_muted_turn, [], id="audio before a muted turn"),
        pytest.param(_unmuted_before_speech, [(4, 2)], id="unmuted before speech"),
    ],
)
async def test_audio_received_while_muted_is_not_transcribed(frames, expected):
    service = _make_capturing_service(wants_wav=False, trailing_silence_secs=0)

    await run_test(service, frames_to_send=frames())

    assert service.captured == [
        b"".join(_marked_audio(sample).audio for sample in segment) for segment in expected
    ]


@pytest.mark.asyncio
async def test_a_muted_turn_is_not_sent_as_trailing_silence():
    service = _make_capturing_service()

    await run_test(service, frames_to_send=_muted_turn())

    assert service.captured == []


@pytest.mark.asyncio
async def test_a_muted_turn_leaves_the_transcript_before_it_finalized():
    # The earlier segment is still being transcribed when the muted turn ends.
    service = _make_capturing_service(transcribe_secs=0.2, trailing_silence_secs=0)

    received_down, _ = await run_test(service, frames_to_send=_segment_frames() + _muted_turn())

    finalized = [f.finalized for f in received_down if isinstance(f, TranscriptionFrame)]
    assert finalized == [True]
