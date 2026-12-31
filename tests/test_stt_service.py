#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the audio handling shared by every STTService."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    OutputAudioRawFrame,
    STTMetadataFrame,
    STTMuteFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    UserAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService, STTService, TranscriptionType
from pipecat.tests.utils import run_test
from pipecat.turns.eager_end_of_turn_mixin import EagerEndOfTurnSTTServiceMixin
from pipecat.utils.types import NOT_GIVEN, NotGiven

SAMPLE_RATE = 16000
# Distinct payloads so the audio handed to run_stt() shows which frame it came from.
INPUT_PCM = b"\x01\x00" * 160
OUTPUT_PCM = b"\x02\x00" * 160


@dataclass
class _DiarizingSettings(STTSettings):
    speaker_format: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def _diarizing_settings(speaker_format: str | None = None) -> _DiarizingSettings:
    return _DiarizingSettings(model=None, language=None, speaker_format=speaker_format)


def _make_capturing_service(
    send_sample_rate: int | None = None, generates_metrics: bool = False, **kwargs
) -> STTService:
    """Build an STTService that records the audio handed to run_stt().

    Defined as a factory (not a module-level class) so this concrete subclass
    isn't picked up by the service-discovery scan in test_service_init.py.
    """

    class _CapturingSTTService(STTService):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.captured: list[bytes] = []

        @property
        def send_sample_rate(self) -> int:
            return send_sample_rate or self.sample_rate

        def can_generate_metrics(self) -> bool:
            return generates_metrics

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
            self.captured.append(audio)
            return
            yield  # make this an async generator

    return _CapturingSTTService(**kwargs)


def _input_audio() -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=INPUT_PCM, sample_rate=SAMPLE_RATE, num_channels=1)


def _tone(rate: int, seconds: float) -> InputAudioRawFrame:
    t = np.arange(int(rate * seconds)) / rate
    audio = (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).tobytes()
    return InputAudioRawFrame(audio=audio, sample_rate=rate, num_channels=1)


async def _resampled(frame: InputAudioRawFrame, out_rate: int) -> bytes:
    return await create_stream_resampler().resample(frame.audio, frame.sample_rate, out_rate)


def _output_audio() -> OutputAudioRawFrame:
    return OutputAudioRawFrame(audio=OUTPUT_PCM, sample_rate=SAMPLE_RATE, num_channels=1)


@pytest.mark.asyncio
async def test_output_audio_is_forwarded_without_being_transcribed():
    service = _make_capturing_service()

    await run_test(
        service,
        frames_to_send=[_input_audio(), _output_audio()],
        expected_down_frames=[STTMetadataFrame, InputAudioRawFrame, OutputAudioRawFrame],
    )

    assert service.captured == [INPUT_PCM]


@pytest.mark.asyncio
async def test_output_audio_is_forwarded_even_without_audio_passthrough():
    service = _make_capturing_service(audio_passthrough=False)

    await run_test(
        service,
        frames_to_send=[_input_audio(), _output_audio()],
        expected_down_frames=[STTMetadataFrame, OutputAudioRawFrame],
    )

    assert service.captured == [INPUT_PCM]


@pytest.mark.asyncio
async def test_input_audio_at_another_rate_is_resampled_to_the_sample_rate():
    service = _make_capturing_service()
    frame = _tone(24000, 0.1)

    await run_test(
        service,
        frames_to_send=[frame],
        expected_down_frames=[STTMetadataFrame, InputAudioRawFrame],
    )

    assert service.captured == [await _resampled(frame, SAMPLE_RATE)]


@pytest.mark.asyncio
async def test_input_audio_is_resampled_to_the_send_sample_rate():
    service = _make_capturing_service(send_sample_rate=8000)
    frame = _tone(SAMPLE_RATE, 0.1)

    await run_test(
        service,
        frames_to_send=[frame],
        expected_down_frames=[STTMetadataFrame, InputAudioRawFrame],
    )

    assert service.captured == [await _resampled(frame, 8000)]


@pytest.mark.asyncio
@pytest.mark.parametrize("next_rate", [24000, SAMPLE_RATE])
async def test_input_rate_changes_preserve_the_order_of_resampled_audio(next_rate):
    service = _make_capturing_service(send_sample_rate=SAMPLE_RATE)
    first, second = _tone(48000, 0.02), _tone(48000, 0.02)
    middle, last = _tone(next_rate, 0.1), _tone(48000, 0.02)
    frames = [first, second, middle, last]

    down, _ = await run_test(
        service,
        frames_to_send=frames,
        pipeline_params=PipelineParams(audio_in_sample_rate=48000),
    )
    assert [f for f in down if isinstance(f, InputAudioRawFrame)] == frames

    # Consecutive chunks at the same rate share a filter. Its delayed samples
    # belong before the first sample at the next rate, even for native audio.
    resampler = create_stream_resampler()
    expected = await resampler.resample(first.audio + second.audio, 48000, SAMPLE_RATE)
    expected += await resampler.flush()
    resampler = create_stream_resampler()
    expected += await resampler.resample(middle.audio, next_rate, SAMPLE_RATE)
    expected += await resampler.flush()
    expected += await _resampled(last, SAMPLE_RATE)
    assert b"".join(service.captured) == expected


@pytest.mark.asyncio
async def test_usage_is_counted_at_the_send_sample_rate():
    service = _make_capturing_service(send_sample_rate=8000, generates_metrics=True)

    down, _ = await run_test(
        service,
        frames_to_send=[_tone(48000, 1.0)],
        pipeline_params=PipelineParams(audio_in_sample_rate=48000, enable_metrics=True),
    )

    assert len(service.captured[0]) == 8000 * 2
    usage = [
        data.value.audio_seconds
        for frame in down
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, STTUsageMetricsData)
    ]
    assert usage == [pytest.approx(1.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize("after_rate", [24000, 48000])
async def test_muting_starts_the_resampled_audio_afresh(after_rate):
    service = _make_capturing_service()
    before, after = _tone(24000, 0.1), _tone(after_rate, 0.1)

    await run_test(
        service,
        frames_to_send=[before, STTMuteFrame(mute=True), STTMuteFrame(mute=False), after],
        expected_down_frames=[STTMetadataFrame, InputAudioRawFrame, InputAudioRawFrame],
    )

    assert service.captured[-1] == await _resampled(after, SAMPLE_RATE)


def _make_diarizing_service(
    results: list[tuple[str, list[tuple[str, Any]] | None]], **kwargs
) -> STTService:
    """Build an STTService that transcribes each audio frame as the next diarized result.

    Each result is a transcript and its ``(text, label)`` word pairs, or ``None``
    for a result without speaker information.
    """

    class _DiarizingSTTService(STTService):
        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            transcript, words = results.pop(0)
            await self._push_transcription_runs(self._diarized_runs(transcript, words))
            yield None

    return _DiarizingSTTService(**kwargs)


async def _transcribe(service: STTService, num_frames: int = 1, **kwargs) -> list[Frame]:
    """Send audio frames through the service and return the transcription frames it pushed."""
    audio = [
        UserAudioRawFrame(
            audio=INPUT_PCM, sample_rate=SAMPLE_RATE, num_channels=1, user_id="session-user"
        )
        for _ in range(num_frames)
    ]
    down, _ = await run_test(service, frames_to_send=audio, **kwargs)
    return [f for f in down if isinstance(f, (TranscriptionFrame, TranscriptionFinalizedFrame))]


async def _speaker_runs(
    transcript: str, words: list[tuple[str, Any]] | None, **kwargs
) -> list[tuple[str | None, str]]:
    """Transcribe one diarized result and return each frame's speaker label and text."""
    frames = await _transcribe(_make_diarizing_service([(transcript, words)], **kwargs))
    return [(f.speaker.label if f.speaker else None, f.text) for f in frames]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ([("Hi", 0), ("there", 0), ("hello", 1)], [("0", "Hi there"), ("1", "hello")]),
        ([("Hi", 0), ("there", None)], [(None, " Hi there hello ")]),
        ([("Hi", 0), ("missing", 1)], [(None, " Hi there hello ")]),
        ([("Hi", 0), ("", 1)], [(None, " Hi there hello ")]),
        ([], [(None, " Hi there hello ")]),
    ],
)
async def test_speaker_runs_from_word_pairs(words, expected):
    """Speaker runs are built from plain (text, speaker) pairs, or the result is left whole."""
    assert await _speaker_runs(" Hi there hello ", words) == expected


@pytest.mark.asyncio
async def test_speaker_runs_locate_repeated_words_in_order():
    """A repeated word is matched after the previous one, not at its first occurrence."""
    runs = await _speaker_runs("no, no, no.", [("no", 0), ("no", 1), ("no", 0)])

    assert runs == [("0", "no,"), ("1", "no,"), ("0", "no.")]


@pytest.mark.asyncio
async def test_speaker_runs_keep_provider_labels():
    """String labels pass through unchanged."""
    runs = await _speaker_runs("Hi. Hello.", [("Hi.", "A"), ("Hello.", "B")])

    assert runs == [("A", "Hi."), ("B", "Hello.")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("speaker_format", "words", "expected"),
    [
        ("{speaker}: {text}", [("hello", "A")], "A: hello"),
        ("Speaker {speaker_number}: {text}", [("hello", "A")], "Speaker 1: hello"),
        ("{speaker}: {text}", None, "hello"),
        (None, [("hello", "A")], "hello"),
    ],
)
async def test_apply_speaker_format(speaker_format, words, expected):
    """The format is applied only when both a format and a speaker are present."""
    runs = await _speaker_runs("hello", words, settings=_diarizing_settings(speaker_format))

    assert [text for _, text in runs] == [expected]


@pytest.mark.asyncio
async def test_apply_speaker_format_without_the_setting():
    """A service whose settings have no ``speaker_format`` leaves text unchanged."""
    assert await _speaker_runs("hello", [("hello", "A")]) == [("A", "hello")]


@pytest.mark.asyncio
async def test_speaker_numbers_follow_order_of_first_appearance():
    """Labels are numbered in the order speakers first appear, whatever the provider calls them."""
    words = [("a", "S7"), ("b", "A"), ("c", "S7"), ("d", 0), ("e", "A")]
    service = _make_diarizing_service([("a b c", words[:3]), ("d e", words[3:])])

    frames = await _transcribe(service, num_frames=2)

    assert [f.speaker for f in frames] == [
        TranscriptionSpeaker("S7", 1),
        TranscriptionSpeaker("A", 2),
        TranscriptionSpeaker("S7", 1),
        TranscriptionSpeaker("0", 3),
        TranscriptionSpeaker("A", 2),
    ]


@pytest.mark.asyncio
async def test_diarized_runs_give_each_run_its_speaker_and_format():
    service = _make_diarizing_service(
        [("Hi. Hello.", [("Hi.", 0), ("Hello.", 1)])],
        settings=_diarizing_settings("{speaker}: {text}"),
    )

    frames = await _transcribe(service)

    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hi."),
        (TranscriptionSpeaker("1", 2), "1: Hello."),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("words", [None, [], [("Hi.", 0), ("missing", 1)]])
async def test_diarized_runs_fall_back_to_the_whole_transcript(words):
    runs = await _speaker_runs(
        "Hi. Hello.", words, settings=_diarizing_settings("{speaker}: {text}")
    )

    assert runs == [(None, "Hi. Hello.")]


def _make_finalizing_service(confirmed: bool) -> STTService:
    class _FinalizingSTTService(STTService):
        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            if confirmed:
                self.request_finalize()
                self.confirm_finalize()
            runs = [(TranscriptionSpeaker("0", 1), "Hi."), (TranscriptionSpeaker("1", 2), "Hello.")]
            await self._push_transcription_runs(runs, finalized=not confirmed)
            yield None

    return _FinalizingSTTService()


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [False, True])
async def test_push_transcription_runs_finalizes_only_the_last_run(confirmed):
    """A finalized transcript ends the turn, so earlier runs must not be finalized."""
    frames = await _transcribe(_make_finalizing_service(confirmed))

    assert [(f.speaker, f.text, f.finalized) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "Hi.", False),
        (TranscriptionSpeaker("1", 2), "Hello.", True),
    ]
    assert all(f.user_id == "session-user" for f in frames)


def _make_late_confirmation_service() -> STTService:
    """Build an STTService that transcribes its first audio frame and confirms on the second."""

    class _LateConfirmationSTTService(STTService):
        def __init__(self):
            super().__init__()
            self.transcribed = False

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            if not self.transcribed:
                self.transcribed = True
                await self._push_transcription_runs([(None, "Hi.")])
            else:
                self.request_finalize()
                self.confirm_finalize()
                await self._push_transcription_finalized()
                # One confirmation finalizes once.
                await self._push_transcription_finalized()
            yield None

    return _LateConfirmationSTTService()


@pytest.mark.asyncio
async def test_a_confirmation_without_text_is_pushed_as_a_frame_of_its_own():
    """The transcript arrived before the service confirmed it was the last."""
    service = _make_late_confirmation_service()
    stopped: list[bool] = []

    async def stop_ttfb_metrics(**kwargs):
        stopped.append(True)

    service.stop_ttfb_metrics = stop_ttfb_metrics

    frames = await _transcribe(service, num_frames=2)

    transcript, confirmation = frames
    assert (transcript.text, transcript.finalized) == ("Hi.", False)
    assert isinstance(confirmation, TranscriptionFinalizedFrame)
    assert confirmation.user_id == "session-user"
    # The wait for the final transcript ends at the confirmation.
    assert stopped == [True]


def _make_unconfirmed_service() -> STTService:
    class _UnconfirmedSTTService(STTService):
        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            await self._push_transcription_finalized()
            self.request_finalize()
            await self._push_transcription_finalized()
            yield None

    return _UnconfirmedSTTService()


@pytest.mark.asyncio
async def test_no_finalized_frame_without_a_confirmed_finalization():
    """Nothing is finalized unless the service asked and the server confirmed."""
    assert await _transcribe(_make_unconfirmed_service()) == []


def _make_confirmed_with_text_service() -> STTService:
    class _ConfirmedWithTextSTTService(STTService):
        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            self.request_finalize()
            self.confirm_finalize()
            await self._push_transcription_runs([(None, "Hi.")])
            await self._push_transcription_finalized()
            yield None

    return _ConfirmedWithTextSTTService()


@pytest.mark.asyncio
async def test_a_confirmation_with_text_finalizes_its_transcript_only():
    """An utterance is finalized by its transcript or by the frame, never both."""
    frames = await _transcribe(_make_confirmed_with_text_service())

    assert [(type(f), f.finalized) for f in frames] == [(TranscriptionFrame, True)]


def _make_segmented_service(frames: list[Frame]) -> SegmentedSTTService:
    """Build a SegmentedSTTService that yields the frames for a segment.

    It records the transcription frames it pushes, and what it had pushed each
    time run_stt resumed after a yield.
    """

    class _SegmentedSTTService(SegmentedSTTService):
        def __init__(self):
            super().__init__()
            self.pushed: list[TranscriptionFrame] = []
            self.pushed_on_resume: list[list[TranscriptionFrame]] = []

        async def push_frame(self, frame: Frame, direction=FrameDirection.DOWNSTREAM):
            await super().push_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame):
                self.pushed.append(frame)

        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
            for frame in frames:
                yield frame
                self.pushed_on_resume.append(list(self.pushed))

    return _SegmentedSTTService()


async def _transcribe_segment(service: SegmentedSTTService):
    """Send one spoken segment through the service."""
    await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            _input_audio(),
            VADUserStoppedSpeakingFrame(),
        ],
    )


@pytest.mark.asyncio
async def test_segment_finalizes_only_the_last_of_consecutive_transcripts():
    first = TranscriptionFrame("Hi.", "", "", speaker=TranscriptionSpeaker("0", 1))
    second = TranscriptionFrame("Hello.", "", "", speaker=TranscriptionSpeaker("1", 2))
    service = _make_segmented_service([first, second])

    await _transcribe_segment(service)

    assert service.pushed == [first, second]
    assert [f.finalized for f in service.pushed] == [False, True]


@pytest.mark.asyncio
async def test_segment_keeps_frame_order_around_other_frames(monkeypatch):
    first = TranscriptionFrame("Hi.", "", "")
    error = ErrorFrame(error="boom")
    second = TranscriptionFrame("Hello.", "", "")
    service = _make_segmented_service([first, error, second])
    errors = []

    async def fake_push_error_frame(frame):
        errors.append((len(service.pushed), frame))

    monkeypatch.setattr(service, "push_error_frame", fake_push_error_frame)

    await _transcribe_segment(service)

    assert service.pushed == [first, second]
    assert errors == [(1, error)]
    assert first.finalized and second.finalized


@pytest.mark.asyncio
async def test_segment_pushes_unlabelled_transcript_without_waiting():
    """A transcript with no speaker is pushed before run_stt resumes."""
    transcript = TranscriptionFrame("Hello.", "", "")
    service = _make_segmented_service([transcript])

    await _transcribe_segment(service)

    assert service.pushed_on_resume == [[transcript]]
    assert transcript.finalized


@pytest.fixture
def pushed_frames(monkeypatch) -> list[Frame]:
    """Capture frames below STTService.push_frame, so its transcription handling still runs."""
    pushed: list[Frame] = []

    async def fake_push_frame(self, frame, direction=None):
        pushed.append(frame)

    monkeypatch.setattr(AIService, "push_frame", fake_push_frame)
    return pushed


async def _mask_card(text: str, text_type: str) -> str:
    return text.replace("4111 1111 1111 1111", "[card number]")


def _transcription(text: str, frame_class: type = TranscriptionFrame) -> Frame:
    return frame_class(text, "user", "now", result={"transcript": text})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame_class", "text_type"),
    [
        (TranscriptionFrame, TranscriptionType.FINAL),
        (InterimTranscriptionFrame, TranscriptionType.INTERIM),
    ],
)
async def test_text_transforms_rewrite_a_transcript_before_it_is_pushed(
    pushed_frames, frame_class, text_type
):
    types: list[str] = []

    async def transform(text: str, text_type: str) -> str:
        types.append(text_type)
        return await _mask_card(text, text_type)

    service = _make_capturing_service(text_transforms=[("*", transform)])

    await service.push_frame(_transcription("It's 4111 1111 1111 1111", frame_class))

    assert [f.text for f in pushed_frames] == ["It's [card number]"]
    assert types == [text_type]
    # The provider's result has the transcript as heard, so it goes.
    assert pushed_frames[0].result is None


@pytest.mark.asyncio
async def test_a_transcript_a_transform_leaves_alone_keeps_its_result(pushed_frames):
    service = _make_capturing_service(text_transforms=[("*", _mask_card)])

    await service.push_frame(_transcription("Hello"))

    assert [(f.text, f.result) for f in pushed_frames] == [("Hello", {"transcript": "Hello"})]


@pytest.mark.asyncio
async def test_text_transforms_apply_to_their_text_type_in_order(pushed_frames):
    async def upper(text: str, text_type: str) -> str:
        return text.upper()

    async def exclaim(text: str, text_type: str) -> str:
        return f"{text}!"

    service = _make_capturing_service(
        text_transforms=[(TranscriptionType.FINAL, upper), ("*", exclaim)]
    )

    await service.push_frame(_transcription("hi"))
    await service.push_frame(_transcription("hi", InterimTranscriptionFrame))

    assert [f.text for f in pushed_frames] == ["HI!", "hi!"]


@pytest.mark.asyncio
async def test_an_eager_transcript_is_rewritten_like_a_final_one():
    class _EagerSTTService(EagerEndOfTurnSTTServiceMixin, STTService):
        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
            await self._push_eager_end_of_turn(
                "It's 4111 1111 1111 1111", user_id="user", result="as heard"
            )
            yield None

    service = _EagerSTTService(
        enable_eager_end_of_turn=True, text_transforms=[(TranscriptionType.FINAL, _mask_card)]
    )

    down, _ = await run_test(service, frames_to_send=[_input_audio()])

    assert [(f.text, f.result) for f in down if isinstance(f, EagerTranscriptionFrame)] == [
        ("It's [card number]", None)
    ]


@pytest.mark.asyncio
async def test_text_transformers_can_be_added_and_removed(pushed_frames):
    service = _make_capturing_service()

    service.add_text_transformer(_mask_card)
    await service.push_frame(_transcription("4111 1111 1111 1111"))
    service.remove_text_transformer(_mask_card)
    await service.push_frame(_transcription("4111 1111 1111 1111"))

    assert [f.text for f in pushed_frames] == ["[card number]", "4111 1111 1111 1111"]


@pytest.mark.asyncio
async def test_a_transcription_going_upstream_isnt_transformed(pushed_frames):
    service = _make_capturing_service(text_transforms=[("*", _mask_card)])

    await service.push_frame(_transcription("4111 1111 1111 1111"), FrameDirection.UPSTREAM)

    assert [f.text for f in pushed_frames] == ["4111 1111 1111 1111"]


@pytest.mark.asyncio
async def test_observers_see_only_the_transformed_transcript():
    """An observer, such as the RTVI client's transcript, sees a frame as it's pushed."""

    class TranscriptObserver(BaseObserver):
        def __init__(self):
            super().__init__()
            self.texts: list[str] = []

        async def on_push_frame(self, data: FramePushed):
            if isinstance(data.frame, TranscriptionFrame):
                self.texts.append(data.frame.text)

    class _TranscribingSTTService(STTService):
        async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
            yield _transcription("It's 4111 1111 1111 1111")

    observer = TranscriptObserver()
    service = _TranscribingSTTService(
        settings=STTSettings(model=None, language=None),
        text_transforms=[("*", _mask_card)],
    )

    await run_test(
        service,
        frames_to_send=[_input_audio()],
        expected_down_frames=[STTMetadataFrame, TranscriptionFrame, InputAudioRawFrame],
        observers=[observer],
    )

    assert observer.texts and set(observer.texts) == {"It's [card number]"}
