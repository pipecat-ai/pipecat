#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for writing off a TTS service that stops producing audio.

A provider can accept every request and return no audio at all — an unknown
voice ID, say — without reporting an error. TTSService reports every context
that completes in silence and, past a configurable limit, reports itself unable
to do its job so the pipeline worker and any ServiceSwitcher can act on it.
"""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    DataFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.tests.utils import SleepFrame, run_test

_FAKE_AUDIO = b"\x00\x01" * 320
_SAMPLE_RATE = 16000

# Long enough for a context to be dequeued and played out, short enough to keep
# the tests quick: a silent context is only complete once it times out.
_STOP_FRAME_TIMEOUT_S = 0.1


class MockTTSService(TTSService):
    """HTTP-style TTS service that returns audio only for chosen utterances.

    Every other request is accepted and answered with nothing, like a provider
    given a voice it doesn't know.

    Args:
        speaking_utterances: 1-based positions of the utterances that produce
            audio. Empty means the service never speaks.
    """

    def __init__(
        self,
        speaking_utterances: set[int] | None = None,
        push_text_frames: bool = False,
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=push_text_frames,
            sample_rate=_SAMPLE_RATE,
            stop_frame_timeout_s=_STOP_FRAME_TIMEOUT_S,
            **kwargs,
        )
        self._speaking_utterances = speaking_utterances or set()
        self._utterances = 0

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        self._utterances += 1
        if self._utterances in self._speaking_utterances:
            yield TTSAudioRawFrame(
                audio=_FAKE_AUDIO,
                sample_rate=_SAMPLE_RATE,
                num_channels=1,
                context_id=context_id,
            )


class MockLateAudioTTSService(TTSService):
    """WebSocket-style service without word timestamps whose audio arrives later.

    The spoken text is queued as soon as run_tts returns, ahead of its audio.

    Args:
        speaks: Whether the service delivers any audio at all.
    """

    def __init__(self, speaks: bool = True, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            sample_rate=_SAMPLE_RATE,
            stop_frame_timeout_s=_STOP_FRAME_TIMEOUT_S,
            **kwargs,
        )
        self._speaks = speaks

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if not self._speaks:
            return

        async def _deliver_audio():
            await asyncio.sleep(_STOP_FRAME_TIMEOUT_S / 2)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )

        self.create_task(_deliver_audio(), name=f"late_audio_{context_id}")
        if False:
            yield


class MockSlowTTSService(TTSService):
    """HTTP-style service whose first audio takes longer than the stop timeout.

    Like a local model synthesizing a long sentence before returning any audio.
    """

    def __init__(self, push_text_frames: bool = False, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=push_text_frames,
            sample_rate=_SAMPLE_RATE,
            stop_frame_timeout_s=_STOP_FRAME_TIMEOUT_S,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        await asyncio.sleep(_STOP_FRAME_TIMEOUT_S * 2.5)
        yield TTSAudioRawFrame(
            audio=_FAKE_AUDIO,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )


@dataclass
class MarkerFrame(DataFrame):
    """Marks how far downstream processing has got."""

    label: str = ""


class MockPausingTTSService(TTSService):
    """WebSocket-style service that pauses frame processing and never speaks.

    The provider reports the context finished with no audio at all, so the
    transport never sends BotStartedSpeakingFrame or BotStoppedSpeakingFrame.
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=True,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        async def _deliver_zero_audio_completion():
            await asyncio.sleep(0.01)
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(_deliver_zero_audio_completion(), name=f"zero_audio_{context_id}")
        if False:
            yield


def _speak(*texts: str) -> list[Frame]:
    """Speak each text in its own context, waiting for each one to complete."""
    frames: list[Frame] = []
    for text in texts:
        frames.append(TTSSpeakFrame(text))
        frames.append(SleepFrame(sleep=_STOP_FRAME_TIMEOUT_S * 3))
    return frames


def _errors(up: Sequence[Frame]) -> list[ErrorFrame]:
    return [frame for frame in up if isinstance(frame, ErrorFrame)]


@pytest.mark.asyncio
async def test_the_first_silent_context_is_reported():
    """A turn that produces no speech is reported without waiting for the limit.

    Nothing else marks the end of a turn that never played audio, so this error
    is all anything waiting on the bot to speak has to go on.
    """
    tts = MockTTSService(max_consecutive_zero_audio_contexts=3)

    _, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("one")),
        timeout=5.0,
    )

    errors = _errors(up)
    assert len(errors) == 1
    assert tts.is_usable


@pytest.mark.asyncio
async def test_silence_under_the_limit_leaves_the_service_usable():
    tts = MockTTSService(max_consecutive_zero_audio_contexts=3)

    _, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("one", "two")),
        timeout=5.0,
    )

    assert tts.is_usable

    # Each silent context is reported as it happens, so a first turn that never
    # speaks is something application code can act on right away.
    errors = _errors(up)
    assert len(errors) == 2
    assert all(error.processor is tts for error in errors)
    assert all(error.processor.is_usable for error in errors)


@pytest.mark.asyncio
async def test_consecutive_silent_contexts_write_off_the_service():
    tts = MockTTSService(max_consecutive_zero_audio_contexts=2)

    _, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("one", "two")),
        timeout=5.0,
    )

    assert not tts.is_usable

    # The context that reaches the limit reports the permanent error in place of
    # the recoverable one, so each silent context is reported once.
    errors = _errors(up)
    assert len(errors) == 2
    assert errors[0].processor is tts
    # The processor is already written off by the time the last error is seen,
    # which is what tells application code the error is not a transient one.
    assert not errors[-1].processor.is_usable


@pytest.mark.asyncio
async def test_audio_resets_the_count():
    # Silence either side of an utterance that does produce audio: without the
    # reset, the two silent ones together would reach the limit.
    tts = MockTTSService(speaking_utterances={2}, max_consecutive_zero_audio_contexts=2)

    _, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("silent", "spoken", "silent again")),
        timeout=5.0,
    )

    assert tts.is_usable
    # One per silent context, neither of them reaching the limit.
    assert len(_errors(up)) == 2


@pytest.mark.asyncio
async def test_zero_reports_silent_contexts_without_writing_the_service_off():
    tts = MockTTSService(max_consecutive_zero_audio_contexts=0)

    _, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("one", "two", "three", "four")),
        timeout=5.0,
    )

    # Silence is reported however long it goes on, but never costs the service
    # its usability.
    assert tts.is_usable
    assert len(_errors(up)) == 4


@pytest.mark.asyncio
async def test_the_service_is_written_off_once():
    tts = MockTTSService(max_consecutive_zero_audio_contexts=1)

    _, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("one", "two", "three")),
        timeout=5.0,
    )

    # An unusable service is no longer given work, so its silent contexts say
    # nothing new and are not reported again.
    assert len(_errors(up)) == 1


@pytest.mark.asyncio
async def test_an_interrupted_context_is_not_counted():
    tts = MockTTSService(max_consecutive_zero_audio_contexts=1)

    frames: list[Frame] = [
        TTSSpeakFrame("interrupted"),
        # Interrupt while the context is still waiting for audio.
        SleepFrame(sleep=_STOP_FRAME_TIMEOUT_S / 2),
        InterruptionFrame(),
        SleepFrame(sleep=_STOP_FRAME_TIMEOUT_S * 3),
    ]

    _, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames),
        timeout=5.0,
    )

    assert tts.is_usable
    assert _errors(up) == []


@pytest.mark.asyncio
async def test_becoming_usable_again_clears_the_count():
    tts = MockTTSService(max_consecutive_zero_audio_contexts=2)

    await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("one", "two")),
        timeout=5.0,
    )
    assert not tts.is_usable

    await tts.set_usable(True)

    # One silent context is again not enough to reach the limit.
    await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("three")),
        timeout=5.0,
    )
    assert tts.is_usable


@pytest.mark.asyncio
async def test_a_silent_context_resumes_frame_processing():
    """A context known to have played nothing lifts the pause it took.

    The pause is taken while the context is still open and might yet produce
    audio; nothing else will resume it once the context completes in silence.
    """
    tts = MockPausingTTSService(max_consecutive_zero_audio_contexts=0)

    frames_to_send: list[Frame] = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello."),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.2),
        MarkerFrame(label="after_silence"),
    ]

    down, up = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=5.0,
    )

    markers = [frame for frame in down if isinstance(frame, MarkerFrame)]
    assert any(marker.label == "after_silence" for marker in markers), (
        "frame processing stayed paused after a context completed with no audio"
    )
    # The silence is reported, and the service carries on able to do its job.
    assert len(_errors(up)) == 1
    assert tts.is_usable


def _context_text(down: Sequence[Frame]) -> list[str]:
    return [f.text for f in down if isinstance(f, TTSTextFrame) and f.append_to_context]


@pytest.mark.asyncio
@pytest.mark.parametrize("push_text_frames", [True, False])
async def test_a_silent_context_adds_no_text_to_the_context(push_text_frames):
    tts = MockTTSService(push_text_frames=push_text_frames)

    down, _ = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("Hello there.")),
        timeout=5.0,
    )

    assert not any(isinstance(f, TTSTextFrame) for f in down)


@pytest.mark.asyncio
@pytest.mark.parametrize("push_text_frames", [True, False])
async def test_a_spoken_context_adds_its_text_to_the_context(push_text_frames):
    tts = MockTTSService(speaking_utterances={1}, push_text_frames=push_text_frames)

    down, _ = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("Hello there.")),
        timeout=5.0,
    )

    assert "".join(_context_text(down)).strip() == "Hello there."


@pytest.mark.asyncio
async def test_text_queued_before_its_audio_is_pushed_ahead_of_it():
    tts = MockLateAudioTTSService()

    down, _ = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("Hello there.")),
        timeout=5.0,
    )

    assert _context_text(down) == ["Hello there."]
    kinds = [type(f) for f in down if isinstance(f, (TTSTextFrame, TTSAudioRawFrame))]
    assert kinds.index(TTSTextFrame) < kinds.index(TTSAudioRawFrame)


@pytest.mark.asyncio
async def test_an_unusable_service_adds_no_text_to_the_context():
    # The first silent context writes the service off, so the second, which
    # would have produced audio, is never synthesized.
    tts = MockTTSService(
        speaking_utterances={2}, push_text_frames=True, max_consecutive_zero_audio_contexts=1
    )

    down, _ = await asyncio.wait_for(
        run_test(tts, frames_to_send=_speak("one", "two")),
        timeout=5.0,
    )

    assert not tts.is_usable

    assert not any(isinstance(f, TTSTextFrame) for f in down)


def _code_reply() -> list[Frame]:
    """A streamed reply with a code block the TTS leaves out between two sentences."""
    return [
        LLMFullResponseStartFrame(),
        LLMTextFrame("Here is the code."),
        AggregatedTextFrame("some code", "code"),
        LLMTextFrame(" Done."),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=_STOP_FRAME_TIMEOUT_S * 4),
    ]


def _context_entries(down: Sequence[Frame]) -> list[str]:
    """The text reaching the context, spoken and skipped, in order."""
    return [
        f.text
        for f in down
        if isinstance(f, AggregatedTextFrame)
        and f.append_to_context
        and not f.will_be_spoken
        or isinstance(f, TTSTextFrame)
        and f.append_to_context
    ]


@pytest.mark.asyncio
async def test_skipped_text_keeps_its_place_behind_text_awaiting_audio():
    tts = MockLateAudioTTSService(
        text_aggregation_mode=TextAggregationMode.TOKEN, skip_text_types=["code"]
    )

    down, _ = await asyncio.wait_for(run_test(tts, frames_to_send=_code_reply()), timeout=5.0)

    assert [t.strip() for t in _context_entries(down)] == [
        "Here is the code.",
        "some code",
        "Done.",
    ]


@pytest.mark.asyncio
async def test_a_silent_streaming_context_keeps_only_its_skipped_text():
    tts = MockLateAudioTTSService(
        speaks=False, text_aggregation_mode=TextAggregationMode.TOKEN, skip_text_types=["code"]
    )

    down, _ = await asyncio.wait_for(run_test(tts, frames_to_send=_code_reply()), timeout=5.0)

    assert not any(isinstance(f, TTSTextFrame) for f in down)
    assert _context_entries(down) == ["some code"]
    # The skipped text still comes out ahead of the context's stop frame.
    kinds = [type(f) for f in down]
    skipped_index = next(
        i for i, f in enumerate(down) if isinstance(f, AggregatedTextFrame) and f.skip_tts
    )
    assert skipped_index < kinds.index(TTSStoppedFrame)


@pytest.mark.asyncio
@pytest.mark.parametrize("push_text_frames", [True, False])
async def test_slow_first_audio_is_not_a_silent_context(push_text_frames):
    """A request still synthesizing keeps its context open past the stop timeout."""
    tts = MockSlowTTSService(push_text_frames=push_text_frames)

    down, up = await asyncio.wait_for(
        run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("Hello there."),
                SleepFrame(sleep=_STOP_FRAME_TIMEOUT_S * 6),
            ],
        ),
        timeout=5.0,
    )

    assert _errors(up) == []
    assert "".join(_context_text(down)).strip() == "Hello there."
    kinds = [type(f) for f in down if isinstance(f, (TTSAudioRawFrame, TTSStoppedFrame))]
    assert kinds == [TTSAudioRawFrame, TTSStoppedFrame]


@pytest.mark.asyncio
async def test_audio_queued_as_idle_wait_expires_still_plays():
    """Audio queued as the idle read expires plays in order without a silent-context error."""
    deadline = asyncio.Event()
    turn_queued = asyncio.Event()
    idle_wait = 0.5
    playback_task = None
    real_wait_for = asyncio.wait_for

    class DeadlineTTSService(TTSService):
        def can_generate_metrics(self) -> bool:
            return False

        async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
            await deadline.wait()
            yield TTSAudioRawFrame(
                audio=_FAKE_AUDIO,
                sample_rate=_SAMPLE_RATE,
                num_channels=1,
                context_id=context_id,
            )

        async def on_turn_context_completed(self):
            await super().on_turn_context_completed()
            turn_queued.set()

    async def expire_after_turn_queues(awaitable, timeout):
        nonlocal playback_task
        if timeout == idle_wait and asyncio.current_task() is playback_task:
            playback_task = None
            awaitable.close()
            deadline.set()
            await turn_queued.wait()
            raise TimeoutError
        item = await real_wait_for(awaitable, timeout)
        if timeout == idle_wait and isinstance(item, TTSStartedFrame):
            playback_task = asyncio.current_task()
        return item

    tts = DeadlineTTSService(
        push_start_frame=True,
        push_stop_frames=True,
        sample_rate=_SAMPLE_RATE,
        stop_frame_timeout_s=idle_wait,
    )

    with patch.object(asyncio, "wait_for", expire_after_turn_queues):
        down, up = await real_wait_for(
            run_test(tts, frames_to_send=[TTSSpeakFrame("Hello.")]),
            timeout=5.0,
        )

    assert _errors(up) == []
    assert tts.is_usable
    assert sum(isinstance(f, TTSAudioRawFrame) for f in down) == 1
    assert _context_text(down) == ["Hello."]
    kinds = [
        type(f)
        for f in down
        if isinstance(f, (TTSStartedFrame, TTSAudioRawFrame, TTSTextFrame, TTSStoppedFrame))
    ]
    assert kinds == [TTSStartedFrame, TTSAudioRawFrame, TTSTextFrame, TTSStoppedFrame]


@pytest.mark.asyncio
@pytest.mark.parametrize("push_text_frames", [True, False])
async def test_late_audio_after_request_finishes_at_idle_deadline_still_plays(push_text_frames):
    """A keepalive queued as a request ends at the deadline keeps the context open for late audio."""
    deadline = asyncio.Event()
    request_finished = asyncio.Event()
    wait_restarted = asyncio.Event()
    idle_wait = 0.5
    playback_task = None
    expired_once = False
    real_wait_for = asyncio.wait_for

    class DeadlineLateAudioTTSService(TTSService):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._delivery_task = None

        def can_generate_metrics(self) -> bool:
            return False

        async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
            await deadline.wait()

            async def _deliver_audio():
                await wait_restarted.wait()
                await self.append_to_audio_context(
                    context_id,
                    TTSAudioRawFrame(
                        audio=_FAKE_AUDIO,
                        sample_rate=_SAMPLE_RATE,
                        num_channels=1,
                        context_id=context_id,
                    ),
                )
                await self.append_to_audio_context(
                    context_id, TTSStoppedFrame(context_id=context_id)
                )
                await self.remove_audio_context(context_id)

            self._delivery_task = self.create_task(
                _deliver_audio(), name=f"deadline_late_audio_{context_id}"
            )
            if False:
                yield

        async def on_turn_context_completed(self):
            await super().on_turn_context_completed()
            request_finished.set()

        async def cleanup(self):
            if self._delivery_task:
                await self.cancel_task(self._delivery_task)
                self._delivery_task = None
            await super().cleanup()

    async def expire_after_request_finishes(awaitable, timeout):
        nonlocal playback_task, expired_once
        if timeout == idle_wait and asyncio.current_task() is playback_task:
            if not expired_once:
                expired_once = True
                awaitable.close()
                deadline.set()
                await request_finished.wait()
                raise TimeoutError
            wait_restarted.set()
            playback_task = None
        item = await real_wait_for(awaitable, timeout)
        if timeout == idle_wait and isinstance(item, TTSStartedFrame):
            playback_task = asyncio.current_task()
        return item

    tts = DeadlineLateAudioTTSService(
        push_start_frame=True,
        push_stop_frames=True,
        push_text_frames=push_text_frames,
        sample_rate=_SAMPLE_RATE,
        stop_frame_timeout_s=idle_wait,
    )

    with patch.object(asyncio, "wait_for", expire_after_request_finishes):
        down, up = await real_wait_for(
            run_test(tts, frames_to_send=[TTSSpeakFrame("Hello.")]),
            timeout=5.0,
        )

    assert _errors(up) == []
    assert tts.is_usable
    assert sum(isinstance(f, TTSAudioRawFrame) for f in down) == 1
    assert "".join(_context_text(down)).strip() == "Hello."
