#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for frame ordering across TTS service types.

Covers three patterns:
- HTTP TTS services (e.g. CartesiaHttpTTSService): yield audio frames synchronously.
- WebSocket TTS services without pause (e.g. CartesiaTTSService): deliver audio via
  append_to_audio_context from a background receive loop, no frame-processing pause.
- WebSocket TTS services with pause (e.g. ElevenLabsTTSService): same delivery
  mechanism, but pause downstream frame processing while audio is in flight.

For all three patterns we verify:
    AggregatedTextFrame → TTSStartedFrame → TTSAudioRawFrame (1+) → TTSStoppedFrame → FooFrame

repeated for each TTSSpeakFrame, with no cross-group contamination.

Also covers LLM response flow with push_text_frames=True (non-word-timestamp TTS):
verifies TTSTextFrame ordering relative to LLMFullResponseEndFrame.

Also covers smart-text / WordCompletionTracker features:
- Skipped frames (skip_text_types) held until preceding spoken slots complete.
- raw_text on AggregatedTextFrame propagated as spans to TTSTextFrames.
- Overflow: a single TTS word straddling two AggregatedTextFrame boundaries produces
  two correctly-attributed TTSTextFrames.
- Force-complete safety net: skipped frames flush even when TTS drops word timestamps.

Also covers the interruption-during-pause deadlock scenario (see test_no_deadlock_on_interrupt_*).
"""

import asyncio
import unittest
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    BotBackchannelFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ControlFrame,
    DataFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMAssistantPushAggregationFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.utils.context.word_timestamp_tracker import WordTime, WordTimestamp
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.utils.text.base_text_filter import BaseTextFilter
from pipecat.utils.text.markdown_text_filter import MarkdownTextFilter
from pipecat.utils.text.skip_tags_aggregator import SkipTagsAggregator
from pipecat.utils.time import seconds_to_nanoseconds

# ---------------------------------------------------------------------------
# Test-only frame
# ---------------------------------------------------------------------------

_FAKE_AUDIO = b"\x00\x01" * 320  # 320 bytes of silence
_SAMPLE_RATE = 16000


@dataclass
class FooFrame(DataFrame):
    """Marker frame used to verify relative ordering against TTS audio frames."""

    label: str = ""


@dataclass
class UninterruptibleMarkerFrame(ControlFrame):
    """Test-only uninterruptible marker frame used to trigger the deadlock code path.

    When this is in the process queue with __should_block_frames=True, and an
    InterruptionFrame arrives, _start_interruption() takes the non-cancel path
    (because of the UninterruptibleFrame) leaving __should_block_frames=True.
    """

    interruptible: bool = field(default=False, init=False)

    label: str = ""


# ---------------------------------------------------------------------------
# Mock TTS services
# ---------------------------------------------------------------------------


class MockHttpTTSService(TTSService):
    """Simulates an HTTP TTS service (e.g. CartesiaHttpTTSService).

    Audio frames are yielded synchronously from run_tts(), so the audio context
    is fully populated before the next downstream frame is processed.
    TTSStoppedFrame is appended by the base class in on_turn_context_completed()
    once it detects _is_yielding_frames_synchronously is True.
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        yield TTSAudioRawFrame(
            audio=_FAKE_AUDIO,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )


class MockSelfStartHttpTTSService(TTSService):
    """Simulates a service that emits its own TTSStartedFrame (push_start_frame=False).

    Mirrors the websocket TTS services (and NvidiaTTSService) that create the audio
    context and yield TTSStartedFrame from run_tts rather than letting the base class
    do it. Used to verify append_to_context is stamped centrally for this path too.
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=False,
            push_stop_frames=True,
            push_text_frames=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if not self.audio_context_available(context_id):
            await self.create_audio_context(context_id)
            yield TTSStartedFrame(context_id=context_id)
        yield TTSAudioRawFrame(
            audio=_FAKE_AUDIO,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )


class MockHttpPushTextTTSService(TTSService):
    """Simulates an HTTP TTS service with push_text_frames=True.

    Used to test that LLMFullResponseEndFrame is emitted after all TTSTextFrames
    when the TTS service generates text frames itself (non-word-timestamp mode).
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=True,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        yield TTSAudioRawFrame(
            audio=_FAKE_AUDIO,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )


class MockWebSocketTTSService(TTSService):
    """Simulates a WebSocket TTS service without frame-processing pause (e.g. CartesiaTTSService).

    run_tts() is an empty async generator (signals async delivery). A background
    task appends audio frames and the TTSStoppedFrame to the audio context after a
    short delay, mimicking real WebSocket receive-loop behaviour.
    pause_frame_processing=False means downstream frames (FooFrame) are NOT held.
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        async def _deliver_audio():
            await asyncio.sleep(0.01)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(_deliver_audio(), name=f"mock_ws_deliver_{context_id}")
        if False:
            yield  # make this an async generator without yielding anything


class MockWebSocketPauseTTSService(TTSService):
    """Simulates a WebSocket TTS service WITH frame-processing pause (e.g. ElevenLabsTTSService).

    Identical to MockWebSocketTTSService except pause_frame_processing=True, so
    frames wait until the audio context ends, guaranteeing FooFrame arrives after
    TTSStoppedFrame.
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
        async def _deliver_audio():
            await asyncio.sleep(0.01)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(_deliver_audio(), name=f"mock_ws_pause_deliver_{context_id}")
        if False:
            yield


class MockWebSocketPauseTTSServiceNoAudio(TTSService):
    """Simulates a WebSocket TTS service with pause but no audio delivery.

    Used to test the interruption-during-pause deadlock. Audio is never
    delivered within the test window, so BotStoppedSpeakingFrame is never
    sent by the transport, and on_audio_context_completed is never called.
    Without the fix, an interruption arriving while the process task is
    blocked behind an UninterruptibleFrame causes a permanent deadlock.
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
        # Intentionally never deliver audio — simulates extreme TTS latency.
        if False:
            yield


class MockWebSocketPauseTTSServiceZeroAudioCompletion(TTSService):
    """Simulates a WebSocket TTS service (pause_frame_processing=True) whose
    provider accepts the request and reports the context as successfully
    completed (isFinal) but never sends any audio bytes — e.g. a quota-
    exhausted provider that still accepts the connection.

    Because no TTSAudioRawFrame is ever produced, the output transport's
    BotStartedSpeakingFrame/BotStoppedSpeakingFrame never fire in production
    either. The context completing lifts the pause.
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
            # Provider reports the context finished (isFinal) with no audio.
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(
            _deliver_zero_audio_completion(), name=f"mock_ws_pause_zero_audio_{context_id}"
        )
        if False:
            yield


class MockWebSocketPauseTTSServiceLongPlayback(TTSService):
    """Simulates a streaming WebSocket TTS service (pause_frame_processing=True)
    whose audio context completes quickly (as ElevenLabs-style providers
    typically report isFinal shortly after the last text is sent), but whose
    actual playback — tracked independently by the output transport — keeps
    going well after the turn's LLMFullResponseEndFrame.

    The test injects BotStartedSpeakingFrame and BotStoppedSpeakingFrame
    directly to model the output transport's behavior without a real transport
    in the pipeline.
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
        async def _deliver_audio():
            await asyncio.sleep(0.01)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(_deliver_audio(), name=f"mock_ws_pause_long_playback_{context_id}")
        if False:
            yield


class _MockWordTimestampHttpTTSService(TTSService):
    """HTTP-style TTS: yields audio synchronously, calls add_word_timestamps first.

    ``word_times`` pins the exact tokens and their timestamps.  When omitted the
    service splits the input text on spaces, assigning 0.1 s gaps.
    """

    def __init__(
        self,
        includes_inter_frame_spaces: bool = False,
        pre_merge_tokens: bool = False,
        word_times: list[tuple[str, float]] | None = None,
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._includes_inter_frame_spaces = includes_inter_frame_spaces
        self._pre_merge_tokens = pre_merge_tokens
        self._word_times = word_times

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        word_times = self._word_times or [(w, i * 0.1) for i, w in enumerate(text.split())]
        await self.add_word_timestamps(
            word_times,
            context_id=context_id,
            includes_inter_frame_spaces=self._includes_inter_frame_spaces,
            pre_merge_tokens=self._pre_merge_tokens,
        )
        yield TTSAudioRawFrame(
            audio=_FAKE_AUDIO,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )


class _MockWordTimestampWSTTSService(TTSService):
    """WebSocket-style TTS: delivers audio asynchronously via the audio context.

    Word timestamps are enqueued as ``WordTimestamp`` items (audio context
    already exists at call time) and processed by ``_handle_audio_context`` in
    playback order.

    ``word_times`` pins the exact tokens and their timestamps.  When omitted the
    service splits the input text on spaces, assigning 0.1 s gaps.
    """

    def __init__(
        self,
        includes_inter_frame_spaces: bool = False,
        pre_merge_tokens: bool = False,
        word_times: list[tuple[str, float]] | None = None,
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._includes_inter_frame_spaces = includes_inter_frame_spaces
        self._pre_merge_tokens = pre_merge_tokens
        self._word_times = word_times

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        async def _deliver():
            await asyncio.sleep(0.01)
            word_times = self._word_times or [(w, i * 0.1) for i, w in enumerate(text.split())]
            await self.add_word_timestamps(
                word_times,
                context_id=context_id,
                includes_inter_frame_spaces=self._includes_inter_frame_spaces,
                pre_merge_tokens=self._pre_merge_tokens,
            )
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(_deliver(), name=f"mock_ws_word_deliver_{context_id}")
        if False:
            yield


# ---------------------------------------------------------------------------
# Assertion helper
# ---------------------------------------------------------------------------


def _assert_group_ordering(
    down_frames: Sequence[Frame],
    expected_groups: list[tuple[str, str]],
) -> None:
    """Assert two (or more) TTS+FooFrame groups are in strict order.

    Args:
        down_frames: All downstream frames received by the test sink.
        expected_groups: List of (tts_text, foo_label) pairs, one per TTSSpeakFrame.
            tts_text is unused in assertions today but included for readability.
    """
    relevant = [
        f
        for f in down_frames
        if isinstance(
            f, (AggregatedTextFrame, TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame, FooFrame)
        )
    ]

    # Locate the FooFrames that delimit groups.
    foo_indices = [i for i, f in enumerate(relevant) if isinstance(f, FooFrame)]
    assert len(foo_indices) == len(expected_groups), (
        f"Expected {len(expected_groups)} FooFrames, got {len(foo_indices)}.\n"
        f"Relevant frames: {[type(f).__name__ for f in relevant]}"
    )

    # Build groups: everything up to and including each FooFrame.
    groups: list[list[Frame]] = []
    prev = 0
    for idx in foo_indices:
        groups.append(relevant[prev : idx + 1])
        prev = idx + 1

    for group, (_, foo_label) in zip(groups, expected_groups):
        types = [type(f) for f in group]
        type_names = [t.__name__ for t in types]

        assert AggregatedTextFrame in types, (
            f"Group {foo_label!r}: missing AggregatedTextFrame. Got: {type_names}"
        )
        assert TTSStartedFrame in types, (
            f"Group {foo_label!r}: missing TTSStartedFrame. Got: {type_names}"
        )
        assert TTSAudioRawFrame in types, (
            f"Group {foo_label!r}: missing TTSAudioRawFrame. Got: {type_names}"
        )
        assert TTSStoppedFrame in types, (
            f"Group {foo_label!r}: missing TTSStoppedFrame. Got: {type_names}"
        )

        started_idx = types.index(TTSStartedFrame)
        stopped_idx = types.index(TTSStoppedFrame)
        foo_idx = types.index(FooFrame)

        assert started_idx < stopped_idx, (
            f"Group {foo_label!r}: TTSStartedFrame (pos {started_idx}) must precede "
            f"TTSStoppedFrame (pos {stopped_idx}). Got: {type_names}"
        )
        assert stopped_idx < foo_idx, (
            f"Group {foo_label!r}: TTSStoppedFrame (pos {stopped_idx}) must precede "
            f"FooFrame (pos {foo_idx}). Got: {type_names}"
        )

        # All frames between TTSStartedFrame and TTSStoppedFrame must be audio.
        mid_types = types[started_idx + 1 : stopped_idx]
        for t in mid_types:
            assert t in (TTSAudioRawFrame, TTSTextFrame), (
                f"Group {foo_label!r}: unexpected frame {t.__name__!r} between "
                f"TTSStartedFrame and TTSStoppedFrame. Got: {type_names}"
            )

        # Check the FooFrame label.
        actual_label = group[foo_idx].label
        assert actual_label == foo_label, (
            f"Expected FooFrame(label={foo_label!r}), got label={actual_label!r}"
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

_GROUPS = [("test 1", "1"), ("test 2", "2")]


def _make_frames_no_sleep() -> list[Frame]:
    """Return two TTSSpeakFrame+FooFrame pairs sent back-to-back.

    Only correct for services that pause downstream processing until the audio
    context is fully consumed (pause_frame_processing=True + on_audio_context_completed).
    """
    return [
        TTSSpeakFrame(text="test 1", append_to_context=False),
        FooFrame(label="1"),
        TTSSpeakFrame(text="test 2", append_to_context=False),
        FooFrame(label="2"),
    ]


def _print_frames_received(frames_received) -> None:
    print("FRAMES RECEIVED:")
    for frame in frames_received[0]:
        print(frame.name)


@pytest.mark.asyncio
async def test_http_tts_frame_ordering():
    """HTTP TTS services yield audio synchronously."""
    tts = MockHttpTTSService()
    frames_received = await run_test(tts, frames_to_send=_make_frames_no_sleep())

    # only for debugging
    _print_frames_received(frames_received)

    _assert_group_ordering(frames_received[0], _GROUPS)


@pytest.mark.asyncio
async def test_websocket_tts_no_pause_frame_ordering():
    """WebSocket TTS services without pause_frame_processing."""
    tts = MockWebSocketTTSService()
    frames_received = await run_test(tts, frames_to_send=_make_frames_no_sleep())
    _assert_group_ordering(frames_received[0], _GROUPS)


@pytest.mark.asyncio
async def test_websocket_tts_with_pause_frame_ordering():
    """WebSocket TTS services with pause_frame_processing=True."""
    tts = MockWebSocketPauseTTSService()
    frames_received = await run_test(tts, frames_to_send=_make_frames_no_sleep())
    _assert_group_ordering(frames_received[0], _GROUPS)


@pytest.mark.asyncio
async def test_http_push_text_llm_response_end_after_tts_text():
    """LLMFullResponseEndFrame must arrive after all TTSTextFrames.

    Simulates an LLM response producing multiple sentences through an HTTP TTS
    service with push_text_frames=True.  Each sentence is sent as a separate
    TextFrame terminated by a period so the sentence aggregator flushes it.
    The final sentence is flushed by the LLMFullResponseEndFrame itself.

    Expected downstream ordering:
        LLMFullResponseStartFrame
        ... TTSTextFrame (per sentence) ...
        LLMFullResponseEndFrame          ← must come AFTER all TTSTextFrames
    """
    tts = MockHttpPushTextTTSService()

    # Two sentences: the first ends with a period (triggers aggregator flush),
    # the second does NOT (will be flushed by LLMFullResponseEndFrame).
    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello there. "),
        TextFrame(text="How are you?"),
        LLMFullResponseEndFrame(),
    ]
    frames_received = await run_test(tts, frames_to_send=frames_to_send)
    down = frames_received[0]

    # Collect relevant frame types for ordering check.
    relevant = [
        f
        for f in down
        if isinstance(f, (LLMFullResponseStartFrame, TTSTextFrame, LLMFullResponseEndFrame))
    ]
    type_names = [type(f).__name__ for f in relevant]

    # There should be exactly one LLMFullResponseStartFrame, 2 TTSTextFrames, 1 LLMFullResponseEndFrame.
    tts_text_frames = [f for f in relevant if isinstance(f, TTSTextFrame)]
    end_frames = [f for f in relevant if isinstance(f, LLMFullResponseEndFrame)]
    start_frames = [f for f in relevant if isinstance(f, LLMFullResponseStartFrame)]

    assert len(start_frames) == 1, (
        f"Expected 1 LLMFullResponseStartFrame, got {len(start_frames)}: {type_names}"
    )
    assert len(tts_text_frames) == 2, (
        f"Expected 2 TTSTextFrames, got {len(tts_text_frames)}: {type_names}"
    )
    assert len(end_frames) == 1, (
        f"Expected 1 LLMFullResponseEndFrame, got {len(end_frames)}: {type_names}"
    )

    # The critical check: LLMFullResponseEndFrame must come after ALL TTSTextFrames.
    end_idx = relevant.index(end_frames[0])
    last_tts_text_idx = max(relevant.index(f) for f in tts_text_frames)

    assert last_tts_text_idx < end_idx, (
        f"LLMFullResponseEndFrame (pos {end_idx}) must come after the last "
        f"TTSTextFrame (pos {last_tts_text_idx}). Got: {type_names}"
    )


@pytest.mark.asyncio
async def test_second_turn_start_does_not_race_ahead_of_first_turn_completion():
    """LLMFullResponseStartFrame for a new turn must not race ahead of the
    previous turn's still-draining audio context.

    Regression test for a pause_frame_processing=False service (e.g. Cartesia):
    since that service's frame-processing loop is never paused while audio is
    in flight, a second turn's LLMFullResponseStartFrame can be dequeued and
    processed while the first turn's audio context (delivered asynchronously,
    here after a short delay) is still draining. The Start frame must still be
    emitted only after the first turn's TTSStoppedFrame/LLMFullResponseEndFrame —
    exactly the ordering downstream consumers like LLMAssistantAggregator rely
    on turns never violating.
    """
    tts = MockWebSocketTTSService()

    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello there."),
        LLMFullResponseEndFrame(),
        LLMFullResponseStartFrame(),
        TextFrame(text="World."),
        LLMFullResponseEndFrame(),
    ]
    frames_received = await run_test(tts, frames_to_send=frames_to_send)
    down = frames_received[0]

    relevant = [
        f
        for f in down
        if isinstance(f, (LLMFullResponseStartFrame, TTSStoppedFrame, LLMFullResponseEndFrame))
    ]
    type_names = [type(f).__name__ for f in relevant]

    assert type_names == [
        "LLMFullResponseStartFrame",
        "TTSStoppedFrame",
        "LLMFullResponseEndFrame",
        "LLMFullResponseStartFrame",
        "TTSStoppedFrame",
        "LLMFullResponseEndFrame",
    ], (
        "The second turn's LLMFullResponseStartFrame raced ahead of the first "
        f"turn's completion. Got: {type_names}"
    )


@pytest.mark.asyncio
async def test_http_word_timestamps_verbatim_tokens():
    """HTTP path: text, PTS order, and text-before-audio are all verified.

    Word timestamps arrive in the audio context queue before the audio frame.
    _handle_audio_context caches them, then flushes when the first audio frame
    arrives (start_word_timestamps), so TTSTextFrames must be emitted before
    the TTSAudioRawFrame in the downstream sequence.
    """
    word_times = [("hello", 0.0), ("world", 0.2)]
    tts = _MockWordTimestampHttpTTSService(
        includes_inter_frame_spaces=True,
        word_times=word_times,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    down = frames_received[0]
    tts_text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]

    assert [f.text for f in tts_text_frames] == ["hello", " world"]

    pts_values = [f.pts for f in tts_text_frames]
    assert pts_values == sorted(pts_values) and len(set(pts_values)) == len(pts_values), (
        f"PTS values must be strictly increasing, got {pts_values}"
    )

    # TTSTextFrames must precede the audio frame (they are flushed from cache
    # at the moment the first audio chunk sets the timestamp baseline).
    last_text_idx = max(down.index(f) for f in tts_text_frames)
    first_audio_idx = down.index(audio_frames[0])
    assert last_text_idx < first_audio_idx, (
        "TTSTextFrames must appear before TTSAudioRawFrame in the downstream sequence"
    )


@pytest.mark.asyncio
async def test_http_word_timestamps_punctuation_tokens():
    """Punct-only tokens are merged into the preceding word when pre_merge_tokens=True.

    Models the Inworld API scenario: the TTS returns separate space and punctuation
    tokens.  add_word_timestamps calls merge_punct_tokens when pre_merge_tokens=True,
    collapsing those tokens into the preceding word before the tracker sees them.

    With pre_merge_tokens=False (default) tokens are forwarded as-is; the tracker
    strips leading/trailing whitespace from each frame word via get_word_for_frame().
    """
    verbatim_tokens = [
        ("hello", 0.0),
        (" world", 0.15),
        ("! ", 0.3),
        ("How", 0.45),
        (" are", 0.6),
        (" you", 0.75),
        ("?", 0.9),
    ]

    # With pre_merge_tokens=True: punct-only tokens ("! " and "?") are merged into the
    # preceding words (" world" → " world! " and " you" → " you?"), then stripped.
    tts_merged = _MockWordTimestampHttpTTSService(
        pre_merge_tokens=True,
        word_times=verbatim_tokens,
    )
    frames_merged = await run_test(
        tts_merged,
        frames_to_send=[TTSSpeakFrame(text="hello world! How are you?", append_to_context=False)],
    )
    text_frames_merged = [f for f in frames_merged[0] if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames_merged] == ["hello", "world!", "How", "are", "you?"], (
        "Punct-only tokens must be merged into the preceding word"
    )

    # With pre_merge_tokens=False (default): no merging; tracker strips leading/trailing spaces.
    tts_plain = _MockWordTimestampHttpTTSService(
        word_times=verbatim_tokens,
    )
    frames_plain = await run_test(
        tts_plain,
        frames_to_send=[TTSSpeakFrame(text="hello world! How are you?", append_to_context=False)],
    )
    text_frames_plain = [f for f in frames_plain[0] if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames_plain] == ["hello", "world", "!", "How", "are", "you", "?"]


@pytest.mark.asyncio
async def test_websocket_word_timestamps_verbatim_tokens():
    """WebSocket path: text, PTS order, and text-before-audio are all verified.

    Unlike the HTTP path the word timestamps are sent asynchronously from a
    background task.  They arrive before the audio frame and are cached until
    start_word_timestamps() fires, so the same text-before-audio ordering
    property must hold.
    """
    word_times = [("hello", 0.0), ("world", 0.2)]
    tts = _MockWordTimestampWSTTSService(
        includes_inter_frame_spaces=True,
        word_times=word_times,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    down = frames_received[0]
    tts_text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    audio_frames = [f for f in down if isinstance(f, TTSAudioRawFrame)]

    assert [f.text for f in tts_text_frames] == ["hello", " world"]

    pts_values = [f.pts for f in tts_text_frames]
    assert pts_values == sorted(pts_values) and len(set(pts_values)) == len(pts_values), (
        f"PTS values must be strictly increasing, got {pts_values}"
    )

    last_text_idx = max(down.index(f) for f in tts_text_frames)
    first_audio_idx = down.index(audio_frames[0])
    assert last_text_idx < first_audio_idx, (
        "TTSTextFrames must appear before TTSAudioRawFrame in the downstream sequence"
    )


@pytest.mark.asyncio
async def test_websocket_word_timestamps_punctuation_tokens():
    """WebSocket path: punct-only tokens are merged into the preceding word."""
    verbatim_tokens = [
        ("hello", 0.0),
        (" world", 0.15),
        ("! ", 0.3),
        ("How", 0.45),
        (" are", 0.6),
        (" you", 0.75),
        ("?", 0.9),
    ]
    tts = _MockWordTimestampWSTTSService(
        pre_merge_tokens=True,
        word_times=verbatim_tokens,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world! How are you?", append_to_context=False)],
    )
    text_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == ["hello", "world!", "How", "are", "you?"], (
        "Punct-only tokens must be merged into the preceding word"
    )


# ---------------------------------------------------------------------------
# Per-call word-timestamp mock (for overflow tests)
# ---------------------------------------------------------------------------


class _MockPerCallWordTimestampHttpTTSService(TTSService):
    """HTTP-style TTS where each run_tts() call consumes its own word-time list.

    Designed for tests that need different word tokens per sentence. The
    ``word_times_per_call`` list is consumed in order; an empty inner list means
    no word-timestamp events are emitted for that call.
    """

    def __init__(
        self,
        word_times_per_call: list[list[WordTime]],
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._word_times_queue = list(word_times_per_call)

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        word_times = self._word_times_queue.pop(0) if self._word_times_queue else []
        if word_times:
            await self.add_word_timestamps(word_times, context_id=context_id)
        yield TTSAudioRawFrame(
            audio=_FAKE_AUDIO,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )


@pytest.mark.asyncio
async def test_next_context_words_start_where_previous_words_end():
    """A context whose audio arrives while the one before is still playing is
    timed from where that context's words end, not where its last word starts."""
    tts = _MockPerCallWordTimestampHttpTTSService(
        word_times_per_call=[
            [("Hello", 0.0, 0.3), ("there.", 0.3, 0.8)],
            [("Bye", 0.0, 0.2), ("now.", 0.2, 0.5)],
        ]
    )
    down, _ = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(text="Hello there.", append_to_context=False),
            TTSSpeakFrame(text="Bye now.", append_to_context=False),
        ],
    )

    pts = {f.text: f.pts for f in down if isinstance(f, TTSTextFrame)}
    assert pts["Bye"] - pts["Hello"] == seconds_to_nanoseconds(0.8)


@pytest.mark.asyncio
async def test_interruption_forgets_where_dropped_words_end():
    """Words dropped by an interruption don't delay the next context's words."""
    tts = _MockPerCallWordTimestampHttpTTSService(
        word_times_per_call=[[("Hello.", 0.0, 30.0)], [("Bye.", 0.0, 0.2)]]
    )
    down, _ = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(text="Hello.", append_to_context=False),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
            TTSSpeakFrame(text="Bye.", append_to_context=False),
            SleepFrame(sleep=0.1),
        ],
    )

    pts = {f.text: f.pts for f in down if isinstance(f, TTSTextFrame)}
    assert pts["Bye."] - pts["Hello."] < seconds_to_nanoseconds(1)


# ---------------------------------------------------------------------------
# Tests: skipped frame ordering (skip_text_types)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_http_skipped_frame_waits_for_spoken_words():
    """Skipped frames are held until the preceding spoken slot's word timestamps
    are all processed, then flushed in order (HTTP / synchronous audio path).

    Sequence sent:
        AggregatedTextFrame("hello world", SENTENCE)  — spoken; yields 2 TTSTextFrames
        AggregatedTextFrame("some code", "code")       — in skip_text_types; must wait

    Expected downstream order:
        TTSTextFrame("hello")
        TTSTextFrame("world")
        AggregatedTextFrame("some code", append_to_context=True)
    """
    tts = _MockWordTimestampHttpTTSService(skip_text_types=["code"])
    frames_received = await run_test(
        tts,
        frames_to_send=[
            AggregatedTextFrame("hello world", TextType.SENTENCE),
            AggregatedTextFrame("some code", "code"),
        ],
    )
    down = frames_received[0]

    word_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    skipped = [f for f in down if isinstance(f, AggregatedTextFrame) and f.text == "some code"]

    assert [f.text for f in word_frames] == ["hello", "world"]
    assert len(skipped) == 1
    assert skipped[0].append_to_context is True

    last_word_idx = max(down.index(f) for f in word_frames)
    skipped_idx = down.index(skipped[0])
    assert skipped_idx > last_word_idx, (
        f"Skipped frame (pos {skipped_idx}) must appear after last word frame (pos {last_word_idx})"
    )


@pytest.mark.asyncio
async def test_ws_skipped_frame_waits_for_spoken_words():
    """Same ordering guarantee on the WebSocket / async audio delivery path.

    Because audio is delivered from a background task after asyncio.sleep(), the
    skipped frame arrives at _push_skipped_text
    *before* the spoken slot's word timestamps have been processed, directly
    exercising the hold-and-flush path.
    """
    tts = _MockWordTimestampWSTTSService(skip_text_types=["code"])
    frames_received = await run_test(
        tts,
        frames_to_send=[
            AggregatedTextFrame("hello world", TextType.SENTENCE),
            AggregatedTextFrame("some code", "code"),
        ],
    )
    down = frames_received[0]

    word_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    skipped = [f for f in down if isinstance(f, AggregatedTextFrame) and f.text == "some code"]

    assert [f.text for f in word_frames] == ["hello", "world"]
    assert len(skipped) == 1
    assert skipped[0].append_to_context is True

    last_word_idx = max(down.index(f) for f in word_frames)
    skipped_idx = down.index(skipped[0])
    assert skipped_idx > last_word_idx, (
        f"Skipped frame (pos {skipped_idx}) must appear after last word frame (pos {last_word_idx})"
    )


@pytest.mark.asyncio
async def test_skipped_frame_before_spoken_emits_immediately():
    """A skipped frame with no preceding spoken slot is emitted right away.

    Sequence:
        AggregatedTextFrame("some code", "code")       — no spoken slot before it → emits now
        AggregatedTextFrame("hello world", SENTENCE)   — spoken; TTSTextFrames follow

    Expected: AggregatedTextFrame("some code") appears *before* TTSTextFrame("hello").
    """
    tts = _MockWordTimestampHttpTTSService(skip_text_types=["code"])
    frames_received = await run_test(
        tts,
        frames_to_send=[
            AggregatedTextFrame("some code", "code"),
            AggregatedTextFrame("hello world", TextType.SENTENCE),
        ],
    )
    down = frames_received[0]

    word_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    skipped = [f for f in down if isinstance(f, AggregatedTextFrame) and f.text == "some code"]

    assert len(skipped) == 1
    assert skipped[0].append_to_context is True
    assert skipped[0].skip_tts is True
    assert len(word_frames) >= 1

    skipped_idx = down.index(skipped[0])
    first_word_idx = down.index(word_frames[0])
    assert skipped_idx < first_word_idx, (
        f"Skipped frame (pos {skipped_idx}) must appear before first word frame (pos {first_word_idx})"
    )


@pytest.mark.asyncio
async def test_skipped_frame_flushed_when_word_timestamps_incomplete():
    """Force-complete path: skipped frame still emits when the TTS drops word timestamps.

    Only one of the two expected tokens ("hello") is returned. The spoken slot never
    reaches its expected character count through the normal path. When
    on_audio_context_done fires it force-completes any remaining spoken slots and
    flushes the waiting skipped frame.
    """
    tts = _MockWordTimestampHttpTTSService(
        word_times=[("hello", 0.0)],  # "world" is never sent
        skip_text_types=["code"],
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[
            AggregatedTextFrame("hello world", TextType.SENTENCE),
            AggregatedTextFrame("some code", "code"),
        ],
    )
    down = frames_received[0]

    skipped = [f for f in down if isinstance(f, AggregatedTextFrame) and f.text == "some code"]
    assert len(skipped) == 1, "Skipped frame must be flushed via force-complete safety net"
    assert skipped[0].append_to_context is True


@pytest.mark.asyncio
async def test_skipped_frame_follows_the_text_frame_spoken_before_it():
    """A push_text_frames service queues its text behind the audio; skipped text follows it.

    Sequence:
        AggregatedTextFrame("Hello there.", SENTENCE)  — spoken; its TTSTextFrame is queued
        AggregatedTextFrame("print(1)", "code")        — skipped; released by that sentence
        AggregatedTextFrame("Done.", SENTENCE)         — spoken

    Expected: the context reads in that order.
    """
    context = LLMContext()
    await run_test(
        Pipeline(
            [MockHttpPushTextTTSService(skip_text_types=["code"]), LLMAssistantAggregator(context)]
        ),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("Hello there.", TextType.SENTENCE),
            AggregatedTextFrame("print(1)", "code"),
            AggregatedTextFrame("Done.", TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ],
    )

    assert context.messages[-1]["content"] == "Hello there. print(1) Done."


@pytest.mark.asyncio
@pytest.mark.parametrize("service", [MockHttpPushTextTTSService, _MockWordTimestampHttpTTSService])
async def test_the_context_records_the_text_as_the_llm_wrote_it(service):
    """A filter changes what is spoken, not what the context records, whatever the service."""
    context = LLMContext()
    await run_test(
        Pipeline([service(text_filters=[MarkdownTextFilter()]), LLMAssistantAggregator(context)]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("It's **fixed** now."),
            LLMFullResponseEndFrame(),
        ],
    )

    assert context.messages[-1]["content"] == "It's **fixed** now."


# ---------------------------------------------------------------------------
# Tests: LLM text marked skip_tts
# ---------------------------------------------------------------------------


def _skip_tts(frame):
    frame.skip_tts = True
    return frame


def _skip_tts_response(*chunks: str) -> list[Frame]:
    """An LLM response the LLM marked skip_tts, as it streams it."""
    return [
        _skip_tts(LLMFullResponseStartFrame()),
        *(_skip_tts(LLMTextFrame(chunk)) for chunk in chunks),
        _skip_tts(LLMFullResponseEndFrame()),
    ]


@pytest.mark.parametrize("mode", [TextAggregationMode.SENTENCE, TextAggregationMode.TOKEN])
@pytest.mark.asyncio
async def test_skip_tts_llm_text_is_pushed_as_unspoken_sentences(mode):
    """A response that isn't spoken is still cut into sentences, in token mode too."""
    tts = MockHttpTTSService(text_aggregation_mode=mode)
    down, _ = await run_test(
        tts, frames_to_send=_skip_tts_response("Hello there. How", " are you?")
    )

    sentences = [f for f in down if isinstance(f, AggregatedTextFrame)]
    assert [f.text for f in sentences] == ["Hello there.", "How are you?"]
    assert all(f.skip_tts and not f.will_be_spoken for f in sentences)
    assert not any(isinstance(f, (LLMTextFrame, TTSStartedFrame, TTSAudioRawFrame)) for f in down)
    assert [type(f) for f in down] == [
        LLMFullResponseStartFrame,
        AggregatedTextFrame,
        AggregatedTextFrame,
        LLMFullResponseEndFrame,
    ]


@pytest.mark.asyncio
async def test_skip_tts_response_of_only_whitespace_has_no_sentences():
    """A response that isn't spoken and holds only whitespace pushes no text."""
    down, _ = await run_test(MockHttpTTSService(), frames_to_send=_skip_tts_response("\n"))

    assert [type(f) for f in down] == [LLMFullResponseStartFrame, LLMFullResponseEndFrame]


@pytest.mark.asyncio
async def test_skip_tts_text_that_isnt_llm_text_passes_through():
    """Text another processor marked skip_tts, such as an IVR tag, is pushed on as it is."""
    tag = _skip_tts(TextFrame("<dtmf>1</dtmf>"))
    down, _ = await run_test(MockHttpTTSService(), frames_to_send=[tag])

    assert [f for f in down if isinstance(f, TextFrame)] == [tag]


@pytest.mark.asyncio
async def test_skip_tts_response_reaches_the_context_once():
    """The context gets the response once, as the sentences it was cut into."""
    context = LLMContext()
    pipeline = Pipeline([MockHttpTTSService(), LLMAssistantAggregator(context)])
    await run_test(pipeline, frames_to_send=_skip_tts_response("Hello there. How", " are you?"))

    assert context.messages == [{"role": "assistant", "content": "Hello there. How are you?"}]


def _index(frames: Sequence[Frame], predicate) -> int:
    return next(i for i, f in enumerate(frames) if predicate(f))


@pytest.mark.asyncio
async def test_skip_tts_response_comes_out_after_the_audio_still_playing():
    """A reply that isn't spoken waits for earlier speech, then its frames come out in order."""
    down, _ = await run_test(
        MockWebSocketTTSService(),
        frames_to_send=[TTSSpeakFrame("One moment."), *_skip_tts_response("Hello there.")],
    )

    audio = _index(down, lambda f: isinstance(f, TTSAudioRawFrame))
    start = _index(down, lambda f: isinstance(f, LLMFullResponseStartFrame))
    sentence = _index(down, lambda f: isinstance(f, AggregatedTextFrame) and f.skip_tts)
    end = _index(down, lambda f: isinstance(f, LLMFullResponseEndFrame))
    assert audio < start < sentence < end


@pytest.mark.asyncio
async def test_skip_tts_response_after_speech_reaches_the_context_once():
    """The context gets a reply that isn't spoken once, even while earlier speech plays."""
    context = LLMContext()
    pipeline = Pipeline([MockWebSocketTTSService(), LLMAssistantAggregator(context)])
    await run_test(
        pipeline,
        frames_to_send=[
            TTSSpeakFrame("One moment.", append_to_context=False),
            *_skip_tts_response("Hello there. How", " are you?"),
        ],
    )

    assert context.messages == [{"role": "assistant", "content": "Hello there. How are you?"}]


# ---------------------------------------------------------------------------
# Tests: raw_text propagation through WordCompletionTracker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_raw_text_propagated_to_tts_text_frames():
    """raw_text on AggregatedTextFrame is split across TTSTextFrames by the tracker.

    The frame carries raw_text="<card>4111 1111</card>" while the TTS-prepared
    text is "4111 1111". The WordCompletionTracker advances a cursor through the
    raw text in step with incoming word tokens, so each TTSTextFrame receives the
    exact raw span it represents.

    Expected (trailing whitespace stripped because includes_inter_frame_spaces=False):
        TTSTextFrame("4111").raw_text == "<card>4111"
        TTSTextFrame("1111").raw_text == "1111</card>"
    """
    tts = _MockWordTimestampHttpTTSService()
    frames_received = await run_test(
        tts,
        frames_to_send=[
            AggregatedTextFrame("4111 1111", TextType.SENTENCE, raw_text="<card>4111 1111</card>")
        ],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert [f.text for f in word_frames] == ["4111", "1111"]
    # get_raw_consumed() strips trailing whitespace when includes_inter_frame_spaces=False
    assert word_frames[0].raw_text == "<card>4111"
    assert word_frames[1].raw_text == "1111</card>"


# ---------------------------------------------------------------------------
# Tests: overflow — TTS word spanning two AggregatedTextFrame boundaries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_overflow_word_spanning_two_aggregated_frames():
    """A single TTS token straddling two same-turn sentence slots produces two frames.

    Setup (one LLM turn, so both sentences share the turn's context ID under
    reuse_context_id_within_turn):
        Frame 1: AggregatedTextFrame("abc", SENTENCE)
        Frame 2: AggregatedTextFrame("def", SENTENCE)

    The TTS for frame 1 returns the single token "abcdef", which overshoots frame 1
    by three characters. The overflow is sliced and routed to frame 2's slot (the
    next incomplete slot of the same context):
        TTSTextFrame("abc")  — frame 1's portion
        TTSTextFrame("def")  — overflow attributed to frame 2

    Frame 2 receives no word-timestamp events because the overflow already consumed
    its expected text. A single word-timestamp token only ever spans slots within one
    context — separate contexts are independent syntheses — so both frames carry the
    same context ID.
    """
    tts = _MockPerCallWordTimestampHttpTTSService(
        word_times_per_call=[
            [("abcdef", 0.0)],  # frame 1: single token spanning both frames
            [],  # frame 2: no word timestamps (overflow already covered it)
        ]
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("abc", TextType.SENTENCE),
            AggregatedTextFrame("def", TextType.SENTENCE),
            LLMFullResponseEndFrame(),
        ],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert [f.text for f in word_frames] == ["abc", "def"], (
        f"Expected ['abc', 'def'] but got {[f.text for f in word_frames]}"
    )
    assert word_frames[0].context_id == word_frames[1].context_id, (
        "Overflow within a turn stays in the same context"
    )


# ---------------------------------------------------------------------------
# Per-call word-timestamp mock for WebSocket path (for force-complete tests)
# ---------------------------------------------------------------------------


class _MockPerCallWordTimestampWSTTSService(TTSService):
    """WebSocket-style TTS where each run_tts() call consumes its own word-time list.

    Mirrors _MockPerCallWordTimestampHttpTTSService but uses the async audio-context
    delivery pattern so it exercises _handle_audio_context (the WebSocket path).
    An empty inner list means no word-timestamp events are emitted for that call.
    """

    def __init__(
        self,
        word_times_per_call: list[list[tuple[str, float]]],
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._word_times_queue = list(word_times_per_call)

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        word_times = self._word_times_queue.pop(0) if self._word_times_queue else []

        async def _deliver():
            await asyncio.sleep(0.01)
            if word_times:
                await self.add_word_timestamps(word_times, context_id=context_id)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(_deliver(), name=f"mock_ws_per_call_deliver_{context_id}")
        if False:
            yield


class _MockTokenStreamingWSTTSService(TTSService):
    """WebSocket-style TOKEN-streaming TTS: one run_tts() call per token, all sharing
    one audio context (mirrors ``_reuse_context_id_within_turn``).

    Each call delivers its own word-timestamp event into the shared context but never
    closes it — the context is only closed when flush_audio() is called, mirroring a
    real provider's "continue: false" semantics, triggered by
    TTSService.on_turn_context_completed() at end of turn.
    """

    def __init__(self, word_times_per_call: list[list[tuple[str, float]]], **kwargs):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._word_times_queue = list(word_times_per_call)

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        word_times = self._word_times_queue.pop(0) if self._word_times_queue else []

        async def _deliver():
            await asyncio.sleep(0.01)
            if word_times:
                await self.add_word_timestamps(word_times, context_id=context_id)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )

        self.create_task(_deliver(), name=f"mock_token_deliver_{context_id}")
        if False:
            yield

    async def flush_audio(self, context_id: str | None = None):
        ctx = context_id or self.get_active_audio_context_id()
        if not ctx or not self.audio_context_available(ctx):
            return

        async def _close():
            await asyncio.sleep(0.02)
            await self.append_to_audio_context(ctx, TTSStoppedFrame(context_id=ctx))
            await self.remove_audio_context(ctx)

        self.create_task(_close(), name=f"mock_token_close_{ctx}")


class _MockTokenStreamingPushTextWSTTSService(TTSService):
    """WebSocket-style TOKEN-streaming TTS with no word-timestamp support (e.g.
    DeepgramFluxTTSService): one run_tts() call per token, all sharing one audio
    context, push_text_frames=True.

    Mirrors _MockTokenStreamingWSTTSService but run_tts() never calls
    add_word_timestamps — audio just appears asynchronously, exercising the
    push_text_frames=True + TOKEN-streaming combination where the sequencer has
    no per-word signal and must complete each promoted sentence immediately.
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_text_frames=True,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        async def _deliver():
            await asyncio.sleep(0.01)
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )

        self.create_task(_deliver(), name=f"mock_token_push_text_deliver_{context_id}")
        if False:
            yield

    async def flush_audio(self, context_id: str | None = None):
        ctx = context_id or self.get_active_audio_context_id()
        if not ctx or not self.audio_context_available(ctx):
            return

        async def _close():
            await asyncio.sleep(0.02)
            await self.append_to_audio_context(ctx, TTSStoppedFrame(context_id=ctx))
            await self.remove_audio_context(ctx)

        self.create_task(_close(), name=f"mock_token_push_text_close_{ctx}")


# ---------------------------------------------------------------------------
# Tests: _force_complete_spoken_slots — TTSTextFrame emission for dropped timestamps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_http_force_complete_partial_timestamps_emits_remaining_text():
    """_force_complete_spoken_slots emits a TTSTextFrame for the unspoken word suffix.

    Only the first token ("hello") is delivered as a word-timestamp event; "world"
    is never sent.  When the audio context ends _force_complete_spoken_slots fires,
    reads get_remaining_text() from the tracker, and emits TTSTextFrame("world").

    Expected TTSTextFrames in order: ["hello", "world"].
    """
    tts = _MockWordTimestampHttpTTSService(word_times=[("hello", 0.0)])
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert [f.text for f in word_frames] == ["hello", "world"], (
        f"Expected ['hello', 'world'] but got {[f.text for f in word_frames]}"
    )


@pytest.mark.asyncio
async def test_http_force_complete_no_timestamps_emits_full_text():
    """_force_complete_spoken_slots emits the full text when no word timestamps arrive.

    No word-timestamp events are sent for "hello world".  The slot remains incomplete
    when the audio context ends; force-complete reads the full remaining text from the
    tracker and emits TTSTextFrame("hello world").
    """
    tts = _MockPerCallWordTimestampHttpTTSService(word_times_per_call=[[]])
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert len(word_frames) == 1, (
        f"Expected exactly 1 TTSTextFrame, got {len(word_frames)}: {[f.text for f in word_frames]}"
    )
    assert word_frames[0].text == "hello world", (
        f"Expected TTSTextFrame('hello world'), got {word_frames[0].text!r}"
    )


@pytest.mark.asyncio
async def test_http_force_complete_raw_text_propagated():
    """force-complete carries the correct raw_text span on the emitted TTSTextFrame.

    AggregatedTextFrame carries raw_text="<card>4111 1111</card>".  Only "4111" arrives
    as a word-timestamp; "1111" is force-completed.

    Expected:
        TTSTextFrame("4111").raw_text == "<card>4111"    — from normal word path
        TTSTextFrame("1111").raw_text == "1111</card>"   — from force-complete path
    """
    tts = _MockPerCallWordTimestampHttpTTSService(word_times_per_call=[[("4111", 0.0)]])
    frames_received = await run_test(
        tts,
        frames_to_send=[
            AggregatedTextFrame("4111 1111", TextType.SENTENCE, raw_text="<card>4111 1111</card>")
        ],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert [f.text for f in word_frames] == ["4111", "1111"], (
        f"Expected ['4111', '1111'] but got {[f.text for f in word_frames]}"
    )
    assert word_frames[0].raw_text == "<card>4111", (
        f"Expected raw_text '<card>4111' on first frame, got {word_frames[0].raw_text!r}"
    )
    assert word_frames[1].raw_text == "1111</card>", (
        f"Expected raw_text '1111</card>' on force-complete frame, got {word_frames[1].raw_text!r}"
    )


@pytest.mark.asyncio
async def test_ws_force_complete_partial_timestamps_emits_remaining_text():
    """WebSocket path: _force_complete_spoken_slots emits TTSTextFrame for dropped token.

    Mirrors test_http_force_complete_partial_timestamps_emits_remaining_text on the
    async audio delivery path to confirm force-complete fires correctly from
    _handle_audio_context when TTSStoppedFrame arrives before all word timestamps.
    """
    tts = _MockWordTimestampWSTTSService(word_times=[("hello", 0.0)])
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert [f.text for f in word_frames] == ["hello", "world"], (
        f"Expected ['hello', 'world'] but got {[f.text for f in word_frames]}"
    )


@pytest.mark.asyncio
async def test_ws_force_complete_no_timestamps_emits_full_text():
    """WebSocket path: full text emitted as single TTSTextFrame when no timestamps arrive."""
    tts = _MockPerCallWordTimestampWSTTSService(word_times_per_call=[[]])
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert len(word_frames) == 1, (
        f"Expected exactly 1 TTSTextFrame, got {len(word_frames)}: {[f.text for f in word_frames]}"
    )
    assert word_frames[0].text == "hello world", (
        f"Expected TTSTextFrame('hello world'), got {word_frames[0].text!r}"
    )


@pytest.mark.asyncio
async def test_push_aggregation_pts_after_last_word():
    """LLMAssistantPushAggregationFrame must carry PTS > last TTSTextFrame PTS.

    Without a PTS the aggregation frame routes through the transport's audio
    (sync) queue while word-level TTSTextFrames go through the clock queue, so
    it can overtake the last words and leave the trailing text orphaned in the
    aggregator buffer (issue #4264).
    """
    word_times = [("hello", 0.0), ("world", 0.2)]
    tts = _MockWordTimestampHttpTTSService(word_times=word_times)
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=True)],
    )
    down = frames_received[0]
    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    push_frames = [f for f in down if isinstance(f, LLMAssistantPushAggregationFrame)]

    assert len(push_frames) == 1, (
        f"Expected exactly one LLMAssistantPushAggregationFrame, got {len(push_frames)}"
    )
    assert text_frames, "Expected TTSTextFrames to be emitted"

    last_word_pts = max(f.pts for f in text_frames)
    assert push_frames[0].pts is not None and push_frames[0].pts > last_word_pts, (
        f"LLMAssistantPushAggregationFrame.pts ({push_frames[0].pts}) must exceed "
        f"the last TTSTextFrame PTS ({last_word_pts}) so it can't overtake it in the "
        f"transport's clock queue"
    )


@pytest.mark.asyncio
async def test_push_aggregation_no_pts_without_word_timestamps():
    """Aggregation frame stays unstamped when no word timestamps were emitted.

    Without word frames, both the aggregation frame and any other downstream
    frames travel through the transport's sync queue in order, so adding a PTS
    would needlessly route it through the clock queue.
    """
    tts = MockHttpTTSService()
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=True)],
    )
    push_frames = [f for f in frames_received[0] if isinstance(f, LLMAssistantPushAggregationFrame)]
    assert len(push_frames) == 1
    assert push_frames[0].pts is None or push_frames[0].pts == 0


@pytest.mark.asyncio
async def test_no_deadlock_on_interrupt_before_audio_simple():
    """Interrupting before any TTS audio arrives must not deadlock.

    This simpler scenario (no UninterruptibleFrame in the queue at interrupt
    time) is handled by _start_interruption() in the base class: it cancels and
    recreates the process task, resetting __should_block_frames to False.

    Timeline:
    1. LLM response → text sent to TTS.
    2. LLMFullResponseEndFrame → pause_processing_frames() called.
    3. (No audio from TTS yet; BotStoppedSpeakingFrame never sent.)
    4. InterruptionFrame → _start_interruption() cancels + recreates process
       task → __should_block_frames=False.
    5. FooFrame must arrive downstream within the timeout.
    """
    tts = MockWebSocketPauseTTSServiceNoAudio()

    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello."),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.1),  # window: after pause set, before audio
        InterruptionFrame(),
        SleepFrame(sleep=0.1),
        FooFrame(label="after_interrupt"),
    ]

    frames_received = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=3.0,
    )

    down = frames_received[0]
    foo_frames = [f for f in down if isinstance(f, FooFrame)]
    assert any(f.label == "after_interrupt" for f in foo_frames), (
        "FooFrame after interruption was not received — possible deadlock"
    )


@pytest.mark.asyncio
async def test_no_deadlock_on_interrupt_before_audio_with_uninterruptible():
    """Interrupting during pause with an UninterruptibleFrame queued must not deadlock.

    This is the harder scenario that requires the fix in _handle_interruption().

    Without the fix the pipeline deadlocks permanently:
      - pause_processing_frames() blocks __should_block_frames=True.
      - The process task dequeues UninterruptibleMarkerFrame and blocks at
        __process_event.wait().
      - InterruptionFrame arrives → _start_interruption() sees the
        UninterruptibleFrame and takes the reset-queue-only path, leaving
        __should_block_frames=True and the process task blocked.
      - BotStoppedSpeakingFrame is never sent (no audio played).
      - resume_processing_frames() is never called → deadlock.

    With the fix (_release_frames_if_audio_contexts_ended() inside _handle_interruption()),
    the event is set and the process task unblocks, allowing subsequent frames
    (FooFrame, EndFrame) to be processed.

    Timeline:
    1. LLM response → text sent to TTS.
    2. LLMFullResponseEndFrame → pause_processing_frames().
    3. UninterruptibleMarkerFrame enters process queue.
    4. Process task picks up UninterruptibleMarkerFrame, blocks at wait().
    5. InterruptionFrame → _start_interruption() keeps the task running
       (uninterruptible) but WITHOUT the fix __should_block_frames stays True.
    6. With the fix: _handle_interruption() calls _release_frames_if_audio_contexts_ended()
       → __process_event.set() → process task unblocked.
    7. FooFrame arrives downstream.
    """
    tts = MockWebSocketPauseTTSServiceNoAudio()

    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello."),
        LLMFullResponseEndFrame(),
        # Queue right after: process task will pick this up after setting pause,
        # then block at __process_event.wait() because __should_block_frames=True.
        UninterruptibleMarkerFrame(label="uninterruptible"),
        SleepFrame(sleep=0.1),  # let process task dequeue and block on the frame
        InterruptionFrame(),
        SleepFrame(sleep=0.1),  # let interruption handling complete
        FooFrame(label="after_interrupt"),
    ]

    frames_received = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=3.0,
    )

    down = frames_received[0]
    foo_frames = [f for f in down if isinstance(f, FooFrame)]
    assert any(f.label == "after_interrupt" for f in foo_frames), (
        "FooFrame after interruption was not received — pipeline deadlocked "
        "(missing _release_frames_if_audio_contexts_ended() in _handle_interruption)"
    )


@pytest.mark.asyncio
async def test_no_deadlock_on_zero_audio_context_completion():
    """A context that completes (TTSStoppedFrame) having produced zero
    TTSAudioRawFrames must not deadlock the pipeline.

    Timeline:
    1. LLM response -> text sent to TTS.
    2. LLMFullResponseEndFrame -> pause_processing_frames() called, the context
       still being open and able to produce audio.
    3. Provider reports the context finished with no audio (TTSStoppedFrame,
       zero TTSAudioRawFrame). on_audio_context_completed() is a no-op here,
       matching ElevenLabsTTSService's actual override.
    4. No BotStartedSpeakingFrame/BotStoppedSpeakingFrame ever arrives — in
       production the output transport only sends them once TTS audio was
       actually received, and this test models that absence directly by never
       sending either.
    5. The context completing with no audio resumes frame processing, so
       FooFrame must arrive downstream.
    """
    tts = MockWebSocketPauseTTSServiceZeroAudioCompletion()

    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello."),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.1),  # let the zero-audio completion play out
        FooFrame(label="after_completion"),
    ]

    frames_received = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=3.0,
    )

    down = frames_received[0]
    foo_frames = [f for f in down if isinstance(f, FooFrame)]
    assert any(f.label == "after_completion" for f in foo_frames), (
        "FooFrame after zero-audio context completion was not received — "
        "pipeline deadlocked (missing resume-on-zero-audio guard)"
    )


async def _strip_everything(text: str, text_type: str) -> str:
    """Text transform that strips all text, like one removing leaked reasoning tokens."""
    return ""


class _StripEverythingFilter(BaseTextFilter):
    """Deprecated text filter equivalent of :func:`_strip_everything`."""

    async def filter(self, text: str) -> str:
        return ""


@pytest.mark.asyncio
async def test_transform_stripped_text_does_not_pause_frame_processing():
    """A text transform that strips the whole utterance must not pause frame processing.

    No audio context is opened for the stripped text, so nothing holds the
    frames that follow it.
    """
    tts = MockWebSocketPauseTTSServiceNoAudio(text_transforms=[("*", _strip_everything)])
    await _assert_stripped_text_does_not_pause(tts)


@pytest.mark.asyncio
async def test_filter_stripped_text_does_not_pause_frame_processing():
    """The deprecated text filters strip text the same way, with a warning."""
    with pytest.warns(DeprecationWarning, match="text_filters"):
        tts = MockWebSocketPauseTTSServiceNoAudio(text_filters=[_StripEverythingFilter()])
    await _assert_stripped_text_does_not_pause(tts)


async def _assert_stripped_text_does_not_pause(tts: TTSService):
    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Leaked reasoning tokens."),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.1),
        FooFrame(label="after_stripped_response"),
    ]

    frames_received = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=3.0,
    )

    down = frames_received[0]
    foo_frames = [f for f in down if isinstance(f, FooFrame)]
    assert any(f.label == "after_stripped_response" for f in foo_frames), (
        "FooFrame was not received — frame processing paused on filter-stripped text"
    )


class _RecordingHttpTTSService(MockHttpTTSService):
    """MockHttpTTSService that records the text it's asked to synthesize."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.spoken: list[str] = []

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        self.spoken.append(text)
        async for frame in super().run_tts(text, context_id):
            yield frame


@pytest.mark.asyncio
async def test_filter_state_does_not_carry_into_next_reply():
    """A code block left open by one reply must not mute the next reply."""
    with pytest.warns(DeprecationWarning, match="text_filters"):
        tts = _RecordingHttpTTSService(
            text_filters=[MarkdownTextFilter(MarkdownTextFilter.InputParams(filter_code=True))]
        )

    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="In Markdown, type ``` to start a code block."),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.1),
        LLMFullResponseStartFrame(),
        TextFrame(text="How else can I help?"),
        LLMFullResponseEndFrame(),
    ]

    await asyncio.wait_for(run_test(tts, frames_to_send=frames_to_send), timeout=3.0)

    assert any("How else can I help?" in text for text in tts.spoken), tts.spoken


@pytest.mark.asyncio
async def test_no_error_on_long_streaming_turn():
    """A long streaming turn whose audio is still playing reports no error.

    Timeline:
    1. LLM response -> text sent to TTS.
    2. BotStartedSpeakingFrame arrives *before* LLMFullResponseEndFrame —
       streaming TTS starts playback while the LLM is still generating, and
       the output transport only sends this frame once per turn.
    3. LLMFullResponseEndFrame -> frames wait for this turn's audio context
       to end.
    4. Time passes with no BotStoppedSpeakingFrame yet — nothing must push an
       ErrorFrame; playback is still legitimately in progress.
    5. BotStoppedSpeakingFrame finally arrives (playback finished); FooFrame
       must arrive afterward.
    """
    tts = MockWebSocketPauseTTSServiceLongPlayback()

    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello, this is a long multi-sentence response."),
        # Let LLMFullResponseStartFrame/TextFrame (ControlFrame/DataFrame,
        # handled by the process task) actually finish processing before
        # BotStartedSpeakingFrame arrives. BotStartedSpeakingFrame is a
        # SystemFrame handled inline by the input task, so it would otherwise
        # jump ahead of same-queued-but-not-yet-processed non-system frames
        # — an ordering quirk of the test harness sending everything nearly
        # simultaneously, not a real possibility in production, where
        # processing a plain LLMFullResponseStartFrame/TextFrame takes far
        # less time than a network round trip to start audio playback.
        SleepFrame(sleep=0.05),
        BotStartedSpeakingFrame(),
        SleepFrame(sleep=0.05),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.3),  # playback still in progress
        BotStoppedSpeakingFrame(),
        FooFrame(label="after_stop"),
    ]

    frames_received = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=3.0,
    )

    down, up = frames_received
    error_frames = [f for f in up if isinstance(f, ErrorFrame)]
    assert not error_frames, f"Spurious ErrorFrame(s) during in-progress playback: {error_frames}"

    foo_frames = [f for f in down if isinstance(f, FooFrame)]
    assert any(f.label == "after_stop" for f in foo_frames), (
        "FooFrame after BotStoppedSpeakingFrame was not received — "
        "pipeline never resumed after the pause"
    )


# ---------------------------------------------------------------------------
# Serialization queue interruption tests
# ---------------------------------------------------------------------------


class MockBlockingWebSocketTTSService(TTSService):
    """WebSocket TTS that creates an audio context but never delivers audio.

    The audio context consumer blocks indefinitely on the per-context queue,
    allowing subsequent frames to accumulate in the serialization queue.
    pause_frame_processing=False so frames after TTSSpeakFrame enter the
    serialization queue directly rather than stalling in the FrameProcessor.
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if False:
            yield


@pytest.mark.asyncio
async def test_serialization_queue_drops_regular_frames_on_interruption():
    """Regular frames in the serialization queue are dropped on interruption.

    While the audio context consumer is blocked (no audio delivered), a FooFrame
    enters the serialization queue. When InterruptionFrame arrives, the queue is
    reset and the FooFrame must not appear downstream.
    """
    tts = MockBlockingWebSocketTTSService()

    frames_to_send = [
        TTSSpeakFrame(text="hello", append_to_context=False),
        SleepFrame(sleep=0.05),  # let audio context task start blocking
        FooFrame(label="will_be_dropped"),
        SleepFrame(sleep=0.05),  # let FooFrame enter the serialization queue
        InterruptionFrame(),
        SleepFrame(sleep=0.1),  # let interruption handling complete
    ]

    frames_received = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=5.0,
    )

    down = frames_received[0]
    foo_frames = [f for f in down if isinstance(f, FooFrame)]
    assert len(foo_frames) == 0, (
        f"FooFrame should be dropped on interruption, but {len(foo_frames)} arrived downstream"
    )


@pytest.mark.asyncio
async def test_serialization_queue_preserves_uninterruptible_frames_on_interruption():
    """Uninterruptible frames in the serialization queue survive interruption.

    While the audio context consumer is blocked, both a regular FooFrame and an
    UninterruptibleMarkerFrame enter the serialization queue. When InterruptionFrame
    arrives, reset() drops FooFrame but keeps UninterruptibleMarkerFrame, which
    the new audio context task then pushes downstream.
    """
    tts = MockBlockingWebSocketTTSService()

    frames_to_send = [
        TTSSpeakFrame(text="hello", append_to_context=False),
        SleepFrame(sleep=0.05),  # let audio context task start blocking
        FooFrame(label="will_be_dropped"),
        UninterruptibleMarkerFrame(label="must_survive"),
        SleepFrame(sleep=0.05),  # let frames enter the serialization queue
        InterruptionFrame(),
        SleepFrame(sleep=0.1),  # let interruption handling and new task run
    ]

    frames_received = await asyncio.wait_for(
        run_test(tts, frames_to_send=frames_to_send),
        timeout=5.0,
    )

    down = frames_received[0]

    foo_frames = [f for f in down if isinstance(f, FooFrame)]
    assert len(foo_frames) == 0, (
        f"FooFrame should be dropped on interruption, but {len(foo_frames)} arrived downstream"
    )

    uninterruptible_frames = [f for f in down if isinstance(f, UninterruptibleMarkerFrame)]
    assert len(uninterruptible_frames) == 1, (
        f"UninterruptibleMarkerFrame must survive interruption, "
        f"but {len(uninterruptible_frames)} arrived downstream"
    )
    assert uninterruptible_frames[0].label == "must_survive"


# ---------------------------------------------------------------------------
# CJK (ElevenLabs-style) includes_inter_frame_spaces propagation tests
# ---------------------------------------------------------------------------


class _MockCJKHttpTTSService(TTSService):
    """HTTP-style TTS that emits word timestamps with includes_inter_frame_spaces=True.

    Models the ElevenLabs CJK path: each run_tts() call consumes a pre-set
    list of (word, timestamp) pairs and forwards them with
    includes_inter_frame_spaces=True, as ElevenLabsTTSService does for ja/zh.
    """

    def __init__(
        self,
        word_times_per_call: list[list[tuple[str, float]]],
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            push_text_frames=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._word_times_queue = list(word_times_per_call)

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        word_times = self._word_times_queue.pop(0) if self._word_times_queue else []
        if word_times:
            await self.add_word_timestamps(
                word_times,
                context_id=context_id,
                includes_inter_frame_spaces=True,
            )
        yield TTSAudioRawFrame(
            audio=_FAKE_AUDIO,
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            context_id=context_id,
        )


@pytest.mark.asyncio
async def test_cjk_includes_inter_frame_spaces_propagated_to_tts_text_frames():
    """TTSTextFrames for CJK word tokens must carry includes_inter_frame_spaces=True.

    When includes_inter_frame_spaces=True is passed to add_word_timestamps (as
    ElevenLabsTTSService does for Japanese/Chinese), every TTSTextFrame produced
    for those tokens must have includes_inter_frame_spaces=True so the context
    aggregator does not inject extra spaces between them.

    Regression: register_spoken() was called without includes_inter_frame_spaces,
    so the slot's flag was False.  process_word() uses the slot's flag when an
    active slot exists, ignoring the per-call value — emitting frames with
    includes_inter_frame_spaces=False and causing spurious spaces in CJK output.
    """
    word_times = [("どんなことでも気", 0.0), ("軽に話しかけてくださいね。", 0.2)]
    tts = _MockCJKHttpTTSService(word_times_per_call=[word_times])
    frames_received = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(
                text="どんなことでも気軽に話しかけてくださいね。", append_to_context=False
            )
        ],
    )
    tts_text_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    assert len(tts_text_frames) == 2, f"Expected 2 TTSTextFrames, got {len(tts_text_frames)}"
    for f in tts_text_frames:
        assert f.includes_inter_frame_spaces, (
            f"TTSTextFrame({f.text!r}) must have includes_inter_frame_spaces=True "
            "for CJK; context assembler will inject spurious spaces otherwise"
        )


class _MockCJKWSTTSService(TTSService):
    """WebSocket-style TTS that emits word timestamps with includes_inter_frame_spaces=True.

    Like _MockCJKHttpTTSService but uses async audio-context delivery so each
    context's background task completes cleanly before EndFrame closes the
    pipeline, avoiding race conditions in multi-sentence tests.
    """

    def __init__(
        self,
        word_times_per_call: list[list[tuple[str, float]]],
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._word_times_queue = list(word_times_per_call)

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        word_times = self._word_times_queue.pop(0) if self._word_times_queue else []

        async def _deliver():
            await asyncio.sleep(0.01)
            if word_times:
                await self.add_word_timestamps(
                    word_times,
                    context_id=context_id,
                    includes_inter_frame_spaces=True,
                )
            await self.append_to_audio_context(
                context_id,
                TTSAudioRawFrame(
                    audio=_FAKE_AUDIO,
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    context_id=context_id,
                ),
            )
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)

        self.create_task(_deliver(), name=f"mock_cjk_ws_deliver_{context_id}")
        if False:
            yield


@pytest.mark.asyncio
async def test_cjk_two_sentences_no_extra_spaces_in_assembled_context():
    """Two Japanese TTS sentences assembled into context must not include extra spaces.

    Reproduces the observed bug where CJK output looked like:
        'こんにちは...です。 どんなことでも気 軽に...'
    with both an inter-sentence space and an intra-sentence space.

    Both spurious spaces come from includes_inter_frame_spaces not propagating
    from add_word_timestamps through to the emitted TTSTextFrames.  The fix
    in the add_word_timestamps → _add_word_timestamps → process_word path is
    bypassed because process_word prefers the slot's own flag (set by
    register_spoken, which did not receive includes_inter_frame_spaces).

    Expected assembled context (no spaces anywhere):
        'こんにちは、私はあなたのお手伝いをするAIアシスタントです。'
        'どんなことでも気軽に話しかけてくださいね。'
    """
    tts = _MockCJKWSTTSService(
        word_times_per_call=[
            [
                ("こんにちは、私はあなたのお手伝いをする", 0.0),
                ("AIアシスタントです。", 0.5),
            ],
            [
                ("どんなことでも気", 0.0),
                ("軽に話しかけてくださいね。", 0.3),
            ],
        ]
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(
                text="こんにちは、私はあなたのお手伝いをするAIアシスタントです。",
                append_to_context=False,
            ),
            SleepFrame(sleep=0.05),
            TTSSpeakFrame(
                text="どんなことでも気軽に話しかけてくださいね。",
                append_to_context=False,
            ),
            SleepFrame(sleep=0.05),
        ],
    )
    tts_text_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]

    parts = [
        TextPartForConcatenation(
            f.text,
            includes_inter_part_spaces=f.includes_inter_frame_spaces,
        )
        for f in tts_text_frames
    ]
    assembled = concatenate_aggregated_text(parts)

    expected = (
        "こんにちは、私はあなたのお手伝いをするAIアシスタントです。"
        "どんなことでも気軽に話しかけてくださいね。"
    )
    assert assembled == expected, (
        f"Assembled context must not contain extra spaces.\n"
        f"  Expected: {expected!r}\n"
        f"  Got:      {assembled!r}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("append_to_context", [True, False])
@pytest.mark.parametrize(
    "service_factory",
    [MockHttpTTSService, MockSelfStartHttpTTSService],
    ids=["base_class_start_frame", "self_yielded_start_frame"],
)
async def test_tts_started_carries_append_to_context(service_factory, append_to_context):
    """TTSStartedFrame must carry the utterance's append_to_context.

    The assistant aggregator reads TTSStartedFrame.append_to_context to decide whether
    to open an assistant turn for TTSSpeakFrame utterances. This must hold whether the
    base class emits the TTSStartedFrame (push_start_frame=True) or the service yields
    its own (push_start_frame=False), since both are stamped centrally from the TTS
    context in _handle_audio_context.
    """
    tts = service_factory()
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=append_to_context)],
    )
    started = [f for f in frames_received[0] if isinstance(f, TTSStartedFrame)]
    assert len(started) == 1, f"Expected exactly one TTSStartedFrame, got {len(started)}"
    assert started[0].append_to_context is append_to_context


@pytest.mark.asyncio
async def test_token_mode_progress_and_context_across_whole_sentence():
    """TextAggregationMode.TOKEN must track the whole sentence for progress and context.

    Two regressions this guards:

    1. Progress: every streamed token used to register its own single-token
       WordCompletionTracker, so AggregatedTextProgressFrame reported a degenerate
       one-word accumulated_text. The sequencer now groups tokens back into a
       sentence, so progress grows across the whole sentence, and a single
       ``TextType.SENTENCE`` frame (``will_be_spoken=True``) is emitted as
       the anchor the progress frames' ``segment_id`` references.

    2. Context: the per-word TTSTextFrames were stamped
       ``includes_inter_frame_spaces=True`` (inherited from the LLM token flag),
       so the assistant context assembled with no spaces ("Hithere."). They must
       carry False so the context aggregator re-inserts spaces ("Hi there.").

    Two tokens ("Hi", " there.") are streamed individually — each gets its own
    run_tts() call and word-timestamp event — but are tracked as one sentence.
    """
    tts = _MockTokenStreamingWSTTSService(
        word_times_per_call=[[("Hi", 0.0)], [("there.", 0.2)]],
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )
    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hi"),
        TextFrame(text=" there."),
        LLMFullResponseEndFrame(),
    ]
    frames_received = await run_test(tts, frames_to_send=frames_to_send)
    down = frames_received[0]

    # --- Progress across the whole sentence, one shared segment ---
    progress_frames = [f for f in down if isinstance(f, AggregatedTextProgressFrame)]
    assert len(progress_frames) == 2, (
        f"Expected 2 AggregatedTextProgressFrame, got {len(progress_frames)}"
    )
    segment_ids = {f.segment_id for f in progress_frames}
    assert len(segment_ids) == 1, (
        f"Expected both progress frames to share one segment_id, got {segment_ids}"
    )
    assert progress_frames[0].accumulated_text == "Hi"
    assert progress_frames[0].remaining_text == " there."
    assert progress_frames[1].accumulated_text == "Hi there."
    assert progress_frames[1].remaining_text == ""

    # --- The anchor: one SENTENCE AggregatedTextFrame, will_be_spoken, matching id ---
    sentence_frames = [
        f for f in down if type(f) is AggregatedTextFrame and f.text_type == TextType.SENTENCE
    ]
    assert len(sentence_frames) == 1, (
        f"Expected 1 SENTENCE AggregatedTextFrame anchor, got {len(sentence_frames)}"
    )
    assert sentence_frames[0].text == "Hi there."
    assert sentence_frames[0].will_be_spoken
    assert sentence_frames[0].id == next(iter(segment_ids))

    # --- Assistant context assembled from the word frames keeps correct spacing ---
    context_frames = [f for f in down if isinstance(f, TTSTextFrame) and f.append_to_context]
    parts = [
        TextPartForConcatenation(f.text, includes_inter_part_spaces=f.includes_inter_frame_spaces)
        for f in context_frames
    ]
    assert concatenate_aggregated_text(parts) == "Hi there.", (
        f"Assistant context must keep spaces; got {concatenate_aggregated_text(parts)!r}"
    )


@pytest.mark.asyncio
async def test_token_mode_coarse_chunk_straddling_sentence_boundary():
    """A coarse TOKEN-mode chunk spanning a sentence boundary is grouped correctly.

    Token streams are not always one word per frame: an upstream can deliver a
    chunk that carries the tail of one sentence and the head of the next (here
    "Hey" then " there! I'm here."). The sequencer must slice the boundary inside
    that chunk so the first sentence anchor is the whole "Hey there!" — not a bare
    "Hey" with " there!" wrongly folded into the next sentence.
    """
    tts = _MockTokenStreamingWSTTSService(
        word_times_per_call=[
            [("Hey", 0.0)],
            [("there!", 0.2), ("I'm", 0.4), ("here.", 0.6)],
        ],
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )
    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hey"),
        TextFrame(text=" there! I'm here."),
        LLMFullResponseEndFrame(),
    ]
    frames_received = await run_test(tts, frames_to_send=frames_to_send)
    down = frames_received[0]

    # --- Two sentence anchors, sliced at the boundary inside the coarse chunk ---
    sentence_frames = [
        f for f in down if type(f) is AggregatedTextFrame and f.text_type == TextType.SENTENCE
    ]
    assert [f.text for f in sentence_frames] == ["Hey there!", " I'm here."], (
        f"Boundary must be sliced inside the chunk; got {[f.text for f in sentence_frames]}"
    )
    assert all(f.will_be_spoken for f in sentence_frames)

    # --- Progress for the first sentence grows across its whole span ---
    first_id = sentence_frames[0].id
    first_progress = [
        f for f in down if isinstance(f, AggregatedTextProgressFrame) and f.segment_id == first_id
    ]
    assert [f.accumulated_text for f in first_progress] == ["Hey", "Hey there!"], (
        f"Progress must accumulate across 'Hey there!'; got "
        f"{[f.accumulated_text for f in first_progress]}"
    )

    # --- Assistant context keeps spaces across the whole response ---
    context_frames = [f for f in down if isinstance(f, TTSTextFrame) and f.append_to_context]
    parts = [
        TextPartForConcatenation(f.text, includes_inter_part_spaces=f.includes_inter_frame_spaces)
        for f in context_frames
    ]
    assert concatenate_aggregated_text(parts) == "Hey there! I'm here.", (
        f"Assistant context must keep spaces; got {concatenate_aggregated_text(parts)!r}"
    )


@pytest.mark.asyncio
async def test_isolated_tts_speak_frame_finalizes_in_token_mode():
    """A lone TTSSpeakFrame in TOKEN mode must still emit its words.

    A TTSSpeakFrame is a self-contained sentence with no following token to confirm
    its boundary, so without an explicit finalize its pending sentence would never be
    promoted and no TTSTextFrame would be emitted.
    """
    tts = _MockTokenStreamingWSTTSService(
        word_times_per_call=[[("hello", 0.0), ("world", 0.2)]],
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    word_frames = [f for f in frames_received[0] if isinstance(f, TTSTextFrame)]
    assert [f.text for f in word_frames] == ["hello", "world"], (
        f"Expected ['hello', 'world'] but got {[f.text for f in word_frames]}"
    )


@pytest.mark.asyncio
async def test_tts_speak_frame_emits_single_anchor_in_token_mode():
    """A TTSSpeakFrame in TOKEN mode must emit exactly one will_be_spoken anchor.

    In streaming mode the sequencer regroups tokens into a sentence and emits that
    sentence as the anchor. The raw src_frame must not also be pushed, or the
    listener sees a duplicate "new segment" for the same text.
    """
    tts = _MockTokenStreamingWSTTSService(
        word_times_per_call=[[("hello", 0.0), ("world", 0.2)]],
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    anchors = [
        f
        for f in frames_received[0]
        if type(f) is AggregatedTextFrame and f.will_be_spoken and f.text == "hello world"
    ]
    assert len(anchors) == 1, f"Expected exactly one anchor, got {len(anchors)}"


@pytest.mark.asyncio
async def test_concurrent_tts_speak_frames_dont_cross_contaminate():
    """Two back-to-back TTSSpeakFrames stay in their own contexts.

    Each utterance opens its own audio context. Completing the first must not truncate
    or steal words from the second: each context's words are emitted under its own
    context ID, in order, with nothing crossing over.
    """
    tts = _MockTokenStreamingWSTTSService(
        word_times_per_call=[
            [("Comment", 0.0), ("ça", 0.2), ("va", 0.4)],
            [("Bom", 0.0), ("jour", 0.2)],
        ],
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(text="Comment ça va", append_to_context=False),
            TTSSpeakFrame(text="Bom jour", append_to_context=False),
        ],
    )
    down = frames_received[0]
    word_frames = [f for f in down if isinstance(f, TTSTextFrame)]

    # Each context emits exactly its own words, in order.
    by_context: dict[str, list[str]] = {}
    for f in word_frames:
        by_context.setdefault(f.context_id, []).append(f.text)
    grouped = list(by_context.values())
    assert grouped == [["Comment", "ça", "va"], ["Bom", "jour"]], (
        f"Words must stay grouped per context in order; got {grouped}"
    )
    # Two distinct contexts, no cross-contamination.
    assert len(by_context) == 2


@pytest.mark.asyncio
async def test_token_mode_push_text_frames_groups_into_sentences():
    """TOKEN mode + push_text_frames=True must track whole sentences, not tokens.

    Regression: a push_text_frames=True (no word-timestamp) service in TOKEN mode
    used to register one spoken slot per token and never emit a will_be_spoken
    "new segment" anchor at all (only non-streaming and tracker-based streaming went
    through sentence promotion). Two tokens are streamed individually here but must
    be tracked, anchored, and completed as one sentence.
    """
    tts = _MockTokenStreamingPushTextWSTTSService(text_aggregation_mode=TextAggregationMode.TOKEN)
    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hi"),
        TextFrame(text=" there."),
        LLMFullResponseEndFrame(),
    ]
    frames_received = await run_test(tts, frames_to_send=frames_to_send)
    down = frames_received[0]

    # --- One SENTENCE anchor for the whole response, not one per token ---
    sentence_frames = [
        f for f in down if type(f) is AggregatedTextFrame and f.text_type == TextType.SENTENCE
    ]
    assert [f.text for f in sentence_frames] == ["Hi there."], (
        f"Expected one sentence-level anchor, got {[f.text for f in sentence_frames]}"
    )
    assert sentence_frames[0].will_be_spoken
    assert not sentence_frames[0].append_to_context

    # --- One TTSTextFrame carrying the whole sentence into the context ---
    context_frames = [f for f in down if isinstance(f, TTSTextFrame) and f.append_to_context]
    assert [f.text for f in context_frames] == ["Hi there."], (
        f"Expected one whole-sentence TTSTextFrame, got {[f.text for f in context_frames]}"
    )
    assert context_frames[0].will_be_spoken


@pytest.mark.asyncio
async def test_token_mode_push_text_frames_speak_frame_emits_single_anchor():
    """A TTSSpeakFrame in TOKEN mode + push_text_frames=True emits exactly one anchor.

    Mirrors test_tts_speak_frame_emits_single_anchor_in_token_mode for the
    push_text_frames=True (no word-timestamp) path.
    """
    tts = _MockTokenStreamingPushTextWSTTSService(text_aggregation_mode=TextAggregationMode.TOKEN)
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="hello world", append_to_context=False)],
    )
    down = frames_received[0]
    anchors = [
        f
        for f in down
        if type(f) is AggregatedTextFrame and f.will_be_spoken and f.text == "hello world"
    ]
    assert len(anchors) == 1, f"Expected exactly one anchor, got {len(anchors)}"
    context_frames = [f for f in down if isinstance(f, TTSTextFrame) and f.text == "hello world"]
    assert len(context_frames) == 1, (
        f"Expected exactly one whole-utterance TTSTextFrame, got {len(context_frames)}"
    )


@pytest.mark.asyncio
async def test_token_mode_push_text_frames_concurrent_speak_frames_dont_cross_contaminate():
    """Two back-to-back TTSSpeakFrames stay in their own contexts (push_text_frames=True).

    Mirrors test_concurrent_tts_speak_frames_dont_cross_contaminate for the
    push_text_frames=True (no word-timestamp) path.
    """
    tts = _MockTokenStreamingPushTextWSTTSService(text_aggregation_mode=TextAggregationMode.TOKEN)
    frames_received = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(text="Comment ça va", append_to_context=False),
            TTSSpeakFrame(text="Bom jour", append_to_context=False),
        ],
    )
    down = frames_received[0]
    word_frames = [f for f in down if isinstance(f, TTSTextFrame)]

    by_context: dict[str, list[str]] = {}
    for f in word_frames:
        by_context.setdefault(f.context_id, []).append(f.text)
    grouped = list(by_context.values())
    assert grouped == [["Comment ça va"], ["Bom jour"]], (
        f"Each utterance must stay a single whole-sentence frame in its own context; got {grouped}"
    )
    assert len(by_context) == 2


@pytest.mark.asyncio
async def test_aggregated_anchor_pts_precedes_its_progress_per_context():
    """Each context's "new segment" anchor must sort before its own progress frames.

    On a word-timestamp service the per-word AggregatedTextProgressFrames carry a PTS
    (clock queue). The anchor AggregatedTextFrame (will_be_spoken) must be stamped with
    a PTS no later than its first progress frame, so at the transport it rides the same
    clock queue and is delivered before the progress that references its segment_id —
    even when a second context's audio is delayed behind the first.

    Regression: previously the anchor had pts=None (audio/sync queue), letting a
    later context's clock-queued progress overtake its own anchor.
    """
    tts = _MockPerCallWordTimestampWSTTSService(
        word_times_per_call=[
            [("Comment", 0.0), ("ca", 0.2), ("va", 0.4)],
            [("Bom", 0.0), ("jour", 0.2)],
        ]
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(text="Comment ca va", append_to_context=False),
            TTSSpeakFrame(text="Bom jour", append_to_context=False),
        ],
    )
    down = frames_received[0]

    anchors = [f for f in down if type(f) is AggregatedTextFrame and f.will_be_spoken]
    progress = [f for f in down if isinstance(f, AggregatedTextProgressFrame)]
    assert len(anchors) == 2, f"Expected one anchor per context, got {len(anchors)}"

    for anchor in anchors:
        # The anchor must carry a PTS so it rides the clock queue with its progress.
        assert anchor.pts is not None, f"Anchor {anchor.text!r} must have a PTS"
        seg_progress = [p for p in progress if p.segment_id == anchor.id]
        assert seg_progress, f"No progress frames found for anchor {anchor.text!r}"
        first_progress_pts = min(p.pts for p in seg_progress)
        assert anchor.pts <= first_progress_pts, (
            f"Anchor {anchor.text!r} pts {anchor.pts} must be <= its first progress pts "
            f"{first_progress_pts} so it is delivered before its own progress"
        )


@pytest.mark.asyncio
async def test_sentence_inline_tts_markup_tracks_word_by_word():
    """A synthesis tag inline in the source text must not cost the sentence its
    word-level tracking.

    Only the tagged span is unalignable — the TTS reports "1234." for it, so it can
    only be committed whole. The words around it are byte-identical on both sides
    and must still advance progress one at a time.
    """

    class _SpellTTSService(_MockPerCallWordTimestampWSTTSService):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._text_aggregator = SkipTagsAggregator(
                [("<spell>", "</spell>")], aggregation_type=TextAggregationMode.SENTENCE
            )

    tts = _SpellTTSService(
        # One run_tts call carries the whole sentence, so all of its words arrive
        # from this single word-time list.
        # Cartesia echoes the tag block as one token; the service strips it to "1234.".
        word_times_per_call=[
            [("I", 0.0), ("love", 0.2), ("to", 0.4), ("count", 0.6), ("1234.", 0.8)],
        ],
        text_aggregation_mode=TextAggregationMode.SENTENCE,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            TextFrame(text="I"),
            TextFrame(text=" love"),
            TextFrame(text=" to count <spell>"),
            TextFrame(text="1234</spell>."),
            LLMFullResponseEndFrame(),
        ],
    )
    down = frames_received[0]
    sentence = "I love to count <spell>1234</spell>."

    progress = [f for f in down if isinstance(f, AggregatedTextProgressFrame)]
    assert [f.accumulated_text for f in progress] == [
        "I",
        "I love",
        "I love to",
        "I love to count",
        sentence,
    ]

    anchors = [f for f in down if type(f) is AggregatedTextFrame and f.will_be_spoken]
    assert len(anchors) == 1
    assert anchors[0].text == sentence

    word_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in word_frames] == ["I", "love", "to", "count", "1234."]
    assert all(f.append_to_context for f in word_frames), (
        "only the tagged span is atomic, so every word reaches the context: "
        f"{[(f.text, f.append_to_context) for f in word_frames]}"
    )
    assert word_frames[-1].raw_text == "<spell>1234</spell>.", (
        "the word completing the tagged span must commit it with its tag, got "
        f"{word_frames[-1].raw_text!r}"
    )


@pytest.mark.asyncio
async def test_token_inline_tts_markup_tracks_word_by_word():
    """TOKEN-mode counterpart of test_sentence_inline_tts_markup_tracks_word_by_word.

    The sentence reaches the TTS as three separate tokens here, the tagged span
    among them, and the sequencer regroups them into one sentence before tracking
    it. The result must match SENTENCE mode: only the tagged span is committed
    whole, every other word advancing progress on its own.
    """

    class _SpellTTSService(_MockTokenStreamingWSTTSService):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._text_aggregator = SkipTagsAggregator(
                [("<spell>", "</spell>")], aggregation_type=TextAggregationMode.TOKEN
            )

    tts = _SpellTTSService(
        # One run_tts call per token, each with its own word-time list.
        # Cartesia echoes the tag block as one token; the service strips it to "1234.".
        word_times_per_call=[
            [("I", 0.0)],
            [("love", 0.2)],
            [("to", 0.4), ("count", 0.6), ("1234.", 0.8)],
        ],
        text_aggregation_mode=TextAggregationMode.TOKEN,
    )
    frames_received = await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            TextFrame(text="I"),
            TextFrame(text=" love"),
            TextFrame(text=" to count <spell>"),
            TextFrame(text="1234</spell>."),
            LLMFullResponseEndFrame(),
        ],
    )
    down = frames_received[0]
    sentence = "I love to count <spell>1234</spell>."

    progress = [f for f in down if isinstance(f, AggregatedTextProgressFrame)]
    assert [f.accumulated_text for f in progress] == [
        "I",
        "I love",
        "I love to",
        "I love to count",
        sentence,
    ]
    assert [f.remaining_text for f in progress][-1] == ""

    # The tokens are regrouped into a single sentence, so they announce one segment
    # rather than one per token.
    anchors = [f for f in down if type(f) is AggregatedTextFrame and f.will_be_spoken]
    assert len(anchors) == 1
    assert anchors[0].text == sentence
    assert all(f.segment_id == anchors[0].id for f in progress)

    word_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in word_frames] == ["I", "love", "to", "count", "1234."]
    assert all(f.append_to_context for f in word_frames), (
        "only the tagged span is atomic, so every word reaches the context: "
        f"{[(f.text, f.append_to_context) for f in word_frames]}"
    )
    assert word_frames[-1].raw_text == "<spell>1234</spell>.", (
        "the word completing the tagged span must commit it with its tag, got "
        f"{word_frames[-1].raw_text!r}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [TextAggregationMode.SENTENCE, TextAggregationMode.TOKEN])
async def test_tts_speak_frame_labels_its_text(mode):
    """The text frames pushed for a TTSSpeakFrame carry its aggregation type."""
    tts = MockHttpPushTextTTSService(text_aggregation_mode=mode)
    frames_received = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame(text="One moment, please.", append_to_context=False, text_type="status")
        ],
    )
    text_frames = [f for f in frames_received[0] if isinstance(f, AggregatedTextFrame)]

    assert text_frames
    assert {f.text_type for f in text_frames} == {"status"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [TextAggregationMode.SENTENCE, TextAggregationMode.TOKEN])
async def test_spoken_text_carries_the_id_of_its_segment(mode):
    """A TTSTextFrame names the AggregatedTextFrame it speaks."""
    tts = MockHttpPushTextTTSService(text_aggregation_mode=mode)
    frames_received = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame(text="One moment, please.", append_to_context=False)],
    )
    segment = next(f for f in frames_received[0] if type(f) is AggregatedTextFrame)
    spoken = next(f for f in frames_received[0] if isinstance(f, TTSTextFrame))

    assert spoken.segment_id == segment.id


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [TextAggregationMode.SENTENCE, TextAggregationMode.TOKEN])
async def test_bot_backchannel_frame_is_spoken_as_an_uninterruptible_backchannel(mode):
    """A BotBackchannelFrame is spoken as backchannel text, kept out of the context."""
    tts = MockHttpPushTextTTSService(text_aggregation_mode=mode)
    frames_received = await run_test(tts, frames_to_send=[BotBackchannelFrame("Mm-hmm.")])
    text_frames = [f for f in frames_received[0] if isinstance(f, AggregatedTextFrame)]

    assert text_frames
    assert {f.text_type for f in text_frames} == {TextType.BACKCHANNEL}
    assert not any(f.interruptible or f.append_to_context for f in text_frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["http", "websocket", "words", "tokens"])
async def test_uninterruptible_speech_survives_before_audio(delivery):
    """An uninterruptible request finishes synthesis across VAD and turn interruptions."""
    words = delivery in ("words", "tokens")

    class DelayedTTS(TTSService):
        def __init__(self):
            super().__init__(
                push_start_frame=True,
                push_stop_frames=True,
                push_text_frames=not words,
                sample_rate=_SAMPLE_RATE,
                text_aggregation_mode=(
                    TextAggregationMode.TOKEN
                    if delivery == "tokens"
                    else TextAggregationMode.SENTENCE
                ),
            )
            self.release = asyncio.Event()
            self.interrupted = []

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame):
                self.release.set()

        async def on_audio_context_interrupted(self, context_id):
            self.interrupted.append(context_id)

        async def run_tts(self, text, context_id):
            async def deliver():
                await self.release.wait()
                if words:
                    await self.add_word_timestamps([(text, 0.0)], context_id)
                await self.append_to_audio_context(
                    context_id,
                    TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id),
                )
                await self.append_to_audio_context(
                    context_id, TTSStoppedFrame(context_id=context_id)
                )
                await self.remove_audio_context(context_id)

            if delivery == "http":
                await self.release.wait()
                yield TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id)
            else:
                self.create_task(deliver())
                yield None

    tts = DelayedTTS()
    speech = TTSSpeakFrame("Mm-hmm.", append_to_context=False)
    speech.interruptible = False
    down, _ = await asyncio.wait_for(
        run_test(
            tts,
            frames_to_send=[
                speech,
                SleepFrame(sleep=0.05),
                VADUserStartedSpeakingFrame(),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
                TTSSpeakFrame("Next reply."),
                SleepFrame(sleep=0.1),
            ],
        ),
        timeout=5,
    )
    texts = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in texts] == ["Mm-hmm.", "Next reply."]
    assert [f.interruptible for f in texts] == [False, True]
    for frame_type in (TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame):
        assert [f.interruptible for f in down if isinstance(f, frame_type)] == [False, True]
    assert tts.interrupted == []


@pytest.mark.asyncio
async def test_queued_uninterruptible_synthesis_survives_an_interrupted_context():
    """A queued uninterruptible context survives while the preceding regular one is dropped."""

    class QueuedTTS(TTSService):
        def __init__(self):
            super().__init__(push_start_frame=True, push_text_frames=True, sample_rate=_SAMPLE_RATE)
            self.release = asyncio.Event()
            self.interrupted = []
            self.requests = {}

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame):
                self.release.set()

        async def on_audio_context_interrupted(self, context_id):
            self.interrupted.append(context_id)

        async def run_tts(self, text, context_id):
            self.requests[text] = context_id

            async def deliver():
                await self.release.wait()
                if not self.audio_context_available(context_id):
                    return
                await self.append_to_audio_context(
                    context_id,
                    TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id),
                )
                await self.append_to_audio_context(
                    context_id, TTSStoppedFrame(context_id=context_id)
                )
                await self.remove_audio_context(context_id)

            self.create_task(deliver())
            yield None

    tts = QueuedTTS()
    speech = TTSSpeakFrame("Keep this.")
    speech.interruptible = False
    down, _ = await asyncio.wait_for(
        run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("Drop this."),
                speech,
                SleepFrame(sleep=0.05),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
            ],
        ),
        timeout=5,
    )
    assert tts.interrupted == [tts.requests["Drop this."]]
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert len(audio) == 1
    assert audio[0].context_id == tts.requests["Keep this."]
    assert not audio[0].interruptible
    assert any(isinstance(f, TTSTextFrame) and f.text == "Keep this." for f in down)


@pytest.mark.asyncio
async def test_words_after_an_interruption_follow_uninterruptible_words_still_to_play():
    """Uninterruptible words outlive their synthesis, so the next words are timed after them."""
    tts = _MockPerCallWordTimestampWSTTSService(
        word_times_per_call=[[("Keep", 0.0), ("this.", 5.0)], [("Next.", 0.0)]]
    )
    speech = TTSSpeakFrame("Keep this.", append_to_context=False)
    speech.interruptible = False
    down, _ = await asyncio.wait_for(
        run_test(
            tts,
            frames_to_send=[
                speech,
                # Synthesis finishes long before "this." plays.
                SleepFrame(sleep=0.1),
                InterruptionFrame(),
                SleepFrame(sleep=0.05),
                TTSSpeakFrame("Next.", append_to_context=False),
                SleepFrame(sleep=0.1),
            ],
        ),
        timeout=5,
    )
    texts = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in texts] == ["Keep", "this.", "Next."]
    assert texts[2].pts >= texts[1].pts


class _MockActiveContextTTSService(TTSService):
    """Labels audio with the active context and never ends one (e.g. FishAudioTTSService).

    Contexts end with the stop-frame timeout, a while after their audio arrives.
    """

    def __init__(self):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            stop_frame_timeout_s=0.2,
            pause_frame_processing=True,
            sample_rate=_SAMPLE_RATE,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        active_context_id = self.get_active_audio_context_id()

        async def deliver():
            await self.append_to_audio_context(
                active_context_id,
                TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=active_context_id),
            )

        self.create_task(deliver())
        yield None


@pytest.mark.asyncio
async def test_reply_after_uninterruptible_speech_waits_for_its_context_to_end():
    """The bot stops before uninterruptible speech ends, and the reply stays interruptible."""
    speech = TTSSpeakFrame("Keep this.", append_to_context=False)
    speech.interruptible = False
    down, _ = await asyncio.wait_for(
        run_test(
            _MockActiveContextTTSService(),
            frames_to_send=[
                speech,
                SleepFrame(sleep=0.05),
                BotStartedSpeakingFrame(),
                BotStoppedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                TextFrame("Hello there."),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.4),
                BotStoppedSpeakingFrame(),
            ],
        ),
        timeout=5,
    )
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert [f.interruptible for f in audio] == [False, True]


@pytest.mark.asyncio
async def test_interruption_keeps_the_pause_while_uninterruptible_speech_is_open():
    """An interruption doesn't let the reply start before uninterruptible speech ends."""
    speech = TTSSpeakFrame("Keep this.", append_to_context=False)
    speech.interruptible = False
    down, _ = await asyncio.wait_for(
        run_test(
            _MockActiveContextTTSService(),
            frames_to_send=[
                speech,
                SleepFrame(sleep=0.05),
                BotStartedSpeakingFrame(),
                InterruptionFrame(),
                LLMFullResponseStartFrame(),
                TextFrame("Hello there."),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.4),
                BotStoppedSpeakingFrame(),
            ],
        ),
        timeout=5,
    )
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert [f.interruptible for f in audio] == [False, True]


@pytest.mark.asyncio
async def test_next_request_waits_for_open_contexts_to_end():
    """Back-to-back replies each get their own audio, though the bot stops between them."""
    down, up = await asyncio.wait_for(
        run_test(
            _MockActiveContextTTSService(),
            frames_to_send=[
                TTSSpeakFrame("One.", append_to_context=False),
                SleepFrame(sleep=0.05),
                BotStartedSpeakingFrame(),
                BotStoppedSpeakingFrame(),
                TTSSpeakFrame("Two.", append_to_context=False),
                SleepFrame(sleep=0.6),
            ],
        ),
        timeout=5,
    )
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert len({f.context_id for f in audio}) == 2
    assert not any(isinstance(f, ErrorFrame) for f in down + up)


class _MockUntimedWordsTTSService(TTSService):
    """Sends audio without word timestamps and never ends its contexts, so they go quiet."""

    def __init__(self):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            push_stop_frames=True,
            stop_frame_timeout_s=0.1,
            sample_rate=_SAMPLE_RATE,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        await self.append_to_audio_context(
            context_id, TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id)
        )
        yield None


@pytest.mark.asyncio
async def test_untimed_words_come_before_the_stop_frame_of_a_quiet_context():
    """Text the provider never timed is pushed before the context's stop frame."""
    down, _ = await asyncio.wait_for(
        run_test(
            _MockUntimedWordsTTSService(),
            frames_to_send=[TTSSpeakFrame("Hello there."), SleepFrame(sleep=0.4)],
        ),
        timeout=5,
    )
    order = [
        type(f)
        for f in down
        if isinstance(f, (TTSTextFrame, LLMAssistantPushAggregationFrame, TTSStoppedFrame))
    ]
    assert order == [TTSTextFrame, LLMAssistantPushAggregationFrame, TTSStoppedFrame]


if __name__ == "__main__":
    unittest.main()


class _MockFlushedContextTTSService(TTSService):
    """Labels audio with its request's context and ends a context when it is flushed."""

    def __init__(self):
        super().__init__(
            push_start_frame=True,
            stop_frame_timeout_s=1.0,
            pause_frame_processing=True,
            sample_rate=_SAMPLE_RATE,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        await self.append_to_audio_context(
            context_id, TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id)
        )
        yield None

    async def flush_audio(self, context_id: str | None = None):
        await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
        await self.remove_audio_context(context_id)


@pytest.mark.asyncio
async def test_speak_frame_in_the_middle_of_a_reply_does_not_hold_the_reply():
    """The reply goes on after a TTSSpeakFrame, and each context ends with its own stop frame."""
    down, _ = await asyncio.wait_for(
        run_test(
            _MockFlushedContextTTSService(),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                AggregatedTextFrame("Sure, checking.", TextType.SENTENCE),
                TTSSpeakFrame("Let me check.", append_to_context=False),
                AggregatedTextFrame("One moment.", TextType.SENTENCE),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.2),
            ],
        ),
        timeout=5,
    )
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    stopped = [f for f in down if isinstance(f, TTSStoppedFrame)]
    reply_context_id = audio[0].context_id
    assert [f.context_id == reply_context_id for f in audio] == [True, True, False]
    assert len({f.context_id for f in stopped}) == 2
    assert sum(isinstance(f, LLMFullResponseEndFrame) for f in down) == 1


@pytest.mark.asyncio
async def test_speak_frame_after_a_reply_commits_its_text():
    """A TTSSpeakFrame after an LLM reply pushes its own assistant aggregation."""
    down, _ = await asyncio.wait_for(
        run_test(
            _MockFlushedContextTTSService(),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                AggregatedTextFrame("Hello there.", TextType.SENTENCE),
                LLMFullResponseEndFrame(),
                SleepFrame(sleep=0.1),
                TTSSpeakFrame("Welcome."),
                SleepFrame(sleep=0.2),
            ],
        ),
        timeout=5,
    )
    order = [
        type(f)
        for f in down
        if isinstance(f, (TTSTextFrame, LLMFullResponseEndFrame, LLMAssistantPushAggregationFrame))
    ]
    assert order == [
        TTSTextFrame,
        LLMFullResponseEndFrame,
        TTSTextFrame,
        LLMAssistantPushAggregationFrame,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse_context_id_within_turn", [True, False])
async def test_llm_response_end_follows_the_last_word(reuse_context_id_within_turn):
    """With word timestamps, the turn's own end frame comes after its words, at their PTS."""
    end_frame = LLMFullResponseEndFrame()
    down, _ = await asyncio.wait_for(
        run_test(
            _MockWordTimestampWSTTSService(
                reuse_context_id_within_turn=reuse_context_id_within_turn
            ),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                TextFrame("Hello there."),
                end_frame,
                SleepFrame(sleep=0.2),
            ],
        ),
        timeout=5,
    )
    frames = [f for f in down if isinstance(f, (TTSTextFrame, LLMFullResponseEndFrame))]
    assert [type(f) for f in frames] == [TTSTextFrame, TTSTextFrame, LLMFullResponseEndFrame]
    assert frames[-1] is end_frame
    assert end_frame.pts == frames[-2].pts


@pytest.mark.asyncio
async def test_llm_response_end_of_a_reply_without_text_is_pushed():
    """With word timestamps, a reply with nothing to speak still pushes its end frame."""
    end_frame = LLMFullResponseEndFrame()
    down, _ = await asyncio.wait_for(
        run_test(
            _MockWordTimestampWSTTSService(),
            frames_to_send=[LLMFullResponseStartFrame(), end_frame, SleepFrame(sleep=0.2)],
        ),
        timeout=5,
    )
    assert end_frame in down


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse_context_id_within_turn", [True, False])
async def test_speak_frame_settings_reach_its_spoken_context(reuse_context_id_within_turn):
    """A TTSSpeakFrame's append_to_context, and its aggregation push, apply to its speech."""
    down, _ = await run_test(
        _MockWordTimestampHttpTTSService(reuse_context_id_within_turn=reuse_context_id_within_turn),
        frames_to_send=[
            TTSSpeakFrame(text="secret note", append_to_context=False),
            TTSSpeakFrame(text="hello there"),
        ],
    )
    started = [f for f in down if isinstance(f, TTSStartedFrame)]
    assert [f.append_to_context for f in started] == [False, True]
    words = {f.text: f.append_to_context for f in down if isinstance(f, TTSTextFrame)}
    assert words == {"secret": False, "note": False, "hello": True, "there": True}
    # Only the speak frame that goes into the context commits it once spoken.
    assert len([f for f in down if isinstance(f, LLMAssistantPushAggregationFrame)]) == 1


@pytest.mark.asyncio
async def test_llm_response_end_of_a_reply_without_timed_words_has_no_pts():
    """A reply that times no words leaves its end frame unstamped, behind its start frame."""
    first_end, second_end = LLMFullResponseEndFrame(), LLMFullResponseEndFrame()
    down, _ = await run_test(
        _MockWordTimestampHttpTTSService(skip_text_types=["code"]),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            TextFrame("hello world."),
            first_end,
            SleepFrame(sleep=0.2),
            LLMFullResponseStartFrame(),
            AggregatedTextFrame("some code", "code"),
            second_end,
            SleepFrame(sleep=0.2),
        ],
    )
    words = [f for f in down if isinstance(f, TTSTextFrame)]
    assert first_end.pts == words[-1].pts
    assert not second_end.pts


# ---------------------------------------------------------------------------
# pre_merge_tokens: explicit-whitespace streaming assembly & lifecycle
# ---------------------------------------------------------------------------


class _MockMultiMessageWordTimestampWSTTSService(TTSService):
    """WebSocket-style TTS delivering word timestamps across multiple provider messages."""

    def __init__(
        self,
        messages: list[list[WordTime]],
        *,
        includes_inter_frame_spaces: bool = False,
        flush_after_indices: set[int] | None = None,
        emit_stop: bool = True,
        emit_audio: bool = True,
        **kwargs,
    ):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            pause_frame_processing=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self._messages = messages
        self._includes_inter_frame_spaces = includes_inter_frame_spaces
        self._flush_after_indices = flush_after_indices or set()
        self._emit_stop = emit_stop
        self._emit_audio = emit_audio

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        async def _deliver():
            await asyncio.sleep(0.01)
            for idx, message in enumerate(self._messages):
                await self.add_word_timestamps(
                    message,
                    context_id=context_id,
                    includes_inter_frame_spaces=self._includes_inter_frame_spaces,
                    pre_merge_tokens=True,
                )
                if idx in self._flush_after_indices:
                    await self.flush_word_timestamps(context_id)
            if self._emit_audio:
                await self.append_to_audio_context(
                    context_id,
                    TTSAudioRawFrame(
                        audio=_FAKE_AUDIO,
                        sample_rate=_SAMPLE_RATE,
                        num_channels=1,
                        context_id=context_id,
                    ),
                )
            if self._emit_stop:
                await self.append_to_audio_context(
                    context_id, TTSStoppedFrame(context_id=context_id)
                )
                await self.remove_audio_context(context_id)

        self.create_task(_deliver(), name=f"mock_multi_msg_ws_{context_id}")
        if False:
            yield


@pytest.mark.asyncio
async def test_pre_merge_tokens_preserves_intra_word_punct_and_leading_punct_across_chunks():
    """Explicit-whitespace tokens reassemble clock times, leading punct, and cross-chunk splits."""
    messages: list[list[WordTime]] = [
        [
            ("We", 0.0),
            (" ", 0.1),
            ("can", 0.2),
            (" ", 0.3),
            ("meet", 0.4),
            (" ", 0.5),
            ("at", 0.6),
            (" ", 0.7),
        ],
        [
            ("9", 0.8),
            (":", 0.85),
            ("00", 0.9),
            (" ", 1.0),
            ("or", 1.1),
            (" ", 1.2),
            ("12", 1.3),
            (":", 1.35),
        ],
        [
            ("00", 1.4),
            (". ", 1.5),
            ("Option", 1.6),
            (" ", 1.7),
            ("1", 1.8),
            (": ", 1.85),
            ("30", 1.9),
            (" ", 2.0),
            ("costs", 2.1),
            (" ", 2.2),
            ("$", 2.3),
        ],
        [("50", 2.4), (".", 2.5)],
    ]
    sentence = "We can meet at 9:00 or 12:00. Option 1: 30 costs $50."
    down, _ = await run_test(
        _MockMultiMessageWordTimestampWSTTSService(messages),
        frames_to_send=[TTSSpeakFrame(text=sentence, append_to_context=True)],
    )

    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    stopped_frames = [f for f in down if isinstance(f, TTSStoppedFrame)]
    assert [f.text for f in text_frames] == [
        "We",
        "can",
        "meet",
        "at",
        "9:00",
        "or",
        "12:00.",
        "Option",
        "1:",
        "30",
        "costs",
        "$50.",
    ]

    # Every word uses its first token's timestamp, strictly increasing, and the
    # final flushed word arrives before TTSStoppedFrame.
    pts_values = [f.pts for f in text_frames]
    assert pts_values == sorted(pts_values) and len(set(pts_values)) == len(pts_values)
    assert down.index(text_frames[-1]) < down.index(stopped_frames[-1])
    assert stopped_frames[-1].pts == text_frames[-1].pts

    # Relative PTS offsets match the first token of each assembled word ("9", "12", "$").
    base_pts = text_frames[0].pts
    assert text_frames[4].pts - base_pts == seconds_to_nanoseconds(0.8)
    assert text_frames[6].pts - base_pts == seconds_to_nanoseconds(1.3)
    assert text_frames[11].pts - base_pts == seconds_to_nanoseconds(2.3)

    context_text = concatenate_aggregated_text(
        [
            TextPartForConcatenation(
                f.raw_text or f.text, includes_inter_part_spaces=f.includes_inter_frame_spaces
            )
            for f in text_frames
        ]
    )
    assert context_text == sentence


@pytest.mark.asyncio
async def test_pre_merge_tokens_reassembles_split_numbers_and_cross_chunk_punctuation():
    """Numbers split across digits and messages, and trailing punct in the next message, join."""
    messages: list[list[WordTime]] = [
        [("We", 0.0)],
        [(" ", 0.1), ("have", 0.2), (" ", 0.3), ("2", 0.4), ("5", 0.5), ("0", 0.6), (" ", 0.7)],
        [("customers", 0.8)],
        [(", ", 0.9), ("3", 1.0), (",", 1.1), ("5", 1.2)],
        [("0", 1.3), ("0", 1.4), (" ", 1.5), ("users", 1.6)],
        [(", ", 1.7), ("12", 1.8), (" ", 1.9)],
        [("teams", 2.0), (", ", 2.1), ("7", 2.2), (".", 2.3)],
        [("5", 2.4), (" ", 2.5), ("hours", 2.6), (" ", 2.7)],
        [("and", 2.8), (" ", 2.9), ("20", 3.0)],
        [("26", 3.1), (" ", 3.2)],
        [("plans", 3.3)],
        [(". ", 3.4)],
        [("", 3.5)],
    ]
    sentence = "We have 250 customers, 3,500 users, 12 teams, 7.5 hours and 2026 plans."
    down, _ = await run_test(
        _MockMultiMessageWordTimestampWSTTSService(messages),
        frames_to_send=[TTSSpeakFrame(text=sentence, append_to_context=True)],
    )

    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == [
        "We",
        "have",
        "250",
        "customers,",
        "3,500",
        "users,",
        "12",
        "teams,",
        "7.5",
        "hours",
        "and",
        "2026",
        "plans.",
    ]


@pytest.mark.asyncio
async def test_flush_word_timestamps_separates_generations_without_trailing_space():
    """Flushing at a generation boundary keeps adjacent sentences from gluing together."""
    messages: list[list[WordTime]] = [
        [("At", 0.0), (" ", 0.1), ("9", 0.2), (":", 0.25), ("00", 0.3), (".", 0.35)],
        [("Next", 0.5), (" ", 0.6), ("turn", 0.7), (".", 0.8)],
    ]
    down, _ = await run_test(
        _MockMultiMessageWordTimestampWSTTSService(messages, flush_after_indices={0}),
        frames_to_send=[TTSSpeakFrame(text="At 9:00. Next turn.", append_to_context=True)],
    )
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == [
        "At",
        "9:00.",
        "Next",
        "turn.",
    ]


@pytest.mark.asyncio
async def test_pre_merge_tokens_interruption_drops_interruptible_buffer_and_keeps_uninterruptible():
    """Interrupting clears interruptible buffers while preserving uninterruptible ones."""
    unint_gate = asyncio.Event()
    int_ready = asyncio.Event()

    class _InterruptBufferTTSService(TTSService):
        def __init__(self):
            super().__init__(
                push_start_frame=True,
                push_text_frames=False,
                pause_frame_processing=False,
                sample_rate=_SAMPLE_RATE,
            )

        def can_generate_metrics(self) -> bool:
            return False

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame):
                unint_gate.set()

        async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
            if "9:00" in text:

                async def _deliver_uninterruptible():
                    await self.add_word_timestamps(
                        [("At", 0.0), (" ", 0.1), ("9", 0.2), (":", 0.25)],
                        context_id,
                        pre_merge_tokens=True,
                    )
                    await unint_gate.wait()
                    await self.add_word_timestamps(
                        [("00", 0.3), (".", 0.35)], context_id, pre_merge_tokens=True
                    )
                    await self.append_to_audio_context(
                        context_id,
                        TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id),
                    )
                    await self.append_to_audio_context(
                        context_id, TTSStoppedFrame(context_id=context_id)
                    )
                    await self.remove_audio_context(context_id)

                self.create_task(_deliver_uninterruptible())
            elif "12:00" in text:

                async def _deliver_interruptible():
                    await self.add_word_timestamps(
                        [("12", 0.0), (":", 0.1)], context_id, pre_merge_tokens=True
                    )
                    int_ready.set()

                self.create_task(_deliver_interruptible())
            else:

                async def _deliver_after():
                    await self.add_word_timestamps(
                        [("Done", 0.0), (".", 0.1)], context_id, pre_merge_tokens=True
                    )
                    await self.append_to_audio_context(
                        context_id,
                        TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id),
                    )
                    await self.append_to_audio_context(
                        context_id, TTSStoppedFrame(context_id=context_id)
                    )
                    await self.remove_audio_context(context_id)

                self.create_task(_deliver_after())
            if False:
                yield

    service = _InterruptBufferTTSService()
    uninterruptible_speech = TTSSpeakFrame(text="At 9:00.")
    uninterruptible_speech.interruptible = False
    down, _ = await asyncio.wait_for(
        run_test(
            service,
            frames_to_send=[
                uninterruptible_speech,
                TTSSpeakFrame(text="12:00."),
                WaitUntilFrame(condition=int_ready.is_set),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
                TTSSpeakFrame(text="Done."),
                SleepFrame(sleep=0.1),
            ],
        ),
        timeout=5,
    )

    assert int_ready.is_set()
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["At", "9:00.", "Done."]


@pytest.mark.asyncio
async def test_pre_merge_tokens_concurrent_contexts_do_not_clobber_each_others_buffers():
    """Completing the first context must not clear a buffered token for the next context."""
    ctx1_done = asyncio.Event()
    ctx2_started = asyncio.Event()

    class _ConcurrentBufferTTSService(TTSService):
        def __init__(self):
            super().__init__(
                push_start_frame=True,
                push_text_frames=False,
                pause_frame_processing=False,
                sample_rate=_SAMPLE_RATE,
            )

        def can_generate_metrics(self) -> bool:
            return False

        async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
            if "First" in text:

                async def _deliver_first():
                    await ctx2_started.wait()
                    await self.add_word_timestamps(
                        [("First", 0.0), (".", 0.1)], context_id, pre_merge_tokens=True
                    )
                    await self.append_to_audio_context(
                        context_id,
                        TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id),
                    )
                    await self.append_to_audio_context(
                        context_id, TTSStoppedFrame(context_id=context_id)
                    )
                    await self.remove_audio_context(context_id)
                    ctx1_done.set()

                self.create_task(_deliver_first())
            else:

                async def _deliver_second():
                    # Buffer "9:" before ctx1 finishes and calls reset_word_timestamps().
                    await self.add_word_timestamps(
                        [("9", 0.0), (":", 0.1)], context_id, pre_merge_tokens=True
                    )
                    ctx2_started.set()
                    await ctx1_done.wait()
                    await asyncio.sleep(0.05)
                    await self.add_word_timestamps(
                        [("00", 0.2), (".", 0.3)], context_id, pre_merge_tokens=True
                    )
                    await self.append_to_audio_context(
                        context_id,
                        TTSAudioRawFrame(_FAKE_AUDIO, _SAMPLE_RATE, 1, context_id=context_id),
                    )
                    await self.append_to_audio_context(
                        context_id, TTSStoppedFrame(context_id=context_id)
                    )
                    await self.remove_audio_context(context_id)

                self.create_task(_deliver_second())
            if False:
                yield

    service = _ConcurrentBufferTTSService()
    down, _ = await run_test(
        service,
        frames_to_send=[
            TTSSpeakFrame(text="First."),
            TTSSpeakFrame(text="9:00."),
            SleepFrame(sleep=0.2),
        ],
    )
    assert [f.text for f in down if isinstance(f, TTSTextFrame)] == ["First.", "9:00."]


@pytest.mark.asyncio
async def test_pre_merge_tokens_stale_context_does_not_allocate_buffer():
    """Words arriving for an unknown or closed context are dropped without leaking into a reuse."""
    service = _MockWordTimestampHttpTTSService(pre_merge_tokens=True)
    queued: list[WordTimestamp] = []

    async def capture(context_id, frame):
        if isinstance(frame, WordTimestamp):
            queued.append(frame)

    service.append_to_audio_context = capture

    # Context does not exist yet: words must be dropped rather than buffered.
    await service.add_word_timestamps([("9", 0.0), (":", 0.1)], "reused-ctx", pre_merge_tokens=True)

    # If the context is later created and receives words, nothing from the stale
    # call may leak into its buffer.
    await service.create_audio_context("reused-ctx")
    await service.add_word_timestamps(
        [("00", 0.2), (".", 0.3)], "reused-ctx", pre_merge_tokens=True
    )
    await service.flush_word_timestamps("reused-ctx")

    assert [w.word for w in queued] == ["00."]


@pytest.mark.asyncio
async def test_pre_merge_tokens_timeout_flushes_with_audio_and_discards_without_audio():
    """An idle context timeout flushes its buffered word with its provider PTS only if audio arrived."""
    messages: list[list[WordTime]] = [
        [("At", 0.0), (" ", 0.1), ("9", 0.5), (":", 0.55)],
        [("00", 0.6), (".", 0.65)],
    ]

    service_with_audio = _MockMultiMessageWordTimestampWSTTSService(
        messages,
        emit_stop=False,
        emit_audio=True,
        stop_frame_timeout_s=0.05,
        push_stop_frames=True,
    )
    down_with, _ = await run_test(
        service_with_audio,
        frames_to_send=[TTSSpeakFrame(text="At 9:00."), SleepFrame(sleep=0.15)],
    )
    text_with = [f for f in down_with if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_with] == ["At", "9:00."]
    # Force-completion would reuse "At"'s PTS (offset 0); flushing preserves "9:00."'s 0.5 s PTS.
    assert text_with[1].pts - text_with[0].pts == seconds_to_nanoseconds(0.5)

    service_no_audio = _MockMultiMessageWordTimestampWSTTSService(
        messages,
        emit_stop=False,
        emit_audio=False,
        stop_frame_timeout_s=0.05,
        push_stop_frames=True,
    )
    down_without, _ = await run_test(
        service_no_audio,
        frames_to_send=[TTSSpeakFrame(text="At 9:00."), SleepFrame(sleep=0.15)],
    )
    assert [f.text for f in down_without if isinstance(f, TTSTextFrame)] == []


@pytest.mark.asyncio
async def test_pre_merge_tokens_cjk_with_inter_frame_spaces_keeps_characters_separate():
    """With includes_inter_frame_spaces=True, characters stay separate and are not buffered."""
    messages: list[list[WordTime]] = [
        [("で", 0.0), ("す", 0.1), ("。", 0.2)],
        [("歯", 0.3), ("科", 0.4)],
    ]
    service = _MockMultiMessageWordTimestampWSTTSService(messages, includes_inter_frame_spaces=True)
    down, _ = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame(text="です。歯科")],
    )
    text_frames = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [f.text for f in text_frames] == ["で", "す。", "歯", "科"]
    assert all(f.includes_inter_frame_spaces for f in text_frames)
