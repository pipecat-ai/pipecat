#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for InterruptibleTTSService's reconnect-on-interruption tracking.

InterruptibleTTSService reconnects its websocket on interruption if the bot
was speaking (or about to start speaking) for the turn being interrupted. It
tracks this with two flags:

- ``_bot_speaking``: true only once BotStartedSpeakingFrame
  confirms the output transport actually received audio (see
  test_no_error_on_long_streaming_turn and
  test_no_deadlock_on_zero_audio_context_completion in test_tts_frame_ordering.py).
- ``_tts_started`` (InterruptibleTTSService only): true from the moment
  run_tts is invoked (TTSStartedFrame pushed) until consumed by an
  interruption, or cleared by BotStoppedSpeakingFrame (turn ended normally) or
  a following LLMFullResponseStartFrame (safety net for a turn that never got
  a BotStoppedSpeakingFrame at all), covering the narrow window before
  BotStartedSpeakingFrame confirmation arrives.

These are deliberately separate: folding _tts_started's early, unconfirmed
signal into _bot_speaking would let a turn that produces zero audio look
"confirmed".
"""

import asyncio
import contextlib
import itertools
import unittest
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    DataFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    StartFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import InterruptibleTTSService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

_SAMPLE_RATE = 16000


@dataclass
class MarkerFrame(DataFrame):
    """Marks how far downstream processing has got."""

    label: str = ""


class FakeInterruptibleTTSService(InterruptibleTTSService):
    """Minimal concrete InterruptibleTTSService for testing reconnect tracking.

    Never actually opens a websocket, reporting itself connected, and counts the times it connects: it
    only connects to reconnect.
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True,
            push_text_frames=False,
            sample_rate=_SAMPLE_RATE,
            **kwargs,
        )
        self.connects = 0

    async def _connect(self):
        await super()._connect()
        self.connects += 1

    def _connection_open(self) -> bool:
        return True

    def can_generate_metrics(self) -> bool:
        return False

    async def _connect_websocket(self):
        pass

    async def _disconnect_websocket(self):
        pass

    async def _receive_messages(self):
        pass

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if False:
            yield


async def _reconnects(frames: list[Frame]) -> int:
    """Run the frames through the service and return how many times it reconnected."""
    tts = FakeInterruptibleTTSService()
    await run_test(tts, frames_to_send=frames)
    return tts.connects


@pytest.mark.asyncio
async def test_reconnects_when_bot_confirmed_speaking():
    """BotStartedSpeakingFrame confirms speech; interrupting must reconnect."""
    reconnects = await _reconnects([BotStartedSpeakingFrame(), InterruptionFrame()])

    assert reconnects == 1


@pytest.mark.asyncio
async def test_reconnects_when_started_but_not_yet_confirmed():
    """run_tts invoked (TTSStartedFrame) but BotStartedSpeakingFrame hasn't
    arrived yet — the narrow race window _tts_started exists for. Interrupting
    here must still reconnect.
    """
    reconnects = await _reconnects(
        [
            TTSSpeakFrame("Hello."),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
            # Consumed by the interruption it was needed for.
            InterruptionFrame(),
        ]
    )

    assert reconnects == 1


@pytest.mark.asyncio
async def test_no_reconnect_when_bot_never_spoke():
    """No TTSStartedFrame or BotStartedSpeakingFrame this turn — interrupting
    (e.g. the user talking over silence) must not reconnect.
    """
    assert await _reconnects([InterruptionFrame()]) == 0


@pytest.mark.asyncio
async def test_tts_started_cleared_on_new_turn():
    """_tts_started must not leak into a new turn.

    Models a turn that invoked run_tts (TTSStartedFrame) but never got a
    BotStartedSpeakingFrame or BotStoppedSpeakingFrame — a turn that completed
    with no audio, say — so nothing ever clears _tts_started via the normal
    BotStoppedSpeakingFrame path.
    Without the LLMFullResponseStartFrame reset, an interruption during the
    *next* turn (before it has invoked run_tts itself) would incorrectly
    reconnect because of the stale flag.
    """
    reconnects = await _reconnects(
        [
            TTSSpeakFrame("Hello."),
            SleepFrame(sleep=0.1),
            # New turn begins without the previous one ever resolving _tts_started.
            LLMFullResponseStartFrame(),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
        ]
    )

    assert reconnects == 0


@pytest.mark.asyncio
async def test_silent_turn_resumes_frame_processing():
    """A turn that plays nothing must not leave frame processing paused for an
    InterruptibleTTSService subclass that combines it with
    pause_frame_processing=True (e.g. the deprecated RimeNonJsonTTSService).

    A context completes (TTSStoppedFrame) with zero TTSAudioRawFrames, and no
    BotStartedSpeakingFrame/BotStoppedSpeakingFrame ever arrives — as in
    production, where the output transport never receives audio to react to.
    Whether the pause is taken at all depends on how long the provider holds
    the context open, so this asserts only that the pipeline keeps moving.
    """

    class FakeInterruptiblePauseTTSService(FakeInterruptibleTTSService):
        def __init__(self, **kwargs):
            super().__init__(
                pause_frame_processing=True,
                **kwargs,
            )

        async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
            async def _deliver_zero_audio_completion():
                await self.append_to_audio_context(
                    context_id, TTSStoppedFrame(context_id=context_id)
                )
                await self.remove_audio_context(context_id)

            self.create_task(_deliver_zero_audio_completion(), name=f"fake_zero_audio_{context_id}")
            if False:
                yield

    tts = FakeInterruptiblePauseTTSService()

    frames_to_send = [
        LLMFullResponseStartFrame(),
        TextFrame(text="Hello."),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.4),  # let the silent context complete
        MarkerFrame(label="after_silence"),
    ]

    down, _ = await run_test(tts, frames_to_send=frames_to_send)

    markers = [f for f in down if isinstance(f, MarkerFrame)]
    assert any(f.label == "after_silence" for f in markers), (
        "Frame processing stayed paused after a zero-audio completion, meaning "
        "TTSStartedFrame's early marker masked both recoveries"
    )


@pytest.mark.asyncio
async def test_reconnect_flags_track_full_turn():
    """A normal turn with confirmed playback, ended cleanly by
    BotStoppedSpeakingFrame, leaves nothing for a later interruption with no
    new speech to reconnect for.
    """
    reconnects = await _reconnects(
        [
            LLMFullResponseStartFrame(),
            TTSSpeakFrame("Hello."),
            SleepFrame(sleep=0.1),
            BotStartedSpeakingFrame(),
            BotStoppedSpeakingFrame(),
            InterruptionFrame(),
        ]
    )

    assert reconnects == 0, "Should not reconnect after a clean, already-finished turn"


class FakeStreamingInterruptibleTTSService(FakeInterruptibleTTSService):
    """Streams requests in order on one connection and labels audio with the active context.

    Reconnecting drops the audio still to come (e.g. FishAudioTTSService).
    """

    def __init__(self, **kwargs):
        super().__init__(
            push_stop_frames=True, stop_frame_timeout_s=0.2, pause_frame_processing=True, **kwargs
        )
        self._requests: asyncio.Queue[str] = asyncio.Queue()
        self._stream_task: asyncio.Task | None = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def _connect(self):
        await super()._connect()
        self._requests = asyncio.Queue()
        self._stream_task = self.create_task(self._stream())

    async def _disconnect(self):
        await super()._disconnect()
        if self._stream_task:
            await self.cancel_task(self._stream_task)
            self._stream_task = None

    async def _stream(self):
        while True:
            await self._requests.get()
            for _ in range(4):
                await asyncio.sleep(0.05)
                context_id = self.get_active_audio_context_id()
                await self.append_to_audio_context(
                    context_id,
                    TTSAudioRawFrame(b"\x00" * 320, _SAMPLE_RATE, 1, context_id=context_id),
                )

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        await self._requests.put(text)
        yield None


@pytest.mark.asyncio
async def test_interrupted_reply_stays_interruptible_behind_uninterruptible_speech():
    """Uninterruptible speech sent mid-reply doesn't keep the interrupted reply playing."""
    speech = TTSSpeakFrame("One moment.", append_to_context=False)
    speech.interruptible = False
    down, _ = await asyncio.wait_for(
        run_test(
            FakeStreamingInterruptibleTTSService(),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                TextFrame("Hello there. "),
                TextFrame("How"),
                speech,
                SleepFrame(sleep=0.1),
                BotStartedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                InterruptionFrame(),
                SleepFrame(sleep=0.4),
            ],
        ),
        timeout=5,
    )
    audio = [f for f in down if isinstance(f, TTSAudioRawFrame)]
    assert audio
    assert all(f.interruptible for f in audio)


@pytest.mark.asyncio
async def test_late_audio_of_an_interrupted_reply_is_not_played_as_uninterruptible_speech():
    """The old connection keeps delivering the reply while the interruption is passed on."""

    class SpeaksForLong(FakeStreamingInterruptibleTTSService):
        """Every byte of a request's audio is the request's number, from 1."""

        async def _stream(self):
            for number in itertools.count(1):
                await self._requests.get()
                for _ in range(100):
                    await asyncio.sleep(0.01)
                    context_id = self.get_active_audio_context_id()
                    audio = TTSAudioRawFrame(
                        bytes([number]) * 320, _SAMPLE_RATE, 1, context_id=context_id
                    )
                    await self.append_to_audio_context(context_id, audio)

    class Transport(BaseOutputTransport):
        """Records the audio written before and after the interruption."""

        def __init__(self):
            super().__init__(
                TransportParams(
                    audio_out_enabled=True,
                    audio_out_sample_rate=_SAMPLE_RATE,
                    audio_out_10ms_chunks=1,
                )
            )
            self.written: list[bytes] = []
            self.written_after: list[bytes] = []

        async def start(self, frame: StartFrame):
            await super().start(frame)
            await self.set_transport_ready(frame)

        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame):
                self.written = self.written_after

        async def write_audio_frame(self, frame) -> bool:
            self.written.append(frame.audio)
            return True

    tts, transport = SpeaksForLong(), Transport()

    @tts.event_handler("on_after_push_frame")
    async def slow_handler(tts, frame):
        if isinstance(frame, InterruptionFrame):
            await asyncio.sleep(0.1)

    speech = TTSSpeakFrame("One moment.", append_to_context=False)
    speech.interruptible = False
    await asyncio.wait_for(
        run_test(
            Pipeline([tts, transport]),
            frames_to_send=[
                LLMFullResponseStartFrame(),
                TextFrame("Hello there. "),
                TextFrame("How"),
                speech,
                WaitUntilFrame(condition=lambda: len(transport.written) > 5),
                InterruptionFrame(),
                SleepFrame(sleep=0.3),
            ],
        ),
        timeout=5,
    )

    assert not any(1 in audio for audio in transport.written_after)


class FakeReconnectingTTSService(FakeStreamingInterruptibleTTSService):
    """Records each connection's voice and texts, and reconnects to change the voice."""

    def __init__(self, *, refuse_reconnect: bool = False):
        super().__init__(settings=TTSSettings(model=None, voice="one", language=None))
        self.connections: list[tuple[str, list[str]]] = []
        self._refuse_reconnect = refuse_reconnect

    async def _connect(self):
        if self.connections:
            await asyncio.sleep(0.1)
        if self.connections and self._refuse_reconnect:
            self._refuse_reconnect = False
            raise ConnectionError("refused")
        await super()._connect()
        self.connections.append((self._settings.voice, []))

    async def _update_settings(self, delta):
        changed = await super()._update_settings(delta)
        if changed:
            await self._disconnect()
            await self._connect()
        return changed

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        self.connections[-1][1].append(text)
        async for frame in super().run_tts(text, context_id):
            yield frame


def _interrupted_reply() -> list[Frame]:
    return [
        TTSSpeakFrame("First."),
        SleepFrame(sleep=0.1),
        BotStartedSpeakingFrame(),
        InterruptionFrame(),
    ]


@pytest.mark.asyncio
async def test_interruption_arrives_downstream_before_the_reconnect():
    """The next processor gets the interruption while the old connection is still open."""
    arrived = asyncio.Event()
    arrived_before_closing = []

    class Downstream(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, InterruptionFrame):
                arrived.set()
            await self.push_frame(frame, direction)

    class ClosesOnceInterruptionArrived(FakeReconnectingTTSService):
        async def _disconnect(self):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(arrived.wait(), 1)
            arrived_before_closing.append(arrived.is_set())
            await super()._disconnect()

    tts = ClosesOnceInterruptionArrived()
    await run_test(Pipeline([tts, Downstream()]), frames_to_send=_interrupted_reply())

    assert arrived_before_closing[0]
    assert len(tts.connections) == 2


@pytest.mark.asyncio
async def test_text_after_an_interruption_is_spoken_on_the_new_connection():
    tts = FakeReconnectingTTSService()
    await run_test(tts, frames_to_send=[*_interrupted_reply(), TTSSpeakFrame("Second.")])

    assert tts.connections == [("one", ["First."]), ("one", ["Second."])]


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["on_before_push_frame", "on_error"])
async def test_handler_can_change_the_voice_from_another_task(event):
    """A handler run by the interruption, or by its reconnect failing, can wait for a new voice."""
    tts = FakeReconnectingTTSService(refuse_reconnect=event == "on_error")

    @tts.event_handler(event)
    async def change_voice(tts, frame):
        if event == "on_error" or isinstance(frame, InterruptionFrame):
            async with asyncio.timeout(1):
                await asyncio.gather(tts.set_voice("two"))

    await asyncio.wait_for(
        run_test(tts, frames_to_send=[*_interrupted_reply(), TTSSpeakFrame("Second.")]),
        timeout=5,
    )

    assert tts.connections[0] == ("one", ["First."])
    assert tts.connections[-1] == ("two", ["Second."])


if __name__ == "__main__":
    unittest.main()
