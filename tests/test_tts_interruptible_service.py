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
import time
import unittest
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    DataFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    StartFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import InterruptibleTTSService
from pipecat.tests.utils import SleepFrame, WaitUntilFrame, run_test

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

    def __init__(self):
        super().__init__(
            push_stop_frames=True, stop_frame_timeout_s=0.2, pause_frame_processing=True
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


@dataclass
class _FakeServer:
    """A TTS server whose reconnect handshake takes ``reconnect_delay`` seconds.

    It answers the first text with audio that never ends and each later one with
    a little. Every byte of a text's audio is the text's number, from 1.
    """

    reconnect_delay: float = 0.4
    refuse_handshakes: set[int] = field(default_factory=set)
    handshakes: int = 0
    # Connections open now.
    connections: int = 0
    # The text each connection received, in the order they opened.
    text_per_connection: list[list[str]] = field(default_factory=list)
    port: int = 0

    async def process_request(self, connection, request):
        self.handshakes += 1
        handshake = self.handshakes
        if handshake > 1:
            await asyncio.sleep(self.reconnect_delay)
        if handshake in self.refuse_handshakes:
            return connection.respond(503, "")

    async def handle(self, websocket):
        received: list[str] = []
        self.text_per_connection.append(received)
        self.connections += 1
        try:
            async for text in websocket:
                received.append(text)
                number = sum(len(texts) for texts in self.text_per_connection)
                chunks = 0
                while number == 1 or chunks < 3:
                    chunks += 1
                    await websocket.send(bytes([number]) * 320)
                    await asyncio.sleep(0.01)
        except ConnectionClosed:
            pass
        finally:
            self.connections -= 1

    @asynccontextmanager
    async def run(self):
        async with serve(
            self.handle, "127.0.0.1", 0, process_request=self.process_request
        ) as server:
            self.port = server.sockets[0].getsockname()[1]
            yield self


class _WebsocketInterruptibleTTSService(InterruptibleTTSService):
    """Speaks through a ``_FakeServer``, recording when interruptions are passed on."""

    def __init__(self, server: _FakeServer):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            stop_frame_timeout_s=0.2,
            pause_frame_processing=True,
            sample_rate=_SAMPLE_RATE,
            settings=TTSSettings(model=None, voice="one", language=None),
        )
        self._server = server
        # Seconds each interruption took to leave the service.
        self.interruptions_held: list[float] = []
        # Whether any audio has left the service.
        self.audio_pushed = False
        # The voice each connection was opened with.
        self.voices: list[str] = []

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        await self._connect()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        start = time.monotonic()
        self._interruption_start = start if isinstance(frame, InterruptionFrame) else None
        await super().process_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if isinstance(frame, InterruptionFrame) and self._interruption_start:
            self.interruptions_held.append(time.monotonic() - self._interruption_start)
        await super().push_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            self.audio_pushed = True

    async def _update_settings(self, delta):
        changed = await super()._update_settings(delta)
        if changed:
            await self._disconnect()
            await self._connect()
        return changed

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()
        if self._websocket:
            self._start_receive_task()

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        if self._websocket and self._websocket.state is State.OPEN:
            return
        self.voices.append(self._settings.voice)
        self._websocket = await self._websocket_connect(f"ws://127.0.0.1:{self._server.port}")

    async def _disconnect_websocket(self):
        if self._websocket:
            await self._websocket.close()
        self._websocket = None

    async def _receive_messages(self):
        async for audio in self._websocket:
            context_id = self.get_active_audio_context_id()
            await self.append_to_audio_context(
                context_id, TTSAudioRawFrame(audio, _SAMPLE_RATE, 1, context_id=context_id)
            )

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        await self._websocket.send(text)
        yield None


async def _interrupt(
    server: _FakeServer,
    *after: Frame,
    behind: Sequence[Frame] = (),
    handlers: dict[str, Callable] | None = None,
):
    """Interrupt a reply that is playing, then send ``after``.

    Args:
        server: The server the service speaks through.
        *after: Frames to send after the interruption.
        behind: Frames to queue behind the reply before it is interrupted.
        handlers: Event handlers to add to the service, by event name.

    Returns:
        The service, and the downstream and upstream frames.
    """
    tts = _WebsocketInterruptibleTTSService(server)
    for event, handler in (handlers or {}).items():
        tts.add_event_handler(event, handler)
    down, up = await asyncio.wait_for(
        run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("First."),
                *behind,
                WaitUntilFrame(condition=lambda: tts.audio_pushed),
                InterruptionFrame(),
                *after,
            ],
        ),
        timeout=10,
    )
    return tts, down, up


def _spoken_after_last_interruption(down) -> set[int]:
    """The numbers of the texts whose audio follows the last interruption."""
    last = max(i for i, frame in enumerate(down) if isinstance(frame, InterruptionFrame))
    return {frame.audio[0] for frame in down[last:] if isinstance(frame, TTSAudioRawFrame)}


@pytest.mark.asyncio
async def test_interruption_does_not_wait_for_the_reconnect():
    async with _FakeServer().run() as server:
        tts, down, _ = await _interrupt(server, SleepFrame(sleep=0.8), InterruptionFrame())

    assert server.handshakes == 2
    assert max(tts.interruptions_held) < server.reconnect_delay / 4
    assert _spoken_after_last_interruption(down) == set()


@pytest.mark.asyncio
async def test_reply_during_the_reconnect_is_spoken_on_the_new_connection():
    async with _FakeServer().run() as server:
        _, down, up = await _interrupt(
            server,
            SleepFrame(sleep=0.05),
            LLMFullResponseStartFrame(),
            TextFrame("Second."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.7),
        )

    assert server.text_per_connection == [["First."], ["Second."]]
    assert server.handshakes == 2
    assert _spoken_after_last_interruption(down) == {2}
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


@pytest.mark.asyncio
async def test_interruption_during_the_reconnect_drops_the_waiting_reply():
    async with _FakeServer().run() as server:
        tts, down, _ = await _interrupt(
            server,
            SleepFrame(sleep=0.05),
            TTSSpeakFrame("Dropped."),
            SleepFrame(sleep=0.1),
            InterruptionFrame(),
            TTSSpeakFrame("Third."),
            SleepFrame(sleep=0.6),
        )

    assert max(tts.interruptions_held) < server.reconnect_delay / 4
    assert server.text_per_connection == [["First."], ["Third."]]
    assert server.handshakes == 2
    assert _spoken_after_last_interruption(down) == {2}


@pytest.mark.asyncio
async def test_settings_update_during_the_reconnect_applies_after_it():
    async with _FakeServer(reconnect_delay=0.2).run() as server:
        tts, _, _ = await _interrupt(
            server,
            TTSUpdateSettingsFrame(delta=TTSSettings(voice="two")),
            TTSSpeakFrame("Second."),
            SleepFrame(sleep=0.8),
        )

    assert tts.voices == ["one", "one", "two"]
    assert server.text_per_connection == [["First."], [], ["Second."]]


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped", [[], ["Dropped."]], ids=["next", "after dropped speech"])
async def test_uninterruptible_speech_behind_the_interrupted_reply_is_spoken(dropped):
    speech = TTSSpeakFrame("Transferring you now.")
    speech.interruptible = False
    async with _FakeServer(reconnect_delay=0.2).run() as server:
        _, down, up = await _interrupt(
            server, SleepFrame(sleep=0.6), behind=[*map(TTSSpeakFrame, dropped), speech]
        )

    assert server.text_per_connection == [["First."], ["Transferring you now."]]
    assert _spoken_after_last_interruption(down) == {2}
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


@pytest.mark.asyncio
async def test_settings_update_behind_the_interrupted_reply_applies_after_the_reconnect():
    update = TTSUpdateSettingsFrame(delta=TTSSettings(voice="two"))
    async with _FakeServer(reconnect_delay=0.2).run() as server:
        tts, _, up = await _interrupt(
            server,
            TTSSpeakFrame("Second."),
            SleepFrame(sleep=0.8),
            behind=[TTSSpeakFrame("Dropped."), update],
        )

    assert tts.voices == ["one", "one", "two"]
    assert server.text_per_connection == [["First."], [], ["Second."]]
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


@pytest.mark.asyncio
async def test_session_end_during_the_reconnect_leaves_no_connection():
    async with _FakeServer().run() as server:
        await _interrupt(server, SleepFrame(sleep=0.1))
        await asyncio.sleep(server.reconnect_delay + 0.1)
        assert server.connections == 0


@pytest.mark.asyncio
async def test_failed_reconnect_is_reported_and_the_next_text_connects():
    async with _FakeServer(reconnect_delay=0.1, refuse_handshakes={2}).run() as server:
        _, down, up = await _interrupt(
            server,
            SleepFrame(sleep=0.3),
            TTSSpeakFrame("Second."),
            SleepFrame(sleep=0.4),
        )

    errors = [frame.error for frame in up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "failed to reconnect after an interruption" in errors[0]
    assert server.text_per_connection == [["First."], ["Second."]]
    assert _spoken_after_last_interruption(down) == {2}


@pytest.mark.asyncio
async def test_error_handler_can_change_the_voice_after_a_failed_reconnect():
    voice_changed = asyncio.Event()

    async def change_voice(tts, error):
        async with asyncio.timeout(2):
            await tts.set_voice("two")
        voice_changed.set()

    async with _FakeServer(reconnect_delay=0.1, refuse_handshakes={2}).run() as server:
        tts, down, up = await _interrupt(
            server,
            WaitUntilFrame(condition=voice_changed.is_set),
            TTSSpeakFrame("Second."),
            SleepFrame(sleep=0.4),
            handlers={"on_error": change_voice},
        )

    assert tts.voices == ["one", "one", "two"]
    assert server.text_per_connection == [["First."], ["Second."]]
    assert _spoken_after_last_interruption(down) == {2}
    assert len([frame for frame in up if isinstance(frame, ErrorFrame)]) == 1


@pytest.mark.asyncio
async def test_push_handler_can_change_the_voice_while_an_interruption_is_processed():
    voice_changed = asyncio.Event()

    async def change_voice(tts, frame):
        if isinstance(frame, InterruptionFrame):
            async with asyncio.timeout(2):
                await tts.set_voice("two")
            voice_changed.set()

    async with _FakeServer(reconnect_delay=0.1).run() as server:
        tts, down, _ = await _interrupt(
            server,
            WaitUntilFrame(condition=voice_changed.is_set),
            TTSSpeakFrame("Second."),
            SleepFrame(sleep=0.4),
            handlers={"on_before_push_frame": change_voice},
        )

    assert tts.voices == ["one", "one", "two"]
    assert server.text_per_connection == [["First."], [], ["Second."]]
    assert _spoken_after_last_interruption(down) == {2}


if __name__ == "__main__":
    unittest.main()
