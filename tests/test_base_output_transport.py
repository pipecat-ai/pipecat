#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for interruption handling in :class:`BaseOutputTransport`."""

import asyncio
import hashlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
from loguru import logger

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.mixers.base_audio_mixer import BaseAudioMixer
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    FilterControlFrame,
    FilterEnableFrame,
    FilterUpdateSettingsFrame,
    Frame,
    FunctionCallInProgressFrame,
    HeartbeatFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    MixerControlFrame,
    MixerEnableFrame,
    MixerUpdateSettingsFrame,
    OutputAudioRawFrame,
    OutputDTMFFrame,
    OutputDTMFUrgentFrame,
    OutputImageRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    SpeechOutputAudioRawFrame,
    SpriteFrame,
    StartFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    VolumeFrame,
    VolumeGainFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.tests.utils import run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import TaskManager


class _PassthroughMixer(BaseAudioMixer):
    """Minimal mixer that returns the input audio unchanged."""

    async def start(self, sample_rate: int):
        pass

    async def stop(self):
        pass

    async def process_frame(self, frame: MixerControlFrame):
        pass

    async def mix(self, audio: bytes) -> bytes:
        return audio


class _RecordingMixer(_PassthroughMixer):
    """Mixer that records its control frames and the bot audio it mixes, in order."""

    def __init__(self):
        self.calls: list[str | MixerControlFrame] = []

    async def process_frame(self, frame: MixerControlFrame):
        self.calls.append(frame)

    async def mix(self, audio: bytes) -> bytes:
        # Skip the silent chunks mixed on each pass with an empty queue.
        if any(audio):
            self.calls.append(_fingerprint(audio))
        return audio


class _InvertingFilter(BaseAudioFilter):
    """Filter that inverts every byte and records its calls in order."""

    def __init__(self):
        self.sample_rate = 0
        self.stops = 0
        self.calls: list[str | FilterControlFrame] = []

    async def start(self, sample_rate: int):
        self.sample_rate = sample_rate

    async def stop(self):
        self.stops += 1

    async def process_frame(self, frame: FilterControlFrame):
        self.calls.append(frame)

    async def filter(self, audio: bytes) -> bytes:
        self.calls.append(_fingerprint(audio))
        return _inverted(audio)


def _inverted(audio: bytes) -> bytes:
    return bytes(b ^ 0xFF for b in audio)


def _fingerprint(audio: bytes) -> str:
    """Name a chunk by its length and hash, so a failed comparison prints short."""
    return f"{len(audio)}:{hashlib.sha256(audio).hexdigest()[:12]}"


def _new_transport(
    mixer: BaseAudioMixer | None = None,
    audio_out_sample_rate: int | None = None,
    audio_filter: BaseAudioFilter | None = None,
    audio_out_volume: float = 1.0,
    audio_out_channels: int = 1,
) -> BaseOutputTransport:
    params = TransportParams(
        audio_out_enabled=True,
        audio_out_channels=audio_out_channels,
        audio_out_mixer=mixer,
        audio_out_filter=audio_filter,
        audio_out_sample_rate=audio_out_sample_rate,
        audio_out_volume=audio_out_volume,
    )
    transport = BaseOutputTransport(params)
    transport.push_frame = AsyncMock()
    transport.write_frame = AsyncMock(return_value=True)
    return transport


async def _make_transport(**kwargs) -> BaseOutputTransport:
    transport = _new_transport(**kwargs)
    await _start_transport(transport)
    return transport


def _written_audio(transport: BaseOutputTransport) -> list[OutputAudioRawFrame]:
    calls = transport.write_frame.call_args_list
    return [call.args[0] for call in calls if isinstance(call.args[0], OutputAudioRawFrame)]


def _pushed(transport: BaseOutputTransport) -> list[Frame]:
    return [call.args[0] for call in transport.push_frame.call_args_list]


def _bot_speaking(transport: BaseOutputTransport) -> bool:
    """Whether the last bot speaking frame the transport pushed says it started."""
    for frame in reversed(_pushed(transport)):
        if isinstance(frame, BotStartedSpeakingFrame):
            return True
        if isinstance(frame, BotStoppedSpeakingFrame):
            return False
    return False


async def _start_transport(transport: BaseOutputTransport) -> set[asyncio.Task]:
    """Start the transport and return the tasks it starts once it's ready to stream."""
    task_manager = TaskManager()
    clock = SystemClock()
    clock.start()
    await transport.setup(
        FrameProcessorSetup(
            clock=clock,
            task_manager=task_manager,
            pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
        )
    )
    start_frame = StartFrame(audio_out_sample_rate=16000)
    await transport.process_frame(start_frame, FrameDirection.DOWNSTREAM)
    tasks_before_ready = set(task_manager.current_tasks())
    await transport.set_transport_ready(start_frame)
    return set(task_manager.current_tasks()) - tasks_before_ready


class TestBaseOutputTransportInterruptions(unittest.IsolatedAsyncioTestCase):
    async def _make_transport(self, mixer: BaseAudioMixer | None = None) -> BaseOutputTransport:
        return await _make_transport(mixer=mixer)

    def _delivered_text(self, transport: BaseOutputTransport) -> list[str]:
        return [frame.text for frame in _pushed(transport) if isinstance(frame, TTSTextFrame)]

    async def _wait_for_text(self, transport: BaseOutputTransport, text: str):
        while text not in self._delivered_text(transport):
            await asyncio.sleep(0.01)

    async def test_uninterruptible_audio_write_finishes_after_interruption(self):
        transport = await self._make_transport()
        entered = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def write(frame):
            if not isinstance(frame, OutputAudioRawFrame):
                return True
            entered.set()
            await release.wait()
            finished.set()
            return True

        transport.write_frame.side_effect = write
        try:
            frame = TTSAudioRawFrame(b"\x01" * transport.audio_chunk_size, transport.sample_rate, 1)
            frame.interruptible = False
            await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.wait_for(entered.wait(), timeout=1)
            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            release.set()
            await asyncio.wait_for(finished.wait(), timeout=1)
        finally:
            release.set()
            await transport.cancel(CancelFrame())

    async def test_interruption_preserves_waiting_and_queued_uninterruptible_text(self):
        for interruptible in (True, False):
            with self.subTest(interruptible=interruptible):
                transport = await self._make_transport()
                try:
                    now = transport.get_clock().get_time()
                    first = TTSTextFrame("first", "sentence")
                    first.interruptible = interruptible
                    first.pts = now + 100_000_000
                    kept = TTSTextFrame("kept", "sentence")
                    kept.interruptible = False
                    kept.pts = now + 120_000_000
                    dropped = TTSTextFrame("dropped", "sentence")
                    dropped.pts = now + 130_000_000
                    for frame in (first, kept, dropped):
                        await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
                    # The clock is waiting to push the first frame.
                    await asyncio.sleep(0.01)
                    self.assertEqual(self._delivered_text(transport), [])

                    await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
                    await asyncio.wait_for(self._wait_for_text(transport, "kept"), timeout=1)
                    # Past the time of the last frame.
                    await asyncio.sleep(0.05)
                    self.assertEqual(
                        self._delivered_text(transport),
                        ["kept"] if interruptible else ["first", "kept"],
                    )
                finally:
                    await transport.cancel(CancelFrame())

    async def test_interruption_keeps_uninterruptible_leftover_audio_and_bot_speaking(self):
        transport = await self._make_transport()
        try:
            chunk_size = transport.audio_chunk_size

            # A chunk and a half of uninterruptible audio, then a bit of normal audio:
            # one chunk plays and the rest waits in the buffer.
            uninterruptible = TTSAudioRawFrame(
                b"\x01" * (chunk_size * 3 // 2), transport.sample_rate, 1
            )
            uninterruptible.interruptible = False
            normal = TTSAudioRawFrame(b"\x02" * (chunk_size // 4), transport.sample_rate, 1)
            await transport.process_frame(uninterruptible, FrameDirection.DOWNSTREAM)
            await transport.process_frame(normal, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.05)
            pushed = [type(frame) for frame in _pushed(transport)]
            self.assertIn(BotStartedSpeakingFrame, pushed)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

            # The bot is still speaking.
            pushed = [type(frame) for frame in _pushed(transport)]
            self.assertNotIn(BotStoppedSpeakingFrame, pushed)

            # The uninterruptible speech ends: its leftover audio plays, without the
            # normal audio, and the bot stops speaking.
            await transport.process_frame(TTSStoppedFrame(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.05)

            written = b"".join(frame.audio for frame in _written_audio(transport))
            self.assertEqual(written, uninterruptible.audio + b"\x00" * (chunk_size // 2))
            pushed = [type(frame) for frame in _pushed(transport)]
            self.assertIn(BotStoppedSpeakingFrame, pushed)
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_stops_bot_speaking_with_only_uninterruptible_control_frames(self):
        transport = await self._make_transport()
        release = asyncio.Event()

        async def write(frame):
            if isinstance(frame, OutputAudioRawFrame):
                await release.wait()
            return True

        transport.write_frame.side_effect = write
        try:
            # The bot is speaking, with more audio and a function call (an
            # uninterruptible control frame) queued behind it.
            audio = TTSAudioRawFrame(
                b"\x01" * (transport.audio_chunk_size * 2), transport.sample_rate, 1
            )
            await transport.process_frame(audio, FrameDirection.DOWNSTREAM)
            function_call = FunctionCallInProgressFrame(
                function_name="get_weather", tool_call_id="1", arguments={}
            )
            await transport.process_frame(function_call, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.01)
            pushed = [type(frame) for frame in _pushed(transport)]
            self.assertIn(BotStartedSpeakingFrame, pushed)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

            # There's no audio left to play, so the bot stops speaking.
            pushed = [type(frame) for frame in _pushed(transport)]
            self.assertIn(BotStoppedSpeakingFrame, pushed)

            # The function call is kept, and goes on once the write in progress ends.
            release.set()
            await asyncio.sleep(0.05)
            self.assertIn(function_call, _pushed(transport))
        finally:
            release.set()
            await transport.cancel(CancelFrame())

    async def test_interruption_with_mixer_keeps_audio_task_and_mixer_output(self):
        transport = _new_transport(mixer=_PassthroughMixer())
        tasks = await _start_transport(transport)
        try:
            self.assertTrue(tasks)

            # Mixer-only frames flow while the queue is empty.
            await asyncio.sleep(0.1)
            self.assertGreater(transport.write_frame.call_count, 0)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

            # The tasks the transport started are not cancelled and not recreated.
            self.assertFalse(any(task.done() for task in tasks))

            # Mixer frames keep flowing across the interruption.
            count_after_interruption = transport.write_frame.call_count
            await asyncio.sleep(0.1)
            self.assertGreater(transport.write_frame.call_count, count_after_interruption)
            self.assertFalse(any(task.done() for task in tasks))
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_without_mixer_keeps_audio_task(self):
        transport = _new_transport(mixer=None)
        tasks = await _start_transport(transport)
        try:
            self.assertTrue(tasks)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.01)

            self.assertFalse(any(task.done() for task in tasks))
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_with_mixer_still_discards_queued_bot_audio(self):
        transport = await self._make_transport(mixer=_PassthroughMixer())
        write_started = asyncio.Event()
        release_write = asyncio.Event()

        async def slow_write(frame):
            write_started.set()
            await release_write.wait()
            return True

        try:
            # Pause the audio task with a slow write, so the queued bot audio
            # can't be consumed before the interruption arrives.
            transport.write_frame = AsyncMock(side_effect=slow_write)
            await write_started.wait()

            # Queue bot audio (one full chunk) behind the in-flight write.
            bot_audio = OutputAudioRawFrame(
                audio=b"\x01\x02" * (transport.audio_chunk_size // 2),
                sample_rate=transport.sample_rate,
                num_channels=1,
            )
            await transport.process_frame(bot_audio, FrameDirection.DOWNSTREAM)
            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            release_write.set()
            await asyncio.sleep(0.1)

            # The queued bot audio was dropped, while the mixer kept writing.
            written = [frame.audio for frame in _written_audio(transport)]
            self.assertGreater(len(written), 1)
            self.assertNotIn(bot_audio.audio, written)
        finally:
            release_write.set()
            await transport.cancel(CancelFrame())


class TestBaseOutputTransportChunkInterruptibility(unittest.IsolatedAsyncioTestCase):
    """A chunk cut from the audio buffer keeps the ``interruptible`` flag of the audio it holds."""

    async def test_chunks_carry_the_flag_of_their_audio(self):
        transport = await _make_transport(mixer=None)
        try:
            chunk_size = transport.audio_chunk_size
            half = chunk_size // 2

            def frame(audio: bytes, *, interruptible: bool) -> TTSAudioRawFrame:
                f = TTSAudioRawFrame(
                    audio=audio, sample_rate=transport.sample_rate, num_channels=1, context_id="ctx"
                )
                f.interruptible = interruptible
                return f

            # One uninterruptible chunk, then a chunk that spans an uninterruptible
            # frame and a plain one, then a plain chunk.
            for f in (
                frame(b"\x01" * chunk_size, interruptible=False),
                frame(b"\x02" * half, interruptible=False),
                frame(b"\x03" * half, interruptible=True),
                frame(b"\x04" * chunk_size, interruptible=True),
            ):
                await transport.process_frame(f, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            written = _written_audio(transport)
            self.assertEqual([w.interruptible for w in written], [False, False, True])
        finally:
            await transport.cancel(CancelFrame())


class TestBaseOutputTransportAudioBuffering(unittest.IsolatedAsyncioTestCase):
    """Test for the trailing-partial-chunk audio buffer.

    ``MediaSender`` only enqueues complete ``audio_chunk_size``
    chunks (see ``handle_audio_frame``); whatever hasn't reached a full chunk
    stays buffered. When ``TTSStoppedFrame`` arrives, that leftover audio is
    padded with silence to a full chunk and queued for playback (see
    ``handle_tts_stopped``), instead of being silently discarded.
    """

    async def test_tts_stopped_frame_flushes_partial_chunk_padded_with_silence(self):
        transport = await _make_transport(mixer=None)
        try:
            chunk_size = transport.audio_chunk_size

            # A full chunk: gets queued and played immediately, and marks the
            # bot as speaking so `_bot_stopped_speaking` won't just no-op.
            full_audio = b"\x01\x02" * (chunk_size // 2)
            full_chunk = TTSAudioRawFrame(
                audio=full_audio,
                sample_rate=transport.sample_rate,
                num_channels=1,
                context_id="ctx1",
            )
            await transport.process_frame(full_chunk, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            self.assertIn(BotStartedSpeakingFrame, [type(frame) for frame in _pushed(transport)])

            written = b"".join(frame.audio for frame in _written_audio(transport))
            self.assertEqual(written, full_audio)

            # Trailing audio that doesn't fill up a whole chunk, like the last
            # bit of a TTS turn typically would.
            partial_len = chunk_size // 2
            partial_audio = b"\x03\x04" * (partial_len // 2)
            partial_chunk = TTSAudioRawFrame(
                audio=partial_audio,
                sample_rate=transport.sample_rate,
                num_channels=1,
                context_id="ctx1",
            )
            await transport.process_frame(partial_chunk, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            # It's sitting in the buffer, not yet written.
            written = b"".join(frame.audio for frame in _written_audio(transport))
            self.assertEqual(written, full_audio)

            # TTSStoppedFrame marks the end of the turn: the leftover audio
            # should be padded with silence and flushed, not discarded.
            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx1"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.1)

            # Everything written to the transport across both calls: the
            # first full chunk, followed by the flushed partial chunk once
            # it's been padded out to `chunk_size` with silence.
            written = b"".join(frame.audio for frame in _written_audio(transport))
            silence_padding = b"\x00" * (chunk_size - partial_len)
            expected = full_audio + partial_audio + silence_padding
            self.assertEqual(written, expected)

            # The flush drains the buffer, so the next turn starts with its own audio.
            await transport.process_frame(full_chunk, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            written = b"".join(frame.audio for frame in _written_audio(transport))
            self.assertEqual(written, expected + full_audio)
        finally:
            await transport.cancel(CancelFrame())

    async def test_flushed_partial_chunk_keeps_the_channel_count_of_its_audio(self):
        transport = await _make_transport(audio_out_channels=2)
        try:
            chunk_size = transport.audio_chunk_size

            # Mono audio, one and a half chunks long: one whole chunk and a
            # leftover that the end of the turn pads.
            audio = b"\x01\x02" * (chunk_size * 3 // 4)
            await transport.process_frame(
                TTSAudioRawFrame(
                    audio=audio,
                    sample_rate=transport.sample_rate,
                    num_channels=1,
                    context_id="ctx1",
                ),
                FrameDirection.DOWNSTREAM,
            )
            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx1"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.1)

            written = _written_audio(transport)
            self.assertEqual([len(frame.audio) for frame in written], [chunk_size, chunk_size])
            self.assertEqual([frame.num_channels for frame in written], [1, 1])
        finally:
            await transport.cancel(CancelFrame())

    async def test_tts_stopped_frame_for_short_turn_signals_bot_speaking(self):
        """A turn whose entire audio never fills one chunk must still flush
        as the frame type it was buffered from (e.g. `TTSAudioRawFrame`), so
        that bot-speaking tracking (which dispatches on frame type) still
        fires for it, instead of silently skipping start/stop speaking
        events.
        """
        transport = await _make_transport(mixer=None)
        try:
            chunk_size = transport.audio_chunk_size

            # Audio shorter than a single chunk: never queued by
            # `handle_audio_frame`, only ever sitting in the buffer.
            partial_audio = b"\x03\x04" * (chunk_size // 4)
            partial_chunk = TTSAudioRawFrame(
                audio=partial_audio,
                sample_rate=transport.sample_rate,
                num_channels=1,
                context_id="ctx1",
            )
            await transport.process_frame(partial_chunk, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            self.assertEqual(_written_audio(transport), [])
            self.assertNotIn(BotStartedSpeakingFrame, [type(frame) for frame in _pushed(transport)])

            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx1"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.1)

            # The flushed frame must be written as the buffered frame's
            # original type, not a generic `OutputAudioRawFrame`, so that bot
            # speaking tracking (which dispatches on frame type) recognizes it.
            written_frame = _written_audio(transport)[0]
            self.assertIsInstance(written_frame, TTSAudioRawFrame)
            silence_padding = b"\x00" * (chunk_size - len(partial_audio))
            self.assertEqual(written_frame.audio, partial_audio + silence_padding)

            # Bot started and stopped speaking events must have fired even
            # though no full chunk was ever queued for this turn.
            pushed_types = [call.args[0].__class__ for call in transport.push_frame.call_args_list]
            self.assertIn(BotStartedSpeakingFrame, pushed_types)
            self.assertIn(BotStoppedSpeakingFrame, pushed_types)
        finally:
            await transport.cancel(CancelFrame())


async def _make_wedging_transport(write_frame: AsyncMock, *, timeout: float) -> BaseOutputTransport:
    params = TransportParams(
        audio_out_enabled=True,
        audio_out_end_silence_secs=0,
        write_timeout_secs=timeout,
    )
    transport = BaseOutputTransport(params)
    transport.push_frame = AsyncMock()
    transport.write_frame = write_frame

    await transport.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
        )
    )
    start_frame = StartFrame(audio_out_sample_rate=16000)
    await transport.process_frame(start_frame, FrameDirection.DOWNSTREAM)
    await transport.set_transport_ready(start_frame)
    return transport


def _one_second_of_audio() -> OutputAudioRawFrame:
    # 16kHz, 16-bit mono, which the sender splits into 40ms chunks.
    return OutputAudioRawFrame(audio=b"\x00" * 16000 * 2, sample_rate=16000, num_channels=1)


class TestBaseOutputTransportWriteTimeout(unittest.IsolatedAsyncioTestCase):
    """A peer that stops reading blocks the write on buffers that never drain."""

    async def test_end_frame_still_reaches_downstream(self):
        """`process_frame` pushes the EndFrame only after `stop()` returns."""
        never_returns = asyncio.Event()

        async def wedged(_frame):
            await never_returns.wait()
            return True

        transport = await _make_wedging_transport(AsyncMock(side_effect=wedged), timeout=0.5)
        await transport.process_frame(_one_second_of_audio(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.1)

        end_frame = EndFrame()
        await asyncio.wait_for(
            transport.process_frame(end_frame, FrameDirection.DOWNSTREAM), timeout=10.0
        )

        pushed = [call.args[0] for call in transport.push_frame.call_args_list]
        self.assertIn(end_frame, pushed)

    async def test_peer_is_written_off_once(self):
        """Paying the timeout per queued frame would hang shutdown by a slower route."""
        never_returns = asyncio.Event()

        async def wedged(_frame):
            await never_returns.wait()
            return True

        write = AsyncMock(side_effect=wedged)
        transport = await _make_wedging_transport(write, timeout=0.3)

        # A second of audio is 25 chunks, so a per-frame timeout would show up here.
        await transport.process_frame(_one_second_of_audio(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(1.0)

        self.assertEqual(write.call_count, 1)
        self.assertFalse(transport.is_usable)

    async def test_slow_write_within_the_bound_is_not_cut_short(self):
        """Long playout is legitimately slow; only a stalled write is written off."""

        async def slow(_frame):
            await asyncio.sleep(0.05)
            return True

        write = AsyncMock(side_effect=slow)
        transport = await _make_wedging_transport(write, timeout=1.0)

        await transport.process_frame(_one_second_of_audio(), FrameDirection.DOWNSTREAM)
        await asyncio.wait_for(
            transport.process_frame(EndFrame(), FrameDirection.DOWNSTREAM), timeout=30.0
        )

        # A second of audio is ~25 chunks; a written-off peer would show one
        # write, so the exact count (resampling shifts it) doesn't matter.
        self.assertGreater(write.call_count, 20)
        self.assertTrue(transport.is_usable)

    async def test_a_stuck_write_of_any_frame_writes_off_the_peer(self):
        never_returns = asyncio.Event()

        async def wedged(_frame):
            await never_returns.wait()
            return True

        write = AsyncMock(side_effect=wedged)
        transport = await _make_wedging_transport(write, timeout=0.3)

        message = OutputTransportMessageUrgentFrame(message={"hello": "world"})
        await asyncio.wait_for(
            transport.process_frame(message, FrameDirection.DOWNSTREAM), timeout=5.0
        )
        await transport.process_frame(_one_second_of_audio(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.3)

        write.assert_awaited_once_with(message)
        self.assertFalse(transport.is_usable)

    def test_deprecated_audio_out_write_timeout_secs_sets_write_timeout_secs(self):
        with self.assertWarns(DeprecationWarning):
            params = TransportParams(audio_out_write_timeout_secs=3.0)

        self.assertEqual(params.write_timeout_secs, 3.0)


class TestBaseOutputTransportResampling(unittest.IsolatedAsyncioTestCase):
    """Tests for audio that has to be resampled to the transport's output rate.

    ``MediaSender`` resamples on arrival, ahead of the paced ``_audio_queue``,
    so it sits idle whenever TTS delivers audio in bursts. Its resampler must
    therefore keep the audio held in its filter across those pauses, and give
    it up only when the speech run actually ends.
    """

    TTS_RATE = 16000
    OUT_RATE = 8000

    def _tts_frames(self, sample_count: int, chunk_samples: int = 640):
        """Split a ramp of TTS-rate audio into frames, as a TTS service would."""
        audio = bytes(
            b for i in range(sample_count) for b in (i % 251).to_bytes(2, "little", signed=False)
        )
        chunk = chunk_samples * 2
        return [
            TTSAudioRawFrame(
                audio=audio[offset : offset + chunk],
                sample_rate=self.TTS_RATE,
                num_channels=1,
                context_id="ctx1",
            )
            for offset in range(0, len(audio), chunk)
        ]

    def _constant_frames(self, value: int, sample_count: int, chunk_samples: int = 640):
        """TTS frames holding a constant level, so leftovers are easy to spot."""
        audio = int(value).to_bytes(2, "little", signed=True) * sample_count
        chunk = chunk_samples * 2
        return [
            TTSAudioRawFrame(
                audio=audio[offset : offset + chunk],
                sample_rate=self.TTS_RATE,
                num_channels=1,
                context_id="ctx1",
            )
            for offset in range(0, len(audio), chunk)
        ]

    def _written(self, transport) -> bytes:
        return b"".join(frame.audio for frame in _written_audio(transport))

    async def test_delivery_pause_does_not_drop_audio(self):
        """A pause between TTS chunks must not cost any audio.

        The resampler runs ahead of playback, so a gap between two chunks says
        nothing about the stream: the audio either side of it is one utterance,
        and all of it has to reach the transport.
        """
        transport = await _make_transport(audio_out_sample_rate=self.OUT_RATE)
        try:
            in_samples = 16000

            for index, frame in enumerate(self._tts_frames(sample_count=in_samples)):
                if index == 12:
                    # A delivery pause longer than the resampler's inactivity
                    # timeout, e.g. a TTS round trip between two sentences.
                    await asyncio.sleep(0.3)
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)

            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx1"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.2)

            # Every input sample reaches the transport, followed by the few
            # milliseconds the resampler's filter delays the audio by, and the
            # silence the last partial chunk is padded with: at most one chunk.
            expected = in_samples * self.OUT_RATE // self.TTS_RATE
            written = len(self._written(transport)) // 2
            self.assertGreaterEqual(written, expected)
            self.assertLessEqual(written, expected + transport.audio_chunk_size // 2)
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_does_not_replay_aborted_audio(self):
        """Audio cut short is dropped, not carried into what the bot says next."""
        transport = await _make_transport(audio_out_sample_rate=self.OUT_RATE)
        try:
            for frame in self._constant_frames(8000, 8000):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            self.assertIn(BotStartedSpeakingFrame, [type(frame) for frame in _pushed(transport)])

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            already_written = len(_written_audio(transport))

            # The next turn is entirely negative. The resampler's filter rings
            # by up to about a tenth of a sudden step, while audio left over
            # from the turn that was cut short would come back near +8000.
            for frame in self._constant_frames(-8000, 8000):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx1"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.2)

            after = b"".join(frame.audio for frame in _written_audio(transport)[already_written:])
            samples = np.frombuffer(after, dtype=np.int16)
            self.assertGreater(len(samples), 0)
            self.assertLess(int(samples.max()), 8000 // 4)
        finally:
            await transport.cancel(CancelFrame())

    def _protected_frames(self, value: int, sample_count: int):
        frames = self._constant_frames(value, sample_count)
        for frame in frames:
            frame.interruptible = False
        return frames

    async def _make_paced_transport(self):
        """A transport whose writes take as long as the audio they play."""
        transport = await _make_transport(audio_out_sample_rate=self.OUT_RATE)

        async def write_frame(frame):
            if isinstance(frame, OutputAudioRawFrame):
                await asyncio.sleep(len(frame.audio) / 2 / self.OUT_RATE)
            return True

        transport.write_frame = AsyncMock(side_effect=write_frame)
        return transport

    async def _wait_for_written(self, transport, frame):
        """Wait until the transport has written ``frame``.

        A TTSStoppedFrame is written after the audio queued ahead of it, so
        its write means that audio has played.
        """
        async with asyncio.timeout(2):
            while not any(call.args[0] is frame for call in transport.write_frame.call_args_list):
                await asyncio.sleep(0.005)

    def _samples(self, transport, start: int = 0) -> np.ndarray:
        audio = b"".join(frame.audio for frame in _written_audio(transport)[start:])
        return np.frombuffer(audio, dtype=np.int16)

    async def test_interruption_keeps_the_end_of_uninterruptible_audio(self):
        """The end of uninterruptible audio still in the resampler survives an interruption.

        The resampler holds back the end of the audio it was last fed, so when
        interruptible audio follows uninterruptible audio, that end must stay
        with the uninterruptible audio rather than be dropped with what follows.
        """
        transport = await self._make_paced_transport()
        try:
            protected_samples = 3200
            for frame in self._protected_frames(8000, protected_samples):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            for frame in self._constant_frames(-8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            stop = TTSStoppedFrame(context_id="ctx1")
            await transport.process_frame(stop, FrameDirection.DOWNSTREAM)
            await self._wait_for_written(transport, stop)

            # All of the uninterruptible audio plays. Of the rest, only what
            # shares a chunk with the end of the uninterruptible audio does.
            samples = self._samples(transport)
            expected = protected_samples * self.OUT_RATE // self.TTS_RATE
            self.assertGreaterEqual(int(np.sum(samples > 4000)), expected - 8)
            self.assertLess(int(np.sum(samples < -4000)), transport.audio_chunk_size // 2)
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_with_uninterruptible_audio_left_drops_resampled_audio(self):
        """Interrupted audio in the resampler is dropped while uninterruptible audio plays.

        The bot keeps speaking through the uninterruptible audio, so the end of
        the interrupted audio has to leave the resampler at the interruption
        rather than come out ahead of the next audio.
        """
        transport = await self._make_paced_transport()
        try:
            for frame in self._protected_frames(8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            # The uninterruptible speech ends before the interrupted speech
            # starts, so no chunk holds both.
            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx1"), FrameDirection.DOWNSTREAM
            )
            for frame in self._constant_frames(-8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)

            # The interruption has to arrive once playback has started.
            async with asyncio.timeout(1):
                while not _bot_speaking(transport):
                    await asyncio.sleep(0)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            self.assertTrue(_bot_speaking(transport))

            for frame in self._constant_frames(8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            stop = TTSStoppedFrame(context_id="ctx1")
            await transport.process_frame(stop, FrameDirection.DOWNSTREAM)
            await self._wait_for_written(transport, stop)

            self.assertEqual(int(np.sum(self._samples(transport) < -4000)), 0)
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_before_playback_drops_resampled_audio(self):
        """Interrupted audio in the resampler is dropped even if none of it played.

        Audio shorter than a chunk never reaches playback, so the bot never
        starts speaking, and the interruption has to clear the resampler itself.
        """
        transport = await _make_transport(audio_out_sample_rate=self.OUT_RATE)
        try:
            for frame in self._constant_frames(20000, 96):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            self.assertFalse(_written_audio(transport))
            self.assertFalse(_bot_speaking(transport))

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

            for frame in self._constant_frames(0, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            stop = TTSStoppedFrame(context_id="ctx1")
            await transport.process_frame(stop, FrameDirection.DOWNSTREAM)
            await self._wait_for_written(transport, stop)

            samples = self._samples(transport)
            self.assertGreater(len(samples), 0)
            self.assertEqual(int(np.max(np.abs(samples))), 0)
        finally:
            await transport.cancel(CancelFrame())

    async def test_flag_change_keeps_the_audio_continuous(self):
        """Audio that changes flag mid-stream is resampled as one stream.

        Uninterruptible audio followed straight by interruptible audio at the
        same level plays at that level throughout, and each chunk is marked
        with the flag of the audio it holds.
        """
        transport = await _make_transport(audio_out_sample_rate=self.OUT_RATE)
        try:
            for frame in self._protected_frames(8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            for frame in self._constant_frames(8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            stop = TTSStoppedFrame(context_id="ctx1")
            await transport.process_frame(stop, FrameDirection.DOWNSTREAM)
            await self._wait_for_written(transport, stop)

            # Away from where the filter starts and ends, the level holds.
            samples = self._samples(transport)
            self.assertGreater(int(samples[200:3000].min()), 7200)

            # The flag changes 1600 samples in, which reaches the output a few
            # milliseconds later: inside the sixth chunk, which is kept.
            chunk_samples = transport.audio_chunk_size // 2
            self.assertEqual(1600 // chunk_samples, 5)
            flags = [frame.interruptible for frame in _written_audio(transport)]
            self.assertEqual(flags[:6], [False] * 6)
            self.assertTrue(all(flags[6:]))
            self.assertGreater(len(flags), 6)
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_drops_interruptible_audio_held_before_uninterruptible_audio(self):
        """The end of interrupted audio still in the resampler is dropped.

        When uninterruptible audio follows interruptible audio, the end of the
        interruptible audio comes out of the resampler with the first of the
        uninterruptible audio. An interruption that arrives before all of it
        has come out still drops it.
        """
        transport = await self._make_paced_transport()
        try:
            for frame in self._constant_frames(-8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            # Too short to bring out all of the interruptible audio held back.
            for frame in self._protected_frames(8000, 32):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            for frame in self._protected_frames(8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            stop = TTSStoppedFrame(context_id="ctx1")
            await transport.process_frame(stop, FrameDirection.DOWNSTREAM)
            await self._wait_for_written(transport, stop)

            # Of the interrupted audio, only the chunk that was playing when
            # the interruption came may play.
            samples = self._samples(transport)
            self.assertGreaterEqual(int(np.sum(samples > 4000)), 1600 - 8)
            interrupted = np.flatnonzero(samples < -4000)
            if len(interrupted):
                self.assertLess(int(interrupted.max()), transport.audio_chunk_size // 2)
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_plays_the_end_of_uninterruptible_audio_without_a_stop_frame(self):
        """The end of uninterruptible audio plays at the interruption, not at a later frame.

        The uninterruptible audio is over once interruptible audio follows it,
        so what is left of it plays at the interruption, even when no
        TTSStoppedFrame ends it.
        """
        transport = await self._make_paced_transport()
        try:
            # Exactly five chunks, then too little interruptible audio to bring
            # out the end of the uninterruptible audio held back.
            for frame in self._protected_frames(8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            for frame in self._constant_frames(-8000, 32):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            async with asyncio.timeout(1):
                while len(_written_audio(transport)) < 6:
                    await asyncio.sleep(0.005)

            last = np.frombuffer(_written_audio(transport)[5].audio, dtype=np.int16)
            self.assertFalse(_written_audio(transport)[5].interruptible)
            self.assertGreater(int(np.sum(last > 4000)), 0)
            self.assertEqual(int(np.sum(last < -4000)), 0)
        finally:
            await transport.cancel(CancelFrame())

    async def _play_protected_audio(self, *, interrupt: bool) -> np.ndarray:
        """Play uninterruptible audio that fills whole chunks, then end it.

        Once every chunk has played, only the few milliseconds the resampler
        holds back are left, and the TTSStoppedFrame that plays them hasn't
        arrived yet.
        """
        transport = await self._make_paced_transport()
        try:
            # 3200 samples at 16 kHz are 1600 at 8 kHz: exactly five chunks.
            self.assertEqual(1600 % (transport.audio_chunk_size // 2), 0)
            for frame in self._protected_frames(8000, 3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            async with asyncio.timeout(1):
                while len(_written_audio(transport)) < 5:
                    await asyncio.sleep(0.005)
            await asyncio.sleep(0.05)

            if interrupt:
                await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            stop = TTSStoppedFrame(context_id="ctx1")
            await transport.process_frame(stop, FrameDirection.DOWNSTREAM)
            await self._wait_for_written(transport, stop)
            return self._samples(transport)
        finally:
            await transport.cancel(CancelFrame())

    async def test_interruption_keeps_uninterruptible_audio_left_in_the_resampler(self):
        """Uninterruptible audio held only in the resampler plays after an interruption.

        With every chunk already played, the resampler still holds the end of
        the audio, so the bot is still speaking and that end plays.
        """
        expected = await self._play_protected_audio(interrupt=False)
        samples = await self._play_protected_audio(interrupt=True)
        self.assertGreater(len(expected), 1600)
        np.testing.assert_array_equal(samples, expected)

    async def test_interruption_stops_the_bot_with_only_non_tts_audio_in_the_resampler(self):
        """Speech other than TTS held only in the resampler doesn't keep the bot speaking.

        No TTSStoppedFrame ends such speech, so what the resampler holds of it
        would never play, and the bot stops speaking at the interruption.
        """
        transport = await self._make_paced_transport()
        try:
            # 3200 samples at 16 kHz are 1600 at 8 kHz: exactly five chunks.
            audio = (8000).to_bytes(2, "little", signed=True) * 640
            for _ in range(5):
                frame = SpeechOutputAudioRawFrame(audio, self.TTS_RATE, 1)
                frame.interruptible = False
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            async with asyncio.timeout(1):
                while len(_written_audio(transport)) < 5:
                    await asyncio.sleep(0.005)
            await asyncio.sleep(0.05)
            self.assertTrue(_bot_speaking(transport))

            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

            self.assertFalse(_bot_speaking(transport))
        finally:
            await transport.cancel(CancelFrame())

    async def test_a_turn_without_audio_writes_nothing(self):
        """A TTS turn that produced no audio writes nothing and starts no bot turn.

        The end of every TTS turn flushes the resampler, which has to give back
        nothing when no audio went in since the last flush.
        """
        transport = await _make_transport(audio_out_sample_rate=self.OUT_RATE)
        try:
            for frame in self._tts_frames(sample_count=3200):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx1"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.8)
            written = self._written(transport)
            pushed = len(transport.push_frame.call_args_list)

            await transport.process_frame(
                TTSStartedFrame(context_id="ctx2"), FrameDirection.DOWNSTREAM
            )
            await transport.process_frame(
                TTSStoppedFrame(context_id="ctx2"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.8)

            self.assertEqual(self._written(transport), written)
            bot_frames = [
                call.args[0]
                for call in transport.push_frame.call_args_list[pushed:]
                if isinstance(call.args[0], (BotStartedSpeakingFrame, BotStoppedSpeakingFrame))
            ]
            self.assertEqual(bot_frames, [])
        finally:
            await transport.cancel(CancelFrame())

    async def test_resampling_is_logged_once(self):
        """The resample log line shows up once, never for a match."""
        sink = io.StringIO()
        handler_id = logger.add(sink, level="DEBUG", format="{message}")
        transport = await _make_transport(audio_out_sample_rate=self.OUT_RATE)
        try:
            frames = self._tts_frames(sample_count=3200)
            matching = [
                TTSAudioRawFrame(
                    audio=frame.audio,
                    sample_rate=self.OUT_RATE,
                    num_channels=1,
                    context_id="ctx1",
                )
                for frame in frames
            ]
            for frame in frames + matching + frames:
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)

            output = sink.getvalue()
            self.assertEqual(
                output.count(
                    f"resampling output audio from {self.TTS_RATE} Hz to {self.OUT_RATE} Hz"
                ),
                1,
            )
            self.assertNotIn(f"resampling output audio from {self.OUT_RATE} Hz", output)
            self.assertIn(
                f"output audio sample rate {self.OUT_RATE} Hz (from transport params)", output
            )
        finally:
            await transport.cancel(CancelFrame())
            logger.remove(handler_id)


class TestBaseOutputTransportAudioFilter(unittest.IsolatedAsyncioTestCase):
    """The output filter runs on the audio the pipeline sends, before it is written."""

    def _audio(self, transport: BaseOutputTransport, fill: int = 1) -> OutputAudioRawFrame:
        """One chunk of audio, every byte set to ``fill``."""
        return OutputAudioRawFrame(
            audio=bytes([fill]) * transport.audio_chunk_size,
            sample_rate=transport.sample_rate,
            num_channels=1,
        )

    def _written(self, transport: BaseOutputTransport) -> list[str]:
        return [_fingerprint(frame.audio) for frame in _written_audio(transport)]

    async def test_transport_writes_the_filtered_audio(self):
        audio_filter = _InvertingFilter()
        transport = await _make_transport(audio_filter=audio_filter)
        try:
            self.assertEqual(audio_filter.sample_rate, transport.sample_rate)

            frame = self._audio(transport)
            audio = frame.audio
            await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            self.assertEqual(self._written(transport), [_fingerprint(_inverted(audio))])
        finally:
            await transport.cleanup()
        self.assertEqual(audio_filter.stops, 1)

    async def test_transport_skips_a_chunk_the_filter_empties(self):
        audio_filter = _InvertingFilter()
        audio_filter.filter = AsyncMock(return_value=b"")
        transport = await _make_transport(audio_filter=audio_filter)
        try:
            await transport.process_frame(self._audio(transport), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(audio_filter.filter.call_count, 1)
            self.assertEqual(self._written(transport), [])
        finally:
            await transport.cancel(CancelFrame())

    async def test_filter_runs_before_the_mixer_and_skips_mixer_audio(self):
        audio_filter = _InvertingFilter()
        mixer = _PassthroughMixer()
        mixer.mix = AsyncMock(side_effect=lambda audio: audio)
        transport = await _make_transport(mixer=mixer, audio_filter=audio_filter)
        try:
            frame = self._audio(transport)
            audio = frame.audio
            await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            # The mixer mixes a silent chunk on each pass with an empty queue,
            # and the filter gets none of them.
            self.assertEqual(audio_filter.calls, [_fingerprint(audio)])
            mixed = [_fingerprint(call.args[0]) for call in mixer.mix.call_args_list]
            self.assertIn(_fingerprint(_inverted(audio)), mixed)
        finally:
            await transport.cancel(CancelFrame())

    async def test_control_frames_reach_the_filter_in_order_with_the_audio(self):
        audio_filter = _InvertingFilter()
        transport = await _make_transport(audio_filter=audio_filter)
        try:
            release_write = asyncio.Event()

            async def held_write(frame):
                await release_write.wait()
                return True

            transport.write_frame = AsyncMock(side_effect=held_write)
            first, second, third = (self._audio(transport, fill) for fill in (1, 2, 3))
            audio = [_fingerprint(frame.audio) for frame in (first, second, third)]
            controls = [FilterEnableFrame(enable=False), FilterUpdateSettingsFrame(settings={})]

            # The first chunk holds the write, so the second chunk is still
            # queued when the control frames arrive.
            await transport.process_frame(first, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            for frame in (second, *controls, third):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            release_write.set()
            await asyncio.sleep(0.1)

            self.assertEqual(audio_filter.calls, [audio[0], audio[1], *controls, audio[2]])
        finally:
            await transport.cancel(CancelFrame())

    async def test_an_interruption_keeps_the_control_frames(self):
        audio_filter = _InvertingFilter()
        transport = await _make_transport(audio_filter=audio_filter)
        try:
            release_write = asyncio.Event()

            async def held_write(frame):
                if isinstance(frame, OutputAudioRawFrame):
                    await release_write.wait()
                return True

            transport.write_frame = AsyncMock(side_effect=held_write)
            first, second = (self._audio(transport, fill) for fill in (1, 2))
            audio = _fingerprint(first.audio)
            controls = [FilterEnableFrame(enable=False), FilterUpdateSettingsFrame(settings={})]

            # The first chunk holds the write, so the control frames and the
            # chunk between them are still queued when the user interrupts.
            await transport.process_frame(first, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            for frame in (controls[0], second, controls[1]):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            release_write.set()
            await asyncio.sleep(0.1)

            self.assertEqual(audio_filter.calls, [audio, *controls])
        finally:
            await transport.cancel(CancelFrame())

    def _errors(self, transport: BaseOutputTransport) -> list[ErrorFrame]:
        return [
            call.args[0]
            for call in transport.push_frame.call_args_list
            if isinstance(call.args[0], ErrorFrame) and call.args[1] == FrameDirection.UPSTREAM
        ]

    async def test_failing_filter_is_reported_and_audio_passes_through(self):
        audio_filter = _InvertingFilter()
        audio_filter.filter = AsyncMock(side_effect=RuntimeError("license rejected"))
        transport = await _make_transport(audio_filter=audio_filter)
        try:
            first, second = self._audio(transport, 1), self._audio(transport, 2)
            audio = [_fingerprint(frame.audio) for frame in (first, second)]
            for frame in (first, second):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(audio_filter.filter.call_count, 1)
            self.assertEqual(self._written(transport), audio)
            errors = self._errors(transport)
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0].exception, RuntimeError)
            self.assertTrue(transport.is_usable)
        finally:
            await transport.cancel(CancelFrame())

    async def test_filter_that_fails_to_start_is_reported_and_never_used(self):
        audio_filter = _InvertingFilter()
        audio_filter.start = AsyncMock(side_effect=RuntimeError("license rejected"))
        audio_filter.filter = AsyncMock(side_effect=AssertionError("filter called"))
        transport = await _make_transport(audio_filter=audio_filter)
        try:
            frame = self._audio(transport)
            audio = frame.audio
            await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            audio_filter.filter.assert_not_called()
            self.assertEqual(self._written(transport), [_fingerprint(audio)])
            self.assertEqual(len(self._errors(transport)), 1)
            self.assertTrue(transport.is_usable)
        finally:
            await transport.cleanup()
        # Stopped anyway, to release whatever start() acquired before failing.
        self.assertEqual(audio_filter.stops, 1)


class TestBaseOutputTransportMixer(unittest.IsolatedAsyncioTestCase):
    """Mixer control frames take effect in order with the audio, then go on."""

    def _audio(self, transport: BaseOutputTransport, fill: int = 1) -> OutputAudioRawFrame:
        """One chunk of audio, every byte set to ``fill``."""
        return OutputAudioRawFrame(
            audio=bytes([fill]) * transport.audio_chunk_size,
            sample_rate=transport.sample_rate,
            num_channels=1,
        )

    async def _hold_writes(self, transport: BaseOutputTransport) -> asyncio.Event:
        """Hold every audio write until the returned event is set."""
        release_write = asyncio.Event()

        async def held_write(frame):
            if isinstance(frame, OutputAudioRawFrame):
                await release_write.wait()
            return True

        transport.write_frame = AsyncMock(side_effect=held_write)
        # The mixer writes silence while the queue is empty, so wait for that
        # write to be held.
        await asyncio.sleep(0.1)
        return release_write

    async def test_control_frames_reach_the_mixer_in_order_with_the_audio(self):
        mixer = _RecordingMixer()
        transport = await _make_transport(mixer=mixer)
        try:
            release_write = await self._hold_writes(transport)
            first, second = (self._audio(transport, fill) for fill in (1, 2))
            audio = [_fingerprint(frame.audio) for frame in (first, second)]
            controls = [MixerEnableFrame(enable=False), MixerUpdateSettingsFrame(settings={})]

            for frame in (first, *controls, second):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            self.assertEqual(mixer.calls, [])

            release_write.set()
            await asyncio.sleep(0.1)
            self.assertEqual(mixer.calls, [audio[0], *controls, audio[1]])
        finally:
            await transport.cancel(CancelFrame())

    async def test_control_frames_are_passed_on(self):
        for mixer in (None, _RecordingMixer()):
            with self.subTest(mixer=mixer):
                transport = await _make_transport(mixer=mixer)
                try:
                    frame = MixerEnableFrame(enable=False)
                    await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
                    await asyncio.sleep(0.1)

                    transport.push_frame.assert_any_await(frame)
                finally:
                    await transport.cancel(CancelFrame())

    async def test_an_interruption_keeps_the_control_frames(self):
        mixer = _RecordingMixer()
        transport = await _make_transport(mixer=mixer)
        try:
            release_write = await self._hold_writes(transport)
            controls = [MixerEnableFrame(enable=False), MixerEnableFrame(enable=True)]

            # The control frames and the chunk between them are still queued
            # when the user interrupts.
            for frame in (controls[0], self._audio(transport), controls[1]):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            release_write.set()
            await asyncio.sleep(0.1)

            self.assertEqual(mixer.calls, controls)
        finally:
            await transport.cancel(CancelFrame())


class TestBaseOutputTransportVolume(unittest.IsolatedAsyncioTestCase):
    """The output volume, and the gain on it, scale the audio that follows them."""

    def _audio(self, transport: BaseOutputTransport, sample: int = 1000) -> OutputAudioRawFrame:
        """One chunk of audio, every sample set to ``sample``."""
        return OutputAudioRawFrame(
            audio=np.full(transport.audio_chunk_size // 2, sample, dtype=np.int16).tobytes(),
            sample_rate=transport.sample_rate,
            num_channels=1,
        )

    def _written(self, transport: BaseOutputTransport) -> list[int]:
        """The first sample of each chunk written, in order."""
        frames = _written_audio(transport)
        return [int(np.frombuffer(frame.audio, dtype=np.int16)[0]) for frame in frames]

    async def test_transport_writes_audio_at_its_volume(self):
        transport = await _make_transport(audio_out_volume=0.5)
        try:
            await transport.process_frame(self._audio(transport), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(self._written(transport), [500])
        finally:
            await transport.cancel(CancelFrame())

    async def test_volume_and_gain_scale_the_audio_after_them(self):
        transport = await _make_transport()
        try:
            frames = [
                self._audio(transport),
                VolumeFrame(volume=0.5),
                self._audio(transport),
                VolumeGainFrame(gain=0.5),
                self._audio(transport),
                VolumeGainFrame(gain=1.0),
                self._audio(transport),
            ]
            for frame in frames:
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(self._written(transport), [1000, 500, 250, 500])
        finally:
            await transport.cancel(CancelFrame())

    async def test_an_interruption_keeps_the_gain_frames(self):
        transport = await _make_transport()
        try:
            release_write = asyncio.Event()

            async def held_write(frame):
                await release_write.wait()
                return True

            transport.write_frame = AsyncMock(side_effect=held_write)

            # The first chunk holds the write, so the gain frames and the quiet
            # chunk between them are still queued when the user interrupts.
            await transport.process_frame(self._audio(transport), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)
            for frame in (
                VolumeGainFrame(gain=0.5),
                self._audio(transport),
                VolumeGainFrame(gain=1.0),
            ):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            release_write.set()
            await transport.process_frame(self._audio(transport), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            # The quiet chunk is dropped, and the audio after it plays at full
            # volume again.
            self.assertEqual(self._written(transport), [1000, 1000])
        finally:
            await transport.cancel(CancelFrame())

    async def test_a_loud_gain_clips_to_the_sample_range(self):
        transport = await _make_transport()
        try:
            for frame in (VolumeGainFrame(gain=2.0), self._audio(transport, sample=30000)):
                await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(self._written(transport), [32767])
        finally:
            await transport.cancel(CancelFrame())


class TestBaseOutputTransportWriteFrame(unittest.IsolatedAsyncioTestCase):
    """Frames reach ``write_frame`` when they take effect."""

    def _written(self, transport: BaseOutputTransport) -> list[Frame]:
        return [call.args[0] for call in transport.write_frame.call_args_list]

    async def _start_native_dtmf_transport(self) -> BaseOutputTransport:
        class _Transport(BaseOutputTransport):
            def _supports_native_dtmf(self) -> bool:
                return True

        transport = _Transport(TransportParams(audio_out_enabled=True))
        transport.push_frame = AsyncMock()
        transport.write_frame = AsyncMock(return_value=True)
        await _start_transport(transport)
        return transport

    async def test_downstream_system_frames_are_written_right_away(self):
        transport = await _make_transport()
        try:
            frame = UserStartedSpeakingFrame()
            await transport.process_frame(frame, FrameDirection.DOWNSTREAM)

            self.assertIn(frame, self._written(transport))
        finally:
            await transport.cancel(CancelFrame())

    async def test_heartbeat_passes_queued_audio_while_other_control_frames_wait(self):
        transport = await _make_transport(audio_out_sample_rate=16000)
        self.addAsyncCleanup(transport.cleanup)
        write_started = asyncio.Event()
        release_write = asyncio.Event()

        async def write(frame: Frame) -> bool:
            if isinstance(frame, OutputAudioRawFrame):
                write_started.set()
                await release_write.wait()
            return True

        transport.write_frame.side_effect = write
        await transport.process_frame(_one_second_of_audio(), FrameDirection.DOWNSTREAM)
        await asyncio.wait_for(write_started.wait(), timeout=1)

        next_turn = TTSStartedFrame()
        heartbeat = HeartbeatFrame(timestamp=transport.get_clock().get_time())
        await transport.process_frame(next_turn, FrameDirection.DOWNSTREAM)
        await transport.process_frame(heartbeat, FrameDirection.DOWNSTREAM)
        transport.push_frame.assert_any_await(heartbeat, FrameDirection.DOWNSTREAM)
        self.assertIn(heartbeat, self._written(transport))
        self.assertNotIn(next_turn, self._written(transport))

        release_write.set()
        await transport.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        self.assertIn(next_turn, self._written(transport))
        self.assertEqual(self._written(transport).count(heartbeat), 1)
        pushed = [call.args[0] for call in transport.push_frame.await_args_list]
        self.assertEqual([f for f in pushed if f in (heartbeat, next_turn)], [heartbeat, next_turn])

    async def test_input_frames_are_not_written(self):
        transport = await _make_transport()
        try:
            frame = InputAudioRawFrame(b"\x00\x00" * 160, sample_rate=16000, num_channels=1)
            await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(self._written(transport), [])
            transport.push_frame.assert_any_await(frame, FrameDirection.DOWNSTREAM)
        finally:
            await transport.cancel(CancelFrame())

    async def test_upstream_frames_are_written_right_away_and_passed_on(self):
        transport = await _make_transport()
        try:
            for frame in (ErrorFrame("error"), TextFrame("hello")):
                with self.subTest(frame=frame.name):
                    await transport.process_frame(frame, FrameDirection.UPSTREAM)
                    self.assertEqual(self._written(transport).count(frame), 1)

                    await asyncio.sleep(0.1)
                    pushed = transport.push_frame.call_args_list
                    pushes = [call.args for call in pushed if call.args[0] is frame]
                    self.assertEqual(pushes, [(frame, FrameDirection.UPSTREAM)])
                    self.assertEqual(self._written(transport).count(frame), 1)
        finally:
            await transport.cancel(CancelFrame())

    async def test_upstream_output_and_audio_control_frames_are_passed_on_unwritten(self):
        transport = await _make_transport(
            mixer=_PassthroughMixer(), audio_filter=_InvertingFilter()
        )
        try:
            image = OutputImageRawFrame(image=b"\x00" * 12, size=(2, 2), format="RGB")
            frames = [
                TTSAudioRawFrame(b"\x01" * transport.audio_chunk_size, transport.sample_rate, 1),
                image,
                SpriteFrame(images=[image]),
                OutputTransportMessageFrame(message={"hello": "world"}),
                OutputDTMFFrame(button=KeypadEntry.ONE),
                MixerEnableFrame(enable=False),
                FilterEnableFrame(enable=False),
                VolumeFrame(volume=0.5),
                VolumeGainFrame(gain=0.5),
            ]
            for frame in frames:
                await transport.process_frame(frame, FrameDirection.UPSTREAM)
            await asyncio.sleep(0.1)

            written = self._written(transport)
            for frame in frames:
                self.assertNotIn(frame, written)
                transport.push_frame.assert_any_await(frame, FrameDirection.UPSTREAM)
            self.assertFalse(any(isinstance(frame, BotStartedSpeakingFrame) for frame in written))
        finally:
            await transport.cancel(CancelFrame())

    async def test_start_end_cancel_and_interruption_frames_are_not_written(self):
        for last in (EndFrame(), CancelFrame()):
            with self.subTest(last=last.name):
                transport = await _make_transport()
                await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
                await transport.process_frame(last, FrameDirection.DOWNSTREAM)

                lifecycle = (StartFrame, EndFrame, CancelFrame, InterruptionFrame)
                written = self._written(transport)
                self.assertFalse(any(isinstance(frame, lifecycle) for frame in written))

    async def test_timed_frames_are_written_when_due(self):
        transport = await _make_transport()
        try:
            frame = TTSTextFrame("hello", "sentence")
            frame.pts = transport.get_clock().get_time() + 100_000_000
            await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.05)
            self.assertNotIn(frame, self._written(transport))

            await asyncio.sleep(0.1)
            self.assertIn(frame, self._written(transport))
        finally:
            await transport.cancel(CancelFrame())

    async def test_bot_speaking_frames_are_written_around_the_audio(self):
        transport = await _make_transport()
        try:
            audio = TTSAudioRawFrame(b"\x01" * transport.audio_chunk_size, transport.sample_rate, 1)
            await transport.process_frame(audio, FrameDirection.DOWNSTREAM)
            await transport.process_frame(TTSStoppedFrame(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(
                [type(frame) for frame in self._written(transport)],
                [
                    BotStartedSpeakingFrame,
                    BotSpeakingFrame,
                    TTSAudioRawFrame,
                    TTSStoppedFrame,
                    BotStoppedSpeakingFrame,
                ],
            )
        finally:
            await transport.cancel(CancelFrame())

    async def test_mixer_filter_and_volume_frames_are_not_written(self):
        for mixer, audio_filter in ((None, None), (_PassthroughMixer(), _InvertingFilter())):
            with self.subTest(mixer=mixer, audio_filter=audio_filter):
                transport = await _make_transport(mixer=mixer, audio_filter=audio_filter)
                try:
                    frames = [
                        MixerEnableFrame(enable=True),
                        FilterEnableFrame(enable=True),
                        VolumeFrame(volume=1.0),
                        VolumeGainFrame(gain=1.0),
                    ]
                    for frame in frames:
                        await transport.process_frame(frame, FrameDirection.DOWNSTREAM)
                    await asyncio.sleep(0.1)

                    written = self._written(transport)
                    for frame in frames:
                        self.assertNotIn(frame, written)
                finally:
                    await transport.cancel(CancelFrame())

    async def test_transport_messages_are_written(self):
        transport = await _make_transport()
        try:
            queued = OutputTransportMessageFrame(message={"urgent": False})
            urgent = OutputTransportMessageUrgentFrame(message={"urgent": True})
            await transport.process_frame(queued, FrameDirection.DOWNSTREAM)
            await transport.process_frame(urgent, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            written = self._written(transport)
            self.assertIn(queued, written)
            self.assertIn(urgent, written)
        finally:
            await transport.cancel(CancelFrame())

    async def test_dtmf_is_written_with_native_dtmf(self):
        transport = await self._start_native_dtmf_transport()
        try:
            queued = OutputDTMFFrame(button=KeypadEntry.ONE)
            urgent = OutputDTMFUrgentFrame(button=KeypadEntry.TWO)
            await transport.process_frame(queued, FrameDirection.DOWNSTREAM)
            await transport.process_frame(urgent, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            written = self._written(transport)
            self.assertIn(queued, written)
            self.assertIn(urgent, written)
        finally:
            await transport.cancel(CancelFrame())

    async def test_urgent_frames_are_written_from_either_direction_and_go_no_further(self):
        transport = await self._start_native_dtmf_transport()
        try:
            for direction in (FrameDirection.DOWNSTREAM, FrameDirection.UPSTREAM):
                with self.subTest(direction=direction.name):
                    message = OutputTransportMessageUrgentFrame(message={"hello": "world"})
                    dtmf = OutputDTMFUrgentFrame(button=KeypadEntry.ONE)
                    await transport.process_frame(message, direction)
                    await transport.process_frame(dtmf, direction)

                    written = self._written(transport)
                    pushed = [call.args[0] for call in transport.push_frame.call_args_list]
                    self.assertIn(message, written)
                    self.assertIn(dtmf, written)
                    self.assertNotIn(message, pushed)
                    self.assertNotIn(dtmf, pushed)
        finally:
            await transport.cancel(CancelFrame())

    async def test_native_dtmf_that_write_frame_does_not_take_is_logged(self):
        sink = io.StringIO()
        handler_id = logger.add(sink, level="WARNING", format="{message}")
        transport = await self._start_native_dtmf_transport()
        transport.write_frame.return_value = False
        try:
            dtmf = OutputDTMFUrgentFrame(button=KeypadEntry.ONE)
            await transport.process_frame(dtmf, FrameDirection.DOWNSTREAM)

            self.assertIn("supports native DTMF, but write_frame() didn't write", sink.getvalue())
        finally:
            logger.remove(handler_id)
            await transport.cancel(CancelFrame())

    async def test_dtmf_is_written_as_tones_without_native_dtmf(self):
        transport = await _make_transport()
        try:
            dtmf = OutputDTMFUrgentFrame(button=KeypadEntry.ONE)
            await transport.process_frame(dtmf, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            written = self._written(transport)
            self.assertNotIn(dtmf, written)
            self.assertTrue(any(isinstance(frame, OutputAudioRawFrame) for frame in written))
        finally:
            await transport.cancel(CancelFrame())


class TestBaseOutputTransportDeprecatedWrites(unittest.IsolatedAsyncioTestCase):
    """Transports that override the deprecated write methods keep working."""

    async def _start(self, transport: BaseOutputTransport) -> BaseOutputTransport:
        transport.push_frame = AsyncMock()
        await _start_transport(transport)
        return transport

    def _params(self) -> TransportParams:
        return TransportParams(audio_out_enabled=True, audio_out_end_silence_secs=0)

    async def test_audio_reaches_an_override_of_write_audio_frame(self):
        written = []

        with self.assertWarns(DeprecationWarning):

            class _Transport(BaseOutputTransport):
                async def write_audio_frame(self, frame):
                    written.append(frame)
                    return True

        transport = await self._start(_Transport(self._params()))
        try:
            await transport.process_frame(_one_second_of_audio(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertTrue(written)
            pushed = [call.args[0] for call in transport.push_frame.call_args_list]
            self.assertIn(written[0], pushed)
        finally:
            await transport.cancel(CancelFrame())

    async def test_other_frames_reach_an_override_of_write_transport_frame(self):
        handled = []

        with self.assertWarns(DeprecationWarning):

            class _Transport(BaseOutputTransport):
                async def write_transport_frame(self, frame):
                    handled.append(frame)

        transport = await self._start(_Transport(self._params()))
        try:
            text = TextFrame(text="hello")
            await transport.process_frame(text, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertEqual(handled, [text])
        finally:
            await transport.cancel(CancelFrame())

    async def test_an_override_calling_super_reaches_write_frame(self):
        class _Transport(BaseOutputTransport):
            written = []

            async def write_frame(self, frame):
                self.written.append(frame)
                return True

        with self.assertWarns(DeprecationWarning):

            class _Wrapper(_Transport):
                wrapped = []

                async def write_audio_frame(self, frame):
                    self.wrapped.append(frame)
                    return await super().write_audio_frame(frame)

        transport = await self._start(_Wrapper(self._params()))
        try:
            await transport.process_frame(_one_second_of_audio(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertTrue(transport.wrapped)
            self.assertEqual(transport.written, transport.wrapped)
        finally:
            await transport.cancel(CancelFrame())

    async def test_messages_reach_an_override_of_send_message(self):
        sent = []

        with self.assertWarns(DeprecationWarning):

            class _Transport(BaseOutputTransport):
                async def send_message(self, frame):
                    sent.append(frame)

        transport = await self._start(_Transport(self._params()))
        try:
            queued = OutputTransportMessageFrame(message={"urgent": False})
            urgent = OutputTransportMessageUrgentFrame(message={"urgent": True})
            await transport.process_frame(queued, FrameDirection.DOWNSTREAM)
            await transport.process_frame(urgent, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertCountEqual(sent, [queued, urgent])
        finally:
            await transport.cancel(CancelFrame())

    async def test_calling_send_message_writes_through_write_frame(self):
        transport = BaseOutputTransport(self._params())
        transport.write_frame = AsyncMock(return_value=True)
        frame = OutputTransportMessageUrgentFrame(message={"hello": "world"})

        with self.assertWarns(DeprecationWarning):
            await transport.send_message(frame)

        transport.write_frame.assert_awaited_once_with(frame)

    async def test_calling_write_audio_frame_writes_through_write_frame(self):
        transport = BaseOutputTransport(self._params())
        transport.write_frame = AsyncMock(return_value=True)
        frame = _one_second_of_audio()

        with self.assertWarns(DeprecationWarning):
            self.assertTrue(await transport.write_audio_frame(frame))

        transport.write_frame.assert_awaited_once_with(frame)

    async def test_dtmf_reaches_an_override_of_write_dtmf_calling_super(self):
        handled = []

        with self.assertWarns(DeprecationWarning):

            class _Transport(BaseOutputTransport):
                async def write_dtmf(self, frame):
                    handled.append(frame)
                    await super().write_dtmf(frame)

        transport = _Transport(self._params())
        transport.write_frame = AsyncMock(return_value=True)
        await self._start(transport)
        try:
            queued = OutputDTMFFrame(button=KeypadEntry.ONE)
            urgent = OutputDTMFUrgentFrame(button=KeypadEntry.TWO)
            await transport.process_frame(queued, FrameDirection.DOWNSTREAM)
            await transport.process_frame(urgent, FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.1)

            self.assertCountEqual(handled, [queued, urgent])
            self.assertTrue(_written_audio(transport))
        finally:
            await transport.cancel(CancelFrame())

    async def test_calling_write_dtmf_writes_through_write_frame(self):
        class _Transport(BaseOutputTransport):
            def _supports_native_dtmf(self) -> bool:
                return True

        transport = _Transport(self._params())
        transport.write_frame = AsyncMock(return_value=True)
        frame = OutputDTMFUrgentFrame(button=KeypadEntry.ONE)

        with self.assertWarns(DeprecationWarning):
            await transport.write_dtmf(frame)

        transport.write_frame.assert_awaited_once_with(frame)


class _RecordingOutputTransport(BaseOutputTransport):
    """An output transport that records the audio it is given to write."""

    def __init__(self, params: TransportParams):
        super().__init__(params)
        self.written_audio: list[OutputAudioRawFrame] = []

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if isinstance(frame, OutputAudioRawFrame):
            self.written_audio.append(frame)
        return True


class TestBaseOutputTransportSkipPacing(unittest.IsolatedAsyncioTestCase):
    def _transport(self, *, skip_pacing: bool) -> _RecordingOutputTransport:
        return _RecordingOutputTransport(
            TransportParams(
                audio_out_enabled=True,
                audio_out_sample_rate=16000,
                audio_out_end_silence_secs=0,
                audio_out_skip_pacing=skip_pacing,
            )
        )

    def _turn(self) -> list[Frame]:
        # 100 ms of audio, then 50 ms the user can't interrupt.
        first = TTSAudioRawFrame(b"\x01\x02" * 1600, 16000, 1, context_id="ctx")
        second = TTSAudioRawFrame(b"\x03\x04" * 800, 16000, 1, context_id="ctx")
        second.interruptible = False
        return [first, second, TTSStoppedFrame(context_id="ctx")]

    async def test_audio_is_written_in_chunks_whether_paced_or_not(self):
        for skip_pacing in (False, True):
            transport = self._transport(skip_pacing=skip_pacing)
            await run_test(transport, frames_to_send=self._turn())

            # 40 ms chunks, each with the flag of its audio, the last one padded with silence.
            written = transport.written_audio
            self.assertEqual([len(f.audio) for f in written], [1280] * 4, skip_pacing)
            self.assertEqual([f.interruptible for f in written], [True, True, False, False])

    async def test_unpaced_audio_cannot_be_mixed(self):
        with self.assertRaises(ValueError):
            BaseOutputTransport(
                TransportParams(audio_out_skip_pacing=True, audio_out_mixer=_PassthroughMixer())
            )


class TestBaseOutputTransportLiveVideo(unittest.IsolatedAsyncioTestCase):
    """Live video is drawn at the configured frame rate."""

    async def test_images_after_a_late_one_keep_the_frame_rate(self):
        framerate = 20
        num_images = 12
        transport = BaseOutputTransport(
            TransportParams(
                video_out_enabled=True,
                video_out_is_live=True,
                video_out_width=2,
                video_out_height=2,
                video_out_framerate=framerate,
            )
        )
        transport.push_frame = AsyncMock()
        write_times: list[float] = []

        async def write(frame: Frame) -> bool:
            if isinstance(frame, OutputImageRawFrame):
                write_times.append(asyncio.get_running_loop().time())
                # The third image takes longer than a frame to draw.
                if len(write_times) == 3:
                    await asyncio.sleep(1.6 / framerate)
            return True

        async def all_written():
            while len(write_times) < num_images:
                await asyncio.sleep(0.05)

        transport.write_frame = AsyncMock(side_effect=write)
        await _start_transport(transport)
        try:
            # Every image is queued at once, as from a source that runs ahead.
            for i in range(num_images):
                image = OutputImageRawFrame(image=bytes([i]) * 12, size=(2, 2), format="RGB")
                await transport.process_frame(image, FrameDirection.DOWNSTREAM)
            await asyncio.wait_for(all_written(), timeout=5)
        finally:
            await transport.cancel(CancelFrame())

        # One image per frame: the late image doesn't let the rest out at once.
        elapsed = write_times[-1] - write_times[0]
        self.assertGreaterEqual(elapsed, (num_images - 2) / framerate)
