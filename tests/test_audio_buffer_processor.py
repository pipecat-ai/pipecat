#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import array
import asyncio
import struct
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

from pipecat.audio.utils import create_stream_resampler
from pipecat.clocks.base_clock import BaseClock
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    AudioBufferStartRecordingFrame,
    AudioBufferStopRecordingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager


class _FakeClock(BaseClock):
    """A pipeline clock that moves only when a test moves it."""

    def __init__(self):
        self.ns = 0

    def get_time(self) -> int:
        return self.ns

    def start(self):
        pass

    def advance(self, ms: float):
        self.ns += int(ms * 1_000_000)


async def _make_processor(
    *,
    buffer_size: int = 0,
    start: bool = True,
    auto_start: bool = False,
    clock: BaseClock | None = None,
) -> AudioBufferProcessor:
    """Create a processor ready to record.

    Calls setup() and sends a StartFrame through the public process_frame path so that
    the processor is fully initialised (task manager set, sample rate configured,
    __started flag set) without needing a full pipeline.

    When ``start`` is True the processor starts recording before returning; pass
    ``start=False`` to leave recording off (e.g. to test frame-driven start). The
    processor runs on ``clock``, by default a clock that doesn't move.
    """
    processor = AudioBufferProcessor(
        sample_rate=16000,
        num_channels=2,
        buffer_size=buffer_size,
        auto_start_recording=auto_start,
    )

    task_manager = TaskManager()
    await processor.setup(
        FrameProcessorSetup(
            clock=clock or _FakeClock(),
            task_manager=task_manager,
            pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
        )
    )

    await processor.process_frame(
        StartFrame(audio_out_sample_rate=16000), FrameDirection.DOWNSTREAM
    )
    if start:
        await processor.start_recording()
    return processor


async def _capture_track_audio(processor: AudioBufferProcessor) -> tuple[bytes, bytes]:
    """Flush the processor and return (user_track, bot_track) from on_track_audio_data."""
    captured = {}
    event = asyncio.Event()

    async def on_track_audio_data(_, user, bot, sample_rate, num_channels):
        captured["user"] = user
        captured["bot"] = bot
        event.set()

    processor.add_event_handler("on_track_audio_data", on_track_audio_data)
    await processor.stop_recording()
    await asyncio.wait_for(event.wait(), timeout=1)
    return captured["user"], captured["bot"]


async def _send_user_audio(processor: AudioBufferProcessor):
    await processor.process_frame(
        InputAudioRawFrame(
            audio=struct.pack("<hh", 1000, -1000), sample_rate=16000, num_channels=1
        ),
        FrameDirection.DOWNSTREAM,
    )


class TestAudioBufferProcessor(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.processor = await _make_processor()

    async def asyncTearDown(self):
        await self.processor.stop_recording()
        await self.processor.cleanup()

    async def test_stereo_user_audio_is_downmixed_before_recording(self):
        """Stereo input is recorded as one mono sample per source frame."""
        captured = {}
        track_event = asyncio.Event()

        async def on_track_audio_data(
            _, user: bytes, bot: bytes, sample_rate: int, num_channels: int
        ):
            captured["user"] = user
            track_event.set()

        self.processor.add_event_handler("on_track_audio_data", on_track_audio_data)

        stereo_audio = struct.pack("<hhhh", 1000, 3000, -1000, 1000)
        frame = InputAudioRawFrame(audio=stereo_audio, sample_rate=16000, num_channels=2)
        await self.processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        await self.processor.stop_recording()
        await asyncio.wait_for(track_event.wait(), timeout=1)

        self.assertEqual(captured["user"], struct.pack("<hh", 2000, 0))

    async def test_stereo_bot_audio_is_downmixed_before_recording(self):
        """Stereo bot audio occupies one sample per frame on the right track."""
        recorded = asyncio.get_running_loop().create_future()

        async def on_audio_data(_, audio: bytes, sample_rate: int, num_channels: int):
            recorded.set_result((audio, sample_rate, num_channels))

        self.processor.add_event_handler("on_audio_data", on_audio_data)

        stereo_audio = struct.pack("<hhhh", 1000, 3000, -4000, 1000)
        frame = OutputAudioRawFrame(audio=stereo_audio, sample_rate=16000, num_channels=2)
        await self.processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        await self.processor.stop_recording()

        self.assertEqual(
            await asyncio.wait_for(recorded, timeout=1),
            (struct.pack("<hhhh", 0, 2000, 0, -1500), 16000, 2),
        )


# 20 ms at 16 kHz, 16-bit.
_FRAME_BYTES = 640


def _pcm(value: int, ms: int = 20, sample_rate: int = 16000) -> bytes:
    return struct.pack("<h", value) * (sample_rate * ms // 1000)


class _TimelineTestCase(unittest.IsolatedAsyncioTestCase):
    """Drives a processor on a fake clock, with 20 ms frames each holding one value.

    Recording starts at clock time 0, so a sample's position in a track is
    its time on the clock.
    """

    buffer_size = 0

    async def asyncSetUp(self):
        self.clock = _FakeClock()
        self.processor = await _make_processor(buffer_size=self.buffer_size, clock=self.clock)
        self.chunks: list[tuple[bytes, bytes]] = []

        async def on_track_audio_data(_, user, bot, sample_rate, num_channels):
            self.chunks.append((user, bot))

        self.processor.add_event_handler("on_track_audio_data", on_track_audio_data)

    async def asyncTearDown(self):
        await self.processor.cleanup()

    async def send(self, frame):
        await self.processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def user(self, value: int, sample_rate: int = 16000):
        """Send a user frame, which arrives as the user finishes saying it."""
        await self.send(
            InputAudioRawFrame(
                audio=_pcm(value, sample_rate=sample_rate), sample_rate=sample_rate, num_channels=1
            )
        )

    async def bot(self, value: int, sample_rate: int = 16000):
        await self.send(
            OutputAudioRawFrame(
                audio=_pcm(value, sample_rate=sample_rate), sample_rate=sample_rate, num_channels=1
            )
        )

    async def user_frames(self, values, *, every_ms: float = 20):
        """Send user frames as they're said, one every ``every_ms``."""
        for value in values:
            self.clock.advance(every_ms)
            await self.user(value)

    async def bot_frames_after_playing(self, values):
        """Send bot frames the way a transport that pushes audio after playing it does."""
        for value in values:
            self.clock.advance(20)
            await self.bot(value)

    async def stop(self, frame=None) -> tuple[bytes, bytes]:
        """Stop recording and return both whole tracks."""
        if frame is None:
            await self.processor.stop_recording()
        else:
            await self.send(frame)
        # Event handlers run in tasks.
        await asyncio.sleep(0.01)
        user = b"".join(user for user, _ in self.chunks)
        bot = b"".join(bot for _, bot in self.chunks)
        return user, bot

    def ms_of(self, track: bytes, value: int) -> float:
        """Return where a frame's value first appears in a track, in ms."""
        samples = array.array("h", track)
        for index in range(len(samples)):
            if samples[index] == value:
                return index / 16
        self.fail(f"value {value} is not in the track")

    def ms_with(self, track: bytes, value: int) -> float:
        """Return how many ms of a track hold a value."""
        return array.array("h", track).count(value) / 16


class TestUserAudioPlacement(_TimelineTestCase):
    """User audio goes where it was said, whenever its frames arrive."""

    async def test_user_frames_are_placed_when_they_were_said(self):
        await self.user_frames(range(1, 11))
        user, _ = await self.stop()

        for k in range(1, 11):
            self.assertEqual(self.ms_of(user, k), (k - 1) * 20)
        self.assertEqual(len(user), 10 * _FRAME_BYTES)

    async def test_late_frames_keep_their_place(self):
        """Frames delayed by the network a little are still placed back to back."""
        for k in range(1, 21):
            self.clock.ns = int((k * 20 + (15 if k % 3 == 0 else 0)) * 1_000_000)
            await self.user(k)
        user, _ = await self.stop()

        for k in range(1, 21):
            self.assertEqual(self.ms_of(user, k), (k - 1) * 20)

    async def test_frames_held_and_then_delivered_together_keep_their_place(self):
        """A short network stall delivers frames in a burst; they go where they were said."""
        await self.user_frames(range(1, 11))
        self.clock.advance(400)
        for k in range(11, 31):
            await self.user(k)
        await self.user_frames(range(31, 41))
        user, _ = await self.stop()

        for k in (11, 20, 30, 31, 40):
            self.assertEqual(self.ms_of(user, k), (k - 1) * 20)

    async def test_frames_held_for_long_and_then_delivered_together_keep_their_place(self):
        """After a long stall the frames start a new segment, which moves back into place."""
        await self.user_frames(range(1, 11))
        self.clock.advance(800)
        for k in range(11, 51):
            await self.user(k)
        await self.user_frames(range(51, 61))
        user, _ = await self.stop()

        for k in (11, 30, 50, 51, 60):
            self.assertEqual(self.ms_of(user, k), (k - 1) * 20)

    async def test_user_audio_after_frames_stop_starts_at_the_clock(self):
        """No frames for a while (a mute without frames) leaves silence, not a jump."""
        await self.user_frames(range(1, 11))
        self.clock.advance(2000)
        await self.user_frames(range(11, 21))
        user, _ = await self.stop()

        self.assertEqual(self.ms_of(user, 10), 180)
        self.assertEqual(self.ms_of(user, 11), 2200)
        self.assertEqual(user[200 * 32 : 2200 * 32], bytes(2000 * 32))

    async def test_user_audio_that_starts_late_lines_up_with_the_bot(self):
        await self.bot_frames_after_playing(range(-1, -51, -1))
        self.clock.advance(1000)
        await self.user_frames(range(1, 11))
        user, bot = await self.stop()

        # Bot frames go where they're pushed: a transport that pushes them
        # after playing them puts them 20 ms late.
        self.assertEqual(self.ms_of(bot, -1), 20)
        self.assertEqual(self.ms_of(user, 1), 2000)
        self.assertEqual(len(user), len(bot))

    async def test_user_audio_said_just_before_recording_started_is_kept(self):
        processor = await _make_processor(start=False, clock=self.clock)
        self.clock.advance(10)
        await processor.start_recording()
        self.clock.advance(10)
        await processor.process_frame(
            InputAudioRawFrame(audio=_pcm(7), sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        user, _ = await _capture_track_audio(processor)
        await processor.cleanup()

        self.assertEqual(user, _pcm(7))

    async def test_segments_delivered_together_at_the_start_dont_overlap(self):
        """Two bursts at the start, split by a mute, each move back without overlapping."""
        for _ in range(10):
            await self.user(1)
        await self.send(UserMuteStartedFrame())
        await self.send(UserMuteStoppedFrame())
        for _ in range(10):
            await self.user(2)
        user, _ = await self.stop()

        self.assertEqual(self.ms_with(user, 1), 200)
        self.assertEqual(self.ms_with(user, 2), 200)


class TestBotAudioPlacement(_TimelineTestCase):
    """Bot audio goes where it plays, however early the transport pushes it."""

    async def test_a_reply_pushed_at_once_is_placed_as_it_plays(self):
        """A transport without pacing pushes a whole reply at once; it plays after that."""
        self.clock.advance(500)
        for k in range(1, 51):
            await self.bot(-k)
        await self.user_frames(range(1, 76))
        _, bot = await self.stop(EndFrame())

        for k in (1, 25, 50):
            self.assertEqual(self.ms_of(bot, -k), 500 + (k - 1) * 20)

    async def test_frames_pushed_ahead_are_placed_as_they_play(self):
        """A transport that keeps 80 ms queued pushes a reply's first frames together."""
        for k in range(1, 5):
            await self.bot(-k)
        for k in range(5, 51):
            self.clock.advance(20)
            await self.bot(-k)
        _, bot = await self.stop(EndFrame())

        for k in (1, 4, 5, 50):
            self.assertEqual(self.ms_of(bot, -k), (k - 1) * 20)

    async def test_a_pause_between_replies_is_kept(self):
        for k in range(1, 6):
            await self.bot(-k)
        self.clock.advance(1000)
        for k in range(6, 11):
            await self.bot(-k)
        self.clock.advance(1000)
        _, bot = await self.stop()

        self.assertEqual(self.ms_of(bot, -6), 1000)
        self.assertEqual(bot[100 * 32 : 1000 * 32], bytes(900 * 32))

    async def test_a_continuous_bot_stream_stays_with_the_user(self):
        """An output mixer sends bot audio all the time; it doesn't drift from the user."""
        for k in range(1, 501):
            self.clock.advance(20)
            await self.bot(-k)
            await self.user(k)
        user, bot = await self.stop(EndFrame())

        # Pushed after playing, the bot audio is 20 ms behind all the way through.
        self.assertEqual(self.ms_of(user, 500), 9980)
        self.assertEqual(self.ms_of(bot, -500), 10000)

    async def test_bot_audio_queued_before_recording_starts_is_accounted_for(self):
        processor = await _make_processor(start=False, clock=self.clock)
        for k in range(1, 51):
            await processor.process_frame(
                OutputAudioRawFrame(audio=_pcm(-k), sample_rate=16000, num_channels=1),
                FrameDirection.DOWNSTREAM,
            )
        self.clock.advance(200)
        await processor.start_recording()
        await processor.process_frame(
            OutputAudioRawFrame(audio=_pcm(-51), sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        captured = asyncio.get_running_loop().create_future()

        async def on_track_audio_data(_, user, bot, sample_rate, num_channels):
            captured.set_result(bot)

        processor.add_event_handler("on_track_audio_data", on_track_audio_data)
        await processor.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        bot = await asyncio.wait_for(captured, timeout=1)
        await processor.cleanup()

        # The 1 s queued before the start plays first, so the new frame plays at
        # 1.0 s on the clock: 0.8 s into the recording.
        self.assertEqual(self.ms_of(bot, -51), 800)

    async def _push_frames_ahead_with_a_late_wake(self, late_ms: float):
        """Push frames the way a websocket transport does, and wake late once.

        The transport sends each frame to the client and pushes it on one frame
        later, so the client holds one frame more than the recorder has seen.
        """
        for k in range(1, 6):
            await self.bot(-k)
            self.clock.advance(20)
        self.clock.advance(late_ms)
        for k in range(6, 9):
            await self.bot(-k)
            self.clock.advance(20)

    async def test_a_frame_pushed_late_continues_the_reply(self):
        """The client still holds a frame, so a late push doesn't leave a gap."""
        await self._push_frames_ahead_with_a_late_wake(late_ms=35)
        _, bot = await self.stop(EndFrame())

        for k in range(1, 9):
            self.assertEqual(self.ms_of(bot, -k), (k - 1) * 20)
            self.assertEqual(self.ms_with(bot, -k), 20)

    async def test_a_frame_pushed_much_later_starts_at_the_clock(self):
        """Later than one frame plus the margin, the client ran out: the gap is real."""
        await self._push_frames_ahead_with_a_late_wake(late_ms=60)
        _, bot = await self.stop(EndFrame())

        self.assertEqual(self.ms_of(bot, -5), 80)
        self.assertEqual(self.ms_of(bot, -6), 160)


class TestUnplayedBotAudio(_TimelineTestCase):
    """Bot audio cut off before it played is left out of the recording."""

    async def _push_reply(self):
        """Push a 1 s reply at once, then let 300 ms of it play."""
        for k in range(1, 51):
            await self.bot(-k)
        await self.user_frames(range(1, 16))

    async def test_an_interruption_leaves_out_what_didnt_play(self):
        await self._push_reply()
        await self.send(InterruptionFrame())
        await self.user_frames(range(16, 51))
        _, bot = await self.stop()

        self.assertEqual(self.ms_with(bot, -15), 20)
        self.assertEqual(self.ms_with(bot, -16), 0)
        self.assertEqual(bot[300 * 32 :], bytes(len(bot) - 300 * 32))

    async def test_a_cancel_leaves_out_what_didnt_play(self):
        await self._push_reply()
        user, bot = await self.stop(CancelFrame())

        self.assertEqual(len(bot), 300 * 32)
        self.assertEqual(len(user), len(bot))

    async def test_stop_recording_leaves_out_what_didnt_play(self):
        await self._push_reply()
        _, bot = await self.stop()

        self.assertEqual(len(bot), 300 * 32)

    async def test_an_end_frame_keeps_what_is_still_to_play(self):
        await self._push_reply()
        _, bot = await self.stop(EndFrame())

        self.assertEqual(self.ms_of(bot, -50), 980)
        self.assertEqual(len(bot), 1000 * 32)

    async def test_a_stop_recording_frame_keeps_what_is_still_to_play(self):
        await self._push_reply()
        _, bot = await self.stop(AudioBufferStopRecordingFrame())

        self.assertEqual(len(bot), 1000 * 32)

    async def test_an_interruption_keeps_the_frame_a_paced_transport_just_played(self):
        """A transport that pushes audio after playing it has played its last frame."""
        await self.bot_frames_after_playing(range(-1, -11, -1))
        await self.send(InterruptionFrame())
        await self.user_frames(range(1, 21))
        _, bot = await self.stop()

        self.assertEqual(self.ms_with(bot, -10), 20)

    async def test_an_interruption_keeps_every_resampled_sample_a_paced_transport_played(self):
        """The resampler's tail of audio that played stays, whatever the frame length."""
        # 880 samples at 22.05 kHz don't resample to a whole number of samples,
        # so a frame's resampled length varies by one from frame to frame.
        frame_audio = struct.pack("<880h", *([1000] * 880))
        for frames in range(1, 8):
            with self.subTest(frames=frames):
                await self.asyncTearDown()
                await self.asyncSetUp()
                resampler = create_stream_resampler()
                expected = b""
                self.clock.advance(40)
                for _ in range(frames):
                    await self.send(
                        OutputAudioRawFrame(audio=frame_audio, sample_rate=22050, num_channels=1)
                    )
                    expected += await resampler.resample(frame_audio, 22050, 16000)
                    self.clock.advance(880 / 22.05)
                expected += await resampler.flush()
                await self.send(InterruptionFrame())
                _, bot = await self.stop()

                # The first frame was pushed after playing it, at 40 ms.
                self.assertEqual(bot[40 * 32 :].rstrip(b"\x00"), expected.rstrip(b"\x00"))


class TestSavesDuringTheCall(_TimelineTestCase):
    """Audio handed over during the call is the same as one recording at the end."""

    async def _talk(self):
        """User audio throughout, with a stalled burst, and two bot replies."""
        await self.user_frames(range(1, 51))
        for k in range(1, 26):
            await self.bot(-k)
        await self.user_frames(range(51, 101))
        self.clock.advance(400)
        for k in range(101, 121):
            await self.user(k)
        for k in range(26, 51):
            await self.bot(-k)
        await self.user_frames(range(121, 201))
        return await self.stop(EndFrame())

    async def _restart(self, buffer_size: int):
        await self.asyncTearDown()
        self.buffer_size = buffer_size
        await self.asyncSetUp()

    async def test_pieces_are_the_same_as_one_recording(self):
        whole_user, whole_bot = await self._talk()

        for ms in (100, 330, 1000):
            with self.subTest(ms=ms):
                await self._restart(ms * 32)
                user, bot = await self._talk()

                self.assertGreater(len(self.chunks), 2)
                self.assertEqual(user, whole_user)
                self.assertEqual(bot, whole_bot)
                for chunk_user, chunk_bot in self.chunks:
                    self.assertEqual(len(chunk_user), len(chunk_bot))

    async def test_a_piece_ends_a_second_before_it_is_handed_over(self):
        await self._restart(100 * 32)
        await self.user_frames(range(1, 101))
        await asyncio.sleep(0.01)

        handed_over = sum(len(user) for user, _ in self.chunks)
        self.assertGreater(handed_over, 0)
        self.assertLessEqual(handed_over, 1000 * 32)
        await self.stop()

    async def test_a_tiny_buffer_size_still_hands_over_everything(self):
        await self._restart(1)
        await self.user_frames(range(1, 61))
        user, bot = await self.stop(EndFrame())

        self.assertEqual(len(user), 60 * _FRAME_BYTES)
        self.assertEqual(len(bot), len(user))
        for k in (1, 30, 60):
            self.assertEqual(self.ms_of(user, k), (k - 1) * 20)


class TestRecordingAgain(_TimelineTestCase):
    """A recording started again after a stop holds only its own audio."""

    async def test_a_second_recording_starts_fresh(self):
        await self.user_frames(range(1, 11))
        await self.bot_frames_after_playing(range(-1, -11, -1))
        await self.stop()
        self.chunks.clear()
        self.clock.advance(1000)

        await self.processor.start_recording()
        await self.user_frames(range(11, 21))
        user, bot = await self.stop()

        self.assertEqual(self.ms_of(user, 11), 0)
        self.assertEqual(len(user), 10 * _FRAME_BYTES)
        self.assertEqual(bot, bytes(len(user)))


class TestSampleRates(unittest.IsolatedAsyncioTestCase):
    """Audio already at the recording's rate is recorded unchanged."""

    async def test_8khz_audio_is_recorded_unchanged(self):
        clock = _FakeClock()
        processor = AudioBufferProcessor(sample_rate=8000, num_channels=2)
        await processor.setup(
            FrameProcessorSetup(
                clock=clock,
                task_manager=TaskManager(),
                pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
            )
        )
        await processor.process_frame(
            StartFrame(audio_out_sample_rate=8000), FrameDirection.DOWNSTREAM
        )
        await processor.start_recording()

        # 20 ms frames of varying samples, so any filtering would change them.
        user_audio = b""
        bot_audio = b""
        for k in range(10):
            clock.advance(20)
            user = struct.pack("<160h", *[(k * 160 + i) % 2000 - 1000 for i in range(160)])
            bot = struct.pack("<160h", *[1000 - (k * 160 + i) % 2000 for i in range(160)])
            await processor.process_frame(
                InputAudioRawFrame(audio=user, sample_rate=8000, num_channels=1),
                FrameDirection.DOWNSTREAM,
            )
            await processor.process_frame(
                OutputAudioRawFrame(audio=bot, sample_rate=8000, num_channels=1),
                FrameDirection.DOWNSTREAM,
            )
            user_audio += user
            bot_audio += bot
        user_track, bot_track = await _capture_track_audio(processor)
        await processor.cleanup()

        # Pushed after playing, the bot audio starts one frame (320 bytes) after
        # the user's, and the user track is padded to the same length.
        self.assertEqual(user_track, user_audio + bytes(320))
        self.assertEqual(bot_track, bytes(320) + bot_audio)


class TestResamplingAcrossPauses(_TimelineTestCase):
    """Each run of resampled audio keeps all of it, and doesn't leak into the next.

    The 24 kHz audio is resampled to the processor's 16 kHz, and the
    resampler's filter holds the last few milliseconds it was given.
    """

    async def test_stereo_bot_audio_is_downmixed_before_resampling(self):
        stereo_audio = struct.pack("<960h", *([1000, 3000] * 480))
        await self.send(OutputAudioRawFrame(audio=stereo_audio, sample_rate=24000, num_channels=2))
        _, bot = await self.stop(EndFrame())

        # The 480 stereo frames average to 480 mono samples at 24 kHz.
        resampler = create_stream_resampler()
        mono_audio = struct.pack("<480h", *([2000] * 480))
        expected = await resampler.resample(mono_audio, 24000, 16000) + await resampler.flush()
        self.assertEqual(bot[: len(expected)], expected)

    async def test_a_reply_keeps_every_resampled_sample(self):
        for _ in range(5):
            self.clock.advance(20)
            await self.bot(1000, sample_rate=24000)
        await self.user_frames(range(1, 11))
        _, bot = await self.stop()

        resampler = create_stream_resampler()
        reply = _pcm(1000, ms=100, sample_rate=24000)
        expected = await resampler.resample(reply, 24000, 16000) + await resampler.flush()
        # A paced transport pushed the first frame after playing it, at 20 ms.
        self.assertEqual(bot[20 * 32 : 20 * 32 + len(expected)], expected)

    async def test_a_reply_doesnt_start_with_the_end_of_the_previous_one(self):
        for _ in range(5):
            self.clock.advance(20)
            await self.bot(1000, sample_rate=24000)
        await self.user_frames(range(1, 11))
        for _ in range(5):
            self.clock.advance(20)
            await self.bot(0, sample_rate=24000)
        _, bot = await self.stop()

        # The second reply was pushed from 320 ms on.
        self.assertEqual(bot[320 * 32 :], bytes(len(bot) - 320 * 32))

    async def test_unmuted_user_audio_doesnt_start_with_audio_from_before_the_mute(self):
        for _ in range(5):
            self.clock.advance(20)
            await self.user(1000, sample_rate=24000)
        await self.send(UserMuteStartedFrame())
        self.clock.advance(1000)
        await self.send(UserMuteStoppedFrame())
        for _ in range(5):
            self.clock.advance(20)
            await self.user(0, sample_rate=24000)
        user, _ = await self.stop()

        # User audio resumed at 1.1 s.
        self.assertEqual(user[1100 * 32 :], bytes(len(user) - 1100 * 32))


class TestRecordingControlFrames(unittest.IsolatedAsyncioTestCase):
    """Tests for frame-driven recording control.

    AudioBufferStartRecordingFrame / AudioBufferStopRecordingFrame let any
    upstream processor start and stop recording from within the frame flow,
    triggering the same start_recording() / stop_recording() methods as the
    direct API.
    """

    async def test_start_recording_frame_enables_recording(self):
        """A start frame turns recording on so subsequent audio is buffered."""
        p = await _make_processor(start=False)

        await p.process_frame(AudioBufferStartRecordingFrame(), FrameDirection.DOWNSTREAM)

        audio = struct.pack("<hh", 1000, -1000)
        await p.process_frame(
            InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )

        user_track, _ = await _capture_track_audio(p)
        self.assertEqual(user_track, audio)
        await p.cleanup()

    async def test_audio_ignored_before_start_recording_frame(self):
        """Audio arriving before a start frame is not buffered."""
        p = await _make_processor(start=False)

        await p.process_frame(
            InputAudioRawFrame(audio=b"\x01\x02\x03\x04", sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )

        self.assertFalse(p.has_audio())
        await p.cleanup()

    async def test_stop_recording_frame_flushes_and_disables(self):
        """A stop frame flushes buffered audio and turns recording off."""
        p = await _make_processor()

        audio = struct.pack("<hh", 1000, -1000)
        await p.process_frame(
            InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )

        captured = {}
        event = asyncio.Event()

        async def on_track_audio_data(_, user, bot, sample_rate, num_channels):
            captured["user"] = user
            event.set()

        p.add_event_handler("on_track_audio_data", on_track_audio_data)
        await p.process_frame(AudioBufferStopRecordingFrame(), FrameDirection.DOWNSTREAM)

        await asyncio.wait_for(event.wait(), timeout=1)
        self.assertEqual(captured["user"], audio)
        self.assertFalse(p.has_audio())
        await _send_user_audio(p)
        self.assertFalse(p.has_audio(), "audio after the stop is not recorded")
        await p.cleanup()

    async def test_recording_control_frames_passed_downstream(self):
        """Control frames are re-pushed so other processors also react."""
        processor = AudioBufferProcessor(sample_rate=16000, num_channels=2)

        await run_test(
            processor,
            frames_to_send=[
                AudioBufferStartRecordingFrame(),
                AudioBufferStopRecordingFrame(),
            ],
            expected_down_frames=[
                AudioBufferStartRecordingFrame,
                AudioBufferStopRecordingFrame,
            ],
        )


class TestAutoStartRecording(unittest.IsolatedAsyncioTestCase):
    """Tests for the auto_start_recording constructor option.

    With auto_start_recording=True the processor starts recording as soon as
    it handles the StartFrame, without an explicit start_recording() call or
    an AudioBufferStartRecordingFrame.
    """

    async def test_auto_start_begins_recording_on_start_frame(self):
        """Recording is active right after pipeline start; audio is buffered."""
        p = await _make_processor(start=False, auto_start=True)

        audio = struct.pack("<hh", 1000, -1000)
        await p.process_frame(
            InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )

        user_track, _ = await _capture_track_audio(p)
        self.assertEqual(user_track, audio)
        await p.cleanup()

    async def test_auto_start_disabled_by_default(self):
        """Without the option, the StartFrame does not begin recording."""
        p = await _make_processor(start=False)
        await _send_user_audio(p)
        self.assertFalse(p.has_audio())
        await p.cleanup()

    async def test_auto_start_fires_started_event(self):
        """on_recording_started fires when auto-start kicks in."""
        p = AudioBufferProcessor(sample_rate=16000, auto_start_recording=True)

        fired = asyncio.Event()
        p.add_event_handler("on_recording_started", lambda _: fired.set())

        await run_test(p, frames_to_send=[], expected_down_frames=[])
        await asyncio.wait_for(fired.wait(), timeout=1)


class TestRecordingLifecycleEvents(unittest.IsolatedAsyncioTestCase):
    """Tests for the on_recording_started / on_recording_stopped events.

    These fire only on actual recording state transitions, decoupling the
    code that triggers recording (a direct call or a control frame) from
    code that wants to react to it (UI indicators, logging, etc.).
    """

    async def test_started_event_fires_on_start(self):
        """on_recording_started fires when recording transitions to active."""
        p = await _make_processor(start=False)

        fired = asyncio.Event()
        p.add_event_handler("on_recording_started", lambda _: fired.set())

        await p.start_recording()
        await asyncio.wait_for(fired.wait(), timeout=1)
        await p.cleanup()

    async def test_started_event_fires_via_frame(self):
        """on_recording_started fires when started by a control frame."""
        p = await _make_processor(start=False)

        fired = asyncio.Event()
        p.add_event_handler("on_recording_started", lambda _: fired.set())

        await p.process_frame(AudioBufferStartRecordingFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.wait_for(fired.wait(), timeout=1)
        await p.cleanup()

    async def test_started_event_not_refired_when_already_recording(self):
        """A redundant start (already recording) does not re-fire the event."""
        p = await _make_processor()  # already recording

        started = []
        p.add_event_handler("on_recording_started", lambda _: started.append(True))

        await p.start_recording()
        await asyncio.sleep(0.05)  # give any erroneously-scheduled handler a chance
        self.assertEqual(len(started), 0)
        await p.cleanup()

    async def test_redundant_start_preserves_buffered_audio(self):
        """A redundant start (already recording) does not reset the buffers."""
        p = await _make_processor()  # already recording

        await p.process_frame(
            InputAudioRawFrame(
                audio=struct.pack("<hh", 1000, -1000), sample_rate=16000, num_channels=1
            ),
            FrameDirection.DOWNSTREAM,
        )
        self.assertTrue(p.has_audio())

        await p.start_recording()
        self.assertTrue(p.has_audio())
        await p.cleanup()

    async def test_stopped_event_fires_with_final_audio_already_emitted(self):
        """on_recording_stopped fires; the final audio handler runs as part of stop."""
        p = await _make_processor()

        await p.process_frame(
            InputAudioRawFrame(
                audio=struct.pack("<hh", 1000, -1000), sample_rate=16000, num_channels=1
            ),
            FrameDirection.DOWNSTREAM,
        )

        audio_fired = asyncio.Event()
        stopped_fired = asyncio.Event()
        p.add_event_handler("on_audio_data", lambda *_: audio_fired.set())
        p.add_event_handler("on_recording_stopped", lambda _: stopped_fired.set())

        await p.stop_recording()

        await asyncio.wait_for(audio_fired.wait(), timeout=1)
        await asyncio.wait_for(stopped_fired.wait(), timeout=1)
        # By the time stop signals, recording is off and buffers are cleared.
        self.assertFalse(p.has_audio())
        await _send_user_audio(p)
        self.assertFalse(p.has_audio())
        await p.cleanup()

    async def test_stopped_event_not_fired_when_not_recording(self):
        """Stopping when not recording (e.g. EndFrame before start) does not fire."""
        p = await _make_processor(start=False)

        stopped = []
        p.add_event_handler("on_recording_stopped", lambda _: stopped.append(True))

        await p.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.05)
        self.assertEqual(len(stopped), 0)
        await p.cleanup()


TURN_SAMPLE_RATE = 16000

# 0.1s of mono audio. Every run of speech below is one chunk, so a turn's audio
# is one chunk per run its speaker contributed.
TURN_CHUNK = b"\x11\x00" * 1600


def _user_run():
    """One run of user speech, paced as a real mic would deliver it."""
    return [
        UserStartedSpeakingFrame(),
        SleepFrame(sleep=0.05),
        InputAudioRawFrame(audio=TURN_CHUNK, sample_rate=TURN_SAMPLE_RATE, num_channels=1),
        SleepFrame(sleep=0.05),
        UserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.2),
    ]


def _bot_run():
    """One run of bot speech.

    Bot audio is a DataFrame and queues, while the speaking frames are
    SystemFrames that skip the queue, so it needs time to drain before
    BotStoppedSpeakingFrame closes the run.
    """
    return [
        BotStartedSpeakingFrame(),
        SleepFrame(sleep=0.05),
        OutputAudioRawFrame(audio=TURN_CHUNK, sample_rate=TURN_SAMPLE_RATE, num_channels=1),
        SleepFrame(sleep=0.1),
        BotStoppedSpeakingFrame(),
        SleepFrame(sleep=0.2),
    ]


class TestTurnAudio(unittest.IsolatedAsyncioTestCase):
    """The turn audio events report each speaker once per turn."""

    async def _turn_events(self, frames):
        """Run frames through a recording processor, returning its turn audio events."""
        processor = AudioBufferProcessor(
            sample_rate=TURN_SAMPLE_RATE,
            num_channels=1,
            enable_turn_audio=True,
            auto_start_recording=True,
        )
        events = []

        @processor.event_handler("on_user_turn_audio")
        async def on_user(buffer, turn):
            events.append(("user", turn.turn_number, bytes(turn.audio)))

        @processor.event_handler("on_bot_turn_audio")
        async def on_bot(buffer, turn):
            events.append(("bot", turn.turn_number, bytes(turn.audio)))

        await run_test(
            processor,
            frames_to_send=frames,
            pipeline_params=PipelineParams(
                audio_in_sample_rate=TURN_SAMPLE_RATE, audio_out_sample_rate=TURN_SAMPLE_RATE
            ),
        )
        return events

    async def test_reports_each_speaker_once_for_a_turn(self):
        events = await self._turn_events([*_user_run(), *_bot_run()])

        # Turn 1 opens with the pipeline, so the first exchange lands there.
        self.assertEqual(events, [("user", 1, TURN_CHUNK), ("bot", 1, TURN_CHUNK)])

    async def test_joins_several_runs_of_speech_in_a_turn(self):
        # The user pauses mid-thought and the bot resumes after a function call,
        # so each speaks twice within one turn.
        events = await self._turn_events([*_user_run(), *_user_run(), *_bot_run(), *_bot_run()])

        self.assertEqual(events, [("user", 1, TURN_CHUNK * 2), ("bot", 1, TURN_CHUNK * 2)])

    async def test_numbers_successive_turns(self):
        events = await self._turn_events([*_user_run(), *_bot_run(), *_user_run(), *_bot_run()])

        self.assertEqual(
            events,
            [
                ("user", 1, TURN_CHUNK),
                ("bot", 1, TURN_CHUNK),
                ("user", 2, TURN_CHUNK),
                ("bot", 2, TURN_CHUNK),
            ],
        )

    async def test_reports_barged_in_audio_under_the_interrupted_turn(self):
        # The user barges in while the bot is speaking, which ends turn 1 and
        # starts turn 2 before the bot's cut-off audio is closed out.
        events = await self._turn_events(
            [
                *_user_run(),
                BotStartedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                OutputAudioRawFrame(audio=TURN_CHUNK, sample_rate=TURN_SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=0.1),
                UserStartedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                BotStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                InputAudioRawFrame(audio=TURN_CHUNK, sample_rate=TURN_SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=0.05),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.2),
                *_bot_run(),
            ]
        )

        self.assertEqual(
            events,
            [
                ("user", 1, TURN_CHUNK),
                ("bot", 1, TURN_CHUNK),
                ("user", 2, TURN_CHUNK),
                ("bot", 2, TURN_CHUNK),
            ],
        )

    async def test_silent_speaker_is_not_reported(self):
        # The bot greets and the user never replies, so turn 1 has no user audio.
        events = await self._turn_events(_bot_run())

        self.assertEqual(events, [("bot", 1, TURN_CHUNK)])

    async def test_turn_audio_needs_turn_tracking(self):
        # Turn boundaries come from the tracker, so without one there is nothing
        # to report. Say so rather than going quiet.
        processor = AudioBufferProcessor(
            sample_rate=TURN_SAMPLE_RATE, num_channels=1, enable_turn_audio=True
        )
        await processor.setup(
            FrameProcessorSetup(
                clock=SystemClock(),
                task_manager=TaskManager(),
                pipeline_worker=SimpleNamespace(  # type: ignore[arg-type]
                    app_resources=None, turn_tracking_observer=None
                ),
            )
        )

        with patch("pipecat.processors.audio.audio_buffer_processor.logger") as mock_logger:
            await processor.process_frame(
                StartFrame(audio_out_sample_rate=TURN_SAMPLE_RATE), FrameDirection.DOWNSTREAM
            )

        mock_logger.warning.assert_called_once()
        self.assertIn("enable_turn_tracking", mock_logger.warning.call_args[0][0])
        await processor.cleanup()

    async def test_deprecated_events_still_report_each_run_of_speech(self):
        # The superseded events keep their old shape: one call per run of
        # speech, four arguments, no turn number.
        processor = AudioBufferProcessor(
            sample_rate=TURN_SAMPLE_RATE,
            num_channels=1,
            enable_turn_audio=True,
            auto_start_recording=True,
        )
        runs = []

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            @processor.event_handler("on_user_turn_audio_data")
            async def on_user(buffer, audio, sample_rate, num_channels):
                runs.append(("user", bytes(audio)))

        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DeprecationWarning)
        self.assertIn("on_user_turn_audio", str(caught[0].message))

        # Two runs of user speech in one turn produce two calls.
        await run_test(
            processor,
            frames_to_send=[*_user_run(), *_user_run(), *_bot_run()],
            pipeline_params=PipelineParams(
                audio_in_sample_rate=TURN_SAMPLE_RATE, audio_out_sample_rate=TURN_SAMPLE_RATE
            ),
        )

        self.assertEqual(runs, [("user", TURN_CHUNK), ("user", TURN_CHUNK)])

    async def test_open_mic_audio_stays_out_of_the_interrupted_turn(self):
        # The mic keeps delivering while the bot speaks, so at a barge-in the
        # user's buffer holds the pre-roll leading into their interruption. That
        # audio belongs to the turn starting, not the one being interrupted.
        events = await self._turn_events(
            [
                *_user_run(),
                BotStartedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                OutputAudioRawFrame(audio=TURN_CHUNK, sample_rate=TURN_SAMPLE_RATE, num_channels=1),
                InputAudioRawFrame(audio=TURN_CHUNK, sample_rate=TURN_SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=0.1),
                UserStartedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                BotStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                InputAudioRawFrame(audio=TURN_CHUNK, sample_rate=TURN_SAMPLE_RATE, num_channels=1),
                SleepFrame(sleep=0.05),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.2),
            ]
        )

        turn_1_user = next(audio for who, turn, audio in events if who == "user" and turn == 1)
        self.assertEqual(turn_1_user, TURN_CHUNK)

    async def test_reports_the_turn_in_progress_when_recording_stops(self):
        # Stopping the recording leaves the turn open, and ending the pipeline
        # closes it. A conversation's last turn arrives this way.
        events = await self._turn_events(
            [*_user_run(), *_bot_run(), AudioBufferStopRecordingFrame(), SleepFrame(sleep=0.2)]
        )

        self.assertEqual(events, [("user", 1, TURN_CHUNK), ("bot", 1, TURN_CHUNK)])

    async def test_resampled_bot_audio_keeps_every_sample_across_a_pause(self):
        """A pause inside a run of bot speech doesn't drop the resampler's tail."""
        chunk = b"\x11\x00" * 2400  # 0.1 s at 24 kHz
        events = await self._turn_events(
            [
                *_user_run(),
                BotStartedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                OutputAudioRawFrame(audio=chunk, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.4),
                OutputAudioRawFrame(audio=chunk, sample_rate=24000, num_channels=1),
                SleepFrame(sleep=0.2),
                BotStoppedSpeakingFrame(),
                SleepFrame(sleep=0.2),
            ]
        )

        expected = b""
        for _ in range(2):
            resampler = create_stream_resampler()
            expected += await resampler.resample(chunk, 24000, 16000) + await resampler.flush()
        self.assertEqual(events[1], ("bot", 1, expected))


if __name__ == "__main__":
    unittest.main()
