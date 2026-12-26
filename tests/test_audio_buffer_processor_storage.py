#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pipecat.audio.recording.base_recording_storage import BaseRecordingStorage
from pipecat.clocks.base_clock import BaseClock
from pipecat.frames.frames import (
    AudioBufferStartRecordingFrame,
    AudioBufferStopRecordingFrame,
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    StartFrame,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager

SAMPLE_RATE = 16000
ONE_SECOND = SAMPLE_RATE * 2
THIRTY_SECONDS = ONE_SECOND * 30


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


class FakeStorage(BaseRecordingStorage):
    def __init__(
        self,
        write_delay: float = 0,
        finish_delay: float = 0,
        fail_on_write: int | None = None,
        error: Exception | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.calls: list[tuple] = []
        self.write_delay = write_delay
        self._finish_delay = finish_delay
        self._finished = 0
        self._fail_on_write = fail_on_write
        self._error = error or RuntimeError("upload failed")
        self._writes = 0

    async def _start(self, sample_rate: int, num_channels: int):
        self.calls.append(("start", sample_rate, num_channels))

    async def _write(self, audio: bytes):
        index = self._writes
        self._writes += 1
        await asyncio.sleep(self.write_delay)
        if index == self._fail_on_write:
            raise self._error
        self.calls.append(("write", audio))

    async def _finish(self) -> str:
        await asyncio.sleep(self._finish_delay)
        self.calls.append(("finish",))
        self._finished += 1
        return f"fake://recording-{self._finished}"

    async def _abort(self):
        self.calls.append(("abort",))

    def names(self) -> list[str]:
        return [call[0] for call in self.calls]

    def written(self) -> bytes:
        return b"".join(call[1] for call in self.calls if call[0] == "write")


def _make_processor(storage: FakeStorage, **kwargs) -> AudioBufferProcessor:
    return AudioBufferProcessor(sample_rate=SAMPLE_RATE, num_channels=1, storage=storage, **kwargs)


def _user_audio(seconds: float) -> tuple[list[InputAudioRawFrame], bytes]:
    """10 ms frames whose samples count up, so order and content can be checked."""
    samples = int(SAMPLE_RATE * seconds)
    audio = struct.pack(f"<{samples}h", *(i % 30000 for i in range(samples)))
    frames = [
        InputAudioRawFrame(audio=audio[i : i + 320], sample_rate=SAMPLE_RATE, num_channels=1)
        for i in range(0, len(audio), 320)
    ]
    return frames, audio


class TestAudioBufferProcessorStorage(unittest.IsolatedAsyncioTestCase):
    async def test_stores_recording_in_thirty_second_chunks(self):
        storage = FakeStorage()
        processor = _make_processor(storage, auto_start_recording=True)
        clock = _FakeClock()
        await processor.setup(
            FrameProcessorSetup(
                clock=clock,
                task_manager=TaskManager(),
                pipeline_worker=SimpleNamespace(app_resources=None),  # type: ignore[arg-type]
            )
        )
        await processor.process_frame(
            StartFrame(audio_out_sample_rate=SAMPLE_RATE), FrameDirection.DOWNSTREAM
        )
        frames, audio = _user_audio(61)

        # The frames arrive as they are said, one every 10 ms.
        for frame in frames:
            clock.advance(10)
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        await processor.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
        await processor.cleanup()

        self.assertEqual(storage.calls[0], ("start", SAMPLE_RATE, 1))
        self.assertEqual(storage.names()[-1], "finish")
        # Each write during the call is 30 s, handed over a second after its
        # end; the write at the end holds the last second.
        writes = [call[1] for call in storage.calls if call[0] == "write"]
        self.assertEqual([len(w) for w in writes], [THIRTY_SECONDS, THIRTY_SECONDS, ONE_SECOND])
        self.assertEqual(storage.written(), audio)

    async def test_slow_storage_keeps_order_and_stop_does_not_wait(self):
        storage = FakeStorage(write_delay=0.02, finish_delay=0.1)
        processor = _make_processor(storage, buffer_size=640, auto_start_recording=True)
        frames, audio = _user_audio(0.2)
        names_at_stop: list[str] = []
        stored: list[tuple[list[str], str]] = []

        @processor.event_handler("on_recording_stopped")
        async def on_recording_stopped(processor):
            names_at_stop.extend(storage.names())

        @processor.event_handler("on_recording_stored")
        async def on_recording_stored(processor, location):
            stored.append((storage.names(), location))

        await run_test(processor, frames_to_send=frames)

        self.assertEqual(storage.written(), audio)
        self.assertNotIn("finish", names_at_stop)
        self.assertEqual(len(stored), 1)
        names_at_stored, location = stored[0]
        self.assertEqual(names_at_stored[-1], "finish")
        self.assertEqual(location, "fake://recording-1")

    async def test_recording_stopped_mid_call_is_stored_before_cleanup_ends(self):
        storage = FakeStorage(finish_delay=0.2)
        processor = _make_processor(storage, buffer_size=640)
        frames, _ = _user_audio(0.1)
        locations: list[str] = []

        @processor.event_handler("on_recording_stored")
        async def on_recording_stored(processor, location):
            locations.append(location)

        await run_test(
            processor,
            frames_to_send=[
                AudioBufferStartRecordingFrame(),
                SleepFrame(sleep=0.05),
                *frames,
                SleepFrame(sleep=0.05),
                AudioBufferStopRecordingFrame(),
            ],
        )

        self.assertEqual(storage.names()[-1], "finish")
        self.assertEqual(locations, ["fake://recording-1"])

    async def test_failure_aborts_and_pushes_error(self):
        storage = FakeStorage(fail_on_write=1)
        processor = _make_processor(storage, buffer_size=640, auto_start_recording=True)
        frames, _ = _user_audio(0.2)

        # Audio is handed to storage once it is a second old.
        await run_test(
            processor,
            frames_to_send=[*frames[:10], SleepFrame(sleep=1.1), *frames[10:]],
            expected_up_frames=[ErrorFrame],
        )

        self.assertEqual(storage.names(), ["start", "write", "abort"])

    async def test_failure_with_permanent_http_status_keeps_processor_usable(self):
        error = RuntimeError("forbidden")
        error.status_code = 403  # type: ignore[attr-defined]
        storage = FakeStorage(fail_on_write=0, error=error)
        processor = _make_processor(storage, buffer_size=640, auto_start_recording=True)
        frames, _ = _user_audio(0.1)

        (_, up_frames) = await run_test(
            processor, frames_to_send=frames, expected_up_frames=[ErrorFrame]
        )

        self.assertTrue(processor.is_usable)
        self.assertFalse(up_frames[0].category.is_permanent)

    async def test_each_recording_is_stored_separately(self):
        storage = FakeStorage()
        processor = _make_processor(storage, buffer_size=640)
        frames, _ = _user_audio(0.1)

        await run_test(
            processor,
            # Input audio is a system frame and would overtake the control
            # frames that start and stop recording, so each group waits.
            frames_to_send=[
                AudioBufferStartRecordingFrame(),
                SleepFrame(sleep=0.05),
                *frames,
                SleepFrame(sleep=0.05),
                AudioBufferStopRecordingFrame(),
                SleepFrame(sleep=0.05),
                AudioBufferStartRecordingFrame(),
                SleepFrame(sleep=0.05),
                *frames,
                SleepFrame(sleep=0.05),
                AudioBufferStopRecordingFrame(),
            ],
        )

        names = storage.names()
        self.assertEqual(names[0], "start")
        self.assertEqual(names.count("start"), 2)
        self.assertEqual(names.count("finish"), 2)
        self.assertEqual(names[names.index("finish") + 1], "start")
        self.assertEqual(names[-1], "finish")

    async def test_recording_without_audio_stores_nothing(self):
        storage = FakeStorage()
        processor = _make_processor(storage, auto_start_recording=True)

        await run_test(processor, frames_to_send=[])

        self.assertEqual(storage.calls, [])

    async def test_cleanup_aborts_storage_that_does_not_finish_in_time(self):
        storage = FakeStorage(finish_delay=10, cleanup_timeout_secs=0.2)
        processor = _make_processor(storage, buffer_size=640, auto_start_recording=True)
        frames, _ = _user_audio(0.1)
        locations: list[str] = []

        @processor.event_handler("on_recording_stored")
        async def on_recording_stored(processor, location):
            locations.append(location)

        await asyncio.wait_for(run_test(processor, frames_to_send=frames), timeout=5)

        self.assertEqual(storage.names()[-1], "abort")
        self.assertEqual(locations, [])

    async def test_sharing_a_storage_between_processors_raises(self):
        storage = FakeStorage()
        task_manager = TaskManager()

        await storage.setup(task_manager)
        with self.assertRaises(RuntimeError):
            await storage.setup(task_manager)
        await storage.cleanup()

    async def test_storage_reused_after_cleanup_timed_out_stores_the_next_session(self):
        storage = FakeStorage(write_delay=10, cleanup_timeout_secs=0.2)
        frames, _ = _user_audio(0.1)
        processor = _make_processor(storage, buffer_size=640, auto_start_recording=True)
        await asyncio.wait_for(run_test(processor, frames_to_send=frames), timeout=5)

        storage.write_delay = 0
        storage.calls.clear()
        locations: list[str] = []
        processor = _make_processor(storage, buffer_size=640, auto_start_recording=True)

        @processor.event_handler("on_recording_stored")
        async def on_recording_stored(processor, location):
            locations.append(location)

        frames, audio = _user_audio(0.1)
        await run_test(processor, frames_to_send=frames)

        self.assertEqual(storage.written(), audio)
        self.assertEqual(len(locations), 1)


if __name__ == "__main__":
    unittest.main()
