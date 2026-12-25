#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputDTMFFrame,
    InterruptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.processors.aggregators.dtmf_aggregator import DTMFAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


class TestDTMFAggregator(unittest.IsolatedAsyncioTestCase):
    async def test_basic_aggregation_with_pound(self):
        """Test basic DTMF aggregation ending with pound key."""
        aggregator = DTMFAggregator()
        frames_to_send = [
            InputDTMFFrame(button=KeypadEntry.ONE),
            InputDTMFFrame(button=KeypadEntry.TWO),
            InputDTMFFrame(button=KeypadEntry.THREE),
            InputDTMFFrame(button=KeypadEntry.POUND),
        ]
        expected_down_frames = [
            InputDTMFFrame,
            InterruptionFrame,
            InputDTMFFrame,
            InputDTMFFrame,
            InputDTMFFrame,
            TranscriptionFrame,
        ]

        received_down_frames, _ = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

        # Find and verify the TranscriptionFrame
        transcription_frames = [
            f for f in received_down_frames if isinstance(f, TranscriptionFrame)
        ]
        self.assertEqual(len(transcription_frames), 1)
        self.assertEqual(transcription_frames[0].text, "DTMF: 123#")
        self.assertTrue(transcription_frames[0].finalized)

    async def test_timeout_aggregation(self):
        """Test DTMF aggregation with timeout flush."""
        aggregator = DTMFAggregator(timeout=0.1)
        frames_to_send = [
            InputDTMFFrame(button=KeypadEntry.ONE),
            InputDTMFFrame(button=KeypadEntry.TWO),
            SleepFrame(),  # This should trigger timeout
            InputDTMFFrame(button=KeypadEntry.THREE),
            SleepFrame(),  # This should trigger another timeout
        ]
        expected_down_frames = [
            InputDTMFFrame,
            InterruptionFrame,
            InputDTMFFrame,
            TranscriptionFrame,  # First aggregation "12"
            InputDTMFFrame,
            InterruptionFrame,
            TranscriptionFrame,  # Second aggregation "3"
        ]

        received_down_frames, _ = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

        # Find the TranscriptionFrames
        transcription_frames = [
            f for f in received_down_frames if isinstance(f, TranscriptionFrame)
        ]
        self.assertEqual(len(transcription_frames), 2)
        self.assertEqual(transcription_frames[0].text, "DTMF: 12")
        self.assertEqual(transcription_frames[1].text, "DTMF: 3")
        self.assertTrue(all(f.finalized for f in transcription_frames))

    async def test_new_digits_during_timeout_flush_start_a_new_sequence(self):
        """Digits received while delivering a timeout flush belong to the next entry."""
        aggregator = DTMFAggregator(timeout=0.01)
        first_transcription = asyncio.Event()
        release_first_push = asyncio.Event()
        next_terminator = asyncio.Event()
        transcripts: list[str] = []
        direction = FrameDirection.DOWNSTREAM

        @aggregator.event_handler("on_before_push_frame")
        async def on_before_push_frame(_processor: DTMFAggregator, frame: Frame):
            if isinstance(frame, TranscriptionFrame) and frame.text == "DTMF: 1":
                first_transcription.set()
                await release_first_push.wait()

        @aggregator.event_handler("on_after_push_frame")
        async def on_after_push_frame(_processor: DTMFAggregator, frame: Frame):
            if isinstance(frame, TranscriptionFrame):
                transcripts.append(frame.text)
            elif isinstance(frame, InputDTMFFrame) and frame.button == KeypadEntry.POUND:
                next_terminator.set()

        await aggregator.setup(frame_processor_setup(TaskManager()))
        try:
            await aggregator.process_frame(StartFrame(), direction)
            await aggregator.process_frame(InputDTMFFrame(button=KeypadEntry.ONE), direction)
            await asyncio.wait_for(first_transcription.wait(), timeout=1)

            await aggregator.process_frame(InputDTMFFrame(button=KeypadEntry.TWO), direction)
            async with asyncio.TaskGroup() as group:
                group.create_task(
                    aggregator.process_frame(InputDTMFFrame(button=KeypadEntry.POUND), direction)
                )
                await asyncio.wait_for(next_terminator.wait(), timeout=1)
                release_first_push.set()

            self.assertEqual(transcripts, ["DTMF: 1", "DTMF: 2#"])
        finally:
            release_first_push.set()
            await aggregator.cleanup()

    async def test_multiple_aggregations(self):
        """Test multiple DTMF sequences with pound termination."""
        aggregator = DTMFAggregator(timeout=0.2)
        frames_to_send = [
            InputDTMFFrame(button=KeypadEntry.ONE),
            InputDTMFFrame(button=KeypadEntry.TWO),
            InputDTMFFrame(button=KeypadEntry.POUND),  # First sequence
            SleepFrame(),
            InputDTMFFrame(button=KeypadEntry.FOUR),
            InputDTMFFrame(button=KeypadEntry.FIVE),
            SleepFrame(),  # Second sequence via timeout
        ]
        expected_down_frames = [
            InputDTMFFrame,
            InterruptionFrame,
            InputDTMFFrame,
            InputDTMFFrame,
            TranscriptionFrame,  # "12#"
            InputDTMFFrame,
            InterruptionFrame,
            InputDTMFFrame,
            TranscriptionFrame,  # "45"
        ]

        received_down_frames, _ = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

        transcription_frames = [
            f for f in received_down_frames if isinstance(f, TranscriptionFrame)
        ]
        self.assertEqual(len(transcription_frames), 2)
        self.assertEqual(transcription_frames[0].text, "DTMF: 12#")
        self.assertEqual(transcription_frames[1].text, "DTMF: 45")

    async def test_end_frame_flush(self):
        """Test that EndFrame flushes pending aggregation."""
        aggregator = DTMFAggregator(timeout=1.0)
        frames_to_send = [
            InputDTMFFrame(button=KeypadEntry.ONE),
            InputDTMFFrame(button=KeypadEntry.TWO),
            SleepFrame(),  # Allow time for aggregation
            EndFrame(),
        ]
        expected_down_frames = [
            InputDTMFFrame,
            InterruptionFrame,
            InputDTMFFrame,
            TranscriptionFrame,  # Should flush before EndFrame
            EndFrame,
        ]

        received_down_frames, _ = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            send_end_frame=False,  # We're sending one in the test to test EndFrame logic
        )

        transcription_frames = [
            f for f in received_down_frames if isinstance(f, TranscriptionFrame)
        ]
        self.assertEqual(len(transcription_frames), 1)
        self.assertEqual(transcription_frames[0].text, "DTMF: 12")

    async def test_end_frame_waits_for_in_flight_timeout_transcription(self):
        """Graceful shutdown forwards the timeout transcription once before EndFrame."""
        aggregator = DTMFAggregator(timeout=0.01)
        transcription_started = asyncio.Event()
        release_push = asyncio.Event()
        received: list[str] = []
        direction = FrameDirection.DOWNSTREAM

        @aggregator.event_handler("on_before_push_frame")
        async def on_before_push_frame(_processor: DTMFAggregator, frame: Frame):
            if isinstance(frame, TranscriptionFrame):
                transcription_started.set()
                await release_push.wait()

        @aggregator.event_handler("on_after_push_frame")
        async def on_after_push_frame(_processor: DTMFAggregator, frame: Frame):
            if isinstance(frame, TranscriptionFrame):
                received.append(frame.text)
            elif isinstance(frame, EndFrame):
                received.append("end")

        await aggregator.setup(frame_processor_setup(TaskManager()))
        try:
            await aggregator.process_frame(StartFrame(), direction)
            await aggregator.process_frame(InputDTMFFrame(button=KeypadEntry.ONE), direction)
            await asyncio.wait_for(transcription_started.wait(), timeout=1)

            async with asyncio.TaskGroup() as group:
                group.create_task(aggregator.process_frame(EndFrame(), direction))
                await asyncio.sleep(0)
                release_push.set()

            self.assertEqual(received, ["DTMF: 1", "end"])
        finally:
            release_push.set()
            await aggregator.cleanup()

    async def test_custom_prefix(self):
        """Test custom prefix configuration."""
        aggregator = DTMFAggregator(prefix="Menu: ")
        frames_to_send = [
            InputDTMFFrame(button=KeypadEntry.ONE),
            InputDTMFFrame(button=KeypadEntry.POUND),
        ]
        expected_down_frames = [
            InputDTMFFrame,
            InterruptionFrame,
            InputDTMFFrame,
            TranscriptionFrame,
        ]

        received_down_frames, _ = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

        transcription_frames = [
            f for f in received_down_frames if isinstance(f, TranscriptionFrame)
        ]
        self.assertEqual(len(transcription_frames), 1)
        self.assertEqual(transcription_frames[0].text, "Menu: 1#")

    async def test_custom_termination_digit(self):
        """Test custom termination digit configuration."""
        aggregator = DTMFAggregator(termination_digit=KeypadEntry.STAR)
        frames_to_send = [
            InputDTMFFrame(button=KeypadEntry.ONE),
            InputDTMFFrame(button=KeypadEntry.TWO),
            InputDTMFFrame(button=KeypadEntry.STAR),  # Custom terminator
        ]
        expected_down_frames = [
            InputDTMFFrame,
            InterruptionFrame,
            InputDTMFFrame,
            InputDTMFFrame,
            TranscriptionFrame,
        ]

        received_down_frames, _ = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

        transcription_frames = [
            f for f in received_down_frames if isinstance(f, TranscriptionFrame)
        ]
        self.assertEqual(len(transcription_frames), 1)
        self.assertEqual(transcription_frames[0].text, "DTMF: 12*")

    async def test_all_keypad_entries(self):
        """Test all possible keypad entries."""
        aggregator = DTMFAggregator()
        frames_to_send = [
            InputDTMFFrame(button=KeypadEntry.ZERO),
            InputDTMFFrame(button=KeypadEntry.ONE),
            InputDTMFFrame(button=KeypadEntry.TWO),
            InputDTMFFrame(button=KeypadEntry.THREE),
            InputDTMFFrame(button=KeypadEntry.FOUR),
            InputDTMFFrame(button=KeypadEntry.FIVE),
            InputDTMFFrame(button=KeypadEntry.SIX),
            InputDTMFFrame(button=KeypadEntry.SEVEN),
            InputDTMFFrame(button=KeypadEntry.EIGHT),
            InputDTMFFrame(button=KeypadEntry.NINE),
            InputDTMFFrame(button=KeypadEntry.STAR),
            InputDTMFFrame(button=KeypadEntry.POUND),
        ]

        # All the InputDTMFFrames plus one TranscriptionFrame
        expected_down_frames = (
            [InputDTMFFrame, InterruptionFrame]
            + [InputDTMFFrame] * (len(frames_to_send) - 1)
            + [TranscriptionFrame]
        )

        received_down_frames, _ = await run_test(
            aggregator,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

        transcription_frames = [
            f for f in received_down_frames if isinstance(f, TranscriptionFrame)
        ]
        self.assertEqual(len(transcription_frames), 1)
        self.assertEqual(transcription_frames[0].text, "DTMF: 0123456789*#")


if __name__ == "__main__":
    unittest.main()
