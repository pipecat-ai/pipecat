#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.frames.frames import (
    TextFrame,
    TranscriptionFrame,
)
from pipecat.processors.idle_frame_processor import IdleFrameProcessor
from pipecat.tests.utils import SleepFrame, run_test


class TestIdleFrameProcessor(unittest.IsolatedAsyncioTestCase):
    async def test_basic_idle_detection(self):
        """Test that idle callback is triggered after timeout."""
        callback_called = asyncio.Event()

        async def idle_callback(processor):
            callback_called.set()

        processor = IdleFrameProcessor(callback=idle_callback, timeout=0.1)

        await run_test(
            processor,
            frames_to_send=[SleepFrame(sleep=0.2)],
            expected_down_frames=[],
        )

        assert callback_called.is_set(), "Idle callback was not called"

    async def test_activity_resets_timer(self):
        """Test that receiving frames resets the idle timer."""
        callback_called = asyncio.Event()

        async def idle_callback(processor):
            callback_called.set()

        processor = IdleFrameProcessor(callback=idle_callback, timeout=0.2)

        await run_test(
            processor,
            frames_to_send=[
                SleepFrame(sleep=0.1),
                TextFrame(text="hello"),
                SleepFrame(sleep=0.1),
                TextFrame(text="world"),
                SleepFrame(sleep=0.1),
            ],
            expected_down_frames=[TextFrame, TextFrame],
        )

        assert not callback_called.is_set()

    async def test_cleanup_leaves_no_tasks_running(self):
        """Cleanup cancels the processor's own tasks as well as the idle task."""

        async def idle_callback(processor):
            pass

        processor = IdleFrameProcessor(callback=idle_callback, timeout=5)

        await run_test(
            processor,
            frames_to_send=[TextFrame(text="hello")],
            expected_down_frames=[TextFrame],
        )

        leftover = [
            t.get_name()
            for t in asyncio.all_tasks()
            if not t.done() and t.get_name().startswith(f"{processor}::")
        ]
        self.assertEqual(leftover, [])

    async def test_specific_frame_types(self):
        """Test that only monitored frame types reset the idle timer."""
        callback_called = asyncio.Event()

        async def idle_callback(processor):
            callback_called.set()

        processor = IdleFrameProcessor(
            callback=idle_callback,
            timeout=0.15,
            types=[TranscriptionFrame],
        )

        await run_test(
            processor,
            frames_to_send=[
                SleepFrame(sleep=0.1),
                TextFrame(text="this should not reset"),
                SleepFrame(sleep=0.2),
            ],
            expected_down_frames=[TextFrame],
        )

        assert callback_called.is_set()


if __name__ == "__main__":
    unittest.main()
