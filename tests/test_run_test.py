#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio

import pytest

from pipecat.frames.frames import TextFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameProcessorSetup
from pipecat.tests.utils import WaitUntilFrame, run_test


class _SlowSetupProcessor(FrameProcessor):
    """Takes longer to set up than the test waits for the pipeline to start."""

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        await asyncio.sleep(10)


@pytest.mark.asyncio
async def test_a_pipeline_that_does_not_start_in_time_leaves_nothing_running():
    with pytest.raises(TimeoutError):
        await run_test(
            _SlowSetupProcessor(), frames_to_send=[TextFrame(text="hi")], start_timeout=0.1
        )

    assert asyncio.all_tasks() == {asyncio.current_task()}


class _SlowEchoProcessor(FrameProcessor):
    """Records each text frame a while after it arrives."""

    def __init__(self):
        super().__init__()
        self.texts: list[str] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            self.create_task(self._record_later(frame.text))
        await self.push_frame(frame, direction)

    async def _record_later(self, text: str):
        await asyncio.sleep(0.05)
        self.texts.append(text)


@pytest.mark.asyncio
async def test_wait_until_frame_holds_the_next_frame_until_its_condition_holds():
    processor = _SlowEchoProcessor()
    seen_before_second = []

    def first_recorded():
        seen_before_second[:] = processor.texts
        return processor.texts == ["first"]

    await run_test(
        processor,
        frames_to_send=[
            TextFrame(text="first"),
            WaitUntilFrame(condition=first_recorded),
            TextFrame(text="second"),
            WaitUntilFrame(condition=lambda: len(processor.texts) == 2),
        ],
    )

    assert seen_before_second == ["first"]
    assert processor.texts == ["first", "second"]


@pytest.mark.asyncio
async def test_wait_until_frame_fails_the_test_when_its_condition_never_holds():
    with pytest.raises(TimeoutError):
        await run_test(
            FrameProcessor(), frames_to_send=[WaitUntilFrame(condition=lambda: False, timeout=0.1)]
        )

    assert asyncio.all_tasks() == {asyncio.current_task()}
