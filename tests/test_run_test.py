#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio

import pytest

from pipecat.frames.frames import TextFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameProcessorSetup
from pipecat.tests.utils import run_test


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
