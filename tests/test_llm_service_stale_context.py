#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A context frame overtaken by the frame that voids its turn must not start a run."""

import asyncio
import unittest

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMServiceMetadataFrame,
    TextFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import run_test
from tests.test_llm_service import MockLLMService


class _ContextThenInterruption(FrameProcessor):
    """Pushes a context frame and then voids its turn back to back, as the user
    aggregator does when the user resumes right after inference was triggered
    (an interruption) or a speculative turn is withdrawn (a response cancel)."""

    def __init__(
        self,
        yield_between: bool = False,
        speculation: bool = False,
        interruptible: bool = True,
        cancel: bool = False,
    ):
        super().__init__()
        self._yield_between = yield_between
        self._speculation = speculation
        self._interruptible = interruptible
        self._cancel = cancel

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame) and frame.text == "go":
            context_frame = LLMContextFrame(context=LLMContext(), speculation=self._speculation)
            context_frame.interruptible = self._interruptible
            await self.push_frame(context_frame)
            if self._yield_between:
                await asyncio.sleep(0.05)
            if self._cancel:
                await self.push_frame(UserTurnResponseCancelFrame())
            else:
                await self.broadcast_interruption()
            return
        await self.push_frame(frame, direction)


class _Passthrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _RecordingLLM(MockLLMService):
    def __init__(self, realtime: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.runs = []
        self._realtime = realtime

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        return LLMServiceMetadataFrame(service_name=self.name, is_realtime_service=self._realtime)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.runs.append(frame)
        elif not isinstance(frame, (InterruptionFrame, UserTurnResponseCancelFrame)):
            await self.push_frame(frame, direction)


class TestStaleContextAfterInterruption(unittest.IsolatedAsyncioTestCase):
    async def _run(self, *, realtime=False, direct=False, **emitter_kwargs) -> list:
        llm = _RecordingLLM(realtime=realtime, enable_direct_mode=direct)
        processors = [_ContextThenInterruption(**emitter_kwargs)]
        if direct:
            # A direct-mode service has no queue of its own, so the overtake
            # happens in a queued processor upstream of it.
            processors.append(_Passthrough())
        await run_test(
            Pipeline([*processors, llm]),
            frames_to_send=[TextFrame("go"), TextFrame("pad")],
            expected_down_frames=None,
        )
        return llm.runs

    async def test_context_overtaken_by_interruption_is_dropped(self):
        self.assertEqual(await self._run(), [])

    async def test_context_ahead_of_interruption_still_reaches_the_service(self):
        # Processed before the interruption arrives, so the service sees it and
        # the interruption cancels the run the usual way.
        self.assertEqual(len(await self._run(yield_between=True)), 1)

    async def test_context_overtaken_upstream_of_direct_mode_service_is_dropped(self):
        self.assertEqual(await self._run(direct=True), [])

    async def test_non_interruptible_context_is_kept(self):
        self.assertEqual(len(await self._run(interruptible=False)), 1)

    async def test_realtime_service_keeps_overtaken_context(self):
        # A realtime service's context frame configures or syncs the session.
        self.assertEqual(len(await self._run(realtime=True)), 1)

    async def test_speculative_context_overtaken_by_cancel_is_dropped(self):
        self.assertEqual(await self._run(speculation=True, cancel=True), [])

    async def test_committed_context_is_not_dropped_by_cancel(self):
        self.assertEqual(len(await self._run(cancel=True)), 1)


if __name__ == "__main__":
    unittest.main()
