#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""How an ``LLMSwitcher`` with ``retry_on_failover`` keeps and retries the request it answers."""

import asyncio
import unittest
from unittest.mock import patch

from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    ManuallySwitchServiceFrame,
    TextFrame,
)
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.service_switcher import (
    ServiceSwitcherStrategyFailover,
    ServiceSwitcherStrategyManual,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test


class _AnsweringLLM(LLMService):
    """An LLM that answers each context with its name, or fails on it.

    With ``fail``, it reports an error before it answers: ``"permanent"``
    leaves it unusable, ``"transient"`` is one it carries on from. It then
    ends its response ``end_delay`` seconds later, as a real service does.
    With ``fail_between_requests``, a ``TextFrame`` makes it report a
    permanent error, as a connection lost while it has no request does. It
    records each context it is asked to answer, with the direction it came
    from.
    """

    def __init__(
        self,
        name: str,
        fail: str | None = None,
        end_delay: float = 0,
        fail_between_requests: bool = False,
    ):
        settings = LLMSettings(
            model="test-model",
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=None,
            user_turn_completion_config=None,
        )
        super().__init__(name=name, settings=settings)
        self.fail = fail
        self.end_delay = end_delay
        self.fail_between_requests = fail_between_requests
        self.requests: list[tuple[LLMContext, FrameDirection]] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            if isinstance(frame, TextFrame) and self.fail_between_requests:
                await self.push_error("connection lost", force_treat_as_permanent=True)
            await self.push_frame(frame, direction)
            return
        self.requests.append((frame.context, direction))
        await self.push_frame(LLMFullResponseStartFrame())
        if self.fail:
            await self.push_error(
                "connection lost", force_treat_as_permanent=self.fail == "permanent"
            )
            await asyncio.sleep(self.end_delay)
        else:
            await self.push_frame(LLMTextFrame(text=self.name))
        await self.push_frame(LLMFullResponseEndFrame())


class _SwitchOnAnyError(ServiceSwitcherStrategyManual):
    """Switches to the next service on any error, even one its service carries on from."""

    async def handle_error(self, error: ErrorFrame) -> FrameProcessor | None:
        index = self.services.index(self.active_service)
        return await self._set_active_if_available(self.services[(index + 1) % len(self.services)])


def _context() -> LLMContext:
    return LLMContext(messages=[{"role": "user", "content": "Hi"}])


def _responses(frames) -> list[tuple[type[Frame], str | None]]:
    """The responses' frames, with the text of each text frame."""
    return [
        (type(f), getattr(f, "text", None))
        for f in frames
        if isinstance(f, (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame))
    ]


class TestLLMSwitcherRequestTracking(unittest.IsolatedAsyncioTestCase):
    def _switcher(self, *llms, strategy_type=ServiceSwitcherStrategyFailover) -> LLMSwitcher:
        return LLMSwitcher(llms=list(llms), strategy_type=strategy_type, retry_on_failover=True)

    async def test_the_retry_follows_the_failed_response_and_nothing_else_comes_out(self):
        primary = _AnsweringLLM("primary", fail="permanent", end_delay=0.1)
        backup = _AnsweringLLM("backup")
        context = _context()

        down, up = await run_test(
            self._switcher(primary, backup),
            frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.3)],
        )

        self.assertEqual(primary.requests, [(context, FrameDirection.DOWNSTREAM)])
        self.assertEqual(backup.requests, [(context, FrameDirection.DOWNSTREAM)])
        self.assertEqual(
            _responses(down),
            [
                (LLMFullResponseStartFrame, None),
                (LLMFullResponseEndFrame, None),
                (LLMFullResponseStartFrame, None),
                (LLMTextFrame, "backup"),
                (LLMFullResponseEndFrame, None),
            ],
        )
        # The frame that holds the retry back until the failed response ends
        # stays inside the switcher.
        self.assertEqual([f for f in down if type(f).__module__ != "pipecat.frames.frames"], [])
        self.assertEqual([f for f in up if isinstance(f, ErrorFrame)], [])

    async def test_a_request_travelling_upstream_is_retried_upstream(self):
        primary = _AnsweringLLM("primary", fail="permanent")
        backup = _AnsweringLLM("backup")
        context = _context()

        await run_test(
            self._switcher(primary, backup),
            frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.2)],
            frames_to_send_direction=FrameDirection.UPSTREAM,
        )

        self.assertEqual(primary.requests, [(context, FrameDirection.UPSTREAM)])
        self.assertEqual(backup.requests, [(context, FrameDirection.UPSTREAM)])

    async def test_a_failure_with_no_switch_is_not_sent_again(self):
        primary = _AnsweringLLM("primary", fail="permanent")
        backup = _AnsweringLLM("backup")
        context = _context()

        await run_test(
            self._switcher(primary, backup, strategy_type=ServiceSwitcherStrategyManual),
            frames_to_send=[
                LLMContextFrame(context=context),
                SleepFrame(sleep=0.2),
                # A switch made later doesn't bring the request back either.
                ManuallySwitchServiceFrame(service=backup),
                SleepFrame(sleep=0.1),
            ],
        )

        self.assertEqual(primary.requests, [(context, FrameDirection.DOWNSTREAM)])
        self.assertEqual(backup.requests, [])

    async def test_an_error_its_llm_carries_on_from_is_not_retried(self):
        primary = _AnsweringLLM("primary", fail="transient")
        backup = _AnsweringLLM("backup")
        context = _context()

        switcher = self._switcher(primary, backup, strategy_type=_SwitchOnAnyError)
        await run_test(
            switcher, frames_to_send=[LLMContextFrame(context=context), SleepFrame(sleep=0.2)]
        )

        self.assertIs(switcher.active_llm, backup)
        self.assertEqual(primary.requests, [(context, FrameDirection.DOWNSTREAM)])
        self.assertEqual(backup.requests, [])

    async def test_a_failure_between_requests_retries_nothing(self):
        primary = _AnsweringLLM("primary", fail_between_requests=True)
        backup = _AnsweringLLM("backup")
        context = _context()

        switcher = self._switcher(primary, backup)
        errors: list[str] = []
        sink = logger.add(lambda m: errors.append(m.record["message"]), level="ERROR")
        try:
            down, up = await run_test(
                switcher,
                frames_to_send=[
                    TextFrame(text="hello"),
                    SleepFrame(sleep=0.1),
                    LLMContextFrame(context=context),
                    SleepFrame(sleep=0.1),
                ],
            )
        finally:
            logger.remove(sink)

        self.assertIs(switcher.active_llm, backup)
        self.assertEqual(primary.requests, [])
        self.assertEqual(backup.requests, [(context, FrameDirection.DOWNSTREAM)])
        self.assertEqual(
            _responses(down),
            [
                (LLMFullResponseStartFrame, None),
                (LLMTextFrame, "backup"),
                (LLMFullResponseEndFrame, None),
            ],
        )
        self.assertEqual([f for f in up if isinstance(f, ErrorFrame)], [])
        self.assertEqual(errors, ["primary error: connection lost"])

    async def _retry_outdated_on_its_way(self, outdate: Frame, llms: list[_AnsweringLLM]):
        """Fail the primary over, and queue ``outdate`` just ahead of the retry it sends."""
        switcher = self._switcher(*llms)
        request = LLMContextFrame(context=_context())
        queue_frame = switcher.queue_frame
        retries = []

        async def outdate_the_retry(frame: Frame, *args, **kwargs):
            if isinstance(frame, LLMContextFrame) and frame is not request:
                retries.append(frame)
                await queue_frame(outdate)
            await queue_frame(frame, *args, **kwargs)

        with patch.object(switcher, "queue_frame", side_effect=outdate_the_retry):
            await run_test(switcher, frames_to_send=[request, SleepFrame(sleep=0.3)])

        self.assertEqual(len(retries), 1)
        return switcher

    async def test_an_interruption_on_the_retrys_way_drops_it(self):
        primary = _AnsweringLLM("primary", fail="permanent", end_delay=0.1)
        backup = _AnsweringLLM("backup")

        await self._retry_outdated_on_its_way(InterruptionFrame(), [primary, backup])

        self.assertEqual(len(primary.requests), 1)
        self.assertEqual(backup.requests, [])

    async def test_a_switch_on_the_retrys_way_drops_it(self):
        primary = _AnsweringLLM("primary", fail="permanent", end_delay=0.1)
        backup, third = _AnsweringLLM("backup"), _AnsweringLLM("third")

        switcher = await self._retry_outdated_on_its_way(
            ManuallySwitchServiceFrame(service=third), [primary, backup, third]
        )

        self.assertIs(switcher.active_llm, third)
        self.assertEqual(len(primary.requests), 1)
        self.assertEqual(backup.requests, [])
        self.assertEqual(third.requests, [])


if __name__ == "__main__":
    unittest.main()
