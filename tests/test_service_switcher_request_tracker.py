#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for _ServiceSwitcherRequestTracker."""

import unittest
from unittest.mock import AsyncMock

from pipecat.frames.frames import (
    ErrorFrame,
    LLMContextFrame,
    ManuallySwitchServiceFrame,
    TextFrame,
)
from pipecat.pipeline.service_switcher import ServiceSwitcherStrategyManual
from pipecat.pipeline.service_switcher_request_tracker import _ServiceSwitcherRequestTracker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class TestServiceSwitcherRequestTracker(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.primary = FrameProcessor(name="primary")
        self.backup = FrameProcessor(name="backup")
        self.third = FrameProcessor(name="third")
        for service in (self.primary, self.backup, self.third):
            service.queue_frame = AsyncMock()
        self.strategy = ServiceSwitcherStrategyManual([self.primary, self.backup, self.third])
        self.tracker = _ServiceSwitcherRequestTracker(self.strategy)
        self.frame = LLMContextFrame(context=LLMContext())

    async def _switch_to(self, service: FrameProcessor):
        await self.strategy.handle_frame(
            ManuallySwitchServiceFrame(service=service), FrameDirection.DOWNSTREAM
        )

    async def _fail(self, service: FrameProcessor) -> ErrorFrame:
        await service.set_usable(False)
        return ErrorFrame(error="connection lost", processor=service)

    async def _failed_over(self):
        """Track a request, fail the primary and switch to the backup."""
        self.tracker.track_request(self.frame, FrameDirection.DOWNSTREAM)
        request = self.tracker.find_failed_request(await self._fail(self.primary))
        await self._switch_to(self.backup)
        await self.tracker.wait_until_failed_service_finishes(request)
        done = self.primary.queue_frame.await_args.args[0]
        return request, done

    def test_start_records_the_active_service(self):
        self.tracker.track_request(self.frame, FrameDirection.UPSTREAM)
        request = self.tracker.tracked_request
        self.assertIs(request.frame, self.frame)
        self.assertEqual(request.direction, FrameDirection.UPSTREAM)
        self.assertIs(request.service, self.primary)
        self.assertFalse(request.answered)

    def test_clear_and_mark_answered(self):
        self.tracker.mark_request_answered()  # nothing tracked: no-op
        self.tracker.track_request(self.frame, FrameDirection.DOWNSTREAM)
        self.tracker.mark_request_answered()
        self.assertTrue(self.tracker.tracked_request.answered)
        self.tracker.forget_request()
        self.assertIsNone(self.tracker.tracked_request)

    async def test_failed_request_for_an_error_that_ends_the_service(self):
        self.tracker.track_request(self.frame, FrameDirection.DOWNSTREAM)
        error = await self._fail(self.primary)
        self.assertIs(self.tracker.find_failed_request(error), self.tracker.tracked_request)

    async def test_no_failed_request(self):
        cases = {
            "not an error": lambda: TextFrame(text="hi"),
            "error from another service": lambda: ErrorFrame(error="x", processor=self.backup),
            "service still usable": lambda: ErrorFrame(error="x", processor=self.primary),
        }
        self.tracker.track_request(self.frame, FrameDirection.DOWNSTREAM)
        for name, make in cases.items():
            with self.subTest(case=name):
                self.assertIsNone(self.tracker.find_failed_request(make()))

    async def test_no_failed_request_for_a_fatal_error(self):
        self.tracker.track_request(self.frame, FrameDirection.DOWNSTREAM)
        await self.primary.set_usable(False)
        with self.assertWarns(DeprecationWarning):
            error = ErrorFrame(error="x", fatal=True, processor=self.primary)
        self.assertIsNone(self.tracker.find_failed_request(error))

    async def test_no_failed_request_once_answered_or_without_one(self):
        error = await self._fail(self.primary)
        self.assertIsNone(self.tracker.find_failed_request(error))
        self.tracker.track_request(self.frame, FrameDirection.DOWNSTREAM)
        self.tracker.mark_request_answered()
        self.assertIsNone(self.tracker.find_failed_request(error))

    async def test_waits_for_the_failed_service_only_after_a_switch(self):
        self.tracker.track_request(self.frame, FrameDirection.DOWNSTREAM)
        request = self.tracker.find_failed_request(await self._fail(self.primary))
        await self.tracker.wait_until_failed_service_finishes(request)
        self.primary.queue_frame.assert_not_awaited()

        await self._switch_to(self.backup)
        await self.tracker.wait_until_failed_service_finishes(request)
        done = self.primary.queue_frame.await_args.args[0]
        self.assertTrue(self.tracker.is_failed_service_finished(done))
        self.assertFalse(self.tracker.is_failed_service_finished(self.frame))

    async def test_request_to_retry_once_the_failed_service_finishes(self):
        request, done = await self._failed_over()
        self.assertIs(self.tracker.request_to_retry(done), request)
        self.assertIsNone(self.tracker.request_to_retry(self.frame))

    async def test_no_retry_after_an_interruption(self):
        _, done = await self._failed_over()
        self.tracker.forget_request()
        self.assertIsNone(self.tracker.request_to_retry(done))

    async def test_no_retry_after_another_switch(self):
        _, done = await self._failed_over()
        await self._switch_to(self.third)
        self.assertIsNone(self.tracker.request_to_retry(done))

    async def test_keeps_a_retry_that_is_still_current(self):
        request, _ = await self._failed_over()
        retry = LLMContextFrame(context=LLMContext())
        self.tracker.remember_retry(retry, request)
        self.assertFalse(self.tracker.should_drop_retry(retry))
        self.assertFalse(self.tracker.should_drop_retry(self.frame))

    async def test_drops_a_retry_that_became_outdated_before_it_arrived(self):
        for name, make_outdated in {
            "interruption": lambda: self.tracker.forget_request(),
            "switch": lambda: self._switch_to(self.third),
        }.items():
            with self.subTest(case=name):
                self.setUp()
                request, _ = await self._failed_over()
                retry = LLMContextFrame(context=LLMContext())
                self.tracker.remember_retry(retry, request)
                if (result := make_outdated()) is not None:
                    await result
                self.assertTrue(self.tracker.should_drop_retry(retry))

    async def test_only_the_latest_retry_is_kept(self):
        request, _ = await self._failed_over()
        first = LLMContextFrame(context=LLMContext())
        second = LLMContextFrame(context=LLMContext())
        self.tracker.remember_retry(first, request)
        self.tracker.remember_retry(second, request)
        self.assertFalse(self.tracker.should_drop_retry(second))
        # The slot is free again once the retry arrives.
        self.tracker.forget_request()
        self.assertFalse(self.tracker.should_drop_retry(second))
