#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest

from pipecat.utils.base_object import BaseObject


class _Events(BaseObject):
    def __init__(self):
        super().__init__()
        self._register_event_handler("on_sync_event", sync=True)
        self._register_event_handler("on_async_event")


class TestBaseObjectEventHandlers(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_cleanup_does_not_stop_later_cleanup_waiting(self):
        events = _Events()
        first_started = asyncio.Event()
        first_cancelled = asyncio.Event()
        release_first = asyncio.Event()
        start_second_cleanup = asyncio.Event()
        second_started = asyncio.Event()
        second_finished = asyncio.Event()
        first_task = None

        async def first_handler(obj):
            nonlocal first_task
            first_task = asyncio.current_task()
            first_started.set()
            try:
                await obj.cleanup()
            except asyncio.CancelledError:
                first_cancelled.set()
                await release_first.wait()

        async def second_handler(obj):
            await start_second_cleanup.wait()
            second_started.set()
            await obj.cleanup()
            second_finished.set()

        events.add_event_handler("on_async_event", first_handler)
        events.add_event_handler("on_async_event", second_handler)
        await events._call_event_handler("on_async_event")
        await asyncio.wait_for(first_started.wait(), timeout=2)
        try:
            self.assertIsNotNone(first_task)
            first_task.cancel()
            await asyncio.wait_for(first_cancelled.wait(), timeout=2)
            start_second_cleanup.set()
            await asyncio.wait_for(second_started.wait(), timeout=2)
            self.assertFalse(second_finished.is_set())
            release_first.set()
            await asyncio.wait_for(second_finished.wait(), timeout=2)
            await events.cleanup()
        finally:
            release_first.set()
            start_second_cleanup.set()

    async def test_cleanup_waits_for_other_running_handler(self):
        events = _Events()
        release = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_finished = asyncio.Event()

        async def cleanup_handler(obj):
            cleanup_started.set()
            await obj.cleanup()
            cleanup_finished.set()

        async def slow_handler(obj):
            await release.wait()

        events.add_event_handler("on_async_event", cleanup_handler)
        events.add_event_handler("on_async_event", slow_handler)
        await events._call_event_handler("on_async_event")
        await asyncio.wait_for(cleanup_started.wait(), timeout=0.5)
        external_cleanup = asyncio.create_task(events.cleanup())
        await asyncio.sleep(0)
        self.assertFalse(cleanup_finished.is_set())
        self.assertFalse(external_cleanup.done())
        release.set()
        await asyncio.wait_for(cleanup_finished.wait(), timeout=0.5)
        await asyncio.wait_for(external_cleanup, timeout=0.5)

    async def test_concurrent_handlers_can_clean_up_without_deadlocking(self):
        events = _Events()
        started = asyncio.Event()
        finished = asyncio.Event()
        calls = []

        async def cleanup_handler(obj):
            calls.append("started")
            if len(calls) == 2:
                started.set()
            await started.wait()
            await obj.cleanup()
            calls.append("finished")
            if calls.count("finished") == 2:
                finished.set()

        events.add_event_handler("on_async_event", cleanup_handler)
        events.add_event_handler("on_async_event", cleanup_handler)
        await events._call_event_handler("on_async_event")
        await asyncio.wait_for(finished.wait(), timeout=0.5)
        await events.cleanup()
        self.assertEqual(calls.count("finished"), 2)

    async def test_handler_removing_itself_does_not_skip_the_next_handler(self):
        events = _Events()
        calls = []

        async def once(obj):
            calls.append("once")
            obj.remove_event_handler("on_sync_event", once)

        async def every_time(obj):
            calls.append("every_time")

        events.add_event_handler("on_sync_event", once)
        events.add_event_handler("on_sync_event", every_time)

        await events._call_event_handler("on_sync_event")
        await events._call_event_handler("on_sync_event")

        self.assertEqual(calls, ["once", "every_time", "every_time"])

    async def test_handler_added_during_an_event_runs_from_the_next_event(self):
        events = _Events()
        calls = []

        async def later(obj):
            calls.append("later")

        async def adder(obj):
            calls.append("adder")
            obj.add_event_handler("on_sync_event", later)

        events.add_event_handler("on_sync_event", adder)

        await events._call_event_handler("on_sync_event")
        self.assertEqual(calls, ["adder"])
