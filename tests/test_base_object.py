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
        self._register_event_handler("on_task_event")
        self._register_event_handler("on_skip_if_running_event", skip_if_running=True)

    async def fire(self, event_name: str):
        """Call the handlers of ``event_name``, as the object does when the event happens."""
        await self._call_event_handler(event_name)


class TestBaseObjectEventHandlers(unittest.IsolatedAsyncioTestCase):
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

        await events.fire("on_sync_event")
        await events.fire("on_sync_event")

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

        await events.fire("on_sync_event")
        self.assertEqual(calls, ["adder"])

    async def _calls_while_running(self, event_name: str) -> int:
        """Call the event twice while its first handler is still running."""
        events = _Events()
        release = asyncio.Event()
        calls = 0

        async def handler(obj):
            nonlocal calls
            calls += 1
            await release.wait()

        events.add_event_handler(event_name, handler)

        await events.fire(event_name)
        await asyncio.sleep(0)  # Let the first handler start.
        await events.fire(event_name)
        await asyncio.sleep(0)
        running_calls = calls

        # Once the handlers finish, the event runs again.
        release.set()
        await events.cleanup()
        await events.fire(event_name)
        await events.cleanup()
        self.assertEqual(calls, running_calls + 1)
        return running_calls

    async def test_skip_if_running_skips_a_call_while_a_handler_runs(self):
        self.assertEqual(await self._calls_while_running("on_skip_if_running_event"), 1)

    async def test_task_handlers_overlap_by_default(self):
        self.assertEqual(await self._calls_while_running("on_task_event"), 2)

    async def test_handler_object_with_async_call_runs(self):
        events = _Events()
        calls = []

        class Handler:
            async def __call__(self, obj):
                calls.append("handler")

        events.add_event_handler("on_sync_event", Handler())

        await events._call_event_handler("on_sync_event")
        self.assertEqual(calls, ["handler"])

    async def test_sync_handler_returning_a_coroutine_runs(self):
        events = _Events()
        calls = []

        async def handler(obj):
            calls.append("handler")

        def wrapper(obj):
            return handler(obj)

        events.add_event_handler("on_sync_event", wrapper)

        await events._call_event_handler("on_sync_event")
        self.assertEqual(calls, ["handler"])
