#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
import warnings
from dataclasses import dataclass, field

from pipecat.bus import (
    AsyncQueueBus,
    BusAddWorkerMessage,
    BusCancelMessage,
    BusCancelWorkerMessage,
    BusEndMessage,
    BusEndWorkerMessage,
    BusLocalMessage,
    BusSystemMessage,
)
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner  # deprecated alias, kept at the legacy path
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.runner import WorkerRunner


class StubTask(BaseWorker):
    """BaseWorker subclass that stops on end/cancel so the runner can exit."""

    async def _handle_worker_end(self, message):
        await super()._handle_worker_end(message)
        self._finished_event.set()

    async def _handle_worker_cancel(self, message):
        await super()._handle_worker_cancel(message)
        self._finished_event.set()


class CaptureBus(AsyncQueueBus):
    """A bus that records every message sent on it."""

    def __init__(self):
        super().__init__()
        self.sent = []

    async def send(self, message):
        self.sent.append(message)
        await super().send(message)


async def add_root_and_child(runner: WorkerRunner):
    """Add a root worker and its child, both registered with the runner."""
    root = StubTask("root")
    child = StubTask("child")
    await root.add_workers(child, watch=False)
    await runner.add_workers(root)
    await runner.add_workers(child)


class TestWorkerRunner(unittest.IsolatedAsyncioTestCase):
    async def test_pipeline_runner_alias_is_deprecated(self):
        """PipelineRunner still works but emits a DeprecationWarning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runner = PipelineRunner(handle_sigint=False)

        self.assertIsInstance(runner, WorkerRunner)
        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertTrue(deprecations)
        self.assertIn("WorkerRunner", str(deprecations[0].message))

    async def test_spawn_registers_task(self):
        """add_workers() registers the task by name (duplicate is silently skipped)."""
        runner = WorkerRunner(handle_sigint=False)
        task = StubTask("task_a")

        await runner.add_workers(task)

        # Duplicate is silently skipped (logs error)
        await runner.add_workers(StubTask("task_a"))

    async def test_run_starts_bus_and_tasks(self):
        """run() starts bus, starts all tasks, fires on_ready."""
        runner = WorkerRunner(handle_sigint=False)
        task = StubTask("task_a")
        await runner.add_workers(task)

        runner_started = asyncio.Event()

        @runner.event_handler("on_ready")
        async def on_ready(runner):
            runner_started.set()
            # Immediately end to unblock run()
            await runner.end()

        await asyncio.wait_for(runner.run(), timeout=5.0)

        self.assertTrue(runner_started.is_set())

    async def test_end_is_idempotent(self):
        """end() is idempotent — subsequent calls are no-ops."""
        runner = WorkerRunner(handle_sigint=False)
        task = StubTask("task_a")
        await runner.add_workers(task)

        @runner.event_handler("on_ready")
        async def on_ready(runner):
            await runner.end(reason="first")
            await runner.end(reason="second")  # should be no-op

        await asyncio.wait_for(runner.run(), timeout=5.0)
        # If we got here without hanging, idempotency works

    async def test_cancel_is_idempotent(self):
        """cancel() is idempotent — subsequent calls are no-ops."""
        runner = WorkerRunner(handle_sigint=False)
        task = StubTask("task_a")
        await runner.add_workers(task)

        @runner.event_handler("on_ready")
        async def on_ready(runner):
            await runner.cancel(reason="first")
            await runner.cancel(reason="second")  # should be no-op

        try:
            await asyncio.wait_for(runner.run(), timeout=5.0)
        except asyncio.CancelledError:
            pass

    async def test_end_sends_end_task_message_to_root_tasks_only(self):
        """end() sends BusEndWorkerMessage only to root tasks (no parent)."""
        bus = CaptureBus()
        runner = WorkerRunner(bus=bus, handle_sigint=False)
        await add_root_and_child(runner)

        # Call end() directly — no need to run the full pipeline lifecycle
        await runner.end()

        end_msgs = [m for m in bus.sent if isinstance(m, BusEndWorkerMessage)]
        targets = {m.target for m in end_msgs}
        self.assertIn("root", targets)
        self.assertNotIn("child", targets)

    async def test_cancel_sends_cancel_task_message_to_root_tasks_only(self):
        """Cancelling reaches root tasks only, and carries the caller's reason.

        ``cancel()`` signals shutdown; the messages go out as the runner exits.
        """
        bus = CaptureBus()
        runner = WorkerRunner(bus=bus, handle_sigint=False)
        await add_root_and_child(runner)

        @runner.event_handler("on_ready")
        async def on_ready(runner):
            await runner.cancel("stop now")

        await asyncio.wait_for(runner.run(), timeout=5.0)

        cancel_msgs = [
            m for m in bus.sent if isinstance(m, BusCancelWorkerMessage) and m.source == runner.name
        ]
        targets = {m.target for m in cancel_msgs}
        self.assertIn("root", targets)
        self.assertNotIn("child", targets)
        self.assertEqual({m.reason for m in cancel_msgs}, {"stop now"})

    async def test_bus_end_message_triggers_end(self):
        """BusEndMessage on bus triggers runner.end()."""
        runner = WorkerRunner(handle_sigint=False)
        task = StubTask("task_a")
        await runner.add_workers(task)

        bus = runner.bus

        @runner.event_handler("on_ready")
        async def on_ready(runner):
            # Simulate a task sending BusEndMessage
            await bus.send(BusEndMessage(source="task_a"))

        await asyncio.wait_for(runner.run(), timeout=5.0)
        # If we got here, end was triggered by the bus message

    async def test_bus_cancel_message_triggers_cancel(self):
        """BusCancelMessage on bus triggers runner.cancel()."""
        runner = WorkerRunner(handle_sigint=False)
        task = StubTask("task_a")
        await runner.add_workers(task)

        bus = runner.bus

        @runner.event_handler("on_ready")
        async def on_ready(runner):
            await bus.send(BusCancelMessage(source="task_a"))

        try:
            await asyncio.wait_for(runner.run(), timeout=5.0)
        except asyncio.CancelledError:
            pass

    async def test_bus_add_task_message_triggers_add(self):
        """BusAddWorkerMessage on bus triggers add_workers()."""
        runner = WorkerRunner(handle_sigint=False)
        task_a = StubTask("task_a")
        await runner.add_workers(task_a)

        task_b = StubTask("task_b")
        bus = runner.bus

        @runner.event_handler("on_ready")
        async def on_ready(runner):
            await bus.send(BusAddWorkerMessage(source="task_a", task=task_b))
            await asyncio.sleep(0.1)
            await runner.end()

        await asyncio.wait_for(runner.run(), timeout=5.0)

        # Verify task_b was added (duplicate is silently skipped)
        await runner.add_workers(StubTask("task_b"))


@dataclass
class HoldMessage(BusSystemMessage, BusLocalMessage):
    """Keeps its target from handling system messages until released."""

    release: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class MarkerMessage(BusSystemMessage, BusLocalMessage):
    """A message whose handling shows that everything sent before it was handled."""


class HoldingPipelineWorker(PipelineWorker):
    """A pipeline worker that a HoldMessage can stop from handling system messages."""

    async def on_bus_message(self, message):
        if isinstance(message, HoldMessage) and message.target == self.name:
            await message.release.wait()
        await super().on_bus_message(message)


class HoldingUnsubscribeBus(AsyncQueueBus):
    """A bus that pauses after unsubscribing a given worker, until released."""

    def __init__(self, hold_name: str):
        super().__init__()
        self.hold_name = hold_name
        self.holding = asyncio.Event()
        self.release = asyncio.Event()

    async def unsubscribe(self, subscriber):
        await super().unsubscribe(subscriber)
        if subscriber.name == self.hold_name and not self.release.is_set():
            self.holding.set()
            await self.release.wait()


class TestFinishedWorkers(unittest.IsolatedAsyncioTestCase):
    """A finished worker is forgotten, so its name can be used again."""

    async def run_app(self, drive, bus=None):
        class App(BaseWorker):
            async def start(self):
                await super().start()
                self.create_task(self.drive(), "drive")

            async def on_bus_message(self, message):
                if isinstance(message, HoldMessage) and message.target == self.name:
                    await message.release.wait()
                await super().on_bus_message(message)

            async def drive(self):
                try:
                    await drive(self)
                finally:
                    await self.end()

        runner = WorkerRunner(handle_sigint=False, bus=bus)
        await runner.add_workers(App("app"))
        await asyncio.wait_for(runner.run(), timeout=5.0)
        return runner

    async def ready(self, app, name):
        async def poll():
            while name not in app.worker_runner.registry:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(poll(), timeout=2.0)

    async def end_and_wait(self, app, worker):
        await app.send_bus_message(BusEndWorkerMessage(source=app.name, target=worker.name))
        await asyncio.wait_for(worker.wait(), timeout=2.0)
        await self.forgotten(app, worker)

    async def forgotten(self, app, worker):
        async def poll():
            while worker.name in app.worker_runner.registry:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(poll(), timeout=2.0)

    async def test_finished_child_is_removed_from_runner_and_registry(self):
        """Once a child finishes, the runner and the registry no longer know it."""
        seen = {}

        async def drive(app):
            child = BaseWorker("child")
            await app.add_workers(child)
            await self.ready(app, "child")
            await self.end_and_wait(app, child)
            seen["worker"] = app.worker_runner.get_worker("child")
            seen["registered"] = "child" in app.worker_runner.registry

        await self.run_app(drive)
        self.assertIsNone(seen["worker"])
        self.assertFalse(seen["registered"])

    async def test_new_worker_can_reuse_a_finished_workers_name(self):
        """A new child with a finished child's name is added, starts and becomes ready."""
        ready = []

        async def drive(app):
            for _ in range(2):
                child = BaseWorker("child")
                await app.add_workers(child)
                await self.ready(app, "child")
                ready.append(app.worker_runner.get_worker("child") is child)
                await self.end_and_wait(app, child)

        await self.run_app(drive)
        self.assertEqual(ready, [True, True])

    async def left_parent(self, app, worker):
        async def poll():
            while worker in app.children:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(poll(), timeout=2.0)

    async def test_finished_child_is_removed_from_parent(self):
        """Once a child finishes, its parent no longer lists it."""
        seen = {}

        async def drive(app):
            child = BaseWorker("child")
            other = BaseWorker("other")
            await app.add_workers(child, other)
            await self.ready(app, "child")
            await self.ready(app, "other")
            await self.end_and_wait(app, child)
            await self.left_parent(app, child)
            seen["children"] = list(app.children)
            seen["other"] = other

        await self.run_app(drive)
        self.assertEqual(seen["children"], [seen["other"]])

    async def test_child_error_reaches_parent_before_child_leaves(self):
        """An error a child reports just before finishing still fires on_worker_failed."""
        failed = []

        async def drive(app):
            @app.event_handler("on_worker_failed")
            async def on_worker_failed(worker, data):
                failed.append(data)

            child = BaseWorker("child")
            await app.add_workers(child)
            await self.ready(app, "child")
            # The error waits in the parent's queue while the child finishes.
            hold = HoldMessage(source="test", target=app.name)
            await app.send_bus_message(hold)
            await child.send_bus_error_message("boom")
            await self.end_and_wait(app, child)
            hold.release.set()
            await self.left_parent(app, child)

        await self.run_app(drive)
        self.assertEqual([(d.worker_name, d.error) for d in failed], [("child", "boom")])

    async def test_parent_hears_child_finished_after_its_error(self):
        """on_worker_finished fires after on_worker_failed, with the child gone."""
        events = []
        finished = asyncio.Event()

        async def drive(app):
            @app.event_handler("on_worker_failed")
            async def on_worker_failed(worker, data):
                events.append(("failed", data.worker_name))

            @app.event_handler("on_worker_finished")
            async def on_worker_finished(worker, data):
                names = [child.name for child in worker.children]
                events.append(("finished", data.worker_name, names))
                finished.set()

            child = BaseWorker("child")
            await app.add_workers(child)
            await self.ready(app, "child")
            await child.send_bus_error_message("boom")
            await self.end_and_wait(app, child)
            await asyncio.wait_for(finished.wait(), timeout=2.0)

        await self.run_app(drive)
        self.assertEqual(events, [("failed", "child"), ("finished", "child", [])])

    async def test_name_can_be_reused_right_after_wait(self):
        """A worker added as soon as wait() returns takes the finished worker's name."""
        seen = {}

        async def drive(app):
            # A pipeline worker still cleans up after wait() returns.
            old = PipelineWorker(Pipeline([IdentityFilter()]), name="child")
            await app.add_workers(old)
            await self.ready(app, "child")
            await app.send_bus_message(BusEndWorkerMessage(source=app.name, target="child"))
            await asyncio.wait_for(old.wait(), timeout=2.0)
            seen["finished"] = app.worker_runner.get_worker("child")
            new = BaseWorker("child")
            await app.worker_runner.add_workers(new)
            seen["new"] = new
            seen["current"] = app.worker_runner.get_worker("child")

        await self.run_app(drive)
        self.assertIsNone(seen["finished"])
        self.assertIs(seen["current"], seen["new"])

    async def test_name_freed_in_registry_before_bus_cleanup(self):
        """A worker added while the finished one is unsubscribing still registers."""
        ready = []
        both_ready = asyncio.Event()
        bus = HoldingUnsubscribeBus("child")

        async def drive(app):
            @app.event_handler("on_worker_ready")
            async def on_worker_ready(worker, data):
                if data.worker_name == "child":
                    ready.append(data)
                    if len(ready) == 2:
                        both_ready.set()

            await app.add_workers(BaseWorker("child"))
            await self.ready(app, "child")
            await app.send_bus_message(BusEndWorkerMessage(source=app.name, target="child"))
            await asyncio.wait_for(bus.holding.wait(), timeout=2.0)
            await app.add_workers(BaseWorker("child"))
            await asyncio.wait_for(both_ready.wait(), timeout=2.0)
            bus.release.set()

        await self.run_app(drive, bus=bus)
        self.assertEqual(len(ready), 2)

    async def test_finished_child_name_reused_elsewhere_is_not_cancelled(self):
        """A parent that ends doesn't cancel another parent's worker that took a child's name."""
        seen = {}

        async def drive(app):
            a = HoldingPipelineWorker(Pipeline([IdentityFilter()]), name="a")
            b = BaseWorker("b")
            await app.add_workers(a, b)
            await self.ready(app, "a")
            await self.ready(app, "b")

            old = BaseWorker("x")
            await a.add_workers(old)
            await self.ready(app, "x")
            # "a" doesn't hear that its child finished before its pipeline ends.
            hold = HoldMessage(source="test", target="a")
            await app.send_bus_message(hold)
            await app.send_bus_message(BusEndWorkerMessage(source=app.name, target="x"))
            await asyncio.wait_for(old.wait(), timeout=2.0)

            new = BaseWorker("x")
            await b.add_workers(new)
            await self.ready(app, "x")

            # "a" cancels its children once its pipeline has ended, before its
            # task returns and the runner forgets it.
            await a.queue_frame(EndFrame())
            await self.forgotten(app, a)
            handled = asyncio.Event()

            @new.event_handler("on_bus_message")
            async def on_bus_message(worker, message):
                if isinstance(message, MarkerMessage):
                    handled.set()

            await app.send_bus_message(MarkerMessage(source="test", target="x"))
            await asyncio.wait_for(handled.wait(), timeout=2.0)
            seen["new_finished"] = new.has_finished()
            hold.release.set()

        await self.run_app(drive)
        self.assertFalse(seen["new_finished"])

    async def test_running_worker_name_is_still_taken(self):
        """While a worker runs, a second worker with its name is still skipped."""
        seen = {}

        async def drive(app):
            first = BaseWorker("child")
            await app.add_workers(first)
            await self.ready(app, "child")
            await app.worker_runner.add_workers(BaseWorker("child"))
            seen["worker"] = app.worker_runner.get_worker("child")
            seen["first"] = first
            await self.end_and_wait(app, first)

        await self.run_app(drive)
        self.assertIs(seen["worker"], seen["first"])


if __name__ == "__main__":
    unittest.main()
