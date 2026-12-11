#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
import warnings

from pipecat.bus import (
    BusAddWorkerMessage,
    BusCancelMessage,
    BusCancelWorkerMessage,
    BusEndMessage,
    BusEndWorkerMessage,
)
from pipecat.frames.frames import CancelFrame, EndFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner  # deprecated alias, kept at the legacy path
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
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
        runner = WorkerRunner(handle_sigint=False)
        root = StubTask("root")
        child = StubTask("child")
        # Manually mark child as having root as parent
        child._parent = root.name
        await runner.add_workers(root)
        await runner.add_workers(child)

        sent = []
        bus = runner.bus
        original_send = bus.send

        async def capture_send(message):
            sent.append(message)
            await original_send(message)

        bus.send = capture_send

        # Call end() directly — no need to run the full pipeline lifecycle
        await runner.end()

        end_msgs = [m for m in sent if isinstance(m, BusEndWorkerMessage)]
        targets = {m.target for m in end_msgs}
        self.assertIn("root", targets)
        self.assertNotIn("child", targets)

    async def test_cancel_sends_cancel_task_message_to_root_tasks_only(self):
        """Cancelling reaches root tasks only, and carries the caller's reason.

        ``cancel()`` signals shutdown; the messages go out as the runner
        exits, which is why that step is driven here directly.
        """
        runner = WorkerRunner(handle_sigint=False)
        root = StubTask("root")
        child = StubTask("child")
        child._parent = root.name
        await runner.add_workers(root)
        await runner.add_workers(child)

        sent = []
        bus = runner.bus
        original_send = bus.send

        async def capture_send(message):
            sent.append(message)
            await original_send(message)

        bus.send = capture_send

        await runner.cancel("stop now")
        # What ``run()`` does once the shutdown signal reaches it.
        await runner._cancel_spawned_workers()

        cancel_msgs = [m for m in sent if isinstance(m, BusCancelWorkerMessage)]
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


class _Gate(FrameProcessor):
    """Holds the first TextFrame until released, so output is still queued."""

    def __init__(self):
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame) and not self.entered.is_set():
            self.entered.set()
            await self.release.wait()
        await self.push_frame(frame, direction)


class TestWorkerRunnerEndDrainsQueuedOutput(unittest.IsolatedAsyncioTestCase):
    async def _run_with_queued_output(self, route: str, *, auto_end: bool = True):
        gate = _Gate()
        pipeline = Pipeline([gate])
        worker = PipelineWorker(pipeline, idle_timeout_secs=None, cancel_on_idle_timeout=False)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)

        texts = []
        terminal = []
        worker.set_reached_downstream_filter((TextFrame, EndFrame, CancelFrame))

        @worker.event_handler("on_frame_reached_downstream")
        async def on_frame(_worker, frame):
            if isinstance(frame, TextFrame):
                texts.append(frame.text)
            else:
                terminal.append(type(frame).__name__)

        # Watch the pipeline source, upstream of the gate, so the EndFrame
        # queued behind the texts releases the gate before it gets stuck there.
        @pipeline.processors[0].event_handler("on_after_push_frame")
        async def release_on_end(_source, frame):
            if isinstance(frame, EndFrame):
                gate.release.set()

        async def request_end():
            await gate.entered.wait()
            if route == "runner.end":
                await runner.end()
            else:
                await runner.bus.send(BusEndMessage(source=worker.name))

        await worker.queue_frames([TextFrame(f"t{i}") for i in range(5)])
        await asyncio.wait_for(
            asyncio.gather(runner.run(auto_end=auto_end), request_end()), timeout=5.0
        )
        return texts, terminal

    async def test_runner_end_lets_queued_output_drain(self):
        """runner.end() ends the root gracefully, so output queued before it still arrives."""
        texts, terminal = await self._run_with_queued_output("runner.end")
        self.assertEqual(texts, ["t0", "t1", "t2", "t3", "t4"])
        self.assertEqual(terminal, ["EndFrame"])

    async def test_bus_end_message_lets_queued_output_drain(self):
        """A BusEndMessage to the runner drains queued output the same way."""
        texts, terminal = await self._run_with_queued_output("bus")
        self.assertEqual(texts, ["t0", "t1", "t2", "t3", "t4"])
        self.assertEqual(terminal, ["EndFrame"])

    async def test_runner_end_lets_queued_output_drain_without_auto_end(self):
        """With auto_end=False the runner still waits for the root to drain before teardown."""
        texts, terminal = await self._run_with_queued_output("runner.end", auto_end=False)
        self.assertEqual(texts, ["t0", "t1", "t2", "t3", "t4"])
        self.assertEqual(terminal, ["EndFrame"])


if __name__ == "__main__":
    unittest.main()
