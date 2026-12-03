#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import copy
import pickle
import sys
import unittest
from contextvars import copy_context
from unittest.mock import patch

from pipecat.bus import (
    AsyncQueueBus,
    BusJobCancelMessage,
    BusJobInputMessage,
    BusJobRequestMessage,
    BusJobResponseMessage,
)
from pipecat.pipeline.job_context import (
    JobError,
    JobErrorKind,
    JobEvent,
    JobGroupError,
    JobGroupEvent,
    JobGroupParams,
    JobParams,
    JobStatus,
)
from pipecat.pipeline.job_decorator import job
from pipecat.registry import WorkerRegistry
from pipecat.registry.types import WorkerReadyData
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.runner import WorkerRunner


class StubTask(BaseWorker):
    pass


class CuedTimeoutTask(BaseWorker):
    """Requester whose job timeouts fire when ``time_out`` is set, not on the clock."""

    def __init__(self, name):
        super().__init__(name)
        self.time_out = asyncio.Event()

    async def _task_timeout(self, job_id, timeout):
        await self.time_out.wait()
        await super()._task_timeout(job_id, 0)


class JobWorkerTask(BaseWorker):
    """Worker that automatically responds to job requests via the bus."""

    def __init__(self, name, *, response=None, status=JobStatus.COMPLETED):
        super().__init__(name)
        self._auto_response = response
        self._auto_status = status

    async def on_job_request(self, message):
        await super().on_job_request(message)
        await self.send_job_response(message.job_id, self._auto_response, status=self._auto_status)


class UrgentJobWorkerTask(BaseWorker):
    """Worker that responds urgently to job requests."""

    def __init__(self, name, *, response=None, status=JobStatus.COMPLETED):
        super().__init__(name)
        self._auto_response = response
        self._auto_status = status

    async def on_job_request(self, message):
        await super().on_job_request(message)
        await self.send_job_response(
            message.job_id, self._auto_response, status=self._auto_status, urgent=True
        )


class UpdatingWorkerTask(BaseWorker):
    """Worker that sends updates before responding."""

    def __init__(self, name, *, updates, response=None):
        super().__init__(name)
        self._updates = updates
        self._auto_response = response

    async def on_job_request(self, message):
        await super().on_job_request(message)
        for update in self._updates:
            await self.send_job_update(message.job_id, update)
        await self.send_job_response(message.job_id, self._auto_response)


class StreamingWorkerTask(BaseWorker):
    """Worker that streams data before responding."""

    def __init__(self, name, *, chunks, response=None):
        super().__init__(name)
        self._chunks = chunks
        self._auto_response = response

    async def on_job_request(self, message):
        await super().on_job_request(message)
        await self.send_job_stream_start(message.job_id, {"content_type": "text"})
        for chunk in self._chunks:
            await self.send_job_stream_data(message.job_id, chunk)
        await self.send_job_stream_end(message.job_id, self._auto_response)


class LateStreamingWorkerTask(StreamingWorkerTask):
    """Worker that only starts streaming once the other requests have gone out."""

    async def on_job_request(self, message):
        for _ in range(20):
            await asyncio.sleep(0)
        await super().on_job_request(message)


class AwaitingPublishBus(AsyncQueueBus):
    """Bus whose publish() awaits before delivering, as a network bus does."""

    async def publish(self, message):
        for _ in range(10):
            await asyncio.sleep(0)
        self.on_message_received(message)


class AcknowledgedPublishBus(AsyncQueueBus):
    """Bus whose publish() delivers, then awaits an acknowledgement, as a network bus does."""

    async def publish(self, message):
        self.on_message_received(message)
        for _ in range(20):
            await asyncio.sleep(0)


class SlowWorkerTask(BaseWorker):
    """Worker that blocks during job execution until cancelled."""

    def __init__(self, name):
        super().__init__(name)
        self.started = asyncio.Event()
        self.was_cancelled = False

    async def on_job_request(self, message):
        await super().on_job_request(message)
        self.started.set()
        try:
            # Block until cancelled
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.was_cancelled = True


class InputWorkerTask(BaseWorker):
    """Worker that keeps the input it is sent, and responds when told it is done."""

    def __init__(self, name):
        super().__init__(name)
        self.inputs = []
        self.events = []

        @self.event_handler("on_job_input")
        async def on_job_input(worker, message):
            self.events.append(message.data)

    async def on_job_input(self, message):
        await super().on_job_input(message)
        self.inputs.append(message.data)
        if message.data.get("done"):
            await self.send_job_response(message.job_id, {"inputs": len(self.inputs)})


class QueueingWorkerTask(BaseWorker):
    """Worker whose handlers make a job's input queue first, then answer once input is done."""

    def __init__(self, name):
        super().__init__(name)
        self.queues = {}

    async def on_job_request(self, message):
        await self._answer(message)

    @job(name="one_at_a_time", sequential=True)
    async def on_one_at_a_time(self, message):
        await self._answer(message)

    async def _answer(self, message):
        queue = self.queues[message.job_id] = asyncio.Queue()
        inputs = [await queue.get()]
        while not inputs[-1].get("done"):
            inputs.append(await queue.get())
        await self.send_job_response(message.job_id, {"inputs": inputs})

    async def on_job_input(self, message):
        self.queues[message.job_id].put_nowait(message.data)


async def create_test_env():
    bus = AsyncQueueBus()
    tm = TaskManager()
    await bus.setup(tm)
    await bus.start()
    registry = WorkerRegistry(runner_name="test-runner")
    return bus, tm, registry


async def setup_task(bus, registry, task):
    """Subscribe a task to the bus and register it as ready."""
    await task.attach(
        registry=registry, bus=bus, worker_runner=WorkerRunner(bus=bus, handle_sigint=False)
    )
    await task.setup(bus.task_manager)
    await bus.subscribe(task)
    await registry.register(WorkerReadyData(worker_name=task.name, runner="test-runner"))


def capture_bus(bus):
    sent = []
    original_send = bus.send

    async def capture_send(message):
        sent.append(message)
        await original_send(message)

    bus.send = capture_send
    return sent


class TestJobGroupContext(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bus, self.tm, self.registry = await create_test_env()

    async def asyncTearDown(self):
        await self.bus.stop()

    async def test_job_group_collects_responses(self):
        """job_group() context manager collects all responses."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        w1 = JobWorkerTask("w1", response={"a": 1})
        w2 = JobWorkerTask("w2", response={"b": 2})
        await setup_task(self.bus, self.registry, w1)
        await setup_task(self.bus, self.registry, w2)

        async with parent.job_group(
            "w1", "w2", params=JobGroupParams(payload={"work": True})
        ) as tg:
            pass

        self.assertEqual(tg.responses, {"w1": {"a": 1}, "w2": {"b": 2}})

    async def test_job_group_sends_request(self):
        """job_group() sends BusJobRequestMessage to each task."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        w1 = JobWorkerTask("w1", response={"ok": True})
        await setup_task(self.bus, self.registry, w1)

        async with parent.job_group("w1", params=JobGroupParams(payload={"data": 1})):
            pass

        request_msgs = [m for m in sent if isinstance(m, BusJobRequestMessage)]
        self.assertEqual(len(request_msgs), 1)
        self.assertEqual(request_msgs[0].payload, {"data": 1})

    async def test_job_group_raises_on_cancel(self):
        """job_group() raises JobGroupError when group is cancelled."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        # StubTask doesn't auto-respond, so we can cancel manually
        worker = StubTask("worker")
        await setup_task(self.bus, self.registry, worker)

        with self.assertRaises(JobGroupError) as ctx:
            async with parent.job_group("worker") as tg:
                asyncio.ensure_future(parent.cancel_job_group(tg.job_id, reason="manual cancel"))

        # Let the event loop schedule handler tasks spawned by the bus
        await asyncio.sleep(0)
        self.assertIn("manual cancel", str(ctx.exception))

    async def test_job_group_raises_on_timeout(self):
        """job_group() raises JobGroupError on timeout."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        # StubTask doesn't auto-respond, so timeout fires
        worker = StubTask("worker")
        await setup_task(self.bus, self.registry, worker)

        with self.assertRaises(JobGroupError) as ctx:
            async with parent.job_group("worker", params=JobGroupParams(timeout=0.05)):
                pass

        self.assertIn("timeout", str(ctx.exception))

    async def test_job_group_raises_on_ready_timeout(self):
        """job_group() raises JobGroupError when tasks aren't ready in time."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        # "ghost" is never registered, so the ready-wait times out
        with self.assertRaises(JobGroupError) as ctx:
            async with parent.job_group("ghost", params=JobGroupParams(timeout=0.05)):
                pass

        self.assertIn("not ready", str(ctx.exception))

    async def test_job_group_cancels_on_block_exception(self):
        """job_group() cancels remaining jobs when the block raises."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = StubTask("worker")
        await setup_task(self.bus, self.registry, worker)

        with self.assertRaises(ValueError):
            async with parent.job_group("worker"):
                raise ValueError("something went wrong")

        cancel_msgs = [m for m in sent if isinstance(m, BusJobCancelMessage)]
        self.assertEqual(len(cancel_msgs), 1)
        self.assertEqual(cancel_msgs[0].reason, "context exited with error")

    async def test_job_group_raises_on_worker_error(self):
        """job_group() raises JobGroupError when a worker errors with cancel_on_error."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("worker", response={"error": "failed"}, status=JobStatus.ERROR)
        await setup_task(self.bus, self.registry, worker)

        with self.assertRaises(JobGroupError):
            async with parent.job_group("worker") as tg:
                pass

        # Error response is tracked in partial responses
        self.assertEqual(tg.responses, {"worker": {"error": "failed"}})

    async def test_job_group_on_job_error_fires(self):
        """on_job_error fires when a worker errors with cancel_on_error."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("worker", response={"error": "boom"}, status=JobStatus.ERROR)
        await setup_task(self.bus, self.registry, worker)

        errors = []

        @parent.event_handler("on_job_error")
        async def on_error(task, message):
            errors.append(message)

        with self.assertRaises(JobGroupError):
            async with parent.job_group("worker"):
                pass

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].source, "worker")
        self.assertEqual(errors[0].response, {"error": "boom"})
        self.assertEqual(errors[0].status, JobStatus.ERROR)

    async def test_job_group_partial_responses_on_error(self):
        """Partial responses from successful workers are available after error."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        # w1 responds successfully, w2 responds with error.
        # Order depends on bus dispatch, but both are registered.
        w1 = JobWorkerTask("w1", response={"ok": True})
        w2 = JobWorkerTask("w2", response={"error": "fail"}, status=JobStatus.ERROR)
        await setup_task(self.bus, self.registry, w1)
        await setup_task(self.bus, self.registry, w2)

        with self.assertRaises(JobGroupError):
            async with parent.job_group("w1", "w2") as tg:
                pass

        # w2's error response should be in partial responses
        self.assertIn("w2", tg.responses)
        self.assertEqual(tg.responses["w2"], {"error": "fail"})

    async def test_job_group_job_id_available(self):
        """job_id is available inside the async with block."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("worker", response={})
        await setup_task(self.bus, self.registry, worker)

        captured_job_id = None

        async with parent.job_group("worker") as tg:
            captured_job_id = tg.job_id

        self.assertIsNotNone(captured_job_id)
        self.assertEqual(captured_job_id, tg.job_id)

    async def test_job_group_on_job_completed_still_fires(self):
        """on_job_completed callback still fires when using job_group()."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("w1", response={"ok": True})
        await setup_task(self.bus, self.registry, worker)

        completed = []

        @parent.event_handler("on_job_completed")
        async def on_completed(task, result):
            completed.append(result)

        async with parent.job_group("w1"):
            pass

        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0].responses, {"w1": {"ok": True}})

    async def test_job_group_on_job_group_created_fires(self):
        """on_job_group_created fires with the group job_group() dispatches."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)
        await setup_task(self.bus, self.registry, JobWorkerTask("w1"))

        created = []

        @parent.event_handler("on_job_group_created")
        async def on_created(task, group):
            created.append(group)

        async with parent.job_group("w1") as tg:
            pass

        self.assertEqual([g.job_id for g in created], [tg.job_id])
        self.assertEqual(created[0].worker_names, ["w1"])

    async def test_job_group_iterates_updates(self):
        """async for yields update events from workers."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = UpdatingWorkerTask(
            "worker",
            updates=[{"progress": 25}, {"progress": 75}],
            response={"result": "done"},
        )
        await setup_task(self.bus, self.registry, worker)

        events = []
        async with parent.job_group("worker", params=JobGroupParams(payload={"work": True})) as tg:
            async for event in tg:
                events.append(event)

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].type, JobGroupEvent.UPDATE)
        self.assertEqual(events[0].worker_name, "worker")
        self.assertEqual(events[0].data, {"progress": 25})
        self.assertEqual(events[1].data, {"progress": 75})
        self.assertEqual(tg.responses, {"worker": {"result": "done"}})

    async def test_job_group_iterates_stream_events(self):
        """async for yields stream_start, stream_data, and stream_end events."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = StreamingWorkerTask(
            "worker",
            chunks=[{"text": "hello "}, {"text": "world"}],
            response={"final": True},
        )
        await setup_task(self.bus, self.registry, worker)

        events = []
        async with parent.job_group("worker") as tg:
            async for event in tg:
                events.append(event)

        types = [e.type for e in events]
        self.assertEqual(
            types,
            [
                JobGroupEvent.STREAM_START,
                JobGroupEvent.STREAM_DATA,
                JobGroupEvent.STREAM_DATA,
                JobGroupEvent.STREAM_END,
            ],
        )
        self.assertEqual(events[0].data, {"content_type": "text"})
        self.assertEqual(events[1].data, {"text": "hello "})
        self.assertEqual(events[2].data, {"text": "world"})
        self.assertEqual(events[3].data, {"final": True})

    async def test_job_group_iterates_mixed_events(self):
        """async for yields events from multiple workers interleaved."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        w1 = UpdatingWorkerTask("w1", updates=[{"status": "working"}], response={"a": 1})
        w2 = JobWorkerTask("w2", response={"b": 2})
        await setup_task(self.bus, self.registry, w1)
        await setup_task(self.bus, self.registry, w2)

        events = []
        async with parent.job_group("w1", "w2") as tg:
            async for event in tg:
                events.append(event)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].type, JobGroupEvent.UPDATE)
        self.assertEqual(events[0].worker_name, "w1")
        self.assertEqual(tg.responses, {"w1": {"a": 1}, "w2": {"b": 2}})

    async def test_job_group_iterates_events_sent_while_requests_go_out(self):
        """async for yields events a worker sends before every request is published."""
        bus = AwaitingPublishBus()
        await bus.setup(self.tm)
        await bus.start()
        self.addAsyncCleanup(bus.stop)

        parent = StubTask("parent")
        await setup_task(bus, self.registry, parent)

        names = ["w1", "w2", "w3", "w4", "w5"]
        await setup_task(
            bus,
            self.registry,
            StreamingWorkerTask("w1", chunks=[{"text": "a"}, {"text": "b"}], response={"w": 1}),
        )
        for index, name in enumerate(names[1:], start=2):
            await setup_task(
                bus,
                self.registry,
                LateStreamingWorkerTask(name, chunks=[{"text": "c"}], response={"w": index}),
            )

        events = []
        async with parent.job_group(*names) as tg:
            async for event in tg:
                events.append(event)

        self.assertEqual(
            [e.type for e in events if e.worker_name == "w1"],
            [
                JobGroupEvent.STREAM_START,
                JobGroupEvent.STREAM_DATA,
                JobGroupEvent.STREAM_DATA,
                JobGroupEvent.STREAM_END,
            ],
        )
        self.assertEqual(len(events), 16)

    async def test_job_iteration_ends_when_the_job_finishes_while_its_request_goes_out(self):
        """async for ends when the job finishes before its request's publish() returns."""
        bus = AcknowledgedPublishBus()
        await bus.setup(self.tm)
        await bus.start()
        self.addAsyncCleanup(bus.stop)

        parent = StubTask("parent")
        await setup_task(bus, self.registry, parent)
        await setup_task(bus, self.registry, JobWorkerTask("worker", response={"ok": True}))

        async def run_job():
            async with parent.job("worker") as job:
                async for _ in job:
                    pass
            return job.response

        self.assertEqual(await asyncio.wait_for(run_job(), timeout=1), {"ok": True})

    async def test_job_group_no_iteration_still_works(self):
        """job_group() works without iterating (pass body)."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = UpdatingWorkerTask("worker", updates=[{"progress": 50}], response={"ok": True})
        await setup_task(self.bus, self.registry, worker)

        async with parent.job_group("worker") as tg:
            pass

        self.assertEqual(tg.responses, {"worker": {"ok": True}})

    async def test_urgent_job_response_collected(self):
        """Urgent job responses are collected like normal responses."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = UrgentJobWorkerTask("worker", response={"urgent": True})
        await setup_task(self.bus, self.registry, worker)

        async with parent.job_group("worker") as tg:
            pass

        self.assertEqual(tg.responses, {"worker": {"urgent": True}})

    async def test_urgent_job_response_triggers_on_job_error(self):
        """Urgent error response triggers on_job_error and cancels group."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = UrgentJobWorkerTask(
            "worker", response={"error": "critical"}, status=JobStatus.ERROR
        )
        await setup_task(self.bus, self.registry, worker)

        errors = []

        @parent.event_handler("on_job_error")
        async def on_error(task, message):
            errors.append(message)

        with self.assertRaises(JobGroupError):
            async with parent.job_group("worker"):
                pass

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].response, {"error": "critical"})

    async def test_urgent_response_has_system_priority(self):
        """Urgent job response is delivered before normal data messages."""
        from pipecat.bus import BusDataMessage, BusJobResponseUrgentMessage

        bus = self.bus

        # Queue data messages first, then an urgent response
        parent = StubTask("parent")
        await setup_task(bus, self.registry, parent)

        received = []

        @parent.event_handler("on_bus_message")
        async def on_msg(task, message):
            received.append(message)

        # Send data messages before starting dispatch
        for i in range(3):
            await bus.send(BusDataMessage(source=f"data_{i}"))
        await bus.send(
            BusJobResponseUrgentMessage(
                source="worker", target="parent", job_id="t1", status=JobStatus.COMPLETED
            )
        )

        # Start dispatch — urgent should arrive first
        # bus is already started in setUp; restart by stopping and starting
        await bus.stop()
        await bus.start()
        await asyncio.sleep(0.1)
        await bus.stop()

        # First message should be the urgent response
        self.assertIsInstance(received[0], BusJobResponseUrgentMessage)


class TestRequestCancelJobGroup(unittest.IsolatedAsyncioTestCase):
    """External cancellation requests, which ``cancellable`` governs."""

    async def _worker_with_group(self, *, cancellable: bool):
        """A worker with one job group sent to ``w1``, and the group's id."""
        bus, tm, registry = await create_test_env()
        parent = BaseWorker("parent")
        await setup_task(bus, registry, parent)
        await registry.register(WorkerReadyData(worker_name="w1", runner="test-runner"))
        job_id = await parent.request_job_group(
            "w1", params=JobGroupParams(cancellable=cancellable)
        )
        return parent, job_id

    async def test_cancels_a_cancellable_group(self):
        parent, job_id = await self._worker_with_group(cancellable=True)

        self.assertTrue(await parent.request_cancel_job_group(job_id, reason="user"))
        self.assertNotIn(job_id, parent.job_groups)

    async def test_refuses_a_non_cancellable_group(self):
        parent, job_id = await self._worker_with_group(cancellable=False)

        self.assertFalse(await parent.request_cancel_job_group(job_id))
        self.assertIn(job_id, parent.job_groups)

    async def test_refuses_an_unknown_group(self):
        parent, _ = await self._worker_with_group(cancellable=True)

        self.assertFalse(await parent.request_cancel_job_group("nope"))

    async def test_worker_initiated_cancel_ignores_cancellable(self):
        """Shutdown, timeout and cancel_on_error go straight to cancel_job_group."""
        parent, job_id = await self._worker_with_group(cancellable=False)

        await parent.cancel_job_group(job_id, reason="timeout")

        self.assertNotIn(job_id, parent.job_groups)


class TestJobContext(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bus, self.tm, self.registry = await create_test_env()

    async def asyncTearDown(self):
        await self.bus.stop()

    async def test_job_collects_response(self):
        """job() context manager collects the worker's response."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("worker", response={"result": 42})
        await setup_task(self.bus, self.registry, worker)

        async with parent.job("worker", params=JobParams(payload={"x": 1})) as t:
            pass

        self.assertEqual(t.response, {"result": 42})

    async def test_job_sends_request(self):
        """job() sends a BusJobRequestMessage to the task."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("worker", response={"ok": True})
        await setup_task(self.bus, self.registry, worker)

        async with parent.job("worker"):
            pass

        request_msgs = [m for m in sent if isinstance(m, BusJobRequestMessage)]
        self.assertEqual(len(request_msgs), 1)
        self.assertEqual(request_msgs[0].target, "worker")
        self.assertEqual(request_msgs[0].source, "parent")

    async def test_job_iterates_events(self):
        """job() yields intermediate events via async for."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = UpdatingWorkerTask("worker", updates=[{"progress": 50}], response={"done": True})
        await setup_task(self.bus, self.registry, worker)

        events = []
        async with parent.job("worker") as t:
            async for event in t:
                events.append(event)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].type, JobEvent.UPDATE)
        self.assertIsInstance(events[0], JobEvent)
        self.assertEqual(t.response, {"done": True})

    async def test_job_streams_data(self):
        """job() yields stream events from a streaming worker."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = StreamingWorkerTask(
            "worker",
            chunks=[{"text": "hello"}, {"text": "world"}],
            response={"ok": True},
        )
        await setup_task(self.bus, self.registry, worker)

        events = []
        async with parent.job("worker") as t:
            async for event in t:
                events.append(event)

        types = [e.type for e in events]
        self.assertEqual(
            types,
            [
                JobEvent.STREAM_START,
                JobEvent.STREAM_DATA,
                JobEvent.STREAM_DATA,
                JobEvent.STREAM_END,
            ],
        )
        self.assertEqual(t.response, {"ok": True})

    async def test_job_cancels_on_exception(self):
        """job() cancels the job if the block raises."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = StubTask("worker")
        await setup_task(self.bus, self.registry, worker)

        with self.assertRaises(ValueError):
            async with parent.job("worker"):
                raise ValueError("something went wrong")

        cancel_msgs = [m for m in sent if isinstance(m, BusJobCancelMessage)]
        self.assertEqual(len(cancel_msgs), 1)
        self.assertEqual(cancel_msgs[0].reason, "context exited with error")

    async def test_job_raises_on_worker_error(self):
        """job() raises JobError when the worker errors."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("worker", response={"error": "boom"}, status=JobStatus.ERROR)
        await setup_task(self.bus, self.registry, worker)

        with self.assertRaises(JobError):
            async with parent.job("worker"):
                pass

    async def test_job_exposes_job_id(self):
        """job() exposes the job_id inside the context."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = JobWorkerTask("worker", response={"ok": True})
        await setup_task(self.bus, self.registry, worker)

        async with parent.job("worker") as t:
            self.assertIsInstance(t.job_id, str)
            self.assertTrue(len(t.job_id) > 0)

    async def test_job_group_cancels_on_cancelled_error(self):
        """job_group() cancels workers when CancelledError is raised (e.g. tool interruption)."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = StubTask("worker")
        await setup_task(self.bus, self.registry, worker)

        async def run_job_group():
            async with parent.job_group("worker"):
                # Simulate tool cancellation while waiting
                raise asyncio.CancelledError()

        task = asyncio.create_task(run_job_group())
        with self.assertRaises(asyncio.CancelledError):
            await task

        cancel_msgs = [m for m in sent if isinstance(m, BusJobCancelMessage)]
        self.assertEqual(len(cancel_msgs), 1)
        self.assertEqual(cancel_msgs[0].reason, "context exited with error")
        # Job group should be cleaned up
        self.assertEqual(len(parent.job_groups), 0)

    async def test_job_cancels_on_cancelled_error(self):
        """job() cancels the worker when CancelledError is raised (e.g. tool interruption)."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = StubTask("worker")
        await setup_task(self.bus, self.registry, worker)

        async def run_job():
            async with parent.job("worker"):
                raise asyncio.CancelledError()

        task = asyncio.create_task(run_job())
        with self.assertRaises(asyncio.CancelledError):
            await task

        cancel_msgs = [m for m in sent if isinstance(m, BusJobCancelMessage)]
        self.assertEqual(len(cancel_msgs), 1)
        self.assertEqual(cancel_msgs[0].reason, "context exited with error")
        self.assertEqual(len(parent.job_groups), 0)

    async def test_fire_and_forget_jobs_cancelled_manually(self):
        """User cancels fire-and-forget jobs in a CancelledError handler."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        w1 = StubTask("w1")
        w2 = StubTask("w2")
        await setup_task(self.bus, self.registry, w1)
        await setup_task(self.bus, self.registry, w2)

        # Simulate what a user would do in on_function_calls_cancelled:
        # track job IDs and cancel only the ones started here
        try:
            job_ids = []
            job_ids.append(await parent.request_job("w1", params=JobParams(payload={"job": 1})))
            job_ids.append(await parent.request_job("w2", params=JobParams(payload={"job": 2})))
            self.assertEqual(len(parent.job_groups), 2)
            raise asyncio.CancelledError()
        except asyncio.CancelledError:
            for jid in job_ids:
                await parent.cancel_job_group(jid, reason="tool cancelled")

        cancel_msgs = [m for m in sent if isinstance(m, BusJobCancelMessage)]
        self.assertEqual(len(cancel_msgs), 2)
        cancelled_targets = {m.target for m in cancel_msgs}
        self.assertEqual(cancelled_targets, {"w1", "w2"})
        for m in cancel_msgs:
            self.assertEqual(m.reason, "tool cancelled")
        self.assertEqual(len(parent.job_groups), 0)

    async def test_cancel_interrupts_running_handler(self):
        """Cancelling a job interrupts a handler that is currently executing."""
        sent = capture_bus(self.bus)

        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        worker = SlowWorkerTask("worker")
        await setup_task(self.bus, self.registry, worker)

        job_id = await parent.request_job("worker", params=JobParams(payload={"job": 1}))

        # Wait for the worker to start executing
        await asyncio.wait_for(worker.started.wait(), timeout=2.0)

        # Cancel while the handler is blocked
        await parent.cancel_job_group(job_id, reason="no longer needed")

        # Give the event loop time to process the cancellation
        await asyncio.sleep(0.1)

        # The handler should have been cancelled
        self.assertTrue(worker.was_cancelled)

        # A cancel message should have been sent
        cancel_msgs = [m for m in sent if isinstance(m, BusJobCancelMessage)]
        self.assertEqual(len(cancel_msgs), 1)
        self.assertEqual(cancel_msgs[0].reason, "no longer needed")

        # A CANCELLED response should have been sent back
        response_msgs = [m for m in sent if isinstance(m, BusJobResponseMessage)]
        self.assertEqual(len(response_msgs), 1)
        self.assertEqual(response_msgs[0].status, JobStatus.CANCELLED)

    async def test_job_timeout_covers_the_wait_for_readiness(self):
        """A job's timeout counts the wait for its worker to be ready and the job together."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        # The loop's clock moves only when the test moves it, so the wait for the
        # worker takes exactly as long as the test says.
        loop = asyncio.get_running_loop()
        now = loop.time()

        async def run_pending():
            for _ in range(20):
                await asyncio.sleep(0)

        async def ask():
            async with parent.job("worker", params=JobParams(timeout=1.0)):
                pass

        with patch.object(loop, "time", lambda: now):
            asking = asyncio.create_task(ask())
            await run_pending()

            now += 0.6
            await setup_task(self.bus, self.registry, StubTask("worker"))
            await run_pending()

            # 0.4 s of the timeout is left once the worker is ready.
            now += 0.3
            await run_pending()
            self.assertFalse(asking.done())

            now += 0.2
            await run_pending()
            self.assertTrue(asking.done())

        with self.assertRaises(JobError):
            await asking

    async def test_job_group_closed_when_its_request_is_cancelled_while_sending(self):
        """A requester cancelled while its request is being sent leaves no group open."""
        sending = asyncio.Event()
        send = self.bus.send

        async def slow_send(message):
            if isinstance(message, BusJobRequestMessage):
                sending.set()
                await asyncio.Event().wait()
            await send(message)

        self.bus.send = slow_send
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)
        await setup_task(self.bus, self.registry, StubTask("worker"))

        async def ask():
            async with parent.job("worker"):
                pass

        task = asyncio.create_task(ask())
        await asyncio.wait_for(sending.wait(), timeout=2.0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

        self.assertEqual(parent.job_groups, {})

    async def test_job_handler_exception_propagates_error(self):
        """If a @job handler raises an exception, the requester receives JobError."""
        parent = StubTask("parent")
        await setup_task(self.bus, self.registry, parent)

        class BrokenWorker(BaseWorker):
            @job(name="work")
            async def on_work(self, message):
                raise RuntimeError("handler bug")

        worker = BrokenWorker("worker")
        await setup_task(self.bus, self.registry, worker)

        t = parent.job("worker", params=JobParams(name="work"))

        async def run_job():
            async with t:
                pass

        with self.assertRaises(JobError) as ctx:
            await asyncio.wait_for(run_job(), timeout=2.0)

        self.assertIn("worker 'worker' errored", str(ctx.exception))
        self.assertEqual(t.response, {"error": "handler bug"})


class TestJobErrorKind(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # The tasks the bus and workers make share one context.
        self.context = copy_context()
        self.bus = AsyncQueueBus()
        await self.bus.setup(TaskManager(context=self.context))
        await self.bus.start()
        self.registry = WorkerRegistry(runner_name="test-runner")
        self.parent = StubTask("parent")
        await setup_task(self.bus, self.registry, self.parent)

    async def asyncTearDown(self):
        await self.bus.stop()

    async def add(self, worker):
        await setup_task(self.bus, self.registry, worker)
        return worker

    async def test_errors_keep_their_arguments_and_kind(self):
        for cls in (JobError, JobGroupError):
            error = pickle.loads(pickle.dumps(cls("a", "b", kind=JobErrorKind.TIMEOUT)))
            self.assertEqual((error.args, error.kind), (("a", "b"), JobErrorKind.TIMEOUT))
            self.assertIsNone(cls("a").kind)
        self.assertFalse(issubclass(JobError, JobGroupError))

    async def test_kinds_and_statuses(self):
        await self.add(StubTask("slow"))
        await self.add(JobWorkerTask("failing", response={"error": "boom"}, status=JobStatus.ERROR))
        await self.add(JobWorkerTask("ok", response={"a": 1}))
        await self.add(JobWorkerTask("gave_up", status=JobStatus.CANCELLED))
        await self.add(StreamingWorkerTask("streaming", chunks=[{"t": "x"}]))
        async with asyncio.timeout(2):
            with self.assertRaises(JobError) as timed_out:
                async with self.parent.job("slow", params=JobParams(timeout=0.05)):
                    pass
            with self.assertRaises(JobGroupError) as not_ready:
                async with self.parent.job("ghost", params=JobParams(timeout=0.05)):
                    pass
            with self.assertRaises(JobError) as errored:
                async with self.parent.job("failing"):
                    pass
            async with self.parent.job("ok") as ok:
                pass
            async with self.parent.job("gave_up") as gave_up:
                pass
            async with self.parent.job("streaming") as streaming:
                pass
            async with self.parent.job("slow") as cancelled:
                await self.parent.cancel_job_group(cancelled.job_id)
            with self.assertRaises(JobGroupError) as stopped:
                async with self.parent.job_group("slow"):
                    await self.parent.stop()

        kinds = [e.exception.kind for e in (timed_out, not_ready, errored, stopped)]
        self.assertEqual(kinds, ["timeout", "not_ready", "worker_error", "stopped"])
        self.assertEqual(str(errored.exception), "worker 'failing' errored")
        statuses = [job.status for job in (ok, gave_up, streaming, cancelled)]
        self.assertEqual(statuses, ["completed", "cancelled", "completed", None])

    async def test_cancel_from_a_context(self):
        class Reason(str):
            kind = JobErrorKind.TIMEOUT  # Not the worker's, so not the group's.

        sent = capture_bus(self.bus)
        await self.add(StubTask("w1"))
        await self.add(StubTask("w2"))
        async with asyncio.timeout(2):
            with self.assertRaises(JobError) as job:
                async with self.parent.job("w1") as t:
                    await t.cancel()
            with self.assertRaises(JobGroupError) as group:
                async with self.parent.job_group("w1", "w2") as tg:
                    await tg.cancel(Reason("no longer needed"))

        self.assertEqual((job.exception.kind, str(job.exception)), ("cancelled", "cancelled"))
        self.assertEqual(group.exception.kind, JobErrorKind.CANCELLED)
        self.assertEqual(str(group.exception), "no longer needed")
        cancels = [m.reason for m in sent if isinstance(m, BusJobCancelMessage)]
        self.assertEqual(cancels, ["cancelled", "no longer needed", "no longer needed"])

    async def test_an_override_passes_the_kind_on_copied_and_from_another_task(self):
        class Shielding(CuedTimeoutTask):
            async def cancel_job_group(self, job_id, *, reason=None):
                reason = pickle.loads(pickle.dumps(copy.deepcopy(reason)))
                await asyncio.shield(super().cancel_job_group(job_id, reason=reason))

        sent = capture_bus(self.bus)
        parent = await self.add(Shielding("shielding"))
        await self.add(StubTask("slow"))
        async with asyncio.timeout(2):
            with self.assertRaises(JobGroupError) as error:
                async with parent.job_group("slow", params=JobGroupParams(timeout=30)):
                    parent.time_out.set()

        self.assertEqual(error.exception.kind, JobErrorKind.TIMEOUT)
        # The reason leaves the worker as a plain str.
        cancels = [m.reason for m in sent if isinstance(m, BusJobCancelMessage)]
        reasons = [*error.exception.args, *cancels]
        self.assertEqual([(r, type(r)) for r in reasons], [("timeout", str)] * 2)

    async def test_a_cancellation_keeps_its_kind_while_another_is_held(self):
        class Holding(CuedTimeoutTask):
            def __init__(self, name):
                super().__init__(name)
                self.holding = asyncio.Event()

            async def cancel_job_group(self, job_id, *, reason=None):
                if reason == "timeout":
                    self.holding.set()
                    await asyncio.Event().wait()
                await super().cancel_job_group(job_id, reason=reason)

        async def cancel_while_held():
            async with parent.job("slow", params=JobParams(timeout=30)) as t:
                parent.time_out.set()
                await parent.holding.wait()
                await t.cancel("operator requested")

        parent = await self.add(Holding("holding"))
        await self.add(StubTask("slow"))
        async with asyncio.timeout(2):
            with self.assertRaises(JobError) as error:
                # In the context the timeout task runs in.
                await asyncio.create_task(cancel_while_held(), context=self.context)

        self.assertEqual(
            (str(error.exception), error.exception.kind),
            ("operator requested", JobErrorKind.CANCELLED),
        )


class TestJobInput(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bus, self.tm, self.registry = await create_test_env()
        self.parent = StubTask("parent")
        await setup_task(self.bus, self.registry, self.parent)

    async def asyncTearDown(self):
        await self.bus.stop()

    async def add(self, name):
        worker = InputWorkerTask(name)
        await setup_task(self.bus, self.registry, worker)
        return worker

    async def test_a_job_gets_input_only_while_it_is_active(self):
        worker = await self.add("worker")
        received = []

        @worker.event_handler("on_bus_message")
        async def on_bus_message(worker, message):
            if isinstance(message, BusJobInputMessage):
                received.append(message)

        async with asyncio.timeout(2):
            async with self.parent.job("worker") as t:
                await t.send_input({"n": 1})
                await t.send_input({"done": True})
            await self.parent.send_job_input(t.job_id, "worker", {"late": True})
            await self.parent.send_job_input("nope", "worker", {"stray": True})
            while len(received) < 4:
                await asyncio.sleep(0)

        self.assertEqual(worker.inputs, [{"n": 1}, {"done": True}])
        self.assertEqual(worker.events, worker.inputs)
        self.assertEqual(t.response, {"inputs": 2})
        first = received[0]
        self.assertEqual((first.source, first.target, first.job_id), ("parent", "worker", t.job_id))

    async def test_input_waits_for_the_handler_and_a_sequential_jobs_turn(self):
        await setup_task(self.bus, self.registry, QueueingWorkerTask("worker"))
        params = JobParams(name="one_at_a_time")
        async with asyncio.timeout(2):
            async with self.parent.job("worker") as at_once:
                await at_once.send_input({"n": 1})
                await at_once.send_input({"done": True})
            async with self.parent.job("worker", params=params) as first:
                async with self.parent.job("worker", params=params) as second:
                    await second.send_input({"n": 1})
                    await second.send_input({"done": True})
                    await first.send_input({"done": True})

        self.assertEqual(at_once.response, {"inputs": [{"n": 1}, {"done": True}]})
        self.assertEqual(second.response, at_once.response)
        self.assertEqual(first.response, {"inputs": [{"done": True}]})

    @unittest.skipIf(sys.version_info < (3, 12), "eager tasks need Python 3.12")
    async def test_input_waits_for_the_handler_and_a_sequential_jobs_turn_with_eager_tasks(self):
        loop = asyncio.get_running_loop()
        loop.set_task_factory(asyncio.eager_task_factory)
        try:
            await self.test_input_waits_for_the_handler_and_a_sequential_jobs_turn()
        finally:
            loop.set_task_factory(None)

    async def test_a_group_sends_to_every_worker_or_one(self):
        first = await self.add("first")
        second = await self.add("second")
        async with asyncio.timeout(2):
            async with self.parent.job_group("first", "second") as tg:
                await tg.send_input({"to": "both"})
                with self.assertRaises(ValueError):
                    await tg.send_input({"done": True}, worker_name="third")
                await tg.send_input({"done": True}, worker_name="first")
                await tg.send_input({"done": True}, worker_name="second")

        self.assertEqual(first.inputs, [{"to": "both"}, {"done": True}])
        self.assertEqual(second.inputs, first.inputs)
        self.assertEqual(tg.responses, {"first": {"inputs": 2}, "second": {"inputs": 2}})


if __name__ == "__main__":
    unittest.main()
