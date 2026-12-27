#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the UIWorker user-job-group lifecycle.

Covers:
- ``UIWorker.on_bus_message`` forwarding of worker job updates/responses
  for registered user job groups as ``BusUIJob*`` carriers.
- The reserved ``__cancel_job_group`` client event routing to
  ``cancel_job_group``.
- ``UIJobGroupContext`` publishing ``group_started`` / ``group_completed``
  envelopes and (de)registering the group on the worker.
"""

import asyncio
import unittest
import warnings
from unittest.mock import AsyncMock, MagicMock

from pipecat.bus import AsyncQueueBus
from pipecat.bus.messages import (
    BusJobRequestMessage,
    BusJobResponseMessage,
    BusJobStreamEndMessage,
    BusJobUpdateMessage,
)
from pipecat.bus.ui.messages import (
    UI_CANCEL_JOB_GROUP_EVENT_NAME,
    BusUIEventMessage,
    BusUIJobCompletedMessage,
    BusUIJobGroupCompletedMessage,
    BusUIJobGroupStartedMessage,
    BusUIJobUpdateMessage,
)
from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.pipeline.job_context import JobGroupParams, JobParams, JobStatus
from pipecat.processors.frame_processor import FrameDirection
from pipecat.registry import WorkerRegistry
from pipecat.registry.types import WorkerReadyData
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.base_ui_worker import BaseUIWorker
from pipecat.workers.base_worker import BaseWorker
from pipecat.workers.runner import WorkerRunner
from pipecat.workers.ui import UIWorker
from pipecat.workers.ui.ui_job_context import UIJobGroupContext

# The workers the tests send jobs to. None of them runs: a test answers for
# them with ``_respond``, or leaves the group waiting.
JOB_WORKERS = ("w", "w1", "w2", "other", "worker")


class CaptureBus(AsyncQueueBus):
    """A bus that records every message sent on it."""

    def __init__(self):
        super().__init__()
        self.sent = []

    async def send(self, message):
        self.sent.append(message)
        await super().send(message)


class RecordingUIWorker(UIWorker):
    """A UIWorker that records the frames it queues instead of running a pipeline."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorded: list = []

    async def queue_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        self.recorded.append(frame)


async def _attach(worker: BaseWorker):
    """Attach ``worker`` to a recording bus, with the job workers ready."""
    bus = CaptureBus()
    task_manager = TaskManager()
    await bus.setup(task_manager)
    registry = WorkerRegistry(runner_name="test-runner")
    for name in JOB_WORKERS:
        await registry.register(WorkerReadyData(worker_name=name, runner="test-runner"))
    await worker.attach(
        registry=registry, bus=bus, worker_runner=WorkerRunner(bus=bus, handle_sigint=False)
    )
    await worker.setup(task_manager)


def _sent(worker: BaseWorker) -> list:
    """The messages ``worker`` has sent on its bus."""
    bus = worker.bus
    assert isinstance(bus, CaptureBus)
    return [m for m in bus.sent if m.source == worker.name]


def _ui_job_messages(worker: BaseWorker) -> list:
    """The client-visible job messages ``worker`` has sent."""
    return [m for m in _sent(worker) if type(m).__name__.startswith("BusUIJob")]


async def _make_solo_worker(**kwargs) -> RecordingUIWorker:
    """A UIWorker on a recording bus, for calling ``on_bus_message`` directly."""
    worker = RecordingUIWorker("ui", llm=MagicMock(), **kwargs)
    await _attach(worker)
    return worker


async def _start_group(worker, *worker_names, label=None, cancellable=True) -> str:
    """Start a job group the workers haven't answered yet; return its id."""
    return await worker.request_job_group(
        *worker_names, params=JobGroupParams(label=label, cancellable=cancellable)
    )


async def _respond(worker, job_id, *worker_names):
    """Answer ``job_id`` for each worker, as they would over the bus."""
    for name in worker_names:
        await worker.on_bus_message(
            BusJobResponseMessage(
                source=name,
                target=worker.name,
                job_id=job_id,
                status=JobStatus.COMPLETED,
                response={},
            )
        )


class TestUIWorkerForwarding(unittest.IsolatedAsyncioTestCase):
    async def test_unregistered_job_update_is_not_forwarded(self):
        worker = await _make_solo_worker()

        await worker.on_bus_message(
            BusJobUpdateMessage(
                source="worker", target=worker.name, job_id="t-unknown", update={"x": 1}
            )
        )

        forwarded = [m for m in _sent(worker) if isinstance(m, BusUIJobUpdateMessage)]
        self.assertEqual(forwarded, [])

    async def test_registered_job_update_is_forwarded(self):
        worker = await _make_solo_worker()
        job_id = await _start_group(worker, "worker", label="hello")

        await worker.on_bus_message(
            BusJobUpdateMessage(
                source="worker",
                target=worker.name,
                job_id=job_id,
                update={"kind": "tool_call", "tool": "WebSearch"},
            )
        )

        forwarded = [m for m in _sent(worker) if isinstance(m, BusUIJobUpdateMessage)]
        self.assertEqual(len(forwarded), 1)
        self.assertEqual(forwarded[0].job_id, job_id)
        self.assertEqual(forwarded[0].worker_name, "worker")
        self.assertEqual(forwarded[0].data, {"kind": "tool_call", "tool": "WebSearch"})

    async def test_registered_job_response_is_forwarded(self):
        worker = await _make_solo_worker()
        job_id = await _start_group(worker, "worker")

        await worker.on_bus_message(
            BusJobResponseMessage(
                source="worker",
                target=worker.name,
                job_id=job_id,
                status=JobStatus.COMPLETED,
                response={"answer": 42},
            )
        )

        forwarded = [m for m in _sent(worker) if isinstance(m, BusUIJobCompletedMessage)]
        self.assertEqual(len(forwarded), 1)
        self.assertEqual(forwarded[0].job_id, job_id)
        self.assertEqual(forwarded[0].worker_name, "worker")
        self.assertEqual(forwarded[0].status, "completed")
        self.assertEqual(forwarded[0].response, {"answer": 42})

    async def test_response_status_serializes_for_cancelled_and_error(self):
        worker = await _make_solo_worker()
        # Two workers, so the group stays live across both responses
        # (source "w" responds twice here, and "other" never does).
        job_id = await _start_group(worker, "w", "other")

        await worker.on_bus_message(
            BusJobResponseMessage(
                source="w", target=worker.name, job_id=job_id, status=JobStatus.CANCELLED
            )
        )
        await worker.on_bus_message(
            BusJobResponseMessage(
                source="w", target=worker.name, job_id=job_id, status=JobStatus.ERROR
            )
        )

        statuses = [m.status for m in _sent(worker) if isinstance(m, BusUIJobCompletedMessage)]
        # The error cancels the group, so "other", which never reached a
        # terminal state of its own, is reported cancelled.
        self.assertEqual(statuses, ["cancelled", "error", "cancelled"])


class TestLateMessagesAfterTeardown(unittest.IsolatedAsyncioTestCase):
    """Messages that arrive for a group that is already gone."""

    async def test_late_cancelled_response_is_not_forwarded(self):
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1", "w2")

        await worker.cancel_job_group(job_id, reason="user")
        before = len(_sent(worker))

        # Each worker answers the cancel it was sent, after the group is gone.
        for name in ("w1", "w2"):
            await worker.on_bus_message(
                BusJobResponseMessage(
                    source=name,
                    target=worker.name,
                    job_id=job_id,
                    status=JobStatus.CANCELLED,
                )
            )

        self.assertEqual(len(_sent(worker)), before)

    async def test_late_update_is_not_forwarded(self):
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1")

        await worker.cancel_job_group(job_id, reason="user")
        before = len(_sent(worker))

        await worker.on_bus_message(
            BusJobUpdateMessage(source="w1", target=worker.name, job_id=job_id, update={"x": 1})
        )

        self.assertEqual(len(_sent(worker)), before)


class TestCancelJobEvent(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_event_routes_to_cancel_job_group(self):
        worker = await _make_solo_worker()
        job_id = await _start_group(worker, "w")
        worker.cancel_job_group = AsyncMock()  # type: ignore[method-assign]

        await worker.on_bus_message(
            BusUIEventMessage(
                source="bridge",
                target=worker.name,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload={"job_id": job_id, "reason": "user clicked cancel"},
            )
        )

        worker.cancel_job_group.assert_awaited_once_with(job_id, reason="user clicked cancel")

    async def test_cancel_event_default_reason_when_omitted(self):
        worker = await _make_solo_worker()
        job_id = await _start_group(worker, "w")
        worker.cancel_job_group = AsyncMock()  # type: ignore[method-assign]

        await worker.on_bus_message(
            BusUIEventMessage(
                source="bridge",
                target=worker.name,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload={"job_id": job_id},
            )
        )

        worker.cancel_job_group.assert_awaited_once()
        self.assertEqual(worker.cancel_job_group.await_args.kwargs["reason"], "cancelled by user")

    async def test_non_cancellable_group_is_ignored(self):
        worker = await _make_solo_worker()
        job_id = await _start_group(worker, "w", cancellable=False)
        worker.cancel_job_group = AsyncMock()  # type: ignore[method-assign]

        await worker.on_bus_message(
            BusUIEventMessage(
                source="bridge",
                target=worker.name,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload={"job_id": job_id},
            )
        )

        worker.cancel_job_group.assert_not_awaited()

    async def test_unknown_job_id_is_ignored(self):
        worker = await _make_solo_worker()
        worker.cancel_job_group = AsyncMock()  # type: ignore[method-assign]

        await worker.on_bus_message(
            BusUIEventMessage(
                source="bridge",
                target=worker.name,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload={"job_id": "nope"},
            )
        )

        worker.cancel_job_group.assert_not_awaited()

    async def test_missing_or_bad_payload_is_ignored(self):
        worker = await _make_solo_worker()
        worker.cancel_job_group = AsyncMock()  # type: ignore[method-assign]

        await worker.on_bus_message(
            BusUIEventMessage(
                source="bridge",
                target=worker.name,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload=None,
            )
        )
        await worker.on_bus_message(
            BusUIEventMessage(
                source="bridge",
                target=worker.name,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload={"job_id": 42},
            )
        )

        worker.cancel_job_group.assert_not_awaited()


class TestForwardingDoesNotInjectLLMContext(unittest.IsolatedAsyncioTestCase):
    async def test_job_update_forwarding_does_not_queue_append_frames(self):
        worker = await _make_solo_worker()
        job_id = await _start_group(worker, "w")

        await worker.on_bus_message(
            BusJobUpdateMessage(source="w", target=worker.name, job_id=job_id, update={"x": 1})
        )

        appends = [f for f in worker.recorded if isinstance(f, LLMMessagesAppendFrame)]
        self.assertEqual(appends, [])


class TestUIJobGroupContext(unittest.IsolatedAsyncioTestCase):
    async def test_label_and_cancellable_read_the_group_params(self):
        """The deprecated context still answers for how it was built."""
        worker = await _make_solo_worker()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            context = UIJobGroupContext(worker, ("w1",), label="My research", cancellable=False)

        self.assertEqual(context.label, "My research")
        self.assertFalse(context.cancellable)

    async def test_the_deprecated_wrappers_pass_on_their_arguments(self):
        """The wrappers' only job is to gather their arguments into params."""
        worker = await _make_solo_worker()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            async with worker.ui_job_group("w1", label="My research", cancellable=False) as tg:
                await _respond(worker, tg.job_id, "w1")
            job_id = await worker.start_ui_job_group("w1", label="Background work")

        self.assertIn(job_id, worker.job_groups)
        started = [m for m in _sent(worker) if isinstance(m, BusUIJobGroupStartedMessage)]
        self.assertEqual([m.label for m in started], ["My research", "Background work"])
        self.assertFalse(started[0].cancellable)

    async def test_context_publishes_started_and_completed(self):
        worker = await _make_solo_worker()

        async with worker.job_group("w1", params=JobGroupParams(label="My research")) as tg:
            job_id = tg.job_id
            self.assertIn(job_id, worker.job_groups)
            await _respond(worker, job_id, "w1")

        self.assertNotIn(job_id, worker.job_groups)

        messages = _ui_job_messages(worker)
        self.assertEqual(
            [type(m).__name__ for m in messages],
            [
                "BusUIJobGroupStartedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobGroupCompletedMessage",
            ],
        )

        started = messages[0]
        self.assertEqual(started.job_id, job_id)
        self.assertEqual(started.workers, ["w1"])
        self.assertEqual(started.label, "My research")
        self.assertTrue(started.cancellable)

        completed = messages[2]
        self.assertEqual(completed.job_id, job_id)

    async def test_non_cancellable_group_sets_flag_in_started_message(self):
        worker = await _make_solo_worker()

        async with worker.job_group("w1", params=JobGroupParams(cancellable=False)) as tg:
            await _respond(worker, tg.job_id, "w1")

        started = _ui_job_messages(worker)[0]
        self.assertIsInstance(started, BusUIJobGroupStartedMessage)
        self.assertFalse(started.cancellable)

    async def test_unregisters_on_exit(self):
        worker = await _make_solo_worker()

        async with worker.job_group("w1") as tg:
            await _respond(worker, tg.job_id, "w1")

        self.assertNotIn(tg.job_id, worker.job_groups)

    async def test_request_job_group_returns_id_and_publishes(self):
        worker = await _make_solo_worker()

        job_id = await worker.request_job_group(
            "w1", params=JobGroupParams(label="Background work")
        )

        started = _ui_job_messages(worker)[0]
        self.assertIsInstance(started, BusUIJobGroupStartedMessage)
        self.assertEqual(started.job_id, job_id)
        self.assertEqual(started.label, "Background work")

        await _respond(worker, job_id, "w1")

        self.assertIsInstance(_ui_job_messages(worker)[-1], BusUIJobGroupCompletedMessage)
        self.assertNotIn(job_id, worker.job_groups)


async def _make_solo_base_worker() -> BaseUIWorker:
    """A BaseUIWorker on a recording bus, its deprecation warning silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        worker = BaseUIWorker("plain")
    await _attach(worker)
    return worker


class TestBaseUIWorkerJobGroups(unittest.IsolatedAsyncioTestCase):
    """The deprecated BaseUIWorker warns and still dispatches client-visible job groups."""

    async def test_constructing_one_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            BaseUIWorker("plain")
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

    async def test_context_publishes_started_and_completed(self):
        worker = await _make_solo_base_worker()

        async with worker.job_group("w1", params=JobGroupParams(label="Research: SMRs")) as tg:
            job_id = tg.job_id
            self.assertIn(job_id, worker.job_groups)
            await _respond(worker, job_id, "w1")

        self.assertNotIn(job_id, worker.job_groups)
        messages = _ui_job_messages(worker)
        self.assertEqual(
            [type(m).__name__ for m in messages],
            [
                "BusUIJobGroupStartedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobGroupCompletedMessage",
            ],
        )
        self.assertEqual(messages[0].label, "Research: SMRs")

    async def test_registered_update_and_response_are_forwarded(self):
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1")

        await worker.on_bus_message(
            BusJobUpdateMessage(source="w1", target=worker.name, job_id=job_id, update={"p": 1})
        )
        await worker.on_bus_message(
            BusJobResponseMessage(
                source="w1",
                target=worker.name,
                job_id=job_id,
                status=JobStatus.COMPLETED,
                response={"ok": True},
            )
        )

        forwarded = [type(m).__name__ for m in _sent(worker)]
        self.assertIn("BusUIJobUpdateMessage", forwarded)
        self.assertIn("BusUIJobCompletedMessage", forwarded)

    async def test_cancel_event_routes_to_cancel_job_group(self):
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1")
        worker.cancel_job_group = AsyncMock()  # type: ignore[method-assign]

        await worker.on_bus_message(
            BusUIEventMessage(
                source="main",
                target=None,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload={"job_id": job_id, "reason": "user clicked cancel"},
            )
        )

        worker.cancel_job_group.assert_awaited_once_with(job_id, reason="user clicked cancel")

    async def test_non_cancellable_group_ignores_cancel_event(self):
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1", cancellable=False)
        worker.cancel_job_group = AsyncMock()  # type: ignore[method-assign]

        await worker.on_bus_message(
            BusUIEventMessage(
                source="main",
                target=None,
                event_name=UI_CANCEL_JOB_GROUP_EVENT_NAME,
                payload={"job_id": job_id},
            )
        )

        worker.cancel_job_group.assert_not_awaited()

    async def test_single_job_with_ui_publishes_envelopes(self):
        worker = await _make_solo_base_worker()

        async with worker.job("w1", params=JobParams(label="one job")) as t:
            job_id = t.job_id
            self.assertIn(job_id, worker.job_groups)
            await _respond(worker, job_id, "w1")

        self.assertNotIn(job_id, worker.job_groups)
        kinds = [type(m).__name__ for m in _ui_job_messages(worker)]
        self.assertEqual(
            kinds,
            [
                "BusUIJobGroupStartedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobGroupCompletedMessage",
            ],
        )

    async def test_error_response_forwards_worker_envelope_before_group_completes(self):
        # Regression: with the default cancel_on_error=True, a worker ERROR
        # cancels the group inside base handling. The client must still get
        # that worker's job_completed envelope, before group_completed.
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1", "w2")

        await worker.on_bus_message(
            BusJobResponseMessage(
                source="w1",
                target=worker.name,
                job_id=job_id,
                status=JobStatus.ERROR,
                response={"error": "boom"},
            )
        )

        ui_messages = _ui_job_messages(worker)
        self.assertEqual(
            [type(m).__name__ for m in ui_messages],
            [
                "BusUIJobGroupStartedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobGroupCompletedMessage",
            ],
        )
        # The erroring worker keeps its status; the other is synthesized
        # as cancelled (its own CANCELLED response would arrive too late).
        self.assertEqual(ui_messages[1].worker_name, "w1")
        self.assertEqual(ui_messages[1].status, "error")
        self.assertEqual(ui_messages[2].worker_name, "w2")
        self.assertEqual(ui_messages[2].status, "cancelled")
        self.assertNotIn(job_id, worker.job_groups)

    async def test_cancel_synthesizes_cancelled_envelopes_for_unreported_workers(self):
        # The workers' own CANCELLED responses arrive after unregistration,
        # so cancellation reports them deterministically instead.
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1", "w2")

        await worker.cancel_job_group(job_id, reason="user clicked cancel")

        ui_messages = _ui_job_messages(worker)
        self.assertEqual(
            [type(m).__name__ for m in ui_messages],
            [
                "BusUIJobGroupStartedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobGroupCompletedMessage",
            ],
        )
        self.assertEqual(
            {(m.worker_name, m.status) for m in ui_messages[1:3]},
            {("w1", "cancelled"), ("w2", "cancelled")},
        )
        self.assertNotIn(job_id, worker.job_groups)

    async def test_stream_end_completion_completes_group(self):
        # Regression: a worker may finish via send_job_stream_end instead of
        # a response; that terminal path must also complete the card and
        # release the registration.
        worker = await _make_solo_base_worker()
        job_id = await _start_group(worker, "w1")

        await worker.on_bus_message(
            BusJobStreamEndMessage(
                source="w1", target=worker.name, job_id=job_id, data={"final": True}
            )
        )

        ui_messages = _ui_job_messages(worker)
        self.assertEqual(
            [type(m).__name__ for m in ui_messages],
            [
                "BusUIJobGroupStartedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobGroupCompletedMessage",
            ],
        )
        self.assertEqual(ui_messages[1].worker_name, "w1")
        self.assertEqual(ui_messages[1].status, "completed")
        self.assertEqual(ui_messages[1].response, {"final": True})
        self.assertNotIn(job_id, worker.job_groups)

    async def test_request_job_group_returns_id_and_publishes(self):
        worker = await _make_solo_base_worker()

        job_id = await worker.request_job_group("w1", params=JobGroupParams(label="bg work"))
        await _respond(worker, job_id, "w1")

        messages = _ui_job_messages(worker)
        self.assertEqual(
            [type(m).__name__ for m in messages],
            [
                "BusUIJobGroupStartedMessage",
                "BusUIJobCompletedMessage",
                "BusUIJobGroupCompletedMessage",
            ],
        )
        self.assertEqual({m.job_id for m in messages}, {job_id})


class TestJobGroupCancelledWhileDispatching(unittest.IsolatedAsyncioTestCase):
    """A requester cancelled while its group is being dispatched leaves the client consistent."""

    async def _cancel_while_sending(self, worker, blocked_type) -> list[type]:
        """Cancel a job group's requester while a ``blocked_type`` message is being sent.

        Returns the types of the messages the worker sent.
        """
        sent: list[type] = []
        sending = asyncio.Event()

        async def _send(message):
            sent.append(type(message))
            if isinstance(message, blocked_type):
                sending.set()
                await asyncio.Event().wait()

        worker.send_bus_message = _send  # type: ignore[method-assign]

        async def ask():
            async with worker.job_group("w1"):
                pass

        task = asyncio.create_task(ask())
        await asyncio.wait_for(sending.wait(), timeout=2.0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)
        return sent

    async def test_cancelled_while_requesting_completes_an_announced_group(self):
        for make in (_make_solo_worker, _make_solo_base_worker):
            with self.subTest(worker=make.__name__):
                worker = await make()
                sent = await self._cancel_while_sending(worker, BusJobRequestMessage)

                self.assertEqual(worker.job_groups, {})
                group_messages = [t for t in sent if t.__name__.startswith("BusUIJobGroup")]
                self.assertEqual(
                    group_messages, [BusUIJobGroupStartedMessage, BusUIJobGroupCompletedMessage]
                )

    async def test_cancelled_while_announcing_leaves_no_group(self):
        for make in (_make_solo_worker, _make_solo_base_worker):
            with self.subTest(worker=make.__name__):
                worker = await make()
                await self._cancel_while_sending(worker, BusUIJobGroupStartedMessage)

                self.assertEqual(worker.job_groups, {})


if __name__ == "__main__":
    unittest.main()
