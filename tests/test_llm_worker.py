#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from unittest.mock import MagicMock

from pipecat.frames.frames import LLMMessagesAppendFrame, PipelineFlushFrame
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.workers.llm import LLMContextWorker, LLMWorker, tool


def _create_worker():
    """Create a StubLLMWorker with mocked parent queue_frame for testing."""

    class StubLLMWorker(LLMWorker):
        @tool
        async def fast_tool(self, params):
            """A quick tool."""
            await params.result_callback("done")

        @tool
        async def slow_tool(self, params, delay: float):
            """A tool that blocks on an event for coordination."""
            await params.result_callback("done")

    llm = MagicMock()
    llm._register_direct_function = MagicMock()
    worker = StubLLMWorker("test_worker", llm=llm, bridged=())

    # Capture frames passed to PipelineWorker.queue_frame (i.e. super().queue_frame).
    delivered: list[tuple] = []
    original_pt_queue_frame = PipelineWorker.queue_frame

    async def class_replacement(self, frame, direction=FrameDirection.DOWNSTREAM):
        # Only intercept for this specific instance; otherwise fall through.
        if self is worker:
            delivered.append((frame, direction))
            return
        await original_pt_queue_frame(self, frame, direction)

    PipelineWorker.queue_frame = class_replacement

    # flush_pipeline() does a real round-trip through the pipeline source/sink,
    # which this stubbed worker has no running pipeline to service. Complete it
    # instantly so the deferral logic under test isn't blocked on the probe.
    async def _instant_flush(timeout: float | None = None) -> bool:
        return True

    worker.flush_pipeline = _instant_flush
    worker._restore_pt_queue_frame = lambda: setattr(
        PipelineWorker, "queue_frame", original_pt_queue_frame
    )

    worker._delivered_frames = delivered
    return worker


def _get_delivered_frames(worker):
    """Extract non-flush frames delivered to the underlying pipeline."""
    return [
        (frame, direction)
        for frame, direction in worker._delivered_frames
        if not isinstance(frame, PipelineFlushFrame)
    ]


def _make_frame(content: str, run_llm: bool = True) -> LLMMessagesAppendFrame:
    return LLMMessagesAppendFrame(messages=[{"role": "user", "content": content}], run_llm=run_llm)


class TestToolCallTracking(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._workers = []

    def _track(self, worker):
        self._workers.append(worker)
        return worker

    def tearDown(self):
        for worker in self._workers:
            restore = getattr(worker, "_restore_pt_queue_frame", None)
            if restore:
                restore()

    async def test_tool_call_active_initially_false(self):
        worker = self._track(_create_worker())
        self.assertFalse(worker.tool_call_active)

    async def test_tool_call_active_during_execution(self):
        """tool_call_active is True while a tool is running."""
        worker = self._track(_create_worker())
        observed = []

        @tool
        async def gated_tool(self, params):
            """Waits on gate."""
            observed.append(worker.tool_call_active)

        wrapped = worker._track_tool_call(gated_tool.__get__(worker))
        params = MagicMock()
        await wrapped(params)

        self.assertTrue(observed[0])
        self.assertFalse(worker.tool_call_active)

    async def test_queue_frame_delivers_immediately_when_idle(self):
        """queue_frame delivers immediately when no tools are in-flight."""
        worker = self._track(_create_worker())
        frame = _make_frame("hello")

        await worker.queue_frame(frame)

        delivered = _get_delivered_frames(worker)
        self.assertEqual(len(delivered), 1)
        self.assertIs(delivered[0][0], frame)

    async def test_queue_frame_defers_a_frame_the_tool_queued(self):
        """A frame queued from inside a tool handler is held."""
        worker = self._track(_create_worker())
        frame = _make_frame("deferred")
        gate = asyncio.Event()

        @tool
        async def queueing_tool(self, params):
            """Queues a frame, then blocks."""
            await worker.queue_frame(frame)
            await gate.wait()

        wrapped = worker._track_tool_call(queueing_tool.__get__(worker))
        runner_task = asyncio.create_task(wrapped(MagicMock()))
        await asyncio.sleep(0)

        self.assertEqual(len(_get_delivered_frames(worker)), 0)
        self.assertEqual(list(worker._deferred_frames), [(frame, FrameDirection.DOWNSTREAM)])

        gate.set()
        await runner_task

    async def test_a_tool_does_not_defer_on_another_worker(self):
        """Only the worker running the tool holds what its handler queues.

        A handler can reach another worker, and that worker would never
        release a frame it held, since it has no tool of its own to finish.
        """
        worker = self._track(_create_worker())
        other = self._track(_create_worker())
        frame = _make_frame("for the other worker")
        gate = asyncio.Event()

        @tool
        async def reaching_tool(self, params):
            """Queues onto another worker, then blocks."""
            await other.queue_frame(frame)
            await gate.wait()

        wrapped = worker._track_tool_call(reaching_tool.__get__(worker))
        runner_task = asyncio.create_task(wrapped(MagicMock()))
        await asyncio.sleep(0)

        self.assertEqual(len(other._deferred_frames), 0)
        self.assertEqual(len(_get_delivered_frames(other)), 1)

        gate.set()
        await runner_task

    async def test_queue_frame_does_not_defer_traffic_from_elsewhere(self):
        """A tool running does not hold back frames from other sources.

        Bus traffic and the worker's own lifecycle frames arrive on other
        tasks, outside the handler's context, and must not be caught by a
        tool that happens to be running.
        """
        worker = self._track(_create_worker())
        gate = asyncio.Event()

        @tool
        async def blocking_tool(self, params):
            """Blocks until gate is set."""
            await gate.wait()

        wrapped = worker._track_tool_call(blocking_tool.__get__(worker))
        runner_task = asyncio.create_task(wrapped(MagicMock()))
        await asyncio.sleep(0)
        self.assertEqual(worker._tool_call_inflight, 1)

        frame = _make_frame("from elsewhere")
        await worker.queue_frame(frame)

        self.assertEqual(len(worker._deferred_frames), 0)
        self.assertEqual(len(_get_delivered_frames(worker)), 1)

        gate.set()
        await runner_task

    async def test_deferred_frames_flush_when_tool_completes(self):
        """Frames deferred during a tool call are delivered when it finishes."""
        worker = self._track(_create_worker())
        gate = asyncio.Event()
        frame = _make_frame("event data")

        @tool
        async def blocking_tool(self, params):
            """Queues a frame, then blocks until gate is set."""
            await worker.queue_frame(frame)
            await gate.wait()

        wrapped = worker._track_tool_call(blocking_tool.__get__(worker))
        params = MagicMock()

        runner_task = asyncio.create_task(wrapped(params))
        await asyncio.sleep(0)

        self.assertEqual(len(_get_delivered_frames(worker)), 0)

        gate.set()
        await runner_task

        delivered = _get_delivered_frames(worker)
        self.assertEqual(len(delivered), 1)
        self.assertIs(delivered[0][0], frame)

    async def test_concurrent_tools_flush_only_when_all_done(self):
        """With two parallel tools, flush happens only when the last one completes."""
        worker = self._track(_create_worker())
        gate_a = asyncio.Event()
        gate_b = asyncio.Event()

        @tool
        async def tool_a(self, params):
            """Queues the frame, then blocks."""
            await worker.queue_frame(frame)
            await gate_a.wait()

        @tool
        async def tool_b(self, params):
            """Second tool."""
            await gate_b.wait()

        wrapped_a = worker._track_tool_call(tool_a.__get__(worker))
        wrapped_b = worker._track_tool_call(tool_b.__get__(worker))
        params = MagicMock()

        frame = _make_frame("queued")
        task_a = asyncio.create_task(wrapped_a(params))
        task_b = asyncio.create_task(wrapped_b(params))
        await asyncio.sleep(0)

        self.assertEqual(worker._tool_call_inflight, 2)
        self.assertEqual(len(_get_delivered_frames(worker)), 0)

        # First tool finishes — frame still deferred (second tool running)
        gate_a.set()
        await task_a
        self.assertEqual(worker._tool_call_inflight, 1)
        self.assertEqual(len(_get_delivered_frames(worker)), 0)

        # Second tool finishes — NOW flush
        gate_b.set()
        await task_b
        self.assertEqual(worker._tool_call_inflight, 0)

        delivered = _get_delivered_frames(worker)
        self.assertEqual(len(delivered), 1)
        self.assertIs(delivered[0][0], frame)

    async def test_queue_frame_preserves_frame_attributes(self):
        """Frame attributes like run_llm are preserved through defer and flush."""
        worker = self._track(_create_worker())
        gate = asyncio.Event()

        @tool
        async def blocking_tool(self, params):
            """Blocks."""
            await gate.wait()

        wrapped = worker._track_tool_call(blocking_tool.__get__(worker))
        params = MagicMock()

        runner_task = asyncio.create_task(wrapped(params))
        await asyncio.sleep(0)

        frame = _make_frame("no inference", run_llm=False)
        await worker.queue_frame(frame)

        gate.set()
        await runner_task

        delivered = _get_delivered_frames(worker)
        self.assertEqual(len(delivered), 1)
        self.assertFalse(delivered[0][0].run_llm)

    async def test_multiple_deferred_frames_flush_in_order(self):
        """Multiple deferred frames are delivered in FIFO order."""
        worker = self._track(_create_worker())
        gate = asyncio.Event()

        @tool
        async def blocking_tool(self, params):
            """Blocks."""
            await gate.wait()

        wrapped = worker._track_tool_call(blocking_tool.__get__(worker))
        params = MagicMock()

        runner_task = asyncio.create_task(wrapped(params))
        await asyncio.sleep(0)

        frame_a = _make_frame("first", run_llm=False)
        frame_b = _make_frame("second", run_llm=True)
        await worker.queue_frame(frame_a)
        await worker.queue_frame(frame_b)

        gate.set()
        await runner_task

        delivered = _get_delivered_frames(worker)
        self.assertEqual(len(delivered), 2)
        self.assertIs(delivered[0][0], frame_a)
        self.assertIs(delivered[1][0], frame_b)

    async def test_tool_error_still_decrements_and_flushes(self):
        """If a tool raises, the counter still decrements and deferred frames flush."""
        worker = self._track(_create_worker())

        @tool
        async def failing_tool(self, params):
            """Always fails."""
            raise ValueError("boom")

        wrapped = worker._track_tool_call(failing_tool.__get__(worker))
        params = MagicMock()

        frame = _make_frame("recover")
        worker._tool_call_inflight = 1
        await worker.queue_frame(frame)
        worker._tool_call_inflight = 0

        with self.assertRaises(ValueError):
            await wrapped(params)

        self.assertFalse(worker.tool_call_active)
        delivered = _get_delivered_frames(worker)
        self.assertEqual(len(delivered), 1)
        self.assertIs(delivered[0][0], frame)

    async def test_task_spawned_by_tool_queues_frames_after_tool_returns(self):
        """Frames queued by a background task spawned in a @tool are delivered after the tool returns."""
        worker = self._track(_create_worker())
        release_bg = asyncio.Event()
        bg_task: asyncio.Task | None = None
        bg_frame = _make_frame("background result")

        @tool
        async def start_lookup(self, params):
            """Starts a background lookup task and returns immediately."""
            nonlocal bg_task

            async def _background():
                await release_bg.wait()
                await self.queue_frame(bg_frame)

            bg_task = asyncio.create_task(_background())

        wrapped = worker._track_tool_call(start_lookup.__get__(worker))
        await wrapped(MagicMock())

        self.assertFalse(worker.tool_call_active)
        self.assertIsNotNone(bg_task)

        release_bg.set()
        await bg_task

        delivered = _get_delivered_frames(worker)
        self.assertEqual(len(delivered), 1)
        self.assertIs(delivered[0][0], bg_frame)
        self.assertEqual(len(worker._deferred_frames), 0)

    async def test_task_frame_while_other_call_runs_keeps_order(self):
        """A background task's frame stays ordered behind held frames while another tool is still running."""
        worker = self._track(_create_worker())
        stock_done = asyncio.Event()
        send_second = asyncio.Event()
        bg_task: asyncio.Task | None = None
        first_frame = _make_frame("1: order found")
        second_frame = _make_frame("2: order shipped")

        @tool
        async def track_order(self, params):
            """Queues an initial frame and starts a background task that queues a follow-up."""
            nonlocal bg_task

            async def _background():
                await self.queue_frame(first_frame)
                await send_second.wait()
                await self.queue_frame(second_frame)

            bg_task = asyncio.create_task(_background())
            await asyncio.sleep(0)

        @tool
        async def check_stock(self, params):
            """Remains in flight until released."""
            await stock_done.wait()

        stock_task = asyncio.create_task(
            worker._track_tool_call(check_stock.__get__(worker))(MagicMock())
        )
        await asyncio.sleep(0)
        await worker._track_tool_call(track_order.__get__(worker))(MagicMock())

        # track_order returned, check_stock is still in flight
        send_second.set()
        assert bg_task is not None
        await bg_task

        # Neither frame should be delivered out of order before check_stock finishes
        self.assertEqual(_get_delivered_frames(worker), [])

        stock_done.set()
        await stock_task

        delivered = _get_delivered_frames(worker)
        self.assertEqual([f for f, _ in delivered], [first_frame, second_frame])
        self.assertEqual(len(worker._deferred_frames), 0)

    async def test_task_frame_during_flush_keeps_order(self):
        """A background task's frame queued while _flush_deferred_frames awaits flush_pipeline stays ordered."""
        worker = self._track(_create_worker())
        flush_entered = asyncio.Event()
        release_flush = asyncio.Event()
        bg_task: asyncio.Task | None = None
        first_frame = _make_frame("1: first")
        second_frame = _make_frame("2: during flush")
        flush_calls = 0

        async def controlled_flush(timeout=None):
            nonlocal flush_calls
            flush_calls += 1
            if flush_calls == 1:
                flush_entered.set()
                await release_flush.wait()
            return True

        worker.flush_pipeline = controlled_flush

        @tool
        async def start_job(self, params):
            """Queues a frame and spawns a task that queues another during the flush."""
            nonlocal bg_task
            await self.queue_frame(first_frame)

            async def _background():
                await flush_entered.wait()
                await self.queue_frame(second_frame)
                release_flush.set()

            bg_task = asyncio.create_task(_background())

        await worker._track_tool_call(start_job.__get__(worker))(MagicMock())
        assert bg_task is not None
        await bg_task

        delivered = _get_delivered_frames(worker)
        self.assertEqual([f for f, _ in delivered], [first_frame, second_frame])
        self.assertEqual(len(worker._deferred_frames), 0)

    async def test_new_tool_call_during_flush_stays_held(self):
        """A new tool call starting while _flush_deferred_frames awaits flush_pipeline keeps its frames held."""
        worker = self._track(_create_worker())
        flush_entered = asyncio.Event()
        second_tool_queued = asyncio.Event()
        finish_second_tool = asyncio.Event()
        first_frame = _make_frame("1: first tool")
        second_frame = _make_frame("2: second tool")
        flush_calls = 0

        async def controlled_flush(timeout=None):
            nonlocal flush_calls
            flush_calls += 1
            if flush_calls == 1:
                flush_entered.set()
                await second_tool_queued.wait()
            return True

        worker.flush_pipeline = controlled_flush

        @tool
        async def first_tool(self, params):
            """Queues a frame and completes."""
            await self.queue_frame(first_frame)

        @tool
        async def second_tool(self, params):
            """Starts during the first flush, queues a frame, and stays in flight."""
            await self.queue_frame(second_frame)
            second_tool_queued.set()
            await finish_second_tool.wait()

        async def _start_second_during_flush():
            await flush_entered.wait()
            await worker._track_tool_call(second_tool.__get__(worker))(MagicMock())

        second_call_task = asyncio.create_task(_start_second_during_flush())
        await worker._track_tool_call(first_tool.__get__(worker))(MagicMock())

        # first_tool's deferred frame flushed, while second_tool is still running and its frame stays held
        self.assertEqual([f for f, _ in _get_delivered_frames(worker)], [first_frame])
        self.assertEqual([f for f, _ in worker._deferred_frames], [second_frame])

        finish_second_tool.set()
        await second_call_task

        self.assertEqual([f for f, _ in _get_delivered_frames(worker)], [first_frame, second_frame])
        self.assertEqual(len(worker._deferred_frames), 0)


class TestPipelineWorkerArguments(unittest.TestCase):
    def _llm(self):
        llm = MagicMock()
        llm._register_direct_function = MagicMock()
        return llm

    def test_defaults(self):
        worker = LLMWorker("worker", llm=self._llm())
        self.assertIsNone(worker._idle_timeout_secs)
        self.assertTrue(worker.params.enable_metrics)
        self.assertTrue(worker.params.enable_usage_metrics)

    def test_forwards_pipeline_worker_arguments(self):
        worker = LLMWorker(
            "worker",
            llm=self._llm(),
            conversation_id="conversation-1",
            additional_span_attributes={"tenant": "acme"},
        )
        self.assertEqual(worker._conversation_id, "conversation-1")
        self.assertEqual(worker._additional_span_attributes, {"tenant": "acme"})

    def test_caller_params_and_idle_timeout_replace_defaults(self):
        params = PipelineParams(enable_metrics=False)
        worker = LLMWorker("worker", llm=self._llm(), params=params, idle_timeout_secs=30)
        self.assertIs(worker.params, params)
        self.assertEqual(worker._idle_timeout_secs, 30)

    def test_context_worker_forwards_pipeline_worker_arguments(self):
        worker = LLMContextWorker(
            "worker", llm=self._llm(), conversation_id="conversation-1", idle_timeout_secs=30
        )
        self.assertEqual(worker._conversation_id, "conversation-1")
        self.assertEqual(worker._idle_timeout_secs, 30)
        self.assertTrue(worker.params.enable_metrics)


if __name__ == "__main__":
    unittest.main()
