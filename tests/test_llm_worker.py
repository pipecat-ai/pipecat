#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from collections.abc import Awaitable, Callable
from unittest.mock import patch

from pipecat.frames.frames import Frame, LLMMessagesAppendFrame
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.workers.llm import LLMContextWorker, LLMWorker, tool
from pipecat.workers.runner import WorkerRunner


class _RecordingLLM(LLMService):
    """Records the messages frames that reach it, and forwards every frame."""

    def __init__(self):
        super().__init__(
            settings=LLMSettings(
                model="test",
                system_instruction=None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=False,
                user_turn_completion_config=None,
            )
        )
        self.appended: list[LLMMessagesAppendFrame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMMessagesAppendFrame):
            self.appended.append(frame)
        await self.push_frame(frame, direction)


ToolHandler = Callable[[FunctionCallParams], Awaitable[None]]


class _ToolWorker(LLMWorker):
    """A worker whose two tools run the handlers the test gives them."""

    def __init__(self, name: str):
        super().__init__(name, llm=_RecordingLLM())
        self.handlers: dict[str, ToolHandler] = {}

    @property
    def appended(self) -> list[LLMMessagesAppendFrame]:
        return self.llm.appended  # type: ignore[attr-defined]

    @tool
    async def first(self, params: FunctionCallParams):
        """Run the first handler."""
        await self.handlers["first"](params)

    @tool
    async def second(self, params: FunctionCallParams):
        """Run the second handler."""
        await self.handlers["second"](params)


def _make_frame(content: str, run_llm: bool = True) -> LLMMessagesAppendFrame:
    return LLMMessagesAppendFrame(messages=[{"role": "user", "content": content}], run_llm=run_llm)


async def _call(worker: _ToolWorker, name: str, tool_call_id: str = "call_1"):
    """Have the worker's LLM call one of its tools, as a model response would."""
    await worker.llm.run_function_calls(
        [
            FunctionCallFromLLM(
                context=LLMContext(),
                tool_call_id=tool_call_id,
                function_name=name,
                arguments={},
            )
        ]
    )


async def _until(condition: Callable[[], bool], timeout: float = 5.0):
    """Wait for a condition to hold."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


async def _run(*workers: _ToolWorker, body: Callable[[], Awaitable[None]]):
    """Run the workers under a runner and ``body`` once their pipelines have started."""
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(*workers)
    started = [asyncio.Event() for _ in workers]
    for worker, event in zip(workers, started):
        worker.add_event_handler("on_pipeline_started", lambda *_, event=event: event.set())

    async def run_body():
        try:
            for event in started:
                await event.wait()
            await body()
        finally:
            # A failed assertion can leave a tool blocked on its gate.
            for worker in workers:
                await worker.llm.cancel_function_calls(reason="test over")
            await runner.cancel()

    await asyncio.wait_for(asyncio.gather(runner.run(), run_body()), timeout=15)


class TestToolCallTracking(unittest.IsolatedAsyncioTestCase):
    async def test_tool_call_active_initially_false(self):
        worker = _ToolWorker("worker")
        self.assertFalse(worker.tool_call_active)

    async def test_tool_call_active_during_execution(self):
        """tool_call_active is True while a tool is running."""
        worker = _ToolWorker("worker")
        observed = []
        done = asyncio.Event()

        async def observing(params):
            observed.append(worker.tool_call_active)
            done.set()

        worker.handlers["first"] = observing

        async def body():
            await _call(worker, "first")
            await done.wait()
            await _until(lambda: not worker.tool_call_active)

        await _run(worker, body=body)

        self.assertEqual(observed, [True])
        self.assertFalse(worker.tool_call_active)

    async def test_queue_frame_delivers_immediately_when_idle(self):
        """queue_frame delivers immediately when no tools are in-flight."""
        worker = _ToolWorker("worker")
        frame = _make_frame("hello")

        async def body():
            await worker.queue_frame(frame)
            await worker.flush_pipeline()

        await _run(worker, body=body)

        self.assertEqual(worker.appended, [frame])

    async def test_queue_frame_defers_a_frame_the_tool_queued(self):
        """A frame queued from inside a tool handler is held until the tool finishes."""
        worker = _ToolWorker("worker")
        frame = _make_frame("deferred")
        queued = asyncio.Event()
        gate = asyncio.Event()

        async def queueing(params):
            await worker.queue_frame(frame)
            queued.set()
            await gate.wait()

        worker.handlers["first"] = queueing

        async def body():
            await _call(worker, "first")
            await queued.wait()
            await worker.flush_pipeline()
            self.assertEqual(worker.appended, [])

            gate.set()
            await _until(lambda: worker.appended == [frame])

        await _run(worker, body=body)

    async def test_a_tool_does_not_defer_on_another_worker(self):
        """Only the worker running the tool holds what its handler queues.

        A handler can reach another worker, and that worker would never
        release a frame it held, since it has no tool of its own to finish.
        """
        worker = _ToolWorker("worker")
        other = _ToolWorker("other")
        frame = _make_frame("for the other worker")
        queued = asyncio.Event()
        gate = asyncio.Event()

        async def reaching(params):
            await other.queue_frame(frame)
            queued.set()
            await gate.wait()

        worker.handlers["first"] = reaching

        async def body():
            await _call(worker, "first")
            await queued.wait()
            await other.flush_pipeline()
            self.assertEqual(other.appended, [frame])
            gate.set()

        await _run(worker, other, body=body)

    async def test_queue_frame_does_not_defer_traffic_from_elsewhere(self):
        """A tool running does not hold back frames from other sources.

        Bus traffic and the worker's own lifecycle frames arrive on other
        tasks, outside the handler's context, and must not be caught by a
        tool that happens to be running.
        """
        worker = _ToolWorker("worker")
        running = asyncio.Event()
        gate = asyncio.Event()

        async def blocking(params):
            running.set()
            await gate.wait()

        worker.handlers["first"] = blocking
        frame = _make_frame("from elsewhere")

        async def body():
            await _call(worker, "first")
            await running.wait()
            self.assertTrue(worker.tool_call_active)

            await worker.queue_frame(frame)
            await worker.flush_pipeline()
            self.assertEqual(worker.appended, [frame])
            gate.set()

        await _run(worker, body=body)

    async def test_concurrent_tools_flush_only_when_all_done(self):
        """With two parallel tools, flush happens only when the last one completes."""
        worker = _ToolWorker("worker")
        frame = _make_frame("queued")
        running_a = asyncio.Event()
        running_b = asyncio.Event()
        gate_a = asyncio.Event()
        gate_b = asyncio.Event()

        async def tool_a(params):
            await worker.queue_frame(frame)
            running_a.set()
            await gate_a.wait()

        async def tool_b(params):
            running_b.set()
            await gate_b.wait()

        worker.handlers["first"] = tool_a
        worker.handlers["second"] = tool_b

        async def body():
            await _call(worker, "first", "call_a")
            await _call(worker, "second", "call_b")
            await running_a.wait()
            await running_b.wait()

            # The first tool finishes, and the frame stays held for the second.
            gate_a.set()
            await _until(lambda: len(worker.llm.running_function_calls()) == 1)
            await worker.flush_pipeline()
            self.assertTrue(worker.tool_call_active)
            self.assertEqual(worker.appended, [])

            gate_b.set()
            await _until(lambda: worker.appended == [frame])
            self.assertFalse(worker.tool_call_active)

        await _run(worker, body=body)

    async def test_queue_frame_preserves_frame_attributes(self):
        """Frame attributes like run_llm are preserved through defer and flush."""
        worker = _ToolWorker("worker")
        frame = _make_frame("no inference", run_llm=False)

        async def queueing(params):
            await worker.queue_frame(frame)

        worker.handlers["first"] = queueing

        async def body():
            await _call(worker, "first")
            await _until(lambda: len(worker.appended) == 1)

        await _run(worker, body=body)

        self.assertIs(worker.appended[0], frame)
        self.assertFalse(worker.appended[0].run_llm)

    async def test_multiple_deferred_frames_flush_in_order(self):
        """Multiple deferred frames are delivered in FIFO order."""
        worker = _ToolWorker("worker")
        frame_a = _make_frame("first", run_llm=False)
        frame_b = _make_frame("second", run_llm=True)
        gate = asyncio.Event()

        async def queueing(params):
            await worker.queue_frame(frame_a)
            await worker.queue_frame(frame_b)
            await gate.wait()

        worker.handlers["first"] = queueing

        async def body():
            await _call(worker, "first")
            gate.set()
            await _until(lambda: len(worker.appended) == 2)

        await _run(worker, body=body)

        self.assertEqual(worker.appended, [frame_a, frame_b])

    async def test_tool_error_still_decrements_and_flushes(self):
        """If a tool raises, the tool is no longer active and its held frames flush."""
        worker = _ToolWorker("worker")
        frame = _make_frame("recover")

        async def failing(params):
            await worker.queue_frame(frame)
            raise ValueError("boom")

        worker.handlers["first"] = failing

        async def body():
            await _call(worker, "first")
            await _until(lambda: worker.appended == [frame])

        await _run(worker, body=body)

        self.assertFalse(worker.tool_call_active)


def _pipeline_worker_arguments(build: Callable[[], PipelineWorker]) -> dict:
    """The keyword arguments a worker passes to the PipelineWorker constructor."""
    with patch.object(
        PipelineWorker, "__init__", autospec=True, side_effect=PipelineWorker.__init__
    ) as init:
        build()
    return init.call_args.kwargs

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
    def test_defaults(self):
        arguments = _pipeline_worker_arguments(lambda: LLMWorker("worker", llm=_RecordingLLM()))
        self.assertIsNone(arguments["idle_timeout_secs"])
        params = arguments["params"]
        self.assertTrue(params.enable_metrics)
        self.assertTrue(params.enable_usage_metrics)

    def test_forwards_pipeline_worker_arguments(self):
        arguments = _pipeline_worker_arguments(
            lambda: LLMWorker(
                "worker",
                llm=_RecordingLLM(),
                conversation_id="conversation-1",
                additional_span_attributes={"tenant": "acme"},
            )
        )
        self.assertEqual(arguments["conversation_id"], "conversation-1")
        self.assertEqual(arguments["additional_span_attributes"], {"tenant": "acme"})

    def test_caller_params_and_idle_timeout_replace_defaults(self):
        params = PipelineParams(enable_metrics=False)
        worker = LLMWorker("worker", llm=_RecordingLLM(), params=params, idle_timeout_secs=30)
        self.assertIs(worker.params, params)
        arguments = _pipeline_worker_arguments(
            lambda: LLMWorker("worker", llm=_RecordingLLM(), params=params, idle_timeout_secs=30)
        )
        self.assertEqual(arguments["idle_timeout_secs"], 30)

    def test_context_worker_forwards_pipeline_worker_arguments(self):
        arguments = _pipeline_worker_arguments(
            lambda: LLMContextWorker(
                "worker",
                llm=_RecordingLLM(),
                conversation_id="conversation-1",
                idle_timeout_secs=30,
            )
        )
        self.assertEqual(arguments["conversation_id"], "conversation-1")
        self.assertEqual(arguments["idle_timeout_secs"], 30)
        self.assertTrue(arguments["params"].enable_metrics)


if __name__ == "__main__":
    unittest.main()
