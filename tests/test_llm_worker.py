#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from collections.abc import Awaitable, Callable
from unittest.mock import patch

from pipecat.frames.frames import Frame, LLMMessagesAppendFrame, PipelineFlushFrame
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.workers.llm import LLMContextWorker, LLMWorker, LLMWorkerActivationArgs, tool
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

    async def test_end_delivers_the_frames_the_tool_queued(self):
        """Frames a tool queued before and after calling end() arrive before the session ends."""
        worker = _ToolWorker("worker")
        frame_a = _make_frame("before", run_llm=False)
        frame_b = _make_frame("after", run_llm=False)

        async def ending(params):
            await worker.queue_frame(frame_a)
            await worker.end()
            await worker.queue_frame(frame_b)

        worker.handlers["first"] = ending

        async def body():
            await _call(worker, "first")
            await worker.wait()

        await _run(worker, body=body)

        self.assertEqual(worker.appended, [frame_a, frame_b])

    async def test_end_keeps_frames_held_until_the_last_tool_finishes(self):
        """A tool calling end() releases nothing early, neither its own frames nor another tool's."""
        worker = _ToolWorker("worker")
        frame_a = _make_frame("from the tool that ends", run_llm=False)
        frame_b = _make_frame("from the other tool", run_llm=False)
        ended = asyncio.Event()
        queued = asyncio.Event()
        gate = asyncio.Event()

        async def ending(params):
            await worker.end()
            await worker.queue_frame(frame_a)
            ended.set()

        async def queueing(params):
            await ended.wait()
            await worker.queue_frame(frame_b)
            queued.set()
            await gate.wait()

        worker.handlers["first"] = queueing
        worker.handlers["second"] = ending

        async def body():
            await _call(worker, "first", "call_1")
            await _until(lambda: worker.tool_call_active)
            await _call(worker, "second", "call_2")
            await queued.wait()
            await worker.flush_pipeline()
            self.assertEqual(worker.appended, [])

            gate.set()
            await worker.wait()

        await _run(worker, body=body)

        self.assertEqual(worker.appended, [frame_a, frame_b])

    async def test_end_delivers_the_frames_of_a_tool_called_during_the_flush(self):
        """A tool called while held frames are flushed delivers its own after them.

        The session ends while that tool is still running, so its frames can't
        wait for it to finish.
        """
        frame_a = _make_frame("held", run_llm=False)
        frame_b = _make_frame("queued during the flush", run_llm=False)
        queued = asyncio.Event()

        class _CallingWorker(_ToolWorker):
            async def process_deferred_tool_frames(self, frames):
                if not queued.is_set():
                    await _call(self, "second", "call_2")
                    await queued.wait()
                return frames

        worker = _CallingWorker("worker")

        async def ending(params):
            await worker.queue_frame(frame_a)
            await worker.end()

        async def lingering(params):
            await worker.queue_frame(frame_b)
            queued.set()
            await asyncio.Event().wait()

        worker.handlers["first"] = ending
        worker.handlers["second"] = lingering

        async def body():
            await _call(worker, "first", "call_1")
            await worker.wait()

        await _run(worker, body=body)

        self.assertEqual(worker.appended, [frame_a, frame_b])

    async def test_cancelled_end_leaves_another_end_under_way(self):
        """A tool's end() being cancelled does not undo the one the application called.

        The session still ends, so a tool called meanwhile does not hold frames.
        """
        worker = _ToolWorker("worker")
        frame = _make_frame("queued during the ending", run_llm=False)
        asked = asyncio.Event()
        queued = asyncio.Event()

        async def ending(params):
            await worker.end()
            asked.set()

        async def lingering(params):
            await worker.queue_frame(frame)
            queued.set()
            await asyncio.Event().wait()

        async def keep_draining(_, frame):
            if isinstance(frame, PipelineFlushFrame):
                await queued.wait()

        worker.handlers["first"] = ending
        worker.handlers["second"] = lingering
        worker.llm.add_event_handler("on_before_process_frame", keep_draining)

        async def body():
            await _call(worker, "first", "call_1")
            await asked.wait()
            application_end = asyncio.create_task(worker.end())
            await asyncio.sleep(0)
            self.assertTrue(await worker.llm.cancel_function_calls(reason="interrupted"))

            await _call(worker, "second", "call_2")
            await application_end
            await worker.wait()

        await _run(worker, body=body)

        self.assertEqual(worker.appended, [frame])

    async def test_session_goes_on_after_a_cancelled_end(self):
        """After an end() is cancelled the session goes on, and a later tool's frames are held."""
        worker = _ToolWorker("worker")
        frame = _make_frame("from the later tool", run_llm=False)
        asked = asyncio.Event()
        queued = asyncio.Event()
        gate = asyncio.Event()

        async def ending(params):
            await worker.end()
            asked.set()

        async def queueing_and_ending(params):
            await worker.queue_frame(_make_frame("held"))
            await ending(params)

        async def queueing(params):
            await worker.queue_frame(frame)
            queued.set()
            await gate.wait()

        worker.handlers["second"] = queueing

        async def body():
            # The first call is cancelled while the pipeline drains, and the
            # second one while its frame is flushed.
            for handler in (ending, queueing_and_ending):
                worker.handlers["first"] = handler
                await _call(worker, "first")
                await asked.wait()
                asked.clear()
                self.assertTrue(await worker.llm.cancel_function_calls(reason="interrupted"))

            await _call(worker, "second")
            await queued.wait()
            await worker.flush_pipeline()
            self.assertEqual(worker.appended, [])

            gate.set()
            await _until(lambda: worker.appended == [frame])
            await worker.flush_pipeline()
            self.assertFalse(worker.has_finished())

        await _run(worker, body=body)

    async def test_cancelled_tool_leaves_no_handover_behind(self):
        """A handover asked for by a cancelled tool does not run once a later tool finishes."""
        worker = _ToolWorker("worker")
        other = _ToolWorker("other")
        asked = asyncio.Event()

        def activation(content: str) -> LLMWorkerActivationArgs:
            return LLMWorkerActivationArgs(messages=[{"role": "developer", "content": content}])

        async def handing_over(params):
            await worker.queue_frame(_make_frame("held"))
            await worker.activate_worker("other", args=activation("from the cancelled tool"))
            asked.set()

        async def finishing(params):
            await params.result_callback("done")

        worker.handlers["first"] = handing_over
        worker.handlers["second"] = finishing

        async def body():
            await _call(worker, "first", "call_1")
            await asked.wait()
            cancelled = await worker.llm.cancel_function_calls(reason="interrupted")
            self.assertEqual([call.tool_call_id for call in cancelled], ["call_1"])

            await _call(worker, "second", "call_2")
            await _until(lambda: not worker.llm.running_function_calls())

            # Activations arrive in order, so one left behind would come first.
            await worker.activate_worker("other", args=activation("from the application"))
            await _until(lambda: len(other.appended) > 0)

        await _run(worker, other, body=body)

        self.assertEqual(
            [frame.messages[0]["content"] for frame in other.appended], ["from the application"]
        )


def _pipeline_worker_arguments(build: Callable[[], PipelineWorker]) -> dict:
    """The keyword arguments a worker passes to the PipelineWorker constructor."""
    with patch.object(
        PipelineWorker, "__init__", autospec=True, side_effect=PipelineWorker.__init__
    ) as init:
        build()
    return init.call_args.kwargs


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
