#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import io
import time
import unittest
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    HeartbeatFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    PipelineFlushFrame,
    StartFrame,
    StopFrame,
    TextFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.pipeline.sync_parallel_pipeline import SyncParallelPipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, WorkerParams
from pipecat.processors.filters.frame_filter import FrameFilter
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessor,
    FrameProcessorSetup,
)
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import HeartbeatsObserver, run_test
from pipecat.utils.asyncio.task_manager import TaskManager


class TestPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_pipeline_single(self):
        pipeline = Pipeline([IdentityFilter()])

        frames_to_send = [TextFrame(text="Hello from Pipecat!")]
        expected_down_frames = [TextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_pipeline_multiple(self):
        identity1 = IdentityFilter()
        identity2 = IdentityFilter()
        identity3 = IdentityFilter()

        pipeline = Pipeline([identity1, identity2, identity3])

        frames_to_send = [TextFrame(text="Hello from Pipecat!")]
        expected_down_frames = [TextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_pipeline_start_metadata(self):
        pipeline = Pipeline([IdentityFilter()])

        frames_to_send = []
        expected_down_frames = [StartFrame]
        (received_down, _) = await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            ignore_start=False,
            pipeline_params=PipelineParams(enable_metrics=False, start_metadata={"foo": "bar"}),
        )
        assert "foo" in received_down[-1].metadata

    async def test_start_frame_still_carries_the_deprecated_configuration(self):
        """The deprecated StartFrame fields carry the pipeline's configuration.

        Processors read it from FrameProcessorSetup, but one that still reads a
        StartFrame field gets the configured value, warned about rather than
        quietly replaced by the field's default, until the fields are removed.
        """
        pipeline = Pipeline([IdentityFilter()])

        (received_down, _) = await run_test(
            pipeline,
            frames_to_send=[],
            expected_down_frames=[StartFrame],
            ignore_start=False,
            pipeline_params=PipelineParams(
                audio_in_sample_rate=8000,
                audio_out_sample_rate=48000,
                enable_metrics=True,
                enable_usage_metrics=True,
                report_only_initial_ttfb=True,
                send_initial_empty_metrics=False,
            ),
        )

        start_frame = received_down[-1]
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(start_frame.audio_in_sample_rate, 8000)
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(start_frame.audio_out_sample_rate, 48000)
        with self.assertWarns(DeprecationWarning):
            self.assertTrue(start_frame.enable_metrics)
        with self.assertWarns(DeprecationWarning):
            self.assertTrue(start_frame.enable_usage_metrics)
        with self.assertWarns(DeprecationWarning):
            self.assertTrue(start_frame.report_only_initial_ttfb)

    async def test_pipeline_setup_failures_are_reported(self):
        """A processor that fails to set up reports it as an error frame.

        Services connect during setup, so a failure there is as worth reporting
        as one while handling a frame. Each failing processor reports its own,
        so one failure never hides another.
        """

        class FailingSetup(FrameProcessor):
            def __init__(self, reason: str):
                super().__init__()
                self._reason = reason

            async def setup(self, setup):
                await super().setup(setup)
                raise RuntimeError(self._reason)

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)

        errors = []

        class ErrorWatcher(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, ErrorFrame):
                    errors.append(frame.error)
                await self.push_frame(frame, direction)

        first = FailingSetup("first failed")
        second = FailingSetup("second failed")
        pipeline = Pipeline([ErrorWatcher(), first, second])
        worker = PipelineWorker(pipeline)

        await worker.queue_frame(EndFrame())
        await worker.run(WorkerParams(task_manager=TaskManager()))

        self.assertEqual(len(errors), 2, f"expected both setup failures, got {errors}")
        self.assertTrue(any("first failed" in e for e in errors))
        self.assertTrue(any("second failed" in e for e in errors))

        # Setting up is not attempted again, so a processor that failed it can
        # no longer do its job and a switcher can move off it.
        self.assertFalse(first.is_usable)
        self.assertFalse(second.is_usable)


class TestParallelPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_single(self):
        pipeline = ParallelPipeline([IdentityFilter()])

        frames_to_send = [TextFrame(text="Hello from Pipecat!")]
        expected_down_frames = [TextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_parallel_multiple(self):
        """Should only passthrough one instance of TextFrame."""
        pipeline = ParallelPipeline([IdentityFilter()], [IdentityFilter()])

        frames_to_send = [TextFrame(text="Hello from Pipecat!")]
        expected_down_frames = [TextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
        )

    async def test_parallel_forgets_frames_once_they_are_gone(self):
        pipeline = ParallelPipeline([IdentityFilter()], [IdentityFilter()])

        frames_to_send = [
            InputAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)
            for _ in range(10)
        ]
        sent = [weakref.ref(frame) for frame in frames_to_send]
        await run_test(pipeline, frames_to_send=frames_to_send)
        del frames_to_send

        self.assertEqual([ref() for ref in sent], [None] * len(sent))

    async def test_parallel_internal_frames_buffered_during_start(self):
        """Frames pushed by internal processors during StartFrame processing
        should be buffered and only released after StartFrame synchronization
        completes."""

        class EmitOnStartProcessor(FrameProcessor):
            """Pushes a TextFrame when it receives a StartFrame."""

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    await self.push_frame(TextFrame(text="from start"))

        pipeline = ParallelPipeline([EmitOnStartProcessor()], [IdentityFilter()])

        frames_to_send = [TextFrame(text="Hello!")]

        # StartFrame should come first, then the TextFrame emitted during
        # StartFrame processing, then the regular TextFrame.
        expected_down_frames = [StartFrame, TextFrame, TextFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            ignore_start=False,
        )

    async def test_parallel_internal_lifecycle_frame_does_not_corrupt_synchronization(self):
        """A lifecycle frame (e.g. EndFrame) pushed internally by a branch
        processor should not be mistaken for the real, externally-arriving
        lifecycle frame's synchronization completing. Otherwise it can
        escape downstream before that real frame does, violating pipeline
        lifecycle ordering (e.g. an EndFrame arriving before the StartFrame
        it was supposed to follow).

        Regression test for https://github.com/pipecat-ai/pipecat/issues/4834.
        """

        class EmitEndFrameOnStartProcessor(FrameProcessor):
            """Pushes its own internal EndFrame right after handling StartFrame."""

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    await self.push_frame(EndFrame())

        class DelayedStartIdentityFilter(FrameProcessor):
            """Delays handling StartFrame so the other branch's internally-
            pushed EndFrame reaches the parallel pipeline well before this
            branch's StartFrame completes synchronization."""

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    await asyncio.sleep(0.05)
                await self.push_frame(frame, direction)

        pipeline = ParallelPipeline(
            [EmitEndFrameOnStartProcessor()],
            [DelayedStartIdentityFilter()],
        )

        frames_to_send = [TextFrame(text="Hello!"), EndFrame()]

        # The real StartFrame must always be pushed downstream before the
        # internally-pushed EndFrame, regardless of the delay on the other
        # branch. The final EndFrame is the one we sent above.
        expected_down_frames = [StartFrame, EndFrame, TextFrame, EndFrame]
        await run_test(
            pipeline,
            frames_to_send=frames_to_send,
            expected_down_frames=expected_down_frames,
            ignore_start=False,
            send_end_frame=False,
        )


FLUSH_LEGS = [
    (FrameDirection.DOWNSTREAM, False),
    (FrameDirection.UPSTREAM, False),
    (FrameDirection.DOWNSTREAM, True),
]


class FlushRecorder(FrameProcessor):
    """Records the legs of each flush that pass through it."""

    def __init__(self):
        super().__init__()
        self.legs: dict[int, list[tuple[FrameDirection, bool]]] = {}

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, PipelineFlushFrame):
            self.legs.setdefault(frame.flush_id, []).append((direction, frame.returning))
        await self.push_frame(frame, direction)


class TestPipelineFlush(unittest.IsolatedAsyncioTestCase):
    async def _run(self, worker: PipelineWorker, action: Callable[[], Awaitable[None]]):
        """Run the worker, call the action once its pipeline has started, then end it."""
        started = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            started.set()

        async def drive():
            await started.wait()
            await action()
            await worker.queue_frame(EndFrame())

        await asyncio.wait_for(
            asyncio.gather(worker.run(WorkerParams(task_manager=TaskManager())), drive()),
            timeout=10.0,
        )

    async def _flush(self, processor: FrameProcessor, flushes: int = 1) -> list[bool]:
        worker = PipelineWorker(Pipeline([processor]))
        results = []

        async def flush():
            flushing = (worker.flush_pipeline(timeout=1.0) for _ in range(flushes))
            results.extend(await asyncio.gather(*flushing))

        await self._run(worker, flush)
        return results

    async def test_flush_through_parallel_pipeline(self):
        """Every branch sees every leg of each flush."""
        branches = [FlushRecorder(), FlushRecorder()]

        results = await self._flush(ParallelPipeline(*[[b] for b in branches]), flushes=2)

        self.assertEqual(results, [True, True])
        for branch in branches:
            self.assertEqual(list(branch.legs.values()), [FLUSH_LEGS, FLUSH_LEGS])

    async def test_flush_through_nested_service_switchers(self):
        """Only the active service sees the flush."""
        active, inactive, outer = FlushRecorder(), FlushRecorder(), FlushRecorder()
        switcher = ServiceSwitcher(services=[ServiceSwitcher(services=[active, inactive]), outer])

        results = await self._flush(switcher)

        self.assertEqual(results, [True])
        self.assertEqual(list(active.legs.values()), [FLUSH_LEGS])
        self.assertEqual(inactive.legs, {})
        self.assertEqual(outer.legs, {})

    async def test_flush_with_probe_reports_it_flushed(self):
        """A flush started with the caller's probe settles under its flush id."""
        worker = PipelineWorker(Pipeline([IdentityFilter()]))
        probe = PipelineFlushFrame()
        flushed_ids = []
        results = []

        @worker.event_handler("on_pipeline_flushed")
        async def on_pipeline_flushed(worker, frame):
            flushed_ids.append(frame.flush_id)

        async def flush():
            results.append(await worker.flush_pipeline(probe=probe, timeout=1.0))

        await self._run(worker, flush)

        self.assertEqual(results, [True])
        self.assertEqual(flushed_ids, [probe.flush_id])

    async def test_flush_with_positional_timeout_warns(self):
        """A positional timeout still flushes, with a deprecation warning."""
        worker = PipelineWorker(Pipeline([IdentityFilter()]))
        results = []

        async def flush():
            with self.assertWarns(DeprecationWarning):
                results.append(await worker.flush_pipeline(1.0))

        await self._run(worker, flush)

        self.assertEqual(results, [True])


class TestPipelineWorker(unittest.IsolatedAsyncioTestCase):
    async def test_task_single(self):
        pipeline = Pipeline([IdentityFilter()])
        worker = PipelineWorker(pipeline)

        await worker.queue_frame(TextFrame(text="Hello!"))
        await worker.queue_frames([TextFrame(text="Bye!"), EndFrame()])
        await worker.run(WorkerParams(task_manager=TaskManager()))
        assert worker.has_finished()

    async def test_task_observers(self):
        frame_received = False

        class CustomObserver(BaseObserver):
            async def on_push_frame(self, data: FramePushed):
                nonlocal frame_received

                if isinstance(data.frame, TextFrame):
                    frame_received = True

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(pipeline, observers=[CustomObserver()])

        await worker.queue_frames([TextFrame(text="Hello Downstream!"), EndFrame()])
        await worker.run(WorkerParams(task_manager=TaskManager()))
        assert frame_received

    async def test_task_add_observer(self):
        frame_received = False
        frame_count_1 = 0
        frame_count_2 = 0

        class CustomObserver(BaseObserver):
            async def on_push_frame(self, data: FramePushed):
                nonlocal frame_received

                if isinstance(data.frame, TextFrame):
                    frame_received = True

        class CustomAddObserver1(BaseObserver):
            async def on_push_frame(self, data: FramePushed):
                nonlocal frame_count_1

                if isinstance(data.source, IdentityFilter) and isinstance(data.frame, TextFrame):
                    frame_count_1 += 1

        class CustomAddObserver2(BaseObserver):
            async def on_push_frame(self, data: FramePushed):
                nonlocal frame_count_2

                if isinstance(data.source, IdentityFilter) and isinstance(data.frame, TextFrame):
                    frame_count_2 += 1

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(pipeline, observers=[CustomObserver()])

        # Add a new observer right away, before doing anything else with the worker.
        observer1 = CustomAddObserver1()
        worker.add_observer(observer1)

        async def delayed_add_observer():
            observer2 = CustomAddObserver2()
            # Wait after the pipeline is started and add another observer.
            await asyncio.sleep(0.1)
            worker.add_observer(observer2)
            # Push a TextFrame and wait for the observer to pick it up.
            await worker.queue_frame(TextFrame(text="Hello Downstream!"))
            await asyncio.sleep(0.1)
            # Remove both observers.
            await worker.remove_observer(observer1)
            await worker.remove_observer(observer2)
            # Push another TextFrame. This time the counter should not
            # increments since we have removed the observer.
            await worker.queue_frame(TextFrame(text="Hello Downstream!"))
            await asyncio.sleep(0.1)
            # Finally end the pipeline.
            await worker.queue_frame(EndFrame())

        await asyncio.gather(
            worker.run(WorkerParams(task_manager=TaskManager())), delayed_add_observer()
        )

        assert frame_received
        assert frame_count_1 == 1
        assert frame_count_2 == 1

    async def test_task_observer_can_remove_itself(self):
        frame_count = 0
        proxy_task: asyncio.Task | None = None
        removed = asyncio.Event()

        class SelfRemovingObserver(BaseObserver):
            async def on_push_frame(self, data: FramePushed):
                nonlocal frame_count, proxy_task

                if isinstance(data.source, IdentityFilter) and isinstance(data.frame, TextFrame):
                    frame_count += 1
                    proxy_task = asyncio.current_task()
                    await worker.remove_observer(self)
                    removed.set()

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(pipeline)
        worker.add_observer(SelfRemovingObserver())

        async def push_frames():
            await worker.queue_frame(TextFrame(text="First frame"))
            await asyncio.wait_for(removed.wait(), timeout=1.0)
            await worker.queue_frames([TextFrame(text="Second frame"), EndFrame()])

        await asyncio.gather(worker.run(WorkerParams(task_manager=TaskManager())), push_frames())

        assert frame_count == 1
        # The observer was running on its own proxy task, which must still end.
        assert proxy_task is not None and proxy_task.done()

    async def test_task_started_ended_event_handler(self):
        start_received = False
        end_received = False

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(pipeline)

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame: StartFrame):
            nonlocal start_received
            start_received = True

        @worker.event_handler("on_pipeline_finished")
        async def on_pipeline_finished(worker, frame: Frame):
            nonlocal end_received
            end_received = isinstance(frame, EndFrame)

        await worker.queue_frame(EndFrame())
        await worker.run(WorkerParams(task_manager=TaskManager()))

        assert start_received
        assert end_received

    async def test_task_stopped_event_handler(self):
        stop_received = False

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(pipeline)

        @worker.event_handler("on_pipeline_finished")
        async def on_pipeline_finished(worker, frame: Frame):
            nonlocal stop_received
            stop_received = isinstance(frame, StopFrame)

        await worker.queue_frame(StopFrame())
        await worker.run(WorkerParams(task_manager=TaskManager()))

        assert stop_received

    async def test_task_frame_reached_event_handlers(self):
        upstream_received = False
        downstream_received = False

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False)
        worker.set_reached_upstream_filter((TextFrame,))
        worker.set_reached_downstream_filter((TextFrame,))

        @worker.event_handler("on_frame_reached_upstream")
        async def on_frame_reached_upstream(worker, frame):
            nonlocal upstream_received
            if isinstance(frame, TextFrame) and frame.text == "Hello Upstream!":
                upstream_received = True

        @worker.event_handler("on_frame_reached_downstream")
        async def on_frame_reached_downstream(worker, frame):
            nonlocal downstream_received
            if isinstance(frame, TextFrame) and frame.text == "Hello Downstream!":
                downstream_received = True
                await identity.push_frame(
                    TextFrame(text="Hello Upstream!"), FrameDirection.UPSTREAM
                )

        await worker.queue_frame(TextFrame(text="Hello Downstream!"))

        try:
            await asyncio.wait_for(
                worker.run(WorkerParams(task_manager=TaskManager())),
                timeout=1.0,
            )
        except TimeoutError:
            pass

        assert upstream_received
        assert downstream_received

    async def test_task_queue_frame_upstream(self):
        upstream_received = False

        pipeline = Pipeline([IdentityFilter()])
        worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False)
        worker.set_reached_upstream_filter((TextFrame,))

        @worker.event_handler("on_frame_reached_upstream")
        async def on_frame_reached_upstream(worker, frame):
            nonlocal upstream_received
            if isinstance(frame, TextFrame) and frame.text == "Hello Upstream!":
                upstream_received = True

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            await worker.queue_frame(TextFrame(text="Hello Upstream!"), FrameDirection.UPSTREAM)

        try:
            await asyncio.wait_for(
                worker.run(WorkerParams(task_manager=TaskManager())),
                timeout=1.0,
            )
        except TimeoutError:
            pass

        assert upstream_received

    async def test_task_queue_frames_upstream(self):
        upstream_texts = []

        pipeline = Pipeline([IdentityFilter()])
        worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False)
        worker.set_reached_upstream_filter((TextFrame,))

        @worker.event_handler("on_frame_reached_upstream")
        async def on_frame_reached_upstream(worker, frame):
            if isinstance(frame, TextFrame):
                upstream_texts.append(frame.text)

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):
            await worker.queue_frames(
                [TextFrame(text="First"), TextFrame(text="Second")],
                FrameDirection.UPSTREAM,
            )

        try:
            await asyncio.wait_for(
                worker.run(WorkerParams(task_manager=TaskManager())),
                timeout=1.0,
            )
        except TimeoutError:
            pass

        assert "First" in upstream_texts
        assert "Second" in upstream_texts

    async def test_task_heartbeats(self):
        period_secs = 0.2
        expected_heartbeats = 5
        heartbeats_counter = 0
        received_expected = asyncio.Event()

        async def heartbeat_received(processor: FrameProcessor, heartbeat: HeartbeatFrame):
            nonlocal heartbeats_counter
            heartbeats_counter += 1
            if heartbeats_counter >= expected_heartbeats:
                received_expected.set()

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        heartbeats_observer = HeartbeatsObserver(
            target=identity, heartbeat_callback=heartbeat_received
        )
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                enable_heartbeats=True,
                heartbeats_period_secs=period_secs,
            ),
            observers=[heartbeats_observer],
            cancel_on_idle_timeout=False,
        )

        async def wait_for_heartbeats():
            # Wait until we've observed the expected number of heartbeats, then
            # stop the pipeline. We don't assert on the count observed within a
            # fixed wall-clock window: heartbeats are timer-driven, so the count
            # in any given window depends on event-loop scheduling precision and
            # is off-by-one under load (which made this test flaky in CI). The
            # generous timeout only guards against heartbeats never firing.
            try:
                await asyncio.wait_for(received_expected.wait(), timeout=5.0)
            except TimeoutError:
                pass
            await worker.queue_frame(EndFrame())

        await worker.queue_frame(TextFrame(text="Hello!"))

        start_time = time.time()
        await asyncio.gather(
            worker.run(WorkerParams(task_manager=TaskManager())),
            wait_for_heartbeats(),
        )
        elapsed = time.time() - start_time

        # We observed the expected number of heartbeats...
        assert heartbeats_counter >= expected_heartbeats
        # ...and they were paced by the configured period: each heartbeat waits a
        # full period, so N heartbeats span at least (N - 1) periods. asyncio.sleep
        # is a guaranteed lower bound, so this is robust to scheduling jitter while
        # still catching heartbeats that fire too fast.
        assert elapsed >= (expected_heartbeats - 1) * period_secs

    async def test_heartbeat_monitor_respects_custom_timeout(self):
        """Verify the heartbeat monitor uses heartbeats_monitor_secs from params."""

        class HeartbeatBlocker(FrameProcessor):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)
                if not isinstance(frame, HeartbeatFrame):
                    await self.push_frame(frame, direction)

        log_output = io.StringIO()
        handler_id = logger.add(log_output, level="WARNING", format="{message}")

        custom_monitor_secs = 0.3

        try:
            pipeline = Pipeline([HeartbeatBlocker()])
            worker = PipelineWorker(
                pipeline,
                params=PipelineParams(
                    enable_heartbeats=True,
                    heartbeats_period_secs=0.1,
                    heartbeats_monitor_secs=custom_monitor_secs,
                ),
                cancel_on_idle_timeout=False,
            )

            @worker.event_handler("on_heartbeat_timeout")
            async def on_heartbeat_timeout(worker: PipelineWorker):
                await worker.cancel()

            await worker.run(WorkerParams(task_manager=TaskManager()))

            log_text = log_output.getvalue()
            assert f"more than {custom_monitor_secs} seconds" in log_text
        finally:
            logger.remove(handler_id)

    async def test_idle_task(self):
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(pipeline, idle_timeout_secs=0.2)
        # This shouldn't freeze, so nothing to check really.
        await worker.run(WorkerParams(task_manager=TaskManager()))

    async def test_cancel_runner_on_idle_timeout_cancels_peers(self):
        """``cancel_runner_on_idle_timeout`` brings down the whole runner, not just the worker.

        Build a runner with a forever-running peer ``BaseWorker`` and a
        ``PipelineWorker`` set to time out quickly. Without the new flag the
        runner would hang on the peer; with it, the idle timeout sends a
        ``BusCancelMessage`` and the runner shuts everything down.
        """
        from pipecat.bus import BusCancelWorkerMessage
        from pipecat.workers.base_worker import BaseWorker
        from pipecat.workers.runner import WorkerRunner

        class PeerWorker(BaseWorker):
            """Bus-only worker that exits on cancel so the runner can finish."""

            cancelled = False

            async def _handle_worker_cancel(self, message: BusCancelWorkerMessage) -> None:
                await super()._handle_worker_cancel(message)
                self.cancelled = True
                self._finished_event.set()

        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        main_worker = PipelineWorker(
            pipeline,
            name="main",
            idle_timeout_secs=0.2,
            cancel_runner_on_idle_timeout=True,
        )
        peer = PeerWorker("peer")

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(peer, main_worker)

        await asyncio.wait_for(runner.run(), timeout=5.0)

        # Runner finishes only when both root workers stop. If
        # ``cancel_runner_on_idle_timeout`` worked, the peer received a
        # BusCancelWorkerMessage and exited; otherwise this test times out.
        self.assertTrue(peer.cancelled)

    async def test_cancel_on_idle_timeout_false_overrides_runner_flag(self):
        """``cancel_on_idle_timeout=False`` keeps the worker alive even with the runner flag on.

        Opting out of local cancellation also opts out of the runner-wide
        cancel — the worker keeps running past the idle timeout and the
        ``on_idle_timeout`` event handler is responsible for the response.
        """
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=0.2,
            cancel_on_idle_timeout=False,
            # Default-True; the gating by cancel_on_idle_timeout=False should win.
        )

        idle_fired = asyncio.Event()

        @worker.event_handler("on_idle_timeout")
        async def on_idle(worker):
            idle_fired.set()
            await worker.queue_frame(EndFrame())

        await asyncio.wait_for(
            worker.run(WorkerParams(task_manager=TaskManager())),
            timeout=2.0,
        )
        self.assertTrue(idle_fired.is_set())

    async def test_idle_timeout_skipped_while_handler_running(self):
        """``on_idle_timeout`` doesn't fire again until its running handler finishes."""
        pipeline = Pipeline([IdentityFilter()])
        worker = PipelineWorker(pipeline, idle_timeout_secs=0.05, cancel_on_idle_timeout=False)
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        second_started = asyncio.Event()
        calls = 0

        @worker.event_handler("on_idle_timeout")
        async def on_idle(worker):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                await release_first.wait()
            else:
                second_started.set()

        run = asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager())))
        try:
            await asyncio.wait_for(first_started.wait(), timeout=2.0)
            # Several idle periods pass while the first handler is running.
            await asyncio.sleep(0.2)
            self.assertEqual(calls, 1)

            release_first.set()
            await asyncio.wait_for(second_started.wait(), timeout=2.0)
        finally:
            release_first.set()
            await worker.queue_frame(EndFrame())
            await asyncio.wait_for(run, timeout=2.0)

    async def test_no_idle_task(self):
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=0.2,
            cancel_on_idle_timeout=False,
        )
        try:
            await asyncio.wait_for(
                worker.run(WorkerParams(task_manager=TaskManager())),
                timeout=0.3,
            )
        except TimeoutError:
            assert True
        else:
            raise AssertionError("worker.run() returned instead of running until cancelled")

    async def test_idle_task_heartbeats(self):
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                enable_heartbeats=True,
                heartbeats_period_secs=0.1,
            ),
            idle_timeout_secs=0.3,
        )
        await worker.run(WorkerParams(task_manager=TaskManager()))

    async def test_idle_task_event_handler_no_frames(self):
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=0.2,
            cancel_on_idle_timeout=False,
        )

        idle_timeout = False

        @worker.event_handler("on_idle_timeout")
        async def on_idle_timeout(worker: PipelineWorker):
            nonlocal idle_timeout
            idle_timeout = True
            await worker.cancel()

        await worker.run(WorkerParams(task_manager=TaskManager()))
        assert idle_timeout

    async def test_idle_task_event_handler_quiet_user(self):
        """Quiet user audio doesn't count as activity, and a timeout doesn't fire again at once."""
        idle_timeout_secs = 0.2
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=idle_timeout_secs,
            cancel_on_idle_timeout=False,
        )

        fired_at: list[float] = []
        finished = asyncio.Event()

        @worker.event_handler("on_idle_timeout")
        async def on_idle_timeout(worker: PipelineWorker):
            fired_at.append(time.monotonic())
            if len(fired_at) == 1:
                # Wrap up while user audio keeps coming in, as a bot saying
                # goodbye would, then end the pipeline.
                await asyncio.sleep(0.1)
                await worker.queue_frame(EndFrame())

        async def send_audio():
            while not finished.is_set():
                await worker.queue_frame(
                    InputAudioRawFrame(audio=b"\x00", sample_rate=16000, num_channels=1)
                )
                await asyncio.sleep(0.01)

        async def run():
            try:
                await worker.run(WorkerParams(task_manager=TaskManager()))
            finally:
                finished.set()

        await asyncio.wait_for(asyncio.gather(send_audio(), run()), timeout=5.0)

        # The audio never stopped, so the timeout fired while it was coming in.
        self.assertGreaterEqual(len(fired_at), 1)
        # A timeout waits a whole idle period before firing again, however long
        # the pipeline takes to end, instead of firing on the next frame.
        # The handler records the time a little after the timeout fires, so on a
        # busy machine a gap can measure slightly under the idle period.
        gaps = [later - earlier for earlier, later in zip(fired_at, fired_at[1:])]
        self.assertTrue(all(gap >= idle_timeout_secs / 2 for gap in gaps), gaps)

    async def test_idle_task_frames(self):
        idle_timeout_secs = 0.2
        sleep_time_secs = idle_timeout_secs / 2

        # Use the identify filter so the frames just reach the end of the pipeline.
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=idle_timeout_secs,
            idle_timeout_frames=(TextFrame,),
        )

        async def delayed_frames():
            """Sending multiple text frames.

            The total amount of elapsed time in this function should be greater
            than the worker idle timeout. If an idle timeout event is triggered it
            means we haven't detected that the TextFrames have been pushed.
            """
            await asyncio.sleep(sleep_time_secs)
            await worker.queue_frame(TextFrame("Hello Pipecat!"))
            await asyncio.sleep(sleep_time_secs)
            await worker.queue_frame(TextFrame("Hello Pipecat!"))
            await asyncio.sleep(sleep_time_secs)
            await worker.queue_frame(TextFrame("Hello Pipecat!"))

        start_time = time.time()

        tasks = [
            asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager()))),
            asyncio.create_task(delayed_frames()),
        ]

        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

        diff_time = time.time() - start_time

        self.assertGreater(diff_time, sleep_time_secs * 3)

        # Wait for the pending tasks to complete.
        await asyncio.gather(*pending)

    async def test_idle_task_external_user_activity(self):
        idle_timeout_secs = 0.4
        activity_period_secs = 0.1

        # A pipeline whose turns are detected by a provider instead of local VAD
        # pushes no UserSpeakingFrame, so the default idle timeout frames have to
        # pick up the turn and transcription frames it does push.
        identity = IdentityFilter()
        pipeline = Pipeline([identity])
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=idle_timeout_secs,
            cancel_on_idle_timeout=False,
        )

        started = asyncio.Event()
        idle_timeouts = 0
        idle_timeouts_during_turn = 0

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker: PipelineWorker, frame: StartFrame):
            started.set()

        @worker.event_handler("on_idle_timeout")
        async def on_idle_timeout(worker: PipelineWorker):
            nonlocal idle_timeouts
            idle_timeouts += 1

        async def external_user_turn():
            """Sending a single user turn that outlasts the idle timeout."""
            nonlocal idle_timeouts_during_turn

            # The idle monitor only watches frames the running pipeline pushes,
            # so nothing sent before this point counts as activity.
            await asyncio.wait_for(started.wait(), timeout=5)

            await worker.queue_frame(UserStartedSpeakingFrame())
            for _ in range(6):
                await asyncio.sleep(activity_period_secs)
                await worker.queue_frame(
                    InterimTranscriptionFrame(text="Hello Pipecat!", user_id="cat", timestamp="")
                )
            await worker.queue_frame(UserStoppedSpeakingFrame())
            idle_timeouts_during_turn = idle_timeouts

            # The timeout still fires once the user goes quiet.
            await asyncio.sleep(idle_timeout_secs * 2)
            await worker.queue_frame(EndFrame())

        await asyncio.gather(
            worker.run(WorkerParams(task_manager=TaskManager())), external_user_turn()
        )

        assert idle_timeouts_during_turn == 0
        assert idle_timeouts > 0

    async def test_idle_task_swallowed_frames(self):
        idle_timeout_secs = 0.2
        sleep_time_secs = idle_timeout_secs / 2

        # Block all frames (except system frames). Here, we are testing that
        # generated frames don't trigger an idle timeout (they don't need to
        # reach the end of the pipeline).
        filter = FrameFilter(types=())
        pipeline = Pipeline([filter])
        worker = PipelineWorker(
            pipeline,
            idle_timeout_secs=idle_timeout_secs,
            idle_timeout_frames=(TextFrame,),
        )

        start_time = time.time()

        async def delayed_frames():
            """Sending multiple text frames.

            The total amount of elapsed time in this function should be greater
            than the worker idle timeout. If an idle timeout event is triggered it
            means we haven't detected that the TextFrames have been pushed.
            """
            await asyncio.sleep(sleep_time_secs)
            await worker.queue_frame(TextFrame("Hello Pipecat!"))
            await asyncio.sleep(sleep_time_secs)
            await worker.queue_frame(TextFrame("Hello Pipecat!"))
            await asyncio.sleep(sleep_time_secs)
            await worker.queue_frame(TextFrame("Hello Pipecat!"))

        tasks = [
            asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager()))),
            asyncio.create_task(delayed_frames()),
        ]

        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

        diff_time = time.time() - start_time

        self.assertGreater(diff_time, sleep_time_secs * 3)

        # Wait for the pending tasks to complete.
        await asyncio.gather(*pending)

    async def test_task_cancel_timeout(self):
        class CancelFilter(FrameProcessor):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)

                if not isinstance(frame, CancelFrame):
                    await self.push_frame(frame, direction)

        pipeline = Pipeline([CancelFilter()])
        worker = PipelineWorker(pipeline, cancel_timeout_secs=0.2)

        timed_out = []
        finished = []

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker: PipelineWorker, frame: StartFrame):
            await worker.cancel()

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(worker: PipelineWorker, frame: Frame):
            timed_out.append(frame)

        @worker.event_handler("on_pipeline_finished")
        async def on_pipeline_finished(worker: PipelineWorker, frame: Frame):
            finished.append(frame)

        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=2.0)

        # The CancelFrame is swallowed, so the worker gives up waiting for it
        # but still reports the pipeline as finished.
        assert worker.has_finished()
        assert len(timed_out) == 1
        assert isinstance(timed_out[0], CancelFrame)
        assert len(finished) == 1
        assert isinstance(finished[0], CancelFrame)

    async def test_task_cancel_from_on_pipeline_started(self):
        # The StartFrame has reached the sink, so the pipeline has started:
        # cancelling must push a CancelFrame and report it as finished, however
        # soon the handler cancels.
        async def cancel_after(yields: int):
            received = []
            finished = []

            class Recorder(FrameProcessor):
                async def process_frame(self, frame: Frame, direction: FrameDirection):
                    await super().process_frame(frame, direction)
                    received.append(frame)
                    await self.push_frame(frame, direction)

            worker = PipelineWorker(Pipeline([Recorder()]), cancel_timeout_secs=1.0)

            @worker.event_handler("on_pipeline_started")
            async def on_pipeline_started(worker, frame):
                for _ in range(yields):
                    await asyncio.sleep(0)
                await worker.cancel()

            @worker.event_handler("on_pipeline_finished")
            async def on_pipeline_finished(worker, frame):
                finished.append(frame)

            await asyncio.wait_for(
                worker.run(WorkerParams(task_manager=TaskManager())), timeout=2.0
            )
            return worker, received, finished

        for yields in range(4):
            with self.subTest(yields=yields):
                worker, received, finished = await cancel_after(yields)

                assert worker.has_finished()
                assert any(isinstance(f, CancelFrame) for f in received)
                assert len(finished) == 1
                assert isinstance(finished[0], CancelFrame)

    async def test_task_cancel_before_start_reaches_sink(self):
        class StartBlocker(FrameProcessor):
            def __init__(self, *, start_received: asyncio.Event, **kwargs):
                super().__init__(**kwargs)
                self._start_received = start_received
                self._block = asyncio.Event()

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)

                if isinstance(frame, StartFrame):
                    self._start_received.set()
                    await self._block.wait()

                await self.push_frame(frame, direction)

        start_received = asyncio.Event()
        pipeline = Pipeline([StartBlocker(start_received=start_received)])
        worker = PipelineWorker(pipeline, cancel_timeout_secs=0.1)

        timed_out = []

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(_worker, frame):
            timed_out.append(frame)

        run_task = asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager())))
        await start_received.wait()
        await worker.cancel()
        await asyncio.wait_for(run_task, timeout=1.0)

        assert worker.has_finished()

        # The pipeline never started, so it is only cleaned up: no CancelFrame
        # is pushed, so nothing waits for one to time out.
        assert not timed_out

    async def test_task_start_frame_never_reaches_sink(self):
        class StartBlocker(FrameProcessor):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self._block = asyncio.Event()

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)

                if isinstance(frame, StartFrame):
                    await self._block.wait()

                await self.push_frame(frame, direction)

        pipeline = Pipeline([StartBlocker()])
        worker = PipelineWorker(pipeline, start_timeout_secs=0.1, cancel_timeout_secs=0.1)

        timed_out = []

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(_worker, frame):
            timed_out.append(frame)

        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=2.0)

        assert worker.has_finished()

        # Nothing else tells the application its pipeline never came up.
        assert len(timed_out) == 1
        assert isinstance(timed_out[0], StartFrame)

    async def test_task_setup_never_finishes(self):
        """Processors connect while they are set up, so one that never connects
        would otherwise leave run() waiting on it with nothing to time it out."""

        class SetupBlocker(FrameProcessor):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self._block = asyncio.Event()

            async def setup(self, setup: FrameProcessorSetup):
                await super().setup(setup)
                await self._block.wait()

        pipeline = Pipeline([SetupBlocker()])
        worker = PipelineWorker(pipeline, setup_timeout_secs=0.1, cancel_timeout_secs=0.1)

        timed_out = []

        @worker.event_handler("on_setup_timeout")
        async def on_setup_timeout(_worker):
            timed_out.append(True)

        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=2.0)

        assert worker.has_finished()

        # Nothing else tells the application its pipeline never came up.
        assert len(timed_out) == 1

    async def test_task_cancel_before_setup_never_finishes(self):
        """A cancel that arrives before processors are set up still stops a
        processor that never finishes setting up."""

        class SetupBlocker(IdentityFilter):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self._block = asyncio.Event()

            async def setup(self, setup: FrameProcessorSetup):
                await super().setup(setup)
                await self._block.wait()

        pipeline = Pipeline([SetupBlocker()])
        worker = PipelineWorker(pipeline, setup_timeout_secs=0.1)

        timed_out = []

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(_worker, frame):
            timed_out.append(frame)

        await worker.cancel()
        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=2.0)

        assert worker.has_finished()
        assert not timed_out

    async def test_task_cancel_from_setup(self):
        """A processor can cancel the worker from its own setup(), e.g. when
        it can't connect."""

        class SetupCanceller(IdentityFilter):
            async def setup(self, setup: FrameProcessorSetup):
                await super().setup(setup)
                await setup.pipeline_worker.cancel(reason="cannot connect")

        pipeline = Pipeline([IdentityFilter(), SetupCanceller()])
        worker = PipelineWorker(pipeline)

        timed_out = []

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(_worker, frame):
            timed_out.append(frame)

        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=2.0)

        assert worker.has_finished()
        assert not timed_out

    async def test_task_setup_timeout_still_cleans_the_rest_up(self):
        """Setting up is abandoned part-way, so processors are cleaned up from
        states they never finished reaching."""

        class SetupBlocker(FrameProcessor):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self._block = asyncio.Event()

            async def setup(self, setup: FrameProcessorSetup):
                await super().setup(setup)
                await self._block.wait()

        class CleanupFailer(FrameProcessor):
            async def cleanup(self):
                await super().cleanup()
                raise RuntimeError("cannot clean up")

        cleaned = []

        class CleanupRecorder(FrameProcessor):
            async def cleanup(self):
                await super().cleanup()
                cleaned.append(self.name)

        pipeline = Pipeline([CleanupFailer(), SetupBlocker(), CleanupRecorder()])
        worker = PipelineWorker(pipeline, setup_timeout_secs=0.1, cancel_timeout_secs=0.1)

        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=2.0)

        # The failing cleanup must not cost the others theirs.
        assert len(cleaned) == 1

    async def test_task_end_frame_blocked_by_paused_tts_service(self):
        """TTSService pauses its process queue while audio is in flight
        (pause_frame_processing=True) and is normally unpaused by a
        BotStoppedSpeakingFrame — a SystemFrame, so it bypasses the pause via
        the input task instead of queuing behind it — sent by the output
        transport once it confirms audio actually played.

        Here, a TTS context completes (isFinal) having produced zero
        TTSAudioRawFrames, so the transport's BotStoppedSpeakingFrame gate
        (`_tts_audio_received`) never opens and no resume signal arrives. This
        test has no transport, so no BotStoppedSpeakingFrame or
        BotStartedSpeakingFrame is ever sent, modeling that gap directly.

        The terminal EndFrame is a ControlFrame, so a pause left latched would
        queue it behind the pause and it would never reach the sink —
        _wait_for_pipeline_end's EndFrame branch has no timeout (unlike the
        CancelFrame branch), so PipelineWorker.run() would never return.
        """

        class TTSZeroAudioNoResume(TTSService):
            def __init__(self, **kwargs):
                super().__init__(
                    push_start_frame=True,
                    push_text_frames=False,
                    pause_frame_processing=True,
                    sample_rate=16000,
                    **kwargs,
                )

            def can_generate_metrics(self) -> bool:
                return False

            async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
                # Provider reports the context finished (isFinal) with no
                # audio — same as ElevenLabsTTSService against a
                # quota-exhausted key.
                await self.append_to_audio_context(
                    context_id, TTSStoppedFrame(context_id=context_id)
                )
                await self.remove_audio_context(context_id)
                if False:
                    yield

        pipeline = Pipeline([TTSZeroAudioNoResume()])
        worker = PipelineWorker(pipeline, cancel_timeout_secs=0.2)

        await worker.queue_frames(
            [
                LLMFullResponseStartFrame(),
                TextFrame(text="hi"),
                LLMFullResponseEndFrame(),
                EndFrame(),
            ]
        )

        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=1.0)

        assert worker.has_finished()

    async def test_task_error(self):
        class ErrorProcessor(FrameProcessor):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)

            async def process_frame(self, frame: Frame, direction: FrameDirection):
                await super().process_frame(frame, direction)

                if isinstance(frame, TextFrame):
                    await self.push_error(ErrorFrame("Boo!"))

                await self.push_frame(frame, direction)

        error_received = False

        pipeline = Pipeline([ErrorProcessor()])
        worker = PipelineWorker(pipeline)

        @worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker: PipelineWorker, frame: ErrorFrame):
            nonlocal error_received
            error_received = True
            await worker.cancel()

        await worker.queue_frame(TextFrame(text="Hello from Pipecat!"))

        try:
            await worker.run(WorkerParams(task_manager=TaskManager()))
        except asyncio.CancelledError:
            assert error_received

    async def test_heartbeat_timeout_event_handler(self):
        """on_heartbeat_timeout fires when heartbeat frames cannot reach the sink."""
        pipeline = Pipeline([FrameFilter(types=())])
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                enable_heartbeats=True,
                heartbeats_period_secs=0.05,
                heartbeats_monitor_secs=0.1,
            ),
        )

        heartbeat_timeout = False

        @worker.event_handler("on_heartbeat_timeout")
        async def on_heartbeat_timeout(worker: PipelineWorker):
            nonlocal heartbeat_timeout
            heartbeat_timeout = True
            await worker.cancel()

        await worker.run(WorkerParams(task_manager=TaskManager()))
        assert heartbeat_timeout

    async def test_heartbeat_timeout_fires_repeatedly(self):
        """on_heartbeat_timeout keeps firing every heartbeats_monitor_secs while stalled."""
        pipeline = Pipeline([FrameFilter(types=())])
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                enable_heartbeats=True,
                heartbeats_period_secs=0.05,
                heartbeats_monitor_secs=0.1,
            ),
        )

        timeout_count = 0

        @worker.event_handler("on_heartbeat_timeout")
        async def on_heartbeat_timeout(worker: PipelineWorker):
            nonlocal timeout_count
            timeout_count += 1
            if timeout_count >= 2:
                await worker.cancel()

        await worker.run(WorkerParams(task_manager=TaskManager()))
        assert timeout_count >= 2


class StartRecorder(FrameProcessor):
    """Takes ``setup_secs`` to set up, like a service connecting, and records
    when it gets the StartFrame (seconds since ``t0``), whether it gets a
    CancelFrame and whether it is cleaned up. ``pre_setup_secs`` are spent
    before ``FrameProcessor.setup()``, like a processor that connects first.
    Setting up also waits until the ``setup_waits_for`` processors have the
    StartFrame: if this setup held it from them, the worker would never finish."""

    def __init__(
        self,
        t0: float,
        setup_secs: float = 0.0,
        fail_setup: bool = False,
        pre_setup_secs: float = 0.0,
        setup_waits_for: Sequence["StartRecorder"] = (),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._t0 = t0
        self._setup_secs = setup_secs
        self._fail_setup = fail_setup
        self._pre_setup_secs = pre_setup_secs
        self._setup_waits_for = setup_waits_for
        self.start_at: float | None = None
        self.started = asyncio.Event()
        self.got_cancel = False
        self.cleaned_up = False

    async def setup(self, setup: FrameProcessorSetup):
        if self._pre_setup_secs:
            await asyncio.sleep(self._pre_setup_secs)
        await super().setup(setup)
        await asyncio.sleep(self._setup_secs)
        for processor in self._setup_waits_for:
            await processor.started.wait()
        if self._fail_setup:
            raise RuntimeError("cannot connect")

    async def cleanup(self):
        await super().cleanup()
        self.cleaned_up = True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.start_at = time.monotonic() - self._t0
            self.started.set()
        elif isinstance(frame, CancelFrame):
            self.got_cancel = True
        await self.push_frame(frame, direction)


class TestPipelineWorkerStartup(unittest.IsolatedAsyncioTestCase):
    """Each processor holds the StartFrame only for its own setup."""

    async def run_worker(self, worker: PipelineWorker):
        await asyncio.wait_for(worker.run(WorkerParams(task_manager=TaskManager())), timeout=5.0)

    async def test_start_frame_not_held_by_unrelated_setup(self):
        """A slow service setup (e.g. an LLM connecting) must not delay the
        StartFrame for processors before it. The input transport only starts
        reading audio once it gets the StartFrame, so callers' first audio
        would wait on the slowest connection (#5868)."""
        stt_setup_secs = 0.2
        llm_setup_secs = 1.0
        t0 = time.monotonic()

        # The input transport starts while STT is still connecting, and STT
        # while the LLM is.
        transport_input = StartRecorder(t0, name="input")
        stt = StartRecorder(
            t0, setup_secs=stt_setup_secs, setup_waits_for=[transport_input], name="stt"
        )
        llm = StartRecorder(t0, setup_secs=llm_setup_secs, setup_waits_for=[stt], name="llm")

        worker = PipelineWorker(Pipeline([transport_input, stt, llm]))

        started_at = []

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(_worker, _frame):
            started_at.append(time.monotonic() - t0)

        await worker.queue_frame(EndFrame())
        await self.run_worker(worker)

        # STT still waits for its own connection.
        assert stt.start_at >= stt_setup_secs
        # The pipeline still only counts as started once everything is set up.
        assert llm.start_at >= llm_setup_secs
        assert len(started_at) == 1 and started_at[0] >= llm_setup_secs

    async def test_slow_setup_in_parallel_branch(self):
        """A parallel pipeline doesn't hold the StartFrame for its branches."""
        t0 = time.monotonic()
        first = StartRecorder(t0)
        fast = StartRecorder(t0, setup_secs=0.1)
        slow = StartRecorder(t0, setup_secs=1.0, setup_waits_for=[first])

        worker = PipelineWorker(Pipeline([first, ParallelPipeline([fast], [slow])]))
        await worker.queue_frame(EndFrame())
        await self.run_worker(worker)

        assert slow.start_at >= 1.0

    async def test_slow_setup_in_nested_pipeline(self):
        """A nested pipeline doesn't hold the StartFrame for its processors."""
        t0 = time.monotonic()
        first = StartRecorder(t0)
        inner_fast = StartRecorder(t0, setup_secs=0.1)
        inner_slow = StartRecorder(t0, setup_secs=1.0, setup_waits_for=[first, inner_fast])

        worker = PipelineWorker(Pipeline([first, Pipeline([inner_fast, inner_slow])]))
        await worker.queue_frame(EndFrame())
        await self.run_worker(worker)

        assert inner_fast.start_at >= 0.1
        assert inner_slow.start_at >= 1.0

    async def test_failed_setup_still_starts(self):
        """A processor that fails to set up still lets the StartFrame through,
        so the rest of the pipeline starts."""
        t0 = time.monotonic()
        after = StartRecorder(t0)
        worker = PipelineWorker(
            Pipeline([StartRecorder(t0), StartRecorder(t0, setup_secs=0.1, fail_setup=True), after])
        )

        started = []

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(_worker, _frame):
            started.append(True)

        await worker.queue_frame(EndFrame())
        await self.run_worker(worker)

        assert len(started) == 1
        assert after.start_at is not None

    async def test_start_timeout_counts_from_setup_done(self):
        """Setting up has its own timeout, so a setup that takes longer than
        start_timeout_secs doesn't make the StartFrame time out."""
        t0 = time.monotonic()
        llm = StartRecorder(t0, setup_secs=0.5)
        worker = PipelineWorker(
            Pipeline([StartRecorder(t0), llm]), start_timeout_secs=0.2, setup_timeout_secs=5.0
        )

        timed_out = []

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(_worker, frame):
            timed_out.append(frame)

        await worker.queue_frame(EndFrame())
        await self.run_worker(worker)

        assert not timed_out
        assert llm.start_at >= 0.5

    async def test_cancel_while_setting_up(self):
        """Cancelling doesn't wait for a processor that is still connecting,
        e.g. when the caller hangs up first."""
        t0 = time.monotonic()
        first = StartRecorder(t0)
        slow = StartRecorder(t0, setup_secs=30.0)
        worker = PipelineWorker(Pipeline([first, slow]), cancel_timeout_secs=3.0)

        async def cancel_soon():
            await asyncio.sleep(0.2)
            await worker.cancel()

        await asyncio.gather(self.run_worker(worker), cancel_soon())

        assert worker.has_finished()
        assert time.monotonic() - t0 < 3.0
        # The cancelled setup is abandoned, so that processor never starts. The
        # pipeline never started either, so it is cleaned up, not cancelled.
        assert first.start_at is not None and slow.start_at is None
        assert not first.got_cancel
        assert first.cleaned_up and slow.cleaned_up

    async def test_cancel_at_any_point_of_starting_finishes(self):
        """A cancel can land at any point while the worker starts, even before
        its processors begin setting up, and the worker still finishes."""
        for ticks in range(25):
            worker = PipelineWorker(Pipeline([IdentityFilter()]))
            run_task = asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager())))
            for _ in range(ticks):
                await asyncio.sleep(0)
            await worker.cancel()

            done, _ = await asyncio.wait({run_task}, timeout=2.0)

            assert run_task in done, f"the worker hung when cancelled after {ticks} ticks"

    async def test_setup_timeout_never_starts_the_pipeline(self):
        """A setup that times out is abandoned: its processor and the ones after
        it never get the StartFrame, and the worker only cleans up."""
        t0 = time.monotonic()
        first = StartRecorder(t0)
        blocked = StartRecorder(t0, setup_secs=30.0)
        after = StartRecorder(t0)
        worker = PipelineWorker(
            Pipeline([first, blocked, after]), setup_timeout_secs=0.2, cancel_timeout_secs=3.0
        )

        events = []

        @worker.event_handler("on_setup_timeout")
        async def on_setup_timeout(_worker):
            events.append("setup_timeout")

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(_worker, _frame):
            events.append("pipeline_started")

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(_worker, _frame):
            events.append("pipeline_timeout")

        await self.run_worker(worker)

        assert events == ["setup_timeout"]
        assert first.start_at is not None
        assert blocked.start_at is None and after.start_at is None
        assert not first.got_cancel
        assert first.cleaned_up and blocked.cleaned_up and after.cleaned_up
        # Nothing waits for a CancelFrame to drain.
        assert time.monotonic() - t0 < 3.0

    async def test_setup_timeout_before_frame_processor_setup(self):
        """A processor that times out before calling FrameProcessor.setup()
        has nothing to start with, and doesn't hold up the teardown."""
        t0 = time.monotonic()
        blocked = StartRecorder(t0, pre_setup_secs=30.0)
        worker = PipelineWorker(
            Pipeline([StartRecorder(t0), blocked, StartRecorder(t0)]),
            setup_timeout_secs=0.2,
            cancel_timeout_secs=3.0,
        )

        timed_out = []

        @worker.event_handler("on_pipeline_timeout")
        async def on_pipeline_timeout(_worker, frame):
            timed_out.append(frame)

        await self.run_worker(worker)

        assert not timed_out
        assert blocked.start_at is None
        assert time.monotonic() - t0 < 3.0

    async def test_idle_timeout_counts_from_start(self):
        """Setting up isn't idle time: the idle timeout only counts once the
        pipeline has started."""
        t0 = time.monotonic()
        llm = StartRecorder(t0, setup_secs=0.5)
        worker = PipelineWorker(Pipeline([StartRecorder(t0), llm]), idle_timeout_secs=0.2)

        idle_at = []

        @worker.event_handler("on_idle_timeout")
        async def on_idle_timeout(_worker):
            idle_at.append(time.monotonic() - t0)

        await self.run_worker(worker)

        assert llm.start_at is not None
        assert len(idle_at) == 1 and idle_at[0] >= llm.start_at

    async def test_sync_parallel_pipeline_starts_after_its_branches(self):
        """A sync parallel pipeline passes the StartFrame on only once it is
        through all its branches, so the pipeline counts as started only once
        a slow branch is set up."""
        t0 = time.monotonic()
        first = StartRecorder(t0)
        slow = StartRecorder(t0, setup_secs=0.5, setup_waits_for=[first])
        after = StartRecorder(t0)
        worker = PipelineWorker(Pipeline([first, SyncParallelPipeline([slow]), after]))

        started_at = []

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(_worker, _frame):
            started_at.append(time.monotonic() - t0)

        await worker.queue_frame(EndFrame())
        await self.run_worker(worker)

        assert slow.start_at >= 0.5
        assert after.start_at >= slow.start_at
        assert len(started_at) == 1 and started_at[0] >= slow.start_at

    async def test_sync_parallel_pipeline_set_up_late_starts_its_branches(self):
        """The StartFrame can reach a sync parallel pipeline before its branches
        begin setting up; their processors still hold it until they are set
        up, so they start."""

        class SlowToSetUp(SyncParallelPipeline):
            async def setup(self, setup: FrameProcessorSetup):
                await asyncio.sleep(0.2)
                await super().setup(setup)

        t0 = time.monotonic()
        inner = StartRecorder(t0)
        after = StartRecorder(t0)
        worker = PipelineWorker(Pipeline([StartRecorder(t0), SlowToSetUp([inner]), after]))
        await worker.queue_frame(EndFrame())
        await self.run_worker(worker)

        assert inner.start_at is not None and after.start_at is not None


if __name__ == "__main__":
    unittest.main()
