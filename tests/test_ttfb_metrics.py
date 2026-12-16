#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for time-to-first-byte (TTFB) metrics.

TTFB measures from a request to the first output answering it. Output that
predates the request cannot be that answer, and reporting the negative interval
it produces would put an impossible latency into a metrics stream. These tests
cover that boundary in the metrics themselves, and in the STT timeout path that
can reach it by measuring to a transcript from an earlier segment.
"""

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from pipecat.frames.frames import InterruptionFrame, MetricsFrame, TextFrame
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.processors.metrics.frame_processor_metrics import FrameProcessorMetrics
from pipecat.services.stt_service import STTService
from pipecat.tests.utils import SleepFrame, run_test


def _metrics() -> FrameProcessorMetrics:
    metrics = FrameProcessorMetrics()
    metrics.set_processor_name("TestProcessor")
    return metrics


class TestStopTTFBMetrics:
    """Tests for the interval TTFB reports."""

    @pytest.mark.asyncio
    async def test_reports_a_normal_interval(self):
        """A response after the request reports the time between them."""
        metrics = _metrics()
        start = time.time()
        await metrics.start_ttfb_metrics(start_time=start, report_only_initial_ttfb=False)

        frame = await metrics.stop_ttfb_metrics(end_time=start + 0.25)

        assert frame is not None
        (data,) = frame.data
        assert isinstance(data, TTFBMetricsData)
        assert data.value == pytest.approx(0.25)

    @pytest.mark.asyncio
    async def test_does_not_report_output_that_predates_the_request(self):
        """Output older than the measurement is not an answer to it."""
        metrics = _metrics()
        start = time.time()
        await metrics.start_ttfb_metrics(start_time=start, report_only_initial_ttfb=False)

        assert await metrics.stop_ttfb_metrics(end_time=start - 0.3) is None

    @pytest.mark.asyncio
    async def test_a_refused_measurement_does_not_linger(self):
        """The refused measurement is closed, not left open for a later stop.

        Otherwise the next output to arrive would be measured against a start
        time that has already been rejected once.
        """
        metrics = _metrics()
        start = time.time()
        await metrics.start_ttfb_metrics(start_time=start, report_only_initial_ttfb=False)

        await metrics.stop_ttfb_metrics(end_time=start - 0.3)

        assert await metrics.stop_ttfb_metrics(end_time=start + 0.5) is None

    @pytest.mark.asyncio
    async def test_reports_nothing_when_no_measurement_is_running(self):
        """Stopping without a start is a no-op."""
        assert await _metrics().stop_ttfb_metrics() is None


class TestSTTTTFBTimeout:
    """Tests for the transcript the STT timeout path measures to."""

    @pytest.fixture
    def service(self):
        class _StubSTT(STTService):
            def can_generate_metrics(self) -> bool:
                return True

            @property
            def metrics_enabled(self) -> bool:
                # Enabled by pipeline setup, which these tests bypass. Without
                # it every measurement call is a no-op and the assertions here
                # hold for the wrong reason.
                return True

            async def run_stt(self, audio):
                if False:
                    yield audio

        service = _StubSTT()
        service._stt_ttfb_timeout = 0.0
        service.stop_ttfb_metrics = AsyncMock()
        return service

    @pytest.mark.asyncio
    async def test_measures_to_the_last_transcript(self, service):
        """The transcript that arrived is what TTFB measures to."""
        service._last_transcript_time = 1000.4

        await service._ttfb_timeout_handler()

        service.stop_ttfb_metrics.assert_awaited_once_with(end_time=1000.4)

    @pytest.mark.asyncio
    async def test_a_transcript_from_before_speech_ended_reports_nothing(self, service):
        """A transcript the service finalized earlier is not this utterance's.

        The service finalized an earlier segment on its own endpointing, and no
        transcript arrived for the final segment at all. Measuring to it is
        refused where the speech end time lives, rather than compared again
        here.
        """
        service.stop_ttfb_metrics = STTService.stop_ttfb_metrics.__get__(service)
        service.push_frame = AsyncMock()
        await service.start_ttfb_metrics(start_time=1000.0)
        assert service._metrics._start_ttfb_time == 1000.0
        service._last_transcript_time = 999.6

        await service._ttfb_timeout_handler()

        service.push_frame.assert_not_awaited()
        assert service._metrics._start_ttfb_time == 0

    @pytest.mark.asyncio
    async def test_an_utterance_with_no_transcript_at_all_reports_nothing(self, service):
        """No transcript since the last VAD start means nothing to measure."""
        service._last_transcript_time = 0

        await service._ttfb_timeout_handler()

        service.stop_ttfb_metrics.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_utterance_with_no_transcript_closes_the_measurement(self, service):
        """An abandoned utterance cannot be measured against later.

        Leaving it open would let the next transcript -- which the service may
        finalize on its own before the next VAD stop -- be measured from the
        speech end of an utterance that never got an answer, reporting a large
        and entirely fictional latency.
        """
        await service.start_ttfb_metrics(start_time=1000.0)
        assert service._metrics._start_ttfb_time == 1000.0
        service._last_transcript_time = 0

        await service._ttfb_timeout_handler()

        assert service._metrics._start_ttfb_time == 0


class TestCancelTTFBMetrics:
    """cancel_ttfb_metrics discards an open TTFB measurement without reporting it."""

    @staticmethod
    def _metrics() -> FrameProcessorMetrics:
        metrics = FrameProcessorMetrics()
        metrics.set_processor_name("TestProcessor")
        return metrics

    @pytest.mark.asyncio
    async def test_cancel_then_stop_reports_nothing(self):
        """A cancelled measurement is not reported when stopped afterwards."""
        metrics = self._metrics()
        await metrics.start_ttfb_metrics(start_time=100.0, report_only_initial_ttfb=False)

        await metrics.cancel_ttfb_metrics()
        frame = await metrics.stop_ttfb_metrics(end_time=100.5)

        assert frame is None

    @pytest.mark.asyncio
    async def test_cancel_when_no_measurement_is_running_is_a_noop(self):
        """Cancelling without a start is a no-op."""
        metrics = self._metrics()
        await metrics.cancel_ttfb_metrics()

        # The internal state is still clean.
        frame = await metrics.stop_ttfb_metrics()
        assert frame is None

    @pytest.mark.asyncio
    async def test_cancel_does_not_affect_a_completed_measurement(self):
        """Cancel after stop is a no-op and does not undo the report."""
        metrics = self._metrics()
        await metrics.start_ttfb_metrics(start_time=100.0, report_only_initial_ttfb=False)
        # The first byte arrives; TTFB is reported.
        assert await metrics.stop_ttfb_metrics(end_time=100.2) is not None

        await metrics.cancel_ttfb_metrics()

        # A second stop is still a no-op (no lingering measurement).
        assert await metrics.stop_ttfb_metrics(end_time=100.4) is None


class TestInterruptionCancelsTTFB:
    """An InterruptionFrame cancels an open TTFB measurement through process_frame."""

    @pytest.mark.asyncio
    async def test_interruption_does_not_report_ttfb_for_an_unanswered_request(self):
        """TTFB for a request whose first output never arrived is not reported."""
        metrics_frame = None

        class _Recorder(FrameProcessor):
            def can_generate_metrics(self):
                return True

            async def _start_interruption(self):
                pass  # skip the task machinery

            async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
                nonlocal metrics_frame
                if isinstance(frame, MetricsFrame):
                    metrics_frame = frame

        processor = _Recorder()
        processor._setup = FrameProcessorSetup(
            clock=MagicMock(),
            task_manager=MagicMock(),
            pipeline_worker=MagicMock(),
            enable_metrics=True,
        )
        processor._metrics = FrameProcessorMetrics()
        processor._metrics.set_processor_name("TestProcessor")

        # Simulate an LLM request that starts TTFB.
        await processor.start_ttfb_metrics(start_time=100.0)
        assert processor._metrics._start_ttfb_time == 100.0

        # An interruption arrives before any output chunk.
        await processor.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        assert metrics_frame is None, (
            "TTFB must not be reported when the interruption arrives before the first byte"
        )

    @pytest.mark.asyncio
    async def test_interruption_after_first_byte_does_not_re_report_ttfb(self):
        """An interruption after TTFB was already completed does not re-report it."""
        ttfb_count = 0

        class _Recorder(FrameProcessor):
            def can_generate_metrics(self):
                return True

            async def _start_interruption(self):
                pass

            async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
                nonlocal ttfb_count
                if isinstance(frame, MetricsFrame):
                    for d in frame.data:
                        if isinstance(d, TTFBMetricsData):
                            ttfb_count += 1

        processor = _Recorder()
        processor._setup = FrameProcessorSetup(
            clock=MagicMock(),
            task_manager=MagicMock(),
            pipeline_worker=MagicMock(),
            enable_metrics=True,
        )
        processor._metrics = FrameProcessorMetrics()
        processor._metrics.set_processor_name("TestProcessor")

        # The first byte arrives, completing TTFB normally.
        await processor.start_ttfb_metrics(start_time=100.0)
        await processor.stop_ttfb_metrics(end_time=100.2)
        assert ttfb_count == 1  # reported once

        # An interruption arrives afterwards.
        await processor.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

        assert ttfb_count == 1, "TTFB that was already completed must not be reported a second time"


class TestBroadcastInterruptionCancelsTTFB:
    """``broadcast_interruption()`` cancels an open TTFB measurement, like ``process_frame`` does.

    A VAD interruption reaches the LLM service through ``broadcast_interruption``,
    not ``process_frame(InterruptionFrame)``, so the cancel has to be on both paths.
    """

    @pytest.mark.asyncio
    async def test_broadcast_interruption_does_not_report_an_open_ttfb(self):
        """A request interrupted via ``broadcast_interruption`` before its first byte reports no TTFB."""

        class _Requester(FrameProcessor):
            """Starts TTFB on ``request`` and broadcasts an interruption on ``interrupt``."""

            def can_generate_metrics(self):
                return True

            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, TextFrame) and frame.text == "request":
                    await self.start_ttfb_metrics()
                elif isinstance(frame, TextFrame) and frame.text == "interrupt":
                    await self.broadcast_interruption()
                else:
                    await self.push_frame(frame, direction)

        down, up = await run_test(
            Pipeline([_Requester()]),
            frames_to_send=[
                TextFrame("request"),
                SleepFrame(sleep=0.2),
                TextFrame("interrupt"),
                SleepFrame(sleep=0.1),
            ],
            expected_down_frames=None,
            expected_up_frames=None,
            pipeline_params=PipelineParams(enable_metrics=True, send_initial_empty_metrics=False),
        )
        ttfb = [
            d.value
            for f in down + up
            if isinstance(f, MetricsFrame)
            for d in f.data
            if isinstance(d, TTFBMetricsData)
        ]
        assert ttfb == [], "broadcast_interruption must cancel an open TTFB, not report it"
