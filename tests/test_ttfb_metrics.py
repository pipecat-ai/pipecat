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
can reach it by measuring to a transcript from an earlier segment. They also
cover the interruption paths, which must cancel an open measurement rather
than report it.
"""

import time

import pytest

from pipecat.frames.frames import (
    InterruptionFrame,
    MetricsFrame,
    TextFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameProcessor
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


class TimeoutSTTService(STTService):
    """STT service whose transcripts are sent through it by the test."""

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio):
        if False:
            yield audio


async def _stt_ttfb_values(frames) -> list[float]:
    """Run the frames through an STT service and return the TTFB values it reported."""
    service = TimeoutSTTService(stt_ttfb_timeout=TTFB_TIMEOUT)
    down, _ = await run_test(
        service,
        frames_to_send=frames,
        pipeline_params=PipelineParams(enable_metrics=True),
    )
    # The worker reports zeroed metrics on start.
    _, *reported = [frame for frame in down if isinstance(frame, MetricsFrame)]
    return [
        data.value for frame in reported for data in frame.data if isinstance(data, TTFBMetricsData)
    ]


def _transcript(**kwargs) -> TranscriptionFrame:
    return TranscriptionFrame(text="hello", user_id="user", timestamp="", **kwargs)


TTFB_TIMEOUT = 0.3
STOP_SECS = 0.2


class TestSTTTTFBTimeout:
    """Tests for the transcript the STT timeout path measures to."""

    @pytest.mark.asyncio
    async def test_measures_to_the_last_transcript(self):
        """The transcript that arrived is what TTFB measures to, not the timeout."""
        values = await _stt_ttfb_values(
            [
                VADUserStartedSpeakingFrame(),
                VADUserStoppedSpeakingFrame(stop_secs=STOP_SECS),
                _transcript(),
                SleepFrame(sleep=TTFB_TIMEOUT + 0.2),
            ]
        )

        # Measured from the end of speech (STOP_SECS before the VAD stop) to
        # the transcript, which arrived right after the VAD stop. Measured to
        # the timeout, it would be at least STOP_SECS + TTFB_TIMEOUT.
        assert len(values) == 1
        assert STOP_SECS <= values[0] < STOP_SECS + TTFB_TIMEOUT

    @pytest.mark.asyncio
    async def test_a_transcript_from_before_speech_ended_reports_nothing(self):
        """A transcript the service finalized earlier is not this utterance's.

        The service finalized an earlier segment on its own endpointing, and no
        transcript arrived for the final segment at all. Measuring to it is
        refused, and the measurement is closed rather than left open for a
        later transcript.
        """
        values = await _stt_ttfb_values(
            [
                VADUserStartedSpeakingFrame(),
                _transcript(),
                SleepFrame(sleep=0.1),
                # Speech ended after the transcript arrived.
                VADUserStoppedSpeakingFrame(stop_secs=0.01, timestamp=time.time() + 1.0),
                # A transcript after the end of speech, had the measurement
                # been left open, would be measured.
                SleepFrame(sleep=1.2),
                _transcript(finalized=True),
            ]
        )

        assert values == []

    @pytest.mark.asyncio
    async def test_an_utterance_with_no_transcript_at_all_reports_nothing(self):
        """No transcript since the last VAD start means nothing to measure."""
        values = await _stt_ttfb_values(
            [
                VADUserStartedSpeakingFrame(),
                VADUserStoppedSpeakingFrame(stop_secs=STOP_SECS),
                SleepFrame(sleep=TTFB_TIMEOUT + 0.2),
            ]
        )

        assert values == []

    @pytest.mark.asyncio
    async def test_an_utterance_with_no_transcript_closes_the_measurement(self):
        """An abandoned utterance cannot be measured against later.

        Leaving it open would let the next transcript -- which the service may
        finalize on its own before the next VAD stop -- be measured from the
        speech end of an utterance that never got an answer, reporting a large
        and entirely fictional latency.
        """
        values = await _stt_ttfb_values(
            [
                VADUserStartedSpeakingFrame(),
                VADUserStoppedSpeakingFrame(stop_secs=STOP_SECS),
                SleepFrame(sleep=TTFB_TIMEOUT + 0.2),
                _transcript(finalized=True),
            ]
        )

        assert values == []


class TestCancelTTFBMetrics:
    """Tests for cancel_ttfb_metrics discarding an open measurement."""

    @pytest.mark.asyncio
    async def test_cancel_then_stop_reports_nothing(self):
        """A cancelled measurement is not reported when stopped afterwards."""
        metrics = _metrics()
        await metrics.start_ttfb_metrics(start_time=100.0, report_only_initial_ttfb=False)

        await metrics.cancel_ttfb_metrics()

        assert await metrics.stop_ttfb_metrics(end_time=100.5) is None

    @pytest.mark.asyncio
    async def test_cancel_when_no_measurement_is_running_is_a_noop(self):
        """Cancelling without a start is a no-op."""
        metrics = _metrics()

        await metrics.cancel_ttfb_metrics()

        assert await metrics.stop_ttfb_metrics() is None

    @pytest.mark.asyncio
    async def test_cancel_does_not_affect_a_completed_measurement(self):
        """Cancel after stop is a no-op and does not undo the report."""
        metrics = _metrics()
        await metrics.start_ttfb_metrics(start_time=100.0, report_only_initial_ttfb=False)
        # The first byte arrives; TTFB is reported.
        assert await metrics.stop_ttfb_metrics(end_time=100.2) is not None

        await metrics.cancel_ttfb_metrics()

        # A second stop is still a no-op (no lingering measurement).
        assert await metrics.stop_ttfb_metrics(end_time=100.4) is None


class _TTFBRequester(FrameProcessor):
    """Starts a TTFB measurement on ``request`` and completes it on ``first-byte``.

    A ``TextFrame("interrupt")`` broadcasts an interruption, the way a VAD
    interruption reaches an LLM service; an ``InterruptionFrame`` sent through
    the pipeline arrives via ``process_frame`` instead.
    """

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            if frame.text == "request":
                await self.start_ttfb_metrics()
            elif frame.text == "first-byte":
                await self.stop_ttfb_metrics()
            elif frame.text == "interrupt":
                await self.broadcast_interruption()
        elif not isinstance(frame, InterruptionFrame):
            await self.push_frame(frame, direction)


def _ttfb_values(frames) -> list[float]:
    """The TTFB values reported in a sequence of frames."""
    return [
        data.value
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, TTFBMetricsData)
    ]


class TestInterruptionCancelsTTFB:
    """An InterruptionFrame reaching a processor cancels its open TTFB measurement."""

    @pytest.mark.asyncio
    async def test_interruption_does_not_report_ttfb_for_an_unanswered_request(self):
        """A request interrupted before its first output reports no TTFB.

        The interruption stops all metrics; without the cancel it would report
        the still-open measurement as if the first byte had arrived.
        """
        down, up = await run_test(
            _TTFBRequester(),
            frames_to_send=[
                TextFrame("request"),
                SleepFrame(sleep=0.2),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
            ],
            pipeline_params=PipelineParams(enable_metrics=True, send_initial_empty_metrics=False),
        )

        assert _ttfb_values(down + up) == [], (
            "TTFB must not be reported when the interruption arrives before the first byte"
        )

    @pytest.mark.asyncio
    async def test_interruption_after_the_first_byte_does_not_re_report_ttfb(self):
        """An interruption after TTFB was completed does not report it a second time."""
        down, up = await run_test(
            _TTFBRequester(),
            frames_to_send=[
                TextFrame("request"),
                SleepFrame(sleep=0.1),
                TextFrame("first-byte"),
                SleepFrame(sleep=0.1),
                InterruptionFrame(),
                SleepFrame(sleep=0.1),
            ],
            pipeline_params=PipelineParams(enable_metrics=True, send_initial_empty_metrics=False),
        )

        assert len(_ttfb_values(down + up)) == 1, (
            "TTFB that was already completed must not be reported a second time"
        )


class TestBroadcastInterruptionCancelsTTFB:
    """``broadcast_interruption()`` cancels an open TTFB measurement, like ``process_frame`` does.

    A VAD interruption reaches the LLM service through ``broadcast_interruption``,
    not ``process_frame(InterruptionFrame)``, so the cancel has to be on both paths.
    """

    @pytest.mark.asyncio
    async def test_broadcast_interruption_does_not_report_an_open_ttfb(self):
        """A request interrupted via ``broadcast_interruption`` before its first byte reports no TTFB."""
        down, up = await run_test(
            _TTFBRequester(),
            frames_to_send=[
                TextFrame("request"),
                SleepFrame(sleep=0.2),
                TextFrame("interrupt"),
                SleepFrame(sleep=0.1),
            ],
            pipeline_params=PipelineParams(enable_metrics=True, send_initial_empty_metrics=False),
        )

        assert _ttfb_values(down + up) == [], (
            "broadcast_interruption must cancel an open TTFB, not report it"
        )
