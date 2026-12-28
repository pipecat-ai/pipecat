#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for STT usage metrics accounting and emission."""

from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    MetricsFrame,
    StartFrame,
    STTMetadataFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
)
from pipecat.metrics.metrics import STTUsage, STTUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.metrics.frame_processor_metrics import FrameProcessorMetrics
from pipecat.services.ai_service import AIService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService, WebsocketSTTService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

SAMPLE_RATE = 16000


class FakeSTTService(STTService):
    """Continuous STT service that produces no transcripts."""

    def __init__(self, **kwargs):
        kwargs.setdefault("settings", STTSettings(model=None, language=None))
        super().__init__(**kwargs)

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        yield None


class BillingSTTService(FakeSTTService):
    """STT service that reports usage, twice, on its second audio frame."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.audio_frames = 0

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        self.audio_frames += 1
        if self.audio_frames == 2:
            await self.emit_stt_usage_metrics()
            await self.emit_stt_usage_metrics()
        yield None


class FakeWebsocketSTTService(WebsocketSTTService):
    """Websocket STT service using the default silence keepalive."""

    def __init__(self, **kwargs):
        super().__init__(keepalive_timeout=0.01, keepalive_interval=0.01, **kwargs)

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def _connect(self):
        await super()._connect()
        await self._connect_websocket()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        yield None

    async def _connect_websocket(self):
        self._websocket = MagicMock(state=State.OPEN, send=AsyncMock(), close=AsyncMock())

    async def _disconnect_websocket(self):
        pass

    async def _receive_messages(self):
        pass


def _audio_frame(seconds: float) -> InputAudioRawFrame:
    num_samples = int(SAMPLE_RATE * seconds)
    return InputAudioRawFrame(
        audio=b"\x00" * (num_samples * 2), sample_rate=SAMPLE_RATE, num_channels=1
    )


def _usage_seconds(frames) -> list[float]:
    return [
        data.value.audio_seconds
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, STTUsageMetricsData)
    ]


@pytest.mark.asyncio
async def test_collector_returns_stt_usage_metrics_frame():
    metrics = FrameProcessorMetrics()
    metrics.set_processor_name("stt")

    frame = await metrics.start_stt_usage_metrics(STTUsage(audio_seconds=1.25))

    assert isinstance(frame, MetricsFrame)
    assert len(frame.data) == 1
    data = frame.data[0]
    assert isinstance(data, STTUsageMetricsData)
    assert data.processor == "stt"
    assert data.value.audio_seconds == 1.25


@pytest.mark.asyncio
async def test_emit_reports_accumulated_audio_and_resets():
    service = BillingSTTService(sample_rate=SAMPLE_RATE)

    received_down, _ = await run_test(
        service,
        frames_to_send=[_audio_frame(1.0), _audio_frame(0.5)],
        pipeline_params=PipelineParams(enable_metrics=False, enable_usage_metrics=True),
    )

    # Pending was consumed: the second emit, and the flush at stop, have no
    # new audio to report.
    assert _usage_seconds(received_down) == [pytest.approx(1.5)]


@pytest.mark.asyncio
async def test_emit_gated_off_pushes_nothing():
    service = BillingSTTService(sample_rate=SAMPLE_RATE)

    received_down, _ = await run_test(
        service,
        frames_to_send=[_audio_frame(1.0), _audio_frame(0.5)],
        pipeline_params=PipelineParams(enable_metrics=False, enable_usage_metrics=False),
    )

    assert _usage_seconds(received_down) == []


@pytest.mark.asyncio
async def test_stop_flushes_trailing_audio_usage():
    service = FakeSTTService(sample_rate=SAMPLE_RATE)

    received_down, _ = await run_test(
        service,
        frames_to_send=[_audio_frame(1.0), _audio_frame(0.5)],
        expected_down_frames=[
            STTMetadataFrame,
            InputAudioRawFrame,
            InputAudioRawFrame,
            MetricsFrame,
        ],
        pipeline_params=PipelineParams(enable_metrics=False, enable_usage_metrics=True),
    )

    metrics_frame = received_down[-1]
    data = metrics_frame.data[0]
    assert isinstance(data, STTUsageMetricsData)
    assert data.value.audio_seconds == pytest.approx(1.5)


@pytest.mark.asyncio
async def test_usage_metrics_disabled_by_default():
    service = FakeSTTService(sample_rate=SAMPLE_RATE)

    await run_test(
        service,
        frames_to_send=[_audio_frame(1.0)],
        expected_down_frames=[STTMetadataFrame, InputAudioRawFrame],
    )


@pytest.mark.asyncio
async def test_default_keepalive_silence_counts_toward_usage():
    service = FakeWebsocketSTTService(sample_rate=SAMPLE_RATE)

    received_down, _ = await run_test(
        service,
        frames_to_send=[SleepFrame(sleep=0.2)],
        pipeline_params=PipelineParams(enable_metrics=False, enable_usage_metrics=True),
    )

    # No audio was sent, so all usage is keepalive silence, 100 ms at a time.
    (seconds,) = _usage_seconds(received_down)
    assert seconds > 0
    assert seconds / 0.1 == pytest.approx(round(seconds / 0.1))


try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    HAS_OPENTELEMETRY = True
except ImportError:
    HAS_OPENTELEMETRY = False


@pytest.fixture
def span_exporter():
    """Export the spans the services finish to memory."""
    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)
    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider):
        existing.add_span_processor(processor)
    else:
        provider = TracerProvider()
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
    yield exporter
    processor.shutdown()


@pytest.fixture
def no_push(monkeypatch):
    """Push frames nowhere, so a service is driven by direct calls."""

    async def fake_push_frame(self, frame, direction=None):
        pass

    monkeypatch.setattr(AIService, "push_frame", fake_push_frame)


async def _traced(service: STTService) -> STTService:
    await service.setup(
        frame_processor_setup(TaskManager(), enable_tracing=True, enable_usage_metrics=True)
    )
    return service


def _stt_spans(exporter) -> list:
    return [span for span in exporter.get_finished_spans() if span.name == "stt"]


@pytest.mark.skipif(not HAS_OPENTELEMETRY, reason="opentelemetry not installed")
@pytest.mark.asyncio
async def test_traced_stt_adds_accumulated_usage_to_the_span(span_exporter, no_push):
    # SonioxSTTService is decorated with @traced_stt, so its
    # start_stt_usage_metrics is wrapped to accumulate usage into the STT
    # span, where it is attached when the span closes.
    from pipecat.services.soniox.stt import SonioxSTTService

    service = await _traced(SonioxSTTService(api_key="test-key"))

    await service.start_stt_usage_metrics(STTUsage(audio_seconds=1.0))
    await service.start_stt_usage_metrics(STTUsage(audio_seconds=0.5))
    await service.push_frame(
        TranscriptionFrame(text="Hi.", user_id="", timestamp="now", finalized=True)
    )

    (span,) = _stt_spans(span_exporter)
    assert span.attributes["metrics.audio_seconds"] == pytest.approx(1.5)


@pytest.mark.skipif(not HAS_OPENTELEMETRY, reason="opentelemetry not installed")
@pytest.mark.asyncio
async def test_traced_stt_closes_the_span_on_a_finalization_without_text(span_exporter, no_push):
    """The text opened the span; its finalization arrives later, as a frame of its own."""
    from pipecat.services.deepgram.stt import DeepgramSTTService

    service = await _traced(DeepgramSTTService(api_key="test-key"))
    await service.start_stt_usage_metrics(STTUsage(audio_seconds=1.0))

    await service.push_frame(TranscriptionFrame(text="Hi.", user_id="", timestamp="now"))
    assert _stt_spans(span_exporter) == []

    await service.push_frame(TranscriptionFinalizedFrame())

    (span,) = _stt_spans(span_exporter)
    assert span.attributes["is_final"] is True
    assert span.attributes["transcript"] == "Hi."
    assert span.attributes["metrics.audio_seconds"] == 1.0

    # The span is closed, so the next transcript opens a span of its own.
    await service.push_frame(
        TranscriptionFrame(text="Bye.", user_id="", timestamp="now", finalized=True)
    )
    assert [span.attributes["transcript"] for span in _stt_spans(span_exporter)] == ["Hi.", "Bye."]
