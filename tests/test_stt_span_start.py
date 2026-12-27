#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for when the span of an STT service starts."""

from collections.abc import AsyncGenerator

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.workers.runner import WorkerRunner


class TracedSTTService(STTService):
    """STT service that passes on the transcripts a test sends."""

    def __init__(self):
        super().__init__(settings=STTSettings(model=None, language=None))

    @traced_stt
    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        yield None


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


async def _run(*frames: Frame):
    """Send frames through an STT service, in a pipeline with tracing on."""
    worker = PipelineWorker(
        Pipeline([TracedSTTService()]),
        enable_rtvi=False,
        enable_tracing=True,
        cancel_on_idle_timeout=False,
    )
    await worker.queue_frames([*frames, EndFrame()])
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


def _speech_at(timestamp: float) -> VADUserStartedSpeakingFrame:
    """Speech the VAD confirmed at ``timestamp``, half a second after it began."""
    return VADUserStartedSpeakingFrame(start_secs=0.5, timestamp=timestamp)


def _transcript() -> TranscriptionFrame:
    return TranscriptionFrame(text="Hello.", user_id="", timestamp="now", finalized=True)


def _stt_span(exporter: InMemorySpanExporter):
    (span,) = [span for span in exporter.get_finished_spans() if span.name == "stt"]
    return span


@pytest.mark.asyncio
async def test_span_starts_with_the_speech_of_its_own_turn(span_exporter):
    """A turn that ends without a transcript, such as a cough, leaves the next span alone."""
    await _run(_speech_at(1000.0), UserStoppedSpeakingFrame(), _speech_at(1060.0), _transcript())

    assert _stt_span(span_exporter).start_time == 1_059_500_000_000


@pytest.mark.asyncio
async def test_span_starts_with_the_first_speech_of_a_turn(span_exporter):
    """Neither a pause within the turn nor a transcript that arrives after it moves the start."""
    await _run(_speech_at(1000.0), _speech_at(1003.0), UserStoppedSpeakingFrame(), _transcript())

    assert _stt_span(span_exporter).start_time == 999_500_000_000


@pytest.mark.asyncio
async def test_late_stop_of_the_previous_turn_keeps_the_start(span_exporter):
    """The previous turn's stop can arrive once the next turn's speech has begun."""
    await _run(
        _speech_at(1060.0),
        UserStoppedSpeakingFrame(),
        UserStartedSpeakingFrame(),
        _speech_at(1063.0),
        _transcript(),
    )

    assert _stt_span(span_exporter).start_time == 1_059_500_000_000
