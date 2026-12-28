#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the text recorded on the span of a TTS service."""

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
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.services.tts_service import TextAggregationMode, TTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.workers.runner import WorkerRunner

SAMPLE_RATE = 16000


class TracedTTSService(TTSService):
    """TTS service that answers every request with 10 ms of silence."""

    def __init__(self, **kwargs):
        super().__init__(
            push_start_frame=True, push_stop_frames=True, sample_rate=SAMPLE_RATE, **kwargs
        )

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        yield TTSAudioRawFrame(bytes(320), SAMPLE_RATE, 1, context_id=context_id)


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


async def _speak(service: TTSService, *tokens: str):
    """Speak one LLM response, streamed as ``tokens``, in a pipeline with tracing on."""
    worker = PipelineWorker(
        Pipeline([service]), enable_rtvi=False, enable_tracing=True, cancel_on_idle_timeout=False
    )
    await worker.queue_frames(
        [
            LLMFullResponseStartFrame(),
            *(LLMTextFrame(token) for token in tokens),
            LLMFullResponseEndFrame(),
            EndFrame(),
        ]
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


def _tts_span(exporter: InMemorySpanExporter):
    (span,) = [span for span in exporter.get_finished_spans() if span.name == "tts"]
    return span


@pytest.mark.asyncio
async def test_span_text_of_streamed_tokens_reads_as_it_was_spoken(span_exporter):
    service = TracedTTSService(text_aggregation_mode=TextAggregationMode.TOKEN)

    await _speak(service, "That's", " un", "believ", "able", "!", " See", " you", ".")

    attributes = _tts_span(span_exporter).attributes
    assert attributes["text"] == "That's unbelievable! See you."
    assert attributes["metrics.character_count"] == len("That's unbelievable! See you.")


@pytest.mark.asyncio
async def test_span_text_of_sentences_is_joined_with_spaces(span_exporter):
    service = TracedTTSService(text_aggregation_mode=TextAggregationMode.SENTENCE)

    await _speak(service, "That's", " un", "believ", "able", "!", " See", " you", ".")

    assert _tts_span(span_exporter).attributes["text"] == "That's unbelievable! See you."
