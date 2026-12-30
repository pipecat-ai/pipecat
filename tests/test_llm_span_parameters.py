#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the request parameters an LLM span records."""

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.utils.tracing.tracing_context import TracingContext
from tests.frame_processor_helpers import frame_processor_setup


class TracedLLMService(LLMService):
    """Traces the contexts it runs, as LLM services do."""

    @traced_llm
    async def run_context(self, context: LLMContext):
        pass


@pytest.mark.asyncio
async def test_records_only_the_settings_that_have_a_value():
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    service = TracedLLMService(
        settings=LLMSettings(temperature=0.0, top_k=None, user_turn_completion_config=None)
    )
    await service.setup(
        frame_processor_setup(TaskManager(), enable_tracing=True, tracing_context=TracingContext())
    )
    await service.run_context(LLMContext())
    await service.cleanup()

    (span,) = exporter.get_finished_spans()
    assert span.attributes["gen_ai.request.temperature"] == 0.0
    assert "gen_ai.request.top_k" not in span.attributes
    assert "param.user_turn_completion_config" not in span.attributes
