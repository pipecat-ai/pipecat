#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the system instruction an LLM span records.

System instructions can live on the LLM service (``settings.system_instruction``,
the norm) or arrive as an initial system message in the context. The span
records the effective value, with the service setting taking priority,
matching service behavior.
"""

import pytest

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    HAS_OPENTELEMETRY = True
except ImportError:  # pragma: no cover
    HAS_OPENTELEMETRY = False

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.tracing.service_attributes import add_gemini_live_span_attributes
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.utils.tracing.tracing_context import TracingContext
from tests.frame_processor_helpers import frame_processor_setup

pytestmark = pytest.mark.skipif(not HAS_OPENTELEMETRY, reason="opentelemetry not installed")

SYSTEM_CONTEXT = LLMContext(messages=[{"role": "system", "content": "from context"}])

exporter: "InMemorySpanExporter | None" = None


class TracedLLMService(LLMService):
    """Traces the contexts it runs, as LLM services do."""

    @traced_llm
    async def run_context(self, context: LLMContext):
        pass


def _install_exporter() -> "InMemorySpanExporter":
    global exporter
    if exporter is None:
        exporter = InMemorySpanExporter()
        processor = SimpleSpanProcessor(exporter)
        existing = trace.get_tracer_provider()
        if isinstance(existing, TracerProvider):
            existing.add_span_processor(processor)
        else:
            provider = TracerProvider()
            provider.add_span_processor(processor)
            trace.set_tracer_provider(provider)
    return exporter


async def _traced_system_instruction(context: LLMContext, system_instruction=None):
    """The system instruction the span of a service running ``context`` records."""
    spans = _install_exporter()
    spans.clear()
    service = TracedLLMService(settings=LLMSettings(system_instruction=system_instruction))
    await service.setup(
        frame_processor_setup(TaskManager(), enable_tracing=True, tracing_context=TracingContext())
    )
    await service.run_context(context)
    await service.cleanup()
    [span] = [s for s in spans.get_finished_spans() if s.name == "llm"]
    assert span.attributes is not None
    return span.attributes.get("gen_ai.system_instructions")


@pytest.mark.asyncio
async def test_settings_system_instruction_takes_priority():
    assert await _traced_system_instruction(SYSTEM_CONTEXT, "from settings") == "from settings"


@pytest.mark.asyncio
async def test_falls_back_to_context_system_message():
    assert await _traced_system_instruction(SYSTEM_CONTEXT) == "from context"


@pytest.mark.asyncio
async def test_context_multipart_system_message():
    context = LLMContext(
        messages=[
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "part one."},
                    {"type": "text", "text": "part two."},
                ],
            }
        ]
    )
    assert await _traced_system_instruction(context) == "part one. part two."


@pytest.mark.asyncio
async def test_none_when_no_instruction_anywhere():
    assert await _traced_system_instruction(LLMContext()) is None
    user_context = LLMContext(messages=[{"role": "user", "content": "x"}])
    assert await _traced_system_instruction(user_context) is None


def test_gemini_span_attributes_accept_dotted_kwarg():
    """The Gemini Live decorator passes ``gen_ai.system_instructions`` through
    ``add_gemini_live_span_attributes(**operation_attrs)`` — dotted keys must
    survive the **kwargs round trip and land on the span."""

    class _FakeSpan:
        def __init__(self):
            self.attributes = {}

        def set_attribute(self, key, value):
            self.attributes[key] = value

    span = _FakeSpan()
    add_gemini_live_span_attributes(
        span=span,
        service_name="GeminiLiveLLMService",
        model="gemini-live",
        operation_name="llm_setup",
        **{"gen_ai.system_instructions": "be helpful"},
    )
    assert span.attributes["gen_ai.system_instructions"] == "be helpful"
