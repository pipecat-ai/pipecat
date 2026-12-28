#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for OpenAI Realtime token usage reporting.

Covers:
- ``response.done`` usage details (audio/cached breakdown) land on the
  ``LLMTokenUsage`` the service reports in its usage metrics.
- Missing detail objects degrade to ``None`` fields rather than errors.
- A traced LLM span carries the audio token attributes, for both
  ``LLMTokenUsage`` objects and plain dicts.
"""

from typing import Any

import pytest

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    HAS_OPENTELEMETRY = True
except ImportError:  # pragma: no cover
    HAS_OPENTELEMETRY = False

from pipecat.frames.frames import ErrorFrame, Frame, LLMFullResponseEndFrame, MetricsFrame
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.tests.utils import SleepFrame
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.utils.tracing.tracing_context import TracingContext
from tests.frame_processor_helpers import frame_processor_setup
from tests.openai_realtime_helpers import FakeRealtimeServer, ServerEventFrame, run_realtime

# ---------------------------------------------------------------------------
# response.done -> LLMTokenUsage
# ---------------------------------------------------------------------------


def _response_done(response: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response.done", "response": response}


def _completed_with_usage(usage: dict) -> dict[str, Any]:
    return _response_done(
        {
            "id": "resp_1",
            "object": "realtime.response",
            "status": "completed",
            "status_details": None,
            "output": [],
            "usage": usage,
        }
    )


async def _receive(event: dict[str, Any]) -> tuple[list[Frame], list[Frame]]:
    """Have the server send an event; return the frames pushed downstream and upstream."""
    service = OpenAIRealtimeLLMService(
        api_key="test-key",
        settings=OpenAIRealtimeLLMService.Settings(model="gpt-realtime"),
    )
    return await run_realtime(
        service,
        FakeRealtimeServer(),
        [ServerEventFrame(event), SleepFrame(sleep=0.1)],
        pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )


def _usage_reports(frames: list[Frame]) -> list[LLMTokenUsage]:
    return [
        data.value
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]


@pytest.mark.asyncio
async def test_response_done_reports_audio_and_cached_audio_tokens():
    down, _ = await _receive(
        _completed_with_usage(
            {
                "total_tokens": 100,
                "input_tokens": 60,
                "output_tokens": 40,
                "input_token_details": {
                    "cached_tokens": 30,
                    "text_tokens": 20,
                    "audio_tokens": 40,
                    "cached_tokens_details": {"text_tokens": 10, "audio_tokens": 20},
                },
                "output_token_details": {"text_tokens": 15, "audio_tokens": 25},
            }
        )
    )

    [tokens] = _usage_reports(down)
    assert tokens.prompt_tokens == 60
    assert tokens.completion_tokens == 40
    assert tokens.total_tokens == 100
    assert tokens.cache_read_input_tokens == 30
    assert tokens.input_audio_tokens == 40
    assert tokens.output_audio_tokens == 25
    assert tokens.cache_read_input_audio_tokens == 20


@pytest.mark.asyncio
async def test_response_done_without_cached_details_reports_none():
    down, _ = await _receive(
        _completed_with_usage(
            {
                "total_tokens": 10,
                "input_tokens": 6,
                "output_tokens": 4,
                "input_token_details": {"cached_tokens": 0, "text_tokens": 6, "audio_tokens": 0},
                "output_token_details": {"text_tokens": 4, "audio_tokens": 0},
            }
        )
    )

    [tokens] = _usage_reports(down)
    assert tokens.cache_read_input_audio_tokens is None
    assert tokens.input_audio_tokens == 0
    assert tokens.output_audio_tokens == 0


@pytest.mark.asyncio
async def test_response_done_without_usage_reports_no_usage():
    down, up = await _receive(_response_done({"status": "completed"}))

    assert _usage_reports(down) == []
    assert any(isinstance(f, LLMFullResponseEndFrame) for f in down)
    assert not any(isinstance(f, ErrorFrame) for f in up)


@pytest.mark.asyncio
async def test_failed_response_without_status_details_pushes_error():
    _, up = await _receive(_response_done({"status": "failed"}))

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert [e.error for e in errors] == ["Response failed"]


# ---------------------------------------------------------------------------
# Token usage on a traced LLM span
# ---------------------------------------------------------------------------


class TracedLLMService(LLMService):
    """Reports the given usage while running a context, as LLM services do."""

    @traced_llm
    async def run_context(self, context: LLMContext, usage: Any):
        await self.start_llm_usage_metrics(usage)


_exporter: "InMemorySpanExporter | None" = None


def _install_exporter() -> "InMemorySpanExporter":
    global _exporter
    if _exporter is None:
        _exporter = InMemorySpanExporter()
        processor = SimpleSpanProcessor(_exporter)
        existing = trace.get_tracer_provider()
        if isinstance(existing, TracerProvider):
            existing.add_span_processor(processor)
        else:
            provider = TracerProvider()
            provider.add_span_processor(processor)
            trace.set_tracer_provider(provider)
    return _exporter


async def _span_attributes(usage: Any) -> dict[str, Any]:
    """The attributes of the span of a traced LLM call that reports ``usage``."""
    spans = _install_exporter()
    spans.clear()
    service = TracedLLMService()
    await service.setup(
        frame_processor_setup(TaskManager(), enable_tracing=True, tracing_context=TracingContext())
    )
    await service.run_context(LLMContext(), usage)
    await service.cleanup()
    [span] = [s for s in spans.get_finished_spans() if s.name == "llm"]
    return dict(span.attributes or {})


tracing = pytest.mark.skipif(not HAS_OPENTELEMETRY, reason="opentelemetry not installed")


@tracing
@pytest.mark.asyncio
async def test_span_attributes_from_llm_token_usage_object():
    attributes = await _span_attributes(
        LLMTokenUsage(
            prompt_tokens=60,
            completion_tokens=40,
            total_tokens=100,
            cache_read_input_tokens=30,
            input_audio_tokens=40,
            output_audio_tokens=25,
            cache_read_input_audio_tokens=20,
        ),
    )
    assert attributes["gen_ai.usage.input_tokens"] == 60
    assert attributes["gen_ai.usage.output_tokens"] == 40
    assert attributes["gen_ai.usage.cache_read.input_tokens"] == 30
    assert attributes["gen_ai.usage.audio.input_tokens"] == 40
    assert attributes["gen_ai.usage.audio.output_tokens"] == 25
    assert attributes["gen_ai.usage.audio.cache_read.input_tokens"] == 20


@tracing
@pytest.mark.asyncio
async def test_span_attributes_omitted_when_audio_fields_unset():
    attributes = await _span_attributes(
        LLMTokenUsage(prompt_tokens=6, completion_tokens=4, total_tokens=10)
    )
    assert attributes["gen_ai.usage.input_tokens"] == 6
    assert "gen_ai.usage.audio.input_tokens" not in attributes
    assert "gen_ai.usage.audio.output_tokens" not in attributes
    assert "gen_ai.usage.audio.cache_read.input_tokens" not in attributes


@tracing
@pytest.mark.asyncio
async def test_span_attributes_from_dict():
    attributes = await _span_attributes(
        {
            "prompt_tokens": 60,
            "completion_tokens": 40,
            "input_audio_tokens": 40,
            "output_audio_tokens": 25,
            "cache_read_input_audio_tokens": 20,
        }
    )
    assert attributes["gen_ai.usage.audio.input_tokens"] == 40
    assert attributes["gen_ai.usage.audio.output_tokens"] == 25
    assert attributes["gen_ai.usage.audio.cache_read.input_tokens"] == 20
