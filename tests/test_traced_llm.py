#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the function calls recorded on the span of an LLM service."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pipecat.frames.frames import (
    DataFrame,
    EndFrame,
    Frame,
    FunctionCallFromLLM,
    LLMTextFrame,
    SystemFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.base_llm_extension import BaseLLMExtension
from pipecat.services.llm_service import LLMService
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.workers.runner import WorkerRunner


@dataclass
class ResponseFrame(DataFrame):
    text: list[str] = field(default_factory=list)
    calls: list[tuple[str, str, dict]] = field(default_factory=list)
    before_calls: Callable[[], Awaitable[None]] | None = None


class ScriptedLLMService(LLMService):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, ResponseFrame):
            await self.respond(LLMContext(), frame)
        else:
            await self.push_frame(frame, direction)

    @traced_llm
    async def respond(self, context: LLMContext, response: ResponseFrame):
        for text in response.text:
            await self.push_frame(LLMTextFrame(text))
        if response.before_calls:
            await response.before_calls()
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=name, tool_call_id=call_id, arguments=arguments, context=context
                )
                for name, call_id, arguments in response.calls
            ]
        )


@pytest.fixture
def span_exporter():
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


async def _handler(params):
    await params.result_callback("ok")


def _service(*names: str) -> ScriptedLLMService:
    service = ScriptedLLMService()
    for name in names:
        service.register_function(name, _handler)
    return service


async def _respond(service: LLMService, *responses: ResponseFrame):
    worker = PipelineWorker(
        Pipeline([service]), enable_rtvi=False, enable_tracing=True, cancel_on_idle_timeout=False
    )
    await worker.queue_frames([*responses, EndFrame()])
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


def _llm_spans(exporter: InMemorySpanExporter):
    return [span.attributes for span in exporter.get_finished_spans() if span.name == "llm"]


def _recorded_calls(exporter: InMemorySpanExporter):
    (attributes,) = _llm_spans(exporter)
    return json.loads(attributes["tool_calls"])


@pytest.mark.asyncio
async def test_a_response_that_only_calls_a_function_records_the_call(span_exporter):
    service = _service("get_weather")

    await _respond(service, ResponseFrame(calls=[("get_weather", "call_1", {"city": "Paris"})]))

    (attributes,) = _llm_spans(span_exporter)
    assert json.loads(attributes["tool_calls"]) == [
        {"id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'}
    ]


@pytest.mark.asyncio
async def test_a_text_only_response_records_no_calls(span_exporter):
    service = _service("get_weather")

    await _respond(
        service,
        ResponseFrame(text=["Hello ", "there."]),
        ResponseFrame(calls=[("get_weather", "call_1", {"city": "Paris"})]),
    )

    text_only, with_call = _llm_spans(span_exporter)
    assert "tool_calls" not in text_only
    assert "tool_calls" in with_call


@pytest.mark.asyncio
async def test_a_response_with_text_and_calls_records_each_call_once(span_exporter):
    service = _service("get_weather", "get_time")

    await _respond(
        service,
        ResponseFrame(
            text=["Let me ", "check."],
            calls=[
                ("get_weather", "call_1", {"city": "Rome"}),
                ("get_time", "call_2", {"tz": "Europe/Rome"}),
            ],
        ),
    )

    (attributes,) = _llm_spans(span_exporter)
    assert attributes["output"] == "Let me check."
    assert json.loads(attributes["tool_calls"]) == [
        {"id": "call_1", "name": "get_weather", "arguments": '{"city": "Rome"}'},
        {"id": "call_2", "name": "get_time", "arguments": '{"tz": "Europe/Rome"}'},
    ]


@pytest.mark.asyncio
async def test_long_arguments_are_truncated(span_exporter):
    service = _service("save_note")

    await _respond(service, ResponseFrame(calls=[("save_note", "call_1", {"note": "x" * 5000})]))

    (call,) = _recorded_calls(span_exporter)
    assert call["arguments"] == '{"note": "' + "x" * 1990 + "..."


@pytest.mark.asyncio
async def test_calls_an_extension_starts_during_a_response_are_left_out(span_exporter):
    @dataclass
    class EarlyCallFrame(SystemFrame):
        pass

    class EarlyCaller(BaseLLMExtension):
        def __init__(self):
            super().__init__()
            self.ran = asyncio.Event()

        async def process_frame(self, frame: Frame, direction: FrameDirection):
            if isinstance(frame, EarlyCallFrame):
                await self.run_function_calls(
                    [FunctionCallFromLLM("lookup", "early_1", {}, LLMContext())]
                )
                self.ran.set()

    service = _service("lookup", "get_weather")
    caller = EarlyCaller()
    service.add_extension(caller)

    async def run_early_call():
        # A system frame is handled apart from the response in progress.
        await service.queue_frame(EarlyCallFrame())
        await asyncio.wait_for(caller.ran.wait(), timeout=5)

    await _respond(
        service,
        ResponseFrame(
            text=["Checking."],
            calls=[("get_weather", "call_1", {"city": "Oslo"})],
            before_calls=run_early_call,
        ),
    )

    assert [call["id"] for call in _recorded_calls(span_exporter)] == ["call_1"]
