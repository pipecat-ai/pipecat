#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the ``llm_setup`` span of ``traced_gemini_live``.

``llm_setup`` is the one operation left on this decorator: replies and tool
calls are traced by ``traced_realtime_llm`` (see ``test_traced_realtime_llm``).
"""

import json
import unittest

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    HAS_OPENTELEMETRY = True
except ImportError:
    HAS_OPENTELEMETRY = False

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import AdapterType, ToolsSchema
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import NOT_GIVEN, LLMContext
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from tests.gemini_live_helpers import FakeLiveAPI, LivePipeline, connection_dropped


def _function(name: str) -> FunctionSchema:
    return FunctionSchema(
        name=name,
        description=f"{name} lookup",
        properties={"city": {"type": "string"}},
        required=["city"],
    )


# A model that takes a context's tools by opening a new session.
_RECONNECTING_MODEL = "gemini-2.5-flash-native-audio"


@unittest.skipUnless(HAS_OPENTELEMETRY, "opentelemetry not installed")
class TestGeminiLiveSetupTracing(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls._exporter = InMemorySpanExporter()
        processor = SimpleSpanProcessor(cls._exporter)
        existing = trace.get_tracer_provider()
        if isinstance(existing, TracerProvider):
            existing.add_span_processor(processor)
        else:
            provider = TracerProvider()
            provider.add_span_processor(processor)
            trace.set_tracer_provider(provider)

    def setUp(self):
        self._exporter.clear()

    def _setup_spans(self):
        return [s for s in self._exporter.get_finished_spans() if s.name == "llm_setup"]

    async def test_records_tools_and_system_instruction(self):
        live = FakeLiveAPI()
        service = live.service(
            settings=GeminiLiveLLMService.Settings(
                model="gemini-live-test", system_instruction="Be brief."
            ),
            tools=ToolsSchema(
                standard_tools=[_function("get_weather"), _function("get_time")],
                custom_tools={AdapterType.GEMINI: [{"google_search": {}}]},
            ),
        )

        async with LivePipeline(service, enable_tracing=True).running():
            await live.connected()

        (span,) = self._setup_spans()
        attrs = span.attributes
        self.assertEqual(attrs["gen_ai.operation.name"], "llm_setup")
        self.assertEqual(attrs["gen_ai.request.model"], "gemini-live-test")
        self.assertEqual(attrs["tools.count"], 2)
        self.assertEqual(attrs["tools.names"], "get_weather,get_time")
        functions = live.configs[0].tools[0]["function_declarations"]
        self.assertEqual(json.loads(attrs["tools.definitions"]), functions)
        self.assertEqual(attrs["gen_ai.system_instructions"], "Be brief.")

    async def test_records_the_tools_of_each_connect(self):
        live = FakeLiveAPI()
        service = live.service(settings=GeminiLiveLLMService.Settings(model=_RECONNECTING_MODEL))
        pipeline = LivePipeline(service, enable_tracing=True)
        context = LLMContext(
            messages=[{"role": "user", "content": "Hello"}],
            tools=ToolsSchema(standard_tools=[_function("get_weather")]),
        )

        async with pipeline.running():
            await live.connected()
            await pipeline.send(LLMContextFrame(context=context))
            await live.connected(attempts=2)
            context.set_tools(NOT_GIVEN)
            await pipeline.send(LLMContextFrame(context=context))
            live.session.deliver(connection_dropped())
            await live.connected(attempts=3)

        before_context, with_tools, after_tools = self._setup_spans()
        self.assertNotIn("tools.count", before_context.attributes)
        self.assertEqual(with_tools.attributes["tools.names"], "get_weather")
        self.assertNotIn("tools.count", after_tools.attributes)

    async def test_tracing_disabled_records_nothing(self):
        live = FakeLiveAPI()
        service = live.service()

        async with LivePipeline(service).running():
            await live.connected()

        self.assertEqual(self._exporter.get_finished_spans(), ())
