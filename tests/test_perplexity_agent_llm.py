#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the requests and usage of PerplexityAgentHttpLLMService."""

import asyncio
import json
from contextlib import contextmanager

import pytest
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    ErrorFrame,
    FunctionCallInProgressFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    MetricsFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.perplexity.llm import PerplexityAgentHttpLLMService
from pipecat.tests.utils import SleepFrame, run_test
from tests.openai_http_helpers import answered_by, http

# Request fields that are Perplexity's own rather than the Responses protocol's.
_PERPLEXITY_FIELDS = ("preset", "max_steps", "language_preference")

_RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "model": "openai/gpt-5.6-luna",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hi", "annotations": []}],
        }
    ],
}


class EventStream(http.AsyncByteStream):
    """A streamed response body of server-sent events, recording whether it's closed.

    With ``hang`` it waits for more events forever after the last one.
    """

    def __init__(self, events: list[dict], hang: bool):
        self.events = events
        self.hang = hang
        self.closed = False

    async def __aiter__(self):
        for number, event in enumerate(self.events):
            event = {**event, "sequence_number": number}
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        if self.hang:
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


class AgentServer:
    """Answers the service's Agent API requests locally, recording each request body.

    A streamed request gets ``events``; any other gets a one-message response.
    """

    def __init__(self, events: list[dict] | None = None, hang: bool = False):
        self.events = events or []
        self.hang = hang
        self.requests: list[dict] = []
        self.streams: list[EventStream] = []

    def handle(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if not body.get("stream"):
            return http.Response(200, json=_RESPONSE)
        stream = EventStream(self.events, self.hang)
        self.streams.append(stream)
        return http.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)


def _service(server: AgentServer | None = None, **kwargs) -> PerplexityAgentHttpLLMService:
    """A service whose requests ``server`` answers."""
    server = server or AgentServer()
    with answered_by("pipecat.services.openai.responses.llm", server.handle):
        return PerplexityAgentHttpLLMService(api_key="test-key", **kwargs)


def _perplexity_fields(body: dict) -> dict:
    return {name: body[name] for name in _PERPLEXITY_FIELDS if name in body}


@contextmanager
def _captured_logs():
    """Collect INFO-and-above log records emitted within the block."""
    records = []
    sink_id = logger.add(lambda m: records.append(m.record), level="INFO")
    try:
        yield records
    finally:
        logger.remove(sink_id)


async def _request(
    service: PerplexityAgentHttpLLMService, server: AgentServer, context: LLMContext | None = None
) -> dict:
    """The body of the request the service sends for one inference."""
    context = context or LLMContext(messages=[{"role": "user", "content": "Hi"}])
    await service.run_inference(context)
    return server.requests[-1]


async def _request_with(context: LLMContext | None = None, **kwargs) -> dict:
    """The body of the request a service built with ``kwargs`` sends for one inference."""
    server = AgentServer()
    return await _request(_service(server, **kwargs), server, context)


@pytest.mark.asyncio
async def test_default_request_uses_the_fast_preset_with_a_pinned_model():
    body = await _request_with()

    assert body["model"] == "openai/gpt-5.6-luna"
    assert _perplexity_fields(body) == {"preset": "fast"}
    # The preset decides how much to reason.
    assert "reasoning" not in body
    assert body["tools"] == [{"type": "web_search"}]


@pytest.mark.asyncio
async def test_preset_alone_chooses_the_model():
    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(model=None, preset="fast")
    )

    assert "model" not in body
    assert _perplexity_fields(body) == {"preset": "fast"}
    assert "reasoning" not in body


def test_neither_model_nor_preset_is_rejected():
    with pytest.raises(ValueError, match="needs a `model`, a `preset`"):
        PerplexityAgentHttpLLMService(
            api_key="test-key",
            settings=PerplexityAgentHttpLLMService.Settings(model=None),
        )


@pytest.mark.asyncio
async def test_update_leaving_neither_model_nor_preset_reports_an_error():
    service = _service()

    _, up = await run_test(
        service,
        frames_to_send=[
            LLMUpdateSettingsFrame(delta=PerplexityAgentHttpLLMService.Settings(model=None))
        ],
    )

    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert len(errors) == 1
    assert "needs a `model`, a `preset`" in errors[0].error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    ["openai/gpt-5.5", "anthropic/claude-haiku-4-5", "google/gemini-3.8-flash", "xai/grok-4.6"],
)
async def test_every_model_gets_the_fast_preset(model):
    body = await _request_with(settings=PerplexityAgentHttpLLMService.Settings(model=model))

    assert body["model"] == model
    assert _perplexity_fields(body) == {"preset": "fast"}
    assert "reasoning" not in body


@pytest.mark.asyncio
async def test_web_search_joins_context_tools_once():
    weather = FunctionSchema(
        name="get_weather",
        description="Get the weather.",
        properties={"city": {"type": "string"}},
        required=["city"],
    )
    context = LLMContext(
        messages=[{"role": "user", "content": "Hi"}],
        tools=ToolsSchema(standard_tools=[weather]),
    )
    body = await _request_with(context)

    assert [tool["type"] for tool in body["tools"]] == ["function", "web_search"]


@pytest.mark.asyncio
async def test_web_search_can_be_turned_off():
    body = await _request_with(settings=PerplexityAgentHttpLLMService.Settings(web_search=False))

    assert "tools" not in body


@pytest.mark.asyncio
async def test_perplexity_fields_join_the_request_body():
    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(
            max_steps=2, extra={"extra_body": {"language_preference": "en"}}
        )
    )

    assert _perplexity_fields(body) == {
        "language_preference": "en",
        "preset": "fast",
        "max_steps": 2,
    }


@pytest.mark.asyncio
async def test_usage_reports_cache_creation_tokens():
    usage = {
        "input_tokens": 3046,
        "input_tokens_details": {
            "cached_tokens": 1780,
            "cache_creation_input_tokens": 1263,
            "cache_read_input_tokens": 1780,
        },
        "output_tokens": 29,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 3075,
    }
    server = AgentServer(
        [{"type": "response.completed", "response": {**_RESPONSE, "output": [], "usage": usage}}]
    )
    context = LLMContext(messages=[{"role": "user", "content": "Hi"}])

    down, _ = await run_test(
        _service(server),
        frames_to_send=[LLMContextFrame(context)],
        pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )

    (tokens,) = [
        data.value
        for frame in down
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]
    assert tokens.prompt_tokens == 3046
    assert tokens.cache_read_input_tokens == 1780
    assert tokens.cache_creation_input_tokens == 1263
    assert tokens.total_tokens == 3075


@pytest.mark.asyncio
async def test_a_preset_keeps_the_model_unless_it_is_cleared():
    body = await _request_with(settings=PerplexityAgentHttpLLMService.Settings(preset="high"))
    assert body["model"] == "openai/gpt-5.6-luna"

    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(preset="high", model=None)
    )
    assert "model" not in body


@pytest.mark.asyncio
async def test_an_explicit_model_with_a_preset_keeps_the_preset_reasoning():
    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(preset="high", model="openai/gpt-5.5")
    )

    assert body["model"] == "openai/gpt-5.5"
    assert "reasoning" not in body


@pytest.mark.asyncio
async def test_explicit_reasoning_is_sent_as_configured():
    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(
            reasoning=PerplexityAgentHttpLLMService.ReasoningConfig(effort="low")
        )
    )

    assert body["reasoning"] == {"effort": "low"}
    assert _perplexity_fields(body) == {}


@pytest.mark.asyncio
async def test_a_preset_in_extra_is_left_alone():
    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(extra={"extra_body": {"preset": "high"}})
    )

    assert _perplexity_fields(body) == {"preset": "high"}


@pytest.mark.asyncio
async def test_a_preset_update_leaves_the_model_alone():
    service = _service()

    await run_test(
        service,
        frames_to_send=[
            LLMUpdateSettingsFrame(delta=PerplexityAgentHttpLLMService.Settings(preset="high"))
        ],
    )

    assert service.settings.model == "openai/gpt-5.6-luna"


@pytest.mark.asyncio
async def test_provider_thinking_default_sends_no_preset():
    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(use_provider_thinking_default=True)
    )

    assert body["model"] == "openai/gpt-5.6-luna"
    assert _perplexity_fields(body) == {}
    assert "reasoning" not in body


@pytest.mark.asyncio
async def test_provider_thinking_default_keeps_a_chosen_preset():
    body = await _request_with(
        settings=PerplexityAgentHttpLLMService.Settings(
            preset="fast", use_provider_thinking_default=True
        )
    )

    assert _perplexity_fields(body) == {"preset": "fast"}


@pytest.mark.asyncio
async def test_the_default_preset_is_logged_once():
    server = AgentServer()
    service = _service(server)

    with _captured_logs() as records:
        await _request(service, server)
        await _request(service, server)

    infos = [
        r["message"] for r in records if r["level"].name == "INFO" and "preset" in r["message"]
    ]
    assert len(infos) == 1
    assert "'preset': 'fast'" in infos[0]


@pytest.mark.asyncio
async def test_a_chosen_preset_is_not_logged():
    server = AgentServer()
    service = _service(server, settings=PerplexityAgentHttpLLMService.Settings(preset="high"))

    with _captured_logs() as records:
        await _request(service, server)

    assert not [r for r in records if "preset" in r["message"]]


def _call_added(output_index: int, item_id: str, name: str) -> dict:
    item = {
        "type": "function_call",
        "id": item_id,
        "call_id": f"call_{item_id}",
        "name": name,
        "arguments": "",
        "status": "in_progress",
    }
    return {"type": "response.output_item.added", "output_index": output_index, "item": item}


def _arguments_delta(output_index: int, item_id: str, delta: str) -> dict:
    return {
        "type": "response.function_call_arguments.delta",
        "output_index": output_index,
        "item_id": item_id,
        "delta": delta,
    }


def _call_done(output_index: int, item_id: str, name: str, arguments: str) -> dict:
    item = {
        "type": "function_call",
        "id": item_id,
        "call_id": f"call_{item_id}",
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }
    return {"type": "response.output_item.done", "output_index": output_index, "item": item}


def _search_results_done(output_index: int) -> dict:
    item = {"type": "search_results", "results": []}
    return {"type": "response.output_item.done", "output_index": output_index, "item": item}


def _text_delta(delta: str) -> dict:
    return {
        "type": "response.output_text.delta",
        "item_id": "msg_1",
        "output_index": 2,
        "content_index": 0,
        "delta": delta,
        "logprobs": [],
    }


async def _respond(server: AgentServer, frames_after: list | None = None):
    """Run a service against ``server`` with every function registered.

    Returns the downstream frames and the calls the service ran.
    """
    service = _service(server)
    calls = []

    async def handler(params):
        calls.append((params.function_name, params.arguments))
        await params.result_callback(None)

    service.register_function(None, handler)
    context = LLMContext(messages=[{"role": "user", "content": "Weather in Paris?"}])
    down, _ = await run_test(
        service, frames_to_send=[LLMContextFrame(context), *(frames_after or [])]
    )
    return down, calls


def _text(down) -> str:
    return "".join(f.text for f in down if isinstance(f, LLMTextFrame))


@pytest.mark.asyncio
async def test_a_search_the_server_runs_is_dropped():
    server = AgentServer(
        [_call_added(0, "fc_1", "search_web"), _search_results_done(0), _text_delta("Sunny.")]
    )

    down, calls = await _respond(server)

    assert calls == []
    assert not [f for f in down if isinstance(f, FunctionCallInProgressFrame)]
    assert _text(down) == "Sunny."


@pytest.mark.asyncio
async def test_a_function_call_passes_through():
    server = AgentServer(
        [
            _call_added(1, "fc_2", "get_weather"),
            _arguments_delta(1, "fc_2", '{"city": "Paris"}'),
            _text_delta("Checking."),
            _call_done(1, "fc_2", "get_weather", '{"city": "Paris"}'),
        ]
    )

    down, calls = await _respond(server)

    assert calls == [("get_weather", {"city": "Paris"})]
    assert _text(down) == "Checking."


@pytest.mark.asyncio
async def test_only_application_function_calls_run():
    server = AgentServer(
        [
            _call_added(0, "fc_1", "search_web"),
            _search_results_done(0),
            _call_added(1, "fc_2", "get_weather"),
            _call_done(1, "fc_2", "get_weather", '{"city": "Paris"}'),
        ]
    )

    down, calls = await _respond(server)

    assert calls == [("get_weather", {"city": "Paris"})]
    in_progress = [f for f in down if isinstance(f, FunctionCallInProgressFrame)]
    assert [f.function_name for f in in_progress] == ["get_weather"]


@pytest.mark.asyncio
async def test_an_interruption_closes_the_stream():
    server = AgentServer([_text_delta("a")], hang=True)

    down, _ = await _respond(server, [SleepFrame(sleep=0.2), InterruptionFrame()])

    assert _text(down) == "a"
    (stream,) = server.streams
    assert stream.closed


def test_attribution_header_default_override_and_host_gating():
    default_service = PerplexityAgentHttpLLMService(api_key="test-key")
    assert default_service._client.default_headers.get("X-Pplx-Integration") == "pipecat"

    override_service = PerplexityAgentHttpLLMService(
        api_key="test-key",
        default_headers={"x-pplx-integration": "custom-app"},
    )
    matching = [
        v
        for k, v in override_service._client.default_headers.items()
        if k.lower() == "x-pplx-integration"
    ]
    assert matching == ["custom-app"]

    proxy_service = PerplexityAgentHttpLLMService(
        api_key="test-key",
        base_url="https://proxy.example.com/v1",
    )
    assert not any(k.lower() == "x-pplx-integration" for k in proxy_service._client.default_headers)
