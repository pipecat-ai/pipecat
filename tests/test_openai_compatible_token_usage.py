#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests that OpenAI-compatible services report token usage once per completion.

Providers differ in how often they send usage: some once at the end, others a
cumulative snapshot on every streamed chunk. The base streaming loop holds the
latest snapshot and reports it when the completion finishes, so a single turn
produces a single usage metric either way.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.frames.frames import InterruptionFrame, LLMContextFrame, MetricsFrame
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.ainestra.llm import AinestraLLMService
from pipecat.services.baseten.llm import BasetenLLMService
from pipecat.services.novita.llm import NovitaLLMService
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.perplexity.llm import PerplexityLLMService
from pipecat.services.sambanova.llm import SambaNovaLLMService
from pipecat.services.xai.llm import GrokLLMService
from pipecat.tests.utils import SleepFrame, run_test

# SambaNova keeps its own copy of the streaming loop, so it is covered here
# alongside the services that inherit the base one.
SERVICES = [
    pytest.param(OpenAILLMService, {"api_key": "test-key"}, id="openai"),
    pytest.param(AinestraLLMService, {"api_key": "test-key"}, id="ainestra"),
    pytest.param(BasetenLLMService, {"api_key": "test-key"}, id="baseten"),
    pytest.param(GrokLLMService, {"api_key": "test-key"}, id="grok"),
    pytest.param(NovitaLLMService, {"api_key": "test-key"}, id="novita"),
    pytest.param(PerplexityLLMService, {"api_key": "test-key"}, id="perplexity"),
    pytest.param(NvidiaLLMService, {"api_key": "test-key"}, id="nvidia"),
    pytest.param(SambaNovaLLMService, {"api_key": "test-key"}, id="sambanova"),
]


def _usage_chunk(prompt_tokens: int, completion_tokens: int, reasoning_tokens: int = 0):
    """Build a stream chunk carrying a cumulative usage snapshot."""
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
        ),
        model=None,
        choices=[],
    )


class _FakeStream:
    """Stands in for the provider's chat completion stream.

    Satisfies the base streaming loop, which iterates and then closes the
    stream, as well as SambaNova's copy, which enters it as an async context
    manager. With ``hang_at_end`` the stream waits after its chunks until the
    completion is cancelled.
    """

    def __init__(self, chunks, hang_at_end=False):
        self.chunks = list(chunks)
        self.hang_at_end = hang_at_end

    def __aiter__(self):
        return self.iterate()

    async def iterate(self):
        for chunk in self.chunks:
            yield chunk
        if self.hang_at_end:
            await asyncio.Event().wait()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def close(self):
        pass


def _service(service_class, init_kwargs, *streams):
    """A service whose completions stream the given streams, one per completion."""
    client = AsyncMock()
    client.chat.completions.create.side_effect = list(streams)
    with patch.object(service_class, "create_client", return_value=client):
        return service_class(settings=service_class.Settings(model="test-model"), **init_kwargs)


def _context():
    return LLMContext(messages=[{"role": "user", "content": "Hi"}])


async def _reported_usage(service, frames_to_send=None) -> list[LLMTokenUsage]:
    """Run completions through the service and return the token usage it reports."""
    down, _ = await run_test(
        service,
        frames_to_send=frames_to_send or [LLMContextFrame(_context())],
        pipeline_params=PipelineParams(enable_usage_metrics=True),
    )
    return [
        data.value
        for frame in down
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]


@pytest.mark.parametrize(("service_class", "init_kwargs"), SERVICES)
@pytest.mark.asyncio
async def test_the_snapshots_are_reported_once_as_a_final_total(service_class, init_kwargs):
    """Three snapshots for one completion produce one report of the last."""
    service = _service(
        service_class,
        init_kwargs,
        _FakeStream([_usage_chunk(20, 5), _usage_chunk(20, 12), _usage_chunk(20, 30)]),
    )

    reported = await _reported_usage(service)

    assert len(reported) == 1
    usage = reported[0]
    assert usage.prompt_tokens == 20
    assert usage.completion_tokens == 30
    assert usage.total_tokens == 50


@pytest.mark.parametrize(("service_class", "init_kwargs"), SERVICES)
@pytest.mark.asyncio
async def test_usage_is_reported_when_the_response_is_interrupted(service_class, init_kwargs):
    """A completion cancelled mid-stream still reports the latest snapshot once."""
    service = _service(
        service_class,
        init_kwargs,
        _FakeStream([_usage_chunk(20, 5), _usage_chunk(20, 12)], hang_at_end=True),
    )

    reported = await _reported_usage(
        service,
        [LLMContextFrame(_context()), SleepFrame(sleep=0.1), InterruptionFrame()],
    )

    assert len(reported) == 1
    assert reported[0].completion_tokens == 12


@pytest.mark.parametrize(("service_class", "init_kwargs"), SERVICES)
@pytest.mark.asyncio
async def test_cached_and_reasoning_counts_reach_the_report(service_class, init_kwargs):
    """The snapshot is reported whole, so every count the provider sent survives."""
    chunk = _usage_chunk(20, 30, reasoning_tokens=8)
    chunk.usage.prompt_tokens_details.cached_tokens = 15
    service = _service(service_class, init_kwargs, _FakeStream([chunk]))

    [usage] = await _reported_usage(service)

    assert usage.cache_read_input_tokens == 15
    assert usage.reasoning_tokens == 8


@pytest.mark.parametrize(("service_class", "init_kwargs"), SERVICES)
@pytest.mark.asyncio
async def test_cache_write_counts_reach_the_report(service_class, init_kwargs):
    """Cache writes are billed above the input rate, so they have to survive the
    report as their own count rather than disappearing into prompt_tokens."""
    chunk = _usage_chunk(20, 30)
    chunk.usage.prompt_tokens_details.cached_tokens = 12
    chunk.usage.prompt_tokens_details.cache_write_tokens = 8
    service = _service(service_class, init_kwargs, _FakeStream([chunk]))

    [usage] = await _reported_usage(service)

    assert usage.cache_creation_input_tokens == 8
    assert usage.cache_read_input_tokens == 12
    # the provider's own totals stay exactly as sent
    assert usage.prompt_tokens == 20
    assert usage.total_tokens == 50


@pytest.mark.parametrize(("service_class", "init_kwargs"), SERVICES)
@pytest.mark.asyncio
async def test_a_provider_that_sends_no_cache_write_field_still_reports(service_class, init_kwargs):
    """Older SDKs and providers without prompt caching send no such field. That
    must read as absent, not raise and not become a zero that looks measured."""
    chunk = _usage_chunk(20, 30)
    del chunk.usage.prompt_tokens_details.cache_write_tokens
    service = _service(service_class, init_kwargs, _FakeStream([chunk]))

    [usage] = await _reported_usage(service)

    assert usage.cache_creation_input_tokens is None


@pytest.mark.parametrize(("service_class", "init_kwargs"), SERVICES)
@pytest.mark.asyncio
async def test_a_completion_without_usage_reports_nothing(service_class, init_kwargs):
    """Streams that carry no usage snapshot produce no metrics."""
    service = _service(
        service_class,
        init_kwargs,
        _FakeStream([SimpleNamespace(usage=None, model=None, choices=[])]),
    )

    assert await _reported_usage(service) == []


@pytest.mark.parametrize(("service_class", "init_kwargs"), SERVICES)
@pytest.mark.asyncio
async def test_a_later_completion_does_not_inherit_earlier_usage(service_class, init_kwargs):
    """Each completion starts from a clean slate."""
    service = _service(
        service_class,
        init_kwargs,
        _FakeStream([_usage_chunk(20, 30)]),
        _FakeStream([SimpleNamespace(usage=None, model=None, choices=[])]),
    )

    reported = await _reported_usage(
        service, [LLMContextFrame(_context()), LLMContextFrame(_context())]
    )

    assert len(reported) == 1
