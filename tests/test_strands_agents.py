#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the token usage that StrandsAgentsProcessor reports.

The processor is imported with ``pytest.importorskip`` so the suite is skipped
rather than failing collection when Strands isn't installed.
"""

import asyncio

import pytest

pytest.importorskip("pipecat.processors.frameworks.strands_agents", exc_type=ImportError)

from strands import Agent  # noqa: E402
from strands.models import Model  # noqa: E402
from strands.multiagent import GraphBuilder  # noqa: E402

from pipecat.frames.frames import (  # noqa: E402
    ErrorFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    MetricsFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData  # noqa: E402
from pipecat.pipeline.worker import PipelineParams  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.frameworks.strands_agents import StrandsAgentsProcessor  # noqa: E402
from pipecat.tests.utils import WaitUntilFrame, run_test  # noqa: E402


class _FakeModel(Model):
    """A model whose every call answers "Answer" and uses ``tokens`` input tokens and one output."""

    def __init__(self, tokens: int, cache: dict[str, int] | None = None, before_answer=None):
        self.usage = {
            "inputTokens": tokens,
            "outputTokens": 1,
            "totalTokens": tokens + 1 + sum((cache or {}).values()),
            **(cache or {}),
        }
        self.before_answer = before_answer

    def get_config(self):
        return {}

    def update_config(self, **model_config):
        pass

    def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError

    async def stream(self, *args, **kwargs):
        if self.before_answer:
            await self.before_answer()
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": "Answer"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": self.usage, "metrics": {"latencyMs": 1}}}


def _agent(tokens: int, **kwargs) -> Agent:
    return Agent(model=_FakeModel(tokens, **kwargs), callback_handler=None)


def _graph(first, second, loop_until: int = 0):
    """Build a graph running ``first`` then ``second``, until ``loop_until`` nodes have run."""
    builder = GraphBuilder()
    builder.add_node(first, "first")
    builder.add_node(second, "second")
    builder.add_edge("first", "second")
    builder.add_edge("second", "first", condition=lambda state: state.execution_count < loop_until)
    builder.set_entry_point("first")
    builder.set_max_node_executions(10)
    return builder.build()


def _turn() -> LLMContextFrame:
    return LLMContextFrame(LLMContext(messages=[{"role": "user", "content": "Hi"}]))


async def _run(processor: StrandsAgentsProcessor, frames_to_send: list):
    return await run_test(
        processor,
        frames_to_send=frames_to_send,
        pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )


def _usage(frames) -> list:
    return [
        data.value
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, LLMUsageMetricsData)
    ]


@pytest.mark.asyncio
async def test_agent_reports_each_turn_with_its_cache_tokens():
    """Each turn reports its own tokens, with those read from and written to the cache."""
    agent = _agent(100, cache={"cacheReadInputTokens": 30, "cacheWriteInputTokens": 20})

    down_frames, _ = await _run(StrandsAgentsProcessor(agent=agent), [_turn(), _turn()])

    usage = _usage(down_frames)
    assert [tokens.prompt_tokens for tokens in usage] == [100, 100]
    assert [tokens.completion_tokens for tokens in usage] == [1, 1]
    assert [tokens.total_tokens for tokens in usage] == [151, 151]
    assert [tokens.cache_read_input_tokens for tokens in usage] == [30, 30]
    assert [tokens.cache_creation_input_tokens for tokens in usage] == [20, 20]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("build_graph", "turn_tokens"),
    [
        pytest.param(lambda: _graph(_agent(100), _agent(10)), [100, 10], id="two-nodes"),
        pytest.param(
            lambda: _graph(_agent(100), _agent(10), loop_until=4), [100, 10, 100, 10], id="loop"
        ),
        pytest.param(
            lambda: _graph(_agent(1000), _graph(_agent(100), _agent(10))),
            [1000, 100, 10],
            id="nested-graph",
        ),
    ],
)
async def test_graph_reports_every_model_call_of_each_turn(build_graph, turn_tokens):
    """A turn reports what each node that ran used, and nothing from the turn before."""
    processor = StrandsAgentsProcessor(graph=build_graph(), graph_exit_node="second")

    down_frames, _ = await _run(processor, [_turn(), _turn()])

    assert [tokens.prompt_tokens for tokens in _usage(down_frames)] == turn_tokens * 2
    assert "Answer" in [frame.text for frame in down_frames if isinstance(frame, LLMTextFrame)]


@pytest.mark.asyncio
async def test_graph_reports_nodes_that_ran_before_a_failure():
    """A turn that fails in its second node still reports the first node's tokens."""

    async def fail():
        raise RuntimeError("Model unavailable")

    graph = _graph(_agent(100), _agent(10, before_answer=fail))

    down_frames, up_frames = await _run(
        StrandsAgentsProcessor(graph=graph, graph_exit_node="second"), [_turn()]
    )

    assert [tokens.prompt_tokens for tokens in _usage(down_frames)] == [100]
    assert any(isinstance(frame, ErrorFrame) for frame in up_frames)


@pytest.mark.asyncio
async def test_graph_reports_nodes_that_ran_before_an_interruption():
    """A turn interrupted in its second node still reports the first node's tokens."""
    second_node_started = asyncio.Event()

    async def hang():
        second_node_started.set()
        await asyncio.Event().wait()

    graph = _graph(_agent(100), _agent(10, before_answer=hang))

    down_frames, _ = await _run(
        StrandsAgentsProcessor(graph=graph, graph_exit_node="second"),
        [_turn(), WaitUntilFrame(second_node_started.is_set), InterruptionFrame()],
    )

    assert [tokens.prompt_tokens for tokens in _usage(down_frames)] == [100]
