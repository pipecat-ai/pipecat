#
# Copyright (c) 2026, Daily
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for NVIDIA NIM LLM service behavior."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    MetricsFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.tests.utils import run_test


class _FakeStream:
    """Minimal asynchronous completion stream for service tests."""

    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk

    async def close(self):
        pass


class _FakeClient:
    """An OpenAI client that streams the same chunks for every request."""

    def __init__(self, chunks):
        async def create(**kwargs):
            return _FakeStream(chunks)

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    async def close(self):
        pass


def _reasoning_chunk(*, reasoning_content: str | None, content: str | None):
    """Build an OpenAI-compatible chunk containing NVIDIA reasoning output."""
    return SimpleNamespace(
        usage=None,
        model=None,
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    reasoning_content=reasoning_content,
                    content=content,
                    tool_calls=None,
                )
            )
        ],
    )


async def _run(chunk) -> list:
    """Complete a context against a stream of one chunk and return the response's frames."""
    with patch.object(NvidiaLLMService, "create_client", return_value=_FakeClient([chunk])):
        service = NvidiaLLMService(
            api_key="test-key",
            settings=NvidiaLLMService.Settings(model="test-model"),
        )
    context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
    down_frames, _ = await run_test(
        service,
        frames_to_send=[LLMContextFrame(context)],
        pipeline_params=PipelineParams(enable_metrics=True),
    )
    # The service reports zeroed metrics at start, before the response.
    types = [type(frame) for frame in down_frames]
    return list(down_frames[types.index(LLMFullResponseStartFrame) :])


def _ttfb_indexes(frames) -> list[int]:
    return [
        index
        for index, frame in enumerate(frames)
        if isinstance(frame, MetricsFrame)
        and any(isinstance(data, TTFBMetricsData) for data in frame.data)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning_content", "content"),
    [
        pytest.param("Let me think.", None, id="reasoning-content"),
        pytest.param(None, "<think>Let me think.</think>Answer", id="think-tags"),
    ],
)
async def test_reasoning_output_reports_ttfb_before_thought_frames(reasoning_content, content):
    """Reasoning is observable only after its TTFB metric is reported."""
    frames = await _run(_reasoning_chunk(reasoning_content=reasoning_content, content=content))

    ttfb_indexes = _ttfb_indexes(frames)
    thought_start = next(i for i, f in enumerate(frames) if isinstance(f, LLMThoughtStartFrame))
    assert len(ttfb_indexes) == 1
    assert ttfb_indexes[0] < thought_start


@pytest.mark.asyncio
async def test_non_reasoning_output_reports_ttfb_without_thought_frames():
    """A normal response reports TTFB without emitting thought frames."""
    frames = await _run(_reasoning_chunk(reasoning_content=None, content="Answer"))

    assert len(_ttfb_indexes(frames)) == 1
    assert not any(
        isinstance(frame, (LLMThoughtStartFrame, LLMThoughtTextFrame, LLMThoughtEndFrame))
        for frame in frames
    )
    assert [frame.text for frame in frames if isinstance(frame, LLMTextFrame)] == ["Answer"]
