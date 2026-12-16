"""Regression cases using Pipecat's real context and frame classes."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from hydradb_grounding import HydraGroundingProcessor

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection


@pytest.mark.parametrize("ids", [[], [2, 3]])
def test_grounding_is_turn_local(ids):
    async def run():
        lookup = AsyncMock()
        lookup.lookup.return_value = ids
        processor = HydraGroundingProcessor(lookup, 1)
        processor.push_frame = AsyncMock()
        context = LLMContext(messages=[{"role": "user", "content": "Which dependencies?"}])
        original = LLMContextFrame(context=context)
        await processor.process_frame(original, FrameDirection.DOWNSTREAM)
        forwarded, direction = processor.push_frame.call_args.args
        assert direction == FrameDirection.DOWNSTREAM
        assert len(context.get_messages()) == 1
        lookup.lookup.assert_awaited_once_with(1)
        if ids:
            assert forwarded is not original
            assert "[2, 3]" in forwarded.context.get_messages()[-1]["content"]
            assert forwarded.context.get_messages()[-1]["role"] == "user"
        else:
            assert forwarded is original

    asyncio.run(run())


def test_speculative_frame_does_not_query():
    async def run():
        lookup = AsyncMock()
        processor = HydraGroundingProcessor(lookup, 1)
        processor.push_frame = AsyncMock()
        context = LLMContext(messages=[{"role": "user", "content": "Which dependencies?"}])
        frame = LLMContextFrame(context=context, speculation=True)
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        lookup.lookup.assert_not_awaited()
        processor.push_frame.assert_awaited_once_with(frame, FrameDirection.DOWNSTREAM)

    asyncio.run(run())
