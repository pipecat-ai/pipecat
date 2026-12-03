#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Function call cancellation across an LLM, an output transport and the aggregator."""

import asyncio
import unittest
from dataclasses import dataclass

from pipecat.frames.frames import (
    DataFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

SAMPLE_RATE = 16000


@dataclass
class _CallToolFrame(DataFrame):
    """Makes the LLM below call its tool, as a response ending in a tool call would."""


class _ToolCallingLLM(LLMService):
    """An LLM whose response, when asked, is one call to ``slow_tool``."""

    def __init__(self):
        super().__init__(
            settings=LLMSettings(
                model="test-model",
                system_instruction=None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
            )
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, _CallToolFrame):
            await self.run_function_calls(
                [
                    FunctionCallFromLLM(
                        function_name="slow_tool",
                        tool_call_id="call_1",
                        arguments={},
                        context=LLMContext(),
                    )
                ]
            )
        else:
            await self.push_frame(frame, direction)


class _PacedOutputTransport(BaseOutputTransport):
    """An output transport that plays audio in real time, as network transports do."""

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        await asyncio.sleep(len(frame.audio) / (frame.sample_rate * 2))
        return True


class _ArrivalRecorder(LLMAssistantAggregator):
    """Records the order in which a call's cancel and in-progress frames arrive."""

    def __init__(self, context: LLMContext):
        super().__init__(context)
        self.arrivals: list[type[Frame]] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, (FunctionCallCancelFrame, FunctionCallInProgressFrame)):
            self.arrivals.append(type(frame))
        await super().process_frame(frame, direction)


class TestFunctionCallCancelPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_overtaking_in_progress_frame_does_not_leave_call_in_progress(self):
        """The user interrupts while the speech before a tool call still plays.

        The call's in-progress frame waits behind that speech in the output
        transport, while its cancel, a system frame, goes straight through. The
        in-progress frame is uninterruptible, so it reaches the aggregator after
        the cancel, and must not leave the call in progress.
        """
        llm = _ToolCallingLLM()

        async def slow_tool(params: FunctionCallParams):
            await asyncio.sleep(10)
            await params.result_callback({"ok": True})

        llm.register_function("slow_tool", slow_tool)

        transport = _PacedOutputTransport(
            TransportParams(audio_out_enabled=True, audio_out_sample_rate=SAMPLE_RATE)
        )
        context = LLMContext()
        aggregator = _ArrivalRecorder(context)

        # One second of speech, then the tool call, interrupted while it plays.
        chunk = b"\x00" * (SAMPLE_RATE * 2 // 10)
        speech = [
            OutputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1)
            for _ in range(10)
        ]
        frames_to_send = [
            *speech,
            _CallToolFrame(),
            SleepFrame(sleep=0.3),
            InterruptionFrame(),
            SleepFrame(sleep=0.5),
        ]

        await run_test(Pipeline([llm, transport, aggregator]), frames_to_send=frames_to_send)

        self.assertEqual(
            aggregator.arrivals, [FunctionCallCancelFrame, FunctionCallInProgressFrame]
        )
        assert not aggregator.has_function_calls_in_progress
        self.assertEqual([m for m in context.messages if m.get("role") == "tool"], [])


if __name__ == "__main__":
    unittest.main()
