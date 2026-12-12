#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Ultravox pushes a ``TranscriptionFrame`` only for what the context wouldn't otherwise get.

That is what the user said, and ``InputTextRawFrame`` text. Ultravox reports
every text the service sends it as a user transcript, including an appended
message and a function call result, which reach the context through their own
frames.
"""

import unittest
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import (
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InputTextRawFrame,
    LLMMessagesAppendFrame,
    TranscriptionFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection


class TestUltravoxUserTranscripts(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        mod = pytest.importorskip("pipecat.services.ultravox.llm")
        self.service = mod.UltravoxRealtimeLLMService(
            params=mod.OneShotInputParams(api_key="test-key", system_prompt="test"),
        )
        self.service._socket = object()
        self.service._send = AsyncMock()
        self.service.push_frame = AsyncMock()

    async def _report_back_sent_texts(self):
        """Report each text the service sent as a user transcript, as Ultravox does."""
        texts = [
            call.args[0]["text"]
            for call in self.service._send.call_args_list
            if call.args[0]["type"] == "user_text_message"
        ]
        self.assertTrue(texts)
        for text in texts:
            await self.service._handle_user_transcript(text)

    def _transcriptions(self) -> list[str]:
        return [
            call.args[0].text
            for call in self.service.push_frame.call_args_list
            if isinstance(call.args[0], TranscriptionFrame)
        ]

    def _function_call_result(self, *, is_final: bool) -> FunctionCallResultFrame:
        return FunctionCallResultFrame(
            function_name="get_weather",
            tool_call_id="call-1",
            arguments={},
            result={"temperature": 72},
            properties=FunctionCallResultProperties(is_final=is_final),
        )

    async def test_what_the_user_said_is_pushed(self):
        await self.service._handle_user_transcript("What's the weather?")

        self.assertEqual(self._transcriptions(), ["What's the weather?"])

    async def test_input_text_is_pushed(self):
        await self.service.process_frame(
            InputTextRawFrame(text="What's the weather?"), FrameDirection.DOWNSTREAM
        )
        await self._report_back_sent_texts()

        self.assertEqual(self._transcriptions(), ["What's the weather?"])

    async def test_an_appended_message_is_not_pushed(self):
        await self.service._handle_messages_append(
            LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": "What's the weather?"}], run_llm=True
            )
        )
        await self._report_back_sent_texts()

        self.assertEqual(self._transcriptions(), [])

    async def test_a_function_call_result_is_not_pushed(self):
        for is_final in (False, True):
            with self.subTest(is_final=is_final):
                self.service._send.reset_mock()
                await self.service._handle_context(LLMContext(), FrameDirection.DOWNSTREAM)
                # An async call: its result goes in as user-side text.
                self.service._started_placeholder_sent.add("call-1")

                await self.service._handle_function_call_result(
                    self._function_call_result(is_final=is_final)
                )
                await self._report_back_sent_texts()

                self.assertEqual(self._transcriptions(), [])


if __name__ == "__main__":
    unittest.main()
