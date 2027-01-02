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

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InputTextRawFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    StartFrame,
    TextType,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


async def _keeps_running(params: FunctionCallParams):
    """A tool that keeps running: the tests push its results themselves."""
    await asyncio.Event().wait()


class FakeUltravoxSocket:
    """An open Ultravox call that records the messages sent and receives what a test feeds."""

    def __init__(self):
        self.sent: list[dict] = []
        self._messages: asyncio.Queue[str | None] = asyncio.Queue()
        self._idle = asyncio.Event()

    async def feed(self, message: dict):
        """Hand the service a message and wait until it has handled it."""
        self._idle.clear()
        self._messages.put_nowait(json.dumps(message))
        await asyncio.wait_for(self._idle.wait(), timeout=5)

    def of_type(self, message_type: str) -> list[dict]:
        return [m for m in self.sent if m["type"] == message_type]

    async def send(self, message: str | bytes):
        if isinstance(message, str):
            self.sent.append(json.loads(message))

    async def close(self):
        self._messages.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if self._messages.empty():
            self._idle.set()
        message = await self._messages.get()
        if message is None:
            raise StopAsyncIteration
        return message


class TestUltravoxUserTranscripts(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        mod = pytest.importorskip("pipecat.services.ultravox.llm")
        self.service = mod.UltravoxRealtimeLLMService(
            params=mod.JoinUrlInputParams(join_url="wss://ultravox.test/call"),
        )
        self.service.register_function("get_weather", _keeps_running, cancel_on_interruption=False)
        self.socket = FakeUltravoxSocket()
        self.frames: list[Frame] = []

        @self.service.event_handler("on_before_push_frame")
        async def on_before_push_frame(service, frame):
            self.frames.append(frame)

        async def connect(url):
            return self.socket

        task_manager = TaskManager()
        # A function call reads its resources from the pipeline worker.
        await self.service.setup(
            frame_processor_setup(
                task_manager,
                pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None),
            )
        )
        self.addAsyncCleanup(self._clean_up, task_manager)
        with patch(
            "pipecat.services.ultravox.llm.websocket_client", SimpleNamespace(connect=connect)
        ):
            await self.service.process_frame(StartFrame(), FrameDirection.DOWNSTREAM)

    async def _clean_up(self, task_manager: TaskManager):
        await self.service.cleanup()
        for task in list(task_manager.current_tasks()):
            await task_manager.cancel_task(task)

    async def _report_user_transcript(self, text: str):
        await self.socket.feed({"type": "transcript", "role": "user", "final": True, "text": text})

    async def _report_back_sent_texts(self):
        """Report each text the service sent as a user transcript, as Ultravox does."""
        texts = [message["text"] for message in self.socket.of_type("user_text_message")]
        self.assertTrue(texts)
        for text in texts:
            await self._report_user_transcript(text)

    def _transcriptions(self) -> list[str]:
        return [frame.text for frame in self.frames if isinstance(frame, TranscriptionFrame)]

    def _function_call_result(self, *, is_final: bool) -> FunctionCallResultFrame:
        return FunctionCallResultFrame(
            function_name="get_weather",
            tool_call_id="call-1",
            arguments={},
            result={"temperature": 72},
            properties=FunctionCallResultProperties(is_final=is_final),
        )

    async def test_voice_agent_transcript_is_a_spoken_word(self):
        await self.socket.feed(
            {"type": "transcript", "role": "agent", "medium": "voice", "delta": "Hello"}
        )

        (word,) = [f for f in self.frames if isinstance(f, AggregatedTextFrame)]
        self.assertIsInstance(word, TTSTextFrame)
        self.assertEqual(word.text, "Hello")
        self.assertEqual(word.text_type, TextType.WORD)
        self.assertTrue(word.will_be_spoken)

    async def test_what_the_user_said_is_pushed(self):
        await self._report_user_transcript("What's the weather?")

        self.assertEqual(self._transcriptions(), ["What's the weather?"])

    async def test_input_text_is_pushed(self):
        await self.service.process_frame(
            InputTextRawFrame(text="What's the weather?"), FrameDirection.DOWNSTREAM
        )
        await self._report_back_sent_texts()

        self.assertEqual(self._transcriptions(), ["What's the weather?"])

    async def test_an_appended_message_is_not_pushed(self):
        await self.service.process_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": "What's the weather?"}], run_llm=True
            ),
            FrameDirection.DOWNSTREAM,
        )
        await self._report_back_sent_texts()

        self.assertEqual(self._transcriptions(), [])

    async def test_a_function_call_result_is_not_pushed(self):
        await self.service.process_frame(
            LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
        )
        # An async call: its result goes in as user-side text.
        await self.socket.feed(
            {
                "type": "client_tool_invocation",
                "toolName": "get_weather",
                "invocationId": "call-1",
                "parameters": {},
            }
        )

        for is_final in (False, True):
            with self.subTest(is_final=is_final):
                self.socket.sent.clear()

                await self.service.push_frame(self._function_call_result(is_final=is_final))
                await self._report_back_sent_texts()

                self.assertEqual(self._transcriptions(), [])


if __name__ == "__main__":
    unittest.main()
