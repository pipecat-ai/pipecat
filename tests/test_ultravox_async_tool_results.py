#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Ultravox delivers a tool's result once, on the channel its call is on.

An async call gets a placeholder ``client_tool_result`` as soon as Ultravox
invokes it, so its actual result reaches the model as user-side text. A
synchronous call's result goes out as the ``client_tool_result`` itself.
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pipecat.frames.frames import FunctionCallResultFrame, LLMContextFrame, StartFrame
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

RESULT = '{"temperature": 72}'
ASYNC_RESULT_TEXT = '[Async tool result for tool_call_id=call-1] {"temperature": 72}'


def _result(tool_call_id: str) -> FunctionCallResultFrame:
    return FunctionCallResultFrame(
        function_name="get_weather",
        tool_call_id=tool_call_id,
        arguments={},
        result={"temperature": 72},
    )


async def _keeps_running(params: FunctionCallParams):
    """A tool that keeps running: the tests push its result themselves."""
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


class TestUltravoxToolResultDelivery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        mod = pytest.importorskip("pipecat.services.ultravox.llm")
        self.service = mod.UltravoxRealtimeLLMService(
            params=mod.JoinUrlInputParams(join_url="wss://ultravox.test/call"),
        )
        self.service.register_function("get_weather", _keeps_running, cancel_on_interruption=False)
        self.socket = FakeUltravoxSocket()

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

    async def _invoke_async_tool(self):
        """Have Ultravox invoke the async tool, which gets its placeholder result at once."""
        await self.socket.feed(
            {
                "type": "client_tool_invocation",
                "toolName": "get_weather",
                "invocationId": "call-1",
                "parameters": {},
            }
        )
        (placeholder,) = self.socket.of_type("client_tool_result")
        self.assertEqual(placeholder["invocationId"], "call-1")
        self.socket.sent.clear()

    async def _push(
        self, context: LLMContext, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ):
        await self.service.process_frame(LLMContextFrame(context=context), direction)

    def _tool_result(self, tool_call_id: str, content: str) -> dict:
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}

    async def test_sync_result_is_sent_as_client_tool_result(self):
        await self.service.push_frame(_result("call-1"))

        self.assertEqual(
            self.socket.sent,
            [{"type": "client_tool_result", "invocationId": "call-1", "result": RESULT}],
        )

    async def test_async_result_is_sent_as_user_text(self):
        # The placeholder already answered the invocation on Ultravox's side.
        await self._invoke_async_tool()

        await self.service.push_frame(_result("call-1"))

        self.assertEqual(
            self.socket.sent, [{"type": "user_text_message", "text": ASYNC_RESULT_TEXT}]
        )

    async def test_a_result_the_context_records_is_not_sent_again(self):
        await self._invoke_async_tool()
        context = LLMContext()
        await self._push(context)
        await self.service.push_frame(_result("call-1"))

        # The assistant aggregator records the result as the call's tool
        # message, or as an async-tool message once the conversation has
        # moved on.
        context.add_message(self._tool_result("call-1", RESULT))
        await self._push(context, FrameDirection.UPSTREAM)
        context.add_message(async_tool_messages.build_final_result_message("call-1", RESULT))
        await self._push(context, FrameDirection.UPSTREAM)

        self.assertEqual(
            self.socket.sent, [{"type": "user_text_message", "text": ASYNC_RESULT_TEXT}]
        )

    async def test_a_result_the_first_context_brings_with_it_is_not_sent(self):
        # It belongs to a call made before this one started.
        context = LLMContext(messages=[self._tool_result("call-0", RESULT)])

        await self._push(context)

        self.assertEqual(self.socket.sent, [])
