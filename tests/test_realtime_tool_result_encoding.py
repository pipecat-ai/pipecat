#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A function call's result reaches the API JSON-encoded once.

The realtime LLM services must not encode the result's JSON again with another
`json.dumps()` (which would turn `{"temp": 72}` into the string literal
`"{\\"temp\\": 72}"`).
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import FunctionCallResultFrame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

SESSION_UPDATED = {"type": "session.updated", "event_id": "ev_session", "session": {}}


async def _keeps_running(params: FunctionCallParams):
    """A tool that keeps running: the tests push its result themselves."""
    await asyncio.Event().wait()


class FakeRealtimeSocket:
    """Stands in for the provider's WebSocket.

    Records what the service sends and hands it the server events a test
    feeds, one at a time.
    """

    def __init__(self):
        self.sent: list[dict] = []
        self._events: asyncio.Queue[str | None] = asyncio.Queue()
        self._idle = asyncio.Event()

    async def receive(self, event: dict):
        """Hand the service a server event and wait until it has handled it."""
        self._idle.clear()
        self._events.put_nowait(json.dumps(event))
        await asyncio.wait_for(self._idle.wait(), timeout=5)

    async def send(self, message: str):
        self.sent.append(json.loads(message))

    async def close(self):
        self._events.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._events.empty():
            self._idle.set()
        message = await self._events.get()
        if message is None:
            raise StopAsyncIteration
        return message


class RealtimeToolResultEncodingTests:
    """The checks for each service, which builds its own result events."""

    module: str
    # The event the API reports an item it added to the conversation with.
    item_added_event_type = "conversation.item.added"

    def _build_service(self):
        raise NotImplementedError

    async def asyncSetUp(self):
        self.service = self._build_service()
        self.service.register_function("get_weather", _keeps_running)
        self.socket = FakeRealtimeSocket()
        # A function call reads its resources from the pipeline worker.
        setup = frame_processor_setup(
            TaskManager(), pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None)
        )
        with patch(f"{self.module}.websocket_connect", AsyncMock(return_value=self.socket)):
            await self.service.setup(setup)
        self.addAsyncCleanup(self.service.cleanup)
        await self.socket.receive(SESSION_UPDATED)
        self.context = LLMContext()
        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        # The model calls the tool, so the API is waiting on the call's result.
        await self.socket.receive(
            {
                "type": self.item_added_event_type,
                "event_id": "ev_added",
                "item": {
                    "id": "item_call",
                    "type": "function_call",
                    "call_id": "call_123",
                    "name": "get_weather",
                    "arguments": "{}",
                },
            }
        )
        await self.socket.receive(
            {
                "type": "response.function_call_arguments.done",
                "event_id": "ev_arguments",
                "response_id": "resp_1",
                "item_id": "item_call",
                "output_index": 0,
                "call_id": "call_123",
                "name": "get_weather",
                "arguments": "{}",
            }
        )

    async def _sent_output(self, result) -> str:
        """The output the service sends for a function call's result."""
        await self.service.push_frame(
            FunctionCallResultFrame(
                function_name="get_weather", tool_call_id="call_123", arguments={}, result=result
            )
        )
        (item,) = [
            e["item"]
            for e in self.socket.sent
            if e.get("item", {}).get("type") == "function_call_output"
        ]
        self.assertEqual(item["call_id"], "call_123")
        return item["output"]

    async def test_a_result_is_sent_json_encoded_once(self):
        self.assertEqual(await self._sent_output({"temperature": 72}), '{"temperature": 72}')


class TestOpenAIRealtimeToolResultEncoding(
    RealtimeToolResultEncodingTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.openai.realtime.llm"

    def _build_service(self):
        return OpenAIRealtimeLLMService(api_key="test")

    async def test_a_call_with_no_result_is_answered_with_the_completed_sentinel(self):
        self.assertEqual(await self._sent_output(None), "COMPLETED")


class TestInworldRealtimeToolResultEncoding(
    RealtimeToolResultEncodingTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.inworld.realtime.llm"

    def _build_service(self):
        return InworldRealtimeLLMService(api_key="test")


class TestAzureVoiceLiveToolResultEncoding(
    RealtimeToolResultEncodingTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.azure.voice_live.llm"
    item_added_event_type = "conversation.item.created"

    def _build_service(self):
        return AzureVoiceLiveLLMService(
            endpoint="https://my-resource.services.ai.azure.com", api_key="test"
        )

    async def _sent_output(self, result) -> str:
        """The output the service sends for a function call's result the context records."""
        self.context.add_message(
            {"role": "tool", "tool_call_id": "call_123", "content": json.dumps(result)}
        )
        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        (item,) = [
            e["item"]
            for e in self.socket.sent
            if e.get("item", {}).get("type") == "function_call_output"
        ]
        self.assertEqual(item["call_id"], "call_123")
        return item["output"]


class TestXAIRealtimeToolResultEncoding(
    RealtimeToolResultEncodingTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.xai.realtime.llm"

    def _build_service(self):
        return GrokRealtimeLLMService(api_key="test")


if __name__ == "__main__":
    unittest.main()
