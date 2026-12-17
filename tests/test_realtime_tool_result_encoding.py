#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The context aggregator stores tool call results as already JSON-encoded
strings. The realtime LLM services must send that string to the API unchanged,
not re-encode it with another `json.dumps()` (which would turn
`{"temp": 72}` into the string literal `"{\\"temp\\": 72}"`).
"""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

ALREADY_ENCODED = '{"temperature": 72}'


class FakeRealtimeSocket:
    """Stands in for the provider's WebSocket: records what the service sends."""

    def __init__(self):
        self.sent: list[dict] = []
        self._closed = asyncio.Event()

    async def send(self, message: str):
        self.sent.append(json.loads(message))

    async def close(self):
        self._closed.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self._closed.wait()
        raise StopAsyncIteration


class RealtimeToolResultEncodingTests:
    """The checks for each service, which builds its own result events."""

    module: str

    def _build_service(self):
        raise NotImplementedError

    async def asyncSetUp(self):
        self.service = self._build_service()
        self.socket = FakeRealtimeSocket()
        with patch(f"{self.module}.websocket_connect", AsyncMock(return_value=self.socket)):
            await self.service.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(self.service.cleanup)
        self.context = LLMContext()
        await self._push_context()

    async def _push_context(self):
        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )

    async def _sent_output(self, content: str) -> str:
        """The output the service sends for a tool result the context records."""
        self.context.add_message({"role": "tool", "tool_call_id": "call_123", "content": content})
        await self._push_context()
        (item,) = [
            e["item"]
            for e in self.socket.sent
            if e.get("item", {}).get("type") == "function_call_output"
        ]
        self.assertEqual(item["call_id"], "call_123")
        return item["output"]

    async def test_send_tool_result_passes_through_pre_encoded_json(self):
        self.assertEqual(await self._sent_output(ALREADY_ENCODED), ALREADY_ENCODED)


class TestOpenAIRealtimeToolResultEncoding(
    RealtimeToolResultEncodingTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.openai.realtime.llm"

    def _build_service(self):
        return OpenAIRealtimeLLMService(api_key="test")

    async def test_send_tool_result_preserves_completed_sentinel(self):
        self.assertEqual(await self._sent_output("COMPLETED"), "COMPLETED")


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

    def _build_service(self):
        return AzureVoiceLiveLLMService(
            endpoint="https://my-resource.services.ai.azure.com", api_key="test"
        )


class TestXAIRealtimeToolResultEncoding(
    RealtimeToolResultEncodingTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.xai.realtime.llm"

    def _build_service(self):
        return GrokRealtimeLLMService(api_key="test")


if __name__ == "__main__":
    unittest.main()
