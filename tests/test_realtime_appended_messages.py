#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Realtime services put an appended message into their provider's conversation.

A speech-to-speech service adds each message of an ``LLMMessagesAppendFrame``
to the provider's conversation as an item, with the message's role and the
content type the provider's API takes for that role.
"""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

SESSION_UPDATED = {"type": "session.updated", "event_id": "ev_session", "session": {}}

RESPONSE = {"id": "resp_1", "object": "realtime.response", "status": "completed", "output": []}

RESPONSE_DONE = {"type": "response.done", "event_id": "ev_done", "response": RESPONSE}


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


class OpenAIProtocolAppendedMessageTests:
    """The checks for each service that speaks the OpenAI realtime protocol.

    Each service has its own module and its own event models, so the suite runs
    once per service.
    """

    module: str
    # The content type the service's API takes for an assistant message's text.
    assistant_content_type = "output_text"
    # The role of the item the service makes for a system or a developer message.
    system_message_item_role = "system"

    def _build_service(self):
        raise NotImplementedError

    async def asyncSetUp(self):
        self.service = self._build_service()
        self.socket = FakeRealtimeSocket()
        with patch(f"{self.module}.websocket_connect", AsyncMock(return_value=self.socket)):
            await self.service.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(self.service.cleanup)

        self.pushed = []

        @self.service.event_handler("on_before_push_frame")
        async def on_before_push_frame(service, frame):
            self.pushed.append(frame)

        # The session is set up, and the first context sets up the conversation
        # and gets a response.
        await self.socket.receive(SESSION_UPDATED)
        await self.service.process_frame(
            LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
        )
        await self.socket.receive(RESPONSE_DONE)
        self.socket.sent.clear()
        self.pushed.clear()

    async def _api_reports_item(self, item: dict):
        """Have the API report an item it added to the conversation."""
        await self.socket.receive(
            {"type": "conversation.item.added", "event_id": "ev_added", "item": item}
        )

    async def _append(self, role: str) -> dict:
        await self.service.process_frame(
            LLMMessagesAppendFrame(messages=[{"role": role, "content": "Hello!"}]),
            FrameDirection.DOWNSTREAM,
        )
        (event,) = self.socket.sent
        return event["item"]

    async def test_an_appended_assistant_message_goes_in_as_the_assistants_text(self):
        item = await self._append("assistant")

        self.assertEqual(item["role"], "assistant")
        self.assertEqual(item["content"][0]["type"], self.assistant_content_type)

    async def test_an_appended_user_message_goes_in_as_input_text(self):
        item = await self._append("user")

        self.assertEqual(item["role"], "user")
        self.assertEqual(item["content"][0]["type"], "input_text")

    async def test_an_appended_system_or_developer_message_gets_the_services_item_role(self):
        for role in ("system", "developer"):
            with self.subTest(role=role):
                self.socket.sent.clear()
                item = await self._append(role)

                self.assertEqual(item["role"], self.system_message_item_role)
                self.assertEqual(item["content"][0]["type"], "input_text")

    async def test_an_appended_assistant_message_does_not_start_a_response(self):
        item = await self._append("assistant")

        # The API reports every item it adds, this one included.
        await self._api_reports_item(item)

        self.assertFalse(any(isinstance(f, LLMFullResponseStartFrame) for f in self.pushed))


class TestOpenAIRealtimeAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.openai.realtime.llm"

    def _build_service(self):
        return OpenAIRealtimeLLMService(api_key="test")


class TestGrokRealtimeAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.xai.realtime.llm"
    # Grok doesn't answer a "system" item that a conversation ends on.
    system_message_item_role = "user"

    def _build_service(self):
        return GrokRealtimeLLMService(api_key="test")


class TestAzureVoiceLiveAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.azure.voice_live.llm"
    assistant_content_type = "text"

    def _build_service(self):
        return AzureVoiceLiveLLMService(
            api_key="test", endpoint="https://my-resource.services.ai.azure.com"
        )

    async def _api_reports_item(self, item: dict):
        await self.socket.receive(
            {"type": "conversation.item.created", "event_id": "ev_created", "item": item}
        )


class TestInworldRealtimeAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.inworld.realtime.llm"
    # With a Gemini model, Inworld fails on a conversation that holds only "system" items.
    system_message_item_role = "user"

    def _build_service(self):
        return InworldRealtimeLLMService(api_key="test")
