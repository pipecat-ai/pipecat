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

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from pipecat.frames.frames import LLMFullResponseStartFrame, LLMMessagesAppendFrame
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService


class OpenAIProtocolAppendedMessageTests:
    """The checks for each service that speaks the OpenAI realtime protocol.

    Each service has its own module and its own event models, so the suite runs
    once per service.
    """

    # The content type the service's API takes for an assistant message's text.
    assistant_content_type = "output_text"
    # The role of the item the service makes for a system or a developer message.
    system_message_item_role = "system"

    def _build_service(self):
        raise NotImplementedError

    def setUp(self):
        self.service = self._build_service()
        self.service.send_client_event = AsyncMock()
        self.service._api_session_ready = True
        self.service._llm_needs_conversation_setup = False

    async def _api_reports_item(self, item):
        """Have the API report an item it added to the conversation."""
        await self.service._handle_evt_conversation_item_added(SimpleNamespace(item=item))

    async def _append(self, role: str):
        await self.service._handle_messages_append(
            LLMMessagesAppendFrame(messages=[{"role": role, "content": "Hello!"}])
        )
        (event,) = [c.args[0] for c in self.service.send_client_event.call_args_list]
        return event.item

    async def test_an_appended_assistant_message_goes_in_as_the_assistants_text(self):
        item = await self._append("assistant")

        self.assertEqual(item.role, "assistant")
        self.assertEqual(item.content[0].type, self.assistant_content_type)

    async def test_an_appended_user_message_goes_in_as_input_text(self):
        item = await self._append("user")

        self.assertEqual(item.role, "user")
        self.assertEqual(item.content[0].type, "input_text")

    async def test_an_appended_system_or_developer_message_gets_the_services_item_role(self):
        for role in ("system", "developer"):
            with self.subTest(role=role):
                self.service.send_client_event.reset_mock()
                item = await self._append(role)

                self.assertEqual(item.role, self.system_message_item_role)
                self.assertEqual(item.content[0].type, "input_text")

    async def test_an_appended_assistant_message_does_not_start_a_response(self):
        self.service.push_frame = AsyncMock()
        item = await self._append("assistant")

        # The API reports every item it adds, this one included.
        await self._api_reports_item(item)

        pushed = [c.args[0] for c in self.service.push_frame.call_args_list]
        self.assertFalse(any(isinstance(f, LLMFullResponseStartFrame) for f in pushed))


class TestOpenAIRealtimeAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    def _build_service(self):
        return OpenAIRealtimeLLMService(api_key="test")


class TestGrokRealtimeAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    # Grok doesn't answer a "system" item that a conversation ends on.
    system_message_item_role = "user"

    def _build_service(self):
        from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService

        return GrokRealtimeLLMService(api_key="test")


class TestInworldRealtimeAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    # With a Gemini model, Inworld fails on a conversation that holds only "system" items.
    system_message_item_role = "user"

    def _build_service(self):
        from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService

        return InworldRealtimeLLMService(api_key="test")


class TestAzureVoiceLiveAppendedMessages(
    OpenAIProtocolAppendedMessageTests, unittest.IsolatedAsyncioTestCase
):
    assistant_content_type = "text"

    def _build_service(self):
        from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService

        return AzureVoiceLiveLLMService(
            api_key="test", endpoint="https://my-resource.services.ai.azure.com"
        )

    async def _api_reports_item(self, item):
        await self.service._handle_evt_conversation_item_created(SimpleNamespace(item=item))
