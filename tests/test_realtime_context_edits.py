#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Realtime services handle a context edit as its frame passes through them.

A speech-to-speech service puts an ``LLMContextRealtimePatch`` on an
``LLMMessagesAppendFrame``, an ``LLMMessagesUpdateFrame`` or an
``LLMMessagesTransformFrame``, for the ``LLMContext`` to apply. A session that
starts after the edit starts with it.
"""

import json
import unittest
from unittest.mock import AsyncMock

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMContextRealtimePreSeedFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService


class TestOpenAIRealtimeContextEdits(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = OpenAIRealtimeLLMService(api_key="test")
        self.service.send_client_event = AsyncMock()
        self.service.push_frame = AsyncMock()
        self.service._api_session_ready = True

    async def _process(self, frame):
        await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)

    def _sent(self) -> list:
        return [c.args[0] for c in self.service.send_client_event.call_args_list]

    async def _set_up_conversation(self, messages: list):
        """Run the session's first context frame, which sets the conversation up."""
        await self._process(LLMContextFrame(context=LLMContext(messages)))
        self.service.send_client_event.reset_mock()

    async def _conversation_set_up_after(self, context: LLMContext, edit) -> str:
        """Run a session whose first context frame follows a context edit.

        Returns the conversation items the service sets the session up with,
        as JSON.
        """
        for frame in (
            LLMContextRealtimePreSeedFrame(context=context),
            edit,
            LLMContextFrame(context=context),
        ):
            await self._process(frame)
        return json.dumps([e.item.model_dump() for e in self._sent() if hasattr(e, "item")])

    async def test_an_append_before_the_conversation_is_set_up_still_carries_a_patch(self):
        frame = LLMMessagesAppendFrame(
            messages=[{"role": "developer", "content": "The order has shipped."}]
        )

        await self._process(frame)

        self.assertEqual(self._sent(), [])
        self.assertEqual(frame.realtime_patch.appends, frame.messages)

    async def test_an_update_carries_a_patch_and_sends_nothing(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        frame = LLMMessagesUpdateFrame(messages=[{"role": "developer", "content": "Start over."}])

        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [question])
        self.assertEqual(self._sent(), [])

    async def test_a_transform_carries_a_patch_and_sends_nothing(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        frame = LLMMessagesTransformFrame(transform=lambda messages: [])

        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [question])
        self.assertEqual(self._sent(), [])

    async def test_an_update_ahead_of_the_first_context_is_in_the_conversation_set_up(self):
        question = {"role": "user", "content": "What's the weather?"}
        context = LLMContext([question])
        update = LLMMessagesUpdateFrame(messages=[{"role": "user", "content": "Tell me a joke."}])

        items = await self._conversation_set_up_after(context, update)

        self.assertIn("Tell me a joke.", items)
        self.assertNotIn("What's the weather?", items)
        self.assertEqual(context.get_messages(), [question])

    async def test_an_append_ahead_of_the_first_context_is_in_the_conversation_set_up(self):
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])
        append = LLMMessagesAppendFrame(
            messages=[{"role": "developer", "content": "The order has shipped."}]
        )

        items = await self._conversation_set_up_after(context, append)

        self.assertIn("What's the weather?", items)
        self.assertIn("The order has shipped.", items)


if __name__ == "__main__":
    unittest.main()
