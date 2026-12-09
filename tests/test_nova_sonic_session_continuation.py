#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Session continuation state across a Nova Sonic reconnect.

``reset_conversation`` (also run when the response stream fails) disconnects
and reconnects with the pipeline's context. The history session continuation
hands to the next session must then hold each turn once, and a transition the
old session was waiting for must not carry over to the new one.

The service is imported with ``pytest.importorskip`` so the suite is skipped
rather than failing collection when the optional AWS dependencies aren't
installed.
"""

import asyncio
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection


class TestNovaSonicSessionContinuationReset(unittest.IsolatedAsyncioTestCase):
    def _service(self):
        mod = pytest.importorskip("pipecat.services.aws.nova_sonic.llm")
        service = mod.AWSNovaSonicLLMService(
            secret_access_key="test", access_key_id="test", region="us-east-1"
        )
        service.create_task = lambda coro, name=None: asyncio.get_running_loop().create_task(coro)
        service.cancel_task = AsyncMock()
        service._receive_task_handler = AsyncMock()

        stream = MagicMock()
        stream.input_stream.send = AsyncMock()
        stream.close = AsyncMock()
        client = MagicMock()
        client.invoke_model_with_bidirectional_stream = AsyncMock(return_value=stream)
        service.create_client = lambda: client
        service._wants_connection = True
        return mod, service

    async def test_reset_hands_off_each_turn_once(self):
        mod, service = self._service()
        context = LLMContext(
            messages=[
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
        )
        await service._start_connecting()
        await service._context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

        # A live turn, as the receive loop records it, also lands in the context.
        service._sc.on_content_end_user_final_text("What's the weather?")
        service._sc.on_content_end_assistant_final_text("Sunny.")
        context.add_messages(
            [
                {"role": "user", "content": "What's the weather?"},
                {"role": "assistant", "content": "Sunny."},
            ]
        )

        with patch.object(mod.asyncio, "sleep", AsyncMock()):
            await service.reset_conversation()

        self.assertEqual(
            service._sc._conversation_history,
            [
                {"role": "USER", "text": "Hi"},
                {"role": "ASSISTANT", "text": "Hello!"},
                {"role": "USER", "text": "What's the weather?"},
                {"role": "ASSISTANT", "text": "Sunny."},
            ],
        )
        await service._teardown()

    async def test_disconnect_drops_a_pending_transition(self):
        _, service = self._service()
        helper = service._sc
        helper.set_connected(time.time())
        # The old session passed its threshold long ago and is waiting for
        # assistant audio; the monitor would force a transition on the next tick.
        helper._waiting_for_audio_start = True
        helper._audio_start_wait_time = time.time() - 1000

        helper.set_disconnected()
        helper.set_connected(time.time())

        self.assertFalse(helper._waiting_for_audio_start)
        self.assertIsNone(helper._audio_start_wait_time)
        self.assertFalse(helper._waiting_for_completion)
