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

    async def test_reset_keeps_unanswered_user_speech_once(self):
        mod, service = self._service()
        context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        await service._start_connecting()
        await service._context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

        # The user's words reach the context once the model starts answering, and it hasn't.
        await service._report_user_transcription_text_added("What's the weather?")
        service._sc.on_content_end_user_final_text("What's the weather?")

        with patch.object(mod.asyncio, "sleep", AsyncMock()):
            await service.reset_conversation()
            await service.reset_conversation()

        self.assertEqual(
            service._sc._conversation_history,
            [{"role": "USER", "text": "Hi"}, {"role": "USER", "text": "What's the weather?"}],
        )
        # Still to be reported, so it reaches the context with the next answer.
        self.assertEqual(service._user_text_buffer, "What's the weather?")
        await service._teardown()

    async def test_reset_drops_only_the_assistant_response_trigger(self):
        for chunks, kept in ((["ready"], ""), (["ready", "Wait."], "ready Wait.")):
            with self.subTest(chunks=chunks):
                mod, service = self._service()
                await service._start_connecting()
                await service._context_sync.handle_frame(
                    LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
                )
                service._waiting_for_trigger_transcription = True
                for chunk in chunks:
                    await service._report_user_transcription_text_added(chunk)

                with patch.object(mod.asyncio, "sleep", AsyncMock()):
                    await service.reset_conversation()

                self.assertEqual(service._user_text_buffer, kept)
                history = [{"role": "USER", "text": kept}] if kept else []
                self.assertEqual(service._sc._conversation_history, history)
                await service._teardown()

    async def test_reset_does_not_repeat_speech_reported_while_disconnecting(self):
        mod, service = self._service()
        await service._start_connecting()
        await service._context_sync.handle_frame(
            LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
        )
        await service._report_user_transcription_text_added("What's the weather?")

        # An event the old session still delivers starts the answer during the disconnect.
        async def answer_starts():
            await service._report_user_transcription_ended()

        service._stream.close = AsyncMock(side_effect=answer_starts)
        with patch.object(mod.asyncio, "sleep", AsyncMock()):
            await service.reset_conversation()

        self.assertEqual(service._user_text_buffer, "")
        await service._teardown()

    async def test_failed_disconnect_does_not_repeat_unanswered_user_speech(self):
        mod, service = self._service()
        await service._start_connecting()
        await service._context_sync.handle_frame(
            LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
        )
        await service._report_user_transcription_text_added("What's the weather?")
        service._sc.on_content_end_user_final_text("What's the weather?")

        service._stream.input_stream.send = AsyncMock(side_effect=OSError("stream is gone"))
        with patch.object(mod.asyncio, "sleep", AsyncMock()):
            await service.reset_conversation()

        self.assertEqual(
            service._sc._conversation_history, [{"role": "USER", "text": "What's the weather?"}]
        )
        service._stream.input_stream.send = AsyncMock()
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

    async def test_disconnect_drops_a_pending_completion_wait(self):
        _, service = self._service()
        helper = service._sc
        helper.set_connected(time.time())
        # The next session was ready and only waited for the old one to finish its response.
        helper._waiting_for_completion = True

        helper.set_disconnected()
        helper.set_connected(time.time())

        # The new session's first completion must not trigger a handoff.
        self.assertFalse(helper.on_completion_end())
