#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Inworld Realtime context synchronization."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pipecat.frames.frames import LLMContextFrame, LLMMessagesAppendFrame, LLMUpdateSettingsFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.inworld.realtime import events
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.tests.utils import SleepFrame
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.openai_realtime_helpers import (
    INWORLD_REALTIME,
    SESSION_UPDATED,
    FakeRealtimeServer,
    run_realtime,
)


async def _wait_until(condition, timeout: float = 3.0):
    """Wait for the service to act on what the server sent it."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class TestInworldRealtimeContext(unittest.IsolatedAsyncioTestCase):
    async def test_connect_generates_unique_session_keys(self):
        services = [InworldRealtimeLLMService(api_key="test") for _ in range(2)]
        server = FakeRealtimeServer(INWORLD_REALTIME)

        with server.serving():
            with patch("pipecat.services.inworld.realtime.llm.time.time", return_value=1.0):
                for service in services:
                    await service.setup(
                        frame_processor_setup(
                            TaskManager(), audio_in_sample_rate=24000, audio_out_sample_rate=24000
                        )
                    )
                    await service.cleanup()

        session_keys = [
            connection.uri.split("key=", 1)[1].split("&", 1)[0] for connection in server.connections
        ]
        self.assertEqual(len(session_keys), 2)
        self.assertNotEqual(session_keys[0], session_keys[1])

    async def test_runtime_temperature_is_sent_in_a_session_update(self):
        service = InworldRealtimeLLMService(api_key="test")
        server = FakeRealtimeServer(INWORLD_REALTIME)

        await run_realtime(
            service,
            server,
            [
                LLMUpdateSettingsFrame(delta=InworldRealtimeLLMService.Settings(temperature=0.3)),
                SleepFrame(sleep=0.05),
            ],
        )

        [session_update] = server.events("session.update")
        self.assertEqual(session_update["session"]["temperature"], 0.3)
        assert isinstance(service.settings, InworldRealtimeLLMService.Settings)
        session_properties = service.settings.session_properties
        assert isinstance(session_properties, events.SessionProperties)
        self.assertEqual(session_properties.temperature, 0.3)

    async def _start_session(
        self, messages: list
    ) -> tuple[InworldRealtimeLLMService, FakeRealtimeServer, LLMContext]:
        """Connect a service to a fake server and run its session's first context frame.

        The server's record of client events starts once the session is set up.
        """
        context = LLMContext(messages)
        service = InworldRealtimeLLMService(api_key="test")
        server = FakeRealtimeServer(INWORLD_REALTIME, greeting=[SESSION_UPDATED])
        # Function calls hand the worker's app resources to their handlers.
        worker = SimpleNamespace(app_resources=None, worker_runner=None)
        with server.serving():
            await service.setup(
                frame_processor_setup(
                    TaskManager(),
                    pipeline_worker=worker,
                    audio_in_sample_rate=24000,
                    audio_out_sample_rate=24000,
                )
            )
        self.addAsyncCleanup(service.cleanup)
        await service.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
        await _wait_until(lambda: server.events("response.create"))
        server.sent.clear()
        return service, server, context

    async def test_a_spoken_turn_written_to_the_context_is_not_sent_again(self):
        service, server, context = await self._start_session(
            [{"role": "developer", "content": "Be helpful."}]
        )

        # The API heard the turn itself, and the user aggregator records its
        # transcript.
        context.add_message({"role": "user", "content": "What is the weather?"})
        await service.process_frame(LLMContextFrame(context=context), FrameDirection.UPSTREAM)

        self.assertEqual(server.sent, [])

    async def test_an_appended_message_is_sent_once_and_answered_when_the_aggregator_asks(self):
        service, server, context = await self._start_session(
            [{"role": "developer", "content": "Be helpful."}]
        )
        frame = LLMMessagesAppendFrame(
            messages=[{"role": "user", "content": "What is the weather?"}], run_llm=True
        )

        await service.process_frame(frame, FrameDirection.DOWNSTREAM)
        # The assistant aggregator records the message, then asks for a response.
        assert frame.realtime_patch is not None
        context.apply_realtime_patch(frame.realtime_patch)
        await service.process_frame(LLMContextFrame(context=context), FrameDirection.UPSTREAM)

        item_event, response_event = server.sent
        self.assertEqual(item_event["item"]["content"][0]["text"], "What is the weather?")
        self.assertEqual(response_event["type"], "response.create")

    async def test_an_appended_message_that_does_not_ask_to_run_gets_no_response(self):
        service, server, _ = await self._start_session(
            [{"role": "developer", "content": "Be helpful."}]
        )

        await service.process_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": "The user is in Lisbon."}]
            ),
            FrameDirection.DOWNSTREAM,
        )

        (item_event,) = server.sent
        self.assertEqual(item_event["item"]["content"][0]["text"], "The user is in Lisbon.")

    async def test_a_function_call_result_written_to_the_context_is_not_sent_again(self):
        service, server, context = await self._start_session(
            [{"role": "developer", "content": "Be helpful."}]
        )

        async def weather(params: FunctionCallParams):
            await params.result_callback({"temp": 22})

        service.register_function("weather", weather)
        # The model calls the function, and the service sends the result as
        # the function returns it.
        server.receive(
            {
                "type": "conversation.item.added",
                "item": {
                    "id": "item-1",
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "weather",
                    "arguments": "{}",
                },
            }
        )
        server.receive(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "call-1",
                "arguments": "{}",
            }
        )
        await _wait_until(lambda: server.events("conversation.item.create"))
        # The assistant aggregator records the call and its result, then asks
        # for a response.
        context.add_messages(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": '{"temp": 22}'},
            ]
        )
        await service.process_frame(LLMContextFrame(context=context), FrameDirection.UPSTREAM)

        result_event, response_event = server.sent
        self.assertEqual(result_event["item"]["type"], "function_call_output")
        self.assertEqual(json.loads(result_event["item"]["output"]), {"temp": 22})
        self.assertEqual(response_event["type"], "response.create")


if __name__ == "__main__":
    unittest.main()
