#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Inworld Realtime context synchronization."""

import unittest
from unittest.mock import AsyncMock, Mock, patch

from pipecat.frames.frames import FunctionCallResultFrame, LLMMessagesAppendFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService


class TestInworldRealtimeContext(unittest.IsolatedAsyncioTestCase):
    async def test_connect_generates_unique_session_keys(self):
        services = [InworldRealtimeLLMService(api_key="test") for _ in range(2)]
        websocket = AsyncMock()

        def discard_task(coro, *args, **kwargs):
            coro.close()
            return None

        for service in services:
            service.create_task = Mock(side_effect=discard_task)

        with patch(
            "pipecat.services.inworld.realtime.llm.websocket_connect",
            new=AsyncMock(return_value=websocket),
        ) as websocket_connect:
            with patch("pipecat.services.inworld.realtime.llm.time.time", return_value=1.0):
                await services[0]._connect()
                await services[1]._connect()

        session_keys = [
            call.kwargs["uri"].split("key=", 1)[1].split("&", 1)[0]
            for call in websocket_connect.await_args_list
        ]
        self.assertEqual(len(session_keys), 2)
        self.assertNotEqual(session_keys[0], session_keys[1])

    async def test_runtime_temperature_is_sent_in_a_session_update(self):
        service = InworldRealtimeLLMService(api_key="test")
        service._send_session_update = AsyncMock()

        await service._update_settings(InworldRealtimeLLMService.Settings(temperature=0.3))

        service._send_session_update.assert_awaited_once()
        self.assertEqual(service._settings.session_properties.temperature, 0.3)

    async def _start_session(self, messages: list) -> tuple[InworldRealtimeLLMService, LLMContext]:
        """Build a service and run its session's first context frame."""
        context = LLMContext(messages)
        service = InworldRealtimeLLMService(api_key="test")
        service.send_client_event = AsyncMock()
        service._api_session_ready = True
        await service._handle_context(context, FrameDirection.DOWNSTREAM)
        service.send_client_event.reset_mock()
        return service, context

    def _sent(self, service: InworldRealtimeLLMService) -> list:
        return [c.args[0] for c in service.send_client_event.call_args_list]

    async def test_a_spoken_turn_written_to_the_context_is_not_sent_again(self):
        service, context = await self._start_session(
            [{"role": "developer", "content": "Be helpful."}]
        )

        # The API heard the turn itself, and the user aggregator records its
        # transcript.
        context.add_message({"role": "user", "content": "What is the weather?"})
        await service._handle_context(context, FrameDirection.UPSTREAM)

        service.send_client_event.assert_not_awaited()

    async def test_an_appended_message_is_sent_once_and_answered_when_the_aggregator_asks(self):
        service, context = await self._start_session(
            [{"role": "developer", "content": "Be helpful."}]
        )
        frame = LLMMessagesAppendFrame(
            messages=[{"role": "user", "content": "What is the weather?"}], run_llm=True
        )

        await service._handle_messages_append(frame)
        # The assistant aggregator records the message, then asks for a response.
        context.apply_realtime_patch(frame.realtime_patch)
        await service._handle_context(context, FrameDirection.UPSTREAM)

        item_event, response_event = self._sent(service)
        self.assertEqual(item_event.item.content[0].text, "What is the weather?")
        self.assertEqual(response_event.type, "response.create")

    async def test_an_appended_message_that_does_not_ask_to_run_gets_no_response(self):
        service, _ = await self._start_session([{"role": "developer", "content": "Be helpful."}])

        await service._handle_messages_append(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": "The user is in Lisbon."}]
            )
        )

        (item_event,) = self._sent(service)
        self.assertEqual(item_event.item.content[0].text, "The user is in Lisbon.")

    async def test_a_function_call_result_written_to_the_context_is_not_sent_again(self):
        service, context = await self._start_session(
            [{"role": "developer", "content": "Be helpful."}]
        )
        service._open_function_calls.add("call-1")

        await service.push_frame(
            FunctionCallResultFrame(
                function_name="weather", tool_call_id="call-1", arguments={}, result={"temp": 22}
            )
        )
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
        await service._handle_context(context, FrameDirection.UPSTREAM)

        result_event, response_event = self._sent(service)
        self.assertEqual(result_event.item.type, "function_call_output")
        self.assertEqual(response_event.type, "response.create")


if __name__ == "__main__":
    unittest.main()
