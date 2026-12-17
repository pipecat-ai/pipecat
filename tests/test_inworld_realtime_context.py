#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for Inworld Realtime context synchronization."""

import copy
import unittest
from unittest.mock import patch

from pipecat.frames.frames import LLMContextFrame, LLMUpdateSettingsFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.inworld.realtime import events
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService
from pipecat.tests.utils import SleepFrame
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup
from tests.openai_realtime_helpers import (
    INWORLD_REALTIME,
    SESSION_UPDATED,
    FakeRealtimeServer,
    ServerEventFrame,
    run_realtime,
)


def _context_frame(context: LLMContext) -> LLMContextFrame:
    """A frame with a snapshot of the context, as it stands when the frame is sent."""
    return LLMContextFrame(context=LLMContext(copy.deepcopy(context.get_messages())))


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

    async def test_tool_update_does_not_consume_server_vad_user_turn(self):
        context = LLMContext([{"role": "developer", "content": "Be helpful."}])
        service = InworldRealtimeLLMService(api_key="test")
        server = FakeRealtimeServer(
            INWORLD_REALTIME,
            greeting=[SESSION_UPDATED],
            answers={"response.create": [{"type": "response.created", "response": {}}]},
        )

        frames = [
            SleepFrame(sleep=0.05),
            # The first context sets the conversation up and creates a response.
            _context_frame(context),
            # Server-side VAD hears the user, so the server answers the turn itself.
            ServerEventFrame({"type": "input_audio_buffer.speech_stopped", "item_id": "item-1"}),
            SleepFrame(sleep=0.05),
        ]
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
        # A tool update arrives before the user's transcript.
        frames.append(_context_frame(context))
        # The user's transcript for the turn the server already answered.
        context.add_message({"role": "user", "content": "What is the weather?"})
        frames.append(_context_frame(context))
        # The next typed user message is sent and answered.
        context.add_message({"role": "user", "content": "And tomorrow?"})
        frames += [_context_frame(context), SleepFrame(sleep=0.05)]

        await run_realtime(service, server, frames)

        user_items = [
            e["item"]["content"][0]["text"]
            for e in server.events("conversation.item.create")
            if e["item"].get("role") == "user"
        ]
        self.assertNotIn("What is the weather?", user_items)
        self.assertEqual(user_items[-1], "And tomorrow?")
        # One response for the first context, one for the typed message.
        self.assertEqual(len(server.events("response.create")), 2)


if __name__ == "__main__":
    unittest.main()
