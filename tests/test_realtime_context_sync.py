#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A realtime service's context edits reach its provider as their frames pass.

``RealtimeContextSync`` decides what each frame means for the provider and
fires an event for the service to act on. These tests stand in for the service
by recording the events.
"""

import unittest

from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    LLMMessagesAppendFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.realtime_context_sync import RealtimeContextSync

EVENTS = (
    "on_seed_session",
    "on_append_messages",
    "on_send_function_call_result",
    "on_settle_function_call",
    "on_request_response",
)


def _tool_result(tool_call_id: str, content: str):
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def _result_frame(tool_call_id: str = "call_1", *, is_final: bool = True):
    return FunctionCallResultFrame(
        function_name="get_weather",
        tool_call_id=tool_call_id,
        arguments={},
        result={"temperature": 75},
        properties=FunctionCallResultProperties(is_final=is_final),
    )


class RealtimeContextSyncTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.context_sync = RealtimeContextSync()
        self.fired: list[tuple] = []
        for event in EVENTS:
            self.context_sync.add_event_handler(event, self._recorder(event))

    def _recorder(self, event: str):
        async def record(context_sync, *args):
            self.fired.append((event, *args))

        return record

    async def _seed(self, context: LLMContext | None = None) -> LLMContext:
        context = context or LLMContext()
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.fired.clear()
        return context

    async def test_the_first_context_seeds_the_session(self):
        context = LLMContext()
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [("on_seed_session",)])
        self.assertIs(self.context_sync.context, context)

    async def test_results_the_first_context_brings_are_settled_without_being_sent(self):
        context = LLMContext([_tool_result("call_1", "sunny")])
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [("on_seed_session",)])
        self.assertFalse(self.context_sync.has_unanswered_content)
        # A later context frame finds nothing new to send.
        await self.context_sync.handle_context(context, FrameDirection.UPSTREAM)
        self.assertEqual(self.fired, [("on_seed_session",)])

    async def test_a_later_context_with_nothing_delivered_requests_no_response(self):
        context = await self._seed()
        await self.context_sync.handle_context(context, FrameDirection.UPSTREAM)
        self.assertEqual(self.fired, [])

    async def test_an_append_is_added_and_answered_when_the_aggregator_asks(self):
        context = await self._seed()
        messages = [{"role": "developer", "content": "The order has shipped."}]
        await self.context_sync.handle_messages_append(
            LLMMessagesAppendFrame(messages, run_llm=True)
        )
        self.assertEqual(self.fired, [("on_append_messages", messages, True)])
        await self.context_sync.handle_context(context, FrameDirection.UPSTREAM)
        self.assertEqual(self.fired[-1], ("on_request_response",))

    async def test_a_context_travelling_downstream_requests_no_response(self):
        context = await self._seed()
        await self.context_sync.handle_messages_append(
            LLMMessagesAppendFrame([{"role": "developer", "content": "Note."}])
        )
        self.fired.clear()
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [])
        self.assertTrue(self.context_sync.has_unanswered_content)

    async def test_a_response_starting_takes_in_what_was_delivered(self):
        context = await self._seed()
        await self.context_sync.handle_messages_append(
            LLMMessagesAppendFrame([{"role": "developer", "content": "Note."}])
        )
        self.context_sync.response_started()
        self.fired.clear()
        await self.context_sync.handle_context(context, FrameDirection.UPSTREAM)
        self.assertEqual(self.fired, [])

    async def test_a_function_call_result_is_sent_and_is_unanswered_content(self):
        await self._seed()
        frame = _result_frame()
        await self.context_sync.handle_function_call_result(frame)
        self.assertEqual(self.fired, [("on_send_function_call_result", frame)])
        self.assertTrue(self.context_sync.has_unanswered_content)

    async def test_an_intermediate_result_is_sent_and_leaves_the_call_open(self):
        context = await self._seed()
        frame = _result_frame(is_final=False)
        await self.context_sync.handle_function_call_result(frame)
        self.assertEqual(self.fired, [("on_send_function_call_result", frame)])
        self.assertTrue(self.context_sync.has_unanswered_content)
        # The call is still open, so a final result the context holds is sent.
        context.add_message(_tool_result("call_1", "sunny"))
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired[-1], ("on_settle_function_call", "call_1", "sunny"))

    async def test_a_result_sent_from_its_frame_is_not_sent_again_from_the_context(self):
        context = await self._seed()
        await self.context_sync.handle_function_call_result(_result_frame())
        self.fired.clear()
        context.add_message(_tool_result("call_1", '{"temperature": 75}'))
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [])

    async def test_a_cancelled_call_is_settled_and_is_not_unanswered_content(self):
        context = await self._seed()
        await self.context_sync.handle_function_call_cancel(
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="call_1")
        )
        self.assertEqual(self.fired, [("on_settle_function_call", "call_1", "CANCELLED")])
        self.assertFalse(self.context_sync.has_unanswered_content)
        # The cancellation the context records is not sent a second time.
        context.add_message(_tool_result("call_1", "CANCELLED"))
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [("on_settle_function_call", "call_1", "CANCELLED")])

    async def test_a_result_written_into_the_context_is_sent_once_and_answered(self):
        context = await self._seed()
        context.add_message(_tool_result("call_1", "sunny"))
        await self.context_sync.handle_context(context, FrameDirection.UPSTREAM)
        self.assertEqual(
            self.fired,
            [("on_settle_function_call", "call_1", "sunny"), ("on_request_response",)],
        )
        self.fired.clear()
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [])

    async def test_a_call_still_in_progress_is_left_open(self):
        context = await self._seed()
        context.add_message(_tool_result("call_1", "IN_PROGRESS"))
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [])
        # The call is still open, so its result is sent when the context holds it.
        context.add_message(_tool_result("call_1", "sunny"))
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [("on_settle_function_call", "call_1", "sunny")])

    async def test_only_an_async_call_final_result_settles_it(self):
        context = await self._seed()
        context.add_message(async_tool_messages.build_started_message("call_1"))
        context.add_message(
            async_tool_messages.build_intermediate_result_message("call_1", "halfway")
        )
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [])
        context.add_message(async_tool_messages.build_final_result_message("call_1", "done"))
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [("on_settle_function_call", "call_1", "done")])

    async def test_a_new_session_knows_none_of_the_settled_calls(self):
        context = await self._seed(LLMContext([_tool_result("call_1", "sunny")]))
        self.context_sync.session_ended()
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [("on_settle_function_call", "call_1", "sunny")])
        self.assertIs(self.context_sync.context, context)

    async def test_results_a_new_session_is_seeded_with_are_settled_without_being_sent(self):
        context = await self._seed(LLMContext([_tool_result("call_1", "sunny")]))
        self.context_sync.session_ended()
        await self.context_sync.settle_context_function_calls(send_new_results=False)
        await self.context_sync.handle_context(context, FrameDirection.DOWNSTREAM)
        self.assertEqual(self.fired, [])


if __name__ == "__main__":
    unittest.main()
