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

from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    LLMContextFrame,
    LLMContextRealtimeAttachFrame,
    LLMContextRealtimeMessageWrittenFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    TextFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.realtime_context_sync import RealtimeContextSync

EVENTS = (
    "on_seed_session",
    "on_append_messages",
    "on_send_function_call_result",
    "on_cancel_function_call",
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
        self.context_sync = RealtimeContextSync(service_name="RealtimeService#0")
        self.fired: list[tuple] = []
        for event in EVENTS:
            self.context_sync.add_event_handler(event, self._recorder(event))

    def _recorder(self, event: str):
        async def record(context_sync, *args):
            self.fired.append((event, *args))

        return record

    async def _seed(self, context: LLMContext | None = None) -> LLMContext:
        context = context or LLMContext()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        self.fired.clear()
        return context

    async def test_the_first_context_seeds_the_session(self):
        context = LLMContext()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(self.fired, [("on_seed_session",)])
        self.assertIs(self.context_sync.recorded_context, context)

    async def test_an_attached_context_leaves_the_session_for_the_first_context_to_seed(self):
        context = LLMContext()

        await self.context_sync.handle_frame(
            LLMContextRealtimeAttachFrame(context=context), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(self.fired, [])
        self.assertIsNone(self.context_sync.recorded_context)
        self.assertIsNone(self.context_sync.current_context)

        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(self.fired, [("on_seed_session",)])

    async def test_a_context_frame_brings_the_provider_no_function_call_result(self):
        # The provider gets a result from its FunctionCallResultFrame. A tool
        # message in the context is the record of one, whoever wrote it.
        context = LLMContext([_tool_result("call_1", "sunny")])
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(self.fired, [("on_seed_session",)])

        context.add_message(_tool_result("call_2", "rainy"))
        context.add_message(async_tool_messages.build_final_result_message("call_3", "done"))
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.UPSTREAM
        )
        self.assertEqual(self.fired, [("on_seed_session",)])
        self.assertFalse(self.context_sync.has_unanswered_content)

    async def test_a_later_context_with_nothing_delivered_requests_no_response(self):
        context = await self._seed()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.UPSTREAM
        )
        self.assertEqual(self.fired, [])

    async def test_an_append_is_added_and_answered_when_the_aggregator_asks(self):
        context = await self._seed()
        messages = [{"role": "developer", "content": "The order has shipped."}]
        await self.context_sync.handle_frame(
            LLMMessagesAppendFrame(messages, run_llm=True),
            FrameDirection.DOWNSTREAM,
        )
        self.assertEqual(self.fired, [("on_append_messages", messages, True)])
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.UPSTREAM
        )
        self.assertEqual(self.fired[-1], ("on_request_response",))

    async def test_a_context_travelling_downstream_requests_no_response(self):
        context = await self._seed()
        await self.context_sync.handle_frame(
            LLMMessagesAppendFrame([{"role": "developer", "content": "Note."}]),
            FrameDirection.DOWNSTREAM,
        )
        self.fired.clear()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(self.fired, [])
        self.assertTrue(self.context_sync.has_unanswered_content)

    async def test_a_response_starting_takes_in_what_was_delivered(self):
        context = await self._seed()
        await self.context_sync.handle_frame(
            LLMMessagesAppendFrame([{"role": "developer", "content": "Note."}]),
            FrameDirection.DOWNSTREAM,
        )
        self.context_sync.response_started()
        self.fired.clear()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.UPSTREAM
        )
        self.assertEqual(self.fired, [])

    async def test_the_upstream_copy_of_a_function_call_result_is_left_alone(self):
        """A result is broadcast both ways, and the provider gets it once."""
        await self._seed()
        await self.context_sync.handle_pushed_frame(_result_frame(), FrameDirection.UPSTREAM)
        self.assertEqual(self.fired, [])
        self.assertFalse(self.context_sync.has_unanswered_content)

    async def test_each_entry_point_acts_on_its_own_frames_only(self):
        """A service hands every frame to both entry points, whatever the frame is."""
        await self._seed()
        append = LLMMessagesAppendFrame([{"role": "developer", "content": "Note."}])

        await self.context_sync.handle_frame(_result_frame(), FrameDirection.DOWNSTREAM)
        await self.context_sync.handle_frame(TextFrame(text="Hi"), FrameDirection.DOWNSTREAM)
        await self.context_sync.handle_pushed_frame(append, FrameDirection.DOWNSTREAM)
        await self.context_sync.handle_pushed_frame(TextFrame(text="Hi"), FrameDirection.DOWNSTREAM)

        self.assertEqual(self.fired, [])
        self.assertIsNone(append.realtime_patch)
        self.assertFalse(self.context_sync.has_unanswered_content)

    async def test_a_function_call_result_is_sent_and_is_unanswered_content(self):
        await self._seed()
        await self.context_sync.handle_pushed_frame(_result_frame(), FrameDirection.DOWNSTREAM)
        self.assertEqual(
            self.fired,
            [("on_send_function_call_result", "call_1", '{"temperature": 75}', True, True)],
        )
        self.assertTrue(self.context_sync.has_unanswered_content)

    async def test_a_function_call_with_no_result_is_sent_as_completed(self):
        await self._seed()
        await self.context_sync.handle_pushed_frame(
            FunctionCallResultFrame(
                function_name="get_weather", tool_call_id="call_1", arguments={}, result=None
            ),
            FrameDirection.DOWNSTREAM,
        )
        self.assertEqual(
            self.fired, [("on_send_function_call_result", "call_1", "COMPLETED", True, True)]
        )

    async def test_a_result_says_whether_it_asks_the_model_to_respond(self):
        await self._seed()

        def frame(*, run_llm: bool | None, properties_run_llm: bool | None):
            return FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="call_1",
                arguments={},
                result="sunny",
                run_llm=run_llm,
                properties=FunctionCallResultProperties(run_llm=properties_run_llm),
            )

        # The result's properties decide, then the frame, and a result that
        # says neither asks.
        for run_llm, properties_run_llm, expected in [
            (None, None, True),
            (False, None, False),
            (True, False, False),
            (False, True, True),
        ]:
            self.fired.clear()
            await self.context_sync.handle_pushed_frame(
                frame(run_llm=run_llm, properties_run_llm=properties_run_llm),
                FrameDirection.DOWNSTREAM,
            )
            self.assertEqual(
                self.fired,
                [("on_send_function_call_result", "call_1", '"sunny"', True, expected)],
            )

    async def test_an_intermediate_result_is_sent_and_is_unanswered_content(self):
        await self._seed()
        await self.context_sync.handle_pushed_frame(
            _result_frame(is_final=False), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(
            self.fired,
            [("on_send_function_call_result", "call_1", '{"temperature": 75}', False, True)],
        )
        self.assertTrue(self.context_sync.has_unanswered_content)

    async def test_a_result_is_answered_when_the_aggregator_asks(self):
        context = await self._seed()
        await self.context_sync.handle_pushed_frame(_result_frame(), FrameDirection.DOWNSTREAM)
        self.fired.clear()
        # The assistant aggregator records the result, then asks for a response.
        context.add_message(_tool_result("call_1", '{"temperature": 75}'))
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.UPSTREAM
        )
        self.assertEqual(self.fired, [("on_request_response",)])

    async def test_a_result_that_triggers_a_response_is_not_unanswered_content(self):
        context_sync = RealtimeContextSync(
            service_name="RealtimeService#0", function_call_results_trigger_response=True
        )
        context = LLMContext()
        await context_sync.handle_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)

        await context_sync.handle_pushed_frame(_result_frame(), FrameDirection.DOWNSTREAM)
        self.assertFalse(context_sync.has_unanswered_content)

    async def test_a_cancelled_call_is_reported_and_is_unanswered_content(self):
        await self._seed()
        await self.context_sync.handle_pushed_frame(
            FunctionCallCancelFrame(function_name="get_weather", tool_call_id="call_1"),
            FrameDirection.DOWNSTREAM,
        )
        self.assertEqual(self.fired, [("on_cancel_function_call", "call_1", False)])
        self.assertTrue(self.context_sync.has_unanswered_content)

    async def test_a_call_cancelled_by_its_timeout_is_answered_when_asked(self):
        context = await self._seed()
        await self.context_sync.handle_pushed_frame(
            FunctionCallCancelFrame(
                function_name="get_weather", tool_call_id="call_1", run_llm=True
            ),
            FrameDirection.DOWNSTREAM,
        )
        self.assertEqual(self.fired, [("on_cancel_function_call", "call_1", True)])
        self.fired.clear()
        # The assistant aggregator asks, as the cancellation's run_llm tells it to.
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.UPSTREAM
        )
        self.assertEqual(self.fired, [("on_request_response",)])


def _message(text: str, role: str = "user"):
    return {"role": role, "content": text}


class RealtimeContextSyncPatchTests(unittest.IsolatedAsyncioTestCase):
    """The patch each context edit carries on to the assistant aggregator.

    These tests stand in for the assistant aggregator by applying a frame's
    patch to the context, as it does when the frame reaches it.
    """

    def setUp(self):
        self.context_sync = RealtimeContextSync(service_name="RealtimeService#0")
        self.first = _message("What's the weather?")
        self.second = _message("It's sunny.", role="assistant")
        self.context = LLMContext([self.first, self.second])

    async def _seed(self):
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )

    async def _attach_context(self):
        await self.context_sync.handle_frame(
            LLMContextRealtimeAttachFrame(context=self.context),
            FrameDirection.DOWNSTREAM,
        )

    async def _update(self, messages) -> LLMMessagesUpdateFrame:
        frame = LLMMessagesUpdateFrame(messages=messages)
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)
        return frame

    async def _append(self, messages) -> LLMMessagesAppendFrame:
        frame = LLMMessagesAppendFrame(messages=messages)
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)
        return frame

    def _record(self, *frames):
        for frame in frames:
            self.context.apply_realtime_patch(frame.realtime_patch)

    async def test_an_append_carries_its_messages_to_add_at_the_end(self):
        await self._seed()
        note = _message("The order has shipped.", role="developer")

        frame = await self._append([note])

        self.assertEqual(frame.realtime_patch.appends, [note])
        self.assertEqual(self.context.get_messages(), [self.first, self.second])

    async def test_an_append_before_the_first_context_carries_a_patch_too(self):
        note = _message("The order has shipped.", role="developer")

        frame = await self._append([note])

        self.assertEqual(frame.realtime_patch.appends, [note])

    async def test_an_update_carries_the_messages_it_removes_and_adds(self):
        await self._seed()
        fresh = _message("Start over.")

        frame = await self._update([fresh])

        self.assertEqual(frame.realtime_patch.removals, [self.first, self.second])
        self.assertEqual([i.messages for i in frame.realtime_patch.insertions], [[fresh]])
        self.assertEqual(self.context.get_messages(), [self.first, self.second])

    async def test_a_frame_with_a_patch_survives_an_interruption(self):
        await self._seed()

        update = await self._update([_message("Start over.")])
        append = await self._append([_message("A note.", role="developer")])

        self.assertFalse(update.interruptible)
        self.assertFalse(append.interruptible)

    async def test_an_update_to_a_service_that_has_no_context_carries_no_patch(self):
        update = await self._update([_message("Start over.")])
        transform = LLMMessagesTransformFrame(transform=lambda messages: messages[:1])
        await self.context_sync.handle_frame(transform, FrameDirection.DOWNSTREAM)

        self.assertIsNone(update.realtime_patch)
        self.assertIsNone(transform.realtime_patch)
        self.assertTrue(update.interruptible)

    async def test_an_update_before_the_session_is_seeded_is_worked_out_from_the_attached_context(
        self,
    ):
        await self._attach_context()
        fresh = _message("Start over.")
        note = _message("The order has shipped.", role="developer")

        update = await self._update([fresh])
        transform = LLMMessagesTransformFrame(transform=lambda messages: [*messages, note])
        await self.context_sync.handle_frame(transform, FrameDirection.DOWNSTREAM)

        self.assertEqual(update.realtime_patch.removals, [self.first, self.second])
        self.assertFalse(update.interruptible)
        self._record(update, transform)
        self.assertEqual(self.context.get_messages(), [fresh, note])

    async def test_a_session_is_seeded_from_the_context_plus_the_edits_before_it(self):
        await self._attach_context()
        fresh = _message("Start over.")
        note = _message("The order has shipped.", role="developer")
        await self._update([fresh])
        await self._append([note])
        seeded_from = []

        async def on_seed_session(context_sync):
            seeded_from.append(context_sync.current_context.get_messages())

        self.context_sync.add_event_handler("on_seed_session", on_seed_session)

        await self._seed()

        self.assertEqual(seeded_from, [[fresh, note]])
        self.assertEqual(self.context.get_messages(), [self.first, self.second])

    async def test_the_current_context_is_the_record_plus_the_patches_it_has_yet_to_apply(self):
        await self._seed()
        fresh = _message("Start over.")
        note = _message("The order has shipped.", role="developer")
        update = await self._update([fresh])
        await self._append([note])

        current_context = self.context_sync.current_context

        self.assertEqual(current_context.get_messages(), [fresh, note])
        self.assertEqual(self.context.get_messages(), [self.first, self.second])

        self._record(update)

        self.assertEqual(self.context_sync.current_context.get_messages(), [fresh, note])

    async def test_the_current_context_has_the_records_tools(self):
        tools = ToolsSchema(
            standard_tools=[
                FunctionSchema(
                    name="get_weather", description="Get the weather.", properties={}, required=[]
                )
            ]
        )
        context = LLMContext([self.first], tools=tools, tool_choice="auto")
        await self.context_sync.handle_frame(
            LLMContextFrame(context=context), FrameDirection.DOWNSTREAM
        )

        current_context = self.context_sync.current_context

        self.assertIs(current_context.tools, tools)
        self.assertEqual(current_context.tool_choice, "auto")

    async def test_the_context_keeps_what_it_gained_before_it_applies_an_update(self):
        await self._seed()
        fresh = _message("Start over.")
        frame = await self._update([fresh])
        reply = _message("Have a nice day!", role="assistant")
        self.context.add_message(reply)

        self._record(frame)

        self.assertEqual(self.context.get_messages(), [fresh, reply])

    async def test_each_update_acts_on_the_result_of_the_one_before(self):
        await self._seed()
        first_update = await self._update([_message("First.")])
        last = _message("Second.")
        second_update = await self._update([last])
        reply = _message("Have a nice day!", role="assistant")
        self.context.add_message(reply)

        self._record(first_update, second_update)

        self.assertEqual(self.context.get_messages(), [last, reply])

    async def test_an_update_the_context_has_applied_is_not_counted_twice(self):
        await self._seed()
        self._record(await self._update([_message("First.")]))
        last = _message("Second.")

        self._record(await self._update([last]))

        self.assertEqual(self.context.get_messages(), [last])

    async def test_an_update_removes_a_message_appended_just_before_it(self):
        await self._seed()
        append = await self._append([_message("A note.", role="developer")])
        fresh = _message("Start over.")
        update = await self._update([fresh])
        reply = _message("Have a nice day!", role="assistant")
        self.context.add_message(reply)

        self._record(append, update)

        self.assertEqual(self.context.get_messages(), [fresh, reply])

    async def test_a_transform_runs_on_a_copy_and_its_changes_reach_the_context_as_a_patch(self):
        await self._seed()
        seen = []

        def redact(messages):
            seen.extend(messages)
            messages[1]["content"] = "[removed]"
            return messages

        frame = LLMMessagesTransformFrame(transform=redact)
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)

        self.assertFalse(any(message is self.first or message is self.second for message in seen))
        self.assertEqual(self.context.get_messages()[1]["content"], "It's sunny.")
        self._record(frame)
        self.assertIs(self.context.get_messages()[0], self.first)
        self.assertEqual(self.context.get_messages()[1]["content"], "[removed]")

    async def test_a_transform_sees_the_changes_before_it(self):
        await self._seed()
        fresh = _message("Start over.")
        await self._update([fresh])
        seen = []

        def look(messages):
            seen.extend(messages)
            return messages

        await self.context_sync.handle_frame(
            LLMMessagesTransformFrame(transform=look), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(seen, [fresh])

    async def test_an_update_that_asks_to_run_is_answered_when_the_aggregator_asks(self):
        await self._seed()
        requests = []

        async def record(context_sync):
            requests.append("on_request_response")

        self.context_sync.add_event_handler("on_request_response", record)
        frame = LLMMessagesUpdateFrame(messages=[_message("Start over.")], run_llm=True)
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)
        self.assertEqual(requests, [])

        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.UPSTREAM
        )

        self.assertEqual(requests, ["on_request_response"])

    async def test_a_frame_passing_the_service_again_is_handled_once(self):
        await self._seed()
        added = []

        async def record(context_sync, messages, run_llm):
            added.append(messages)

        self.context_sync.add_event_handler("on_append_messages", record)
        note = _message("A note.", role="developer")
        append = await self._append([note])
        update = await self._update([_message("Start over.")])
        append_patch, update_patch = append.realtime_patch, update.realtime_patch

        await self.context_sync.handle_frame(append, FrameDirection.DOWNSTREAM)
        await self.context_sync.handle_frame(update, FrameDirection.DOWNSTREAM)

        self.assertEqual(added, [[note]])
        self.assertIs(append.realtime_patch, append_patch)
        self.assertIs(update.realtime_patch, update_patch)


class RealtimeContextSyncConversationEditTests(unittest.IsolatedAsyncioTestCase):
    """An update or a transform is made in the provider's conversation, whole or not at all.

    These tests stand in for a service whose provider removes and inserts
    items by id: they record the items the service would create, and the
    deletes and inserts the context sync asks for.
    """

    def setUp(self):
        self.context_sync = RealtimeContextSync(service_name="RealtimeService#0")
        self.first = _message("What's the weather?")
        self.second = _message("It's sunny.", role="assistant")
        self.context = LLMContext([self.first, self.second])
        self.sent: list[tuple] = []
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

    def _handle_edits(self):
        async def delete_item(context_sync, item_id):
            self.sent.append(("delete", item_id))

        async def insert_message(context_sync, message, previous_item_id):
            item_id = f"item_{message['content']}"
            self.sent.append(("insert", item_id, previous_item_id))
            context_sync.record_provider_item(item_id, message)

        self.context_sync.add_event_handler("on_delete_provider_item", delete_item)
        self.context_sync.add_event_handler("on_insert_message", insert_message)

    async def _set_up(self, *, handle_edits: bool = True):
        """Seed the session and record one item for each of the context's messages."""
        if handle_edits:
            self._handle_edits()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.record_provider_item("item_first", self.first)
        self.context_sync.record_provider_item("item_second", self.second)
        self.context_sync.conversation_set_up()

    async def _update(self, messages) -> LLMMessagesUpdateFrame:
        frame = LLMMessagesUpdateFrame(messages=messages)
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)
        return frame

    async def test_an_update_deletes_the_items_of_the_messages_it_removes(self):
        await self._set_up()

        await self._update([self.first])

        self.assertEqual(self.sent, [("delete", "item_second")])
        self.assertEqual(self.warnings, [])

    async def test_an_inserted_message_goes_after_the_item_of_the_message_before_it(self):
        await self._set_up()

        await self._update([self.first, _message("A"), self.second])

        self.assertEqual(self.sent, [("insert", "item_A", "item_first")])

    async def test_a_message_inserted_first_goes_at_the_start(self):
        await self._set_up()

        await self._update([_message("A"), self.first, self.second])

        self.assertEqual(self.sent, [("insert", "item_A", None)])

    async def test_messages_inserted_together_follow_one_another(self):
        await self._set_up()

        await self._update([self.first, self.second, _message("A"), _message("B")])

        self.assertEqual(
            self.sent, [("insert", "item_A", "item_second"), ("insert", "item_B", "item_A")]
        )

    async def test_an_inserted_message_can_be_removed_again(self):
        await self._set_up()
        added = _message("A")
        await self._update([self.first, self.second, added])
        self.sent.clear()

        await self._update([self.first, self.second])

        self.assertEqual(self.sent, [("delete", "item_A")])

    async def test_a_transform_replaces_the_item_of_a_message_it_changes(self):
        await self._set_up()

        def redact(messages):
            messages[1]["content"] = "redacted"
            return messages

        await self.context_sync.handle_frame(
            LLMMessagesTransformFrame(transform=redact),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(
            self.sent, [("delete", "item_second"), ("insert", "item_redacted", "item_first")]
        )

    async def test_the_conversation_is_set_up_from_the_service_saying_so_until_the_session_ends(
        self,
    ):
        self.assertFalse(self.context_sync.conversation_is_set_up)

        await self._set_up()
        self.assertTrue(self.context_sync.conversation_is_set_up)

        self.context_sync.session_ended()
        self.assertFalse(self.context_sync.conversation_is_set_up)

    async def test_nothing_is_sent_before_the_conversation_is_set_up(self):
        self._handle_edits()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )

        frame = await self._update([self.first])

        # The service sets the conversation up from the current context, which
        # holds the change.
        self.assertEqual(self.sent, [])
        self.assertEqual(self.warnings, [])
        self.assertEqual(self.context_sync.current_context.get_messages(), [self.first])
        self.assertIsNotNone(frame.realtime_patch)

    async def _set_up_after_a_system_message(self):
        """Seed the session from a context that opens with a system message, which gets no item.

        Returns the system message.
        """
        system = _message("You are helpful.", role="system")
        self.context.set_messages([system, self.first, self.second])
        await self._set_up()
        return system

    async def test_removing_a_message_the_service_made_no_item_for_deletes_nothing(self):
        await self._set_up_after_a_system_message()

        await self._update([])

        self.assertEqual(self.sent, [("delete", "item_first"), ("delete", "item_second")])
        self.assertEqual(self.warnings, [])

    async def test_a_message_added_after_one_with_no_item_goes_at_the_start(self):
        system = await self._set_up_after_a_system_message()

        await self._update([system, _message("A")])

        self.assertEqual(
            self.sent,
            [("delete", "item_first"), ("delete", "item_second"), ("insert", "item_A", None)],
        )
        self.assertEqual(self.warnings, [])

    async def test_a_message_added_after_one_with_no_item_follows_the_item_before_it(self):
        self._handle_edits()
        empty = _message("", role="assistant")
        self.context.set_messages([self.first, empty, self.second])
        await self._set_up(handle_edits=False)

        await self._update([self.first, empty, _message("A"), self.second])

        self.assertEqual(self.sent, [("insert", "item_A", "item_first")])

    def _provider_items_after_the_edits(self, items: list[str]) -> list[str]:
        """Replay what the handlers were asked to do on a provider's list of items."""
        items = list(items)
        for action, item_id, *rest in self.sent:
            if action == "delete":
                items.remove(item_id)
            else:
                (previous_item_id,) = rest
                index = items.index(previous_item_id) + 1 if previous_item_id else 0
                items.insert(index, item_id)
        return items

    async def test_messages_added_on_either_side_of_one_with_no_item_keep_their_order(self):
        """Both insertions follow the same item, and the second follows the first's item."""
        self._handle_edits()
        empty = _message("", role="assistant")
        self.context.set_messages([self.first, empty, self.second])
        await self._set_up(handle_edits=False)

        await self._update([self.first, _message("A"), empty, _message("B"), self.second])

        self.assertEqual(
            self.sent, [("insert", "item_A", "item_first"), ("insert", "item_B", "item_A")]
        )
        self.assertEqual(
            self._provider_items_after_the_edits(["item_first", "item_second"]),
            ["item_first", "item_A", "item_B", "item_second"],
        )
        self.assertEqual(self.warnings, [])

    async def test_messages_added_around_an_opening_one_with_no_item_keep_their_order(self):
        self._handle_edits()
        empty = _message("", role="assistant")
        self.context.set_messages([empty, self.first, self.second])
        await self._set_up(handle_edits=False)

        await self._update(
            [_message("A"), _message("B"), empty, _message("C"), self.first, self.second]
        )

        self.assertEqual(
            self._provider_items_after_the_edits(["item_first", "item_second"]),
            ["item_A", "item_B", "item_C", "item_first", "item_second"],
        )
        self.assertEqual(self.warnings, [])

    async def test_an_inserted_message_the_service_makes_no_item_for_can_be_removed(self):
        async def insert_nothing(context_sync, message, previous_item_id):
            self.sent.append(("insert", message["content"]))

        async def delete_item(context_sync, item_id):
            self.sent.append(("delete", item_id))

        self.context_sync.add_event_handler("on_insert_message", insert_nothing)
        self.context_sync.add_event_handler("on_delete_provider_item", delete_item)
        await self._set_up(handle_edits=False)
        empty = _message("", role="assistant")
        frame = await self._update([self.first, empty, self.second])
        self.context.apply_realtime_patch(frame.realtime_patch)

        await self._update([self.first])

        self.assertEqual(self.sent, [("insert", ""), ("delete", "item_second")])
        self.assertEqual(self.warnings, [])

    async def test_a_system_message_put_at_the_start_gets_no_item_and_a_warning(self):
        await self._set_up_after_a_system_message()

        await self._update([_message("Be brief.", role="system"), _message("A")])

        self.assertEqual(
            self.sent,
            [("delete", "item_first"), ("delete", "item_second"), ("insert", "item_A", None)],
        )
        (warning,) = self.warnings
        self.assertIn("puts a system message at the start of the context", warning)
        self.assertIn("system_instruction", warning)

    async def _set_up_inserting_after_an_item_only(self):
        self.context_sync = RealtimeContextSync(
            service_name="RealtimeService#0", inserts_after_an_item_only=True
        )
        await self._set_up()

    async def test_a_service_that_inserts_after_an_item_only_adds_nothing_at_the_start(self):
        await self._set_up_inserting_after_an_item_only()

        await self._update([_message("A"), self.first, self.second])

        self.assertEqual(self.sent, [])
        (warning,) = self.warnings
        self.assertIn("can't add messages at the start of the provider's conversation", warning)

    async def test_a_service_that_inserts_after_an_item_only_inserts_everywhere_else(self):
        await self._set_up_inserting_after_an_item_only()

        await self._update([self.first, _message("A"), self.second, _message("B")])

        self.assertEqual(
            self.sent, [("insert", "item_A", "item_first"), ("insert", "item_B", "item_second")]
        )
        self.assertEqual(self.warnings, [])

    async def test_a_service_that_inserts_after_an_item_only_fills_an_emptied_conversation(self):
        await self._set_up_inserting_after_an_item_only()

        await self._update([_message("A")])

        self.assertEqual(
            self.sent,
            [("delete", "item_first"), ("delete", "item_second"), ("insert", "item_A", None)],
        )
        self.assertEqual(self.warnings, [])

    async def test_a_message_goes_in_after_one_an_earlier_update_added_to_the_context_only(self):
        await self._set_up()
        # A message with no known item makes the update that removes it change the context only.
        unknown = _message("And tomorrow?")
        self.context.add_message(unknown)
        added = _message("A")
        frame = await self._update([self.first, added, self.second])
        self.context.apply_realtime_patch(frame.realtime_patch)
        (warning,) = self.warnings
        self.assertEqual(self.sent, [])

        await self._update([self.first, added, _message("B"), self.second])

        self.assertEqual(self.sent, [("insert", "item_B", "item_first")])
        self.assertEqual(self.warnings, [warning])

    async def test_a_message_with_no_item_moved_by_a_context_only_update_can_still_be_removed(
        self,
    ):
        empty = _message("", role="assistant")
        self.context.set_messages([self.first, self.second, empty])
        await self._set_up_inserting_after_an_item_only()

        frame = await self._update([empty, self.first, self.second])
        self.context.apply_realtime_patch(frame.realtime_patch)
        (warning,) = self.warnings
        self.assertEqual(self.sent, [])

        await self._update([self.first])

        self.assertEqual(self.sent, [("delete", "item_second")])
        self.assertEqual(self.warnings, [warning])

    async def test_a_message_with_an_item_moved_by_a_context_only_update_keeps_its_item(self):
        await self._set_up_inserting_after_an_item_only()
        third = _message("And tomorrow?")
        add_third = await self._update([self.first, self.second, third])
        self.context.apply_realtime_patch(add_third.realtime_patch)
        self.sent.clear()

        frame = await self._update([third, self.first, self.second])
        self.context.apply_realtime_patch(frame.realtime_patch)
        (warning,) = self.warnings
        self.assertEqual(self.sent, [])

        await self._update([third, _message("A"), self.first, self.second])

        self.assertEqual(self.sent, [("insert", "item_A", "item_And tomorrow?")])
        self.assertEqual(self.warnings, [warning])

    async def test_a_system_message_added_anywhere_else_gets_an_item(self):
        await self._set_up()

        await self._update([self.first, _message("Be brief.", role="system"), self.second])

        self.assertEqual(self.sent, [("insert", "item_Be brief.", "item_first")])
        self.assertEqual(self.warnings, [])

    async def test_an_update_that_removes_a_message_with_no_known_item_sends_nothing(self):
        await self._set_up()
        spoken = _message("And tomorrow?")
        self.context.add_message(spoken)

        frame = await self._update([self.first])

        # Removing `second` alone would be half the update.
        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("isn't known", self.warnings[0])
        # The context gets the whole update either way.
        self.context.apply_realtime_patch(frame.realtime_patch)
        self.assertEqual(self.context.get_messages(), [self.first])

    async def test_an_update_that_inserts_after_a_message_with_no_known_item_sends_nothing(self):
        await self._set_up()
        spoken = _message("And tomorrow?")
        self.context.add_message(spoken)

        await self._update([self.first, spoken, _message("A")])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)

    async def _set_up_one_item_for_both_messages(self):
        self._handle_edits()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.record_provider_item("item_both", self.first)
        self.context_sync.record_provider_item("item_both", self.second)
        self.context_sync.conversation_set_up()

    async def test_an_item_stays_while_the_update_keeps_one_of_its_messages(self):
        await self._set_up_one_item_for_both_messages()

        await self._update([self.first])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("shares an item", self.warnings[0])

    async def test_an_item_stays_while_a_transform_keeps_one_of_its_messages(self):
        await self._set_up_one_item_for_both_messages()

        await self.context_sync.handle_frame(
            LLMMessagesTransformFrame(transform=lambda messages: messages[:1]),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("shares an item", self.warnings[0])

    async def test_an_item_is_deleted_by_the_update_that_removes_the_last_of_its_messages(self):
        await self._set_up_one_item_for_both_messages()
        await self._update([self.first])
        self.sent.clear()

        await self._update([])

        self.assertEqual(self.sent, [("delete", "item_both")])

    async def test_an_item_is_deleted_once_when_the_update_keeps_none_of_its_messages(self):
        await self._set_up_one_item_for_both_messages()

        await self._update([])

        self.assertEqual(self.sent, [("delete", "item_both")])

    async def test_a_message_can_follow_an_item_but_not_split_its_messages(self):
        await self._set_up_one_item_for_both_messages()

        added = _message("A")
        await self._update([self.first, self.second, added])

        self.assertEqual(self.sent, [("insert", "item_A", "item_both")])
        self.sent.clear()

        await self._update([self.first, _message("B"), self.second, added])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("between messages that share an item", self.warnings[0])

    async def _set_up_with_a_function_call(self) -> tuple[dict, dict]:
        """Set up, then have the model make a call that the context records.

        Returns the call's two messages. The service records the call's two
        provider items by the call's id.
        """
        await self._set_up()
        call = {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        }
        result = {"role": "tool", "tool_call_id": "call_1", "content": "42"}
        self.context_sync.record_function_call_provider_item("item_call", "call_1")
        self.context_sync.record_function_call_provider_item("item_output", "call_1")
        self.context.add_messages([call, result])
        return call, result

    async def test_removing_a_function_call_deletes_the_calls_items(self):
        await self._set_up_with_a_function_call()

        await self._update([self.first, self.second])

        self.assertEqual(self.sent, [("delete", "item_call"), ("delete", "item_output")])

    async def test_removing_part_of_a_function_call_sends_nothing(self):
        call, _ = await self._set_up_with_a_function_call()

        await self._update([self.first, self.second, call])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("some of a function call's messages", self.warnings[0])

    async def test_an_async_tool_message_belongs_to_its_function_call(self):
        call, result = await self._set_up_with_a_function_call()
        progress = async_tool_messages.build_intermediate_result_message("call_1", "halfway")
        self.context_sync.record_function_call_provider_item("item_progress", "call_1")
        self.context.add_message(progress)

        await self._update([self.first, self.second, call, result])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("some of a function call's messages", self.warnings[0])

    async def test_a_message_inserted_after_a_function_call_follows_the_calls_last_item(self):
        call, result = await self._set_up_with_a_function_call()

        await self._update([self.first, self.second, call, result, _message("A")])

        self.assertEqual(self.sent, [("insert", "item_A", "item_output")])

    async def _set_up_to_add_function_calls(self) -> tuple[dict, dict]:
        """Set up as a service that gives an added function call and its result an item each.

        Returns a call's two messages, for an update to add.
        """

        async def delete_item(context_sync, item_id):
            self.sent.append(("delete", item_id))

        async def insert_message(context_sync, message, previous_item_id):
            kind = "output" if message["role"] == "tool" else "call"
            item_id = f"item_{kind}"
            self.sent.append(("insert", item_id, previous_item_id))
            context_sync.record_function_call_provider_item(item_id, "call_1")

        self.context_sync.add_event_handler("on_delete_provider_item", delete_item)
        self.context_sync.add_event_handler("on_insert_message", insert_message)
        await self._set_up(handle_edits=False)
        call = {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        }
        return call, _tool_result("call_1", "42")

    async def test_an_added_function_call_result_follows_the_item_of_its_call(self):
        call, result = await self._set_up_to_add_function_calls()

        await self._update([self.first, call, result, self.second])

        self.assertEqual(
            self.sent,
            [("insert", "item_call", "item_first"), ("insert", "item_output", "item_call")],
        )
        self.assertEqual(self.warnings, [])

    async def test_an_added_function_call_can_be_removed(self):
        call, result = await self._set_up_to_add_function_calls()
        frame = await self._update([self.first, self.second, call, result])
        self.context.apply_realtime_patch(frame.realtime_patch)
        self.sent.clear()

        await self._update([self.first, self.second])

        self.assertEqual(self.sent, [("delete", "item_call"), ("delete", "item_output")])
        self.assertEqual(self.warnings, [])

    async def test_a_function_call_the_context_has_yet_to_record_is_left_alone(self):
        await self._set_up()
        self.context_sync.record_function_call_provider_item("item_call", "call_1")

        await self._update([self.first])

        self.assertEqual(self.sent, [("delete", "item_second")])

    async def _write_spoken_message(self, text: str, provider_item_ids: list[str]) -> dict:
        """Have an aggregator write a message from text the service pushed."""
        message = _message(text)
        self.context.add_message(message)
        await self.context_sync.handle_frame(
            LLMContextRealtimeMessageWrittenFrame(
                message=message, provider_item_ids=provider_item_ids
            ),
            FrameDirection.DOWNSTREAM,
        )
        return message

    async def test_removing_a_spoken_message_deletes_the_items_it_was_written_from(self):
        await self._set_up()
        await self._write_spoken_message("And tomorrow?", ["item_A", "item_B"])

        await self._update([self.first, self.second])

        self.assertEqual(self.sent, [("delete", "item_A"), ("delete", "item_B")])
        self.assertEqual(self.warnings, [])

    async def test_a_message_inserted_after_a_spoken_message_follows_its_last_item(self):
        await self._set_up()
        spoken = await self._write_spoken_message("And tomorrow?", ["item_A", "item_B"])

        await self._update([self.first, self.second, spoken, _message("C")])

        self.assertEqual(self.sent, [("insert", "item_C", "item_B")])

    async def test_an_item_two_spoken_messages_were_written_from_stays_while_one_is_kept(self):
        await self._set_up()
        earlier = await self._write_spoken_message("And", ["item_A"])
        await self._write_spoken_message("tomorrow?", ["item_A", "item_B"])

        await self._update([self.first, self.second, earlier])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("shares an item", self.warnings[0])

    async def test_an_item_two_spoken_messages_were_written_from_goes_with_both(self):
        await self._set_up()
        await self._write_spoken_message("And", ["item_A"])
        await self._write_spoken_message("tomorrow?", ["item_A", "item_B"])

        await self._update([self.first, self.second])

        self.assertEqual(self.sent, [("delete", "item_A"), ("delete", "item_B")])

    # The tests from here to the next comment are about a turn the user has spoken that
    # the context has yet to record. It follows the conversation's last message, so an
    # edit that removes that message deletes it too, and one that keeps that message
    # leaves it. The scenario the deletion guards: a function call's handler resets the
    # context, and the model made the call the moment the user asked, without speaking
    # first. The user's request is an item at the provider and no message in the context.
    # Left there, the model reads the request again after the reset and makes the same
    # call again, in a loop. The scenario leaving it guards: the handler sends an update
    # that keeps the conversation and adds a note, and the model still needs the request
    # to answer the call's result.

    async def test_an_update_deletes_what_the_user_said_that_the_context_has_yet_to_record(self):
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self._update([_message("Summary.", role="developer")])

        self.assertEqual(
            self.sent,
            [
                ("delete", "item_request"),
                ("delete", "item_first"),
                ("delete", "item_second"),
                ("insert", "item_Summary.", None),
            ],
        )
        self.assertEqual(self.warnings, [])

    async def test_a_transform_that_removes_the_last_message_deletes_what_the_user_said_too(self):
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self.context_sync.handle_frame(
            LLMMessagesTransformFrame(transform=lambda messages: []),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(
            self.sent,
            [("delete", "item_request"), ("delete", "item_first"), ("delete", "item_second")],
        )

    async def test_an_update_that_keeps_every_message_leaves_what_the_user_said(self):
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self._update([self.first, self.second])

        self.assertEqual(self.sent, [])

    async def test_an_update_that_adds_a_message_at_the_end_leaves_what_the_user_said(self):
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self._update([self.first, self.second, _message("Note.", role="developer")])

        self.assertEqual(self.sent, [("insert", "item_Note.", "item_second")])

    async def test_an_update_that_removes_messages_from_the_front_leaves_what_the_user_said(self):
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self._update([self.second])

        self.assertEqual(self.sent, [("delete", "item_first")])

    async def test_a_transform_that_keeps_the_last_message_leaves_what_the_user_said(self):
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self.context_sync.handle_frame(
            LLMMessagesTransformFrame(transform=lambda messages: messages[1:]),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(self.sent, [("delete", "item_first")])

    async def test_an_edit_of_a_conversation_with_no_messages_leaves_what_the_user_said(self):
        self.context = LLMContext()
        self._handle_edits()
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.conversation_set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self._update([_message("Note.", role="developer")])

        self.assertEqual(self.sent, [("insert", "item_Note.", None)])

    async def test_an_update_leaves_a_function_call_the_context_has_yet_to_record(self):
        # The call's result still needs the call's item to answer.
        await self._set_up()
        self.context_sync.record_function_call_provider_item("item_call", "call_1")

        await self._update([])

        self.assertEqual(self.sent, [("delete", "item_first"), ("delete", "item_second")])

    async def test_a_message_written_for_a_deleted_item_has_no_item(self):
        # The transcript of the deleted turn still arrives, and an aggregator writes its
        # message to the context. The provider has no item for it.
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")
        summary = _message("Summary.", role="developer")
        frame = await self._update([summary])
        self.context.apply_realtime_patch(frame.realtime_patch)
        await self._write_spoken_message("Please start over.", ["item_request"])
        self.sent.clear()

        await self._update([summary])

        self.assertEqual(self.sent, [])
        self.assertEqual(self.warnings, [])

    async def test_what_the_user_said_is_removed_with_its_message_once_that_is_written(self):
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")
        await self._write_spoken_message("And tomorrow?", ["item_request"])

        await self._update([self.first, self.second])

        self.assertEqual(self.sent, [("delete", "item_request")])
        self.assertEqual(self.warnings, [])

    # The end of the tests about a turn the context has yet to record.

    async def test_a_service_that_handles_neither_event_gets_a_warning(self):
        await self._set_up(handle_edits=False)

        await self._update([self.first])

        self.assertEqual(len(self.warnings), 1)
        self.assertIn("can't remove messages", self.warnings[0])

    async def test_a_warning_names_the_service(self):
        await self._set_up(handle_edits=False)

        await self._update([self.first])

        self.assertTrue(self.warnings[0].startswith("RealtimeService#0: LLMMessagesUpdateFrame"))

    async def test_a_new_session_knows_none_of_the_items(self):
        await self._set_up()
        self.context_sync.session_ended()

        await self._update([self.first])

        # The new session's conversation is set up from the current context.
        self.assertEqual(self.sent, [])
        self.assertEqual(self.warnings, [])


class RealtimeContextSyncEndAdditionTests(unittest.IsolatedAsyncioTestCase):
    """A service that inserts nothing still takes what an edit adds at the end of the conversation.

    These tests stand in for a service whose provider only adds to the end of
    its conversation, and for one whose provider also removes items by id.
    """

    def setUp(self):
        self.context_sync = RealtimeContextSync(service_name="RealtimeService#0")
        self.first = _message("What's the weather?")
        self.second = _message("It's sunny.", role="assistant")
        self.context = LLMContext([self.first, self.second])
        self.sent: list[tuple] = []
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

    async def _set_up(self, *, deletes_items: bool = False):
        async def append_messages(context_sync, messages, run_llm):
            self.sent.append(("append", [m["content"] for m in messages], run_llm))

        async def delete_item(context_sync, item_id):
            self.sent.append(("delete", item_id))

        self.context_sync.add_event_handler("on_append_messages", append_messages)
        if deletes_items:
            self.context_sync.add_event_handler("on_delete_provider_item", delete_item)
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.record_provider_item("item_first", self.first)
        self.context_sync.record_provider_item("item_second", self.second)
        self.context_sync.conversation_set_up()

    async def _update(self, messages, *, run_llm: bool | None = None) -> LLMMessagesUpdateFrame:
        frame = LLMMessagesUpdateFrame(messages=messages, run_llm=run_llm)
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)
        return frame

    async def test_messages_added_at_the_end_are_appended(self):
        await self._set_up()

        frame = await self._update(
            [self.first, self.second, _message("C"), _message("D")], run_llm=True
        )

        self.assertEqual(self.sent, [("append", ["C", "D"], True)])
        self.assertEqual(self.warnings, [])
        self.assertEqual(len(frame.realtime_patch.insertions), 1)

    async def _responses_requested_by_a_context_frame(self) -> int:
        """Count the responses asked for when the assistant aggregator asks the model to answer."""
        requests: list[str] = []

        async def request_response(context_sync):
            requests.append("on_request_response")

        self.context_sync.add_event_handler("on_request_response", request_response)
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.UPSTREAM
        )
        return len(requests)

    async def test_an_update_the_provider_takes_is_answered_when_it_asks_to_run(self):
        await self._set_up()

        await self._update([self.first, self.second, _message("C")], run_llm=True)

        self.assertEqual(self.warnings, [])
        self.assertEqual(await self._responses_requested_by_a_context_frame(), 1)

    async def test_an_update_that_changes_the_context_only_asks_for_no_response(self):
        """The provider has nothing new to answer, whatever the update's run_llm says."""
        await self._set_up()

        await self._update([self.first], run_llm=True)

        (warning,) = self.warnings
        self.assertIn("changes the context only", warning)
        self.assertFalse(self.context_sync.has_unanswered_content)
        self.assertEqual(await self._responses_requested_by_a_context_frame(), 0)

    async def test_a_transform_that_changes_the_context_only_asks_for_no_response(self):
        await self._set_up()

        await self.context_sync.handle_frame(
            LLMMessagesTransformFrame(transform=lambda messages: messages[:1], run_llm=True),
            FrameDirection.DOWNSTREAM,
        )

        (warning,) = self.warnings
        self.assertIn("changes the context only", warning)
        self.assertEqual(await self._responses_requested_by_a_context_frame(), 0)

    async def test_a_message_an_earlier_update_added_to_the_context_only_can_be_removed(self):
        await self._set_up(deletes_items=True)
        added = _message("C")
        frame = await self._update([self.first, added, self.second])
        self.context.apply_realtime_patch(frame.realtime_patch)
        (warning,) = self.warnings

        await self._update([self.first])

        self.assertEqual(self.sent, [("delete", "item_second")])
        self.assertEqual(self.warnings, [warning])

    async def test_an_appended_message_the_service_made_no_item_for_can_be_removed(self):
        await self._set_up(deletes_items=True)
        note = _message("C", role="developer")
        append = LLMMessagesAppendFrame(messages=[note])
        await self.context_sync.handle_frame(append, FrameDirection.DOWNSTREAM)
        self.context.apply_realtime_patch(append.realtime_patch)
        self.sent.clear()

        await self._update([self.first])

        self.assertEqual(self.sent, [("delete", "item_second")])
        self.assertEqual(self.warnings, [])

    async def test_a_system_message_put_at_the_start_is_left_out_of_what_is_appended(self):
        system = _message("You are helpful.", role="system")
        self.context.set_messages([system, self.first, self.second])
        await self._set_up(deletes_items=True)

        await self._update([_message("Be brief.", role="system"), _message("C")])

        self.assertEqual(
            self.sent,
            [("delete", "item_first"), ("delete", "item_second"), ("append", ["C"], None)],
        )
        (warning,) = self.warnings
        self.assertIn("puts a system message at the start of the context", warning)

    async def test_a_transform_that_adds_at_the_end_is_appended(self):
        await self._set_up()

        frame = LLMMessagesTransformFrame(transform=lambda messages: [*messages, _message("C")])
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)

        self.assertEqual(self.sent, [("append", ["C"], None)])
        self.assertEqual(self.warnings, [])

    async def test_a_message_added_anywhere_else_sends_nothing(self):
        await self._set_up()

        await self._update([self.first, _message("C"), self.second])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("can only add messages at the end", self.warnings[0])

    async def test_messages_added_at_the_end_and_elsewhere_send_nothing(self):
        await self._set_up()

        await self._update([_message("C"), self.first, self.second, _message("D")])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("can only add messages at the end", self.warnings[0])

    async def test_a_rewritten_last_message_is_deleted_and_appended(self):
        await self._set_up(deletes_items=True)

        await self._update([self.first, _message("It's raining.", role="assistant")])

        self.assertEqual(
            self.sent, [("delete", "item_second"), ("append", ["It's raining."], None)]
        )
        self.assertEqual(self.warnings, [])

    async def test_a_replaced_conversation_is_deleted_and_appended(self):
        await self._set_up(deletes_items=True)

        await self._update([_message("C")])

        self.assertEqual(
            self.sent,
            [("delete", "item_first"), ("delete", "item_second"), ("append", ["C"], None)],
        )
        self.assertEqual(self.warnings, [])

    async def test_a_rewritten_last_message_sends_nothing_when_the_service_deletes_nothing(self):
        await self._set_up()

        await self._update([self.first, _message("It's raining.", role="assistant")])

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("can't remove messages", self.warnings[0])


class RealtimeContextSyncEndRemovalTests(unittest.IsolatedAsyncioTestCase):
    """A service can say its provider's conversation only loses its last items safely.

    These tests stand in for a service whose provider changes other items
    when an item between them is deleted.
    """

    def setUp(self):
        self.context_sync = RealtimeContextSync(
            service_name="RealtimeService#0", removes_from_end_only=True
        )
        self.first = _message("What's the weather?")
        self.second = _message("It's sunny.", role="assistant")
        self.third = _message("And tomorrow?")
        self.context = LLMContext([self.first, self.second, self.third])
        self.sent: list[tuple] = []
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

    async def _set_up(self):
        async def append_messages(context_sync, messages, run_llm):
            self.sent.append(("append", [m["content"] for m in messages]))

        async def delete_item(context_sync, item_id):
            self.sent.append(("delete", item_id))

        self.context_sync.add_event_handler("on_append_messages", append_messages)
        self.context_sync.add_event_handler("on_delete_provider_item", delete_item)
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.record_provider_item("item_first", self.first)
        self.context_sync.record_provider_item("item_second", self.second)
        self.context_sync.record_provider_item("item_third", self.third)
        self.context_sync.conversation_set_up()

    async def _update(self, messages) -> LLMMessagesUpdateFrame:
        frame = LLMMessagesUpdateFrame(messages=messages)
        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)
        return frame

    async def test_the_last_messages_are_deleted_last_to_first(self):
        await self._set_up()

        await self._update([self.first])

        self.assertEqual(self.sent, [("delete", "item_third"), ("delete", "item_second")])
        self.assertEqual(self.warnings, [])

    async def test_what_the_user_said_that_the_context_has_yet_to_record_is_deleted_first(self):
        # A turn the user has spoken is the conversation's newest item, so an update
        # deletes it ahead of the items of the context's messages.
        await self._set_up()
        self.context_sync.record_user_speech_provider_item("item_request")

        await self._update([self.first])

        self.assertEqual(
            self.sent,
            [("delete", "item_request"), ("delete", "item_third"), ("delete", "item_second")],
        )
        self.assertEqual(self.warnings, [])

    async def test_every_message_is_deleted_last_to_first(self):
        await self._set_up()

        await self._update([])

        self.assertEqual(
            self.sent,
            [("delete", "item_third"), ("delete", "item_second"), ("delete", "item_first")],
        )

    async def test_a_message_removed_from_anywhere_else_sends_nothing(self):
        await self._set_up()

        frame = await self._update([self.first, self.third])

        self.assertEqual(frame.realtime_patch.removals, [self.second])
        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("can only remove messages from the end", self.warnings[0])

    async def test_the_last_message_and_an_earlier_one_removed_together_send_nothing(self):
        await self._set_up()

        await self._update([self.second])

        self.assertEqual(self.sent, [])
        self.assertIn("can only remove messages from the end", self.warnings[0])

    async def test_a_replaced_last_message_is_deleted_and_appended(self):
        await self._set_up()

        await self._update([self.first, self.second, _message("And next week?")])

        self.assertEqual(self.sent, [("delete", "item_third"), ("append", ["And next week?"])])


class RealtimeContextSyncRolesTheProviderCannotAddTests(unittest.IsolatedAsyncioTestCase):
    """A service can name the roles of the messages its provider's conversation can't gain.

    These tests stand in for a service whose provider takes text from the
    user's side only once a session has started, so it can't add an assistant
    message.
    """

    def setUp(self):
        self.context_sync = RealtimeContextSync(
            service_name="RealtimeService#0", cannot_add_roles={"assistant"}
        )
        self.first = _message("What's the weather?")
        self.context = LLMContext([self.first])
        self.sent: list[list[str]] = []
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

        async def append_messages(context_sync, messages, run_llm):
            self.sent.append([m["content"] for m in messages])

        self.context_sync.add_event_handler("on_append_messages", append_messages)

    async def _set_up(self):
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.conversation_set_up()

    async def test_an_appended_assistant_message_sends_nothing(self):
        await self._set_up()
        answer = _message("It's sunny.", role="assistant")
        frame = LLMMessagesAppendFrame(messages=[answer])

        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)

        self.assertEqual(frame.realtime_patch.appends, [answer])
        self.assertEqual(self.sent, [])
        (warning,) = self.warnings
        self.assertIn("changes the context only", warning)
        self.assertIn("can't add an assistant message", warning)

    async def test_a_provider_that_cannot_add_a_user_message_is_sent_none(self):
        context_sync = RealtimeContextSync(
            service_name="RealtimeService#0", cannot_add_roles={"user", "assistant"}
        )
        sent = []

        async def append_messages(context_sync, messages, run_llm):
            sent.extend(messages)

        context_sync.add_event_handler("on_append_messages", append_messages)
        await context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        context_sync.conversation_set_up()
        note = _message("The order has shipped.", role="developer")

        await context_sync.handle_frame(
            LLMMessagesAppendFrame(messages=[note]), FrameDirection.DOWNSTREAM
        )
        await context_sync.handle_frame(
            LLMMessagesAppendFrame(messages=[_message("Tell me a joke.")]),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(sent, [note])
        (warning,) = self.warnings
        self.assertIn("can't add a user message", warning)

    async def test_an_append_the_provider_does_not_take_asks_for_no_response(self):
        """The provider has nothing new to answer, whatever the append's run_llm says."""
        await self._set_up()
        requests: list[str] = []

        async def request_response(context_sync):
            requests.append("on_request_response")

        self.context_sync.add_event_handler("on_request_response", request_response)

        await self.context_sync.handle_frame(
            LLMMessagesAppendFrame(
                messages=[_message("It's sunny.", role="assistant")], run_llm=True
            ),
            FrameDirection.DOWNSTREAM,
        )
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.UPSTREAM
        )

        self.assertFalse(self.context_sync.has_unanswered_content)
        self.assertEqual(requests, [])

    async def test_an_append_with_an_assistant_message_among_others_sends_none_of_them(self):
        await self._set_up()

        await self.context_sync.handle_frame(
            LLMMessagesAppendFrame(
                messages=[_message("It's sunny.", role="assistant"), _message("And tomorrow?")]
            ),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.warnings), 1)

    async def test_an_appended_user_or_developer_message_goes_through(self):
        await self._set_up()

        await self.context_sync.handle_frame(
            LLMMessagesAppendFrame(
                messages=[
                    _message("The user is in Lisbon.", role="developer"),
                    _message("And tomorrow?"),
                ]
            ),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(self.sent, [["The user is in Lisbon.", "And tomorrow?"]])
        self.assertEqual(self.warnings, [])

    async def test_an_update_that_adds_an_assistant_message_sends_nothing(self):
        await self._set_up()
        frame = LLMMessagesUpdateFrame(
            messages=[self.first, _message("It's sunny.", role="assistant"), _message("Thanks.")]
        )

        await self.context_sync.handle_frame(frame, FrameDirection.DOWNSTREAM)

        self.assertEqual(len(frame.realtime_patch.insertions), 1)
        self.assertEqual(self.sent, [])
        (warning,) = self.warnings
        self.assertIn("can't add an assistant message", warning)

    async def test_a_transform_that_adds_an_assistant_message_sends_nothing(self):
        await self._set_up()

        await self.context_sync.handle_frame(
            LLMMessagesTransformFrame(
                transform=lambda messages: [*messages, _message("It's sunny.", role="assistant")]
            ),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(self.sent, [])
        self.assertIn("can't add an assistant message", self.warnings[0])

    async def test_an_assistant_message_appended_before_the_conversation_is_set_up_is_handed_over(
        self,
    ):
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )

        await self.context_sync.handle_frame(
            LLMMessagesAppendFrame(messages=[_message("It's sunny.", role="assistant")]),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(self.sent, [["It's sunny."]])
        self.assertEqual(self.warnings, [])

    async def test_an_appended_message_the_provider_does_not_take_can_be_removed(self):
        deleted: list[str] = []

        async def delete_item(context_sync, item_id):
            deleted.append(item_id)

        self.context_sync.add_event_handler("on_delete_provider_item", delete_item)
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.record_provider_item("item_first", self.first)
        self.context_sync.conversation_set_up()

        answer = _message("It's sunny.", role="assistant")
        follow_up = _message("And tomorrow?")
        append = LLMMessagesAppendFrame(messages=[answer, follow_up])
        await self.context_sync.handle_frame(append, FrameDirection.DOWNSTREAM)
        self.context.apply_realtime_patch(append.realtime_patch)
        (warning,) = self.warnings

        await self.context_sync.handle_frame(
            LLMMessagesUpdateFrame(messages=[]), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(deleted, ["item_first"])
        self.assertEqual(self.warnings, [warning])

    async def test_a_message_goes_in_after_an_appended_message_the_provider_did_not_take(self):
        inserted: list[tuple[str, str | None]] = []

        async def insert_message(context_sync, message, previous_item_id):
            item_id = f"item_{message['content']}"
            context_sync.record_provider_item(item_id, message)
            inserted.append((item_id, previous_item_id))

        self.context_sync.add_event_handler("on_insert_message", insert_message)
        await self.context_sync.handle_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.context_sync.record_provider_item("item_first", self.first)
        self.context_sync.conversation_set_up()

        answer = _message("It's sunny.", role="assistant")
        append = LLMMessagesAppendFrame(messages=[answer])
        await self.context_sync.handle_frame(append, FrameDirection.DOWNSTREAM)
        self.context.apply_realtime_patch(append.realtime_patch)
        (warning,) = self.warnings

        await self.context_sync.handle_frame(
            LLMMessagesUpdateFrame(messages=[self.first, answer, _message("And tomorrow?")]),
            FrameDirection.DOWNSTREAM,
        )

        self.assertEqual(inserted, [("item_And tomorrow?", "item_first")])
        self.assertEqual(self.warnings, [warning])


if __name__ == "__main__":
    unittest.main()
