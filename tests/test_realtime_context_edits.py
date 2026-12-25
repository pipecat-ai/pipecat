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

A service whose provider removes and inserts conversation items by id also
makes an update or a transform in the provider's conversation: it deletes and
creates the items that stand for the messages the frame changes. A service
whose provider can't do that leaves the provider's conversation as it is, and
logs a warning.

Each service runs against a fake of its provider's connection: the tests feed
it the provider's events and check what it sends back.
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InputImageRawFrame,
    LLMContextFrame,
    LLMContextRealtimeAttachFrame,
    LLMContextRealtimeMessageWrittenFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMMessagesTransformFrame,
    LLMMessagesUpdateFrame,
    LLMTextFrame,
    StartFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.azure.voice_live.llm import AzureVoiceLiveLLMService
from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

SESSION_UPDATED = {"type": "session.updated", "event_id": "ev_session", "session": {}}

RESPONSE = {"id": "resp_1", "object": "realtime.response", "status": "completed", "output": []}

RESPONSE_DONE = {"type": "response.done", "event_id": "ev_done", "response": RESPONSE}


class FakeRealtimeSocket:
    """Stands in for an OpenAI-protocol WebSocket.

    Records what the service sends and hands it the server events a test
    feeds, one at a time.
    """

    def __init__(self):
        self.sent: list[dict] = []
        self._events: asyncio.Queue[str | None] = asyncio.Queue()
        self._idle = asyncio.Event()

    async def feed(self, event: dict):
        """Hand the service a server event and wait until it has handled it."""
        self._idle.clear()
        self._events.put_nowait(json.dumps({"event_id": "event_1", **event}))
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


class ProviderRemovalTests:
    """A service that removes items at its API: an edit's removals are made there too.

    For services that speak the OpenAI Realtime protocol. A subclass builds
    the service and names what differs in its API.
    """

    # The module the service connects from.
    module: str
    # The event the API reports an item it added to the conversation with.
    item_added_event_type = "conversation.item.added"
    # The event the API sends a piece of a spoken reply's transcript with.
    audio_transcript_delta_event_type = "response.output_audio_transcript.delta"
    # The error codes the API refuses a removal or an insertion with.
    refused_change_error_codes: tuple[str, ...]

    def _build_service(self):
        raise NotImplementedError

    async def asyncSetUp(self):
        self.service = self._build_service()
        self.function_calls: list[str] = []

        async def get_weather(params: FunctionCallParams):
            """A tool that keeps running: the tests push its results themselves."""
            self.function_calls.append(params.tool_call_id)
            await asyncio.Event().wait()

        self.service.register_function("get_weather", get_weather)
        self.socket = FakeRealtimeSocket()
        # A function call reads its resources from the pipeline worker.
        setup = frame_processor_setup(
            TaskManager(), pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None)
        )
        with patch(f"{self.module}.websocket_connect", AsyncMock(return_value=self.socket)):
            await self.service.setup(setup)
        self.addAsyncCleanup(self.service.cleanup)

        self.pushed = []

        @self.service.event_handler("on_before_push_frame")
        async def on_before_push_frame(service, frame):
            self.pushed.append(frame)

        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

        await self.socket.feed(SESSION_UPDATED)

    async def _api_reports_an_item(self, item: dict):
        """Have the API report an item it added to the conversation."""
        await self.socket.feed(
            {"type": self.item_added_event_type, "event_id": "ev_added", "item": item}
        )

    async def _api_reports_a_function_call(self, item: dict):
        """Have the API report a function call item, and the arguments the call ends with."""
        await self._api_reports_an_item(item)
        await self.socket.feed(
            {
                "type": "response.function_call_arguments.done",
                "event_id": "ev_arguments",
                "response_id": "resp_1",
                "item_id": item["id"],
                "output_index": 0,
                "call_id": item["call_id"],
                "name": item["name"],
                "arguments": "{}",
            }
        )

    async def _api_transcribes_the_user(self, item_id: str, transcript: str):
        """Have the API report the transcript of an item the user spoke."""
        await self.socket.feed(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": "ev_transcript",
                "item_id": item_id,
                "content_index": 0,
                "transcript": transcript,
            }
        )

    async def _api_sends_reply_text(self, event_type: str):
        """Have the API send a piece of a reply's text, in the item ``item_reply``."""
        await self.socket.feed(
            {
                "type": event_type,
                "event_id": "ev_delta",
                "response_id": "resp_1",
                "item_id": "item_reply",
                "output_index": 0,
                "content_index": 0,
                "delta": "It's sunny.",
            }
        )

    async def _end_response(self):
        """Have the API report that the response the service created is done."""
        await self.socket.feed(RESPONSE_DONE)

    async def _process(self, frame):
        await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)

    def _sent(self) -> list[dict]:
        return self.socket.sent

    def _created_items(self) -> list[dict]:
        return [e["item"] for e in self._sent() if e["type"] == "conversation.item.create"]

    def _created_item_ids(self) -> list[str]:
        return [item["id"] for item in self._created_items()]

    async def _set_up_conversation(self, messages: list) -> list[str]:
        """Run the session's first context frame.

        Returns the ids of the items the service sets the conversation up with.
        """
        self.context = LLMContext(messages)
        await self._process(LLMContextFrame(context=self.context))
        item_ids = self._created_item_ids()
        self.socket.sent.clear()
        return item_ids

    async def _conversation_set_up_after(self, context: LLMContext, edit) -> str:
        """Run a session whose first context frame follows a context edit.

        Returns the conversation items the service sets the session up with,
        as JSON.
        """
        for frame in (
            LLMContextRealtimeAttachFrame(context=context),
            edit,
            LLMContextFrame(context=context),
        ):
            await self._process(frame)
        return json.dumps(self._created_items())

    async def _model_calls_a_function(self) -> list[dict]:
        """Have the model make a call, which the API reports as an item.

        Returns the messages the assistant aggregator writes for the call.
        """
        await self._api_reports_a_function_call(
            {"id": "item_call", "type": "function_call", "call_id": "call_1", "name": "get_weather"}
        )
        return [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]

    async def _function_returns(self, result: str, *, is_final: bool = True):
        await self.service.push_frame(
            FunctionCallResultFrame(
                function_name="get_weather",
                tool_call_id="call_1",
                arguments={},
                result=result,
                properties=FunctionCallResultProperties(is_final=is_final),
            )
        )

    def _deleted_item_ids(self) -> list[str]:
        return [e["item_id"] for e in self._sent() if e["type"] == "conversation.item.delete"]

    def _context_only_warnings(self) -> list[str]:
        return [w for w in self.warnings if "changes the context only" in w]

    async def test_an_update_resets_a_conversation_that_opens_with_a_system_message(self):
        """The system message became the session's instructions, so it has no item to keep."""
        system = {"role": "system", "content": "You are helpful."}
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        item_ids = await self._set_up_conversation([system, question, answer])
        fresh = {"role": "user", "content": "Let's start over."}

        await self._process(LLMMessagesUpdateFrame(messages=[system, fresh]))

        self.assertEqual(sorted(self._deleted_item_ids()), sorted(item_ids))
        (created,) = self._created_items()
        self.assertEqual(created["content"][0]["text"], "Let's start over.")
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_that_changes_the_opening_system_message_keeps_the_instructions(self):
        system = {"role": "system", "content": "You are helpful."}
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([system, question])

        await self._process(
            LLMMessagesUpdateFrame(
                messages=[{"role": "system", "content": "You are thorough."}, question]
            )
        )

        self.assertEqual(self._sent(), [])
        (warning,) = self.warnings
        self.assertIn("puts a system message at the start of the context", warning)

    async def test_an_append_before_the_conversation_is_set_up_still_carries_a_patch(self):
        frame = LLMMessagesAppendFrame(
            messages=[{"role": "developer", "content": "The order has shipped."}]
        )

        await self._process(frame)

        self.assertEqual(self._sent(), [])
        self.assertEqual(frame.realtime_patch.appends, frame.messages)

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

    async def test_an_append_while_the_conversation_is_being_set_up_goes_in_as_an_item(self):
        # Setting the conversation up ends with a session update. A message appended while
        # the service is sending that update came too late for the items the set-up sent.
        sending_session_update = asyncio.Event()
        session_update_may_finish = asyncio.Event()
        send = self.socket.send

        async def hold_the_session_update(message: str):
            if json.loads(message)["type"] == "session.update":
                sending_session_update.set()
                await session_update_may_finish.wait()
            await send(message)

        self.socket.send = hold_the_session_update
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])
        set_up = asyncio.create_task(self._process(LLMContextFrame(context=context)))
        await asyncio.wait_for(sending_session_update.wait(), timeout=5)

        await self._process(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": "The order has shipped."}]
            )
        )
        session_update_may_finish.set()
        await set_up

        self.assertIn("The order has shipped.", json.dumps(self._created_items()))

    async def test_an_update_deletes_the_item_of_a_message_it_removes(self):
        question = {"role": "user", "content": "What's the weather?"}
        (item_id,) = await self._set_up_conversation([question])
        frame = LLMMessagesUpdateFrame(messages=[])

        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [question])
        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.delete")
        self.assertEqual(event["item_id"], item_id)

    async def test_a_transform_deletes_the_item_of_a_message_it_removes(self):
        question = {"role": "user", "content": "What's the weather?"}
        (item_id,) = await self._set_up_conversation([question])
        frame = LLMMessagesTransformFrame(transform=lambda messages: [])

        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [question])
        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.delete")
        self.assertEqual(event["item_id"], item_id)

    async def test_an_update_removes_a_message_an_append_put_in(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        note = {"role": "developer", "content": "The user is in Lisbon."}
        await self._process(LLMMessagesAppendFrame(messages=[note]))
        (item_id,) = self._created_item_ids()
        self.socket.sent.clear()

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.delete")
        self.assertEqual(event["item_id"], item_id)

    async def test_an_update_removes_a_function_call_the_model_made(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        call_messages = await self._model_calls_a_function()
        await self._function_returns("sunny")
        (output_item_id,) = self._created_item_ids()
        self.socket.sent.clear()
        self.context.add_messages(call_messages)

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), ["item_call", output_item_id])

    async def test_removing_only_a_function_calls_result_changes_the_context_only(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        call, result = await self._model_calls_a_function()
        await self._function_returns("sunny")
        self.socket.sent.clear()
        self.context.add_messages([call, result])

        await self._process(LLMMessagesUpdateFrame(messages=[question, call]))

        self.assertEqual(self._sent(), [])
        (warning,) = self._context_only_warnings()
        self.assertIn("some of a function call's messages", warning)

    def _pushed(self, frame_type: type) -> list:
        return [frame for frame in self.pushed if type(frame) is frame_type]

    async def test_a_transcript_of_the_user_names_the_item_the_api_holds_it_in(self):
        await self._api_transcribes_the_user("item_user", "What's the weather?")

        (transcription,) = self._pushed(TranscriptionFrame)
        self.assertEqual(transcription.llm_provider_item_id, "item_user")

    async def test_the_text_of_a_spoken_reply_names_the_item_the_api_holds_it_in(self):
        await self._api_sends_reply_text(self.audio_transcript_delta_event_type)

        (llm_text,) = self._pushed(LLMTextFrame)
        (tts_text,) = self._pushed(TTSTextFrame)
        self.assertEqual(llm_text.llm_provider_item_id, "item_reply")
        self.assertEqual(tts_text.llm_provider_item_id, "item_reply")

    async def test_an_update_removes_what_the_user_said_before_the_context_records_it(self):
        # A function call's handler resets the context with an update, and the model made
        # the call the moment the user asked, without speaking first. The user's request is
        # an item at the API and no message in the context yet. The update has to delete it:
        # left there, the model reads the request again after the reset and makes the same
        # call again, in a loop.
        question = {"role": "user", "content": "What's the weather?"}
        (question_item_id,) = await self._set_up_conversation([question])
        await self._api_reports_an_item({"id": "item_request", "type": "message", "role": "user"})

        await self._process(LLMMessagesUpdateFrame(messages=[]))

        self.assertEqual(self._deleted_item_ids(), ["item_request", question_item_id])
        self.assertEqual(self._context_only_warnings(), [])

    async def test_a_user_message_the_service_added_is_not_taken_for_an_unrecorded_turn(self):
        # The API reports every item it adds, the ones the service created included. An
        # update that removes the conversation's last message deletes what the user said
        # that the context has yet to record, and must leave a user message it keeps.
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        await self._process(LLMContextFrame(context=LLMContext([question, answer])))
        question_item, answer_item = self._created_items()
        self.socket.sent.clear()
        await self._api_reports_an_item(question_item)

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [answer_item["id"]])

    async def test_an_update_removes_what_the_user_and_the_bot_said(self):
        opening = {"role": "user", "content": "Hello."}
        await self._set_up_conversation([opening])
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        self.context.add_messages([question, answer])
        await self._process(
            LLMContextRealtimeMessageWrittenFrame(message=question, provider_item_ids=["item_user"])
        )
        await self._process(
            LLMContextRealtimeMessageWrittenFrame(message=answer, provider_item_ids=["item_reply"])
        )

        await self._process(LLMMessagesUpdateFrame(messages=[opening]))

        self.assertEqual(self._deleted_item_ids(), ["item_user", "item_reply"])
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_that_asks_to_run_is_answered_when_the_aggregator_asks(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        await self._end_response()
        await self._process(LLMMessagesUpdateFrame(messages=[], run_llm=True))
        self.socket.sent.clear()

        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.UPSTREAM
        )

        self.assertEqual([e["type"] for e in self._sent()], ["response.create"])

    async def test_a_change_the_api_refuses_leaves_the_session_running(self):
        for code in self.refused_change_error_codes:
            with self.subTest(code=code):
                # The socket hands over an event only while the service is still
                # receiving, so feeding the error also shows the session carries on.
                await self.socket.feed(
                    {
                        "type": "error",
                        "event_id": "event_1",
                        "error": {
                            "type": "invalid_request_error",
                            "code": code,
                            "message": "The item does not exist.",
                        },
                    }
                )

                self.assertEqual(self._pushed(ErrorFrame), [])


class SetUpItemPerMessageTests:
    """A service that sets a conversation up with an item for each message.

    Used with :class:`ProviderRemovalTests`.
    """

    # The role of the item the service makes for a system or a developer message.
    system_message_item_role = "system"

    CALL = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{}"},
            }
        ],
    }
    RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}

    async def test_a_session_starts_with_an_item_for_each_message_in_its_role(self):
        await self._process(
            LLMContextFrame(
                context=LLMContext(
                    [
                        {"role": "user", "content": "What's the weather?"},
                        self.CALL,
                        self.RESULT,
                        {"role": "assistant", "content": "It's sunny."},
                        {"role": "system", "content": "The caller is a Platinum member."},
                    ]
                )
            )
        )

        self.assertEqual(
            [(item["type"], item.get("role")) for item in self._created_items()],
            [
                ("message", "user"),
                ("function_call", None),
                ("function_call_output", None),
                ("message", "assistant"),
                ("message", self.system_message_item_role),
            ],
        )

    async def test_an_update_removes_one_of_the_messages_a_session_started_with(self):
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        _, answer_item_id = await self._set_up_conversation([question, answer])

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.delete")
        self.assertEqual(event["item_id"], answer_item_id)

    async def test_an_update_removes_a_function_call_a_session_started_with(self):
        question = {"role": "user", "content": "What's the weather?"}
        _, call_item_id, output_item_id = await self._set_up_conversation(
            [question, self.CALL, self.RESULT]
        )

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [call_item_id, output_item_id])

    async def test_a_function_call_a_session_started_with_is_not_a_call_the_model_makes(self):
        await self._process(LLMContextFrame(context=LLMContext([self.CALL, self.RESULT])))
        call_item = self._created_items()[0]

        await self._api_reports_a_function_call(call_item)

        self.assertEqual(self.function_calls, [])

    async def test_an_update_adds_a_function_call_and_its_result_as_items_of_their_own(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])

        await self._process(LLMMessagesUpdateFrame(messages=[question, self.CALL, self.RESULT]))

        call_item, output_item = self._created_items()
        self.assertEqual((call_item["type"], call_item["call_id"]), ("function_call", "call_1"))
        self.assertEqual(
            (output_item["type"], output_item["call_id"], output_item["output"]),
            ("function_call_output", "call_1", "sunny"),
        )
        self.assertEqual(self._context_only_warnings(), [])

    async def test_a_function_call_an_update_adds_is_not_a_call_the_model_makes(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        await self._process(LLMMessagesUpdateFrame(messages=[question, self.CALL, self.RESULT]))
        call_item = self._created_items()[0]

        await self._api_reports_a_function_call(call_item)

        self.assertEqual(self.function_calls, [])

    async def test_an_update_removes_a_function_call_an_earlier_update_put_in(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        await self._process(LLMMessagesUpdateFrame(messages=[question, self.CALL, self.RESULT]))
        item_ids = self._created_item_ids()
        self.socket.sent.clear()

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), item_ids)


class ProviderInsertionTests:
    """A service that also inserts items at its API, each in its place.

    A mixin for a :class:`ProviderRemovalTests` test case.
    """

    # The content type the service's API takes for an assistant message's text.
    assistant_content_type = "output_text"

    async def test_an_inserted_message_goes_in_after_the_item_of_the_message_before_it(self):
        question = {"role": "user", "content": "What's the weather?"}
        (item_id,) = await self._set_up_conversation([question])
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.create")
        self.assertEqual(event["previous_item_id"], item_id)
        self.assertEqual(event["item"]["content"][0]["text"], "The user is in Lisbon.")

    async def test_an_inserted_assistant_message_goes_in_as_an_assistant_item(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        answer = {"role": "assistant", "content": "It's sunny."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, answer]))

        (event,) = self._sent()
        self.assertEqual(event["item"]["role"], "assistant")
        self.assertEqual(event["item"]["content"][0]["type"], self.assistant_content_type)

    async def test_a_message_inserted_first_goes_in_at_the_root(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[note, question]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.create")
        self.assertEqual(event["previous_item_id"], "root")

    async def test_an_inserted_function_call_result_goes_in_after_the_item_of_its_call(self):
        question = {"role": "user", "content": "What's the weather?"}
        thanks = {"role": "user", "content": "Thanks."}
        question_item_id, _ = await self._set_up_conversation([question, thanks])

        await self._process(
            LLMMessagesUpdateFrame(messages=[question, self.CALL, self.RESULT, thanks])
        )

        call_event, output_event = self._sent()
        self.assertEqual(call_event["item"]["type"], "function_call")
        self.assertEqual(call_event["previous_item_id"], question_item_id)
        self.assertEqual(output_event["item"]["type"], "function_call_output")
        self.assertEqual(output_event["previous_item_id"], call_event["item"]["id"])

    async def test_an_update_removes_a_message_an_earlier_update_put_in(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        note = {"role": "developer", "content": "The user is in Lisbon."}
        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))
        (item_id,) = self._created_item_ids()
        self.socket.sent.clear()

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.delete")
        self.assertEqual(event["item_id"], item_id)


class FakeUltravoxSocket:
    """An open Ultravox call that records the messages sent on it."""

    def __init__(self):
        self.sent: list[dict] = []
        self._closed = asyncio.Event()

    async def send(self, message: str | bytes):
        if isinstance(message, str):
            self.sent.append(json.loads(message))

    async def close(self):
        self._closed.set()

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        await self._closed.wait()
        raise StopAsyncIteration


class TestUltravoxContextEdits(unittest.IsolatedAsyncioTestCase):
    """Ultravox only adds to the end of its conversation.

    An edit that removes a message, or adds one anywhere else, changes the
    context only.
    """

    async def asyncSetUp(self):
        mod = pytest.importorskip("pipecat.services.ultravox.llm")
        self.service = mod.UltravoxRealtimeLLMService(
            params=mod.JoinUrlInputParams(join_url="wss://ultravox.test/call"),
        )
        self.socket = FakeUltravoxSocket()

        async def connect(url):
            return self.socket

        task_manager = TaskManager()
        await self.service.setup(frame_processor_setup(task_manager))
        self.addAsyncCleanup(self._clean_up, task_manager)
        # The call is connected.
        with patch(
            "pipecat.services.ultravox.llm.websocket_client", SimpleNamespace(connect=connect)
        ):
            await self._process(StartFrame())
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

    async def _clean_up(self, task_manager: TaskManager):
        await self.service.cleanup()
        for task in list(task_manager.current_tasks()):
            await task_manager.cancel_task(task)

    async def _process(self, frame):
        await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def test_an_update_changes_the_context_only_and_says_so(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._process(LLMContextFrame(context=LLMContext([question])))

        frame = LLMMessagesUpdateFrame(messages=[])
        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [question])
        self.assertEqual(self.socket.sent, [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can't remove messages", warning)

    async def test_a_transform_changes_the_context_only_and_says_so(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._process(LLMContextFrame(context=LLMContext([question])))

        frame = LLMMessagesTransformFrame(
            transform=lambda messages: [{"role": "developer", "content": "Be brief."}, *messages]
        )
        await self._process(frame)

        self.assertEqual(len(frame.realtime_patch.insertions), 1)
        self.assertEqual(self.socket.sent, [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can only add messages at the end", warning)

    async def test_an_update_that_adds_at_the_end_reaches_the_api(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._process(LLMContextFrame(context=LLMContext([question])))
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))

        (message,) = self.socket.sent
        self.assertEqual(message["type"], "user_text_message")
        self.assertEqual(message["text"], "The user is in Lisbon.")
        self.assertEqual([w for w in self.warnings if "changes the context only" in w], [])

    async def test_an_appended_assistant_message_changes_the_context_only_and_says_so(self):
        await self._process(
            LLMContextFrame(
                context=LLMContext([{"role": "user", "content": "What's the weather?"}])
            )
        )
        answer = {"role": "assistant", "content": "It's sunny."}

        frame = LLMMessagesAppendFrame(messages=[answer])
        await self._process(frame)

        self.assertEqual(frame.realtime_patch.appends, [answer])
        self.assertEqual(self.socket.sent, [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can't add an assistant message", warning)


class AzureVoiceLiveContextEditTests(ProviderRemovalTests, SetUpItemPerMessageTests):
    """What Voice Live does with any model. A subclass names the model."""

    module = "pipecat.services.azure.voice_live.llm"
    item_added_event_type = "conversation.item.created"
    audio_transcript_delta_event_type = "response.audio_transcript.delta"
    refused_change_error_codes = (
        "item_delete_invalid_item_id",
        "item_create_invalid_previous_item_id",
    )
    model: str

    def _build_service(self):
        return AzureVoiceLiveLLMService(
            api_key="test",
            endpoint="https://my-resource.services.ai.azure.com",
            settings=AzureVoiceLiveLLMService.Settings(model=self.model),
        )

    async def test_an_assistant_message_a_session_started_with_is_not_a_reply_the_model_starts(
        self,
    ):
        await self._process(
            LLMContextFrame(context=LLMContext([{"role": "assistant", "content": "It's sunny."}]))
        )
        (assistant_item,) = self._created_items()

        await self._api_reports_an_item(assistant_item)

        self.assertEqual(self._pushed(LLMFullResponseStartFrame), [])

    async def test_the_text_of_a_text_reply_names_the_item_the_api_holds_it_in(self):
        await self._api_sends_reply_text("response.text.delta")

        (llm_text,) = self._pushed(LLMTextFrame)
        self.assertEqual(llm_text.llm_provider_item_id, "item_reply")


class TestAzureVoiceLiveContextEdits(
    AzureVoiceLiveContextEditTests, unittest.IsolatedAsyncioTestCase
):
    """With a model that adds every new item at the end, Voice Live removes items and adds at the end."""

    model = "gpt-4o-mini"

    async def test_a_message_added_at_the_end_goes_in_at_the_end(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.create")
        self.assertNotIn("previous_item_id", event)
        self.assertEqual(event["item"]["content"][0]["text"], "The user is in Lisbon.")
        self.assertEqual(self._context_only_warnings(), [])

    async def test_a_rewritten_last_message_is_deleted_and_added_at_the_end(self):
        question = {"role": "user", "content": "What's the weather?"}
        (item_id,) = await self._set_up_conversation([question])

        await self._process(
            LLMMessagesUpdateFrame(messages=[{"role": "user", "content": "Tell me a joke."}])
        )

        deleted, created = self._sent()
        self.assertEqual(
            (deleted["type"], deleted["item_id"]), ("conversation.item.delete", item_id)
        )
        self.assertEqual(created["type"], "conversation.item.create")
        self.assertNotIn("previous_item_id", created)
        self.assertEqual(created["item"]["content"][0]["text"], "Tell me a joke.")

    async def test_a_message_added_at_the_end_can_be_removed_again(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        note = {"role": "developer", "content": "The user is in Lisbon."}
        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))
        (item_id,) = self._created_item_ids()
        self.socket.sent.clear()

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [item_id])

    async def test_an_update_that_adds_a_message_anywhere_else_changes_the_context_only(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        note = {"role": "developer", "content": "The user is in Lisbon."}
        frame = LLMMessagesUpdateFrame(messages=[note, question])

        await self._process(frame)

        self.assertEqual(len(frame.realtime_patch.insertions), 1)
        self.assertEqual(self._sent(), [])
        (warning,) = self._context_only_warnings()
        self.assertIn("can only add messages at the end", warning)


class TestAzureVoiceLiveRealtimeModelContextEdits(
    AzureVoiceLiveContextEditTests, ProviderInsertionTests, unittest.IsolatedAsyncioTestCase
):
    """With a model that puts a new item where the request names, Voice Live also inserts in place."""

    model = "gpt-realtime"
    assistant_content_type = "text"


class TestInworldRealtimeContextEdits(
    ProviderRemovalTests,
    SetUpItemPerMessageTests,
    ProviderInsertionTests,
    unittest.IsolatedAsyncioTestCase,
):
    module = "pipecat.services.inworld.realtime.llm"
    refused_change_error_codes = ("item_not_found",)
    # With a Gemini model, Inworld fails on a conversation that holds only "system" items.
    system_message_item_role = "user"

    def _build_service(self):
        return InworldRealtimeLLMService(api_key="test")


class FakeBedrockStream:
    """Stands in for a Nova Sonic stream and records the events sent on it."""

    def __init__(self):
        self.events: list[dict] = []
        self.input_stream = SimpleNamespace(send=self._send)

    async def _send(self, chunk):
        self.events.append(json.loads(chunk.value.bytes_.decode("utf-8"))["event"])

    async def await_output(self):
        await asyncio.Event().wait()

    async def close(self):
        pass

    def texts(self) -> list[tuple[str, str]]:
        """Each text sent, with the role it was sent in."""
        roles = {}
        texts = []
        for event in self.events:
            if "contentStart" in event and event["contentStart"]["type"] == "TEXT":
                start = event["contentStart"]
                roles[start["contentName"]] = start["role"]
            elif "textInput" in event:
                text = event["textInput"]
                texts.append((text["content"], roles[text["contentName"]]))
        return texts

    def tool_results(self) -> list[dict]:
        return [e["toolResult"] for e in self.events if "toolResult" in e]


class TestNovaSonicContextEdits(unittest.IsolatedAsyncioTestCase):
    """Nova Sonic only adds to the end of its conversation.

    An edit that removes a message, or adds one anywhere else, changes the
    context only.
    """

    async def asyncSetUp(self):
        pytest.importorskip("aws_sdk_bedrock_runtime")
        from pipecat.services.aws.nova_sonic.llm import AWSNovaSonicLLMService

        stream = FakeBedrockStream()
        self.stream = stream

        class FakeStreamNovaSonic(AWSNovaSonicLLMService):
            def create_client(self):
                return SimpleNamespace(
                    invoke_model_with_bidirectional_stream=AsyncMock(return_value=stream)
                )

        self.service = FakeStreamNovaSonic(secret_access_key="k", access_key_id="i", region="r")
        # Setting the service up opens the stream, which then waits for the
        # session's first context.
        task_manager = TaskManager()
        await self.service.setup(frame_processor_setup(task_manager))
        # Cancel the service's tasks rather than disconnect, which pauses for a
        # second to let the stream close.
        self.addAsyncCleanup(self._cancel_tasks, task_manager)
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

    async def _cancel_tasks(self, task_manager: TaskManager):
        for task in task_manager.current_tasks():
            await task_manager.cancel_task(task)

    async def _process(self, frame):
        await self.service.process_frame(frame, FrameDirection.DOWNSTREAM)

    def _texts(self) -> list[str]:
        return [text for text, _ in self.stream.texts()]

    async def _start_session(self, context: LLMContext):
        """Run the session's first context frame."""
        await self._process(LLMContextFrame(context=context))
        self.stream.events.clear()

    async def test_an_update_changes_the_context_only_and_says_so(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))

        frame = LLMMessagesUpdateFrame(messages=[])
        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [question])
        self.assertEqual(self._texts(), [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can't remove messages", warning)

    async def test_a_transform_changes_the_context_only_and_says_so(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))

        frame = LLMMessagesTransformFrame(
            transform=lambda messages: [{"role": "developer", "content": "Be brief."}, *messages]
        )
        await self._process(frame)

        self.assertEqual(len(frame.realtime_patch.insertions), 1)
        self.assertEqual(self._texts(), [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can only add messages at the end", warning)

    async def test_an_appended_assistant_message_changes_the_context_only_and_says_so(self):
        await self._start_session(LLMContext([{"role": "user", "content": "What's the weather?"}]))
        answer = {"role": "assistant", "content": "It's sunny."}

        frame = LLMMessagesAppendFrame(messages=[answer])
        await self._process(frame)

        self.assertEqual(frame.realtime_patch.appends, [answer])
        self.assertEqual(self._texts(), [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can't add an assistant message", warning)

    async def test_an_appended_developer_message_goes_in_as_user_text(self):
        await self._start_session(LLMContext([{"role": "user", "content": "What's the weather?"}]))

        await self._process(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": "The user is in Lisbon."}]
            )
        )

        self.assertEqual(self.stream.texts(), [("The user is in Lisbon.", "USER")])

    async def test_a_function_call_result_a_context_only_edit_adds_is_not_sent(self):
        # A transform adds a function call and its result, which Nova Sonic can't take: the
        # edit changes the context only. Nova never made the call, and closes its stream
        # ("Not expecting a tool result") if the result is sent at the next context frame.
        question = {"role": "user", "content": "What's the weather?"}
        context = LLMContext([question])
        await self._start_session(context)
        call = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        }
        result = {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}

        frame = LLMMessagesTransformFrame(transform=lambda messages: [*messages, call, result])
        await self._process(frame)
        context.apply_realtime_patch(frame.realtime_patch)
        await self.service.process_frame(LLMContextFrame(context=context), FrameDirection.UPSTREAM)

        self.assertEqual(len([w for w in self.warnings if "changes the context only" in w]), 1)
        self.assertEqual(self.stream.tool_results(), [])

    async def test_an_update_that_adds_at_the_end_reaches_the_api(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))

        self.assertEqual(self._texts(), ["The user is in Lisbon."])
        self.assertEqual([w for w in self.warnings if "changes the context only" in w], [])

    async def test_an_update_ahead_of_the_first_context_is_in_the_session_it_starts(self):
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])

        for frame in (
            LLMContextRealtimeAttachFrame(context=context),
            LLMMessagesUpdateFrame(messages=[{"role": "user", "content": "What's the time?"}]),
            LLMContextFrame(context=context),
        ):
            await self._process(frame)

        self.assertEqual(self._texts(), ["What's the time?"])

    async def test_an_append_ahead_of_the_first_context_is_in_the_session_it_starts(self):
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])

        for frame in (
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "And the time?"}]),
            LLMContextFrame(context=context),
        ):
            await self._process(frame)

        self.assertEqual(self._texts(), ["What's the weather?", "And the time?"])


class TestGrokRealtimeContextEdits(unittest.IsolatedAsyncioTestCase):
    """Grok Realtime removes messages from the end of the API's conversation, and adds them there.

    An edit that removes or adds a message anywhere else changes the context
    only.
    """

    async def asyncSetUp(self):
        self.service = GrokRealtimeLLMService(api_key="test")
        self.socket = FakeRealtimeSocket()
        with patch(
            "pipecat.services.xai.realtime.llm.websocket_connect",
            AsyncMock(return_value=self.socket),
        ):
            # A setup outside a pipeline, with the worker a function call reads
            # its resources from.
            await self.service.setup(
                frame_processor_setup(
                    TaskManager(),
                    pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None),
                )
            )
        self.addAsyncCleanup(self.service.cleanup)

        self.pushed: list = []

        @self.service.event_handler("on_before_push_frame")
        async def on_before_push_frame(service, frame):
            self.pushed.append(frame)

        await self.socket.feed(SESSION_UPDATED)
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

    async def _process(self, frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        await self.service.process_frame(frame, direction)

    def _sent(self) -> list[dict]:
        return self.socket.sent

    def _created_item_ids(self) -> list[str]:
        return [e["item"]["id"] for e in self._sent() if e["type"] == "conversation.item.create"]

    def _deleted_item_ids(self) -> list[str]:
        return [e["item_id"] for e in self._sent() if e["type"] == "conversation.item.delete"]

    def _context_only_warnings(self) -> list[str]:
        return [w for w in self.warnings if "changes the context only" in w]

    def _pushed(self, frame_type: type) -> list:
        return [frame for frame in self.pushed if type(frame) is frame_type]

    async def _api_reports_item(self, item: dict):
        """Have the API report an item it added to the conversation."""
        await self.socket.feed({"type": "conversation.item.added", "item": item})

    async def _start_session(self, context: LLMContext) -> list[str]:
        """Run the session's first context frame, and the response it creates to its end.

        Returns the ids of the items the service sets the conversation up with.
        """
        await self._process(LLMContextFrame(context=context))
        item_ids = self._created_item_ids()
        await self.socket.feed(RESPONSE_DONE)
        self.socket.sent.clear()
        return item_ids

    async def _append(self, message: dict) -> str:
        """Append a message. Returns the id of the item the service creates for it."""
        await self._process(LLMMessagesAppendFrame(messages=[message]))
        (item_id,) = self._created_item_ids()
        self.socket.sent.clear()
        return item_id

    async def test_an_append_while_the_conversation_is_being_set_up_goes_in_as_an_item(self):
        # Setting the conversation up ends with a session update. A message appended while
        # the service is sending that update came too late for the items the set-up sent.
        sending_session_update = asyncio.Event()
        session_update_may_finish = asyncio.Event()
        send = self.socket.send

        async def hold_the_session_update(message: str):
            if json.loads(message)["type"] == "session.update":
                sending_session_update.set()
                await session_update_may_finish.wait()
            await send(message)

        self.socket.send = hold_the_session_update
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])
        set_up = asyncio.create_task(self._process(LLMContextFrame(context=context)))
        await asyncio.wait_for(sending_session_update.wait(), timeout=5)

        await self._process(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": "The order has shipped."}]
            )
        )
        session_update_may_finish.set()
        await set_up

        created_items = [e["item"] for e in self._sent() if e["type"] == "conversation.item.create"]
        self.assertIn("The order has shipped.", json.dumps(created_items))

    async def test_an_update_removes_what_the_user_said_before_the_context_records_it(self):
        # A function call's handler resets the context with an update, and the model made
        # the call the moment the user asked, without speaking first. The user's request is
        # an item at the API and no message in the context yet. The update has to delete it,
        # ahead of the older items: left there, the model reads the request again after the
        # reset and makes the same call again, in a loop.
        question = {"role": "user", "content": "What's the weather?"}
        (question_item_id,) = await self._start_session(LLMContext([question]))
        await self._api_reports_item({"id": "item_request", "type": "message", "role": "user"})

        await self._process(LLMMessagesUpdateFrame(messages=[]))

        self.assertEqual(self._deleted_item_ids(), ["item_request", question_item_id])
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_removes_the_last_messages_last_to_first(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))
        city = {"role": "developer", "content": "The user is in Lisbon."}
        units = {"role": "developer", "content": "The user wants Celsius."}
        city_item_id = await self._append(city)
        units_item_id = await self._append(units)

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [units_item_id, city_item_id])
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_resets_a_conversation_that_opens_with_a_system_message(self):
        """The system message became the session's instructions, so it has no item to keep."""
        system = {"role": "system", "content": "You are helpful."}
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        question_item_id, answer_item_id = await self._start_session(
            LLMContext([system, question, answer])
        )
        fresh = {"role": "user", "content": "Let's start over."}

        await self._process(LLMMessagesUpdateFrame(messages=[system, fresh]))

        self.assertEqual(self._deleted_item_ids(), [answer_item_id, question_item_id])
        (created,) = [e["item"] for e in self._sent() if e["type"] == "conversation.item.create"]
        self.assertEqual(created["content"][0]["text"], "Let's start over.")
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_that_empties_the_conversation_removes_every_item(self):
        question = {"role": "user", "content": "What's the weather?"}
        (question_item_id,) = await self._start_session(LLMContext([question]))
        note_item_id = await self._append(
            {"role": "developer", "content": "The user is in Lisbon."}
        )

        await self._process(LLMMessagesUpdateFrame(messages=[]))

        self.assertEqual(self._deleted_item_ids(), [note_item_id, question_item_id])

    async def test_a_rewritten_last_message_is_deleted_and_added_at_the_end(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))
        note_item_id = await self._append(
            {"role": "developer", "content": "The user is in Lisbon."}
        )
        rewritten = {"role": "developer", "content": "The user is in Porto."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, rewritten]))

        deleted, created = self._sent()
        self.assertEqual(
            (deleted["type"], deleted["item_id"]), ("conversation.item.delete", note_item_id)
        )
        self.assertEqual(created["type"], "conversation.item.create")
        self.assertEqual(created["item"]["content"][0]["text"], "The user is in Porto.")

    async def test_an_update_that_removes_a_message_from_anywhere_else_changes_the_context_only(
        self,
    ):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))
        city = {"role": "developer", "content": "The user is in Lisbon."}
        units = {"role": "developer", "content": "The user wants Celsius."}
        await self._append(city)
        await self._append(units)
        frame = LLMMessagesUpdateFrame(messages=[question, units])

        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [city])
        self.assertEqual(self._sent(), [])
        (warning,) = self._context_only_warnings()
        self.assertIn("can only remove messages from the end", warning)

    async def test_a_transform_that_adds_a_message_at_the_start_changes_the_context_only(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))

        frame = LLMMessagesTransformFrame(
            transform=lambda messages: [{"role": "developer", "content": "Be brief."}, *messages]
        )
        await self._process(frame)

        self.assertEqual(len(frame.realtime_patch.insertions), 1)
        self.assertEqual(self._sent(), [])
        (warning,) = self._context_only_warnings()
        self.assertIn("can't add messages at the start", warning)

    async def test_an_inserted_message_goes_in_after_the_item_of_the_message_before_it(self):
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        question_item_id, _ = await self._start_session(LLMContext([question, answer]))
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, note, answer]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.create")
        self.assertEqual(event["previous_item_id"], question_item_id)
        self.assertEqual(event["item"]["content"][0]["text"], "The user is in Lisbon.")
        self.assertEqual(self._context_only_warnings(), [])

    async def test_a_message_that_replaces_the_whole_conversation_names_no_item_to_follow(self):
        question = {"role": "user", "content": "What's the weather?"}
        (question_item_id,) = await self._start_session(LLMContext([question]))
        fresh = {"role": "user", "content": "Let's start over."}

        await self._process(LLMMessagesUpdateFrame(messages=[fresh]))

        deleted, created = self._sent()
        self.assertEqual(deleted["item_id"], question_item_id)
        self.assertEqual(created["item"]["content"][0]["text"], "Let's start over.")
        self.assertNotIn("previous_item_id", created)
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_that_adds_at_the_end_reaches_the_api(self):
        question = {"role": "user", "content": "What's the weather?"}
        (question_item_id,) = await self._start_session(LLMContext([question]))
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))

        (event,) = self._sent()
        self.assertEqual(event["type"], "conversation.item.create")
        self.assertEqual(event["previous_item_id"], question_item_id)
        self.assertEqual(event["item"]["content"][0]["text"], "The user is in Lisbon.")
        self.assertEqual(self._context_only_warnings(), [])

    CALL = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{}"},
            }
        ],
    }
    RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}

    async def test_a_session_starts_with_an_item_for_each_message_in_its_role(self):
        await self._process(
            LLMContextFrame(
                context=LLMContext(
                    [
                        {"role": "user", "content": "What's the weather?"},
                        self.CALL,
                        self.RESULT,
                        {"role": "assistant", "content": "It's sunny."},
                        {"role": "system", "content": "The caller is a Platinum member."},
                    ]
                )
            )
        )

        items = [e["item"] for e in self._sent() if e["type"] == "conversation.item.create"]
        self.assertEqual(
            [(item["type"], item.get("role")) for item in items],
            [
                ("message", "user"),
                ("function_call", None),
                ("function_call_output", None),
                ("message", "assistant"),
                ("message", "user"),
            ],
        )

    async def test_an_update_removes_the_last_of_the_messages_a_session_started_with(self):
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        _, answer_item_id = await self._start_session(LLMContext([question, answer]))

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [answer_item_id])
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_removes_a_function_call_a_session_started_with(self):
        question = {"role": "user", "content": "What's the weather?"}
        _, call_item_id, output_item_id = await self._start_session(
            LLMContext([question, self.CALL, self.RESULT])
        )

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [output_item_id, call_item_id])

    async def test_an_update_adds_a_function_call_and_its_result_as_items_of_their_own(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))

        await self._process(LLMMessagesUpdateFrame(messages=[question, self.CALL, self.RESULT]))

        call_item, output_item = [
            e["item"] for e in self._sent() if e["type"] == "conversation.item.create"
        ]
        self.assertEqual((call_item["type"], call_item["call_id"]), ("function_call", "call_1"))
        self.assertEqual(
            (output_item["type"], output_item["call_id"], output_item["output"]),
            ("function_call_output", "call_1", "sunny"),
        )
        self.assertEqual(self._context_only_warnings(), [])

    async def test_an_update_removes_a_function_call_an_earlier_update_put_in(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))
        await self._process(LLMMessagesUpdateFrame(messages=[question, self.CALL, self.RESULT]))
        call_item_id, output_item_id = self._created_item_ids()
        self.socket.sent.clear()

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [output_item_id, call_item_id])

    async def test_a_function_call_a_session_started_with_is_not_a_call_the_model_makes(self):
        await self._process(LLMContextFrame(context=LLMContext([self.CALL, self.RESULT])))
        call_item = next(e["item"] for e in self._sent() if e["type"] == "conversation.item.create")

        await self._api_reports_item(call_item)

        # The service runs a call the model makes once its arguments are complete.
        await self.socket.feed(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": "{}",
            }
        )
        self.assertEqual(self._pushed(FunctionCallsStartedFrame), [])

    async def test_an_update_removes_a_function_call_the_model_made(self):
        async def get_weather(params: FunctionCallParams):
            # Keeps running: the test pushes its result.
            await asyncio.Event().wait()

        self.service.register_function("get_weather", get_weather)
        question = {"role": "user", "content": "What's the weather?"}
        context = LLMContext([question])
        await self._start_session(context)
        await self._api_reports_item(
            {"id": "item_call", "type": "function_call", "call_id": "call_1", "name": "get_weather"}
        )
        await self.socket.feed(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": "{}",
            }
        )
        await self.service.push_frame(
            FunctionCallResultFrame(
                function_name="get_weather", tool_call_id="call_1", arguments={}, result="sunny"
            )
        )
        (output_item_id,) = self._created_item_ids()
        self.socket.sent.clear()
        context.add_messages(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ]
        )

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [output_item_id, "item_call"])

    async def test_a_transcript_of_the_user_names_the_item_the_api_holds_it_in(self):
        await self.socket.feed(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "item_user",
                "transcript": "What's the weather?",
            }
        )

        (transcription,) = self._pushed(TranscriptionFrame)
        self.assertEqual(transcription.llm_provider_item_id, "item_user")

    async def test_the_text_of_a_spoken_reply_names_the_item_the_api_holds_it_in(self):
        await self.socket.feed(
            {
                "type": "response.output_audio_transcript.delta",
                "item_id": "item_reply",
                "response_id": "resp_1",
                "delta": "It's sunny.",
            }
        )

        (llm_text,) = self._pushed(LLMTextFrame)
        (tts_text,) = self._pushed(TTSTextFrame)
        self.assertEqual(llm_text.llm_provider_item_id, "item_reply")
        self.assertEqual(tts_text.llm_provider_item_id, "item_reply")

    async def test_an_update_removes_what_the_user_and_the_bot_said_last(self):
        opening = {"role": "user", "content": "Hello."}
        context = LLMContext([opening])
        await self._start_session(context)
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        context.add_messages([question, answer])
        await self._process(
            LLMContextRealtimeMessageWrittenFrame(message=question, provider_item_ids=["item_user"])
        )
        await self._process(
            LLMContextRealtimeMessageWrittenFrame(message=answer, provider_item_ids=["item_reply"])
        )

        await self._process(LLMMessagesUpdateFrame(messages=[opening]))

        self.assertEqual(self._deleted_item_ids(), ["item_reply", "item_user"])
        self.assertEqual(self._context_only_warnings(), [])

    async def test_a_delete_the_api_refuses_leaves_the_session_running(self):
        await self.socket.feed(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_request_error",
                    "message": "Item not found: item_1",
                },
            }
        )

        self.assertEqual(self._pushed(ErrorFrame), [])

    async def test_an_update_ahead_of_the_first_context_is_in_the_session_it_starts(self):
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])

        for frame in (
            LLMContextRealtimeAttachFrame(context=context),
            LLMMessagesUpdateFrame(messages=[{"role": "user", "content": "What's the time?"}]),
            LLMContextFrame(context=context),
        ):
            await self._process(frame)

        items = json.dumps([e["item"] for e in self._sent() if "item" in e])
        self.assertIn("What's the time?", items)
        self.assertNotIn("What's the weather?", items)

    async def test_an_update_that_asks_to_run_is_answered_when_the_aggregator_asks(self):
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])
        await self._start_session(context)
        await self._process(LLMMessagesUpdateFrame(messages=[], run_llm=True))
        self.socket.sent.clear()

        await self._process(LLMContextFrame(context=context), FrameDirection.UPSTREAM)

        self.assertEqual([e["type"] for e in self._sent()], ["response.create"])


class TestGeminiLiveContextEdits(unittest.IsolatedAsyncioTestCase):
    """The Gemini Live API only adds to the end of its conversation.

    An edit that removes a message, or adds one anywhere else, changes the
    context only.
    """

    async def asyncSetUp(self):
        pytest.importorskip("google.genai")
        from tests.gemini_live_helpers import FakeLiveAPI, LivePipeline

        live = FakeLiveAPI()
        self.pipeline = LivePipeline(live.service())
        await self.enterAsyncContext(self.pipeline.running())
        await live.connected()
        self.session = live.session
        self.warnings: list[str] = []
        handler_id = logger.add(self.warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, handler_id)

    async def _process(self, frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        await self.pipeline.send(frame, direction=direction)

    async def _start_session(self, context: LLMContext):
        """Run the session's first context frame."""
        await self._process(LLMContextFrame(context=context))
        self.session.sent.clear()

    async def test_an_update_changes_the_context_only_and_says_so(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))

        frame = LLMMessagesUpdateFrame(messages=[])
        await self._process(frame)

        self.assertEqual(frame.realtime_patch.removals, [question])
        self.assertEqual(self.session.sent, [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can't remove messages", warning)

    async def test_a_transform_changes_the_context_only_and_says_so(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))

        frame = LLMMessagesTransformFrame(
            transform=lambda messages: [{"role": "developer", "content": "Be brief."}, *messages]
        )
        await self._process(frame)

        self.assertEqual(len(frame.realtime_patch.insertions), 1)
        self.assertEqual(self.session.sent, [])
        (warning,) = [w for w in self.warnings if "changes the context only" in w]
        self.assertIn("can only add messages at the end", warning)

    async def test_an_update_that_adds_at_the_end_reaches_the_api(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._start_session(LLMContext([question]))
        note = {"role": "developer", "content": "The user is in Lisbon."}

        await self._process(LLMMessagesUpdateFrame(messages=[question, note]))

        (sent,) = self.session.client_contents()
        self.assertIn("The user is in Lisbon.", str(sent["turns"]))
        self.assertFalse(sent["turn_complete"])
        self.assertEqual([w for w in self.warnings if "changes the context only" in w], [])

    async def test_an_appended_message_goes_in_on_the_side_its_role_names(self):
        await self._start_session(LLMContext([{"role": "user", "content": "What's the weather?"}]))

        await self._process(
            LLMMessagesAppendFrame(
                messages=[
                    {"role": "assistant", "content": "It's sunny."},
                    {"role": "developer", "content": "The user is in Lisbon."},
                    {"role": "user", "content": "And tomorrow?"},
                ]
            )
        )

        (sent,) = self.session.client_contents()
        self.assertEqual(
            [(turn["role"], turn["parts"][0]["text"]) for turn in sent["turns"]],
            [
                ("model", "It's sunny."),
                ("user", "The user is in Lisbon."),
                ("user", "And tomorrow?"),
            ],
        )

    async def test_an_update_ahead_of_the_first_context_is_in_the_session_it_starts(self):
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])

        for frame in (
            LLMContextRealtimeAttachFrame(context=context),
            LLMMessagesUpdateFrame(messages=[{"role": "user", "content": "What's the time?"}]),
            LLMContextFrame(context=context),
        ):
            await self._process(frame)

        (sent,) = self.session.client_contents()
        turns = str(sent["turns"])
        self.assertIn("What's the time?", turns)
        self.assertNotIn("What's the weather?", turns)

    async def test_an_update_that_asks_to_run_is_answered_when_the_aggregator_asks(self):
        question = {"role": "user", "content": "What's the weather?"}
        context = LLMContext([question])
        await self._start_session(context)
        note = {"role": "user", "content": "And tomorrow?"}
        await self._process(LLMMessagesUpdateFrame(messages=[question, note], run_llm=True))
        self.session.sent.clear()

        await self._process(LLMContextFrame(context=context), FrameDirection.UPSTREAM)

        self.assertEqual(self.session.client_contents(), [{"turn_complete": True}])

    async def test_an_update_that_changes_the_context_only_is_not_answered(self):
        """The Live API can't remove a message, so the session has nothing new to answer."""
        context = LLMContext([{"role": "user", "content": "What's the weather?"}])
        await self._start_session(context)
        await self._process(LLMMessagesUpdateFrame(messages=[], run_llm=True))

        await self._process(LLMContextFrame(context=context), FrameDirection.UPSTREAM)

        self.assertEqual(self.session.client_contents(), [])
        (warning,) = self.warnings
        self.assertIn("changes the context only", warning)


class TestOpenAIRealtimeContextEdits(
    ProviderRemovalTests,
    SetUpItemPerMessageTests,
    ProviderInsertionTests,
    unittest.IsolatedAsyncioTestCase,
):
    module = "pipecat.services.openai.realtime.llm"
    refused_change_error_codes = (
        "item_delete_invalid_item_id",
        "item_create_invalid_previous_item_id",
    )

    def _build_service(self):
        return OpenAIRealtimeLLMService(api_key="test")

    async def test_an_update_removes_a_function_calls_intermediate_result_with_the_call(self):
        question = {"role": "user", "content": "What's the weather?"}
        await self._set_up_conversation([question])
        call_messages = await self._model_calls_a_function()
        await self._function_returns("looking", is_final=False)
        await self._function_returns("sunny")
        progress_item_id, output_item_id = self._created_item_ids()
        self.socket.sent.clear()
        progress = async_tool_messages.build_intermediate_result_message("call_1", "looking")
        self.context.add_messages([*call_messages, progress])

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), ["item_call", progress_item_id, output_item_id])

    async def test_a_camera_frame_the_service_sent_is_not_taken_for_an_unrecorded_turn(self):
        # The service sends a camera frame as a user item, and the API reports it back as
        # added. An update that removes the conversation's last message deletes what the
        # user said that the context has yet to record, and must leave the camera frame.
        question = {"role": "user", "content": "What's the weather?"}
        answer = {"role": "assistant", "content": "It's sunny."}
        _, answer_item_id = await self._set_up_conversation([question, answer])
        await self._process(InputImageRawFrame(image=bytes(12), size=(2, 2), format="RGB"))
        (camera_item,) = self._created_items()
        self.socket.sent.clear()
        await self._api_reports_an_item(camera_item)

        await self._process(LLMMessagesUpdateFrame(messages=[question]))

        self.assertEqual(self._deleted_item_ids(), [answer_item_id])

    async def test_the_text_of_a_text_reply_names_the_item_the_api_holds_it_in(self):
        await self._api_sends_reply_text("response.output_text.delta")

        (llm_text,) = self._pushed(LLMTextFrame)
        self.assertEqual(llm_text.llm_provider_item_id, "item_reply")


if __name__ == "__main__":
    unittest.main()
