#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Realtime services deliver a tool's results as they are produced.

A speech-to-speech provider takes one output per function call, so an
intermediate result — one reported with
``FunctionCallResultProperties(is_final=False)`` while the call keeps running —
goes in beside the call rather than through it. Each service maps that onto
whatever second channel its provider offers, and onto what the provider needs
to be told about when to speak.

Results are delivered from the ``FunctionCallResultFrame`` the service
broadcasts, as it is produced. What runs the model is the context frame the
assistant aggregator pushes upstream afterwards, which already accounts for
``run_llm``, sibling calls, bot speech and user speech.

Each service runs against a fake of its provider's connection: the tests feed
it the provider's events and check what it sends back.
"""

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.frames.frames import (
    ErrorFrame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InterruptionFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    StartFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup

WEATHER = {"temperature": 75}


def _append(text: str = "Backend: On it.", *, run_llm: bool = True, role: str = "developer"):
    return LLMMessagesAppendFrame(messages=[{"role": role, "content": text}], run_llm=run_llm)


def _result(call_id: str = "call_1", *, is_final: bool, run_llm: bool = True, result=None):
    return FunctionCallResultFrame(
        function_name="delegate",
        tool_call_id=call_id,
        arguments={},
        result=result if result is not None else WEATHER,
        properties=FunctionCallResultProperties(is_final=is_final, run_llm=run_llm),
    )


def _cancel(call_id: str = "call_1", *, run_llm: bool = False):
    return FunctionCallCancelFrame(function_name="delegate", tool_call_id=call_id, run_llm=run_llm)


def _setup():
    """A setup outside a pipeline, with the worker a function call reads its resources from."""
    return frame_processor_setup(
        TaskManager(), pipeline_worker=SimpleNamespace(app_resources=None, worker_runner=None)
    )


async def _keeps_running(params: FunctionCallParams):
    """A tool that keeps running: the tests push its results themselves."""
    await asyncio.Event().wait()


class FakeServer:
    """Hands a service the events a test feeds, one at a time.

    ``next_event()`` is what the service's receive loop waits on; ``feed()``
    returns once the service has handled the event and is waiting for the next.
    """

    def __init__(self):
        self._events: asyncio.Queue = asyncio.Queue()
        self._idle = asyncio.Event()

    async def feed(self, event):
        """Hand the service an event and wait until it has handled it."""
        self._idle.clear()
        self._events.put_nowait(event)
        await self.wait_idle()

    async def wait_idle(self):
        """Wait until the service is waiting for an event."""
        await asyncio.wait_for(self._idle.wait(), timeout=5)

    async def next_event(self):
        if self._events.empty():
            self._idle.set()
        return await self._events.get()


class FakeRealtimeSocket(FakeServer):
    """Stands in for an OpenAI-protocol WebSocket and records what is sent on it."""

    def __init__(self):
        super().__init__()
        self.sent: list[dict] = []

    async def feed(self, event: dict):
        await super().feed(json.dumps(event))

    async def send(self, message: str):
        self.sent.append(json.loads(message))

    async def close(self):
        self._events.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.next_event()
        if message is None:
            raise StopAsyncIteration
        return message


#
# The OpenAI realtime protocol
#

SESSION_UPDATED = {"type": "session.updated", "event_id": "ev_session", "session": {}}
RESPONSE = {"id": "resp_1", "object": "realtime.response", "status": "completed", "output": []}
RESPONSE_CREATED = {"type": "response.created", "event_id": "ev_created", "response": RESPONSE}
RESPONSE_DONE = {"type": "response.done", "event_id": "ev_done", "response": RESPONSE}


def _function_call_events(call_id: str) -> list[dict]:
    """The events the API sends when the model calls ``delegate``."""
    return [
        {
            "type": "conversation.item.added",
            "event_id": f"ev_added_{call_id}",
            "item": {
                "id": f"item_{call_id}",
                "type": "function_call",
                "call_id": call_id,
                "name": "delegate",
                "arguments": "{}",
            },
        },
        {
            "type": "response.function_call_arguments.done",
            "event_id": f"ev_args_{call_id}",
            "response_id": "resp_1",
            "item_id": f"item_{call_id}",
            "output_index": 0,
            "call_id": call_id,
            "name": "delegate",
            "arguments": "{}",
        },
    ]


class OpenAIProtocolHarness:
    """Connects a service to a fake socket and gets it a session and a conversation."""

    module: str

    def _build_service(self):
        raise NotImplementedError

    async def _start(self, *, with_conversation: bool = True):
        self.service = self._build_service()
        self.service.register_function("delegate", _keeps_running, cancel_on_interruption=False)
        self.socket = FakeRealtimeSocket()
        with patch(f"{self.module}.websocket_connect", AsyncMock(return_value=self.socket)):
            await self.service.setup(_setup())
        self.addAsyncCleanup(self.service.cleanup)

        self.errors = []

        @self.service.event_handler("on_before_push_frame")
        async def on_before_push_frame(service, frame):
            if isinstance(frame, ErrorFrame):
                self.errors.append(frame)

        await self.socket.feed(SESSION_UPDATED)
        self.context = LLMContext()
        if with_conversation:
            # The first context sets up the conversation and gets a response.
            await self.service.process_frame(
                LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
            )
            await self.socket.feed(RESPONSE_DONE)
            # The API is waiting on this call.
            for event in _function_call_events("call_1"):
                await self.socket.feed(event)
        self.socket.sent.clear()

    def _items(self) -> list[dict]:
        return [e["item"] for e in self.socket.sent if "item" in e]

    def _responses(self) -> list[dict]:
        return [e for e in self.socket.sent if e["type"] == "response.create"]

    async def _push_context_upstream(self):
        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.UPSTREAM
        )

    async def _response_created(self):
        await self.socket.feed(RESPONSE_CREATED)

    async def _response_done(self):
        """Feed the service a response.done, which is where a held run fires."""
        await self.socket.feed(RESPONSE_DONE)


class OpenAIProtocolIntermediateResultsTests(OpenAIProtocolHarness):
    """The checks every service speaking the OpenAI realtime protocol answers.

    Each service has its own module and its own event models, so the suite runs
    once per service rather than testing one and assuming the rest.
    """

    # The role of the item the service makes for a system or a developer message.
    system_message_item_role = "system"

    async def asyncSetUp(self):
        await self._start()

    async def test_an_intermediate_result_goes_in_beside_the_call(self):
        await self.service.push_frame(_result(is_final=False))

        (item,) = self._items()
        self.assertEqual(item["type"], "message")
        payload = async_tool_messages.parse_message(
            {"role": "developer", "content": item["content"][0]["text"]}
        )
        assert payload is not None
        self.assertEqual(payload.kind, "intermediate")
        self.assertEqual(json.loads(payload.result or ""), WEATHER)

        # The call stays open for the result that settles it.
        await self.service.push_frame(_result(is_final=True))
        self.assertEqual(self._items()[-1]["type"], "function_call_output")

    async def test_a_final_result_answers_the_call(self):
        await self.service.push_frame(_result(is_final=True))

        (item,) = self._items()
        self.assertEqual(item["type"], "function_call_output")
        self.assertEqual(item["call_id"], "call_1")
        self.assertEqual(json.loads(item["output"]), WEATHER)

        # The answer closes the call: there is nothing left to cancel.
        await self.service.push_frame(
            FunctionCallCancelFrame(function_name="delegate", tool_call_id="call_1")
        )
        self.assertEqual(len(self._items()), 1)

    async def test_a_result_for_a_call_the_api_lost_goes_in_as_a_message(self):
        # The API isn't waiting on this call, as after a reconnect, so the
        # result has no call to answer.
        await self.service.push_frame(_result("call_lost", is_final=True))

        (item,) = self._items()
        self.assertEqual(item["type"], "message")
        payload = async_tool_messages.parse_message(
            {"role": "developer", "content": item["content"][0]["text"]}
        )
        assert payload is not None
        self.assertEqual(payload.kind, "final")

    async def test_nothing_runs_the_model_until_the_aggregator_asks(self):
        await self.service.push_frame(_result(is_final=False))
        self.assertEqual(self._responses(), [])

        await self._push_context_upstream()
        self.assertEqual(len(self._responses()), 1)

    async def test_a_context_frame_from_downstream_records_rather_than_runs(self):
        await self.service.push_frame(_result(is_final=False))

        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(self._responses(), [])

    async def test_a_run_asked_for_during_a_response_waits_for_it_to_finish(self):
        await self._response_created()
        await self.service.push_frame(_result(is_final=True))

        await self._push_context_upstream()
        self.assertEqual(self._responses(), [])

        await self._response_done()
        self.assertEqual(len(self._responses()), 1)

    async def test_a_response_takes_in_what_was_delivered_before_it(self):
        await self.service.push_frame(_result(is_final=True))
        await self._response_created()

        await self._response_done()
        await self._push_context_upstream()

        self.assertEqual(self._responses(), [])

    async def test_an_interruption_drops_a_run_that_was_waiting(self):
        await self._response_created()
        await self.service.push_frame(_result(is_final=True))
        await self._push_context_upstream()

        await self.service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await self._response_done()

        self.assertEqual(self._responses(), [])

    async def test_a_cancelled_call_is_answered_as_cancelled(self):
        await self.service.push_frame(_cancel())

        (item,) = self._items()
        self.assertEqual(item["type"], "function_call_output")
        self.assertEqual(item["output"], "CANCELLED")

    async def test_an_appended_message_goes_in_as_an_item_and_runs_when_the_aggregator_asks(self):
        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)

        (item,) = self._items()
        self.assertEqual(item["type"], "message")
        self.assertEqual(item["role"], self.system_message_item_role)
        self.assertEqual(item["content"][0]["text"], "Backend: On it.")
        self.assertEqual(self._responses(), [])

        await self._push_context_upstream()
        self.assertEqual(len(self._responses()), 1)

    async def test_an_appended_message_nobody_asks_about_runs_nothing(self):
        await self.service.process_frame(_append(run_llm=False), FrameDirection.DOWNSTREAM)

        self.assertEqual(len(self._items()), 1)
        self.assertEqual(self._responses(), [])

    async def test_nothing_is_appended_before_the_conversation_is_set_up(self):
        # A fresh session that hasn't had its first context.
        await self._start(with_conversation=False)

        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)

        self.assertEqual(self._items(), [])

    async def test_the_results_the_context_records_are_not_sent_again(self):
        await self.service.push_frame(_result(is_final=False))
        await self.service.push_frame(_result(is_final=True))
        sent = len(self._items())

        # The same results, as the aggregator records them in the context.
        self.context.add_message(
            async_tool_messages.build_intermediate_result_message("call_1", json.dumps(WEATHER))
        )
        self.context.add_message(
            async_tool_messages.build_final_result_message("call_1", json.dumps(WEATHER))
        )
        await self._push_context_upstream()

        self.assertEqual(len(self._items()), sent)
        self.assertEqual(self.errors, [])


class TestOpenAIRealtimeIntermediateResults(
    OpenAIProtocolIntermediateResultsTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.openai.realtime.llm"

    def _build_service(self):
        return OpenAIRealtimeLLMService(api_key="test")

    async def test_an_appended_user_message_goes_in_as_a_user_item(self):
        await self.service.process_frame(_append("Hello?", role="user"), FrameDirection.DOWNSTREAM)

        (item,) = self._items()
        self.assertEqual(item["role"], "user")


class TestGrokRealtimeIntermediateResults(
    OpenAIProtocolIntermediateResultsTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.xai.realtime.llm"
    # Grok doesn't answer a "system" item that a conversation ends on.
    system_message_item_role = "user"

    def _build_service(self):
        from pipecat.services.xai.realtime.llm import GrokRealtimeLLMService

        return GrokRealtimeLLMService(api_key="test")


class TestInworldRealtimeIntermediateResults(
    OpenAIProtocolHarness, unittest.IsolatedAsyncioTestCase
):
    """Inworld takes none: its model calls the tool again instead of relaying."""

    module = "pipecat.services.inworld.realtime.llm"

    def _build_service(self):
        from pipecat.services.inworld.realtime.llm import InworldRealtimeLLMService

        return InworldRealtimeLLMService(api_key="test")

    async def asyncSetUp(self):
        await self._start()

    async def test_it_declines_the_frontend_role(self):
        self.assertIn(
            "cannot be an LLMWithBackend frontend",
            self.service.llm_with_backend_role_objection("frontend") or "",
        )
        self.assertIsNone(self.service.llm_with_backend_role_objection("backend"))

    async def test_it_says_it_takes_no_intermediate_results(self):
        self.assertFalse(self.service.accepts_intermediate_function_call_results)

    async def test_an_intermediate_result_is_dropped(self):
        await self.service.push_frame(_result(is_final=False))

        self.assertEqual(self._items(), [])

    async def test_a_final_result_answers_the_call(self):
        await self.service.push_frame(_result(is_final=True))

        (item,) = self._items()
        self.assertEqual(item["type"], "function_call_output")


#
# Gemini Live
#


class FakeLiveSession(FakeServer):
    """Stands in for a Gemini Live session and records what is sent on it."""

    def __init__(self):
        super().__init__()
        self.tool_responses: list = []
        self.client_content: list[dict] = []

    async def send_tool_response(self, *, function_responses):
        self.tool_responses.append(function_responses)

    async def send_client_content(self, **kwargs):
        self.client_content.append(kwargs)

    async def send_realtime_input(self, **kwargs):
        pass

    async def close(self):
        pass

    def receive(self):
        return self._messages()

    async def _messages(self):
        while True:
            yield await self.next_event()


class TestGeminiLiveIntermediateResults(unittest.IsolatedAsyncioTestCase):
    """Gemini takes them on the tool-response channel itself, as a generator."""

    async def asyncSetUp(self):
        pytest.importorskip("google.genai")

    async def _start(
        self, model: str | None = None, *, with_context: bool = True, async_tool: bool = True
    ):
        from google.genai.types import FunctionCall, LiveServerMessage, LiveServerToolCall

        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        self.session = FakeLiveSession()

        @asynccontextmanager
        async def connect(*, model, config):
            yield self.session

        client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect)))
        settings = GeminiLiveLLMService.Settings(model=model) if model else None
        with patch("pipecat.services.google.gemini_live.llm.Client", return_value=client):
            self.service = GeminiLiveLLMService(api_key="test", settings=settings)
        # The tool the results belong to is an async one unless the test asks
        # for one that isn't: the NON_BLOCKING declaration and the scheduling
        # hints follow that.
        self.service.register_function(
            "delegate", _keeps_running, cancel_on_interruption=not async_tool
        )
        await self.service.setup(_setup())
        self.addAsyncCleanup(self.service.cleanup)
        await self.session.wait_idle()

        self.context = LLMContext()
        if with_context:
            await self.service.process_frame(
                LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
            )
            await self.session.feed(
                LiveServerMessage(
                    tool_call=LiveServerToolCall(
                        function_calls=[FunctionCall(id="call_1", name="delegate", args={})]
                    )
                )
            )
        self.session.client_content.clear()

    async def _push_context_upstream(self):
        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.UPSTREAM
        )

    async def test_an_intermediate_result_keeps_the_call_open(self):
        await self._start()
        await self.service.push_frame(_result(is_final=False))

        (response,) = self.session.tool_responses
        self.assertTrue(response.will_continue)
        self.assertEqual(response.scheduling, "WHEN_IDLE")

    async def test_a_silent_result_asks_the_model_not_to_answer(self):
        await self._start()
        await self.service.push_frame(_result(is_final=False, run_llm=False))

        (response,) = self.session.tool_responses
        self.assertEqual(response.scheduling, "SILENT")
        # The guides put scheduling inside the response, the reference beside it.
        self.assertEqual(response.response["scheduling"], "SILENT")

    async def test_a_final_result_settles_the_call(self):
        await self._start()
        await self.service.push_frame(_result(is_final=True))

        (response,) = self.session.tool_responses
        # The call stays open for good unless the last response closes it.
        self.assertFalse(response.will_continue)
        self.assertEqual(response.scheduling, "WHEN_IDLE")

        # Settled: the result, once the aggregator records it, isn't sent again.
        self.context.add_message(
            {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(WEATHER)}
        )
        await self._push_context_upstream()
        self.assertEqual(len(self.session.tool_responses), 1)

    async def test_a_call_cancelled_by_its_timeout_is_answered_as_cancelled(self):
        await self._start()
        await self.service.push_frame(_cancel(run_llm=True))

        (response,) = self.session.tool_responses
        self.assertEqual(response.id, "call_1")
        self.assertEqual(response.response["value"], "CANCELLED")

    async def test_a_call_cancelled_by_an_interruption_is_left_without_a_result(self):
        # An interruption cancels the calls of tools that aren't async. Gemini
        # answers such a call's result by itself, so one sent here would have
        # the model start speaking after the interruption.
        await self._start(async_tool=False)

        await self.service.push_frame(_cancel())

        self.assertEqual(self.session.tool_responses, [])

    async def test_a_cancelled_async_call_is_answered_silently(self):
        await self._start()
        await self.service.push_frame(_cancel())

        (response,) = self.session.tool_responses
        self.assertEqual(response.response["value"], "CANCELLED")
        self.assertEqual(response.scheduling, "SILENT")
        self.assertFalse(response.will_continue)

    async def test_a_result_is_left_for_the_model_to_answer_by_itself(self):
        await self._start()
        await self.service.push_frame(_result(is_final=True))

        await self._push_context_upstream()

        self.assertEqual(self.session.client_content, [])

    async def test_an_appended_message_goes_in_without_completing_the_turn(self):
        await self._start()

        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)

        self.assertEqual(
            self.session.client_content,
            [
                {
                    "turns": [{"role": "user", "parts": [{"text": "Backend: On it."}]}],
                    "turn_complete": False,
                }
            ],
        )

    async def test_the_aggregator_asking_to_run_completes_the_turn(self):
        await self._start()
        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)

        await self._push_context_upstream()

        self.assertEqual(self.session.client_content[-1], {"turn_complete": True})
        # Answered once: a later push with nothing new completes no turn.
        await self._push_context_upstream()
        self.assertEqual(len(self.session.client_content), 2)

    async def test_an_interruption_drops_a_reply_owed_for_appended_content(self):
        await self._start()
        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)

        await self.service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await self._push_context_upstream()

        self.assertEqual(len(self.session.client_content), 1)

    async def test_nothing_is_appended_before_the_first_context(self):
        await self._start(with_context=False)

        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)

        self.assertEqual(self.session.client_content, [])

    async def test_a_model_without_non_blocking_tools_takes_no_intermediate_results(self):
        await self._start("models/gemini-3.1-flash-live-preview")
        self.assertFalse(self.service.accepts_intermediate_function_call_results)

        await self.service.push_frame(_result(is_final=False))

        self.assertEqual(self.session.tool_responses, [])


#
# AWS Nova Sonic
#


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

    def texts(self) -> list[tuple[str, bool]]:
        """Each text sent, with whether it was interactive."""
        interactive = {}
        texts = []
        for event in self.events:
            if "contentStart" in event and event["contentStart"]["type"] == "TEXT":
                start = event["contentStart"]
                interactive[start["contentName"]] = start["interactive"]
            elif "textInput" in event:
                text = event["textInput"]
                texts.append((text["content"], interactive[text["contentName"]]))
        return texts

    def tool_results(self) -> list[tuple[str, str]]:
        """Each tool result sent, as the id of the call it answers and its content."""
        call_ids = {}
        tool_results = []
        for event in self.events:
            if "contentStart" in event and event["contentStart"]["type"] == "TOOL":
                start = event["contentStart"]
                call_ids[start["contentName"]] = start["toolResultInputConfiguration"]["toolUseId"]
            elif "toolResult" in event:
                tool_result = event["toolResult"]
                tool_results.append((call_ids[tool_result["contentName"]], tool_result["content"]))
        return tool_results

    async def test_gemini_4_live_low_thinking_omits_scheduling_and_drops_intermediate(self):
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        service = GeminiLiveLLMService(
            api_key="test",
            settings=GeminiLiveLLMService.Settings(
                model="models/gemini-4-live",
                thinking={"thinking_level": "LOW"},
            ),
        )
        service._session = AsyncMock()
        service._tool_call_id_to_name["call_1"] = "delegate"
        service._function_is_async = lambda name: True

        self.assertFalse(service.accepts_intermediate_function_call_results)

        # Intermediate result is dropped.
        await service.push_frame(_result(is_final=False))
        self.assertEqual(service._session.send_tool_response.call_args_list, [])

        # Final result keeps will_continue=False and omits scheduling (both field and payload).
        await service.push_frame(_result(is_final=True))
        (call,) = service._session.send_tool_response.call_args_list
        response = call.kwargs["function_responses"]
        self.assertIs(response.will_continue, False)
        self.assertIsNone(response.scheduling)
        self.assertNotIn("scheduling", response.response)

    async def test_live_thinking_model_omits_scheduling_on_final_result(self):
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        service = GeminiLiveLLMService(
            api_key="test",
            settings=GeminiLiveLLMService.Settings(
                model="models/gemini-3.8-live-extended-thinking",
            ),
        )
        service._session = AsyncMock()
        service._tool_call_id_to_name["call_1"] = "delegate"
        service._function_is_async = lambda name: True

        self.assertFalse(service.accepts_intermediate_function_call_results)

        await service.push_frame(_result(is_final=True, run_llm=False))
        (call,) = service._session.send_tool_response.call_args_list
        response = call.kwargs["function_responses"]
        self.assertIs(response.will_continue, False)
        self.assertIsNone(response.scheduling)
        self.assertNotIn("scheduling", response.response)


class TestNovaSonicIntermediateResults(unittest.IsolatedAsyncioTestCase):
    """Nova Sonic takes them as text beside the call."""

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
        setup = _setup()
        await self.service.setup(setup)
        # Cancel the service's tasks rather than disconnect, which pauses for a
        # second to let the stream close.
        self.addAsyncCleanup(self._cancel_tasks, setup.task_manager)

    async def _cancel_tasks(self, task_manager: TaskManager):
        for task in task_manager.current_tasks():
            await task_manager.cancel_task(task)

    async def _set_up_session(self):
        """Hand the service its first context, which sets the session up."""
        self.context = LLMContext()
        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.stream.events.clear()

    async def test_an_intermediate_result_goes_in_as_interactive_text(self):
        await self._set_up_session()
        await self.service.push_frame(_result(is_final=False))

        ((text, interactive),) = self.stream.texts()
        payload = async_tool_messages.parse_message({"role": "developer", "content": text})
        assert payload is not None
        self.assertEqual(payload.kind, "intermediate")
        self.assertTrue(interactive)
        self.assertEqual(self.stream.tool_results(), [])

    async def test_a_silent_result_goes_in_without_asking_for_a_reply(self):
        await self._set_up_session()
        await self.service.push_frame(_result(is_final=False, run_llm=False))

        ((_, interactive),) = self.stream.texts()
        self.assertFalse(interactive)

    async def test_a_final_result_settles_the_call(self):
        await self._set_up_session()
        await self.service.push_frame(_result(is_final=True))

        self.assertEqual(self.stream.texts(), [])
        ((_, content),) = self.stream.tool_results()
        self.assertEqual(json.loads(content), WEATHER)

        # Settled: the result, once the aggregator records it, isn't sent again.
        self.context.add_message(
            {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(WEATHER)}
        )
        await self.service.process_frame(
            LLMContextFrame(context=self.context), FrameDirection.DOWNSTREAM
        )
        self.assertEqual(len(self.stream.tool_results()), 1)

    async def test_a_call_cancelled_by_its_timeout_is_answered_as_cancelled(self):
        await self._set_up_session()
        await self.service.push_frame(_cancel(run_llm=True))

        # Nova Sonic takes a tool result as JSON.
        self.assertEqual(self.stream.tool_results(), [("call_1", '{"status": "CANCELLED"}')])

    async def test_a_call_cancelled_by_an_interruption_is_left_without_a_result(self):
        # Nova Sonic folds every tool result into what it says next, so one
        # sent here would have the model start speaking after the interruption.
        await self._set_up_session()
        await self.service.push_frame(_cancel())

        self.assertEqual(self.stream.tool_results(), [])
        self.assertEqual(self.stream.texts(), [])

    async def test_an_appended_message_goes_in_as_text_interactive_as_asked(self):
        await self._set_up_session()

        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)
        await self.service.process_frame(
            _append("Backend (working): read_file()", run_llm=False), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(
            self.stream.texts(),
            [("Backend: On it.", True), ("Backend (working): read_file()", False)],
        )

    async def test_nothing_is_appended_before_the_session_is_set_up(self):
        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)

        self.assertEqual(self.stream.texts(), [])


#
# Ultravox
#


class TestUltravoxIntermediateResults(unittest.IsolatedAsyncioTestCase):
    """Ultravox takes them as user-side text, urgent or not."""

    async def asyncSetUp(self):
        from pipecat.services.ultravox.llm import JoinUrlInputParams, UltravoxRealtimeLLMService

        self.service = UltravoxRealtimeLLMService(
            params=JoinUrlInputParams(join_url="wss://ultravox.test/call")
        )
        self.service.register_function("delegate", _keeps_running, cancel_on_interruption=False)
        self.socket = FakeRealtimeSocket()
        await self.service.setup(_setup())
        self.addAsyncCleanup(self.service.cleanup)
        connect = AsyncMock(return_value=self.socket)
        with patch(
            "pipecat.services.ultravox.llm.websocket_client", SimpleNamespace(connect=connect)
        ):
            await self.service.start(StartFrame())
        await self.socket.wait_idle()

    async def test_it_declines_the_frontend_role(self):
        self.assertIn(
            "cannot be an LLMWithBackend frontend",
            self.service.llm_with_backend_role_objection("frontend") or "",
        )

    async def test_an_intermediate_result_goes_in_as_text_to_speak_about(self):
        await self.service.push_frame(_result(is_final=False))

        (message,) = self.socket.sent
        self.assertEqual(message["type"], "user_text_message")
        self.assertIn("still running", message["text"])
        self.assertEqual(message["urgency"], "soon")

    async def test_a_silent_result_goes_in_as_context(self):
        await self.service.push_frame(_result(is_final=False, run_llm=False))

        (message,) = self.socket.sent
        self.assertEqual(message["urgency"], "later")

    async def test_a_final_result_settles_the_call(self):
        await self.service.push_frame(_result(is_final=True))

        (message,) = self.socket.sent
        self.assertEqual(message["type"], "client_tool_result")
        self.assertEqual(message["invocationId"], "call_1")

    async def test_a_call_cancelled_by_its_timeout_is_answered_as_cancelled(self):
        await self.service.push_frame(_cancel(run_llm=True))

        (message,) = self.socket.sent
        self.assertEqual(message["type"], "client_tool_result")
        self.assertEqual(message["invocationId"], "call_1")
        self.assertEqual(message["result"], "CANCELLED")

    async def test_a_call_cancelled_by_an_interruption_is_left_without_a_result(self):
        # Ultravox answers a result by itself, so one sent here would have the
        # model start speaking after the interruption.
        await self.service.push_frame(_cancel())

        self.assertEqual(self.socket.sent, [])

    async def test_a_final_result_for_an_async_call_goes_in_as_text(self):
        # The model calls the async tool, which the placeholder settles at once.
        await self.socket.feed(
            {
                "type": "client_tool_invocation",
                "toolName": "delegate",
                "invocationId": "call_1",
                "parameters": {},
            }
        )
        self.socket.sent.clear()

        # So the result can't settle it.
        await self.service.push_frame(_result(is_final=True))

        (message,) = self.socket.sent
        self.assertEqual(message["type"], "user_text_message")
        self.assertIn("Async tool result", message["text"])

    async def test_an_appended_message_goes_in_as_text_urgent_as_asked(self):
        await self.service.process_frame(_append(), FrameDirection.DOWNSTREAM)
        await self.service.process_frame(
            _append("Backend (working): read_file()", run_llm=False), FrameDirection.DOWNSTREAM
        )

        self.assertEqual(
            self.socket.sent,
            [
                {"type": "user_text_message", "text": "Backend: On it.", "urgency": "soon"},
                {
                    "type": "user_text_message",
                    "text": "Backend (working): read_file()",
                    "urgency": "later",
                },
            ],
        )
