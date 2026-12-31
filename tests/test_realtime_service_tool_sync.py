#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Realtime services auto-register handlers from their service-configured tools.

Some realtime services also accept tools configured directly on the service —
flat (Gemini Live ``tools=``, AWS Nova Sonic ``tools=``, Ultravox
``one_shot_selected_tools=``) or nested (the OpenAI/Grok/Inworld realtime
``session_properties.tools``) — as an alternative to advertising them through
the ``LLMContext``. The base service falls back to
``LLMService._service_tools()`` when the context advertises no tools, so a
handler bundled on a service-configured ``FunctionSchema`` (or a direct
function) registers without a separate ``register_function`` call, mirroring how
the base service syncs from the context's tools on every ``LLMContextFrame``.

Each service is set up against a fake of its provider's connection, and is
imported with ``pytest.importorskip`` (per service, inside ``_build``) so a
provider whose optional dependencies aren't installed is skipped rather than
failing collection for the whole module.
"""

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, FunctionCallParams
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.frame_processor_helpers import frame_processor_setup


async def sample_handler(params: FunctionCallParams):
    """A sample handler bundled on a FunctionSchema."""
    await params.result_callback({})


@tool_options(cancel_on_interruption=False)
async def sample_async_handler(params: FunctionCallParams):
    """A sample async (non-interruptible) handler."""
    await params.result_callback({})


def _sample_schema(handler) -> FunctionSchema:
    return FunctionSchema(
        name="sample",
        description="A sample tool.",
        properties={},
        required=[],
        handler=handler,
    )


def _tools(handler) -> ToolsSchema:
    return ToolsSchema(standard_tools=[_sample_schema(handler)])


def _names(tools) -> set[str]:
    return {t.get("name") or t["function"]["name"] for t in tools}


async def _advertise(service, context: LLMContext):
    """Hand the service a context frame, which syncs its handlers to the tools advertised."""
    await service.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)


async def _registration(service, function_name: str):
    """The registry item a call to ``function_name`` runs with.

    Starts the call, reads it from the calls in flight and cancels it before
    its handler runs.
    """
    await service.run_function_calls(
        [
            FunctionCallFromLLM(
                function_name=function_name,
                tool_call_id="probe",
                arguments={},
                context=LLMContext(),
            )
        ]
    )
    [call] = service.running_function_calls()
    await service.cancel_function_calls()
    return call.registry_item


class FakeRealtimeSocket:
    """Stands in for a realtime WebSocket.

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
        self._events.put_nowait(json.dumps(event))
        await asyncio.wait_for(self._idle.wait(), timeout=5)

    def session_updates(self) -> list[dict]:
        return [e["session"] for e in self.sent if e["type"] == "session.update"]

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


class _ServiceToolSyncTests:
    """Shared cases for services that auto-register their service-configured tools.

    Subclasses provide ``_build(tools)``, building the service with the given
    tools (a ``ToolsSchema``, a plain list of standard tools, or ``None``) wired
    into its tool parameter, and ``_set_up(service)``, setting it up against a
    fake connection. They use ``pytest.importorskip`` so a service whose
    optional dependencies aren't installed is skipped rather than erroring.
    """

    def _build(self, tools):
        raise NotImplementedError

    async def _set_up(self, service):
        raise NotImplementedError

    async def _service(self, tools):
        service = self._build(tools)
        await self._set_up(service)
        return service

    async def test_service_schema_handler_registers(self):
        service = await self._service(_tools(sample_handler))
        # An empty context (NOT_GIVEN tools) falls back to the service tools.
        await _advertise(service, LLMContext())
        self.assertTrue(service.has_function("sample"))

    async def test_service_tool_list_registers(self):
        # The tool parameter accepts a plain list of standard tools, not just a
        # ToolsSchema; the handler still auto-registers.
        service = await self._service([_sample_schema(sample_handler)])
        await _advertise(service, LLMContext())
        self.assertTrue(service.has_function("sample"))

    async def test_service_async_tool_option_honored(self):
        service = await self._service(_tools(sample_async_handler))
        await _advertise(service, LLMContext())
        self.assertFalse((await _registration(service, "sample")).cancel_on_interruption)

    async def test_no_service_tools_is_safe(self):
        service = await self._service(None)
        await _advertise(service, LLMContext())
        self.assertFalse(service.has_function("sample"))


class TestRealtimeSessionTools(unittest.IsolatedAsyncioTestCase):
    """The tool set a realtime adapter settles for a session."""

    async def test_the_contexts_own_tools_win_and_built_ins_ride_along(self):
        mod = pytest.importorskip("pipecat.adapters.llm.services.open_ai_realtime_adapter")
        adapter = mod.OpenAIRealtimeLLMAdapter()
        adapter.builtin_tools["delegate"] = FunctionSchema(
            name="delegate", description="Delegate.", properties={}, required=[]
        )
        from_context = ToolsSchema(
            standard_tools=[
                FunctionSchema(name="from_context", description="c", properties={}, required=[])
            ]
        )
        service_tools = _tools(sample_handler)

        async def tools(context, service_tools):
            params = await adapter.get_llm_invocation_params(context, service_tools=service_tools)
            return _names(params["tools"])

        self.assertEqual(
            await tools(LLMContext(tools=from_context), service_tools),
            {"from_context", "delegate"},
        )
        self.assertEqual(await tools(LLMContext(), service_tools), {"sample", "delegate"})
        self.assertEqual(await tools(LLMContext(), None), {"delegate"})
        bare = await mod.OpenAIRealtimeLLMAdapter().get_llm_invocation_params(LLMContext())
        self.assertEqual(bare["tools"], [])


class _WebSocketServiceTests(_ServiceToolSyncTests):
    """Sets a service up against a fake WebSocket.

    Subclasses name the service's ``module`` and the server event that has the
    service send its first ``session.update``.
    """

    module: str
    session_update_event: dict

    async def _set_up(self, service):
        self.socket = FakeRealtimeSocket()
        with patch(f"{self.module}.websocket_connect", AsyncMock(return_value=self.socket)):
            await service.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(service.cleanup)


class _SessionUpdateToolPreservationTests(_WebSocketServiceTests):
    """Regression cases for services that send a ``session.update``.

    These services (OpenAI/Grok/Inworld realtime) convert their
    ``session_properties.tools`` from a ``ToolsSchema`` to the provider's list
    form when building a ``session.update``. That conversion must happen on a
    copy: mutating the stored ``session_properties`` would leave ``tools`` a
    list, so the next ``_service_tools()`` fallback no longer recognizes it
    and the bundled handler silently stops registering.
    """

    async def test_send_session_update_preserves_service_tools(self):
        service = await self._service(_tools(sample_handler))
        # Mirrors reality: the server's first event triggers a session.update
        # before the first (empty) context frame arrives.
        await self.socket.feed(self.session_update_event)
        self.assertEqual(len(self.socket.session_updates()), 1)
        # The stored ToolsSchema survives, so the empty-context fallback still
        # finds and registers the handler.
        self.assertIsInstance(service.settings.session_properties.tools, ToolsSchema)
        await _advertise(service, LLMContext())
        self.assertTrue(service.has_function("sample"))

    async def test_built_in_tools_join_the_service_tools(self):
        service = await self._service(_tools(sample_handler))
        service.get_llm_adapter().builtin_tools["delegate"] = FunctionSchema(
            name="delegate", description="Delegate.", properties={}, required=[]
        )
        await _advertise(service, LLMContext())

        await self.socket.feed(self.session_update_event)

        (session,) = self.socket.session_updates()
        self.assertEqual(_names(session["tools"]), {"sample", "delegate"})

    async def test_built_in_tools_are_sent_when_the_service_has_none(self):
        service = await self._service(None)
        service.get_llm_adapter().builtin_tools["delegate"] = FunctionSchema(
            name="delegate", description="Delegate.", properties={}, required=[]
        )
        await _advertise(service, LLMContext())

        await self.socket.feed(self.session_update_event)

        (session,) = self.socket.session_updates()
        self.assertEqual(_names(session["tools"]), {"delegate"})

    async def test_session_properties_normalizes_tool_list(self):
        # A plain list passed to SessionProperties.tools is normalized to a
        # ToolsSchema by the field validator.
        service = self._build([_sample_schema(sample_handler)])
        self.assertIsInstance(service.settings.session_properties.tools, ToolsSchema)


SESSION_CREATED = {"type": "session.created", "event_id": "ev_session", "session": {}}


class _FakeLiveSession:
    """Stands in for a Gemini Live session that receives nothing."""

    def receive(self):
        return self._messages()

    async def _messages(self):
        await asyncio.Event().wait()
        yield

    async def close(self):
        pass


class TestGeminiLiveServiceToolSync(_ServiceToolSyncTests, unittest.IsolatedAsyncioTestCase):
    def _build(self, tools):
        mod = pytest.importorskip("pipecat.services.google.gemini_live.llm")

        @asynccontextmanager
        async def connect(*, model, config):
            yield _FakeLiveSession()

        client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect)))
        with patch("pipecat.services.google.gemini_live.llm.Client", return_value=client):
            return mod.GeminiLiveLLMService(api_key="test-key", tools=tools)

    async def _set_up(self, service):
        await service.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(service.cleanup)

    async def test_raw_dict_service_tools_register_nothing(self):
        # Gemini accepts provider-native dict tools, which carry no handler.
        service = await self._service(
            [{"function_declarations": [{"name": "native", "description": "d"}]}]
        )
        await _advertise(service, LLMContext())
        self.assertFalse(service.has_function("native"))

    async def test_context_tools_take_precedence(self):
        service = await self._service(
            ToolsSchema(
                standard_tools=[FunctionSchema("from_init", "d", {}, [], handler=sample_handler)]
            )
        )
        # When the context advertises tools, the service tools aren't used.
        await _advertise(
            service,
            LLMContext(
                tools=ToolsSchema(
                    standard_tools=[
                        FunctionSchema("from_context", "d", {}, [], handler=sample_handler)
                    ]
                )
            ),
        )
        self.assertTrue(service.has_function("from_context"))
        self.assertFalse(service.has_function("from_init"))


class TestAWSNovaSonicServiceToolSync(_ServiceToolSyncTests, unittest.IsolatedAsyncioTestCase):
    def _build(self, tools):
        mod = pytest.importorskip("pipecat.services.aws.nova_sonic.llm")

        stream = SimpleNamespace(
            input_stream=SimpleNamespace(send=AsyncMock()),
            await_output=lambda: asyncio.Event().wait(),
            close=AsyncMock(),
        )

        class FakeStreamNovaSonic(mod.AWSNovaSonicLLMService):
            def create_client(self):
                return SimpleNamespace(
                    invoke_model_with_bidirectional_stream=AsyncMock(return_value=stream)
                )

        return FakeStreamNovaSonic(
            secret_access_key="test", access_key_id="test", region="us-east-1", tools=tools
        )

    async def _set_up(self, service):
        task_manager = TaskManager()
        await service.setup(frame_processor_setup(task_manager))
        # Cancel the service's tasks rather than disconnect, which pauses for a
        # second to let the stream close.
        self.addAsyncCleanup(self._cancel_tasks, task_manager)

    async def _cancel_tasks(self, task_manager: TaskManager):
        for task in task_manager.current_tasks():
            await task_manager.cancel_task(task)


class TestUltravoxServiceToolSync(_ServiceToolSyncTests, unittest.IsolatedAsyncioTestCase):
    def _build(self, tools):
        mod = pytest.importorskip("pipecat.services.ultravox.llm")
        return mod.UltravoxRealtimeLLMService(
            params=mod.OneShotInputParams(api_key="test-key", system_prompt="test"),
            one_shot_selected_tools=tools,
        )

    async def _set_up(self, service):
        # Ultravox connects at start, so setting it up opens no connection.
        await service.setup(frame_processor_setup(TaskManager()))
        self.addAsyncCleanup(service.cleanup)


class TestOpenAIRealtimeServiceToolSync(
    _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.openai.realtime.llm"
    session_update_event = SESSION_CREATED

    def _build(self, tools):
        mod = pytest.importorskip("pipecat.services.openai.realtime.llm")
        events = pytest.importorskip("pipecat.services.openai.realtime.events")
        sp = events.SessionProperties(tools=tools)
        return mod.OpenAIRealtimeLLMService(
            api_key="test-key",
            settings=mod.OpenAIRealtimeLLMService.Settings(session_properties=sp),
        )


class TestGrokRealtimeServiceToolSync(
    _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.xai.realtime.llm"
    # Grok configures the session once the conversation is created.
    session_update_event = {
        "type": "conversation.created",
        "event_id": "ev_conversation",
        "conversation": {"id": "conv_1", "object": "realtime.conversation"},
    }

    def _build(self, tools):
        mod = pytest.importorskip("pipecat.services.xai.realtime.llm")
        events = pytest.importorskip("pipecat.services.xai.realtime.events")
        sp = events.SessionProperties(tools=tools)
        return mod.GrokRealtimeLLMService(
            api_key="test-key",
            settings=mod.GrokRealtimeLLMService.Settings(session_properties=sp),
        )


class TestAzureVoiceLiveServiceToolSync(
    _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.azure.voice_live.llm"
    session_update_event = SESSION_CREATED

    def _build(self, tools):
        mod = pytest.importorskip("pipecat.services.azure.voice_live.llm")
        events = pytest.importorskip("pipecat.services.azure.voice_live.events")
        sp = events.SessionProperties(tools=tools)
        return mod.AzureVoiceLiveLLMService(
            endpoint="https://my-resource.services.ai.azure.com",
            api_key="test-key",
            settings=mod.AzureVoiceLiveLLMService.Settings(session_properties=sp),
        )


class TestInworldRealtimeServiceToolSync(
    _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    module = "pipecat.services.inworld.realtime.llm"
    session_update_event = SESSION_CREATED

    def _build(self, tools, provider_data=None):
        mod = pytest.importorskip("pipecat.services.inworld.realtime.llm")
        events = pytest.importorskip("pipecat.services.inworld.realtime.events")
        sp = events.SessionProperties(tools=tools, provider_data=provider_data)
        return mod.InworldRealtimeLLMService(
            api_key="test-key",
            settings=mod.InworldRealtimeLLMService.Settings(session_properties=sp),
        )

    async def test_session_update_serializes_provider_data(self):
        provider_data = {"stt": {"voice_profile": True}}
        service = self._build(None, provider_data=provider_data)
        await self._set_up(service)

        await self.socket.feed(SESSION_CREATED)

        (session,) = self.socket.session_updates()
        self.assertNotIn("provider_data", session)
        self.assertEqual(
            session["providerData"],
            {
                "stt": {"voice_profile": True},
                "metadata": {"sdk": "pipecat-realtime"},
                "auto_tool_response": False,
            },
        )
        self.assertEqual(service.settings.session_properties.provider_data, provider_data)


if __name__ == "__main__":
    unittest.main()
